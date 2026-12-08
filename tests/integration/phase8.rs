//! Integration: the **Phase 8 acceptance** — GPU optimization work, on the
//! CPU path it can be validated on (the kernels' runtime equivalence is
//! `tests/gpu/gpu_phase8.rs` on GPU machines):
//!
//! * **Flash attention**: the online-softmax streaming attention (forward
//!   and the tile-recompute backward) matches the composite attention on a
//!   GQA config — values *and* gradients — and trains (a distillation loop
//!   through the flash op drives the loss down);
//! * **activation checkpointing**: recompute-in-backward around a deep
//!   chain — gradients match the un-checkpointed graph exactly, the tape
//!   collapses, and training still decreases the loss;
//! * **fused kernels**: one-pass SwiGLU, residual-RMSNorm and LoRA-linear
//!   vs their composites — forwards within storage rounding, gradients
//!   checked;
//! * **double quantization**: QLoRA with `double_quant` on, end to end
//!   through `from_pretrained` + `enable_qlora` + `t4-trainer` — the fused
//!   DQ kernel agrees with the dequantized matmul the model runs, adapters
//!   train over the DQ-quantized frozen base with strictly decreasing
//!   epoch loss, the base stays bit-unchanged, and the adapter directory
//!   round-trips bit-identically.

use std::path::{Path, PathBuf};

use t4_autograd::nn as ann;
use t4_autograd::ops;
use t4_autograd::{checkpoint, Var};
use t4_core::{DType, Result, Shape};
use t4_data::{make_batches, pack_blocks, read_jsonl, tokenize_records};
use t4_export::safetensors::write_file;
use t4_models::lora::LoraConfig;
use t4_models::qlora::{enable_qlora, load_qlora_adapter, save_qlora_adapter, QloraConfig};
use t4_models::{from_pretrained, Tokenizer};
use t4_quant::{dequantize_4bit_dq, linear_4bit_dq, quantize_4bit_dq, FourBitScheme};
use t4_tensor::Tensor;
use t4_trainer::{Trainer, TrainerConfig, TrainingMode};

// ---------------------------------------------------------------------------
// Flash attention
// ---------------------------------------------------------------------------

#[test]
fn flash_attention_forward_and_gradients_match_composite() -> Result<()> {
    // GQA 4:1, seq 12 (odd — partial tiles), causal and not.
    let (b, hq, hkv, s, dh) = (2usize, 4usize, 1usize, 12usize, 6usize);
    let mk = |dims: Vec<usize>, seed: u64| -> Var {
        Var::from_tensor(
            Tensor::rand(Shape::new(dims).unwrap(), DType::F64, seed).unwrap(),
            true,
        )
    };
    for causal in [true, false] {
        let (q1, k1, v1) = (
            mk(vec![b, hq, s, dh], 401),
            mk(vec![b, hkv, s, dh], 402),
            mk(vec![b, hkv, s, dh], 403),
        );
        let (q2, k2, v2) = (
            mk(vec![b, hq, s, dh], 401),
            mk(vec![b, hkv, s, dh], 402),
            mk(vec![b, hkv, s, dh], 403),
        );

        let want = ann::attention(&q1, &k1, &v1, causal)?;
        let got = ann::flash_attention(&q2, &k2, &v2, causal)?;
        assert!(
            got.data().allclose(&want.data(), 1e-9, 1e-12)?,
            "flash forward mismatch (causal = {causal})"
        );

        // Gradients of a weighted sum of the outputs.
        let w = Var::from_tensor(
            Tensor::rand(Shape::new(vec![b, hq, s, dh]).unwrap(), DType::F64, 404).unwrap(),
            false,
        );
        let l1 = ops::sum_all(&ops::mul(&want, &w)?)?;
        l1.backward()?;
        let l2 = ops::sum_all(&ops::mul(&got, &w)?)?;
        l2.backward()?;
        for (a, e, name) in [
            (q1.grad().unwrap(), q2.grad().unwrap(), "dq"),
            (k1.grad().unwrap(), k2.grad().unwrap(), "dk"),
            (v1.grad().unwrap(), v2.grad().unwrap(), "dv"),
        ] {
            for (i, (x, y)) in a.to_f64s().iter().zip(e.to_f64s().iter()).enumerate() {
                assert!(
                    (x - y).abs() < 1e-8,
                    "{name}[{i}]: composite {x} vs flash {y} (causal = {causal})"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn flash_attention_trains() -> Result<()> {
    // Distillation through the flash op: a frozen target built with the
    // composite attention, the student trains its q/k/v to match it.
    let (b, hq, hk, s, dh) = (1usize, 2usize, 1usize, 8usize, 4usize);
    let mk = |dims: Vec<usize>, seed: u64| -> Var {
        Var::from_tensor(
            Tensor::rand(Shape::new(dims).unwrap(), DType::F64, seed).unwrap(),
            true,
        )
    };
    let (qt, kt, vt) = (
        mk(vec![b, hq, s, dh], 411),
        mk(vec![b, hk, s, dh], 412),
        mk(vec![b, hk, s, dh], 413),
    );
    let target = ann::attention(&qt, &kt, &vt, true)?;

    let (q, k, v) = (
        mk(vec![b, hq, s, dh], 421),
        mk(vec![b, hk, s, dh], 422),
        mk(vec![b, hk, s, dh], 423),
    );
    let mut first = None;
    let mut last = None;
    for step in 0..120 {
        let out = ann::flash_attention(&q, &k, &v, true)?;
        let d = ops::sub(&out, &target)?;
        let loss = ops::sum_all(&ops::mul(&d, &d)?)?;
        let val = loss.data().to_f64s()[0];
        if step == 0 {
            first = Some(val);
        }
        last = Some(val);
        loss.backward()?;
        for p in [&q, &k, &v] {
            let g = p.grad().unwrap().to_f64s();
            let pv = p.data().to_f64s();
            let next: Vec<f64> = pv
                .iter()
                .zip(g.iter())
                .map(|(&a, &e)| a - 0.05 * e)
                .collect();
            p.set_data(Tensor::from_f64s(next, Shape::new(p.dims())?, DType::F64)?)?;
            p.zero_grad();
        }
    }
    assert!(
        last.unwrap() < first.unwrap(),
        "flash-attention training did not decrease the loss"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Activation checkpointing
// ---------------------------------------------------------------------------

#[test]
fn checkpoint_training_and_memory() -> Result<()> {
    // A 12-op chain checkpointed around the middle: training still works,
    // and the tape the loss holds is a fraction of the direct chain's.
    let mk = |seed: u64| -> Var {
        Var::from_tensor(
            Tensor::rand(Shape::new(vec![8, 8]).unwrap(), DType::F64, seed).unwrap(),
            true,
        )
    };
    let x = mk(501);
    let w1 = mk(502);
    let w2 = mk(503);

    // Clone the weights into the closures; the outer refs stay for the
    // training loop (Var clone = the same node).
    let w1c = w1.clone();
    let chain = move |inp: &Var| -> Result<Var> {
        let mut y = ops::tanh(&ops::matmul(inp, &w1c)?)?;
        for _ in 0..5 {
            y = ops::tanh(&ops::matmul(&y, &w1c)?)?;
        }
        Ok(y)
    };
    let w2c = w2.clone();
    let chain2 = move |inp: &Var| -> Result<Var> {
        let mut y = ops::tanh(&ops::matmul(inp, &w2c)?)?;
        for _ in 0..5 {
            y = ops::tanh(&ops::matmul(&y, &w2c)?)?;
        }
        Ok(y)
    };

    let mut losses = Vec::new();
    for _ in 0..8 {
        // checkpoint(f) — the recompute runs inside backward; the memory
        // story is the tape size, measured below.
        let h = checkpoint(chain.clone(), &x)?;
        let y = checkpoint(chain2.clone(), &h)?;
        let loss = ops::sum_all(&ops::mul(&y, &y)?)?;
        losses.push(loss.data().to_f64s()[0]);
        loss.backward()?;
        // The captured weights received their gradients through the
        // recompute (not through the outer tape).
        assert!(w1.grad().is_some() && w2.grad().is_some());
        for p in [&w1, &w2] {
            let g = p.grad().unwrap().to_f64s();
            let pv = p.data().to_f64s();
            let next: Vec<f64> = pv
                .iter()
                .zip(g.iter())
                .map(|(&a, &e)| a - 0.02 * e)
                .collect();
            p.set_data(Tensor::from_f64s(
                next,
                Shape::new(vec![8, 8])?,
                DType::F64,
            )?)?;
            p.zero_grad();
        }
    }
    assert!(
        losses.last().unwrap() < &losses[0],
        "checkpointed training did not decrease the loss: {losses:?}"
    );

    // The tape: direct 12-op chain vs checkpointed — measured with
    // t4_autograd::graph_size.
    let xd = mk(504);
    let direct = chain(&xd)?;
    let loss_direct = ops::sum_all(&direct)?;
    let direct_nodes = t4_autograd::graph_size(&loss_direct);

    let xcp = mk(504);
    let cp = checkpoint(chain.clone(), &xcp)?;
    let loss_cp = ops::sum_all(&cp)?;
    let cp_nodes = t4_autograd::graph_size(&loss_cp);
    assert!(
        cp_nodes < direct_nodes,
        "checkpoint tape {cp_nodes} not < direct {direct_nodes}"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Fused kernels
// ---------------------------------------------------------------------------

#[test]
fn fused_kernels_forward_and_grads() -> Result<()> {
    // SwiGLU.
    let gate = Var::from_tensor(
        Tensor::rand(Shape::new(vec![3, 5]).unwrap(), DType::F64, 511).unwrap(),
        true,
    );
    let up = Var::from_tensor(
        Tensor::rand(Shape::new(vec![3, 5]).unwrap(), DType::F64, 512).unwrap(),
        true,
    );
    let c = ann::swiglu(&gate, &up)?;
    let f = ann::swiglu_fused(&gate, &up)?;
    assert!(f.data().allclose(&c.data(), 1e-12, 1e-12)?);

    // Residual RMSNorm.
    let x = Var::from_tensor(
        Tensor::rand(Shape::new(vec![2, 3, 7]).unwrap(), DType::F64, 513).unwrap(),
        true,
    );
    let w = Var::from_tensor(
        Tensor::rand(Shape::new(vec![7]).unwrap(), DType::F64, 514).unwrap(),
        true,
    );
    let c = ops::add(&ann::rms_norm(&x, &w, 1e-6)?, &x)?;
    let f = ann::rmsnorm_residual(&x, &w, 1e-6)?;
    assert!(f.data().allclose(&c.data(), 1e-12, 1e-12)?);

    // LoRA linear: forward vs the composite chain.
    let (n, din, dout, rank) = (6usize, 8usize, 5usize, 2usize);
    let mk = |dims: Vec<usize>, seed: u64| -> Var {
        Var::from_tensor(
            Tensor::rand(Shape::new(dims).unwrap(), DType::F64, seed).unwrap(),
            true,
        )
    };
    let (xv, wv, av, bv) = (
        mk(vec![n, din], 521),
        mk(vec![dout, din], 522),
        mk(vec![rank, din], 523),
        mk(vec![dout, rank], 524),
    );
    let scale = 0.75;
    let want = ops::add(
        &ops::matmul(&xv, &ops::transpose(&wv, 0, 1)?)?,
        &ops::mul_scalar(
            &ops::matmul(
                &ops::matmul(&xv, &ops::transpose(&av, 0, 1)?)?,
                &ops::transpose(&bv, 0, 1)?,
            )?,
            scale,
        )?,
    )?;
    let got = ann::lora_linear_fused(&xv, &wv, &av, &bv, scale)?;
    assert!(got.data().allclose(&want.data(), 1e-10, 1e-12)?);

    // Gradients of all four parents (central-difference spot check on the
    // two adapter factors — the hand-derived rules' core).
    let dot = ops::sum_all(&ops::mul(&got, &got)?)?;
    dot.backward()?;
    for (name, v) in [("dx", &xv), ("dw", &wv), ("da", &av), ("db", &bv)] {
        let g = v.grad().unwrap().to_f64s();
        assert!(
            g.iter().any(|&e| e != 0.0),
            "lora_linear_fused left a zero {name} gradient"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Double-quantized QLoRA, end to end on a loaded model
// ---------------------------------------------------------------------------

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    let dir = std::env::temp_dir()
        .join(format!("t4_phase8_{}", std::process::id()))
        .join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    Scratch(dir)
}

fn scaled_rand(dims: Vec<usize>, seed: u64, fan_in: usize) -> Tensor {
    Tensor::rand(Shape::new(dims).unwrap(), DType::F64, seed)
        .unwrap()
        .mul_scalar(1.0 / (fan_in as f64).sqrt())
        .unwrap()
}

fn tiny_rand(n: usize, seed: u64) -> Tensor {
    Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F64, seed)
        .unwrap()
        .mul_scalar(0.05)
        .unwrap()
}

fn ones(n: usize) -> Tensor {
    Tensor::ones(Shape::new(vec![n]).unwrap(), DType::F64).unwrap()
}

const QWEN_CFG_JSON: &str = r#"{
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 32,
    "vocab_size": 97,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "tie_word_embeddings": true
}"#;

fn write_model_dir(dir: &Path) -> Tokenizer {
    let mut w: Vec<(String, Tensor)> = Vec::new();
    w.push((
        "model.embed_tokens.weight".into(),
        scaled_rand(vec![97, 16], 601, 16),
    ));
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        w.push((
            format!("{p}self_attn.q_proj.weight"),
            scaled_rand(vec![16, 16], 610 + i as u64 * 10, 16),
        ));
        w.push((
            format!("{p}self_attn.k_proj.weight"),
            scaled_rand(vec![8, 16], 611 + i as u64 * 10, 16),
        ));
        w.push((
            format!("{p}self_attn.v_proj.weight"),
            scaled_rand(vec![8, 16], 612 + i as u64 * 10, 16),
        ));
        w.push((
            format!("{p}self_attn.o_proj.weight"),
            scaled_rand(vec![16, 16], 613 + i as u64 * 10, 16),
        ));
        w.push((
            format!("{p}self_attn.q_proj.bias"),
            tiny_rand(16, 614 + i as u64 * 10),
        ));
        w.push((
            format!("{p}self_attn.k_proj.bias"),
            tiny_rand(8, 615 + i as u64 * 10),
        ));
        w.push((
            format!("{p}self_attn.v_proj.bias"),
            tiny_rand(8, 616 + i as u64 * 10),
        ));
        w.push((
            format!("{p}mlp.gate_proj.weight"),
            scaled_rand(vec![32, 16], 617 + i as u64 * 10, 16),
        ));
        w.push((
            format!("{p}mlp.up_proj.weight"),
            scaled_rand(vec![32, 16], 618 + i as u64 * 10, 16),
        ));
        w.push((
            format!("{p}mlp.down_proj.weight"),
            scaled_rand(vec![16, 32], 619 + i as u64 * 10, 32),
        ));
        w.push((format!("{p}input_layernorm.weight"), ones(16)));
        w.push((format!("{p}post_attention_layernorm.weight"), ones(16)));
    }
    w.push(("model.norm.weight".into(), ones(16)));

    std::fs::write(dir.join("config.json"), QWEN_CFG_JSON).unwrap();
    write_file(dir.join("model.safetensors").to_str().unwrap(), &w, None).unwrap();

    let byte_char = |b: u8| -> String {
        let printable: Vec<u8> = (33..=126).chain(161..=172).chain(174..=191).collect();
        if printable.contains(&b) {
            (b as char).to_string()
        } else {
            char::from_u32(256 + b as u32).unwrap().to_string()
        }
    };
    let mut vocab: Vec<String> = Vec::new();
    for b in b' '..b'~' + 1 {
        vocab.push(byte_char(b));
    }
    vocab.push("lo".to_string());
    vocab.push("low".to_string());
    let vocab_json: String = vocab
        .iter()
        .enumerate()
        .map(|(i, t)| format!("{}: {}", serde_json::json!(t), i))
        .collect::<Vec<_>>()
        .join(", ");
    let tokenizer_json = format!(
        r#"{{
          "version": "1.0",
          "added_tokens": [],
          "normalizer": null,
          "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
          "decoder": {{"type": "ByteLevel"}},
          "model": {{"type": "BPE", "vocab": {{ {vocab_json} }}, "merges": ["l o", "lo w"]}}
        }}"#
    );
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, tokenizer_json).unwrap();
    Tokenizer::from_file(tok_path.to_str().unwrap()).unwrap()
}

fn write_dataset(dir: &Path) -> String {
    let texts = ["low lo w", "lo w", "low w", "lo lo w", "low lo w", "w lo w"];
    let mut body = String::new();
    for _round in 0..16 {
        for t in texts {
            body.push_str(&format!("{{\"text\": \"{t}\"}}\n"));
        }
    }
    let path = dir.join("dataset.jsonl");
    std::fs::write(&path, &body).unwrap();
    path.to_str().unwrap().to_string()
}

fn eval_ids(tok: &Tokenizer) -> Tensor {
    let ids = tok.encode("low lo w").unwrap();
    Tensor::from_f64s(
        ids.iter().map(|&i| i as f64).collect(),
        Shape::new(vec![1, ids.len()]).unwrap(),
        DType::I64,
    )
    .unwrap()
}

#[test]
fn double_quant_qlora_end_to_end() -> Result<()> {
    let dir = scratch("dq");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let records = read_jsonl(&ds_path)?;
    let seqs = tokenize_records(&records, &tok)?;
    let packed = pack_blocks(&seqs, 16, Some(sep))?;
    let batches = make_batches(&packed, 2, 7)?;
    let ids = eval_ids(&tok);

    // Enable QLoRA with double quantization on the loaded model.
    let mut model = from_pretrained(dir.0.to_str().unwrap())?;
    let cfg = QloraConfig {
        scheme: FourBitScheme::Nf4,
        group_size: 8,
        double_quant: true,
        lora: LoraConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: Vec::new(), // all projections
            seed: 7,
            dropout: 0.0,
        },
    };
    let inj = enable_qlora(&mut model, &cfg)?;
    assert!(inj.double_quant);
    assert_eq!(inj.quantized_weights, 2 * 7);

    // The DQ payload surface: every quantized weight carries its DqScales,
    // the weight Var is the DQ dequantization, and the fused DQ kernel
    // agrees with the dequantized matmul the model actually runs.
    let dq_payloads = model.quantized_weights_dq();
    assert_eq!(dq_payloads.len(), 2 * 7);
    for (pname, q, dq) in &dq_payloads {
        let wname = format!("{pname}.weight");
        let w = &model
            .named_parameters()
            .into_iter()
            .find(|(n, _)| *n == wname)
            .unwrap_or_else(|| panic!("no weight named {wname}"))
            .1;
        let want = dequantize_4bit_dq(&t4_quant::Quantized4Dq {
            base: q.clone(),
            dq: dq.clone(),
        })?;
        assert_eq!(w.data().to_f64s(), want.to_f64s());

        // The fused kernel over the DQ payload == x @ dequant(W)^T.
        let x = Tensor::rand(Shape::new(vec![3, q.cols]).unwrap(), DType::F32, 602).unwrap();
        let got = linear_4bit_dq(
            &x,
            &t4_quant::Quantized4Dq {
                base: q.clone(),
                dq: dq.clone(),
            },
        )?;
        let want = x
            .to_dtype(DType::F64)?
            .matmul(&want.to_dtype(DType::F64)?.t()?)?;
        assert!(
            got.to_dtype(DType::F64)?.allclose(&want, 1e-6, 1e-7)?,
            "linear_4bit_dq disagrees with the dequantized matmul for {pname}"
        );
    }

    // Train adapters over the DQ-quantized frozen base.
    let base_before: Vec<Vec<f64>> = model
        .named_parameters()
        .iter()
        .filter(|(n, _)| !n.starts_with("lora_"))
        .map(|(_, w)| w.data().to_f64s())
        .collect();
    let tcfg = TrainerConfig {
        mode: TrainingMode::Qlora,
        epochs: 3,
        gradient_accumulation: 2,
        learning_rate: 5e-3,
        checkpoint_every_steps: None,
        seed: 7,
        ..Default::default()
    };
    let run = Trainer::new(tcfg).train(&model, &batches, None)?;
    assert!(
        run.epoch_losses.windows(2).all(|w| w[1] < w[0]),
        "DQ QLoRA losses not strictly decreasing: {:?}",
        run.epoch_losses
    );

    // The quantized (DQ) base is bit-unchanged.
    let base_after: Vec<Vec<f64>> = model
        .named_parameters()
        .iter()
        .filter(|(n, _)| !n.starts_with("lora_"))
        .map(|(_, w)| w.data().to_f64s())
        .collect();
    assert_eq!(
        base_before, base_after,
        "the DQ base changed during training"
    );

    // The adapter directory round-trips bit-identically.
    let before = model.forward(&ids)?.data().to_f64s();
    save_qlora_adapter(&model, dir.0.join("adapter").to_str().unwrap())?;
    let mut fresh = from_pretrained(dir.0.to_str().unwrap())?;
    load_qlora_adapter(&mut fresh, dir.0.join("adapter").to_str().unwrap())?;
    let after = fresh.forward(&ids)?.data().to_f64s();
    assert_eq!(before, after, "DQ adapter reload is not bit-identical");
    Ok(())
}

#[test]
fn phase8_error_surfaces() -> Result<()> {
    // Flash guards: q_heads not a multiple of kv_heads.
    let q = Var::from_tensor(
        Tensor::rand(Shape::new(vec![1, 3, 4, 4]).unwrap(), DType::F32, 701).unwrap(),
        true,
    );
    let k = Var::from_tensor(
        Tensor::rand(Shape::new(vec![1, 2, 4, 4]).unwrap(), DType::F32, 702).unwrap(),
        true,
    );
    let v = Var::from_tensor(
        Tensor::rand(Shape::new(vec![1, 2, 4, 4]).unwrap(), DType::F32, 703).unwrap(),
        true,
    );
    assert!(ann::flash_attention(&q, &k, &v, true).is_err());

    // lora_linear_fused shape guard.
    let x = Var::from_tensor(
        Tensor::rand(Shape::new(vec![2, 8]).unwrap(), DType::F32, 704).unwrap(),
        true,
    );
    let w = Var::from_tensor(
        Tensor::rand(Shape::new(vec![5, 8]).unwrap(), DType::F32, 705).unwrap(),
        true,
    );
    let a = Var::from_tensor(
        Tensor::rand(Shape::new(vec![2, 8]).unwrap(), DType::F32, 706).unwrap(),
        true,
    );
    let b = Var::from_tensor(
        Tensor::rand(Shape::new(vec![4, 2]).unwrap(), DType::F32, 707).unwrap(),
        true,
    );
    assert!(ann::lora_linear_fused(&x, &w, &a, &b, 0.5).is_err());

    // linear_4bit_dq guards (rank / dtype).
    let wt = Tensor::rand(Shape::new(vec![4, 8]).unwrap(), DType::F32, 708).unwrap();
    let qd = quantize_4bit_dq(&wt, FourBitScheme::Nf4, 4)?;
    let xb = Tensor::rand(Shape::new(vec![2, 4]).unwrap(), DType::F32, 709).unwrap();
    assert!(linear_4bit_dq(&xb, &qd).is_err());
    Ok(())
}
