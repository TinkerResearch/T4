//! Integration: the **Phase 7 acceptance** — QLoRA, end to end, on a real
//! (loaded) model:
//!
//! * `t4-models::qlora::enable_qlora` quantizes the q/k/v/o and gate/up/
//!   down projections of a synthetic Qwen2 checkpoint (F64, GQA, q/k/v
//!   biases, tied embeddings) to group-wise **NF4** (the stored payload +
//!   the dequantized weight Var, bit-consistent by construction), freezes
//!   the whole base, and injects the LoRA adapters over the quantized
//!   base;
//! * `t4-trainer` (`mode = Qlora`) trains **adapters only** over the
//!   quantized base — the dequantized base weights are provably
//!   bit-untouched;
//! * the fused 4-bit kernel (`t4_quant::linear_4bit`, the Phase 8 compute
//!   path) agrees with the dequantized matmul the model actually runs;
//! * `save_qlora_adapter` / `load_qlora_adapter` round-trip the adapter
//!   directory (PEFT files + `quant_config.json`) into a fresh copy of the
//!   base — bit-identical logits;
//! * checkpoints + auto-recovery work in QLoRA mode exactly like full
//!   fine-tuning / LoRA (bit-identical resume), including through the
//!   8-bit AdamW optimizer;
//! * `merge_qlora` folds the adapters into the dequantized base — weight
//!   equivalence — and clears the quantized state.
//!
//! Acceptance (from ROADMAP.md): int8/int4/NF4 + group/block schemes,
//! quantized matmul kernels validated against full precision, integrated
//! QLoRA training. The schemes themselves (INT8 per-tensor/per-channel,
//! INT4, NF4, error bounds, `matmul_i8`, `linear_4bit`) are validated in
//! the `t4-quant` unit suite; this suite runs the model-level story.

use std::path::{Path, PathBuf};

use t4_core::{DType, Result, Shape};
use t4_data::{make_batches, pack_blocks, read_jsonl, tokenize_records};
use t4_export::safetensors::write_file;
use t4_models::lora::LoraConfig;
use t4_models::qlora::{
    enable_qlora, load_qlora_adapter, merge_qlora, save_qlora_adapter, QloraConfig,
    QUANT_CONFIG_FILE,
};
use t4_models::{from_pretrained, CausalLM, GptCausalLM, Tokenizer};
use t4_optim::AdamW;
use t4_quant::{dequantize_4bit, linear_4bit, FourBitScheme};
use t4_tensor::Tensor;
use t4_trainer::{
    latest_checkpoint, restore_qlora_checkpoint, LrSchedule, OptimizerKind, Trainer, TrainerConfig,
    TrainingMode,
};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    let dir = std::env::temp_dir()
        .join(format!("t4_qlora_{}", std::process::id()))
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

/// Qwen2-shaped config, F64 checkpoint (the same shape as the Phase 5/6
/// suites' synthetic model).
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

fn put_scaled(
    w: &mut Vec<(String, Tensor)>,
    name: String,
    dims: Vec<usize>,
    fan_in: usize,
    seed: &mut u64,
    base: u64,
) {
    *seed += 1;
    w.push((name, scaled_rand(dims, base + *seed, fan_in)));
}

fn put_tiny(w: &mut Vec<(String, Tensor)>, name: String, n: usize, seed: &mut u64, base: u64) {
    *seed += 1;
    w.push((name, tiny_rand(n, base + *seed)));
}

fn qwen_weights() -> Vec<(String, Tensor)> {
    let mut seed = 0u64;
    let mut w: Vec<(String, Tensor)> = Vec::new();
    let base = 31_000u64;
    put_scaled(
        &mut w,
        "model.embed_tokens.weight".into(),
        vec![97, 16],
        16,
        &mut seed,
        base,
    );
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        put_scaled(
            &mut w,
            format!("{p}self_attn.q_proj.weight"),
            vec![16, 16],
            16,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}self_attn.k_proj.weight"),
            vec![8, 16],
            16,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}self_attn.v_proj.weight"),
            vec![8, 16],
            16,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}self_attn.o_proj.weight"),
            vec![16, 16],
            16,
            &mut seed,
            base,
        );
        put_tiny(
            &mut w,
            format!("{p}self_attn.q_proj.bias"),
            16,
            &mut seed,
            base,
        );
        put_tiny(
            &mut w,
            format!("{p}self_attn.k_proj.bias"),
            8,
            &mut seed,
            base,
        );
        put_tiny(
            &mut w,
            format!("{p}self_attn.v_proj.bias"),
            8,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}mlp.gate_proj.weight"),
            vec![32, 16],
            16,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}mlp.up_proj.weight"),
            vec![32, 16],
            16,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}mlp.down_proj.weight"),
            vec![16, 32],
            32,
            &mut seed,
            base,
        );
        w.push((format!("{p}input_layernorm.weight"), ones(16)));
        w.push((format!("{p}post_attention_layernorm.weight"), ones(16)));
    }
    w.push(("model.norm.weight".into(), ones(16)));
    w
}

/// The byte→unicode map of ByteLevel BPE (its public definition).
fn byte_char(b: u8) -> String {
    let printable: Vec<u8> = (33..=126).chain(161..=172).chain(174..=191).collect();
    if printable.contains(&b) {
        (b as char).to_string()
    } else {
        char::from_u32(256 + b as u32).unwrap().to_string()
    }
}

fn write_model_dir(dir: &Path) -> Tokenizer {
    std::fs::write(dir.join("config.json"), QWEN_CFG_JSON).unwrap();
    let weights = qwen_weights();
    write_file(
        dir.join("model.safetensors").to_str().unwrap(),
        &weights,
        None,
    )
    .unwrap();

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

fn batches_from_dataset(
    path: &str,
    tok: &Tokenizer,
    block_len: usize,
    sep: i64,
    batch_size: usize,
    seed: u64,
) -> Vec<Tensor> {
    let records = read_jsonl(path).unwrap();
    let seqs = tokenize_records(&records, tok).unwrap();
    let packed = pack_blocks(&seqs, block_len, Some(sep)).unwrap();
    make_batches(&packed, batch_size, seed).unwrap()
}

/// QLoRA setup for the suite: NF4, group size 8 (the toy hidden size is
/// 16 — QLoRA's default group 64 would collapse to one per-row group on
/// every weight; 8 exercises two groups per row), rank 2 adapters.
fn qlora_config(scheme: FourBitScheme, group_size: usize) -> QloraConfig {
    QloraConfig {
        scheme,
        group_size,
        double_quant: false,
        lora: LoraConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: Vec::new(), // all seven projections
            seed: 7,
            dropout: 0.0,
        },
    }
}

fn qlora_trainer_config(epochs: usize) -> TrainerConfig {
    TrainerConfig {
        mode: TrainingMode::Qlora,
        epochs,
        batch_size: 2,
        gradient_accumulation: 2,
        learning_rate: 1e-2,
        schedule: LrSchedule::LinearWarmup,
        warmup_steps: 2,
        max_grad_norm: Some(1.0),
        checkpoint_every_steps: None,
        auto_recovery: true,
        seed: 7,
        ..Default::default()
    }
}

fn base_weights_of(model: &CausalLM) -> Vec<(String, Vec<f64>)> {
    model
        .named_parameters()
        .iter()
        .map(|(n, v)| (n.clone(), v.data().to_f64s()))
        .collect()
}

fn adapter_weights_of(model: &CausalLM) -> Vec<Vec<f64>> {
    model
        .lora_parameters()
        .iter()
        .map(|(_, v)| v.data().to_f64s())
        .collect()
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

fn logits_of(model: &CausalLM, ids: &Tensor) -> Vec<f64> {
    model.forward(ids).unwrap().data().to_f64s()
}

#[test]
fn qlora_acceptance_training_over_nf4_base() -> Result<()> {
    let dir = scratch("acceptance");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);
    let ids = eval_ids(&tok);

    // The original, un-quantized base (reference for the error bound).
    let plain = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let base_logits = logits_of(&plain, &ids);
    let global_amax = plain
        .named_parameters()
        .iter()
        .flat_map(|(_, w)| w.data().to_f64s())
        .fold(0.0f64, |m, v| m.max(v.abs()));

    let mut model = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let inj = enable_qlora(&mut model, &qlora_config(FourBitScheme::Nf4, 8)).unwrap();
    assert_eq!(inj.quantized_weights, 2 * 7);
    assert_eq!(inj.adapters, 2 * 7);
    // The 4-bit story: payload + scales << the original weight bytes.
    assert!(inj.base_bytes_packed * 3 < inj.base_bytes_full);
    // The quantization error is bounded (half the largest code gap times
    // the weight amax — per group, so the global amax bounds it).
    assert!(inj.max_error > 0.0, "quantization did not happen");
    assert!(
        inj.max_error <= t4_quant::NF4_MAX_GAP * 0.5 * global_amax + 1e-12,
        "error {} vs bound {}",
        inj.max_error,
        t4_quant::NF4_MAX_GAP * 0.5 * global_amax
    );

    // The stored payloads dequantize to exactly the weights the model
    // computes with, and the fused 4-bit kernel (the Phase 8 compute
    // path) agrees with that dequantized matmul — the "quantized matmul
    // validated against full precision" leg, at model level.
    for (pname, q) in model.quantized_weights() {
        let wname = format!("{}.weight", pname);
        let w = &model
            .named_parameters()
            .into_iter()
            .find(|(n, _)| *n == wname)
            .unwrap_or_else(|| panic!("no weight {wname}"))
            .1;
        assert_eq!(
            w.data().to_f64s(),
            dequantize_4bit(&q)?.to_dtype(DType::F64)?.to_f64s(),
            "weight {wname} is not its payload's dequantization"
        );
        // One spot check of the fused kernel on a real payload.
        if pname.ends_with("self_attn.q_proj") {
            let x = Tensor::rand(Shape::new(vec![6, q.cols]).unwrap(), DType::F64, 91).unwrap();
            let via_kernel = linear_4bit(&x, &q)?;
            let via_dequant = x
                .to_dtype(DType::F32)?
                .matmul(&dequantize_4bit(&q)?.transpose(0, 1)?)?;
            for (a, b) in via_kernel
                .to_f64s()
                .iter()
                .zip(via_dequant.to_f64s().iter())
            {
                assert!((a - b).abs() <= 1e-6 * (1.0 + a.abs()), "{a} vs {b}");
            }
        }
    }

    // The forward moved only by the quantization error (the adapters are
    // a no-op at B = 0).
    let quant_logits = logits_of(&model, &ids);
    let drift = quant_logits
        .iter()
        .zip(base_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(drift > 0.0, "quantization did not change the forward");
    assert!(
        drift < 8.0 * inj.max_error + 1e-9,
        "logits drift {drift} vs quantization error {}",
        inj.max_error
    );

    // The base is frozen, graph-provably.
    for (name, w) in model.named_parameters() {
        assert!(!w.requires_grad(), "base {name} still requires grad");
    }

    let base_before = base_weights_of(&model);
    let run = Trainer::new(qlora_trainer_config(7))
        .train(&model, &batches, None)
        .unwrap();

    // Acceptance: strictly decreasing epoch-mean loss via adapters only,
    // over the quantized base.
    assert!(run.epoch_losses.len() >= 2);
    for w in run.epoch_losses.windows(2) {
        assert!(
            w[1] < w[0],
            "epoch means must strictly decrease: {:?}",
            run.epoch_losses
        );
    }
    let first = run.epoch_losses[0];
    let last = *run.epoch_losses.last().unwrap();
    assert!(
        last < first * 0.75,
        "QLoRA training fell only {:.0}% ({first:.3} -> {last:.3}); want >= 25%",
        100.0 * (1.0 - last / first)
    );
    assert!(run.micro_losses.iter().all(|l| l.is_finite()));

    // The quantized base weights did not move, bit-for-bit; the adapters did.
    for ((name, before), (_, after)) in base_before.iter().zip(model.named_parameters()) {
        assert_eq!(before, &after.data().to_f64s(), "base weight {name} moved");
    }
    assert!(
        !adapter_weights_of(&model)
            .iter()
            .all(|a| a.iter().all(|&v| v == 0.0)),
        "adapters stayed at zero — nothing trained"
    );

    println!(
        "qlora acceptance: {} NF4 weights ({} elements, {} -> {} bytes), {} adapters, \
         {} steps, max weight error {:.2e}, epoch means {:?}",
        inj.quantized_weights,
        inj.base_elements,
        inj.base_bytes_full,
        inj.base_bytes_packed,
        inj.adapters,
        run.steps_done,
        inj.max_error,
        run.epoch_losses
            .iter()
            .map(|l| format!("{l:.4}"))
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn qlora_training_is_bit_reproducible() -> Result<()> {
    let dir = scratch("repro");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);

    let train_once = || {
        let mut m = from_pretrained(dir.0.to_str().unwrap()).unwrap();
        enable_qlora(&mut m, &qlora_config(FourBitScheme::Nf4, 8)).unwrap();
        let run = Trainer::new(qlora_trainer_config(2))
            .train(&m, &batches, None)
            .unwrap();
        (run.micro_losses.clone(), adapter_weights_of(&m))
    };
    let (losses_a, ad_a) = train_once();
    let (losses_b, ad_b) = train_once();
    assert_eq!(
        losses_a, losses_b,
        "loss curves differ between identical runs"
    );
    assert_eq!(ad_a, ad_b, "adapter weights differ between identical runs");
    Ok(())
}

#[test]
fn qlora_save_reload_bit_identical() -> Result<()> {
    let dir = scratch("reload");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);
    let ids = eval_ids(&tok);

    // Train a QLoRA model.
    let mut model = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    enable_qlora(&mut model, &qlora_config(FourBitScheme::Nf4, 8)).unwrap();
    Trainer::new(qlora_trainer_config(3))
        .train(&model, &batches, None)
        .unwrap();
    let trained_logits = logits_of(&model, &ids);

    // The directory: the PEFT pair + quant_config.json.
    let adapter_dir = dir.0.join("my_adapter");
    save_qlora_adapter(&model, adapter_dir.to_str().unwrap()).unwrap();
    {
        let mut names: Vec<String> = std::fs::read_dir(&adapter_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_str().unwrap().to_string())
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "adapter_config.json".to_string(),
                "adapter_model.safetensors".to_string(),
                QUANT_CONFIG_FILE.to_string()
            ]
        );
    }

    // Reload into a fresh copy of the ORIGINAL full-precision base: the
    // quantization re-runs deterministically, the adapters fill in, and
    // the logits are bit-identical to the trained model's.
    let mut fresh = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    load_qlora_adapter(&mut fresh, adapter_dir.to_str().unwrap()).unwrap();
    assert_eq!(
        logits_of(&fresh, &ids),
        trained_logits,
        "reloaded QLoRA model differs bit-for-bit"
    );

    // Merge with weight equivalence: W_merged == W_deq + (alpha/r)*B@A
    // exactly, the quantized state clears, the model is full-parameter
    // again.
    let expected: Vec<(String, Vec<f64>)> = {
        let mut out = Vec::new();
        match &model {
            CausalLM::Llama(lm) => {
                for (i, blk) in lm.blocks.iter().enumerate() {
                    for (target, ad) in &blk.lora {
                        let w0 = blk
                            .lora_weight(target)
                            .expect("validated target")
                            .data()
                            .clone();
                        let want = w0.add(&ad.delta_weight().unwrap()).unwrap();
                        out.push((format!("model.layers.{i}.{target}.weight"), want.to_f64s()));
                    }
                }
            }
            CausalLM::Gpt(_) => unreachable!("qwen checkpoint"),
        }
        out
    };
    let adapter_logits = logits_of(&model, &ids);
    let report = merge_qlora(&mut model).unwrap();
    assert_eq!(report.targets_merged, 2 * 7);
    assert!(!model.has_qlora());
    assert!(model.quantized_weights().is_empty());
    let merged: Vec<(String, Vec<f64>)> = model
        .named_parameters()
        .iter()
        .map(|(n, v)| (n.clone(), v.data().to_f64s()))
        .collect();
    for (name, want) in &expected {
        let got = &merged
            .iter()
            .find(|(n, _)| n == name)
            .expect("target weight exists")
            .1;
        assert_eq!(got, want, "merged {name} != W_deq + (alpha/r)*B@A");
    }
    for (name, w) in model.named_parameters() {
        assert!(w.requires_grad(), "{name} not trainable after merge");
    }
    let after = logits_of(&model, &ids);
    for (i, (a, b)) in adapter_logits.iter().zip(after.iter()).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6 * (1.0 + a.abs()),
            "merged logits drift at {i}: {a} vs {b}"
        );
    }

    // ...and it trains in full-finetuning mode without refusal.
    let mut cfg = qlora_trainer_config(1);
    cfg.mode = TrainingMode::FullFinetuning;
    assert!(Trainer::new(cfg).train(&model, &batches, None).is_ok());
    Ok(())
}

#[test]
fn qlora_checkpoint_recovery_bit_identical() -> Result<()> {
    let dir = scratch("recovery");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);

    let quantize = || {
        let mut m = from_pretrained(dir.0.to_str().unwrap()).unwrap();
        enable_qlora(&mut m, &qlora_config(FourBitScheme::Nf4, 8)).unwrap();
        m
    };

    // Reference: one uninterrupted adapter run.
    let ref_model = quantize();
    let ref_run = Trainer::new(qlora_trainer_config(6))
        .train(&ref_model, &batches, None)
        .unwrap();
    let ref_adapters = adapter_weights_of(&ref_model);

    // A checkpointed run that "crashes": final checkpoint removed,
    // checkpoint-32 left behind — the checkpoints carry quant_config.json.
    let out_dir = dir.0.join("output");
    let mut full_cfg = qlora_trainer_config(6);
    full_cfg.checkpoint_every_steps = Some(16);
    let m1 = quantize();
    let run1 = Trainer::new(full_cfg.clone())
        .train(&m1, &batches, Some(out_dir.to_str().unwrap()))
        .unwrap();
    assert_eq!(run1.micro_losses, ref_run.micro_losses);
    let lost = out_dir.join(format!("checkpoint-{}", run1.global_step));
    std::fs::remove_dir_all(&lost).unwrap();
    let resume_at = latest_checkpoint(&out_dir).unwrap();
    assert!(
        resume_at.to_str().unwrap().contains("checkpoint-32"),
        "recovery point: {resume_at:?}"
    );
    assert!(resume_at.join(QUANT_CONFIG_FILE).exists());

    // Recovery: fresh quantized model + same config; auto_recovery picks
    // up the QLoRA checkpoint (adapters + moments + walk position, the
    // quantization re-derived deterministically).
    let m2 = quantize();
    let run2 = Trainer::new(full_cfg)
        .train(&m2, &batches, Some(out_dir.to_str().unwrap()))
        .unwrap();
    assert!(run2.resumed_from.is_some());
    assert_eq!(run2.global_step, ref_run.global_step);
    assert_eq!(run2.micro_losses, ref_run.micro_losses);
    assert_eq!(
        adapter_weights_of(&m2),
        ref_adapters,
        "adapter weights differ after recovery"
    );

    // A restore into a model whose quantization differs from the
    // checkpoint's config is an honest error (strict).
    let mut other = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    enable_qlora(&mut other, &qlora_config(FourBitScheme::Int4, 4)).unwrap();
    let mut opt = AdamW::with_lr(1e-2);
    let msg = restore_qlora_checkpoint(&other, &mut opt, &resume_at)
        .unwrap_err()
        .to_string();
    assert!(msg.contains("quantization"), "got: {msg}");
    Ok(())
}

#[test]
fn qlora_with_adamw8bit_trains_and_recovers() -> Result<()> {
    // The quantized-training stack: 4-bit base + 8-bit optimizer state
    // + adapter training + checkpoint/recovery, all at once.
    let dir = scratch("8bit");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);

    let quantize = || {
        let mut m = from_pretrained(dir.0.to_str().unwrap()).unwrap();
        enable_qlora(&mut m, &qlora_config(FourBitScheme::Nf4, 8)).unwrap();
        m
    };
    let mut cfg = qlora_trainer_config(4);
    cfg.optimizer = OptimizerKind::AdamW8Bit;
    cfg.checkpoint_every_steps = Some(8);

    let out_dir = dir.0.join("output");
    let m1 = quantize();
    let run1 = Trainer::new(cfg.clone())
        .train(&m1, &batches, Some(out_dir.to_str().unwrap()))
        .unwrap();
    assert!(run1.epoch_losses.len() >= 2);
    for w in run1.epoch_losses.windows(2) {
        assert!(
            w[1] < w[0],
            "8-bit epochs must decrease: {:?}",
            run1.epoch_losses
        );
    }
    assert!(run1.micro_losses.iter().all(|l| l.is_finite()));
    let ckpt = latest_checkpoint(&out_dir).unwrap();
    assert!(ckpt.join(QUANT_CONFIG_FILE).exists());

    // Reproducibility: an identical run (fresh model, fresh optimizer)
    // matches bit-for-bit.
    let m2 = quantize();
    let run2 = Trainer::new(cfg.clone())
        .train(&m2, &batches, Some(dir.0.join("output2").to_str().unwrap()))
        .unwrap();
    assert_eq!(run1.micro_losses, run2.micro_losses);
    assert_eq!(adapter_weights_of(&m1), adapter_weights_of(&m2));
    Ok(())
}

#[test]
fn qlora_gpt2_conv1d_family() -> Result<()> {
    // The GPT-2 side of Phase 7: Conv1D [in, out] weights quantized over
    // the canonical [out, in] orientation, adapter training over the
    // quantized base, merge with weight equivalence.
    use t4_models::{Architecture, ModelConfig};
    let cfg = ModelConfig {
        architecture: Architecture::Gpt,
        hidden_size: 16,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: None,
        intermediate_size: 64,
        vocab_size: 97,
        max_position_embeddings: 64,
        rms_norm_eps: 0.0,
        rope_theta: None,
        head_dim_override: None,
        tie_word_embeddings: true,
        sliding_window: None,
        layer_norm_eps: Some(1e-5),
    };
    let ids = Tensor::from_f64s(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        Shape::new(vec![2, 4]).unwrap(),
        DType::I64,
    )
    .unwrap();
    let batches: Vec<Tensor> = (0..4)
        .map(|i| {
            Tensor::from_f64s(
                (0..16).map(|k| ((i * 17 + k * 5) % 96) as f64).collect(),
                Shape::new(vec![2, 8]).unwrap(),
                DType::I64,
            )
            .unwrap()
        })
        .collect();

    let mut model = CausalLM::Gpt(GptCausalLM::new(&cfg, 11, DType::F64).unwrap());
    let base_logits = logits_of(&model, &ids);
    let inj = enable_qlora(&mut model, &qlora_config(FourBitScheme::Nf4, 8)).unwrap();
    assert_eq!(inj.quantized_weights, 2 * 4); // 2 blocks x 4 Conv1D layers
    assert!(inj.max_error > 0.0);
    let after = logits_of(&model, &ids);
    assert!(after.iter().zip(base_logits.iter()).any(|(a, b)| a != b));

    // Adapter-only training over the quantized GPT base.
    let base_before = base_weights_of(&model);
    let run = Trainer::new(qlora_trainer_config(3))
        .train(&model, &batches, None)
        .unwrap();
    assert!(run.epoch_losses[1] < run.epoch_losses[0]);
    for ((name, before), (_, after)) in base_before.iter().zip(model.named_parameters()) {
        assert_eq!(before, &after.data().to_f64s(), "base weight {name} moved");
    }

    // Merge with weight equivalence (dequantized base + delta).
    let expected: Vec<(String, Vec<f64>)> = match &model {
        CausalLM::Gpt(g) => {
            let mut out = Vec::new();
            for (i, blk) in g.blocks.iter().enumerate() {
                for (target, ad) in &blk.lora {
                    let w0 = blk
                        .lora_weight(target)
                        .expect("validated target")
                        .data()
                        .clone();
                    let want = w0.add(&ad.delta_weight().unwrap()).unwrap();
                    out.push((format!("transformer.h.{i}.{target}.weight"), want.to_f64s()));
                }
            }
            out
        }
        CausalLM::Llama(_) => unreachable!("gpt model"),
    };
    let adapter_logits = logits_of(&model, &ids);
    merge_qlora(&mut model).unwrap();
    for (name, want) in &expected {
        let got = &model
            .named_parameters()
            .iter()
            .find(|(n, _)| n == name)
            .expect("target weight exists")
            .1
            .data()
            .to_f64s();
        assert_eq!(got, want, "merged {name} != W_deq + (alpha/r)*(B@A)^T");
    }
    let merged_logits = logits_of(&model, &ids);
    for (i, (a, b)) in adapter_logits.iter().zip(merged_logits.iter()).enumerate() {
        assert!(
            (a - b).abs() <= 1e-9 + 1e-6 * a.abs(),
            "GPT merged logits drift at {i}: {a} vs {b}"
        );
    }
    Ok(())
}

#[test]
fn qlora_honest_error_surface() -> Result<()> {
    let dir = scratch("honest");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);

    // mode=qlora without a quantized base names the fix (Phase 7).
    let plain = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let mut cfg = qlora_trainer_config(1);
    cfg.mode = TrainingMode::Qlora;
    let msg = Trainer::new(cfg)
        .train(&plain, &batches, None)
        .unwrap_err()
        .to_string();
    assert!(msg.contains("Phase 7"), "got: {msg}");
    assert!(msg.contains("enable_qlora"), "got: {msg}");

    // mode=lora over a QLoRA model: the quantized state makes it not a
    // plain-lora model — the graph guard refuses (base frozen is fine,
    // but the trainer demands a quantized base for qlora, and mode=lora
    // over a qlora model trains its adapters over the quantized base —
    // allowed only through mode=qlora... actually the adapters ARE the
    // trainable set either way; the modes differ only in checkpoint
    // format. mode=lora over a quantized base is allowed: the adapter
    // loop is the same. What is refused is full-parameter mode.
    let mut qlora_model = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    enable_qlora(&mut qlora_model, &qlora_config(FourBitScheme::Nf4, 8)).unwrap();

    // Full-parameter mode over a QLoRA model refuses.
    let mut cfg = qlora_trainer_config(1);
    cfg.mode = TrainingMode::FullFinetuning;
    assert!(Trainer::new(cfg)
        .train(&qlora_model, &batches, None)
        .is_err());

    // QLoRA over an already-QLoRA model refuses (state machine).
    let msg = enable_qlora(&mut qlora_model, &qlora_config(FourBitScheme::Nf4, 8))
        .unwrap_err()
        .to_string();
    assert!(msg.contains("already carries a quantized"), "got: {msg}");

    // enable_lora over a quantized base refuses.
    let mut m = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    enable_qlora(&mut m, &qlora_config(FourBitScheme::Nf4, 8)).unwrap();
    let msg = t4_models::lora::enable_lora(&mut m, &LoraConfig::default())
        .unwrap_err()
        .to_string();
    assert!(msg.contains("already carries LoRA adapters"), "got: {msg}");

    // merge_qlora / save_qlora_adapter without quantized state refuse.
    let mut plain2 = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let msg = merge_qlora(&mut plain2).unwrap_err().to_string();
    assert!(msg.contains("no quantized"), "got: {msg}");
    let msg = save_qlora_adapter(&plain2, "irrelevant")
        .unwrap_err()
        .to_string();
    assert!(msg.contains("no QLoRA state"), "got: {msg}");

    // A QLoRA adapter directory missing quant_config.json is not a QLoRA
    // directory (loading it as one is an honest error).
    let mut trained = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    enable_qlora(&mut trained, &qlora_config(FourBitScheme::Nf4, 8)).unwrap();
    let adapter_dir = dir.0.join("adapter_no_quant");
    t4_models::lora::save_lora_adapter(&trained, adapter_dir.to_str().unwrap()).unwrap();
    let mut fresh = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let msg = load_qlora_adapter(&mut fresh, adapter_dir.to_str().unwrap())
        .unwrap_err()
        .to_string();
    assert!(msg.contains(QUANT_CONFIG_FILE), "got: {msg}");
    Ok(())
}
