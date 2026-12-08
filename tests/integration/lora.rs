//! Integration: the **Phase 6 acceptance** — LoRA, end to end, on a real
//! (loaded) model:
//!
//! * `t4-models::lora::enable_lora` injects adapters into the q/k/v/o and
//!   gate/up/down projections of a synthetic Qwen2 checkpoint (F64, GQA,
//!   q/k/v biases, tied embeddings) and freezes the whole base;
//! * `t4-trainer` (`mode = Lora`) trains **adapters only** — the base
//!   weights are provably bit-untouched;
//! * `save_lora_adapter` / `load_lora_adapter` round-trip the adapter
//!   directory into a fresh copy of the base — bit-identical logits;
//! * `merge_lora` folds `W ← W + (α/r)·B·A` back — **weight equivalence**
//!   (the merged weight equals `W + delta` exactly) and logits equivalence
//!   against the adapter model;
//! * checkpoints + auto-recovery work in LoRA mode exactly like full
//!   fine-tuning (bit-identical resume).
//!
//! Acceptance (from ROADMAP.md): LoRA injection into linear layers,
//! adapter-only training, serialization and reload, and merging with
//! weight-equivalence checks.

use std::path::{Path, PathBuf};

use t4_core::{DType, Result, Shape};
use t4_data::{make_batches, pack_blocks, read_jsonl, tokenize_records};
use t4_export::safetensors::write_file;
use t4_models::lora::{enable_lora, load_lora_adapter, merge_lora, save_lora_adapter, LoraConfig};
use t4_models::{from_pretrained, CausalLM, GptCausalLM, Tokenizer};
use t4_tensor::Tensor;
use t4_trainer::{LrSchedule, Trainer, TrainerConfig, TrainingMode};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    let dir = std::env::temp_dir()
        .join(format!("t4_lora_{}", std::process::id()))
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

/// Unit norm gains — real Llama-family checkpoints ship `~1.0` RMSNorm
/// weights (the Phase 5 suite's 0.05-scale norms are fine for full
/// fine-tuning, which retrains them; a *frozen* base needs sane gains).
fn ones(n: usize) -> Tensor {
    Tensor::ones(Shape::new(vec![n]).unwrap(), DType::F64).unwrap()
}

/// Qwen2-shaped config, F64 checkpoint (the same shape as the Phase 5
/// suite's synthetic model).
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

fn put_ones(w: &mut Vec<(String, Tensor)>, name: String, n: usize) {
    w.push((name, ones(n)));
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
        put_ones(&mut w, format!("{p}input_layernorm.weight"), 16);
        put_ones(&mut w, format!("{p}post_attention_layernorm.weight"), 16);
    }
    put_ones(&mut w, "model.norm.weight".into(), 16);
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

fn lora_trainer_config(epochs: usize) -> TrainerConfig {
    TrainerConfig {
        mode: TrainingMode::Lora,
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

/// LoRA setup for the integration suite: rank 2 keeps the adapter count a
/// small fraction of this toy model's base (hidden = 16 — rank 8 would be
/// half the width; on real checkpoints 8–64 is typical).
fn lora_config() -> LoraConfig {
    LoraConfig {
        rank: 2,
        alpha: 4.0,
        target_modules: Vec::new(), // all seven projections
        seed: 7,
        dropout: 0.0,
    }
}

/// The acceptance run's LoRA: the classic rank 8 / alpha 16. On this toy
/// (hidden = 16) rank 8 is half the width, so the adapter count is *not*
/// tiny here — the ratio property is asserted in the t4-models unit suite;
/// this test asserts the exact count instead.
fn lora_acceptance_config() -> LoraConfig {
    LoraConfig {
        rank: 8,
        alpha: 16.0,
        target_modules: Vec::new(),
        seed: 7,
        dropout: 0.0,
    }
}

#[test]
fn lora_acceptance_adapter_only_training() -> Result<()> {
    let dir = scratch("acceptance");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);

    // Injection is a no-op on the forward (B starts at zero).
    let ids = eval_ids(&tok);
    let base_logits = {
        let plain = from_pretrained(dir.0.to_str().unwrap()).unwrap();
        logits_of(&plain, &ids)
    };
    let mut model = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let inj = enable_lora(&mut model, &lora_acceptance_config()).unwrap();
    assert_eq!(inj.adapters, 2 * 7); // 2 layers x 7 projections
                                     // Exact adapter footprint: A + B over the 7 targets of 2 blocks
                                     // (r=8: per block 256 + 192 + 192 + 256 + 384 + 384 + 384 = 2048).
    assert_eq!(inj.adapter_parameters, 2 * 2048);
    assert_eq!(
        logits_of(&model, &ids),
        base_logits,
        "injection changed logits"
    );

    // The base is frozen, graph-provably.
    for (name, w) in model.named_parameters() {
        assert!(!w.requires_grad(), "base {name} still requires grad");
    }

    let base_before = base_weights_of(&model);
    let run = Trainer::new(lora_trainer_config(7))
        .train(&model, &batches, None)
        .unwrap();

    // Acceptance: strictly decreasing epoch-mean loss via adapters only.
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
        "adapter training fell only {:.0}% ({first:.3} -> {last:.3}); want >= 25%",
        100.0 * (1.0 - last / first)
    );
    assert!(run.micro_losses.iter().all(|l| l.is_finite()));

    // The base weights did not move, bit-for-bit; the adapters did.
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
        "lora acceptance: {} adapters ({} params of {} base), {} steps, epoch means {:?}",
        inj.adapters,
        inj.adapter_parameters,
        model.num_parameters(),
        run.steps_done,
        run.epoch_losses
            .iter()
            .map(|l| format!("{l:.4}"))
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn lora_training_is_bit_reproducible() -> Result<()> {
    let dir = scratch("repro");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);

    let train_once = || {
        let mut m = from_pretrained(dir.0.to_str().unwrap()).unwrap();
        enable_lora(&mut m, &lora_config()).unwrap();
        let run = Trainer::new(lora_trainer_config(2))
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
fn lora_save_reload_and_merge_equivalence() -> Result<()> {
    let dir = scratch("reload_merge");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);
    let ids = eval_ids(&tok);

    // Train an adapter.
    let mut model = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    enable_lora(&mut model, &lora_config()).unwrap();
    Trainer::new(lora_trainer_config(3))
        .train(&model, &batches, None)
        .unwrap();
    let trained_logits = logits_of(&model, &ids);

    // ---- serialization + reload into a fresh copy of the base ----
    let adapter_dir = dir.0.join("my_adapter");
    save_lora_adapter(&model, adapter_dir.to_str().unwrap()).unwrap();
    // The adapter directory carries only the trainable tensors (+ config).
    {
        let entries = std::fs::read_dir(&adapter_dir).unwrap().count();
        assert_eq!(
            entries, 2,
            "adapter_model.safetensors + adapter_config.json"
        );
    }
    let mut fresh = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    load_lora_adapter(&mut fresh, adapter_dir.to_str().unwrap()).unwrap();
    assert_eq!(
        logits_of(&fresh, &ids),
        trained_logits,
        "reloaded adapter model differs bit-for-bit"
    );

    // ---- merge with weight-equivalence checks ----
    // Snapshot W0 + delta per target, then verify W_merged == W0 + (α/r)·B·A
    // exactly, and the merged model's logits match the adapter model's.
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
    let report = merge_lora(&mut model).unwrap();
    assert_eq!(report.targets_merged, 2 * 7);
    assert!(model.lora_parameters().is_empty());
    assert!(!model.has_lora());

    // Weight equivalence, bit-exact.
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
        assert_eq!(got, want, "merged {name} != W0 + (alpha/r)*B@A");
    }

    // Logits equivalence: adapter forward == merged forward. The loaded
    // model's compute dtype is F32 (the loader's documented policy): the
    // two paths round at different points (`x·Wᵀ + x·Δᵀ` vs `x·(W+Δ)ᵀ`),
    // so the drift is *absolute* F32-ULP noise on the O(1) intermediates
    // — a few 1e-7s even where the final logit is small. The *weight*
    // equivalence above is bit-exact; this is the forward-expression of
    // the same weights within F32 rounding.
    let after = logits_of(&model, &ids);
    for (i, (a, b)) in adapter_logits.iter().zip(after.iter()).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6 * (1.0 + a.abs()),
            "merged logits drift at {i}: {a} vs {b}"
        );
    }

    // The merged model is a plain full-parameter model again.
    for (name, w) in model.named_parameters() {
        assert!(w.requires_grad(), "{name} not trainable after merge");
    }
    // ...and it trains in full-finetuning mode without refusal.
    let mut cfg = lora_trainer_config(1);
    cfg.mode = TrainingMode::FullFinetuning;
    assert!(Trainer::new(cfg).train(&model, &batches, None).is_ok());
    Ok(())
}

#[test]
fn lora_checkpoint_recovery_bit_identical() -> Result<()> {
    let dir = scratch("recovery");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);

    let inject = || {
        let mut m = from_pretrained(dir.0.to_str().unwrap()).unwrap();
        enable_lora(&mut m, &lora_config()).unwrap();
        m
    };

    // Reference: one uninterrupted adapter run.
    let ref_model = inject();
    let ref_run = Trainer::new(lora_trainer_config(6))
        .train(&ref_model, &batches, None)
        .unwrap();
    let ref_adapters = adapter_weights_of(&ref_model);

    // A checkpointed run that "crashes": final checkpoint removed,
    // checkpoint-32 left behind.
    let out_dir = dir.0.join("output");
    let mut full_cfg = lora_trainer_config(6);
    full_cfg.checkpoint_every_steps = Some(16);
    let m1 = inject();
    let run1 = Trainer::new(full_cfg.clone())
        .train(&m1, &batches, Some(out_dir.to_str().unwrap()))
        .unwrap();
    assert_eq!(run1.micro_losses, ref_run.micro_losses);
    let lost = out_dir.join(format!("checkpoint-{}", run1.global_step));
    std::fs::remove_dir_all(&lost).unwrap();
    let resume_at = t4_trainer::latest_checkpoint(&out_dir).unwrap();
    assert!(
        resume_at.to_str().unwrap().contains("checkpoint-32"),
        "recovery point: {resume_at:?}"
    );

    // Recovery: fresh injected model + same config; auto_recovery picks up
    // the adapter checkpoint (weights + moments + walk position).
    let m2 = inject();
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
    // The base never moved in any of these runs.
    let plain = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let ref_base = base_weights_of(&plain);
    for ((name, a), (_, b)) in ref_base.iter().zip(m2.named_parameters()) {
        assert_eq!(a, &b.data().to_f64s(), "base weight {name} moved");
    }
    println!(
        "lora recovery: crash before step {} of {}, resumed from step 32, \
         curve + adapter weights bit-identical",
        ref_run.global_step, ref_run.global_step
    );
    Ok(())
}

#[test]
fn lora_gpt2_conv1d_family() -> Result<()> {
    // The GPT-2 side of Phase 6: Conv1D [in, out] orientation, fused
    // c_attn, Conv1D-shaped merge (delta transposed onto the base layout).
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
    let inj = enable_lora(&mut model, &lora_config()).unwrap();
    assert_eq!(inj.adapters, 2 * 4); // 2 blocks x 4 Conv1D layers
    assert_eq!(
        logits_of(&model, &ids),
        base_logits,
        "injection changed logits"
    );

    // Adapter-only training on the GPT family.
    let base_before = base_weights_of(&model);
    let run = Trainer::new(lora_trainer_config(3))
        .train(&model, &batches, None)
        .unwrap();
    assert!(run.epoch_losses[1] < run.epoch_losses[0]);
    for ((name, before), (_, after)) in base_before.iter().zip(model.named_parameters()) {
        assert_eq!(before, &after.data().to_f64s(), "base weight {name} moved");
    }

    // Merge with weight equivalence (transposed delta onto [in, out]).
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
    merge_lora(&mut model).unwrap();
    for (name, want) in &expected {
        let got = &model
            .named_parameters()
            .iter()
            .find(|(n, _)| n == name)
            .expect("target weight exists")
            .1
            .data()
            .to_f64s();
        assert_eq!(got, want, "merged {name} != W0 + (alpha/r)*(B@A)^T");
    }
    // F64 model: pure associativity noise, ~1e-9 (weight equality above is
    // bit-exact).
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
fn lora_honest_error_surface() -> Result<()> {
    let dir = scratch("honest");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);

    // mode=lora without adapters names the fix (Phase 6).
    let plain = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let mut cfg = lora_trainer_config(1);
    cfg.mode = TrainingMode::Lora;
    let msg = Trainer::new(cfg)
        .train(&plain, &batches, None)
        .unwrap_err()
        .to_string();
    assert!(msg.contains("Phase 6"), "got: {msg}");
    assert!(msg.contains("enable_lora"), "got: {msg}");

    // QLoRA without a quantized base names enable_qlora (Phase 7).
    let mut cfg = lora_trainer_config(1);
    cfg.mode = TrainingMode::Qlora;
    assert!(Trainer::new(cfg)
        .train(&plain, &batches, None)
        .unwrap_err()
        .to_string()
        .contains("Phase 7"));

    // Full mode over an injected model refuses.
    let mut injected = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    enable_lora(&mut injected, &lora_config()).unwrap();
    let mut cfg = lora_trainer_config(1);
    cfg.mode = TrainingMode::FullFinetuning;
    assert!(Trainer::new(cfg).train(&injected, &batches, None).is_err());

    // Unknown target lists the valid ones.
    let mut m = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let bad = LoraConfig {
        target_modules: vec!["self_attn.q_proj".into(), "mlp.w_proj".into()],
        ..lora_config()
    };
    let msg = enable_lora(&mut m, &bad).unwrap_err().to_string();
    assert!(msg.contains("mlp.w_proj"), "got: {msg}");
    assert!(msg.contains("self_attn.k_proj"), "got: {msg}");

    // Double injection, merge/save without adapters — all honest errors.
    // The bad-config attempt above left `m` un-injected, so a valid
    // injection succeeds once, and the *second* one refuses.
    enable_lora(&mut m, &lora_config()).unwrap();
    let msg = enable_lora(&mut m, &lora_config()).unwrap_err().to_string();
    assert!(msg.contains("already carries"), "got: {msg}");
    // merge/save without adapters: an un-injected model refuses.
    let mut plain2 = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let msg = merge_lora(&mut plain2).unwrap_err().to_string();
    assert!(msg.contains("no LoRA adapters"), "got: {msg}");
    let msg = save_lora_adapter(&plain2, "irrelevant")
        .unwrap_err()
        .to_string();
    assert!(msg.contains("no LoRA adapters"), "got: {msg}");
    Ok(())
}
