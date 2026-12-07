//! Integration: the **Phase 5 acceptance** — a real fine-tuning run on a
//! real (loaded) model, through the whole stack:
//!
//! * `t4-data` reads a JSONL dataset, tokenizes it with the Phase 4
//!   ByteLevel-BPE tokenizer, packs it into fixed-length blocks and makes
//!   seeded batches;
//! * `t4-trainer` runs the loop — causal-LM cross-entropy (t4-autograd),
//!   AdamW (t4-optim) under a linear-warmup schedule, gradient
//!   accumulation + clipping — with checkpoints and auto-recovery;
//! * the model is loaded through the public Phase 4 door
//!   (`from_pretrained`, a synthetic Qwen2 checkpoint on disk: GQA, q/k/v
//!   biases, **tied** embeddings — so the dedup'd optimizer path over a
//!   shared embedding/head node is exercised for real).
//!
//! Acceptance (from ROADMAP.md): the loss must **decrease monotonically
//! per epoch** on a real model; checkpoint/recovery must reproduce an
//! uninterrupted run **bit-for-bit**; reruns must be reproducible.

use std::path::{Path, PathBuf};

use t4_core::{DType, Result, Shape};
use t4_data::{make_batches, pack_blocks, read_jsonl, tokenize_records};
use t4_export::safetensors::write_file;
use t4_models::{from_pretrained, CausalLM, Tokenizer};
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
        .join(format!("t4_finetune_{}", std::process::id()))
        .join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    Scratch(dir)
}

fn scaled_rand(dims: Vec<usize>, seed: u64, fan_in: usize) -> Tensor {
    Tensor::rand(Shape::new(dims).unwrap(), DType::F32, seed)
        .unwrap()
        .mul_scalar(1.0 / (fan_in as f64).sqrt())
        .unwrap()
}

fn tiny_rand(n: usize, seed: u64) -> Tensor {
    Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, seed)
        .unwrap()
        .mul_scalar(0.05)
        .unwrap()
}

/// Qwen2-shaped config whose vocab (97) exactly matches the tokenizer's
/// base vocab (95 printable byte-chars + "lo" + "low"): tied embeddings,
/// GQA, q/k/v biases.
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
    let base = 30_000u64;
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
        put_tiny(
            &mut w,
            format!("{p}input_layernorm.weight"),
            16,
            &mut seed,
            base,
        );
        put_tiny(
            &mut w,
            format!("{p}post_attention_layernorm.weight"),
            16,
            &mut seed,
            base,
        );
    }
    put_tiny(&mut w, "model.norm.weight".into(), 16, &mut seed, base);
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

/// Write the model dir (config + weights + tokenizer.json) and return it.
fn write_model_dir(dir: &Path) -> Tokenizer {
    std::fs::write(dir.join("config.json"), QWEN_CFG_JSON).unwrap();
    let weights = qwen_weights();
    write_file(
        dir.join("model.safetensors").to_str().unwrap(),
        &weights,
        None,
    )
    .unwrap();

    // ByteLevel-BPE tokenizer: printable byte-chars + "lo"/"low" merges.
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

/// A JSONL corpus of repetitive tiny English over the tokenizer's vocab.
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

fn weights_of(model: &CausalLM) -> Vec<(String, Vec<f64>)> {
    model
        .named_parameters()
        .iter()
        .map(|(n, v)| (n.clone(), v.data().to_f64s()))
        .collect()
}

/// The full data pipeline: JSONL → tokenize → pack → seeded batches.
fn batches_from_dataset(
    path: &str,
    tok: &Tokenizer,
    block_len: usize,
    sep: i64,
    batch_size: usize,
    seed: u64,
) -> Vec<Tensor> {
    let records = read_jsonl(path).unwrap();
    assert!(!records.is_empty());
    let seqs = tokenize_records(&records, tok).unwrap();
    let packed = pack_blocks(&seqs, block_len, Some(sep)).unwrap();
    assert!(!packed.blocks.is_empty(), "no blocks from the dataset");
    make_batches(&packed, batch_size, seed).unwrap()
}

fn finetune_config(out_epochs: usize) -> TrainerConfig {
    TrainerConfig {
        mode: TrainingMode::FullFinetuning,
        epochs: out_epochs,
        batch_size: 2,
        gradient_accumulation: 2,
        learning_rate: 1e-2,
        schedule: LrSchedule::LinearWarmup,
        warmup_steps: 2,
        max_grad_norm: Some(1.0),
        checkpoint_every_steps: Some(3),
        auto_recovery: true,
        adam_beta1: 0.9,
        adam_beta2: 0.999,
        adam_eps: 1e-8,
        weight_decay: 0.01,
        seed: 7,
        ..Default::default()
    }
}

/// Load the same fresh model twice (identical weights by construction).
fn load_model(dir: &Path) -> CausalLM {
    from_pretrained(dir.to_str().unwrap()).unwrap()
}

#[test]
fn finetune_real_model_monotone_decreasing_loss() -> Result<()> {
    let dir = scratch("acceptance");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);

    // A separator within the vocab: the "Ġ" (space) byte-char token.
    let sep = tok.token_to_id("Ġ").unwrap();
    assert!((sep as usize) < 97);

    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);
    assert!(
        batches.len() >= 4,
        "want several batches, got {}",
        batches.len()
    );
    for t in &batches {
        assert_eq!(t.dims(), vec![2, 16]);
        assert_eq!(t.dtype(), DType::I64);
    }

    let model = load_model(&dir.0);
    let n_params = model.num_parameters();

    let cfg = finetune_config(7);
    let run = Trainer::new(cfg).train(&model, &batches, None)?;

    // The acceptance: monotone decreasing per-epoch mean loss on a real
    // (loaded, tied-embedding, GQA) model, end to end through the stack.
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
    let ln_vocab = (97f64).ln();
    assert!(
        first < ln_vocab,
        "initial loss {first} should sit near ln(vocab)={ln_vocab}"
    );
    assert!(
        last < first * 0.6,
        "loss fell only {:.0}% ({first:.3} -> {last:.3}); want >= 40%",
        100.0 * (1.0 - last / first)
    );
    assert!(run.micro_losses.iter().all(|l| l.is_finite()));

    println!(
        "finetune acceptance: {n_params} named params, {} micro-batches, {} optimizer steps",
        run.micro_losses.len(),
        run.steps_done
    );
    println!(
        "  epoch means: {:?}",
        run.epoch_losses
            .iter()
            .map(|l| format!("{l:.4}"))
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn finetune_is_bit_reproducible() -> Result<()> {
    let dir = scratch("repro");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);

    let train_once = || {
        let model = load_model(&dir.0);
        let run = Trainer::new(finetune_config(2))
            .train(&model, &batches, None)
            .unwrap();
        (run.micro_losses.clone(), weights_of(&model))
    };
    let (losses_a, weights_a) = train_once();
    let (losses_b, weights_b) = train_once();
    assert_eq!(
        losses_a, losses_b,
        "loss curves differ between identical runs"
    );
    for ((n, a), (_, b)) in weights_a.iter().zip(&weights_b) {
        assert_eq!(a, b, "weight {n} differs between identical runs");
    }
    println!(
        "reproducibility: two identical runs, {} losses bit-equal, all weights bit-equal",
        losses_a.len()
    );
    Ok(())
}

#[test]
fn checkpoint_recovery_matches_uninterrupted_run() -> Result<()> {
    let dir = scratch("recovery");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);

    // Reference: one uninterrupted run (no out_dir).
    let ref_model = load_model(&dir.0);
    let ref_run = Trainer::new(finetune_config(6))
        .train(&ref_model, &batches, None)
        .unwrap();
    let ref_weights = weights_of(&ref_model);

    // A full run that checkpoints every 16 steps; the final checkpoint is
    // then "lost to the crash" (removed), leaving checkpoint-32 as the
    // last state on disk — exactly what a process dying two-thirds of the
    // way through would leave behind.
    let out_dir = dir.0.join("output");
    let mut full_cfg = finetune_config(6);
    full_cfg.checkpoint_every_steps = Some(16);
    let m1 = load_model(&dir.0);
    let run1 = Trainer::new(full_cfg)
        .train(&m1, &batches, Some(out_dir.to_str().unwrap()))
        .unwrap();
    assert_eq!(run1.global_step, ref_run.global_step);
    // Checkpointing itself must not perturb training: the checkpointed
    // full run's curve is bit-identical to the checkpoint-free reference.
    assert_eq!(run1.micro_losses, ref_run.micro_losses);
    let lost = out_dir.join(format!("checkpoint-{}", run1.global_step));
    std::fs::remove_dir_all(&lost).unwrap();
    let resume_at = t4_trainer::latest_checkpoint(&out_dir).unwrap();
    assert!(
        resume_at.to_str().unwrap().contains("checkpoint-32"),
        "recovery point: {:?}",
        resume_at
    );

    // Recovery: a *fresh* model + the same config; auto_recovery picks up
    // the latest checkpoint (weights + AdamW moments + walk position).
    let m2 = load_model(&dir.0);
    let run2 = Trainer::new(finetune_config(6))
        .train(&m2, &batches, Some(out_dir.to_str().unwrap()))
        .unwrap();
    assert!(run2.resumed_from.is_some());
    assert_eq!(run2.global_step, ref_run.global_step);
    // The whole curve — pre-resume micros included — is bit-identical to
    // the uninterrupted run, and so are the final weights.
    assert_eq!(run2.micro_losses, ref_run.micro_losses);
    for ((n, a), (_, b)) in ref_weights.iter().zip(weights_of(&m2)) {
        assert_eq!(a, &b, "weight {n} differs after recovery");
    }
    println!(
        "recovery: crash before step {} of {}, resumed from step 32, final curve + weights bit-identical",
        ref_run.global_step, ref_run.global_step
    );
    Ok(())
}

#[test]
fn honest_error_surface() {
    let dir = scratch("honest");
    let tok = write_model_dir(&dir.0);
    let ds_path = write_dataset(&dir.0);
    let sep = tok.token_to_id("Ġ").unwrap();
    let batches = batches_from_dataset(&ds_path, &tok, 16, sep, 2, 7);
    let model = load_model(&dir.0);

    // LoRA mode without injected adapters names the Phase 6 fix (the
    // adapter suite itself lives in tests/integration/lora.rs); QLoRA
    // names enable_qlora (Phase 7) — QLoRA is implemented; this model
    // simply carries no quantized base.
    let mut cfg = finetune_config(1);
    cfg.mode = TrainingMode::Lora;
    let msg = Trainer::new(cfg)
        .train(&model, &batches, None)
        .unwrap_err()
        .to_string();
    assert!(msg.contains("Phase 6"), "got: {msg}");
    assert!(msg.contains("enable_lora"), "got: {msg}");
    // QLoRA -> Phase 7.
    let mut cfg = finetune_config(1);
    cfg.mode = TrainingMode::Qlora;
    assert!(Trainer::new(cfg)
        .train(&model, &batches, None)
        .unwrap_err()
        .to_string()
        .contains("Phase 7"));
    // Bad config rejects before any training.
    let mut cfg = finetune_config(1);
    cfg.learning_rate = 0.0;
    assert!(Trainer::new(cfg).train(&model, &batches, None).is_err());
}
