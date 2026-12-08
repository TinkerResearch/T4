//! Phase 7 demo: QLoRA end to end.
//!
//! Builds a tiny synthetic Hugging Face–format checkpoint + tokenizer
//! (Qwen2-shaped: GQA, q/k/v biases, tied embeddings) and a JSONL dataset,
//! then runs the **whole Phase 7 stack**:
//!
//! 1. `t4-models::qlora::enable_qlora` — quantize all seven projections
//!    per block to group-wise **NF4** (the packed payload + the dequantized
//!    weight Var), freeze the entire base, inject the LoRA adapters;
//! 2. `t4-trainer` (`mode = Qlora`) — adapter-only training over the
//!    quantized base (the dequantized base weights proven bit-untouched);
//! 3. `save_qlora_adapter` / `load_qlora_adapter` — the adapter directory
//!    (PEFT files + `quant_config.json`), reloaded into a fresh copy of the
//!    original base — bit-identical logits;
//! 4. `merge_qlora` — fold the deltas into the dequantized base
//!    (`W ← W_deq + (α/r)·B·A`, exact) and clear the quantized state;
//! 5. checkpoint + simulated crash + `auto_recovery` resume in QLoRA mode
//!    (bit-identical, like Phase 5/6 — including through the 8-bit AdamW
//!    optimizer);
//! 6. the honest error surface (QLoRA without a quantized base,
//!    full-parameter mode over a QLoRA model, double-quantization).
//!
//! Run: `cargo run -p t4-examples --bin qlora_finetune`

use t4_core::{DType, Error, Result, Shape};
use t4_data::{make_batches, pack_blocks, read_jsonl, tokenize_records};
use t4_export::safetensors::write_file;
use t4_models::lora::LoraConfig;
use t4_models::qlora::{
    enable_qlora, load_qlora_adapter, merge_qlora, save_qlora_adapter, QloraConfig,
};
use t4_models::{from_pretrained, CausalLM, Tokenizer};
use t4_quant::FourBitScheme;
use t4_tensor::Tensor;
use t4_trainer::{
    latest_checkpoint, LrSchedule, OptimizerKind, Trainer, TrainerConfig, TrainingMode, TrainingRun,
};

const CFG_JSON: &str = r#"{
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

fn scaled_rand(dims: Vec<usize>, seed: u64, fan_in: usize) -> Result<Tensor> {
    Tensor::rand(Shape::new(dims)?, DType::F32, seed)?.mul_scalar(1.0 / (fan_in as f64).sqrt())
}

fn tiny_rand(n: usize, seed: u64) -> Result<Tensor> {
    Tensor::rand(Shape::new(vec![n])?, DType::F32, seed)?.mul_scalar(0.05)
}

fn put_scaled(
    w: &mut Vec<(String, Tensor)>,
    name: String,
    dims: Vec<usize>,
    fan_in: usize,
    seed: &mut u64,
) -> Result<()> {
    *seed += 1;
    w.push((name, scaled_rand(dims, 40_100 + *seed, fan_in)?));
    Ok(())
}

fn put_tiny(w: &mut Vec<(String, Tensor)>, name: String, n: usize, seed: &mut u64) -> Result<()> {
    *seed += 1;
    w.push((name, tiny_rand(n, 40_100 + *seed)?));
    Ok(())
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

/// QLoRA setup: NF4, group size 8 (two groups per 16-wide row), rank 2
/// adapters (the toy hidden size is 16 — real checkpoints ship group 64
/// and rank 8-64).
fn qlora_config() -> QloraConfig {
    QloraConfig {
        scheme: FourBitScheme::Nf4,
        group_size: 8,
        // Phase 8: double-quantize the per-group F32 scales (INT8 codes +
        // one scale-of-scales) — the QLoRA paper's DQ.
        double_quant: true,
        lora: LoraConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: Vec::new(), // all linear projections
            seed: 7,
            dropout: 0.0,
        },
    }
}

fn trainer_config(epochs: usize) -> TrainerConfig {
    TrainerConfig {
        mode: TrainingMode::Qlora,
        epochs,
        batch_size: 2,
        gradient_accumulation: 2,
        learning_rate: 1e-2,
        schedule: LrSchedule::LinearWarmup,
        warmup_steps: 2,
        max_grad_norm: Some(1.0),
        ..Default::default()
    }
}

fn base_snapshot(model: &CausalLM) -> Vec<(String, Vec<f64>)> {
    model
        .named_parameters()
        .iter()
        .map(|(n, w)| (n.clone(), w.data().to_f64s()))
        .collect()
}

fn eval_logits(model: &CausalLM, ids: &Tensor) -> Vec<f64> {
    model.forward(ids).unwrap().data().to_f64s()
}

fn print_run(label: &str, run: &TrainingRun) {
    let curve: Vec<String> = run.epoch_losses.iter().map(|l| format!("{l:.4}")).collect();
    println!(
        "{label}: {} optimizer steps, {} micro-batches, epoch mean losses {}",
        run.steps_done,
        run.micro_losses.len(),
        curve.join(" -> ")
    );
}

fn main() -> Result<()> {
    println!("== T4 QLoRA demo (Phase 7) ==");
    let dir = std::env::temp_dir().join(format!("t4_qlora_demo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| Error::Io(format!("{e}")))?;

    // ---- 1. synthesize the model dir (config + weights + tokenizer) ---------
    std::fs::write(dir.join("config.json"), CFG_JSON).map_err(|e| Error::Io(format!("{e}")))?;
    let mut seed = 0u64;
    let mut w: Vec<(String, Tensor)> = Vec::new();
    put_scaled(
        &mut w,
        "model.embed_tokens.weight".into(),
        vec![97, 16],
        16,
        &mut seed,
    )?;
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        put_scaled(
            &mut w,
            format!("{p}self_attn.q_proj.weight"),
            vec![16, 16],
            16,
            &mut seed,
        )?;
        put_scaled(
            &mut w,
            format!("{p}self_attn.k_proj.weight"),
            vec![8, 16],
            16,
            &mut seed,
        )?;
        put_scaled(
            &mut w,
            format!("{p}self_attn.v_proj.weight"),
            vec![8, 16],
            16,
            &mut seed,
        )?;
        put_scaled(
            &mut w,
            format!("{p}self_attn.o_proj.weight"),
            vec![16, 16],
            16,
            &mut seed,
        )?;
        put_tiny(&mut w, format!("{p}self_attn.q_proj.bias"), 16, &mut seed)?;
        put_tiny(&mut w, format!("{p}self_attn.k_proj.bias"), 8, &mut seed)?;
        put_tiny(&mut w, format!("{p}self_attn.v_proj.bias"), 8, &mut seed)?;
        put_scaled(
            &mut w,
            format!("{p}mlp.gate_proj.weight"),
            vec![32, 16],
            16,
            &mut seed,
        )?;
        put_scaled(
            &mut w,
            format!("{p}mlp.up_proj.weight"),
            vec![32, 16],
            16,
            &mut seed,
        )?;
        put_scaled(
            &mut w,
            format!("{p}mlp.down_proj.weight"),
            vec![16, 32],
            32,
            &mut seed,
        )?;
        w.push((
            format!("{p}input_layernorm.weight"),
            Tensor::ones(Shape::new(vec![16])?, DType::F32)?,
        ));
        w.push((
            format!("{p}post_attention_layernorm.weight"),
            Tensor::ones(Shape::new(vec![16])?, DType::F32)?,
        ));
    }
    w.push((
        "model.norm.weight".into(),
        Tensor::ones(Shape::new(vec![16])?, DType::F32)?,
    ));
    write_file(dir.join("model.safetensors").to_str().unwrap(), &w, None)?;

    let mut vocab: Vec<String> = (b' '..b'~' + 1).map(byte_char).collect();
    vocab.push("lo".into());
    vocab.push("low".into());
    let vocab_json: String = vocab
        .iter()
        .enumerate()
        .map(|(i, t)| format!("{}: {}", serde_json::json!(t), i))
        .collect::<Vec<_>>()
        .join(", ");
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{
  "version": "1.0",
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
  "decoder": {{"type": "ByteLevel"}},
  "model": {{
    "type": "BPE",
    "vocab": {{ {vocab_json} }},
    "merges": ["l o", "lo w"]
  }}
}}"#
        ),
    )
    .map_err(|e| Error::Io(format!("{e}")))?;

    // ---- 2. the dataset + data pipeline --------------------------------------
    let texts = ["low lo w", "lo w", "low w", "lo lo w", "w lo w"];
    let mut body = String::new();
    for _ in 0..24 {
        for t in texts {
            body.push_str(&format!("{{\"text\": \"{t}\"}}\n"));
        }
    }
    let ds_path = dir.join("dataset.jsonl");
    std::fs::write(&ds_path, body).map_err(|e| Error::Io(format!("{e}")))?;
    let tok = Tokenizer::from_file(dir.join("tokenizer.json").to_str().unwrap())?;
    let records = read_jsonl(ds_path.to_str().unwrap())?;
    let seqs = tokenize_records(&records, &tok)?;
    let sep = tok.token_to_id("Ġ").unwrap();
    let packed = pack_blocks(&seqs, 16, Some(sep))?;
    let batches = make_batches(&packed, 2, 7)?;
    println!(
        "dataset: {} records -> {} blocks of 16 -> {} batches of [2, 16]",
        records.len(),
        packed.blocks.len(),
        batches.len()
    );

    let eval_ids = {
        let ids = tok.encode("low lo w")?;
        Tensor::from_f64s(
            ids.iter().map(|&i| i as f64).collect(),
            Shape::new(vec![1, ids.len()])?,
            DType::I64,
        )?
    };

    // ---- 3. quantize the base + inject the adapters ---------------------------
    let mut model = from_pretrained(dir.to_str().unwrap())?;
    let base_params = model.num_parameters();
    let base_logits = eval_logits(&model, &eval_ids);

    let inj = enable_qlora(&mut model, &qlora_config())?;
    println!(
        "\nquantized {} weights ({} elements: {} -> {} bytes, {:.1}x) to NF4 group-8; \
         injected {} adapters ({} elements vs {} base parameters); base frozen; B = 0",
        inj.quantized_weights,
        inj.base_elements,
        inj.base_bytes_full,
        inj.base_bytes_packed,
        inj.base_bytes_full as f64 / inj.base_bytes_packed as f64,
        inj.adapters,
        inj.adapter_parameters,
        base_params
    );
    println!("max weight quantization error: {:.2e}", inj.max_error);

    // The quantization changed the forward by (at most) that error; the
    // adapters are a no-op while B = 0.
    let quant_logits = eval_logits(&model, &eval_ids);
    let drift = quant_logits
        .iter()
        .zip(base_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    println!("logits moved by the quantization: max drift {drift:.2e}");
    assert!(drift > 0.0);

    let base_before = base_snapshot(&model);
    let run = Trainer::new(trainer_config(5)).train(&model, &batches, None)?;
    print_run("adapter run over the NF4 base", &run);

    // The quantized base provably did not move.
    for ((name, before), (_, after)) in base_before.iter().zip(model.named_parameters()) {
        assert_eq!(before, &after.data().to_f64s(), "base weight {name} moved");
    }
    println!("quantized base weights: bit-identical after adapter training");

    // ---- 4. save / reload the adapter -----------------------------------------
    let adapter_dir = dir.join("my_adapter");
    save_qlora_adapter(&model, adapter_dir.to_str().unwrap())?;
    let files: Vec<String> = std::fs::read_dir(&adapter_dir)
        .map_err(|e| Error::Io(format!("{e}")))?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_str().unwrap().to_string())
        .collect();
    println!(
        "\nadapter directory: {} ({:?}) — the base never leaves the original checkpoint; \
         the quantization re-runs deterministically on reload",
        adapter_dir.display(),
        files
    );

    let mut fresh = from_pretrained(dir.to_str().unwrap())?;
    load_qlora_adapter(&mut fresh, adapter_dir.to_str().unwrap())?;
    assert_eq!(
        eval_logits(&fresh, &eval_ids),
        eval_logits(&model, &eval_ids)
    );
    println!("reload into a fresh base: logits bit-identical to the trained model");

    // ---- 5. merge and verify equivalence -------------------------------------
    let trained_logits = eval_logits(&model, &eval_ids);
    let report = merge_qlora(&mut model)?;
    println!(
        "\nmerged {} adapters back into the dequantized base; quantized state cleared",
        report.targets_merged
    );
    let merged_logits = eval_logits(&model, &eval_ids);
    let max_drift = trained_logits
        .iter()
        .zip(merged_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    println!(
        "merged model logits: max drift {max_drift:.2e} vs the adapter model (F32 rounding; \
         the weight arithmetic W <- W_deq + (alpha/r)BA is exact)",
    );
    assert!(max_drift < 1e-5 * (1.0 + trained_logits.iter().fold(0.0f64, |m, v| m.max(v.abs()))));

    // ---- 6. checkpoint + simulated crash + auto-recovery (QLoRA mode) --------
    // The crash/recovery story also runs the 8-bit AdamW — the full
    // quantized-training stack: 4-bit base + 8-bit optimizer state.
    let out_dir = dir.join("output");
    {
        let mut crash_cfg = trainer_config(4);
        crash_cfg.checkpoint_every_steps = Some(8);
        crash_cfg.optimizer = OptimizerKind::AdamW8Bit;
        let m2 = {
            let mut m = from_pretrained(dir.to_str().unwrap())?;
            enable_qlora(&mut m, &qlora_config())?;
            m
        };
        let r2 = Trainer::new(crash_cfg.clone()).train(
            &m2,
            &batches,
            Some(out_dir.to_str().unwrap()),
        )?;
        let lost = out_dir.join(format!("checkpoint-{}", r2.global_step));
        std::fs::remove_dir_all(&lost).map_err(|e| Error::Io(format!("{e}")))?;
        let at = latest_checkpoint(&out_dir).unwrap();
        println!(
            "\nsimulated crash: latest surviving QLoRA checkpoint = {} (adapter + optimizer \
             + quant_config.json)",
            at.file_name().unwrap().to_str().unwrap()
        );

        let m3 = {
            let mut m = from_pretrained(dir.to_str().unwrap())?;
            enable_qlora(&mut m, &qlora_config())?;
            m
        };
        let recovered =
            Trainer::new(crash_cfg).train(&m3, &batches, Some(out_dir.to_str().unwrap()))?;
        assert!(recovered.resumed_from.is_some());
        assert_eq!(recovered.global_step, r2.global_step);
        assert_eq!(recovered.micro_losses, r2.micro_losses);
        print_run(
            "recovered run (8-bit AdamW, curve bit-identical)",
            &recovered,
        );
    }

    // ---- 7. the honest error surface -------------------------------------------
    let plain = from_pretrained(dir.to_str().unwrap())?;
    let mut cfg = trainer_config(1);
    cfg.mode = TrainingMode::Qlora;
    let err = Trainer::new(cfg).train(&plain, &batches, None).unwrap_err();
    println!("\nQLoRA mode, no quantized base -> {err}");
    let mut m = from_pretrained(dir.to_str().unwrap())?;
    enable_qlora(&mut m, &qlora_config())?;
    let err = enable_qlora(&mut m, &qlora_config()).unwrap_err();
    println!("double quantization          -> {err}");
    let mut cfg = trainer_config(1);
    cfg.mode = TrainingMode::FullFinetuning;
    let err = Trainer::new(cfg).train(&m, &batches, None).unwrap_err();
    println!("full mode + QLoRA model       -> {err}");

    let _ = std::fs::remove_dir_all(&dir);
    println!(
        "\ndemo done: NF4 base + adapter-only training + serialization + merge + recovery, \
         through the public API."
    );
    Ok(())
}
