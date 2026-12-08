//! Phase 6 demo: LoRA end to end.
//!
//! Builds a tiny synthetic Hugging Face–format checkpoint + tokenizer
//! (Qwen2-shaped: GQA, q/k/v biases, tied embeddings) and a JSONL dataset,
//! then runs the **whole Phase 6 stack**:
//!
//! 1. `t4-models::lora::enable_lora` — inject adapters into all seven
//!    projections per block and freeze the entire base (forward unchanged:
//!    `B` starts at zero);
//! 2. `t4-trainer` (`mode = Lora`) — adapter-only training (the base's
//!    weights are proven bit-untouched after the run);
//! 3. `save_lora_adapter` / `load_lora_adapter` — serialize the adapter
//!    directory, reload it into a fresh copy of the base (bit-identical
//!    logits);
//! 4. `merge_lora` — fold the deltas into the base weights
//!    (`W ← W + (α/r)·B·A`, exact) and show the merged model still
//!    computes the adapter model's logits;
//! 5. checkpoint + simulated crash + `auto_recovery` resume in LoRA mode
//!    (bit-identical, like Phase 5);
//! 6. the honest error surface (QLoRA = Phase 7, full-parameter mode over
//!    an injected model).
//!
//! Run: `cargo run -p t4-examples --bin lora_finetune`

use t4_core::{DType, Error, Result, Shape};
use t4_data::{make_batches, pack_blocks, read_jsonl, tokenize_records};
use t4_export::safetensors::write_file;
use t4_models::lora::{enable_lora, load_lora_adapter, merge_lora, save_lora_adapter, LoraConfig};
use t4_models::{from_pretrained, CausalLM, Tokenizer};
use t4_tensor::Tensor;
use t4_trainer::{
    latest_checkpoint, LrSchedule, Trainer, TrainerConfig, TrainingMode, TrainingRun,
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

fn put_ones(w: &mut Vec<(String, Tensor)>, name: String, n: usize) -> Result<()> {
    w.push((name, Tensor::ones(Shape::new(vec![n])?, DType::F32)?));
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

fn lora_config() -> LoraConfig {
    // rank 8 / alpha 16 — the classic recipe. (The toy hidden size is 16,
    // so this rank is half the width; real checkpoints see 0.1–1% adapters.)
    LoraConfig {
        rank: 8,
        alpha: 16.0,
        target_modules: Vec::new(), // all linear projections
        seed: 7,
        dropout: 0.0,
    }
}

fn trainer_config(epochs: usize) -> TrainerConfig {
    TrainerConfig {
        mode: TrainingMode::Lora,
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
    println!("== T4 LoRA demo (Phase 6) ==");
    let dir = std::env::temp_dir().join(format!("t4_lora_demo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| Error::Io(format!("{e}")))?;

    // ---- 1. synthesize the model dir (config + weights + tokenizer) ---------
    // Norm gains at one: a frozen base needs sane gains (the fine-tuning
    // demo's 0.05-scale norms work because full training retrains them).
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
        put_ones(&mut w, format!("{p}input_layernorm.weight"), 16)?;
        put_ones(&mut w, format!("{p}post_attention_layernorm.weight"), 16)?;
    }
    put_ones(&mut w, "model.norm.weight".into(), 16)?;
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

    // ---- 3. inject LoRA and train adapters only --------------------------------
    let mut model = from_pretrained(dir.to_str().unwrap())?;
    let base_params = model.num_parameters();
    let base_before = base_snapshot(&model);
    let base_logits = eval_logits(&model, &eval_ids);

    let inj = enable_lora(&mut model, &lora_config())?;
    println!(
        "\ninjected {} adapters ({} A/B elements vs {} base parameters) into all 7 projections \
         per block; base frozen; B = 0",
        inj.adapters, inj.adapter_parameters, base_params
    );
    assert_eq!(eval_logits(&model, &eval_ids), base_logits);
    println!("forward unchanged: injection is a no-op while B = 0");

    let run = Trainer::new(trainer_config(5)).train(&model, &batches, None)?;
    print_run("adapter run", &run);

    // The base provably did not move.
    for ((name, before), (_, after)) in base_before.iter().zip(model.named_parameters()) {
        assert_eq!(before, &after.data().to_f64s(), "base weight {name} moved");
    }
    println!("base weights: bit-identical after adapter training (frozen is a graph property)");

    // ---- 4. save / reload the adapter -----------------------------------------
    let adapter_dir = dir.join("my_adapter");
    save_lora_adapter(&model, adapter_dir.to_str().unwrap())?;
    let files: Vec<String> = std::fs::read_dir(&adapter_dir)
        .map_err(|e| Error::Io(format!("{e}")))?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_str().unwrap().to_string())
        .collect();
    println!(
        "\nadapter directory: {} ({:?}) — the base never leaves the original checkpoint",
        adapter_dir.display(),
        files
    );

    let mut fresh = from_pretrained(dir.to_str().unwrap())?;
    load_lora_adapter(&mut fresh, adapter_dir.to_str().unwrap())?;
    assert_eq!(
        eval_logits(&fresh, &eval_ids),
        eval_logits(&model, &eval_ids)
    );
    println!("reload into a fresh base: logits bit-identical to the trained model");

    // ---- 5. merge and verify equivalence -------------------------------------
    let trained_logits = eval_logits(&model, &eval_ids);
    let report = merge_lora(&mut model)?;
    println!(
        "\nmerged {} adapters back into the base weights",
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
         the weight arithmetic W <- W + (alpha/r)BA is exact)",
    );
    assert!(max_drift < 1e-5 * (1.0 + trained_logits.iter().fold(0.0f64, |m, v| m.max(v.abs()))));

    // ---- 6. checkpoint + simulated crash + auto-recovery (LoRA mode) -----------
    let out_dir = dir.join("output");
    {
        let mut crash_cfg = trainer_config(4);
        crash_cfg.checkpoint_every_steps = Some(8);
        let m2 = {
            let mut m = from_pretrained(dir.to_str().unwrap())?;
            enable_lora(&mut m, &lora_config())?;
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
            "\nsimulated crash: latest surviving adapter checkpoint = {}",
            at.file_name().unwrap().to_str().unwrap()
        );

        let m3 = {
            let mut m = from_pretrained(dir.to_str().unwrap())?;
            enable_lora(&mut m, &lora_config())?;
            m
        };
        let recovered =
            Trainer::new(crash_cfg).train(&m3, &batches, Some(out_dir.to_str().unwrap()))?;
        assert!(recovered.resumed_from.is_some());
        assert_eq!(recovered.global_step, r2.global_step);
        assert_eq!(recovered.micro_losses, r2.micro_losses);
        print_run("recovered adapter run (curve bit-identical)", &recovered);
    }

    // ---- 7. the honest error surface -------------------------------------------
    let plain = from_pretrained(dir.to_str().unwrap())?;
    let mut lora_cfg = trainer_config(1);
    lora_cfg.mode = TrainingMode::Lora;
    let err = Trainer::new(lora_cfg)
        .train(&plain, &batches, None)
        .unwrap_err();
    println!("\nLoRA mode, no adapters -> {err}");
    let mut qlora_cfg = trainer_config(1);
    qlora_cfg.mode = TrainingMode::Qlora;
    let err = Trainer::new(qlora_cfg)
        .train(&plain, &batches, None)
        .unwrap_err();
    println!("QLoRA mode             -> {err}");
    let mut full_cfg = trainer_config(1);
    full_cfg.mode = TrainingMode::FullFinetuning;
    let mut injected = from_pretrained(dir.to_str().unwrap())?;
    enable_lora(&mut injected, &lora_config())?;
    let err = Trainer::new(full_cfg)
        .train(&injected, &batches, None)
        .unwrap_err();
    println!("full mode + adapters   -> {err}");

    let _ = std::fs::remove_dir_all(&dir);
    println!("\ndemo done: injection + adapter-only training + serialization + merge, through the public API.");
    Ok(())
}
