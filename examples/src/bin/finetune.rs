//! Phase 5 demo: fine-tuning end to end.
//!
//! Builds a tiny synthetic Hugging Face–format checkpoint + tokenizer
//! (Qwen2-shaped: GQA, q/k/v biases, tied embeddings) and a JSONL dataset,
//! then runs the **whole Phase 5 stack**:
//!
//! 1. `t4-data`: JSONL → tokenize → pack into fixed-length blocks →
//!    seeded shuffled batches;
//! 2. `t4-trainer`: causal-LM cross-entropy, AdamW (bias-corrected,
//!    decoupled weight decay) under a linear-warmup LR schedule, gradient
//!    accumulation + clipping — printing the per-epoch loss curve;
//! 3. checkpoint + simulated crash + `auto_recovery` resume (the resumed
//!    curve continues bit-identically);
//! 4. the honest error surface (LoRA mode refusing with the Phase 6
//!    boundary, an Adafactor stub naming its phase).
//!
//! Run: `cargo run -p t4-examples --bin finetune`

use t4_core::{DType, Error, Result, Shape};
use t4_data::{make_batches, pack_blocks, read_jsonl, tokenize_records};
use t4_export::safetensors::write_file;
use t4_models::{from_pretrained, Tokenizer};
use t4_optim::{Adafactor, Optimizer};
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
    w.push((name, scaled_rand(dims, 40_000 + *seed, fan_in)?));
    Ok(())
}

fn put_tiny(w: &mut Vec<(String, Tensor)>, name: String, n: usize, seed: &mut u64) -> Result<()> {
    *seed += 1;
    w.push((name, tiny_rand(n, 40_000 + *seed)?));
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

fn main() -> Result<()> {
    println!("== T4 fine-tuning demo (Phase 5) ==");
    let dir = std::env::temp_dir().join(format!("t4_finetune_demo_{}", std::process::id()));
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
        put_tiny(&mut w, format!("{p}input_layernorm.weight"), 16, &mut seed)?;
        put_tiny(
            &mut w,
            format!("{p}post_attention_layernorm.weight"),
            16,
            &mut seed,
        )?;
    }
    put_tiny(&mut w, "model.norm.weight".into(), 16, &mut seed)?;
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

    // ---- 2. the dataset (JSONL) ---------------------------------------------
    let texts = ["low lo w", "lo w", "low w", "lo lo w", "w lo w"];
    let mut body = String::new();
    for _ in 0..24 {
        for t in texts {
            body.push_str(&format!("{{\"text\": \"{t}\"}}\n"));
        }
    }
    let ds_path = dir.join("dataset.jsonl");
    std::fs::write(&ds_path, body).map_err(|e| Error::Io(format!("{e}")))?;

    // ---- 3. the data pipeline -------------------------------------------------
    let tok = Tokenizer::from_file(dir.join("tokenizer.json").to_str().unwrap())?;
    let records = read_jsonl(ds_path.to_str().unwrap())?;
    let seqs = tokenize_records(&records, &tok)?;
    let sep = tok.token_to_id("Ġ").unwrap();
    let packed = pack_blocks(&seqs, 16, Some(sep))?;
    println!(
        "dataset: {} records -> {} tokenized seqs -> {} blocks of 16 ({} tail tokens dropped), \
         separator id {sep}",
        records.len(),
        seqs.len(),
        packed.blocks.len(),
        packed.tokens_dropped
    );
    let batches = make_batches(&packed, 2, 7)?;
    println!("batches: {} x [2, 16] (seeded shuffle)", batches.len());

    // ---- 4. train (fresh model, no out_dir) -----------------------------------
    let model = from_pretrained(dir.to_str().unwrap())?;
    println!(
        "model: {} named parameters (tied head counted under both names)",
        model.num_parameters()
    );
    let cfg = TrainerConfig {
        mode: TrainingMode::FullFinetuning,
        epochs: 5,
        batch_size: 2,
        gradient_accumulation: 2,
        learning_rate: 1e-2,
        schedule: LrSchedule::LinearWarmup,
        warmup_steps: 2,
        max_grad_norm: Some(1.0),
        ..Default::default()
    };
    let run = Trainer::new(cfg.clone()).train(&model, &batches, None)?;
    print_run("full run", &run);

    // ---- 5. checkpoint + simulated crash + auto-recovery ------------------------
    let out_dir = dir.join("output");
    {
        // A checkpointing run, then the "crash": its final checkpoint
        // never makes it to disk — exactly the state a process dying
        // mid-training leaves behind.
        let mut crash_cfg = cfg.clone();
        crash_cfg.checkpoint_every_steps = Some(10);
        let m2 = from_pretrained(dir.to_str().unwrap())?;
        let r2 = Trainer::new(crash_cfg).train(&m2, &batches, Some(out_dir.to_str().unwrap()))?;
        let lost = out_dir.join(format!("checkpoint-{}", r2.global_step));
        std::fs::remove_dir_all(&lost).map_err(|e| Error::Io(format!("{e}")))?;
        let at = latest_checkpoint(&out_dir).unwrap();
        println!(
            "\nsimulated crash: latest surviving checkpoint = {}",
            at.file_name().unwrap().to_str().unwrap()
        );

        // recovery: fresh model, same config, auto_recovery picks it up
        let m3 = from_pretrained(dir.to_str().unwrap())?;
        let recovered =
            Trainer::new(cfg.clone()).train(&m3, &batches, Some(out_dir.to_str().unwrap()))?;
        assert!(recovered.resumed_from.is_some());
        assert_eq!(recovered.global_step, r2.global_step);
        print_run("resumed run (curve = pre-crash + new micros)", &recovered);
        // and the curves agree with the uninterrupted r2 bit-for-bit
        assert_eq!(recovered.micro_losses, r2.micro_losses);
        println!("resume: final curve bit-identical to the uninterrupted run");
    }

    // ---- 6. the honest error surface -------------------------------------------
    let mut lora_cfg = cfg.clone();
    lora_cfg.mode = TrainingMode::Lora;
    let err = Trainer::new(lora_cfg)
        .train(&from_pretrained(dir.to_str().unwrap())?, &batches, None)
        .unwrap_err();
    println!("\nLoRA mode       -> {err}");
    let mut adafactor = Adafactor;
    let x = t4_autograd::Var::from_f32s(vec![1.0], Shape::new(vec![1])?, true)?;
    let err = adafactor.step(&[&x]).unwrap_err();
    println!("Adafactor stub  -> {err}");

    let _ = std::fs::remove_dir_all(&dir);
    println!("\ndemo done: data pipeline + training + checkpoint/recovery through the public API.");
    Ok(())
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
