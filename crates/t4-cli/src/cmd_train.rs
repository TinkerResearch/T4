//! `t4 train` — full / LoRA / QLoRA fine-tuning from the command line.

use t4_core::{Error, Result};
use t4_trainer::{
    LrSchedule, OptimizerKind, Trainer, TrainerConfig, TrainingBatch, TrainingMode, TrainingRun,
};

use crate::flags::Flags;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Full,
    Lora,
    Qlora,
}

impl Mode {
    fn parse(s: &str) -> Result<Mode> {
        match s {
            "full" | "fullfinetuning" => Ok(Mode::Full),
            "lora" => Ok(Mode::Lora),
            "qlora" => Ok(Mode::Qlora),
            other => Err(Error::InvalidArgument(format!(
                "unknown --mode '{other}' (full | lora | qlora)"
            ))),
        }
    }
    fn training_mode(self) -> TrainingMode {
        match self {
            Mode::Full => TrainingMode::FullFinetuning,
            Mode::Lora => TrainingMode::Lora,
            Mode::Qlora => TrainingMode::Qlora,
        }
    }
}

fn print_run(run: &TrainingRun) {
    let curve: Vec<String> = run.epoch_losses.iter().map(|l| format!("{l:.4}")).collect();
    println!(
        "epoch mean losses: {} ({} optimizer steps, {} micro-batches{})",
        curve.join(" -> "),
        run.steps_done,
        run.micro_losses.len(),
        run.resumed_from
            .as_ref()
            .map(|p| format!(", resumed from {}", p.display()))
            .unwrap_or_default()
    );
}

pub fn run(args: &[String]) -> Result<()> {
    let flags = Flags::parse(
        args,
        "train",
        &[
            "qlora-dq",
            "assistant-only-loss",
            "gradient-checkpointing",
            "packing",
        ],
        &[
            "model",
            "data",
            "mode",
            "epochs",
            "batch-size",
            "grad-accum",
            "lr",
            "schedule",
            "seed",
            "seq-len",
            "max-seq-length",
            "optimizer",
            "lora-rank",
            "lora-alpha",
            "lora-seed",
            "qlora-scheme",
            "qlora-group",
            "quantization",
            "precision",
            "eval-data",
            "eval-steps",
            "save-total-limit",
            "out",
            "export",
        ],
    )
    .map_err(Error::InvalidArgument)?;
    let model_dir = flags.req("model").map_err(Error::InvalidArgument)?;
    let data_path = flags.req("data").map_err(Error::InvalidArgument)?;
    let mut mode = Mode::parse(flags.get("mode").unwrap_or("lora"))?;

    let epochs = flags
        .usize_or("epochs", 3)
        .map_err(Error::InvalidArgument)?;
    let batch_size = flags
        .usize_or("batch-size", 2)
        .map_err(Error::InvalidArgument)?;
    let grad_accum = flags
        .usize_or("grad-accum", 4)
        .map_err(Error::InvalidArgument)?;
    let lr = flags.f64_or("lr", 2e-4).map_err(Error::InvalidArgument)?;
    let seq_len = flags
        .usize_or("seq-len", 64)
        .map_err(Error::InvalidArgument)?;
    let lora_rank = flags
        .usize_or("lora-rank", 8)
        .map_err(Error::InvalidArgument)?;
    let lora_alpha = flags
        .f64_or("lora-alpha", 16.0)
        .map_err(Error::InvalidArgument)?;
    let lora_seed = flags
        .f64_or("lora-seed", 7.0)
        .map_err(Error::InvalidArgument)?;
    if !(lora_seed.is_finite() && lora_seed >= 0.0) {
        return Err(Error::InvalidArgument(format!(
            "--lora-seed must be a non-negative number, got {lora_seed}"
        )));
    }
    let lora_seed = lora_seed as u64;
    let qlora_group = flags
        .usize_or("qlora-group", 64)
        .map_err(Error::InvalidArgument)?;
    let out_dir = flags.get("out").unwrap_or("t4-output").to_string();
    let assistant_only = flags.flag("assistant-only-loss");
    let grad_ckpt = flags.flag("gradient-checkpointing");
    let packing = flags.flag("packing");
    let quantization = flags.get("quantization").map(|s| s.to_string());
    let precision = flags.get("precision").map(|s| s.to_string());
    let max_seq_len = flags
        .usize_or("max-seq-length", seq_len)
        .map_err(Error::InvalidArgument)?;
    let eval_data = flags.get("eval-data").map(|s| s.to_string());
    let eval_steps = flags
        .usize_or("eval-steps", 0)
        .map_err(Error::InvalidArgument)?;
    let save_total = flags
        .usize_or("save-total-limit", 0)
        .map_err(Error::InvalidArgument)?;
    if let Some(q) = &quantization {
        if !matches!(q.as_str(), "nf4" | "int4") {
            return Err(Error::InvalidArgument(format!(
                "unknown --quantization '{q}' (nf4 | int4)"
            )));
        }
        // A quantized base is only resumable when the checkpoint records the
        // quantization (quant_config.json). That is the QLoRA mode; writing
        // a plain LoRA checkpoint over a 4-bit base would lose the scheme.
        if mode == Mode::Lora {
            println!(
                "note: --quantization is set, so checkpoints are written in QLoRA mode \
                 (--mode qlora) to record the quantization"
            );
            mode = Mode::Qlora;
        }
    }
    let export_fmt = flags.get("export");
    if let Some(f) = export_fmt {
        if !matches!(f, "gguf" | "safetensors") {
            return Err(Error::InvalidArgument(format!(
                "unknown --export '{f}' (gguf | safetensors)"
            )));
        }
    }

    // ---- model + mode-specific injection ---------------------------------
    let mut model = t4_models::from_pretrained(model_dir)?;
    if let Some(p) = &precision {
        let dt = t4_core::DType::parse(p)?;
        model.set_compute_dtype(dt)?;
    }
    if let Some(q) = &quantization {
        let scheme = t4_quant::FourBitScheme::parse(q)?;
        let inj = t4_models::qlora::quantize_base(
            &mut model,
            scheme,
            qlora_group,
            flags.flag("qlora-dq"),
        )?;
        let compacted = t4_models::qlora::compact_quantized_base(&mut model)?;
        println!(
            "quantized base: {} weights, {} -> {} bytes (max error {:.6}); {compacted} compacted",
            inj.quantized_weights, inj.base_bytes_full, inj.base_bytes_packed, inj.max_error
        );
    }
    println!(
        "loaded {model_dir}: {} parameters, {} layers, hidden {}",
        model.num_parameters(),
        model.config().num_hidden_layers,
        model.config().hidden_size
    );
    match mode {
        Mode::Full => {
            if model.has_lora() || model.has_qlora() {
                return Err(Error::InvalidArgument(
                    "mode=full but the checkpoint already carries adapters — merge or reload \
                     first (t4 export --adapter merges them)"
                        .into(),
                ));
            }
            println!("mode: full-parameter fine-tuning");
        }
        Mode::Lora => {
            let inj = t4_models::lora::enable_lora(
                &mut model,
                &t4_models::lora::LoraConfig {
                    rank: lora_rank,
                    alpha: lora_alpha,
                    target_modules: Vec::new(), // every linear projection
                    seed: lora_seed,
                    dropout: 0.0,
                },
            )?;
            println!(
                "mode: LoRA (rank {lora_rank}, alpha {lora_alpha}) — {} adapters, {} adapter \
                 elements, base frozen",
                inj.adapters, inj.adapter_parameters
            );
        }
        Mode::Qlora => {
            if model.has_qlora() {
                // --quantization already produced the base; inject adapters.
                let inj = t4_models::lora::enable_lora(
                    &mut model,
                    &t4_models::lora::LoraConfig {
                        rank: lora_rank,
                        alpha: lora_alpha,
                        target_modules: Vec::new(),
                        seed: lora_seed,
                        dropout: 0.0,
                    },
                )?;
                println!(
                    "mode: QLoRA over the pre-quantized base — {} adapters",
                    inj.adapters
                );
            } else {
                let scheme = flags.get("qlora-scheme").unwrap_or("nf4");
                let scheme = t4_quant::FourBitScheme::parse(scheme)?;
                let dq = flags.flag("qlora-dq");
                let inj = t4_models::qlora::enable_qlora(
                    &mut model,
                    &t4_models::qlora::QloraConfig {
                        scheme,
                        group_size: qlora_group,
                        lora: t4_models::lora::LoraConfig {
                            rank: lora_rank,
                            alpha: lora_alpha,
                            target_modules: Vec::new(),
                            seed: lora_seed,
                            dropout: 0.0,
                        },
                        double_quant: dq,
                    },
                )?;
                println!(
                    "mode: QLoRA ({scheme:?} group {qlora_group}, double_quant {dq}) — {} \
                     adapters over the quantized frozen base",
                    inj.adapters
                );
            }
        }
    }

    // ---- data pipeline ----------------------------------------------------
    let tok = t4_models::Tokenizer::from_model_dir(std::path::Path::new(model_dir))?;
    let seed = flags.f64_or("seed", 42.0).map_err(Error::InvalidArgument)?;
    if !(seed.is_finite() && seed >= 0.0) {
        return Err(Error::InvalidArgument(format!(
            "--seed must be a non-negative number, got {seed}"
        )));
    }
    let seed = seed as u64;
    let optimizer = match flags.get("optimizer").unwrap_or("adamw") {
        "adamw" => OptimizerKind::AdamW,
        "adamw8bit" => OptimizerKind::AdamW8Bit,
        other => {
            return Err(Error::InvalidArgument(format!(
                "unknown --optimizer '{other}' (adamw | adamw8bit)"
            )))
        }
    };
    let mut cfg = TrainerConfig {
        mode: mode.training_mode(),
        epochs,
        batch_size,
        gradient_accumulation: grad_accum,
        learning_rate: lr,
        schedule: LrSchedule::LinearWarmup,
        warmup_steps: 2,
        max_grad_norm: Some(1.0),
        seed,
        optimizer,
        assistant_only_loss: assistant_only,
        gradient_checkpointing: grad_ckpt,
        eval_every_steps: if eval_steps > 0 {
            Some(eval_steps)
        } else {
            None
        },
        max_seq_length: Some(max_seq_len),
        save_total_limit: if save_total > 0 {
            Some(save_total)
        } else {
            None
        },
        ..Default::default()
    };
    if let Some(schedule) = flags.get("schedule") {
        cfg.schedule = match schedule {
            "constant" => LrSchedule::Constant,
            "linear" | "linearwarmup" => LrSchedule::LinearWarmup,
            "cosine" => LrSchedule::Cosine,
            other => {
                return Err(Error::InvalidArgument(format!(
                    "unknown --schedule '{other}' (constant | linear | cosine)"
                )))
            }
        };
    }
    let trainer = Trainer::new(cfg);

    // Conversational datasets take the supervised path (chat template +
    // per-position labels); plain {"text"} JSONL keeps the Phase 5 path.
    let conversations = t4_data::read_conversations(data_path);
    let run = if let Ok(conversations) = conversations {
        let samples = t4_data::tokenize_conversations(
            &conversations,
            &tok,
            max_seq_len,
            assistant_only,
            true,
        )?;
        let pad = tok.pad_token_id().unwrap_or(0);
        let batches = if packing {
            let (blocks, dropped) = t4_data::pack_supervised(&samples, max_seq_len)?;
            println!(
                "dataset: {} conversations -> {} packed blocks of {max_seq_len} ({dropped} tail \
                 tokens dropped)",
                conversations.len(),
                blocks.len()
            );
            t4_data::make_supervised_batches(&blocks, batch_size, seed, pad)?
        } else {
            println!(
                "dataset: {} conversations -> {} samples ({} tokens max)",
                conversations.len(),
                samples.len(),
                max_seq_len
            );
            t4_data::make_supervised_batches(&samples, batch_size, seed, pad)?
        };
        let train_batches: Vec<TrainingBatch> =
            batches.iter().map(TrainingBatch::from_supervised).collect();
        let eval_batches: Vec<TrainingBatch> = match &eval_data {
            Some(path) => {
                let eval_conv = t4_data::read_conversations(path)?;
                let eval_samples = t4_data::tokenize_conversations(
                    &eval_conv,
                    &tok,
                    max_seq_len,
                    assistant_only,
                    true,
                )?;
                t4_data::make_supervised_batches(&eval_samples, batch_size, seed, pad)?
                    .iter()
                    .map(TrainingBatch::from_supervised)
                    .collect()
            }
            None => Vec::new(),
        };
        if train_batches.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "no batches from {data_path} at batch_size {batch_size} / seq_len {max_seq_len}"
            )));
        }
        println!(
            "supervised: {} train batches, {} eval batches, assistant_only_loss={assistant_only}",
            train_batches.len(),
            eval_batches.len()
        );
        trainer.train_supervised_with_eval(
            &mut model,
            &train_batches,
            &eval_batches,
            Some(&out_dir),
            &mut |_| t4_trainer::TrainControl::Continue,
        )?
    } else {
        let records = t4_data::read_jsonl(data_path)?;
        let seqs = t4_data::tokenize_records(&records, &tok)?;
        let sep = tok.token_to_id("Ġ");
        let packed = t4_data::pack_blocks(&seqs, seq_len, sep)?;
        let batches = t4_data::make_batches(&packed, batch_size, seed)?;
        println!(
            "dataset: {} records -> {} blocks of {seq_len} -> {} batches of \
             [{batch_size}, {seq_len}]",
            records.len(),
            packed.blocks.len(),
            batches.len()
        );
        if batches.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "no batches: {seq_len}-token blocks need at least {seq_len} tokens across the \
                 dataset ({seqs:?} sequences)"
            )));
        }
        trainer.train(&model, &batches, Some(&out_dir))?
    };
    print_run(&run);
    if run.metrics.tokens_processed > 0 {
        println!(
            "metrics: {} tokens, {:.2} tok/s, {:.3} steps/s, elapsed {:.1}s, peak RSS {}",
            run.metrics.tokens_processed,
            run.metrics.avg_tokens_per_sec,
            run.metrics.avg_steps_per_sec,
            run.metrics.elapsed_secs,
            run.metrics
                .peak_memory_bytes
                .map(|b| format!("{:.1} MiB", b as f64 / 1_048_576.0))
                .unwrap_or_else(|| "n/a".to_string())
        );
    }
    if !run.eval_losses.is_empty() {
        let evals: Vec<String> = run
            .eval_losses
            .iter()
            .map(|(s, l)| format!("step {s}: {l:.4}"))
            .collect();
        println!("eval losses: {}", evals.join(" -> "));
    }

    // ---- adapter artifacts + optional merged export --------------------------
    match mode {
        Mode::Lora => {
            let adapter_dir = std::path::Path::new(&out_dir).join("adapter");
            let adapter_dir = adapter_dir.to_string_lossy().into_owned();
            t4_models::lora::save_lora_adapter(&model, &adapter_dir)?;
            println!("adapter directory: {adapter_dir}");
        }
        Mode::Qlora => {
            let adapter_dir = std::path::Path::new(&out_dir).join("adapter");
            let adapter_dir = adapter_dir.to_string_lossy().into_owned();
            t4_models::qlora::save_qlora_adapter(&model, &adapter_dir)?;
            println!("qlora adapter directory: {adapter_dir}");
        }
        Mode::Full => {
            let ckpt = std::path::Path::new(&out_dir).join("model");
            let ckpt = ckpt.to_string_lossy().into_owned();
            let report = t4_models::export::to_safetensors(&model, &ckpt)?;
            let tok = t4_models::export::copy_tokenizer(model_dir, &ckpt)?;
            println!(
                "final model: {ckpt} ({} tensors, {} parameters{})",
                report.tensors,
                report.parameters,
                if tok { " + tokenizer" } else { "" }
            );
        }
    }
    if let Some(fmt) = export_fmt {
        // Export implies merging the adapters back (a merged model is the
        // deliverable; the adapter directory stays on disk).
        match mode {
            Mode::Lora => {
                let r = t4_models::lora::merge_lora(&mut model)?;
                println!("merged {} adapters for export", r.targets_merged);
            }
            Mode::Qlora => {
                let r = t4_models::qlora::merge_qlora(&mut model)?;
                println!("merged {} quantized adapters for export", r.targets_merged);
            }
            Mode::Full => {}
        }
        match fmt {
            "gguf" => {
                let path = std::path::Path::new(&out_dir).join("model.gguf");
                let path = path.to_string_lossy().into_owned();
                let r = t4_models::export::to_gguf(&model, &path, "t4-model", false)?;
                println!(
                    "exported {path}: {} tensors, {} bytes ({})",
                    r.tensors, r.tensor_bytes, r.format
                );
            }
            "safetensors" => {
                let dir = format!("{out_dir}/model-hf");
                let r = t4_models::export::to_safetensors(&model, &dir)?;
                println!(
                    "exported {dir}: {} tensors, {} bytes ({})",
                    r.tensors, r.tensor_bytes, r.format
                );
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}
