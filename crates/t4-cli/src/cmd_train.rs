//! `t4 train` — full / LoRA / QLoRA fine-tuning from the command line.

use t4_core::{Error, Result};
use t4_trainer::{LrSchedule, OptimizerKind, Trainer, TrainerConfig, TrainingMode, TrainingRun};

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
    let flags = Flags::parse(args, &["qlora-dq"]).map_err(Error::InvalidArgument)?;
    let model_dir = flags.req("model").map_err(Error::InvalidArgument)?;
    let data_path = flags.req("data").map_err(Error::InvalidArgument)?;
    let mode = Mode::parse(flags.get("mode").unwrap_or("lora"))?;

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
        .map_err(Error::InvalidArgument)? as u64;
    let qlora_group = flags
        .usize_or("qlora-group", 64)
        .map_err(Error::InvalidArgument)?;
    let out_dir = flags.get("out").unwrap_or("t4-output").to_string();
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
                },
            )?;
            println!(
                "mode: LoRA (rank {lora_rank}, alpha {lora_alpha}) — {} adapters, {} adapter \
                 elements, base frozen",
                inj.adapters, inj.adapter_parameters
            );
        }
        Mode::Qlora => {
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
                    },
                    double_quant: dq,
                },
            )?;
            println!(
                "mode: QLoRA ({scheme:?} group {qlora_group}, double_quant {dq}) — {} adapters \
                 over the quantized frozen base",
                inj.adapters
            );
        }
    }

    // ---- data pipeline ----------------------------------------------------
    let tok_path = std::path::Path::new(model_dir).join("tokenizer.json");
    let tok = t4_models::Tokenizer::from_file(&tok_path.to_string_lossy())?;
    let records = t4_data::read_jsonl(data_path)?;
    let seqs = t4_data::tokenize_records(&records, &tok)?;
    // nanoGPT-style packing with the byte-level space separator when the
    // vocab carries it, else plain concatenation.
    let sep = tok.token_to_id("Ġ");
    let packed = t4_data::pack_blocks(&seqs, seq_len, sep)?;
    let seed = flags.f64_or("seed", 42.0).map_err(Error::InvalidArgument)? as u64;
    let batches = t4_data::make_batches(&packed, batch_size, seed)?;
    println!(
        "dataset: {} records -> {} blocks of {seq_len} -> {} batches of [{batch_size}, {seq_len}]",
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

    // ---- the trainer --------------------------------------------------------
    let optimizer = match flags.get("optimizer").unwrap_or("adamw") {
        "adamw" => OptimizerKind::AdamW,
        "adamw8bit" => OptimizerKind::AdamW8Bit,
        other => {
            return Err(Error::InvalidArgument(format!(
                "unknown --optimizer '{other}' (adamw | adamw8bit)"
            )))
        }
    };
    let cfg = TrainerConfig {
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
        ..Default::default()
    };
    let trainer = Trainer::new(cfg);
    let run = trainer.train(&model, &batches, Some(&out_dir))?;
    print_run(&run);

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
