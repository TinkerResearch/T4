//! The Studio's headless engine: model inspection, the fine-tuning job that
//! runs on a worker thread, and checkpoint/GGUF export.
//!
//! Keeping this module free of Tauri and UI code makes the exact code the
//! frontend calls testable — [`selftest`] drives a full LoRA fine-tune of the
//! demo checkpoint with no window at all.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

use serde::Serialize;
use t4_core::Error;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Mode {
    Lora,
    Qlora,
    Full,
}

impl Mode {
    pub fn parse(s: &str) -> Mode {
        match s {
            "qlora" => Mode::Qlora,
            "full" => Mode::Full,
            _ => Mode::Lora,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Mode::Lora => "LoRA",
            Mode::Qlora => "QLoRA",
            Mode::Full => "Full",
        }
    }

    fn training_mode(self) -> t4_trainer::TrainingMode {
        match self {
            Mode::Lora => t4_trainer::TrainingMode::Lora,
            Mode::Qlora => t4_trainer::TrainingMode::Qlora,
            Mode::Full => t4_trainer::TrainingMode::FullFinetuning,
        }
    }
}

#[derive(Debug, Clone)]
pub struct JobConfig {
    pub model_dir: String,
    pub dataset_path: String,
    pub output_dir: String,
    pub mode: Mode,
    pub epochs: usize,
    pub batch_size: usize,
    pub grad_accum: usize,
    pub learning_rate: f64,
    pub seq_len: usize,
    pub lora_rank: usize,
    pub lora_alpha: f64,
    pub qlora_group: usize,
    pub qlora_scheme: String,
    pub qlora_double_quant: bool,
    pub optimizer: String,
    pub seed: u64,
    pub max_grad_norm: f64,
    pub checkpoint_every: usize,
    pub resume: bool,
    pub export_after: Option<String>,
    pub export_name: String,
    pub assistant_only_loss: bool,
    pub gradient_checkpointing: bool,
    pub packing: bool,
    pub compact_qlora: bool,
    /// Fraction of supervised batches held out for validation (0.0 = none).
    pub validation_split: f64,
    /// Run the validation set every N optimizer steps when a split exists.
    pub eval_every_steps: usize,
    /// Warmup steps; 0 asks the trainer for its automatic value.
    pub warmup_steps: usize,
    /// `linear_warmup`, `cosine` or `constant`.
    pub scheduler: String,
    /// Stop after N validations without improvement; 0 disables it.
    pub early_stopping_patience: usize,
}

#[derive(Debug, Clone)]
pub struct ExportConfig {
    pub model_dir: String,
    pub adapter_dir: String,
    pub format: String,
    pub out: String,
    pub name: String,
    pub f16: bool,
}

// ---------------------------------------------------------------------------
// Worker messages
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Ok,
    Warn,
    Error,
}

#[derive(Debug, Clone)]
pub struct LogLine {
    pub level: LogLevel,
    pub text: String,
    pub at_secs: f64,
}

#[derive(Debug, Clone)]
pub struct Progress {
    pub epoch: usize,
    pub epochs: usize,
    pub micro_step: usize,
    pub total_micros: usize,
    pub optimizer_step: usize,
    pub total_steps: usize,
    pub loss: f64,
    pub eval_loss: Option<f64>,
    pub learning_rate: f64,
    pub grad_norm: Option<f64>,
    pub elapsed_secs: f64,
    pub tokens_per_sec: f64,
    pub steps_per_sec: f64,
    pub memory_bytes: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct RunSummary {
    pub cancelled: bool,
    pub steps: usize,
    pub micros: usize,
    pub final_loss: f64,
    pub best_loss: f64,
    pub epoch_losses: Vec<f64>,
    pub eval_losses: Vec<(usize, f64)>,
    pub artifacts: Vec<String>,
    pub elapsed_secs: f64,
}

#[derive(Debug, Clone)]
pub enum WorkerMsg {
    Log(LogLine),
    Stage(String),
    Progress(Progress),
    Finished(RunSummary),
    Failed(String),
}

fn log(
    tx: &Sender<WorkerMsg>,
    started: std::time::Instant,
    level: LogLevel,
    text: impl Into<String>,
) {
    let _ = tx.send(WorkerMsg::Log(LogLine {
        level,
        text: text.into(),
        at_secs: started.elapsed().as_secs_f64(),
    }));
}

fn stage(tx: &Sender<WorkerMsg>, text: impl Into<String>) {
    let _ = tx.send(WorkerMsg::Stage(text.into()));
}

fn err(e: Error) -> String {
    e.to_string()
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

/// Spawn the fine-tuning job on a worker thread. Progress arrives on `tx`;
/// set `cancel` to stop at the next micro-batch.
pub fn spawn_training(
    cfg: JobConfig,
    tx: Sender<WorkerMsg>,
    cancel: std::sync::Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    spawn_training_controlled(cfg, tx, cancel, None)
}

/// Spawn with an optional pause flag. While it is set the worker blocks
/// between micro-batches; clearing it resumes, setting `cancel` wakes it and
/// stops at the next opportunity.
pub fn spawn_training_controlled(
    cfg: JobConfig,
    tx: Sender<WorkerMsg>,
    cancel: std::sync::Arc<AtomicBool>,
    pause: Option<std::sync::Arc<AtomicBool>>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        match run_training_controlled(&cfg, &tx, &cancel, pause.as_deref()) {
            Ok(summary) => {
                let _ = tx.send(WorkerMsg::Finished(summary));
            }
            Err(message) => {
                let _ = tx.send(WorkerMsg::Failed(message));
            }
        }
    })
}

/// The synchronous job (used by the worker thread and by [`selftest`]).
pub fn run_training(
    cfg: &JobConfig,
    tx: &Sender<WorkerMsg>,
    cancel: &AtomicBool,
) -> Result<RunSummary, String> {
    run_training_controlled(cfg, tx, cancel, None)
}

fn run_training_controlled(
    cfg: &JobConfig,
    tx: &Sender<WorkerMsg>,
    cancel: &AtomicBool,
    pause: Option<&AtomicBool>,
) -> Result<RunSummary, String> {
    let started = std::time::Instant::now();

    stage(tx, "Loading checkpoint");
    log(
        tx,
        started,
        LogLevel::Info,
        format!("Loading checkpoint from {}", cfg.model_dir),
    );
    let mut model = t4_models::from_pretrained(&cfg.model_dir).map_err(err)?;
    let model_cfg = model.config().clone();
    log(
        tx,
        started,
        LogLevel::Ok,
        format!(
            "Loaded {} ({} layers, hidden {}, vocab {}, {:.2}M parameters)",
            cfg.model_dir,
            model_cfg.num_hidden_layers,
            model_cfg.hidden_size,
            model_cfg.vocab_size,
            model.num_parameters() as f64 / 1e6
        ),
    );

    // -- adapters ----------------------------------------------------------
    match cfg.mode {
        Mode::Full => {
            if model.has_lora() || model.has_qlora() {
                return Err(
                    "This checkpoint already carries adapters. Reload the base model \
                            (or merge first) before full fine-tuning."
                        .into(),
                );
            }
            log(
                tx,
                started,
                LogLevel::Info,
                "Mode: full fine-tuning (every weight is trainable)",
            );
        }
        Mode::Lora => {
            let inj = t4_models::lora::enable_lora(
                &mut model,
                &t4_models::lora::LoraConfig {
                    rank: cfg.lora_rank,
                    alpha: cfg.lora_alpha,
                    target_modules: Vec::new(),
                    seed: cfg.seed,
                    dropout: 0.0,
                },
            )
            .map_err(err)?;
            log(
                tx,
                started,
                LogLevel::Info,
                format!(
                    "Mode: {} (rank {}, alpha {}) — {} adapters, {} adapter parameters, \
                     base frozen",
                    Mode::Lora.label(),
                    cfg.lora_rank,
                    cfg.lora_alpha,
                    inj.adapters,
                    inj.adapter_parameters
                ),
            );
        }
        Mode::Qlora => {
            let scheme = t4_quant::FourBitScheme::parse(&cfg.qlora_scheme).map_err(err)?;
            let inj = t4_models::qlora::enable_qlora(
                &mut model,
                &t4_models::qlora::QloraConfig {
                    scheme,
                    group_size: cfg.qlora_group,
                    lora: t4_models::lora::LoraConfig {
                        rank: cfg.lora_rank,
                        alpha: cfg.lora_alpha,
                        target_modules: Vec::new(),
                        seed: cfg.seed,
                        dropout: 0.0,
                    },
                    double_quant: cfg.qlora_double_quant,
                },
            )
            .map_err(err)?;
            if cfg.compact_qlora {
                let n = t4_models::qlora::compact_quantized_base(&mut model).map_err(err)?;
                log(
                    tx,
                    started,
                    LogLevel::Info,
                    format!("Compacted {n} quantized base weights to payload-only storage"),
                );
            }
            log(
                tx,
                started,
                LogLevel::Info,
                format!(
                    "Mode: {} ({} group {}, double quant {}) — {} adapters over a frozen \
                     4-bit base",
                    Mode::Qlora.label(),
                    cfg.qlora_scheme,
                    cfg.qlora_group,
                    cfg.qlora_double_quant,
                    inj.adapters
                ),
            );
        }
    }

    // -- data --------------------------------------------------------------
    stage(tx, "Preparing dataset");
    let tokenizer = t4_models::Tokenizer::from_model_dir(Path::new(&cfg.model_dir)).map_err(err)?;
    let conversations = t4_data::read_conversations(&cfg.dataset_path);
    let mut supervised = Vec::new();
    let mut eval_supervised = Vec::new();
    let mut batches = Vec::new();
    if let Ok(conversations) = &conversations {
        let samples = t4_data::tokenize_conversations(
            conversations,
            &tokenizer,
            cfg.seq_len,
            cfg.assistant_only_loss,
            true,
        )
        .map_err(err)?;
        let pad = tokenizer.pad_token_id().unwrap_or(0);
        let built = if cfg.packing {
            let (blocks, dropped) = t4_data::pack_supervised(&samples, cfg.seq_len).map_err(err)?;
            if dropped > 0 {
                log(
                    tx,
                    started,
                    LogLevel::Warn,
                    format!("{dropped} tail tokens dropped by padding-free packing"),
                );
            }
            t4_data::make_supervised_batches(&blocks, cfg.batch_size, cfg.seed, pad)
        } else {
            t4_data::make_supervised_batches(&samples, cfg.batch_size, cfg.seed, pad)
        }
        .map_err(err)?;
        log(
            tx,
            started,
            LogLevel::Ok,
            format!(
                "Dataset: {} conversations → {} samples → {} batches (assistant-only loss: {})",
                conversations.len(),
                samples.len(),
                built.len(),
                cfg.assistant_only_loss
            ),
        );
        supervised = built
            .iter()
            .map(t4_trainer::TrainingBatch::from_supervised)
            .collect();
        if cfg.validation_split > 0.0 && supervised.len() >= 2 {
            let holdout = ((supervised.len() as f64 * cfg.validation_split).ceil() as usize)
                .clamp(1, supervised.len() - 1);
            eval_supervised = supervised.split_off(supervised.len() - holdout);
            log(
                tx,
                started,
                LogLevel::Info,
                format!(
                    "Validation split: {} train / {} held-out batches",
                    supervised.len(),
                    eval_supervised.len()
                ),
            );
        }
    } else {
        let records = t4_data::read_jsonl(&cfg.dataset_path).map_err(err)?;
        let seqs = t4_data::tokenize_records(&records, &tokenizer).map_err(err)?;
        let sep = tokenizer.token_to_id("Ġ");
        let packed = t4_data::pack_blocks(&seqs, cfg.seq_len, sep).map_err(err)?;
        batches = t4_data::make_batches(&packed, cfg.batch_size, cfg.seed).map_err(err)?;
        if batches.is_empty() {
            return Err(format!(
                "The dataset produced no {}‑token blocks. Add more text or lower the sequence \
                 length.",
                cfg.seq_len
            ));
        }
        log(
            tx,
            started,
            LogLevel::Ok,
            format!(
                "Dataset: {} records → {} blocks of {} tokens → {} batches of [{}, {}]",
                records.len(),
                packed.blocks.len(),
                cfg.seq_len,
                batches.len(),
                cfg.batch_size,
                cfg.seq_len
            ),
        );
        if packed.tokens_dropped > 0 {
            log(
                tx,
                started,
                LogLevel::Warn,
                format!(
                    "{} trailing tokens were dropped (a partial block); add text or lower the \
                     sequence length to use them.",
                    packed.tokens_dropped
                ),
            );
        }
    }

    // -- trainer -----------------------------------------------------------
    let optimizer = match cfg.optimizer.as_str() {
        "adamw8bit" => t4_trainer::OptimizerKind::AdamW8Bit,
        _ => t4_trainer::OptimizerKind::AdamW,
    };
    let per_epoch = if supervised.is_empty() {
        batches.len()
    } else {
        supervised.len()
    };
    let total_steps = (per_epoch * cfg.epochs)
        .div_ceil(cfg.grad_accum.max(1))
        .max(1);
    let schedule = match cfg.scheduler.as_str() {
        "cosine" => t4_trainer::LrSchedule::Cosine,
        "constant" => t4_trainer::LrSchedule::Constant,
        _ => t4_trainer::LrSchedule::LinearWarmup,
    };
    let trainer_cfg = t4_trainer::TrainerConfig {
        mode: cfg.mode.training_mode(),
        epochs: cfg.epochs,
        batch_size: cfg.batch_size,
        gradient_accumulation: cfg.grad_accum,
        learning_rate: cfg.learning_rate,
        schedule,
        warmup_steps: if cfg.warmup_steps == 0 {
            (total_steps / 20).max(1)
        } else {
            cfg.warmup_steps
        },
        max_grad_norm: if cfg.max_grad_norm > 0.0 {
            Some(cfg.max_grad_norm)
        } else {
            None
        },
        checkpoint_every_steps: if cfg.checkpoint_every > 0 {
            Some(cfg.checkpoint_every)
        } else {
            None
        },
        auto_recovery: cfg.resume,
        seed: cfg.seed,
        optimizer,
        assistant_only_loss: cfg.assistant_only_loss,
        gradient_checkpointing: cfg.gradient_checkpointing,
        max_seq_length: Some(cfg.seq_len),
        eval_every_steps: if eval_supervised.is_empty() {
            None
        } else {
            Some(cfg.eval_every_steps.max(1))
        },
        early_stopping_patience: (cfg.early_stopping_patience > 0)
            .then_some(cfg.early_stopping_patience),
        ..Default::default()
    };
    let trainer = t4_trainer::Trainer::new(trainer_cfg);
    trainer.validate().map_err(err)?;

    stage(tx, "Training");
    let mut progress = |p: &t4_trainer::TrainProgress| {
        while pause.is_some_and(|flag| flag.load(Ordering::Relaxed))
            && !cancel.load(Ordering::Relaxed)
        {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let _ = tx.send(WorkerMsg::Progress(Progress {
            epoch: p.epoch,
            epochs: p.epochs,
            micro_step: p.micro_step,
            total_micros: p.total_micros,
            optimizer_step: p.optimizer_step,
            total_steps: p.total_steps,
            loss: p.loss,
            eval_loss: p.eval_loss,
            learning_rate: p.lr,
            grad_norm: p.grad_norm,
            elapsed_secs: p.elapsed_secs,
            tokens_per_sec: p.tokens_per_sec,
            steps_per_sec: p.steps_per_sec,
            memory_bytes: p.memory_bytes,
        }));
        if cancel.load(Ordering::Relaxed) {
            t4_trainer::TrainControl::Stop
        } else {
            t4_trainer::TrainControl::Continue
        }
    };
    let run = if !supervised.is_empty() {
        trainer
            .train_supervised_with_eval(
                &mut model,
                &supervised,
                &eval_supervised,
                Some(cfg.output_dir.as_str()),
                &mut progress,
            )
            .map_err(err)?
    } else {
        trainer
            .train_with_callback(
                &model,
                &batches,
                Some(cfg.output_dir.as_str()),
                &mut progress,
            )
            .map_err(err)?
    };

    if run.cancelled {
        log(
            tx,
            started,
            LogLevel::Warn,
            "Stop requested — the weights trained so far were saved.",
        );
    }
    let losses = &run.micro_losses;
    let final_loss = losses.last().copied().unwrap_or(f64::NAN);
    let best_loss = losses.iter().copied().fold(f64::INFINITY, f64::min);
    log(
        tx,
        started,
        LogLevel::Ok,
        format!(
            "Training finished: {} optimizer steps, {} micro-batches, final loss {:.4}",
            run.steps_done,
            losses.len(),
            final_loss
        ),
    );

    // -- artifacts ---------------------------------------------------------
    stage(tx, "Saving artifacts");
    let mut artifacts = Vec::new();
    match cfg.mode {
        Mode::Lora | Mode::Qlora => {
            let dir = Path::new(&cfg.output_dir).join("adapter");
            let dir_s = dir.to_string_lossy().into_owned();
            if cfg.mode == Mode::Lora {
                t4_models::lora::save_lora_adapter(&model, &dir_s).map_err(err)?;
            } else {
                t4_models::qlora::save_qlora_adapter(&model, &dir_s).map_err(err)?;
            }
            log(
                tx,
                started,
                LogLevel::Ok,
                format!("Adapter saved to {dir_s}"),
            );
            artifacts.push(dir_s);
        }
        Mode::Full => {
            let dir = Path::new(&cfg.output_dir).join("model");
            let dir_s = dir.to_string_lossy().into_owned();
            t4_models::export::to_safetensors(&model, &dir_s).map_err(err)?;
            t4_models::export::copy_tokenizer(&cfg.model_dir, &dir_s).map_err(err)?;
            log(
                tx,
                started,
                LogLevel::Ok,
                format!("Fine-tuned model saved to {dir_s}"),
            );
            artifacts.push(dir_s);
        }
    }

    if let Some(format) = &cfg.export_after {
        stage(tx, "Exporting");
        let out = match format.as_str() {
            "gguf" => Path::new(&cfg.output_dir).join("model.gguf"),
            _ => Path::new(&cfg.output_dir).join("model-hf"),
        };
        let out_s = out.to_string_lossy().into_owned();
        export_trained(
            &mut model,
            cfg.mode,
            format,
            &out_s,
            &cfg.export_name,
            false,
        )
        .map_err(|e| e.to_string())?;
        if format == "safetensors" {
            t4_models::export::copy_tokenizer(&cfg.model_dir, &out_s).map_err(err)?;
        }
        log(
            tx,
            started,
            LogLevel::Ok,
            format!("Exported {format} to {out_s}"),
        );
        artifacts.push(out_s);
    }

    Ok(RunSummary {
        cancelled: run.cancelled,
        steps: run.steps_done,
        micros: losses.len(),
        final_loss,
        best_loss,
        epoch_losses: run.epoch_losses,
        eval_losses: run.eval_losses,
        artifacts,
        elapsed_secs: started.elapsed().as_secs_f64(),
    })
}

fn export_trained(
    model: &mut t4_models::CausalLM,
    mode: Mode,
    format: &str,
    out: &str,
    name: &str,
    f16: bool,
) -> Result<(), Error> {
    match mode {
        Mode::Lora => {
            t4_models::lora::merge_lora(model)?;
        }
        Mode::Qlora => {
            t4_models::qlora::merge_qlora(model)?;
        }
        Mode::Full => {}
    }
    match format {
        "safetensors" => {
            t4_models::export::to_safetensors(model, out)?;
        }
        _ => {
            t4_models::export::to_gguf(model, out, name, f16)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Export page
// ---------------------------------------------------------------------------

pub fn run_export(cfg: &ExportConfig, tx: &Sender<WorkerMsg>) -> Result<Vec<String>, String> {
    let started = std::time::Instant::now();
    stage(tx, "Loading checkpoint");
    log(
        tx,
        started,
        LogLevel::Info,
        format!("Loading checkpoint from {}", cfg.model_dir),
    );
    let mut model = t4_models::from_pretrained(&cfg.model_dir).map_err(err)?;
    log(
        tx,
        started,
        LogLevel::Ok,
        format!(
            "Loaded {} ({} parameters)",
            cfg.model_dir,
            model.num_parameters()
        ),
    );

    if !cfg.adapter_dir.trim().is_empty() {
        let adapter = Path::new(&cfg.adapter_dir);
        let qlora = adapter.join("quant_config.json").exists();
        if qlora {
            t4_models::qlora::load_qlora_adapter(&mut model, &cfg.adapter_dir).map_err(err)?;
            let r = t4_models::qlora::merge_qlora(&mut model).map_err(err)?;
            log(
                tx,
                started,
                LogLevel::Ok,
                format!("Merged {} QLoRA adapters", r.targets_merged),
            );
        } else {
            t4_models::lora::load_lora_adapter(&mut model, &cfg.adapter_dir).map_err(err)?;
            let r = t4_models::lora::merge_lora(&mut model).map_err(err)?;
            log(
                tx,
                started,
                LogLevel::Ok,
                format!("Merged {} LoRA adapters", r.targets_merged),
            );
        }
    }

    stage(tx, "Exporting");
    if cfg.format == "safetensors" {
        t4_models::export::to_safetensors(&model, &cfg.out).map_err(err)?;
        t4_models::export::copy_tokenizer(&cfg.model_dir, &cfg.out).map_err(err)?;
    } else {
        t4_models::export::to_gguf(&model, &cfg.out, &cfg.name, cfg.f16).map_err(err)?;
    }
    log(
        tx,
        started,
        LogLevel::Ok,
        format!("Exported {} to {}", cfg.format, cfg.out),
    );
    Ok(vec![cfg.out.clone()])
}

// ---------------------------------------------------------------------------
// Demo workspace + model inspection
// ---------------------------------------------------------------------------

/// Write a demo checkpoint + dataset into `root`.
pub fn create_demo_workspace(root: &Path) -> Result<(), String> {
    t4_models::demo::write_demo_checkpoint(root.join("model")).map_err(err)?;
    t4_data::demo::write_demo_jsonl(root.join("dataset.jsonl"), 120).map_err(err)?;
    Ok(())
}

#[derive(Debug, Clone, Default)]
pub struct ModelSummary {
    pub architecture: String,
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub context: usize,
    pub params_estimate: u64,
    pub params_exact: bool,
    pub bytes_on_disk: u64,
    pub has_tokenizer: bool,
    pub has_adapter: bool,
    pub has_quant: bool,
    pub dtype: Option<String>,
}

/// Read `config.json` and the directory's file sizes without loading weights.
pub fn inspect_model(dir: &str) -> Result<ModelSummary, String> {
    let root = Path::new(dir);
    let cfg_path = root.join("config.json");
    let raw =
        std::fs::read_to_string(&cfg_path).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
    let v: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("config.json: {e}"))?;
    let get_usize = |key: &str| v.get(key).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let architecture = v
        .get("model_type")
        .and_then(|x| x.as_str())
        .or_else(|| {
            v.get("architectures")
                .and_then(|a| a.as_array())
                .and_then(|a| a.first())
                .and_then(|x| x.as_str())
        })
        .unwrap_or("unknown")
        .to_string();
    let hidden = get_usize("hidden_size").max(get_usize("n_embd"));
    let layers = get_usize("num_hidden_layers").max(get_usize("n_layer"));
    let heads = get_usize("num_attention_heads").max(get_usize("n_head"));
    let kv_heads = {
        let kv = get_usize("num_key_value_heads");
        if kv == 0 {
            heads
        } else {
            kv
        }
    };
    let vocab = get_usize("vocab_size");
    let context = get_usize("max_position_embeddings").max(get_usize("n_positions"));
    let intermediate = get_usize("intermediate_size").max(get_usize("n_inner"));
    let head_dim = v
        .get("head_dim")
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .unwrap_or_else(|| hidden.checked_div(heads).unwrap_or(0));
    let tied = v
        .get("tie_word_embeddings")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let per_layer = hidden * q_dim
        + 2 * hidden * kv_dim
        + q_dim * hidden
        + 3 * hidden * intermediate
        + 2 * hidden;
    let mut params = (vocab * hidden) as u64 + (layers * per_layer) as u64 + hidden as u64;
    if !tied {
        params += (vocab * hidden) as u64;
    }

    let mut bytes_on_disk = 0u64;
    let mut has_tokenizer = false;
    let mut exact_params = 0u64;
    let mut exact = false;
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.ends_with(".safetensors") {
                if let Ok(meta) = entry.metadata() {
                    bytes_on_disk += meta.len();
                }
                if let Some(count) = safetensors_param_count(&entry.path()) {
                    exact_params += count;
                    exact = true;
                }
            }
            if name == "tokenizer.json" {
                has_tokenizer = true;
            }
        }
    }
    Ok(ModelSummary {
        architecture,
        layers,
        hidden,
        heads,
        kv_heads,
        vocab,
        context,
        params_estimate: if exact { exact_params } else { params },
        params_exact: exact,
        bytes_on_disk,
        has_tokenizer,
        has_adapter: root.join("adapter_config.json").exists(),
        has_quant: root.join("quant_config.json").exists(),
        dtype: v
            .get("torch_dtype")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string()),
    })
}

/// Count parameters from a safetensors header without loading the weights.
fn safetensors_param_count(path: &Path) -> Option<u64> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len).ok()?;
    let len = u64::from_le_bytes(len) as usize;
    if len == 0 || len > 64 * 1024 * 1024 {
        return None;
    }
    let mut header = vec![0u8; len];
    file.read_exact(&mut header).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&header).ok()?;
    let mut total = 0u64;
    for (name, tensor) in v.as_object()? {
        if name == "__metadata__" {
            continue;
        }
        let shape = tensor.get("shape")?.as_array()?;
        let numel = shape
            .iter()
            .try_fold(1u64, |acc, dim| dim.as_u64().map(|d| acc.saturating_mul(d)))?;
        total = total.saturating_add(numel);
    }
    Some(total)
}

pub fn human_count(n: u64) -> String {
    match n {
        0..=999 => format!("{n}"),
        1_000..=999_999 => format!("{:.1}K", n as f64 / 1e3),
        1_000_000..=999_999_999 => format!("{:.2}M", n as f64 / 1e6),
        _ => format!("{:.2}B", n as f64 / 1e9),
    }
}

pub fn human_bytes(n: u64) -> String {
    match n {
        0..=1023 => format!("{n} B"),
        1024..=1_048_575 => format!("{:.1} KiB", n as f64 / 1024.0),
        1_048_576..=1_073_741_823 => format!("{:.1} MiB", n as f64 / 1_048_576.0),
        _ => format!("{:.2} GiB", n as f64 / 1_073_741_824.0),
    }
}

// ---------------------------------------------------------------------------
// Headless self-test
// ---------------------------------------------------------------------------

/// Run the full Studio pipeline (demo checkpoint → LoRA → adapter) without
/// a display. Returns a human-readable report.
pub fn selftest() -> Result<String, String> {
    let root = std::env::temp_dir().join(format!("t4-studio-selftest-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    create_demo_workspace(&root)?;
    let cfg = JobConfig {
        model_dir: root.join("model").to_string_lossy().into_owned(),
        dataset_path: root.join("dataset.jsonl").to_string_lossy().into_owned(),
        output_dir: root.join("output").to_string_lossy().into_owned(),
        mode: Mode::Lora,
        epochs: 1,
        batch_size: 2,
        grad_accum: 2,
        learning_rate: 1e-2,
        seq_len: 16,
        lora_rank: 8,
        lora_alpha: 16.0,
        qlora_group: 64,
        qlora_scheme: "nf4".into(),
        qlora_double_quant: false,
        optimizer: "adamw".into(),
        seed: 42,
        max_grad_norm: 1.0,
        checkpoint_every: 0,
        resume: false,
        export_after: Some("gguf".into()),
        export_name: "t4-studio-selftest".into(),
        assistant_only_loss: false,
        gradient_checkpointing: false,
        packing: false,
        compact_qlora: true,
        validation_split: 0.0,
        eval_every_steps: 1,
        warmup_steps: 0,
        scheduler: "linear_warmup".into(),
        early_stopping_patience: 0,
    };
    let (tx, _rx) = std::sync::mpsc::channel();
    let cancel = AtomicBool::new(false);
    let summary = run_training(&cfg, &tx, &cancel)?;
    let adapter = root.join("output/adapter/adapter_model.safetensors");
    let gguf = root.join("output/model.gguf");
    if !adapter.is_file() {
        return Err(format!("adapter not written at {}", adapter.display()));
    }
    if !gguf.is_file() {
        return Err(format!("gguf not written at {}", gguf.display()));
    }
    if !(summary.final_loss.is_finite()) {
        return Err("training produced a non-finite loss".into());
    }
    let info = inspect_model(&cfg.model_dir)?;
    let report = format!(
        "T4 Studio self-test OK\n  checkpoint: {} layers, hidden {}, {}{} parameters\n  \
         training: {} micro-batches, final loss {:.4}, {} steps\n  adapter: {}\n  gguf: {}",
        info.layers,
        info.hidden,
        if info.params_exact { "" } else { "~" },
        human_count(info.params_estimate),
        summary.micros,
        summary.final_loss,
        summary.steps,
        adapter.display(),
        gguf.display()
    );
    let _ = std::fs::remove_dir_all(&root);
    Ok(report)
}

/// Resolve the default demo workspace path next to the current directory.
pub fn default_demo_root() -> PathBuf {
    crate::settings::data_dir().join("demo")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selftest_trains_and_exports() {
        let report = selftest().expect("studio pipeline");
        assert!(report.contains("self-test OK"), "{report}");
        assert!(report.contains("final loss"), "{report}");
    }

    #[test]
    fn inspect_reads_demo_config() {
        let dir = std::env::temp_dir().join(format!("t4-studio-inspect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        t4_models::demo::write_demo_checkpoint(&dir).unwrap();
        let info = inspect_model(dir.to_str().unwrap()).unwrap();
        assert_eq!(info.layers, 2);
        assert_eq!(info.hidden, 16);
        assert_eq!(info.vocab, 97);
        assert!(info.params_estimate > 0);
        assert!(info.has_tokenizer);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn human_units_are_readable() {
        assert_eq!(human_count(999), "999");
        assert_eq!(human_count(1_500_000), "1.50M");
        assert_eq!(human_bytes(2048), "2.0 KiB");
    }
}
