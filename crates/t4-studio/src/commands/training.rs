//! Training start/pause/resume/stop and the live status snapshot.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use t4_studio_api::{Experiment, StartTrainingRequest, TrainingConfig, TrainingStatus};
use tauri::State;

use crate::commands::experiments;
use crate::events;
use crate::pipeline::{self, JobConfig, Mode};
use crate::settings;
use crate::state::AppState;
use crate::util;

fn status_idle() -> TrainingStatus {
    TrainingStatus {
        state: "idle".into(),
        can_pause: false,
        can_resume: false,
        can_stop: false,
        ..Default::default()
    }
}

fn to_job(cfg: &TrainingConfig) -> Result<JobConfig, String> {
    if cfg.model_dir.trim().is_empty() {
        return Err("Select a model directory.".into());
    }
    if cfg.dataset_path.trim().is_empty() {
        return Err("Select a dataset.".into());
    }
    let model = PathBuf::from(&cfg.model_dir);
    if !model.join("config.json").is_file() {
        return Err(format!(
            "{}: config.json not found — choose a model directory",
            cfg.model_dir
        ));
    }
    if !PathBuf::from(&cfg.dataset_path).is_file() {
        return Err(format!("{}: dataset not found", cfg.dataset_path));
    }
    if cfg.epochs == 0 || cfg.batch_size == 0 || cfg.grad_accum == 0 {
        return Err("Epochs, batch size and gradient accumulation must be at least 1.".into());
    }
    if cfg.learning_rate <= 0.0 || !cfg.learning_rate.is_finite() {
        return Err("Learning rate must be a positive number.".into());
    }
    if cfg.seq_len < 2 {
        return Err("Sequence length must be at least 2.".into());
    }
    if cfg.lora_rank == 0 {
        return Err("LoRA rank must be at least 1.".into());
    }
    if !(0.0..0.9).contains(&cfg.validation_split) {
        return Err("Validation split must be between 0% and 90%.".into());
    }
    if !matches!(
        cfg.scheduler.as_str(),
        "linear_warmup" | "cosine" | "constant"
    ) {
        return Err(format!("Unknown learning-rate schedule: {}", cfg.scheduler));
    }
    if cfg.early_stopping_patience > 0 && cfg.validation_split <= 0.0 {
        return Err("Early stopping needs a validation split above 0%.".into());
    }
    if cfg.device != "cpu" {
        return Err(
            "CUDA training is not implemented in this build. The trainer runs on the CPU; \
             GPU monitoring is available on the Devices page."
                .into(),
        );
    }
    if cfg.precision != "f32" {
        return Err(
            "Only f32 training is supported by the current trainer. Other precisions are \
             unavailable rather than silently ignored."
                .into(),
        );
    }
    let output = PathBuf::from(&cfg.output_dir);
    if cfg.output_dir.trim().is_empty() {
        return Err("Choose an output directory.".into());
    }
    std::fs::create_dir_all(&output).map_err(|e| format!("{}: {e}", output.display()))?;
    let export_after = if cfg.export_after.trim().is_empty() {
        None
    } else {
        Some(cfg.export_after.clone())
    };
    Ok(JobConfig {
        model_dir: cfg.model_dir.clone(),
        dataset_path: cfg.dataset_path.clone(),
        output_dir: cfg.output_dir.clone(),
        mode: Mode::parse(&cfg.mode),
        epochs: cfg.epochs,
        batch_size: cfg.batch_size,
        grad_accum: cfg.grad_accum,
        learning_rate: cfg.learning_rate,
        seq_len: cfg.seq_len,
        lora_rank: cfg.lora_rank,
        lora_alpha: cfg.lora_alpha,
        qlora_group: cfg.qlora_group,
        qlora_scheme: cfg.qlora_scheme.clone(),
        qlora_double_quant: cfg.qlora_double_quant,
        optimizer: cfg.optimizer.clone(),
        seed: cfg.seed,
        max_grad_norm: cfg.max_grad_norm,
        checkpoint_every: cfg.checkpoint_every,
        resume: cfg.resume,
        export_after,
        export_name: if cfg.export_name.trim().is_empty() {
            "t4-export".into()
        } else {
            cfg.export_name.clone()
        },
        assistant_only_loss: cfg.assistant_only_loss,
        gradient_checkpointing: cfg.gradient_checkpointing,
        packing: cfg.packing,
        compact_qlora: cfg.compact_qlora,
        validation_split: cfg.validation_split,
        eval_every_steps: cfg.eval_every_steps.max(1),
        warmup_steps: cfg.warmup_steps,
        scheduler: cfg.scheduler.clone(),
        early_stopping_patience: cfg.early_stopping_patience,
    })
}

fn experiment_name(cfg: &TrainingConfig) -> String {
    let raw = cfg.experiment_name.trim();
    if !raw.is_empty() {
        return raw.to_string();
    }
    let model = PathBuf::from(&cfg.model_dir)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("run")
        .to_string();
    format!("{}-{}", cfg.mode, model)
}

#[tauri::command]
pub fn start_training(
    state: State<'_, AppState>,
    req: StartTrainingRequest,
) -> Result<TrainingStatus, String> {
    let cfg = req.config;
    let job = to_job(&cfg)?;
    {
        let runtime = state
            .training
            .lock()
            .map_err(|_| "training state poisoned".to_string())?;
        if runtime.is_active() {
            return Err("A training run is already active. Pause or stop it first.".into());
        }
    }

    let id = util::unique_id(&experiment_name(&cfg));
    let started_at_ms = util::now_ms();
    let exp = Experiment {
        id: id.clone(),
        name: experiment_name(&cfg),
        status: "running".into(),
        started_at_ms,
        finished_at_ms: None,
        config: cfg.clone(),
        final_loss: None,
        best_loss: None,
        steps: 0,
        micros: 0,
        elapsed_secs: 0.0,
        output_dir: cfg.output_dir.clone(),
        artifacts: Vec::new(),
        error: None,
        loss_series: Vec::new(),
        eval_losses: Vec::new(),
        epoch_losses: Vec::new(),
    };
    experiments::save(&exp)?;

    let cancel = Arc::new(AtomicBool::new(false));
    let pause = Arc::new(AtomicBool::new(false));
    let status = TrainingStatus {
        state: "running".into(),
        experiment_id: Some(id.clone()),
        message: Some("Starting".into()),
        started_at_ms: Some(started_at_ms),
        epochs: cfg.epochs,
        learning_rate: Some(cfg.learning_rate),
        can_pause: true,
        can_resume: false,
        can_stop: true,
        ..Default::default()
    };
    {
        let mut runtime = state
            .training
            .lock()
            .map_err(|_| "training state poisoned".to_string())?;
        runtime.status = status.clone();
        runtime.cancel = Some(cancel.clone());
        runtime.pause = Some(pause.clone());
        runtime.experiment_id = Some(id.clone());
        runtime.losses.clear();
        runtime.started = Some(std::time::Instant::now());
    }

    state.log(
        "info",
        "training",
        format!(
            "Starting {} run {} on {}",
            cfg.mode.to_uppercase(),
            id,
            cfg.model_dir
        ),
    );
    state.emit_status();
    state.emit(events::EXPERIMENTS_CHANGED);

    let (tx, rx) = std::sync::mpsc::channel();
    pipeline::spawn_training_controlled(job, tx, cancel, Some(pause));
    let app = state
        .app
        .get()
        .cloned()
        .ok_or_else(|| "application handle is not ready".to_string())?;
    std::thread::spawn(move || events::forward_training(app, rx, exp));
    Ok(status)
}

#[tauri::command]
pub fn pause_training(state: State<'_, AppState>) -> Result<TrainingStatus, String> {
    let mut runtime = state
        .training
        .lock()
        .map_err(|_| "training state poisoned".to_string())?;
    if runtime.status.state != "running" {
        return Err("No running training job to pause.".into());
    }
    if let Some(pause) = &runtime.pause {
        pause.store(true, Ordering::Relaxed);
    }
    runtime.status.state = "paused".into();
    runtime.status.message = Some("Paused".into());
    runtime.status.can_pause = false;
    runtime.status.can_resume = true;
    let status = runtime.status.clone();
    drop(runtime);
    state.log("info", "training", "Training paused");
    state.emit_status();
    Ok(status)
}

#[tauri::command]
pub fn resume_training(state: State<'_, AppState>) -> Result<TrainingStatus, String> {
    let mut runtime = state
        .training
        .lock()
        .map_err(|_| "training state poisoned".to_string())?;
    if runtime.status.state != "paused" {
        return Err("The training job is not paused.".into());
    }
    if let Some(pause) = &runtime.pause {
        pause.store(false, Ordering::Relaxed);
    }
    runtime.status.state = "running".into();
    runtime.status.message = Some("Resumed".into());
    runtime.status.can_pause = true;
    runtime.status.can_resume = false;
    let status = runtime.status.clone();
    drop(runtime);
    state.log("info", "training", "Training resumed");
    state.emit_status();
    Ok(status)
}

#[tauri::command]
pub fn stop_training(state: State<'_, AppState>) -> Result<TrainingStatus, String> {
    let mut runtime = state
        .training
        .lock()
        .map_err(|_| "training state poisoned".to_string())?;
    if !runtime.is_active() {
        return Err("No active training job to stop.".into());
    }
    if let Some(cancel) = &runtime.cancel {
        cancel.store(true, Ordering::Relaxed);
    }
    if let Some(pause) = &runtime.pause {
        pause.store(false, Ordering::Relaxed);
    }
    runtime.status.message = Some("Stopping — the weights trained so far will be saved".into());
    runtime.status.can_pause = false;
    runtime.status.can_resume = false;
    runtime.status.can_stop = false;
    let status = runtime.status.clone();
    drop(runtime);
    state.log("warn", "training", "Stop requested");
    state.emit_status();
    Ok(status)
}

#[tauri::command]
pub fn get_training_status(state: State<'_, AppState>) -> Result<TrainingStatus, String> {
    let runtime = state
        .training
        .lock()
        .map_err(|_| "training state poisoned".to_string())?;
    if runtime.status.state == "idle" {
        return Ok(status_idle());
    }
    Ok(runtime.status.clone())
}

/// Convenience used by the dashboard: the last run summary, or idle.
pub fn current_status(state: &AppState) -> TrainingStatus {
    state
        .training
        .lock()
        .map(|t| t.status.clone())
        .unwrap_or_else(|_| status_idle())
}

pub fn default_config(settings: &t4_studio_api::AppSettings) -> TrainingConfig {
    let mut cfg = settings.last_training.clone();
    if cfg.output_dir.trim().is_empty() {
        cfg.output_dir = settings.output_dir.clone();
    }
    if cfg.export_name.trim().is_empty() {
        cfg.export_name = "t4-export".into();
    }
    cfg
}

/// Store the latest form values so the Training page survives navigation.
pub fn remember(state: &AppState, cfg: &TrainingConfig) {
    let mut settings = state.settings();
    settings.last_training = cfg.clone();
    state.replace_settings(settings);
}

pub fn ensure_output_dir(settings: &t4_studio_api::AppSettings) -> Result<(), String> {
    settings::ensure_dir(&PathBuf::from(&settings.output_dir))
}
