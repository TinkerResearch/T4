//! Event names and the worker-message forwarder.

use std::sync::mpsc::Receiver;

use t4_studio_api::{Experiment, ProgressEvent};
use tauri::{AppHandle, Manager};

use crate::commands::experiments;
use crate::host;
use crate::pipeline::{LogLevel, WorkerMsg};
use crate::state::AppState;
use crate::util;

pub const LOG: &str = "t4://log";
pub const TRAINING_STATUS: &str = "t4://training-status";
pub const TRAINING_PROGRESS: &str = "t4://training-progress";
pub const MODELS_CHANGED: &str = "t4://models-changed";
pub const DATASETS_CHANGED: &str = "t4://datasets-changed";
pub const EXPERIMENTS_CHANGED: &str = "t4://experiments-changed";
pub const CHECKPOINTS_CHANGED: &str = "t4://checkpoints-changed";
pub const EVALUATIONS_CHANGED: &str = "t4://evaluations-changed";
pub const SETTINGS_CHANGED: &str = "t4://settings-changed";

fn level_name(level: LogLevel) -> &'static str {
    match level {
        LogLevel::Info | LogLevel::Ok => "info",
        LogLevel::Warn => "warn",
        LogLevel::Error => "error",
    }
}

pub fn forward_training(app: AppHandle, rx: Receiver<WorkerMsg>, mut exp: Experiment) {
    let state = app.state::<AppState>();
    let mut last_gpu = std::time::Instant::now()
        .checked_sub(std::time::Duration::from_secs(5))
        .unwrap_or_else(std::time::Instant::now);

    while let Ok(msg) = rx.recv() {
        match msg {
            WorkerMsg::Log(line) => {
                state.log(level_name(line.level), "training", line.text);
            }
            WorkerMsg::Stage(stage) => {
                if let Ok(mut runtime) = state.training.lock() {
                    runtime.status.message = Some(stage.clone());
                }
                state.log("info", "training", stage);
                state.emit_status();
            }
            WorkerMsg::Progress(p) => {
                let sample = if last_gpu.elapsed() >= std::time::Duration::from_millis(1000) {
                    last_gpu = std::time::Instant::now();
                    Some(host::sample_gpu(0))
                } else {
                    None
                };
                let mut event = None;
                if let Ok(mut runtime) = state.training.lock() {
                    let experiment_id = runtime
                        .experiment_id
                        .clone()
                        .unwrap_or_else(|| exp.id.clone());
                    runtime.losses.push(p.loss);
                    if runtime.losses.len() > 4000 {
                        let drop = runtime.losses.len() - 4000;
                        runtime.losses.drain(0..drop);
                    }
                    let s = &mut runtime.status;
                    if s.state != "paused" {
                        s.state = "running".into();
                    }
                    s.epoch = p.epoch;
                    s.epochs = p.epochs;
                    s.step = p.optimizer_step;
                    s.total_steps = p.total_steps;
                    s.micro_step = p.micro_step;
                    s.total_micros = p.total_micros;
                    s.loss = Some(p.loss);
                    if p.eval_loss.is_some() {
                        s.eval_loss = p.eval_loss;
                    }
                    s.learning_rate = Some(p.learning_rate);
                    s.grad_norm = p.grad_norm;
                    s.tokens_per_sec = Some(p.tokens_per_sec);
                    s.elapsed_secs = p.elapsed_secs;
                    s.best_loss = Some(s.best_loss.map(|b| b.min(p.loss)).unwrap_or(p.loss));
                    s.eta_secs = if p.micro_step > 0 && p.total_micros > p.micro_step {
                        Some(
                            p.elapsed_secs * (p.total_micros - p.micro_step) as f64
                                / p.micro_step as f64,
                        )
                    } else {
                        None
                    };
                    if let Some(sample) = sample {
                        if sample.utilization_percent.is_some() {
                            s.gpu_utilization = sample.utilization_percent;
                        }
                        if sample.used_memory.is_some() {
                            s.vram_used = sample.used_memory;
                        }
                    }
                    event = Some(ProgressEvent {
                        experiment_id,
                        status: s.clone(),
                        loss: p.loss,
                        micro_step: p.micro_step,
                        total_micros: p.total_micros,
                    });
                }
                if let Some(event) = event {
                    state.emit_progress(&event);
                    state.emit_status();
                }
            }
            WorkerMsg::Finished(summary) => {
                let now = util::now_ms();
                exp.status = if summary.cancelled {
                    "stopped".into()
                } else {
                    "finished".into()
                };
                exp.finished_at_ms = Some(now);
                exp.final_loss = Some(summary.final_loss);
                exp.best_loss = Some(summary.best_loss);
                exp.steps = summary.steps;
                exp.micros = summary.micros;
                exp.elapsed_secs = summary.elapsed_secs;
                exp.artifacts = summary.artifacts.clone();
                exp.eval_losses = summary.eval_losses.clone();
                exp.epoch_losses = summary.epoch_losses.clone();
                let losses = state
                    .training
                    .lock()
                    .map(|t| t.losses.clone())
                    .unwrap_or_default();
                exp.loss_series = losses;
                if let Err(e) = experiments::save(&exp) {
                    state.log("error", "experiments", format!("Saving experiment: {e}"));
                }
                if let Ok(mut runtime) = state.training.lock() {
                    let s = &mut runtime.status;
                    s.state = exp.status.clone();
                    s.message = Some(if summary.cancelled {
                        "Stopped — partial weights saved".into()
                    } else {
                        "Finished".into()
                    });
                    s.finished_at_ms = Some(now);
                    s.loss = Some(summary.final_loss);
                    s.best_loss = Some(summary.best_loss);
                    s.elapsed_secs = summary.elapsed_secs;
                    s.can_pause = false;
                    s.can_resume = false;
                    s.can_stop = false;
                    s.eta_secs = None;
                    runtime.cancel = None;
                    runtime.pause = None;
                    runtime.started = None;
                }
                state.log(
                    if summary.cancelled { "warn" } else { "info" },
                    "training",
                    format!(
                        "Run {} {}: {} steps, final loss {:.4}",
                        exp.id, exp.status, summary.steps, summary.final_loss
                    ),
                );
                if !summary.artifacts.is_empty() {
                    state.log(
                        "info",
                        "training",
                        format!("Artifacts: {}", summary.artifacts.join(", ")),
                    );
                }
                state.emit_status();
                state.emit(EXPERIMENTS_CHANGED);
                state.emit(CHECKPOINTS_CHANGED);
                break;
            }
            WorkerMsg::Failed(message) => {
                let now = util::now_ms();
                exp.status = "failed".into();
                exp.finished_at_ms = Some(now);
                exp.error = Some(message.clone());
                let _ = experiments::save(&exp);
                if let Ok(mut runtime) = state.training.lock() {
                    let s = &mut runtime.status;
                    s.state = "failed".into();
                    s.message = Some(message.clone());
                    s.finished_at_ms = Some(now);
                    s.can_pause = false;
                    s.can_resume = false;
                    s.can_stop = false;
                    s.eta_secs = None;
                    runtime.cancel = None;
                    runtime.pause = None;
                    runtime.started = None;
                }
                state.log("error", "training", format!("Run failed: {message}"));
                state.emit_status();
                state.emit(EXPERIMENTS_CHANGED);
                state.emit(CHECKPOINTS_CHANGED);
                break;
            }
        }
    }
}
