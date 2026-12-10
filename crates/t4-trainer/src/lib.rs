//! `t4-trainer` — T4's training engine (Phase 5).
//!
//! The loop, end to end, over a loaded [`CausalLM`]:
//!
//! * **loss** — [`t4_autograd::nn::causal_lm_loss`] (next-token
//!   cross-entropy over every position, gradient-checked in t4-autograd);
//! * **optimizer** — AdamW with bias correction and decoupled weight decay
//!   ([`t4_optim::AdamW`]), driven through an **LR schedule**
//!   ([`LrScheduler`]: constant / linear-warmup+linear-decay / cosine);
//! * **gradient accumulation** — `gradient_accumulation` micro-batches per
//!   optimizer step (loss scaled by 1/accum, so accumulated grads are the
//!   mean gradient — reference semantics), with an epoch-end flush of
//!   partial windows;
//! * **gradient clipping** — global L2 norm at `max_grad_norm`;
//! * **checkpoint / recovery** — [`save_checkpoint`] /
//!   [`restore_checkpoint`] write/read a full training state (model
//!   weights in HF names via the safetensors writer, AdamW moments keyed
//!   by *parameter name*, step/micro counters, LR, loss history) and
//!   `Trainer::train` auto-resumes from the latest checkpoint when
//!   `auto_recovery` is set — deterministically: a resumed run continues
//!   the exact batch walk (the data engine owns shuffling; the trainer
//!   walks `batches` in order, so a mid-training resume lands on the very
//!   micro-batch the original run would have seen next).
//!
//! Phase 6 added **adapter-only training**: `mode = Lora` trains exactly
//! the injected `t4-models` LoRA adapters ([`t4_models::lora::enable_lora`]
//! freezes the whole base — the optimizer provably touches nothing else),
//! and checkpoints carry the adapter weights + adapter-keyed optimizer
//! state ([`save_lora_checkpoint`] / [`restore_lora_checkpoint`]) with the
//! same bit-exact auto-recovery.
//!
//! Phase 7 completes the quantization story: `mode = Qlora` runs the same
//! adapter-only loop **over a group-wise 4-bit quantized base**
//! ([`t4_models::qlora::enable_qlora`] — the model must carry the
//! quantized state + adapters), and [`save_qlora_checkpoint`] /
//! [`restore_qlora_checkpoint`] carry the quantization config alongside
//! the adapter + optimizer state so auto-recovery re-quantizes the base
//! deterministically and resumes bit-exactly. [`OptimizerKind`] selects
//! AdamW (F64 moments, the default — the correctness-first reference) or
//! [`t4_optim::AdamW8Bit`] (block-wise INT8 moment state, the quantized
//! training memory floor); both checkpoint through the same name-keyed
//! state export. Python-side `Trainer` remains a stub until the Phase 11
//! PyO3 API work.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use t4_autograd::nn::{causal_lm_loss, causal_lm_loss_masked};
use t4_autograd::ops::div_scalar;
use t4_autograd::{clip_grad_norm, Var};
use t4_core::{Error, Result};
use t4_distributed::GradientSyncer;
use t4_export::safetensors::{read_file, write_file};
use t4_models::lora::save_lora_adapter;
use t4_models::qlora::QuantConfig;
use t4_models::{CausalLM, QUANT_CONFIG_FILE};
use t4_optim::{AdamLike, AdamW, AdamW8Bit};
use t4_tensor::Tensor;

mod checkpoint;
pub use checkpoint::{
    atomic_write_dir, latest_valid_checkpoint, validate_checkpoint, write_manifest, CheckpointInfo,
    CheckpointManifest, CHECKPOINT_FORMAT_VERSION,
};

/// Which training mode to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrainingMode {
    Pretraining,
    ContinuedPretraining,
    FullFinetuning,
    Lora,
    Qlora,
}

/// Which Adam-family optimizer the loop runs (Phase 7).
///
/// * `AdamW` — F64 moments, the default and the correctness-first
///   reference path (identical to every pre-Phase-7 run, bit for bit);
/// * `AdamW8Bit` — [`t4_optim::AdamW8Bit`], the same update with
///   block-wise INT8-quantized moment state (2 bytes + 16 per 2048
///   elements vs 16 bytes per element) — the quantized-training memory
///   floor, validated against AdamW's trajectory in t4-optim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OptimizerKind {
    AdamW,
    AdamW8Bit,
}

fn default_optimizer() -> OptimizerKind {
    OptimizerKind::AdamW
}

/// LR schedule shapes (see [`LrScheduler`] for the exact curves).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LrSchedule {
    Constant,
    /// Warmup ramp, then linear decay to 0 at `total_steps`.
    LinearWarmup,
    /// Warmup ramp, then cosine decay to 0 at `total_steps`.
    Cosine,
}

fn default_max_steps() -> Option<usize> {
    None
}
fn default_seed() -> u64 {
    42
}
fn default_adam_beta1() -> f64 {
    0.9
}
fn default_adam_beta2() -> f64 {
    0.999
}
fn default_adam_eps() -> f64 {
    1e-8
}
fn default_weight_decay() -> f64 {
    0.01
}
fn default_ignore_index() -> i64 {
    -100
}
fn default_true() -> bool {
    true
}

/// Mirrors the Python `Trainer(...)` constructor (field names follow the
/// reference trainer; the AdamW hyperparameters carry serde defaults so
/// older serialized configs stay valid).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainerConfig {
    pub mode: TrainingMode,
    pub epochs: usize,
    pub batch_size: usize,
    pub gradient_accumulation: usize,
    pub learning_rate: f64,
    pub schedule: LrSchedule,
    pub warmup_steps: usize,
    pub max_grad_norm: Option<f64>,
    /// Save a checkpoint every N optimizer steps.
    pub checkpoint_every_steps: Option<usize>,
    /// Resume automatically from the latest checkpoint on failure.
    pub auto_recovery: bool,
    /// Hard cap on total optimizer steps (0 = invalid); `None` = run all
    /// epochs. Mirrors the reference trainer's `max_steps`.
    #[serde(default = "default_max_steps")]
    pub max_steps: Option<usize>,
    /// Data-ordering seed (see `t4-data`'s `make_batches`).
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// The optimizer the loop runs (Phase 7; `adamw` = the pre-Phase-7
    /// reference behavior, `adamw8bit` = quantized moment state).
    #[serde(default = "default_optimizer")]
    pub optimizer: OptimizerKind,
    #[serde(default = "default_adam_beta1")]
    pub adam_beta1: f64,
    #[serde(default = "default_adam_beta2")]
    pub adam_beta2: f64,
    #[serde(default = "default_adam_eps")]
    pub adam_eps: f64,
    #[serde(default = "default_weight_decay")]
    pub weight_decay: f64,
    /// v1.0.2: compute the loss only over assistant tokens (labels
    /// `-100` elsewhere). Requires supervised batches with labels.
    #[serde(default)]
    pub assistant_only_loss: bool,
    /// v1.0.2: recompute block activations in backward (memory for
    /// compute). Set on the model before the loop when true.
    #[serde(default)]
    pub gradient_checkpointing: bool,
    /// v1.0.2: run the eval set every N optimizer steps.
    #[serde(default)]
    pub eval_every_steps: Option<usize>,
    /// v1.0.2: stop after N consecutive evaluations without improvement.
    #[serde(default)]
    pub early_stopping_patience: Option<usize>,
    /// The label value ignored by the loss (the reference convention).
    #[serde(default = "default_ignore_index")]
    pub ignore_index: i64,
    /// v1.0.2: append EOS to assistant turns whose template omitted it.
    #[serde(default = "default_true")]
    pub train_on_eos: bool,
    /// v1.0.2: maximum sequence length used by the data pipeline.
    #[serde(default)]
    pub max_seq_length: Option<usize>,
    /// Keep at most N checkpoints (0/None = all); oldest are pruned.
    #[serde(default)]
    pub save_total_limit: Option<usize>,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        TrainerConfig {
            mode: TrainingMode::Lora,
            epochs: 3,
            batch_size: 2,
            gradient_accumulation: 4,
            learning_rate: 2e-4,
            schedule: LrSchedule::LinearWarmup,
            warmup_steps: 10,
            max_grad_norm: Some(1.0),
            checkpoint_every_steps: None,
            auto_recovery: true,
            max_steps: None,
            seed: 42,
            optimizer: default_optimizer(),
            adam_beta1: 0.9,
            adam_beta2: 0.999,
            adam_eps: 1e-8,
            weight_decay: 0.01,
            assistant_only_loss: false,
            gradient_checkpointing: false,
            eval_every_steps: None,
            early_stopping_patience: None,
            ignore_index: -100,
            train_on_eos: true,
            max_seq_length: None,
            save_total_limit: None,
        }
    }
}

impl TrainerConfig {
    /// A stable fingerprint of every field that changes the mathematics of
    /// training (mode, batch/accum, LR/schedule, optimizer
    /// hyperparameters, masking). Resume validates this so a checkpoint
    /// cannot be silently continued with an incompatible configuration.
    pub fn fingerprint(&self) -> String {
        format!(
            "mode={:?};batch={};accum={};lr={};schedule={:?};warmup={};opt={:?};b1={};b2={};\
             eps={};wd={};assistant_only={};ignore={};seq={:?};grad_ckpt={};eos={}",
            self.mode,
            self.batch_size,
            self.gradient_accumulation,
            self.learning_rate,
            self.schedule,
            self.warmup_steps,
            self.optimizer,
            self.adam_beta1,
            self.adam_beta2,
            self.adam_eps,
            self.weight_decay,
            self.assistant_only_loss,
            self.ignore_index,
            self.max_seq_length,
            self.gradient_checkpointing,
            self.train_on_eos
        )
    }

    /// Refuse a resume whose math-critical configuration differs from the
    /// checkpoint's. Data length/epochs/max_steps may change (that is the
    /// point of extending a run).
    pub fn validate_resume(&self, saved: &TrainerConfig) -> Result<()> {
        if self.fingerprint() != saved.fingerprint() {
            return Err(Error::InvalidArgument(format!(
                "resume configuration differs from the checkpoint:\n  checkpoint: {}\n  current:   {}\n\
                 mode, batch_size, gradient_accumulation, learning_rate, schedule, optimizer, \
                 masking and max_seq_length must match; epochs/max_steps may change",
                saved.fingerprint(),
                self.fingerprint()
            )));
        }
        Ok(())
    }
}

/// The training-loop state serialized into every checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainerState {
    /// Optimizer steps completed globally.
    pub step: usize,
    /// Micro-batches consumed globally (the deterministic walk position).
    pub micro_total: usize,
    /// Learning rate for the next update.
    pub lr: f64,
    /// Every micro-batch loss, in order (the whole run's curve).
    pub micro_losses: Vec<f64>,
    /// Per-epoch mean losses.
    pub epoch_losses: Vec<f64>,
    /// The config the run started with (informational on restore).
    pub config: TrainerConfig,
    /// Validation losses carried across resume (v1.0.2).
    #[serde(default)]
    pub eval_losses: Vec<(usize, f64)>,
    /// Micro-batches accumulated but not yet stepped when the checkpoint
    /// was written (always 0 at a step-boundary checkpoint; recorded so a
    /// future mid-window checkpoint can be honest about the lost window).
    #[serde(default)]
    pub pending_micro: usize,
    /// Dataset walk position: epoch index of the next micro-batch.
    #[serde(default)]
    pub dataset_epoch: usize,
    /// Dataset walk position: batch index within the epoch.
    #[serde(default)]
    pub dataset_batch_index: usize,
}

/// What one `Trainer::train` call did.
#[derive(Debug, Clone)]
pub struct TrainingRun {
    /// Optimizer steps taken **in this call**.
    pub steps_done: usize,
    /// Global optimizer step after the call (including pre-resume ones).
    pub global_step: usize,
    /// Every micro-batch loss of the run (pre-resume ones included).
    pub micro_losses: Vec<f64>,
    /// Mean loss per epoch (full run).
    pub epoch_losses: Vec<f64>,
    /// Checkpoints written during this call.
    pub checkpoints: Vec<PathBuf>,
    /// The checkpoint auto-recovery resumed from, if any.
    pub resumed_from: Option<PathBuf>,
    /// True when a progress callback asked the loop to stop early (the
    /// weights and the final checkpoint are still saved).
    pub cancelled: bool,
    /// Validation losses at the steps they were measured (v1.0.2).
    pub eval_losses: Vec<(usize, f64)>,
    /// Throughput/memory metrics of the run (v1.0.2).
    pub metrics: TrainingMetrics,
}

/// Throughput and memory metrics of a training run (v1.0.2).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrainingMetrics {
    /// Real (non-padding) tokens processed.
    pub tokens_processed: usize,
    /// Wall-clock seconds of the training call.
    pub elapsed_secs: f64,
    /// Optimizer steps taken in this call.
    pub steps_done: usize,
    /// Micro-batches consumed in this call.
    pub micro_batches: usize,
    /// Peak process resident memory in bytes (Linux `/proc`; `None` on
    /// platforms without an equivalent counter).
    pub peak_memory_bytes: Option<u64>,
    /// Average real tokens per second.
    pub avg_tokens_per_sec: f64,
    /// Average optimizer steps per second.
    pub avg_steps_per_sec: f64,
    /// Gradient norm before the last optimizer step.
    pub final_grad_norm: Option<f64>,
    /// Validation losses in measurement order.
    pub eval_losses: Vec<(usize, f64)>,
}

/// Live progress emitted by [`Trainer::train_with_callback`], once per
/// micro-batch.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainProgress {
    /// 1-based epoch of the micro-batch just processed.
    pub epoch: usize,
    /// Configured epoch count.
    pub epochs: usize,
    /// Global micro-batch count (including any resumed prefix).
    pub micro_step: usize,
    /// Planned micro-batches for the whole run.
    pub total_micros: usize,
    /// Optimizer updates completed before this micro-batch.
    pub optimizer_step: usize,
    /// Planned optimizer updates for the whole run.
    pub total_steps: usize,
    /// Loss of the micro-batch just processed.
    pub loss: f64,
    /// Latest validation loss, when an eval set was supplied.
    pub eval_loss: Option<f64>,
    /// Wall-clock seconds since the training call started.
    pub elapsed_secs: f64,
    /// Learning rate used for the next optimizer step.
    pub lr: f64,
    /// Gradient norm of the last optimizer step (None before the first).
    pub grad_norm: Option<f64>,
    /// Real tokens per second since the call started.
    pub tokens_per_sec: f64,
    /// Optimizer steps per second since the call started.
    pub steps_per_sec: f64,
    /// Process resident memory (Linux; None elsewhere).
    pub memory_bytes: Option<u64>,
}

/// What the training loop should do after a progress callback returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainControl {
    Continue,
    Stop,
}

impl TrainingRun {
    /// The most recent micro-batch loss.
    pub fn last_loss(&self) -> f64 {
        *self.micro_losses.last().unwrap_or(&f64::NAN)
    }
}

/// One supervised training batch (v1.0.2).
///
/// `input_ids` is `[batch, seq]`; `labels` carries the next-token target
/// per position with `ignore_index` (-100) where the loss must not look.
/// `attention_mask` (`1` = real, `0` = padding), `position_ids` (per-row
/// positions, restarting at packed boundaries) and `segment_ids` (which
/// packed sample a position belongs to) are optional; when present the
/// trainer builds the additive block-diagonal causal mask.
#[derive(Debug, Clone)]
pub struct TrainingBatch {
    pub input_ids: Tensor,
    pub labels: Option<Tensor>,
    pub attention_mask: Option<Tensor>,
    pub position_ids: Option<Tensor>,
    pub segment_ids: Option<Tensor>,
}

impl TrainingBatch {
    /// A plain next-token batch (labels = inputs; no padding).
    pub fn from_ids(input_ids: Tensor) -> TrainingBatch {
        TrainingBatch {
            input_ids,
            labels: None,
            attention_mask: None,
            position_ids: None,
            segment_ids: None,
        }
    }

    /// From the data engine's padded batch.
    pub fn from_supervised(b: &t4_data::SupervisedBatch) -> TrainingBatch {
        TrainingBatch {
            input_ids: b.input_ids.clone(),
            labels: Some(b.labels.clone()),
            attention_mask: Some(b.attention_mask.clone()),
            position_ids: Some(b.position_ids.clone()),
            segment_ids: Some(b.segment_ids.clone()),
        }
    }

    /// `[batch, seq]`.
    pub fn dims(&self) -> Vec<usize> {
        self.input_ids.dims().to_vec()
    }

    /// The additive `[B,1,S,S]` mask implied by padding and segments.
    pub fn additive_mask(&self) -> Result<Option<Tensor>> {
        if self.attention_mask.is_none() && self.segment_ids.is_none() {
            return Ok(None);
        }
        let am = match &self.attention_mask {
            Some(a) => a.clone(),
            None => Tensor::ones(self.input_ids.shape().clone(), t4_core::DType::I64)?,
        };
        Ok(Some(t4_data::build_attention_mask(
            &am,
            self.segment_ids.as_ref(),
            true,
        )?))
    }

    /// Number of real (non-padding) tokens.
    pub fn token_count(&self) -> usize {
        match &self.attention_mask {
            Some(m) => m.to_f64s().iter().filter(|&&v| v > 0.5).count(),
            None => self.input_ids.numel(),
        }
    }

    /// Forward + masked causal-LM loss for this batch.
    pub fn loss(&self, model: &CausalLM, ignore_index: i64) -> Result<(Var, usize)> {
        let mask = self.additive_mask()?;
        let logits = model.forward_with_options(
            &self.input_ids,
            mask.as_ref(),
            self.position_ids.as_ref(),
        )?;
        let loss = match &self.labels {
            Some(labels) => causal_lm_loss_masked(&logits, labels, ignore_index)?,
            None => causal_lm_loss(&logits, &self.input_ids)?,
        };
        Ok((loss, self.token_count()))
    }
}

/// The two batch streams the generic loop drives (v1.0.2).
enum BatchSource<'a> {
    Ids(&'a [Tensor]),
    Supervised(&'a [TrainingBatch]),
}

impl<'a> BatchSource<'a> {
    fn len(&self) -> usize {
        match self {
            BatchSource::Ids(b) => b.len(),
            BatchSource::Supervised(b) => b.len(),
        }
    }

    fn loss(&self, model: &CausalLM, idx: usize, ignore_index: i64) -> Result<(Var, usize)> {
        match self {
            BatchSource::Ids(b) => {
                let ids = &b[idx];
                let logits = model.forward(ids)?;
                let loss = causal_lm_loss(&logits, ids)?;
                Ok((loss, ids.numel()))
            }
            BatchSource::Supervised(b) => b[idx].loss(model, ignore_index),
        }
    }
}

/// The training engine: drives a [`CausalLM`]'s parameters through AdamW
/// and a schedule, with accumulation, clipping and checkpoint/recovery.
pub struct Trainer {
    pub config: TrainerConfig,
}

impl Trainer {
    /// Build a trainer from a configuration.
    pub fn new(config: TrainerConfig) -> Trainer {
        Trainer { config }
    }

    /// Validate the configuration (used by every entry point).
    pub fn validate(&self) -> Result<()> {
        let c = &self.config;
        if c.epochs == 0 {
            return Err(Error::InvalidArgument("epochs must be >= 1".into()));
        }
        if c.batch_size == 0 {
            return Err(Error::InvalidArgument("batch_size must be >= 1".into()));
        }
        if c.gradient_accumulation == 0 {
            return Err(Error::InvalidArgument(
                "gradient_accumulation must be >= 1".into(),
            ));
        }
        if !(0.0..=1.0).contains(&c.learning_rate) || c.learning_rate <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "learning_rate must be in (0, 1], got {}",
                c.learning_rate
            )));
        }
        if let Some(ms) = c.max_steps {
            if ms == 0 {
                return Err(Error::InvalidArgument(
                    "max_steps must be >= 1 (or null for epochs-bound runs)".into(),
                ));
            }
        }
        if !(0.0..1.0).contains(&c.adam_beta1) || !(0.0..1.0).contains(&c.adam_beta2) {
            return Err(Error::InvalidArgument(format!(
                "adam betas must be in (0, 1), got ({}, {})",
                c.adam_beta1, c.adam_beta2
            )));
        }
        if !(c.adam_eps.is_finite() && c.adam_eps > 0.0) {
            return Err(Error::InvalidArgument(format!(
                "adam_eps must be > 0, got {}",
                c.adam_eps
            )));
        }
        if !(c.weight_decay.is_finite() && c.weight_decay >= 0.0) {
            return Err(Error::InvalidArgument(format!(
                "weight_decay must be >= 0, got {}",
                c.weight_decay
            )));
        }
        if let Some(p) = c.early_stopping_patience {
            if p == 0 {
                return Err(Error::InvalidArgument(
                    "early_stopping_patience must be >= 1 (or null)".into(),
                ));
            }
        }
        if let Some(e) = c.eval_every_steps {
            if e == 0 {
                return Err(Error::InvalidArgument(
                    "eval_every_steps must be >= 1 (or null)".into(),
                ));
            }
        }
        Ok(())
    }

    /// Train `model` on `batches` (the `[batch, seq]` I64 tensors produced
    /// by the data engine — [`t4_data::make_batches`]). Labels are the
    /// inputs themselves (next-token prediction).
    ///
    /// * `out_dir` (created if missing) receives `checkpoint-<step>/`
    ///   directories; with `auto_recovery` a prior run's latest
    ///   checkpoint in that directory is restored first (weights, AdamW
    ///   moments, counters, loss history) and training continues from the
    ///   exact walk position — a resumed full run is bit-identical to an
    ///   uninterrupted one.
    /// * `mode = Lora` trains **adapters only**: the model must carry
    ///   injected LoRA adapters ([`t4_models::lora::enable_lora`]) with the
    ///   whole base frozen; checkpoints store adapter weights + moments.
    /// * Full-parameter modes require an **un-injected** model (merge or
    ///   reload first); QLoRA refuses with the Phase 7 error.
    /// * Every batch must have the config's `batch_size` rows; all batches
    ///   must share one `[B, S]` shape with `S >= 2`.
    pub fn train(
        &self,
        model: &CausalLM,
        batches: &[Tensor],
        out_dir: Option<&str>,
    ) -> Result<TrainingRun> {
        self.validate()?;
        let adapter_mode = self.validate_mode(model)?;
        self.validate_batches(batches)?;

        // The optimizer is chosen by config (Phase 7): the whole loop is
        // generic over the Adam-family surface.
        match self.config.optimizer {
            OptimizerKind::AdamW => self.train_with::<AdamW>(
                model,
                BatchSource::Ids(batches),
                None,
                out_dir,
                adapter_mode,
                None,
                &mut |_| TrainControl::Continue,
            ),
            OptimizerKind::AdamW8Bit => self.train_with::<AdamW8Bit>(
                model,
                BatchSource::Ids(batches),
                None,
                out_dir,
                adapter_mode,
                None,
                &mut |_| TrainControl::Continue,
            ),
        }
    }

    /// Train like [`Trainer::train`], reporting every micro-batch to
    /// `on_progress` and stopping early when it returns [`TrainControl::Stop`].
    ///
    /// The callback runs on the training thread; it must not block. A
    /// stopped run still writes its final checkpoint and returns the
    /// weights trained so far (`TrainingRun::cancelled` is true).
    pub fn train_with_callback<F>(
        &self,
        model: &CausalLM,
        batches: &[Tensor],
        out_dir: Option<&str>,
        mut on_progress: F,
    ) -> Result<TrainingRun>
    where
        F: FnMut(&TrainProgress) -> TrainControl,
    {
        self.validate()?;
        let adapter_mode = self.validate_mode(model)?;
        self.validate_batches(batches)?;
        match self.config.optimizer {
            OptimizerKind::AdamW => self.train_with::<AdamW>(
                model,
                BatchSource::Ids(batches),
                None,
                out_dir,
                adapter_mode,
                None,
                &mut on_progress,
            ),
            OptimizerKind::AdamW8Bit => self.train_with::<AdamW8Bit>(
                model,
                BatchSource::Ids(batches),
                None,
                out_dir,
                adapter_mode,
                None,
                &mut on_progress,
            ),
        }
    }

    /// v1.0.2 supervised training: batches carry `input_ids`, `labels`
    /// (with the ignore index) and optional padding/segment metadata.
    /// Assistant-only loss, packed conversations and activation
    /// checkpointing all enter here.
    pub fn train_supervised(
        &self,
        model: &mut CausalLM,
        batches: &[TrainingBatch],
        out_dir: Option<&str>,
    ) -> Result<TrainingRun> {
        self.train_supervised_with_eval(model, batches, &[], out_dir, &mut |_| {
            TrainControl::Continue
        })
    }

    /// Like [`Trainer::train_supervised`], with a progress callback and an
    /// optional eval set (run every `eval_every_steps`, feeding early
    /// stopping when configured).
    pub fn train_supervised_with_eval(
        &self,
        model: &mut CausalLM,
        batches: &[TrainingBatch],
        eval_batches: &[TrainingBatch],
        out_dir: Option<&str>,
        on_progress: &mut dyn FnMut(&TrainProgress) -> TrainControl,
    ) -> Result<TrainingRun> {
        self.validate()?;
        self.validate_supervised(batches, true)?;
        if !eval_batches.is_empty() {
            self.validate_supervised(eval_batches, false)?;
        }
        let adapter_mode = self.validate_mode(model)?;
        let previous_checkpointing = model.gradient_checkpointing();
        model.set_gradient_checkpointing(self.config.gradient_checkpointing);
        let result = match self.config.optimizer {
            OptimizerKind::AdamW => self.train_with::<AdamW>(
                model,
                BatchSource::Supervised(batches),
                if eval_batches.is_empty() {
                    None
                } else {
                    Some(eval_batches)
                },
                out_dir,
                adapter_mode,
                None,
                on_progress,
            ),
            OptimizerKind::AdamW8Bit => self.train_with::<AdamW8Bit>(
                model,
                BatchSource::Supervised(batches),
                if eval_batches.is_empty() {
                    None
                } else {
                    Some(eval_batches)
                },
                out_dir,
                adapter_mode,
                None,
                on_progress,
            ),
        };
        model.set_gradient_checkpointing(previous_checkpointing);
        result
    }

    /// The supervised-batch guards: rectangular `[batch_size, seq]`,
    /// matching label/mask/position/segment shapes, integer dtypes, and a
    /// non-empty trainable target when the loss is masked.
    fn validate_supervised(&self, batches: &[TrainingBatch], train: bool) -> Result<()> {
        if batches.is_empty() {
            return Err(Error::InvalidArgument(
                "train_supervised: no batches — the data engine produced nothing".into(),
            ));
        }
        let dims0 = batches[0].dims();
        if dims0.len() != 2 {
            return Err(Error::ShapeMismatch {
                expected: vec![self.config.batch_size, 2],
                actual: dims0.to_vec(),
                context: "train_supervised: batches must be [batch, seq]".into(),
            });
        }
        if dims0[1] < 2 {
            return Err(Error::InvalidArgument(format!(
                "train_supervised: seq {} has no next-token pair (needs >= 2)",
                dims0[1]
            )));
        }
        for (i, b) in batches.iter().enumerate() {
            if b.dims() != dims0 {
                return Err(Error::ShapeMismatch {
                    expected: dims0.clone(),
                    actual: b.dims(),
                    context: format!("train_supervised: batch {i} shape differs from batch 0"),
                });
            }
            if !b.input_ids.dtype().is_integer() {
                return Err(Error::InvalidArgument(format!(
                    "train_supervised: batch {i} input_ids must be integer, got {}",
                    b.input_ids.dtype()
                )));
            }
            for (name, t) in [
                ("labels", &b.labels),
                ("attention_mask", &b.attention_mask),
                ("position_ids", &b.position_ids),
                ("segment_ids", &b.segment_ids),
            ] {
                if let Some(t) = t {
                    if t.dims() != dims0 {
                        return Err(Error::ShapeMismatch {
                            expected: dims0.clone(),
                            actual: t.dims().to_vec(),
                            context: format!("train_supervised: batch {i} {name} shape"),
                        });
                    }
                    if !t.dtype().is_integer() {
                        return Err(Error::InvalidArgument(format!(
                            "train_supervised: batch {i} {name} must be integer, got {}",
                            t.dtype()
                        )));
                    }
                }
            }
            if self.config.assistant_only_loss && b.labels.is_none() {
                return Err(Error::InvalidArgument(
                    "assistant_only_loss requires batches with labels — use the \
                     conversational data pipeline (t4_data::tokenize_conversations)"
                        .into(),
                ));
            }
            if train && self.config.assistant_only_loss {
                let Some(labels) = b.labels.as_ref() else {
                    continue;
                };
                if labels
                    .to_f64s()
                    .iter()
                    .all(|&v| v == self.config.ignore_index as f64)
                {
                    return Err(Error::InvalidArgument(format!(
                        "train_supervised: batch {i} has no trainable labels (every position is \
                         the ignore index {ignore})",
                        ignore = self.config.ignore_index
                    )));
                }
            }
        }
        Ok(())
    }

    /// **Phase 9 — data-parallel training** over a process group
    /// ([`t4_distributed::TcpGroup`] between real processes; the
    /// manifest-checked gradient sync happens at every optimizer-step
    /// boundary, before clipping).
    ///
    /// Every participating process calls this with its **own replica** of
    /// the same model and its **own shard** of the batch stream
    /// ([`t4_distributed::shard_batches`] — contiguous, equal shards;
    /// the shards must be equal so the mean of per-rank mean-gradients is
    /// the global mean gradient, exactly what one process computes over
    /// the union). `batches` is this rank's shard, not the global stream.
    ///
    /// The loop is the Phase 5-7 loop with one insertion: at every
    /// optimizer-step boundary the accumulated window gradients are
    /// all-reduced (ring, mean) and written back onto every leaf — so all
    /// replicas stay **bit-identical** after every step — and ranks
    /// barrier between steps to stay in lockstep.
    ///
    /// * `out_dir` checkpoints are **sharded** when `world > 1`
    ///   ([`save_checkpoint_ddp`]): rank 0 writes the weights (identical
    ///   on every rank post-sync) + trainer state + manifest, every rank
    ///   writes its `optimizer-shard-r{rank}.safetensors` slice of the
    ///   optimizer state. `world == 1` writes the ordinary
    ///   single-process layout. Every rank must pass the **same** `out_dir`
    ///   (a shared filesystem, like every other collective-adjacent tool).
    /// * Auto-recovery: every rank restores the latest checkpoint
    ///   independently from the same files — identical bytes in, identical
    ///   state out — and the walk continues in lockstep.
    pub fn train_distributed(
        &self,
        model: &CausalLM,
        batches: &[Tensor],
        out_dir: Option<&str>,
        group: &dyn GradientSyncer,
    ) -> Result<TrainingRun> {
        self.validate()?;
        let adapter_mode = self.validate_mode(model)?;
        self.validate_batches(batches)?;
        match self.config.optimizer {
            OptimizerKind::AdamW => self.train_with::<AdamW>(
                model,
                BatchSource::Ids(batches),
                None,
                out_dir,
                adapter_mode,
                Some(group),
                &mut |_| TrainControl::Continue,
            ),
            OptimizerKind::AdamW8Bit => self.train_with::<AdamW8Bit>(
                model,
                BatchSource::Ids(batches),
                None,
                out_dir,
                adapter_mode,
                Some(group),
                &mut |_| TrainControl::Continue,
            ),
        }
    }

    /// The mode guards shared by [`Trainer::train`] and
    /// [`Trainer::train_distributed`]: which parameter surface the loop
    /// trains (adapters or everything) and the honest refusals. Returns
    /// whether the run is adapter-only.
    fn validate_mode(&self, model: &CausalLM) -> Result<bool> {
        let adapter_mode = matches!(self.config.mode, TrainingMode::Lora | TrainingMode::Qlora);
        match self.config.mode {
            TrainingMode::Lora => {
                if model.lora_parameters().is_empty() {
                    return Err(Error::InvalidArgument(
                        "mode=lora but the model carries no LoRA adapters — inject them first \
                         (t4_models::lora::enable_lora, Phase 6); full-parameter modes \
                         (fullfinetuning) need no adapters"
                            .into(),
                    ));
                }
                // Adapter-only training is a graph property, not a
                // convention: every base parameter must be frozen.
                for (name, w) in model.named_parameters() {
                    if w.requires_grad() {
                        return Err(Error::InvalidArgument(format!(
                            "mode=lora but base parameter {name} still requires grad — \
                             t4_models::lora::enable_lora freezes the whole base; freeze any \
                             hand-rolled injection the same way (Var::set_requires_grad(false))"
                        )));
                    }
                }
            }
            TrainingMode::Qlora => {
                if !model.has_qlora() {
                    return Err(Error::InvalidArgument(
                        "mode=qlora but the model carries no quantized (QLoRA) base — quantize \
                         it first (t4_models::qlora::enable_qlora, Phase 7); mode=lora trains \
                         the same adapters over an un-quantized base"
                            .into(),
                    ));
                }
                if model.lora_parameters().is_empty() {
                    return Err(Error::InvalidArgument(
                        "mode=qlora but the model carries no LoRA adapters over its quantized \
                         base — t4_models::qlora::enable_qlora injects both (Phase 7)"
                            .into(),
                    ));
                }
                // Same graph-property proof as mode=lora: the whole base
                // (now the dequantized quantized weights) must be frozen.
                for (name, w) in model.named_parameters() {
                    if w.requires_grad() {
                        return Err(Error::InvalidArgument(format!(
                            "mode=qlora but base parameter {name} still requires grad — \
                             t4_models::qlora::enable_qlora freezes the whole base; freeze any \
                             hand-rolled injection the same way (Var::set_requires_grad(false))"
                        )));
                    }
                }
            }
            // Full-parameter modes all train every weight of the loaded
            // model; the difference lives in the data pipeline, not here.
            TrainingMode::Pretraining
            | TrainingMode::ContinuedPretraining
            | TrainingMode::FullFinetuning => {
                if model.has_lora() {
                    return Err(Error::InvalidArgument(
                        "full-parameter mode over a model with injected LoRA adapters — \
                         use mode=lora/qlora (adapter-only) or merge_lora/reload the base first"
                            .into(),
                    ));
                }
                if model.has_qlora() {
                    return Err(Error::InvalidArgument(
                        "full-parameter mode over a quantized (QLoRA) base — the base is \
                         frozen and possibly payload-only; use mode=qlora or reload the \
                         un-quantized base"
                            .into(),
                    ));
                }
            }
        }
        Ok(adapter_mode)
    }

    /// The batch guards shared by [`Trainer::train`] and
    /// [`Trainer::train_distributed`] (the shard passed to the latter is
    /// validated exactly like a single-process stream).
    fn validate_batches(&self, batches: &[Tensor]) -> Result<()> {
        if batches.is_empty() {
            return Err(Error::InvalidArgument(
                "train: no batches — the data engine produced nothing".into(),
            ));
        }
        let dims0: Vec<usize> = batches[0].dims().to_vec();
        if dims0.len() != 2 {
            return Err(Error::ShapeMismatch {
                expected: vec![self.config.batch_size, 2],
                actual: dims0.to_vec(),
                context: "train: batches must be [batch, seq] id tensors".into(),
            });
        }
        for (i, t) in batches.iter().enumerate() {
            if t.dims() != dims0 {
                return Err(Error::ShapeMismatch {
                    expected: dims0.clone(),
                    actual: t.dims().to_vec(),
                    context: format!("train: batch {i} has a different shape than batch 0"),
                });
            }
            if !t.dtype().is_integer() {
                return Err(Error::InvalidArgument(format!(
                    "train: batch {i} must be an integer id tensor, got {}",
                    t.dtype()
                )));
            }
        }
        if dims0[0] != self.config.batch_size {
            return Err(Error::InvalidArgument(format!(
                "train: config batch_size {} does not match the data's batch dim {}",
                self.config.batch_size, dims0[0]
            )));
        }
        if dims0[1] < 2 {
            return Err(Error::InvalidArgument(format!(
                "train: seq {} has no next-token pair to learn from (needs >= 2)",
                dims0[1]
            )));
        }
        Ok(())
    }

    /// The generic training loop over either Adam-family optimizer
    /// ([`OptimizerKind`]) — everything after the mode/batch guards of
    /// [`Trainer::train`] (single process) or
    /// [`Trainer::train_distributed`] (with a process group whose gradient
    /// sync runs at every optimizer-step boundary, before clipping).
    #[allow(clippy::too_many_arguments)] // the generic loop's full state (stable internal surface)
    fn train_with<O: AdamLike>(
        &self,
        model: &CausalLM,
        src: BatchSource<'_>,
        eval_batches: Option<&[TrainingBatch]>,
        out_dir: Option<&str>,
        adapter_mode: bool,
        sync: Option<&dyn GradientSyncer>,
        on_progress: &mut dyn FnMut(&TrainProgress) -> TrainControl,
    ) -> Result<TrainingRun> {
        let world = sync.map(|s| s.world_size()).unwrap_or(1);
        // ---- parameters (deduplicated: a tied lm_head shares the embedding —
        // the optimizer must see that node once, exactly like the reference's
        // `parameters(remove_duplicate=True)`); adapter modes train the
        // adapter set of `lora_parameters()` instead ----------------------
        let named = if adapter_mode {
            model.lora_parameters()
        } else {
            model.named_parameters()
        };
        let mut seen = HashSet::new();
        let unique_params: Vec<(String, Var)> = named
            .iter()
            .filter(|(_, v)| seen.insert(v.id()))
            .cloned()
            .collect();
        let param_refs: Vec<&Var> = unique_params.iter().map(|(_, v)| v).collect();

        // ---- schedule + optimizer ---------------------------------------------
        let n_batches = src.len();
        let accum = self.config.gradient_accumulation;
        let steps_per_epoch = n_batches.div_ceil(accum); // epoch-end flush
        let total_steps = self
            .config
            .max_steps
            .unwrap_or(self.config.epochs * steps_per_epoch);
        let scheduler = LrScheduler::new(
            self.config.schedule,
            self.config.learning_rate,
            self.config.warmup_steps,
            total_steps,
        )?;
        let mut optimizer = O::new(
            self.config.learning_rate,
            self.config.adam_beta1,
            self.config.adam_beta2,
            self.config.adam_eps,
            self.config.weight_decay,
        );

        // ---- optional auto-recovery --------------------------------------------
        let mut run = TrainingRun {
            steps_done: 0,
            global_step: 0,
            micro_losses: Vec::new(),
            epoch_losses: Vec::new(),
            checkpoints: Vec::new(),
            resumed_from: None,
            cancelled: false,
            eval_losses: Vec::new(),
            metrics: TrainingMetrics::default(),
        };
        let started = std::time::Instant::now();
        let total_micros = n_batches.saturating_mul(self.config.epochs);
        let mut cancelled = false;
        let mut micro_total = 0usize;
        let mut step = 0usize;
        let mut eval_losses: Vec<(usize, f64)> = Vec::new();
        if let Some(dir) = out_dir {
            if self.config.auto_recovery {
                let (ckpt, corrupt) = latest_valid_checkpoint(Path::new(dir));
                if let Some(ckpt) = ckpt {
                    // Refuse an incompatible resume before touching the
                    // live weights (the config fingerprint covers every
                    // math-critical field).
                    let saved_cfg = checkpoint::read_checkpoint_config(&ckpt)?;
                    self.config.validate_resume(&saved_cfg)?;
                    // A distributed run (world > 1) restores through the
                    // sharded format — every rank independently, from the
                    // same files, into identical state.
                    let state = if world > 1 {
                        restore_distributed_checkpoint(model, &mut optimizer, &ckpt)?
                    } else {
                        match self.config.mode {
                            TrainingMode::Lora => {
                                restore_lora_checkpoint(model, &mut optimizer, &ckpt)?
                            }
                            TrainingMode::Qlora => {
                                restore_qlora_checkpoint(model, &mut optimizer, &ckpt)?
                            }
                            _ => restore_checkpoint(model, &mut optimizer, &ckpt)?,
                        }
                    };
                    micro_total = state.micro_total;
                    step = state.step;
                    run.micro_losses = state.micro_losses.clone();
                    run.epoch_losses = state.epoch_losses.clone();
                    eval_losses = state.eval_losses.clone();
                    run.resumed_from = Some(ckpt);
                } else if !corrupt.is_empty() {
                    return Err(Error::InvalidArgument(format!(
                        "auto-recovery found checkpoint(s) under {} but none passed integrity \
                         validation: {}",
                        dir,
                        corrupt.join(" | ")
                    )));
                }
            }
        }
        let start_micro = micro_total;
        let start_step = step;
        let mut checkpoints: Vec<PathBuf> = Vec::new();
        let mut last_saved_step: Option<usize> = None;
        let mut tokens_processed = 0usize;
        let mut last_grad_norm: Option<f64> = None;
        let mut best_eval: Option<f64> = None;
        let mut bad_evals = 0usize;

        // The optimizer update shared by window boundaries and epoch-end flushes.
        // With a group attached, the **gradient sync runs here** — after the
        // local window's accumulation, before clipping (so the clip sees the
        // global gradient) — and a barrier after the step keeps the ranks in
        // lockstep (a dead peer surfaces as a transport error, not a hang).
        // Returns the pre-clip gradient norm (also the non-finite guard).
        fn do_step<O: AdamLike>(
            optimizer: &mut O,
            scheduler: &LrScheduler,
            refs: &[&Var],
            max_norm: Option<f64>,
            steps_done_before: usize,
            sync: Option<&dyn GradientSyncer>,
        ) -> Result<f64> {
            if let Some(s) = sync {
                s.sync_gradients(refs)?;
            }
            optimizer.set_lr(scheduler.lr_for_update(steps_done_before + 1));
            // Compute the norm even when clipping is off: it is the
            // non-finite-gradient detector and a reported metric.
            let norm = clip_grad_norm(refs, max_norm.unwrap_or(f64::INFINITY))?;
            if !norm.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "non-finite gradient norm ({norm}) at optimizer step {} — check the loss \
                     scale, learning rate and input data",
                    steps_done_before + 1
                )));
            }
            optimizer.step(refs)?;
            for p in refs {
                p.zero_grad();
            }
            if let Some(s) = sync {
                s.barrier()?;
            }
            Ok(norm)
        }

        // The global walk position: micro `g` (0-indexed) is epoch
        // `g / per_epoch`, batch `g % per_epoch`. A resumed run continues
        // from exactly here — the same batches the uninterrupted run
        // would have seen next.
        let start_epoch = start_micro / n_batches.max(1);
        let start_idx = start_micro % n_batches.max(1);

        'training: for epoch in start_epoch..self.config.epochs {
            // max_steps may already be satisfied by a resumed state.
            if let Some(ms) = self.config.max_steps {
                if step >= ms {
                    break 'training;
                }
            }
            let from = if epoch == start_epoch { start_idx } else { 0 };
            let mut epoch_micros_here = 0usize;
            for idx in from..n_batches {
                // Deterministic dropout: the same micro-batch index produces
                // the same mask on resume, and a checkpointed recompute in
                // backward sees the same seed (it runs before the next
                // forward changes it).
                t4_autograd::set_dropout_seed(self.config.seed.wrapping_add(micro_total as u64));
                // The guard deactivates dropout on every exit path, including
                // the `?` below: a failed micro-batch must not leave the
                // process-wide flag on for the caller's next forward.
                let _dropout = DropoutScope::new();
                let (loss, tokens) = src.loss(model, idx, self.config.ignore_index)?;
                let value = loss.data().item_f64()?;
                if !value.is_finite() {
                    return Err(Error::InvalidArgument(format!(
                        "non-finite loss ({value}) at micro-batch {micro_total} — check the \
                         input data, labels and learning rate"
                    )));
                }
                let scaled = div_scalar(&loss, accum as f64)?;
                scaled.backward()?;
                drop(_dropout);
                run.micro_losses.push(value);
                micro_total += 1;
                epoch_micros_here += 1;
                tokens_processed += tokens;

                let elapsed = started.elapsed().as_secs_f64();
                let progress = TrainProgress {
                    epoch: epoch + 1,
                    epochs: self.config.epochs,
                    micro_step: micro_total,
                    total_micros,
                    optimizer_step: step,
                    total_steps,
                    loss: value,
                    eval_loss: eval_losses.last().map(|(_, v)| *v),
                    lr: optimizer.lr(),
                    grad_norm: last_grad_norm,
                    tokens_per_sec: tokens_processed as f64 / elapsed.max(1e-9),
                    steps_per_sec: step as f64 / elapsed.max(1e-9),
                    memory_bytes: process_rss_bytes(),
                    elapsed_secs: elapsed,
                };
                if on_progress(&progress) == TrainControl::Stop {
                    cancelled = true;
                    break 'training;
                }

                if micro_total.is_multiple_of(accum) {
                    last_grad_norm = Some(do_step(
                        &mut optimizer,
                        &scheduler,
                        &param_refs,
                        self.config.max_grad_norm,
                        step,
                        sync,
                    )?);
                    step += 1;
                    if let Some(dir) = out_dir {
                        if let Some(every) = self.config.checkpoint_every_steps {
                            if every > 0 && step.is_multiple_of(every) {
                                let state = self.state_for(
                                    step,
                                    micro_total,
                                    &run,
                                    optimizer.lr(),
                                    n_batches,
                                    &eval_losses,
                                );
                                let ckpt_dir = save_checkpoint_dir(Path::new(dir), step);
                                self.save_checkpoint_for_mode(
                                    model,
                                    &optimizer,
                                    &state,
                                    &ckpt_dir,
                                    sync,
                                    adapter_mode,
                                )?;
                                checkpoints.push(ckpt_dir);
                                last_saved_step = Some(step);
                                self.prune_checkpoints(Path::new(dir), &mut checkpoints)?;
                            }
                        }
                    }
                    // Evaluation + early stopping (v1.0.2).
                    if let (Some(every), Some(eval_batches)) =
                        (self.config.eval_every_steps, eval_batches)
                    {
                        if step.is_multiple_of(every) {
                            let v = evaluate(model, eval_batches, self.config.ignore_index)?;
                            eval_losses.push((step, v));
                            let improved = best_eval.is_none_or(|b| v < b - 1e-12);
                            if improved {
                                best_eval = Some(v);
                                bad_evals = 0;
                            } else {
                                bad_evals += 1;
                                if let Some(p) = self.config.early_stopping_patience {
                                    if bad_evals >= p {
                                        break 'training;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(ms) = self.config.max_steps {
                        if step >= ms {
                            break 'training;
                        }
                    }
                }
            }
            // Epoch-end flush of a partial accumulation window.
            if epoch_micros_here > 0 && !micro_total.is_multiple_of(accum) {
                last_grad_norm = Some(do_step(
                    &mut optimizer,
                    &scheduler,
                    &param_refs,
                    self.config.max_grad_norm,
                    step,
                    sync,
                )?);
                step += 1;
                if let Some(ms) = self.config.max_steps {
                    if step >= ms {
                        break 'training;
                    }
                }
            }
        }

        // A final checkpoint when the run made progress past the last save
        // (so `out_dir` always ends holding the trained state). A cancelled
        // run saves too: the weights trained so far are the deliverable.
        if (step > start_step || cancelled) && last_saved_step != Some(step) {
            if let Some(dir) = out_dir {
                let state = self.state_for(
                    step,
                    micro_total,
                    &run,
                    optimizer.lr(),
                    n_batches,
                    &eval_losses,
                );
                let ckpt_dir = save_checkpoint_dir(Path::new(dir), step);
                self.save_checkpoint_for_mode(
                    model,
                    &optimizer,
                    &state,
                    &ckpt_dir,
                    sync,
                    adapter_mode,
                )?;
                checkpoints.push(ckpt_dir);
                self.prune_checkpoints(Path::new(dir), &mut checkpoints)?;
            }
        }

        run.steps_done = step - start_step;
        run.global_step = step;
        run.checkpoints = checkpoints;
        run.epoch_losses = epoch_means(&run.micro_losses, n_batches);
        run.cancelled = cancelled;
        run.eval_losses = eval_losses.clone();
        let elapsed = started.elapsed().as_secs_f64();
        run.metrics = TrainingMetrics {
            tokens_processed,
            elapsed_secs: elapsed,
            steps_done: run.steps_done,
            micro_batches: run.micro_losses.len(),
            peak_memory_bytes: process_rss_bytes(),
            avg_tokens_per_sec: tokens_processed as f64 / elapsed.max(1e-9),
            avg_steps_per_sec: run.steps_done as f64 / elapsed.max(1e-9),
            final_grad_norm: last_grad_norm,
            eval_losses,
        };
        Ok(run)
    }

    /// The checkpoint-write dispatch shared by every save site: the
    /// ordinary single-process layouts (world 1), or the sharded
    /// distributed format ([`save_checkpoint_ddp`], world > 1).
    fn save_checkpoint_for_mode<O: AdamLike>(
        &self,
        model: &CausalLM,
        optimizer: &O,
        state: &TrainerState,
        dir: &Path,
        sync: Option<&dyn GradientSyncer>,
        adapter_mode: bool,
    ) -> Result<()> {
        let world = sync.map(|s| s.world_size()).unwrap_or(1);
        if world > 1 {
            return save_checkpoint_ddp(
                model,
                optimizer,
                state,
                dir,
                sync.expect("checked"),
                adapter_mode,
            );
        }
        if adapter_mode {
            if self.config.mode == TrainingMode::Qlora {
                save_qlora_checkpoint(model, optimizer, state, dir)
            } else {
                save_lora_checkpoint(model, optimizer, state, dir)
            }
        } else {
            save_checkpoint(model, optimizer, state, dir)
        }
    }

    fn state_for(
        &self,
        step: usize,
        micro_total: usize,
        run: &TrainingRun,
        lr: f64,
        per_epoch: usize,
        eval_losses: &[(usize, f64)],
    ) -> TrainerState {
        TrainerState {
            step,
            micro_total,
            lr,
            micro_losses: run.micro_losses.clone(),
            epoch_losses: epoch_means(&run.micro_losses, per_epoch),
            config: self.config.clone(),
            eval_losses: eval_losses.to_vec(),
            pending_micro: 0,
            dataset_epoch: micro_total / per_epoch.max(1),
            dataset_batch_index: micro_total % per_epoch.max(1),
        }
    }

    /// Enforce `save_total_limit` (None/0 = keep all): remove the oldest
    /// checkpoint directories beyond the limit.
    fn prune_checkpoints(&self, root: &Path, written: &mut Vec<PathBuf>) -> Result<()> {
        let limit = match self.config.save_total_limit {
            Some(n) if n > 0 => n,
            _ => return Ok(()),
        };
        while written.len() > limit {
            let old = written.remove(0);
            if old.exists() {
                std::fs::remove_dir_all(&old)
                    .map_err(|e| Error::Io(format!("{}: {e}", old.display())))?;
            }
        }
        let _ = root;
        Ok(())
    }
}

/// Per-epoch mean losses from the flat micro-batch curve.
fn epoch_means(micro_losses: &[f64], per_epoch: usize) -> Vec<f64> {
    if per_epoch == 0 {
        return Vec::new();
    }
    micro_losses
        .chunks(per_epoch)
        .map(|c| c.iter().sum::<f64>() / c.len() as f64)
        .collect()
}

/// The learning-rate schedule curves (the `get_*_schedule_with_warmup`
/// family, defined on update numbers u = 1..=total_steps):
///
/// * `Constant` — always the base LR (warmup ignored, like the
///   reference's `get_constant_schedule`);
/// * `LinearWarmup` — `base·u/w` during warmup (u = 1 gets `base/w`),
///   then linear decay that floors at `base/(total − w)` on the **last**
///   update — the curve reaches 0 one step *after* the run ends, so no
///   update is wasted at lr 0;
/// * `Cosine` — the same warmup, then
///   `base·0.5(1 + cos(π·(u−1−w)/(total−w)))`.
///
/// Deliberate divergence, documented: the reference's first warmup update
/// runs at lr 0 (its `lambda(0) = 0/w` off-by-one); T4 ramps from
/// `base/w` on update 1 so every update trains. Beyond `total_steps` the
/// decay clamps at the last-update value instead of hitting 0.
///
/// Stateless and pure, so a resumed run recomputes the exact same LRs from
/// the step counter alone.
#[derive(Debug, Clone)]
pub struct LrScheduler {
    kind: LrSchedule,
    base: f64,
    warmup: usize,
    total: usize,
}

impl LrScheduler {
    pub fn new(
        kind: LrSchedule,
        base_lr: f64,
        warmup_steps: usize,
        total_steps: usize,
    ) -> Result<Self> {
        if !(base_lr.is_finite() && base_lr > 0.0) {
            return Err(Error::InvalidArgument(format!(
                "LrScheduler: base lr must be > 0, got {base_lr}"
            )));
        }
        if total_steps == 0 {
            return Err(Error::InvalidArgument(
                "LrScheduler: total_steps must be >= 1".into(),
            ));
        }
        Ok(LrScheduler {
            kind,
            base: base_lr,
            warmup: warmup_steps,
            total: total_steps,
        })
    }

    /// The LR to use for update number `update` (1-indexed: the first
    /// optimizer step is update 1).
    pub fn lr_for_update(&self, update: usize) -> f64 {
        // 0-indexed count of updates already done.
        let k = update.saturating_sub(1);
        // Constant ignores warmup entirely (the reference's
        // get_constant_schedule) — only the decay schedules ramp.
        if self.kind != LrSchedule::Constant && self.warmup > 0 && k < self.warmup {
            return self.base * (k + 1) as f64 / self.warmup as f64;
        }
        let denom = self.total.saturating_sub(self.warmup).max(1) as f64;
        match self.kind {
            LrSchedule::Constant => self.base,
            LrSchedule::LinearWarmup => {
                // Floors at 1/denom on the final update; clamped past the end.
                let remaining = (self.total as i64 - k as i64).max(1) as f64;
                self.base * remaining / denom
            }
            LrSchedule::Cosine => {
                // Clamped to the last-update value (1 - 1/denom) past the end.
                let x =
                    ((k.saturating_sub(self.warmup) as f64) / denom).clamp(0.0, 1.0 - 1.0 / denom);
                self.base * 0.5 * (1.0 + (std::f64::consts::PI * x).cos())
            }
        }
    }
}

/// Enables dropout for the lifetime of a training micro-batch and clears the
/// process-wide flag when dropped, so an error path cannot leave dropout on.
struct DropoutScope;

impl DropoutScope {
    fn new() -> Self {
        t4_autograd::set_dropout_active(true);
        DropoutScope
    }
}

impl Drop for DropoutScope {
    fn drop(&mut self) {
        t4_autograd::set_dropout_active(false);
    }
}

/// Run the eval set and return the token-weighted mean loss.
pub fn evaluate(model: &CausalLM, batches: &[TrainingBatch], ignore_index: i64) -> Result<f64> {
    if batches.is_empty() {
        return Err(Error::InvalidArgument(
            "evaluate: the eval dataset produced no batches".into(),
        ));
    }
    t4_autograd::set_dropout_active(false);
    let mut total = 0.0f64;
    let mut tokens = 0usize;
    for b in batches {
        let (loss, n) = b.loss(model, ignore_index)?;
        let v = loss.data().item_f64()?;
        if !v.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "non-finite evaluation loss ({v})"
            )));
        }
        total += v * n as f64;
        tokens += n;
    }
    if tokens == 0 {
        return Err(Error::InvalidArgument(
            "evaluate: every eval batch is fully masked".into(),
        ));
    }
    Ok(total / tokens as f64)
}

/// Resident memory of this process in bytes (Linux `/proc/self/statm`;
/// `None` on platforms without an equivalent cheap counter).
pub fn process_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
        let mut it = statm.split_whitespace();
        let _size = it.next()?;
        let resident: u64 = it.next()?.parse().ok()?;
        Some(resident * 4096)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

// ---------------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------------

/// The directory for step `step`'s checkpoint under `root`.
fn save_checkpoint_dir(root: &Path, step: usize) -> PathBuf {
    root.join(format!("checkpoint-{step}"))
}

/// The highest-numbered `checkpoint-*` directory under `root`, if any.
pub fn latest_checkpoint(root: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(root).ok()?;
    let mut best: Option<(usize, PathBuf)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Some(suffix) = name.strip_prefix("checkpoint-") {
            if let Ok(step) = suffix.parse::<usize>() {
                if best.as_ref().is_none_or(|(b, _)| step > *b) {
                    best = Some((step, path));
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Save a full checkpoint: `model.safetensors` (weights, HF names — both
/// names of a tied head included), `optimizer.safetensors` (AdamW moments
/// keyed by parameter name), `trainer_state.json` (counters, LR, losses,
/// config). Overwrites an existing checkpoint of the same step.
pub fn save_checkpoint<O: AdamLike>(
    model: &CausalLM,
    optimizer: &O,
    state: &TrainerState,
    dir: &Path,
) -> Result<()> {
    atomic_write_dir(dir, |tmp| {
        save_checkpoint_into(model, optimizer, state, tmp)
    })
}

fn save_checkpoint_into<O: AdamLike>(
    model: &CausalLM,
    optimizer: &O,
    state: &TrainerState,
    dir: &Path,
) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;

    let named = model.named_parameters();
    let weights: Vec<(String, Tensor)> = named
        .iter()
        .map(|(n, v)| (n.clone(), v.data().clone()))
        .collect();
    write_file(
        dir.join("model.safetensors").to_str().unwrap_or_default(),
        &weights,
        None,
    )?;

    let refs: Vec<(&str, &Var)> = named.iter().map(|(n, v)| (n.as_str(), v)).collect();
    let opt_entries = optimizer.export_state(&refs)?;
    write_file(
        dir.join("optimizer.safetensors")
            .to_str()
            .unwrap_or_default(),
        &opt_entries,
        None,
    )?;

    let json = serde_json::to_string_pretty(state)
        .map_err(|e| Error::Serde(format!("trainer_state: {e}")))?;
    std::fs::write(dir.join("trainer_state.json"), json)
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    checkpoint::write_runtime_state(dir, state, &state.config)?;
    write_manifest(dir, model, state, &state.config, "fullfinetuning")?;
    Ok(())
}

/// Restore a checkpoint written by [`save_checkpoint`] into a live model
/// and optimizer: weights by HF name (strict — an unknown or missing
/// tensor is an error; dtype converts to the parameter's), AdamW moments
/// re-keyed onto this run's vars, counters/LR/losses returned.
pub fn restore_checkpoint<O: AdamLike>(
    model: &CausalLM,
    optimizer: &mut O,
    dir: &Path,
) -> Result<TrainerState> {
    let model_path = dir.join("model.safetensors");
    let file = read_file(model_path.to_str().unwrap_or_default())?;
    let by_name: HashMap<String, Var> = model.named_parameters().into_iter().collect();

    let mut covered: HashSet<String> = HashSet::new();
    for (name, tensor) in &file.tensors {
        let var = by_name
            .get(name)
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "checkpoint tensor '{name}' is not a parameter of this model — \
                     checkpoint/model mismatch"
                ))
            })?
            .clone();
        if var.dims() != tensor.dims() {
            return Err(Error::ShapeMismatch {
                expected: var.dims(),
                actual: tensor.dims().to_vec(),
                context: format!("restore: '{name}'"),
            });
        }
        let t = if tensor.dtype() == var.dtype() {
            tensor.clone()
        } else {
            tensor.to_dtype(var.dtype())?
        };
        install_param(&var, t)?;
        covered.insert(name.clone());
    }
    for name in by_name.keys() {
        if !covered.contains(name) {
            return Err(Error::InvalidArgument(format!(
                "checkpoint lacks '{name}' which this model has — checkpoint/model mismatch"
            )));
        }
    }

    let opt_path = dir.join("optimizer.safetensors");
    let opt_file = read_file(opt_path.to_str().unwrap_or_default())?;
    let refs: Vec<(&str, &Var)> = by_name.iter().map(|(n, v)| (n.as_str(), v)).collect();
    optimizer.import_state(&refs, &opt_file.tensors)?;

    let state_json = std::fs::read_to_string(dir.join("trainer_state.json"))
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    let state: TrainerState = serde_json::from_str(&state_json)
        .map_err(|e| Error::Serde(format!("trainer_state: {e}")))?;
    checkpoint::validate_runtime_state(dir, &state, &state.config)?;
    Ok(state)
}

/// Install a checkpoint tensor as a parameter's data, keeping the
/// parameter on its current device (a CUDA model must stay CUDA after a
/// restore; the checkpoint itself is host-side safetensors).
fn install_param(var: &Var, t: Tensor) -> Result<()> {
    let t = t.to_device(var.data().device())?;
    var.set_data(t)
}

/// Save a **LoRA-mode** training checkpoint (Phase 6): the adapter
/// directory of [`t4_models::lora::save_lora_adapter`] —
/// `adapter_model.safetensors` plus `adapter_config.json` (the base
/// weights are *not* written, they are the frozen pretrained model) —
/// plus `optimizer.safetensors` (AdamW moments keyed by adapter name)
/// and `trainer_state.json`. Overwrites an existing checkpoint of the
/// same step.
pub fn save_lora_checkpoint<O: AdamLike>(
    model: &CausalLM,
    optimizer: &O,
    state: &TrainerState,
    dir: &Path,
) -> Result<()> {
    atomic_write_dir(dir, |tmp| {
        save_lora_checkpoint_into(model, optimizer, state, tmp)
    })
}

fn save_lora_checkpoint_into<O: AdamLike>(
    model: &CausalLM,
    optimizer: &O,
    state: &TrainerState,
    dir: &Path,
) -> Result<()> {
    let named = model.lora_parameters();
    if named.is_empty() {
        return Err(Error::InvalidArgument(
            "save_lora_checkpoint: the model carries no LoRA adapters".into(),
        ));
    }
    std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;

    save_lora_adapter(model, dir.to_str().unwrap_or_default())?;

    let refs: Vec<(&str, &Var)> = named.iter().map(|(n, v)| (n.as_str(), v)).collect();
    let opt_entries = optimizer.export_state(&refs)?;
    write_file(
        dir.join("optimizer.safetensors")
            .to_str()
            .unwrap_or_default(),
        &opt_entries,
        None,
    )?;

    let json = serde_json::to_string_pretty(state)
        .map_err(|e| Error::Serde(format!("trainer_state: {e}")))?;
    std::fs::write(dir.join("trainer_state.json"), json)
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    checkpoint::write_runtime_state(dir, state, &state.config)?;
    write_manifest(dir, model, state, &state.config, "lora")?;
    Ok(())
}

/// The adapter tensor shapes cannot catch an alpha change: `A`/`B` shapes
/// depend on the rank, while alpha only rescales the forward. Compare the
/// saved `adapter_config.json` (when present) against the live injection so
/// a resume never silently runs a different function. Legacy checkpoints
/// without the config file still get the strict name/shape checks below.
fn validate_adapter_config(model: &CausalLM, dir: &Path) -> Result<()> {
    let path = dir.join(t4_models::ADAPTER_CONFIG_FILE);
    if !path.is_file() {
        return Ok(());
    }
    let json = std::fs::read_to_string(&path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let saved = t4_models::lora::LoraConfig::from_json(&json)?;
    let current = t4_models::lora::lora_config(model).ok_or_else(|| {
        Error::InvalidArgument("restore_lora_checkpoint: the model carries no adapters".into())
    })?;
    let mut saved_targets = saved.target_modules.clone();
    let mut current_targets = current.target_modules.clone();
    saved_targets.sort();
    current_targets.sort();
    let alpha_close = (saved.alpha - current.alpha).abs() <= 1e-9 * current.alpha.abs().max(1.0);
    if saved.rank != current.rank || !alpha_close || saved_targets != current_targets {
        return Err(Error::InvalidArgument(format!(
            "checkpoint adapter config (rank {}, alpha {}, targets {:?}) does not match this \
             model's injection (rank {}, alpha {}, targets {:?}) — enable_lora with the \
             checkpoint's config before resuming",
            saved.rank, saved.alpha, saved_targets, current.rank, current.alpha, current_targets
        )));
    }
    Ok(())
}

/// Restore a LoRA-mode checkpoint written by [`save_lora_checkpoint`]
/// into a model that **already carries the same injected adapters** (same
/// rank/targets — `t4_models::lora::enable_lora` first): adapter `A`/`B`
/// by name (strict: unknown/missing tensor or shape mismatch is an error),
/// AdamW moments re-keyed onto this run's adapter vars, counters/LR/losses
/// returned.
pub fn restore_lora_checkpoint<O: AdamLike>(
    model: &CausalLM,
    optimizer: &mut O,
    dir: &Path,
) -> Result<TrainerState> {
    let model_path = dir.join("adapter_model.safetensors");
    if !model_path.exists() {
        return Err(Error::InvalidArgument(format!(
            "checkpoint {} is not a LoRA checkpoint (no adapter_model.safetensors) — \
             checkpoint/model mode mismatch",
            dir.display()
        )));
    }
    let file = read_file(model_path.to_str().unwrap_or_default())?;
    let by_name: HashMap<String, Var> = model.lora_parameters().into_iter().collect();
    if by_name.is_empty() {
        return Err(Error::InvalidArgument(
            "restore_lora_checkpoint: this model carries no LoRA adapters — \
             inject them (t4_models::lora::enable_lora) before resuming"
                .into(),
        ));
    }
    validate_adapter_config(model, dir)?;

    let mut covered: HashSet<String> = HashSet::new();
    for (name, tensor) in &file.tensors {
        let var = by_name
            .get(name)
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "checkpoint adapter tensor '{name}' is not an adapter of this model — \
                     checkpoint/model mismatch (rank or target set differs)"
                ))
            })?
            .clone();
        if var.dims() != tensor.dims() {
            return Err(Error::ShapeMismatch {
                expected: var.dims(),
                actual: tensor.dims().to_vec(),
                context: format!("restore adapter: '{name}'"),
            });
        }
        let t = if tensor.dtype() == var.dtype() {
            tensor.clone()
        } else {
            tensor.to_dtype(var.dtype())?
        };
        install_param(&var, t)?;
        covered.insert(name.clone());
    }
    for name in by_name.keys() {
        if !covered.contains(name) {
            return Err(Error::InvalidArgument(format!(
                "checkpoint lacks adapter '{name}' which this model needs — \
                 checkpoint/model mismatch"
            )));
        }
    }

    let opt_path = dir.join("optimizer.safetensors");
    let opt_file = read_file(opt_path.to_str().unwrap_or_default())?;
    let refs: Vec<(&str, &Var)> = by_name.iter().map(|(n, v)| (n.as_str(), v)).collect();
    optimizer.import_state(&refs, &opt_file.tensors)?;

    let state_json = std::fs::read_to_string(dir.join("trainer_state.json"))
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    let state: TrainerState = serde_json::from_str(&state_json)
        .map_err(|e| Error::Serde(format!("trainer_state: {e}")))?;
    checkpoint::validate_runtime_state(dir, &state, &state.config)?;
    Ok(state)
}

/// Save a **QLoRA-mode** training checkpoint (Phase 7): everything the
/// LoRA checkpoint of [`save_lora_checkpoint`] carries (adapter weights +
/// adapter-keyed optimizer moments + trainer state) **plus
/// `quant_config.json`** — the scheme/group-size the base was quantized
/// with, so a resumed run re-quantizes the same base deterministically and
/// continues bit-exactly. Overwrites an existing checkpoint of the same
/// step.
pub fn save_qlora_checkpoint<O: AdamLike>(
    model: &CausalLM,
    optimizer: &O,
    state: &TrainerState,
    dir: &Path,
) -> Result<()> {
    if !model.has_qlora() {
        return Err(Error::InvalidArgument(
            "save_qlora_checkpoint: the model carries no quantized (QLoRA) base".into(),
        ));
    }
    atomic_write_dir(dir, |tmp| {
        save_lora_checkpoint_into(model, optimizer, state, tmp)?;
        let qcfg = model.quant_config().expect("has_qlora checked above");
        let json = serde_json::to_string_pretty(&qcfg)
            .map_err(|e| Error::Serde(format!("quant config: {e}")))?;
        std::fs::write(tmp.join(QUANT_CONFIG_FILE), json)
            .map_err(|e| Error::Io(format!("{}: {e}", tmp.display())))?;
        // Rewrite the manifest so it includes quant_config.json and the
        // QLoRA mode label.
        checkpoint::write_runtime_state(tmp, state, &state.config)?;
        write_manifest(tmp, model, state, &state.config, "qlora")?;
        Ok(())
    })
}

/// Restore a QLoRA-mode checkpoint written by [`save_qlora_checkpoint`]
/// into a model that **already carries the same quantized base**
/// (`t4_models::qlora::enable_qlora` first — the scheme/group-size must
/// match the checkpoint's `quant_config.json`, exactly): adapter weights,
/// AdamW-family moments, counters/LR/losses — the same strict restore as
/// [`restore_lora_checkpoint`], with the quantization config validated.
pub fn restore_qlora_checkpoint<O: AdamLike>(
    model: &CausalLM,
    optimizer: &mut O,
    dir: &Path,
) -> Result<TrainerState> {
    let qcfg_path = dir.join(QUANT_CONFIG_FILE);
    if !qcfg_path.exists() {
        return Err(Error::InvalidArgument(format!(
            "checkpoint {} is not a QLoRA checkpoint (no {QUANT_CONFIG_FILE}) — \
             checkpoint/model mode mismatch",
            dir.display()
        )));
    }
    if !model.has_qlora() {
        return Err(Error::InvalidArgument(
            "restore_qlora_checkpoint: this model carries no quantized (QLoRA) base — \
             enable_qlora before resuming"
                .into(),
        ));
    }
    let qcfg_json = std::fs::read_to_string(&qcfg_path)
        .map_err(|e| Error::Io(format!("{}: {e}", qcfg_path.display())))?;
    let saved: QuantConfig =
        serde_json::from_str(&qcfg_json).map_err(|e| Error::Serde(format!("quant config: {e}")))?;
    let current = model.quant_config().expect("has_qlora checked above");
    if saved != current {
        return Err(Error::InvalidArgument(format!(
            "checkpoint quantization ({:?}, groups {}, double_quant {}) does not match this \
             model's ({:?}, groups {}, double_quant {}) — enable_qlora with the checkpoint's \
             config",
            saved.scheme,
            saved.group_size,
            saved.double_quant,
            current.scheme,
            current.group_size,
            current.double_quant
        )));
    }
    restore_lora_checkpoint(model, optimizer, dir)
}

/// Save a **distributed (Phase 9)** checkpoint: every rank writes its own
/// `optimizer-shard-r{rank}.safetensors` slice of the optimizer state, rank
/// 0 additionally writes the weights (identical on every rank after the
/// gradient sync), the trainer state and the `distributed.json` manifest.
/// Adapter runs carry the adapter weights + configs in rank 0's files,
/// exactly like the single-process layouts.
///
/// Two barriers make the write race-free: one after the step (the sync
/// loop's own barrier covers this) and one after rank 0 prepares the
/// directory, before the other ranks drop their shard files into it.
pub fn save_checkpoint_ddp<O: AdamLike>(
    model: &CausalLM,
    optimizer: &O,
    state: &TrainerState,
    dir: &Path,
    sync: &dyn GradientSyncer,
    adapter_mode: bool,
) -> Result<()> {
    let world = sync.world_size();
    let rank = sync.rank();
    if world < 2 {
        return Err(Error::InvalidArgument(format!(
            "save_checkpoint_ddp: world {} — the sharded format is for world >= 2 (world 1 \
             writes the ordinary single-process layouts)",
            world
        )));
    }
    let named = if adapter_mode {
        model.lora_parameters()
    } else {
        model.named_parameters()
    };
    let weights: Vec<(String, Tensor)> = named
        .iter()
        .map(|(n, v)| (n.clone(), v.data().clone()))
        .collect();
    let refs: Vec<(&str, &Var)> = named.iter().map(|(n, v)| (n.as_str(), v)).collect();
    let opt_entries = optimizer.export_state(&refs)?;
    let state_json = serde_json::to_string_pretty(state)
        .map_err(|e| Error::Serde(format!("trainer_state: {e}")))?;
    let weights_file = if adapter_mode {
        "adapter_model.safetensors"
    } else {
        "model.safetensors"
    };

    // Rank 0 recreates the directory and writes weights + state +
    // manifest + its shard (the format layer owns that layout); the
    // adapter configs ride along afterwards.
    if rank == 0 {
        t4_distributed::save_distributed_checkpoint(
            dir,
            world,
            0,
            weights_file,
            &weights,
            &opt_entries,
            &state_json,
        )?;
        if adapter_mode {
            // The PEFT-style adapter files (identical content to the
            // weights written above — the format layer's weights_file for
            // adapter runs is the adapter file) + quant config for QLoRA.
            save_lora_adapter(model, dir.to_str().unwrap_or_default())?;
            if model.has_qlora() {
                let qcfg = model.quant_config().expect("has_qlora checked above");
                let json = serde_json::to_string_pretty(&qcfg)
                    .map_err(|e| Error::Serde(format!("quant config: {e}")))?;
                std::fs::write(dir.join(QUANT_CONFIG_FILE), json)
                    .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
            }
        }
    }
    sync.barrier()?; // the directory exists now
    if rank != 0 {
        t4_distributed::save_distributed_checkpoint(
            dir,
            world,
            rank,
            weights_file,
            &weights,
            &opt_entries,
            &state_json,
        )?;
    }
    sync.barrier()?; // everyone's shard is on disk before the manifest
    if rank == 0 {
        // The manifest must cover every rank's shard, so it is written
        // only after the barrier above.
        checkpoint::write_runtime_state(dir, state, &state.config)?;
        let mode = if adapter_mode {
            if model.has_qlora() {
                "qlora"
            } else {
                "lora"
            }
        } else {
            "fullfinetuning"
        };
        write_manifest(dir, model, state, &state.config, mode)?;
    }
    sync.barrier()?; // manifest visible before the loop resumes
    Ok(())
}

/// Restore a checkpoint written by [`save_checkpoint_ddp`] into a live
/// model and optimizer (the world > 1 auto-recovery path of
/// [`Trainer::train_distributed`]): weights bound by name through the
/// manifest's weights file (model weights, or adapter weights for the
/// adapter runs — strict on both sides), the reassembled optimizer state
/// re-keyed onto this run's vars, counters/LR/losses returned. Every rank
/// restores independently from the same files into identical state.
pub fn restore_distributed_checkpoint<O: AdamLike>(
    model: &CausalLM,
    optimizer: &mut O,
    dir: &Path,
) -> Result<TrainerState> {
    let ckpt = t4_distributed::read_distributed_checkpoint(dir)?;
    let adapter_run = ckpt.weights_file == "adapter_model.safetensors";
    let by_name: HashMap<String, Var> = if adapter_run {
        model.lora_parameters().into_iter().collect()
    } else {
        model.named_parameters().into_iter().collect()
    };
    if by_name.is_empty() {
        return Err(Error::InvalidArgument(
            "restore_distributed_checkpoint: the parameter surface is empty — for adapter \
             runs inject the adapters (enable_lora/enable_qlora) before resuming"
                .into(),
        ));
    }

    let mut covered: HashSet<String> = HashSet::new();
    for (name, tensor) in &ckpt.weights {
        let var = by_name
            .get(name)
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "checkpoint tensor '{name}' is not a parameter of this model — \
                     checkpoint/model mismatch"
                ))
            })?
            .clone();
        if var.dims() != tensor.dims() {
            return Err(Error::ShapeMismatch {
                expected: var.dims(),
                actual: tensor.dims().to_vec(),
                context: format!("restore: '{name}'"),
            });
        }
        let t = if tensor.dtype() == var.dtype() {
            tensor.clone()
        } else {
            tensor.to_dtype(var.dtype())?
        };
        install_param(&var, t)?;
        covered.insert(name.clone());
    }
    for name in by_name.keys() {
        if !covered.contains(name) {
            return Err(Error::InvalidArgument(format!(
                "checkpoint lacks '{name}' which this model has — checkpoint/model mismatch"
            )));
        }
    }

    // The reassembled (de-sharded) optimizer state, re-keyed by name.
    let refs: Vec<(&str, &Var)> = by_name.iter().map(|(n, v)| (n.as_str(), v)).collect();
    optimizer.import_state(&refs, &ckpt.opt_entries)?;

    // Adapter runs must also agree with the quantization config carried in
    // the checkpoint (same validation as the single-process QLoRA path).
    if adapter_run && model.has_qlora() {
        let qcfg_path = dir.join(QUANT_CONFIG_FILE);
        let qcfg_json = std::fs::read_to_string(&qcfg_path).map_err(|_| {
            Error::InvalidArgument(format!(
                "distributed checkpoint {} is not a QLoRA checkpoint (no \
                 {QUANT_CONFIG_FILE})",
                dir.display()
            ))
        })?;
        let saved: QuantConfig = serde_json::from_str(&qcfg_json)
            .map_err(|e| Error::Serde(format!("quant config: {e}")))?;
        let current = model.quant_config().expect("has_qlora checked above");
        if saved != current {
            return Err(Error::InvalidArgument(format!(
                "checkpoint quantization ({:?}, groups {}) does not match this model's \
                 ({:?}, groups {}) — enable_qlora with the checkpoint's config",
                saved.scheme, saved.group_size, current.scheme, current.group_size
            )));
        }
    }

    let state: TrainerState = serde_json::from_str(&ckpt.trainer_state_json)
        .map_err(|e| Error::Serde(format!("trainer_state: {e}")))?;
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use t4_models::{Architecture, LlamaCausalLM, ModelConfig};

    fn toy_config(vocab: usize) -> ModelConfig {
        ModelConfig {
            architecture: Architecture::Llama,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            intermediate_size: 32,
            vocab_size: vocab,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-6,
            rope_theta: Some(10_000.0),
            head_dim_override: None,
            tie_word_embeddings: true,
            sliding_window: None,
            layer_norm_eps: None,
        }
    }

    fn toy_batches(n: usize, batch: usize, seq: usize, vocab: usize) -> Vec<Tensor> {
        (0..n)
            .map(|i| {
                let vals: Vec<f64> = (0..batch * seq)
                    .map(|k| ((i * 31 + k * 7 + 1) % (vocab - 1)) as f64)
                    .collect();
                Tensor::from_f64s(
                    vals,
                    t4_core::Shape::new(vec![batch, seq]).unwrap(),
                    t4_core::DType::I64,
                )
                .unwrap()
            })
            .collect()
    }

    #[test]
    fn default_config_matches_python_api_surface() {
        let c = TrainerConfig::default();
        assert_eq!(c.epochs, 3);
        assert_eq!(c.batch_size, 2);
        assert_eq!(c.gradient_accumulation, 4);
        assert_eq!(c.learning_rate, 2e-4);
        assert_eq!(c.max_grad_norm, Some(1.0));
        assert!(c.auto_recovery);
        assert_eq!(c.max_steps, None);
        assert_eq!(c.adam_beta1, 0.9);
        assert_eq!(c.weight_decay, 0.01);
    }

    #[test]
    fn config_json_roundtrip() {
        let c = TrainerConfig::default();
        let json = serde_json::to_string(&c).unwrap();
        assert!(json.contains("\"batch_size\":2"));
        assert!(json.contains("\"gradient_accumulation\":4"));
        // Old (Phase-4-era) serialized configs deserialize with defaults.
        let legacy = r#"{"mode":"fullfinetuning","epochs":1,"batch_size":2,
            "gradient_accumulation":1,"learning_rate":0.001,"schedule":"cosine",
            "warmup_steps":0,"max_grad_norm":null,"checkpoint_every_steps":null,
            "auto_recovery":false}"#;
        let back: TrainerConfig = serde_json::from_str(legacy).unwrap();
        assert_eq!(back.max_steps, None);
        assert_eq!(back.adam_beta1, 0.9);
        assert!(serde_json::from_str::<TrainerConfig>(&json).unwrap().mode == c.mode);
    }

    #[test]
    fn validation_rejects_bad_configs() {
        let c = TrainerConfig {
            batch_size: 0,
            ..Default::default()
        };
        assert!(Trainer::new(c).validate().is_err());
        let c = TrainerConfig {
            learning_rate: 0.0,
            ..Default::default()
        };
        assert!(Trainer::new(c).validate().is_err());
        let c = TrainerConfig {
            max_steps: Some(0),
            ..Default::default()
        };
        assert!(Trainer::new(c).validate().is_err());
        let c = TrainerConfig {
            adam_beta1: 1.0,
            ..Default::default()
        };
        assert!(Trainer::new(c).validate().is_err());
        let c = TrainerConfig {
            weight_decay: -0.1,
            ..Default::default()
        };
        assert!(Trainer::new(c).validate().is_err());
    }

    #[test]
    fn scheduler_curves_match_reference_shapes() {
        // Constant (warmup ignored).
        let s = LrScheduler::new(LrSchedule::Constant, 0.1, 2, 10).unwrap();
        assert_eq!(s.lr_for_update(1), 0.1);
        assert_eq!(s.lr_for_update(10), 0.1);
        // Linear warmup + linear decay: u/2 ramp during warmup (update 1
        // gets base/2 — never 0), then decay flooring at 1/(total-w) on
        // the last update.
        let s = LrScheduler::new(LrSchedule::LinearWarmup, 0.1, 2, 10).unwrap();
        assert_eq!(s.lr_for_update(1), 0.05); // 0.1 * 1/2
        assert_eq!(s.lr_for_update(2), 0.1); // end of warmup
        assert!((s.lr_for_update(6) - 0.1 * 5.0 / 8.0).abs() < 1e-15); // (10-5)/(10-2)
        assert!((s.lr_for_update(10) - 0.1 / 8.0).abs() < 1e-15); // floor 1/8
                                                                  // update 3 (k=2, w=2): decay starts at exactly the warmup peak.
        assert_eq!(s.lr_for_update(3), 0.1);
        // Cosine: decay starts at the full base right after warmup
        // (x = 0 -> 0.5*(1+cos 0) = 1), is exactly half at mid-decay,
        // stays > 0 on the last update.
        let s = LrScheduler::new(LrSchedule::Cosine, 0.1, 2, 10).unwrap();
        assert_eq!(s.lr_for_update(3), 0.1); // x=0: 0.5*(1+cos(0)) = 1
        assert_eq!(s.lr_for_update(7), 0.05); // x=0.5: 0.5*(1+cos(pi/2))
        assert!(s.lr_for_update(10) > 0.0);
        assert!(s.lr_for_update(10) < 0.005); // near zero at the end
                                              // No warmup: the first update gets the full base (the reference
                                              // curve for w=0), then decays.
        let s = LrScheduler::new(LrSchedule::LinearWarmup, 0.1, 0, 10).unwrap();
        assert_eq!(s.lr_for_update(1), 0.1);
        assert_eq!(s.lr_for_update(2), 0.09);
        // Guards.
        assert!(LrScheduler::new(LrSchedule::Cosine, 0.0, 0, 10).is_err());
        assert!(LrScheduler::new(LrSchedule::Cosine, 0.1, 0, 0).is_err());
    }

    #[test]
    fn train_runs_decreases_and_checkpoints() {
        let dir = std::env::temp_dir().join(format!("t4_trainer_smoke_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let model = LlamaCausalLM::new(&toy_config(64), 7, t4_core::DType::F64).unwrap();
        let m = t4_models::CausalLM::Llama(model);
        let batches = toy_batches(4, 2, 8, 64);

        let cfg = TrainerConfig {
            mode: TrainingMode::FullFinetuning,
            epochs: 2,
            batch_size: 2,
            gradient_accumulation: 2,
            learning_rate: 1e-2,
            schedule: LrSchedule::Constant,
            checkpoint_every_steps: Some(2),
            max_grad_norm: Some(1.0),
            ..Default::default()
        };

        let run = Trainer::new(cfg.clone())
            .train(&m, &batches, Some(dir.to_str().unwrap()))
            .unwrap();
        // 4 batches / accum 2 => 2 steps per epoch; 2 epochs => 4 steps.
        assert_eq!(run.steps_done, 4);
        assert_eq!(run.micro_losses.len(), 8);
        assert_eq!(run.epoch_losses.len(), 2);
        assert!(
            run.epoch_losses[1] < run.epoch_losses[0],
            "epoch means must fall"
        );
        assert!(run.micro_losses.last().unwrap() < run.micro_losses.first().unwrap());
        // checkpoints at steps 2 and 4 (every=2, final at 4 not duplicated).
        assert_eq!(run.checkpoints.len(), 2, "{:?}", run.checkpoints);
        assert!(latest_checkpoint(&dir).is_some());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn optimizer_steps_are_window_based_not_batch_based() {
        // Phase 23.2 regression: an optimizer update happens on a full
        // accumulation window or on the epoch-end flush of a partial one, so
        // a batch count is not a step count. The Phase 23.1 GPU report fed
        // one batch per required step and landed on 2/1/1 updates instead of
        // 3/2/2; sizing the workload as `steps * gradient_accumulation` is
        // the fix, and the extra micro-batch below keeps the partial-window
        // flush covered.
        let model = LlamaCausalLM::new(&toy_config(64), 7, t4_core::DType::F64).unwrap();
        let m = t4_models::CausalLM::Llama(model);
        let cfg = TrainerConfig {
            mode: TrainingMode::FullFinetuning,
            epochs: 1,
            batch_size: 2,
            gradient_accumulation: 2,
            learning_rate: 1e-2,
            schedule: LrSchedule::Constant,
            max_grad_norm: Some(1.0),
            ..Default::default()
        };
        let steps_for = |n_batches: usize| {
            let batches = toy_batches(n_batches, 2, 8, 64);
            Trainer::new(cfg.clone())
                .train(&m, &batches, None)
                .unwrap()
                .steps_done
        };

        assert_eq!(steps_for(3), 2, "3 batches = 1 window + 1 epoch-end flush");
        assert_eq!(steps_for(2), 1, "one full window");
        assert_eq!(steps_for(6), 3, "3 required steps => 3 windows");
        assert_eq!(
            steps_for(7),
            4,
            "a leftover micro-batch flushes at epoch end"
        );
        assert_eq!(steps_for(4), 2, "2 required steps => 2 windows");
    }

    #[test]
    fn lora_mode_trains_adapters_only_and_checkpoints() {
        use t4_models::lora::{enable_lora, LoraConfig};

        let dir = std::env::temp_dir().join(format!("t4_trainer_lora_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let batches = toy_batches(4, 2, 8, 64);
        let lora_cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec!["self_attn.q_proj".into(), "mlp.up_proj".into()],
            ..Default::default()
        };

        // A frozen reference copy of the base weights.
        let ref_model = t4_models::CausalLM::Llama(
            LlamaCausalLM::new(&toy_config(64), 3, t4_core::DType::F64).unwrap(),
        );
        let ref_weights: Vec<(String, Vec<f64>)> = ref_model
            .named_parameters()
            .iter()
            .map(|(n, w)| (n.clone(), w.data().to_f64s()))
            .collect();

        let mut m = t4_models::CausalLM::Llama(
            LlamaCausalLM::new(&toy_config(64), 3, t4_core::DType::F64).unwrap(),
        );
        let inj = enable_lora(&mut m, &lora_cfg).unwrap();
        assert_eq!(inj.adapters, 2 * 2); // 2 layers x 2 targets
        let adapter_before: Vec<Vec<f64>> = m
            .lora_parameters()
            .iter()
            .map(|(_, v)| v.data().to_f64s())
            .collect();

        let cfg = TrainerConfig {
            mode: TrainingMode::Lora,
            epochs: 3,
            batch_size: 2,
            gradient_accumulation: 2,
            learning_rate: 5e-3,
            schedule: LrSchedule::Constant,
            checkpoint_every_steps: Some(3),
            max_grad_norm: Some(1.0),
            ..Default::default()
        };

        let run = Trainer::new(cfg)
            .train(&m, &batches, Some(dir.to_str().unwrap()))
            .unwrap();
        assert!(run.epoch_losses.len() >= 2);
        assert!(
            run.epoch_losses[1] < run.epoch_losses[0],
            "adapter training must decrease the loss: {:?}",
            run.epoch_losses
        );

        // Adapter-only training, provably: the base weights are untouched
        // bit-for-bit, the adapters are not.
        for ((name, before), (_, after)) in ref_weights.iter().zip(m.named_parameters()) {
            assert_eq!(before, &after.data().to_f64s(), "base weight {name} moved");
        }
        let adapter_after: Vec<Vec<f64>> = m
            .lora_parameters()
            .iter()
            .map(|(_, v)| v.data().to_f64s())
            .collect();
        let changed = adapter_before
            .iter()
            .zip(adapter_after.iter())
            .any(|(a, b)| a != b);
        assert!(changed, "adapters did not train");

        // LoRA checkpoints carry the adapter files, not model.safetensors.
        let ckpt = latest_checkpoint(&dir).unwrap();
        assert!(ckpt.join("adapter_model.safetensors").exists());
        assert!(ckpt.join("optimizer.safetensors").exists());
        assert!(ckpt.join("trainer_state.json").exists());
        assert!(!ckpt.join("model.safetensors").exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn lora_resume_rejects_adapter_config_mismatch() {
        use t4_models::lora::{enable_lora, LoraConfig};

        let dir = std::env::temp_dir().join(format!("t4_trainer_lora_cfg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec!["self_attn.q_proj".into()],
            ..Default::default()
        };
        let mut m = t4_models::CausalLM::Llama(
            LlamaCausalLM::new(&toy_config(64), 3, t4_core::DType::F64).unwrap(),
        );
        enable_lora(&mut m, &cfg).unwrap();
        let train_cfg = TrainerConfig {
            mode: TrainingMode::Lora,
            epochs: 1,
            batch_size: 2,
            gradient_accumulation: 1,
            learning_rate: 1e-2,
            schedule: LrSchedule::Constant,
            checkpoint_every_steps: Some(1),
            ..Default::default()
        };
        Trainer::new(train_cfg)
            .train(&m, &toy_batches(2, 2, 8, 64), Some(dir.to_str().unwrap()))
            .unwrap();
        let ckpt = latest_checkpoint(&dir).unwrap();

        // Same rank, different alpha: every adapter tensor shape matches,
        // so only adapter_config.json can catch the different function.
        let mut wrong = t4_models::CausalLM::Llama(
            LlamaCausalLM::new(&toy_config(64), 3, t4_core::DType::F64).unwrap(),
        );
        enable_lora(
            &mut wrong,
            &LoraConfig {
                alpha: 16.0,
                ..cfg.clone()
            },
        )
        .unwrap();
        let mut opt = AdamW::with_lr(1e-2);
        let err = restore_lora_checkpoint(&wrong, &mut opt, &ckpt).unwrap_err();
        assert!(
            err.to_string().contains("adapter config"),
            "expected an adapter-config mismatch, got: {err}"
        );

        // The matching injection restores.
        let mut ok = t4_models::CausalLM::Llama(
            LlamaCausalLM::new(&toy_config(64), 3, t4_core::DType::F64).unwrap(),
        );
        enable_lora(&mut ok, &cfg).unwrap();
        let mut opt = AdamW::with_lr(1e-2);
        restore_lora_checkpoint(&ok, &mut opt, &ckpt).unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn qlora_mode_guards() {
        use t4_models::lora::LoraConfig;
        use t4_models::qlora::{enable_qlora, QloraConfig};

        let model = LlamaCausalLM::new(&toy_config(64), 3, t4_core::DType::F64).unwrap();
        let m = t4_models::CausalLM::Llama(model);
        let batches = toy_batches(2, 2, 8, 64);

        // QLoRA without a quantized base names the fix (Phase 7).
        let cfg = TrainerConfig {
            mode: TrainingMode::Qlora,
            ..Default::default()
        };
        let msg = Trainer::new(cfg.clone())
            .train(&m, &batches, None)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("Phase 7"), "got: {msg}");
        assert!(msg.contains("enable_qlora"), "got: {msg}");

        // An enable_lora'd model is NOT a QLoRA model — the quantized base
        // is what mode=qlora requires.
        let mut m2 = t4_models::CausalLM::Llama(
            LlamaCausalLM::new(&toy_config(64), 3, t4_core::DType::F64).unwrap(),
        );
        t4_models::lora::enable_lora(&mut m2, &LoraConfig::default()).unwrap();
        let msg = Trainer::new(cfg)
            .train(&m2, &batches, None)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("no quantized (QLoRA) base"), "got: {msg}");

        // A properly enabled QLoRA model trains (adapters only, over the
        // quantized base).
        let mut m3 = t4_models::CausalLM::Llama(
            LlamaCausalLM::new(&toy_config(64), 3, t4_core::DType::F64).unwrap(),
        );
        enable_qlora(
            &mut m3,
            &QloraConfig {
                group_size: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let cfg = TrainerConfig {
            mode: TrainingMode::Qlora,
            epochs: 2,
            gradient_accumulation: 2,
            learning_rate: 5e-3,
            schedule: LrSchedule::Constant,
            ..Default::default()
        };
        let run = Trainer::new(cfg).train(&m3, &batches, None).unwrap();
        assert!(run.epoch_losses[1] < run.epoch_losses[0]);
    }

    #[test]
    fn adamw8bit_end_to_end_and_reproducible() {
        // The 8-bit optimizer through the full trainer loop: decreasing
        // loss, bit-reproducible reruns, checkpoints round-trip.
        let dir = std::env::temp_dir().join(format!("t4_trainer_8bit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let run_once = |out: Option<&str>| -> (TrainingRun, Vec<Vec<f64>>) {
            let model = LlamaCausalLM::new(&toy_config(64), 7, t4_core::DType::F64).unwrap();
            let m = t4_models::CausalLM::Llama(model);
            let batches = toy_batches(4, 2, 8, 64);
            let cfg = TrainerConfig {
                mode: TrainingMode::FullFinetuning,
                epochs: 2,
                gradient_accumulation: 2,
                learning_rate: 1e-2,
                schedule: LrSchedule::Constant,
                optimizer: OptimizerKind::AdamW8Bit,
                checkpoint_every_steps: Some(2),
                ..Default::default()
            };
            let run = Trainer::new(cfg).train(&m, &batches, out).unwrap();
            let weights = m
                .named_parameters()
                .iter()
                .map(|(_, w)| w.data().to_f64s())
                .collect();
            (run, weights)
        };
        let (run1, w1) = run_once(Some(dir.to_str().unwrap()));
        assert!(run1.epoch_losses[1] < run1.epoch_losses[0]);
        assert!(run1.micro_losses.iter().all(|l| l.is_finite()));
        assert!(!run1.checkpoints.is_empty());

        let (run2, w2) = run_once(None);
        assert_eq!(
            run1.micro_losses, run2.micro_losses,
            "8-bit run not reproducible"
        );
        assert_eq!(w1, w2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn train_guards() {
        let model = LlamaCausalLM::new(&toy_config(64), 3, t4_core::DType::F64).unwrap();
        let m = t4_models::CausalLM::Llama(model);
        let batches = toy_batches(2, 2, 8, 64);

        // LoRA without adapters refuses honestly (Phase 6 names the fix).
        let cfg = TrainerConfig {
            mode: TrainingMode::Lora,
            ..Default::default()
        };
        let err = Trainer::new(cfg).train(&m, &batches, None).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Phase 6"), "got: {msg}");
        assert!(msg.contains("enable_lora"), "got: {msg}");
        // Full-parameter mode over an injected model refuses too.
        let mut m2 = t4_models::CausalLM::Llama(
            LlamaCausalLM::new(&toy_config(64), 3, t4_core::DType::F64).unwrap(),
        );
        t4_models::lora::enable_lora(&mut m2, &t4_models::lora::LoraConfig::default()).unwrap();
        let cfg = TrainerConfig {
            mode: TrainingMode::FullFinetuning,
            ..Default::default()
        };
        let msg = Trainer::new(cfg)
            .train(&m2, &batches, None)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("merge_lora"), "got: {msg}");
        let cfg = TrainerConfig {
            mode: TrainingMode::Qlora,
            ..Default::default()
        };
        assert!(Trainer::new(cfg)
            .train(&m, &batches, None)
            .unwrap_err()
            .to_string()
            .contains("Phase 7"));

        // Empty batches.
        let cfg = TrainerConfig {
            mode: TrainingMode::FullFinetuning,
            ..Default::default()
        };
        assert!(Trainer::new(cfg).train(&m, &[], None).is_err());

        // batch_size mismatch with data.
        let cfg = TrainerConfig {
            mode: TrainingMode::FullFinetuning,
            batch_size: 3,
            ..Default::default()
        };
        assert!(Trainer::new(cfg).train(&m, &batches, None).is_err());

        // ragged batch list
        let mut ragged = toy_batches(2, 2, 8, 64);
        ragged.push(
            Tensor::from_f64s(
                vec![0.0; 2 * 4],
                t4_core::Shape::new(vec![2, 4]).unwrap(),
                t4_core::DType::I64,
            )
            .unwrap(),
        );
        let cfg = TrainerConfig {
            mode: TrainingMode::FullFinetuning,
            ..Default::default()
        };
        assert!(Trainer::new(cfg).train(&m, &ragged, None).is_err());

        // non-integer batch dtype
        let floaty = vec![Tensor::from_f64s(
            vec![0.0; 4],
            t4_core::Shape::new(vec![2, 2]).unwrap(),
            t4_core::DType::F64,
        )
        .unwrap()];
        let cfg = TrainerConfig {
            mode: TrainingMode::FullFinetuning,
            batch_size: 2,
            ..Default::default()
        };
        assert!(Trainer::new(cfg).train(&m, &floaty, None).is_err());
    }

    #[test]
    fn checkpoint_roundtrip_and_exact_resume() {
        // Run twice: once in F64 and once in F32 — the F32 path is the
        // realistic one (loaded checkpoints) and must round-trip exactly.
        for dt in [t4_core::DType::F64, t4_core::DType::F32] {
            check_roundtrip(dt);
        }
    }

    fn check_roundtrip(dt: t4_core::DType) {
        let dir =
            std::env::temp_dir().join(format!("t4_trainer_ckpt_{}_{:?}", std::process::id(), dt));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Reference run: 2 steps, checkpoint at step 2 (the final one).
        let make = || {
            let model = LlamaCausalLM::new(&toy_config(64), 5, dt).unwrap();
            t4_models::CausalLM::Llama(model)
        };
        let batches = toy_batches(2, 2, 8, 64);
        let cfg = TrainerConfig {
            mode: TrainingMode::FullFinetuning,
            epochs: 2, // 2 batches/accum1 => 2 steps
            gradient_accumulation: 1,
            learning_rate: 1e-2,
            schedule: LrSchedule::Constant,
            max_steps: Some(4), // never reached
            batch_size: 2,
            ..Default::default()
        };

        let m1 = make();
        let run1 = Trainer::new(cfg.clone())
            .train(&m1, &batches, Some(dir.to_str().unwrap()))
            .unwrap();
        // 2 batches x 2 epochs at accum 1 => 4 optimizer steps.
        assert_eq!(run1.steps_done, 4);
        let ckpt = latest_checkpoint(&dir).unwrap();

        // A *different* model (fresh weights) restores to m1 exactly.
        let m2 = make();
        let mut opt2 = AdamW::with_lr(1e-2);
        let state = restore_checkpoint(&m2, &mut opt2, &ckpt).unwrap();
        assert_eq!(state.step, 4);
        let w1 = m1.named_parameters();
        let w2 = m2.named_parameters();
        for ((n1, a), (n2, b)) in w1.iter().zip(w2.iter()) {
            assert_eq!(n1, n2);
            assert!(
                a.data().to_f64s() == b.data().to_f64s(),
                "weight {n1} differs after restore ({dt})"
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn auto_recovery_resumes_and_matches_uninterrupted() {
        // Interrupted run (max_steps = 1) then auto-resumed must produce
        // exactly the losses and weights of one uninterrupted 2-step run.
        let dir = std::env::temp_dir().join(format!("t4_trainer_recover_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let make = || {
            let model = LlamaCausalLM::new(&toy_config(64), 11, t4_core::DType::F64).unwrap();
            t4_models::CausalLM::Llama(model)
        };
        let batches = toy_batches(2, 2, 8, 64);
        let cfg = TrainerConfig {
            mode: TrainingMode::FullFinetuning,
            epochs: 2,
            gradient_accumulation: 1,
            learning_rate: 1e-2,
            schedule: LrSchedule::Constant,
            batch_size: 2,
            checkpoint_every_steps: Some(1),
            ..Default::default()
        };

        // Uninterrupted reference.
        let m_ref = make();
        let run_ref = Trainer::new(cfg.clone())
            .train(&m_ref, &batches, None)
            .unwrap();
        assert_eq!(run_ref.steps_done, 4);

        // Interrupted after 1 step (checkpoint at 1), then resumed.
        let m1 = make();
        let mut cfg_stop = cfg.clone();
        cfg_stop.max_steps = Some(1);
        let run1 = Trainer::new(cfg_stop)
            .train(&m1, &batches, Some(dir.to_str().unwrap()))
            .unwrap();
        assert_eq!(run1.steps_done, 1);

        let m2 = make(); // fresh weights — recovery must restore m1's
        let run2 = Trainer::new(cfg.clone())
            .train(&m2, &batches, Some(dir.to_str().unwrap()))
            .unwrap();
        assert!(run2.resumed_from.is_some());
        assert_eq!(run2.global_step, 4);
        // The resumed run's full curve (pre-resume + new micros) matches
        // the uninterrupted run bit-for-bit.
        assert_eq!(run2.micro_losses, run_ref.micro_losses);
        // ...and so do the final weights.
        for ((n, a), (_, b)) in m_ref
            .named_parameters()
            .iter()
            .zip(m2.named_parameters().iter())
        {
            assert!(
                a.data().to_f64s() == b.data().to_f64s(),
                "weight {n} differs between uninterrupted and resumed runs"
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn progress_callback_reports_and_can_stop() {
        let batches = toy_batches(4, 2, 8, 64);
        let cfg = TrainerConfig {
            mode: TrainingMode::FullFinetuning,
            epochs: 3,
            batch_size: 2,
            gradient_accumulation: 2,
            learning_rate: 1e-2,
            schedule: LrSchedule::Constant,
            warmup_steps: 0,
            max_grad_norm: Some(1.0),
            ..Default::default()
        };
        let model = t4_models::CausalLM::Llama(
            LlamaCausalLM::new(&toy_config(64), 3, t4_core::DType::F64).unwrap(),
        );

        let mut seen = Vec::new();
        let run = Trainer::new(cfg)
            .train_with_callback(&model, &batches, None, |p| {
                seen.push((p.epoch, p.micro_step, p.loss));
                if seen.len() == 3 {
                    TrainControl::Stop
                } else {
                    TrainControl::Continue
                }
            })
            .unwrap();
        assert_eq!(seen.len(), 3);
        assert_eq!(seen[0].0, 1);
        assert_eq!(seen[2].1, 3);
        assert_eq!(seen[2].2, run.micro_losses[2]);
        assert!(run.cancelled);
        assert_eq!(run.micro_losses.len(), 3);
        // The callback stops before the second optimizer step; the first
        // window (2 micros) still updated the weights.
        assert_eq!(run.steps_done, 1);
    }
}
