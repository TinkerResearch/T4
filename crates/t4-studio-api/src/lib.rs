//! Typed IPC models for T4 Studio.
//!
//! The Tauri backend serializes these structs, the Leptos frontend
//! deserializes them, and both compile from this single definition. Keep the
//! crate free of backend-only dependencies so it builds for wasm unchanged.

use serde::{Deserialize, Serialize};

/// Optional metric: `None` means the platform/backend cannot report it,
/// which the UI must render as "unavailable", never as zero.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub capability: String,
    pub total_memory: u64,
    pub used_memory: Option<u64>,
    pub free_memory: Option<u64>,
    pub utilization_percent: Option<f32>,
    pub temperature_c: Option<f32>,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SystemInfo {
    pub t4_version: String,
    pub os: String,
    pub arch: String,
    pub cpu_model: Option<String>,
    pub cpu_threads: usize,
    pub total_ram: Option<u64>,
    pub available_ram: Option<u64>,
    pub process_rss: Option<u64>,
    pub cuda_available: bool,
    pub cuda_error: Option<String>,
    pub devices: Vec<GpuInfo>,
    pub data_dir: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct DashboardStats {
    pub models: usize,
    pub datasets: usize,
    pub experiments: usize,
    pub checkpoints: usize,
    pub evaluations: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelInfo {
    pub name: String,
    pub path: String,
    pub architecture: String,
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub context: usize,
    pub parameters: u64,
    pub parameters_exact: bool,
    pub bytes_on_disk: u64,
    pub has_tokenizer: bool,
    pub has_adapter: bool,
    pub has_quant: bool,
    /// Declared checkpoint dtype from `config.json` (`torch_dtype`), if present.
    #[serde(default)]
    pub dtype: Option<String>,
    pub modified_ms: Option<u64>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DatasetInfo {
    pub name: String,
    pub path: String,
    pub format: String,
    pub records: u64,
    pub conversations: u64,
    pub bytes: u64,
    pub tokens: Option<u64>,
    pub tokenizer: Option<String>,
    pub modified_ms: Option<u64>,
    pub valid: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DatasetPreview {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub total: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainingConfig {
    pub experiment_name: String,
    pub model_dir: String,
    pub dataset_path: String,
    pub output_dir: String,
    pub mode: String,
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
    pub assistant_only_loss: bool,
    pub gradient_checkpointing: bool,
    pub packing: bool,
    pub compact_qlora: bool,
    pub validation_split: f64,
    pub export_after: String,
    pub export_name: String,
    pub device: String,
    pub precision: String,
    /// Warmup steps; 0 asks the trainer for its automatic value.
    #[serde(default)]
    pub warmup_steps: usize,
    /// `linear_warmup`, `cosine` or `constant`.
    #[serde(default = "default_scheduler")]
    pub scheduler: String,
    /// Validate every N optimizer steps when a validation split exists.
    #[serde(default = "default_eval_every")]
    pub eval_every_steps: usize,
    /// Stop after N validations without improvement; 0 disables it.
    #[serde(default)]
    pub early_stopping_patience: usize,
}

fn default_scheduler() -> String {
    "linear_warmup".into()
}

fn default_eval_every() -> usize {
    1
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            experiment_name: String::new(),
            model_dir: String::new(),
            dataset_path: String::new(),
            output_dir: String::new(),
            mode: "lora".into(),
            epochs: 3,
            batch_size: 2,
            grad_accum: 4,
            learning_rate: 2e-4,
            seq_len: 64,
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
            assistant_only_loss: false,
            gradient_checkpointing: false,
            packing: false,
            compact_qlora: true,
            validation_split: 0.0,
            export_after: String::new(),
            export_name: "t4-export".into(),
            device: "cpu".into(),
            precision: "f32".into(),
            warmup_steps: 0,
            scheduler: default_scheduler(),
            eval_every_steps: default_eval_every(),
            early_stopping_patience: 0,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TrainingStatus {
    pub state: String,
    pub experiment_id: Option<String>,
    pub message: Option<String>,
    pub started_at_ms: Option<u64>,
    pub finished_at_ms: Option<u64>,
    pub elapsed_secs: f64,
    pub epoch: usize,
    pub epochs: usize,
    pub step: usize,
    pub total_steps: usize,
    pub micro_step: usize,
    pub total_micros: usize,
    pub loss: Option<f64>,
    pub eval_loss: Option<f64>,
    pub best_loss: Option<f64>,
    pub learning_rate: Option<f64>,
    pub grad_norm: Option<f64>,
    pub tokens_per_sec: Option<f64>,
    pub gpu_utilization: Option<f32>,
    pub vram_used: Option<u64>,
    pub eta_secs: Option<f64>,
    pub can_pause: bool,
    pub can_resume: bool,
    pub can_stop: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProgressEvent {
    pub experiment_id: String,
    pub status: TrainingStatus,
    pub loss: f64,
    pub micro_step: usize,
    pub total_micros: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Experiment {
    pub id: String,
    pub name: String,
    pub status: String,
    pub started_at_ms: u64,
    pub finished_at_ms: Option<u64>,
    pub config: TrainingConfig,
    pub final_loss: Option<f64>,
    pub best_loss: Option<f64>,
    pub steps: usize,
    pub micros: usize,
    pub elapsed_secs: f64,
    pub output_dir: String,
    pub artifacts: Vec<String>,
    pub error: Option<String>,
    pub loss_series: Vec<f64>,
    pub eval_losses: Vec<(usize, f64)>,
    pub epoch_losses: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExperimentSummary {
    pub id: String,
    pub name: String,
    pub status: String,
    pub started_at_ms: u64,
    pub finished_at_ms: Option<u64>,
    pub final_loss: Option<f64>,
    pub best_loss: Option<f64>,
    pub mode: String,
    pub model_name: String,
    pub dataset_name: String,
    pub steps: usize,
    pub elapsed_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CheckpointInfo {
    pub path: String,
    pub name: String,
    pub step: usize,
    pub mode: String,
    pub files: usize,
    pub bytes: u64,
    pub modified_ms: Option<u64>,
    pub experiment_id: Option<String>,
    /// Base model recorded by the experiment that wrote this checkpoint.
    #[serde(default)]
    pub model_name: Option<String>,
    pub valid: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvaluationConfig {
    pub model_dir: String,
    pub dataset_path: String,
    pub seq_len: usize,
    pub batch_size: usize,
    pub max_batches: usize,
    pub assistant_only_loss: bool,
    pub adapter_dir: String,
}

impl Default for EvaluationConfig {
    fn default() -> Self {
        Self {
            model_dir: String::new(),
            dataset_path: String::new(),
            seq_len: 64,
            batch_size: 2,
            max_batches: 0,
            assistant_only_loss: false,
            adapter_dir: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvaluationResult {
    pub id: String,
    pub model_dir: String,
    pub dataset_path: String,
    pub created_at_ms: u64,
    pub loss: Option<f64>,
    pub perplexity: Option<f64>,
    pub tokens: usize,
    pub batches: usize,
    pub duration_secs: f64,
    pub error: Option<String>,
    pub config: EvaluationConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LogEvent {
    pub seq: u64,
    pub at_ms: u64,
    pub level: String,
    pub source: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LogQuery {
    pub limit: usize,
    pub level: String,
    pub search: String,
}

impl Default for LogQuery {
    fn default() -> Self {
        Self {
            limit: 500,
            level: "debug".into(),
            search: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AppSettings {
    pub theme: String,
    pub sidebar_collapsed: bool,
    pub sidebar_width: f32,
    pub model_dir: String,
    pub dataset_dir: String,
    pub checkpoint_dir: String,
    pub export_dir: String,
    pub output_dir: String,
    pub default_device: String,
    pub default_precision: String,
    pub auto_scroll_logs: bool,
    pub min_log_level: String,
    pub log_to_file: bool,
    pub log_file: String,
    pub confirm_destructive: bool,
    pub last_page: String,
    pub last_training: TrainingConfig,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            theme: "dark".into(),
            sidebar_collapsed: false,
            sidebar_width: 232.0,
            model_dir: String::new(),
            dataset_dir: String::new(),
            checkpoint_dir: String::new(),
            export_dir: String::new(),
            output_dir: String::new(),
            default_device: "cpu".into(),
            default_precision: "f32".into(),
            auto_scroll_logs: true,
            min_log_level: "info".into(),
            log_to_file: false,
            log_file: String::new(),
            confirm_destructive: true,
            last_page: "dashboard".into(),
            last_training: TrainingConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AboutInfo {
    pub version: String,
    pub license: String,
    pub backend: String,
    pub frontend: String,
    pub repo: String,
    pub build_profile: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Dashboard {
    pub stats: DashboardStats,
    pub system: SystemInfo,
    pub training: TrainingStatus,
    pub recent_experiments: Vec<ExperimentSummary>,
    pub recent_checkpoints: Vec<CheckpointInfo>,
    pub recent_logs: Vec<LogEvent>,
    pub paths: AppSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteRequest {
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImportModelRequest {
    pub source: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImportDatasetRequest {
    pub source: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExportCheckpointRequest {
    pub checkpoint: String,
    pub format: String,
    pub out: String,
    pub name: String,
    pub f16: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StartTrainingRequest {
    pub config: TrainingConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunEvaluationRequest {
    pub config: EvaluationConfig,
}
