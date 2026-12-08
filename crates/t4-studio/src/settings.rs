//! Persisted Studio preferences (plain JSON, no platform crates).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub page: String,
    pub model_dir: String,
    pub dataset_path: String,
    pub output_dir: String,
    pub adapter_dir: String,
    pub export_out: String,
    pub mode: String,
    pub epochs: usize,
    pub batch_size: usize,
    pub grad_accum: usize,
    pub learning_rate: f64,
    pub seq_len: usize,
    pub lora_rank: usize,
    pub lora_alpha: f64,
    pub qlora_group: usize,
    pub qlora_double_quant: bool,
    pub optimizer: String,
    pub seed: u64,
    pub max_grad_norm: f64,
    pub checkpoint_every: usize,
    pub resume: bool,
    pub export_after: String,
    pub export_format: String,
    pub advanced_open: bool,
    /// v1.0.2: loss only on assistant tokens.
    pub assistant_only_loss: bool,
    /// v1.0.2: recompute activations in backward.
    pub gradient_checkpointing: bool,
    /// v1.0.2: pack conversations into fixed blocks (padding-free).
    pub packing: bool,
    /// v1.0.2: keep the QLoRA base in packed 4-bit storage.
    pub compact_qlora: bool,
}

impl Default for Settings {
    fn default() -> Self {
        let data = data_dir();
        Settings {
            page: "dashboard".into(),
            model_dir: String::new(),
            dataset_path: String::new(),
            output_dir: data.join("runs").to_string_lossy().into_owned(),
            adapter_dir: String::new(),
            export_out: data.join("exports").to_string_lossy().into_owned(),
            mode: "lora".into(),
            epochs: 3,
            batch_size: 2,
            grad_accum: 4,
            learning_rate: 2e-4,
            seq_len: 64,
            lora_rank: 8,
            lora_alpha: 16.0,
            qlora_group: 64,
            qlora_double_quant: false,
            optimizer: "adamw".into(),
            seed: 42,
            max_grad_norm: 1.0,
            checkpoint_every: 0,
            resume: false,
            export_after: String::new(),
            export_format: "gguf".into(),
            advanced_open: false,
            assistant_only_loss: false,
            gradient_checkpointing: false,
            packing: false,
            compact_qlora: true,
        }
    }
}

impl Settings {
    /// Point the paths at a freshly generated demo workspace.
    pub fn use_demo_workspace(&mut self, root: &std::path::Path) {
        self.model_dir = root.join("model").to_string_lossy().into_owned();
        self.dataset_path = root.join("dataset.jsonl").to_string_lossy().into_owned();
        self.output_dir = root.join("output").to_string_lossy().into_owned();
        self.adapter_dir = root
            .join("output")
            .join("adapter")
            .to_string_lossy()
            .into_owned();
        self.export_out = root.join("export").to_string_lossy().into_owned();
    }
}

/// Per-user data directory for runs, exports and the demo workspace.
pub fn data_dir() -> PathBuf {
    let base = if cfg!(target_os = "windows") {
        std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support/T4"))
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
    };
    base.unwrap_or_else(|| PathBuf::from(".")).join("t4-studio")
}

/// `%APPDATA%\t4-studio\settings.json`,
/// `~/Library/Application Support/t4-studio/settings.json`, or
/// `$XDG_CONFIG_HOME/t4-studio/settings.json`.
pub fn config_path() -> Option<PathBuf> {
    let base = if cfg!(target_os = "windows") {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support"))
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
    };
    base.map(|b| b.join("t4-studio").join("settings.json"))
}

/// Load settings, returning the parse warning (if any) so the UI can show it.
pub fn load() -> (Settings, Option<String>) {
    let Some(path) = config_path() else {
        return (Settings::default(), None);
    };
    match std::fs::read_to_string(&path) {
        Ok(raw) => match serde_json::from_str::<Settings>(&raw) {
            Ok(s) => (s, None),
            Err(e) => (
                Settings::default(),
                Some(format!("{}: {e} (using defaults)", path.display())),
            ),
        },
        Err(_) => (Settings::default(), None),
    }
}

pub fn save(settings: &Settings) -> Result<(), String> {
    let Some(path) = config_path() else {
        return Ok(());
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(settings).map_err(|e| e.to_string())?;
    std::fs::write(&path, json).map_err(|e| format!("{}: {e}", path.display()))
}
