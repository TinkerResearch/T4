//! Persisted Studio preferences and the per-user directory layout.
//!
//! Plain JSON, no platform crates. The backend owns the file; the Leptos UI
//! only sees typed `AppSettings` values.

use std::path::{Path, PathBuf};

use t4_studio_api::AppSettings;

/// Per-user data directory for models, datasets, runs and exports.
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

pub fn models_dir() -> PathBuf {
    data_dir().join("models")
}

pub fn datasets_dir() -> PathBuf {
    data_dir().join("datasets")
}

pub fn runs_dir() -> PathBuf {
    data_dir().join("runs")
}

pub fn exports_dir() -> PathBuf {
    data_dir().join("exports")
}

pub fn experiments_dir() -> PathBuf {
    data_dir().join("experiments")
}

pub fn evaluations_dir() -> PathBuf {
    data_dir().join("evaluations")
}

pub fn logs_dir() -> PathBuf {
    data_dir().join("logs")
}

/// Settings with every empty path filled in from the user data directory.
pub fn default_settings() -> AppSettings {
    let output_dir = runs_dir().to_string_lossy().into_owned();
    AppSettings {
        model_dir: models_dir().to_string_lossy().into_owned(),
        dataset_dir: datasets_dir().to_string_lossy().into_owned(),
        checkpoint_dir: output_dir.clone(),
        output_dir: output_dir.clone(),
        export_dir: exports_dir().to_string_lossy().into_owned(),
        log_file: logs_dir()
            .join("t4-studio.log")
            .to_string_lossy()
            .into_owned(),
        last_training: t4_studio_api::TrainingConfig {
            output_dir,
            ..Default::default()
        },
        ..Default::default()
    }
}

pub fn normalize(mut settings: AppSettings) -> AppSettings {
    let defaults = default_settings();
    if settings.model_dir.trim().is_empty() {
        settings.model_dir = defaults.model_dir;
    }
    if settings.dataset_dir.trim().is_empty() {
        settings.dataset_dir = defaults.dataset_dir;
    }
    if settings.checkpoint_dir.trim().is_empty() {
        settings.checkpoint_dir = defaults.checkpoint_dir;
    }
    if settings.output_dir.trim().is_empty() {
        settings.output_dir = defaults.output_dir;
    }
    if settings.export_dir.trim().is_empty() {
        settings.export_dir = defaults.export_dir;
    }
    if settings.log_file.trim().is_empty() {
        settings.log_file = defaults.log_file;
    }
    if settings.sidebar_width < 160.0 || settings.sidebar_width > 520.0 {
        settings.sidebar_width = 232.0;
    }
    if settings.last_training.output_dir.trim().is_empty() {
        settings.last_training.output_dir = settings.output_dir.clone();
    }
    if settings.last_training.device.trim().is_empty() {
        settings.last_training.device = "cpu".into();
    }
    if settings.last_training.precision.trim().is_empty() {
        settings.last_training.precision = "f32".into();
    }
    settings
}

pub fn ensure_dirs(settings: &AppSettings) -> Result<(), String> {
    for dir in [
        settings.model_dir.as_str(),
        settings.dataset_dir.as_str(),
        settings.checkpoint_dir.as_str(),
        settings.output_dir.as_str(),
        settings.export_dir.as_str(),
    ] {
        if !dir.trim().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{dir}: {e}"))?;
        }
    }
    for dir in [experiments_dir(), evaluations_dir(), logs_dir(), data_dir()] {
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    Ok(())
}

/// Load settings, returning the parse warning (if any) so the UI can show it.
pub fn load() -> (AppSettings, Option<String>) {
    let Some(path) = config_path() else {
        return (default_settings(), None);
    };
    match std::fs::read_to_string(&path) {
        Ok(raw) => match serde_json::from_str::<AppSettings>(&raw) {
            Ok(s) => (normalize(s), None),
            Err(e) => (
                default_settings(),
                Some(format!("{}: {e} (using defaults)", path.display())),
            ),
        },
        Err(_) => (default_settings(), None),
    }
}

pub fn save(settings: &AppSettings) -> Result<(), String> {
    let Some(path) = config_path() else {
        return Ok(());
    };
    let settings = normalize(settings.clone());
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(&settings).map_err(|e| e.to_string())?;
    std::fs::write(&path, json).map_err(|e| format!("{}: {e}", path.display()))
}

/// Make sure a directory exists.
pub fn ensure_dir(path: &Path) -> Result<(), String> {
    std::fs::create_dir_all(path).map_err(|e| format!("{}: {e}", path.display()))
}
