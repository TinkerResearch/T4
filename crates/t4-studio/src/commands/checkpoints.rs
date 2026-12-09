//! Checkpoint discovery, validation, loading and export.

use std::path::{Path, PathBuf};

use t4_studio_api::{CheckpointInfo, ExportCheckpointRequest};
use tauri::State;

use crate::commands::experiments;
use crate::settings;
use crate::state::AppState;
use crate::util;

fn collect(root: &Path, depth: usize, out: &mut Vec<PathBuf>, seen: &mut Vec<PathBuf>) {
    if depth == 0 || !root.is_dir() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with("checkpoint-") && path.join("trainer_state.json").is_file() {
            let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
            if !seen.contains(&canonical) {
                seen.push(canonical);
                out.push(path);
            }
        } else {
            collect(&path, depth - 1, out, seen);
        }
    }
}

pub fn roots(settings: &t4_studio_api::AppSettings) -> Vec<PathBuf> {
    let mut roots = vec![
        PathBuf::from(&settings.checkpoint_dir),
        PathBuf::from(&settings.output_dir),
    ];
    for exp in experiments::all() {
        roots.push(PathBuf::from(exp.output_dir));
    }
    roots.sort();
    roots.dedup();
    roots
}

pub fn all(settings: &t4_studio_api::AppSettings) -> Vec<CheckpointInfo> {
    let mut dirs = Vec::new();
    let mut seen = Vec::new();
    for root in roots(settings) {
        collect(&root, 4, &mut dirs, &mut seen);
    }
    let mut out: Vec<CheckpointInfo> = dirs.iter().map(|d| info_from_dir(d)).collect();
    out.sort_by_key(|a| std::cmp::Reverse(a.modified_ms));
    out
}

pub fn info_from_dir(dir: &Path) -> CheckpointInfo {
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("checkpoint")
        .to_string();
    let path = dir.to_string_lossy().into_owned();
    let modified_ms = util::modified_ms(dir);
    let experiment = experiments::find_by_output(&path);
    let experiment_id = experiment.as_ref().map(|e| e.id.clone());
    let model_name = experiment.as_ref().map(|e| {
        Path::new(&e.config.model_dir)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model")
            .to_string()
    });
    let manifest = std::fs::read_to_string(dir.join("manifest.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<t4_trainer::CheckpointManifest>(&raw).ok());
    let trainer_state = std::fs::read_to_string(dir.join("trainer_state.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok());
    let step = manifest
        .as_ref()
        .map(|m| m.step)
        .or_else(|| {
            trainer_state
                .as_ref()
                .and_then(|v| v.get("step"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        })
        .or_else(|| {
            name.strip_prefix("checkpoint-")
                .and_then(|s| s.parse::<usize>().ok())
        })
        .unwrap_or(0);
    let mode = manifest
        .as_ref()
        .map(|m| m.mode.clone())
        .or_else(|| {
            trainer_state
                .as_ref()
                .and_then(|v| v.get("config"))
                .and_then(|c| c.get("mode"))
                .and_then(|m| m.as_str())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| "unknown".into());
    let (files, bytes) = match &manifest {
        Some(m) => (m.files.len(), m.files.iter().map(|f| f.bytes).sum()),
        None => (0, util::dir_size(dir)),
    };
    let valid = trainer_state.is_some();
    CheckpointInfo {
        path,
        name,
        step,
        mode,
        files,
        bytes,
        modified_ms,
        experiment_id,
        model_name,
        valid,
        error: if valid {
            None
        } else {
            Some("trainer_state.json is missing".into())
        },
    }
}

#[tauri::command]
pub fn list_checkpoints(state: State<'_, AppState>) -> Result<Vec<CheckpointInfo>, String> {
    Ok(all(&state.settings()))
}

#[tauri::command]
pub fn validate_checkpoint(path: String) -> Result<CheckpointInfo, String> {
    let dir = PathBuf::from(&path);
    if !dir.is_dir() {
        return Err(format!("{path}: not a directory"));
    }
    let info = t4_trainer::validate_checkpoint(&dir).map_err(|e| e.to_string())?;
    Ok(CheckpointInfo {
        path: path.clone(),
        name: dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("checkpoint")
            .to_string(),
        step: info.step,
        mode: info.mode,
        files: info.files,
        bytes: info.bytes,
        modified_ms: util::modified_ms(&dir),
        experiment_id: experiments::find_by_output(&path).map(|e| e.id),
        model_name: experiments::find_by_output(&path).map(|e| {
            Path::new(&e.config.model_dir)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model")
                .to_string()
        }),
        valid: true,
        error: None,
    })
}

#[tauri::command]
pub fn load_checkpoint(state: State<'_, AppState>, path: String) -> Result<CheckpointInfo, String> {
    let info = validate_checkpoint(path.clone())?;
    state.log(
        "info",
        "checkpoints",
        format!("Verified checkpoint {} (step {})", info.name, info.step),
    );
    Ok(info)
}

fn allowed_roots(settings: &t4_studio_api::AppSettings) -> Vec<PathBuf> {
    let mut roots = vec![
        PathBuf::from(&settings.checkpoint_dir),
        PathBuf::from(&settings.output_dir),
        settings::runs_dir(),
    ];
    for exp in experiments::all() {
        roots.push(PathBuf::from(exp.output_dir));
    }
    roots
}

#[tauri::command]
pub fn delete_checkpoint(state: State<'_, AppState>, path: String) -> Result<(), String> {
    let settings = state.settings();
    let dir = PathBuf::from(&path);
    if !dir.is_dir() {
        return Err(format!("{path}: not a directory"));
    }
    let allowed = allowed_roots(&settings)
        .iter()
        .any(|root| util::is_within(&dir, root));
    if !allowed {
        return Err(format!(
            "{path}: refusing to delete outside the configured checkpoint directories"
        ));
    }
    std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    state.log(
        "warn",
        "checkpoints",
        format!("Deleted checkpoint {}", dir.display()),
    );
    state.emit(crate::events::CHECKPOINTS_CHANGED);
    Ok(())
}

#[tauri::command]
pub async fn export_checkpoint(
    state: State<'_, AppState>,
    req: ExportCheckpointRequest,
) -> Result<String, String> {
    let ckpt = PathBuf::from(&req.checkpoint);
    if !ckpt.is_dir() {
        return Err(format!("{}: not a directory", req.checkpoint));
    }
    t4_trainer::validate_checkpoint(&ckpt).map_err(|e| e.to_string())?;
    let exp = experiments::find_by_output(&req.checkpoint).ok_or_else(|| {
        "This checkpoint is not associated with a recorded experiment, so the base model \
         directory is unknown. Export the experiment's artifacts instead."
            .to_string()
    })?;
    let out = req.out.clone();
    let format = req.format.clone();
    let name = req.name.clone();
    let f16 = req.f16;
    let base = exp.config.model_dir.clone();
    let checkpoint = req.checkpoint.clone();
    state.log(
        "info",
        "checkpoints",
        format!("Exporting {} as {format} to {out}", req.checkpoint),
    );
    let result = tauri::async_runtime::spawn_blocking(move || -> Result<String, String> {
        let mut model = t4_models::from_pretrained(&base).map_err(|e| e.to_string())?;
        if ckpt.join("quant_config.json").is_file() {
            t4_models::qlora::load_qlora_adapter(&mut model, &checkpoint)
                .map_err(|e| e.to_string())?;
            t4_models::qlora::merge_qlora(&mut model).map_err(|e| e.to_string())?;
        } else if ckpt.join("adapter_model.safetensors").is_file() {
            t4_models::lora::load_lora_adapter(&mut model, &checkpoint)
                .map_err(|e| e.to_string())?;
            t4_models::lora::merge_lora(&mut model).map_err(|e| e.to_string())?;
        } else if ckpt.join("model.safetensors").is_file() {
            let weights = t4_models::loading::load_safetensors_weights(&checkpoint)
                .map_err(|e| e.to_string())?;
            for (name, var) in model.named_parameters() {
                if let Some(t) = weights.get(&name) {
                    var.set_data(t.clone()).map_err(|e| e.to_string())?;
                }
            }
        } else {
            return Err(format!(
                "{}: no adapter_model.safetensors or model.safetensors",
                checkpoint
            ));
        }
        if format == "safetensors" {
            t4_models::export::to_safetensors(&model, &out).map_err(|e| e.to_string())?;
            t4_models::export::copy_tokenizer(&base, &out).map_err(|e| e.to_string())?;
        } else {
            t4_models::export::to_gguf(&model, &out, &name, f16).map_err(|e| e.to_string())?;
        }
        Ok(out)
    })
    .await
    .map_err(|e| e.to_string())?;
    match &result {
        Ok(path) => state.log("info", "checkpoints", format!("Export written to {path}")),
        Err(e) => state.log("error", "checkpoints", format!("Export failed: {e}")),
    }
    result
}
