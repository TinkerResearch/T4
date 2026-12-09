//! Model browsing, import, inspection and deletion.

use std::path::{Path, PathBuf};

use t4_studio_api::{ImportModelRequest, ModelInfo};
use tauri::State;

use crate::pipeline;
use crate::settings;
use crate::state::AppState;
use crate::util;

pub fn info_from_dir(dir: &Path) -> ModelInfo {
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model")
        .to_string();
    let modified_ms = util::modified_ms(dir);
    match pipeline::inspect_model(&dir.to_string_lossy()) {
        Ok(m) => ModelInfo {
            name,
            path: dir.to_string_lossy().into_owned(),
            architecture: m.architecture,
            layers: m.layers,
            hidden: m.hidden,
            heads: m.heads,
            kv_heads: m.kv_heads,
            vocab: m.vocab,
            context: m.context,
            parameters: m.params_estimate,
            parameters_exact: m.params_exact,
            bytes_on_disk: m.bytes_on_disk,
            has_tokenizer: m.has_tokenizer,
            has_adapter: m.has_adapter,
            has_quant: m.has_quant,
            dtype: m.dtype,
            modified_ms,
            error: None,
        },
        Err(e) => ModelInfo {
            name,
            path: dir.to_string_lossy().into_owned(),
            architecture: "unknown".into(),
            layers: 0,
            hidden: 0,
            heads: 0,
            kv_heads: 0,
            vocab: 0,
            context: 0,
            parameters: 0,
            parameters_exact: false,
            bytes_on_disk: util::dir_size(dir),
            has_tokenizer: dir.join("tokenizer.json").is_file(),
            has_adapter: dir.join("adapter_config.json").is_file(),
            has_quant: dir.join("quant_config.json").is_file(),
            dtype: None,
            modified_ms,
            error: Some(e),
        },
    }
}

pub fn list_in(root: &Path) -> Vec<ModelInfo> {
    let mut out: Vec<ModelInfo> = util::list_subdirs(root)
        .iter()
        .map(|dir| info_from_dir(dir))
        .collect();
    out.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    out
}

#[tauri::command]
pub fn list_models(state: State<'_, AppState>) -> Result<Vec<ModelInfo>, String> {
    let settings = state.settings();
    let root = PathBuf::from(&settings.model_dir);
    settings::ensure_dir(&root)?;
    Ok(list_in(&root))
}

#[tauri::command]
pub fn inspect_model(path: String) -> Result<ModelInfo, String> {
    let dir = PathBuf::from(&path);
    if !dir.is_dir() {
        return Err(format!("{path}: not a directory"));
    }
    let info = info_from_dir(&dir);
    if let Some(err) = &info.error {
        return Err(err.clone());
    }
    Ok(info)
}

#[tauri::command]
pub async fn import_model(
    state: State<'_, AppState>,
    req: ImportModelRequest,
) -> Result<ModelInfo, String> {
    let root = PathBuf::from(state.settings().model_dir);
    let source = PathBuf::from(&req.source);
    if !source.is_dir() {
        return Err(format!("{}: not a directory", req.source));
    }
    if !source.join("config.json").is_file() {
        return Err(format!(
            "{}: no config.json — point at a Hugging Face model directory",
            req.source
        ));
    }
    let name = if req.name.trim().is_empty() {
        source
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model")
            .to_string()
    } else {
        util::sanitize_name(&req.name)
    };
    let target = root.join(&name);
    if util::is_within(&source, &root) && source == target {
        let info = info_from_dir(&target);
        state.log(
            "info",
            "models",
            format!("Model already registered: {}", target.display()),
        );
        return Ok(info);
    }
    if target.exists() {
        return Err(format!("{} already exists", target.display()));
    }
    let source2 = source.clone();
    let target2 = target.clone();
    tauri::async_runtime::spawn_blocking(move || util::copy_dir_all(&source2, &target2))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("copying model: {e}"))?;
    let info = info_from_dir(&target);
    state.log(
        "info",
        "models",
        format!(
            "Imported model {} ({} parameters)",
            info.name, info.parameters
        ),
    );
    state.emit(crate::events::MODELS_CHANGED);
    Ok(info)
}

#[tauri::command]
pub async fn create_demo_workspace(state: State<'_, AppState>) -> Result<ModelInfo, String> {
    let settings = state.settings();
    let models = PathBuf::from(&settings.model_dir);
    let datasets = PathBuf::from(&settings.dataset_dir);
    settings::ensure_dir(&models)?;
    settings::ensure_dir(&datasets)?;
    let model_dir = models.join("t4-demo");
    let dataset_path = datasets.join("t4-demo.jsonl");
    let model_dir2 = model_dir.clone();
    let dataset_path2 = dataset_path.clone();
    tauri::async_runtime::spawn_blocking(move || {
        t4_models::demo::write_demo_checkpoint(&model_dir2).map_err(|e| e.to_string())?;
        t4_data::demo::write_demo_jsonl(&dataset_path2, 120).map_err(|e| e.to_string())?;
        Ok::<(), String>(())
    })
    .await
    .map_err(|e| e.to_string())??;
    let info = info_from_dir(&model_dir);
    state.log(
        "info",
        "models",
        format!(
            "Demo workspace ready: {} and {}",
            model_dir.display(),
            dataset_path.display()
        ),
    );
    state.emit(crate::events::MODELS_CHANGED);
    state.emit(crate::events::DATASETS_CHANGED);
    Ok(info)
}

#[tauri::command]
pub fn delete_model(state: State<'_, AppState>, path: String) -> Result<(), String> {
    let settings = state.settings();
    let root = PathBuf::from(&settings.model_dir);
    let target = PathBuf::from(&path);
    if !target.is_dir() {
        return Err(format!("{path}: not a directory"));
    }
    if target == root || !util::is_within(&target, &root) {
        return Err(format!(
            "{path}: refusing to delete outside the configured model directory"
        ));
    }
    std::fs::remove_dir_all(&target).map_err(|e| format!("{}: {e}", target.display()))?;
    state.log(
        "warn",
        "models",
        format!("Deleted model {}", target.display()),
    );
    state.emit(crate::events::MODELS_CHANGED);
    Ok(())
}
