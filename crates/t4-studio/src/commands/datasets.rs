//! Dataset browsing, preview, validation, import and token accounting.

use std::path::{Path, PathBuf};

use serde_json::Value;
use t4_studio_api::{DatasetInfo, DatasetPreview, ImportDatasetRequest};
use tauri::State;

use crate::settings;
use crate::state::AppState;
use crate::util;

const TOKENIZE_BYTE_LIMIT: u64 = 16 * 1024 * 1024;
const PREVIEW_ROWS: usize = 20;

fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn is_dataset_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jsonl") || e.eq_ignore_ascii_case("json"))
}

fn tokenizer_model(settings: &t4_studio_api::AppSettings) -> Option<String> {
    let root = PathBuf::from(&settings.model_dir);
    util::list_subdirs(&root)
        .into_iter()
        .find(|dir| dir.join("tokenizer.json").is_file())
        .map(|dir| dir.to_string_lossy().into_owned())
}

fn token_count(
    path: &Path,
    settings: &t4_studio_api::AppSettings,
) -> (Option<u64>, Option<String>) {
    if file_len(path) > TOKENIZE_BYTE_LIMIT {
        return (None, None);
    }
    let Some(model_dir) = tokenizer_model(settings) else {
        return (None, None);
    };
    let Ok(tokenizer) = t4_models::Tokenizer::from_model_dir(Path::new(&model_dir)) else {
        return (None, None);
    };
    let path_s = path.to_string_lossy().into_owned();
    let mut total = 0u64;
    if let Ok(conversations) = t4_data::read_conversations(&path_s) {
        let Ok(samples) =
            t4_data::tokenize_conversations(&conversations, &tokenizer, 4096, false, true)
        else {
            return (None, Some(model_dir));
        };
        for sample in &samples {
            total += sample.input_ids.len() as u64;
        }
        return (Some(total), Some(model_dir));
    }
    let Ok(records) = t4_data::read_jsonl(&path_s) else {
        return (None, Some(model_dir));
    };
    let Ok(seqs) = t4_data::tokenize_records(&records, &tokenizer) else {
        return (None, Some(model_dir));
    };
    for seq in &seqs {
        total += seq.len() as u64;
    }
    (Some(total), Some(model_dir))
}

pub fn info_from_path(path: &Path, settings: &t4_studio_api::AppSettings) -> DatasetInfo {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("dataset")
        .to_string();
    let path_s = path.to_string_lossy().into_owned();
    let bytes = file_len(path);
    let modified_ms = util::modified_ms(path);

    let conversations = t4_data::read_conversations(&path_s);
    let records = t4_data::read_jsonl(&path_s);
    let (format, record_count, conversation_count, valid, error) = match (&conversations, &records)
    {
        (Ok(c), Ok(r)) if !c.is_empty() => (
            "conversations".to_string(),
            r.len() as u64,
            c.len() as u64,
            true,
            None,
        ),
        (Ok(c), _) if !c.is_empty() => (
            "conversations".to_string(),
            c.len() as u64,
            c.len() as u64,
            true,
            None,
        ),
        (_, Ok(r)) => (
            "jsonl".to_string(),
            r.len() as u64,
            0,
            !r.is_empty(),
            if r.is_empty() {
                Some("dataset has no records".to_string())
            } else {
                None
            },
        ),
        (_, _) => (
            "unknown".to_string(),
            0,
            0,
            false,
            Some(
                conversations
                    .err()
                    .or_else(|| records.err())
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "unreadable dataset".into()),
            ),
        ),
    };
    let (tokens, tokenizer) = if valid {
        token_count(path, settings)
    } else {
        (None, None)
    };
    DatasetInfo {
        name,
        path: path_s,
        format,
        records: record_count,
        conversations: conversation_count,
        bytes,
        tokens,
        tokenizer,
        modified_ms,
        valid,
        error,
    }
}

pub fn list_in(root: &Path, settings: &t4_studio_api::AppSettings) -> Vec<DatasetInfo> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| is_dataset_file(p))
        .collect();
    files.sort();
    files.iter().map(|p| info_from_path(p, settings)).collect()
}

#[tauri::command]
pub fn list_datasets(state: State<'_, AppState>) -> Result<Vec<DatasetInfo>, String> {
    let settings = state.settings();
    let root = PathBuf::from(&settings.dataset_dir);
    settings::ensure_dir(&root)?;
    Ok(list_in(&root, &settings))
}

#[tauri::command]
pub fn inspect_dataset(state: State<'_, AppState>, path: String) -> Result<DatasetInfo, String> {
    let path = PathBuf::from(&path);
    if !path.is_file() {
        return Err(format!("{path:?}: not a file"));
    }
    Ok(info_from_path(&path, &state.settings()))
}

#[tauri::command]
pub fn preview_dataset(path: String, limit: Option<usize>) -> Result<DatasetPreview, String> {
    let path = PathBuf::from(&path);
    let limit = limit.unwrap_or(PREVIEW_ROWS).clamp(1, 200);
    if let Ok(records) = t4_data::read_jsonl(&path.to_string_lossy()) {
        let total = records.len() as u64;
        let mut columns: Vec<String> = Vec::new();
        for rec in records.iter().take(limit) {
            if let Some(obj) = rec.as_object() {
                for key in obj.keys() {
                    if !columns.contains(key) {
                        columns.push(key.clone());
                    }
                }
            }
        }
        if columns.is_empty() {
            columns.push("value".into());
        }
        let rows = records
            .iter()
            .take(limit)
            .map(|rec| {
                columns
                    .iter()
                    .map(|c| cell(rec.get(c).unwrap_or(&Value::Null)))
                    .collect()
            })
            .collect();
        return Ok(DatasetPreview {
            columns,
            rows,
            total,
        });
    }
    let conversations =
        t4_data::read_conversations(&path.to_string_lossy()).map_err(|e| e.to_string())?;
    let total = conversations.len() as u64;
    let rows = conversations
        .iter()
        .take(limit)
        .map(|c| {
            vec![
                c.messages.len().to_string(),
                c.messages
                    .iter()
                    .map(|m| format!("{}: {}", m.role, truncate(&m.content, 80)))
                    .collect::<Vec<_>>()
                    .join(" | "),
            ]
        })
        .collect();
    Ok(DatasetPreview {
        columns: vec!["messages".into(), "preview".into()],
        rows,
        total,
    })
}

fn cell(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => truncate(s, 160),
        other => truncate(&other.to_string(), 160),
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}

#[tauri::command]
pub async fn import_dataset(
    state: State<'_, AppState>,
    req: ImportDatasetRequest,
) -> Result<DatasetInfo, String> {
    let settings = state.settings();
    let root = PathBuf::from(&settings.dataset_dir);
    settings::ensure_dir(&root)?;
    let source = PathBuf::from(&req.source);
    if !source.is_file() {
        return Err(format!("{}: not a file", req.source));
    }
    let ext = source
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("jsonl")
        .to_ascii_lowercase();
    if ext != "jsonl" && ext != "json" {
        return Err(format!("{}: expected .jsonl or .json", req.source));
    }
    let name = if req.name.trim().is_empty() {
        source
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("dataset.jsonl")
            .to_string()
    } else {
        format!("{}.{}", util::sanitize_name(&req.name), ext)
    };
    let target = root.join(name);
    if target.exists() {
        return Err(format!("{} already exists", target.display()));
    }
    let source2 = source.clone();
    let target2 = target.clone();
    tauri::async_runtime::spawn_blocking(move || std::fs::copy(&source2, &target2))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("copying dataset: {e}"))?;
    let info = info_from_path(&target, &settings);
    state.log(
        "info",
        "datasets",
        format!(
            "Imported dataset {} ({} records, {} bytes)",
            info.name, info.records, info.bytes
        ),
    );
    state.emit(crate::events::DATASETS_CHANGED);
    Ok(info)
}

#[tauri::command]
pub fn validate_dataset(state: State<'_, AppState>, path: String) -> Result<DatasetInfo, String> {
    let path = PathBuf::from(&path);
    if !path.is_file() {
        return Err(format!("{path:?}: not a file"));
    }
    let info = info_from_path(&path, &state.settings());
    if info.valid {
        state.log(
            "info",
            "datasets",
            format!("Validated {} ({} records)", info.name, info.records),
        );
        Ok(info)
    } else {
        Err(info
            .error
            .unwrap_or_else(|| format!("{} is not a valid dataset", info.name)))
    }
}

#[tauri::command]
pub fn delete_dataset(state: State<'_, AppState>, path: String) -> Result<(), String> {
    let settings = state.settings();
    let root = PathBuf::from(&settings.dataset_dir);
    let target = PathBuf::from(&path);
    if !target.is_file() {
        return Err(format!("{path}: not a file"));
    }
    if !util::is_within(&target, &root) {
        return Err(format!(
            "{path}: refusing to delete outside the configured dataset directory"
        ));
    }
    std::fs::remove_file(&target).map_err(|e| format!("{}: {e}", target.display()))?;
    state.log(
        "warn",
        "datasets",
        format!("Deleted dataset {}", target.display()),
    );
    state.emit(crate::events::DATASETS_CHANGED);
    Ok(())
}
