//! Settings commands and the native path picker.

use t4_studio_api::AppSettings;
use tauri::{AppHandle, State};
use tauri_plugin_dialog::DialogExt;

use crate::settings;
use crate::state::AppState;

#[tauri::command]
pub fn get_settings(state: State<'_, AppState>) -> Result<AppSettings, String> {
    Ok(state.settings())
}

#[tauri::command]
pub fn save_settings(
    state: State<'_, AppState>,
    settings: AppSettings,
) -> Result<AppSettings, String> {
    let saved = state.replace_settings(settings);
    state.log("info", "settings", "Settings saved");
    state.emit(crate::events::SETTINGS_CHANGED);
    Ok(saved)
}

#[tauri::command]
pub fn reset_settings(state: State<'_, AppState>) -> Result<AppSettings, String> {
    let defaults = settings::default_settings();
    let saved = state.replace_settings(defaults);
    state.log("info", "settings", "Settings reset to defaults");
    state.emit(crate::events::SETTINGS_CHANGED);
    Ok(saved)
}

/// Open the platform file chooser. `kind` is `directory`, `dataset` or `any`.
#[tauri::command]
pub async fn pick_path(app: AppHandle, kind: String) -> Result<Option<String>, String> {
    let dialog = app.dialog();
    let picked = match kind.as_str() {
        "directory" => dialog.file().blocking_pick_folder(),
        "dataset" => dialog
            .file()
            .add_filter("Datasets", &["jsonl", "json", "txt"])
            .blocking_pick_file(),
        _ => dialog.file().blocking_pick_file(),
    };
    match picked {
        Some(path) => {
            let path = path.into_path().map_err(|e| e.to_string())?;
            Ok(Some(path.to_string_lossy().into_owned()))
        }
        None => Ok(None),
    }
}
