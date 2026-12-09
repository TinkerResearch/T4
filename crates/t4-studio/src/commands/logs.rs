//! Log retrieval.

use t4_studio_api::{LogEvent, LogQuery};
use tauri::State;

use crate::state::AppState;

#[tauri::command]
pub fn get_logs(state: State<'_, AppState>, query: LogQuery) -> Result<Vec<LogEvent>, String> {
    Ok(state.logs_snapshot(&query))
}

#[tauri::command]
pub fn clear_logs(state: State<'_, AppState>) -> Result<(), String> {
    state.clear_logs();
    Ok(())
}
