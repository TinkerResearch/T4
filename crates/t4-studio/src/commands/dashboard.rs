//! Dashboard aggregate and system/about metadata.

use t4_studio_api::{AboutInfo, Dashboard, DashboardStats, SystemInfo};
use tauri::State;

use crate::commands::{checkpoints, datasets, evaluation, experiments, models, training};
use crate::host;
use crate::state::AppState;

fn build(state: &AppState) -> Dashboard {
    let settings = state.settings();
    let models = models::list_in(&std::path::PathBuf::from(&settings.model_dir));
    let datasets = datasets::list_in(&std::path::PathBuf::from(&settings.dataset_dir), &settings);
    let experiments = experiments::all();
    let checkpoints = checkpoints::all(&settings);
    let evaluations = evaluation::all();
    let logs = state.logs_snapshot(&t4_studio_api::LogQuery {
        limit: 20,
        level: "debug".into(),
        search: String::new(),
    });
    Dashboard {
        stats: DashboardStats {
            models: models.len(),
            datasets: datasets.len(),
            experiments: experiments.len(),
            checkpoints: checkpoints.len(),
            evaluations: evaluations.len(),
        },
        system: host::system_info(),
        training: training::current_status(state),
        recent_experiments: experiments
            .iter()
            .take(5)
            .map(experiments::summary)
            .collect(),
        recent_checkpoints: checkpoints.into_iter().take(5).collect(),
        recent_logs: logs,
        paths: settings,
    }
}

#[tauri::command]
pub fn get_dashboard(state: State<'_, AppState>) -> Result<Dashboard, String> {
    Ok(build(&state))
}

#[tauri::command]
pub fn get_system_info() -> Result<SystemInfo, String> {
    Ok(host::system_info())
}

#[tauri::command]
pub fn get_devices() -> Result<SystemInfo, String> {
    Ok(host::system_info())
}

#[tauri::command]
pub fn get_about() -> Result<AboutInfo, String> {
    Ok(AboutInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        license: "MIT".into(),
        backend: "Tauri 2 · Rust".into(),
        frontend: "Leptos 0.6 · WebAssembly".into(),
        repo: "https://github.com/TinkerResearch/T4".into(),
        build_profile: if cfg!(debug_assertions) {
            "debug".into()
        } else {
            "release".into()
        },
    })
}
