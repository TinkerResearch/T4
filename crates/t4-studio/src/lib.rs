//! T4 Studio backend: Tauri 2 commands over the existing T4 engines.
//!
//! The UI is a separate Leptos/WASM crate (`crates/t4-studio-ui`). This crate
//! owns every privileged operation: filesystem access, model/dataset
//! inspection, training, evaluation, checkpoint export and settings. Nothing
//! here reimplements tensor, autograd or training logic — the worker calls the
//! same `t4-trainer` pipeline the CLI and Python bindings use.

pub mod commands;
pub mod events;
pub mod host;
pub mod pipeline;
pub mod settings;
pub mod state;
pub mod util;

use tauri::Manager;

pub fn run() {
    let state = state::AppState::new();
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .setup(|app| {
            let state = app.state::<state::AppState>();
            state.attach(app.handle().clone());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::dashboard::get_dashboard,
            commands::dashboard::get_system_info,
            commands::dashboard::get_devices,
            commands::dashboard::get_about,
            commands::models::list_models,
            commands::models::inspect_model,
            commands::models::import_model,
            commands::models::create_demo_workspace,
            commands::models::delete_model,
            commands::datasets::list_datasets,
            commands::datasets::inspect_dataset,
            commands::datasets::preview_dataset,
            commands::datasets::import_dataset,
            commands::datasets::validate_dataset,
            commands::datasets::delete_dataset,
            commands::training::start_training,
            commands::training::pause_training,
            commands::training::resume_training,
            commands::training::stop_training,
            commands::training::get_training_status,
            commands::experiments::list_experiments,
            commands::experiments::get_experiment,
            commands::experiments::delete_experiment,
            commands::checkpoints::list_checkpoints,
            commands::checkpoints::validate_checkpoint,
            commands::checkpoints::load_checkpoint,
            commands::checkpoints::export_checkpoint,
            commands::checkpoints::delete_checkpoint,
            commands::evaluation::run_evaluation,
            commands::evaluation::list_evaluations,
            commands::evaluation::delete_evaluation,
            commands::logs::get_logs,
            commands::logs::clear_logs,
            commands::settings::get_settings,
            commands::settings::save_settings,
            commands::settings::reset_settings,
            commands::settings::pick_path,
        ])
        .run(tauri::generate_context!())
        .expect("error while running T4 Studio");
}
