//! Training experiment records (one JSON file per run).

use std::path::PathBuf;

use t4_studio_api::{Experiment, ExperimentSummary};
use tauri::State;

use crate::settings;
use crate::state::AppState;
use crate::util;

pub fn experiments_dir() -> PathBuf {
    settings::experiments_dir()
}

pub fn path_for(id: &str) -> PathBuf {
    experiments_dir().join(format!("{id}.json"))
}

pub fn save(exp: &Experiment) -> Result<(), String> {
    util::write_json(&path_for(&exp.id), exp)
}

pub fn load(id: &str) -> Result<Experiment, String> {
    util::read_json(&path_for(id))
}

pub fn all() -> Vec<Experiment> {
    let mut out: Vec<Experiment> = util::list_files_with_ext(&experiments_dir(), "json")
        .iter()
        .filter_map(|p| util::read_json::<Experiment>(p).ok())
        .collect();
    out.sort_by_key(|a| std::cmp::Reverse(a.started_at_ms));
    out
}

pub fn summary(exp: &Experiment) -> ExperimentSummary {
    ExperimentSummary {
        id: exp.id.clone(),
        name: exp.name.clone(),
        status: exp.status.clone(),
        started_at_ms: exp.started_at_ms,
        finished_at_ms: exp.finished_at_ms,
        final_loss: exp.final_loss,
        best_loss: exp.best_loss,
        mode: exp.config.mode.clone(),
        model_name: PathBuf::from(&exp.config.model_dir)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model")
            .to_string(),
        dataset_name: PathBuf::from(&exp.config.dataset_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("dataset")
            .to_string(),
        steps: exp.steps,
        elapsed_secs: exp.elapsed_secs,
    }
}

pub fn recent(limit: usize) -> Vec<ExperimentSummary> {
    all().iter().take(limit).map(summary).collect()
}

/// The experiment that wrote into `dir`, if one exists.
pub fn find_by_output(dir: &str) -> Option<Experiment> {
    all().into_iter().find(|e| {
        let a = PathBuf::from(&e.output_dir);
        let b = PathBuf::from(dir);
        a == b || b.starts_with(&a)
    })
}

#[tauri::command]
pub fn list_experiments() -> Result<Vec<ExperimentSummary>, String> {
    Ok(all().iter().map(summary).collect())
}

#[tauri::command]
pub fn get_experiment(id: String) -> Result<Experiment, String> {
    load(&id)
}

#[tauri::command]
pub fn delete_experiment(state: State<'_, AppState>, id: String) -> Result<(), String> {
    let exp = load(&id)?;
    let record = path_for(&id);
    if record.is_file() {
        std::fs::remove_file(&record).map_err(|e| format!("{}: {e}", record.display()))?;
    }
    let output = PathBuf::from(&exp.output_dir);
    if output.is_dir()
        && util::is_within(&output, &settings::runs_dir())
        && output != settings::runs_dir()
    {
        std::fs::remove_dir_all(&output).map_err(|e| format!("{}: {e}", output.display()))?;
    }
    state.log(
        "warn",
        "experiments",
        format!("Deleted experiment {} ({})", exp.name, exp.id),
    );
    state.emit(crate::events::EXPERIMENTS_CHANGED);
    state.emit(crate::events::CHECKPOINTS_CHANGED);
    Ok(())
}
