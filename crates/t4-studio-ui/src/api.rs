//! Typed command wrappers. Keeping the wire names in one place makes a typo
//! a Rust error rather than a runtime "command not found".

use serde_json::json;
use t4_studio_api::*;

use crate::services::invoke;

pub async fn get_dashboard() -> Result<Dashboard, String> {
    invoke("get_dashboard", None).await
}

pub async fn get_devices() -> Result<SystemInfo, String> {
    invoke("get_devices", None).await
}

pub async fn get_about() -> Result<AboutInfo, String> {
    invoke("get_about", None).await
}

pub async fn get_settings() -> Result<AppSettings, String> {
    invoke("get_settings", None).await
}

pub async fn save_settings(settings: AppSettings) -> Result<AppSettings, String> {
    invoke("save_settings", Some(json!({ "settings": settings }))).await
}

pub async fn reset_settings() -> Result<AppSettings, String> {
    invoke("reset_settings", None).await
}

pub async fn pick_path(kind: &str) -> Result<Option<String>, String> {
    invoke("pick_path", Some(json!({ "kind": kind }))).await
}

pub async fn list_models() -> Result<Vec<ModelInfo>, String> {
    invoke("list_models", None).await
}

pub async fn import_model(source: String, name: String) -> Result<ModelInfo, String> {
    invoke(
        "import_model",
        Some(json!({ "req": { "source": source, "name": name } })),
    )
    .await
}

pub async fn create_demo_workspace() -> Result<ModelInfo, String> {
    invoke("create_demo_workspace", None).await
}

pub async fn delete_model(path: String) -> Result<(), String> {
    invoke("delete_model", Some(json!({ "path": path }))).await
}

pub async fn list_datasets() -> Result<Vec<DatasetInfo>, String> {
    invoke("list_datasets", None).await
}

pub async fn preview_dataset(path: String, limit: usize) -> Result<DatasetPreview, String> {
    invoke(
        "preview_dataset",
        Some(json!({ "path": path, "limit": limit })),
    )
    .await
}

pub async fn import_dataset(source: String, name: String) -> Result<DatasetInfo, String> {
    invoke(
        "import_dataset",
        Some(json!({ "req": { "source": source, "name": name } })),
    )
    .await
}

pub async fn validate_dataset(path: String) -> Result<DatasetInfo, String> {
    invoke("validate_dataset", Some(json!({ "path": path }))).await
}

pub async fn delete_dataset(path: String) -> Result<(), String> {
    invoke("delete_dataset", Some(json!({ "path": path }))).await
}

pub async fn start_training(config: TrainingConfig) -> Result<TrainingStatus, String> {
    invoke(
        "start_training",
        Some(json!({ "req": { "config": config } })),
    )
    .await
}

pub async fn pause_training() -> Result<TrainingStatus, String> {
    invoke("pause_training", None).await
}

pub async fn resume_training() -> Result<TrainingStatus, String> {
    invoke("resume_training", None).await
}

pub async fn stop_training() -> Result<TrainingStatus, String> {
    invoke("stop_training", None).await
}

pub async fn get_training_status() -> Result<TrainingStatus, String> {
    invoke("get_training_status", None).await
}

pub async fn list_experiments() -> Result<Vec<ExperimentSummary>, String> {
    invoke("list_experiments", None).await
}

pub async fn get_experiment(id: String) -> Result<Experiment, String> {
    invoke("get_experiment", Some(json!({ "id": id }))).await
}

pub async fn delete_experiment(id: String) -> Result<(), String> {
    invoke("delete_experiment", Some(json!({ "id": id }))).await
}

pub async fn list_checkpoints() -> Result<Vec<CheckpointInfo>, String> {
    invoke("list_checkpoints", None).await
}

pub async fn validate_checkpoint(path: String) -> Result<CheckpointInfo, String> {
    invoke("validate_checkpoint", Some(json!({ "path": path }))).await
}

pub async fn load_checkpoint(path: String) -> Result<CheckpointInfo, String> {
    invoke("load_checkpoint", Some(json!({ "path": path }))).await
}

pub async fn export_checkpoint(req: ExportCheckpointRequest) -> Result<String, String> {
    invoke("export_checkpoint", Some(json!({ "req": req }))).await
}

pub async fn delete_checkpoint(path: String) -> Result<(), String> {
    invoke("delete_checkpoint", Some(json!({ "path": path }))).await
}

pub async fn run_evaluation(config: EvaluationConfig) -> Result<EvaluationResult, String> {
    invoke(
        "run_evaluation",
        Some(json!({ "req": { "config": config } })),
    )
    .await
}

pub async fn list_evaluations() -> Result<Vec<EvaluationResult>, String> {
    invoke("list_evaluations", None).await
}

pub async fn delete_evaluation(id: String) -> Result<(), String> {
    invoke("delete_evaluation", Some(json!({ "id": id }))).await
}

pub async fn get_logs(query: LogQuery) -> Result<Vec<LogEvent>, String> {
    invoke("get_logs", Some(json!({ "query": query }))).await
}

pub async fn clear_logs() -> Result<(), String> {
    invoke("clear_logs", None).await
}
