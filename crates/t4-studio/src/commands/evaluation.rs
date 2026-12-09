//! Evaluation runs against a model/dataset pair.

use std::path::PathBuf;

use t4_studio_api::{EvaluationConfig, EvaluationResult, RunEvaluationRequest};
use tauri::State;

use crate::settings;
use crate::state::AppState;
use crate::util;

fn evaluations_dir() -> PathBuf {
    settings::evaluations_dir()
}

pub fn all() -> Vec<EvaluationResult> {
    let mut out: Vec<EvaluationResult> = util::list_files_with_ext(&evaluations_dir(), "json")
        .iter()
        .filter_map(|p| util::read_json::<EvaluationResult>(p).ok())
        .collect();
    out.sort_by_key(|a| std::cmp::Reverse(a.created_at_ms));
    out
}

fn run(config: EvaluationConfig) -> Result<EvaluationResult, String> {
    let started = std::time::Instant::now();
    let mut model = t4_models::from_pretrained(&config.model_dir).map_err(|e| e.to_string())?;
    if !config.adapter_dir.trim().is_empty() {
        let adapter = PathBuf::from(&config.adapter_dir);
        if adapter.join("quant_config.json").is_file() {
            t4_models::qlora::load_qlora_adapter(&mut model, &config.adapter_dir)
                .map_err(|e| e.to_string())?;
        } else {
            t4_models::lora::load_lora_adapter(&mut model, &config.adapter_dir)
                .map_err(|e| e.to_string())?;
        }
    }
    let tokenizer = t4_models::Tokenizer::from_model_dir(std::path::Path::new(&config.model_dir))
        .map_err(|e| e.to_string())?;
    let mut batches: Vec<t4_trainer::TrainingBatch> = if let Ok(conversations) =
        t4_data::read_conversations(&config.dataset_path)
    {
        let samples = t4_data::tokenize_conversations(
            &conversations,
            &tokenizer,
            config.seq_len,
            config.assistant_only_loss,
            true,
        )
        .map_err(|e| e.to_string())?;
        let pad = tokenizer.pad_token_id().unwrap_or(0);
        let built = t4_data::make_supervised_batches(&samples, config.batch_size, 7, pad)
            .map_err(|e| e.to_string())?;
        built
            .iter()
            .map(t4_trainer::TrainingBatch::from_supervised)
            .collect()
    } else {
        let records = t4_data::read_jsonl(&config.dataset_path).map_err(|e| e.to_string())?;
        let seqs = t4_data::tokenize_records(&records, &tokenizer).map_err(|e| e.to_string())?;
        let sep = tokenizer.token_to_id("Ġ");
        let packed = t4_data::pack_blocks(&seqs, config.seq_len, sep).map_err(|e| e.to_string())?;
        let tensors =
            t4_data::make_batches(&packed, config.batch_size, 7).map_err(|e| e.to_string())?;
        tensors
            .into_iter()
            .map(t4_trainer::TrainingBatch::from_ids)
            .collect()
    };
    if config.max_batches > 0 {
        batches.truncate(config.max_batches);
    }
    if batches.is_empty() {
        return Err("The dataset produced no evaluation batches at this sequence length.".into());
    }
    let tokens: usize = batches.iter().map(|b| b.token_count()).sum();
    let loss = t4_trainer::evaluate(&model, &batches, -100).map_err(|e| e.to_string())?;
    Ok(EvaluationResult {
        id: util::unique_id("eval"),
        model_dir: config.model_dir.clone(),
        dataset_path: config.dataset_path.clone(),
        created_at_ms: util::now_ms(),
        loss: Some(loss),
        perplexity: Some(loss.exp()),
        tokens,
        batches: batches.len(),
        duration_secs: started.elapsed().as_secs_f64(),
        error: None,
        config,
    })
}

#[tauri::command]
pub async fn run_evaluation(
    state: State<'_, AppState>,
    req: RunEvaluationRequest,
) -> Result<EvaluationResult, String> {
    if req.config.model_dir.trim().is_empty() {
        return Err("Select a model directory first.".into());
    }
    if req.config.dataset_path.trim().is_empty() {
        return Err("Select an evaluation dataset first.".into());
    }
    state.log(
        "info",
        "evaluation",
        format!(
            "Evaluating {} on {}",
            req.config.model_dir, req.config.dataset_path
        ),
    );
    let config = req.config.clone();
    let result = tauri::async_runtime::spawn_blocking(move || run(config))
        .await
        .map_err(|e| e.to_string())?;
    match &result {
        Ok(r) => {
            util::write_json(&evaluations_dir().join(format!("{}.json", r.id)), r)?;
            state.log(
                "info",
                "evaluation",
                format!(
                    "Evaluation {} finished: loss {:.4}, perplexity {:.3}",
                    r.id,
                    r.loss.unwrap_or(f64::NAN),
                    r.perplexity.unwrap_or(f64::NAN)
                ),
            );
            state.emit(crate::events::EVALUATIONS_CHANGED);
        }
        Err(e) => state.log("error", "evaluation", format!("Evaluation failed: {e}")),
    }
    result
}

#[tauri::command]
pub fn list_evaluations() -> Result<Vec<EvaluationResult>, String> {
    Ok(all())
}

#[tauri::command]
pub fn delete_evaluation(state: State<'_, AppState>, id: String) -> Result<(), String> {
    let path = evaluations_dir().join(format!("{id}.json"));
    if !path.is_file() {
        return Err(format!("{id}: unknown evaluation"));
    }
    std::fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    state.log("warn", "evaluation", format!("Deleted evaluation {id}"));
    state.emit(crate::events::EVALUATIONS_CHANGED);
    Ok(())
}
