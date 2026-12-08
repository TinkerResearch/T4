//! CELL-3 integration harness (v1.0.2).
//!
//! This is the complete target workflow, expressed against the real model
//! directory and dataset you supply:
//!
//! ```bash
//! export CELL3_PATH=/path/to/CELL-3-base
//! export CELL3_DATA=/path/to/train.jsonl      # {"messages":[...]} records
//! cargo run -p t4-examples --bin cell3_finetune --release
//! ```
//!
//! It loads the model, quantizes the base to NF4 with double quantization,
//! keeps it in payload-only storage, injects LoRA (rank 16, alpha 32,
//! dropout 0.05), trains with assistant-only loss and gradient
//! checkpointing, saves the adapter, reloads it into a fresh quantized
//! copy and runs inference.
//!
//! **Honesty:** without `CELL3_PATH`/`CELL3_DATA` this program prints the
//! required inputs and exits successfully without claiming a run. The
//! repository does not ship CELL-3's weights, so a real CELL-3 run is not
//! asserted by the test suite; `tests/integration/supervised.rs` validates
//! the same code path on a synthetic fixture.

use std::path::{Path, PathBuf};

use t4_data::{make_supervised_batches, read_conversations, tokenize_conversations};
use t4_models::lora::{enable_lora, LoraConfig};
use t4_models::qlora::{compact_quantized_base, quantize_base};
use t4_models::{from_pretrained, Tokenizer};
use t4_quant::FourBitScheme;
use t4_trainer::{Trainer, TrainerConfig, TrainingBatch, TrainingMode};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Some(model_dir) = std::env::var_os("CELL3_PATH") else {
        eprintln!(
            "CELL-3 harness: set CELL3_PATH to the model directory and CELL3_DATA to a \
             conversational JSONL file. Nothing was trained."
        );
        return Ok(());
    };
    let model_dir = PathBuf::from(model_dir);
    let data = std::env::var("CELL3_DATA")
        .map_err(|_| "CELL3_DATA is not set (a {\"messages\": [...]} JSONL file)")?;
    let out = std::env::var("CELL3_OUT").unwrap_or_else(|_| "./CELL-3-finetuned".to_string());

    run(&model_dir, Path::new(&data), Path::new(&out))?;
    Ok(())
}

fn run(model_dir: &Path, data: &Path, out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    println!("== CELL-3 fine-tuning harness ==");
    println!("model: {}", model_dir.display());
    println!("data:  {}", data.display());

    // 1. Load + quantize (payload-only storage).
    let mut model = from_pretrained(&model_dir.to_string_lossy())?;
    let q = quantize_base(&mut model, FourBitScheme::Nf4, 64, true)?;
    let compacted = compact_quantized_base(&mut model)?;
    println!(
        "quantized {} weights: {} -> {} bytes (max error {:.6}), {compacted} compacted",
        q.quantized_weights, q.base_bytes_full, q.base_bytes_packed, q.max_error
    );

    // 2. LoRA adapters over the frozen 4-bit base.
    let inj = enable_lora(
        &mut model,
        &LoraConfig {
            rank: 16,
            alpha: 32.0,
            dropout: 0.05,
            target_modules: Vec::new(),
            seed: 7,
        },
    )?;
    println!("injected {} LoRA adapters", inj.adapters);

    // 3. Conversational data + assistant-only labels.
    let tokenizer = Tokenizer::from_model_dir(model_dir)?;
    let conversations = read_conversations(&data.to_string_lossy())?;
    let samples = tokenize_conversations(&conversations, &tokenizer, 2048, true, true)?;
    let pad = tokenizer.pad_token_id().unwrap_or(0);
    let batches = make_supervised_batches(&samples, 1, 42, pad)?;
    let batches: Vec<TrainingBatch> = batches.iter().map(TrainingBatch::from_supervised).collect();
    println!(
        "{} conversations -> {} batches (assistant-only labels)",
        conversations.len(),
        batches.len()
    );

    // 4. Train.
    let cfg = TrainerConfig {
        mode: TrainingMode::Qlora,
        epochs: 2,
        batch_size: 1,
        gradient_accumulation: 8,
        learning_rate: 1e-4,
        schedule: t4_trainer::LrSchedule::Cosine,
        warmup_steps: 10,
        max_grad_norm: Some(1.0),
        assistant_only_loss: true,
        gradient_checkpointing: true,
        max_seq_length: Some(2048),
        checkpoint_every_steps: Some(50),
        ..Default::default()
    };
    let run =
        Trainer::new(cfg).train_supervised(&mut model, &batches, Some(&out.to_string_lossy()))?;
    println!(
        "trained: {} steps, final loss {:.4}, {:.1} tok/s",
        run.steps_done,
        run.last_loss(),
        run.metrics.avg_tokens_per_sec
    );

    // 5. Save, reload, infer.
    let adapter = out.join("adapter");
    t4_models::qlora::save_qlora_adapter(&model, &adapter.to_string_lossy())?;
    println!("adapter: {}", adapter.display());

    let mut fresh = from_pretrained(&model_dir.to_string_lossy())?;
    quantize_base(&mut fresh, FourBitScheme::Nf4, 64, true)?;
    compact_quantized_base(&mut fresh)?;
    enable_lora(
        &mut fresh,
        &LoraConfig {
            rank: 16,
            alpha: 32.0,
            dropout: 0.0,
            target_modules: Vec::new(),
            seed: 7,
        },
    )?;
    t4_models::qlora::load_qlora_adapter(&mut fresh, &adapter.to_string_lossy())?;
    let prompt_ids = tokenizer.encode_special("Hello", true, false)?;
    let ids = t4_tensor::Tensor::from_f64s(
        prompt_ids.iter().map(|&i| i as f64).collect(),
        t4_core::Shape::new(vec![1, prompt_ids.len()])?,
        t4_core::DType::I64,
    )?;
    let generated = fresh.generate_greedy(&ids, 16)?;
    let text = tokenizer.decode(
        &generated
            .to_f64s()
            .iter()
            .map(|&x| x as i64)
            .collect::<Vec<_>>(),
        true,
    )?;
    println!("inference: {text:?}");
    println!("== done ==");
    Ok(())
}
