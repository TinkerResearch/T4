//! `t4 demo` — write a tiny, fully trainable checkpoint + dataset.
//!
//! This is the zero-download entry point: the checkpoint is a real
//! Qwen2-shaped Hugging Face directory, so every subsequent command
//! (`train`, `generate`, `export`, the Studio) works on it unchanged.

use std::path::PathBuf;

use t4_core::{Error, Result};

use crate::flags::Flags;

pub fn run(args: &[String]) -> Result<()> {
    let flags =
        Flags::parse(args, "demo", &[], &["out", "records"]).map_err(Error::InvalidArgument)?;
    let out = PathBuf::from(flags.get("out").unwrap_or("t4-demo"));
    let records = flags
        .usize_or("records", 120)
        .map_err(Error::InvalidArgument)?;
    if records == 0 {
        return Err(Error::InvalidArgument(
            "--records must be at least 1".into(),
        ));
    }

    let model_dir = out.join("model");
    let data_path = out.join("dataset.jsonl");

    t4_models::demo::write_demo_checkpoint(&model_dir)?;
    let n = t4_data::demo::write_demo_jsonl(&data_path, records)?;

    println!(
        "wrote demo checkpoint: {} ({} layers, hidden {}, vocab {})",
        model_dir.display(),
        t4_models::demo::DEMO_LAYERS,
        t4_models::demo::DEMO_HIDDEN,
        t4_models::demo::DEMO_VOCAB
    );
    println!(
        "wrote demo dataset:    {} ({n} records)",
        data_path.display()
    );
    println!();
    println!("next:");
    println!(
        "  t4 train --model {} --data {} --mode lora --epochs 3 --seq-len 16",
        model_dir.display(),
        data_path.display()
    );
    println!(
        "  t4 generate --model {} --text \"low\" --max-new-tokens 4",
        model_dir.display()
    );
    Ok(())
}
