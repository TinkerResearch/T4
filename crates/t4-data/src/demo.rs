//! A small JSONL dataset that pairs with [`t4_models::demo`].
//!
//! The vocabulary is the demo tokenizer's printable-ASCII ByteLevel-BPE
//! vocab, so the corpus trains a fresh demo checkpoint end to end without
//! downloading anything.

use std::path::Path;

use t4_core::{Error, Result};

/// The demo corpus, in order. Printable ASCII only, so it round-trips
/// through the demo tokenizer.
pub const DEMO_TEXTS: [&str; 8] = [
    "The quick brown fox jumps over the lazy dog.",
    "A small model can still learn a pattern from a small dataset.",
    "T4 trains language models with its own tensor engine.",
    "LoRA keeps the base weights frozen and trains low-rank adapters.",
    "QLoRA adds a frozen 4-bit base for lower memory use.",
    "The capital of France is Paris.",
    "Rust prevents data races at compile time.",
    "Fine-tuning adapts a model to a new style or task.",
];

/// Write `records` `{"text": ...}` JSONL records, cycling through
/// [`DEMO_TEXTS`]. Returns the number of records written.
pub fn write_demo_jsonl(path: impl AsRef<Path>, records: usize) -> Result<usize> {
    let path = path.as_ref();
    if records == 0 {
        return Err(Error::InvalidArgument(
            "demo dataset records must be >= 1".into(),
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| Error::Io(format!("{}: {e}", parent.display())))?;
        }
    }
    let mut body = String::new();
    for i in 0..records {
        let text = DEMO_TEXTS[i % DEMO_TEXTS.len()];
        body.push_str("{\"text\": ");
        body.push_str(&serde_json::json!(text).to_string());
        body.push_str("}\n");
    }
    std::fs::write(path, body).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_dataset_round_trips() {
        let p = std::env::temp_dir().join(format!("t4_demo_ds_{}.jsonl", std::process::id()));
        let n = write_demo_jsonl(&p, 15).unwrap();
        assert_eq!(n, 15);
        let records = crate::read_jsonl(p.to_str().unwrap()).unwrap();
        assert_eq!(records.len(), 15);
        assert_eq!(records[0]["text"], DEMO_TEXTS[0]);
        let _ = std::fs::remove_file(&p);
    }
}
