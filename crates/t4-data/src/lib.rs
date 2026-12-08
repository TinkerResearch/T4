//! `t4-data` — T4's data engine.
//!
//! Implemented and tested (Phase 5 — the training engine's data half):
//!
//! * [`read_jsonl`] — streaming JSONL reader with line-numbered errors (the
//!   format of the Python API's `dataset="dataset.jsonl"` argument);
//! * [`tokenize_records`] — encode every record's `"text"` field with a
//!   real [`t4_models::Tokenizer`] (Phase 4 interop);
//! * [`pack_blocks`] — concatenate the tokenized sequences into
//!   fixed-length blocks, separated by a boundary token (nanoGPT-style
//!   packing: **every** position is a training position — no padding, no
//!   loss masking);
//! * [`make_batches`] — deterministic seeded shuffle + grouping into
//!   `[batch, block]` I64 tensors, the exact input shape
//!   [`t4_models::CausalLM::forward`] expects.

use std::io::{BufRead, BufReader};

use t4_core::{DType, Error, Result, Shape};
use t4_models::Tokenizer;
use t4_tensor::Tensor;

pub mod conversation;
pub mod demo;

pub use conversation::{
    build_attention_mask, make_batch, make_supervised_batches, pack_supervised, read_conversations,
    tokenize_conversations, Conversation, SupervisedBatch, SupervisedSample,
};

/// One record of a JSONL dataset (arbitrary JSON object).
pub type DatasetRecord = serde_json::Value;

/// Read a JSONL file: one JSON object per line, blank lines skipped.
///
/// Errors carry the file path and 1-based line number.
pub fn read_jsonl(path: &str) -> Result<Vec<DatasetRecord>> {
    let f = std::fs::File::open(path).map_err(|e| Error::Io(format!("{path}: {e}")))?;
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for (i, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| Error::Io(format!("{path}:{}: {e}", i + 1)))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| Error::Serde(format!("{path}:{}: {}", i + 1, e)))?;
        out.push(v);
    }
    Ok(out)
}

/// Count records without materializing them.
pub fn count_jsonl(path: &str) -> Result<usize> {
    Ok(read_jsonl(path)?.len())
}

/// Tokenize the `"text"` field of every record with a real tokenizer.
///
/// Records missing a string `"text"` are an error naming the record index
/// (a dataset row without text is a broken row, not a skip).
pub fn tokenize_records(records: &[DatasetRecord], tokenizer: &Tokenizer) -> Result<Vec<Vec<i64>>> {
    let mut out = Vec::with_capacity(records.len());
    for (i, rec) in records.iter().enumerate() {
        let text = rec.get("text").and_then(|t| t.as_str()).ok_or_else(|| {
            Error::InvalidArgument(format!("dataset record {i} has no string \"text\" field"))
        })?;
        out.push(tokenizer.encode(text)?);
    }
    Ok(out)
}

/// The result of packing token sequences into fixed-length blocks.
#[derive(Debug, Clone)]
pub struct PackedBlocks {
    /// `blocks.len()` blocks, each exactly `block_len` ids.
    pub blocks: Vec<Vec<i64>>,
    /// Total tokens carried into the blocks (separators included).
    pub tokens_kept: usize,
    /// Tail tokens that did not fill a block and were dropped.
    pub tokens_dropped: usize,
}

/// Concatenate token sequences into blocks of exactly `block_len` ids,
/// inserting `sep` between sequences (and at the very start, so block
/// boundaries never split a document mid-stream without a boundary marker).
///
/// The trailing partial block is dropped and reported in
/// [`PackedBlocks::tokens_dropped`] — packing trades a bounded number of
/// tail tokens for exact shapes with no padding and no loss masking.
///
/// `block_len >= 2` is required (causal LM training needs at least one
/// next-token pair per row).
pub fn pack_blocks(seqs: &[Vec<i64>], block_len: usize, sep: Option<i64>) -> Result<PackedBlocks> {
    if block_len < 2 {
        return Err(Error::InvalidArgument(format!(
            "pack_blocks: block_len must be >= 2 (causal next-token pairs), got {block_len}"
        )));
    }
    let mut stream: Vec<i64> = Vec::new();
    let mut tokens_kept = 0usize;
    for (i, s) in seqs.iter().enumerate() {
        if s.is_empty() {
            continue; // an empty document contributes nothing (not even a sep)
        }
        if i > 0 || sep.is_some() {
            // Boundary before every document (the first boundary only when
            // a separator exists at all), so documents never straddle a
            // block boundary without a marker between them.
            if let Some(sep) = sep {
                stream.push(sep);
                tokens_kept += 1;
            }
        }
        stream.extend_from_slice(s);
        tokens_kept += s.len();
    }
    let n_blocks = stream.len() / block_len;
    let tokens_dropped = stream.len() % block_len;
    let blocks: Vec<Vec<i64>> = (0..n_blocks)
        .map(|b| stream[b * block_len..(b + 1) * block_len].to_vec())
        .collect();
    Ok(PackedBlocks {
        blocks,
        tokens_kept,
        tokens_dropped,
    })
}

/// Deterministic splitmix64 RNG (full avalanche: consecutive seeds diverge
/// in *every* bit, unlike a raw xorshift whose low bits correlate close
/// seeds — the shuffle must differ when the seed does).
fn next_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Group packed blocks into `[batch, block]` I64 tensors for training:
/// a seeded Fisher–Yates shuffle (deterministic; compose epochs by passing
/// `seed + epoch`), then consecutive chunks of `batch_size` blocks.
///
/// Only **full** batches are emitted (drop-last, the reference Trainer's
/// `dataloader_drop_last` semantics) so every optimizer step sees the same
/// batch shape — the count of dropped tail blocks is the caller's
/// `blocks.len() % batch_size`.
pub fn make_batches(blocks: &PackedBlocks, batch_size: usize, seed: u64) -> Result<Vec<Tensor>> {
    if batch_size == 0 {
        return Err(Error::InvalidArgument(
            "make_batches: batch_size must be >= 1".into(),
        ));
    }
    if blocks.blocks.is_empty() {
        return Ok(Vec::new());
    }
    let block_len = blocks.blocks[0].len();
    if blocks.blocks.iter().any(|b| b.len() != block_len) {
        return Err(Error::InvalidArgument(
            "make_batches: ragged blocks (pack_blocks guarantees uniform length)".into(),
        ));
    }
    let mut order: Vec<usize> = (0..blocks.blocks.len()).collect();
    // Seeded Fisher–Yates: swap each i with a random j <= i.
    let mut state = seed; // splitmix64 handles any input, zero included
    for i in (1..order.len()).rev() {
        let j = (next_rand(&mut state) % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let n_batches = order.len() / batch_size;
    let mut out = Vec::with_capacity(n_batches);
    for b in 0..n_batches {
        let flat: Vec<f64> = (0..batch_size)
            .flat_map(|r| {
                let blk = &blocks.blocks[order[b * batch_size + r]];
                blk.iter().map(|&id| id as f64)
            })
            .collect();
        out.push(Tensor::from_f64s(
            flat,
            Shape::new(vec![batch_size, block_len])?,
            DType::I64,
        )?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal ByteLevel-BPE tokenizer (GPT-2 family): printable
    /// byte-chars + "lo"/"low" merges — the same fixture shape as
    /// tests/integration/model_loading.rs.
    fn toy_tokenizer() -> Tokenizer {
        let mut vocab: Vec<String> = Vec::new();
        for b in b' '..b'~' + 1 {
            vocab.push(byte_char(b));
        }
        vocab.push("lo".to_string());
        vocab.push("low".to_string());
        let vocab_json: String = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{}: {}", serde_json::json!(t), i))
            .collect::<Vec<_>>()
            .join(", ");
        let json = format!(
            r#"{{
                "version": "1.0",
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
                "decoder": {{"type": "ByteLevel"}},
                "model": {{"type": "BPE", "vocab": {{ {vocab_json} }}, "merges": ["l o", "lo w"]}}
            }}"#
        );
        Tokenizer::from_hf_json(&json).unwrap()
    }

    /// The byte→unicode map of ByteLevel BPE (its public definition).
    fn byte_char(b: u8) -> String {
        let printable: Vec<u8> = (33..=126).chain(161..=172).chain(174..=191).collect();
        if printable.contains(&b) {
            (b as char).to_string()
        } else {
            char::from_u32(256 + b as u32).unwrap().to_string()
        }
    }

    fn rec(text: &str) -> DatasetRecord {
        serde_json::json!({"text": text})
    }

    #[test]
    fn reads_jsonl_with_line_numbers() {
        let dir = std::env::temp_dir().join("t4-data-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.jsonl");
        std::fs::write(
            &path,
            "{\"text\": \"hello\", \"weight\": 1.0}\n\n{\"text\": \"world\", \"weight\": 0.5}\n",
        )
        .unwrap();
        let path_str = path.to_str().unwrap();
        let recs = read_jsonl(path_str).unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0]["text"], "hello");
        assert_eq!(recs[1]["weight"], 0.5);
        assert_eq!(count_jsonl(path_str).unwrap(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn malformed_line_reports_location() {
        let dir = std::env::temp_dir().join("t4-data-bad");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.jsonl");
        std::fs::write(&path, "{\"a\": 1}\n{oops\n").unwrap();
        let err = read_jsonl(path.to_str().unwrap()).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(":2"), "expected line number, got: {msg}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn missing_file_is_io_error() {
        let err = read_jsonl("/nonexistent/nope.jsonl").unwrap_err();
        assert!(err.to_string().contains("nope.jsonl"));
    }

    #[test]
    fn tokenize_records_encodes_texts() {
        let tok = toy_tokenizer();
        let recs = vec![rec("lo w"), rec("low")];
        let seqs = tokenize_records(&recs, &tok).unwrap();
        // "lo w" -> [lo, Ġ, w] (merges keep "lo" whole); "low" -> [low]
        assert_eq!(seqs.len(), 2);
        assert_eq!(seqs[0].len(), 3);
        assert_eq!(seqs[0][0], tok.token_to_id("lo").unwrap());
        assert_eq!(seqs[1].len(), 1);
        assert_eq!(seqs[0][2], tok.token_to_id("w").unwrap());
    }

    #[test]
    fn tokenize_records_rejects_textless_rows_with_index() {
        let tok = toy_tokenizer();
        let recs = vec![rec("ok"), serde_json::json!({"content": "no text field"})];
        let err = tokenize_records(&recs, &tok).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("record 1"), "got: {msg}");
    }

    #[test]
    fn pack_blocks_exact_lengths_and_separator() {
        let sep = 7i64;
        let seqs = vec![vec![1, 2, 3], vec![4, 5], vec![6, 7, 8, 9]];
        // stream = [sep 1 2 3 sep 4 5 sep 6 7 8 9] = 12 tokens (3 seps);
        // block 5 -> 2 blocks (10 tokens), 2 dropped as the tail.
        let p = pack_blocks(&seqs, 5, Some(sep)).unwrap();
        assert_eq!(p.blocks.len(), 2);
        assert!(p.blocks.iter().all(|b| b.len() == 5));
        assert_eq!(p.blocks[0], vec![sep, 1, 2, 3, sep]);
        assert_eq!(p.blocks[1], vec![4, 5, sep, 6, 7]);
        assert_eq!(p.tokens_kept, 12);
        assert_eq!(p.tokens_dropped, 2);
    }

    #[test]
    fn pack_blocks_without_separator_pure_concatenation() {
        let seqs = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
        let p = pack_blocks(&seqs, 4, None).unwrap();
        assert_eq!(p.blocks.len(), 2);
        assert_eq!(p.blocks[0], vec![1, 2, 3, 4]);
        assert_eq!(p.tokens_dropped, 0);
        assert_eq!(p.tokens_kept, 8);
    }

    #[test]
    fn pack_blocks_rejects_short_blocks_and_reports_empty() {
        assert!(pack_blocks(&[vec![1]], 1, None).is_err());
        assert!(pack_blocks(&[vec![1, 2]], 0, None).is_err());
        let p = pack_blocks(&[], 8, None).unwrap();
        assert_eq!(p.blocks.len(), 0);
        // empty documents contribute nothing
        let p = pack_blocks(&[vec![], vec![1, 2]], 2, None).unwrap();
        assert_eq!(p.blocks, vec![vec![1, 2]]);
    }

    #[test]
    fn make_batches_shapes_dtype_and_determinism() {
        let blocks = PackedBlocks {
            blocks: (0..8).map(|i| vec![i as i64; 4]).collect(),
            tokens_kept: 32,
            tokens_dropped: 0,
        };
        let b1 = make_batches(&blocks, 2, 42).unwrap();
        assert_eq!(b1.len(), 4);
        for t in &b1 {
            assert_eq!(t.dims(), vec![2, 4]);
            assert_eq!(t.dtype(), DType::I64);
        }
        // determinism: same seed -> identical batches
        let b2 = make_batches(&blocks, 2, 42).unwrap();
        assert!(b1.iter().zip(&b2).all(|(a, b)| a.to_f64s() == b.to_f64s()));
        // a different seed shuffles differently (at least somewhere)
        let b3 = make_batches(&blocks, 2, 43).unwrap();
        assert!(b1.iter().zip(&b3).any(|(a, b)| a.to_f64s() != b.to_f64s()));
        // content preservation: every source block appears exactly once
        let mut seen: Vec<Vec<i64>> = b1
            .iter()
            .flat_map(|t| t.to_f64s())
            .collect::<Vec<f64>>()
            .chunks(4)
            .map(|c| c.iter().map(|&v| v as i64).collect::<Vec<i64>>())
            .collect();
        seen.sort();
        let mut want: Vec<Vec<i64>> = (0..8i64).map(|i| vec![i; 4]).collect();
        want.sort();
        assert_eq!(seen, want);
    }

    #[test]
    fn make_batches_drops_last_partial_batch() {
        let blocks = PackedBlocks {
            blocks: (0..5).map(|i| vec![i as i64; 3]).collect(),
            tokens_kept: 15,
            tokens_dropped: 0,
        };
        let b = make_batches(&blocks, 2, 1).unwrap();
        assert_eq!(b.len(), 2); // 4 blocks used, 1 dropped
        assert!(b[0].to_f64s().len() == 6);
    }

    #[test]
    fn make_batches_guards() {
        assert!(make_batches(
            &PackedBlocks {
                blocks: vec![vec![1, 2]],
                tokens_kept: 2,
                tokens_dropped: 0
            },
            0,
            1
        )
        .is_err());
        let empty = make_batches(
            &PackedBlocks {
                blocks: vec![],
                tokens_kept: 0,
                tokens_dropped: 0,
            },
            2,
            1,
        )
        .unwrap();
        assert!(empty.is_empty());
    }
}
