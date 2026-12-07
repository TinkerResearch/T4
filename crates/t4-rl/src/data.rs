//! Preference data (Phase 10): JSONL → tokenized pairs → rectangular
//! batches for DPO (and reward-model training).
//!
//! The JSONL record is `{"prompt": "...", "chosen": "...",
//! "rejected": "..."}` — one preference pair per line. The
//! [`Tokenizer`] (Phase 4 interop) encodes all three strings; the pairs
//! batch into `[B, S]` rectangles under one honest constraint: T4's
//! causal-LM forward takes rectangular batches with no padding or
//! attention mask, so every sequence **in one batch** must share its
//! length (the reader errors loudly with the offending line number when
//! the data itself cannot satisfy it — pad or truncate upstream, or
//! batch same-length groups, exactly like `t4-data`'s fixed-block
//! pretraining stream).

use t4_core::{Error, Result, Shape};
use t4_tensor::Tensor;

use t4_models::Tokenizer;

/// One tokenized preference pair (prompt shared, two completions).
#[derive(Debug, Clone)]
pub struct PreferencePair {
    pub prompt_ids: Vec<i64>,
    pub chosen_ids: Vec<i64>,
    pub rejected_ids: Vec<i64>,
}

/// Read a preference JSONL file into tokenized pairs (line-numbered
/// errors, `t4-data`'s discipline).
pub fn read_preference_jsonl(path: &str, tokenizer: &Tokenizer) -> Result<Vec<PreferencePair>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::Io(format!("read_preference_jsonl {path}: {e}")))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line)
            .map_err(|e| Error::Serde(format!("read_preference_jsonl {path}:{}: {e}", i + 1)))?;
        let prompt = v.get("prompt").and_then(|p| p.as_str()).ok_or_else(|| {
            Error::Serde(format!(
                "read_preference_jsonl {path}:{}: missing 'prompt'",
                i + 1
            ))
        })?;
        let chosen = v.get("chosen").and_then(|p| p.as_str()).ok_or_else(|| {
            Error::Serde(format!(
                "read_preference_jsonl {path}:{}: missing 'chosen'",
                i + 1
            ))
        })?;
        let rejected = v.get("rejected").and_then(|p| p.as_str()).ok_or_else(|| {
            Error::Serde(format!(
                "read_preference_jsonl {path}:{}: missing 'rejected'",
                i + 1
            ))
        })?;
        let prompt_ids = tokenizer.encode(prompt)?;
        let chosen_ids = tokenizer.encode(chosen)?;
        let rejected_ids = tokenizer.encode(rejected)?;
        if prompt_ids.is_empty() || chosen_ids.is_empty() || rejected_ids.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "read_preference_jsonl {path}:{}: a field tokenized to an empty id list",
                i + 1
            )));
        }
        out.push(PreferencePair {
            prompt_ids,
            chosen_ids,
            rejected_ids,
        });
    }
    Ok(out)
}

/// A rectangular preference batch for DPO: the chosen and rejected
/// `[B, S]` sequences (prompt + completion) plus the shared prompt
/// length. Constructed by [`make_preference_batches`].
#[derive(Debug, Clone)]
pub struct PreferenceBatch {
    pub chosen: Tensor,
    pub rejected: Tensor,
    pub prompt_len: usize,
}

/// Group same-length pairs into `[B, S]` preference batches of
/// `batch_size`. Every pair in one batch must share the same total
/// length and (for a shared mask) the same prompt length — the loud
/// error explains the rectangular constraint.
pub fn make_preference_batches(
    pairs: &[PreferencePair],
    batch_size: usize,
) -> Result<Vec<PreferenceBatch>> {
    if pairs.is_empty() {
        return Err(Error::InvalidArgument(
            "make_preference_batches: no pairs to batch".into(),
        ));
    }
    if batch_size == 0 {
        return Err(Error::InvalidArgument(
            "make_preference_batches: batch_size must be >= 1".into(),
        ));
    }
    let mut batches = Vec::new();
    for chunk in pairs.chunks(batch_size) {
        let first = &chunk[0];
        let total = first.prompt_ids.len() + first.chosen_ids.len();
        let p_len = first.prompt_ids.len();
        for pair in chunk.iter() {
            let t = pair.prompt_ids.len() + pair.chosen_ids.len();
            if t != total || pair.prompt_ids.len() != p_len {
                return Err(Error::InvalidArgument(format!(
                    "make_preference_batches: pair lengths differ within a batch ({} with \
                     prompt {} vs total {} prompt {}) — T4's forward is rectangular with no \
                     padding; batch same-length groups",
                    t,
                    pair.prompt_ids.len(),
                    total,
                    p_len
                )));
            }
            if pair.prompt_ids.len() + pair.rejected_ids.len() != total {
                return Err(Error::InvalidArgument(
                    "make_preference_batches: chosen and rejected must share the total length \
                     within a pair"
                        .into(),
                ));
            }
        }
        let b = chunk.len();
        let mut chosen = Vec::with_capacity(b * total);
        let mut rejected = Vec::with_capacity(b * total);
        for pair in chunk.iter() {
            chosen.extend(pair.prompt_ids.iter().copied());
            chosen.extend(pair.chosen_ids.iter().copied());
            rejected.extend(pair.prompt_ids.iter().copied());
            rejected.extend(pair.rejected_ids.iter().copied());
        }
        let chosen_t = Tensor::from_f64s(
            chosen.iter().map(|&v| v as f64).collect(),
            Shape::new(vec![b, total])?,
            t4_core::DType::I64,
        )?;
        let rejected_t = Tensor::from_f64s(
            rejected.iter().map(|&v| v as f64).collect(),
            Shape::new(vec![b, total])?,
            t4_core::DType::I64,
        )?;
        batches.push(PreferenceBatch {
            chosen: chosen_t,
            rejected: rejected_t,
            prompt_len: p_len,
        });
    }
    Ok(batches)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_jsonl(tag: &str, body: &str) -> String {
        let dir = std::env::temp_dir()
            .join(format!("t4_rl_data_{}", std::process::id()))
            .join(tag);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("prefs.jsonl");
        std::fs::write(&p, body).unwrap();
        p.to_string_lossy().into_owned()
    }

    fn tokenizer(tag: &str) -> Tokenizer {
        // The same ByteLevel-BPE fixture shape the Phase 4+ integration
        // suites use: a tiny HF `tokenizer.json` with a BPE vocab.
        // (unique dir per test — the suite runs tests in parallel)
        let dir = std::env::temp_dir()
            .join(format!("t4_rl_data_{}", std::process::id()))
            .join(format!("tok_{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let json = r#"{
          "version": "1.0",
          "added_tokens": [],
          "normalizer": null,
          "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
          "decoder": {"type": "ByteLevel"},
          "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2, "ab": 3}, "merges": []}
        }"#;
        let p = dir.join("tokenizer.json");
        std::fs::write(&p, json).unwrap();
        Tokenizer::from_file(p.to_str().unwrap()).unwrap()
    }

    #[test]
    fn reads_pairs_and_batches_rectangular() {
        let tok = tokenizer("a");
        // single-character fields — single tokens each, so the pair
        // totals match by construction (the rectangular constraint
        // under test is the batching, not the tokenizer's splits)
        let body = "{\"prompt\": \"a\", \"chosen\": \"c\", \"rejected\": \"b\"}\n\
                    {\"prompt\": \"b\", \"chosen\": \"c\", \"rejected\": \"a\"}\n";
        let path = tmp_jsonl("ok", body);
        let pairs = read_preference_jsonl(&path, &tok).unwrap();
        assert_eq!(pairs.len(), 2);
        assert!(!pairs[0].prompt_ids.is_empty());
        let batches = make_preference_batches(&pairs, 2).unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(
            batches[0].chosen.dims(),
            &[2, pairs[0].prompt_ids.len() + pairs[0].chosen_ids.len()]
        );
        assert_eq!(batches[0].prompt_len, pairs[0].prompt_ids.len());
        // batching at 1 → two batches
        let batches = make_preference_batches(&pairs, 1).unwrap();
        assert_eq!(batches.len(), 2);
    }

    #[test]
    fn errors_are_loud() {
        let tok = tokenizer("b");
        // missing file
        assert!(read_preference_jsonl("/nonexistent/x.jsonl", &tok).is_err());
        // bad json
        let bad = tmp_jsonl("bad", "{not json}\n");
        assert!(read_preference_jsonl(&bad, &tok).is_err());
        // missing field
        let missing = tmp_jsonl("missing", "{\"prompt\": \"a\", \"chosen\": \"b\"}\n");
        assert!(read_preference_jsonl(&missing, &tok).is_err());
        // mixed lengths in one batch refused
        let pairs = vec![
            PreferencePair {
                prompt_ids: vec![0, 1],
                chosen_ids: vec![2, 3],
                rejected_ids: vec![4, 5],
            },
            PreferencePair {
                prompt_ids: vec![0, 1, 2],
                chosen_ids: vec![3],
                rejected_ids: vec![4],
            },
        ];
        assert!(make_preference_batches(&pairs, 2).is_err());
        // same total, different prompt split refused (mask is shared)
        let pairs2 = vec![
            PreferencePair {
                prompt_ids: vec![0, 1],
                chosen_ids: vec![2, 3],
                rejected_ids: vec![4, 5],
            },
            PreferencePair {
                prompt_ids: vec![0],
                chosen_ids: vec![1, 2, 3],
                rejected_ids: vec![4, 5, 6],
            },
        ];
        assert!(make_preference_batches(&pairs2, 2).is_err());
        // chosen/rejected totals differ
        let pairs3 = vec![PreferencePair {
            prompt_ids: vec![0, 1],
            chosen_ids: vec![2, 3],
            rejected_ids: vec![4],
        }];
        assert!(make_preference_batches(&pairs3, 4).is_err());
        assert!(make_preference_batches(&[], 1).is_err());
        assert!(make_preference_batches(&pairs3, 0).is_err());
    }
}
