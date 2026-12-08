//! Conversational supervised fine-tuning data (v1.0.2).
//!
//! The Phase 5 pipeline (`read_jsonl` → `tokenize_records` → `pack_blocks`)
//! treats a dataset as a stream of plain text. Instruction fine-tuning
//! needs more: **who said what**, so the loss can be restricted to the
//! assistant's tokens, and packed sequences need to know where one
//! conversation ends so attention never leaks across the boundary.
//!
//! This module implements that pipeline:
//!
//! * [`read_conversations`] reads the common JSONL/JSON shapes:
//!   `{"messages": [{"role", "content"}]}`,
//!   `{"conversations": [{"from": "human"/"gpt", "value"}]}`,
//!   `{"prompt", "response"}`, and `{"system","user","assistant"}`;
//! * [`tokenize_conversations`] renders each conversation through the
//!   model's **chat template** and produces per-position labels
//!   (`-100` = ignore, [`t4_models::IGNORE_INDEX`]);
//! * [`make_supervised_batches`] pads a batch dynamically and returns
//!   `input_ids` / `labels` / `attention_mask` / `position_ids`;
//! * [`pack_supervised`] concatenates samples into fixed-length blocks
//!   with per-sample `position_ids` resets and `segment_ids`, and
//!   [`build_attention_mask`] turns those into a block-diagonal causal
//!   mask — padding-free training with no cross-conversation attention.

use std::io::{BufRead, BufReader};

use serde_json::Value;

use t4_core::{DType, Error, Result, Shape};
use t4_models::{ChatMessage, Tokenizer, IGNORE_INDEX};
use t4_tensor::Tensor;

/// One conversation, normalized to role/content messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Conversation {
    pub messages: Vec<ChatMessage>,
}

/// One tokenized conversation with per-position supervision labels.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SupervisedSample {
    pub input_ids: Vec<i64>,
    pub labels: Vec<i64>,
    /// 1 for real tokens, 0 for padding (all ones before batching).
    pub attention_mask: Vec<i64>,
    /// Position ids restart at 0 for every sample (RoPE correctness).
    pub position_ids: Vec<i64>,
    /// Segment id: which packed sample a position belongs to.
    pub segment_ids: Vec<i64>,
}

impl SupervisedSample {
    pub fn len(&self) -> usize {
        self.input_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.input_ids.is_empty()
    }
}

/// A padded batch ready for the trainer.
#[derive(Debug, Clone)]
pub struct SupervisedBatch {
    pub input_ids: Tensor,
    pub labels: Tensor,
    pub attention_mask: Tensor,
    pub position_ids: Tensor,
    pub segment_ids: Tensor,
}

impl SupervisedBatch {
    /// `[batch, seq]` of the batch.
    pub fn dims(&self) -> Vec<usize> {
        self.input_ids.dims().to_vec()
    }

    /// Number of non-padding tokens (training tokens).
    pub fn token_count(&self) -> usize {
        self.attention_mask
            .to_f64s()
            .iter()
            .filter(|&&v| v > 0.5)
            .count()
    }
}

/// Read a dataset file (JSONL or a JSON array) into conversations.
pub fn read_conversations(path: &str) -> Result<Vec<Conversation>> {
    let raw = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{path}: {e}")))?;
    let trimmed = raw.trim_start();
    if trimmed.starts_with('[') {
        let v: Value =
            serde_json::from_str(&raw).map_err(|e| Error::Serde(format!("{path}: {e}")))?;
        let list = v.as_array().ok_or_else(|| {
            Error::InvalidArgument(format!("{path}: top-level JSON is not an array"))
        })?;
        return list
            .iter()
            .enumerate()
            .map(|(i, rec)| parse_conversation_record(rec, i, path))
            .collect();
    }
    let f = std::fs::File::open(path).map_err(|e| Error::Io(format!("{path}: {e}")))?;
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for (i, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| Error::Io(format!("{path}:{}: {e}", i + 1)))?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line.trim())
            .map_err(|e| Error::Serde(format!("{path}:{}: {e}", i + 1)))?;
        out.push(parse_conversation_record(&v, i, path)?);
    }
    Ok(out)
}

fn content_to_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                    out.push_str(t);
                } else if let Some(t) = p.as_str() {
                    out.push_str(t);
                }
            }
            Some(out)
        }
        _ => None,
    }
}

/// Parse one record into a conversation, naming the record index on error.
pub fn parse_conversation_record(rec: &Value, index: usize, path: &str) -> Result<Conversation> {
    let bad = |what: &str| {
        Error::InvalidArgument(format!(
            "{path}: record {index} has no usable conversation ({what}); expected \
             {{\"messages\": [{{\"role\", \"content\"}}]}} or \
             {{\"conversations\": [{{\"from\", \"value\"}}]}} or \
             {{\"prompt\", \"response\"}}"
        ))
    };
    if let Some(msgs) = rec.get("messages").and_then(|m| m.as_array()) {
        let mut messages = Vec::with_capacity(msgs.len());
        for m in msgs {
            let role = m
                .get("role")
                .and_then(|r| r.as_str())
                .ok_or_else(|| bad("a message has no string role"))?;
            let content = m
                .get("content")
                .and_then(content_to_string)
                .ok_or_else(|| bad("a message has no string content"))?;
            messages.push(ChatMessage::new(role, content));
        }
        if messages.is_empty() {
            return Err(bad("messages is empty"));
        }
        return Ok(Conversation { messages });
    }
    if let Some(turns) = rec.get("conversations").and_then(|c| c.as_array()) {
        let mut messages = Vec::with_capacity(turns.len());
        for t in turns {
            let from = t.get("from").and_then(|f| f.as_str()).unwrap_or("user");
            let role = match from {
                "human" | "user" | "prompt" => "user",
                "gpt" | "assistant" | "response" => "assistant",
                "system" => "system",
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "{path}: record {index}: unknown conversation role '{other}'"
                    )))
                }
            };
            let content = t
                .get("value")
                .or_else(|| t.get("content"))
                .and_then(content_to_string)
                .ok_or_else(|| bad("a conversation turn has no value/content"))?;
            messages.push(ChatMessage::new(role, content));
        }
        if messages.is_empty() {
            return Err(bad("conversations is empty"));
        }
        return Ok(Conversation { messages });
    }
    if let (Some(prompt), Some(response)) = (
        rec.get("prompt").and_then(content_to_string),
        rec.get("response").and_then(content_to_string),
    ) {
        let mut messages = Vec::new();
        if let Some(system) = rec.get("system").and_then(content_to_string) {
            messages.push(ChatMessage::new("system", system));
        }
        messages.push(ChatMessage::new("user", prompt));
        messages.push(ChatMessage::new("assistant", response));
        return Ok(Conversation { messages });
    }
    if let (Some(user), Some(assistant)) = (
        rec.get("user").and_then(content_to_string),
        rec.get("assistant").and_then(content_to_string),
    ) {
        let mut messages = Vec::new();
        if let Some(system) = rec.get("system").and_then(content_to_string) {
            messages.push(ChatMessage::new("system", system));
        }
        messages.push(ChatMessage::new("user", user));
        messages.push(ChatMessage::new("assistant", assistant));
        return Ok(Conversation { messages });
    }
    Err(bad("no messages/conversations/prompt-response fields"))
}

/// Tokenize conversations through the model's chat template.
///
/// With `assistant_only = true`, non-assistant tokens are labelled
/// [`IGNORE_INDEX`]; padding never appears here (batches pad later).
pub fn tokenize_conversations(
    conversations: &[Conversation],
    tokenizer: &Tokenizer,
    max_seq_len: usize,
    assistant_only: bool,
    train_on_eos: bool,
) -> Result<Vec<SupervisedSample>> {
    let mut out = Vec::with_capacity(conversations.len());
    for (i, conv) in conversations.iter().enumerate() {
        let chat = tokenizer
            .encode_chat(&conv.messages, max_seq_len, assistant_only, train_on_eos)
            .map_err(|e| Error::InvalidArgument(format!("conversation {i}: {e}")))?;
        let n = chat.input_ids.len();
        if n < 2 {
            return Err(Error::InvalidArgument(format!(
                "conversation {i} has only {n} tokens after tokenization (need >= 2)"
            )));
        }
        out.push(SupervisedSample {
            input_ids: chat.input_ids,
            labels: chat.labels,
            attention_mask: vec![1; n],
            position_ids: (0..n as i64).collect(),
            segment_ids: vec![0; n],
        });
    }
    Ok(out)
}

/// Deterministic splitmix64 shuffle (the same generator as `make_batches`).
fn next_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Pad a slice of samples into one `[batch, seq]` batch (dynamic to the
/// longest sample in the batch). Labels use [`IGNORE_INDEX`] on padding;
/// positions restart at 0 per row.
pub fn make_batch(samples: &[SupervisedSample], pad_id: i64) -> Result<SupervisedBatch> {
    let seq = samples.iter().map(|s| s.len()).max().unwrap_or(0);
    make_batch_len(samples, pad_id, seq)
}

/// Pad to an explicit sequence length (all batches in a run share one
/// length, which the rectangular trainer requires).
pub fn make_batch_len(
    samples: &[SupervisedSample],
    pad_id: i64,
    seq: usize,
) -> Result<SupervisedBatch> {
    if samples.is_empty() {
        return Err(Error::InvalidArgument(
            "make_batch: cannot build an empty batch".into(),
        ));
    }
    if seq == 0 {
        return Err(Error::InvalidArgument(
            "make_batch: every sample is empty".into(),
        ));
    }
    if samples.iter().any(|s| s.len() > seq) {
        return Err(Error::InvalidArgument(
            "make_batch: a sample is longer than the requested sequence length".into(),
        ));
    }
    let b = samples.len();
    let mut ids = vec![pad_id; b * seq];
    let mut labels = vec![IGNORE_INDEX; b * seq];
    let mut mask = vec![0i64; b * seq];
    let mut pos = vec![0i64; b * seq];
    let mut seg = vec![0i64; b * seq];
    for (r, s) in samples.iter().enumerate() {
        let n = s.len().min(seq);
        for c in 0..n {
            let k = r * seq + c;
            ids[k] = s.input_ids[c];
            labels[k] = s.labels[c];
            mask[k] = s.attention_mask[c];
            pos[k] = s.position_ids[c];
            seg[k] = s.segment_ids[c];
        }
    }
    let shape = Shape::new(vec![b, seq])?;
    let f = |v: Vec<i64>| v.into_iter().map(|x| x as f64).collect::<Vec<_>>();
    Ok(SupervisedBatch {
        input_ids: Tensor::from_f64s(f(ids), shape.clone(), DType::I64)?,
        labels: Tensor::from_f64s(f(labels), shape.clone(), DType::I64)?,
        attention_mask: Tensor::from_f64s(f(mask), shape.clone(), DType::I64)?,
        position_ids: Tensor::from_f64s(f(pos), shape.clone(), DType::I64)?,
        segment_ids: Tensor::from_f64s(f(seg), shape, DType::I64)?,
    })
}

/// Deterministic shuffled batches of padded samples (drop-last, like the
/// text pipeline's `make_batches`).
pub fn make_supervised_batches(
    samples: &[SupervisedSample],
    batch_size: usize,
    seed: u64,
    pad_id: i64,
) -> Result<Vec<SupervisedBatch>> {
    if batch_size == 0 {
        return Err(Error::InvalidArgument(
            "make_supervised_batches: batch_size must be >= 1".into(),
        ));
    }
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut state = seed;
    for i in (1..order.len()).rev() {
        let j = (next_rand(&mut state) % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let n = order.len() / batch_size;
    // Pad every batch to the longest sample in the whole set: the trainer
    // is rectangular and a per-batch maximum would make batches differ.
    let seq = samples.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = Vec::with_capacity(n);
    for b in 0..n {
        let chunk: Vec<SupervisedSample> = (0..batch_size)
            .map(|r| samples[order[b * batch_size + r]].clone())
            .collect();
        out.push(make_batch_len(&chunk, pad_id, seq)?);
    }
    Ok(out)
}

/// Pack samples into fixed-length blocks with **no padding**.
///
/// Each sample keeps its own `position_ids` (0..len-1) and gets a new
/// `segment_ids` value; samples longer than `block_len` are truncated.
/// The trailing partial block is dropped and reported.
pub fn pack_supervised(
    samples: &[SupervisedSample],
    block_len: usize,
) -> Result<(Vec<SupervisedSample>, usize)> {
    if block_len < 2 {
        return Err(Error::InvalidArgument(format!(
            "pack_supervised: block_len must be >= 2, got {block_len}"
        )));
    }
    let mut blocks: Vec<SupervisedSample> = Vec::new();
    let mut cur = SupervisedSample {
        input_ids: Vec::new(),
        labels: Vec::new(),
        attention_mask: Vec::new(),
        position_ids: Vec::new(),
        segment_ids: Vec::new(),
    };
    let mut seg = 0i64;
    for s in samples {
        let take = s.len().min(block_len);
        if take == 0 {
            continue;
        }
        for c in 0..take {
            if cur.len() == block_len {
                blocks.push(std::mem::take(&mut cur));
                seg = 0;
            }
            cur.input_ids.push(s.input_ids[c]);
            cur.labels.push(s.labels[c]);
            cur.attention_mask.push(1);
            cur.position_ids.push(c as i64);
            cur.segment_ids.push(seg);
        }
        seg += 1;
    }
    let mut dropped = cur.len();
    if cur.len() == block_len {
        blocks.push(cur);
        dropped = 0;
    }
    Ok((blocks, dropped))
}

/// Build the additive attention mask `[batch, 1, seq, seq]` from padding
/// and segment ids.
///
/// * `attention_mask` `[B, S]`: 0 = padding (no key or query contribution).
/// * `segment_ids` `[B, S]`: positions in different segments must not
///   attend to each other (packed conversations).
/// * `causal`: position `t` may attend to `<= t` only.
///
/// The result is added to the scores: `0` where allowed, `-inf` where not.
/// A fully-masked query row is left with its diagonal allowed so softmax
/// stays finite (padding rows are ignored by the loss anyway).
pub fn build_attention_mask(
    attention_mask: &Tensor,
    segment_ids: Option<&Tensor>,
    causal: bool,
) -> Result<Tensor> {
    let dims = attention_mask.dims();
    if dims.len() != 2 {
        return Err(Error::InvalidArgument(format!(
            "build_attention_mask: attention_mask must be [batch, seq], got {dims:?}"
        )));
    }
    let (b, s) = (dims[0], dims[1]);
    if let Some(seg) = segment_ids {
        if seg.dims() != dims {
            return Err(Error::InvalidArgument(format!(
                "build_attention_mask: segment_ids shape {:?} does not match attention_mask {dims:?}",
                seg.dims()
            )));
        }
    }
    let am = attention_mask.to_f64s();
    let segv = segment_ids.map(|t| t.to_f64s());
    let mut out = vec![f64::NEG_INFINITY; b * s * s];
    for bi in 0..b {
        for q in 0..s {
            let qi = bi * s + q;
            for k in 0..s {
                let ki = bi * s + k;
                let pad_ok = am[qi] > 0.5 && am[ki] > 0.5;
                let causal_ok = !causal || k <= q;
                let seg_ok = match &segv {
                    None => true,
                    Some(sv) => sv[qi] == sv[ki],
                };
                let allowed = pad_ok && causal_ok && seg_ok;
                out[bi * s * s + q * s + k] = if allowed { 0.0 } else { f64::NEG_INFINITY };
            }
            // Never leave a query row fully masked (softmax would be NaN,
            // and NaN propagates through the graph even into ignored
            // positions). Padding rows attend to their own diagonal, which
            // is numerically inert and keeps every row finite.
            let row = bi * s * s + q * s;
            if out[row..row + s].iter().all(|v| v.is_infinite()) {
                out[row + q] = 0.0;
            }
        }
    }
    Tensor::from_f64s(out, Shape::new(vec![b, 1, s, s])?, DType::F32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal ChatML-ish tokenizer: one token per ASCII char plus the
    /// special markers, so the template renders into known ids.
    fn toy_tokenizer() -> Tokenizer {
        let vocab: Vec<String> = (b'a'..=b'z').map(|c| (c as char).to_string()).collect();
        let vocab_json: String = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{}: {}", serde_json::json!(t), i))
            .collect::<Vec<_>>()
            .join(", ");
        let specials = [
            "<|im_start|>",
            "<|im_end|>",
            "\n",
            " ",
            "assistant",
            "user",
            "system",
        ];
        let added_json: String = specials
            .iter()
            .enumerate()
            .map(|(i, t)| {
                format!(
                    "{{\"id\": {}, \"content\": {}, \"special\": {}}}",
                    1000 + i,
                    serde_json::json!(t),
                    i < 2
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let json = format!(
            r#"{{
              "version": "1.0",
              "added_tokens": [ {added_json} ],
              "normalizer": null,
              "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
              "decoder": {{"type": "ByteLevel"}},
              "model": {{"type": "BPE", "vocab": {{ {vocab_json} }}, "merges": []}}
            }}"#
        );
        Tokenizer::from_hf_json(&json).unwrap()
    }

    fn conv(role: &str, content: &str) -> ChatMessage {
        ChatMessage::new(role, content)
    }

    #[test]
    fn parses_message_shapes() {
        let a = serde_json::json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"}
        ]});
        let c = parse_conversation_record(&a, 0, "x").unwrap();
        assert_eq!(c.messages.len(), 2);
        assert_eq!(c.messages[1].role, "assistant");

        let b = serde_json::json!({"conversations": [
            {"from": "human", "value": "hi"},
            {"from": "gpt", "value": "hello"}
        ]});
        let c = parse_conversation_record(&b, 0, "x").unwrap();
        assert_eq!(c.messages[0].role, "user");
        assert_eq!(c.messages[1].role, "assistant");

        let d = serde_json::json!({"prompt": "hi", "response": "hello"});
        let c = parse_conversation_record(&d, 0, "x").unwrap();
        assert_eq!(c.messages.len(), 2);

        let e = serde_json::json!({"text": "plain"});
        assert!(parse_conversation_record(&e, 0, "x").is_err());
    }

    #[test]
    fn tokenize_assistant_only_masks_prompt() {
        let tok = toy_tokenizer();
        let convs = vec![Conversation {
            messages: vec![
                conv("system", "sys"),
                conv("user", "abc"),
                conv("assistant", "def"),
            ],
        }];
        let samples = tokenize_conversations(&convs, &tok, 64, true, true).unwrap();
        assert_eq!(samples.len(), 1);
        let s = &samples[0];
        assert_eq!(s.input_ids.len(), s.labels.len());
        // Some labels are ignored and the assistant content is trainable.
        assert!(s.labels.contains(&IGNORE_INDEX));
        let trainable: Vec<i64> = s
            .labels
            .iter()
            .copied()
            .filter(|&l| l != IGNORE_INDEX)
            .collect();
        assert!(!trainable.is_empty());
        // The trainable ids are exactly the assistant block's ids.
        let assistant_pos: Vec<usize> = s
            .labels
            .iter()
            .enumerate()
            .filter(|(_, &l)| l != IGNORE_INDEX)
            .map(|(i, _)| i)
            .collect();
        for &p in &assistant_pos {
            assert_eq!(s.labels[p], s.input_ids[p]);
        }
    }

    #[test]
    fn padded_batch_shapes_and_masks() {
        let tok = toy_tokenizer();
        let convs = vec![
            Conversation {
                messages: vec![conv("user", "ab"), conv("assistant", "cd")],
            },
            Conversation {
                messages: vec![conv("user", "abcde"), conv("assistant", "fghij")],
            },
        ];
        let samples = tokenize_conversations(&convs, &tok, 64, true, true).unwrap();
        let batches = make_supervised_batches(&samples, 2, 1, 0).unwrap();
        assert_eq!(batches.len(), 1);
        let b = &batches[0];
        let dims = b.dims();
        assert_eq!(dims[0], 2);
        assert_eq!(b.labels.dims(), dims);
        assert_eq!(b.attention_mask.dims(), dims);
        assert_eq!(b.position_ids.dims(), dims);
        // Padding labels are ignored and padding mask is 0.
        let mask = b.attention_mask.to_f64s();
        let labels = b.labels.to_f64s();
        for (m, l) in mask.iter().zip(labels.iter()) {
            if *m == 0.0 {
                assert_eq!(*l, IGNORE_INDEX as f64);
            }
        }
        // Position ids restart at 0 on the second row.
        let pos = b.position_ids.to_f64s();
        assert_eq!(pos[dims[1]], 0.0);
    }

    #[test]
    fn packing_resets_positions_and_segments() {
        let s1 = SupervisedSample {
            input_ids: vec![1, 2, 3],
            labels: vec![1, 2, 3],
            attention_mask: vec![1, 1, 1],
            position_ids: vec![0, 1, 2],
            segment_ids: vec![0, 0, 0],
        };
        let s2 = SupervisedSample {
            input_ids: vec![4, 5],
            labels: vec![4, 5],
            attention_mask: vec![1, 1],
            position_ids: vec![0, 1],
            segment_ids: vec![0, 0],
        };
        let (blocks, dropped) = pack_supervised(&[s1, s2], 5).unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(dropped, 0);
        let b = &blocks[0];
        assert_eq!(b.input_ids, vec![1, 2, 3, 4, 5]);
        assert_eq!(b.position_ids, vec![0, 1, 2, 0, 1]);
        assert_eq!(b.segment_ids, vec![0, 0, 0, 1, 1]);
    }

    #[test]
    fn attention_mask_blocks_cross_segment_attention() {
        let mask = Tensor::from_f64s(
            vec![1.0, 1.0, 1.0, 1.0],
            Shape::new(vec![1, 4]).unwrap(),
            DType::I64,
        )
        .unwrap();
        let seg = Tensor::from_f64s(
            vec![0.0, 0.0, 1.0, 1.0],
            Shape::new(vec![1, 4]).unwrap(),
            DType::I64,
        )
        .unwrap();
        let m = build_attention_mask(&mask, Some(&seg), true).unwrap();
        assert_eq!(m.dims(), vec![1, 1, 4, 4]);
        let v = m.to_f64s();
        // query 0 cannot see segment 1 keys 2/3
        assert!(v[2].is_infinite());
        assert!(v[3].is_infinite());
        // query 3 can see its own segment
        assert_eq!(v[3 * 4 + 2], 0.0);
        assert_eq!(v[3 * 4 + 3], 0.0);
        // causal: query 3 cannot see key 4 (out of range) — key 0 is other segment
        assert!(v[12].is_infinite());
    }
}
