//! Hugging Face tokenizer interop (Phase 4): **byte-level BPE**, the
//! tokenizer family GPT-2 / Qwen2 / Mistral (byte-BPE variants) ship as
//! `tokenizer.json`.
//!
//! The implementation follows the `tokenizers` library's semantics for the
//! pieces that matter for model input:
//!
//! 1. added tokens are extracted first (literal longest-match splits);
//! 2. `add_prefix_space` optionally prefixes the text;
//! 3. the GPT-2 pre-tokenization regex is applied (hand-written matcher —
//!    same alternation and backtracking behavior, over Unicode classes);
//! 4. each pre-token is mapped to byte-level unicode "characters" (the
//!    standard GPT-2 printable-remap table, built from its definition);
//! 5. BPE merges run inside each pre-token, ranked by merge order;
//! 6. pieces map to ids — an unknown piece is an **error**, not a guess.
//!
//! Decode reverses exactly that (id → token → bytes, added tokens first).
//!
//! Anything outside this family is an honest error: WordPiece / Unigram /
//! SentencePiece-BPE (Metaspace, Llama-2 style), normalizers, or the
//! `use_regex: false` variant. T4 does not silently approximate.

use std::collections::HashMap;

use serde_json::Value;

use std::path::Path;

use t4_core::{Error, Result};

use crate::chat_template::{ChatMessage, ChatTemplate, TemplateSpecialTokens};
use crate::tokenizer_config::TokenizerConfig;

/// One `added_tokens` entry of `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct AddedToken {
    pub id: i64,
    pub content: String,
    pub special: bool,
}

/// A byte-level BPE tokenizer loaded from HF `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab: HashMap<String, i64>,
    /// id → token string (union of `model.vocab` and added tokens; added
    /// entries win).
    id_to_token: HashMap<i64, String>,
    added: Vec<AddedToken>,
    /// `(left, right) -> merge rank` (order in the file).
    merges: HashMap<(String, String), usize>,
    add_prefix_space: bool,
    /// byte → byte-level unicode char (the GPT-2 `bytes_to_unicode` table).
    byte_char: Vec<char>,
    /// The sibling tokenizer configuration files (`tokenizer_config.json`,
    /// `special_tokens_map.json`, `added_tokens.json`), v1.0.2.
    config: TokenizerConfig,
}

// ---------------------------------------------------------------------------
// The GPT-2 byte<->unicode table (built from its definition)
// ---------------------------------------------------------------------------

fn bytes_to_unicode() -> Vec<char> {
    // Printable, unambiguous bytes map to themselves; the rest shift to
    // 256+n in byte order — the exact table GPT-2 (and every byte-level
    // BPE since) ships.
    let bs: Vec<u8> = (33..=126).chain(161..=172).chain(174..=191).collect();
    let mut table = vec!['\0'; 256];
    for &b in &bs {
        table[b as usize] = char::from_u32(b as u32).unwrap();
    }
    let mut n: u32 = 0;
    for b in 0u32..256 {
        if !bs.contains(&(b as u8)) {
            table[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

// ---------------------------------------------------------------------------
// Pre-tokenization: the GPT-2 regex, hand-rolled
// ---------------------------------------------------------------------------

/// Split `text` the way GPT-2's
/// `'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
/// does: leftmost alternation over Unicode letter/number/other classes,
/// with the trailing-whitespace backtracking (`\s+(?!\S)` leaves the last
/// whitespace char to join the next token as its optional leading space).
fn gpt2_pretokens(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let is_letter = |c: char| c.is_alphabetic();
    let is_number = |c: char| c.is_numeric();
    let is_ws = |c: char| c.is_whitespace();
    let is_other = |c: char| !is_ws(c) && !is_letter(c) && !is_number(c);

    let mut out: Vec<String> = Vec::new();
    let mut i = 0usize;
    'outer: while i < n {
        let c = chars[i];
        // 1. lower-case English contractions ('s 't 'm 'd 'll 've 're).
        if c == '\'' {
            for suffix in ["s", "t", "m", "d", "ll", "ve", "re"] {
                let sc: Vec<char> = suffix.chars().collect();
                if i + 1 + sc.len() <= n && chars[i + 1..i + 1 + sc.len()] == sc[..] {
                    let end = i + 1 + sc.len();
                    out.push(chars[i..end].iter().collect());
                    i = end;
                    continue 'outer;
                }
            }
            // no contraction: the apostrophe is an "other" char (rule 4)
        }
        // 2. ` ?letters+`
        if (c == ' ' && i + 1 < n && is_letter(chars[i + 1])) || is_letter(c) {
            let start = i;
            if c == ' ' {
                i += 1;
            }
            while i < n && is_letter(chars[i]) {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }
        // 3. ` ?numbers+`
        if (c == ' ' && i + 1 < n && is_number(chars[i + 1])) || is_number(c) {
            let start = i;
            if c == ' ' {
                i += 1;
            }
            while i < n && is_number(chars[i]) {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }
        // 4. ` ?other+` (anything that is not whitespace/letter/number)
        if (c == ' ' && i + 1 < n && is_other(chars[i + 1])) || is_other(c) {
            let start = i;
            if c == ' ' {
                i += 1;
            }
            while i < n && is_other(chars[i]) {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }
        // 5. whitespace run: `\s+(?!\S)` — when followed by a non-space,
        //    the final whitespace char is left for the next token's
        //    optional leading space.
        debug_assert!(is_ws(c));
        let mut k = i;
        while k < n && is_ws(chars[k]) {
            k += 1;
        }
        if k == n {
            out.push(chars[i..k].iter().collect());
            i = k;
        } else if k - i > 1 {
            out.push(chars[i..k - 1].iter().collect());
            i = k - 1;
        } else {
            // a single space before a non-space: rules 2-4 above consume it
            // together with the next token — but nothing can follow a
            // maximal whitespace run with whitespace, so this is only
            // reachable if the next char matched no rule, which cannot
            // happen. Emit it standalone for guaranteed progress.
            out.push(chars[i..k].iter().collect());
            i = k;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// BPE core
// ---------------------------------------------------------------------------

/// Apply merges inside one byte-mapped pre-token; returns the pieces.
fn bpe(word: &[String], merges: &HashMap<(String, String), usize>) -> Vec<String> {
    let mut parts: Vec<String> = word.to_vec();
    loop {
        if parts.len() < 2 {
            return parts;
        }
        // lowest-rank adjacent pair (first occurrence on rank ties —
        // ranks are unique per pair, so ties only repeat the same pair)
        let mut best: Option<(usize, usize)> = None; // (rank, index)
        for idx in 0..parts.len() - 1 {
            if let Some(&rank) = merges.get(&(parts[idx].clone(), parts[idx + 1].clone())) {
                let better = match best {
                    None => true,
                    Some((br, _)) => rank < br,
                };
                if better {
                    best = Some((rank, idx));
                }
            }
        }
        match best {
            Some((_, idx)) => {
                let merged = format!("{}{}", parts[idx], parts[idx + 1]);
                parts.splice(idx..idx + 2, [merged]);
            }
            None => return parts,
        }
    }
}

enum Segment {
    Plain(String),
    Added(i64),
}

/// A tokenized conversation with per-position training labels.
///
/// `labels[i]` is the token to predict at position `i` (the trainer shifts
/// by one); `-100` is the documented ignore index for positions that must
/// not contribute to the loss.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizedChat {
    pub input_ids: Vec<i64>,
    pub labels: Vec<i64>,
}

/// The ignore index used by the supervised trainer (the reference
/// convention: a label no vocabulary ever contains).
pub const IGNORE_INDEX: i64 = -100;

/// Built-in ChatML template (Qwen2 / many instruct models).
pub const CHATML_TEMPLATE: &str = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

/// Built-in Llama-3 template.
pub const LLAMA3_TEMPLATE: &str = "{{ bos_token }}{% for message in messages %}{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}";

/// Built-in Mistral instruction template.
pub const MISTRAL_TEMPLATE: &str = "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' ' + message['content'] + ' ' + eos_token }}{% endif %}{% endfor %}";

impl Tokenizer {
    /// Parse a `tokenizer.json` string (the HF `tokenizers` format).
    pub fn from_hf_json(json: &str) -> Result<Tokenizer> {
        let v: Value =
            serde_json::from_str(json).map_err(|e| Error::Serde(format!("tokenizer.json: {e}")))?;

        // --- family guards ---
        let model = v
            .get("model")
            .ok_or_else(|| Error::InvalidArgument("tokenizer.json: no `model` object".into()))?;
        let mtype = model
            .get("type")
            .and_then(|t| t.as_str())
            .ok_or_else(|| Error::InvalidArgument("tokenizer.json: model.type missing".into()))?;
        if mtype != "BPE" {
            return Err(Error::NotImplemented(format!(
                "tokenizer model '{mtype}' — T4 implements byte-level BPE (the GPT-2/Qwen2 \
                 family); WordPiece/Unigram/SentencePiece-BPE are not approximated"
            )));
        }
        if let Some(norm) = v.get("normalizer").filter(|n| !n.is_null()) {
            let ntype = norm.get("type").and_then(|t| t.as_str()).unwrap_or("?");
            return Err(Error::NotImplemented(format!(
                "tokenizer normalizer '{ntype}' — normalizers change pre-tokenization; \
                 not approximated"
            )));
        }
        let mut add_prefix_space = false;
        match v.get("pre_tokenizer") {
            None | Some(Value::Null) => {} // legacy GPT-2 files: byte-level by default
            Some(pt) => {
                let ptype = pt.get("type").and_then(|t| t.as_str()).unwrap_or("?");
                if ptype != "ByteLevel" {
                    return Err(Error::NotImplemented(format!(
                        "tokenizer pre_tokenizer '{ptype}' — expected ByteLevel \
                         (Metaspace/SentencePiece styles are a different family)"
                    )));
                }
                add_prefix_space = pt
                    .get("add_prefix_space")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                if pt.get("use_regex").and_then(|b| b.as_bool()) == Some(false) {
                    return Err(Error::NotImplemented(
                        "tokenizer pre_tokenizer ByteLevel with use_regex=false — T4's \
                         matcher always applies the GPT-2 regex"
                            .into(),
                    ));
                }
            }
        }
        if let Some(dec) = v.get("decoder").filter(|d| !d.is_null()) {
            let dtype = dec.get("type").and_then(|t| t.as_str()).unwrap_or("?");
            if dtype != "ByteLevel" {
                return Err(Error::NotImplemented(format!(
                    "tokenizer decoder '{dtype}' — expected ByteLevel"
                )));
            }
        }

        // --- vocab ---
        let vocab_json = model
            .get("vocab")
            .and_then(|m| m.as_object())
            .ok_or_else(|| Error::InvalidArgument("tokenizer.json: model.vocab missing".into()))?;
        let mut vocab: HashMap<String, i64> = HashMap::with_capacity(vocab_json.len());
        let mut id_to_token: HashMap<i64, String> = HashMap::with_capacity(vocab_json.len());
        for (tok, id) in vocab_json {
            let id = id
                .as_i64()
                .ok_or_else(|| Error::Serde("tokenizer.json: non-integer vocab id".into()))?;
            if id_to_token.insert(id, tok.clone()).is_some() {
                return Err(Error::InvalidArgument(format!(
                    "tokenizer.json: duplicate id {id} in vocab"
                )));
            }
            vocab.insert(tok.clone(), id);
        }

        // --- merges ---
        let mut merges: HashMap<(String, String), usize> = HashMap::new();
        if let Some(list) = model.get("merges").and_then(|m| m.as_array()) {
            for (rank, entry) in list.iter().enumerate() {
                let s = entry.as_str().map(|s| s.to_string()).or_else(|| {
                    // Some files ship merges as ["a", "b"] pairs.
                    entry.as_array().map(|p| {
                        format!(
                            "{} {}",
                            p[0].as_str().unwrap_or_default(),
                            p[1].as_str().unwrap_or_default()
                        )
                    })
                });
                let s =
                    s.ok_or_else(|| Error::Serde("tokenizer.json: malformed merges entry".into()))?;
                let (l, r) = s.split_once(' ').ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "tokenizer.json: merge '{s}' is not two space-separated symbols"
                    ))
                })?;
                merges.insert((l.to_string(), r.to_string()), rank);
            }
        }

        // --- added tokens ---
        let mut added: Vec<AddedToken> = Vec::new();
        if let Some(list) = v.get("added_tokens").and_then(|a| a.as_array()) {
            for t in list {
                let id = t.get("id").and_then(|i| i.as_i64()).ok_or_else(|| {
                    Error::Serde("tokenizer.json: added_tokens entry without id".into())
                })?;
                let content = t
                    .get("content")
                    .and_then(|c| c.as_str())
                    .ok_or_else(|| {
                        Error::Serde("tokenizer.json: added_tokens entry without content".into())
                    })?
                    .to_string();
                let special = t.get("special").and_then(|s| s.as_bool()).unwrap_or(false);
                if !content.is_empty() {
                    added.push(AddedToken {
                        id,
                        content,
                        special,
                    });
                }
            }
        }
        // added entries win the id→token mapping (encode/decode consistency)
        for a in &added {
            id_to_token.insert(a.id, a.content.clone());
        }

        Ok(Tokenizer {
            vocab,
            id_to_token,
            added,
            merges,
            add_prefix_space,
            byte_char: bytes_to_unicode(),
            config: TokenizerConfig::default(),
        })
    }

    /// Load the tokenizer **and** its sibling configuration files from a
    /// model directory: `tokenizer.json` (required), then
    /// `tokenizer_config.json`, `special_tokens_map.json`,
    /// `added_tokens.json` and `chat_template.jinja` (all optional).
    pub fn from_model_dir(dir: &Path) -> Result<Tokenizer> {
        let path = dir.join("tokenizer.json");
        if !path.is_file() {
            return Err(Error::Io(format!(
                "{}: model directory has no tokenizer.json",
                path.display()
            )));
        }
        let mut tok = Self::from_file(&path.to_string_lossy())?;
        let cfg = TokenizerConfig::from_dir(dir)?;
        // Special tokens declared only in the config (some exporters omit
        // them from tokenizer.json) are appended to the added-token table.
        for (content, id) in &cfg.extra_special_tokens {
            if *id == 0 || tok.token_id_any(content).is_some() {
                continue;
            }
            tok.added.push(AddedToken {
                id: *id,
                content: content.clone(),
                special: true,
            });
            tok.id_to_token.insert(*id, content.clone());
        }
        tok.config = cfg;
        Ok(tok)
    }

    /// The tokenizer-side configuration (special tokens, chat template).
    pub fn config(&self) -> &TokenizerConfig {
        &self.config
    }

    /// Look a token up in the base vocab **or** the added-token table.
    pub fn token_id_any(&self, token: &str) -> Option<i64> {
        self.vocab
            .get(token)
            .copied()
            .or_else(|| self.added.iter().find(|a| a.content == token).map(|a| a.id))
    }

    /// The configured `bos_token`, if any.
    pub fn bos_token(&self) -> Option<&str> {
        self.config.bos_token.as_deref()
    }

    /// The configured `eos_token`, if any.
    pub fn eos_token(&self) -> Option<&str> {
        self.config.eos_token.as_deref()
    }

    /// The configured `pad_token`, if any.
    pub fn pad_token(&self) -> Option<&str> {
        self.config.pad_token.as_deref()
    }

    /// The configured `unk_token`, if any.
    pub fn unk_token(&self) -> Option<&str> {
        self.config.unk_token.as_deref()
    }

    /// `bos_token`'s id (base vocab or added token).
    pub fn bos_token_id(&self) -> Option<i64> {
        self.config
            .bos_token
            .as_deref()
            .and_then(|t| self.token_id_any(t))
    }

    /// `eos_token`'s id.
    pub fn eos_token_id(&self) -> Option<i64> {
        self.config
            .eos_token
            .as_deref()
            .and_then(|t| self.token_id_any(t))
    }

    /// `pad_token`'s id.
    pub fn pad_token_id(&self) -> Option<i64> {
        self.config
            .pad_token
            .as_deref()
            .and_then(|t| self.token_id_any(t))
    }

    /// `unk_token`'s id.
    pub fn unk_token_id(&self) -> Option<i64> {
        self.config
            .unk_token
            .as_deref()
            .and_then(|t| self.token_id_any(t))
    }

    /// Every special token and its id (added-token table + configured).
    pub fn special_tokens_map(&self) -> std::collections::BTreeMap<String, i64> {
        let mut out = std::collections::BTreeMap::new();
        for a in self.added.iter().filter(|a| a.special) {
            out.insert(a.content.clone(), a.id);
        }
        for (t, id) in [
            (self.config.bos_token.as_deref(), self.bos_token_id()),
            (self.config.eos_token.as_deref(), self.eos_token_id()),
            (self.config.pad_token.as_deref(), self.pad_token_id()),
            (self.config.unk_token.as_deref(), self.unk_token_id()),
        ] {
            if let (Some(t), Some(id)) = (t, id) {
                out.insert(t.to_string(), id);
            }
        }
        out
    }

    /// The model's chat template source, if the checkpoint ships one.
    pub fn chat_template(&self) -> Option<&str> {
        self.config.chat_template.as_deref()
    }

    /// Encode with optional BOS/EOS wrapping (the HF `add_special_tokens`
    /// semantics for the byte-level BPE family).
    pub fn encode_special(&self, text: &str, add_bos: bool, add_eos: bool) -> Result<Vec<i64>> {
        let mut ids = self.encode(text)?;
        if add_bos {
            if let Some(b) = self.bos_token_id() {
                ids.insert(0, b);
            }
        }
        if add_eos {
            if let Some(e) = self.eos_token_id() {
                ids.push(e);
            }
        }
        Ok(ids)
    }

    /// The chat template this tokenizer will use: the checkpoint's own
    /// template when present, else a built-in matching the vocab's special
    /// tokens (ChatML / Llama-3 / Mistral), else ChatML.
    pub fn effective_chat_template(&self) -> Result<ChatTemplate> {
        if let Some(src) = self.chat_template() {
            return ChatTemplate::new(src);
        }
        let src = if self.token_id_any("<|im_start|>").is_some() {
            CHATML_TEMPLATE
        } else if self.token_id_any("<|start_header_id|>").is_some() {
            LLAMA3_TEMPLATE
        } else if self.token_id_any("[INST]").is_some() {
            MISTRAL_TEMPLATE
        } else {
            CHATML_TEMPLATE
        };
        ChatTemplate::new(src)
    }

    fn template_special(&self) -> TemplateSpecialTokens {
        TemplateSpecialTokens {
            bos: self.config.bos_token.clone(),
            eos: self.config.eos_token.clone(),
            pad: self.config.pad_token.clone(),
            unk: self.config.unk_token.clone(),
        }
    }

    /// Render a conversation through the model's chat template (or the
    /// built-in fallback) to a single prompt string.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String> {
        let template = self.effective_chat_template()?;
        template.render(messages, add_generation_prompt, &self.template_special())
    }

    /// Tokenize a conversation for supervised fine-tuning.
    ///
    /// The conversation is rendered **incrementally** (message `i` is the
    /// suffix the template adds after messages `0..i`), so every token is
    /// attributable to exactly one message. With `assistant_only = true`
    /// every token outside an assistant message gets the ignore label
    /// `-100`; with `false` all tokens are training positions. `train_on_eos`
    /// appends the EOS id to an assistant turn when the template itself
    /// did not emit it, so the model learns where to stop.
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        max_len: usize,
        assistant_only: bool,
        train_on_eos: bool,
    ) -> Result<TokenizedChat> {
        if messages.is_empty() {
            return Err(Error::InvalidArgument(
                "encode_chat: conversation has no messages".into(),
            ));
        }
        if max_len < 2 {
            return Err(Error::InvalidArgument(format!(
                "encode_chat: max_len must be >= 2 (got {max_len})"
            )));
        }
        let template = self.effective_chat_template()?;
        let special = self.template_special();
        let mut ids: Vec<i64> = Vec::new();
        let mut labels: Vec<i64> = Vec::new();
        let mut prev = String::new();
        for (i, m) in messages.iter().enumerate() {
            let cur = template.render(&messages[..=i], false, &special)?;
            let delta = cur.strip_prefix(prev.as_str()).ok_or_else(|| {
                Error::InvalidArgument(
                    "encode_chat: the chat template changed earlier text while appending a message \
                     (non-monotonic template); cannot attribute tokens to messages"
                        .into(),
                )
            })?;
            let piece = self.encode(delta)?;
            let is_assistant = m.role == "assistant";
            for id in piece {
                ids.push(id);
                labels.push(if assistant_only && !is_assistant {
                    -100
                } else {
                    id
                });
            }
            if assistant_only && train_on_eos && is_assistant {
                let has_eos = self
                    .config
                    .eos_token
                    .as_deref()
                    .map(|e| delta.contains(e))
                    .unwrap_or(false);
                if !has_eos {
                    if let Some(eos) = self.eos_token_id() {
                        ids.push(eos);
                        labels.push(eos);
                    }
                }
            }
            prev = cur;
        }
        if ids.len() > max_len {
            ids.truncate(max_len);
            labels.truncate(max_len);
        }
        if assistant_only && !labels.iter().any(|&l| l != -100) {
            return Err(Error::InvalidArgument(
                "encode_chat: no assistant tokens survive truncation — the conversation has no \
                 trainable target (shorten earlier turns or raise max_seq_length)"
                    .into(),
            ));
        }
        if !assistant_only {
            // The trainer shifts labels; every position is a target.
            labels.copy_from_slice(&ids);
        }
        Ok(TokenizedChat {
            input_ids: ids,
            labels,
        })
    }

    /// Load from a `tokenizer.json` file on disk.
    pub fn from_file(path: &str) -> Result<Tokenizer> {
        let json = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{path}: {e}")))?;
        Self::from_hf_json(&json)
    }

    /// Size of the base vocab.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Base-vocab lookup.
    pub fn token_to_id(&self, token: &str) -> Option<i64> {
        self.vocab.get(token).copied()
    }

    /// id → token string (added tokens included).
    pub fn id_to_token(&self, id: i64) -> Option<String> {
        self.id_to_token.get(&id).cloned()
    }

    /// The added tokens marked special (eos/bos/pad...).
    pub fn special_tokens(&self) -> Vec<&AddedToken> {
        self.added.iter().filter(|a| a.special).collect()
    }

    /// Split `text` around added-token occurrences (longest literal match
    /// first, left to right — added tokens preempt BPE entirely).
    fn split_added(&self, text: &str) -> Vec<Segment> {
        let mut by_len: Vec<&AddedToken> = self.added.iter().collect();
        by_len.sort_by_key(|a| std::cmp::Reverse(a.content.chars().count()));
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut out: Vec<Segment> = Vec::new();
        let mut plain = String::new();
        let mut i = 0usize;
        while i < n {
            let mut hit: Option<(i64, usize)> = None;
            for a in &by_len {
                let cc: Vec<char> = a.content.chars().collect();
                if !cc.is_empty() && i + cc.len() <= n && chars[i..i + cc.len()] == cc[..] {
                    hit = Some((a.id, cc.len()));
                    break; // by_len is longest-first
                }
            }
            if let Some((id, len)) = hit {
                if !plain.is_empty() {
                    out.push(Segment::Plain(std::mem::take(&mut plain)));
                }
                out.push(Segment::Added(id));
                i += len;
            } else {
                plain.push(chars[i]);
                i += 1;
            }
        }
        if !plain.is_empty() {
            out.push(Segment::Plain(plain));
        }
        out
    }

    /// Encode text → token ids. Added tokens are matched as-is; the rest
    /// goes through pre-tokenization → byte-mapping → BPE merges. An
    /// unknown final piece is an error (byte-level BPE needs no `<unk>` —
    /// a miss means the vocab cannot cover the text).
    pub fn encode(&self, text: &str) -> Result<Vec<i64>> {
        let mut ids: Vec<i64> = Vec::new();
        for seg in self.split_added(text) {
            match seg {
                Segment::Added(id) => ids.push(id),
                Segment::Plain(s) => {
                    let mut s = s;
                    if self.add_prefix_space && !s.is_empty() && !s.starts_with(char::is_whitespace)
                    {
                        s = format!(" {s}");
                    }
                    for pretok in gpt2_pretokens(&s) {
                        let mapped: Vec<String> = pretok
                            .bytes()
                            .map(|b| self.byte_char[b as usize].to_string())
                            .collect();
                        for piece in bpe(&mapped, &self.merges) {
                            let id = self.vocab.get(&piece).ok_or_else(|| {
                                Error::InvalidArgument(format!(
                                    "tokenizer: piece '{piece}' is not in the vocab — byte-level \
                                     BPE never needs unk; the vocab is missing it"
                                ))
                            })?;
                            ids.push(*id);
                        }
                    }
                }
            }
        }
        Ok(ids)
    }

    /// Decode ids → text (the exact inverse of [`Self::encode`]). Special
    /// added tokens are dropped when `skip_special` is true; characters
    /// outside the byte-level table pass through as UTF-8 (the reference
    /// decoder's rule).
    pub fn decode(&self, ids: &[i64], skip_special: bool) -> Result<String> {
        let special_ids: Vec<i64> = self
            .added
            .iter()
            .filter(|a| a.special)
            .map(|a| a.id)
            .collect();
        let inv: HashMap<char, u8> = self
            .byte_char
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if skip_special && special_ids.contains(&id) {
                continue;
            }
            let tok = self.id_to_token.get(&id).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "tokenizer: id {id} is not in the vocab (model/tokenizer mismatch?)"
                ))
            })?;
            for ch in tok.chars() {
                match inv.get(&ch) {
                    Some(&b) => bytes.push(b),
                    None => {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        String::from_utf8(bytes).map_err(|e| {
            Error::InvalidArgument(format!(
                "tokenizer: decoded bytes are not valid UTF-8 ({e})"
            ))
        })
    }
}

// ---------------------------------------------------------------------------
// Tests: hand-computed encodings, round-trips, family guards
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny hand-built byte-level BPE: every single byte-char for ASCII
    /// 32..126, the two byte-chars of "é", one merge ("l"+"o" → "lo"),
    /// one special and one plain added token.
    fn tiny_tokenizer_json(add_prefix_space: bool) -> String {
        let table = bytes_to_unicode();
        let mut vocab: Vec<String> = Vec::new();
        for b in b' '..b'~' + 1 {
            vocab.push(table[b as usize].to_string());
        }
        vocab.push(table[0xC3].to_string()); // 'Ã' — first byte of "é"
        vocab.push(table[0xA9].to_string()); // '©' — second byte of "é"
        vocab.push("lo".to_string());
        let vocab_json: String = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{}: {}", serde_json::json!(t), i))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            r#"{{
              "version": "1.0",
              "added_tokens": [
                {{"id": 500, "content": "SPECIAL", "special": true}},
                {{"id": 501, "content": "T4", "special": false}}
              ],
              "normalizer": null,
              "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": {add_prefix_space}, "trim_offsets": true, "use_regex": true}},
              "post_processor": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false}},
              "decoder": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true}},
              "model": {{
                "type": "BPE",
                "vocab": {{ {vocab_json} }},
                "merges": ["l o"]
              }}
            }}"#
        )
    }

    #[test]
    fn encodes_lo_w_by_hand() {
        let tok = Tokenizer::from_hf_json(&tiny_tokenizer_json(false)).unwrap();
        let ids = tok.encode("lo w").unwrap();
        // pre-tokens: "lo", " w" -> byte-mapped "lo", "Ġw".
        // "lo": merge l+o -> "lo" (one piece). "Ġw": no merge -> "Ġ", "w".
        let lo = tok.token_to_id("lo").unwrap();
        let g = tok.token_to_id("Ġ").unwrap(); // the ' ' byte-char
        let w = tok.token_to_id("w").unwrap();
        assert_eq!(ids, vec![lo, g, w]);
        assert_eq!(tok.decode(&ids, false).unwrap(), "lo w");
        // without a merge, every char is its own piece
        assert_eq!(tok.encode("lx").unwrap().len(), 2);
    }

    #[test]
    fn byte_level_covers_non_ascii() {
        let tok = Tokenizer::from_hf_json(&tiny_tokenizer_json(false)).unwrap();
        // "é" = bytes C3 A9 -> byte-chars 'Ň' '©' (per the GPT-2 table: 195
        // shifts to 256+71, 169 stays itself)
        let ids = tok.encode("é").unwrap();
        let c3 = tok.token_to_id("Ň").unwrap();
        let a9 = tok.token_to_id("©").unwrap();
        assert_eq!(ids, vec![c3, a9]);
        assert_eq!(tok.decode(&ids, false).unwrap(), "é");
    }

    #[test]
    fn added_tokens_split_and_skip_specials() {
        let tok = Tokenizer::from_hf_json(&tiny_tokenizer_json(false)).unwrap();
        let ids = tok.encode("a T4 b").unwrap();
        let a = tok.token_to_id("a").unwrap();
        let g = tok.token_to_id("Ġ").unwrap(); // the byte-char of ' '
        let b = tok.token_to_id("b").unwrap();
        assert_eq!(ids, vec![a, g, 501, g, b]); // spaces around it are real tokens
        assert_eq!(tok.decode(&ids, false).unwrap(), "a T4 b");
        // special added token encodes to its id and is dropped on decode
        let ids = tok.encode("SPECIAL").unwrap();
        assert_eq!(ids, vec![500]);
        assert_eq!(tok.decode(&ids, true).unwrap(), "");
        assert_eq!(tok.decode(&ids, false).unwrap(), "SPECIAL");
        let specials: Vec<&str> = tok
            .special_tokens()
            .iter()
            .map(|a| a.content.as_str())
            .collect();
        assert_eq!(specials, vec!["SPECIAL"]);
    }

    #[test]
    fn gpt2_pretokenization_cases() {
        // the canonical GPT-2 split of a mixed string
        assert_eq!(
            gpt2_pretokens("Hello world, it's 2 tokens."),
            vec!["Hello", " world", ",", " it", "'s", " 2", " tokens", "."]
        );
        // "a  b" -> "a", " ", " b": the middle space is its own token; the
        // last space attaches to "b" (the \s+(?!\S) backtracking)
        assert_eq!(gpt2_pretokens("a  b"), vec!["a", " ", " b"]);
        // contractions, incl. 't
        assert_eq!(
            gpt2_pretokens("I'll we're I've I'd I'm I't"),
            vec!["I", "'ll", " we", "'re", " I", "'ve", " I", "'d", " I", "'m", " I", "'t"]
        );
        // contraction match wins even mid-word-run: "it'sq" -> "it", "'s", "q"
        assert_eq!(gpt2_pretokens("it'sq"), vec!["it", "'s", "q"]);
        // unicode letters form their own runs
        assert_eq!(gpt2_pretokens("日本 語"), vec!["日本", " 語"]);
        // leading spaces join the following word
        assert_eq!(gpt2_pretokens(" 123 abc"), vec![" 123", " abc"]);
        // trailing whitespace is one token
        assert_eq!(gpt2_pretokens("a  "), vec!["a", "  "]);
    }

    #[test]
    fn add_prefix_space_behavior() {
        let tok = Tokenizer::from_hf_json(&tiny_tokenizer_json(true)).unwrap();
        // "a" -> prefixed " a" -> pre-token " a" -> byte chars "Ġa"
        let ids = tok.encode("a").unwrap();
        let g = tok.token_to_id("Ġ").unwrap();
        let a = tok.token_to_id("a").unwrap();
        assert_eq!(ids, vec![g, a]);
        assert_eq!(tok.decode(&ids, false).unwrap(), " a");
        // already starting with whitespace: no prefix added
        assert_ne!(tok.encode(" a").unwrap(), vec![g, g, a]);
    }

    #[test]
    fn unknown_id_is_an_error() {
        let tok = Tokenizer::from_hf_json(&tiny_tokenizer_json(false)).unwrap();
        let err = tok.decode(&[9999], false).unwrap_err();
        assert!(err.to_string().contains("9999"));
    }

    #[test]
    fn unsupported_families_error_honestly() {
        let wordpiece = r#"{"model": {"type": "WordPiece", "vocab": {"a": 0}},
            "normalizer": null, "pre_tokenizer": null, "decoder": null}"#;
        let err = Tokenizer::from_hf_json(wordpiece).unwrap_err();
        assert!(err.to_string().contains("WordPiece"));

        let metaspace = r#"{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
            "normalizer": null,
            "pre_tokenizer": {"type": "Metaspace", "add_prefix_space": true}}"#;
        let err = Tokenizer::from_hf_json(metaspace).unwrap_err();
        assert!(err.to_string().contains("Metaspace"));

        let normalized = r#"{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
            "normalizer": {"type": "NFKC"}, "pre_tokenizer": null, "decoder": null}"#;
        let err = Tokenizer::from_hf_json(normalized).unwrap_err();
        assert!(err.to_string().contains("NFKC"));

        let no_regex = r#"{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}}"#;
        assert!(Tokenizer::from_hf_json(no_regex).is_err());

        assert!(Tokenizer::from_hf_json("{bad").is_err());
        assert!(Tokenizer::from_hf_json("{}").is_err());
    }

    #[test]
    fn bytes_to_unicode_table_is_the_gpt2_one() {
        let t = bytes_to_unicode();
        assert_eq!(t[b' ' as usize], 'Ġ'); // 0x20 -> U+0120
        assert_eq!(t[b'A' as usize], 'A');
        assert_eq!(t[b'~' as usize], '~');
        assert_eq!(t[0xC3], 'Ň'); // 195 is past the printable ranges -> shifted
        assert_eq!(t[0xA9], '©'); // 169 is inside 161..=172
        assert_eq!(t[0x00], 'Ā'); // first shifted byte -> U+0100
        assert_eq!(t[0xFF], char::from_u32(256 + 131).unwrap()); // last non-printable
                                                                 // bijection over 256 entries
        let mut seen = std::collections::HashSet::new();
        for &c in &t {
            assert!(seen.insert(c), "duplicate byte char {c:?}");
        }
        assert_eq!(seen.len(), 256);
    }
}
