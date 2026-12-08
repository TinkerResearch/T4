//! `tokenizer_config.json`, `special_tokens_map.json` and
//! `added_tokens.json` interop (v1.0.2).
//!
//! A `tokenizer.json` alone describes the vocabulary but not the model's
//! *special tokens* or its chat template. Real checkpoints keep those in
//! the sibling files:
//!
//! * `tokenizer_config.json` — `bos_token` / `eos_token` / `pad_token` /
//!   `unk_token` (a string or a token object), `model_max_length`, and
//!   `chat_template` (a Jinja string, or the newer list-of-named-templates
//!   form);
//! * `special_tokens_map.json` — the same special tokens in mapping form;
//! * `added_tokens.json` — a bare `{token: id}` map some exporters ship.
//!
//! This module reads those files without inventing defaults: a missing
//! file is fine (the tokenizer still works), but a malformed one is an
//! error naming the file.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use t4_core::{Error, Result};

/// The tokenizer-side configuration that affects training data.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenizerConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bos_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eos_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unk_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_max_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template: Option<String>,
    /// Additional named special tokens (`"additional_special_tokens"` and
    /// friends), token string → id when known.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_special_tokens: BTreeMap<String, i64>,
}

/// Read the token field of a tokenizer config: either a string
/// (`"eos_token": "</s>"`) or an object (`{"content": "</s>", ...}`).
fn token_field(v: &Value, key: &str) -> Result<Option<String>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Object(_)) => Ok(v
            .get(key)
            .and_then(|t| t.get("content"))
            .and_then(|c| c.as_str())
            .map(|s| s.to_string())),
        Some(_) => Err(Error::InvalidArgument(format!(
            "tokenizer config: `{key}` must be a string or an object"
        ))),
    }
}

impl TokenizerConfig {
    /// Parse `tokenizer_config.json` (missing file → `Default`).
    pub fn from_dir(dir: &Path) -> Result<TokenizerConfig> {
        let path = dir.join("tokenizer_config.json");
        let mut cfg = TokenizerConfig::default();
        if path.is_file() {
            let raw = std::fs::read_to_string(&path)
                .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
            let v: Value = serde_json::from_str(&raw)
                .map_err(|e| Error::Serde(format!("{}: {e}", path.display())))?;
            if !v.is_object() {
                return Err(Error::InvalidArgument(format!(
                    "{}: top-level JSON must be an object",
                    path.display()
                )));
            }
            cfg.bos_token = token_field(&v, "bos_token")?;
            cfg.eos_token = token_field(&v, "eos_token")?;
            cfg.pad_token = token_field(&v, "pad_token")?;
            cfg.unk_token = token_field(&v, "unk_token")?;
            cfg.model_max_length = match v.get("model_max_length") {
                None | Some(Value::Null) => None,
                Some(Value::Number(n)) => {
                    n.as_u64().map(|x| Some(x as usize)).ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "{}: model_max_length must be a non-negative integer",
                            path.display()
                        ))
                    })?
                }
                Some(_) => {
                    return Err(Error::InvalidArgument(format!(
                        "{}: model_max_length must be an integer",
                        path.display()
                    )))
                }
            };
            cfg.chat_template = read_chat_template_value(v.get("chat_template"), &path)?;
            if let Some(Value::Array(list)) = v.get("additional_special_tokens") {
                for item in list {
                    if let Some(s) = item.as_str() {
                        cfg.extra_special_tokens.entry(s.to_string()).or_insert(0);
                    } else if let Some(s) = item.get("content").and_then(|c| c.as_str()) {
                        cfg.extra_special_tokens.entry(s.to_string()).or_insert(0);
                    }
                }
            }
        }

        // `special_tokens_map.json` overrides/extends the config file.
        let map_path = dir.join("special_tokens_map.json");
        if map_path.is_file() {
            let raw = std::fs::read_to_string(&map_path)
                .map_err(|e| Error::Io(format!("{}: {e}", map_path.display())))?;
            let v: Value = serde_json::from_str(&raw)
                .map_err(|e| Error::Serde(format!("{}: {e}", map_path.display())))?;
            if let Some(t) = token_field(&v, "bos_token")? {
                cfg.bos_token = Some(t);
            }
            if let Some(t) = token_field(&v, "eos_token")? {
                cfg.eos_token = Some(t);
            }
            if let Some(t) = token_field(&v, "pad_token")? {
                cfg.pad_token = Some(t);
            }
            if let Some(t) = token_field(&v, "unk_token")? {
                cfg.unk_token = Some(t);
            }
        }

        // A sibling `chat_template.jinja` wins only when the config did
        // not carry one (the HF loader's precedence).
        if cfg.chat_template.is_none() {
            let jinja = dir.join("chat_template.jinja");
            if jinja.is_file() {
                let raw = std::fs::read_to_string(&jinja)
                    .map_err(|e| Error::Io(format!("{}: {e}", jinja.display())))?;
                cfg.chat_template = Some(raw);
            }
        }

        // `added_tokens.json` (token -> id) — merge into the special map.
        let added_path = dir.join("added_tokens.json");
        if added_path.is_file() {
            let raw = std::fs::read_to_string(&added_path)
                .map_err(|e| Error::Io(format!("{}: {e}", added_path.display())))?;
            let v: Value = serde_json::from_str(&raw)
                .map_err(|e| Error::Serde(format!("{}: {e}", added_path.display())))?;
            if let Some(map) = v.as_object() {
                for (tok, id) in map {
                    if let Some(id) = id.as_i64() {
                        cfg.extra_special_tokens.entry(tok.clone()).or_insert(id);
                    }
                }
            }
        }
        Ok(cfg)
    }
}

/// `chat_template` may be a string or a list of `{name, template}` objects
/// (the HF "template variants" format). A list selects the first template
/// with no `name` (the default), else the first entry.
fn read_chat_template_value(v: Option<&Value>, path: &Path) -> Result<Option<String>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Array(list)) => {
            let mut first: Option<String> = None;
            for item in list {
                if let Some(t) = item.get("template").and_then(|t| t.as_str()) {
                    let name = item.get("name").and_then(|n| n.as_str());
                    if name == Some("default") || name.is_none() {
                        return Ok(Some(t.to_string()));
                    }
                    if first.is_none() {
                        first = Some(t.to_string());
                    }
                }
            }
            if first.is_none() {
                return Err(Error::InvalidArgument(format!(
                    "{}: chat_template array has no template strings",
                    path.display()
                )));
            }
            Ok(first)
        }
        Some(_) => Err(Error::InvalidArgument(format!(
            "{}: chat_template must be a string or a list of templates",
            path.display()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("t4-tokcfg-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn reads_strings_objects_and_jinja() {
        let d = tmp("strings");
        std::fs::write(
            d.join("tokenizer_config.json"),
            r#"{
              "bos_token": {"content": "<s>"},
              "eos_token": "</s>",
              "model_max_length": 4096,
              "additional_special_tokens": ["<|tool|>"]
            }"#,
        )
        .unwrap();
        std::fs::write(
            d.join("special_tokens_map.json"),
            r#"{"pad_token": {"content": "<pad>"}}"#,
        )
        .unwrap();
        std::fs::write(d.join("chat_template.jinja"), "{{ messages }}").unwrap();
        let c = TokenizerConfig::from_dir(&d).unwrap();
        assert_eq!(c.bos_token.as_deref(), Some("<s>"));
        assert_eq!(c.eos_token.as_deref(), Some("</s>"));
        assert_eq!(c.pad_token.as_deref(), Some("<pad>"));
        assert_eq!(c.model_max_length, Some(4096));
        assert!(c.extra_special_tokens.contains_key("<|tool|>"));
        assert_eq!(c.chat_template.as_deref(), Some("{{ messages }}"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn template_list_picks_the_default() {
        let v: Value = serde_json::json!([
            {"name": "tool_use", "template": "TOOL"},
            {"name": "default", "template": "DEFAULT"}
        ]);
        let p = std::path::Path::new("/tmp/x/tokenizer_config.json");
        assert_eq!(
            read_chat_template_value(Some(&v), p).unwrap().as_deref(),
            Some("DEFAULT")
        );
    }

    #[test]
    fn missing_dir_is_default() {
        let c = TokenizerConfig::from_dir(Path::new("/nonexistent-t4-tokcfg")).unwrap();
        assert!(c.bos_token.is_none() && c.chat_template.is_none());
    }
}
