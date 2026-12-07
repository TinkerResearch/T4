//! Hugging Face `config.json` parsing (Phase 4).
//!
//! [`ModelConfig::from_hf_json`] reads the config format actual HF
//! checkpoints ship: `model_type`/`architectures` detection plus the
//! per-family field vocabulary. Everything unsupported is an explicit,
//! named error — never a silent misinterpretation.
//!
//! Supported today (exactly the entries of
//! [`crate::supported_architectures`]):
//!
//! | `model_type` | family | notes |
//! | --- | --- | --- |
//! | `llama` | Llama | RoPE/GQA/SwiGLU |
//! | `mistral` | Mistral | + `sliding_window` (honored as a seq-length limit) |
//! | `qwen2` | Qwen | q/k/v biases, `tie_word_embeddings` |
//! | `gpt2` | GPT-2 | learned positions, LayerNorm, `gelu_new` |
//!
//! Explicitly rejected (with reasons in the error text): `gemma`/`gemma2`
//! (embeddings are scaled by `sqrt(hidden)` and Gemma-2 softcaps logits —
//! a Gemma-specific forward, not a config tweak), `qwen3` (QK-norm),
//! `qwen` (Qwen-1), and GPT-2 configs with non-default attention flags.

use serde_json::Value;

use crate::{Architecture, ModelConfig};
use t4_core::{Error, Result};

/// The HF `architectures[0]` values T4 recognizes (fallback detection
/// when `model_type` is absent).
pub const HF_ARCHS: &[(&str, &str)] = &[
    ("LlamaForCausalLM", "llama"),
    ("MistralForCausalLM", "mistral"),
    ("Qwen2ForCausalLM", "qwen2"),
    ("GPT2LMHeadModel", "gpt2"),
];

// --- typed field helpers (clear errors, no serde derive over Option soup) ---

fn opt_usize(v: &Value, key: &str) -> Result<Option<usize>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n.as_u64().map(|x| Some(x as usize)).ok_or_else(|| {
            Error::InvalidArgument(format!("hf config: `{key}` is not an unsigned integer"))
        }),
        Some(_) => Err(Error::InvalidArgument(format!(
            "hf config: `{key}` is not a number"
        ))),
    }
}

fn opt_f64(v: &Value, key: &str) -> Result<Option<f64>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_f64()
            .map(Some)
            .ok_or_else(|| Error::InvalidArgument(format!("hf config: `{key}` is not a float"))),
        Some(_) => Err(Error::InvalidArgument(format!(
            "hf config: `{key}` is not a number"
        ))),
    }
}

fn opt_bool(v: &Value, key: &str) -> Result<Option<bool>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(Error::InvalidArgument(format!(
            "hf config: `{key}` is not a boolean"
        ))),
    }
}

fn opt_string(v: &Value, key: &str) -> Result<Option<String>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(Error::InvalidArgument(format!(
            "hf config: `{key}` is not a string"
        ))),
    }
}

fn req_usize(v: &Value, key: &str, family: &str) -> Result<usize> {
    opt_usize(v, key)?
        .ok_or_else(|| Error::InvalidArgument(format!("hf config: missing `{key}` ({family})")))
}

impl ModelConfig {
    /// Parse an HF `config.json` string into a validated [`ModelConfig`].
    pub fn from_hf_json(json: &str) -> Result<ModelConfig> {
        let v: Value =
            serde_json::from_str(json).map_err(|e| Error::Serde(format!("hf config.json: {e}")))?;
        if !v.is_object() {
            return Err(Error::InvalidArgument(
                "hf config: top-level JSON must be an object".into(),
            ));
        }
        let model_type = opt_string(&v, "model_type")?;
        let family = match model_type.as_deref() {
            Some(t) => t.to_string(),
            None => {
                // Fall back to architectures[0] ("LlamaForCausalLM", ...).
                let archs = v
                    .get("architectures")
                    .and_then(|a| a.as_array())
                    .and_then(|a| a.first())
                    .and_then(|a| a.as_str())
                    .map(|s| s.to_string())
                    .ok_or_else(|| {
                        Error::InvalidArgument(
                            "hf config: neither `model_type` nor `architectures[0]` present — \
                             cannot detect the architecture family"
                                .into(),
                        )
                    })?;
                let mut matched: Option<String> = None;
                for (class, t) in HF_ARCHS {
                    if class.eq_ignore_ascii_case(&archs) {
                        matched = Some(t.to_string());
                        break;
                    }
                }
                if let Some(t) = matched {
                    t
                } else {
                    return Err(Error::InvalidArgument(format!(
                        "hf config: architectures[0] = '{archs}' is not one T4 runs \
                         (recognized: {HF_ARCHS:?})"
                    )));
                }
            }
        };

        let cfg = match family.as_str() {
            "llama" | "mistral" | "qwen2" => llama_family(&v, &family)?,
            "gpt2" => gpt2(&v)?,
            "gemma" | "gemma2" | "gemma3" => {
                return Err(Error::NotImplemented(
                    "gemma checkpoints need embedding scaling (x sqrt(hidden)) and \
                     (Gemma-2+) logit/attention softcapping — a Gemma-specific forward, \
                     not part of the Phase 4 Llama-family path; tracked with the \
                     post-v0.1 architecture work"
                        .into(),
                ));
            }
            "qwen3" => {
                return Err(Error::NotImplemented(
                    "qwen3 blocks add QK-norm on top of the qwen2 layout; T4's current \
                     attention path would silently compute them wrong, so it refuses"
                        .into(),
                ));
            }
            other => {
                return Err(Error::InvalidArgument(format!(
                    "hf config: model_type '{other}' is not an architecture T4 runs"
                )));
            }
        };
        crate::validate_config(&cfg)?;
        Ok(cfg)
    }

    /// Serialize back to the HF `config.json` vocabulary (Phase 11: the
    /// export half of the Phase 4 reader — a directory written with
    /// [`crate::export::to_safetensors`] reloads through [`Self::from_hf_json`]
    /// unchanged).
    ///
    /// Optional fields are emitted only when set (matching what HF files
    /// actually carry); GPT-2 maps onto its `n_embd` vocabulary.
    pub fn to_hf_json(&self) -> Result<String> {
        let mut v = serde_json::Map::new();
        match self.architecture {
            Architecture::Llama | Architecture::Mistral | Architecture::Qwen => {
                let (model_type, class) = match self.architecture {
                    Architecture::Llama => ("llama", "LlamaForCausalLM"),
                    Architecture::Mistral => ("mistral", "MistralForCausalLM"),
                    _ => ("qwen2", "Qwen2ForCausalLM"),
                };
                v.insert("architectures".into(), serde_json::json!([class]));
                v.insert("model_type".into(), serde_json::json!(model_type));
                v.insert("hidden_size".into(), serde_json::json!(self.hidden_size));
                v.insert(
                    "num_hidden_layers".into(),
                    serde_json::json!(self.num_hidden_layers),
                );
                v.insert(
                    "num_attention_heads".into(),
                    serde_json::json!(self.num_attention_heads),
                );
                if let Some(kv) = self.num_key_value_heads {
                    v.insert("num_key_value_heads".into(), serde_json::json!(kv));
                }
                v.insert(
                    "intermediate_size".into(),
                    serde_json::json!(self.intermediate_size),
                );
                v.insert("vocab_size".into(), serde_json::json!(self.vocab_size));
                v.insert(
                    "max_position_embeddings".into(),
                    serde_json::json!(self.max_position_embeddings),
                );
                v.insert("rms_norm_eps".into(), serde_json::json!(self.rms_norm_eps));
                if let Some(t) = self.rope_theta {
                    v.insert("rope_theta".into(), serde_json::json!(t));
                }
                if let Some(hd) = self.head_dim_override {
                    v.insert("head_dim".into(), serde_json::json!(hd));
                }
                if self.tie_word_embeddings {
                    v.insert("tie_word_embeddings".into(), serde_json::json!(true));
                }
                if let Some(w) = self.sliding_window {
                    v.insert("sliding_window".into(), serde_json::json!(w));
                }
            }
            Architecture::Gpt => {
                v.insert(
                    "architectures".into(),
                    serde_json::json!(["GPT2LMHeadModel"]),
                );
                v.insert("model_type".into(), serde_json::json!("gpt2"));
                v.insert("activation_function".into(), serde_json::json!("gelu_new"));
                v.insert("n_embd".into(), serde_json::json!(self.hidden_size));
                v.insert("n_layer".into(), serde_json::json!(self.num_hidden_layers));
                v.insert("n_head".into(), serde_json::json!(self.num_attention_heads));
                // n_inner is optional in GPT-2 configs (default 4*n_embd), but
                // the exporter always states it so the reload is exact.
                v.insert("n_inner".into(), serde_json::json!(self.intermediate_size));
                v.insert("vocab_size".into(), serde_json::json!(self.vocab_size));
                v.insert(
                    "n_positions".into(),
                    serde_json::json!(self.max_position_embeddings),
                );
                if let Some(eps) = self.layer_norm_eps {
                    v.insert("layer_norm_epsilon".into(), serde_json::json!(eps));
                }
            }
            Architecture::Gemma => {
                return Err(Error::NotImplemented(
                    "gemma configs are refused on load and never exported".into(),
                ));
            }
        }
        serde_json::to_string_pretty(&serde_json::Value::Object(v))
            .map_err(|e| Error::Serde(format!("hf config serialization: {e}")))
    }
}

/// Llama / Mistral / Qwen2 (the "Llama-family" HF field vocabulary).
fn llama_family(v: &Value, family: &str) -> Result<ModelConfig> {
    let arch = match family {
        "llama" => Architecture::Llama,
        "mistral" => Architecture::Mistral,
        "qwen2" => Architecture::Qwen,
        _ => unreachable!(),
    };
    let hidden = req_usize(v, "hidden_size", family)?;
    let layers = req_usize(v, "num_hidden_layers", family)?;
    let heads = req_usize(v, "num_attention_heads", family)?;
    let inter = req_usize(v, "intermediate_size", family)?;
    let vocab = req_usize(v, "vocab_size", family)?;
    let max_pos = opt_usize(v, "max_position_embeddings")?.ok_or_else(|| {
        Error::InvalidArgument(format!(
            "hf config: missing `max_position_embeddings` ({family})"
        ))
    })?;
    Ok(ModelConfig {
        architecture: arch,
        hidden_size: hidden,
        num_hidden_layers: layers,
        num_attention_heads: heads,
        num_key_value_heads: opt_usize(v, "num_key_value_heads")?,
        intermediate_size: inter,
        vocab_size: vocab,
        max_position_embeddings: max_pos,
        rms_norm_eps: opt_f64(v, "rms_norm_eps")?.unwrap_or(1e-6),
        rope_theta: opt_f64(v, "rope_theta")?,
        head_dim_override: opt_usize(v, "head_dim")?,
        tie_word_embeddings: opt_bool(v, "tie_word_embeddings")?.unwrap_or(false),
        sliding_window: opt_usize(v, "sliding_window")?,
        layer_norm_eps: None,
    })
}

/// GPT-2 (`n_embd`-style vocabulary; tied embeddings are the default).
fn gpt2(v: &Value) -> Result<ModelConfig> {
    let act = opt_string(v, "activation_function")?.unwrap_or_else(|| "gelu_new".into());
    match act.as_str() {
        "gelu_new" | "gelu_pytorch_tanh" => {} // the tanh approximation — same formula
        "gelu" => {
            return Err(Error::NotImplemented(
                "gpt2 config `activation_function: gelu` (exact erf) is not implemented; \
                 T4's gelu_new is the tanh approximation GPT-2 ships by default"
                    .into(),
            ));
        }
        other => {
            return Err(Error::InvalidArgument(format!(
                "gpt2 config: activation_function '{other}' is not supported"
            )));
        }
    }
    if opt_bool(v, "scale_attn_weights")? == Some(false) {
        return Err(Error::NotImplemented(
            "gpt2 config `scale_attn_weights: false` disables the 1/sqrt(d) scaling — \
             T4's attention path always scales"
                .into(),
        ));
    }
    if opt_bool(v, "scale_attn_by_inverse_layer_idx")? == Some(true)
        || opt_bool(v, "reorder_and_upcast_attn")? == Some(true)
    {
        return Err(Error::NotImplemented(
            "gpt2 config attention flag (scale_attn_by_inverse_layer_idx / \
             reorder_and_upcast_attn) is a GPT-2 training-stability variant T4 does \
             not implement"
                .into(),
        ));
    }
    let n_embd = req_usize(v, "n_embd", "gpt2")?;
    let n_inner = opt_usize(v, "n_inner")?.unwrap_or(4 * n_embd);
    Ok(ModelConfig {
        architecture: Architecture::Gpt,
        hidden_size: n_embd,
        num_hidden_layers: req_usize(v, "n_layer", "gpt2")?,
        num_attention_heads: req_usize(v, "n_head", "gpt2")?,
        num_key_value_heads: None, // GPT-2 is plain MHA
        intermediate_size: n_inner,
        vocab_size: req_usize(v, "vocab_size", "gpt2")?,
        max_position_embeddings: req_usize(v, "n_positions", "gpt2")?,
        rms_norm_eps: 0.0, // unused by the GPT path
        rope_theta: None,  // learned positions
        head_dim_override: None,
        tie_word_embeddings: true, // GPT-2 ties lm_head to wte
        sliding_window: None,
        layer_norm_eps: opt_f64(v, "layer_norm_epsilon")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate_config;

    /// Qwen2.5-0.5B-Instruct-shaped config (field-for-field the HF layout).
    const QWEN2: &str = r#"{
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 896,
        "intermediate_size": 4864,
        "max_position_embeddings": 32768,
        "model_type": "qwen2",
        "num_attention_heads": 14,
        "num_hidden_layers": 24,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "sliding_window": 32768,
        "tie_word_embeddings": true,
        "vocab_size": 151936
    }"#;

    /// Llama-3.2-1B-shaped config.
    const LLAMA: &str = r#"{
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "max_position_embeddings": 131072,
        "model_type": "llama",
        "num_attention_heads": 32,
        "num_hidden_layers": 16,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_theta": 500000.0,
        "tie_word_embeddings": true,
        "vocab_size": 128256
    }"#;

    /// Mistral-7B-v0.1-shaped config (sliding window, untied).
    const MISTRAL: &str = r#"{
        "architectures": ["MistralForCausalLM"],
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "max_position_embeddings": 32768,
        "model_type": "mistral",
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_theta": 10000.0,
        "sliding_window": 4096,
        "vocab_size": 32000
    }"#;

    /// GPT-2-shaped config.
    const GPT2: &str = r#"{
        "activation_function": "gelu_new",
        "architectures": ["GPT2LMHeadModel"],
        "layer_norm_epsilon": 1e-05,
        "model_type": "gpt2",
        "n_embd": 768,
        "n_head": 12,
        "n_layer": 12,
        "n_positions": 1024,
        "vocab_size": 50257
    }"#;

    #[test]
    fn to_hf_json_round_trips_every_family() {
        for json in [QWEN2, LLAMA, MISTRAL, GPT2] {
            let cfg = ModelConfig::from_hf_json(json).unwrap();
            let out = cfg.to_hf_json().unwrap();
            let back = ModelConfig::from_hf_json(&out).unwrap();
            assert_eq!(cfg, back, "export→reload must preserve the config");
        }
        // Explicitly-absent optionals stay absent (GPT-2 rope, Llama kv heads).
        let llama_json = r#"{"model_type": "llama", "hidden_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 16,
            "vocab_size": 128, "max_position_embeddings": 256, "rms_norm_eps": 1e-5}"#;
        let cfg = ModelConfig::from_hf_json(llama_json).unwrap();
        assert_eq!(cfg.num_key_value_heads, None);
        let back = ModelConfig::from_hf_json(&cfg.to_hf_json().unwrap()).unwrap();
        assert_eq!(cfg, back);
    }

    #[test]
    fn parses_qwen2_config() {
        let cfg = ModelConfig::from_hf_json(QWEN2).unwrap();
        assert_eq!(cfg.architecture, Architecture::Qwen);
        assert_eq!(cfg.hidden_size, 896);
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.num_attention_heads, 14);
        assert_eq!(cfg.num_key_value_heads, Some(2));
        assert_eq!(cfg.intermediate_size, 4864);
        assert_eq!(cfg.vocab_size, 151936);
        assert_eq!(cfg.max_position_embeddings, 32768);
        assert_eq!(cfg.rms_norm_eps, 1e-6);
        assert_eq!(cfg.rope_theta, Some(1e6));
        assert!(cfg.tie_word_embeddings);
        assert_eq!(cfg.sliding_window, Some(32768));
        assert_eq!(cfg.head_dim(), 64); // 896 / 14, no explicit override
        validate_config(&cfg).unwrap();
    }

    #[test]
    fn parses_llama_config() {
        let cfg = ModelConfig::from_hf_json(LLAMA).unwrap();
        assert_eq!(cfg.architecture, Architecture::Llama);
        assert_eq!(cfg.kv_heads(), 8);
        assert!(cfg.tie_word_embeddings);
        assert_eq!(cfg.rope_theta, Some(500_000.0));
        assert_eq!(cfg.head_dim(), 64); // 2048 / 32
        validate_config(&cfg).unwrap();
    }

    #[test]
    fn parses_mistral_config_with_window() {
        let cfg = ModelConfig::from_hf_json(MISTRAL).unwrap();
        assert_eq!(cfg.architecture, Architecture::Mistral);
        assert!(!cfg.tie_word_embeddings); // default false
        assert_eq!(cfg.sliding_window, Some(4096));
        validate_config(&cfg).unwrap();
    }

    #[test]
    fn parses_gpt2_config() {
        let cfg = ModelConfig::from_hf_json(GPT2).unwrap();
        assert_eq!(cfg.architecture, Architecture::Gpt);
        assert_eq!(cfg.hidden_size, 768);
        assert_eq!(cfg.num_hidden_layers, 12);
        assert_eq!(cfg.num_attention_heads, 12);
        assert_eq!(cfg.intermediate_size, 3072); // 4 * n_embd default
        assert_eq!(cfg.vocab_size, 50257);
        assert_eq!(cfg.max_position_embeddings, 1024);
        assert_eq!(cfg.rope_theta, None); // learned positions
        assert_eq!(cfg.layer_norm_eps, Some(1e-5));
        assert!(cfg.tie_word_embeddings); // GPT-2 ties
        validate_config(&cfg).unwrap();
    }

    #[test]
    fn qwen_head_dim_override_validated() {
        let json = r#"{
            "model_type": "qwen2", "hidden_size": 1536, "num_hidden_layers": 2,
            "num_attention_heads": 12, "num_key_value_heads": 2, "intermediate_size": 8,
            "vocab_size": 10, "max_position_embeddings": 16, "head_dim": 128
        }"#;
        let cfg = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(cfg.head_dim_override, Some(128));
        assert_eq!(cfg.head_dim(), 128); // 12 * 128 == 1536
        validate_config(&cfg).unwrap();

        // Inconsistent override (12 * 64 != 1536... it is ==; make it wrong):
        let bad = r#"{
            "model_type": "qwen2", "hidden_size": 1536, "num_hidden_layers": 2,
            "num_attention_heads": 12, "num_key_value_heads": 2, "intermediate_size": 8,
            "vocab_size": 10, "max_position_embeddings": 16, "head_dim": 129
        }"#;
        assert!(ModelConfig::from_hf_json(bad).is_err()); // 12 * 129 != 1536
    }

    #[test]
    fn architectures_fallback_detects_family() {
        // Old-style config without model_type but with architectures[0].
        let json = r#"{
            "architectures": ["Qwen2ForCausalLM"],
            "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
            "intermediate_size": 8, "vocab_size": 32, "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6
        }"#;
        let cfg = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(cfg.architecture, Architecture::Qwen);
    }

    #[test]
    fn gemma_is_refused_with_reason() {
        let json = r#"{"model_type": "gemma", "hidden_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "intermediate_size": 8, "vocab_size": 32,
            "max_position_embeddings": 64}"#;
        let err = ModelConfig::from_hf_json(json).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("not implemented"));
        assert!(msg.contains("embedding scaling"));
    }

    #[test]
    fn qwen3_is_refused_with_reason() {
        let json = r#"{"model_type": "qwen3", "hidden_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "intermediate_size": 8, "vocab_size": 32,
            "max_position_embeddings": 64}"#;
        let err = ModelConfig::from_hf_json(json).unwrap_err();
        assert!(err.to_string().contains("QK-norm"));
    }

    #[test]
    fn exotic_gpt2_flags_refused() {
        for flag_json in [
            r#"{"model_type": "gpt2", "n_embd": 16, "n_layer": 1, "n_head": 2,
                "n_positions": 8, "vocab_size": 32, "activation_function": "relu"}"#,
            r#"{"model_type": "gpt2", "n_embd": 16, "n_layer": 1, "n_head": 2,
                "n_positions": 8, "vocab_size": 32, "scale_attn_weights": false}"#,
            r#"{"model_type": "gpt2", "n_embd": 16, "n_layer": 1, "n_head": 2,
                "n_positions": 8, "vocab_size": 32,
                "scale_attn_by_inverse_layer_idx": true}"#,
        ] {
            assert!(
                ModelConfig::from_hf_json(flag_json).is_err(),
                "should refuse: {flag_json}"
            );
        }
    }

    #[test]
    fn missing_fields_and_garbage_error() {
        let missing = r#"{"model_type": "llama", "hidden_size": 16}"#;
        let err = ModelConfig::from_hf_json(missing).unwrap_err();
        assert!(err.to_string().contains("num_hidden_layers"));
        assert!(ModelConfig::from_hf_json("{nope").is_err());
        assert!(ModelConfig::from_hf_json("[1,2]").is_err());
        // Neither model_type nor architectures.
        assert!(ModelConfig::from_hf_json(r#"{"hidden_size": 16}"#).is_err());
        // Unknown class value.
        assert!(ModelConfig::from_hf_json(r#"{"architectures": ["BertForMaskedLM"]}"#).is_err());
    }
}
