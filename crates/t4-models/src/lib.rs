//! `t4-models` — decoder-only transformer architectures, end to end.
//!
//! - Phase 3: the differentiable Llama-family [`TransformerBlock`]
//!   (RMSNorm + RoPE + GQA attention + SwiGLU, forward **and** backward,
//!   gradient-checked).
//! - Phase 4 (this crate's first headline): the full causal models —
//!   [`model::LlamaCausalLM`] (Llama/Mistral/Qwen, Qwen q/k/v biases
//!   included) and [`gpt::GptCausalLM`] (GPT-2 style: learned positions,
//!   LayerNorm, gelu_new MLP) — loaded from a local Hugging Face directory:
//!   `config.json` parsing ([`ModelConfig::from_hf_json`]), safetensors
//!   weight reading with HF-name mapping and shard-index support
//!   ([`from_pretrained`]), and ByteLevel-BPE tokenizer interop
//!   ([`tokenizer::Tokenizer`]).
//! - Phase 6 (this crate's second headline): [`lora`] — LoRA injection
//!   into every linear layer of both families (`enable_lora`), the
//!   adapter-only training surface (`lora_parameters`), adapter
//!   serialization/reload (`save_lora_adapter` / `load_lora_adapter`)
//!   and merging with weight-equivalence checks (`merge_lora`).
//!
//! Only architectures that actually run end-to-end are advertised by
//! [`supported_architectures()`]; anything else (Gemma's embedding scaling,
//! Qwen3's QK-norm, remote repo downloads) is an explicit honest error.
//! See `ROADMAP.md` for the phase boundaries.

pub mod block;
pub mod chat_template;
pub mod config;
pub mod demo;
pub mod export;
pub mod gpt;
pub mod hub;
pub mod loading;
pub mod lora;
pub mod model;
pub mod qlora;
pub mod tokenizer;
pub mod tokenizer_config;
pub mod vlm;

pub use block::TransformerBlock;
pub use chat_template::{ChatMessage, ChatTemplate, TemplateSpecialTokens};
pub use config::HF_ARCHS;
pub use export::{
    copy_tokenizer, from_gguf, gguf_name_to_hf, to_gguf, to_safetensors, ExportKind, ExportReport,
};
pub use gpt::{GptBlock, GptCausalLM};
pub use hub::{
    default_cache_root, looks_like_repo_id, repo_dir_name, resolve_repo, resolve_repo_in_cache,
};
pub use loading::{
    from_pretrained_dir, gpt_expected_names, llama_expected_names, load_safetensors_weights,
};
pub use lora::{
    enable_lora, load_lora_adapter, merge_lora, save_lora_adapter, LoraAdapter, LoraConfig,
    LoraInjection, MergeReport, WeightOrientation, ADAPTER_CONFIG_FILE, ADAPTER_MODEL_FILE,
};
pub use model::{CausalLM, LlamaCausalLM};
pub use qlora::{
    compact_quantized_base, enable_qlora, expand_quantized_base, load_qlora_adapter, merge_qlora,
    quantize_base, save_qlora_adapter, uses_compact_quantized_base, QloraConfig, QloraInjection,
    QuantConfig, QUANT_CONFIG_FILE,
};
pub use t4_autograd::linear_4bit;
pub use tokenizer::{TokenizedChat, Tokenizer, IGNORE_INDEX};
pub use tokenizer_config::TokenizerConfig;
pub use vlm::{
    causal_lm_loss_after_prefix, load_image_file, patchify, vlm_config_file, VisionBlock,
    VisionConfig, VisionEncoder, Vlm,
};

use serde::{Deserialize, Serialize};

use t4_core::{Error, Result};

/// Decoder-only architecture families T4 targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Architecture {
    Gpt,
    Llama,
    Qwen,
    Mistral,
    Gemma,
}

/// Provisional transformer block layout. Field names follow the HF
/// `config.json` vocabulary where the two schemas overlap; the HF reader is
/// [`ModelConfig::from_hf_json`] (in [`config`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub architecture: Architecture,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    /// RoPE theta (`rope_theta`); None = no RoPE (GPT-style learned
    /// positions).
    pub rope_theta: Option<f64>,
    /// Explicit HF `head_dim` override (Qwen2.5-style configs); when set it
    /// must satisfy `num_attention_heads * head_dim == hidden_size`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim_override: Option<usize>,
    /// HF `tie_word_embeddings`: `lm_head` shares `embed_tokens`. When true,
    /// checkpoints legitimately omit `lm_head.weight`.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// HF `sliding_window` (Mistral). Attention stays causal for sequences
    /// up to this many tokens; longer sequences error honestly (the SWA
    /// kernel is Phase 8). `None` = full attention (Llama/Qwen).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_window: Option<usize>,
    /// GPT-family `layer_norm_epsilon` (Llama-family uses `rms_norm_eps`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_norm_eps: Option<f64>,
}

impl ModelConfig {
    /// Parse from a JSON string (T4's provisional schema; the HF
    /// `config.json` reader is [`Self::from_hf_json`]).
    pub fn from_json(json: &str) -> Result<ModelConfig> {
        serde_json::from_str(json).map_err(|e| Error::Serde(format!("model config: {e}")))
    }

    /// Attention head dim: the HF `head_dim` override when present, else
    /// `hidden_size / num_attention_heads`.
    pub fn head_dim(&self) -> usize {
        self.head_dim_override
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Effective KV-head count (GQA-aware).
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }
}

/// Load a local Hugging Face model directory (Phase 4): `config.json` +
/// safetensors weights (+ optional shard index, + optional `tokenizer.json`
/// via [`CausalLM::tokenizer`]).
///
/// **Phase 11**: an `"org/name"`-style id resolves against the local
/// HF hub cache (populated once by `huggingface-cli download`) — see
/// [`hub`]. T4 itself never downloads over the network; a repo that is
/// not cached is an explicit, actionable error.
pub fn from_pretrained(path: &str) -> Result<CausalLM> {
    if hub::looks_like_repo_id(path) && !std::path::Path::new(path).exists() {
        let snapshot = hub::resolve_repo(path)?;
        let dir = snapshot.to_str().ok_or_else(|| {
            Error::Io(format!(
                "hub snapshot path is not UTF-8: {}",
                snapshot.display()
            ))
        })?;
        return loading::from_pretrained_dir(dir);
    }
    loading::from_pretrained_dir(path)
}

/// Architectures that actually work end-to-end **today** (Phase 4:
/// full-model load + forward validated against an independent reference
/// implementation — see `tests/integration/model_loading.rs`).
///
/// - **GPT-2** (learned positions, LayerNorm, gelu_new MLP)
/// - **Llama** / **Mistral** / **Qwen** (RoPE + GQA + SwiGLU; Qwen q/k/v
///   attention biases included; Mistral limited to its sliding window —
///   the SWA kernel itself is Phase 8)
///
/// Notably absent: **Gemma** (needs embedding scaling + softcapping —
/// honest error in [`config`]), Qwen3 (QK-norm). T4 only advertises what
/// runs.
pub fn supported_architectures() -> Vec<Architecture> {
    vec![
        Architecture::Gpt,
        Architecture::Llama,
        Architecture::Mistral,
        Architecture::Qwen,
    ]
}

/// Validate that a config is internally consistent (used by model
/// construction, already exercised by tests).
pub fn validate_config(cfg: &ModelConfig) -> Result<()> {
    if cfg.num_attention_heads == 0 || !cfg.hidden_size.is_multiple_of(cfg.num_attention_heads) {
        return Err(Error::InvalidArgument(format!(
            "hidden_size {} not divisible by num_attention_heads {}",
            cfg.hidden_size, cfg.num_attention_heads
        )));
    }
    if let Some(kv) = cfg.num_key_value_heads {
        if kv == 0 || !cfg.num_attention_heads.is_multiple_of(kv) {
            return Err(Error::InvalidArgument(format!(
                "num_attention_heads {} not divisible by num_key_value_heads {kv}",
                cfg.num_attention_heads
            )));
        }
    }
    if let Some(hd) = cfg.head_dim_override {
        if hd == 0 || cfg.num_attention_heads * hd != cfg.hidden_size {
            return Err(Error::InvalidArgument(format!(
                "head_dim {hd} inconsistent: num_attention_heads {} * head_dim != hidden_size {}",
                cfg.num_attention_heads, cfg.hidden_size
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN_PROVISIONAL: &str = r#"{
        "architecture": "qwen",
        "hidden_size": 1536,
        "num_hidden_layers": 28,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "intermediate_size": 8960,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0
    }"#;

    #[test]
    fn parses_qwen_provisional_schema() {
        let cfg = ModelConfig::from_json(QWEN_PROVISIONAL).unwrap();
        assert_eq!(cfg.architecture, Architecture::Qwen);
        assert_eq!(cfg.hidden_size, 1536);
        assert_eq!(cfg.num_hidden_layers, 28);
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.kv_heads(), 2); // GQA
        validate_config(&cfg).unwrap();
    }

    #[test]
    fn llama_minimal_schema() {
        let json = r#"{
            "architecture": "llama",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "intermediate_size": 11008,
            "vocab_size": 32000,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5
        }"#;
        let cfg = ModelConfig::from_json(json).unwrap();
        assert_eq!(cfg.architecture, Architecture::Llama);
        assert_eq!(cfg.rope_theta, None);
        assert_eq!(cfg.kv_heads(), 32); // MHA
    }

    #[test]
    fn bad_configs_error() {
        let bad = r#"{"architecture": "gpt", "hidden_size": 100, "num_hidden_layers": 2,
            "num_attention_heads": 7, "intermediate_size": 8, "vocab_size": 10,
            "max_position_embeddings": 16, "rms_norm_eps": 1e-6}"#;
        assert!(ModelConfig::from_json(bad).is_ok());
        assert!(validate_config(&ModelConfig::from_json(bad).unwrap()).is_err());
        let garbage = "{not json";
        assert!(ModelConfig::from_json(garbage).is_err());
    }

    #[test]
    fn remote_repo_id_resolves_against_the_local_cache() {
        // No cache in the dev sandbox: the error names the command that
        // populates it (the cache lookup itself is tested in hub.rs against
        // a real on-disk layout).
        let err = from_pretrained("Qwen/Qwen2.5-1.5B-Instruct").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("not implemented"), "{msg}");
        assert!(
            msg.contains("huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct"),
            "{msg}"
        );
        assert!(msg.contains("local HF cache"), "{msg}");
    }

    #[test]
    fn advertised_architectures_run_end_to_end() {
        // The list is exactly the four validated by the Phase 4 acceptance
        // test (tests/integration/model_loading.rs); Gemma is deliberately
        // absent (see config.rs for the honest reason).
        assert_eq!(
            supported_architectures(),
            vec![
                Architecture::Gpt,
                Architecture::Llama,
                Architecture::Mistral,
                Architecture::Qwen,
            ]
        );
        // ...and every one of them is loadable+runnable per the integration
        // suite, not just listed.
    }
}
