//! Model-level export (Phase 11): a loaded [`CausalLM`] → a Hugging Face
//! directory or a **GGUF** file.
//!
//! Two doors, both round-trip-proven in the integration suite:
//!
//! * [`to_safetensors`] — writes `config.json` ([`ModelConfig::to_hf_json`],
//!   the inverse of the Phase 4 reader) + `model.safetensors` (the Phase 4
//!   writer). The output directory **reloads through
//!   `from_pretrained` bit-identically** — export is a checkpoint the
//!   loader itself understands.
//! * [`to_gguf`] — llama.cpp's container through [`t4_export::gguf`], with
//!   the **canonical llama.cpp tensor-name scheme** (`token_embd.weight`,
//!   `blk.N.attn_q.weight`, ...) and llama-family metadata keys
//!   (`general.architecture = "llama"`, `llama.context_length`, ...).
//!   T4's own reader parses the file back ([`gguf_name_to_hf`] reverses
//!   the name map) and the weights reload with **bit-identical logits**.
//!
//! Honest boundaries, stated by the code:
//!
//! * **GPT-2 → GGUF is refused** (`NotImplemented`): the gpt2-family
//!   GGUF tensor-name scheme is not one T4 has verified against
//!   llama.cpp, and an unverified mapping is a silently-wrong model —
//!   export GPT-2 to safetensors instead.
//! * **GGUF files carry no tokenizer**: llama.cpp additionally expects
//!   its GGML token-embedding table + tokenizer metadata inside the
//!   container; T4 writes the weight tensors and the architecture
//!   metadata only. That interop layer is future ecosystem work; the
//!   file itself is a valid GGUF v3 container that T4 reads back
//!   exactly.
//! * **LoRA/QLoRA-injected models are refused** (merge or reload first —
//!   an exporter must not silently drop the adapters it was handed).

use std::collections::BTreeMap;

use t4_core::{DType, Error, Result};
use t4_export::gguf::{GgufValue, GgufWriter};
use t4_export::safetensors::write_file;
use t4_tensor::Tensor;

use crate::model::LlamaCausalLM;
use crate::{Architecture, CausalLM, ModelConfig};

/// What one export wrote.
#[derive(Debug, Clone, PartialEq)]
pub struct ExportReport {
    /// The format used (informational — the path implies it too).
    pub format: ExportKind,
    /// Where the artifact went.
    pub path: String,
    /// Tensors written.
    pub tensors: usize,
    /// Total tensor bytes written (payload, sans alignment padding for
    /// GGUF / sans header for safetensors).
    pub tensor_bytes: usize,
    /// Total parameter elements written.
    pub parameters: usize,
    /// The metadata entries written (GGUF only; count for safetensors
    /// is the config.json fields).
    pub metadata_entries: usize,
}

/// The two implemented export kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportKind {
    /// A HF directory (`config.json` + `model.safetensors`).
    Safetensors,
    /// A llama.cpp GGUF v3 file.
    Gguf,
}

impl std::fmt::Display for ExportKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExportKind::Safetensors => write!(f, "safetensors"),
            ExportKind::Gguf => write!(f, "gguf"),
        }
    }
}

// ---------------------------------------------------------------------------
// safetensors directory
// ---------------------------------------------------------------------------

/// Export a model as a **Hugging Face directory**: `config.json` +
/// `model.safetensors` — a directory [`crate::from_pretrained`] reloads
/// bit-identically (weights are written in the F32 compute dtype).
///
/// With tied embeddings the `lm_head.weight` duplicate of
/// `model.embed_tokens.weight` is **omitted** — exactly the canonical HF
/// layout of tied checkpoints, and the form the loader accepts.
///
/// The model must be plain (no injected LoRA/QLoRA state — merge or
/// reload first).
pub fn to_safetensors(model: &CausalLM, dir: &str) -> Result<ExportReport> {
    if crate::qlora::uses_compact_quantized_base(model) {
        // A payload-only base has no dense weights to write; expand into a
        // temporary clone-free view by dequantizing through a mutable cast.
        // `CausalLM` is shared here, so require the caller to expand first.
        return Err(Error::InvalidArgument(
            "to_safetensors: the model is in payload-only QLoRA storage — call \
             t4_models::qlora::expand_quantized_base(&mut model) before exporting"
                .into(),
        ));
    }
    let cfg = model.config();
    reject_injected(model, "safetensors")?;
    std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("{dir}: {e}")))?;

    let mut tensors: Vec<(String, Tensor)> = Vec::new();
    let mut parameters = 0usize;
    let mut tensor_bytes = 0usize;
    for (name, w) in model.named_parameters() {
        if cfg.tie_word_embeddings && name == "lm_head.weight" {
            continue; // the tied duplicate is not stored, by HF convention
        }
        // Export is a host-side boundary: a device-resident model is
        // downloaded here (exactly once per tensor) before the dtype cast,
        // because `to_dtype` refuses to reinterpret device storage.
        let t = w.data().to_cpu()?.to_dtype(DType::F32)?;
        parameters += t.numel();
        tensor_bytes += t.numel() * 4;
        tensors.push((name, t));
    }
    let config = cfg.to_hf_json()?;
    let out = std::path::Path::new(dir);
    let cfg_path = out.join("config.json");
    std::fs::write(&cfg_path, &config)
        .map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
    let weights_path = out.join("model.safetensors");
    write_file(&weights_path.to_string_lossy(), &tensors, None)?;
    Ok(ExportReport {
        format: ExportKind::Safetensors,
        path: dir.to_string(),
        tensors: tensors.len(),
        tensor_bytes,
        parameters,
        metadata_entries: serde_json::from_str::<serde_json::Value>(&config)
            .map(|v| v.as_object().map(|o| o.len()).unwrap_or(0))
            .unwrap_or(0),
    })
}

/// Copy tokenizer artifacts from a source model directory into an exported
/// Hugging Face directory.
///
/// A fine-tuned checkpoint is not usable without its tokenizer, so the
/// export paths call this after [`to_safetensors`]. Missing source files
/// are skipped (a checkpoint may legitimately ship no tokenizer); an
/// unreadable or unwritable file is an error. Returns true when
/// `tokenizer.json` was copied.
pub fn copy_tokenizer(src_dir: &str, out_dir: &str) -> Result<bool> {
    const FILES: [&str; 5] = [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    ];
    let src = std::path::Path::new(src_dir);
    let out = std::path::Path::new(out_dir);
    std::fs::create_dir_all(out).map_err(|e| Error::Io(format!("{}: {e}", out.display())))?;
    let mut copied_tokenizer = false;
    for name in FILES {
        let from = src.join(name);
        if !from.is_file() {
            continue;
        }
        let to = out.join(name);
        std::fs::copy(&from, &to)
            .map_err(|e| Error::Io(format!("{} -> {}: {e}", from.display(), to.display())))?;
        copied_tokenizer |= name == "tokenizer.json";
    }
    Ok(copied_tokenizer)
}

// ---------------------------------------------------------------------------
// GGUF
// ---------------------------------------------------------------------------

/// The llama.cpp → HF tensor-name map (the canonical `llama` scheme).
/// Both directions: [`gguf_name_to_hf`] reverses the same table.
fn hf_name_to_gguf(hf: &str, cfg: &ModelConfig) -> Result<String> {
    let mapped = if hf == "model.embed_tokens.weight" {
        "token_embd.weight".to_string()
    } else if hf == "model.norm.weight" {
        "output_norm.weight".to_string()
    } else if hf == "lm_head.weight" {
        "output.weight".to_string()
    } else if let Some(rest) = hf.strip_prefix("model.layers.") {
        // rest: "{i}.self_attn.q_proj.weight" | "...mlp.gate_proj.weight" |
        //       "...input_layernorm.weight" | q/k/v biases
        let (idx, tail) = rest.split_once('.').unwrap_or((rest, ""));
        let tail_mapped = match tail {
            "self_attn.q_proj.weight" => "attn_q.weight",
            "self_attn.k_proj.weight" => "attn_k.weight",
            "self_attn.v_proj.weight" => "attn_v.weight",
            "self_attn.o_proj.weight" => "attn_output.weight",
            "self_attn.q_proj.bias" => "attn_q.bias",
            "self_attn.k_proj.bias" => "attn_k.bias",
            "self_attn.v_proj.bias" => "attn_v.bias",
            "mlp.gate_proj.weight" => "ffn_gate.weight",
            "mlp.up_proj.weight" => "ffn_up.weight",
            "mlp.down_proj.weight" => "ffn_down.weight",
            "input_layernorm.weight" => "attn_norm.weight",
            "post_attention_layernorm.weight" => "ffn_norm.weight",
            other => {
                return Err(Error::InvalidArgument(format!(
                    "gguf export: HF tensor '{other}' has no llama.cpp name mapping"
                )))
            }
        };
        format!("blk.{idx}.{tail_mapped}")
    } else {
        return Err(Error::InvalidArgument(format!(
            "gguf export: HF tensor '{hf}' has no llama.cpp name mapping"
        )));
    };
    let _ = cfg; // the map is config-independent; kept for signature clarity
    Ok(mapped)
}

/// Reverse of [`hf_name_to_gguf`] — the reader-side map used to bring a
/// GGUF file's tensors back onto HF names (returns `None` for names
/// outside the mapping, e.g. llama.cpp-only extras).
pub fn gguf_name_to_hf(gguf: &str) -> Option<String> {
    let mapped = match gguf {
        "token_embd.weight" => "model.embed_tokens.weight",
        "output_norm.weight" => "model.norm.weight",
        "output.weight" => "lm_head.weight",
        other => {
            let rest = other.strip_prefix("blk.")?;
            let (idx, tail) = rest.split_once('.')?;
            let hf_tail = match tail {
                "attn_q.weight" => "self_attn.q_proj.weight",
                "attn_k.weight" => "self_attn.k_proj.weight",
                "attn_v.weight" => "self_attn.v_proj.weight",
                "attn_output.weight" => "self_attn.o_proj.weight",
                "attn_q.bias" => "self_attn.q_proj.bias",
                "attn_k.bias" => "self_attn.k_proj.bias",
                "attn_v.bias" => "self_attn.v_proj.bias",
                "ffn_gate.weight" => "mlp.gate_proj.weight",
                "ffn_up.weight" => "mlp.up_proj.weight",
                "ffn_down.weight" => "mlp.down_proj.weight",
                "attn_norm.weight" => "input_layernorm.weight",
                "ffn_norm.weight" => "post_attention_layernorm.weight",
                _ => return None,
            };
            return Some(format!("model.layers.{idx}.{hf_tail}"));
        }
    };
    Some(mapped.to_string())
}

/// Export a model to **GGUF v3** with llama.cpp's canonical `llama`
/// tensor-name scheme and architecture metadata.
///
/// * Llama/Mistral/Qwen family only — GPT-2 is refused with the honest
///   reason (its GGUF scheme is unverified here; use [`to_safetensors`]).
/// * Tensors are written as F32 (F16 with `f16: true`, halving the
///   payload).
/// * The container's round trip is exact: reading the file back with
///   `t4_export::gguf::read_file` + [`gguf_name_to_hf`] +
///   `LlamaCausalLM::from_weights` reproduces the model's logits
///   bit-identically (F32) — proven in `tests/integration/export.rs`.
/// * The file carries **no tokenizer** (see the module docs: llama.cpp's
///   token-embedding interop is future work).
pub fn to_gguf(model: &CausalLM, path: &str, name: &str, f16: bool) -> Result<ExportReport> {
    if crate::qlora::uses_compact_quantized_base(model) {
        return Err(Error::InvalidArgument(
            "to_gguf: the model is in payload-only QLoRA storage — call \
             t4_models::qlora::expand_quantized_base(&mut model) before exporting"
                .into(),
        ));
    }

    let cfg = model.config();
    reject_injected(model, "gguf")?;
    match cfg.architecture {
        Architecture::Llama | Architecture::Mistral | Architecture::Qwen => {}
        Architecture::Gpt => {
            return Err(Error::NotImplemented(
                "gguf export of the GPT-2 family: llama.cpp's gpt2 tensor-name scheme is not \
                 verified against a reference here, and an unverified name map is a silently \
                 wrong model — export GPT-2 with to_safetensors instead"
                    .into(),
            ))
        }
        Architecture::Gemma => unreachable!("gemma is refused at config load"),
    }
    let dtype = if f16 { DType::F16 } else { DType::F32 };

    let mut w = GgufWriter::new();
    // ---- llama.cpp metadata vocabulary (the llama architecture) ----
    w.add_metadata("general.architecture", GgufValue::Str("llama".into()))?;
    w.add_metadata("general.name", GgufValue::Str(name.to_string()))?;
    w.add_metadata(
        "general.version",
        GgufValue::Str(env!("CARGO_PKG_VERSION").into()),
    )?;
    w.add_metadata(
        "general.file_type",
        GgufValue::U32(if f16 { 1 } else { 0 }), // MOSTLY_F16 / ALL_F32
    )?;
    w.add_metadata(
        "llama.context_length",
        GgufValue::U32(cfg.max_position_embeddings as u32),
    )?;
    w.add_metadata(
        "llama.embedding_length",
        GgufValue::U32(cfg.hidden_size as u32),
    )?;
    w.add_metadata(
        "llama.block_count",
        GgufValue::U32(cfg.num_hidden_layers as u32),
    )?;
    w.add_metadata(
        "llama.feed_forward_length",
        GgufValue::U32(cfg.intermediate_size as u32),
    )?;
    w.add_metadata(
        "llama.attention.head_count",
        GgufValue::U32(cfg.num_attention_heads as u32),
    )?;
    w.add_metadata(
        "llama.attention.head_count_kv",
        GgufValue::U32(cfg.kv_heads() as u32),
    )?;
    w.add_metadata(
        "llama.attention.key_length",
        GgufValue::U32(cfg.head_dim() as u32),
    )?;
    w.add_metadata(
        "llama.attention.layer_norm_rms_epsilon",
        GgufValue::F32(cfg.rms_norm_eps as f32),
    )?;
    if cfg.rope_theta.is_some() {
        // RoPE family: llama.cpp wants the rotating dimension count.
        w.add_metadata(
            "llama.rope.dimension_count",
            GgufValue::U32(cfg.head_dim() as u32),
        )?;
    }
    w.add_metadata("llama.vocab_size", GgufValue::U32(cfg.vocab_size as u32))?;

    // ---- tensors under llama.cpp names ----
    let mut parameters = 0usize;
    let mut tensor_bytes = 0usize;
    for (hf_name, var) in model.named_parameters() {
        if cfg.tie_word_embeddings && hf_name == "lm_head.weight" {
            continue; // tied: one copy, under the embedding's name
        }
        let gguf_name = hf_name_to_gguf(&hf_name, cfg)?;
        let t = var.data().to_cpu()?.to_dtype(dtype)?;
        parameters += t.numel();
        tensor_bytes += t.numel() * dtype.size_bytes();
        w.add_tensor(&gguf_name, &t)?;
    }
    let metadata_entries = w.metadata_len();
    w.write_file(path)?;
    Ok(ExportReport {
        format: ExportKind::Gguf,
        path: path.to_string(),
        tensors: w.tensor_count(),
        tensor_bytes,
        parameters,
        metadata_entries,
    })
}

// ---------------------------------------------------------------------------
// Reload path (GGUF → model) — the round-trip door
// ---------------------------------------------------------------------------

/// Load a GGUF file written by [`to_gguf`] (or any GGUF carrying the
/// llama.cpp llama name scheme): reads the tensors, maps names back to
/// HF form, and builds a [`CausalLM`] through the same strict loader the
/// safetensors path uses. Requires the config fields the exporter writes
/// (`llama.*` metadata keys — they are exactly the Phase 4 reader's
/// vocabulary).
pub fn from_gguf(path: &str) -> Result<CausalLM> {
    let f = t4_export::gguf::read_file(path)?;
    // Rebuild a ModelConfig from the llama.* metadata.
    let get_u32 = |key: &str| -> Result<u32> {
        match f.metadata.get(key) {
            Some(GgufValue::U32(v)) => Ok(*v),
            Some(other) => Err(Error::InvalidArgument(format!(
                "gguf: metadata '{key}' should be u32, got {other:?}"
            ))),
            None => Err(Error::InvalidArgument(format!(
                "gguf: missing metadata '{key}' (written by t4's exporter)"
            ))),
        }
    };
    let get_f32 = |key: &str| -> Result<f32> {
        match f.metadata.get(key) {
            Some(GgufValue::F32(v)) => Ok(*v),
            Some(other) => Err(Error::InvalidArgument(format!(
                "gguf: metadata '{key}' should be f32, got {other:?}"
            ))),
            None => Err(Error::InvalidArgument(format!(
                "gguf: missing metadata '{key}' (written by t4's exporter)"
            ))),
        }
    };
    let max_pos = get_u32("llama.context_length")? as usize;
    let hidden = get_u32("llama.embedding_length")? as usize;
    let layers = get_u32("llama.block_count")? as usize;
    let inter = get_u32("llama.feed_forward_length")? as usize;
    let heads = get_u32("llama.attention.head_count")? as usize;
    let kv = get_u32("llama.attention.head_count_kv")? as usize;
    let head_dim = get_u32("llama.attention.key_length")? as usize;
    let eps = get_f32("llama.attention.layer_norm_rms_epsilon")? as f64;
    let vocab = get_u32("llama.vocab_size")? as usize;
    if hidden != head_dim * heads {
        return Err(Error::InvalidArgument(format!(
            "gguf: embedding_length {hidden} != key_length {head_dim} * head_count {heads}"
        )));
    }
    let cfg = ModelConfig {
        architecture: Architecture::Llama, // the exporter's canonical scheme
        hidden_size: hidden,
        num_hidden_layers: layers,
        num_attention_heads: heads,
        num_key_value_heads: if kv == heads { None } else { Some(kv) },
        intermediate_size: inter,
        vocab_size: vocab,
        max_position_embeddings: max_pos,
        rms_norm_eps: eps,
        rope_theta: if f.metadata.contains_key("llama.rope.dimension_count") {
            Some(10_000.0) // RoPE on; theta is not stored by llama.cpp's keys
        } else {
            None
        },
        head_dim_override: if head_dim != hidden / heads {
            Some(head_dim)
        } else {
            None
        },
        // The exporter omits the tied lm_head duplicate; treat output.weight's
        // presence as the tie marker exactly like safetensors does.
        tie_word_embeddings: !f.tensors.iter().any(|(n, _)| n == "output.weight"),
        sliding_window: None, // not exported by the llama scheme keys
        layer_norm_eps: None,
    };
    crate::validate_config(&cfg)?;

    let mut weights: BTreeMap<String, Tensor> = BTreeMap::new();
    for (gguf_name, t) in f.tensors {
        let hf_name = gguf_name_to_hf(&gguf_name).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "gguf: tensor '{gguf_name}' is not in the llama.cpp llama name scheme this \
                 loader maps (written by t4's exporter)"
            ))
        })?;
        weights.insert(hf_name, t);
    }
    // F16 payloads widen on load through from_weights' dtype conversion.
    Ok(CausalLM::Llama(LlamaCausalLM::from_weights(
        &cfg,
        &weights,
        DType::F32,
    )?))
}

// ---------------------------------------------------------------------------
// guards
// ---------------------------------------------------------------------------

/// A model carrying injected adapters must not be exported silently
/// without them — refuse and name the fix.
fn reject_injected(model: &CausalLM, format: &str) -> Result<()> {
    if model.has_lora() || model.has_qlora() {
        return Err(Error::InvalidArgument(format!(
            "export to {format}: the model still carries LoRA/QLoRA adapters — \
             merge them first (merge_lora / merge_qlora) or reload the base, otherwise the \
             exported file would silently drop the trained deltas"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_config() -> ModelConfig {
        ModelConfig {
            architecture: Architecture::Llama,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            intermediate_size: 32,
            vocab_size: 64,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-6,
            rope_theta: Some(10_000.0),
            head_dim_override: None,
            tie_word_embeddings: false,
            sliding_window: None,
            layer_norm_eps: None,
        }
    }

    #[test]
    fn name_map_round_trips() {
        let cfg = toy_config();
        for hf in [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.3.self_attn.k_proj.bias",
            "model.layers.1.mlp.gate_proj.weight",
            "model.layers.2.input_layernorm.weight",
        ] {
            let g = hf_name_to_gguf(hf, &cfg).unwrap();
            assert_eq!(gguf_name_to_hf(&g).as_deref(), Some(hf), "{g}");
        }
        // The canonical llama.cpp names are the exact expected forms.
        assert_eq!(
            hf_name_to_gguf("model.layers.0.self_attn.q_proj.weight", &cfg).unwrap(),
            "blk.0.attn_q.weight"
        );
        assert_eq!(
            hf_name_to_gguf("model.embed_tokens.weight", &cfg).unwrap(),
            "token_embd.weight"
        );
        // Unknown names error loudly.
        assert!(hf_name_to_gguf("transformer.h.0.attn.c_attn.weight", &cfg).is_err());
        assert_eq!(gguf_name_to_hf("blk.0.attn_rotary_emb.inv_freq"), None);
    }

    #[test]
    fn gguf_export_report_shape() {
        let m = crate::model::LlamaCausalLM::new(&toy_config(), 1, DType::F32).unwrap();
        let model = CausalLM::Llama(m);
        let dir = std::env::temp_dir().join(format!("t4-export-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        let r = to_gguf(&model, path.to_str().unwrap(), "toy", false).unwrap();
        assert_eq!(r.format, ExportKind::Gguf);
        assert!(r.tensors >= 21);
        assert!(r.parameters > 0);
        assert!(r.metadata_entries >= 10);
        assert!(path.exists());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn injected_model_is_refused() {
        let m = crate::model::LlamaCausalLM::new(&toy_config(), 1, DType::F32).unwrap();
        let mut model = CausalLM::Llama(m.clone());
        crate::lora::enable_lora(
            &mut model,
            &crate::lora::LoraConfig {
                rank: 2,
                alpha: 4.0,
                target_modules: vec![],
                seed: 1,
                dropout: 0.0,
            },
        )
        .unwrap();
        let dir = std::env::temp_dir().join(format!("t4-export-inj-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let e = to_safetensors(&model, dir.to_str().unwrap())
            .unwrap_err()
            .to_string();
        assert!(e.contains("merge") && e.contains("adapters"), "{e}");
        let path = dir.join("x.gguf");
        let e = to_gguf(&model, path.to_str().unwrap(), "x", false)
            .unwrap_err()
            .to_string();
        assert!(e.contains("adapters"), "{e}");
    }
}
