//! Checkpoint loading (Phase 4): HF weight-name mapping over safetensors.
//!
//! [`load_safetensors_weights`] handles the file side (single file or the
//! sharded `model.safetensors.index.json` layout); the per-family
//! `from_weights` constructors then map HF names onto model fields with
//! strict shape/dtype validation — a wrong or missing tensor is a named
//! error, never a silent default.
//!
//! Known non-persistent buffers (`self_attn.rotary_emb.inv_freq`, shipped
//! by some Llama conversions) are ignored explicitly; *anything else*
//! unexpected in the file fails the load, because an unread weight is a
//! wrong model.

use std::collections::BTreeMap;

use t4_autograd::Var;
use t4_core::{DType, Error, Result};
use t4_export::safetensors::read_file;
use t4_tensor::Tensor;

use crate::gpt::GptCausalLM;
use crate::model::LlamaCausalLM;
use crate::{Architecture, CausalLM, ModelConfig};

/// Names the loader ignores on purpose (with reasons).
const IGNORED_BUFFERS: &[&str] = &["self_attn.rotary_emb.inv_freq"];

// ---------------------------------------------------------------------------
// File side
// ---------------------------------------------------------------------------

/// Read a model directory's weights: `model.safetensors`, or the sharded
/// layout via `model.safetensors.index.json` (each shard read once, all
/// `weight_map` entries must resolve).
pub fn load_safetensors_weights(dir: &str) -> Result<BTreeMap<String, Tensor>> {
    let root = std::path::Path::new(dir);
    let single = root.join("model.safetensors");
    let index = root.join("model.safetensors.index.json");
    if single.exists() {
        let f = read_file(&single.to_string_lossy())?;
        return Ok(f.tensors.into_iter().collect());
    }
    if index.exists() {
        let raw = std::fs::read_to_string(&index)
            .map_err(|e| Error::Io(format!("{}: {e}", index.display())))?;
        let v: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| Error::Serde(format!("shard index: {e}")))?;
        let map = v
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| Error::InvalidArgument("shard index: no `weight_map` object".into()))?;
        // shard file → names, in file order for deterministic error text.
        let mut shards: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (name, file) in map {
            let file = file
                .as_str()
                .ok_or_else(|| Error::Serde("shard index: non-string shard name".into()))?;
            shards
                .entry(file.to_string())
                .or_default()
                .push(name.clone());
        }
        let mut out: BTreeMap<String, Tensor> = BTreeMap::new();
        for file in shards.keys() {
            let path = root.join(file);
            let path = path.to_string_lossy().into_owned();
            let f = read_file(&path)?;
            for (n, t) in f.tensors {
                out.insert(n, t);
            }
        }
        // every weight_map entry must have resolved to a tensor
        for (file, names) in &shards {
            for n in names {
                if !out.contains_key(n) {
                    return Err(Error::InvalidArgument(format!(
                        "shard index promises '{n}' in {file}, but the shard does not contain it"
                    )));
                }
            }
        }
        return Ok(out);
    }
    Err(Error::Io(format!(
        "{dir}: neither model.safetensors nor model.safetensors.index.json found"
    )))
}

// ---------------------------------------------------------------------------
// Name maps
// ---------------------------------------------------------------------------

/// The HF tensor names a Llama-family checkpoint must contain (optional
/// `lm_head.weight` aside — tied models omit it; q/k/v biases are optional
/// per family: Qwen ships them, Llama/Mistral do not).
pub fn llama_expected_names(cfg: &ModelConfig) -> Vec<String> {
    let mut names = vec!["model.embed_tokens.weight".to_string()];
    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{i}.");
        for n in [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
        ] {
            names.push(format!("{p}{n}"));
        }
    }
    names.push("model.norm.weight".to_string());
    if !cfg.tie_word_embeddings {
        names.push("lm_head.weight".to_string());
    }
    names
}

/// The HF tensor names a GPT-2 checkpoint must contain (in the
/// `transformer.`-prefixed form; the bare form is also accepted on load —
/// both variants exist in the wild).
pub fn gpt_expected_names(cfg: &ModelConfig) -> Vec<String> {
    let mut names = vec![
        "transformer.wte.weight".to_string(),
        "transformer.wpe.weight".to_string(),
    ];
    for i in 0..cfg.num_hidden_layers {
        let p = format!("transformer.h.{i}.");
        for n in [
            "ln_1.weight",
            "ln_1.bias",
            "attn.c_attn.weight",
            "attn.c_attn.bias",
            "attn.c_proj.weight",
            "attn.c_proj.bias",
            "ln_2.weight",
            "ln_2.bias",
            "mlp.c_fc.weight",
            "mlp.c_fc.bias",
            "mlp.c_proj.weight",
            "mlp.c_proj.bias",
        ] {
            names.push(format!("{p}{n}"));
        }
    }
    for n in ["transformer.ln_f.weight", "transformer.ln_f.bias"] {
        names.push(n.to_string());
    }
    // lm_head.weight: GPT-2 ties it to wte; present only in some exports.
    names
}

// ---------------------------------------------------------------------------
// Take/validate helpers
// ---------------------------------------------------------------------------

/// Remove `name` from the map (trying the given candidate names in order)
/// and validate shape; convert to the model dtype.
fn take(
    weights: &mut BTreeMap<String, Tensor>,
    candidates: &[&str],
    shape: &[usize],
    dtype: DType,
    what: &str,
) -> Result<Var> {
    let mut found: Option<Tensor> = None;
    for c in candidates {
        if let Some(t) = weights.remove(*c) {
            found = Some(t);
            break;
        }
    }
    let t = found.ok_or_else(|| {
        Error::InvalidArgument(format!(
            "checkpoint is missing {what} (looked for {})",
            candidates.join(" / ")
        ))
    })?;
    check_shape(&t, shape, what)?;
    let t = if t.dtype() == dtype {
        t
    } else {
        t.to_dtype(dtype)?
    };
    Ok(Var::from_tensor(t, true))
}

fn check_shape(t: &Tensor, want: &[usize], what: &str) -> Result<()> {
    if t.dims() != want {
        return Err(Error::ShapeMismatch {
            expected: want.to_vec(),
            actual: t.dims().to_vec(),
            context: format!("checkpoint tensor '{what}'"),
        });
    }
    Ok(())
}

/// Fail if the map still holds tensors T4 does not know (bar the
/// explicitly ignored buffers).
fn reject_leftovers(weights: &BTreeMap<String, Tensor>, family: &str) -> Result<()> {
    let leftovers: Vec<String> = weights
        .keys()
        .filter(|k| !IGNORED_BUFFERS.iter().any(|b| k.contains(b)))
        .cloned()
        .collect();
    if !leftovers.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "checkpoint contains tensors {family} does not use (wrong model dir?): {}",
            leftovers.join(", ")
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// from_pretrained
// ---------------------------------------------------------------------------

/// Load a model directory: `config.json` + safetensors → a [`CausalLM`].
/// Compute dtype is F32 (CPU math is f64-widened internally; BF16/F16
/// checkpoints convert up on load).
pub fn from_pretrained_dir(dir: &str) -> Result<CausalLM> {
    let cfg_path = std::path::Path::new(dir).join("config.json");
    let json = std::fs::read_to_string(&cfg_path)
        .map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
    let cfg = ModelConfig::from_hf_json(&json)?;
    let weights = load_safetensors_weights(dir)?;
    match cfg.architecture {
        Architecture::Gpt => Ok(CausalLM::Gpt(GptCausalLM::from_weights(
            &cfg,
            &weights,
            DType::F32,
        )?)),
        Architecture::Llama | Architecture::Mistral | Architecture::Qwen => Ok(CausalLM::Llama(
            LlamaCausalLM::from_weights(&cfg, &weights, DType::F32)?,
        )),
        Architecture::Gemma => unreachable!("config parser rejects gemma before loading"),
    }
}

// ---------------------------------------------------------------------------
// Llama-family construction from loaded tensors
// ---------------------------------------------------------------------------

impl LlamaCausalLM {
    /// Build from a checkpoint map (HF names; see [`llama_expected_names`]).
    /// `dtype` is the compute dtype — weights are converted if needed.
    pub fn from_weights(
        config: &ModelConfig,
        weights: &BTreeMap<String, Tensor>,
        dtype: DType,
    ) -> Result<LlamaCausalLM> {
        crate::validate_config(config)?;
        if config.architecture == Architecture::Gpt {
            return Err(Error::InvalidArgument(
                "LlamaCausalLM::from_weights: config is GPT-2 family".into(),
            ));
        }
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "from_weights requires a float compute dtype".into(),
            });
        }
        let hidden = config.hidden_size;
        let heads = config.num_attention_heads;
        let kv = config.kv_heads();
        let hd = config.head_dim();
        let mut w = weights.clone();

        let embed = take(
            &mut w,
            &["model.embed_tokens.weight"],
            &[config.vocab_size, hidden],
            dtype,
            "model.embed_tokens.weight",
        )?;

        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("model.layers.{i}.");
            let get = |w: &mut BTreeMap<String, Tensor>, n: &str, shape: &[usize]| -> Result<Var> {
                take(w, &[n], shape, dtype, n)
            };
            let wq = get(
                &mut w,
                &format!("{p}self_attn.q_proj.weight"),
                &[heads * hd, hidden],
            )?;
            let wk = get(
                &mut w,
                &format!("{p}self_attn.k_proj.weight"),
                &[kv * hd, hidden],
            )?;
            let wv = get(
                &mut w,
                &format!("{p}self_attn.v_proj.weight"),
                &[kv * hd, hidden],
            )?;
            let wo = get(
                &mut w,
                &format!("{p}self_attn.o_proj.weight"),
                &[hidden, heads * hd],
            )?;
            // q/k/v biases are optional per-file (Qwen ships them; Llama and
            // Mistral do not). o_proj never has one in this family.
            let q_bias = w
                .remove(&format!("{p}self_attn.q_proj.bias"))
                .map(|t| -> Result<Var> {
                    check_shape(&t, &[heads * hd], "self_attn.q_proj.bias")?;
                    Ok(Var::from_tensor(
                        if t.dtype() == dtype {
                            t
                        } else {
                            t.to_dtype(dtype)?
                        },
                        true,
                    ))
                })
                .transpose()?;
            let k_bias = w
                .remove(&format!("{p}self_attn.k_proj.bias"))
                .map(|t| -> Result<Var> {
                    check_shape(&t, &[kv * hd], "self_attn.k_proj.bias")?;
                    Ok(Var::from_tensor(
                        if t.dtype() == dtype {
                            t
                        } else {
                            t.to_dtype(dtype)?
                        },
                        true,
                    ))
                })
                .transpose()?;
            let v_bias = w
                .remove(&format!("{p}self_attn.v_proj.bias"))
                .map(|t| -> Result<Var> {
                    check_shape(&t, &[kv * hd], "self_attn.v_proj.bias")?;
                    Ok(Var::from_tensor(
                        if t.dtype() == dtype {
                            t
                        } else {
                            t.to_dtype(dtype)?
                        },
                        true,
                    ))
                })
                .transpose()?;
            if w.contains_key(&format!("{p}self_attn.o_proj.bias")) {
                return Err(Error::InvalidArgument(format!(
                    "{p}self_attn.o_proj.bias present: no supported Llama-family model \
                     ships an output-projection bias"
                )));
            }
            let w_gate = get(
                &mut w,
                &format!("{p}mlp.gate_proj.weight"),
                &[config.intermediate_size, hidden],
            )?;
            let w_up = get(
                &mut w,
                &format!("{p}mlp.up_proj.weight"),
                &[config.intermediate_size, hidden],
            )?;
            let w_down = get(
                &mut w,
                &format!("{p}mlp.down_proj.weight"),
                &[hidden, config.intermediate_size],
            )?;
            let attn_norm = get(&mut w, &format!("{p}input_layernorm.weight"), &[hidden])?;
            let ffn_norm = get(
                &mut w,
                &format!("{p}post_attention_layernorm.weight"),
                &[hidden],
            )?;
            blocks.push(crate::block::TransformerBlock {
                cfg: config.clone(),
                wq,
                wk,
                wv,
                wo,
                q_bias,
                k_bias,
                v_bias,
                w_gate,
                w_up,
                w_down,
                attn_norm,
                ffn_norm,
                lora: Vec::new(),
                qlora: Vec::new(),
                qlora_dq: Vec::new(),
                qlora_payload_only: false,
                qlora_dq_folded: false,
                gradient_checkpointing: false,
            });
        }

        let norm = take(
            &mut w,
            &["model.norm.weight"],
            &[hidden],
            dtype,
            "model.norm.weight",
        )?;

        // LM head: tie_word_embeddings follows HF semantics — when tied, the
        // head is the embedding node and a file copy (some exports ship one)
        // must agree with it numerically, else the checkpoint is lying.
        let lm_head = match w.remove("lm_head.weight") {
            Some(t) => {
                check_shape(&t, &[config.vocab_size, hidden], "lm_head.weight")?;
                let t = if t.dtype() == dtype {
                    t
                } else {
                    t.to_dtype(dtype)?
                };
                if config.tie_word_embeddings {
                    let emb_vals = embed.data().to_f64s();
                    let head_vals = t.to_f64s();
                    let mismatch = emb_vals
                        .iter()
                        .zip(head_vals.iter())
                        .any(|(a, b)| (a - b).abs() > 1e-3 * (1.0 + a.abs()));
                    if mismatch {
                        return Err(Error::InvalidArgument(
                            "checkpoint ships lm_head.weight that differs from \
                             model.embed_tokens.weight although tie_word_embeddings is true"
                                .into(),
                        ));
                    }
                    embed.clone() // ties: gradients merge
                } else {
                    Var::from_tensor(t, true)
                }
            }
            None => {
                if config.tie_word_embeddings {
                    embed.clone() // shares the node: gradients merge
                } else {
                    return Err(Error::InvalidArgument(
                        "checkpoint is missing lm_head.weight and tie_word_embeddings is \
                         false — untied models must ship the head"
                            .into(),
                    ));
                }
            }
        };

        reject_leftovers(&w, "Llama-family")?;
        Ok(LlamaCausalLM {
            cfg: config.clone(),
            embed_tokens: embed,
            blocks,
            norm,
            lm_head,
        })
    }
}

// ---------------------------------------------------------------------------
// GPT-2 construction from loaded tensors
// ---------------------------------------------------------------------------

impl GptCausalLM {
    /// Build from a checkpoint map. Accepts both the `transformer.`-prefixed
    /// GPT-2 names and the bare ones (`wte.weight`, `h.0.ln_1.weight`, ...)
    /// — both variants exist in real exports.
    pub fn from_weights(
        config: &ModelConfig,
        weights: &BTreeMap<String, Tensor>,
        dtype: DType,
    ) -> Result<GptCausalLM> {
        crate::validate_config(config)?;
        if config.architecture != Architecture::Gpt {
            return Err(Error::InvalidArgument(
                "GptCausalLM::from_weights: config is not the GPT-2 family".into(),
            ));
        }
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "from_weights requires a float compute dtype".into(),
            });
        }
        // Normalize: strip the optional "transformer." prefix.
        let mut w: BTreeMap<String, Tensor> = BTreeMap::new();
        for (k, v) in weights {
            let key = k
                .strip_prefix("transformer.")
                .map(|s| s.to_string())
                .unwrap_or_else(|| k.clone());
            if w.insert(key, v.clone()).is_some() {
                return Err(Error::InvalidArgument(format!(
                    "checkpoint has duplicate tensor after prefix normalization: {k}"
                )));
            }
        }

        let d = config.hidden_size;
        let inter = config.intermediate_size;
        let take1 = |w: &mut BTreeMap<String, Tensor>, n: &str, shape: &[usize]| -> Result<Var> {
            take(w, &[n], shape, dtype, n)
        };

        let wte = take1(&mut w, "wte.weight", &[config.vocab_size, d])?;
        let wpe = take1(&mut w, "wpe.weight", &[config.max_position_embeddings, d])?;

        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("h.{i}.");
            let ln_1_w = take1(&mut w, &format!("{p}ln_1.weight"), &[d])?;
            let ln_1_b = take1(&mut w, &format!("{p}ln_1.bias"), &[d])?;
            let c_attn_w = take1(&mut w, &format!("{p}attn.c_attn.weight"), &[d, 3 * d])?;
            let c_attn_b = take1(&mut w, &format!("{p}attn.c_attn.bias"), &[3 * d])?;
            let c_proj_w = take1(&mut w, &format!("{p}attn.c_proj.weight"), &[d, d])?;
            let c_proj_b = take1(&mut w, &format!("{p}attn.c_proj.bias"), &[d])?;
            let ln_2_w = take1(&mut w, &format!("{p}ln_2.weight"), &[d])?;
            let ln_2_b = take1(&mut w, &format!("{p}ln_2.bias"), &[d])?;
            let c_fc_w = take1(&mut w, &format!("{p}mlp.c_fc.weight"), &[d, inter])?;
            let c_fc_b = take1(&mut w, &format!("{p}mlp.c_fc.bias"), &[inter])?;
            let mlp_c_proj_w = take1(&mut w, &format!("{p}mlp.c_proj.weight"), &[inter, d])?;
            let mlp_c_proj_b = take1(&mut w, &format!("{p}mlp.c_proj.bias"), &[d])?;
            blocks.push(crate::gpt::GptBlock {
                cfg: config.clone(),
                ln_1_w,
                ln_1_b,
                c_attn_w,
                c_attn_b,
                c_proj_w,
                c_proj_b,
                ln_2_w,
                ln_2_b,
                c_fc_w,
                c_fc_b,
                mlp_c_proj_w,
                mlp_c_proj_b,
                lora: Vec::new(),
                qlora: Vec::new(),
                qlora_dq: Vec::new(),
                qlora_payload_only: false,
                qlora_dq_folded: false,
                gradient_checkpointing: false,
            });
        }

        let ln_f_w = take1(&mut w, "ln_f.weight", &[d])?;
        let ln_f_b = take1(&mut w, "ln_f.bias", &[d])?;

        // LM head: same tie semantics as the Llama family (see above).
        let lm_head = match w.remove("lm_head.weight") {
            Some(t) => {
                check_shape(&t, &[config.vocab_size, d], "lm_head.weight")?;
                let t = if t.dtype() == dtype {
                    t
                } else {
                    t.to_dtype(dtype)?
                };
                if config.tie_word_embeddings {
                    let wte_vals = wte.data().to_f64s();
                    let head_vals = t.to_f64s();
                    let mismatch = wte_vals
                        .iter()
                        .zip(head_vals.iter())
                        .any(|(a, b)| (a - b).abs() > 1e-3 * (1.0 + a.abs()));
                    if mismatch {
                        return Err(Error::InvalidArgument(
                            "checkpoint ships lm_head.weight that differs from \
                             wte.weight although tie_word_embeddings is true"
                                .into(),
                        ));
                    }
                    wte.clone() // ties: gradients merge into wte
                } else {
                    Var::from_tensor(t, true)
                }
            }
            None => {
                if config.tie_word_embeddings {
                    wte.clone() // GPT-2 ties; gradients merge into wte
                } else {
                    return Err(Error::InvalidArgument(
                        "checkpoint is missing lm_head.weight and tie_word_embeddings is \
                         false — untied models must ship the head"
                            .into(),
                    ));
                }
            }
        };

        reject_leftovers(&w, "GPT-2")?;
        Ok(GptCausalLM {
            cfg: config.clone(),
            wte: wte.clone(),
            wpe,
            blocks,
            ln_f_w,
            ln_f_b,
            lm_head,
        })
    }
}

// ---------------------------------------------------------------------------
// Tests: mapping correctness, error taxonomy, dtype conversion
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Architecture, ModelConfig};
    use t4_core::Shape;

    /// A minimal llama-family weight map generator (deterministic values).
    fn llama_weights(cfg: &ModelConfig, with_bias: bool, tied: bool) -> BTreeMap<String, Tensor> {
        let mut m: BTreeMap<String, Tensor> = BTreeMap::new();
        let put = |m: &mut BTreeMap<String, Tensor>, name: String, dims: Vec<usize>| {
            let n: usize = dims.iter().product();
            let vals: Vec<f64> = (0..n).map(|i| (i % 17) as f64 * 0.1).collect();
            m.insert(
                name,
                Tensor::from_f64s(vals, Shape::new(dims).unwrap(), DType::F32).unwrap(),
            );
        };
        put(
            &mut m,
            "model.embed_tokens.weight".into(),
            vec![cfg.vocab_size, cfg.hidden_size],
        );
        let (h, kv, hd) = (cfg.num_attention_heads, cfg.kv_heads(), cfg.head_dim());
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}.");
            for (n, dims) in [
                (
                    format!("{p}self_attn.q_proj.weight"),
                    vec![h * hd, cfg.hidden_size],
                ),
                (
                    format!("{p}self_attn.k_proj.weight"),
                    vec![kv * hd, cfg.hidden_size],
                ),
                (
                    format!("{p}self_attn.v_proj.weight"),
                    vec![kv * hd, cfg.hidden_size],
                ),
                (
                    format!("{p}self_attn.o_proj.weight"),
                    vec![cfg.hidden_size, h * hd],
                ),
                (
                    format!("{p}mlp.gate_proj.weight"),
                    vec![cfg.intermediate_size, cfg.hidden_size],
                ),
                (
                    format!("{p}mlp.up_proj.weight"),
                    vec![cfg.intermediate_size, cfg.hidden_size],
                ),
                (
                    format!("{p}mlp.down_proj.weight"),
                    vec![cfg.hidden_size, cfg.intermediate_size],
                ),
                (format!("{p}input_layernorm.weight"), vec![cfg.hidden_size]),
                (
                    format!("{p}post_attention_layernorm.weight"),
                    vec![cfg.hidden_size],
                ),
            ] {
                put(&mut m, n, dims);
            }
            if with_bias {
                put(&mut m, format!("{p}self_attn.q_proj.bias"), vec![h * hd]);
                put(&mut m, format!("{p}self_attn.k_proj.bias"), vec![kv * hd]);
                put(&mut m, format!("{p}self_attn.v_proj.bias"), vec![kv * hd]);
            }
        }
        put(&mut m, "model.norm.weight".into(), vec![cfg.hidden_size]);
        if !tied {
            put(
                &mut m,
                "lm_head.weight".into(),
                vec![cfg.vocab_size, cfg.hidden_size],
            );
        }
        m
    }

    fn qwen_toy_cfg() -> ModelConfig {
        ModelConfig {
            architecture: Architecture::Qwen,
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
            tie_word_embeddings: true,
            sliding_window: None,
            layer_norm_eps: None,
        }
    }

    #[test]
    fn llama_expected_names_shape() {
        let names = llama_expected_names(&qwen_toy_cfg());
        assert!(names.contains(&"model.layers.1.mlp.up_proj.weight".to_string()));
        assert_eq!(names.len(), 1 + 2 * 9 + 1); // tied: no lm_head
        let mut untied = qwen_toy_cfg();
        untied.tie_word_embeddings = false;
        assert!(llama_expected_names(&untied).contains(&"lm_head.weight".to_string()));
        assert_eq!(gpt_expected_names(&gpt2_toy_cfg()).len(), 2 + 2 * 12 + 2);
    }

    fn gpt2_toy_cfg() -> ModelConfig {
        ModelConfig {
            architecture: Architecture::Gpt,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: None,
            intermediate_size: 64,
            vocab_size: 64,
            max_position_embeddings: 32,
            rms_norm_eps: 0.0,
            rope_theta: None,
            head_dim_override: None,
            tie_word_embeddings: true,
            sliding_window: None,
            layer_norm_eps: Some(1e-5),
        }
    }

    #[test]
    fn loads_tied_qwen_with_biases_and_runs() {
        let cfg = qwen_toy_cfg();
        let w = llama_weights(&cfg, true, true);
        let m = LlamaCausalLM::from_weights(&cfg, &w, DType::F64).unwrap();
        assert!(m.blocks[0].q_bias.is_some());
        assert!(m.blocks[1].k_bias.is_some());
        // tied: lm_head shares the embed node → set_data observable
        m.lm_head
            .set_data(Tensor::zeros(Shape::new(vec![64, 16]).unwrap(), DType::F64).unwrap())
            .unwrap();
        assert!(m.embed_tokens.data().to_f64s().iter().all(|&v| v == 0.0));

        // forward works on the loaded (now zeroed!) model — shape only
        let ids = Tensor::from_f64s(
            vec![1.0, 2.0, 3.0, 4.0],
            Shape::new(vec![1, 4]).unwrap(),
            DType::I64,
        )
        .unwrap();
        let y = m.forward(&ids).unwrap();
        assert_eq!(y.dims(), vec![1, 4, 64]);
    }

    #[test]
    fn loads_untied_llama_without_biases() {
        let mut cfg = qwen_toy_cfg();
        cfg.architecture = Architecture::Llama;
        cfg.tie_word_embeddings = false;
        let w = llama_weights(&cfg, false, false);
        let m = LlamaCausalLM::from_weights(&cfg, &w, DType::F32).unwrap();
        assert!(m.blocks[0].q_bias.is_none());
        // F32 checkpoint stayed F32
        assert_eq!(m.embed_tokens.dtype(), DType::F32);
        // runs
        let ids = Tensor::from_f64s(
            vec![0.0, 5.0, 9.0],
            Shape::new(vec![1, 3]).unwrap(),
            DType::I64,
        )
        .unwrap();
        assert_eq!(m.forward(&ids).unwrap().dims(), vec![1, 3, 64]);
    }

    #[test]
    fn dtype_conversion_f16_bf16() {
        // F16 checkpoint values convert to the F64 compute dtype.
        let cfg = qwen_toy_cfg();
        let mut w = llama_weights(&cfg, false, true);
        let t = w.get("model.norm.weight").unwrap().clone();
        let t16 = t.to_dtype(DType::F16).unwrap();
        w.insert("model.norm.weight".into(), t16);
        let m = LlamaCausalLM::from_weights(&cfg, &w, DType::F64).unwrap();
        assert_eq!(m.norm.dtype(), DType::F64);
    }

    #[test]
    fn missing_tensor_is_a_named_error() {
        let cfg = qwen_toy_cfg();
        let mut w = llama_weights(&cfg, false, true);
        w.remove("model.layers.1.mlp.up_proj.weight").unwrap();
        let err = LlamaCausalLM::from_weights(&cfg, &w, DType::F32).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("missing"), "{msg}");
        assert!(msg.contains("model.layers.1.mlp.up_proj.weight"), "{msg}");
    }

    #[test]
    fn missing_lm_head_when_untied_errors() {
        let mut cfg = qwen_toy_cfg();
        cfg.tie_word_embeddings = false;
        let w = llama_weights(&cfg, false, true); // tied-style: no lm_head
        let err = LlamaCausalLM::from_weights(&cfg, &w, DType::F32).unwrap_err();
        assert!(err.to_string().contains("lm_head.weight"));
    }

    #[test]
    fn shape_mismatch_and_unknown_tensor_error() {
        let cfg = qwen_toy_cfg();
        let mut w = llama_weights(&cfg, false, true);
        // wrong shape: q_proj of layer 0
        w.insert(
            "model.layers.0.self_attn.q_proj.weight".into(),
            Tensor::from_f64s(vec![0.0; 8], Shape::new(vec![8]).unwrap(), DType::F32).unwrap(),
        );
        let err = LlamaCausalLM::from_weights(&cfg, &w, DType::F32).unwrap_err();
        assert!(err.to_string().contains("q_proj"));

        // unknown extra tensor
        let mut w2 = llama_weights(&cfg, false, true);
        w2.insert(
            "some.unknown.tensor".into(),
            Tensor::zeros(Shape::new(vec![1]).unwrap(), DType::F32).unwrap(),
        );
        let err = LlamaCausalLM::from_weights(&cfg, &w2, DType::F32).unwrap_err();
        assert!(err.to_string().contains("some.unknown.tensor"));

        // but the known ignorable buffer is fine
        let mut w3 = llama_weights(&cfg, false, true);
        w3.insert(
            "model.layers.0.self_attn.rotary_emb.inv_freq".into(),
            Tensor::zeros(Shape::new(vec![16]).unwrap(), DType::F32).unwrap(),
        );
        assert!(LlamaCausalLM::from_weights(&cfg, &w3, DType::F32).is_ok());
    }

    #[test]
    fn o_proj_bias_is_rejected() {
        let cfg = qwen_toy_cfg();
        let mut w = llama_weights(&cfg, false, true);
        w.insert(
            "model.layers.0.self_attn.o_proj.bias".into(),
            Tensor::zeros(Shape::new(vec![16]).unwrap(), DType::F32).unwrap(),
        );
        let err = LlamaCausalLM::from_weights(&cfg, &w, DType::F32).unwrap_err();
        assert!(err.to_string().contains("o_proj.bias"));
    }

    fn gpt_weights(cfg: &ModelConfig, prefixed: bool, with_head: bool) -> BTreeMap<String, Tensor> {
        let mut m: BTreeMap<String, Tensor> = BTreeMap::new();
        let pfx = |n: &str| -> String {
            if prefixed {
                format!("transformer.{n}")
            } else {
                n.to_string()
            }
        };
        let put = |m: &mut BTreeMap<String, Tensor>, name: String, dims: Vec<usize>| {
            let n: usize = dims.iter().product();
            let vals: Vec<f64> = (0..n).map(|i| (i % 13) as f64 * 0.1).collect();
            m.insert(
                name,
                Tensor::from_f64s(vals, Shape::new(dims).unwrap(), DType::F32).unwrap(),
            );
        };
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        put(&mut m, pfx("wte.weight"), vec![cfg.vocab_size, d]);
        put(
            &mut m,
            pfx("wpe.weight"),
            vec![cfg.max_position_embeddings, d],
        );
        for i in 0..cfg.num_hidden_layers {
            let p = pfx(&format!("h.{i}."));
            for (n, dims) in [
                (format!("{p}ln_1.weight"), vec![d]),
                (format!("{p}ln_1.bias"), vec![d]),
                (format!("{p}attn.c_attn.weight"), vec![d, 3 * d]),
                (format!("{p}attn.c_attn.bias"), vec![3 * d]),
                (format!("{p}attn.c_proj.weight"), vec![d, d]),
                (format!("{p}attn.c_proj.bias"), vec![d]),
                (format!("{p}ln_2.weight"), vec![d]),
                (format!("{p}ln_2.bias"), vec![d]),
                (format!("{p}mlp.c_fc.weight"), vec![d, inter]),
                (format!("{p}mlp.c_fc.bias"), vec![inter]),
                (format!("{p}mlp.c_proj.weight"), vec![inter, d]),
                (format!("{p}mlp.c_proj.bias"), vec![d]),
            ] {
                put(&mut m, n, dims);
            }
        }
        put(&mut m, pfx("ln_f.weight"), vec![d]);
        put(&mut m, pfx("ln_f.bias"), vec![d]);
        if with_head {
            put(&mut m, "lm_head.weight".into(), vec![cfg.vocab_size, d]);
        }
        m
    }

    #[test]
    fn loads_gpt2_prefixed_and_bare() {
        let cfg = gpt2_toy_cfg();
        for prefixed in [true, false] {
            let w = gpt_weights(&cfg, prefixed, false);
            let m = GptCausalLM::from_weights(&cfg, &w, DType::F64).unwrap();
            // tied: head is wte
            m.lm_head
                .set_data(Tensor::zeros(Shape::new(vec![64, 16]).unwrap(), DType::F64).unwrap())
                .unwrap();
            assert!(m.wte.data().to_f64s().iter().all(|&v| v == 0.0));
            let ids = Tensor::from_f64s(
                vec![1.0, 2.0, 3.0, 4.0],
                Shape::new(vec![1, 4]).unwrap(),
                DType::I64,
            )
            .unwrap();
            assert_eq!(m.forward(&ids).unwrap().dims(), vec![1, 4, 64]);
        }
    }

    #[test]
    fn gpt2_tied_head_is_verified_when_present() {
        let cfg = gpt2_toy_cfg(); // tie_word_embeddings = true
                                  // gpt_weights(with_head=true) fills lm_head with the SAME recipe as
                                  // wte (both derive from i%13 — the generator writes wte and lm_head
                                  // identically), so the tied check passes and the head is the wte node.
        let w = gpt_weights(&cfg, true, true);
        let m = GptCausalLM::from_weights(&cfg, &w, DType::F64).unwrap();
        m.lm_head
            .set_data(Tensor::zeros(Shape::new(vec![64, 16]).unwrap(), DType::F64).unwrap())
            .unwrap();
        assert!(m.wte.data().to_f64s().iter().all(|&v| v == 0.0)); // tied

        // but a file head that disagrees with wte is rejected loudly
        let mut w2 = gpt_weights(&cfg, true, true);
        let mut vals = w2.get("lm_head.weight").unwrap().to_f64s();
        for v in vals.iter_mut() {
            *v += 1.0; // perturb every element
        }
        let t = Tensor::from_f64s(
            vals,
            Shape::new(vec![cfg.vocab_size, cfg.hidden_size]).unwrap(),
            DType::F32,
        )
        .unwrap();
        w2.insert("lm_head.weight".into(), t);
        let err = GptCausalLM::from_weights(&cfg, &w2, DType::F32).unwrap_err();
        assert!(err.to_string().contains("tie_word_embeddings"));
    }

    #[test]
    fn gpt2_missing_tensor_and_leftover_error() {
        let cfg = gpt2_toy_cfg();
        let mut w = gpt_weights(&cfg, true, false);
        w.remove("transformer.h.0.attn.c_attn.weight").unwrap();
        let err = GptCausalLM::from_weights(&cfg, &w, DType::F32).unwrap_err();
        assert!(err.to_string().contains("attn.c_attn.weight"));

        let mut w2 = gpt_weights(&cfg, true, false);
        w2.insert(
            "transformer.h.3.ln_1.weight".into(),
            Tensor::zeros(Shape::new(vec![16]).unwrap(), DType::F32).unwrap(),
        );
        let err = GptCausalLM::from_weights(&cfg, &w2, DType::F32).unwrap_err();
        assert!(err.to_string().contains("h.3.ln_1.weight"));
    }

    #[test]
    fn missing_dir_is_io_error() {
        let err = from_pretrained_dir("/nonexistent/model/dir").unwrap_err();
        assert!(err.to_string().contains("config.json"));
    }
}
