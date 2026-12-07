//! Phase 4 integration: model loading, end to end.
//!
//! The Phase 4 acceptance criterion is **load + forward of a small GPT/Qwen
//! model matching a reference implementation**. These tests do exactly
//! that, through the public door ([`t4_models::from_pretrained`]):
//!
//! 1. A tiny Qwen2-shaped checkpoint (config.json + model.safetensors,
//!    GQA, q/k/v biases, tied embeddings) is written to a scratch
//!    directory with deterministic weights.
//! 2. A tiny GPT-2-shaped checkpoint (LayerNorm, learned positions,
//!    gelu_new MLP, Conv1D `[in, out]` weight orientation, tied head).
//! 3. The loaded models' logits are compared against **independent
//!    reference implementations** — plain f64 loops written below that
//!    share zero code with T4's tensor/autograd engine. F32-`from_pretrained`
//!    is checked at f32-appropriate tolerance, and the same weights loaded
//!    at F64 must match the oracle essentially exactly.
//! 4. The sharded `model.safetensors.index.json` layout loads to the same
//!    logits; an F16 checkpoint converts on load; the ByteLevel-BPE
//!    tokenizer interoperates (encode → forward → greedy generate → decode,
//!    with the greedy continuation cross-checked against the reference);
//!    and a loaded model is training-ready (backward through the whole
//!    stack, tied head included).
//!
//! Everything is deterministic: same weights, same ids, same assertions
//! on every machine — including ones without a GPU.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use t4_autograd::ops::{mul, sum_all};
use t4_core::{DType, Shape};
use t4_export::safetensors::write_file;
use t4_models::{from_pretrained, CausalLM, LlamaCausalLM, Tokenizer};
use t4_tensor::Tensor;

// ---------------------------------------------------------------------------
// Scratch directories + deterministic weight fixtures
// ---------------------------------------------------------------------------

/// A per-test scratch directory under the system temp dir (cleaned on
/// drop, best effort — no external tempfile dependency).
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    let dir = std::env::temp_dir()
        .join(format!("t4_model_loading_{}", std::process::id()))
        .join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    Scratch(dir)
}

/// Deterministic uniform [-1, 1) tensor scaled by 1/sqrt(fan_in) — the
/// same recipe the crate inits use, so magnitudes stay tame.
fn scaled_rand(dims: Vec<usize>, seed: u64, fan_in: usize) -> Tensor {
    Tensor::rand(Shape::new(dims).unwrap(), DType::F32, seed)
        .unwrap()
        .mul_scalar(1.0 / (fan_in as f64).sqrt())
        .unwrap()
}

/// Small deterministic bias-ish values in [-0.05, 0.05).
fn tiny_rand(n: usize, seed: u64) -> Tensor {
    Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, seed)
        .unwrap()
        .mul_scalar(0.05)
        .unwrap()
}

const QWEN_CFG_JSON: &str = r#"{
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 32,
    "vocab_size": 32,
    "max_position_embeddings": 32,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "tie_word_embeddings": true
}"#;

const GPT2_CFG_JSON: &str = r#"{
    "activation_function": "gelu_new",
    "architectures": ["GPT2LMHeadModel"],
    "layer_norm_epsilon": 1e-05,
    "model_type": "gpt2",
    "n_embd": 16,
    "n_head": 4,
    "n_inner": 32,
    "n_layer": 2,
    "n_positions": 32,
    "vocab_size": 32
}"#;

/// Convert a fixture tensor to the checkpoint's storage dtype.
fn as_dtype(t: Tensor, dtype: DType) -> Tensor {
    if t.dtype() == dtype {
        t
    } else {
        t.to_dtype(dtype).unwrap()
    }
}

/// Push a fan-in-scaled matrix weight (deterministic seed sequence).
fn put_scaled(
    w: &mut Vec<(String, Tensor)>,
    name: String,
    dims: Vec<usize>,
    fan_in: usize,
    seed: &mut u64,
    base: u64,
    dtype: DType,
) {
    *seed = seed.wrapping_add(1);
    w.push((
        name,
        as_dtype(scaled_rand(dims, base + *seed, fan_in), dtype),
    ));
}

/// Push a small bias/norm-gain vector weight.
fn put_tiny(
    w: &mut Vec<(String, Tensor)>,
    name: String,
    n: usize,
    seed: &mut u64,
    base: u64,
    dtype: DType,
) {
    *seed = seed.wrapping_add(1);
    w.push((name, as_dtype(tiny_rand(n, base + *seed), dtype)));
}

/// The full Qwen2 weight set (with q/k/v biases, tied — no lm_head) at
/// the given storage dtype. Returns `(name, tensor)` pairs in HF order.
fn qwen_weights(dtype: DType) -> Vec<(String, Tensor)> {
    let mut seed = 0u64;
    let mut w: Vec<(String, Tensor)> = Vec::new();
    let base = 10_000u64;
    put_scaled(
        &mut w,
        "model.embed_tokens.weight".into(),
        vec![32, 16],
        16,
        &mut seed,
        base,
        dtype,
    );
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        put_scaled(
            &mut w,
            format!("{p}self_attn.q_proj.weight"),
            vec![16, 16],
            16,
            &mut seed,
            base,
            dtype,
        );
        put_scaled(
            &mut w,
            format!("{p}self_attn.k_proj.weight"),
            vec![8, 16],
            16,
            &mut seed,
            base,
            dtype,
        );
        put_scaled(
            &mut w,
            format!("{p}self_attn.v_proj.weight"),
            vec![8, 16],
            16,
            &mut seed,
            base,
            dtype,
        );
        put_scaled(
            &mut w,
            format!("{p}self_attn.o_proj.weight"),
            vec![16, 16],
            16,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(
            &mut w,
            format!("{p}self_attn.q_proj.bias"),
            16,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(
            &mut w,
            format!("{p}self_attn.k_proj.bias"),
            8,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(
            &mut w,
            format!("{p}self_attn.v_proj.bias"),
            8,
            &mut seed,
            base,
            dtype,
        );
        put_scaled(
            &mut w,
            format!("{p}mlp.gate_proj.weight"),
            vec![32, 16],
            16,
            &mut seed,
            base,
            dtype,
        );
        put_scaled(
            &mut w,
            format!("{p}mlp.up_proj.weight"),
            vec![32, 16],
            16,
            &mut seed,
            base,
            dtype,
        );
        put_scaled(
            &mut w,
            format!("{p}mlp.down_proj.weight"),
            vec![16, 32],
            32,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(
            &mut w,
            format!("{p}input_layernorm.weight"),
            16,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(
            &mut w,
            format!("{p}post_attention_layernorm.weight"),
            16,
            &mut seed,
            base,
            dtype,
        );
    }
    put_tiny(
        &mut w,
        "model.norm.weight".into(),
        16,
        &mut seed,
        base,
        dtype,
    );
    w
}

/// The full GPT-2 weight set (transformer.-prefixed, tied — no
/// lm_head) at the given storage dtype. Conv1D `[in, out]` orientation.
fn gpt2_weights(dtype: DType) -> Vec<(String, Tensor)> {
    let mut seed = 0u64;
    let mut w: Vec<(String, Tensor)> = Vec::new();
    let base = 20_000u64;
    put_scaled(
        &mut w,
        "transformer.wte.weight".into(),
        vec![32, 16],
        16,
        &mut seed,
        base,
        dtype,
    );
    put_scaled(
        &mut w,
        "transformer.wpe.weight".into(),
        vec![32, 16],
        16,
        &mut seed,
        base,
        dtype,
    );
    for i in 0..2 {
        let p = format!("transformer.h.{i}.");
        put_tiny(
            &mut w,
            format!("{p}ln_1.weight"),
            16,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(&mut w, format!("{p}ln_1.bias"), 16, &mut seed, base, dtype);
        put_scaled(
            &mut w,
            format!("{p}attn.c_attn.weight"),
            vec![16, 48],
            16,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(
            &mut w,
            format!("{p}attn.c_attn.bias"),
            48,
            &mut seed,
            base,
            dtype,
        );
        put_scaled(
            &mut w,
            format!("{p}attn.c_proj.weight"),
            vec![16, 16],
            16,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(
            &mut w,
            format!("{p}attn.c_proj.bias"),
            16,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(
            &mut w,
            format!("{p}ln_2.weight"),
            16,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(&mut w, format!("{p}ln_2.bias"), 16, &mut seed, base, dtype);
        put_scaled(
            &mut w,
            format!("{p}mlp.c_fc.weight"),
            vec![16, 32],
            16,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(
            &mut w,
            format!("{p}mlp.c_fc.bias"),
            32,
            &mut seed,
            base,
            dtype,
        );
        put_scaled(
            &mut w,
            format!("{p}mlp.c_proj.weight"),
            vec![32, 16],
            32,
            &mut seed,
            base,
            dtype,
        );
        put_tiny(
            &mut w,
            format!("{p}mlp.c_proj.bias"),
            16,
            &mut seed,
            base,
            dtype,
        );
    }
    put_tiny(
        &mut w,
        "transformer.ln_f.weight".into(),
        16,
        &mut seed,
        base,
        dtype,
    );
    put_tiny(
        &mut w,
        "transformer.ln_f.bias".into(),
        16,
        &mut seed,
        base,
        dtype,
    );
    w
}

/// Write a single-file HF model directory.
fn write_hf_dir(dir: &Path, cfg_json: &str, weights: &[(String, Tensor)]) {
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();
    write_file(
        dir.join("model.safetensors").to_str().unwrap(),
        weights,
        None,
    )
    .unwrap();
}

fn ids_tensor(rows: &[&[f64]]) -> Tensor {
    let b = rows.len();
    let s = rows[0].len();
    let flat: Vec<f64> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    Tensor::from_f64s(flat, Shape::new(vec![b, s]).unwrap(), DType::I64).unwrap()
}

fn map_of(weights: &[(String, Tensor)]) -> BTreeMap<String, Tensor> {
    weights.iter().cloned().collect()
}

fn v(t: &Tensor) -> Vec<f64> {
    t.to_f64s()
}

// ---------------------------------------------------------------------------
// The independent reference implementations (plain f64 loops)
// ---------------------------------------------------------------------------

/// Row-major `[out, in]` (HF Linear orientation): `x @ W^T (+ b)`.
fn lin_hf(x: &[f64], w: &[f64], out: usize, inp: usize, bias: Option<&[f64]>) -> Vec<f64> {
    (0..out)
        .map(|o| {
            let mut s = 0.0;
            for i in 0..inp {
                s += x[i] * w[o * inp + i];
            }
            s + bias.map(|b| b[o]).unwrap_or(0.0)
        })
        .collect()
}

/// Row-major `[in, out]` (GPT-2 Conv1D orientation): `x @ W (+ b)`.
fn lin_conv1d(x: &[f64], w: &[f64], out: usize, inp: usize, bias: Option<&[f64]>) -> Vec<f64> {
    (0..out)
        .map(|o| {
            let mut s = 0.0;
            for i in 0..inp {
                s += x[i] * w[i * out + o];
            }
            s + bias.map(|b| b[o]).unwrap_or(0.0)
        })
        .collect()
}

fn rms_norm(x: &[f64], g: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + eps).sqrt();
    x.iter().zip(g).map(|(a, gg)| a * r * gg).collect()
}

fn layer_norm(x: &[f64], g: &[f64], b: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / n;
    let d = (var + eps).sqrt();
    x.iter()
        .zip(g)
        .zip(b)
        .map(|((a, gg), bb)| (a - mean) / d * gg + bb)
        .collect()
}

/// Numerically stable in-place softmax over a full row.
fn softmax_row(row: &mut [f64]) {
    let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let z = row.iter().map(|s| (s - m).exp()).sum::<f64>();
    for s in row.iter_mut() {
        *s = (*s - m).exp() / z;
    }
}

fn silu(a: f64) -> f64 {
    a / (1.0 + (-a).exp())
}

fn gelu_new(a: f64) -> f64 {
    let t = (2.0 / std::f64::consts::PI).sqrt() * (a + 0.044715 * a.powi(3));
    0.5 * a * (1.0 + t.tanh())
}

/// Reference Llama-family (Qwen2-shaped) forward. `ids` is `[B, S]`
/// row-major; `w` maps HF names to tensors (any float dtype — read via
/// `to_f64s`). Returns `[B, S, V]` logits.
fn ref_qwen_logits(w: &BTreeMap<String, Tensor>, ids: &[f64], b: usize, s: usize) -> Vec<f64> {
    let (hidden, heads, kv, inter, vocab) = (16, 4, 2, 32, 32);
    let (hd, eps, theta) = (hidden / heads, 1e-6, 10_000.0f64);
    let get = |n: &str| v(&w[n]);
    let rope = |x: &[f64], nh: usize| -> Vec<f64> {
        let mut out = x.to_vec();
        for t in 0..s {
            for h in 0..nh {
                let base = t * nh * hd + h * hd;
                for j in 0..hd / 2 {
                    let f = theta.powf(-(2.0 * j as f64) / hd as f64);
                    let ang = t as f64 * f;
                    let (c, sn) = (ang.cos(), ang.sin());
                    let (x1, x2) = (out[base + j], out[base + hd / 2 + j]);
                    out[base + j] = x1 * c - x2 * sn;
                    out[base + hd / 2 + j] = x2 * c + x1 * sn;
                }
            }
        }
        out
    };

    let embed = get("model.embed_tokens.weight");
    let norm_f = get("model.norm.weight");
    // tokens -> hidden states [B*S, H]
    let mut h: Vec<f64> = vec![0.0; b * s * hidden];
    for (t, &id) in ids.iter().enumerate() {
        for d in 0..hidden {
            h[t * hidden + d] = embed[id as usize * hidden + d];
        }
    }

    for layer in 0..2 {
        let p = format!("model.layers.{layer}.");
        let wq = get(&format!("{p}self_attn.q_proj.weight"));
        let wk = get(&format!("{p}self_attn.k_proj.weight"));
        let wv = get(&format!("{p}self_attn.v_proj.weight"));
        let wo = get(&format!("{p}self_attn.o_proj.weight"));
        let bq = get(&format!("{p}self_attn.q_proj.bias"));
        let bk = get(&format!("{p}self_attn.k_proj.bias"));
        let bv = get(&format!("{p}self_attn.v_proj.bias"));
        let gnorm = get(&format!("{p}input_layernorm.weight"));
        let fnorm = get(&format!("{p}post_attention_layernorm.weight"));
        let wg = get(&format!("{p}mlp.gate_proj.weight"));
        let wu = get(&format!("{p}mlp.up_proj.weight"));
        let wd = get(&format!("{p}mlp.down_proj.weight"));

        for bi in 0..b {
            // ---- attention sublayer (per batch row, exact within it) ----
            let mut q = vec![0.0f64; s * heads * hd];
            let mut k = vec![0.0f64; s * kv * hd];
            let mut vv = vec![0.0f64; s * kv * hd];
            let mut attn = vec![0.0f64; s * heads * hd];
            for t in 0..s {
                let xn = rms_norm(&h[(bi * s + t) * hidden..][..hidden], &gnorm, eps);
                let row = bi * s + t;
                q[t * heads * hd..(t + 1) * heads * hd].copy_from_slice(&lin_hf(
                    &xn,
                    &wq,
                    heads * hd,
                    hidden,
                    Some(&bq),
                ));
                k[t * kv * hd..(t + 1) * kv * hd].copy_from_slice(&lin_hf(
                    &xn,
                    &wk,
                    kv * hd,
                    hidden,
                    Some(&bk),
                ));
                vv[t * kv * hd..(t + 1) * kv * hd].copy_from_slice(&lin_hf(
                    &xn,
                    &wv,
                    kv * hd,
                    hidden,
                    Some(&bv),
                ));
                let _ = row;
            }
            let qr = rope(&q, heads);
            let kr = rope(&k, kv);
            // causal GQA attention per head
            let group = heads / kv;
            let scale = 1.0 / (hd as f64).sqrt();
            for h_ in 0..heads {
                let kvh = h_ / group;
                for i in 0..s {
                    let mut scores = vec![0.0f64; s];
                    for (j, sc) in scores.iter_mut().enumerate() {
                        let mut dot = 0.0;
                        for d in 0..hd {
                            dot +=
                                qr[i * heads * hd + h_ * hd + d] * kr[j * kv * hd + kvh * hd + d];
                        }
                        *sc = dot * scale + if j > i { -1e30 } else { 0.0 };
                    }
                    softmax_row(&mut scores);
                    for (j, &pp) in scores.iter().enumerate() {
                        if pp == 0.0 {
                            continue;
                        }
                        for d in 0..hd {
                            attn[i * heads * hd + h_ * hd + d] +=
                                pp * vv[j * kv * hd + kvh * hd + d];
                        }
                    }
                }
            }
            // output projection + residual
            for t in 0..s {
                let ao = lin_hf(
                    &attn[t * heads * hd..(t + 1) * heads * hd],
                    &wo,
                    hidden,
                    heads * hd,
                    None,
                );
                for d in 0..hidden {
                    h[(bi * s + t) * hidden + d] += ao[d];
                }
            }
            // ---- SwiGLU sublayer ----
            for t in 0..s {
                let hn = rms_norm(&h[(bi * s + t) * hidden..][..hidden], &fnorm, eps);
                let g = lin_hf(&hn, &wg, inter, hidden, None);
                let u = lin_hf(&hn, &wu, inter, hidden, None);
                let act: Vec<f64> = g.iter().zip(&u).map(|(&a, &c)| silu(a) * c).collect();
                let ff = lin_hf(&act, &wd, hidden, inter, None);
                for d in 0..hidden {
                    h[(bi * s + t) * hidden + d] += ff[d];
                }
            }
        }
    }

    // final norm + tied lm head (== embed_tokens)
    let mut logits = vec![0.0f64; b * s * vocab];
    for t in 0..b * s {
        let hn = rms_norm(&h[t * hidden..][..hidden], &norm_f, eps);
        let row = lin_hf(&hn, &embed, vocab, hidden, None);
        logits[t * vocab..(t + 1) * vocab].copy_from_slice(&row);
    }
    logits
}

/// Reference GPT-2 forward (32-wide vocab fixture). `ids` is `[B, S]`
/// row-major; returns `[B, S, V]` logits.
fn ref_gpt2_logits(w: &BTreeMap<String, Tensor>, ids: &[f64], b: usize, s: usize) -> Vec<f64> {
    ref_gpt2_logits_dims(w, ids, b, s, 32)
}

/// Reference greedy decode (first occurrence wins ties, matching T4's
/// `>`-only argmax), re-running the full reference forward each step.
fn ref_greedy<F>(forward: F, start: &[f64], steps: usize, vocab: usize) -> Vec<f64>
where
    F: Fn(&[f64], usize) -> Vec<f64>,
{
    let mut ids = start.to_vec();
    for _ in 0..steps {
        let s = ids.len();
        let logits = forward(&ids, s);
        let last = &logits[(s - 1) * vocab..s * vocab];
        let (mut best, mut best_i) = (f64::NEG_INFINITY, 0usize);
        for (t, &x) in last.iter().enumerate() {
            if x > best {
                best = x;
                best_i = t;
            }
        }
        ids.push(best_i as f64);
    }
    ids
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

// ---------------------------------------------------------------------------
// The Phase 4 acceptance tests
// ---------------------------------------------------------------------------

#[test]
fn qwen_tied_model_matches_reference() {
    let dir = scratch("qwen");
    let weights = qwen_weights(DType::F32);
    write_hf_dir(&dir.0, QWEN_CFG_JSON, &weights);

    // The public door: config.json + model.safetensors -> CausalLM.
    let model = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let ids = ids_tensor(&[&[3.0, 7.0, 11.0, 29.0, 5.0], &[1.0, 5.0, 2.0, 28.0, 0.0]]);
    let logits = model.forward(&ids).unwrap();
    assert_eq!(logits.dims(), vec![2, 5, 32]);

    // The independent oracle over the same on-disk weights.
    let w: BTreeMap<String, Tensor> = map_of(&weights);
    let oracle = ref_qwen_logits(&w, &ids.to_f64s(), 2, 5);

    let got = logits.data().to_f64s();
    let d = max_diff(&got, &oracle);
    println!("qwen (F32 from_pretrained): max |logit diff| = {d:.3e}");
    assert!(
        got.iter()
            .zip(&oracle)
            .all(|(a, b)| (a - b).abs() <= 1e-3 * (1.0 + b.abs())),
        "F32 load drifted from the reference: max diff {d:.3e}"
    );

    // F64 load: the same weights, essentially exact agreement.
    let cfg = t4_models::ModelConfig::from_hf_json(QWEN_CFG_JSON).unwrap();
    let m64 = LlamaCausalLM::from_weights(&cfg, &w, DType::F64).unwrap();
    let l64 = m64.forward(&ids).unwrap();
    let d64 = max_diff(&l64.data().to_f64s(), &oracle);
    println!("qwen (F64 from_weights):    max |logit diff| = {d64:.3e}");
    assert!(
        d64 < 1e-9,
        "F64 load does not match the reference: {d64:.3e}"
    );
}

#[test]
fn gpt2_tied_model_matches_reference() {
    let dir = scratch("gpt2");
    let weights = gpt2_weights(DType::F32);
    write_hf_dir(&dir.0, GPT2_CFG_JSON, &weights);

    let model = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    assert!(matches!(model, CausalLM::Gpt(_)));
    let ids = ids_tensor(&[&[2.0, 17.0, 4.0, 30.0], &[9.0, 8.0, 12.0, 1.0]]);
    let logits = model.forward(&ids).unwrap();
    assert_eq!(logits.dims(), vec![2, 4, 32]);

    let w: BTreeMap<String, Tensor> = map_of(&weights);
    let oracle = ref_gpt2_logits(&w, &ids.to_f64s(), 2, 4);
    let got = logits.data().to_f64s();
    let d = max_diff(&got, &oracle);
    println!("gpt2 (F32 from_pretrained): max |logit diff| = {d:.3e}");
    assert!(
        got.iter()
            .zip(&oracle)
            .all(|(a, b)| (a - b).abs() <= 1e-3 * (1.0 + b.abs())),
        "F32 load drifted from the reference: max diff {d:.3e}"
    );

    // The greedy continuation matches the reference's argmax path.
    let start = [2.0, 17.0, 4.0, 30.0];
    let expected = ref_greedy(|ids, n| ref_gpt2_logits(&w, ids, 1, n), &start, 3, 32);
    let got_ids = model.generate_greedy(&ids_tensor(&[&start]), 3).unwrap();
    assert_eq!(got_ids.to_f64s(), expected);
    println!(
        "gpt2 greedy: start {:?} -> continuation {:?} (reference-matched)",
        start,
        &expected[4..]
    );
}

#[test]
fn sharded_checkpoint_loads_identically() {
    let single = scratch("sharded_single");
    let weights = qwen_weights(DType::F32);
    write_hf_dir(&single.0, QWEN_CFG_JSON, &weights);
    let ids = ids_tensor(&[&[6.0, 13.0, 21.0, 4.0]]);
    let ref_logits = from_pretrained(single.0.to_str().unwrap())
        .unwrap()
        .forward(&ids)
        .unwrap()
        .data()
        .to_f64s();

    // The same weights split over two shards + an index file.
    let sharded = scratch("sharded_split");
    std::fs::write(sharded.0.join("config.json"), QWEN_CFG_JSON).unwrap();
    let mid = weights.len() / 2;
    let (shard1, shard2) = weights.split_at(mid);
    write_file(
        sharded
            .0
            .join("model-00001-of-00002.safetensors")
            .to_str()
            .unwrap(),
        shard1,
        None,
    )
    .unwrap();
    write_file(
        sharded
            .0
            .join("model-00002-of-00002.safetensors")
            .to_str()
            .unwrap(),
        shard2,
        None,
    )
    .unwrap();
    let weight_map: Vec<String> = weights
        .iter()
        .map(|(n, _)| {
            format!(
                "{}: \"model-0000{}-of-00002.safetensors\"",
                serde_json::json!(n),
                if shard1.iter().any(|(x, _)| x == n) {
                    1
                } else {
                    2
                }
            )
        })
        .collect();
    std::fs::write(
        sharded.0.join("model.safetensors.index.json"),
        format!(
            "{{\"metadata\": {{\"total_size\": 1}}, \"weight_map\": {{ {} }}}}",
            weight_map.join(", ")
        ),
    )
    .unwrap();

    let model = from_pretrained(sharded.0.to_str().unwrap()).unwrap();
    let logits = model.forward(&ids).unwrap().data().to_f64s();
    assert!(
        logits
            .iter()
            .zip(&ref_logits)
            .all(|(a, b)| (a - b).abs() < 1e-12),
        "sharded load differs from single-file load"
    );
    println!(
        "sharded index: {} tensors over 2 shards, logits identical",
        weights.len()
    );
}

#[test]
fn f16_checkpoint_converts_on_load() {
    let dir = scratch("f16");
    let weights = qwen_weights(DType::F16); // BF16/F16 checkpoints convert up on load
    write_hf_dir(&dir.0, QWEN_CFG_JSON, &weights);

    let model = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let ids = ids_tensor(&[&[10.0, 3.0, 19.0, 7.0]]);
    let logits = model.forward(&ids).unwrap();
    assert!(logits.data().to_f64s().iter().all(|x| x.is_finite()));

    // The oracle reads the same f16-rounded values (to_f64s is exact).
    let w: BTreeMap<String, Tensor> = map_of(&weights);
    let oracle = ref_qwen_logits(&w, &ids.to_f64s(), 1, 4);
    let d = max_diff(&logits.data().to_f64s(), &oracle);
    println!("qwen (F16 checkpoint):      max |logit diff| = {d:.3e}");
    assert!(
        logits
            .data()
            .to_f64s()
            .iter()
            .zip(&oracle)
            .all(|(a, b)| (a - b).abs() <= 1e-3 * (1.0 + b.abs())),
        "F16-converted load drifted from the reference: max diff {d:.3e}"
    );
}

#[test]
fn tokenizer_interop_with_generation_end_to_end() {
    // A GPT-2 dir whose vocab_size (97) exactly matches the tokenizer's
    // base vocab below (95 printable byte-chars + "lo" + "low"), so every
    // id the model can emit is decodable.
    let dir = scratch("tokenizer");
    let cfg = GPT2_CFG_JSON.replace("\"vocab_size\": 32", "\"vocab_size\": 97");
    let mut weights = gpt2_weights(DType::F32);
    // replace the embedding matrices for the 97-entry vocab
    weights.retain(|(n, _)| n != "transformer.wte.weight" && n != "transformer.wpe.weight");
    let wte = scaled_rand(vec![97, 16], 31, 16);
    let wpe = scaled_rand(vec![32, 16], 32, 16);
    weights.insert(0, ("transformer.wpe.weight".into(), wpe));
    weights.insert(0, ("transformer.wte.weight".into(), wte));
    write_hf_dir(&dir.0, &cfg, &weights);

    // The ByteLevel-BPE tokenizer.json (GPT-2 style: printable ASCII
    // byte-chars + "lo"/"low" merges + added tokens).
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
    let tokenizer_json = format!(
        r#"{{
          "version": "1.0",
          "added_tokens": [
            {{"id": 500, "content": "<pad>", "special": true}}
          ],
          "normalizer": null,
          "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
          "decoder": {{"type": "ByteLevel"}},
          "model": {{
            "type": "BPE",
            "vocab": {{ {vocab_json} }},
            "merges": ["l o", "lo w"]
          }}
        }}"#
    );
    let tok_path = dir.0.join("tokenizer.json");
    std::fs::write(&tok_path, tokenizer_json).unwrap();

    let tok = Tokenizer::from_file(tok_path.to_str().unwrap()).unwrap();
    let ids = tok.encode("lo w").unwrap();
    // "lo" + " w" ("Ġw"): with merges, "lo" stays whole; "Ġw" splits.
    assert_eq!(
        ids,
        vec![
            vocab.len() as i64 - 2,
            tok.token_to_id("Ġ").unwrap(),
            tok.token_to_id("w").unwrap()
        ]
    );
    assert_eq!(tok.decode(&ids, false).unwrap(), "lo w");

    // encode -> forward -> greedy generate -> decode, deterministically.
    let model = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let ids_t = ids_tensor(&[&ids.iter().map(|&i| i as f64).collect::<Vec<_>>()]);
    let out = model.generate_greedy(&ids_t, 3).unwrap();
    assert_eq!(out.dims(), vec![1, 6]);

    // The continuation must match the independent reference's argmax path
    // (the oracle runs on the same widened weight map).
    let w: BTreeMap<String, Tensor> = map_of(&weights);
    let start: Vec<f64> = ids.iter().map(|&i| i as f64).collect();
    let expected = ref_greedy(
        |ids, n| ref_gpt2_logits_dims(&w, ids, 1, n, 97),
        &start,
        3,
        97,
    );
    assert_eq!(out.to_f64s(), expected);
    println!(
        "tokenizer interop: encode 'lo w' -> {ids:?}, greedy +3 -> {:?} (reference-matched)",
        &expected[3..]
    );
    // And decoding the full sequence is stable and lossless for the
    // non-special ids we started from.
    let all: Vec<i64> = out.to_f64s().iter().map(|&x| x as i64).collect();
    assert!(tok.decode(&all, true).unwrap().starts_with("lo w"));
}

/// ref_gpt2_logits parameterized by vocab (shares the same hand-rolled
/// math; the wide-vocab variant only changes the head's output count).
fn ref_gpt2_logits_dims(
    w: &BTreeMap<String, Tensor>,
    ids: &[f64],
    b: usize,
    s: usize,
    vocab: usize,
) -> Vec<f64> {
    let (d, heads, inter) = (16, 4, 32);
    let (hd, eps) = (d / heads, 1e-5f64);
    let get = |n: &str| v(&w[n]);
    let wte = get("transformer.wte.weight");
    let wpe = get("transformer.wpe.weight");

    let mut h: Vec<f64> = vec![0.0; b * s * d];
    for bi in 0..b {
        for t in 0..s {
            let id = ids[bi * s + t] as usize;
            for dd in 0..d {
                h[(bi * s + t) * d + dd] = wte[id * d + dd] + wpe[t * d + dd];
            }
        }
    }

    for layer in 0..2 {
        let p = format!("transformer.h.{layer}.");
        let ln1w = get(&format!("{p}ln_1.weight"));
        let ln1b = get(&format!("{p}ln_1.bias"));
        let cw = get(&format!("{p}attn.c_attn.weight"));
        let cb = get(&format!("{p}attn.c_attn.bias"));
        let pw = get(&format!("{p}attn.c_proj.weight"));
        let pb = get(&format!("{p}attn.c_proj.bias"));
        let ln2w = get(&format!("{p}ln_2.weight"));
        let ln2b = get(&format!("{p}ln_2.bias"));
        let fcw = get(&format!("{p}mlp.c_fc.weight"));
        let fcb = get(&format!("{p}mlp.c_fc.bias"));
        let mpw = get(&format!("{p}mlp.c_proj.weight"));
        let mpb = get(&format!("{p}mlp.c_proj.bias"));

        for bi in 0..b {
            let mut q = vec![0.0f64; s * heads * hd];
            let mut k = vec![0.0f64; s * heads * hd];
            let mut vv = vec![0.0f64; s * heads * hd];
            let mut attn = vec![0.0f64; s * heads * hd];
            for t in 0..s {
                let a = layer_norm(&h[(bi * s + t) * d..][..d], &ln1w, &ln1b, eps);
                let qkv = lin_conv1d(&a, &cw, 3 * d, d, Some(&cb));
                q[t * heads * hd..(t + 1) * heads * hd].copy_from_slice(&qkv[..d]);
                k[t * heads * hd..(t + 1) * heads * hd].copy_from_slice(&qkv[d..2 * d]);
                vv[t * heads * hd..(t + 1) * heads * hd].copy_from_slice(&qkv[2 * d..3 * d]);
            }
            let scale = 1.0 / (hd as f64).sqrt();
            for h_ in 0..heads {
                for i in 0..s {
                    let mut scores = vec![0.0f64; s];
                    for (j, sc) in scores.iter_mut().enumerate() {
                        let mut dot = 0.0;
                        for dd in 0..hd {
                            dot +=
                                q[i * heads * hd + h_ * hd + dd] * k[j * heads * hd + h_ * hd + dd];
                        }
                        *sc = dot * scale + if j > i { -1e30 } else { 0.0 };
                    }
                    softmax_row(&mut scores);
                    for (j, &pp) in scores.iter().enumerate() {
                        if pp == 0.0 {
                            continue;
                        }
                        for dd in 0..hd {
                            attn[i * heads * hd + h_ * hd + dd] +=
                                pp * vv[j * heads * hd + h_ * hd + dd];
                        }
                    }
                }
            }
            for t in 0..s {
                let ao = lin_conv1d(
                    &attn[t * heads * hd..(t + 1) * heads * hd],
                    &pw,
                    d,
                    d,
                    Some(&pb),
                );
                for dd in 0..d {
                    h[(bi * s + t) * d + dd] += ao[dd];
                }
            }
            for t in 0..s {
                let m = layer_norm(&h[(bi * s + t) * d..][..d], &ln2w, &ln2b, eps);
                let fc = lin_conv1d(&m, &fcw, inter, d, Some(&fcb));
                let act: Vec<f64> = fc.iter().map(|&a| gelu_new(a)).collect();
                let mo = lin_conv1d(&act, &mpw, d, inter, Some(&mpb));
                for dd in 0..d {
                    h[(bi * s + t) * d + dd] += mo[dd];
                }
            }
        }
    }

    let lnfw = get("transformer.ln_f.weight");
    let lnfb = get("transformer.ln_f.bias");
    let mut logits = vec![0.0f64; b * s * vocab];
    for t in 0..b * s {
        let hf = layer_norm(&h[t * d..][..d], &lnfw, &lnfb, eps);
        let row = lin_hf(&hf, &wte, vocab, d, None);
        logits[t * vocab..(t + 1) * vocab].copy_from_slice(&row);
    }
    logits
}

/// The GPT-2 byte→unicode table entry for one byte (built from the
/// definition — printable map to themselves, the rest shift past 256).
fn byte_char(b: u8) -> String {
    let printable: Vec<u8> = (33..=126).chain(161..=172).chain(174..=191).collect();
    if printable.contains(&b) {
        char::from_u32(b as u32).unwrap().to_string()
    } else {
        let n = (0..b).filter(|x| !printable.contains(x)).count();
        char::from_u32(256 + n as u32).unwrap().to_string()
    }
}

#[test]
fn loaded_models_are_training_ready() {
    // Llama-family: a full backward through the loaded stack, tied head
    // included (the head IS the embedding node — its gradient exists).
    let dir = scratch("train_qwen");
    let weights = qwen_weights(DType::F32);
    write_hf_dir(&dir.0, QWEN_CFG_JSON, &weights);
    let model = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let ids = ids_tensor(&[&[4.0, 9.0, 15.0, 2.0]]);
    let y = model.forward(&ids).unwrap();
    let loss = sum_all(&mul(&y, &y).unwrap()).unwrap();
    loss.backward().unwrap();
    let named = model.named_parameters();
    assert_eq!(named.len(), 1 + 2 * (9 + 3) + 1 + 1); // embed + 2*(9 w + 3 b) + norm + head
    for (name, w) in &named {
        let g = w.grad().expect(name);
        assert!(
            g.to_f64s().iter().all(|x| x.is_finite()),
            "{name} has non-finite grads"
        );
    }
    // the tied head shares the embedding node: same values by construction
    if let CausalLM::Llama(m) = &model {
        assert_eq!(m.lm_head.data().to_f64s(), m.embed_tokens.data().to_f64s());
    }

    // GPT-2 family: same drill.
    let dir = scratch("train_gpt2");
    let weights = gpt2_weights(DType::F32);
    write_hf_dir(&dir.0, GPT2_CFG_JSON, &weights);
    let model = from_pretrained(dir.0.to_str().unwrap()).unwrap();
    let ids = ids_tensor(&[&[7.0, 3.0, 20.0, 11.0]]);
    let y = model.forward(&ids).unwrap();
    let loss = sum_all(&mul(&y, &y).unwrap()).unwrap();
    loss.backward().unwrap();
    for (name, w) in model.named_parameters() {
        let g = w.grad().expect(&name);
        assert!(
            g.to_f64s().iter().all(|x| x.is_finite()),
            "{name} has non-finite grads"
        );
    }
    println!(
        "training-ready: qwen {} params, gpt2 {} params, all grads finite",
        1 + 2 * 12 + 2,
        2 + 2 * 12 + 2 + 1
    );
}
