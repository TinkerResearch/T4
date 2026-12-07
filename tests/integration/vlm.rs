//! Integration: the **Phase 10 acceptance** — the vision-language
//! model, end to end, against an **independent f64 reference** (the
//! Phase 4 doctrine: every new numerically-relevant surface is diffed
//! against a hand-written reference implementation, not against
//! itself).
//!
//! * [`ref_vision_forward`] re-implements the whole vision tower in
//!   plain f64 loops — patchify, patch projection, learned positions,
//!   pre-LN blocks (LayerNorm + non-causal MHA + gelu_new MLP),
//!   final LayerNorm — reading the weights out of the live
//!   [`VisionEncoder`] Vars;
//! * the [`Vlm`] fused forward is diffed against
//!   `lm.forward_from_embed(concat(ref-projected image tokens,
//!   lm.token_embed(text)))` — so the vision math, the projector and
//!   the fusion are all validated against the independent reference,
//!   while the LLM half inherits its Phase-4 validation;
//! * training on (pixels, text) pairs decreases the multimodal loss,
//!   with gradients provably flowing into the tower and the projector;
//! * image-conditioned greedy generation works, is deterministic, and
//!   the guards (horizon, pixel shape, dtype) error loudly.

use t4_core::{DType, Result, Shape};
use t4_models::vlm::{patchify, VisionConfig, VisionEncoder, Vlm};
use t4_models::{CausalLM, LlamaCausalLM, ModelConfig};
use t4_optim::{AdamW, Optimizer};
use t4_tensor::Tensor;

// ---------------------------------------------------------------------------
// The independent f64 reference of the vision tower + projector.
// ---------------------------------------------------------------------------

fn ln(rows: &mut [f64], w: &[f64], b: &[f64], eps: f64) {
    let d = w.len();
    for r in 0..rows.len() / d {
        let sl = &mut rows[r * d..(r + 1) * d];
        let mean: f64 = sl.iter().sum::<f64>() / d as f64;
        let var: f64 = sl.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / d as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..d {
            sl[i] = (sl[i] - mean) * inv * w[i] + b[i];
        }
    }
}

fn matvec(x: &[f64], w_t: &[f64], bias: &[f64], out: usize, in_: usize, act: f64) -> Vec<f64> {
    // y = x @ W^T + b, W stored [out, in] row-major (w_t == W itself)
    let mut y = vec![0.0f64; out];
    for o in 0..out {
        let mut acc = 0.0;
        for i in 0..in_ {
            acc += x[i] * w_t[o * in_ + i];
        }
        y[o] = acc * act + bias[o];
    }
    y
}

fn gelu_new_scalar(x: f64) -> f64 {
    let t = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + t.tanh())
}

/// The independent reference of [`VisionEncoder::forward`]: pixels
/// `[B, C, H, W]` (f64 slice, row-major) → `[B, P, Dv]` (f64 slice).
/// No T4 tensor ops — loops only.
/// The independent reference of [`VisionEncoder::forward`] over ONE
/// image's pixel slice: → `[P, Dv]` flat. No T4 tensor ops — loops only.
fn ref_vision_forward(pixels: &[f64], cfg: &VisionConfig, enc: &VisionEncoder) -> Vec<f64> {
    let c = cfg.channels;
    let d = cfg.vision_dim;
    let p = cfg.patch_count();
    let patch_in = c * cfg.patch_size * cfg.patch_size;

    let wv = |v: &t4_autograd::Var| v.data().to_contiguous().unwrap().to_f64s();

    let patch_w = wv(&enc.patch_w); // [D, C·p²]
    let patch_b = wv(&enc.patch_b); // [D]
    let pos = wv(&enc.pos_embed); // [P, D]
    let ln_w = wv(&enc.ln_w);
    let ln_b = wv(&enc.ln_b);

    let mut tokens = vec![vec![0.0f64; d]; p];
    {
        // patchify: [C, ph, ph] per patch, channel-major
        let g = cfg.image_size / cfg.patch_size;
        for py in 0..g {
            for px in 0..g {
                let mut pat = vec![0.0f64; patch_in];
                let mut k = 0;
                for ci in 0..c {
                    for j in 0..cfg.patch_size {
                        for i in 0..cfg.patch_size {
                            pat[k] = pixels[ci * cfg.image_size * cfg.image_size
                                + (py * cfg.patch_size + j) * cfg.image_size
                                + (px * cfg.patch_size + i)];
                            k += 1;
                        }
                    }
                }
                // project + bias
                let mut y = vec![0.0f64; d];
                for o in 0..d {
                    let mut acc = 0.0;
                    for i in 0..patch_in {
                        acc += pat[i] * patch_w[o * patch_in + i];
                    }
                    y[o] = acc + patch_b[o];
                }
                let idx = py * g + px;
                for o in 0..d {
                    tokens[idx][o] = y[o] + pos[idx * d + o];
                }
            }
        }
    }

    // blocks
    for blk in enc.blocks.iter() {
        let ln1_w = wv(&blk.ln_1_w);
        let ln1_b = wv(&blk.ln_1_b);
        let wq = wv(&blk.wq);
        let wk = wv(&blk.wk);
        let wv_m = wv(&blk.wv);
        let wo = wv(&blk.wo);
        let qb = wv(&blk.q_b);
        let kb = wv(&blk.k_b);
        let vb = wv(&blk.v_b);
        let ob = wv(&blk.o_b);
        let ln2_w = wv(&blk.ln_2_w);
        let ln2_b = wv(&blk.ln_2_b);
        let fcw = wv(&blk.fc_w);
        let fcb = wv(&blk.fc_b);
        let ow = wv(&blk.out_w);
        let ob2 = wv(&blk.out_b);

        let heads = cfg.num_heads;
        let hd = d / heads;

        let mut a = tokens.concat();
        ln(&mut a, &ln1_w, &ln1_b, cfg.layer_norm_eps);
        // q/k/v per token
        let q: Vec<Vec<f64>> = (0..p)
            .map(|i| matvec(&a[i * d..(i + 1) * d], &wq, &qb, d, d, 1.0))
            .collect();
        let k: Vec<Vec<f64>> = (0..p)
            .map(|i| matvec(&a[i * d..(i + 1) * d], &wk, &kb, d, d, 1.0))
            .collect();
        let vv: Vec<Vec<f64>> = (0..p)
            .map(|i| matvec(&a[i * d..(i + 1) * d], &wv_m, &vb, d, d, 1.0))
            .collect();
        // non-causal attention per head
        let mut attn_out = vec![vec![0.0f64; d]; p];
        for hh in 0..heads {
            let sl = hh * hd;
            let qs: Vec<Vec<f64>> = (0..p).map(|t| q[t][sl..sl + hd].to_vec()).collect();
            let ks: Vec<Vec<f64>> = (0..p).map(|t| k[t][sl..sl + hd].to_vec()).collect();
            let vs: Vec<Vec<f64>> = (0..p).map(|t| vv[t][sl..sl + hd].to_vec()).collect();
            let scale = 1.0 / (hd as f64).sqrt();
            for ti in 0..p {
                let mut scores = vec![0.0f64; p];
                for tj in 0..p {
                    scores[tj] = qs[ti]
                        .iter()
                        .zip(ks[tj].iter())
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                        * scale;
                }
                let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = scores.iter().map(|s| (s - m).exp()).sum();
                for tj in 0..p {
                    let pw = (scores[tj] - m).exp() / z;
                    for e in 0..hd {
                        attn_out[ti][sl + e] += pw * vs[tj][e];
                    }
                }
            }
        }
        // output projection + residual
        let mut new_tokens = vec![vec![0.0f64; d]; p];
        for ti in 0..p {
            let proj = matvec(&attn_out[ti], &wo, &ob, d, d, 1.0);
            for e in 0..d {
                new_tokens[ti][e] = tokens[ti][e] + proj[e];
            }
        }
        // MLP + residual
        let m = new_tokens.concat();
        let mut mln = m.clone();
        ln(&mut mln, &ln2_w, &ln2_b, cfg.layer_norm_eps);
        let mut final_tokens = vec![vec![0.0f64; d]; p];
        for ti in 0..p {
            let fc = matvec(
                &mln[ti * d..(ti + 1) * d],
                &fcw,
                &fcb,
                cfg.intermediate,
                d,
                1.0,
            );
            let act: Vec<f64> = fc.iter().map(|&x| gelu_new_scalar(x)).collect();
            let out = matvec(&act, &ow, &ob2, d, cfg.intermediate, 1.0);
            for e in 0..d {
                final_tokens[ti][e] = new_tokens[ti][e] + out[e];
            }
        }
        tokens = final_tokens;
    }

    // final LN
    let mut flat = tokens.concat();
    ln(&mut flat, &ln_w, &ln_b, cfg.layer_norm_eps);
    flat
}

/// The projector's reference: image `[B, P, Dv]` × `W^T` → `[B, P, H]`.
fn ref_project(img: &[f64], b: usize, p: usize, dv: usize, h: usize, w: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; b * p * h];
    for i in 0..b * p {
        for o in 0..h {
            let mut acc = 0.0;
            for e in 0..dv {
                acc += img[i * dv + e] * w[o * dv + e];
            }
            out[i * h + o] = acc;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn vision_cfg() -> VisionConfig {
    VisionConfig {
        image_size: 8,
        patch_size: 4,
        channels: 3,
        vision_dim: 16,
        num_layers: 2,
        num_heads: 4,
        intermediate: 32,
        layer_norm_eps: 1e-6,
    }
}

fn lm_cfg() -> ModelConfig {
    ModelConfig {
        architecture: t4_models::Architecture::Llama,
        hidden_size: 16,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        intermediate_size: 32,
        vocab_size: 48,
        max_position_embeddings: 64,
        rms_norm_eps: 1e-6,
        rope_theta: Some(10_000.0),
        head_dim_override: None,
        tie_word_embeddings: true,
        sliding_window: None,
        layer_norm_eps: None,
    }
}

fn pixels(seed: u64, b: usize) -> Tensor {
    Tensor::rand(Shape::new(vec![b, 3, 8, 8]).unwrap(), DType::F64, seed)
        .unwrap()
        .mul_scalar(0.2)
        .unwrap()
        .add_scalar(0.4)
        .unwrap()
}

fn text_ids(seed: u64, b: usize, s: usize) -> Tensor {
    Tensor::from_f64s(
        (0..b * s)
            .map(|i| ((i * 11 + seed as usize) % 40) as f64)
            .collect(),
        Shape::new(vec![b, s]).unwrap(),
        DType::I64,
    )
    .unwrap()
}

// ---------------------------------------------------------------------------
// The acceptance tests
// ---------------------------------------------------------------------------

#[test]
fn vision_tower_matches_the_independent_reference() {
    let cfg = vision_cfg();
    let enc = VisionEncoder::new(&cfg, 101, DType::F64).unwrap();
    let px = pixels(7, 1);
    let got = enc.forward(&px).unwrap(); // [1, 4, 16]
                                         // reference over the same pixels (extract the raw slice)
    let vals = px.to_contiguous().unwrap().to_f64s();
    let want = ref_vision_forward(&vals, &cfg, &enc);
    let gv = got.data().to_f64s();
    assert_eq!(gv.len(), want.len());
    for (i, (g, w)) in gv.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() < 1e-9 * (1.0 + w.abs()),
            "vision mismatch @ {i}: t4 {g} vs reference {w}"
        );
    }
}

#[test]
fn vlm_forward_matches_reference_composition() {
    let lm = LlamaCausalLM::new(&lm_cfg(), 33, DType::F64).unwrap();
    let vlm = Vlm::new(&vision_cfg(), CausalLM::Llama(lm.clone()), 33, DType::F64).unwrap();
    let px = pixels(11, 2);
    let txt = text_ids(5, 2, 6);
    let logits = vlm.forward(&px, &txt).unwrap();
    assert_eq!(logits.dims(), vec![2, 4 + 6, 48]);

    // Independent composition: reference vision → reference projector →
    // token_embed → concat → forward_from_embed.
    let cfg = vision_cfg();
    let px_vals = px.to_contiguous().unwrap().to_f64s();
    let mut img_ref = Vec::new();
    for bi in 0..2 {
        let one = &px_vals[bi * 3 * 8 * 8..(bi + 1) * 3 * 8 * 8];
        let vis = ref_vision_forward(one, &cfg, &vlm.vision);
        img_ref.extend(vis);
    }
    let pw = vlm.projector.data().to_contiguous().unwrap().to_f64s();
    let proj = ref_project(&img_ref, 2, 4, 16, 16, &pw);
    let tok = vlm.lm.token_embed(&txt).unwrap(); // [2, 6, 16]
                                                 // concat by hand: [2, 10, 16]
    let mut fused = vec![0.0f64; 2 * 10 * 16];
    for bi in 0..2 {
        for p_ in 0..4 {
            for e in 0..16 {
                fused[bi * 160 + p_ * 16 + e] = proj[bi * 64 + p_ * 16 + e];
            }
        }
        let tv = tok.data().to_f64s();
        for t in 0..6 {
            for e in 0..16 {
                fused[bi * 160 + (4 + t) * 16 + e] = tv[bi * 96 + t * 16 + e];
            }
        }
    }
    let fused_t =
        Tensor::from_f64s(fused, Shape::new(vec![2, 10, 16]).unwrap(), DType::F64).unwrap();
    let want = vlm
        .lm
        .forward_from_embed(&t4_autograd::Var::from_tensor(fused_t, false))
        .unwrap();
    let gv = logits.data().to_f64s();
    let wv = want.data().to_f64s();
    assert_eq!(gv.len(), wv.len());
    let mut max = 0.0f64;
    for (g, w) in gv.iter().zip(wv.iter()) {
        max = max.max((g - w).abs());
    }
    assert!(max < 1e-9, "max |Δlogit| {max}");
}

#[test]
fn vlm_training_decreases_multimodal_loss() {
    let lm = LlamaCausalLM::new(&lm_cfg(), 51, DType::F64).unwrap();
    let vlm = Vlm::new(&vision_cfg(), CausalLM::Llama(lm), 51, DType::F64).unwrap();
    let px = pixels(51, 2);
    let txt = text_ids(51, 2, 8);
    let named = vlm.named_parameters();
    let params: Vec<t4_autograd::Var> = named.iter().map(|(_, w)| w.clone()).collect();
    let mut opt = AdamW::with_lr(3e-3);
    let mut first = None;
    let mut last = None;
    for step in 0..10 {
        let logits = vlm.forward(&px, &txt).unwrap();
        let loss = vlm.causal_lm_loss(&logits, &txt).unwrap();
        let l = loss.data().item_f64().unwrap();
        if step == 0 {
            first = Some(l);
        }
        last = Some(l);
        for p in &params {
            p.zero_grad();
        }
        loss.backward().unwrap();
        let refs: Vec<&t4_autograd::Var> = params.iter().collect();
        opt.step(&refs).unwrap();
    }
    assert!(
        last.unwrap() < first.unwrap() * 0.9,
        "multimodal loss did not fall"
    );
    // gradients flowed into the tower, the projector AND the LM
    let logits = vlm.forward(&px, &txt).unwrap();
    let loss = vlm.causal_lm_loss(&logits, &txt).unwrap();
    loss.backward().unwrap();
    assert!(vlm.vision.patch_w.grad().is_some());
    assert!(vlm.vision.pos_embed.grad().is_some());
    assert!(vlm.projector.grad().is_some());
    assert!(vlm
        .lm
        .named_parameters()
        .iter()
        .all(|(_, w)| w.grad().is_some()));
}

#[test]
fn vlm_image_conditions_generation() {
    let lm = LlamaCausalLM::new(&lm_cfg(), 77, DType::F64).unwrap();
    let vlm = Vlm::new(&vision_cfg(), CausalLM::Llama(lm), 77, DType::F64).unwrap();
    let px = pixels(77, 1);
    let txt = text_ids(3, 1, 6);
    let out = vlm.generate_greedy(&px, &txt, 4).unwrap();
    assert_eq!(out.dims(), vec![1, 10]);
    let out2 = vlm.generate_greedy(&px, &txt, 4).unwrap();
    assert_eq!(out.to_f64s(), out2.to_f64s());
    // different image → different continuation (the image conditions).
    // A strongly different image (bright vs dim pixels), not just another
    // random draw — argmax is insensitive to small logit shifts.
    let px2 = pixels(78, 1).add_scalar(1.5).unwrap();
    let out3 = vlm.generate_greedy(&px2, &txt, 4).unwrap();
    assert!(
        out.to_f64s()[6..] != out3.to_f64s()[6..],
        "generation did not condition on the image"
    );

    // guards
    assert!(vlm.generate_greedy(&px, &txt, 60).is_err()); // horizon
    let bad = Tensor::rand(Shape::new(vec![1, 3, 7, 7]).unwrap(), DType::F64, 1).unwrap();
    assert!(vlm.forward(&bad, &txt).is_err());
    let int_px = Tensor::from_f64s(
        vec![0.0; 3 * 8 * 8],
        Shape::new(vec![1, 3, 8, 8]).unwrap(),
        DType::I64,
    )
    .unwrap();
    assert!(vlm.forward(&int_px, &txt).is_err());
}

#[test]
fn patchify_reference_agrees() -> Result<()> {
    // The tensor-level patchify vs the reference's channel-major loop.
    let cfg = vision_cfg();
    let px = pixels(9, 1);
    let got = patchify(&px, &cfg)?;
    let vals = px.to_contiguous()?.to_f64s();
    // reference patch 0, element 1: c=0, j=0, i=1 → pixel[0, 0, 0, 1]
    let gv = got.to_f64s();
    assert_eq!(got.dims(), &[1, 4, 48]);
    assert_eq!(gv[1], vals[1]); // (0,0,0,1)
    assert_eq!(gv[48], vals[4]); // patch (0,1): col 4
    assert_eq!(gv[96], vals[32]); // patch (1,0): row 4
    assert_eq!(gv[16], vals[64]); // channel 1 base
    Ok(())
}

// ---------------------------------------------------------------------------
// Phase 11: checkpoint round trip (vision_config.json + vision.safetensors)
// ---------------------------------------------------------------------------

#[test]
fn vlm_checkpoint_round_trip_is_bit_identical() -> Result<()> {
    // Untied: the deterministic-init LM (separate lm_head) must round-trip
    // with its head stored — the tied case is the loader-side fixture of
    // the export suite.
    let mut cfg = lm_cfg();
    cfg.tie_word_embeddings = false;
    let lm = CausalLM::Llama(t4_models::LlamaCausalLM::new(&cfg, 9, DType::F32)?);
    let vlm = Vlm::new(&vision_cfg(), lm, 11, DType::F32)?;
    // F32 pixels: the checkpoint stores F32 weights, so the fused forward
    // is exact on both sides of the round trip.
    let px = pixels(3, 2).to_dtype(DType::F32)?;
    let ids = text_ids(5, 2, 6);
    let orig = vlm.forward(&px, &ids)?.data().to_f64s();

    // Write the whole checkpoint: the LM via the Phase 11 exporter, the
    // tower + projector through Vlm::save_vision_checkpoint.
    let dir = std::env::temp_dir().join(format!("t4-vlm-ckpt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| t4_core::Error::Io(format!("{e}")))?;
    t4_models::export::to_safetensors(&vlm.lm, dir.to_str().unwrap())?;
    vlm.save_vision_checkpoint(dir.to_str().unwrap())?;

    // Reload through the Phase 11 door and compare the fused forward.
    let back = Vlm::from_pretrained_dir(dir.to_str().unwrap())?;
    assert_eq!(
        back.forward(&px, &ids)?.data().to_f64s(),
        orig,
        "VLM checkpoint round trip must be bit-identical"
    );
    // And the tower alone matches too.
    let t_px = back.vision.forward(&px)?.data().to_f64s();
    let t_orig = vlm.vision.forward(&px)?.data().to_f64s();
    assert_eq!(t_px, t_orig);
    assert_eq!(back.num_image_tokens(), vlm.num_image_tokens());

    // Strictness: a missing tensor is a named error.
    let _ = std::fs::remove_file(dir.join("vision.safetensors"));
    let e = Vlm::from_pretrained_dir(dir.to_str().unwrap())
        .unwrap_err()
        .to_string();
    assert!(e.contains("vision.safetensors") || e.contains("Io"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
