//! Differentiable transformer primitives (mirroring `t4_tensor::nn`).
//!
//! Each op records a hand-derived backward closure; every one is validated
//! against central-difference numerical gradients in the tests below —
//! the same standard the base ops in [`crate::ops`] are held to.
//!
//! [`attention`] is deliberately **composite**: it chains the already
//! gradient-checked primitives (`tile_axis`, `reshape`, `transpose`,
//! `batched_matmul`, `mul_scalar`, `add`, `softmax`), so its gradients
//! inherit their correctness. The Phase 8 [`flash_attention`] is the
//! hand-written-backward counterpart (tile-recompute backward against the
//! CPU flash kernel), and the Phase 8 fused kernels
//! ([`swiglu_fused`], [`rmsnorm_residual`], [`lora_linear_fused`]) carry
//! hand-derived backwards checked to the same standard.

use t4_core::{DType, Error, Result, Shape};
use t4_tensor::nn as tnn;
use t4_tensor::Tensor;

use crate::var::{History, Var};

/// Assemble an op result with history (same pattern as `ops::make_var`).
fn make_var(data: Tensor, history: Option<History>) -> Var {
    Var::from_parts(data, history.is_some(), history)
}

/// The fused primitives below call the host reference math in `t4_tensor::nn`
/// (`to_f64s` inside), so a device input would silently produce a host tensor
/// inside a CUDA graph. They are not on the model's device path — the model
/// composes device-aware primitives (`rms_norm`, `rope`, `attention`, …) —
/// so they refuse device inputs instead of downloading them.
fn require_host(vars: &[&Var], op: &str) -> Result<()> {
    if let Some(v) = vars.iter().find(|v| v.data().is_cuda()) {
        return Err(Error::UnsupportedDevice {
            device: v.data().device(),
            context: format!(
                "{op} is the CPU reference implementation; keep the model on the host"
            ),
        });
    }
    Ok(())
}

/// Forward + optional backward builder (mirrors `ops::with_grad`).
fn with_grad<FR, FB>(forward: FR, requires: bool, build: FB) -> Result<Var>
where
    FR: FnOnce() -> Result<Tensor>,
    FB: FnOnce(&Tensor) -> History,
{
    let data = forward()?;
    if !requires {
        return Ok(Var::from_tensor(data, false));
    }
    let hist = build(&data);
    Ok(make_var(data, Some(hist)))
}

// ---------------------------------------------------------------------------
// Shape ops needed by the transformer stack
// ---------------------------------------------------------------------------

/// Tile one axis: `[..., D, ...] -> [..., D * times, ...]` (each slice
/// repeated `times` times consecutively — GQA KV-head expansion).
///
/// Backward: sum each group of `times` consecutive slices.
pub fn tile_axis(x: &Var, axis: usize, times: usize) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().tile_axis(axis, times),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                // tile maps out axis j to source j / times, i.e. the tiled
                // axis decomposes as [D, times]: reshape then sum over the
                // inserted `times` axis (position axis + 1).
                let mut dims = g.dims().to_vec();
                if dims[axis] % times != 0 {
                    return Err(Error::InvalidArgument(format!(
                        "tile_axis backward: grad dim {} not divisible by {times}",
                        dims[axis]
                    )));
                }
                dims[axis] /= times;
                dims.insert(axis + 1, times);
                let r = g.reshape(dims)?;
                let s = r.sum_axis(axis + 1, false)?;
                Ok(vec![Some(s)])
            }),
        },
    )
}

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

/// SiLU: `x * sigmoid(x)`. Backward: `g * sigmoid(x) * (1 + x (1 - sigmoid(x)))`.
pub fn silu(x: &Var) -> Result<Var> {
    let x = x.clone();
    let xd = x.data().clone();
    with_grad(
        || x.data().silu(),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                let sig = xd.sigmoid()?;
                let one_minus = sig.rsub_scalar(1.0)?;
                let dd = sig.mul(&one_minus)?;
                let sprime = sig.add(&xd.mul(&dd)?)?;
                Ok(vec![Some(g.mul(&sprime)?)])
            }),
        },
    )
}

/// GELU (GPT-2 "gelu_new", tanh approximation):
/// `0.5 x (1 + tanh(t))`, `t = sqrt(2/pi) (x + 0.044715 x^3)`.
///
/// Backward (hand-derived):
/// `dy = g * [0.5 (1 + tanh t) + 0.5 x (1 - tanh^2 t) c (1 + 3 a x^2)]`
/// with `c = sqrt(2/pi)`, `a = 0.044715`.
pub fn gelu_new(x: &Var) -> Result<Var> {
    let x = x.clone();
    let xd = x.data().clone();
    with_grad(
        || x.data().gelu_new(),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                const C: f64 = 0.7978845608028654; // sqrt(2/pi)
                const A: f64 = 0.044715;
                let x2 = xd.mul(&xd)?;
                let x3 = x2.mul(&xd)?;
                let t = xd.add(&x3.mul_scalar(A)?)?.mul_scalar(C)?;
                let th = t.tanh()?;
                let one_plus = th.add_scalar(1.0)?;
                let sech2 = th.mul(&th)?.rsub_scalar(1.0)?; // 1 - tanh^2
                let dt_dx = x2.mul_scalar(3.0 * A)?.add_scalar(1.0)?.mul_scalar(C)?;
                // 0.5(1 + tanh t) + 0.5 x sech^2 t dt/dx
                let sprime = one_plus
                    .add(&xd.mul(&sech2)?.mul(&dt_dx)?)?
                    .mul_scalar(0.5)?;
                Ok(vec![Some(g.mul(&sprime)?)])
            }),
        },
    )
}

/// SwiGLU: `silu(gate) * up` (identical shapes).
///
/// Backward: `dgate = g * up * silu'(gate)`, `dup = g * silu(gate)`.
pub fn swiglu(gate: &Var, up: &Var) -> Result<Var> {
    let (gate, up) = (gate.clone(), up.clone());
    let (gd, ud) = (gate.data().clone(), up.data().clone());
    with_grad(
        || tnn::swiglu(&gate.data(), &up.data()),
        gate.requires_grad() || up.requires_grad(),
        |_| History {
            parents: vec![gate.clone(), up.clone()],
            backward: Box::new(move |g| {
                let sig = gd.sigmoid()?;
                let one_minus = sig.rsub_scalar(1.0)?;
                let dd = sig.mul(&one_minus)?;
                let sprime = sig.add(&gd.mul(&dd)?)?;
                let act = gd.silu()?; // silu(gate)
                let dup = g.mul(&act)?;
                let dgate = g.mul(&ud)?.mul(&sprime)?;
                Ok(vec![Some(dgate), Some(dup)])
            }),
        },
    )
}

// ---------------------------------------------------------------------------
// Normalization
// ---------------------------------------------------------------------------

/// RMSNorm over the last dim: `y = x / sqrt(mean(x^2) + eps) * w`.
///
/// Hand-derived backward (D = last dim, `r = 1/sqrt(ms + eps)`,
/// `g~ = g * w`):
///
/// ```text
/// dx = r * g~  -  x * r^3 * sum_last(g~ * x) / D
/// dw = sum_over_leading(g * x * r)
/// ```
pub fn rms_norm(x: &Var, weight: &Var, eps: f64) -> Result<Var> {
    let (x, w) = (x.clone(), weight.clone());
    let rank = x.dims().len();
    let last = rank - 1;
    let d = x.dims()[last];
    let numel = x.numel();
    // Snapshot the data up front: the backward closure must own its
    // captures (the forward closure still borrows `x`/`w`).
    let (xd, wd) = (x.data().clone(), w.data().clone());
    with_grad(
        || x.data().rms_norm(&w.data(), eps),
        x.requires_grad() || w.requires_grad(),
        |_| History {
            parents: vec![x.clone(), w.clone()],
            backward: Box::new(move |g| {
                let last = g.dims().len() - 1;
                // r (and r^3) from the saved input.
                let ms = xd.mul(&xd)?.mean_axis(last, true)?;
                let denom = ms.add_scalar(eps)?.sqrt()?;
                let ones = crate::var::ones_like(&denom)?;
                let inv = ones.div(&denom)?; // [..., 1]
                let inv3 = inv.mul(&inv)?.mul(&inv)?;
                // dx = r * g~ - x * r^3 * sum_last(g~ * x) / D
                let gt = g.mul(&wd)?; // g~
                let s = gt.mul(&xd)?.sum_axis(last, true)?;
                let a = gt.mul(&inv)?;
                let b = xd.mul(&s)?.mul(&inv3)?.div_scalar(d as f64)?;
                let dx = a.sub(&b)?;
                // dw = sum over all leading dims of g * (x * r).
                let xr = xd.mul(&inv)?;
                let gxr = g.mul(&xr)?;
                let dw = if rank == 1 {
                    gxr
                } else {
                    let rows = numel / d;
                    gxr.reshape(vec![rows, d])?.sum_axis(0, false)?
                };
                Ok(vec![Some(dx), Some(dw)])
            }),
        },
    )
}

/// LayerNorm over the last dim (GPT-2 semantics, biased variance):
/// `y = (x - mean) / sqrt(var + eps) * weight + bias`.
///
/// Hand-derived backward with `xhat = x - mu`, `r = 1/sqrt(var + eps)`,
/// `D` the last dim, `u = g * weight`:
///
/// ```text
/// dx = r*u  -  (r / D) sum(u)  -  (r^3 / D) xhat * sum(u * xhat)
/// dw = sum_over_leading(g * xhat * r)
/// db = sum_over_leading(g)
/// ```
pub fn layer_norm(x: &Var, weight: &Var, bias: &Var, eps: f64) -> Result<Var> {
    let (x, w, b) = (x.clone(), weight.clone(), bias.clone());
    let rank = x.dims().len();
    let last = rank - 1;
    let d = x.dims()[last];
    let numel = x.numel();
    let (xd, wd) = (x.data().clone(), w.data().clone());
    with_grad(
        || x.data().layer_norm(&w.data(), &b.data(), eps),
        x.requires_grad() || w.requires_grad() || b.requires_grad(),
        |_| History {
            parents: vec![x.clone(), w.clone(), b.clone()],
            backward: Box::new(move |g| {
                let last = g.dims().len() - 1;
                // Recompute the statistics from the saved input.
                let mu = xd.mean_axis(last, true)?;
                let xhat = xd.sub(&mu)?;
                let var = xhat.mul(&xhat)?.mean_axis(last, true)?;
                let denom = var.add_scalar(eps)?.sqrt()?;
                let ones = crate::var::ones_like(&denom)?;
                let r = ones.div(&denom)?; // [..., 1]
                let r3 = r.mul(&r)?.mul(&r)?;
                // u = g * w; row-wise (keepdim) sums.
                let u = g.mul(&wd)?;
                let s1 = u.sum_axis(last, true)?;
                let s2 = u.mul(&xhat)?.sum_axis(last, true)?;
                // dx = r*u - (r/D) sum(u) - (r^3/D) xhat * sum(u*xhat)
                let t1 = u.mul(&r)?;
                let t2 = s1.mul(&r)?.div_scalar(d as f64)?;
                let t3 = s2.mul(&r3)?.mul(&xhat)?.div_scalar(d as f64)?;
                let dx = t1.sub(&t2)?.sub(&t3)?;
                // dw = sum over leading dims of g * xhat * r.
                let gxr = g.mul(&xhat)?.mul(&r)?;
                let dw = if rank == 1 {
                    gxr
                } else {
                    let rows = numel / d;
                    gxr.reshape(vec![rows, d])?.sum_axis(0, false)?
                };
                // db = sum over leading dims of g.
                let db = if rank == 1 {
                    g.clone()
                } else {
                    let rows = numel / d;
                    g.reshape(vec![rows, d])?.sum_axis(0, false)?
                };
                Ok(vec![Some(dx), Some(dw), Some(db)])
            }),
        },
    )
}

// ---------------------------------------------------------------------------
// Position embeddings
// ---------------------------------------------------------------------------

/// Rotary position embedding with positions `0..seq` (rotate-half pairing;
/// see [`Tensor::rope`]).
///
/// Backward: rotations are orthogonal, so the gradient is the *same
/// transform with negated angles* — [`Tensor::rope_positions`] with
/// `-position`.
pub fn rope(x: &Var, theta: f64) -> Result<Var> {
    let x = x.clone();
    let seq = x.dims()[x.dims().len() - 2];
    with_grad(
        || x.data().rope(theta),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                let inv: Vec<i64> = (0..seq as i64).map(|s| -s).collect();
                Ok(vec![Some(g.rope_positions(&inv, theta)?)])
            }),
        },
    )
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// Scaled dot-product attention (composite, differentiable, GQA + causal).
///
/// Layouts match the CPU reference `t4_tensor::nn::attention`:
/// `q [B, Hq, S, Dh]`, `k`/`v [B, Hkv, S, Dh]` → `[B, Hq, S, Dh]`.
pub fn attention(q: &Var, k: &Var, v: &Var, causal: bool) -> Result<Var> {
    attention_with_mask(q, k, v, None, causal)
}

/// Scaled dot-product attention with an optional **additive** mask.
///
/// `mask` is a constant f32 tensor added to the scores before softmax:
/// `0` where attention is allowed, `-inf` where it is not. Accepted
/// shapes are `[B, S, S]`, `[B, 1, S, S]` or `[B, Hq, S, S]` (broadcast
/// over query heads). This is how padding and packed-conversation
/// boundaries are enforced in v1.0.2; the mask carries no gradient.
pub fn attention_with_mask(
    q: &Var,
    k: &Var,
    v: &Var,
    mask: Option<&Tensor>,
    causal: bool,
) -> Result<Var> {
    use crate::ops::{add, batched_matmul, mul_scalar, reshape, softmax, transpose};

    for (t, name) in [(&q.data(), "q"), (&k.data(), "k"), (&v.data(), "v")] {
        if t.shape().rank() != 4 {
            return Err(Error::InvalidArgument(format!(
                "attention: {name} must be rank 4 [batch, heads, seq, head_dim]"
            )));
        }
    }
    let (b, hq, s, dh) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let hk = k.dims()[1];
    if k.dims()[0] != b
        || v.dims()[0] != b
        || k.dims()[2] != s
        || v.dims()[2] != s
        || k.dims()[3] != dh
        || v.dims()[3] != dh
    {
        return Err(Error::ShapeMismatch {
            expected: q.dims(),
            actual: k.dims(),
            context: "attention: batch, seq and head_dim must agree across q/k/v".into(),
        });
    }
    if hq < hk || hq % hk != 0 {
        return Err(Error::InvalidArgument(format!(
            "attention: q_heads {hq} must be a positive multiple of kv_heads {hk} (GQA)"
        )));
    }
    let group = hq / hk;

    let kx = if group == 1 {
        k.clone()
    } else {
        tile_axis(k, 1, group)?
    };
    let vx = if group == 1 {
        v.clone()
    } else {
        tile_axis(v, 1, group)?
    };

    let q2 = reshape(q, vec![b * hq, s, dh])?;
    let k2 = reshape(&kx, vec![b * hq, s, dh])?;
    let v2 = reshape(&vx, vec![b * hq, s, dh])?;

    let kt = transpose(&k2, 1, 2)?;
    let mut scores = batched_matmul(&q2, &kt)?;
    scores = mul_scalar(&scores, 1.0 / (dh as f64).sqrt())?;
    if causal {
        let mask = tnn::causal_additive_mask(s, s, q.dtype())?;
        // Constant mask: upload it to the scores' device when the graph is
        // device-resident (the one legitimate implicit transfer).
        let mask = mask.to_device(scores.data().device())?;
        let mask = Var::from_tensor(mask, false);
        scores = add(&scores, &mask)?;
    }
    if let Some(mask) = mask {
        let expanded = expand_attention_mask(mask, b, hq, s)?;
        let expanded = if expanded.dtype() == q.dtype() {
            expanded
        } else {
            expanded.to_dtype(q.dtype())?
        };
        let expanded = expanded.to_device(scores.data().device())?;
        let m = Var::from_tensor(expanded, false);
        scores = add(&scores, &m)?;
    }
    let attn = softmax(&scores)?;
    let out = batched_matmul(&attn, &v2)?;
    reshape(&out, vec![b, hq, s, dh])
}

/// Expand an additive attention mask to `[B*Hq, S, S]` for the folded
/// batched-matmul layout.
fn expand_attention_mask(mask: &Tensor, b: usize, hq: usize, s: usize) -> Result<Tensor> {
    let dims = mask.dims();
    let vals = mask.to_f64s();
    let mut out = vec![0.0f64; b * hq * s * s];
    let read = |bi: usize, hi: usize, qi: usize, ki: usize| -> Result<f64> {
        let idx = match dims.len() {
            2 => {
                if dims != [s, s] {
                    return Err(Error::InvalidArgument(format!(
                        "attention mask rank 2 must be [seq, seq], got {dims:?}"
                    )));
                }
                qi * s + ki
            }
            3 => {
                if dims[0] != b || dims[1] != s || dims[2] != s {
                    return Err(Error::InvalidArgument(format!(
                        "attention mask rank 3 must be [batch, seq, seq], got {dims:?}"
                    )));
                }
                (bi * s + qi) * s + ki
            }
            4 => {
                if dims[0] != b || dims[2] != s || dims[3] != s || (dims[1] != 1 && dims[1] != hq) {
                    return Err(Error::InvalidArgument(format!(
                        "attention mask rank 4 must be [batch, 1|heads, seq, seq], got {dims:?}"
                    )));
                }
                let m = if dims[1] == 1 { 0 } else { hi };
                ((bi * dims[1] + m) * s + qi) * s + ki
            }
            _ => {
                return Err(Error::InvalidArgument(format!(
                    "attention mask must be rank 2, 3 or 4, got {dims:?}"
                )))
            }
        };
        Ok(vals[idx])
    };
    for bi in 0..b {
        for hi in 0..hq {
            for qi in 0..s {
                for ki in 0..s {
                    out[((bi * hq + hi) * s + qi) * s + ki] = read(bi, hi, qi, ki)?;
                }
            }
        }
    }
    Tensor::from_f64s(out, Shape::new(vec![b * hq, s, s])?, DType::F32)
}

/// Rotary position embedding with **per-batch** position ids.
///
/// `positions` is an integer `[batch, seq]` tensor (e.g. `0..len` for each
/// packed conversation, restarting at every boundary). `None` keeps the
/// classic `0..seq` behaviour of [`rope`].
pub fn rope_with_positions(x: &Var, theta: f64, positions: Option<&Tensor>) -> Result<Var> {
    let Some(pos) = positions else {
        return rope(x, theta);
    };
    if pos.shape().rank() != 2 {
        return Err(Error::InvalidArgument(format!(
            "rope_with_positions: positions must be [batch, seq], got {:?}",
            pos.dims()
        )));
    }
    if !pos.dtype().is_integer() {
        return Err(Error::InvalidArgument(
            "rope_with_positions: positions must be an integer tensor".into(),
        ));
    }
    let dims = x.dims();
    if dims.len() != 4 {
        return Err(Error::InvalidArgument(format!(
            "rope_with_positions: input must be [batch, heads, seq, head_dim], got {dims:?}"
        )));
    }
    let (b, _h, s, _d) = (dims[0], dims[1], dims[2], dims[3]);
    if pos.dims() != [b, s] {
        return Err(Error::ShapeMismatch {
            expected: vec![b, s],
            actual: pos.dims().to_vec(),
            context: "rope_with_positions: positions must match [batch, seq]".into(),
        });
    }
    let positions = pos.clone();
    let x = x.clone();
    let pos_vals = positions.to_f64s();
    let pos_i64: Vec<i64> = pos_vals.iter().map(|v| *v as i64).collect();
    fn rope_batched(
        data: &Tensor,
        pos_i64: &[i64],
        b: usize,
        s: usize,
        theta: f64,
        sign: i64,
    ) -> Result<Tensor> {
        if data.is_cuda() {
            let dims = data.dims().to_vec();
            let (heads, dim) = (dims[1], dims[3]);
            let positions: Vec<i64> = pos_i64.iter().map(|v| sign * v).collect();
            let src = data.to_contiguous()?;
            let backend = t4_tensor::device_backend()?;
            let buf = backend.rope(&src.device_view()?, b, heads, s, dim, theta, &positions)?;
            return Tensor::from_cuda(buf, data.shape().clone());
        }
        let mut rows: Vec<Tensor> = Vec::with_capacity(b);
        for bi in 0..b {
            let slice = data.slice(0, bi, bi + 1)?;
            let p: Vec<i64> = pos_i64[bi * s..(bi + 1) * s]
                .iter()
                .map(|v| sign * v)
                .collect();
            rows.push(slice.rope_positions(&p, theta)?);
        }
        if rows.len() == 1 {
            Ok(rows.pop().unwrap())
        } else {
            let refs: Vec<&Tensor> = rows.iter().collect();
            t4_tensor::ops::concat(&refs, 0)
        }
    }
    let pos_fwd = pos_i64.clone();
    let pos_bwd = pos_i64;
    with_grad(
        || rope_batched(&x.data(), &pos_fwd, b, s, theta, 1),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                Ok(vec![Some(rope_batched(g, &pos_bwd, b, s, theta, -1)?)])
            }),
        },
    )
}

/// Flash-Attention style attention (Phase 8): the fused CPU flash kernel
/// under a hand-written tile-recompute backward.
///
/// Forward: [`tnn::flash_attention`] (online softmax over tiles — the
/// `[S, S]` matrix never materializes). Backward: the FlashAttention-2
/// scheme — recompute `(out, lse)` from the parents' data, then
/// [`tnn::flash_attention_backward`] with the incoming gradient (the
/// recompute-in-backward is the flash backward's *design*, not an
/// approximation). Layouts/GQA/causal semantics are exactly [`attention`]'s,
/// and the tests assert both the forward match against [`attention`] and
/// gradient equality against the composite's gradients.
pub fn flash_attention(q: &Var, k: &Var, v: &Var, causal: bool) -> Result<Var> {
    require_host(&[q, k, v], "flash_attention")?;
    let (q, k, v) = (q.clone(), k.clone(), v.clone());
    let requires = q.requires_grad() || k.requires_grad() || v.requires_grad();
    // Data snapshots for the backward closure (the crate convention: leaf
    // data is unchanged between forward and backward within a step).
    let (qd, kd, vd) = (q.data().clone(), k.data().clone(), v.data().clone());
    with_grad(
        || Ok(tnn::flash_attention_parts(&q.data(), &k.data(), &v.data(), causal)?.0),
        requires,
        |_out| History {
            parents: vec![q.clone(), k.clone(), v.clone()],
            backward: Box::new(move |g| {
                // Recompute (out, lse): the flash backward is a recompute
                // algorithm by design (FlashAttention-2 backward).
                let (out, lse) = tnn::flash_attention_parts(&qd, &kd, &vd, causal)?;
                let (dq, dk, dv) =
                    tnn::flash_attention_backward(&qd, &kd, &vd, &out, &lse, g, causal)?;
                Ok(vec![Some(dq), Some(dk), Some(dv)])
            }),
        },
    )
}

// ---------------------------------------------------------------------------
// Phase 8: fused kernels with hand-derived backwards
// ---------------------------------------------------------------------------

/// One-pass fused SwiGLU (Phase 8): forward via [`tnn::swiglu_fused`];
/// backward hand-derived —
/// `dgate = g ⊙ up ⊙ silu'(gate)`, `dup = g ⊙ silu(gate)` — identical in
/// form to the composite [`swiglu`]'s rule (the fused forward rounds once
/// instead of twice, so the grads match within the storage dtype's ulp).
pub fn swiglu_fused(gate: &Var, up: &Var) -> Result<Var> {
    require_host(&[gate, up], "swiglu_fused")?;
    let (gate, up) = (gate.clone(), up.clone());
    let (gd, ud) = (gate.data().clone(), up.data().clone());
    with_grad(
        || tnn::swiglu_fused(&gate.data(), &up.data()),
        gate.requires_grad() || up.requires_grad(),
        |_| History {
            parents: vec![gate.clone(), up.clone()],
            backward: Box::new(move |g| {
                let sig = gd.sigmoid()?;
                let one_minus = sig.rsub_scalar(1.0)?;
                let dd = sig.mul(&one_minus)?;
                let sprime = sig.add(&gd.mul(&dd)?)?;
                let act = gd.silu()?; // silu(gate)
                let dup = g.mul(&act)?;
                let dgate = g.mul(&ud)?.mul(&sprime)?;
                Ok(vec![Some(dgate), Some(dup)])
            }),
        },
    )
}

/// One-pass fused residual RMSNorm (Phase 8): `y = x + w ⊙ x̂` with
/// `x̂ = x / sqrt(mean(x²) + eps)`; forward via [`tnn::rmsnorm_residual`].
///
/// Hand-derived backward (D = last dim, `r = 1/sqrt(ms + eps)`, `g~ = g ⊙
/// w` — the gradient wrt `x̂`, the [`rms_norm`] rule plus the identity
/// bypass):
///
/// ```text
/// dx = g + r*g~  -  x * r^3 * sum_last(g~ * x) / D
/// dw = sum_over_leading(g * x * r)
/// ```
pub fn rmsnorm_residual(x: &Var, weight: &Var, eps: f64) -> Result<Var> {
    require_host(&[x, weight], "rmsnorm_residual")?;
    let (x, w) = (x.clone(), weight.clone());
    let rank = x.dims().len();
    let last = rank - 1;
    let d = x.dims()[last];
    let numel = x.numel();
    let (xd, wd) = (x.data().clone(), w.data().clone());
    with_grad(
        || tnn::rmsnorm_residual(&x.data(), &w.data(), eps),
        x.requires_grad() || w.requires_grad(),
        |_| History {
            parents: vec![x.clone(), w.clone()],
            backward: Box::new(move |g| {
                let last = g.dims().len() - 1;
                let d_g = g.dims()[last];
                // r (and r^3) from the saved input.
                let ms = xd.mul(&xd)?.mean_axis(last, true)?;
                let denom = ms.add_scalar(eps)?.sqrt()?;
                let ones = crate::var::ones_like(&denom)?;
                let inv = ones.div(&denom)?; // [..., 1]
                let inv3 = inv.mul(&inv)?.mul(&inv)?;
                // dx = g + (r*g~  -  x * r^3 * sum_last(g~*x)/D)
                let gt = g.mul(&wd)?; // g~
                let s = gt.mul(&xd)?.sum_axis(last, true)?;
                let a = gt.mul(&inv)?;
                let b = xd.mul(&s)?.mul(&inv3)?.div_scalar(d_g as f64)?;
                let dx_xhat = a.sub(&b)?;
                let dx = g.add(&dx_xhat)?;
                // dw = sum over all leading dims of g * (x * r).
                let xr = xd.mul(&inv)?;
                let gxr = g.mul(&xr)?;
                let dw = if rank == 1 {
                    gxr
                } else {
                    let rows = numel / d;
                    gxr.reshape(vec![rows, d])?.sum_axis(0, false)?
                };
                Ok(vec![Some(dx), Some(dw)])
            }),
        },
    )
}

/// One-pass fused LoRA linear (Phase 8):
/// `out = x @ Wᵀ + scale · (x @ Aᵀ) @ Bᵀ`; forward via
/// [`tnn::lora_linear_fused`]. Backward hand-derived from the chain
/// (with `T = x @ Aᵀ`, `dY` the incoming gradient):
///
/// ```text
/// dX = dY @ W + scale · (dY @ B) @ A
/// dW = dYᵀ @ x          dA = scale · (dY @ B)ᵀ @ x
/// dB = scale · dYᵀ @ T
/// ```
///
/// computed on f64-widened tensors inside the closure (the same matmul
/// engine the forward uses), returned in the parents' dtypes. Gradients
/// match the composite chain's within the storage dtype's ulp.
pub fn lora_linear_fused(x: &Var, w: &Var, a: &Var, b: &Var, scale: f64) -> Result<Var> {
    require_host(&[x, w, a, b], "lora_linear_fused")?;
    let (x, w, a, b) = (x.clone(), w.clone(), a.clone(), b.clone());
    let requires = x.requires_grad() || w.requires_grad() || a.requires_grad() || b.requires_grad();
    // Data snapshots for the backward closure (crate convention).
    let (xd, wd, ad, bd) = (
        x.data().clone(),
        w.data().clone(),
        a.data().clone(),
        b.data().clone(),
    );
    let (xdt, wdt, adt, bdt) = (x.dtype(), w.dtype(), a.dtype(), b.dtype());
    with_grad(
        || tnn::lora_linear_fused(&x.data(), &w.data(), &a.data(), &b.data(), scale),
        requires,
        |_out| History {
            parents: vec![x.clone(), w.clone(), a.clone(), b.clone()],
            backward: Box::new(move |g| {
                use t4_core::DType;
                let xf = xd.to_dtype(DType::F64)?;
                let wf = wd.to_dtype(DType::F64)?;
                let af = ad.to_dtype(DType::F64)?;
                let bf = bd.to_dtype(DType::F64)?;
                let gf = g.to_dtype(DType::F64)?;

                // dT = scale · (dY @ B): [n, rank].
                let dt = gf.matmul(&bf)?.mul_scalar(scale)?;
                // dX = dY @ W + dT @ A.
                let dx = gf.matmul(&wf)?.add(&dt.matmul(&af)?)?;
                // dW = dYᵀ @ x.
                let dw = gf.t()?.matmul(&xf)?;
                // dA = dTᵀ @ x.
                let da = dt.t()?.matmul(&xf)?;
                // dB = scale · dYᵀ @ (x @ Aᵀ).
                let t = xf.matmul(&af.t()?)?;
                let db = gf.t()?.matmul(&t)?.mul_scalar(scale)?;

                let mk = |t_: Tensor, dt: DType| -> Result<Tensor> {
                    if t_.dtype() == dt {
                        Ok(t_)
                    } else {
                        t_.to_dtype(dt)
                    }
                };
                Ok(vec![
                    Some(mk(dx, xdt)?),
                    Some(mk(dw, wdt)?),
                    Some(mk(da, adt)?),
                    Some(mk(db, bdt)?),
                ])
            }),
        },
    )
}

// ---------------------------------------------------------------------------
// Embedding (gather)
// ---------------------------------------------------------------------------

/// Token embedding lookup: `ids` (integer tensor, any rank) gathered from a
/// `weight` matrix `[vocab, dim]` → output `ids.shape + [dim]`.
///
/// `ids` carries no gradient (it is discrete); the backward is a
/// scatter-add of the output gradient into the touched weight rows — the
/// numerical core of the embedding autograd in every framework, written
/// from first principles here.
pub fn embedding(ids: &Tensor, weight: &Var) -> Result<Var> {
    if !ids.dtype().is_integer() {
        return Err(Error::InvalidArgument(format!(
            "embedding: ids must be an integer tensor, got {}",
            ids.dtype()
        )));
    }
    if weight.data().shape().rank() != 2 {
        return Err(Error::InvalidArgument(format!(
            "embedding: weight must be rank 2 [vocab, dim], got rank {}",
            weight.data().shape().rank()
        )));
    }
    if !weight.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: weight.dtype(),
            context: "embedding: weight must be a float dtype".into(),
        });
    }
    let (vocab, dim) = (weight.dims()[0], weight.dims()[1]);
    let wd = weight.data().to_contiguous()?;
    let idv = ids.to_f64s();
    for &i in idv.iter() {
        if i < 0.0 || i >= vocab as f64 {
            return Err(Error::InvalidArgument(format!(
                "embedding: id {i} out of range for vocab {vocab}"
            )));
        }
    }
    if weight.data().is_cuda() {
        let ids_i64: Vec<i64> = idv.iter().map(|&v| v as i64).collect();
        let wd = weight.data().to_contiguous()?;
        let backend = t4_tensor::device_backend()?;
        let buf = backend.gather_rows(&wd.device_view()?, &ids_i64, dim)?;
        let mut out_dims = ids.dims().to_vec();
        out_dims.push(dim);
        let data = Tensor::from_cuda(buf, Shape::new(out_dims)?)?;
        if !weight.requires_grad() {
            return Ok(Var::from_tensor(data, false));
        }
        let hist = History {
            parents: vec![weight.clone()],
            backward: Box::new(move |g| {
                let gc = g.to_contiguous()?;
                let backend = t4_tensor::device_backend()?;
                let buf = backend.scatter_add_rows(&gc.device_view()?, &ids_i64, vocab, dim)?;
                Ok(vec![Some(Tensor::from_cuda(
                    buf,
                    Shape::new(vec![vocab, dim])?,
                )?)])
            }),
        };
        return Ok(make_var(data, Some(hist)));
    }

    let mut out = vec![0.0f64; ids.numel() * dim];
    for (p, &i) in idv.iter().enumerate() {
        let row = i as usize;
        for c in 0..dim {
            out[p * dim + c] = wd.storage().get_f64(row * dim + c);
        }
    }
    let mut out_dims = ids.dims().to_vec();
    out_dims.push(dim);
    let data = Tensor::from_f64s(out, Shape::new(out_dims)?, weight.dtype())?;

    if !weight.requires_grad() {
        return Ok(Var::from_tensor(data, false));
    }
    let hist = History {
        parents: vec![weight.clone()],
        backward: Box::new(move |g| {
            // scatter-add: dw[r, c] += g[p, c] for every p with ids[p] = r.
            let gv = g.to_f64s();
            let mut dw = vec![0.0f64; vocab * dim];
            for (p, &i) in idv.iter().enumerate() {
                let row = (i as usize) * dim;
                for c in 0..dim {
                    dw[row + c] += gv[p * dim + c];
                }
            }
            let dw = Tensor::from_f64s(dw, Shape::new(vec![vocab, dim])?, g.dtype())?;
            Ok(vec![Some(dw)])
        }),
    };
    Ok(make_var(data, Some(hist)))
}

// ---------------------------------------------------------------------------
// Losses (Phase 5: the training engine's objective)
// ---------------------------------------------------------------------------

/// Device (CUDA) cross-entropy: the fused kernel computes the per-row
/// loss, the mean stays on the device, and the backward is the fused
/// `softmax - onehot` kernel scaled by the incoming seed.
///
/// `ignore` is the masked variant's label to skip (the mean is over kept
/// rows only, exactly like the CPU reference).
fn cross_entropy_device(
    logits: &Var,
    targets: &Tensor,
    ignore: Option<i64>,
    ldim: &[usize],
    rows: usize,
    vocab: usize,
) -> Result<Var> {
    let tvals = targets.to_contiguous()?.to_f64s();
    let tids: Vec<i64> = tvals
        .iter()
        .map(|&t| {
            let ti = t as i64;
            if Some(ti) != ignore && (ti < 0 || ti >= vocab as i64) {
                return Err(Error::InvalidArgument(format!(
                    "cross_entropy: target {ti} out of range for vocab {vocab}"
                )));
            }
            Ok(ti)
        })
        .collect::<Result<Vec<_>>>()?;
    if tids.len() != rows {
        return Err(Error::ShapeMismatch {
            expected: vec![rows],
            actual: vec![tids.len()],
            context: "cross_entropy: one target per row".into(),
        });
    }

    let backend = t4_tensor::device_backend()?;
    let logits_c = logits.data().to_contiguous()?;
    let (loss_rows, kept) =
        backend.cross_entropy(&logits_c.device_view()?, &tids, rows, vocab, ignore)?;
    if kept == 0 {
        return Err(Error::InvalidArgument(
            "cross_entropy: every target is the ignore index — the batch has no training \
             positions (check the label masking)"
                .into(),
        ));
    }
    let loss_rows = Tensor::from_cuda(loss_rows, Shape::new(vec![rows])?)?;
    let mean = loss_rows
        .sum_all()?
        .div_scalar(kept as f64)?
        .reshape(vec![1])?;

    if !logits.requires_grad() {
        return Ok(Var::from_tensor(mean, false));
    }
    let logits_var = logits.clone();
    let ldim_owned = ldim.to_vec();
    let hist = History {
        parents: vec![logits_var.clone()],
        backward: Box::new(move |g| {
            let seed = if g.numel() == 1 {
                g.item_f64()?
            } else {
                return Err(Error::InvalidArgument(format!(
                    "cross_entropy backward: expected a scalar seed, got shape {:?}",
                    g.dims()
                )));
            };
            let backend = t4_tensor::device_backend()?;
            let src = logits_var.data().to_contiguous()?;
            let buf = backend.cross_entropy_backward(
                &src.device_view()?,
                &tids,
                rows,
                vocab,
                ignore,
                seed / kept as f64,
            )?;
            let d = Tensor::from_cuda(buf, Shape::new(vec![rows, vocab])?)?;
            let d = if ldim_owned.len() == 2 {
                d
            } else {
                d.reshape(ldim_owned.clone())?
            };
            Ok(vec![Some(d)])
        }),
    };
    Ok(Var::from_parts(mean, true, Some(hist)))
}

/// Mean cross-entropy over the last (class) dimension: `logits` `[..., V]`
/// (any float dtype) against integer `targets` of the leading shape →
/// scalar `-log softmax(logits)[target]`, averaged over all positions.
///
/// This is the objective the causal-LM trainer minimizes. The forward is,
/// per position, `logsumexp(row) - row[target]` (computed in widened f64
/// with max-subtraction); the backward is the classic hand-derived form
///
/// ```text
/// dL/dlogits[i, v] = (softmax(logits[i])[v] - 1{v == target_i}) / N
/// ```
///
/// (`targets` are discrete constants and carry no gradient — exactly like
/// [`embedding`]'s ids). Gradient-checked against central differences in
/// the tests below.
pub fn cross_entropy_last(logits: &Var, targets: &Tensor) -> Result<Var> {
    if !logits.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: logits.dtype(),
            context: "cross_entropy_last: logits must be a float dtype".into(),
        });
    }
    if !targets.dtype().is_integer() {
        return Err(Error::InvalidArgument(format!(
            "cross_entropy_last: targets must be an integer tensor, got {}",
            targets.dtype()
        )));
    }
    let ldim = logits.dims();
    if ldim.len() < 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1],
            actual: ldim,
            context: "cross_entropy_last: logits must be rank >= 2 [..., vocab]".into(),
        });
    }
    let lead: Vec<usize> = ldim[..ldim.len() - 1].to_vec();
    if targets.dims() != lead {
        return Err(Error::ShapeMismatch {
            expected: lead,
            actual: targets.dims().to_vec(),
            context: "cross_entropy_last: targets must match logits' leading shape".into(),
        });
    }
    let vocab = *ldim.last().unwrap();
    let rows = lead.iter().product::<usize>();
    if rows == 0 || vocab == 0 {
        return Err(Error::InvalidArgument(
            "cross_entropy_last: empty logits".into(),
        ));
    }

    if logits.data().is_cuda() {
        return cross_entropy_device(logits, targets, None, &ldim, rows, vocab);
    }

    let lvals = logits.data().to_contiguous()?.to_f64s();
    let tvals = targets.to_contiguous()?.to_f64s();
    let tids: Vec<usize> = tvals
        .iter()
        .map(|&t| {
            let ti = t as i64;
            if ti < 0 || ti >= vocab as i64 {
                return Err(Error::InvalidArgument(format!(
                    "cross_entropy_last: target {ti} out of range for vocab {vocab}"
                )));
            }
            Ok(ti as usize)
        })
        .collect::<Result<Vec<_>>>()?;

    // Forward: per row, lse(x) - x[target] (max-subtracted), averaged.
    let mut total = 0.0f64;
    for i in 0..rows {
        let row = &lvals[i * vocab..(i + 1) * vocab];
        let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut z = 0.0f64;
        for &x in row.iter() {
            z += (x - m).exp();
        }
        total += m + z.ln() - row[tids[i]];
    }
    let mean = total / rows as f64;
    let data = Tensor::from_f64s(vec![mean], Shape::new(vec![1])?, logits.dtype())?;

    if !logits.requires_grad() {
        return Ok(Var::from_tensor(data, false));
    }

    let logits_var = logits.clone();
    let grad_dtype = logits.dtype();
    let n = rows;
    let hist = History {
        parents: vec![logits_var.clone()],
        backward: Box::new(move |g| {
            // dL/dlogits = (softmax(row) - onehot(target)) / N, scaled by
            // the incoming seed (a scalar for a scalar loss).
            let scale = if g.is_scalar() {
                g.item_f64()?
            } else if g.numel() == 1 {
                g.to_f64s()[0]
            } else {
                return Err(Error::InvalidArgument(format!(
                    "cross_entropy_last backward: expected a scalar seed, got shape {:?}",
                    g.dims()
                )));
            } / n as f64;
            // Recompute the softmax rows (the tape carries no activations).
            let lvals = logits_var.data().to_contiguous()?.to_f64s();
            let mut out = vec![0.0f64; rows * vocab];
            for i in 0..rows {
                let row = &lvals[i * vocab..(i + 1) * vocab];
                let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let mut z = 0.0f64;
                for &x in row.iter() {
                    z += (x - m).exp();
                }
                let inv_z = 1.0 / z;
                let base = i * vocab;
                for (v, &x) in row.iter().enumerate() {
                    out[base + v] = (x - m).exp() * inv_z * scale;
                }
                out[base + tids[i]] -= scale;
            }
            let d = Tensor::from_f64s(out, Shape::new(vec![rows, vocab])?, grad_dtype)?;
            // The parent might be rank > 2: reshape to the original shape
            // (row-major order is preserved by the flattening above).
            let d = if ldim.len() == 2 {
                d
            } else {
                d.reshape(ldim.clone())?
            };
            Ok(vec![Some(d)])
        }),
    };
    Ok(make_var(data, Some(hist)))
}

/// Causal-LM loss: next-token prediction. `logits` `[B, S, V]` against
/// `labels` `[B, S]` — predicts `labels[b, t+1]` from `logits[b, t]`
/// (the standard shift), i.e. [`cross_entropy_last`] of
/// `logits[:, :-1]` against `labels[:, 1:]`.
///
/// Composed from the already-gradient-checked [`crate::ops::narrow`] and
/// [`cross_entropy_last`]; requires `S >= 2`.
pub fn causal_lm_loss(logits: &Var, labels: &Tensor) -> Result<Var> {
    let ld = logits.dims();
    if ld.len() != 3 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1, 1],
            actual: ld,
            context: "causal_lm_loss: logits must be [batch, seq, vocab]".into(),
        });
    }
    if labels.dims().len() != 2 || labels.dims()[0] != ld[0] || labels.dims()[1] != ld[1] {
        return Err(Error::ShapeMismatch {
            expected: vec![ld[0], ld[1]],
            actual: labels.dims().to_vec(),
            context: "causal_lm_loss: labels must be [batch, seq] matching logits".into(),
        });
    }
    if !labels.dtype().is_integer() {
        return Err(Error::InvalidArgument(format!(
            "causal_lm_loss: labels must be an integer tensor, got {}",
            labels.dtype()
        )));
    }
    let s = ld[1];
    if s < 2 {
        return Err(Error::InvalidArgument(format!(
            "causal_lm_loss: seq {s} has no next-token pair to predict (needs >= 2)"
        )));
    }
    let shifted_logits = crate::ops::narrow(logits, 1, 0, s - 1)?;
    let shifted_labels = labels.slice(1, 1, s)?;
    cross_entropy_last(&shifted_logits, &shifted_labels)
}

/// Mean cross-entropy over the last dimension with an **ignore index**.
///
/// Targets equal to `ignore_index` (the reference `-100`) contribute
/// neither to the value nor to the gradient; the mean is over the kept
/// positions only. This is the objective assistant-only fine-tuning needs:
/// prompt tokens are labelled `-100` and the loss is computed over the
/// response tokens alone.
pub fn cross_entropy_last_masked(logits: &Var, targets: &Tensor, ignore_index: i64) -> Result<Var> {
    if !logits.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: logits.dtype(),
            context: "cross_entropy_last_masked: logits must be a float dtype".into(),
        });
    }
    if !targets.dtype().is_integer() {
        return Err(Error::InvalidArgument(format!(
            "cross_entropy_last_masked: targets must be an integer tensor, got {}",
            targets.dtype()
        )));
    }
    let ldim = logits.dims();
    if ldim.len() < 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1],
            actual: ldim,
            context: "cross_entropy_last_masked: logits must be rank >= 2 [..., vocab]".into(),
        });
    }
    let lead: Vec<usize> = ldim[..ldim.len() - 1].to_vec();
    if targets.dims() != lead {
        return Err(Error::ShapeMismatch {
            expected: lead,
            actual: targets.dims().to_vec(),
            context: "cross_entropy_last_masked: targets must match logits' leading shape".into(),
        });
    }
    let vocab = *ldim.last().unwrap();
    let rows = lead.iter().product::<usize>();
    if rows == 0 || vocab == 0 {
        return Err(Error::InvalidArgument(
            "cross_entropy_last_masked: empty logits".into(),
        ));
    }
    if logits.data().is_cuda() {
        return cross_entropy_device(logits, targets, Some(ignore_index), &ldim, rows, vocab);
    }

    let lvals = logits.data().to_contiguous()?.to_f64s();
    let tvals = targets.to_contiguous()?.to_f64s();
    let mut kept = 0usize;
    let mut total = 0.0f64;
    for i in 0..rows {
        let ti = tvals[i] as i64;
        if ti == ignore_index {
            continue;
        }
        if ti < 0 || ti >= vocab as i64 {
            return Err(Error::InvalidArgument(format!(
                "cross_entropy_last_masked: target {ti} out of range for vocab {vocab} \
                 (or use the ignore index {ignore_index})"
            )));
        }
        let row = &lvals[i * vocab..(i + 1) * vocab];
        let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut z = 0.0f64;
        for &x in row.iter() {
            z += (x - m).exp();
        }
        total += m + z.ln() - row[ti as usize];
        kept += 1;
    }
    if kept == 0 {
        return Err(Error::InvalidArgument(
            "cross_entropy_last_masked: every target is the ignore index — the batch has no \
             training positions (check the label masking)"
                .into(),
        ));
    }
    let data = Tensor::from_f64s(
        vec![total / kept as f64],
        Shape::new(vec![1])?,
        logits.dtype(),
    )?;
    if !logits.requires_grad() {
        return Ok(Var::from_tensor(data, false));
    }
    let logits_var = logits.clone();
    let targets = targets.clone();
    let n = kept;
    let hist = History {
        parents: vec![logits_var.clone()],
        backward: Box::new(move |g| {
            let scale = if g.is_scalar() {
                g.item_f64()?
            } else if g.numel() == 1 {
                g.to_f64s()[0]
            } else {
                return Err(Error::InvalidArgument(format!(
                    "cross_entropy_last_masked backward: expected a scalar seed, got {:?}",
                    g.dims()
                )));
            } / n as f64;
            let lvals = logits_var.data().to_contiguous()?.to_f64s();
            let tvals = targets.to_contiguous()?.to_f64s();
            let mut out = vec![0.0f64; rows * vocab];
            for i in 0..rows {
                let ti = tvals[i] as i64;
                if ti == ignore_index {
                    continue;
                }
                let row = &lvals[i * vocab..(i + 1) * vocab];
                let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let mut z = 0.0f64;
                for &x in row.iter() {
                    z += (x - m).exp();
                }
                let inv_z = 1.0 / z;
                let base = i * vocab;
                for (v, &x) in row.iter().enumerate() {
                    out[base + v] = (x - m).exp() * inv_z * scale;
                }
                out[base + ti as usize] -= scale;
            }
            let d = Tensor::from_f64s(out, Shape::new(vec![rows, vocab])?, logits_var.dtype())?;
            let d = if ldim.len() == 2 {
                d
            } else {
                d.reshape(ldim.clone())?
            };
            Ok(vec![Some(d)])
        }),
    };
    Ok(make_var(data, Some(hist)))
}

/// Causal-LM loss with an ignore index: `logits[:, :-1]` against
/// `labels[:, 1:]`, positions labelled `ignore_index` dropped. The
/// assistant-only objective is exactly this with `-100` prompts.
pub fn causal_lm_loss_masked(logits: &Var, labels: &Tensor, ignore_index: i64) -> Result<Var> {
    let ld = logits.dims();
    if ld.len() != 3 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1, 1],
            actual: ld,
            context: "causal_lm_loss_masked: logits must be [batch, seq, vocab]".into(),
        });
    }
    if labels.dims().len() != 2 || labels.dims()[0] != ld[0] || labels.dims()[1] != ld[1] {
        return Err(Error::ShapeMismatch {
            expected: vec![ld[0], ld[1]],
            actual: labels.dims().to_vec(),
            context: "causal_lm_loss_masked: labels must be [batch, seq]".into(),
        });
    }
    let s = ld[1];
    if s < 2 {
        return Err(Error::InvalidArgument(format!(
            "causal_lm_loss_masked: seq {s} has no next-token pair (needs >= 2)"
        )));
    }
    let shifted_logits = crate::ops::narrow(logits, 1, 0, s - 1)?;
    let shifted_labels = labels.slice(1, 1, s)?;
    cross_entropy_last_masked(&shifted_logits, &shifted_labels, ignore_index)
}

/// Gather the log-probabilities of chosen classes (Phase 10 — the
/// policy-gradient workhorse): `logits` `[..., V]` (any float dtype)
/// against integer `targets` of the leading shape → a tensor of
/// leading shape whose every element is
/// `log_softmax(logits)[target]` — the per-position `log π(a|s)` that
/// DPO, GRPO and PPO's objectives all differentiate.
///
/// This is [`cross_entropy_last`]'s selective sibling (it is literally
/// that op's forward with the mean and negation removed, and the
/// negative of its backward — `d/dx −CE = +logp`):
///
/// ```text
/// dL/dlogits[i, v] = g[i] · (1{v == target_i} − softmax(logits[i])[v])
/// ```
///
/// The gradient direction is *toward* the chosen class — the direction
/// reinforcement maximizes. `targets` are discrete constants and carry
/// no gradient. The softmax rows are recomputed in the backward closure
/// (the tape carries no activations — the doctrine of
/// `cross_entropy_last`). Gradient-checked against central differences
/// in the tests below.
pub fn gather_log_softmax(logits: &Var, targets: &Tensor) -> Result<Var> {
    if !logits.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: logits.dtype(),
            context: "gather_log_softmax: logits must be a float dtype".into(),
        });
    }
    if !targets.dtype().is_integer() {
        return Err(Error::InvalidArgument(format!(
            "gather_log_softmax: targets must be an integer tensor, got {}",
            targets.dtype()
        )));
    }
    let ldim = logits.dims();
    if ldim.len() < 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1],
            actual: ldim,
            context: "gather_log_softmax: logits must be rank >= 2 [..., vocab]".into(),
        });
    }
    let lead: Vec<usize> = ldim[..ldim.len() - 1].to_vec();
    if targets.dims() != lead {
        return Err(Error::ShapeMismatch {
            expected: lead,
            actual: targets.dims().to_vec(),
            context: "gather_log_softmax: targets must match logits' leading shape".into(),
        });
    }
    let vocab = *ldim.last().unwrap();
    let rows = lead.iter().product::<usize>();
    if rows == 0 || vocab == 0 {
        return Err(Error::InvalidArgument(
            "gather_log_softmax: empty logits".into(),
        ));
    }
    let data = logits.data().gather_log_softmax(targets)?;

    if !logits.requires_grad() {
        return Ok(Var::from_tensor(data, false));
    }

    let logits_var = logits.clone();
    let grad_dtype = logits.dtype();
    let tids: Vec<usize> = targets
        .to_contiguous()?
        .to_f64s()
        .iter()
        .map(|&t| {
            let ti = t as i64;
            if ti < 0 || ti >= vocab as i64 {
                return Err(Error::InvalidArgument(format!(
                    "gather_log_softmax: target {ti} out of range for vocab {vocab}"
                )));
            }
            Ok(ti as usize)
        })
        .collect::<Result<Vec<_>>>()?;

    let hist = History {
        parents: vec![logits_var.clone()],
        backward: Box::new(move |g| {
            // dL/dlogits[i, v] = g[i]·(1{v==t_i} − softmax[i, v]): the
            // negative of cross-entropy's rule, weighted per row by the
            // incoming g (not a single scalar seed — this op returns a
            // whole tensor that upstream losses weight per position).
            let gvals = g.to_contiguous()?.to_f64s();
            if gvals.len() != rows {
                return Err(Error::ShapeMismatch {
                    expected: lead.clone(),
                    actual: g.dims().to_vec(),
                    context: "gather_log_softmax backward: incoming gradient must match the \
                               output's leading shape"
                        .into(),
                });
            }
            // Recompute the softmax rows (the tape carries no activations).
            let lvals = logits_var.data().to_contiguous()?.to_f64s();
            let mut out = vec![0.0f64; rows * vocab];
            for i in 0..rows {
                let row = &lvals[i * vocab..(i + 1) * vocab];
                let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let mut z = 0.0f64;
                for &x in row.iter() {
                    z += (x - m).exp();
                }
                let inv_z = 1.0 / z;
                let gi = gvals[i];
                let base = i * vocab;
                for (v, &x) in row.iter().enumerate() {
                    out[base + v] = -(x - m).exp() * inv_z * gi;
                }
                out[base + tids[i]] += gi;
            }
            let d = Tensor::from_f64s(out, Shape::new(vec![rows, vocab])?, grad_dtype)?;
            // The parent might be rank > 2: reshape to the original
            // shape (row-major order is preserved by the flattening).
            let d = if ldim.len() == 2 {
                d
            } else {
                d.reshape(ldim.clone())?
            };
            Ok(vec![Some(d)])
        }),
    };
    Ok(make_var(data, Some(hist)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{mul, sum_all};
    use t4_core::{DType, Shape};

    fn var_f64(data: Vec<f64>, dims: Vec<usize>) -> Var {
        Var::from_tensor(
            Tensor::from_f64s(data, Shape::new(dims).unwrap(), DType::F64).unwrap(),
            true,
        )
    }

    /// Central-difference gradient of a scalar-valued fn w.r.t. x's elements.
    fn num_grad(f: impl Fn(&Var) -> Result<Var>, x0: &Var, h: f64) -> Vec<f64> {
        let dims = x0.dims();
        let base = x0.data().to_f64s();
        (0..base.len())
            .map(|i| {
                let mut up = base.clone();
                up[i] += h;
                let vp = Var::from_tensor(
                    Tensor::from_f64s(up, Shape::new(dims.clone()).unwrap(), DType::F64).unwrap(),
                    true,
                );
                let mut dn = base.clone();
                dn[i] -= h;
                let vd = Var::from_tensor(
                    Tensor::from_f64s(dn, Shape::new(dims.clone()).unwrap(), DType::F64).unwrap(),
                    true,
                );
                let fp = f(&vp).unwrap().data().item_f64().unwrap();
                let fd = f(&vd).unwrap().data().item_f64().unwrap();
                (fp - fd) / (2.0 * h)
            })
            .collect()
    }

    /// Compare autograd vs central differences elementwise.
    fn check_grad(f: impl Fn(&Var) -> Result<Var> + Clone, x0: &Var, tol: f64) {
        x0.zero_grad();
        let y = f(x0).unwrap();
        y.backward().unwrap();
        let got = x0.grad().unwrap().to_f64s();
        let want = num_grad(move |v| f.clone()(v), x0, 1e-6);
        assert_eq!(got.len(), want.len(), "grad shape mismatch");
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= tol * (1.0 + w.abs()),
                "grad mismatch @ {i}: autograd {g} vs numeric {w}"
            );
        }
    }

    // ---- tile_axis ----------------------------------------------------------

    #[test]
    fn gradcheck_tile_axis() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 3, 2]).unwrap(), DType::F64, 61).unwrap(),
            true,
        );
        check_grad(
            |v| {
                let t = tile_axis(v, 1, 2)?; // [2, 6, 2]
                sum_all(&mul(&t, &t)?)
            },
            &x,
            1e-8,
        );
    }

    #[test]
    fn tile_axis_forward_and_nograd() {
        let x = var_f64(vec![1.0, 2.0, 3.0, 4.0], vec![4]);
        let t = tile_axis(&x, 0, 2).unwrap();
        assert_eq!(t.dims(), vec![8]);
        assert_eq!(
            t.data().to_f64s(),
            vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
        );
        // No-grad input produces a detached result.
        let plain = Var::from_tensor(x.data().clone(), false);
        let t2 = tile_axis(&plain, 0, 2).unwrap();
        assert!(!t2.requires_grad());
    }

    // ---- silu / swiglu --------------------------------------------------------

    #[test]
    fn gradcheck_silu() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![5]).unwrap(), DType::F64, 71).unwrap(),
            true,
        );
        check_grad(|v| sum_all(&silu(v)?), &x, 1e-8);
    }

    #[test]
    fn gradcheck_swiglu_both_parents() {
        let gate = Var::from_tensor(
            Tensor::rand(Shape::new(vec![3, 4]).unwrap(), DType::F64, 72).unwrap(),
            true,
        );
        let up = Var::from_tensor(
            Tensor::rand(Shape::new(vec![3, 4]).unwrap(), DType::F64, 73).unwrap(),
            true,
        );
        // d/d gate (up fixed)
        let up0 = Var::from_tensor(up.data().clone(), false);
        check_grad(
            |g| {
                let y = swiglu(g, &up0)?;
                sum_all(&mul(&y, &y)?)
            },
            &gate,
            1e-8,
        );
        // d/d up (gate fixed)
        let gate0 = Var::from_tensor(gate.data().clone(), false);
        check_grad(
            |u| {
                let y = swiglu(&gate0, u)?;
                sum_all(&mul(&y, &y)?)
            },
            &up,
            1e-8,
        );
    }

    // ---- rms_norm --------------------------------------------------------------

    #[test]
    fn gradcheck_rms_norm_x_and_w() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![3, 8]).unwrap(), DType::F64, 81).unwrap(),
            true,
        );
        let w = Var::from_tensor(
            Tensor::rand(Shape::new(vec![8]).unwrap(), DType::F64, 82).unwrap(),
            true,
        );
        // d/d x (w fixed)
        let w0 = Var::from_tensor(w.data().clone(), false);
        check_grad(
            |v| {
                let y = rms_norm(v, &w0, 1e-6)?;
                sum_all(&mul(&y, &y)?)
            },
            &x,
            1e-7,
        );
        // d/d w (x fixed)
        let x0 = Var::from_tensor(x.data().clone(), false);
        check_grad(
            |wv| {
                let y = rms_norm(&x0, wv, 1e-6)?;
                sum_all(&mul(&y, &y)?)
            },
            &w,
            1e-7,
        );
    }

    #[test]
    fn rms_norm_forward_matches_tensor_reference() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 6]).unwrap(), DType::F32, 83).unwrap(),
            true,
        );
        let w = Var::from_tensor(
            Tensor::rand(Shape::new(vec![6]).unwrap(), DType::F32, 84).unwrap(),
            true,
        );
        let y = rms_norm(&x, &w, 1e-5).unwrap();
        let ref_y = x.data().rms_norm(&w.data(), 1e-5).unwrap();
        assert!(y.data().allclose(&ref_y, 1e-6, 1e-6).unwrap());
    }

    // ---- rope -------------------------------------------------------------------

    #[test]
    fn gradcheck_rope() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 2, 4, 6]).unwrap(), DType::F64, 91).unwrap(),
            true,
        );
        check_grad(
            |v| {
                let r = rope(v, 10000.0)?;
                sum_all(&mul(&r, &r)?)
            },
            &x,
            1e-7,
        );
    }

    #[test]
    fn rope_backward_is_inverse_rotation() {
        // loss = sum(w * rope(x)) seeds dL/dy = w; the autograd dx must be
        // the inverse rotation R^T applied to w (rope with negated angles).
        let x = var_f64(
            (0..40).map(|i| ((i % 7) as f64 - 3.0) * 0.1).collect(),
            vec![1, 1, 5, 8],
        );
        let r = rope(&x, 500000.0).unwrap();
        let w = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 1, 5, 8]).unwrap(), DType::F64, 93).unwrap(),
            false,
        );
        let loss = sum_all(&mul(&r, &w).unwrap()).unwrap();
        loss.backward().unwrap();
        let inv: Vec<i64> = (0..5).map(|s| -(s as i64)).collect();
        let want = w.data().rope_positions(&inv, 500000.0).unwrap();
        assert!(x.grad().unwrap().allclose(&want, 1e-9, 1e-9).unwrap());
    }

    // ---- attention ---------------------------------------------------------------

    #[test]
    fn attention_forward_matches_tensor_reference() {
        // GQA + causal: composite autograd forward == CPU reference oracle.
        let q = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 4, 5, 8]).unwrap(), DType::F32, 101).unwrap(),
            true,
        );
        let k = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 2, 5, 8]).unwrap(), DType::F32, 102).unwrap(),
            true,
        );
        let v = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 2, 5, 8]).unwrap(), DType::F32, 103).unwrap(),
            true,
        );
        let out = attention(&q, &k, &v, true).unwrap();
        let reference = tnn::attention(&q.data(), &k.data(), &v.data(), true).unwrap();
        assert!(out.data().allclose(&reference, 1e-4, 1e-5).unwrap());
    }

    #[test]
    fn gradcheck_attention_q_k_v() {
        // Small GQA config: B=2, Hq=2, Hkv=1, S=3, Dh=4.
        let mk = |seed: u64, heads: usize| {
            Var::from_tensor(
                Tensor::rand(Shape::new(vec![2, heads, 3, 4]).unwrap(), DType::F64, seed).unwrap(),
                true,
            )
        };
        let q = mk(111, 2);
        let k = mk(112, 1);
        let v = mk(113, 1);

        let loss = |q: &Var, k: &Var, v: &Var| -> Result<Var> {
            let o = attention(q, k, v, true)?;
            sum_all(&mul(&o, &o)?)
        };

        check_grad(
            |q| {
                loss(
                    q,
                    &Var::from_tensor(k.data().clone(), false),
                    &Var::from_tensor(v.data().clone(), false),
                )
            },
            &q,
            1e-5,
        );
        check_grad(
            |k| {
                loss(
                    &Var::from_tensor(q.data().clone(), false),
                    k,
                    &Var::from_tensor(v.data().clone(), false),
                )
            },
            &k,
            1e-5,
        );
        check_grad(
            |v| {
                loss(
                    &Var::from_tensor(q.data().clone(), false),
                    &Var::from_tensor(k.data().clone(), false),
                    v,
                )
            },
            &v,
            1e-5,
        );
    }

    #[test]
    fn attention_guards() {
        let q = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 4, 4, 8]).unwrap(), DType::F32, 120).unwrap(),
            true,
        );
        let k3 = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 4, 4, 8]).unwrap(), DType::F32, 121).unwrap(),
            true,
        );
        let q3 = Var::from_tensor(q.data().reshape(vec![2, 16, 8]).unwrap(), true);
        assert!(attention(&q3, &k3, &k3, true).is_err()); // rank-3 q
        let k_bad = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 3, 4, 8]).unwrap(), DType::F32, 122).unwrap(),
            true,
        );
        assert!(attention(&q, &k_bad, &k_bad, true).is_err()); // GQA violation
    }

    // ---- embedding ---------------------------------------------------------------

    #[test]
    fn embedding_forward_lookup() {
        let weight = var_f64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![4, 2]);
        let ids = Tensor::from_f64s(
            vec![2.0, 0.0, 2.0],
            Shape::new(vec![3]).unwrap(),
            DType::I32,
        )
        .unwrap();
        let out = embedding(&ids, &weight).unwrap();
        assert_eq!(out.dims(), vec![3, 2]);
        assert_eq!(out.data().to_f64s(), vec![5.0, 6.0, 1.0, 2.0, 5.0, 6.0]);

        let ids2d = Tensor::from_f64s(
            vec![1.0, 3.0, 0.0, 0.0],
            Shape::new(vec![2, 2]).unwrap(),
            DType::I32,
        )
        .unwrap();
        let out2 = embedding(&ids2d, &weight).unwrap();
        assert_eq!(out2.dims(), vec![2, 2, 2]);
        assert_eq!(
            out2.data().to_f64s(),
            vec![3.0, 4.0, 7.0, 8.0, 1.0, 2.0, 1.0, 2.0]
        );
    }

    #[test]
    fn gradcheck_embedding_weight() {
        // ids fixed; FD on weight rows the ids touch.
        let weight = var_f64((1..=8).map(|x| x as f64).collect(), vec![4, 2]);
        let ids = Tensor::from_f64s(
            vec![2.0, 0.0, 2.0, 1.0],
            Shape::new(vec![2, 2]).unwrap(),
            DType::I32,
        )
        .unwrap();
        check_grad(|w| sum_all(&embedding(&ids, w)?), &weight, 1e-8);
    }

    #[test]
    fn embedding_guards() {
        let weight = var_f64(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let fids =
            Tensor::from_f64s(vec![1.0, 0.0], Shape::new(vec![2]).unwrap(), DType::F32).unwrap();
        assert!(embedding(&fids, &weight).is_err()); // float ids
        let oob =
            Tensor::from_f64s(vec![9.0, 0.0], Shape::new(vec![2]).unwrap(), DType::I32).unwrap();
        assert!(embedding(&oob, &weight).is_err()); // id >= vocab
        let ids =
            Tensor::from_f64s(vec![1.0, 0.0], Shape::new(vec![2]).unwrap(), DType::I32).unwrap();
        let w3d = Var::from_tensor(
            Tensor::from_f64s(
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                Shape::new(vec![2, 2, 2]).unwrap(),
                DType::F64,
            )
            .unwrap(),
            true,
        );
        assert!(embedding(&ids, &w3d).is_err()); // weight must be rank 2
    }

    // ---- gelu_new (Phase 4) ---------------------------------------------------

    #[test]
    fn gradcheck_gelu_new() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![6]).unwrap(), DType::F64, 74).unwrap(),
            true,
        );
        check_grad(|v| sum_all(&gelu_new(v)?), &x, 1e-8);
    }

    #[test]
    fn gelu_new_forward_matches_tensor_reference() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 7]).unwrap(), DType::F32, 75).unwrap(),
            true,
        );
        let y = gelu_new(&x).unwrap();
        let ref_y = x.data().gelu_new().unwrap();
        assert!(y.data().allclose(&ref_y, 1e-6, 1e-6).unwrap());
        // gelu_new(0) = 0 exactly (gate closed at the boundary).
        let z = var_f64(vec![0.0], vec![1]);
        assert_eq!(gelu_new(&z).unwrap().data().to_f64s(), vec![0.0]);
    }

    // ---- layer_norm (Phase 4) ---------------------------------------------------

    #[test]
    fn gradcheck_layer_norm_x_w_b() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![3, 8]).unwrap(), DType::F64, 85).unwrap(),
            true,
        );
        let w = Var::from_tensor(
            Tensor::rand(Shape::new(vec![8]).unwrap(), DType::F64, 86).unwrap(),
            true,
        );
        let b = Var::from_tensor(
            Tensor::rand(Shape::new(vec![8]).unwrap(), DType::F64, 87).unwrap(),
            true,
        );
        // d/dx (w, b fixed)
        let (w0, b0) = (
            Var::from_tensor(w.data().clone(), false),
            Var::from_tensor(b.data().clone(), false),
        );
        check_grad(
            |v| {
                let y = layer_norm(v, &w0, &b0, 1e-5)?;
                sum_all(&mul(&y, &y)?)
            },
            &x,
            1e-7,
        );
        // d/d w (x, b fixed)
        let (x0, b1) = (
            Var::from_tensor(x.data().clone(), false),
            Var::from_tensor(b.data().clone(), false),
        );
        check_grad(
            |wv| {
                let y = layer_norm(&x0, wv, &b1, 1e-5)?;
                sum_all(&mul(&y, &y)?)
            },
            &w,
            1e-7,
        );
        // d/d b (x, w fixed)
        let (x1, w1) = (
            Var::from_tensor(x.data().clone(), false),
            Var::from_tensor(w.data().clone(), false),
        );
        check_grad(
            |bv| {
                let y = layer_norm(&x1, &w1, bv, 1e-5)?;
                sum_all(&mul(&y, &y)?)
            },
            &b,
            1e-7,
        );
    }

    #[test]
    fn layer_norm_forward_matches_tensor_reference_and_rank1() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 6]).unwrap(), DType::F32, 88).unwrap(),
            true,
        );
        let w = Var::from_tensor(
            Tensor::rand(Shape::new(vec![6]).unwrap(), DType::F32, 89).unwrap(),
            true,
        );
        let b = Var::from_tensor(
            Tensor::rand(Shape::new(vec![6]).unwrap(), DType::F32, 90).unwrap(),
            true,
        );
        let y = layer_norm(&x, &w, &b, 1e-5).unwrap();
        let ref_y = x.data().layer_norm(&w.data(), &b.data(), 1e-5).unwrap();
        assert!(y.data().allclose(&ref_y, 1e-6, 1e-6).unwrap());
        // Rank-1 input (the [hidden] case): backward must not attempt a
        // leading-dims reduction over zero rows.
        let x1 = Var::from_tensor(
            Tensor::rand(Shape::new(vec![6]).unwrap(), DType::F32, 91).unwrap(),
            true,
        );
        let y1 = layer_norm(&x1, &w, &b, 1e-5).unwrap();
        let sq = mul(&y1, &y1).unwrap();
        let loss = sum_all(&sq).unwrap();
        loss.backward().unwrap();
        assert!(x1.grad().is_some());
    }

    // ---- losses (Phase 5) ------------------------------------------------------

    fn logits_var(data: Vec<f64>, dims: Vec<usize>) -> Var {
        var_f64(data, dims)
    }

    fn ids(data: Vec<f64>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f64s(data, Shape::new(dims).unwrap(), DType::I64).unwrap()
    }

    #[test]
    fn cross_entropy_matches_hand_computed_value() {
        // Two rows over vocab 3, targets [2, 0]:
        // row0: lse(log(1,2,3-ish)) ... hand-computed below.
        let x = logits_var(vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0], vec![2, 3]);
        let t = ids(vec![2.0, 0.0], vec![2]);
        let loss = cross_entropy_last(&x, &t).unwrap();
        let got = loss.data().item_f64().unwrap();
        // row0: lse = log(e^0 + e^1 + e^2) = 2.4076; -log p(t=2) = lse - 2
        let r0 = (0.0f64.exp() + 1.0f64.exp() + 2.0f64.exp()).ln() - 2.0;
        // row1: lse = log(e^3 + 1 + 1) ; -log p(t=0) = lse - 3
        let r1 = (3.0f64.exp() + 1.0 + 1.0).ln() - 3.0;
        let want = (r0 + r1) / 2.0;
        assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
    }

    #[test]
    fn cross_entropy_gradient_checked() {
        // Central differences over every logit element.
        let x = logits_var(vec![0.3, -0.2, 0.9, 1.4, -0.7, 0.1], vec![2, 3]);
        let t = ids(vec![2.0, 1.0], vec![2]);
        check_grad(|v| cross_entropy_last(v, &t), &x, 1e-6);
    }

    #[test]
    fn cross_entropy_confident_logits_vanish() {
        // A 40-nat gap: the loss is ~0 and gradients ~0.
        let mut data = vec![0.0f64; 2 * 4];
        data[1] = 40.0; // row 0 target 1
        data[6] = 40.0; // row 1 target 2
        let x = logits_var(data, vec![2, 4]);
        let t = ids(vec![1.0, 2.0], vec![2]);
        let loss = cross_entropy_last(&x, &t).unwrap();
        assert!(loss.data().item_f64().unwrap() < 1e-9);
        loss.backward().unwrap();
        let g = x.grad().unwrap().to_f64s();
        assert!(g.iter().all(|&v| v.abs() < 1e-9));
    }

    #[test]
    fn cross_entropy_guards() {
        let x = logits_var(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        // target out of range
        let bad = ids(vec![2.0, 0.0], vec![2]);
        assert!(cross_entropy_last(&x, &bad).is_err());
        // negative
        let neg = ids(vec![-1.0, 0.0], vec![2]);
        assert!(cross_entropy_last(&x, &neg).is_err());
        // float targets
        let f =
            Tensor::from_f64s(vec![0.0, 1.0], Shape::new(vec![2]).unwrap(), DType::F64).unwrap();
        assert!(cross_entropy_last(&x, &f).is_err());
        // shape mismatch
        let m = ids(vec![0.0, 1.0, 0.0], vec![3]);
        assert!(cross_entropy_last(&x, &m).is_err());
        // rank-1 logits
        let r1 = logits_var(vec![1.0, 2.0], vec![2]);
        let t2 = ids(vec![0.0, 1.0], vec![2]);
        assert!(cross_entropy_last(&r1, &t2).is_err());
    }

    #[test]
    fn cross_entropy_rank3_gradient_flows_to_full_shape() {
        // [B, S, V] logits: the gradient tensor comes back with the full
        // shape (not the flattened [rows, vocab]).
        let x = logits_var(
            (0..24).map(|i| (i as f64) / 24.0 - 0.5).collect(),
            vec![2, 2, 6],
        );
        let t = ids(vec![0.0, 3.0, 5.0, 1.0], vec![2, 2]);
        let loss = cross_entropy_last(&x, &t).unwrap();
        loss.backward().unwrap();
        let g = x.grad().unwrap();
        assert_eq!(g.dims(), vec![2, 2, 6]);
        // each row's gradient sums to zero (softmax minus onehot)
        let gv = g.to_f64s();
        for r in 0..4 {
            let s: f64 = gv[r * 6..(r + 1) * 6].iter().sum();
            assert!(s.abs() < 1e-12, "row {r} grad sum {s}");
        }
    }

    #[test]
    fn causal_lm_loss_shift_and_gradient() {
        // logits [1, 3, V], labels [1, 3]: positions 0 and 1 predict
        // labels 1 and 2 — the last logits row is unused (zero grad).
        let x = logits_var(
            (0..12).map(|i| (i as f64) / 12.0 - 0.5).collect(),
            vec![1, 3, 4],
        );
        let labels = ids(vec![0.0, 2.0, 1.0], vec![1, 3]);
        let loss = causal_lm_loss(&x, &labels).unwrap();

        // Same value as a manual shift.
        let shifted = crate::ops::narrow(&x, 1, 0, 2).unwrap();
        let shifted_t = labels.slice(1, 1, 3).unwrap();
        let direct = cross_entropy_last(&shifted, &shifted_t).unwrap();
        assert_eq!(
            loss.data().item_f64().unwrap(),
            direct.data().item_f64().unwrap()
        );

        // Gradient reaches the full [1, 3, 4] logits; last row untouched.
        loss.backward().unwrap();
        let g = x.grad().unwrap().to_f64s();
        assert_eq!(g.len(), 12);
        assert!(g[8..12].iter().all(|&v| v == 0.0));
        // The used rows sum to zero per row.
        for r in 0..2 {
            let s: f64 = g[r * 4..(r + 1) * 4].iter().sum();
            assert!(s.abs() < 1e-12);
        }
    }

    #[test]
    fn causal_lm_loss_guards() {
        // seq 1: no next-token pair to predict.
        let x1 = logits_var(vec![0.0; 4], vec![1, 1, 4]);
        let l1 = ids(vec![0.0], vec![1, 1]);
        assert!(causal_lm_loss(&x1, &l1).is_err());
        let labels = ids(vec![0.0, 1.0], vec![1, 2]);
        let bad_rank = logits_var(vec![0.0; 4], vec![2, 2]);
        assert!(causal_lm_loss(&bad_rank, &labels).is_err());
        let floaty = Tensor::from_f64s(
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            Shape::new(vec![2, 3]).unwrap(),
            DType::F64,
        )
        .unwrap();
        let lg = logits_var(vec![0.0; 24], vec![2, 3, 4]);
        assert!(causal_lm_loss(&lg, &floaty).is_err());
    }

    // ---- dtype passthrough ---------------------------------------------------

    #[test]
    fn f32_forward_paths_work() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 3, 4, 6]).unwrap(), DType::F32, 130).unwrap(),
            true,
        );
        let w = Var::from_tensor(
            Tensor::rand(Shape::new(vec![6]).unwrap(), DType::F32, 131).unwrap(),
            true,
        );
        let y = rms_norm(&x, &w, 1e-6).unwrap();
        assert_eq!(y.dtype(), DType::F32);
        let r = rope(&x, 10000.0).unwrap();
        assert_eq!(r.dtype(), DType::F32);
        let g = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 3, 4, 6]).unwrap(), DType::F32, 132).unwrap(),
            true,
        );
        let sw = swiglu(&x, &g).unwrap();
        assert_eq!(sw.dtype(), DType::F32);
    }

    // ---- Phase 8: flash attention ----------------------------------------

    #[test]
    fn flash_attention_forward_and_grads_match_composite() {
        // Same inputs through the composite attention and the flash node:
        // forward within f64 summation-order noise, gradients likewise.
        let (b, hq, hk, s, dh) = (1usize, 2usize, 1usize, 10usize, 4usize);
        let mk = |seed: u64| -> Var {
            Var::from_tensor(
                Tensor::rand(Shape::new(vec![b, hk, s, dh]).unwrap(), DType::F64, seed).unwrap(),
                true,
            )
        };
        let (q1, k1, v1) = (mk(201), mk(202), mk(203));
        let (q2, k2, v2) = (mk(201), mk(202), mk(203));

        let want = attention(&q1, &k1, &v1, true).unwrap();
        let got = flash_attention(&q2, &k2, &v2, true).unwrap();
        assert!(
            got.data().allclose(&want.data(), 1e-9, 1e-12).unwrap(),
            "flash forward mismatch vs composite"
        );

        // Gradients of a random-weighted sum of the outputs.
        let wgt = Var::from_tensor(
            Tensor::rand(Shape::new(vec![b, hq, s, dh]).unwrap(), DType::F64, 204).unwrap(),
            false,
        );
        let l1 = mul(&want, &wgt).unwrap();
        let loss1 = sum_all(&l1).unwrap();
        loss1.backward().unwrap();
        let l2 = mul(&got, &wgt).unwrap();
        let loss2 = sum_all(&l2).unwrap();
        loss2.backward().unwrap();

        for (a, e, name) in [
            (q1.grad().unwrap(), q2.grad().unwrap(), "dq"),
            (k1.grad().unwrap(), k2.grad().unwrap(), "dk"),
            (v1.grad().unwrap(), v2.grad().unwrap(), "dv"),
        ] {
            let (av, ev) = (a.to_f64s(), e.to_f64s());
            for (i, (x, y)) in av.iter().zip(ev.iter()).enumerate() {
                assert!(
                    (x - y).abs() < 1e-8,
                    "{name}[{i}]: composite {x} vs flash {y}"
                );
            }
        }
    }

    #[test]
    fn gradcheck_flash_attention() {
        // Central differences against the flash node itself (GQA 4:1).
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 1, 5, 3]).unwrap(), DType::F64, 210).unwrap(),
            true,
        );
        let k = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 1, 5, 3]).unwrap(), DType::F64, 211).unwrap(),
            false,
        );
        let v = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 1, 5, 3]).unwrap(), DType::F64, 212).unwrap(),
            false,
        );
        check_grad(
            |q| {
                let o = flash_attention(q, &k, &v, true)?;
                sum_all(&mul(&o, &o)?)
            },
            &x,
            1e-7,
        );
    }

    #[test]
    fn flash_attention_guards() {
        let q = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 3, 4, 4]).unwrap(), DType::F32, 5).unwrap(),
            true,
        );
        let k = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 2, 4, 4]).unwrap(), DType::F32, 6).unwrap(),
            true,
        );
        let v = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 2, 4, 4]).unwrap(), DType::F32, 7).unwrap(),
            true,
        );
        assert!(flash_attention(&q, &k, &v, true).is_err()); // hq % hk != 0
                                                             // Non-grad inputs: a detached result, no history built.
        let qng = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 4, 4, 4]).unwrap(), DType::F32, 8).unwrap(),
            false,
        );
        let kng = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 2, 4, 4]).unwrap(), DType::F32, 9).unwrap(),
            false,
        );
        let vng = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 2, 4, 4]).unwrap(), DType::F32, 10).unwrap(),
            false,
        );
        let out = flash_attention(&qng, &kng, &vng, true).unwrap();
        assert!(!out.requires_grad());
    }

    // ---- Phase 8: fused kernels ------------------------------------------

    #[test]
    fn gradcheck_swiglu_fused_both_parents() {
        let gate = Var::from_tensor(
            Tensor::rand(Shape::new(vec![3, 4]).unwrap(), DType::F64, 220).unwrap(),
            true,
        );
        let up = Var::from_tensor(
            Tensor::rand(Shape::new(vec![3, 4]).unwrap(), DType::F64, 221).unwrap(),
            true,
        );
        let up0 = Var::from_tensor(up.data().clone(), false);
        check_grad(|g| sum_all(&swiglu_fused(g, &up0)?), &gate, 1e-8);
        let gate0 = Var::from_tensor(gate.data().clone(), false);
        check_grad(|u| sum_all(&swiglu_fused(&gate0, u)?), &up, 1e-8);
    }

    #[test]
    fn gradcheck_rmsnorm_residual_both_parents() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 5, 7]).unwrap(), DType::F64, 222).unwrap(),
            true,
        );
        let w = Var::from_tensor(
            Tensor::rand(Shape::new(vec![7]).unwrap(), DType::F64, 223).unwrap(),
            true,
        );
        let w0 = Var::from_tensor(w.data().clone(), false);
        check_grad(|v| sum_all(&rmsnorm_residual(v, &w0, 1e-6)?), &x, 1e-7);
        let x0 = Var::from_tensor(x.data().clone(), false);
        check_grad(|ww| sum_all(&rmsnorm_residual(&x0, ww, 1e-6)?), &w, 1e-7);
    }

    #[test]
    fn gradcheck_lora_linear_fused_all_four_parents() {
        let (n, din, dout, rank) = (4usize, 6usize, 5usize, 2usize);
        let mk = |dims: Vec<usize>, seed: u64| -> Var {
            Var::from_tensor(
                Tensor::rand(Shape::new(dims).unwrap(), DType::F64, seed).unwrap(),
                true,
            )
        };
        let x = mk(vec![n, din], 230);
        let w = mk(vec![dout, din], 231);
        let a = mk(vec![rank, din], 232);
        let b = mk(vec![dout, rank], 233);

        let const_of = |src: &Var| Var::from_tensor(src.data().clone(), false);
        let (x0, w0, a0, b0) = (const_of(&x), const_of(&w), const_of(&a), const_of(&b));
        let scale = 0.8;
        check_grad(
            |t| sum_all(&lora_linear_fused(t, &w0, &a0, &b0, scale)?),
            &x,
            1e-7,
        );
        check_grad(
            |t| sum_all(&lora_linear_fused(&x0, t, &a0, &b0, scale)?),
            &w,
            1e-7,
        );
        check_grad(
            |t| sum_all(&lora_linear_fused(&x0, &w0, t, &b0, scale)?),
            &a,
            1e-7,
        );
        check_grad(
            |t| sum_all(&lora_linear_fused(&x0, &w0, &a0, t, scale)?),
            &b,
            1e-7,
        );
    }

    #[test]
    fn fused_forwards_match_tensor_reference() {
        // The autograd fused ops call the tensor fused kernels; the forward
        // values agree with the composite autograd ops within rounding.
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 3, 8]).unwrap(), DType::F64, 240).unwrap(),
            true,
        );
        let w = Var::from_tensor(
            Tensor::rand(Shape::new(vec![8]).unwrap(), DType::F64, 241).unwrap(),
            true,
        );
        let composite = rms_norm(&x, &w, 1e-6).unwrap();
        let composite = crate::ops::add(&composite, &x).unwrap();
        let fused = rmsnorm_residual(&x, &w, 1e-6).unwrap();
        assert!(
            fused
                .data()
                .allclose(&composite.data(), 1e-12, 1e-12)
                .unwrap(),
            "rmsnorm_residual forward mismatch"
        );

        let g = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 3, 8]).unwrap(), DType::F64, 242).unwrap(),
            true,
        );
        let cs = swiglu(&x, &g).unwrap();
        let fs = swiglu_fused(&x, &g).unwrap();
        assert!(
            fs.data().allclose(&cs.data(), 1e-12, 1e-12).unwrap(),
            "swiglu_fused forward mismatch"
        );
    }
}

#[cfg(test)]
mod phase10_tests {
    use super::gather_log_softmax;
    use crate::ops::sum_all;
    use crate::Var;
    use t4_core::{DType, Result, Shape};
    use t4_tensor::Tensor;

    fn var_f64(data: Vec<f64>, dims: Vec<usize>) -> Var {
        Var::from_tensor(
            Tensor::from_f64s(data, Shape::new(dims).unwrap(), DType::F64).unwrap(),
            true,
        )
    }

    fn ids(data: Vec<f64>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f64s(data, Shape::new(dims).unwrap(), DType::I64).unwrap()
    }

    fn num_grad(f: impl Fn(&Var) -> Result<Var>, x0: &Var, h: f64) -> Vec<f64> {
        let dims = x0.dims();
        let base = x0.data().to_f64s();
        (0..base.len())
            .map(|i| {
                let mut up = base.clone();
                up[i] += h;
                let vp = Var::from_tensor(
                    Tensor::from_f64s(up, Shape::new(dims.clone()).unwrap(), DType::F64).unwrap(),
                    true,
                );
                let mut dn = base.clone();
                dn[i] -= h;
                let vd = Var::from_tensor(
                    Tensor::from_f64s(dn, Shape::new(dims.clone()).unwrap(), DType::F64).unwrap(),
                    true,
                );
                let fp = f(&vp).unwrap().data().item_f64().unwrap();
                let fd = f(&vd).unwrap().data().item_f64().unwrap();
                (fp - fd) / (2.0 * h)
            })
            .collect()
    }

    #[test]
    fn gradcheck_gather_log_softmax_sum() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 3, 4]).unwrap(), DType::F64, 71).unwrap(),
            true,
        );
        let t = ids(vec![0.0, 3.0, 1.0, 2.0, 2.0, 0.0], vec![2, 3]);
        check2(|v| sum_all(&gather_log_softmax(v, &t).unwrap()), &x);
    }

    fn check2(f: impl Fn(&Var) -> Result<Var>, x0: &Var) {
        x0.zero_grad();
        let y = f(x0).unwrap();
        y.backward().unwrap();
        let got = x0.grad().unwrap().to_f64s();
        let want = num_grad(f, x0, 1e-6);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= 1e-7 * (1.0 + w.abs()),
                "grad mismatch @ {i}: autograd {g} vs numeric {w}"
            );
        }
    }

    #[test]
    fn gradcheck_gather_log_softmax_weighted() {
        // Weighted sum: each position's g differs, exercising the per-row
        // weighting of the backward.
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![3, 2]).unwrap(), DType::F64, 72)
                .unwrap()
                .mul_scalar(2.0)
                .unwrap(),
            true,
        );
        let t = ids(vec![0.0, 1.0, 1.0], vec![3]);
        let w = Tensor::from_f64s(
            vec![2.0, -1.5, 0.3],
            Shape::new(vec![3]).unwrap(),
            DType::F64,
        )
        .unwrap();
        let wf = |v: &Var| -> Result<Var> {
            let lp = gather_log_softmax(v, &t)?;
            let wv = Var::from_tensor(w.clone(), false);
            let m = crate::ops::mul(&lp, &wv)?;
            sum_all(&m)
        };
        check2(wf, &x);
    }

    #[test]
    fn gather_log_softmax_value_and_errors() {
        let x = var_f64(vec![1.0, 4.0, 2.0, 0.0, 3.0, 1.0], vec![2, 3]);
        let t = ids(vec![1.0, 0.0], vec![2]);
        let lp = gather_log_softmax(&x, &t).unwrap();
        assert_eq!(lp.dims(), vec![2]);
        // matches log(softmax)[t] elementwise
        let sm = x.data().softmax().unwrap().to_f64s();
        let want = [sm[1].ln(), sm[3].ln()];
        for (g, w) in lp.data().to_f64s().iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-12);
        }
        // negative-of-CE identity: sum(gather) == -(CE_sum) when CE is the
        // summed (un-averaged) form
        let ce = crate::nn::cross_entropy_last(&x, &t)
            .unwrap()
            .data()
            .item_f64()
            .unwrap();
        let lp_sum = lp.data().to_f64s().iter().sum::<f64>();
        assert!((lp_sum + ce * 2.0).abs() < 1e-12, "{lp_sum} vs {ce}");
        // error surfaces
        let float_t =
            Tensor::from_f64s(vec![0.0], Shape::new(vec![1]).unwrap(), DType::F64).unwrap();
        assert!(gather_log_softmax(&var_f64(vec![1.0, 2.0], vec![2]), &float_t).is_err());
        let oov = ids(vec![5.0], vec![1]);
        assert!(gather_log_softmax(&var_f64(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]), &oov).is_err());
    }

    #[test]
    fn gather_log_softmax_frozen_parent_has_no_graph() {
        let x = var_f64(vec![1.0, 4.0, 2.0, 0.0], vec![2, 2]);
        let xf = x.detach();
        let t = ids(vec![1.0, 0.0], vec![2]);
        let lp = gather_log_softmax(&xf, &t).unwrap();
        assert!(!lp.requires_grad());
        assert!(lp.backward().is_err()); // nothing to differentiate
    }
}
