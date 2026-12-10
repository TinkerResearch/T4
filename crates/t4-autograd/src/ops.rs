//! Differentiable operations mirroring the tensor engine.
//!
//! Every op records a backward closure that receives the output gradient
//! and produces parent gradients (reduced to the parent's shape). Ops
//! called on non-requiring vars skip graph construction entirely.
//!
//! Note on ownership: backward closures must own their captures
//! (`Var`/`Tensor` clones), because `BackwardFn` is `'static`.

use t4_core::{DType, Error, Result, Shape};
use t4_tensor::Tensor;

use crate::grad::unbroadcast;
use crate::var::{History, Var};

thread_local! {
    static DROPOUT_SEED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static DROPOUT_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Set the seed used by the next [`dropout`] calls. The trainer sets this
/// once per micro-batch so a checkpointed recompute in backward sees the
/// same mask (and a resumed run reproduces it exactly).
pub fn set_dropout_seed(seed: u64) {
    DROPOUT_SEED.with(|s| s.set(seed));
}

/// The current dropout seed.
pub fn dropout_seed() -> u64 {
    DROPOUT_SEED.with(|s| s.get())
}

/// Enable/disable dropout globally (training forward only; merge/export
/// and evaluation run with it off).
pub fn set_dropout_active(active: bool) {
    DROPOUT_ACTIVE.with(|a| a.set(active));
}

/// Whether dropout is currently active.
pub fn dropout_active() -> bool {
    DROPOUT_ACTIVE.with(|a| a.get())
}

/// Build an op-result var with the given (optional) history.
fn make_var(data: Tensor, history: Option<History>) -> Var {
    Var::from_parts(data, history.is_some(), history)
}

/// Run the tensor forward; if gradients are required, build the backward
/// node from the forward output (some backward rules need `y`, e.g.
/// exp/tanh/softmax).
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
// Arithmetic (broadcasting)
// ---------------------------------------------------------------------------

/// `a + b` with broadcasting.
pub fn add(a: &Var, b: &Var) -> Result<Var> {
    let (a, b) = (a.clone(), b.clone());
    let (da, db) = (a.dims(), b.dims());
    with_grad(
        || a.data().add(&b.data()),
        a.requires_grad() || b.requires_grad(),
        |_| History {
            parents: vec![a.clone(), b.clone()],
            backward: Box::new(move |g| {
                Ok(vec![Some(unbroadcast(g, &da)?), Some(unbroadcast(g, &db)?)])
            }),
        },
    )
}

/// `a - b` with broadcasting.
pub fn sub(a: &Var, b: &Var) -> Result<Var> {
    let (a, b) = (a.clone(), b.clone());
    let (da, db) = (a.dims(), b.dims());
    with_grad(
        || a.data().sub(&b.data()),
        a.requires_grad() || b.requires_grad(),
        |_| History {
            parents: vec![a.clone(), b.clone()],
            backward: Box::new(move |g| {
                let neg = g.neg()?;
                Ok(vec![
                    Some(unbroadcast(g, &da)?),
                    Some(unbroadcast(&neg, &db)?),
                ])
            }),
        },
    )
}

/// Inverted dropout: keep each element with probability `1 - p` and
/// scale kept elements by `1/(1-p)`, so the expected value is unchanged.
///
/// Deterministic per `(seed, element index)` with a splitmix64 generator
/// (no `rand` dependency). The mask is stored in the backward closure;
/// `dx = g * mask / (1-p)`.
pub fn dropout(x: &Var, p: f64, seed: u64) -> Result<Var> {
    if !(0.0..1.0).contains(&p) {
        return Err(Error::InvalidArgument(format!(
            "dropout: p must be in [0, 1), got {p}"
        )));
    }
    if p == 0.0 {
        return Ok(x.clone());
    }
    if x.data().is_cuda() {
        // Device path: the mask kernel reproduces the CPU splitmix64
        // stream exactly, and the multiply stays on the device.
        let backend = t4_tensor::device_backend()?;
        let xd = x.data().to_contiguous()?;
        let mask_buf = backend.dropout(&xd.device_view()?, p, seed)?;
        let mask = Tensor::from_cuda(mask_buf, xd.shape().clone())?;
        let data = xd.mul(&mask)?;
        if !x.requires_grad() {
            return Ok(Var::from_tensor(data, false));
        }
        let mask_b = mask.clone();
        let hist = History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| Ok(vec![Some(g.mul(&mask_b)?)])),
        };
        return Ok(make_var(data, Some(hist)));
    }
    let x = x.clone();
    let mut state = if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    };
    let vals = x.data().to_f64s();
    let mut mask = Vec::with_capacity(vals.len());
    let mut out = Vec::with_capacity(vals.len());
    let inv = 1.0 / (1.0 - p);
    for &v in &vals {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let keep = (z >> 11) as f64 / (1u64 << 53) as f64 >= p;
        let m = if keep { inv } else { 0.0 };
        mask.push(m);
        out.push(v * m);
    }
    let shape = x.data().shape().clone();
    let dtype = x.dtype();
    let data = Tensor::from_f64s(out, shape, dtype)?;
    if !x.requires_grad() {
        return Ok(Var::from_tensor(data, false));
    }
    let hist = History {
        parents: vec![x.clone()],
        backward: Box::new(move |g| {
            let gv = g.to_f64s();
            let d: Vec<f64> = gv.iter().zip(mask.iter()).map(|(a, b)| a * b).collect();
            let shape = g.shape().clone();
            Ok(vec![Some(Tensor::from_f64s(d, shape, g.dtype())?)])
        }),
    };
    Ok(make_var(data, Some(hist)))
}

/// `a * b` with broadcasting.
pub fn mul(a: &Var, b: &Var) -> Result<Var> {
    let (a, b) = (a.clone(), b.clone());
    let (da, db) = (a.dims(), b.dims());
    let (ad, bd) = (a.data().clone(), b.data().clone());
    with_grad(
        || a.data().mul(&b.data()),
        a.requires_grad() || b.requires_grad(),
        |_| History {
            parents: vec![a.clone(), b.clone()],
            backward: Box::new(move |g| {
                let ga = unbroadcast(&g.mul(&bd)?, &da)?;
                let gb = unbroadcast(&g.mul(&ad)?, &db)?;
                Ok(vec![Some(ga), Some(gb)])
            }),
        },
    )
}

/// `a / b` with broadcasting.
pub fn div(a: &Var, b: &Var) -> Result<Var> {
    let (a, b) = (a.clone(), b.clone());
    let (da, db) = (a.dims(), b.dims());
    let (ad, bd) = (a.data().clone(), b.data().clone());
    with_grad(
        || a.data().div(&b.data()),
        a.requires_grad() || b.requires_grad(),
        |_| History {
            parents: vec![a.clone(), b.clone()],
            backward: Box::new(move |g| {
                // d(a/b)/da = 1/b; d(a/b)/db = -a/b^2
                let ga = unbroadcast(&g.div(&bd)?, &da)?;
                let bb = bd.mul(&bd)?;
                let neg_ratio = ad.div(&bb)?.neg()?;
                let gb = unbroadcast(&g.mul(&neg_ratio)?, &db)?;
                Ok(vec![Some(ga), Some(gb)])
            }),
        },
    )
}

// ---------------------------------------------------------------------------
// Scalar ops
// ---------------------------------------------------------------------------

/// `x + v` (grad passes through).
pub fn add_scalar(x: &Var, v: f64) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().add_scalar(v),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(|g| Ok(vec![Some(g.clone())])),
        },
    )
}

/// `x - v` (grad passes through).
pub fn sub_scalar(x: &Var, v: f64) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().sub_scalar(v),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(|g| Ok(vec![Some(g.clone())])),
        },
    )
}

/// `v - x` (grad = -g).
pub fn rsub_scalar(x: &Var, v: f64) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().rsub_scalar(v),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(|g| Ok(vec![Some(g.neg()?)])),
        },
    )
}

/// `x * v` (grad = g * v).
pub fn mul_scalar(x: &Var, v: f64) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().mul_scalar(v),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| Ok(vec![Some(g.mul_scalar(v)?)])),
        },
    )
}

/// `x / v` (grad = g / v).
pub fn div_scalar(x: &Var, v: f64) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().div_scalar(v),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| Ok(vec![Some(g.mul_scalar(1.0 / v)?)])),
        },
    )
}

// ---------------------------------------------------------------------------
// Matmul
// ---------------------------------------------------------------------------

/// 2-D matrix multiplication `a @ b`.
pub fn matmul(a: &Var, b: &Var) -> Result<Var> {
    let (a, b) = (a.clone(), b.clone());
    let data = a.data().matmul(&b.data())?;
    if !(a.requires_grad() || b.requires_grad()) {
        return Ok(Var::from_tensor(data, false));
    }
    let hist = History {
        parents: vec![a.clone(), b.clone()],
        backward: Box::new(move |g| {
            // dA = G @ B^T, dB = A^T @ G
            let bt = b.data().t()?;
            let ga = g.matmul(&bt)?;
            let at = a.data().t()?;
            let gb = at.matmul(g)?;
            Ok(vec![Some(ga), Some(gb)])
        }),
    };
    Ok(make_var(data, Some(hist)))
}

/// Batched 3-D matmul over a leading batch dim.
pub fn batched_matmul(a: &Var, b: &Var) -> Result<Var> {
    let (a, b) = (a.clone(), b.clone());
    let data = a.data().batched_matmul(&b.data())?;
    if !(a.requires_grad() || b.requires_grad()) {
        return Ok(Var::from_tensor(data, false));
    }
    let hist = History {
        parents: vec![a.clone(), b.clone()],
        backward: Box::new(move |g| {
            // Per-batch 2-D rule: dA = G @ B^T, dB = A^T @ G.
            let bt = b.data().permute(vec![0, 2, 1])?;
            let ga = g.batched_matmul(&bt)?;
            let at = a.data().permute(vec![0, 2, 1])?;
            let gb = at.batched_matmul(g)?;
            Ok(vec![Some(ga), Some(gb)])
        }),
    };
    Ok(make_var(data, Some(hist)))
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------

/// Sum of all elements.
pub fn sum_all(x: &Var) -> Result<Var> {
    let x = x.clone();
    let d = x.dims();
    let dt = x.dtype();
    with_grad(
        || x.data().sum_all(),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                // d(sum)/dx = ones(x.shape) * g (broadcast of the scalar).
                let ones = Tensor::ones_on(g.device(), Shape::new(d.clone())?, dt)?;
                let full = ones.mul(g)?;
                Ok(vec![Some(full)])
            }),
        },
    )
}

/// Mean of all elements.
pub fn mean_all(x: &Var) -> Result<Var> {
    let x = x.clone();
    let d = x.dims();
    let n = x.numel() as f64;
    with_grad(
        || x.data().mean_all(),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                let ones = Tensor::ones_on(g.device(), Shape::new(d.clone())?, g.dtype())?;
                let scaled = g.mul_scalar(1.0 / n)?;
                let full = ones.mul(&scaled)?;
                Ok(vec![Some(full)])
            }),
        },
    )
}

/// Sum over one axis.
pub fn sum_axis(x: &Var, axis: usize, keepdim: bool) -> Result<Var> {
    let x = x.clone();
    let dim = x.dims()[axis];
    with_grad(
        || x.data().sum_axis(axis, keepdim),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                // broadcast the reduced grad back along `axis`
                let g2 = if keepdim {
                    g.repeat_axis(axis, dim)?
                } else {
                    g.unsqueeze(axis)?.repeat_axis(axis, dim)?
                };
                Ok(vec![Some(g2)])
            }),
        },
    )
}

/// Mean over one axis.
pub fn mean_axis(x: &Var, axis: usize, keepdim: bool) -> Result<Var> {
    let x = x.clone();
    let dim = x.dims()[axis];
    with_grad(
        || x.data().mean_axis(axis, keepdim),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                let scaled = g.mul_scalar(1.0 / dim as f64)?;
                let g2 = if keepdim {
                    scaled.repeat_axis(axis, dim)?
                } else {
                    scaled.unsqueeze(axis)?.repeat_axis(axis, dim)?
                };
                Ok(vec![Some(g2)])
            }),
        },
    )
}

// ---------------------------------------------------------------------------
// Elementwise unary
// ---------------------------------------------------------------------------

/// Negation (grad = -g).
pub fn neg(x: &Var) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().neg(),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(|g| Ok(vec![Some(g.neg()?)])),
        },
    )
}

/// Natural exponential (grad = g * y).
pub fn exp(x: &Var) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().exp(),
        x.requires_grad(),
        |out| {
            let out = out.clone();
            History {
                parents: vec![x.clone()],
                backward: Box::new(move |g| Ok(vec![Some(g.mul(&out)?)])),
            }
        },
    )
}

/// Natural logarithm (grad = g / x).
pub fn log(x: &Var) -> Result<Var> {
    let x = x.clone();
    let xd = x.data().clone();
    with_grad(
        || x.data().log(),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| Ok(vec![Some(g.div(&xd)?)])),
        },
    )
}

/// Square root (grad = g / (2 y)).
pub fn sqrt(x: &Var) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().sqrt(),
        x.requires_grad(),
        |out| {
            let out = out.clone();
            History {
                parents: vec![x.clone()],
                backward: Box::new(move |g| {
                    let two_y = out.mul_scalar(2.0)?;
                    Ok(vec![Some(g.div(&two_y)?)])
                }),
            }
        },
    )
}

/// Hyperbolic tangent (grad = g * (1 - y^2)).
pub fn tanh(x: &Var) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().tanh(),
        x.requires_grad(),
        |out| {
            let out = out.clone();
            History {
                parents: vec![x.clone()],
                backward: Box::new(move |g| {
                    let y2 = out.mul(&out)?;
                    let one_minus = y2.rsub_scalar(1.0)?;
                    Ok(vec![Some(g.mul(&one_minus)?)])
                }),
            }
        },
    )
}

/// Logistic sigmoid (grad = g * y * (1 - y)).
pub fn sigmoid(x: &Var) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().sigmoid(),
        x.requires_grad(),
        |out| {
            let out = out.clone();
            History {
                parents: vec![x.clone()],
                backward: Box::new(move |g| {
                    let one_minus_y = out.rsub_scalar(1.0)?;
                    let dy = out.mul(&one_minus_y)?;
                    Ok(vec![Some(g.mul(&dy)?)])
                }),
            }
        },
    )
}

/// Absolute value (grad = g * sign(x); subgradient 0 at exactly 0).
pub fn abs(x: &Var) -> Result<Var> {
    let x = x.clone();
    let xd = x.data().clone();
    with_grad(
        || x.data().abs(),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                let signs: Vec<f64> = xd.to_f64s().iter().map(|v| v.signum()).collect();
                let s = Tensor::from_f64s(signs, xd.shape().clone(), xd.dtype())?;
                Ok(vec![Some(g.mul(&s)?)])
            }),
        },
    )
}

/// Numerically stable softmax over the last axis.
pub fn softmax(x: &Var) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().softmax(),
        x.requires_grad(),
        |out| {
            let out = out.clone();
            History {
                parents: vec![x.clone()],
                backward: Box::new(move |g| {
                    // d = y * (g - sum(g*y, axis=-1, keepdim))
                    let axis = g.dims().len() - 1;
                    let gy = g.mul(&out)?;
                    let s = gy.sum_axis(axis, true)?;
                    let gm = g.sub(&s)?;
                    Ok(vec![Some(out.mul(&gm)?)])
                }),
            }
        },
    )
}

/// Numerically stable log-softmax over the last axis (Phase 10 — the RL
/// policy log-probability primitive).
///
/// Forward `y = x - max(x) - log Σ exp(x - max(x))` (the tensor oracle
/// [`Tensor::log_softmax`]). Backward uses the softmax Jacobian's
/// structure: `∂y_a/∂x_b = δ_ab − softmax(x)_b`, so with `p` the
/// recomputed softmax rows and `S = Σ_a g_a` per row,
///
/// ```text
/// dL/dx_b = g_b − p_b · S
/// ```
///
/// (the softmax rows are recomputed in the backward closure — the tape
/// carries no activations, the same doctrine as `cross_entropy_last`).
/// Gradient-checked against central differences in the tests below.
pub fn log_softmax(x: &Var) -> Result<Var> {
    let x = x.clone();
    let xd = x.data().clone();
    with_grad(
        || x.data().log_softmax(),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                let p = xd.softmax()?;
                // S = rowwise sum of g, keepdim for broadcast
                let axis = g.dims().len() - 1;
                let s = g.sum_axis(axis, true)?;
                let ps = p.mul(&s)?;
                let d = g.sub(&ps)?;
                Ok(vec![Some(d)])
            }),
        },
    )
}

/// Stable log-sigmoid `log σ(x)` (Phase 10 — the Bradley-Terry / DPO
/// loss core). Forward is the two-branch tensor oracle
/// [`Tensor::log_sigmoid`] (never exponentiates a positive number);
/// backward is `dL/dx = g · (1 − σ(x))` with σ recomputed from the same
/// stable branches.
pub fn log_sigmoid(x: &Var) -> Result<Var> {
    let x = x.clone();
    let xd = x.data().clone();
    with_grad(
        || x.data().log_sigmoid(),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                // 1 − σ(x) = σ(−x); the unary path stays on the tensor's
                // device (the old host-vector form built a CPU constant).
                let m = xd.neg()?.sigmoid()?;
                Ok(vec![Some(g.mul(&m)?)])
            }),
        },
    )
}

/// Clamp (min/max saturation) to `[lo, hi]` (Phase 10 — PPO's ratio
/// clip). Backward passes the incoming gradient through where the input
/// lies inside the bounds and **zeroes** it where the output was
/// saturated (the standard subgradient; elements exactly at a bound pass
/// their gradient).
pub fn clamp(x: &Var, lo: f64, hi: f64) -> Result<Var> {
    // NaN on either bound (or lo > hi) errors: partial_cmp is None.
    if !matches!(
        lo.partial_cmp(&hi),
        Some(std::cmp::Ordering::Less) | Some(std::cmp::Ordering::Equal)
    ) {
        return Err(Error::InvalidArgument(format!(
            "clamp: lower bound {lo} exceeds upper bound {hi}"
        )));
    }
    let x = x.clone();
    let xd = x.data().clone();
    let dt = x.dtype();
    with_grad(
        || x.data().clamp(lo, hi),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                let xv = xd.to_f64s();
                let mask: Vec<f64> = xv
                    .iter()
                    .map(|&v| if lo <= v && v <= hi { 1.0 } else { 0.0 })
                    .collect();
                let m = Tensor::from_f64s(mask, xd_shape(xd.dims()), dt)?;
                Ok(vec![Some(g.mul(&m)?)])
            }),
        },
    )
}

/// Concatenate vars along `axis` (Phase 10 — the VLM's image-prefix
/// fusion). Forward is the tensor oracle [`t4_tensor::ops::concat`];
/// backward slices the incoming gradient along `axis` back apart, one
/// contiguous run per parent.
pub fn concat(vars: &[&Var], axis: usize) -> Result<Var> {
    if vars.is_empty() {
        return Err(Error::InvalidArgument(
            "concat: needs at least one var".into(),
        ));
    }
    let tensors: Vec<Tensor> = vars.iter().map(|v| v.data().clone()).collect();
    let refs: Vec<&Tensor> = tensors.iter().collect();
    let out_data = t4_tensor::ops::concat(&refs, axis)?;
    let requires = vars.iter().any(|v| v.requires_grad());
    if !requires {
        return Ok(Var::from_tensor(out_data, false));
    }
    // Which [start, length) run along `axis` belongs to each parent.
    let runs: Vec<(usize, usize)> = {
        let mut acc = 0;
        vars.iter()
            .map(|v| {
                let k = v.dims()[axis];
                let r = (acc, k);
                acc += k;
                r
            })
            .collect()
    };
    let parents: Vec<Var> = vars.iter().map(|v| (*v).clone()).collect();
    let hist = History {
        parents,
        backward: Box::new(move |g| {
            let mut grads = Vec::with_capacity(runs.len());
            for (start, len) in runs.iter() {
                grads.push(Some(g.slice(axis, *start, *start + *len)?));
            }
            Ok(grads)
        }),
    };
    Ok(make_var(out_data, Some(hist)))
}

/// Shape helper for elementwise backward closures (f64 values in the
/// parent's logical shape).
fn xd_shape(dims: &[usize]) -> Shape {
    Shape::new(dims.to_vec()).unwrap_or_else(|_| Shape::scalar())
}

// ---------------------------------------------------------------------------
// Shape ops
// ---------------------------------------------------------------------------

/// Reshape (grad reshapes back).
pub fn reshape(x: &Var, dims: Vec<usize>) -> Result<Var> {
    let x = x.clone();
    let d = x.dims();
    with_grad(
        || x.data().reshape(dims),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| Ok(vec![Some(g.reshape(d.clone())?)])),
        },
    )
}

/// Transpose two dims (grad transposes back).
pub fn transpose(x: &Var, d0: usize, d1: usize) -> Result<Var> {
    let x = x.clone();
    with_grad(
        || x.data().transpose(d0, d1),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| Ok(vec![Some(g.transpose(d0, d1)?)])),
        },
    )
}

/// Permute dims (grad applies the inverse permutation).
pub fn permute(x: &Var, order: Vec<usize>) -> Result<Var> {
    let x = x.clone();
    let mut inv = vec![0usize; order.len()];
    for (i, &o) in order.iter().enumerate() {
        inv[o] = i;
    }
    with_grad(
        || x.data().permute(order),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| Ok(vec![Some(g.permute(inv.clone())?)])),
        },
    )
}

/// Narrow (slice) one axis to `[start, start + length)` — the strided-slice
/// seed promised in the Phase-2 notes. Backward: the gradient is scattered
/// into a zero tensor of the parent's shape at the same window; the
/// untouched region receives zero gradient, which is exactly the derivative
/// of a selection.
pub fn narrow(x: &Var, dim: usize, start: usize, length: usize) -> Result<Var> {
    let x = x.clone();
    let full_dims: Vec<usize> = x.dims().to_vec();
    if dim >= full_dims.len() {
        return Err(Error::InvalidArgument(format!(
            "narrow: dim {dim} out of range for rank {}",
            full_dims.len()
        )));
    }
    if start + length > full_dims[dim] {
        return Err(Error::InvalidArgument(format!(
            "narrow: window [{start}, {}) exceeds dim {} of size {}",
            start + length,
            dim,
            full_dims[dim]
        )));
    }
    with_grad(
        || x.data().slice(dim, start, start + length),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| {
                let size = full_dims[dim];
                let outer: usize = full_dims[..dim].iter().product();
                let inner: usize = full_dims[dim + 1..].iter().product();
                if g.is_cuda() {
                    // Scatter each row of the window back to its home slot;
                    // the destination rows are distinct, so the add is exact.
                    let gv = g.to_contiguous()?.reshape(vec![outer * length, inner])?;
                    let ids: Vec<i64> = (0..outer)
                        .flat_map(|o| (0..length).map(move |k| (o * size + start + k) as i64))
                        .collect();
                    let backend = t4_tensor::device_backend()?;
                    let buf =
                        backend.scatter_add_rows(&gv.device_view()?, &ids, outer * size, inner)?;
                    let full = Tensor::from_cuda(buf, Shape::new(vec![outer * size, inner])?)?;
                    return Ok(vec![Some(full.reshape(full_dims.clone())?)]);
                }
                let gv = g.to_contiguous()?.to_f64s();
                let mut out = vec![0.0f64; outer * size * inner];
                for r in 0..outer {
                    let src = r * length * inner;
                    let dst = r * size * inner + start * inner;
                    out[dst..dst + length * inner].copy_from_slice(&gv[src..src + length * inner]);
                }
                let full = Tensor::from_f64s(out, Shape::new(full_dims.clone())?, g.dtype())?;
                Ok(vec![Some(full)])
            }),
        },
    )
}

/// Cast to another dtype (grad casts back).
pub fn to_dtype(x: &Var, dtype: DType) -> Result<Var> {
    let x = x.clone();
    let orig = x.dtype();
    with_grad(
        || x.data().to_dtype(dtype),
        x.requires_grad(),
        |_| History {
            parents: vec![x.clone()],
            backward: Box::new(move |g| Ok(vec![Some(g.to_dtype(orig)?)])),
        },
    )
}

// ---------------------------------------------------------------------------
// Tests (numerical gradient checking throughout)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use t4_core::Shape;

    fn var_f64(data: Vec<f64>, dims: Vec<usize>) -> Var {
        Var::from_tensor(
            Tensor::from_f64s(data, Shape::new(dims).unwrap(), DType::F64).unwrap(),
            true,
        )
    }

    /// Central-difference numerical gradient of a scalar function.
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

    /// Assert autograd matches central differences for every element.
    /// Zeroes `x0`'s gradient first so repeated checks are independent.
    fn check_grad(f: impl Fn(&Var) -> Result<Var> + Clone, x0: &Var, tol: f64) {
        x0.zero_grad();
        let y = f(x0).unwrap();
        y.backward().unwrap();
        let got = x0.grad().unwrap().to_f64s();
        let want = num_grad(move |v| f.clone()(v), x0, 1e-6);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= tol * (1.0 + w.abs()),
                "grad mismatch @ {i}: autograd {g} vs numeric {w}"
            );
        }
    }

    #[test]
    fn grad_add_mul_div_analytic() -> Result<()> {
        let a = var_f64(vec![1.0, -2.0, 3.5], vec![3]);
        let b = var_f64(vec![0.5, 2.0, -1.0], vec![3]);
        let y = {
            let c = mul(&a, &b)?;
            let d = add(&c, &b)?;
            div(&d, &a)?
        };
        y.backward().unwrap();
        // y = (ab + b)/a = b(a+1)/a; dy/da = -b/a^2; dy/db = (a+1)/a
        let av = [1.0, -2.0, 3.5];
        let bv = [0.5, 2.0, -1.0];
        for i in 0..3 {
            let expect = bv[i] * (-1.0 / (av[i] * av[i]));
            let got = a.grad().unwrap().to_f64s()[i];
            assert!((got - expect).abs() < 1e-9, "{i}: {got} vs {expect}");
            let expect_b = (av[i] + 1.0) / av[i];
            let got_b = b.grad().unwrap().to_f64s()[i];
            assert!((got_b - expect_b).abs() < 1e-9);
        }
        Ok(())
    }

    #[test]
    fn gradcheck_matmul_softmax() {
        let w = Var::from_tensor(
            Tensor::rand(Shape::new(vec![3, 3]).unwrap(), DType::F64, 11).unwrap(),
            false,
        );
        let x = var_f64(vec![0.3, -0.7, 1.2], vec![1, 3]);
        check_grad(
            |v| {
                let m = matmul(v, &w)?;
                let s = softmax(&m)?;
                sum_all(&s)
            },
            &x,
            1e-8,
        );
    }

    #[test]
    fn gradcheck_composite() {
        let y = var_f64(vec![0.5, 1.5, -0.25, 2.0], vec![4]);
        check_grad(
            |v| {
                let sq = mul(v, v)?;
                let one = add_scalar(&sq, 1.0)?;
                let l = log(&one)?;
                let s = sum_all(&l)?;
                div_scalar(&s, 4.0)
            },
            &y,
            1e-8,
        );
    }

    #[test]
    fn gradcheck_unary_zoo() {
        let fns: Vec<fn(&Var) -> Result<Var>> = vec![
            |v| sum_all(&exp(v)?),
            |v| {
                let a = add_scalar(v, 3.0)?;
                let l = log(&a)?;
                sum_all(&l)
            },
            |v| {
                let a = add_scalar(v, 4.0)?;
                let s = sqrt(&a)?;
                sum_all(&s)
            },
            |v| sum_all(&tanh(v)?),
            |v| sum_all(&sigmoid(v)?),
            |v| {
                let nv = neg(v)?;
                let m = mul(v, &nv)?;
                sum_all(&m)
            },
        ];
        for f in fns {
            let x = var_f64(vec![0.7, -1.1, 2.3], vec![3]);
            check_grad(f, &x, 1e-8);
        }
    }

    #[test]
    fn gradcheck_broadcast_and_shape_ops() -> Result<()> {
        // (a + b broadcast) squared, tanh'd, reshaped, summed.
        let a = var_f64(vec![0.2, -0.4, 0.9, 1.1, -2.0, 0.5], vec![2, 3]);
        let b = var_f64(vec![0.1, 0.2, 0.3], vec![3]);
        let y = {
            let s = add(&a, &b)?;
            let m = mul(&s, &s)?;
            let t = tanh(&m)?;
            let r = reshape(&t, vec![6])?;
            sum_all(&r)?
        };
        y.backward().unwrap();
        let ga = a.grad().unwrap().to_f64s();
        let gb = b.grad().unwrap().to_f64s();
        // b's grad must be the unbroadcast column-sum of a's grad
        let col_sums: Vec<f64> = (0..3)
            .map(|j| (0..2).map(|i| ga[i * 3 + j]).sum::<f64>())
            .collect();
        for (g, c) in gb.iter().zip(col_sums.iter()) {
            assert!((g - c).abs() < 1e-12);
        }

        // transpose / permute gradchecks
        let m2 = var_f64(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        check_grad(
            |v| {
                let t = transpose(v, 0, 1)?;
                let mm = matmul(&t, &t)?;
                sum_all(&mm)
            },
            &m2,
            1e-8,
        );
        let v3 = var_f64((1..=6).map(|i| i as f64).collect(), vec![1, 2, 3]);
        check_grad(
            |x| {
                let p = permute(x, vec![2, 0, 1])?;
                let sq = mul(&p, &p)?;
                sum_all(&sq)
            },
            &v3,
            1e-8,
        );
        Ok(())
    }

    #[test]
    fn gradcheck_reductions() {
        let x = var_f64((1..=6).map(|i| i as f64).collect(), vec![2, 3]);
        check_grad(
            |v| {
                let s = sum_axis(v, 0, false)?;
                let sq = mul(&s, &s)?;
                sum_all(&sq)
            },
            &x,
            1e-8,
        );
        check_grad(
            |v| {
                let m = mean_axis(v, 1, true)?;
                let sq = mul(&m, &m)?;
                sum_all(&sq)
            },
            &x,
            1e-8,
        );
        check_grad(
            |v| {
                let m = mean_all(v)?;
                let sq = mul(&m, &m)?;
                sum_all(&sq)
            },
            &x,
            1e-8,
        );
    }

    #[test]
    fn grad_accumulation_two_consumers() -> Result<()> {
        let x = var_f64(vec![2.0], vec![1]);
        // f = x*x + x*x*x => df/dx = 2x + 3x^2 = 16 at x=2
        let a = mul(&x, &x)?;
        let b = mul(&mul(&x, &x)?, &x)?;
        let f = add(&a, &b)?;
        f.backward().unwrap();
        let g = x.grad().unwrap().item_f64().unwrap();
        assert!((g - 16.0).abs() < 1e-9, "got {g}");
        Ok(())
    }

    #[test]
    fn grad_accumulates_across_losses() -> Result<()> {
        let x = var_f64(vec![1.0], vec![1]);
        let l1 = mul(&x, &x)?;
        l1.backward().unwrap();
        let l2 = mul_scalar(&x, 3.0)?;
        l2.backward().unwrap();
        // d(x^2)/dx + d(3x)/dx = 2 + 3
        assert!((x.grad().unwrap().item_f64().unwrap() - 5.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn no_grad_path() {
        let a = Var::from_f32s(vec![1.0, 2.0], Shape::new(vec![2]).unwrap(), false).unwrap();
        let b = Var::from_f32s(vec![3.0, 4.0], Shape::new(vec![2]).unwrap(), false).unwrap();
        let c = add(&a, &b).unwrap();
        assert!(!c.requires_grad());
        assert!(c.backward().is_err());
    }

    #[test]
    fn mixed_precision_grads() -> Result<()> {
        // bf16 leaf, f32 compute via cast; grads round-trip dtypes.
        let x = Var::from_tensor(
            Tensor::from_f64s(vec![0.5, 1.5], Shape::new(vec![2]).unwrap(), DType::Bf16).unwrap(),
            true,
        );
        let xf = to_dtype(&x, DType::F32)?;
        let y = sum_all(&mul(&xf, &xf)?)?;
        y.backward().unwrap();
        let g = x.grad().unwrap();
        assert_eq!(g.dtype(), DType::Bf16);
        let vals = g.to_f64s();
        assert!((vals[0] - 1.0).abs() < 0.01);
        assert!((vals[1] - 3.0).abs() < 0.01);
        Ok(())
    }

    #[test]
    fn scalar_ops_grads() -> Result<()> {
        // ((x*5 - 1) + 2) / 4 = 5x/4 + 1/4; d/dx = 5/4
        let x = var_f64(vec![2.0], vec![1]);
        let y = div_scalar(
            &add_scalar(&sub_scalar(&mul_scalar(&x, 5.0)?, 1.0)?, 2.0)?,
            4.0,
        )?;
        y.backward().unwrap();
        assert!((x.grad().unwrap().item_f64().unwrap() - 1.25).abs() < 1e-9);

        // rsub_scalar: v - x => grad -1 (fresh gradient slot)
        x.zero_grad();
        let z = rsub_scalar(&x, 10.0)?;
        z.backward().unwrap();
        assert!((x.grad().unwrap().item_f64().unwrap() - (-1.0)).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn abs_grad() -> Result<()> {
        let x = var_f64(vec![-3.0, 2.0], vec![2]);
        let y = sum_all(&abs(&x)?)?;
        y.backward().unwrap();
        assert_eq!(x.grad().unwrap().to_f64s(), vec![-1.0, 1.0]);
        Ok(())
    }

    #[test]
    fn batched_matmul_gradcheck() {
        let a = var_f64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 2, 2]);
        let b = var_f64(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], vec![2, 2, 2]);
        check_grad(
            |v| {
                let m = batched_matmul(v, &b)?;
                sum_all(&m)
            },
            &a,
            1e-8,
        );
        check_grad(
            |v| {
                let m = batched_matmul(&a, v)?;
                sum_all(&m)
            },
            &b,
            1e-8,
        );
    }

    #[test]
    fn manual_sgd_training_loop() -> Result<()> {
        // A tiny manual SGD loop proves the graph machinery end to end.
        let w = var_f64(vec![1.0], vec![1]);
        for _ in 0..50 {
            let y = sum_all(&mul(&w, &w)?)?; // y = w^2
            y.backward().unwrap();
            let g = w.grad().unwrap().item_f64().unwrap();
            let new_w = Tensor::from_f64s(
                vec![w.data().item_f64().unwrap() - 0.1 * g],
                Shape::new(vec![1]).unwrap(),
                DType::F64,
            )
            .unwrap();
            w.set_data(new_w).unwrap();
            w.zero_grad();
        }
        // GD on w^2 from 1.0 with lr 0.1: w = 0.9^50 ≈ 0.005
        assert!(w.data().item_f64().unwrap().abs() < 1e-3);
        Ok(())
    }

    #[test]
    fn softmax_grad_jacobian_structure() -> Result<()> {
        let x = var_f64(vec![1.0, 2.0, 3.0], vec![1, 3]);
        let y = softmax(&x)?;
        let target = Var::from_tensor(
            Tensor::from_f64s(
                vec![1.0, 0.0, 0.0],
                Shape::new(vec![1, 3]).unwrap(),
                DType::F64,
            )
            .unwrap(),
            false,
        );
        let f = sum_all(&mul(&y, &target)?)?;
        f.backward().unwrap();
        let g = x.grad().unwrap().to_f64s();
        let yv = y.data().to_f64s();
        // f = sum(softmax(x) * target); df/dx_j = y_j * (t_j - sum_k t_k y_k)
        let t = [1.0, 0.0, 0.0];
        let dot = yv[0]; // sum_k t_k y_k = y_0
        for j in 0..3 {
            let expect = yv[j] * (t[j] - dot);
            assert!((g[j] - expect).abs() < 1e-10, "{j}: {} vs {expect}", g[j]);
        }
        Ok(())
    }

    #[test]
    fn graph_is_freed_after_backward() -> Result<()> {
        let x = var_f64(vec![1.0], vec![1]);
        let y = sum_all(&mul(&x, &x)?)?;
        y.backward().unwrap();
        // A second backward on the consumed graph is a documented no-op
        // (the history was freed); it must not double gradients.
        y.backward().unwrap();
        assert_eq!(x.grad().unwrap().to_f64s(), vec![2.0]);
        // but a fresh forward works and accumulates
        let y2 = sum_all(&mul(&x, &x)?)?;
        y2.backward().unwrap();
        assert_eq!(x.grad().unwrap().to_f64s(), vec![4.0]); // 2 + 2
        Ok(())
    }

    #[test]
    fn narrow_forward_and_gradcheck() {
        // Forward: rows [0,2) of a 3x4 matrix (the zero-grad region is the
        // derivative of the selection).
        let x = var_f64(
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            vec![3, 4],
        );
        let s = narrow(&x, 0, 0, 2).unwrap();
        assert_eq!(s.dims(), vec![2, 4]);
        assert_eq!(
            s.data().to_f64s(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
        let s2 = narrow(&x, 1, 1, 3).unwrap();
        assert_eq!(s2.dims(), vec![3, 3]);
        assert_eq!(
            s2.data().to_f64s(),
            vec![2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 10.0, 11.0, 12.0]
        );

        // Gradients: analytic scatter + central-difference check.
        let loss = sum_all(&mul(&s2, &s2).unwrap()).unwrap();
        loss.backward().unwrap();
        // d sum(sel^2) = 2*sel elsewhere 0: cols 1..4 get 2*val, col 0 gets 0.
        assert_eq!(
            x.grad().unwrap().to_f64s(),
            vec![0.0, 4.0, 6.0, 8.0, 0.0, 12.0, 14.0, 16.0, 0.0, 20.0, 22.0, 24.0]
        );

        // Central-difference over a rank-3 narrow (dim 2, middle window).
        let x3 = var_f64((0..2 * 2 * 5).map(|i| i as f64).collect(), vec![2, 2, 5]);
        // tol 1e-7: values up to ~20 make the 1e-6-step central difference
        // itself carry ~1e-7 of floating-point noise; other suites with
        // small values keep 1e-8.
        check_grad(
            |v| {
                let s = narrow(v, 2, 1, 3)?;
                sum_all(&mul(&s, &s)?)
            },
            &x3,
            1e-7,
        );

        // Guards.
        assert!(narrow(&x, 2, 0, 1).is_err()); // dim out of range
        assert!(narrow(&x, 0, 2, 2).is_err()); // window past end
    }
}

#[cfg(test)]
mod phase10_tests {
    use super::*;
    use crate::ops::{clamp, concat, log_sigmoid, log_softmax};

    fn var_f64(data: Vec<f64>, dims: Vec<usize>) -> Var {
        Var::from_tensor(
            Tensor::from_f64s(data, Shape::new(dims).unwrap(), DType::F64).unwrap(),
            true,
        )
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

    fn check_grad(f: impl Fn(&Var) -> Result<Var> + Clone, x0: &Var, tol: f64) {
        x0.zero_grad();
        let y = f(x0).unwrap();
        y.backward().unwrap();
        let got = x0.grad().unwrap().to_f64s();
        let want = num_grad(move |v| f.clone()(v), x0, 1e-6);
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= tol * (1.0 + w.abs()),
                "grad mismatch @ {i}: autograd {g} vs numeric {w}"
            );
        }
    }

    #[test]
    fn gradcheck_log_softmax_via_sum() {
        // sum(log_softmax(x)) exercises the full-row Jacobian.
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 3, 4]).unwrap(), DType::F64, 55).unwrap(),
            true,
        );
        check_grad(|v| sum_all(&log_softmax(v).unwrap()), &x, 1e-7);
    }

    #[test]
    fn gradcheck_log_softmax_weighted() {
        // A weighted sum (not uniform) so every row's S differs.
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![3, 5]).unwrap(), DType::F64, 56).unwrap(),
            true,
        );
        let w = Tensor::from_f64s(
            vec![1.0, -2.0, 0.5],
            Shape::new(vec![3, 1]).unwrap(),
            DType::F64,
        )
        .unwrap();
        check_grad(
            |v| {
                let ls = log_softmax(v).unwrap();
                let wv = Var::from_tensor(w.clone(), false);
                sum_all(&mul(&ls, &wv).unwrap())
            },
            &x,
            1e-7,
        );
    }

    #[test]
    fn gradcheck_log_sigmoid() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 3]).unwrap(), DType::F64, 57)
                .unwrap()
                .mul_scalar(3.0)
                .unwrap(),
            true,
        );
        check_grad(|v| sum_all(&log_sigmoid(v).unwrap()), &x, 1e-9);
        // the value form: log σ(x) = log(sigmoid(x)) where the latter is
        // representable
        let small = var_f64(vec![-1.5, 0.2, 1.0], vec![3]);
        let a = log_sigmoid(&small).unwrap().data().to_f64s();
        let b = small.data().sigmoid().unwrap().log().unwrap().to_f64s();
        for (i, (p, q)) in a.iter().zip(b.iter()).enumerate() {
            assert!((p - q).abs() < 1e-12, "{i}: {p} vs {q}");
        }
    }

    #[test]
    fn gradcheck_clamp() {
        let x = var_f64(vec![-3.0, -0.8, 0.0, 0.9, 5.0], vec![5]);
        check_grad(|v| sum_all(&clamp(v, -1.0, 1.0).unwrap()), &x, 1e-9);
        // saturated elements carry zero gradient exactly
        x.zero_grad();
        let y = clamp(&x, -1.0, 1.0).unwrap();
        y.backward().unwrap();
        let g = x.grad().unwrap().to_f64s();
        assert_eq!(g[0], 0.0); // -3.0 saturated low
        assert_eq!(g[4], 0.0); // 5.0 saturated high
        assert!(g[1].abs() > 0.0 && g[3].abs() > 0.0);
        assert!(clamp(&x, 1.0, -1.0).is_err());
    }

    #[test]
    fn gradcheck_concat() {
        let a = var_f64((0..6).map(|i| i as f64).collect(), vec![2, 3]);
        let b = var_f64((10..16).map(|i| i as f64).collect(), vec![2, 3]);
        // sum(concat(a,b) * w) with different weights per part
        let w = Tensor::from_f64s(
            (0..12).map(|i| (i as f64 + 1.0) * 0.3).collect(),
            Shape::new(vec![2, 6]).unwrap(),
            DType::F64,
        )
        .unwrap();
        {
            a.zero_grad();
            b.zero_grad();
            let c = concat(&[&a, &b], 1).unwrap();
            let wv = Var::from_tensor(w.clone(), false);
            let s = sum_all(&mul(&c, &wv).unwrap()).unwrap();
            s.backward().unwrap();
            // The per-part gradients are exactly the corresponding column
            // slices of w (concat's backward is a pure slice along the
            // concat axis — column 0..3 of every row to a, 3..6 to b).
            let wv = w.to_f64s();
            let ga = a.grad().unwrap().to_f64s();
            let gb = b.grad().unwrap().to_f64s();
            assert_eq!(ga, vec![wv[0], wv[1], wv[2], wv[6], wv[7], wv[8]]);
            assert_eq!(gb, vec![wv[3], wv[4], wv[5], wv[9], wv[10], wv[11]]);
        }
        // Numeric check on the same setup through one Var at a time
        let f = |v: &Var| -> Result<Var> {
            let c = concat(&[v, &b], 1)?;
            let wv = Var::from_tensor(w.clone(), false);
            sum_all(&mul(&c, &wv)?)
        };
        check_grad(f, &a, 1e-7);
    }

    #[test]
    fn concat_no_grad_when_parents_frozen() {
        let a = var_f64(vec![1.0, 2.0], vec![1, 2]);
        let b = var_f64(vec![3.0, 4.0], vec![1, 2]);
        let af = a.detach();
        let bf = b.detach();
        let c = concat(&[&af, &bf], 1).unwrap();
        assert!(!c.requires_grad());
        // mixed: one parent requires grad
        let c2 = concat(&[&a, &bf], 1).unwrap();
        assert!(c2.requires_grad());
        let s = sum_all(&c2).unwrap();
        s.backward().unwrap();
        assert!(a.grad().is_some());
        assert!(b.grad().is_none());
    }
}
