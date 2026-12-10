//! Transformer building blocks — CPU reference implementations.
//!
//! These are T4's *own* implementations of the decoder-block primitives
//! (Llama/Qwen/Mistral/Gemma family), written from their mathematical
//! definitions:
//!
//! * [`Tensor::silu`] — SiLU/SwiGLU activation `x * sigmoid(x)`.
//! * [`Tensor::rms_norm`] — RMSNorm over the last dim.
//! * [`Tensor::rope`] / [`Tensor::rope_positions`] — rotary position
//!   embeddings (HF Llama "rotate-half" pairing convention).
//! * [`swiglu`] — SwiGLU FFN activation `silu(gate) * up`.
//! * [`causal_additive_mask`] — decoder causal mask (0 / `-1e30`).
//! * [`attention`] — scaled dot-product attention with **GQA** and causal
//!   masking.
//!
//! Compute is f64-widened and rounded back into the storage dtype
//! (correctness first — the crate doctrine; fused/vectorized versions are
//! the Phase 8 kernel work, and these functions are the numerical oracle
//! those kernels are validated against).
//!
//! Their differentiable counterparts live in `t4-autograd::nn`; the full
//! transformer block that stacks them lives in `t4-models::block`.

use t4_core::{DType, Error, Result, Shape};

use crate::device::{device_backend, UnaryOp};
use crate::tensor::Tensor;

/// Large negative sentinel used to mask positions before a softmax (a
/// finite stand-in for `-inf` so downstream arithmetic never produces
/// NaNs; `exp(-1e30 - max)` underflows to exactly 0).
pub const MASK_SENTINEL: f64 = -1e30;

impl Tensor {
    /// SiLU / swish activation: `x * sigmoid(x)`.
    pub fn silu(&self) -> Result<Tensor> {
        let s = self.sigmoid()?;
        self.mul(&s)
    }

    /// GPT-2's GELU ("gelu_new", the tanh approximation — what HF GPT-2
    /// checkpoints ship as `activation_function: "gelu_new"`):
    ///
    /// ```text
    /// gelu_new(x) = 0.5 x (1 + tanh(t)),  t = sqrt(2/pi) (x + 0.044715 x^3)
    /// ```
    ///
    /// The exact erf form (`nn.GELU` default) differs by < 1e-3 in absolute
    /// value; GPT-2 compatibility requires *this* variant, so it is the
    /// reference and the two are never silently interchanged.
    pub fn gelu_new(&self) -> Result<Tensor> {
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: self.dtype(),
                context: "gelu_new is defined for float dtypes".into(),
            });
        }
        if self.is_cuda() {
            let backend = device_backend()?;
            let a = self.to_contiguous()?;
            let buf = backend.unary(UnaryOp::GeluNew, &a.device_view()?, 0.0, 0.0, 0.0)?;
            return Tensor::from_cuda(buf, self.shape.clone());
        }
        // f64 compute, stored back into the storage dtype (crate doctrine).
        let v = self.to_f64s();
        const C: f64 = 0.7978845608028654; // sqrt(2/pi)
        let out: Vec<f64> = v
            .iter()
            .map(|&x| {
                let t = C * (x + 0.044715 * x * x * x);
                0.5 * x * (1.0 + t.tanh())
            })
            .collect();
        Tensor::from_storage(
            crate::Storage::from_f64s(out, self.dtype()),
            self.shape.clone(),
        )
    }

    /// RMSNorm over the last dim: `y = x / sqrt(mean(x^2) + eps) * weight`.
    ///
    /// `weight` is a rank-1 tensor matching the last dim (broadcast). `eps`
    /// must be >= 0 (1e-6 / 1e-5 in the target model families).
    pub fn rms_norm(&self, weight: &Tensor, eps: f64) -> Result<Tensor> {
        let rank = self.shape().rank();
        if rank == 0 {
            return Err(Error::InvalidArgument(
                "rms_norm: input must have rank >= 1".into(),
            ));
        }
        if eps < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "rms_norm: eps must be >= 0, got {eps}"
            )));
        }
        let d = self.dims()[rank - 1];
        if weight.shape().rank() != 1 || weight.dims()[0] != d {
            return Err(Error::ShapeMismatch {
                expected: vec![d],
                actual: weight.dims().to_vec(),
                context: "rms_norm: weight must be rank-1 matching the last dim".into(),
            });
        }
        if !self.dtype().is_float() || !weight.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: if self.dtype().is_float() {
                    weight.dtype()
                } else {
                    self.dtype()
                },
                context: "rms_norm is defined for float dtypes".into(),
            });
        }
        if self.dtype() != weight.dtype() {
            return Err(Error::DtypeMismatch {
                expected: self.dtype(),
                actual: weight.dtype(),
                context: "rms_norm requires matching dtypes; convert with to_dtype".into(),
            });
        }
        // r = 1 / sqrt(mean(x^2) + eps), shape [..., 1] (broadcast-ready).
        let ms = self.mul(self)?.mean_axis(rank - 1, true)?;
        let denom = ms.add_scalar(eps)?.sqrt()?;
        let ones = Tensor::ones_on(denom.device(), denom.shape().clone(), self.dtype())?;
        let r = ones.div(&denom)?;
        let normalized = self.mul(&r)?; // [..., D] * [..., 1]
        normalized.mul(weight) // [..., D] * [D]
    }

    /// LayerNorm over the last dim (GPT-2 `nn.LayerNorm` semantics, biased
    /// variance): `y = (x - mean) / sqrt(var + eps) * weight + bias`.
    ///
    /// `weight`/`bias` are rank-1 tensors matching the last dim; `eps`
    /// must be >= 0 (GPT-2 ships 1e-5).
    pub fn layer_norm(&self, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
        let rank = self.shape().rank();
        if rank == 0 {
            return Err(Error::InvalidArgument(
                "layer_norm: input must have rank >= 1".into(),
            ));
        }
        if eps < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "layer_norm: eps must be >= 0, got {eps}"
            )));
        }
        let d = self.dims()[rank - 1];
        for (t, name) in [(weight, "weight"), (bias, "bias")] {
            if t.shape().rank() != 1 || t.dims()[0] != d {
                return Err(Error::ShapeMismatch {
                    expected: vec![d],
                    actual: t.dims().to_vec(),
                    context: format!("layer_norm: {name} must be rank-1 matching the last dim"),
                });
            }
        }
        for t in [self, weight, bias] {
            if !t.dtype().is_float() {
                return Err(Error::UnsupportedDtype {
                    dtype: t.dtype(),
                    context: "layer_norm is defined for float dtypes".into(),
                });
            }
        }
        if self.dtype() != weight.dtype() || self.dtype() != bias.dtype() {
            return Err(Error::DtypeMismatch {
                expected: self.dtype(),
                actual: if self.dtype() != weight.dtype() {
                    weight.dtype()
                } else {
                    bias.dtype()
                },
                context: "layer_norm requires matching dtypes; convert with to_dtype".into(),
            });
        }
        // mu [..., 1]; xhat; var = mean(xhat^2); r = 1/sqrt(var + eps).
        let mu = self.mean_axis(rank - 1, true)?;
        let xhat = self.sub(&mu)?;
        let var = xhat.mul(&xhat)?.mean_axis(rank - 1, true)?;
        let denom = var.add_scalar(eps)?.sqrt()?;
        let ones = Tensor::ones_on(denom.device(), denom.shape().clone(), self.dtype())?;
        let r = ones.div(&denom)?;
        let normalized = xhat.mul(&r)?;
        let scaled = normalized.mul(weight)?;
        scaled.add(bias) // [..., D] + [D]
    }

    /// Rotary position embedding with positions `0..seq` (the causal-LM
    /// default); see [`Tensor::rope_positions`] for the general form.
    ///
    /// Layout: `[..., seq, head_dim]` (leading dims are batch/heads in any
    /// arrangement). `head_dim` must be even. Pairing uses the
    /// rotate-half convention: dims `i < D/2` pair with `i + D/2`
    /// (HF Llama/Qwen/Mistral/Gemma all ship weights in this convention).
    ///
    /// For position `m` and pair frequency `inv_freq_j = theta^(-2j/D)`:
    ///
    /// ```text
    /// y[i]        = x[i] * cos(a) - x[i + D/2] * sin(a)
    /// y[i + D/2]  = x[i + D/2] * cos(a) + x[i] * sin(a),   a = m * inv_freq_j
    /// ```
    pub fn rope(&self, theta: f64) -> Result<Tensor> {
        let rank = self.shape().rank();
        if rank < 2 {
            return Err(Error::InvalidArgument(
                "rope: input must have rank >= 2 (..., seq, head_dim)".into(),
            ));
        }
        let seq = self.dims()[rank - 2];
        let positions: Vec<i64> = (0..seq as i64).collect();
        self.rope_positions(&positions, theta)
    }

    /// Rotary position embedding with **explicit** positions (may be
    /// negative — the backward pass applies the inverse rotation, which is
    /// the same transform with negated positions).
    pub fn rope_positions(&self, positions: &[i64], theta: f64) -> Result<Tensor> {
        let rank = self.shape().rank();
        if rank < 2 {
            return Err(Error::InvalidArgument(
                "rope_positions: input must have rank >= 2 (..., seq, head_dim)".into(),
            ));
        }
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: self.dtype(),
                context: "rope is defined for float dtypes".into(),
            });
        }
        if theta <= 0.0 || !theta.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "rope_positions: theta must be positive and finite, got {theta}"
            )));
        }
        let seq = self.dims()[rank - 2];
        let d = self.dims()[rank - 1];
        if !d.is_multiple_of(2) {
            return Err(Error::InvalidArgument(format!(
                "rope_positions: head_dim {d} must be even (rotate-half pairing)"
            )));
        }
        if positions.len() != seq {
            return Err(Error::ShapeMismatch {
                expected: vec![seq],
                actual: vec![positions.len()],
                context: "rope_positions: one position per sequence step".into(),
            });
        }
        if self.is_cuda() {
            let src = self.to_contiguous()?;
            let batch = src.numel() / (seq * d);
            let backend = device_backend()?;
            let buf = backend.rope(&src.device_view()?, batch, 1, seq, d, theta, positions)?;
            return Tensor::from_cuda(buf, self.shape.clone());
        }
        let src = self.to_contiguous()?;
        let half = d / 2;
        // inv_freq_j = theta^(-2j / D) for j = 0..D/2 (f64 math, the oracle).
        let inv_freq: Vec<f64> = (0..half)
            .map(|j| theta.powf(-(2.0 * j as f64) / d as f64))
            .collect();
        let data = src.to_f64s();
        let mut out = vec![0.0f64; data.len()];
        let rows = data.len() / (seq * d);
        for row in 0..rows {
            for (s, &pos) in positions.iter().enumerate() {
                let base = (row * seq + s) * d;
                let m = pos as f64;
                for j in 0..half {
                    let angle = m * inv_freq[j];
                    let (c, sn) = (angle.cos(), angle.sin());
                    let x1 = data[base + j];
                    let x2 = data[base + half + j];
                    out[base + j] = x1 * c - x2 * sn;
                    out[base + half + j] = x2 * c + x1 * sn;
                }
            }
        }
        Tensor::from_storage(
            crate::Storage::from_f64s(out, self.dtype()),
            self.shape.clone(),
        )
    }
}

/// SwiGLU FFN activation: `silu(gate) * up` (equal shapes, elementwise).
pub fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    if gate.shape() != up.shape() {
        return Err(Error::ShapeMismatch {
            expected: gate.dims().to_vec(),
            actual: up.dims().to_vec(),
            context: "swiglu: gate and up must have identical shapes".into(),
        });
    }
    let act = gate.silu()?;
    act.mul(up)
}

/// Decoder causal mask as an **additive** `[rows, cols]` tensor: `0` where
/// key `j` is visible to query `i` (`j <= i`), [`MASK_SENTINEL`] otherwise.
///
/// `rows`/`cols` are the query/key lengths (equal for self-attention).
/// Add it to attention scores before the softmax.
pub fn causal_additive_mask(rows: usize, cols: usize, dtype: DType) -> Result<Tensor> {
    if !dtype.is_float() {
        return Err(Error::UnsupportedDtype {
            dtype,
            context: "causal_additive_mask is defined for float dtypes".into(),
        });
    }
    let mut data = vec![0.0f64; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            if j > i {
                data[i * cols + j] = MASK_SENTINEL;
            }
        }
    }
    Tensor::from_storage(
        crate::Storage::from_f64s(data, dtype),
        Shape::new(vec![rows, cols])?,
    )
}

/// Scaled dot-product attention (CPU reference).
///
/// * `q`: `[batch, q_heads, seq, head_dim]`
/// * `k`, `v`: `[batch, kv_heads, seq, head_dim]`
///
/// **GQA**: `q_heads` must be a multiple of `kv_heads`; KV head `i` serves
/// the consecutive group of query heads `[i*group, (i+1)*group)` — the
/// `tile_axis` expansion. MHA is the `q_heads == kv_heads` special case.
///
/// `causal` adds [`causal_additive_mask`] before the softmax. The output
/// layout matches `q`: `[batch, q_heads, seq, head_dim]`.
///
/// This is the numerical oracle for the Phase 3 CUDA kernels and the
/// Phase 8 flash-attention kernel; per-(batch, head) 2-D matmuls keep the
/// code dumb and reviewable.
/// Shared q/k/v validation for the attention family (reference and flash):
/// rank-4 floats `[B, H, S, Dh]`, one dtype, agreeing batch/seq/head_dim,
/// `k`/`v` sharing the kv-head count, `q_heads` a positive multiple of
/// `kv_heads` (GQA). Returns `(batch, q_heads, kv_heads, seq, head_dim,
/// group)`.
fn validate_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> Result<(usize, usize, usize, usize, usize, usize)> {
    for (t, name) in [(q, "q"), (k, "k"), (v, "v")] {
        if t.shape().rank() != 4 {
            return Err(Error::InvalidArgument(format!(
                "attention: {name} must be rank 4 [batch, heads, seq, head_dim], got rank {}",
                t.shape().rank()
            )));
        }
        if !t.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: t.dtype(),
                context: format!("attention: {name} must be a float dtype"),
            });
        }
    }
    if q.dtype() != k.dtype() || q.dtype() != v.dtype() {
        return Err(Error::DtypeMismatch {
            expected: q.dtype(),
            actual: k.dtype(),
            context: "attention: q/k/v must share a dtype; convert with to_dtype".into(),
        });
    }
    let (bq, hq, sq, dh) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (bk, hk, sk, dhk) = (k.dims()[0], k.dims()[1], k.dims()[2], k.dims()[3]);
    let (bv, hv, sv, dhv) = (v.dims()[0], v.dims()[1], v.dims()[2], v.dims()[3]);
    if bq != bk || bq != bv || sq != sk || sq != sv || dh != dhk || dh != dhv {
        return Err(Error::ShapeMismatch {
            expected: q.dims().to_vec(),
            actual: k.dims().to_vec(),
            context: "attention: batch, seq and head_dim must agree across q/k/v".into(),
        });
    }
    if hv != hk {
        return Err(Error::InvalidArgument(format!(
            "attention: k and v must share the kv-head count ({hk} vs {hv})"
        )));
    }
    if hq < hk || hq % hk != 0 {
        return Err(Error::InvalidArgument(format!(
            "attention: q_heads {hq} must be a positive multiple of kv_heads {hk} (GQA)"
        )));
    }
    Ok((bq, hq, hk, sq, dh, hq / hk))
}

pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
    let (bq, hq, _hk, sq, dh, group) = validate_attention(q, k, v)?;

    // ---- GQA expansion (identity view when MHA) ----
    let kx = if group == 1 {
        k.clone()
    } else {
        k.tile_axis(1, group)?
    };
    let vx = if group == 1 {
        v.clone()
    } else {
        v.tile_axis(1, group)?
    };

    let qc = q.to_contiguous()?;
    let kc = kx.to_contiguous()?;
    let vc = vx.to_contiguous()?;
    let scale = 1.0 / (dh as f64).sqrt();
    let mask = if causal {
        causal_additive_mask(sq, sq, q.dtype())?
    } else {
        Tensor::zeros(Shape::new(vec![sq, sq])?, q.dtype())? // no-op addend
    };

    let mut out = vec![0.0f64; qc.numel()];
    for b in 0..bq {
        for h in 0..hq {
            let q_bh = head_view(&qc, b, h)?; // [S, Dh]
            let k_bh = head_view(&kc, b, h)?; // [S, Dh]
            let v_bh = head_view(&vc, b, h)?; // [S, Dh]
            let kt = k_bh.t()?; // [Dh, S]
            let mut scores = q_bh.matmul(&kt)?; // [S, S]
            scores = scores.mul_scalar(scale)?;
            scores = scores.add(&mask)?; // broadcast [S,S] over [B,H,S,S]-per-head
            let attn = scores.softmax()?; // rows over last axis
            let o = attn.matmul(&v_bh)?; // [S, Dh]
            let dst = (b * hq + h) * sq * dh;
            out[dst..dst + sq * dh].copy_from_slice(&o.to_f64s());
        }
    }
    Tensor::from_storage(
        crate::Storage::from_f64s(out, q.dtype()),
        Shape::new(vec![bq, hq, sq, dh])?,
    )
}

// ---------------------------------------------------------------------------
// Phase 8: Flash-Attention style attention (online-softmax streaming)
// ---------------------------------------------------------------------------

/// Query-tile edge for the blocked flash loops (rows of `[Br, Dh]`).
const FLASH_Q_TILE: usize = 64;
/// Key/value-tile edge for the blocked flash loops (`[Bk, Dh]`).
const FLASH_KV_TILE: usize = 64;

/// Flash-Attention style scaled dot-product attention (Phase 8, CPU path).
///
/// The online-softmax streaming algorithm over `[Br, Bk]` tiles: for each
/// query row the softmax statistics are maintained incrementally (running
/// max `m`, running normalizer `l`, running weighted value sum) and
/// **rescaled** as each KV tile arrives — the mathematical output equals
/// [`attention`] exactly, but the `[S, S]` score and probability matrices
/// are never materialized. That is the flash property: O(S) softmax
/// working memory instead of O(S²), at O(S²·Dh) compute unchanged.
///
/// Layouts and GQA semantics match [`attention`]: `q [B, Hq, S, Dh]`,
/// `k`/`v [B, Hkv, S, Dh]` → `[B, Hq, S, Dh]`. Compute is f64-widened on
/// F64 tiles and rounded once, at the end, into `q`'s dtype — the
/// streaming rescaling changes only the *order* of the summations, so the
/// result matches the reference within the final rounding (≤1 ulp in
/// practice; asserted by the tests).
pub fn flash_attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
    Ok(flash_attention_parts(q, k, v, causal)?.0)
}

/// The streaming core behind [`flash_attention`]: returns the output plus
/// the per-row logsumexp `lse [B, Hq, S]` (row statistics the flash
/// *backward* needs to recompute probabilities tile-by-tile — see
/// [`flash_attention_backward`]).
///
/// Per (batch, q-head): `q` rows stream in tiles of [`FLASH_Q_TILE`] over
/// KV tiles of [`FLASH_KV_TILE`] taken from the head's **kv-group head**
/// (`h / group`) — no GQA expansion tensor is ever built either. Causal
/// KV tiles that lie entirely beyond the last query row of the tile are
/// skipped outright; the diagonal-crossing tiles carry the additive mask.
pub fn flash_attention_parts(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
) -> Result<(Tensor, Vec<f64>)> {
    let (b, hq, _hk, s, dh, group) = validate_attention(q, k, v)?;
    let scale = 1.0 / (dh as f64).sqrt();

    let qc = q.to_contiguous()?.to_dtype(DType::F64)?;
    let kc = k.to_contiguous()?.to_dtype(DType::F64)?;
    let vc = v.to_contiguous()?.to_dtype(DType::F64)?;

    let mut out = vec![0.0f64; b * hq * s * dh];
    let mut lse = vec![0.0f64; b * hq * s];

    for bi in 0..b {
        for h in 0..hq {
            let kv = h / group;
            let q_rows = head_view(&qc, bi, h)?.to_f64s(); // [S, Dh] f64
            let k_rows = head_view(&kc, bi, kv)?.to_f64s();
            let v_rows = head_view(&vc, bi, kv)?.to_f64s();
            let out_base = (bi * hq + h) * s * dh;
            let lse_base = (bi * hq + h) * s;

            let mut i0 = 0usize;
            while i0 < s {
                let i1 = (i0 + FLASH_Q_TILE).min(s);
                let br = i1 - i0;
                // Online softmax state per query row of this tile: running
                // max m, running normalizer l, running weighted value sum acc.
                let mut m = vec![f64::NEG_INFINITY; br];
                let mut l = vec![0.0f64; br];
                let mut acc = vec![0.0f64; br * dh];

                let q_tile = Tensor::from_f64s(
                    q_rows[i0 * dh..i1 * dh].to_vec(),
                    Shape::new(vec![br, dh])?,
                    DType::F64,
                )?;

                let mut j0 = 0usize;
                while j0 < s {
                    if causal && j0 > i1 - 1 {
                        break; // every remaining tile is fully masked
                    }
                    let j1 = (j0 + FLASH_KV_TILE).min(s);
                    let bk = j1 - j0;

                    let k_tile = Tensor::from_f64s(
                        k_rows[j0 * dh..j1 * dh].to_vec(),
                        Shape::new(vec![bk, dh])?,
                        DType::F64,
                    )?;
                    let v_tile = Tensor::from_f64s(
                        v_rows[j0 * dh..j1 * dh].to_vec(),
                        Shape::new(vec![bk, dh])?,
                        DType::F64,
                    )?;

                    // Scores tile [Br, Bk]: q @ k^T, scaled and masked.
                    let sc = q_tile.matmul(&k_tile.t()?)?.to_f64s();
                    let mut sp = vec![0.0f64; br * bk];
                    for r in 0..br {
                        let i = i0 + r;
                        for c in 0..bk {
                            let j = j0 + c;
                            let mut val = sc[r * bk + c] * scale;
                            if causal && j > i {
                                val += MASK_SENTINEL;
                            }
                            sp[r * bk + c] = val;
                        }
                    }

                    // Tile probabilities under the NEW running max; the old
                    // normalizer/accumulator are rescaled by the correction
                    // exp(m_prev - m_new) (0 for the first finite tile).
                    let mut m_new = vec![f64::NEG_INFINITY; br];
                    for r in 0..br {
                        let mut row_max = f64::NEG_INFINITY;
                        for c in 0..bk {
                            row_max = row_max.max(sp[r * bk + c]);
                        }
                        m_new[r] = m[r].max(row_max);
                    }
                    let mut p = vec![0.0f64; br * bk];
                    for r in 0..br {
                        for c in 0..bk {
                            p[r * bk + c] = (sp[r * bk + c] - m_new[r]).exp();
                        }
                    }
                    let pv = Tensor::from_f64s(p.clone(), Shape::new(vec![br, bk])?, DType::F64)?
                        .matmul(&v_tile)?
                        .to_f64s(); // [Br, Dh]

                    for r in 0..br {
                        let cor = if m[r].is_finite() {
                            (m[r] - m_new[r]).exp()
                        } else {
                            0.0 // first (masked-away) tiles contributed nothing
                        };
                        let mut row_sum = 0.0f64;
                        for c in 0..bk {
                            row_sum += p[r * bk + c];
                        }
                        l[r] = l[r] * cor + row_sum;
                        for d in 0..dh {
                            acc[r * dh + d] = acc[r * dh + d] * cor + pv[r * dh + d];
                        }
                    }
                    m = m_new;
                    j0 += FLASH_KV_TILE;
                }

                // Normalize: out row = acc / l; lse = m + log(l).
                for r in 0..br {
                    let i = i0 + r;
                    for d in 0..dh {
                        out[out_base + i * dh + d] = acc[r * dh + d] / l[r];
                    }
                    lse[lse_base + i] = m[r] + l[r].ln();
                }
                i0 += FLASH_Q_TILE;
            }
        }
    }
    let out_t = Tensor::from_f64s(out, Shape::new(vec![b, hq, s, dh])?, q.dtype())?;
    Ok((out_t, lse))
}

/// The flash *backward* (Phase 8, CPU path): the FlashAttention-2
/// recompute scheme over the same `[Br, Bk]` tiles, driven by the
/// forward's saved row statistics.
///
/// Given the forward output `out`, its per-row logsumexp `lse` (from
/// [`flash_attention_parts`]) and the incoming gradient `d_out` (same
/// shape as `out`), computes `(dQ, dK, dV)` — gradients of `q`, `k` (in
/// the **un-expanded** `[B, Hkv, S, Dh]` layout) and `v`. The full
/// probability matrix is never materialized; per tile:
///
/// ```text
/// S = scale · q @ kᵀ + mask        P = exp(S − lse)         (row-wise)
/// dP = dO @ vᵀ                     D_i = Σ_d dO_id · O_id    (the delta trick)
/// dS = P ⊙ (dP − D)               dQ += scale · dS @ k
/// dK += scale · dSᵀ @ q            dV += Pᵀ @ dO
/// ```
///
/// `D = rowsum(dO ⊙ O)` replaces the classic `rowsum(dP ⊙ P)` pass —
/// the identity `Σ_j P_ij dP_ij = dO_i · O_i` is exact, so no extra
/// sweep over the row is needed before the tiles.
///
/// The returned tensors carry `q`/`k`/`v`'s dtypes (compute f64-widened,
/// rounded once at the end).
pub fn flash_attention_backward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &Tensor,
    lse: &[f64],
    d_out: &Tensor,
    causal: bool,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (b, hq, hk, s, dh, group) = validate_attention(q, k, v)?;
    if out.dims() != vec![b, hq, s, dh] || d_out.dims() != vec![b, hq, s, dh] {
        return Err(Error::ShapeMismatch {
            expected: vec![b, hq, s, dh],
            actual: out.dims().to_vec(),
            context: "flash_attention_backward: out/d_out must match the forward output \
                      shape"
                .into(),
        });
    }
    if lse.len() != b * hq * s {
        return Err(Error::InvalidArgument(format!(
            "flash_attention_backward: lse must hold {} entries (one per output row), got {}",
            b * hq * s,
            lse.len()
        )));
    }
    if !d_out.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: d_out.dtype(),
            context: "flash_attention_backward: d_out must be a float dtype".into(),
        });
    }
    let scale = 1.0 / (dh as f64).sqrt();

    let qc = q.to_contiguous()?.to_dtype(DType::F64)?;
    let kc = k.to_contiguous()?.to_dtype(DType::F64)?;
    let vc = v.to_contiguous()?.to_dtype(DType::F64)?;
    let oc = out.to_contiguous()?.to_dtype(DType::F64)?;
    let gc = d_out.to_contiguous()?.to_dtype(DType::F64)?;

    // dK/dV accumulate into the KV heads directly (each kv head receives
    // the contributions of its whole query group — no expansion tensor).
    let mut dq = vec![0.0f64; b * hq * s * dh];
    let mut dk = vec![0.0f64; b * hk * s * dh];
    let mut dv = vec![0.0f64; b * hk * s * dh];

    for bi in 0..b {
        for h in 0..hq {
            let kv = h / group;
            let q_rows = head_view(&qc, bi, h)?.to_f64s();
            let k_rows = head_view(&kc, bi, kv)?.to_f64s();
            let v_rows = head_view(&vc, bi, kv)?.to_f64s();
            let o_rows = head_view(&oc, bi, h)?.to_f64s();
            let g_rows = head_view(&gc, bi, h)?.to_f64s();
            let lse_base = (bi * hq + h) * s;

            // The delta trick: D_i = Σ_d dO_id · O_id per query row.
            let mut delta = vec![0.0f64; s];
            for i in 0..s {
                let mut acc = 0.0f64;
                for d in 0..dh {
                    acc += g_rows[i * dh + d] * o_rows[i * dh + d];
                }
                delta[i] = acc;
            }

            // Gradients of this (batch, head) — dK/dV fold in at the end.
            let mut dq_h = vec![0.0f64; s * dh];
            let mut dk_h = vec![0.0f64; s * dh];
            let mut dv_h = vec![0.0f64; s * dh];

            let mut i0 = 0usize;
            while i0 < s {
                let i1 = (i0 + FLASH_Q_TILE).min(s);
                let br = i1 - i0;
                let q_tile = Tensor::from_f64s(
                    q_rows[i0 * dh..i1 * dh].to_vec(),
                    Shape::new(vec![br, dh])?,
                    DType::F64,
                )?;
                let do_tile = Tensor::from_f64s(
                    g_rows[i0 * dh..i1 * dh].to_vec(),
                    Shape::new(vec![br, dh])?,
                    DType::F64,
                )?;

                let mut j0 = 0usize;
                while j0 < s {
                    if causal && j0 > i1 - 1 {
                        break;
                    }
                    let j1 = (j0 + FLASH_KV_TILE).min(s);
                    let bk = j1 - j0;
                    let k_tile = Tensor::from_f64s(
                        k_rows[j0 * dh..j1 * dh].to_vec(),
                        Shape::new(vec![bk, dh])?,
                        DType::F64,
                    )?;
                    let v_tile = Tensor::from_f64s(
                        v_rows[j0 * dh..j1 * dh].to_vec(),
                        Shape::new(vec![bk, dh])?,
                        DType::F64,
                    )?;

                    // Recompute S and P under the saved row statistics.
                    let sc = q_tile.matmul(&k_tile.t()?)?.to_f64s();
                    let mut p = vec![0.0f64; br * bk];
                    for r in 0..br {
                        let lse_r = lse[lse_base + i0 + r];
                        for c in 0..bk {
                            let j = j0 + c;
                            let mut val = sc[r * bk + c] * scale;
                            if causal && j > i0 + r {
                                val += MASK_SENTINEL;
                            }
                            p[r * bk + c] = (val - lse_r).exp();
                        }
                    }
                    let p_tile =
                        Tensor::from_f64s(p.clone(), Shape::new(vec![br, bk])?, DType::F64)?;

                    // dP = dO @ vᵀ; dS = P ⊙ (dP − D).
                    let dp = do_tile.matmul(&v_tile.t()?)?.to_f64s(); // [Br, Bk]
                    let mut ds = vec![0.0f64; br * bk];
                    for r in 0..br {
                        let d_r = delta[i0 + r];
                        for c in 0..bk {
                            ds[r * bk + c] = p[r * bk + c] * (dp[r * bk + c] - d_r);
                        }
                    }
                    let ds_tile = Tensor::from_f64s(ds, Shape::new(vec![br, bk])?, DType::F64)?;

                    // dQ += scale · dS @ k ; dK += scale · dSᵀ @ q ; dV += Pᵀ @ dO.
                    let dq_t = ds_tile.matmul(&k_tile)?.to_f64s(); // [Br, Dh]
                    let dk_t = ds_tile.t()?.matmul(&q_tile)?.to_f64s(); // [Bk, Dh]
                    let dv_t = p_tile.t()?.matmul(&do_tile)?.to_f64s(); // [Bk, Dh]
                    for r in 0..br {
                        for d in 0..dh {
                            dq_h[(i0 + r) * dh + d] += scale * dq_t[r * dh + d];
                        }
                    }
                    for c in 0..bk {
                        for d in 0..dh {
                            dk_h[(j0 + c) * dh + d] += scale * dk_t[c * dh + d];
                            dv_h[(j0 + c) * dh + d] += dv_t[c * dh + d];
                        }
                    }
                    j0 += FLASH_KV_TILE;
                }
                i0 += FLASH_Q_TILE;
            }

            // Fold this head's dK/dV into its kv head (GQA reduction).
            let dq_base = (bi * hq + h) * s * dh;
            dq[dq_base..dq_base + s * dh].copy_from_slice(&dq_h[..s * dh]);
            let kv_base = (bi * hk + kv) * s * dh;
            for idx in 0..s * dh {
                dk[kv_base + idx] += dk_h[idx];
                dv[kv_base + idx] += dv_h[idx];
            }
        }
    }
    let dq_t = Tensor::from_f64s(dq, Shape::new(vec![b, hq, s, dh])?, q.dtype())?;
    let dk_t = Tensor::from_f64s(dk, Shape::new(vec![b, hk, s, dh])?, k.dtype())?;
    let dv_t = Tensor::from_f64s(dv, Shape::new(vec![b, hk, s, dh])?, v.dtype())?;
    Ok((dq_t, dk_t, dv_t))
}

// ---------------------------------------------------------------------------
// Phase 8: fused kernels (single-pass CPU implementations of the hot
// decoder-block patterns; the composites above remain the numerical oracles)
// ---------------------------------------------------------------------------

/// One-pass SwiGLU (Phase 8 fused kernel): `silu(gate) * up` computed in a
/// single traversal over the data — one f64 widen, one rounding, one output
/// allocation, where the composite [`swiglu`] runs three elementwise passes
/// (sigmoid, mul, mul) with two intermediate tensors.
///
/// Mathematically identical to [`swiglu`]; the only differences are the
/// rounding order (≤1 ulp of the storage dtype) and the allocations the
/// fusion removes — asserted by the tests, measured by `t4-bench`.
pub fn swiglu_fused(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    if gate.shape() != up.shape() {
        return Err(Error::ShapeMismatch {
            expected: gate.dims().to_vec(),
            actual: up.dims().to_vec(),
            context: "swiglu_fused: gate and up must have identical shapes".into(),
        });
    }
    if !gate.dtype().is_float() || !up.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: if gate.dtype().is_float() {
                up.dtype()
            } else {
                gate.dtype()
            },
            context: "swiglu_fused is defined for float dtypes".into(),
        });
    }
    if gate.dtype() != up.dtype() {
        return Err(Error::DtypeMismatch {
            expected: gate.dtype(),
            actual: up.dtype(),
            context: "swiglu_fused requires matching dtypes; convert with to_dtype".into(),
        });
    }
    let g = gate.to_f64s();
    let u = up.to_f64s();
    let out: Vec<f64> = g
        .iter()
        .zip(u.iter())
        .map(|(&x, &y)| {
            let sg = 1.0 / (1.0 + (-x).exp());
            x * sg * y
        })
        .collect();
    Tensor::from_storage(
        crate::Storage::from_f64s(out, gate.dtype()),
        gate.shape.clone(),
    )
}

/// One-pass fused residual RMSNorm (Phase 8 fused kernel): the decoder's
/// `x + rms_norm(x) ⊙ weight` pattern computed per row in a single
/// traversal — the row statistic `mean(x²)` is accumulated once and both the
/// normalized branch and the residual bypass are written from registers,
/// where the composite (`rms_norm` then `add`) walks the row three times
/// and allocates two intermediates.
///
/// Same math as `x.rms_norm(weight, eps).add(x)` (guards included); the
/// fused rounding differs by at most a storage-dtype ulp.
pub fn rmsnorm_residual(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let rank = x.shape().rank();
    if rank == 0 {
        return Err(Error::InvalidArgument(
            "rmsnorm_residual: input must have rank >= 1".into(),
        ));
    }
    if eps < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "rmsnorm_residual: eps must be >= 0, got {eps}"
        )));
    }
    let d = x.dims()[rank - 1];
    if weight.shape().rank() != 1 || weight.dims()[0] != d {
        return Err(Error::ShapeMismatch {
            expected: vec![d],
            actual: weight.dims().to_vec(),
            context: "rmsnorm_residual: weight must be rank-1 matching the last dim".into(),
        });
    }
    if !x.dtype().is_float() || !weight.dtype().is_float() || x.dtype() != weight.dtype() {
        return Err(Error::DtypeMismatch {
            expected: x.dtype(),
            actual: weight.dtype(),
            context: "rmsnorm_residual requires matching float dtypes".into(),
        });
    }
    let rows = x.numel() / d;
    let xv = x.to_f64s();
    let wv = weight.to_f64s();
    let mut out = vec![0.0f64; xv.len()];
    for r in 0..rows {
        let base = r * d;
        let mut ms = 0.0f64;
        for c in 0..d {
            ms += xv[base + c] * xv[base + c];
        }
        let n = (ms / d as f64 + eps).sqrt();
        for c in 0..d {
            let xhat = xv[base + c] / n;
            out[base + c] = xv[base + c] + wv[c] * xhat;
        }
    }
    Tensor::from_storage(crate::Storage::from_f64s(out, x.dtype()), x.shape.clone())
}

/// One-pass fused LoRA linear (Phase 8 fused kernel):
/// `out = x @ Wᵀ + scale · (x @ Aᵀ) @ Bᵀ` — the base GEMM and both adapter
/// GEMMs accumulate into **one** output buffer written once, and the delta
/// tensor `[n, out]` of the composite path is never materialized (the
/// adapter product folds in through the small `[n, rank]` intermediate
/// only).
///
/// Layouts (the HF LoRA shapes): `x [n, in]`, `w [out, in]`,
/// `a [rank, in]`, `b [out, rank]`; `scale = alpha / rank`. Output `[n,
/// out]` in `x`'s dtype. The composite reference is
/// `x.matmul(w.t()) + scale * (x.matmul(a.t())).matmul(b.t())` —
/// mathematically identical, rounding differs within the storage dtype's
/// ulp (one fused write vs three rounded intermediates).
pub fn lora_linear_fused(
    x: &Tensor,
    w: &Tensor,
    a: &Tensor,
    b: &Tensor,
    scale: f64,
) -> Result<Tensor> {
    if x.shape().rank() != 2
        || w.shape().rank() != 2
        || a.shape().rank() != 2
        || b.shape().rank() != 2
    {
        return Err(Error::InvalidArgument(
            "lora_linear_fused: x, w, a and b must all be rank 2".into(),
        ));
    }
    let (nn, din) = (x.dims()[0], x.dims()[1]);
    let (dout, din_w) = (w.dims()[0], w.dims()[1]);
    let (rank, din_a) = (a.dims()[0], a.dims()[1]);
    let (dout_b, rank_b) = (b.dims()[0], b.dims()[1]);
    if din != din_w || din != din_a || dout != dout_b || rank != rank_b {
        return Err(Error::ShapeMismatch {
            expected: vec![din, dout],
            actual: vec![din_w, dout_b],
            context: "lora_linear_fused: x [n,in], w [out,in], a [rank,in], b [out,rank] \
                      must agree on in/out features"
                .into(),
        });
    }
    for (t, name) in [(x, "x"), (w, "w"), (a, "a"), (b, "b")] {
        if !t.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: t.dtype(),
                context: format!("lora_linear_fused: {name} must be a float dtype"),
            });
        }
    }
    // Base GEMM and the [n, rank] adapter intermediate — both through the
    // blocked matmul in the input dtype (the composite's engine), so the
    // fusion costs nothing on the GEMMs it shares.
    let base = x.matmul(&w.t()?)?; // [n, out]
    let t = x.matmul(&a.t()?)?; // [n, rank]
    let (tv, bv, basev) = (t.to_f64s(), b.to_f64s(), base.to_f64s());

    // The fused output pass: base + scale · Σ_r t[i,r]·b[j,r] — one write,
    // the delta tensor never materialized (f64 arithmetic per element).
    let mut out = basev;
    for i in 0..nn {
        for j in 0..dout {
            let mut acc = 0.0f64;
            for rr in 0..rank {
                acc += tv[i * rank + rr] * bv[j * rank + rr];
            }
            out[i * dout + j] += scale * acc;
        }
    }
    Tensor::from_f64s(out, Shape::new(vec![nn, dout])?, x.dtype())
}

/// A contiguous `[S, Dh]` view of one (batch, head) slice of a
/// `[B, H, S, Dh]` tensor (materialized — the reference implementation
/// favors obvious correctness over zero-copy).
fn head_view(t: &Tensor, b: usize, h: usize) -> Result<Tensor> {
    t.slice(0, b, b + 1)?
        .slice(1, h, h + 1)?
        .reshape(vec![t.dims()[2], t.dims()[3]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use t4_core::Shape;

    fn t2(data: Vec<f32>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f32s(data, Shape::new(dims).unwrap()).unwrap()
    }

    // ---- silu / swiglu ---------------------------------------------------

    #[test]
    fn silu_values() {
        // silu(0) = 0; silu(1) = 1/(1+e^-1) = 0.73106; silu(-1) = -0.26894.
        let x = t2(vec![0.0, 1.0, -1.0, 2.0], vec![4]);
        let y = x.silu().unwrap();
        let v = y.to_f64s();
        assert!((v[0] - 0.0).abs() < 1e-7);
        assert!((v[1] - 0.7310585786).abs() < 1e-6);
        assert!((v[2] + 0.2689414214).abs() < 1e-6);
        assert!((v[3] - 2.0 * 0.8807970779).abs() < 1e-6); // 2*sigmoid(2)
    }

    #[test]
    fn swiglu_values_and_guards() {
        let gate = t2(vec![0.0, 1.0, -1.0], vec![3]);
        let up = t2(vec![2.0, 2.0, 2.0], vec![3]);
        let y = swiglu(&gate, &up).unwrap();
        let v = y.to_f64s();
        assert!((v[0] - 0.0).abs() < 1e-7);
        assert!((v[1] - 2.0 * 0.7310585786).abs() < 1e-6);
        assert!((v[2] - 2.0 * -0.2689414214).abs() < 1e-6);

        let bad = t2(vec![1.0, 2.0], vec![2]);
        assert!(swiglu(&gate, &bad).is_err()); // shape mismatch
        let i = Tensor::from_f64s(vec![1.0], Shape::new(vec![1]).unwrap(), DType::I32).unwrap();
        assert!(i.silu().is_err()); // int dtype
    }

    // ---- RMSNorm ---------------------------------------------------------

    #[test]
    fn rms_norm_hand_computed() {
        // x = [3, 4]: ms = 12.5, r = 1/sqrt(12.5); y = [0.848528, 1.131371].
        let x = t2(vec![3.0, 4.0], vec![2]);
        let w = t2(vec![1.0, 1.0], vec![2]);
        let y = x.rms_norm(&w, 0.0).unwrap();
        let v = y.to_f64s();
        assert!((v[0] - 3.0 / (12.5f64).sqrt()).abs() < 1e-6);
        assert!((v[1] - 4.0 / (12.5f64).sqrt()).abs() < 1e-6);

        // weight scales per-channel.
        let w2 = t2(vec![2.0, 1.0], vec![2]);
        let y2 = x.rms_norm(&w2, 0.0).unwrap();
        let v2 = y2.to_f64s();
        assert!((v2[0] - 2.0 * 3.0 / (12.5f64).sqrt()).abs() < 1e-6);
        assert!((v2[1] - 4.0 / (12.5f64).sqrt()).abs() < 1e-6);

        // eps shifts the denominator: r = 1/sqrt(12.5 + eps).
        let ye = x.rms_norm(&w, 1.0).unwrap();
        assert!((ye.to_f64s()[0] - 3.0 / (13.5f64).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_rows_and_guards() {
        // Row-wise over the last dim, weight broadcast across rows.
        let x = t2(vec![3.0, 4.0, 30.0, 40.0], vec![2, 2]);
        let w = t2(vec![1.0, 1.0], vec![2]);
        let y = x.rms_norm(&w, 0.0).unwrap();
        let v = y.to_f64s();
        assert!((v[0] - v[2]).abs() < 1e-9); // scale invariance per row
        assert!((v[1] - v[3]).abs() < 1e-9);
        assert!((v[0] * 10.0 - v[2] * 10.0).abs() < 1e-9); // same row, x10

        let bad_w = t2(vec![1.0, 1.0, 1.0], vec![3]);
        assert!(x.rms_norm(&bad_w, 1e-6).is_err()); // wrong weight length
        assert!(x.rms_norm(&w, -1.0).is_err()); // negative eps
        let w64 = w.to_dtype(DType::F64).unwrap();
        assert!(x.rms_norm(&w64, 1e-6).is_err()); // dtype mismatch
        let s = Tensor::full(Shape::scalar(), DType::F32, 1.0).unwrap();
        assert!(s.rms_norm(&w, 1e-6).is_err()); // rank-0 input
    }

    #[test]
    fn rms_norm_preserves_row_direction_and_f16() {
        // Normalized rows are parallel to inputs; |y| = sqrt(D) * w-scale.
        let x = Tensor::rand(Shape::new(vec![4, 16]).unwrap(), DType::F32, 5).unwrap();
        let w = Tensor::ones(Shape::new(vec![16]).unwrap(), DType::F32).unwrap();
        let y = x.rms_norm(&w, 1e-6).unwrap();
        let xv = x.to_f64s();
        let yv = y.to_f64s();
        for r in 0..4 {
            let dot: f64 = (0..16).map(|c| xv[r * 16 + c] * yv[r * 16 + c]).sum();
            let nx: f64 = (0..16).map(|c| xv[r * 16 + c].powi(2)).sum();
            let ny: f64 = (0..16).map(|c| yv[r * 16 + c].powi(2)).sum();
            // y ∝ x per row ⇒ |y| |x| cos = dot ⇒ cos ≈ 1 (within eps slack).
            let cos = dot / (nx.sqrt() * ny.sqrt());
            assert!((cos - 1.0).abs() < 1e-5, "cos = {cos}");
        }
        // f16 storage works (f64 compute widened).
        let xh = x.to_dtype(DType::F16).unwrap();
        let wh = w.to_dtype(DType::F16).unwrap();
        assert!(xh.rms_norm(&wh, 1e-6).is_ok());
    }

    // ---- RoPE ------------------------------------------------------------

    #[test]
    fn rope_position_zero_is_identity() {
        // Positions 0..S: sequence step 0 must be untouched.
        let x = Tensor::rand(Shape::new(vec![2, 3, 4, 6]).unwrap(), DType::F32, 11).unwrap();
        let y = x.rope(10000.0).unwrap();
        let xv = x.to_f64s();
        let yv = y.to_f64s();
        for b in 0..2 {
            for h in 0..3 {
                for c in 0..6 {
                    let i = (b * 3 + h) * 4 * 6 + c;
                    assert!((xv[i] - yv[i]).abs() < 1e-9, "pos 0 changed");
                }
            }
        }
    }

    #[test]
    fn rope_hand_computed() {
        // D=2 (single pair j=0, inv_freq = theta^0 = 1), S=2, theta=10000.
        // x at position 1 = [1, 0] -> y = [cos(1), sin(1)].
        // F64 storage so the hand values compare at full precision.
        let x = Tensor::from_f64s(
            vec![1.0, 0.0, 1.0, 0.0],
            Shape::new(vec![1, 1, 2, 2]).unwrap(),
            DType::F64,
        )
        .unwrap();
        let y = x.rope(10000.0).unwrap();
        let v = y.to_f64s();
        assert!((v[0] - 1.0).abs() < 1e-12); // position 0: identity
        assert!((v[1] - 0.0).abs() < 1e-12);
        assert!((v[2] - 1.0f64.cos()).abs() < 1e-12); // position 1
        assert!((v[3] - 1.0f64.sin()).abs() < 1e-12);
    }

    #[test]
    fn rope_norm_preservation_and_negated_positions() {
        // Rotations are orthogonal: |y| = |x| per position.
        let x = Tensor::rand(Shape::new(vec![1, 2, 5, 8]).unwrap(), DType::F32, 21).unwrap();
        let y = x.rope(500000.0).unwrap();
        let (xv, yv) = (x.to_f64s(), y.to_f64s());
        for s in 0..5 {
            let nx: f64 = (0..8).map(|c| xv[s * 8 + c].powi(2)).sum();
            let ny: f64 = (0..8).map(|c| yv[s * 8 + c].powi(2)).sum();
            // f32 storage rounds each element; allow ~1e-5 relative drift.
            assert!((nx - ny).abs() < 1e-5 * nx.max(1.0));
        }
        // Explicit negated positions apply the inverse rotation:
        // rope(inv) then rope fwd round-trips to the original.
        let inv: Vec<i64> = (0..5).map(|s| -(s as i64)).collect();
        let back = y.rope_positions(&inv, 500000.0).unwrap();
        assert!(x.allclose(&back, 1e-5, 1e-6).unwrap());
    }

    #[test]
    fn rope_guards() {
        let odd = Tensor::rand(Shape::new(vec![1, 1, 3, 3]).unwrap(), DType::F32, 1).unwrap();
        assert!(odd.rope(10000.0).is_err()); // odd head_dim
        let x = Tensor::rand(Shape::new(vec![1, 1, 3, 4]).unwrap(), DType::F32, 2).unwrap();
        assert!(x.rope(-1.0).is_err()); // bad theta
        assert!(x.rope_positions(&[0i64, 1, 2, 3], 10000.0).is_err()); // positions len != seq
        let i = Tensor::from_f64s(
            vec![1.0, 2.0, 3.0, 4.0],
            Shape::new(vec![1, 1, 2, 2]).unwrap(),
            DType::I32,
        )
        .unwrap();
        assert!(i.rope(10000.0).is_err()); // int dtype
    }

    // ---- causal mask -------------------------------------------------------

    #[test]
    fn causal_mask_shape_and_values() {
        let m = causal_additive_mask(3, 3, DType::F32).unwrap();
        assert_eq!(m.dims(), &[3, 3]);
        let v = m.to_f64s();
        // MASK_SENTINEL itself round-trips through f32 storage; compare with
        // the stored representation, not the f64 literal.
        let sent_f32 = MASK_SENTINEL as f32 as f64;
        for i in 0..3 {
            for j in 0..3 {
                let expect = if j > i { sent_f32 } else { 0.0 };
                assert_eq!(v[i * 3 + j], expect, "({i},{j})");
            }
        }
        let m64 = causal_additive_mask(2, 2, DType::F64).unwrap();
        assert_eq!(m64.to_f64s()[1], MASK_SENTINEL); // exact in f64
        assert!(causal_additive_mask(2, 2, DType::I32).is_err());
    }

    // ---- attention ---------------------------------------------------------

    #[test]
    fn attention_hand_computed_mha() {
        // q=k=I2 (S=2, Dh=2), v=[[1,2],[3,4]], scale=1/sqrt(2).
        let q = t2(vec![1.0, 0.0, 0.0, 1.0], vec![1, 1, 2, 2]);
        let v = t2(vec![1.0, 2.0, 3.0, 4.0], vec![1, 1, 2, 2]);

        // Non-causal: row0 = softmax([s, 0]) with s = 1/sqrt(2).
        let out = attention(&q, &q, &v, false).unwrap();
        let s = 1.0f64 / 2.0f64.sqrt();
        let e = [1.0f64, (-s).exp()];
        let z = e[0] + e[1];
        let p0 = e[0] / z;
        let p1 = e[1] / z;
        let got = out.to_f64s();
        assert!((got[0] - (p0 * 1.0 + p1 * 3.0)).abs() < 1e-6);
        assert!((got[1] - (p0 * 2.0 + p1 * 4.0)).abs() < 1e-6);

        // Causal: row 0 sees only key 0 -> exactly v0.
        let c = attention(&q, &q, &v, true).unwrap();
        let cv = c.to_f64s();
        assert!((cv[0] - 1.0).abs() < 1e-9 && (cv[1] - 2.0).abs() < 1e-9);
        // Row 1 (unmasked weights p1/p0 mirrored): same as row 0 of
        // softmax([0, s]).
        let e2 = [(-s).exp(), 1.0];
        let z2 = e2[0] + e2[1];
        let w0 = e2[0] / z2;
        let w1 = e2[1] / z2;
        assert!((cv[2] - (w0 * 1.0 + w1 * 3.0)).abs() < 1e-6);
        assert!((cv[3] - (w0 * 2.0 + w1 * 4.0)).abs() < 1e-6);
    }

    #[test]
    fn attention_gqa_equals_expanded_mha() {
        // Hq=4, Hkv=2, group=2: attention(q, k, v) == attention(q, tile(k),
        // tile(v)) with the KV heads physically expanded.
        let q = Tensor::rand(Shape::new(vec![2, 4, 5, 8]).unwrap(), DType::F32, 31).unwrap();
        let k = Tensor::rand(Shape::new(vec![2, 2, 5, 8]).unwrap(), DType::F32, 32).unwrap();
        let v = Tensor::rand(Shape::new(vec![2, 2, 5, 8]).unwrap(), DType::F32, 33).unwrap();
        let gqa = attention(&q, &k, &v, true).unwrap();
        let kx = k.tile_axis(1, 2).unwrap();
        let vx = v.tile_axis(1, 2).unwrap();
        let mha = attention(&q, &kx, &vx, true).unwrap();
        assert!(gqa.allclose(&mha, 1e-5, 1e-6).unwrap());
        assert_eq!(gqa.dims(), &[2, 4, 5, 8]);
    }

    #[test]
    fn attention_causality_is_local() {
        // Output row i must not change when future keys/values change.
        let q = Tensor::rand(Shape::new(vec![1, 2, 4, 6]).unwrap(), DType::F32, 41).unwrap();
        let k = Tensor::rand(Shape::new(vec![1, 2, 4, 6]).unwrap(), DType::F32, 42).unwrap();
        let v = Tensor::rand(Shape::new(vec![1, 2, 4, 6]).unwrap(), DType::F32, 43).unwrap();
        let base = attention(&q, &k, &v, true).unwrap();

        let mut kv = k.to_f64s();
        let mut vv = v.to_f64s();
        // Zero out positions 2..4 (the "future" of row 1).
        for s in 2..4 {
            for c in 0..6 {
                kv[s * 6 + c] = 0.0;
                vv[s * 6 + c] = 0.0;
            }
        }
        let k2 = Tensor::from_f32s(
            kv.iter().map(|x| *x as f32).collect(),
            Shape::new(vec![1, 2, 4, 6]).unwrap(),
        )
        .unwrap();
        let v2 = Tensor::from_f32s(
            vv.iter().map(|x| *x as f32).collect(),
            Shape::new(vec![1, 2, 4, 6]).unwrap(),
        )
        .unwrap();
        let changed = attention(&q, &k2, &v2, true).unwrap();
        let (bv, cv) = (base.to_f64s(), changed.to_f64s());
        // Layout [1, 2, 4, 6]: flat index = h * 24 + pos * 6 + c.
        // Rows 0 and 1 (queries) are identical to before.
        for pos in 0..2 {
            for c in 0..6 {
                for h in 0..2 {
                    let idx = h * 24 + pos * 6 + c;
                    assert!(
                        (bv[idx] - cv[idx]).abs() < 1e-9,
                        "head {h} row {pos} col {c} changed: {} vs {}",
                        bv[idx],
                        cv[idx]
                    );
                }
            }
        }
        // And non-causal attention DOES change (sanity of the test itself).
        let nc_base = attention(&q, &k, &v, false).unwrap();
        let nc_changed = attention(&q, &k2, &v2, false).unwrap();
        assert!(!nc_base.allclose(&nc_changed, 1e-3, 1e-4).unwrap());
    }

    #[test]
    fn attention_guards() {
        let q = Tensor::rand(Shape::new(vec![2, 4, 4, 8]).unwrap(), DType::F32, 1).unwrap();
        let k3 = Tensor::rand(Shape::new(vec![2, 4, 4, 8]).unwrap(), DType::F32, 2).unwrap();
        let v3 = Tensor::rand(Shape::new(vec![2, 4, 4, 8]).unwrap(), DType::F32, 3).unwrap();
        // rank-3 q
        let q3 = q.reshape(vec![2, 16, 8]).unwrap();
        assert!(attention(&q3, &k3, &v3, true).is_err());
        // kv_heads not dividing q_heads
        let k_bad = Tensor::rand(Shape::new(vec![2, 3, 4, 8]).unwrap(), DType::F32, 4).unwrap();
        let v_bad = Tensor::rand(Shape::new(vec![2, 3, 4, 8]).unwrap(), DType::F32, 5).unwrap();
        assert!(attention(&q, &k_bad, &v_bad, true).is_err());
        // mismatched seq
        let k_seq = Tensor::rand(Shape::new(vec![2, 4, 3, 8]).unwrap(), DType::F32, 6).unwrap();
        assert!(attention(&q, &k_seq, &v3, true).is_err());
        // dtype mismatch
        let k64 = k3.to_dtype(DType::F64).unwrap();
        assert!(attention(&q, &k64, &v3, true).is_err());
    }

    // ---- gelu_new (Phase 4: GPT-2 activation) ----------------------------

    #[test]
    fn gelu_new_values() {
        // gelu_new(0) = 0 exactly; tanh approx at x=1 vs the erf form is
        // within 3e-5 (checked against erf values computed at higher
        // precision offline: erf-form gelu(1) = 0.8413447, gelu(-1) =
        // -0.1586553).
        let x = t2(vec![0.0, 1.0, -1.0, 8.0, -8.0], vec![5]);
        let y = x.gelu_new().unwrap();
        let v = y.to_f64s();
        assert!(v[0].abs() < 1e-9);
        assert!((v[1] - 0.8413447).abs() < 1e-3, "gelu_new(1) = {}", v[1]);
        assert!((v[2] + 0.1586553).abs() < 1e-3, "gelu_new(-1) = {}", v[2]);
        // Gate saturates: large positive -> identity, large negative -> 0.
        assert!((v[3] - 8.0).abs() < 1e-3);
        assert!(v[4].abs() < 1e-6, "gelu_new(-8) = {}", v[4]);
    }

    #[test]
    fn gelu_new_guards_and_f16() {
        let i = Tensor::from_f64s(vec![1.0], Shape::new(vec![1]).unwrap(), DType::I32).unwrap();
        assert!(i.gelu_new().is_err());
        let x16 = t2(vec![0.5, -2.0], vec![2]).to_dtype(DType::F16).unwrap();
        let y16 = x16.gelu_new().unwrap();
        assert_eq!(y16.dtype(), DType::F16);
        assert!(y16.to_f64s()[0] > 0.0 && y16.to_f64s()[1] < 0.0);
        // Bounded: |gelu_new(x)| <= |x| over a grid (the gate never boosts).
        // (GELU is famously *non-monotone* — a small dip near x ~ -2 — so
        // monotonicity is deliberately NOT asserted.)
        let grid = Tensor::arange(-4.0, 4.01, 0.25, DType::F32).unwrap();
        let gv = grid.gelu_new().unwrap().to_f64s();
        let xv = grid.to_f64s();
        for (x, y) in xv.iter().zip(gv.iter()) {
            assert!(y.abs() <= x.abs() + 1e-6, "|gelu({x})| = |{y}| exceeds |x|");
        }
    }

    // ---- layer_norm (Phase 4: GPT-2 normalization) -------------------------

    #[test]
    fn layer_norm_hand_computed() {
        // x = [1, 2, 3]: mu = 2, xhat = [-1, 0, 1], var = 2/3, r = 1/sqrt(2/3).
        let x = t2(vec![1.0, 2.0, 3.0], vec![3]);
        let w = t2(vec![1.0, 1.0, 1.0], vec![3]);
        let b = t2(vec![0.0, 0.0, 0.0], vec![3]);
        let y = x.layer_norm(&w, &b, 0.0).unwrap();
        let v = y.to_f64s();
        let r = (3.0 / 2.0f64).sqrt();
        assert!((v[0] + r).abs() < 1e-6, "got {}", v[0]);
        assert!(v[1].abs() < 1e-6);
        assert!((v[2] - r).abs() < 1e-6);

        // weight and bias applied per-channel: y = xhat * r * w + b.
        let w2 = t2(vec![2.0, 1.0, 1.0], vec![3]);
        let b2 = t2(vec![0.5, 0.0, -0.5], vec![3]);
        let y2 = x.layer_norm(&w2, &b2, 0.0).unwrap();
        let v2 = y2.to_f64s();
        assert!((v2[0] - (-2.0 * r + 0.5)).abs() < 1e-6);
        assert!((v2[2] - (r - 0.5)).abs() < 1e-6);

        // eps shifts the denominator exactly like torch: /(sqrt(var)+...).
        let ye = x.layer_norm(&w, &b, 1.0).unwrap();
        let ve = ye.to_f64s();
        let re = 1.0 / (2.0f64 / 3.0 + 1.0).sqrt();
        assert!((ve[0] + re).abs() < 1e-6);
    }

    #[test]
    fn layer_norm_rows_stats_and_guards() {
        // Per-row stats: every output row has mean ~0 (before w/b), and
        // unit variance when w=1, b=0, eps=0.
        let x = Tensor::rand(Shape::new(vec![4, 16]).unwrap(), DType::F32, 9).unwrap();
        let w = Tensor::ones(Shape::new(vec![16]).unwrap(), DType::F32).unwrap();
        let b = Tensor::zeros(Shape::new(vec![16]).unwrap(), DType::F32).unwrap();
        let y = x.layer_norm(&w, &b, 1e-5).unwrap().to_f64s();
        for r in 0..4 {
            let row = &y[r * 16..(r + 1) * 16];
            let mean: f64 = row.iter().sum::<f64>() / 16.0;
            let var: f64 = row.iter().map(|v| v * v).sum::<f64>() / 16.0;
            assert!(mean.abs() < 1e-5, "row {r} mean {mean}");
            assert!((var - 1.0).abs() < 1e-3, "row {r} var {var}");
        }

        let bad_w = t2(vec![1.0, 1.0], vec![2]);
        assert!(x.layer_norm(&bad_w, &b, 1e-5).is_err());
        let bad_b = t2(vec![1.0], vec![1]);
        assert!(x.layer_norm(&w, &bad_b, 1e-5).is_err());
        assert!(x.layer_norm(&w, &b, -1.0).is_err());
        let w64 = w.to_dtype(DType::F64).unwrap();
        assert!(x.layer_norm(&w64, &b, 1e-5).is_err()); // dtype mismatch
        let xi =
            Tensor::from_f64s(vec![1.0, 2.0], Shape::new(vec![2]).unwrap(), DType::I32).unwrap();
        let w2 = w.slice(0, 0, 2).unwrap();
        let b2 = b.slice(0, 0, 2).unwrap();
        assert!(xi.layer_norm(&w2, &b2, 1e-5).is_err());
    }

    // ---- Phase 8: flash attention ---------------------------------------

    fn qkv(
        b: usize,
        hq: usize,
        hk: usize,
        s: usize,
        dh: usize,
        seed: u64,
    ) -> (Tensor, Tensor, Tensor) {
        let q = Tensor::rand(Shape::new(vec![b, hq, s, dh]).unwrap(), DType::F32, seed).unwrap();
        let k = Tensor::rand(
            Shape::new(vec![b, hk, s, dh]).unwrap(),
            DType::F32,
            seed + 1,
        )
        .unwrap();
        let v = Tensor::rand(
            Shape::new(vec![b, hk, s, dh]).unwrap(),
            DType::F32,
            seed + 2,
        )
        .unwrap();
        (q, k, v)
    }

    #[test]
    fn flash_attention_matches_reference() {
        // MHA and GQA (including GQA with hq=4, hk=1), causal and not.
        for (b, hq, hk, s, dh) in [
            (2usize, 4usize, 4usize, 16usize, 8usize),   // MHA
            (2usize, 4usize, 2usize, 33usize, 8usize),   // GQA, odd seq (partial tiles)
            (1usize, 4usize, 1usize, 128usize, 16usize), // GQA 4:1, multi-tile
        ] {
            for causal in [true, false] {
                let (q, k, v) = qkv(b, hq, hk, s, dh, 21);
                let want = attention(&q, &k, &v, causal).unwrap();
                let got = flash_attention(&q, &k, &v, causal).unwrap();
                assert!(
                    got.allclose(&want, 1e-5, 1e-6).unwrap(),
                    "flash mismatch (b={b}, hq={hq}, hk={hk}, s={s}, dh={dh}, causal={causal})"
                );
            }
        }
    }

    #[test]
    fn flash_attention_first_causal_row_is_v0() {
        // Causal row 0 attends to key 0 alone with probability 1: the
        // output row equals v[0] exactly (up to the final rounding).
        let (q, k, v) = qkv(1, 2, 1, 8, 4, 5);
        let got = flash_attention(&q, &k, &v, true).unwrap();
        let v0 = head_view(&v.to_contiguous().unwrap(), 0, 0)
            .unwrap()
            .slice(0, 0, 1)
            .unwrap()
            .reshape(vec![4])
            .unwrap();
        let o0 = got
            .slice(0, 0, 1)
            .unwrap()
            .slice(1, 0, 1)
            .unwrap()
            .slice(2, 0, 1)
            .unwrap();
        let o0 = o0.reshape(vec![4]).unwrap();
        assert!(o0.allclose(&v0, 1e-6, 1e-7).unwrap());
    }

    #[test]
    fn flash_attention_lse_matches_reference_logsumexp() {
        // lse(row) = log Σ exp(scale · q_i·k_j + mask) — the reference's
        // row statistics, recomputed independently here in f64.
        let (b, hq, hk, s, dh) = (2usize, 4usize, 2usize, 24usize, 8usize);
        let (q, k, v) = qkv(b, hq, hk, s, dh, 9);
        let (_, lse) = flash_attention_parts(&q, &k, &v, true).unwrap();

        let scale = 1.0 / (dh as f64).sqrt();
        let qc = q.to_f64s();
        let kc = k.to_f64s();
        let group = hq / hk;
        for bh in 0..b * hq {
            for i in 0..s {
                let (bi, h) = (bh / hq, bh % hq);
                let kv = h / group;
                let mut acc: Vec<f64> = Vec::new();
                for j in 0..s {
                    if j > i {
                        continue; // causal
                    }
                    let mut dot = 0.0f64;
                    for d in 0..dh {
                        dot += qc[(bi * hq + h) * s * dh + i * dh + d]
                            * kc[(bi * hk + kv) * s * dh + j * dh + d];
                    }
                    acc.push((dot * scale).exp());
                }
                let want = acc.iter().sum::<f64>().ln();
                let got = lse[bh * s + i];
                assert!(
                    (want - got).abs() < 1e-9,
                    "lse row {i} of head {bh}: want {want}, got {got}"
                );
            }
        }
    }

    #[test]
    fn flash_attention_backward_matches_central_differences() {
        // L(q, k, v) = Σ W ⊙ flash_attention(q, k, v) for a fixed weight W;
        // the analytic backward must match central differences of L.
        // Everything runs in F64 so the numeric comparison is exact.
        let (b, hq, hk, s, dh) = (1usize, 2usize, 1usize, 5usize, 3usize);
        let (q32, k32, v32) = qkv(b, hq, hk, s, dh, 31);
        let q = q32.to_dtype(DType::F64).unwrap();
        let k = k32.to_dtype(DType::F64).unwrap();
        let v = v32.to_dtype(DType::F64).unwrap();
        let w = Tensor::rand(Shape::new(vec![b, hq, s, dh]).unwrap(), DType::F64, 77).unwrap();

        let loss = |q: &Tensor, k: &Tensor, v: &Tensor| -> f64 {
            let o = flash_attention(q, k, v, true).unwrap();
            o.mul(&w).unwrap().sum_all().unwrap().to_f64s()[0]
        };
        let (out, lse) = flash_attention_parts(&q, &k, &v, true).unwrap();
        // d_out = W (the loss is linear in out).
        let (dq, dk, dv) = flash_attention_backward(&q, &k, &v, &out, &lse, &w, true).unwrap();

        let h = 1e-5f64;
        for (which, t, name, grad) in [
            (0usize, &q, "dq", &dq),
            (1usize, &k, "dk", &dk),
            (2usize, &v, "dv", &dv),
        ] {
            let mut vals = t.to_contiguous().unwrap().to_f64s();
            let g = grad.to_f64s();
            let dims = t.dims().to_vec();
            for idx in 0..vals.len() {
                let orig = vals[idx];
                // Perturb slot `which`, keeping the other two fixed.
                let eval = |vals: &[f64]| -> f64 {
                    let pt = perm_identity(vals, &dims);
                    match which {
                        0 => loss(&pt, &k, &v),
                        1 => loss(&q, &pt, &v),
                        _ => loss(&q, &k, &pt),
                    }
                };
                vals[idx] = orig + h;
                let plus = eval(&vals);
                vals[idx] = orig - h;
                let minus = eval(&vals);
                vals[idx] = orig;
                let num = (plus - minus) / (2.0 * h);
                assert!(
                    (num - g[idx]).abs() < 1e-5,
                    "{name}[{idx}]: analytic {} vs numeric {num}",
                    g[idx]
                );
            }
        }
    }

    /// Rebuild a tensor of `dims` from a flat f64 vector (test helper).
    fn perm_identity(vals: &[f64], dims: &[usize]) -> Tensor {
        Tensor::from_f64s(
            vals.to_vec(),
            Shape::new(dims.to_vec()).unwrap(),
            DType::F64,
        )
        .unwrap()
    }

    #[test]
    fn flash_attention_guards() {
        let (q, k, v) = qkv(1, 2, 1, 4, 4, 3);
        // Rank 3 input.
        let q3 = q.reshape(vec![2, 4, 4]).unwrap();
        assert!(flash_attention(&q3, &k, &v, true).is_err());
        // q_heads not a multiple of kv_heads (3 vs 2).
        let q2 = Tensor::rand(Shape::new(vec![1, 3, 4, 4]).unwrap(), DType::F32, 3).unwrap();
        let k2 = Tensor::rand(Shape::new(vec![1, 2, 4, 4]).unwrap(), DType::F32, 4).unwrap();
        assert!(flash_attention(&q2, &k2, &v, true).is_err());
        // Dtype mismatch.
        let k64 = k.to_dtype(DType::F64).unwrap();
        assert!(flash_attention(&q, &k64, &v, true).is_err());
        // Integer dtype.
        let qi = Tensor::from_f64s(
            vec![1.0; 16],
            Shape::new(vec![1, 2, 2, 4]).unwrap(),
            DType::I64,
        )
        .unwrap();
        assert!(flash_attention(&qi, &k, &v, true).is_err());
        // lse length mismatch errors the backward.
        let (out, _lse) = flash_attention_parts(&q, &k, &v, true).unwrap();
        let g = Tensor::zeros(out.shape().clone(), DType::F32).unwrap();
        assert!(flash_attention_backward(&q, &k, &v, &out, &[0.0; 3], &g, true).is_err());
    }

    // ---- Phase 8: fused kernels ------------------------------------------

    #[test]
    fn swiglu_fused_matches_composite() {
        let gate = Tensor::rand(Shape::new(vec![3, 128]).unwrap(), DType::F32, 11).unwrap();
        let up = Tensor::rand(Shape::new(vec![3, 128]).unwrap(), DType::F32, 12).unwrap();
        let want = swiglu(&gate, &up).unwrap();
        let got = swiglu_fused(&gate, &up).unwrap();
        assert!(got.allclose(&want, 1e-5, 1e-7).unwrap());
        // F64 storage: bit-close (single rounding difference).
        let g64 = gate.to_dtype(DType::F64).unwrap();
        let u64 = up.to_dtype(DType::F64).unwrap();
        let w64 = swiglu(&g64, &u64).unwrap();
        let f64_ = swiglu_fused(&g64, &u64).unwrap();
        assert!(f64_.allclose(&w64, 1e-13, 1e-15).unwrap());
        // Guards.
        let bad = up.slice(0, 0, 2).unwrap();
        assert!(swiglu_fused(&gate, &bad).is_err());
        let i = Tensor::from_f64s(vec![1.0], Shape::new(vec![1]).unwrap(), DType::I32).unwrap();
        assert!(swiglu_fused(&i, &i).is_err());
        let k64 = gate.to_dtype(DType::F64).unwrap();
        assert!(swiglu_fused(&k64, &up).is_err());
    }

    #[test]
    fn rmsnorm_residual_matches_composite() {
        let x = Tensor::rand(Shape::new(vec![2, 4, 32]).unwrap(), DType::F32, 13).unwrap();
        let w = Tensor::rand(Shape::new(vec![32]).unwrap(), DType::F32, 14).unwrap();
        let want = x.rms_norm(&w, 1e-6).unwrap().add(&x).unwrap();
        let got = rmsnorm_residual(&x, &w, 1e-6).unwrap();
        assert!(got.allclose(&want, 1e-5, 1e-6).unwrap());
        // Guards: wrong weight length, negative eps, rank 0, dtype mismatch.
        let bad_w = Tensor::ones(Shape::new(vec![31]).unwrap(), DType::F32).unwrap();
        assert!(rmsnorm_residual(&x, &bad_w, 1e-6).is_err());
        assert!(rmsnorm_residual(&x, &w, -1.0).is_err());
        let s = Tensor::full(Shape::scalar(), DType::F32, 1.0).unwrap();
        assert!(rmsnorm_residual(&s, &w, 1e-6).is_err());
        let x64 = x.to_dtype(DType::F64).unwrap();
        assert!(rmsnorm_residual(&x64, &w, 1e-6).is_err());
    }

    #[test]
    fn lora_linear_fused_matches_composite() {
        let (n, din, dout, rank) = (6usize, 16usize, 12usize, 4usize);
        let x = Tensor::rand(Shape::new(vec![n, din]).unwrap(), DType::F32, 15).unwrap();
        let w = Tensor::rand(Shape::new(vec![dout, din]).unwrap(), DType::F32, 16).unwrap();
        let a = Tensor::rand(Shape::new(vec![rank, din]).unwrap(), DType::F32, 17).unwrap();
        let b = Tensor::rand(Shape::new(vec![dout, rank]).unwrap(), DType::F32, 18).unwrap();
        let scale = 0.75;

        let xf = x.to_dtype(DType::F64).unwrap();
        let wf = w.to_dtype(DType::F64).unwrap();
        let af = a.to_dtype(DType::F64).unwrap();
        let bf = b.to_dtype(DType::F64).unwrap();
        let base = xf.matmul(&wf.t().unwrap()).unwrap();
        let t = xf.matmul(&af.t().unwrap()).unwrap();
        let delta = t
            .matmul(&bf.t().unwrap())
            .unwrap()
            .mul_scalar(scale)
            .unwrap();
        let want = base.add(&delta).unwrap();

        let got = lora_linear_fused(&x, &w, &a, &b, scale).unwrap();
        let got64 = got.to_dtype(DType::F64).unwrap();
        // The base GEMM runs in the input dtype (f32 here) vs the f64
        // composite: storage-dtype rounding, not a math difference.
        assert!(got64.allclose(&want, 1e-5, 1e-6).unwrap());

        // Guards: rank, feature agreement, dtypes.
        let x3 = x.reshape(vec![n * din]).unwrap();
        assert!(lora_linear_fused(&x3, &w, &a, &b, scale).is_err());
        let w_bad = Tensor::rand(Shape::new(vec![dout, din + 1]).unwrap(), DType::F32, 19).unwrap();
        assert!(lora_linear_fused(&x, &w_bad, &a, &b, scale).is_err());
        let xi = Tensor::from_f64s(
            vec![1.0; n * din],
            Shape::new(vec![n, din]).unwrap(),
            DType::I32,
        )
        .unwrap();
        assert!(lora_linear_fused(&xi, &w, &a, &b, scale).is_err());
    }
}
