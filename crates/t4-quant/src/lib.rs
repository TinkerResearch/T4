//! `t4-quant` — T4's quantization engine (Phase 7: complete).
//!
//! The schemes, all validated against the full-precision reference with the
//! same error-bound methodology as the Phase 1-2 int8 seed:
//!
//! * **INT8, per-tensor** ([`quantize_per_tensor_i8`]) — one symmetric scale
//!   (the Phase 1-2 seed, unchanged);
//! * **INT8, per-channel** ([`quantize_per_channel_i8`]) — one scale per row
//!   of a `[out, in]` weight (the "per-output-feature" scheme);
//! * **INT4 symmetric, group-wise** ([`quantize_4bit`] with
//!   [`FourBitScheme::Int4`]) — codes in `[-7, 7]`, packed two nibbles per
//!   byte, one absmax scale per **group** of `group_size` consecutive
//!   input-features within a row (QLoRA's "blockwise with block size 64";
//!   group-wise == block-wise);
//! * **NF4, group-wise** ([`quantize_4bit`] with [`FourBitScheme::Nf4`]) —
//!   the 4-bit NormalFloat datatype ([`NF4_CODES`], 16 codes), absmax-scaled
//!   per group, packed two nibbles per byte.
//!
//! The quantized matmul kernels, each checked against the full-precision
//! f64/f32 reference:
//!
//! * [`matmul_i8`] — INT8 × INT8 GEMM with **i32 accumulation**, the single
//!   `scale_a · scale_b` product applied to the integer result;
//! * [`linear_4bit`] — the fused 4-bit linear: `x @ dequant(W)ᵀ` computed
//!   straight off the packed nibbles (per-group scales applied inline), the
//!   dequantized weight never materialized.
//!
//! INT4/NF4 are *containers* (2 nibbles per byte in a U8 payload), not
//! tensor dtypes — the scales stay full-precision F32 (fp32 scales, like the
//! reference 4-bit engines ship). What is *not* here: reading external
//! quantized checkpoint formats (bitsandbytes `4bit` / GPTQ directories) —
//! that is Phase 11 ecosystem interop; quantization here is computed from
//! full-precision weights.

use serde::{Deserialize, Serialize};
use t4_core::{DType, Error, Result, Shape};
use t4_tensor::{Storage, Tensor};

// ---------------------------------------------------------------------------
// INT8 per-tensor (the Phase 1-2 seed, unchanged)
// ---------------------------------------------------------------------------

/// Result of per-tensor symmetric INT8 quantization.
#[derive(Debug, Clone)]
pub struct QuantizedI8 {
    /// The quantized values (I8 storage, same shape as the input).
    pub q: Tensor,
    /// The single positive scale: `q ≈ round(x / scale)`.
    pub scale: f64,
}

/// Quantize a float tensor with one symmetric scale per tensor.
///
/// `scale = max(|x|) / 127`; values map to `round(x/scale)` clamped to
/// `[-127, 127]`. All-zero inputs get scale 0 and a zero payload.
pub fn quantize_per_tensor_i8(x: &Tensor) -> Result<QuantizedI8> {
    if !x.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: x.dtype(),
            context: "quantize_per_tensor_i8 needs a float tensor".into(),
        });
    }
    let vals = x.to_f64s();
    let amax = vals.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    if amax == 0.0 {
        let q = Tensor::from_f64s(vec![0.0; vals.len()], x.shape().clone(), DType::I8)?;
        return Ok(QuantizedI8 { q, scale: 0.0 });
    }
    let scale = amax / 127.0;
    let q_vals: Vec<f64> = vals
        .iter()
        .map(|&v| (v / scale).round().clamp(-127.0, 127.0))
        .collect();
    let q = Tensor::from_f64s(q_vals, x.shape().clone(), DType::I8)?;
    Ok(QuantizedI8 { q, scale })
}

/// Dequantize per-tensor symmetric INT8 back to f32.
pub fn dequantize_i8(q: &Tensor, scale: f64) -> Result<Tensor> {
    if q.dtype() != DType::I8 {
        return Err(Error::DtypeMismatch {
            expected: DType::I8,
            actual: q.dtype(),
            context: "dequantize_i8 expects I8 storage".into(),
        });
    }
    let vals: Vec<f64> = (0..q.numel())
        .map(|i| q.storage().get_f64(i) * scale)
        .collect();
    Tensor::from_f64s(vals, q.shape().clone(), DType::F32)
}

/// Maximum absolute elementwise error of the quantize->dequantize round-trip
/// against the original (the validation metric used across the engine).
pub fn roundtrip_error(x: &Tensor) -> Result<f64> {
    let q = quantize_per_tensor_i8(x)?;
    let back = dequantize_i8(&q.q, q.scale)?;
    let a = x.to_f64s();
    let b = back.to_f64s();
    Ok(a.iter()
        .zip(b.iter())
        .map(|(u, v)| (u - v).abs())
        .fold(0.0, f64::max))
}

// ---------------------------------------------------------------------------
// INT8 per-channel (per output feature of a [out, in] weight)
// ---------------------------------------------------------------------------

/// Per-channel symmetric INT8: one scale per row.
#[derive(Debug, Clone)]
pub struct QuantizedI8Channel {
    /// Quantized payload (I8, same shape as the input).
    pub q: Tensor,
    /// Per-row positive scales, F32, shape `[rows]`.
    pub scales: Tensor,
}

/// Quantize a 2-D `[rows, cols]` float weight with one symmetric scale per
/// row (per output feature of an `nn.Linear` weight): each row's amax over
/// `cols` gives `scale_r = amax_r / 127`.
pub fn quantize_per_channel_i8(w: &Tensor) -> Result<QuantizedI8Channel> {
    if !w.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: w.dtype(),
            context: "quantize_per_channel_i8 needs a float tensor".into(),
        });
    }
    if w.shape().rank() != 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1],
            actual: w.dims().to_vec(),
            context: "quantize_per_channel_i8 needs a 2-D [rows, cols] weight".into(),
        });
    }
    let (rows, cols) = (w.dims()[0], w.dims()[1]);
    let vals = w.to_f64s();
    let mut scales = vec![0.0f64; rows];
    let mut q_vals = vec![0.0f64; vals.len()];
    for r in 0..rows {
        let mut amax = 0.0f64;
        for c in 0..cols {
            amax = amax.max(vals[r * cols + c].abs());
        }
        // The scale is *stored* F32 and the f32 value is what both the code
        // selection and the dequantizer use — consistent rounding keeps the
        // half-step error bound intact.
        let scale = if amax == 0.0 {
            0.0f32
        } else {
            (amax / 127.0) as f32
        };
        scales[r] = scale as f64;
        for c in 0..cols {
            let v = vals[r * cols + c];
            let code = if scale == 0.0 {
                0.0
            } else {
                (v / scale as f64).round().clamp(-127.0, 127.0)
            };
            q_vals[r * cols + c] = code;
        }
    }
    let q = Tensor::from_f64s(q_vals, w.shape().clone(), DType::I8)?;
    let scales_t = Tensor::from_f64s(scales, Shape::new(vec![rows])?, DType::F32)?;
    Ok(QuantizedI8Channel {
        q,
        scales: scales_t,
    })
}

/// Dequantize per-channel INT8 back to f32.
pub fn dequantize_i8_channel(q: &QuantizedI8Channel) -> Result<Tensor> {
    if q.q.dtype() != DType::I8 {
        return Err(Error::DtypeMismatch {
            expected: DType::I8,
            actual: q.q.dtype(),
            context: "dequantize_i8_channel expects I8 storage".into(),
        });
    }
    if q.q.shape().rank() != 2 || q.scales.numel() != q.q.dims()[0] {
        return Err(Error::ShapeMismatch {
            expected: vec![q.q.dims()[0], q.q.dims()[1]],
            actual: q.scales.dims().to_vec(),
            context: "dequantize_i8_channel: scales must be [rows] of the payload".into(),
        });
    }
    let (rows, cols) = (q.q.dims()[0], q.q.dims()[1]);
    let scales = q.scales.to_f64s();
    let mut out = vec![0.0f64; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let code = q.q.storage().get_f64(r * cols + c);
            out[r * cols + c] = code * scales[r];
        }
    }
    Tensor::from_f64s(out, q.q.shape().clone(), DType::F32)
}

/// Max round-trip error of per-channel INT8 against the original.
pub fn roundtrip_error_i8_channel(w: &Tensor) -> Result<f64> {
    let q = quantize_per_channel_i8(w)?;
    let back = dequantize_i8_channel(&q)?;
    Ok(w.to_f64s()
        .iter()
        .zip(back.to_f64s().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max))
}

// ---------------------------------------------------------------------------
// NF4 — the 4-bit NormalFloat code table
// ---------------------------------------------------------------------------

/// **NF4**: the 16 codes of the 4-bit NormalFloat datatype, ascending.
///
/// Construction (from the QLoRA paper's definition, computed from
/// N(0,1) quantiles — no copied lookup table): the 2^4 + 1 = 17 evenly
/// spaced quantile levels `i/16` of the standard normal define 16 midpoint
/// cells; the NF4 codes are the normal's quantile values at those cell
/// midpoints `(2j+1)/32`, normalized so the extreme codes are exactly ±1.
/// The grid is symmetric, spans `[-1, 1]`, and is dense near zero — the
/// "NormalFloat" property that makes absmax-scaled weights (which are
/// roughly normal) land on fine codes.
///
/// (bitsandbytes' NF4 table is an asymmetric variant of the same idea; T4's
/// grid is the fully specified symmetric construction above — every digit
/// derivable from the definition, every property tested.)
pub const NF4_CODES: [f64; 16] = [
    -1.0,
    -0.7075687705541301,
    -0.5422090999321262,
    -0.41681885338797153,
    -0.31090473749030606,
    -0.21594630572273946,
    -0.12734098421643325,
    -0.04209538372350326,
    0.04209538372350326,
    0.12734098421643325,
    0.21594630572273946,
    0.31090473749030606,
    0.41681885338797153,
    0.5422090999321262,
    0.7075687705541301,
    1.0,
];

/// The largest gap between adjacent NF4 codes (the nearest-code error bound
/// is half of this, times the group's absmax scale).
pub const NF4_MAX_GAP: f64 = 0.29243122944586986;

/// The 4-bit scheme inside [`Quantized4`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FourBitScheme {
    /// Symmetric INT4: codes `[-7, 7]`, `scale = group_amax / 7`.
    Int4,
    /// NormalFloat 4-bit: the [`NF4_CODES`] grid, `scale = group_absmax`.
    Nf4,
}

impl FourBitScheme {
    /// Canonical short name (`"int4"` / `"nf4"` — the quant_config format).
    pub const fn name(self) -> &'static str {
        match self {
            FourBitScheme::Int4 => "int4",
            FourBitScheme::Nf4 => "nf4",
        }
    }

    /// Parse from the canonical name.
    pub fn parse(s: &str) -> Result<FourBitScheme> {
        match s.trim().to_ascii_lowercase().as_str() {
            "int4" => Ok(FourBitScheme::Int4),
            "nf4" => Ok(FourBitScheme::Nf4),
            other => Err(Error::InvalidArgument(format!(
                "unknown 4-bit scheme '{other}' (expected int4 or nf4)"
            ))),
        }
    }
}

// ---------------------------------------------------------------------------
// Group-wise packed 4-bit quantization (INT4 / NF4)
// ---------------------------------------------------------------------------

/// A group-wise 4-bit quantized weight: packed payload + per-group scales.
///
/// The logical weight is `[rows, cols]` (the `[out, in]` orientation — the
/// GPT-2 Conv1D `[in, out]` layout is transposed by the caller before
/// quantizing). The `cols` axis is tiled into consecutive **groups** of
/// `group_size` elements (QLoRA's blockwise scheme; its default block size
/// is 64); each group carries its own F32 absmax scale, stored
/// `[rows, ceil(cols/group_size)]`. A trailing partial group is quantized
/// with its own scale — T4 does not zero-pad (documented divergence: no
/// scale is spent on padding zeros).
///
/// The payload packs two nibbles per byte, row-major: byte `b` of a row
/// holds element `2b` in its **low** nibble and element `2b+1` in its
/// **high** nibble; an odd `cols` leaves the final high nibble unused (0).
#[derive(Debug, Clone)]
pub struct Quantized4 {
    /// Packed nibbles (U8, shape `[rows, (cols+1)/2]`).
    pub payload: Tensor,
    /// Per-group scales (F32, shape `[rows, groups_per_row]`).
    pub scales: Tensor,
    pub scheme: FourBitScheme,
    pub group_size: usize,
    /// Logical weight dims `[rows, cols]`.
    pub rows: usize,
    pub cols: usize,
}

impl Quantized4 {
    /// Total storage bytes of the quantized representation (payload +
    /// scales) — the compression story vs the original dtype.
    pub fn storage_bytes(&self) -> usize {
        self.payload.numel() + self.scales.numel() * 4
    }

    /// The full-precision byte count of the logical weight in `dtype`.
    pub fn full_bytes(&self, dtype: DType) -> usize {
        self.rows * self.cols * dtype.size_bytes()
    }
}

/// Pack 4-bit codes (one per element, low nibble first) into bytes.
fn pack_nibbles(codes: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(codes.len().div_ceil(2));
    let mut it = codes.iter().copied();
    while let (Some(lo), hi) = (it.next(), it.next()) {
        let byte = lo & 0x0f | ((hi.unwrap_or(0) & 0x0f) << 4);
        bytes.push(byte);
    }
    bytes
}

/// Unpack a payload row of `n` nibbles (low nibble first).
fn unpack_row(payload: &[u8], n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let b = payload[i / 2];
            if i % 2 == 0 {
                b & 0x0f
            } else {
                b >> 4
            }
        })
        .collect()
}

/// Quantize a 2-D `[rows, cols]` float weight with the given 4-bit scheme
/// and group size.
///
/// * **INT4**: per group `scale = amax/7`, `code = round(x/scale)` in
///   `[-7, 7]` (nibble = code + 7; nibble 15 never occurs — its presence is
///   a corrupt payload on decode);
/// * **NF4**: per group `scale = absmax`, the code is the index of the
///   nearest [`NF4_CODES`] entry to `x/scale` (ties to the smaller code).
///
/// All-zero groups get scale 0 and decode back to exactly zero. Scales are
/// computed in f64, stored F32, and the *f32* value is used for both code
/// selection and dequantization, so the round-trip error bound is exact.
pub fn quantize_4bit(w: &Tensor, scheme: FourBitScheme, group_size: usize) -> Result<Quantized4> {
    if !w.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: w.dtype(),
            context: "quantize_4bit needs a float tensor".into(),
        });
    }
    if w.shape().rank() != 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1],
            actual: w.dims().to_vec(),
            context: "quantize_4bit needs a 2-D [rows, cols] weight".into(),
        });
    }
    if group_size == 0 {
        return Err(Error::InvalidArgument(
            "quantize_4bit: group_size must be >= 1".into(),
        ));
    }
    let (rows, cols) = (w.dims()[0], w.dims()[1]);
    let vals = w.to_f64s();
    let groups = cols.div_ceil(group_size);
    let mut scale_vals = vec![0.0f64; rows * groups];
    let mut codes: Vec<u8> = vec![0u8; rows * cols];

    for r in 0..rows {
        for g in 0..groups {
            let start = g * group_size;
            let end = ((g + 1) * group_size).min(cols);
            let mut amax = 0.0f64;
            for c in start..end {
                amax = amax.max(vals[r * cols + c].abs());
            }
            let scale = match scheme {
                FourBitScheme::Int4 => {
                    if amax == 0.0 {
                        0.0f32
                    } else {
                        (amax / 7.0) as f32
                    }
                }
                FourBitScheme::Nf4 => amax as f32,
            };
            scale_vals[r * groups + g] = scale as f64;
            if scale == 0.0 {
                // All-zero group: codes decode to exact 0 under either
                // scheme (int4 code 0; nf4 code -0.0421 * 0).
                for c in start..end {
                    codes[r * cols + c] = match scheme {
                        FourBitScheme::Int4 => 7, // code 0
                        FourBitScheme::Nf4 => 7,  // nearest code to 0 (ties smaller)
                    };
                }
                continue;
            }
            for c in start..end {
                let v = vals[r * cols + c];
                let nibble = match scheme {
                    FourBitScheme::Int4 => {
                        let code = (v / scale as f64).round().clamp(-7.0, 7.0);
                        (code + 7.0) as u8
                    }
                    FourBitScheme::Nf4 => {
                        let normalized = v / scale as f64;
                        // Nearest code; ties resolved to the smaller index.
                        let (mut best, mut best_dist) = (0usize, f64::INFINITY);
                        for (i, &cand) in NF4_CODES.iter().enumerate() {
                            let d = (cand - normalized).abs();
                            if d < best_dist {
                                best_dist = d;
                                best = i;
                            }
                        }
                        best as u8
                    }
                };
                codes[r * cols + c] = nibble;
            }
        }
    }

    // Pack row-major: each row's cols elements -> ceil(cols/2) bytes.
    let row_bytes = cols.div_ceil(2);
    let mut payload = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        let packed = pack_nibbles(&codes[r * cols..(r + 1) * cols]);
        payload[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&packed);
    }
    let payload_t = Tensor::from_storage(Storage::U8(payload), Shape::new(vec![rows, row_bytes])?)?;
    let scales_t = Tensor::from_f64s(scale_vals, Shape::new(vec![rows, groups])?, DType::F32)?;
    Ok(Quantized4 {
        payload: payload_t,
        scales: scales_t,
        scheme,
        group_size,
        rows,
        cols,
    })
}

/// Dequantize a [`Quantized4`] back to a full-precision (F32) tensor of its
/// logical `[rows, cols]` shape: `dequant(r, c) = code(nibble) * scale(r, c
/// / group_size)`.
///
/// A nibble of 15 in an INT4 payload is a corrupt payload (the symmetric
/// grid only ever emits 0..=14) and errors loudly.
pub fn dequantize_4bit(q: &Quantized4) -> Result<Tensor> {
    if q.payload.dtype() != DType::U8 {
        return Err(Error::DtypeMismatch {
            expected: DType::U8,
            actual: q.payload.dtype(),
            context: "dequantize_4bit expects a U8 packed payload".into(),
        });
    }
    if q.payload.dims() != [q.rows, q.cols.div_ceil(2)] {
        return Err(Error::ShapeMismatch {
            expected: vec![q.rows, q.cols.div_ceil(2)],
            actual: q.payload.dims().to_vec(),
            context: "dequantize_4bit: payload shape does not match the logical dims".into(),
        });
    }
    if q.scales.dims() != [q.rows, q.cols.div_ceil(q.group_size)] {
        return Err(Error::ShapeMismatch {
            expected: vec![q.rows, q.cols.div_ceil(q.group_size)],
            actual: q.scales.dims().to_vec(),
            context: "dequantize_4bit: scales shape does not match group_size".into(),
        });
    }
    let scales = q.scales.to_f64s();
    let groups = scales.len() / q.rows.max(1);
    let mut out = vec![0.0f64; q.rows * q.cols];
    let payload_bytes = match q.payload.storage() {
        Storage::U8(v) => v.clone(),
        _ => unreachable!("checked U8 above"),
    };
    for r in 0..q.rows {
        let row = unpack_row(&payload_bytes[r * q.cols.div_ceil(2)..], q.cols);
        for (c, &nibble) in row.iter().enumerate() {
            let g = c / q.group_size.min(q.cols.max(1));
            let scale = scales[r * groups + g.min(groups.saturating_sub(1))];
            let value = match q.scheme {
                FourBitScheme::Int4 => {
                    if nibble > 14 {
                        return Err(Error::InvalidArgument(format!(
                            "dequantize_4bit: INT4 payload carries nibble {nibble} at \
                             [{r}, {c}] — the symmetric grid emits 0..=14, this payload is \
                             corrupt"
                        )));
                    }
                    (nibble as i32 - 7) as f64 * scale
                }
                FourBitScheme::Nf4 => NF4_CODES[nibble as usize] * scale,
            };
            out[r * q.cols + c] = value;
        }
    }
    Tensor::from_f64s(out, Shape::new(vec![q.rows, q.cols])?, DType::F32)
}

/// Quantize any-rank tensor with a single INT4 scale (the whole payload is
/// one group). The Phase-1 placeholder of this name now returns the real
/// packed representation.
pub fn quantize_per_tensor_i4(x: &Tensor) -> Result<Quantized4> {
    let flat = x.to_contiguous()?.reshape(vec![1, x.numel()])?;
    quantize_4bit(&flat, FourBitScheme::Int4, x.numel().max(1))
}

/// Quantize any-rank tensor with a single NF4 scale (the whole payload is
/// one group).
pub fn quantize_nf4(x: &Tensor) -> Result<Quantized4> {
    let flat = x.to_contiguous()?.reshape(vec![1, x.numel()])?;
    quantize_4bit(&flat, FourBitScheme::Nf4, x.numel().max(1))
}

/// Group-wise 4-bit quantization (the Phase-1 placeholder name, now the
/// real API — see [`quantize_4bit`]).
pub fn quantize_grouped(
    w: &Tensor,
    scheme: FourBitScheme,
    group_size: usize,
) -> Result<Quantized4> {
    quantize_4bit(w, scheme, group_size)
}

/// Max round-trip error of group-wise 4-bit quantization against the
/// original weight.
pub fn roundtrip_error_4bit(w: &Tensor, scheme: FourBitScheme, group_size: usize) -> Result<f64> {
    let q = quantize_4bit(w, scheme, group_size)?;
    let back = dequantize_4bit(&q)?;
    Ok(w.to_f64s()
        .iter()
        .zip(back.to_f64s().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max))
}

// ---------------------------------------------------------------------------
// Quantized matmul kernels (CPU reference implementations)
// ---------------------------------------------------------------------------

/// **INT8 GEMM**: `A_q [m, k] × B_q [k, n]` with **i32 accumulation**, one
/// final dequantization `× (scale_a · scale_b)` per element — the integer
/// kernel, its result checked against the f64 full-precision product of the
/// dequantized operands by the unit tests (and by `tests/gpu/` for the GPU
/// variant).
///
/// Inputs are the per-tensor INT8 representations of the operands (2-D).
/// Output: F32 `[m, n]`.
pub fn matmul_i8(a: &QuantizedI8, b: &QuantizedI8) -> Result<Tensor> {
    if a.q.shape().rank() != 2 || b.q.shape().rank() != 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1],
            actual: a.q.dims().to_vec(),
            context: "matmul_i8 needs 2-D operands".into(),
        });
    }
    let (m, k) = (a.q.dims()[0], a.q.dims()[1]);
    let (k2, n) = (b.q.dims()[0], b.q.dims()[1]);
    if k != k2 {
        return Err(Error::ShapeMismatch {
            expected: vec![m, k],
            actual: b.q.dims().to_vec(),
            context: "matmul_i8: inner dimensions do not match".into(),
        });
    }
    if a.q.dtype() != DType::I8 || b.q.dtype() != DType::I8 {
        return Err(Error::DtypeMismatch {
            expected: DType::I8,
            actual: a.q.dtype(),
            context: "matmul_i8 expects I8 payloads".into(),
        });
    }
    let aq = a.q.to_f64s();
    let bq = b.q.to_f64s();
    let mut out = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc: i32 = 0;
            for kk in 0..k {
                let av = aq[i * k + kk] as i32;
                let bv = bq[kk * n + j] as i32;
                acc += av * bv;
            }
            out[i * n + j] = acc as f64 * a.scale * b.scale;
        }
    }
    Tensor::from_f64s(out, Shape::new(vec![m, n])?, DType::F32)
}

/// **Fused 4-bit linear** (the QLoRA forward primitive):
/// `y = x @ dequant(W)ᵀ` over `x [n, in]` and the packed weight
/// `W [out, in]`, computed straight off the nibbles — each product applies
/// its group's scale inline; the dequantized weight is never materialized.
/// Accumulation is f64 (the CPU reference engine's widened compute); the
/// output is F32 `[n, out]`.
///
/// Validated against the full-precision path
/// `x.matmul(dequantize_4bit(W).transpose())` by the unit tests.
pub fn linear_4bit(x: &Tensor, w: &Quantized4) -> Result<Tensor> {
    if !x.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: x.dtype(),
            context: "linear_4bit needs a float activation tensor".into(),
        });
    }
    if x.shape().rank() != 2 || x.dims()[1] != w.cols {
        return Err(Error::ShapeMismatch {
            expected: vec![x.dims().first().copied().unwrap_or(1), w.cols],
            actual: x.dims().to_vec(),
            context: "linear_4bit expects x [n, in] matching the weight's cols".into(),
        });
    }
    let n = x.dims()[0];
    let xv = x.to_f64s();
    let scales = w.scales.to_f64s();
    let groups = scales.len() / w.rows.max(1);
    let payload_bytes = match w.payload.storage() {
        Storage::U8(v) => v.clone(),
        _ => {
            return Err(Error::DtypeMismatch {
                expected: DType::U8,
                actual: w.payload.dtype(),
                context: "linear_4bit expects a U8 packed payload".into(),
            })
        }
    };
    let row_bytes = w.cols.div_ceil(2);

    let mut out = vec![0.0f64; n * w.rows];
    for j in 0..w.rows {
        // Decode one weight row once per call (still never materializing
        // the whole [out, in] matrix).
        let row = unpack_row(&payload_bytes[j * row_bytes..], w.cols);
        for i in 0..n {
            let mut acc = 0.0f64;
            for (c, &nibble) in row.iter().enumerate() {
                let g = (c / w.group_size).min(groups.saturating_sub(1));
                let scale = scales[j * groups + g];
                let wv = match w.scheme {
                    FourBitScheme::Int4 => (nibble as i32 - 7) as f64 * scale,
                    FourBitScheme::Nf4 => NF4_CODES[nibble as usize] * scale,
                };
                acc += xv[i * w.cols + c] * wv;
            }
            out[i * w.rows + j] = acc;
        }
    }
    Tensor::from_f64s(out, Shape::new(vec![n, w.rows])?, DType::F32)
}

// ---------------------------------------------------------------------------
// Double quantization (Phase 8): quantize the per-group F32 scales themselves
// ---------------------------------------------------------------------------

/// The double-quantization half of a 4-bit payload (Phase 8): the per-group
/// F32 scales are themselves quantized — **per-tensor symmetric INT8** with
/// one shared "scale of scales" `sos = absmax(scales)/127`, one byte per
/// group instead of four.
///
/// `scale_g ≈ sos · code_g` with `|scale_g − sos·code_g| ≤ sos/2` — the
/// perturbation the dequantized values then carry on top of the 4-bit
/// round-trip error (bound-checked by the tests).
#[derive(Debug, Clone)]
pub struct DqScales {
    /// INT8 codes of the group scales, `[rows, groups]`
    /// (`round(s / sos)` clamped to `[-127, 127]`).
    pub codes: Tensor,
    /// The per-tensor unit: `absmax(scales) / 127` (F32).
    pub scale_of_scales: f32,
    pub rows: usize,
    pub groups: usize,
}

/// Total bytes the double-quantized scales occupy: `rows·groups` code
/// bytes plus one F32 for `scale_of_scales` (and the two usize headers)
/// — the number the compression story reports against the F32 layout's
/// `4·rows·groups`.
pub fn dq_storage_bytes(dq: &DqScales) -> usize {
    dq.codes.numel() + 4
}

/// Quantize a `[rows, groups]` F32 scale tensor per-tensor symmetric INT8.
///
/// An all-zero scale tensor maps to `sos = 0` and zero codes (dequant stays
/// exactly zero) — the same convention `quantize_per_tensor_i8` ships.
pub fn quantize_scales_dq(scales: &Tensor) -> Result<DqScales> {
    if scales.shape().rank() != 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1],
            actual: scales.dims().to_vec(),
            context: "quantize_scales_dq: scales must be rank 2 [rows, groups]".into(),
        });
    }
    if !scales.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: scales.dtype(),
            context: "quantize_scales_dq: scales must be a float tensor".into(),
        });
    }
    let (rows, groups) = (scales.dims()[0], scales.dims()[1]);
    let sv = scales.to_f64s();
    let amax = sv.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let sos = if amax == 0.0 {
        0.0f32
    } else {
        (amax / 127.0) as f32
    };
    let codes: Vec<i8> = sv
        .iter()
        .map(|&s| {
            if sos == 0.0 {
                0
            } else {
                ((s / sos as f64).round().clamp(-127.0, 127.0)) as i8
            }
        })
        .collect();
    let codes_t = Tensor::from_storage(Storage::I8(codes), Shape::new(vec![rows, groups])?)?;
    Ok(DqScales {
        codes: codes_t,
        scale_of_scales: sos,
        rows,
        groups,
    })
}

/// The effective (dequantized) group scales `sos · code`, F32
/// `[rows, groups]` — what the DQ kernels decode with.
pub fn dq_effective_scales(dq: &DqScales) -> Result<Tensor> {
    let cv = dq.codes.to_f64s();
    let eff: Vec<f64> = cv.iter().map(|&c| dq.scale_of_scales as f64 * c).collect();
    Tensor::from_f64s(eff, Shape::new(vec![dq.rows, dq.groups])?, DType::F32)
}

/// A group-wise 4-bit payload with its scales double-quantized (Phase 8):
/// [`Quantized4`] (whose `scales` field keeps the exact F32 values — the
/// reference) plus the [`DqScales`] storage representation.
#[derive(Debug, Clone)]
pub struct Quantized4Dq {
    /// The base payload; `base.scales` holds the exact F32 group scales.
    pub base: Quantized4,
    /// The quantized-scales half.
    pub dq: DqScales,
}

impl Quantized4Dq {
    /// Storage bytes: payload + double-quantized scales (codes + one F32).
    pub fn storage_bytes(&self) -> usize {
        self.base.payload.numel() + dq_storage_bytes(&self.dq)
    }

    /// The full-precision byte count of the logical weight in `dtype`.
    pub fn full_bytes(&self, dtype: DType) -> usize {
        self.base.full_bytes(dtype)
    }
}

/// Quantize a `[rows, cols]` weight group-wise **and** double-quantize the
/// per-group scales (the QLoRA paper's DQ scheme).
pub fn quantize_4bit_dq(
    w: &Tensor,
    scheme: FourBitScheme,
    group_size: usize,
) -> Result<Quantized4Dq> {
    let base = quantize_4bit(w, scheme, group_size)?;
    let dq = quantize_scales_dq(&base.scales)?;
    Ok(Quantized4Dq { base, dq })
}

/// Dequantize a [`Quantized4Dq`]: decode the payload with the **effective**
/// scales `sos · code` (not the exact F32 ones) — exactly the values the
/// fused DQ kernels compute with, and what a QLoRA model's weight carries.
pub fn dequantize_4bit_dq(qd: &Quantized4Dq) -> Result<Tensor> {
    let effective = dq_effective_scales(&qd.dq)?;
    let mut q = qd.base.clone();
    q.scales = effective;
    dequantize_4bit(&q)
}

/// The fused 4-bit linear over a double-quantized payload (Phase 8):
/// `x @ dequant_dq(W)ᵀ` straight off the nibbles with the effective scales
/// decoded inline (`sos · code`) — neither the dequantized weight nor the
/// effective F32 scale tensor is materialized. Validated against
/// [`dequantize_4bit_dq`] matmuls and against [`linear_4bit`] within the DQ
/// perturbation by the tests.
pub fn linear_4bit_dq(x: &Tensor, w: &Quantized4Dq) -> Result<Tensor> {
    if !x.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: x.dtype(),
            context: "linear_4bit_dq needs a float activation tensor".into(),
        });
    }
    if x.shape().rank() != 2 || x.dims()[1] != w.base.cols {
        return Err(Error::ShapeMismatch {
            expected: vec![x.dims().first().copied().unwrap_or(1), w.base.cols],
            actual: x.dims().to_vec(),
            context: "linear_4bit_dq expects x [n, in] matching the weight's cols".into(),
        });
    }
    let n = x.dims()[0];
    let (rows, cols, group_size, groups) =
        (w.base.rows, w.base.cols, w.base.group_size, w.dq.groups);
    let xv = x.to_f64s();
    let sos = w.dq.scale_of_scales as f64;
    let codes = w.dq.codes.to_f64s(); // [rows * groups] i8 values as f64
    let payload_bytes = match w.base.payload.storage() {
        Storage::U8(v) => v.clone(),
        _ => {
            return Err(Error::DtypeMismatch {
                expected: DType::U8,
                actual: w.base.payload.dtype(),
                context: "linear_4bit_dq expects a U8 packed payload".into(),
            })
        }
    };
    let row_bytes = cols.div_ceil(2);

    let mut out = vec![0.0f64; n * rows];
    for j in 0..rows {
        let row = unpack_row(&payload_bytes[j * row_bytes..], cols);
        for i in 0..n {
            let mut acc = 0.0f64;
            for (c, &nibble) in row.iter().enumerate() {
                let g = (c / group_size).min(groups.saturating_sub(1));
                let scale = sos * codes[j * groups + g];
                let wv = match w.base.scheme {
                    FourBitScheme::Int4 => (nibble as i32 - 7) as f64 * scale,
                    FourBitScheme::Nf4 => NF4_CODES[nibble as usize] * scale,
                };
                acc += xv[i * cols + c] * wv;
            }
            out[i * rows + j] = acc;
        }
    }
    Tensor::from_f64s(out, Shape::new(vec![n, rows])?, DType::F32)
}

/// Max `|w − dequant_dq(quant_dq(w))|` over every element — the error the
/// double-quantized representation carries (4-bit round trip **plus** the
/// scale perturbation, bound-checked against both halves by the tests).
pub fn roundtrip_error_4bit_dq(
    w: &Tensor,
    scheme: FourBitScheme,
    group_size: usize,
) -> Result<f64> {
    let qd = quantize_4bit_dq(w, scheme, group_size)?;
    let back = dequantize_4bit_dq(&qd)?;
    let (a, b) = (w.to_f64s(), back.to_f64s());
    Ok(a.iter()
        .zip(b.iter())
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs())))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use t4_core::Shape;

    fn t(data: Vec<f64>) -> Tensor {
        let n = data.len();
        Tensor::from_f64s(data, Shape::new(vec![n]).unwrap(), DType::F32).unwrap()
    }

    fn t2(data: Vec<f64>, rows: usize, cols: usize) -> Tensor {
        Tensor::from_f64s(data, Shape::new(vec![rows, cols]).unwrap(), DType::F32).unwrap()
    }

    // ---- the Phase 1-2 seed, unchanged ------------------------------------

    #[test]
    fn known_values() {
        // amax = 1.0 -> scale = 1/127
        let x = t(vec![0.0, 0.25, 0.5, -1.0, 1.0]);
        let q = quantize_per_tensor_i8(&x).unwrap();
        assert_eq!(q.q.dtype(), DType::I8);
        let got = q.q.to_f64s();
        let s = 1.0f64 / 127.0;
        assert_eq!(got[0], 0.0);
        assert_eq!(got[3], -127.0);
        assert_eq!(got[4], 127.0);
        assert!((got[1] - (0.25 / s).round()).abs() < 1e-9);
        assert!((got[2] - (0.5 / s).round()).abs() < 1e-9);
        let back = dequantize_i8(&q.q, q.scale).unwrap();
        assert_eq!(back.dtype(), DType::F32);
        assert!(back.to_f64s()[3] <= -0.99);
    }

    #[test]
    fn error_bound() {
        // Round-trip error must be within half a quantization step.
        let x = Tensor::rand(Shape::new(vec![128]).unwrap(), DType::F32, 5).unwrap();
        let q = quantize_per_tensor_i8(&x).unwrap();
        let step = q.scale; // one code = one scale unit
        let err = roundtrip_error(&x).unwrap();
        assert!(
            err <= step * 0.5 + 1e-6,
            "error {err} exceeds half-step {}",
            step * 0.5
        );
    }

    #[test]
    fn zero_tensor_edge_case() {
        let x = Tensor::zeros(Shape::new(vec![4]).unwrap(), DType::F32).unwrap();
        let q = quantize_per_tensor_i8(&x).unwrap();
        assert_eq!(q.scale, 0.0);
        assert!(q.q.to_f64s().iter().all(|&v| v == 0.0));
        let back = dequantize_i8(&q.q, q.scale).unwrap();
        assert!(back.to_f64s().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn guards() {
        let i = Tensor::from_f64s(vec![1.0], Shape::new(vec![1]).unwrap(), DType::I32).unwrap();
        assert!(quantize_per_tensor_i8(&i).is_err());
        let f = t(vec![1.0]);
        assert!(dequantize_i8(&f, 1.0).is_err()); // not I8
    }

    // ---- NF4 table properties ----------------------------------------------

    #[test]
    #[allow(clippy::assertions_on_constants)] // property test of the const NF4 table
    fn nf4_table_properties() {
        // 16 codes, symmetric, exactly spanning [-1, 1], monotone, dense
        // near zero (the NormalFloat property).
        assert_eq!(NF4_CODES.len(), 16);
        for j in 0..16 {
            assert!((NF4_CODES[j] + NF4_CODES[15 - j]).abs() < 1e-15);
        }
        assert_eq!(NF4_CODES[0], -1.0);
        assert_eq!(NF4_CODES[15], 1.0);
        for j in 0..15 {
            assert!(NF4_CODES[j] < NF4_CODES[j + 1]);
        }
        // Density near zero: the two innermost codes are within 0.05 of 0,
        // while the outermost gap is ~0.29 — the normal's mass.
        assert!(NF4_CODES[7].abs() < 0.05 && NF4_CODES[8].abs() < 0.05);
        assert!((NF4_CODES[15] - NF4_CODES[14]) > 0.29);
        assert!((NF4_MAX_GAP - 0.29243122944586986).abs() < 1e-12);
        // Scheme names round-trip.
        assert_eq!(FourBitScheme::parse("nf4").unwrap(), FourBitScheme::Nf4);
        assert_eq!(FourBitScheme::parse("INT4").unwrap(), FourBitScheme::Int4);
        assert!(FourBitScheme::parse("fp8").is_err());
        assert_eq!(FourBitScheme::Nf4.name(), "nf4");
    }

    #[test]
    fn nf4_hand_computed_values() {
        // Per-group scale = absmax: the extremes map onto the extreme codes
        // exactly; zero ties to the smaller innermost code (-0.0421...);
        // a value exactly at an inner code maps onto itself. The dequantized
        // tensor is F32 — codes and scales are exact, so the f32-widened
        // values are what comes back.
        let w = t2(vec![0.0, 1.0, -1.0, 0.12734098421643325], 1, 4);
        let q = quantize_4bit(&w, FourBitScheme::Nf4, 4).unwrap();
        assert_eq!(q.scales.to_f64s(), vec![1.0]);
        let back = dequantize_4bit(&q).unwrap().to_f64s();
        assert_eq!(back[0], NF4_CODES[7] as f32 as f64); // tie -> smaller index
        assert_eq!(back[1], 1.0);
        assert_eq!(back[2], -1.0);
        assert_eq!(back[3], NF4_CODES[9] as f32 as f64);
    }

    #[test]
    fn int4_hand_computed_values() {
        // scale = amax/7; codes [-7, 7]; amax maps exactly; values clear of
        // the half-step knife edge round to the nearest code; zero stays
        // zero. (Half-step ties like 0.7/0.2 = 3.5 sit exactly on the f32
        // scale's rounding edge — real payloads land wherever they land, the
        // bound tests below cover the guarantee.)
        let w = t2(vec![0.8, 1.4, -0.8, 0.0], 1, 4); // amax = 1.4, scale = 0.2
        let q = quantize_4bit(&w, FourBitScheme::Int4, 4).unwrap();
        let s = q.scales.to_f64s()[0]; // the f32 0.2, widened
        assert!(s > 0.199 && s < 0.201);
        // Unpack the payload row: nibbles -> codes.
        let bytes: Vec<u8> = match q.payload.storage() {
            Storage::U8(v) => v.clone(),
            _ => unreachable!(),
        };
        let codes: Vec<i32> = unpack_row(&bytes, 4)
            .iter()
            .map(|&n| n as i32 - 7)
            .collect();
        // 0.8/0.2 ~ 4; 1.4/0.2 = 7; -0.8 -> -4; 0 -> 0.
        assert_eq!(codes, vec![4, 7, -4, 0]);
        // Dequant: code * the stored f32 scale, emitted F32 — the f32
        // rounding of the product is part of the representation.
        let back = dequantize_4bit(&q).unwrap().to_f64s();
        assert_eq!(back[0], 4.0 * s); // 4 = 2^2: exact in f32
        assert_eq!(back[1], (7.0 * s) as f32 as f64);
        assert_eq!(back[3], 0.0);
    }

    #[test]
    fn nibble_packing_order() {
        // Byte b holds element 2b low, 2b+1 high; odd cols leave the final
        // high nibble zero.
        let w = t2(vec![0.0, 0.0, 0.0, 0.0, 0.0], 1, 5);
        let q = quantize_4bit(&w, FourBitScheme::Nf4, 5).unwrap();
        assert_eq!(q.payload.dims(), vec![1, 3]); // ceil(5/2)
                                                  // amax = 0 -> every nibble 7; the odd trailing high nibble stays 0.
        let bytes = q.payload.storage().to_f64s();
        assert_eq!(bytes, vec![0x77 as f64, 0x77 as f64, 0x07 as f64]);
        // Round-trip of the packer itself on arbitrary nibbles.
        let nibbles = vec![0u8, 1, 14, 15, 9, 3];
        let packed = pack_nibbles(&nibbles);
        assert_eq!(packed, vec![0x10, 0xfe, 0x39]);
        assert_eq!(unpack_row(&packed, 6), nibbles);
    }

    // ---- error bounds -------------------------------------------------------

    #[test]
    fn int4_group_error_bound() {
        // Nearest-code error <= half step = amax/14 per group; global bound
        // uses the largest group amax.
        let w = Tensor::rand(Shape::new(vec![16, 64]).unwrap(), DType::F32, 21).unwrap();
        let err = roundtrip_error_4bit(&w, FourBitScheme::Int4, 8).unwrap();
        let amax = w.to_f64s().iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(
            err <= amax / 14.0 + 1e-7,
            "int4 error {err} exceeds amax/14 {amax}",
        );
    }

    #[test]
    fn nf4_group_error_bound() {
        // Nearest-code error <= half the largest gap between adjacent codes,
        // times the group scale (= group absmax).
        let w = Tensor::rand(Shape::new(vec![16, 64]).unwrap(), DType::F32, 22).unwrap();
        let err = roundtrip_error_4bit(&w, FourBitScheme::Nf4, 8).unwrap();
        let amax = w.to_f64s().iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(
            err <= NF4_MAX_GAP * 0.5 * amax + 1e-7,
            "nf4 error {err} exceeds half-max-gap x amax {amax}"
        );
    }

    #[test]
    fn group_wise_beats_per_tensor() {
        // Rows of wildly different magnitude: group scales track each row,
        // one global scale does not. This is *why* QLoRA quantizes
        // blockwise. The comparison is over the tiny rows (the huge rows
        // sit at the same half-gap error under both schemes).
        let mut data = vec![];
        for _ in 0..8 {
            data.extend((0..64).map(|_| 0.001)); // tiny rows
        }
        for _ in 0..8 {
            data.extend((0..64).map(|_| 1.0)); // huge rows
        }
        let w = t2(data, 16, 64);
        let orig = w.to_f64s();
        let grouped = dequantize_4bit(&quantize_4bit(&w, FourBitScheme::Nf4, 8).unwrap())
            .unwrap()
            .to_f64s();
        let per_tensor = dequantize_4bit(&quantize_nf4(&w).unwrap())
            .unwrap()
            .to_f64s();
        let err_tiny = |vals: &Vec<f64>| -> f64 {
            orig[..8 * 64]
                .iter()
                .zip(vals[..8 * 64].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        };
        let (g, p) = (err_tiny(&grouped), err_tiny(&per_tensor));
        // Grouped: tiny-row groups have absmax 0.001 -> error <= 0.00015.
        assert!(g <= 0.0002, "grouped tiny-row error {g}");
        // Per-tensor: global scale 1.0 -> nearest code to 0.001 is ~0.042 ->
        // error ~0.04.
        assert!(p > 0.03, "per-tensor tiny-row error {p} did not suffer");
        assert!(g < p / 100.0);
    }

    #[test]
    fn per_channel_beats_per_tensor_i8() {
        let mut data = vec![];
        for _ in 0..8 {
            data.extend((0..32).map(|_| 0.001));
        }
        for _ in 0..8 {
            data.extend((0..32).map(|_| 1.0));
        }
        let w = t2(data, 16, 32);
        let orig = w.to_f64s();
        let back_ch = dequantize_i8_channel(&quantize_per_channel_i8(&w).unwrap())
            .unwrap()
            .to_f64s();
        let back_t = {
            let q = quantize_per_tensor_i8(&w).unwrap();
            dequantize_i8(&q.q, q.scale).unwrap().to_f64s()
        };
        let err_tiny = |vals: &Vec<f64>| -> f64 {
            orig[..8 * 32]
                .iter()
                .zip(vals[..8 * 32].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        };
        // Per-channel: tiny rows' step is 0.001/127 -> error <= 4e-6.
        assert!(err_tiny(&back_ch) <= 0.001 / 127.0 * 0.5 + 1e-8);
        // Per-tensor: global step is 1/127 -> error ~4e-3 on tiny rows.
        assert!(err_tiny(&back_t) > 0.0009);
        assert!(err_tiny(&back_ch) < err_tiny(&back_t) / 100.0);
        // And the global half-step bound holds too.
        assert!(roundtrip_error_i8_channel(&w).unwrap() <= 1.0 / 127.0 * 0.5 + 1e-6);
    }

    #[test]
    fn zero_groups_decode_exact_zero() {
        let w = t2(vec![0.0; 64], 1, 64);
        for scheme in [FourBitScheme::Int4, FourBitScheme::Nf4] {
            let q = quantize_4bit(&w, scheme, 8).unwrap();
            assert!(q.scales.to_f64s().iter().all(|&s| s == 0.0));
            let back = dequantize_4bit(&q).unwrap();
            assert!(back.to_f64s().iter().all(|&v| v == 0.0));
        }
    }

    // ---- quantized matmul kernels -----------------------------------------

    #[test]
    fn matmul_i8_matches_full_precision() {
        let a = Tensor::rand(Shape::new(vec![8, 8]).unwrap(), DType::F32, 31).unwrap();
        let b = Tensor::rand(Shape::new(vec![8, 8]).unwrap(), DType::F32, 32).unwrap();
        let qa = quantize_per_tensor_i8(&a).unwrap();
        let qb = quantize_per_tensor_i8(&b).unwrap();
        let got = matmul_i8(&qa, &qb).unwrap();
        assert_eq!(got.dtype(), DType::F32);
        // Full-precision reference: dequantize both, f64 triple loop —
        // independent of the engine's matmul.
        let da = dequantize_i8(&qa.q, qa.scale).unwrap().to_f64s();
        let db = dequantize_i8(&qb.q, qb.scale).unwrap().to_f64s();
        let _worst = 0.0f64;
        for (i, g) in got.to_f64s().iter().enumerate() {
            let (ri, ci) = (i / 8, i % 8);
            let mut want = 0.0f64;
            for k in 0..8 {
                want += da[ri * 8 + k] * db[k * 8 + ci];
            }
            assert!(
                (g - want).abs() <= 1e-6 * (1.0 + want.abs()),
                "matmul_i8[{ri},{ci}]: {g} vs full precision {want}"
            );
        }
    }

    #[test]
    fn linear_4bit_matches_full_precision() {
        for scheme in [FourBitScheme::Int4, FourBitScheme::Nf4] {
            let w = Tensor::rand(Shape::new(vec![12, 16]).unwrap(), DType::F32, 41).unwrap();
            let x = Tensor::rand(Shape::new(vec![5, 16]).unwrap(), DType::F32, 42).unwrap();
            let q = quantize_4bit(&w, scheme, 8).unwrap();
            let got = linear_4bit(&x, &q).unwrap();
            assert_eq!(got.dtype(), DType::F32);
            assert_eq!(got.dims(), vec![5, 12]);
            // Full-precision reference: dequantize the weight, transpose,
            // matmul (the blocked f64-widened kernel).
            let dw = dequantize_4bit(&q).unwrap();
            let want = x.matmul(&dw.transpose(0, 1).unwrap()).unwrap();
            for (i, (g, w)) in got.to_f64s().iter().zip(want.to_f64s().iter()).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-6 * (1.0 + w.abs()),
                    "linear_4bit({:?})[{i}]: {g} vs dequantized matmul {w}",
                    scheme
                );
            }
        }
    }

    // ---- the old Phase-7 placeholder names are real now ---------------------

    #[test]
    fn placeholder_names_are_real_apis_now() {
        // quantize_per_tensor_i4 / quantize_nf4 / quantize_grouped / matmul_i8
        // used to return NotImplemented(Phase 7); now they return packed
        // payloads and integers.
        let x = t(vec![0.1, -0.4, 0.9, -0.2]);
        let qi4 = quantize_per_tensor_i4(&x).unwrap();
        assert_eq!(qi4.scheme, FourBitScheme::Int4);
        assert_eq!(qi4.payload.dtype(), DType::U8);
        let qnf = quantize_nf4(&x).unwrap();
        assert_eq!(qnf.scheme, FourBitScheme::Nf4);
        assert_eq!(qnf.cols, 4);
        let w = t2(vec![0.5, -0.5, 0.25, -0.25, 0.75, 0.1], 3, 2);
        let qg = quantize_grouped(&w, FourBitScheme::Nf4, 2).unwrap();
        assert_eq!(qg.scales.dims(), vec![3, 1]); // group 2 covers cols=2
        let a = t2(vec![1.0, 2.0], 1, 2);
        let qa = quantize_per_tensor_i8(&a).unwrap();
        let b = t2(vec![3.0, 4.0], 2, 1);
        let qb = quantize_per_tensor_i8(&b).unwrap();
        let m = matmul_i8(&qa, &qb).unwrap();
        assert_eq!(m.dims(), vec![1, 1]);
        assert!(m.to_f64s()[0] != 0.0);
    }

    #[test]
    fn quantization_is_deterministic() {
        let w = Tensor::rand(Shape::new(vec![9, 17]).unwrap(), DType::F32, 55).unwrap();
        for scheme in [FourBitScheme::Int4, FourBitScheme::Nf4] {
            let a = quantize_4bit(&w, scheme, 5).unwrap();
            let b = quantize_4bit(&w, scheme, 5).unwrap();
            assert_eq!(a.payload.storage().to_f64s(), b.payload.storage().to_f64s());
            assert_eq!(a.scales.to_f64s(), b.scales.to_f64s());
        }
    }

    #[test]
    fn packed_storage_beats_full_precision() {
        // The point of 4-bit: payload + scales << the original weight.
        let w = Tensor::rand(Shape::new(vec![64, 64]).unwrap(), DType::F32, 61).unwrap();
        let q = quantize_4bit(&w, FourBitScheme::Nf4, 64).unwrap();
        assert_eq!(q.payload.numel(), 64 * 32); // half a byte per element
        assert!(q.storage_bytes() < q.full_bytes(DType::F32) / 3);
        assert!(q.storage_bytes() < q.full_bytes(DType::F64) / 6);
    }

    #[test]
    fn four_bit_guards() {
        let i =
            Tensor::from_f64s(vec![1.0, 2.0], Shape::new(vec![2]).unwrap(), DType::I32).unwrap();
        assert!(quantize_4bit(&i, FourBitScheme::Nf4, 2).is_err());
        let r3 = Tensor::rand(Shape::new(vec![2, 2, 2]).unwrap(), DType::F32, 3).unwrap();
        assert!(quantize_4bit(&r3, FourBitScheme::Nf4, 2).is_err());
        let w = t2(vec![0.5, 0.5], 1, 2);
        assert!(quantize_4bit(&w, FourBitScheme::Nf4, 0).is_err());

        // Corrupt INT4 payload (nibble 15) errors loudly on dequantize.
        let q = quantize_4bit(&w, FourBitScheme::Int4, 2).unwrap();
        let mut bytes = match q.payload.storage() {
            Storage::U8(v) => v.clone(),
            _ => unreachable!(),
        };
        bytes[0] = 0xf0; // nibble 15 in the low position
        let bad = Quantized4 {
            payload: Tensor::from_storage(Storage::U8(bytes), q.payload.shape().clone()).unwrap(),
            ..q
        };
        let err = dequantize_4bit(&bad).unwrap_err();
        assert!(err.to_string().contains("corrupt"));

        // linear_4bit shape guard: activation width must match cols.
        let x = t2(vec![1.0; 6], 2, 3);
        let q = quantize_4bit(&w, FourBitScheme::Nf4, 2).unwrap();
        assert!(linear_4bit(&x, &q).is_err());

        // matmul_i8 inner-dim guard.
        let qa = quantize_per_tensor_i8(&t(vec![1.0, 2.0])).unwrap();
        let qb = quantize_per_tensor_i8(&t(vec![1.0, 2.0, 3.0])).unwrap();
        assert!(matmul_i8(&qa, &qb).is_err());
    }

    // ---- Phase 8: double quantization --------------------------------------

    #[test]
    fn dq_scales_round_trip_within_half_step() {
        // |s − sos·code| <= sos/2 for every scale (int8 symmetric rounding).
        let scales = Tensor::rand(Shape::new(vec![8, 12]).unwrap(), DType::F32, 42).unwrap();
        let dq = quantize_scales_dq(&scales).unwrap();
        let eff = dq_effective_scales(&dq).unwrap();
        let (sv, ev) = (scales.to_f64s(), eff.to_f64s());
        let sos = dq.scale_of_scales as f64;
        for (i, (&s, &e)) in sv.iter().zip(ev.iter()).enumerate() {
            assert!(
                (s - e).abs() <= sos * 0.5 + 1e-9,
                "scale {s} vs effective {e} exceeds sos/2 = {}",
                sos * 0.5
            );
            let _ = i;
        }
    }

    #[test]
    fn dq_error_bound_is_4bit_plus_scale_perturbation() {
        // |w − dequant_dq(w)| <= 4-bit bound + max_code * sos/2.
        for scheme in [FourBitScheme::Int4, FourBitScheme::Nf4] {
            let (rows, cols, gs) = (16usize, 64usize, 8usize);
            let w = Tensor::rand(Shape::new(vec![rows, cols]).unwrap(), DType::F32, 43).unwrap();
            let qd = quantize_4bit_dq(&w, scheme, gs).unwrap();

            // The two error halves, separately.
            let plain = roundtrip_error_4bit(&w, scheme, gs).unwrap();
            let sos = qd.dq.scale_of_scales as f64;
            let max_code = match scheme {
                FourBitScheme::Int4 => 7.0,
                FourBitScheme::Nf4 => 1.0,
            };
            let err = roundtrip_error_4bit_dq(&w, scheme, gs).unwrap();
            assert!(
                err <= plain + max_code * sos * 0.5 + 1e-7,
                "{scheme:?}: dq error {err} exceeds 4-bit {plain} + {max_code}·{sos}/2"
            );
            // ...and the scales really were perturbed (some effective scale
            // differs from the exact one in F32).
            let eff = dq_effective_scales(&qd.dq).unwrap().to_f64s();
            let exact = qd.base.scales.to_f64s();
            let differing = eff.iter().zip(exact.iter()).filter(|(a, b)| a != b).count();
            assert!(differing > 0, "double quantization perturbed no scale");
        }
    }

    #[test]
    fn dq_zero_weight_stays_zero() {
        let w = Tensor::zeros(Shape::new(vec![4, 8]).unwrap(), DType::F32).unwrap();
        let qd = quantize_4bit_dq(&w, FourBitScheme::Nf4, 4).unwrap();
        assert_eq!(qd.dq.scale_of_scales, 0.0);
        let back = dequantize_4bit_dq(&qd).unwrap();
        assert!(back.to_f64s().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn dq_storage_beats_f32_scales() {
        // rows*groups bytes + 4 < 4*rows*groups bytes once groups are wide.
        let w = Tensor::rand(Shape::new(vec![32, 128]).unwrap(), DType::F32, 44).unwrap();
        let qd = quantize_4bit_dq(&w, FourBitScheme::Nf4, 64).unwrap();
        let dq_bytes = dq_storage_bytes(&qd.dq);
        let f32_bytes = 4 * qd.dq.rows * qd.dq.groups;
        assert!(
            dq_bytes < f32_bytes,
            "dq storage {dq_bytes} not < f32 scales {f32_bytes}"
        );
        // And the full payload story: payload + codes + one f32.
        assert_eq!(
            qd.storage_bytes(),
            qd.base.payload.numel() + dq_storage_bytes(&qd.dq)
        );
    }

    #[test]
    fn linear_4bit_dq_matches_dequantized_matmul_and_4bit_within_dq() {
        // (a) exactly the dequantize_dq matmul; (b) within the DQ
        // perturbation of the plain (non-dq) fused kernel.
        let w = Tensor::rand(Shape::new(vec![16, 48]).unwrap(), DType::F32, 45).unwrap();
        let qd = quantize_4bit_dq(&w, FourBitScheme::Nf4, 16).unwrap();
        let x = Tensor::rand(Shape::new(vec![5, 48]).unwrap(), DType::F32, 46).unwrap();

        let want = x
            .to_dtype(DType::F64)
            .unwrap()
            .matmul(
                &dequantize_4bit_dq(&qd)
                    .unwrap()
                    .to_dtype(DType::F64)
                    .unwrap()
                    .t()
                    .unwrap(),
            )
            .unwrap();
        let got = linear_4bit_dq(&x, &qd).unwrap();
        assert!(
            got.to_dtype(DType::F64)
                .unwrap()
                .allclose(&want, 1e-6, 1e-7)
                .unwrap(),
            "linear_4bit_dq disagrees with the dequantized matmul"
        );

        // (b): element-wise |dq − plain| bounded by sos/2 * |x| row sums...
        // the loose but honest form: relative tolerance of the perturbation.
        let plain = linear_4bit(&x, &qd.base).unwrap();
        let (gv, pv) = (
            got.to_dtype(DType::F64).unwrap().to_f64s(),
            plain.to_dtype(DType::F64).unwrap().to_f64s(),
        );
        let sos = qd.dq.scale_of_scales as f64;
        // The scale perturbation is <= sos/2 per group; the weight element
        // error is <= max_code * sos/2; the output row width is 48.
        let bound = 7.0_f64.max(1.0) * sos * 0.5 * 48.0 * 3.0;
        for (i, (&a, &b)) in gv.iter().zip(pv.iter()).enumerate() {
            assert!(
                (a - b).abs() <= bound + 1e-6,
                "linear_4bit_dq[{i}] deviates from linear_4bit beyond {bound}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn dq_deterministic_rerun() {
        let w = Tensor::rand(Shape::new(vec![8, 32]).unwrap(), DType::F32, 47).unwrap();
        let q1 = quantize_4bit_dq(&w, FourBitScheme::Nf4, 8).unwrap();
        let q2 = quantize_4bit_dq(&w, FourBitScheme::Nf4, 8).unwrap();
        assert_eq!(
            q1.dq.codes.to_f64s(),
            q2.dq.codes.to_f64s(),
            "dq codes not deterministic"
        );
        assert_eq!(
            q1.dq.scale_of_scales.to_bits(),
            q2.dq.scale_of_scales.to_bits()
        );
        assert_eq!(
            dequantize_4bit_dq(&q1).unwrap().to_f64s(),
            dequantize_4bit_dq(&q2).unwrap().to_f64s()
        );
    }

    #[test]
    fn dq_guards() {
        // Rank-1 scales tensor rejected.
        let s = Tensor::rand(Shape::new(vec![16]).unwrap(), DType::F32, 48).unwrap();
        assert!(quantize_scales_dq(&s).is_err());
        // Integer scales rejected.
        let si =
            Tensor::from_f64s(vec![1.0; 16], Shape::new(vec![4, 4]).unwrap(), DType::I32).unwrap();
        assert!(quantize_scales_dq(&si).is_err());
        // linear_4bit_dq shape guard.
        let w = Tensor::rand(Shape::new(vec![8, 16]).unwrap(), DType::F32, 49).unwrap();
        let qd = quantize_4bit_dq(&w, FourBitScheme::Nf4, 8).unwrap();
        let xbad = Tensor::rand(Shape::new(vec![2, 8]).unwrap(), DType::F32, 50).unwrap();
        assert!(linear_4bit_dq(&xbad, &qd).is_err());
    }
}
