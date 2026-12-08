# Quantization Guide

Status (Phase 7 — **complete**; see IMPLEMENTATION_STATUS.md):

- ✅ **INT8, per-tensor** — `quantize_per_tensor_i8` / `dequantize_i8`
  (the Phase 1-2 seed), round-trip error <= half a quantization step.
- ✅ **INT8, per-channel** — `quantize_per_channel_i8` (one symmetric
  scale per output feature of an `[out, in]` weight).
- ✅ **INT4, group-wise** — `quantize_4bit(w, FourBitScheme::Int4,
  group_size)`: codes `[-7, 7]`, `scale = amax/7` per group.
- ✅ **NF4, group-wise** — `quantize_4bit(w, FourBitScheme::Nf4,
  group_size)`: the 4-bit NormalFloat (`t4_quant::NF4_CODES`), absmax
  scale per group.
- ✅ **Quantized matmul kernels** — `matmul_i8` (INT8xINT8, i32
  accumulation) and `linear_4bit` (the fused 4-bit linear: `x @
  dequant(W)ᵀ` straight off the packed nibbles, the weight never
  materialized), both validated against full precision.
- ✅ **8-bit AdamW** — `t4_optim::AdamW8Bit`: the exact AdamW update with
  block-wise INT8 moment state.
- ✅ **Double quantization (Phase 8)** — the per-group F32 scales
  themselves quantized: `quantize_4bit_dq` (per-tensor symmetric INT8
  codes + one scale-of-scales, the QLoRA paper's DQ),
  `dequantize_4bit_dq`, and the fused `linear_4bit_dq` (effective
  scales `sos · code` decoded inline). The error stays within the 4-bit
  round trip + `max_code · sos/2` (bound-checked).
- ❌ Reading external quantized checkpoint formats (bitsandbytes `4bit` /
  GPTQ directories) — Phase 11 interop.

```rust
use t4_quant::{quantize_4bit, dequantize_4bit, FourBitScheme, linear_4bit};

// A [out, in] weight, groups of 64 input features (QLoRA's blockwise):
let q = quantize_4bit(&w, FourBitScheme::Nf4, 64)?;   // packed payload + scales
let back = dequantize_4bit(&q)?;                       // F32 [out, in]

// The fused 4-bit linear (y = x @ dequant(W)^T, weight never materialized):
let y = linear_4bit(&x, &q)?;                          // F32 [n, out]

// Phase 8 — double quantization: the F32 group scales quantized to INT8
// + one scale-of-scales (codes + sos ride with the payload):
let qd = quantize_4bit_dq(&w, FourBitScheme::Nf4, 64)?; // payload + DqScales
let back_dq = dequantize_4bit_dq(&qd)?;                 // the values a DQ model carries
let y_dq = linear_4bit_dq(&x, &qd)?;                    // fused: sos * code decoded inline
```

## The schemes

* **Group-wise (== block-wise, QLoRA's "blockwise with block size 64")**
  tiling: the in-features axis is split into consecutive groups of
  `group_size` elements; each group carries its own F32 absmax scale,
  stored `[rows, ceil(cols/group_size)]`. A trailing partial group gets
  its own scale (no zero-padding — no scale wasted on padding zeros).
* **Packing**: two nibbles per byte (row-major, low nibble first); INT4
  symmetric codes `[-7, 7]` as nibble = code + 7 (nibble 15 never occurs —
  its presence is a corrupt payload and errors loudly). NF4 nibbles are
  indices into the 16-entry code table.
* **Scales stay full-precision F32** (fp32 scales, like the reference
  4-bit engines); codes are computed against the *stored* f32 scale so
  the round-trip error bound is exact.

## NF4 — from the definition

`t4_quant::NF4_CODES` is the 16-entry 4-bit NormalFloat constructed from
its definition (the QLoRA paper's NormalFloat, no copied lookup table):
the 2^4+1 = 17 evenly spaced quantile levels `i/16` of N(0,1) define 16
midpoint cells; the codes are the normal's quantile values at those cell
midpoints `(2j+1)/32`, normalized so the extremes are exactly ±1. The
grid is symmetric, spans `[-1, 1]`, and is dense near zero (the
"NormalFloat" property — absmax-scaled weights are roughly normal, so
they land on fine codes). Every property is tested, and the round-trip
error bound — half the largest code gap times the group's absmax — is
asserted on random weights.

## QLoRA

`docs/src/lora-qlora.md` covers the model-level story: group-wise NF4/INT4
base + LoRA adapters, integrated training (`mode = Qlora`), the
`quant_config.json` round-trip, and bit-exact recovery — including
through the 8-bit AdamW optimizer (`TrainerConfig.optimizer`).

## GPU

`kernels/quantization/dequant_nf4.cu` (the NF4 table + nibble decode +
per-group scales → f32) with the `dequant_nf4_f32` launch wrapper;
`tests/gpu/gpu_phase7.rs` validates it against the CPU reference on GPU
machines and skips honestly elsewhere. Phase 8 added
`kernels/quantization/dequant_nf4_dq.cu` (the NF4 decode with
double-quantized scales, `sos · code` inline) with the
`dequant_nf4_dq_f32` wrapper — `tests/gpu/gpu_phase8.rs` covers it the
same way.

## v1.0.2 — Payload-only QLoRA storage

Phase 7 stored both the packed 4-bit payload and a full-precision
dequantized copy in each weight `Var`. v1.0.2 removes the resident copy:
`compact_quantized_base` replaces each quantized weight's data with a
one-element broadcast zero while keeping its shape/dtype contract, and the
forward computes through `t4_autograd::linear_4bit` straight from the
packed payload. The backward dequantizes one weight transiently to form
the activation gradient; the frozen base never needs a weight gradient.

```rust,ignore
let report = t4_models::qlora::quantize_base(&mut model, FourBitScheme::Nf4, 64, true)?;
let n = t4_models::qlora::compact_quantized_base(&mut model)?;
// ... train adapters ...
let n = t4_models::qlora::expand_quantized_base(&mut model)?; // before export/merge
```

`from_pretrained(..., quantization="nf4")` performs both steps. Export and
merge refuse a payload-only model until `expand_quantized_base` restores
the dense weights; this is deliberate, so a silent zeros export is
impossible.

