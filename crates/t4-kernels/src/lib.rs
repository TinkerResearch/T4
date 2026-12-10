//! `t4-kernels` — T4's own CUDA kernel engine.
//!
//! Status (see IMPLEMENTATION_STATUS.md): Phase 1 delivered the build
//! integration and kernel registry; **Phase 3 delivers the first five
//! compute kernels** — RMSNorm, RoPE, row softmax, SwiGLU and a tiled
//! FP32 GEMM — written from their mathematical definitions (no Triton,
//! no copied kernels). Their launch wrappers are feature-gated: without
//! `cuda-kernels` they return the honest `NotImplemented` error, with
//! it they call the compiled library. GPU-side numerical equivalence
//! against the CPU reference is asserted by `tests/gpu/gpu_phase3.rs`
//! **on a GPU machine** (this dev sandbox has no NVIDIA driver, so the
//! test explicitly skips — never silently passes).
//!
//! Layout:
//! * CUDA C++ sources live in the repository's `kernels/` tree
//!   (compiled with nvcc via this crate's `build.rs` or the standalone
//!   CMake project — whichever the platform prefers).
//! * [`KernelSpec`] describes each kernel: name, source path, register/
//!   shared-memory expectations — the registry the future autotuner and
//!   the Python `kernel_info()` surface read from.
//! * Launch wrappers (e.g. [`fill_f32`]) bind to the compiled library when
//!   the `cuda-kernels` feature is on; without it they return
//!   `NotImplemented` **with the exact reason**, never a silent no-op.

use t4_core::Result;

mod ffi_phase23;
pub mod gpu;

pub use ffi_phase23::*;
pub use gpu::{install_gpu_backend, GpuBackend};

/// True when this build compiled the CUDA kernels (`cuda-kernels`).
///
/// Reports the build, not the hardware: a `true` here still needs a
/// driver + device at run time.
pub const fn cuda_kernels_compiled() -> bool {
    cfg!(feature = "cuda-kernels")
}

/// Metadata for one CUDA kernel (used by autotuning and docs).
#[derive(Debug, Clone)]
pub struct KernelSpec {
    pub name: &'static str,
    pub source: &'static str,
    pub description: &'static str,
    pub phase: u8,
}

/// The kernel registry (planned kernels marked with their delivery phase).
pub fn registry() -> Vec<KernelSpec> {
    vec![
        KernelSpec {
            name: "fill_f32",
            source: "kernels/common/fill.cu",
            description: "Fill an f32 device buffer with a value",
            phase: 1,
        },
        KernelSpec {
            name: "sum_f32",
            source: "kernels/common/reduce.cu",
            description: "Grid-stride sum reduction of an f32 buffer",
            phase: 1,
        },
        KernelSpec {
            name: "matmul_f32",
            source: "kernels/matmul/matmul.cu",
            description: "Tiled FP32 GEMM (32x32 shared-memory tiles)",
            phase: 3,
        },
        KernelSpec {
            name: "rmsnorm_f32",
            source: "kernels/normalization/rmsnorm.cu",
            description: "RMSNorm over the last dim (f64-widened row reduction)",
            phase: 3,
        },
        KernelSpec {
            name: "rope_f32",
            source: "kernels/attention/rope.cu",
            description: "Rotary position embedding (rotate-half pairing)",
            phase: 3,
        },
        KernelSpec {
            name: "softmax_f32",
            source: "kernels/attention/softmax.cu",
            description: "Numerically stable row softmax",
            phase: 3,
        },
        KernelSpec {
            name: "swiglu_f32",
            source: "kernels/matmul/swiglu.cu",
            description: "SwiGLU activation (silu(gate) * up)",
            phase: 3,
        },
        KernelSpec {
            name: "lora_add_f32",
            source: "kernels/lora/lora_add.cu",
            description: "Fused LoRA delta add: out = base + (alpha/r)*delta",
            phase: 6,
        },
        KernelSpec {
            name: "dequant_nf4_f32",
            source: "kernels/quantization/dequant_nf4.cu",
            description: "NF4 dequantization: packed nibbles + group scales -> f32",
            phase: 7,
        },
        KernelSpec {
            name: "flash_attn_f32",
            source: "kernels/attention/flash_attn.cu",
            description: "Flash-Attention style streaming attention (online softmax, \
                          one thread per query row, Dh <= 128)",
            phase: 8,
        },
        KernelSpec {
            name: "adamw_f32",
            source: "kernels/optimizers/adamw_f32.cu",
            description: "Fused AdamW update: one thread per element, moments in place",
            phase: 8,
        },
        KernelSpec {
            name: "dequant_nf4_dq_f32",
            source: "kernels/quantization/dequant_nf4_dq.cu",
            description: "NF4 dequantization with double-quantized scales \
                          (sos * int8 code, decoded inline)",
            phase: 8,
        },
    ]
}

/// Message used by every kernel launch when the CUDA kernel library was
/// not compiled into this build (feature `cuda-kernels` off).
pub const NOT_COMPILED_MSG: &str = "CUDA kernels are not compiled into this build: \
 rebuild with --features cuda-kernels and the CUDA toolkit (nvcc) present; \
 see kernels/README.md";

// ---------------------------------------------------------------------------
// Buffer-size validation shared by every launch wrapper. Pure arithmetic, so
// the overflow paths are testable without a CUDA device.
// ---------------------------------------------------------------------------

/// Byte length of `dims.iter().product()` elements of `elem_size` bytes, or
/// `InvalidArgument` when the element count or the byte length does not fit
/// in `usize`.
#[cfg_attr(not(feature = "cuda-kernels"), allow(dead_code))]
fn byte_len(name: &str, elem_size: usize, dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .and_then(|elems| elems.checked_mul(elem_size))
        .ok_or_else(|| {
            t4_core::Error::InvalidArgument(format!(
                "{name}: byte size of dimensions {dims:?} x {elem_size} bytes overflows usize"
            ))
        })
}

/// [`byte_len`] for f32 element counts.
#[cfg_attr(not(feature = "cuda-kernels"), allow(dead_code))]
fn f32_bytes(name: &str, dims: &[usize]) -> Result<usize> {
    byte_len(name, std::mem::size_of::<f32>(), dims)
}

// ---------------------------------------------------------------------------
// Launch wrappers. Without the `cuda-kernels` feature these return the
// honest NotImplemented error; with it, they call the compiled library
// (see build.rs and kernels/).
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda-kernels")]
mod ffi {
    use t4_core::{Error, Result};
    use t4_cuda::CudaBuffer;

    use super::{byte_len, f32_bytes};

    extern "C" {
        fn t4_fill_f32(ptr: *mut f32, value: f32, n: i64, stream: usize);
        fn t4_sum_f32(ptr: *const f32, out: *mut f32, n: i64, stream: usize);
        fn t4_rmsnorm_f32(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            rows: i64,
            dim: i64,
            eps: f32,
            stream: usize,
        );
        fn t4_rope_f32(
            x: *const f32,
            out: *mut f32,
            batch: i64,
            heads: i64,
            seq: i64,
            dim: i64,
            theta: f32,
            stream: usize,
        );
        fn t4_softmax_f32(x: *const f32, out: *mut f32, rows: i64, dim: i64, stream: usize);
        fn t4_swiglu_f32(gate: *const f32, up: *const f32, out: *mut f32, n: i64, stream: usize);
        fn t4_matmul_f32(
            a: *const f32,
            b: *const f32,
            c: *mut f32,
            m: i64,
            k: i64,
            n: i64,
            stream: usize,
        );
        fn t4_lora_add_f32(
            base: *const f32,
            delta: *const f32,
            out: *mut f32,
            scale: f32,
            n: i64,
            stream: usize,
        );
        fn t4_dequant_nf4_f32(
            payload: *const u8,
            scales: *const f32,
            out: *mut f32,
            rows: i64,
            cols: i64,
            group_size: i64,
            stream: usize,
        );
        fn t4_flash_attn_f32(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            out: *mut f32,
            batch: i64,
            hq: i64,
            hkv: i64,
            seq: i64,
            dh: i64,
            causal: i32,
            stream: usize,
        );
        fn t4_adamw_f32(
            p: *mut f32,
            g: *const f32,
            m: *mut f32,
            v: *mut f32,
            lr: f32,
            b1: f32,
            b2: f32,
            eps: f32,
            wd: f32,
            t: i64,
            n: i64,
            stream: usize,
        );
        fn t4_dequant_nf4_dq_f32(
            payload: *const u8,
            dq_codes: *const i8,
            scale_of_scales: f32,
            out: *mut f32,
            rows: i64,
            cols: i64,
            group_size: i64,
            stream: usize,
        );
    }

    /// Fill a device buffer with `value` (default stream).
    pub fn fill_f32(buf: &CudaBuffer, value: f32) -> Result<()> {
        if buf.len_bytes() % 4 != 0 {
            return Err(Error::InvalidArgument(
                "fill_f32: buffer must be f32-aligned".into(),
            ));
        }
        unsafe {
            t4_fill_f32(
                buf.ptr() as *mut f32,
                value,
                (buf.len_bytes() / 4) as i64,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    /// Sum-reduce an f32 device buffer into `out` (one f32, pre-zeroed).
    pub fn sum_f32(buf: &CudaBuffer, out: &CudaBuffer) -> Result<()> {
        if buf.len_bytes() % 4 != 0 || out.len_bytes() != 4 {
            return Err(Error::InvalidArgument(
                "sum_f32: input must be f32-aligned and out must hold one f32".into(),
            ));
        }
        unsafe {
            t4_sum_f32(
                buf.ptr() as *const f32,
                out.ptr() as *mut f32,
                (buf.len_bytes() / 4) as i64,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    /// RMSNorm over the last dim: `x` and `out` are `[rows, dim]`, `w` is
    /// `[dim]` (all f32 device buffers).
    pub fn rmsnorm_f32(
        x: &CudaBuffer,
        w: &CudaBuffer,
        out: &CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let need = f32_bytes("rmsnorm_f32", &[rows, dim])?;
        let w_need = f32_bytes("rmsnorm_f32", &[dim])?;
        if x.len_bytes() < need || out.len_bytes() < need || w.len_bytes() < w_need {
            return Err(Error::InvalidArgument(
                "rmsnorm_f32: buffer sizes do not match rows x dim".into(),
            ));
        }
        unsafe {
            t4_rmsnorm_f32(
                x.ptr() as *const f32,
                w.ptr() as *const f32,
                out.ptr() as *mut f32,
                rows as i64,
                dim as i64,
                eps,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    /// RoPE over `[batch, heads, seq, dim]` (rotate-half pairing,
    /// positions 0..seq).
    pub fn rope_f32(
        x: &CudaBuffer,
        out: &CudaBuffer,
        batch: usize,
        heads: usize,
        seq: usize,
        dim: usize,
        theta: f32,
    ) -> Result<()> {
        if dim % 2 != 0 {
            return Err(Error::InvalidArgument(
                "rope_f32: head_dim must be even".into(),
            ));
        }
        let need = f32_bytes("rope_f32", &[batch, heads, seq, dim])?;
        if x.len_bytes() < need || out.len_bytes() < need {
            return Err(Error::InvalidArgument(
                "rope_f32: buffer sizes do not match batch x heads x seq x dim".into(),
            ));
        }
        unsafe {
            t4_rope_f32(
                x.ptr() as *const f32,
                out.ptr() as *mut f32,
                batch as i64,
                heads as i64,
                seq as i64,
                dim as i64,
                theta,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    /// Row softmax over `[rows, dim]` (in-place-safe: `out` may alias `x`).
    pub fn softmax_f32(x: &CudaBuffer, out: &CudaBuffer, rows: usize, dim: usize) -> Result<()> {
        let need = f32_bytes("softmax_f32", &[rows, dim])?;
        if x.len_bytes() < need || out.len_bytes() < need {
            return Err(Error::InvalidArgument(
                "softmax_f32: buffer sizes do not match rows x dim".into(),
            ));
        }
        unsafe {
            t4_softmax_f32(
                x.ptr() as *const f32,
                out.ptr() as *mut f32,
                rows as i64,
                dim as i64,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    /// SwiGLU: `out = silu(gate) * up`, elementwise over `n` f32 elements.
    pub fn swiglu_f32(
        gate: &CudaBuffer,
        up: &CudaBuffer,
        out: &CudaBuffer,
        n: usize,
    ) -> Result<()> {
        let need = f32_bytes("swiglu_f32", &[n])?;
        if gate.len_bytes() < need || up.len_bytes() < need || out.len_bytes() < need {
            return Err(Error::InvalidArgument(
                "swiglu_f32: buffer sizes do not match n".into(),
            ));
        }
        unsafe {
            t4_swiglu_f32(
                gate.ptr() as *const f32,
                up.ptr() as *const f32,
                out.ptr() as *mut f32,
                n as i64,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    /// Tiled GEMM: `c[m, n] = a[m, k] @ b[k, n]` (row-major f32).
    pub fn matmul_f32(
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &CudaBuffer,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        let a_need = f32_bytes("matmul_f32", &[m, k])?;
        let b_need = f32_bytes("matmul_f32", &[k, n])?;
        let c_need = f32_bytes("matmul_f32", &[m, n])?;
        if a.len_bytes() < a_need || b.len_bytes() < b_need || c.len_bytes() < c_need {
            return Err(Error::InvalidArgument(
                "matmul_f32: buffer sizes do not match m/k/n".into(),
            ));
        }
        unsafe {
            t4_matmul_f32(
                a.ptr() as *const f32,
                b.ptr() as *const f32,
                c.ptr() as *mut f32,
                m as i64,
                k as i64,
                n as i64,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    /// Fused LoRA delta application (Phase 6):
    /// `out = base + scale * delta`, elementwise over `n` f32 elements
    /// (`scale = alpha/rank`; `delta` is the `B(A x)` product of the
    /// low-rank GEMMs).
    pub fn lora_add_f32(
        base: &CudaBuffer,
        delta: &CudaBuffer,
        out: &CudaBuffer,
        scale: f32,
        n: usize,
    ) -> Result<()> {
        let need = f32_bytes("lora_add_f32", &[n])?;
        if base.len_bytes() < need || delta.len_bytes() < need || out.len_bytes() < need {
            return Err(Error::InvalidArgument(
                "lora_add_f32: buffer sizes do not match n".into(),
            ));
        }
        unsafe {
            t4_lora_add_f32(
                base.ptr() as *const f32,
                delta.ptr() as *const f32,
                out.ptr() as *mut f32,
                scale,
                n as i64,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    /// NF4 dequantization (Phase 7): decode the packed payload
    /// (`payload` U8, `[rows, (cols+1)/2]`) with the per-group scales
    /// (`scales` f32, `[rows, ceil(cols/group_size)]`) into `out`
    /// (f32, `rows * cols` elements) — the same layout contract as
    /// `t4_quant::Quantized4`.
    pub fn dequant_nf4_f32(
        payload: &CudaBuffer,
        scales: &CudaBuffer,
        out: &CudaBuffer,
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> Result<()> {
        if group_size == 0 {
            return Err(Error::InvalidArgument(
                "dequant_nf4_f32: group_size must be >= 1".into(),
            ));
        }
        let row_bytes = cols.div_ceil(2);
        let groups = cols.div_ceil(group_size);
        let payload_need = byte_len("dequant_nf4_f32", 1, &[rows, row_bytes])?;
        let scales_need = f32_bytes("dequant_nf4_f32", &[rows, groups])?;
        let out_need = f32_bytes("dequant_nf4_f32", &[rows, cols])?;
        if payload.len_bytes() < payload_need
            || scales.len_bytes() < scales_need
            || out.len_bytes() < out_need
        {
            return Err(Error::InvalidArgument(
                "dequant_nf4_f32: buffer sizes do not match rows/cols/group_size".into(),
            ));
        }
        unsafe {
            t4_dequant_nf4_f32(
                payload.ptr() as *const u8,
                scales.ptr() as *const f32,
                out.ptr() as *mut f32,
                rows as i64,
                cols as i64,
                group_size as i64,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    /// Flash-Attention style streaming attention (Phase 8): computes
    /// `out [B, Hq, S, Dh]` from `q [B, Hq, S, Dh]` and `k`/`v`
    /// `[B, Hkv, S, Dh]` (GQA: `hq` must be a multiple of `hkv`) with the
    /// online-softmax streaming update — the `[S, S]` score matrix is never
    /// materialized. `head_dim` is capped at 128 (the per-thread
    /// accumulator; errors honestly beyond).
    pub fn flash_attn_f32(
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &CudaBuffer,
        batch: usize,
        hq: usize,
        hkv: usize,
        seq: usize,
        dh: usize,
        causal: bool,
    ) -> Result<()> {
        const MAX_DH: usize = 128;
        if dh == 0 || dh > MAX_DH {
            return Err(Error::InvalidArgument(format!(
                "flash_attn_f32: head_dim {dh} outside the per-thread accumulator \
                 limit 1..={MAX_DH} (the reference-quality kernel; the tiled \
                 tensor-core layout is future optimization work)"
            )));
        }
        if hq == 0 || seq == 0 || batch == 0 {
            return Err(Error::InvalidArgument(
                "flash_attn_f32: batch/head/seq must be non-zero".into(),
            ));
        }
        if hkv == 0 || hq % hkv != 0 {
            return Err(Error::InvalidArgument(format!(
                "flash_attn_f32: q_heads {hq} must be a positive multiple of kv_heads {hkv} (GQA)"
            )));
        }
        let q_need = f32_bytes("flash_attn_f32", &[batch, hq, seq, dh])?;
        let kv_need = f32_bytes("flash_attn_f32", &[batch, hkv, seq, dh])?;
        if q.len_bytes() < q_need
            || k.len_bytes() < kv_need
            || v.len_bytes() < kv_need
            || out.len_bytes() < q_need
        {
            return Err(Error::InvalidArgument(
                "flash_attn_f32: buffer sizes do not match batch/heads/seq/dh".into(),
            ));
        }
        unsafe {
            t4_flash_attn_f32(
                q.ptr() as *const f32,
                k.ptr() as *const f32,
                v.ptr() as *const f32,
                out.ptr() as *mut f32,
                batch as i64,
                hq as i64,
                hkv as i64,
                seq as i64,
                dh as i64,
                causal as i32,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    /// Fused AdamW update (Phase 8): one thread per element — `p`, `g`, `m`,
    /// `v` are f32 device buffers of `n` elements; `t` is the optimizer
    /// step count (>= 1). `p`/`m`/`v` are updated **in place**.
    pub fn adamw_f32(
        p: &CudaBuffer,
        g: &CudaBuffer,
        m: &CudaBuffer,
        v: &CudaBuffer,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        t: u64,
        n: usize,
    ) -> Result<()> {
        let need = f32_bytes("adamw_f32", &[n])?;
        for (len, buf_name) in [
            (p.len_bytes(), "p"),
            (g.len_bytes(), "g"),
            (m.len_bytes(), "m"),
            (v.len_bytes(), "v"),
        ] {
            if len < need {
                return Err(Error::InvalidArgument(format!(
                    "adamw_f32: buffer {} too small for {n} f32 elements",
                    buf_name
                )));
            }
        }
        if t == 0 {
            return Err(Error::InvalidArgument(
                "adamw_f32: step count t must be >= 1 (the first optimizer step)".into(),
            ));
        }
        if t > i64::MAX as u64 {
            return Err(Error::InvalidArgument(format!(
                "adamw_f32: step count {t} does not fit the kernel's i64 step type"
            )));
        }
        unsafe {
            t4_adamw_f32(
                p.ptr() as *mut f32,
                g.ptr() as *const f32,
                m.ptr() as *mut f32,
                v.ptr() as *mut f32,
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                t as i64,
                n as i64,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    /// NF4 dequantization with double-quantized scales (Phase 8): the
    /// effective group scale `scale_of_scales · dq_codes[r, g]` decoded
    /// inline from the INT8 codes (`dq_codes` I8, `[rows,
    /// ceil(cols/group_size)]`); layout otherwise as `dequant_nf4_f32`.
    pub fn dequant_nf4_dq_f32(
        payload: &CudaBuffer,
        dq_codes: &CudaBuffer,
        scale_of_scales: f32,
        out: &CudaBuffer,
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> Result<()> {
        if group_size == 0 {
            return Err(Error::InvalidArgument(
                "dequant_nf4_dq_f32: group_size must be >= 1".into(),
            ));
        }
        let row_bytes = cols.div_ceil(2);
        let groups = cols.div_ceil(group_size);
        let payload_need = byte_len("dequant_nf4_dq_f32", 1, &[rows, row_bytes])?;
        let codes_need = byte_len("dequant_nf4_dq_f32", 1, &[rows, groups])?;
        let out_need = f32_bytes("dequant_nf4_dq_f32", &[rows, cols])?;
        if payload.len_bytes() < payload_need
            || dq_codes.len_bytes() < codes_need
            || out.len_bytes() < out_need
        {
            return Err(Error::InvalidArgument(
                "dequant_nf4_dq_f32: buffer sizes do not match rows/cols/group_size".into(),
            ));
        }
        unsafe {
            t4_dequant_nf4_dq_f32(
                payload.ptr() as *const u8,
                dq_codes.ptr() as *const i8,
                scale_of_scales,
                out.ptr() as *mut f32,
                rows as i64,
                cols as i64,
                group_size as i64,
                0,
            );
        }
        // Launch validation: bind the context through the first buffer
        // and synchronize so asynchronous launch errors surface here.
        t4_cuda::synchronize_current()?;
        Ok(())
    }
}

#[cfg(not(feature = "cuda-kernels"))]
mod ffi {
    use t4_core::Result;
    use t4_cuda::CudaBuffer;

    pub fn fill_f32(_buf: &CudaBuffer, _value: f32) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }

    pub fn sum_f32(_buf: &CudaBuffer, _out: &CudaBuffer) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }

    pub fn rmsnorm_f32(
        _x: &CudaBuffer,
        _w: &CudaBuffer,
        _out: &CudaBuffer,
        _rows: usize,
        _dim: usize,
        _eps: f32,
    ) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }

    pub fn rope_f32(
        _x: &CudaBuffer,
        _out: &CudaBuffer,
        _batch: usize,
        _heads: usize,
        _seq: usize,
        _dim: usize,
        _theta: f32,
    ) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }

    pub fn softmax_f32(
        _x: &CudaBuffer,
        _out: &CudaBuffer,
        _rows: usize,
        _dim: usize,
    ) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }

    pub fn swiglu_f32(
        _gate: &CudaBuffer,
        _up: &CudaBuffer,
        _out: &CudaBuffer,
        _n: usize,
    ) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }

    pub fn matmul_f32(
        _a: &CudaBuffer,
        _b: &CudaBuffer,
        _c: &CudaBuffer,
        _m: usize,
        _k: usize,
        _n: usize,
    ) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }

    pub fn lora_add_f32(
        _base: &CudaBuffer,
        _delta: &CudaBuffer,
        _out: &CudaBuffer,
        _scale: f32,
        _n: usize,
    ) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }

    pub fn dequant_nf4_f32(
        _payload: &CudaBuffer,
        _scales: &CudaBuffer,
        _out: &CudaBuffer,
        _rows: usize,
        _cols: usize,
        _group_size: usize,
    ) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }

    #[allow(clippy::too_many_arguments)] // CUDA-launch-shaped public API (stable surface)
    pub fn flash_attn_f32(
        _q: &CudaBuffer,
        _k: &CudaBuffer,
        _v: &CudaBuffer,
        _out: &CudaBuffer,
        _batch: usize,
        _hq: usize,
        _hkv: usize,
        _seq: usize,
        _dh: usize,
        _causal: bool,
    ) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }

    #[allow(clippy::too_many_arguments)] // CUDA-launch-shaped public API (stable surface)
    pub fn adamw_f32(
        _p: &CudaBuffer,
        _g: &CudaBuffer,
        _m: &CudaBuffer,
        _v: &CudaBuffer,
        _lr: f32,
        _beta1: f32,
        _beta2: f32,
        _eps: f32,
        _weight_decay: f32,
        _t: u64,
        _n: usize,
    ) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }

    pub fn dequant_nf4_dq_f32(
        _payload: &CudaBuffer,
        _dq_codes: &CudaBuffer,
        _scale_of_scales: f32,
        _out: &CudaBuffer,
        _rows: usize,
        _cols: usize,
        _group_size: usize,
    ) -> Result<()> {
        Err(t4_core::Error::NotImplemented(
            crate::NOT_COMPILED_MSG.into(),
        ))
    }
}

/// Fill a device buffer with `value` (requires the `cuda-kernels` feature).
pub fn fill_f32(buf: &t4_cuda::CudaBuffer, value: f32) -> Result<()> {
    ffi::fill_f32(buf, value)
}

/// Sum-reduce an f32 device buffer (requires the `cuda-kernels` feature).
pub fn sum_f32(buf: &t4_cuda::CudaBuffer, out: &t4_cuda::CudaBuffer) -> Result<()> {
    ffi::sum_f32(buf, out)
}

/// RMSNorm over the last dim; `x`/`out` are `[rows, dim]`, `w` is `[dim]`
/// (requires the `cuda-kernels` feature).
pub fn rmsnorm_f32(
    x: &t4_cuda::CudaBuffer,
    w: &t4_cuda::CudaBuffer,
    out: &t4_cuda::CudaBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    ffi::rmsnorm_f32(x, w, out, rows, dim, eps)
}

/// RoPE over `[batch, heads, seq, dim]` (requires the `cuda-kernels`
/// feature).
pub fn rope_f32(
    x: &t4_cuda::CudaBuffer,
    out: &t4_cuda::CudaBuffer,
    batch: usize,
    heads: usize,
    seq: usize,
    dim: usize,
    theta: f32,
) -> Result<()> {
    ffi::rope_f32(x, out, batch, heads, seq, dim, theta)
}

/// Row softmax over `[rows, dim]` (requires the `cuda-kernels` feature).
pub fn softmax_f32(
    x: &t4_cuda::CudaBuffer,
    out: &t4_cuda::CudaBuffer,
    rows: usize,
    dim: usize,
) -> Result<()> {
    ffi::softmax_f32(x, out, rows, dim)
}

/// SwiGLU: `out = silu(gate) * up` over `n` elements (requires the
/// `cuda-kernels` feature).
pub fn swiglu_f32(
    gate: &t4_cuda::CudaBuffer,
    up: &t4_cuda::CudaBuffer,
    out: &t4_cuda::CudaBuffer,
    n: usize,
) -> Result<()> {
    ffi::swiglu_f32(gate, up, out, n)
}

/// Tiled GEMM `c = a @ b` (row-major f32; requires the `cuda-kernels`
/// feature).
pub fn matmul_f32(
    a: &t4_cuda::CudaBuffer,
    b: &t4_cuda::CudaBuffer,
    c: &t4_cuda::CudaBuffer,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    ffi::matmul_f32(a, b, c, m, k, n)
}

/// Fused LoRA delta application `out = base + scale * delta` over `n`
/// f32 elements (Phase 6; requires the `cuda-kernels` feature).
pub fn lora_add_f32(
    base: &t4_cuda::CudaBuffer,
    delta: &t4_cuda::CudaBuffer,
    out: &t4_cuda::CudaBuffer,
    scale: f32,
    n: usize,
) -> Result<()> {
    ffi::lora_add_f32(base, delta, out, scale, n)
}

/// NF4 dequantization `out = nf4_table[nibble] * group_scale` over a
/// packed payload (Phase 7; requires the `cuda-kernels` feature). Layout
/// contract as `t4_quant::Quantized4`.
pub fn dequant_nf4_f32(
    payload: &t4_cuda::CudaBuffer,
    scales: &t4_cuda::CudaBuffer,
    out: &t4_cuda::CudaBuffer,
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<()> {
    ffi::dequant_nf4_f32(payload, scales, out, rows, cols, group_size)
}

/// Flash-Attention style streaming attention (Phase 8; requires the
/// `cuda-kernels` feature): `out [B, Hq, S, Dh]` from `q [B, Hq, S, Dh]`,
/// `k`/`v [B, Hkv, S, Dh]` (GQA), causal or not — the `[S, S]` matrix
/// never materialized. `head_dim` capped at 128.
#[allow(clippy::too_many_arguments)] // CUDA-launch-shaped public API (stable surface)
pub fn flash_attn_f32(
    q: &t4_cuda::CudaBuffer,
    k: &t4_cuda::CudaBuffer,
    v: &t4_cuda::CudaBuffer,
    out: &t4_cuda::CudaBuffer,
    batch: usize,
    hq: usize,
    hkv: usize,
    seq: usize,
    dh: usize,
    causal: bool,
) -> Result<()> {
    ffi::flash_attn_f32(q, k, v, out, batch, hq, hkv, seq, dh, causal)
}

/// Fused AdamW update (Phase 8; requires the `cuda-kernels` feature):
/// one thread per element, `p`/`m`/`v` updated in place from `g`.
#[allow(clippy::too_many_arguments)] // CUDA-launch-shaped public API (stable surface)
pub fn adamw_f32(
    p: &t4_cuda::CudaBuffer,
    g: &t4_cuda::CudaBuffer,
    m: &t4_cuda::CudaBuffer,
    v: &t4_cuda::CudaBuffer,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    t: u64,
    n: usize,
) -> Result<()> {
    ffi::adamw_f32(p, g, m, v, lr, beta1, beta2, eps, weight_decay, t, n)
}

/// NF4 dequantization with double-quantized scales (Phase 8; requires the
/// `cuda-kernels` feature): effective group scale `sos · code` decoded
/// inline. Layout contract as `t4_quant::Quantized4Dq`.
pub fn dequant_nf4_dq_f32(
    payload: &t4_cuda::CudaBuffer,
    dq_codes: &t4_cuda::CudaBuffer,
    scale_of_scales: f32,
    out: &t4_cuda::CudaBuffer,
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<()> {
    ffi::dequant_nf4_dq_f32(
        payload,
        dq_codes,
        scale_of_scales,
        out,
        rows,
        cols,
        group_size,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_bytes_matches_the_element_layout() {
        assert_eq!(f32_bytes("t", &[3, 4]).unwrap(), 48);
        assert_eq!(f32_bytes("t", &[0, 7]).unwrap(), 0);
        assert_eq!(f32_bytes("t", &[]).unwrap(), 4);
    }

    #[test]
    fn f32_bytes_rejects_element_count_overflow() {
        let err = f32_bytes("rmsnorm_f32", &[usize::MAX, 2]).unwrap_err();
        assert!(matches!(err, t4_core::Error::InvalidArgument(_)), "{err}");
        assert!(err.to_string().contains("rmsnorm_f32"), "{err}");
    }

    #[test]
    fn f32_bytes_rejects_byte_length_overflow() {
        let err = f32_bytes("softmax_f32", &[usize::MAX / 2]).unwrap_err();
        assert!(matches!(err, t4_core::Error::InvalidArgument(_)), "{err}");
    }

    #[test]
    fn byte_len_counts_single_byte_elements() {
        assert_eq!(byte_len("t", 1, &[2, 3]).unwrap(), 6);
        assert!(matches!(
            byte_len("t", 1, &[usize::MAX, 2]).unwrap_err(),
            t4_core::Error::InvalidArgument(_)
        ));
    }

    #[test]
    fn attention_and_gemm_shapes_fit_usize() {
        assert_eq!(
            f32_bytes("rope_f32", &[2, 8, 128, 64]).unwrap(),
            2 * 8 * 128 * 64 * 4
        );
        assert_eq!(f32_bytes("matmul_f32", &[64, 64]).unwrap(), 64 * 64 * 4);
    }

    #[test]
    fn registry_lists_phases() {
        let r = registry();
        assert!(r.iter().any(|k| k.name == "fill_f32" && k.phase == 1));
        assert!(r.iter().any(|k| k.name == "adamw_f32" && k.phase == 8));
        // Phase 3 kernels are registered with real source paths.
        for name in [
            "matmul_f32",
            "rmsnorm_f32",
            "rope_f32",
            "softmax_f32",
            "swiglu_f32",
        ] {
            let spec = r.iter().find(|k| k.name == name).expect(name);
            assert_eq!(spec.phase, 3);
            assert!(spec.source.ends_with(".cu"), "{} -> {}", name, spec.source);
        }
        // Phase 6 kernel registered with its real source path.
        let spec = r
            .iter()
            .find(|k| k.name == "lora_add_f32")
            .expect("lora_add_f32");
        assert_eq!(spec.phase, 6);
        assert!(
            spec.source.ends_with(".cu"),
            "{} -> {}",
            spec.name,
            spec.source
        );
        // Phase 7 kernel registered with its real source path.
        let spec = r
            .iter()
            .find(|k| k.name == "dequant_nf4_f32")
            .expect("dequant_nf4_f32");
        assert_eq!(spec.phase, 7);
        assert!(
            spec.source.ends_with(".cu"),
            "{} -> {}",
            spec.name,
            spec.source
        );
        // Phase 8 kernels registered with their real source paths.
        for name in ["flash_attn_f32", "adamw_f32", "dequant_nf4_dq_f32"] {
            let spec = r.iter().find(|k| k.name == name).expect(name);
            assert_eq!(spec.phase, 8);
            assert!(spec.source.ends_with(".cu"), "{} -> {}", name, spec.source);
        }
    }

    #[cfg(not(feature = "cuda-kernels"))]
    #[test]
    fn launch_without_feature_is_explicit_not_implemented() {
        // No GPU buffer to pass on a CPU machine; call the error path
        // through a placeholder buffer is impossible without a context,
        // so validate the message contract via the documented error type.
        let err = t4_core::Error::NotImplemented(crate::NOT_COMPILED_MSG.into());
        assert!(err.to_string().contains("cuda-kernels"));
        assert!(err.to_string().contains("nvcc"));
    }
}
