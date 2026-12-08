//! GPU memory buffers: alloc / free / copy / fill, plus host transfers.

use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use t4_core::{DType, Error, Result, Shape};
use t4_tensor::Tensor;

use crate::context::CudaContext;
use crate::driver::{check, driver, CUdeviceptr};

/// Process-wide CUDA allocation counters (v1.0.2). `peak_bytes` is the
/// high-water mark of live device bytes; `total_allocations` counts every
/// successful `cuMemAlloc` (leak probes compare live vs allocated).
#[derive(Debug, Clone, Copy, Default)]
pub struct MemoryStats {
    pub allocated_bytes: u64,
    pub peak_bytes: u64,
    pub live_buffers: u64,
    pub total_allocations: u64,
}

static ALLOCATED: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicU64 = AtomicU64::new(0);
static TOTAL: AtomicU64 = AtomicU64::new(0);

/// Current CUDA allocation counters.
pub fn memory_stats() -> MemoryStats {
    MemoryStats {
        allocated_bytes: ALLOCATED.load(Ordering::Relaxed),
        peak_bytes: PEAK.load(Ordering::Relaxed),
        live_buffers: LIVE.load(Ordering::Relaxed),
        total_allocations: TOTAL.load(Ordering::Relaxed),
    }
}

/// Reset the counters (the leak probe's baseline).
pub fn reset_memory_stats() {
    ALLOCATED.store(0, Ordering::Relaxed);
    PEAK.store(0, Ordering::Relaxed);
    LIVE.store(0, Ordering::Relaxed);
    TOTAL.store(0, Ordering::Relaxed);
}

fn record_alloc(bytes: usize) {
    let now = ALLOCATED.fetch_add(bytes as u64, Ordering::Relaxed) + bytes as u64;
    PEAK.fetch_max(now, Ordering::Relaxed);
    LIVE.fetch_add(1, Ordering::Relaxed);
    TOTAL.fetch_add(1, Ordering::Relaxed);
}

fn record_free(bytes: usize) {
    ALLOCATED.fetch_sub(bytes as u64, Ordering::Relaxed);
    LIVE.fetch_sub(1, Ordering::Relaxed);
}

/// A raw byte-range allocation on a GPU.
///
/// Freed on drop (context re-bound before `cuMemFree`). The buffer keeps
/// the [`CudaContext`] alive via `Rc`.
pub struct CudaBuffer {
    ctx: Rc<crate::context::CtxInner>,
    ptr: CUdeviceptr,
    len_bytes: usize,
}

impl CudaBuffer {
    /// Allocate `bytes` on the context's device (error includes free/total
    /// info when possible).
    pub fn alloc(ctx: &CudaContext, bytes: usize) -> Result<CudaBuffer> {
        ctx.bind()?;
        if bytes == 0 {
            return Err(Error::InvalidArgument(
                "CudaBuffer::alloc: zero-sized allocations are not supported".into(),
            ));
        }
        let d = driver()?;
        let mut ptr: CUdeviceptr = 0;
        let res = unsafe { (d.cu_mem_alloc)(&mut ptr, bytes) };
        if let Err(e) = check(res) {
            // Enrich OOM with memory info when available.
            let info = ctx.mem_info().ok();
            return Err(match (e, info) {
                (Error::Cuda(msg), Some((free, total))) => Error::OutOfMemory {
                    requested_bytes: bytes as u64,
                    available_bytes: Some(free.min(total)),
                    device: ctx.device_info().device(),
                }
                .into_cuda_detail(msg),
                (other, _) => other,
            });
        }
        record_alloc(bytes);
        Ok(CudaBuffer {
            ctx: Rc::clone(&ctx.inner),
            ptr,
            len_bytes: bytes,
        })
    }

    /// Device pointer (for interop and debugging).
    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    /// Allocation size in bytes.
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// Bind the buffer's context to the calling thread (public so kernel
    /// launch wrappers can guarantee the right context before a launch).
    pub fn bind(&self) -> Result<()> {
        let d = driver()?;
        unsafe { check((d.cu_ctx_set_current)(self.ctx.ctx)) }
    }

    /// Copy host -> device.
    pub fn copy_from_host(&self, src: &[u8]) -> Result<()> {
        if src.len() != self.len_bytes {
            return Err(Error::ShapeMismatch {
                expected: vec![self.len_bytes],
                actual: vec![src.len()],
                context: "copy_from_host: byte counts must match".into(),
            });
        }
        self.bind()?;
        let d = driver()?;
        unsafe {
            check((d.cu_memcpy_htod)(
                self.ptr,
                src.as_ptr() as *const std::ffi::c_void,
                self.len_bytes,
            ))
        }
    }

    /// Copy device -> host.
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() != self.len_bytes {
            return Err(Error::ShapeMismatch {
                expected: vec![self.len_bytes],
                actual: vec![dst.len()],
                context: "copy_to_host: byte counts must match".into(),
            });
        }
        self.bind()?;
        let d = driver()?;
        unsafe {
            check((d.cu_memcpy_dtoh)(
                dst.as_mut_ptr() as *mut std::ffi::c_void,
                self.ptr,
                self.len_bytes,
            ))
        }
    }

    /// Fill every 32-bit word with a value (works for f32 fills because the
    /// bit pattern is replicated; zero-fill for anything else first).
    pub fn fill_f32(&self, value: f32) -> Result<()> {
        self.bind()?;
        let d = driver()?;
        if !self.len_bytes.is_multiple_of(4) {
            return Err(Error::InvalidArgument(
                "fill_f32: buffer length must be a multiple of 4 bytes".into(),
            ));
        }
        let words = self.len_bytes / 4;
        unsafe { check((d.cu_memset_d32)(self.ptr, value.to_bits(), words)) }
    }

    /// An f32 buffer of `n` elements filled with `value`.
    pub fn full_f32(ctx: &CudaContext, n: usize, value: f32) -> Result<CudaBuffer> {
        let buf = CudaBuffer::alloc(ctx, n * 4)?;
        buf.fill_f32(value)?;
        Ok(buf)
    }

    /// Upload raw bytes (quantized payloads, i8 codes, ...).
    pub fn from_bytes(ctx: &CudaContext, bytes: &[u8]) -> Result<CudaBuffer> {
        let buf = CudaBuffer::alloc(ctx, bytes.len())?;
        buf.copy_from_host(bytes)?;
        Ok(buf)
    }

    /// Upload an f32 tensor's data (must be contiguous, f32 dtype).
    pub fn from_tensor(ctx: &CudaContext, t: &Tensor) -> Result<CudaBuffer> {
        if t.dtype() != DType::F32 {
            return Err(Error::UnsupportedDtype {
                dtype: t.dtype(),
                context: "CudaBuffer::from_tensor currently accepts f32 tensors only; \
                          convert with to_dtype(DType::F32) first"
                    .into(),
            });
        }
        let c = t.to_contiguous()?;
        let buf = CudaBuffer::alloc(ctx, t.numel() * 4)?;
        // Safe read of the contiguous storage range.
        let (slice, off) = {
            let s = c
                .storage()
                .as_f32_slice()
                .expect("f32 storage checked above");
            (s, c.offset())
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(
                slice[off..off + t.numel()].as_ptr() as *const u8,
                t.numel() * 4,
            )
        };
        buf.copy_from_host(bytes)?;
        Ok(buf)
    }

    /// Download into a 1-D f32 tensor.
    pub fn to_host_tensor_f32(&self, n: usize) -> Result<Tensor> {
        if self.len_bytes != n * 4 {
            return Err(Error::ShapeMismatch {
                expected: vec![self.len_bytes / 4],
                actual: vec![n],
                context: "to_host_tensor_f32: element count mismatch".into(),
            });
        }
        let mut data = vec![0u8; self.len_bytes];
        self.copy_to_host(&mut data)?;
        let f32s: Vec<f32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Tensor::from_f32s(f32s, Shape::new(vec![n])?)
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        // Best effort free; the driver cleans up with the context anyway.
        unsafe {
            if let Ok(d) = driver() {
                let _ = (d.cu_ctx_set_current)(self.ctx.ctx);
                if (d.cu_mem_free)(self.ptr) == 0 {
                    record_free(self.len_bytes);
                }
            }
        }
    }
}

/// Page-locked ("pinned") host memory for faster async H2D/D2H transfers.
///
/// Allocated with `cuMemAllocHost`. Freed on drop. Byte-oriented like
/// `CudaBuffer`; upload/download through a `CudaBuffer`.
#[allow(dead_code)]
pub struct PinnedBuffer {
    ptr: *mut std::ffi::c_void,
    len_bytes: usize,
}

impl PinnedBuffer {
    /// Allocate `bytes` of page-locked host memory.
    pub fn alloc(bytes: usize) -> Result<PinnedBuffer> {
        if bytes == 0 {
            return Err(Error::InvalidArgument(
                "PinnedBuffer::alloc: zero-sized allocations are not supported".into(),
            ));
        }
        let d = driver()?;
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        unsafe { check((d.cu_mem_alloc_host)(&mut p, bytes))? };
        Ok(PinnedBuffer {
            ptr: p,
            len_bytes: bytes,
        })
    }

    /// The host pointer.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr as *mut u8
    }

    /// Size in bytes.
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// View as a mutable byte slice.
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len_bytes) }
    }

    /// View as an immutable byte slice.
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len_bytes) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                let _ = (d.cu_mem_free_host)(self.ptr);
            }
        }
    }
}

/// Helper for enriching OOM errors with the driver message.
trait IntoCudaDetail {
    fn into_cuda_detail(self, msg: String) -> Error;
}

impl IntoCudaDetail for Error {
    fn into_cuda_detail(self, msg: String) -> Error {
        match self {
            Error::OutOfMemory {
                requested_bytes,
                available_bytes,
                device,
            } => Error::OutOfMemory {
                requested_bytes,
                available_bytes,
                device,
            },
            _ => Error::Cuda(msg),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_roundtrip_when_gpu_present() {
        let ctx = match CudaContext::new(0) {
            Ok(c) => c,
            Err(_) => return, // documented graceful skip on non-GPU machines
        };
        let n = 256;
        let buf = CudaBuffer::full_f32(&ctx, n, 1.5).expect("alloc+fill");
        let t = buf.to_host_tensor_f32(n).expect("readback");
        assert_eq!(t.numel(), n);
        assert!(t.to_f64s().iter().all(|&v| (v - 1.5).abs() < 1e-6));

        // tensor upload/download roundtrip
        let host = Tensor::from_f32s(
            (0..n as i32).map(|i| i as f32).collect(),
            Shape::new(vec![n]).unwrap(),
        )
        .unwrap();
        let up = CudaBuffer::from_tensor(&ctx, &host).unwrap();
        let back = up.to_host_tensor_f32(n).unwrap();
        assert!(host.allclose(&back, 1e-6, 1e-6).unwrap());
    }

    #[test]
    fn zero_alloc_rejected() {
        if let Ok(ctx) = CudaContext::new(0) {
            assert!(CudaBuffer::alloc(&ctx, 0).is_err());
        }
    }
}
