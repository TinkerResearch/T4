//! GPU memory buffers: alloc / free / copy / fill, plus host transfers.

use std::sync::{Arc, Mutex, MutexGuard};

use t4_core::{DType, Error, Result, Shape};
use t4_tensor::{Storage, Tensor};

use crate::context::CudaContext;
use crate::driver::{check, driver, CUdeviceptr};

/// Process-wide CUDA allocation counters (v1.0.2). `peak_bytes` is the
/// high-water mark of live device bytes; `total_allocations` counts every
/// successful `cuMemAlloc`, `total_frees` every `cuMemFree` that returned
/// success (leak probes compare live vs allocated vs freed).
///
/// Every field is monotonic except `allocated_bytes`/`live_buffers`, which
/// rise on allocation and fall on the *final* release of the underlying
/// allocation. They saturate at zero instead of wrapping: an unmatched free
/// increments [`MemoryStats::accounting_errors`] and prints a diagnostic, so
/// a broken accounting path fails loudly rather than reporting 2^64-12 bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub allocated_bytes: u64,
    pub peak_bytes: u64,
    pub live_buffers: u64,
    pub total_allocations: u64,
    pub total_frees: u64,
    /// Frees that did not balance: a `cuMemFree` that failed, or a free with
    /// no recorded live allocation (double free, or a counter rebase while a
    /// buffer was still live). Always 0 in a healthy run.
    pub accounting_errors: u64,
}

impl MemoryStats {
    /// True when nothing is live and every free balanced.
    pub fn is_balanced(&self) -> bool {
        self.live_buffers == 0 && self.allocated_bytes == 0 && self.accounting_errors == 0
    }
}

/// One consistent snapshot of the counters. A single mutex (rather than
/// four independent atomics) keeps the fields mutually consistent: an
/// allocation is either fully counted or not counted at all, and a reader
/// never observes bytes without the buffer count.
#[derive(Debug, Default)]
struct Counters {
    allocated_bytes: u64,
    peak_bytes: u64,
    live_buffers: u64,
    total_allocations: u64,
    total_frees: u64,
    accounting_errors: u64,
}

static COUNTERS: Mutex<Counters> = Mutex::new(Counters {
    allocated_bytes: 0,
    peak_bytes: 0,
    live_buffers: 0,
    total_allocations: 0,
    total_frees: 0,
    accounting_errors: 0,
});

/// The counter lock. Poisoning is irrelevant here (the guarded state is a
/// plain struct with no invariants a panic could break), and a `Drop` must
/// never panic, so the poisoned value is used as-is.
fn counters() -> MutexGuard<'static, Counters> {
    COUNTERS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Current CUDA allocation counters.
pub fn memory_stats() -> MemoryStats {
    let c = counters();
    MemoryStats {
        allocated_bytes: c.allocated_bytes,
        peak_bytes: c.peak_bytes,
        live_buffers: c.live_buffers,
        total_allocations: c.total_allocations,
        total_frees: c.total_frees,
        accounting_errors: c.accounting_errors,
    }
}

/// Rebase the counters (the leak probe's baseline).
///
/// Refuses to run while any buffer is live: zeroing the counters under live
/// buffers is exactly how a later free used to wrap them (the Phase 23.2
/// underflow). The caller must drop its buffers first.
pub fn reset_memory_stats() -> Result<()> {
    let mut c = counters();
    if c.live_buffers != 0 {
        return Err(Error::InvalidArgument(format!(
            "reset_memory_stats: {} CUDA buffer(s) ({} bytes) are still live; a counter \
             baseline needs a quiescent allocator",
            c.live_buffers, c.allocated_bytes
        )));
    }
    *c = Counters::default();
    Ok(())
}

fn record_alloc(bytes: usize) {
    let mut c = counters();
    c.allocated_bytes = c
        .allocated_bytes
        .checked_add(bytes as u64)
        .expect("CUDA allocated-bytes counter overflowed u64");
    c.live_buffers = c
        .live_buffers
        .checked_add(1)
        .expect("CUDA live-buffer counter overflowed u64");
    c.total_allocations = c
        .total_allocations
        .checked_add(1)
        .expect("CUDA allocation counter overflowed u64");
    c.peak_bytes = c.peak_bytes.max(c.allocated_bytes);
}

fn record_free(bytes: usize) {
    let mut c = counters();
    c.total_frees = c
        .total_frees
        .checked_add(1)
        .expect("CUDA free counter overflowed u64");
    let bytes = bytes as u64;
    let (live_before, bytes_before) = (c.live_buffers, c.allocated_bytes);
    if live_before == 0 || bytes_before < bytes {
        c.accounting_errors += 1;
        c.allocated_bytes = bytes_before.saturating_sub(bytes);
        c.live_buffers = live_before.saturating_sub(1);
        let errors = c.accounting_errors;
        drop(c);
        eprintln!(
            "t4-cuda: memory accounting underflow — freeing {bytes} bytes with \
             {live_before} live buffer(s) / {bytes_before} live bytes; counters \
             saturated instead of wrapping (accounting_errors={errors})"
        );
        return;
    }
    c.allocated_bytes -= bytes;
    c.live_buffers -= 1;
}

fn record_free_error() {
    let errors = {
        let mut c = counters();
        c.accounting_errors += 1;
        c.accounting_errors
    };
    eprintln!(
        "t4-cuda: cuMemFree failed for a recorded allocation; the allocation stays counted \
         (accounting_errors={errors})"
    );
}

/// Raw bytes of an 8-bit integer tensor (`I8`/`U8`), bit patterns preserved
/// (`-1i8` becomes `0xFF`), `None` for any other dtype.
///
/// This is the host side of the packed-quantization upload path: NF4 nibble
/// payloads (`U8`) and their double-quantized INT8 scale codes (`I8`) are
/// byte streams, so they must not be widened through f32/f64 first.
fn byte_tensor_bytes(t: &Tensor) -> Result<Option<Vec<u8>>> {
    let c = t.to_contiguous()?;
    let (off, n) = (c.offset(), t.numel());
    Ok(match c.storage() {
        Storage::U8(v) => Some(v[off..off + n].to_vec()),
        Storage::I8(v) => Some(v[off..off + n].iter().map(|&b| b as u8).collect()),
        _ => None,
    })
}

/// A raw byte-range allocation on a GPU.
///
/// Freed on drop (context re-bound before `cuMemFree`). The buffer keeps
/// the [`CudaContext`] alive via `Rc`.
/// One `cuMemAlloc` allocation, shared by every buffer view over it.
struct Allocation {
    ctx: Arc<crate::context::CtxInner>,
    ptr: CUdeviceptr,
    len_bytes: usize,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // Best effort free; the driver cleans up with the context anyway.
        unsafe {
            let Ok(d) = driver() else {
                return;
            };
            let _ = (d.cu_ctx_set_current)(self.ctx.ctx);
            if (d.cu_mem_free)(self.ptr) == 0 {
                record_free(self.len_bytes);
            } else {
                // The allocation is still live as far as the device is
                // concerned; keeping it counted makes the leak visible.
                record_free_error();
            }
        }
    }
}

/// A byte range of a GPU allocation (an owned handle; views share the
/// allocation through an `Arc`, so slicing never copies).
pub struct CudaBuffer {
    alloc: Arc<Allocation>,
    ptr: CUdeviceptr,
    len_bytes: usize,
}

/// A clone is another handle on the same `cuMemAlloc` allocation: it does
/// not allocate, and it does not change the live counters. Only the last
/// handle (the last `Arc` reference) frees the allocation.
impl Clone for CudaBuffer {
    fn clone(&self) -> CudaBuffer {
        CudaBuffer {
            alloc: Arc::clone(&self.alloc),
            ptr: self.ptr,
            len_bytes: self.len_bytes,
        }
    }
}

impl std::fmt::Debug for CudaBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CudaBuffer({:?}, ptr=0x{:x}, {} bytes)",
            self.device(),
            self.ptr,
            self.len_bytes
        )
    }
}

// See the `CtxInner` note: device memory is not thread-affine and every
// operation binds the owning context first. Kernel launches are synchronous
// (the launch wrappers synchronize), so a buffer can be shared across
// threads without data races in the T4 engine.
unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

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
            alloc: Arc::new(Allocation {
                ctx: Arc::clone(&ctx.inner),
                ptr,
                len_bytes: bytes,
            }),
            ptr,
            len_bytes: bytes,
        })
    }

    /// Device pointer (for interop and debugging).
    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    /// The device this buffer is allocated on.
    pub fn device(&self) -> t4_core::Device {
        self.alloc.ctx.info.device()
    }

    /// Allocation size in bytes.
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// A view of `len_bytes` starting `byte_offset` into this buffer
    /// (shares the allocation; no copy).
    pub fn sub(&self, byte_offset: usize, len_bytes: usize) -> Result<CudaBuffer> {
        if !byte_offset.is_multiple_of(4) || !len_bytes.is_multiple_of(4) {
            return Err(Error::InvalidArgument(
                "CudaBuffer::sub: offsets must be 4-byte aligned".into(),
            ));
        }
        if byte_offset + len_bytes > self.len_bytes {
            return Err(Error::InvalidArgument(format!(
                "CudaBuffer::sub: range [{byte_offset}, {}) exceeds the buffer's {} bytes",
                byte_offset + len_bytes,
                self.len_bytes
            )));
        }
        Ok(CudaBuffer {
            alloc: Arc::clone(&self.alloc),
            ptr: self.ptr + byte_offset as u64,
            len_bytes,
        })
    }

    /// Bind the buffer's context to the calling thread (public so kernel
    /// launch wrappers can guarantee the right context before a launch).
    pub fn bind(&self) -> Result<()> {
        let d = driver()?;
        unsafe { check((d.cu_ctx_set_current)(self.alloc.ctx.ctx)) }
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

    /// Copy device -> device (same byte length).
    pub fn copy_from_device(&self, src: &CudaBuffer) -> Result<()> {
        if src.len_bytes != self.len_bytes {
            return Err(Error::ShapeMismatch {
                expected: vec![self.len_bytes],
                actual: vec![src.len_bytes],
                context: "copy_from_device: byte counts must match".into(),
            });
        }
        self.bind()?;
        let d = driver()?;
        unsafe { check((d.cu_memcpy_dtod)(self.ptr, src.ptr, self.len_bytes)) }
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

    /// Upload a tensor's data (f32 elements, or the raw bytes of an 8-bit
    /// integer tensor).
    ///
    /// The `I8`/`U8` path copies the packed representation verbatim — INT8
    /// scale codes and U8 nibble payloads reach the kernel as the exact
    /// bytes the quantization metadata describes, with no numeric
    /// widening/casting round-trip.
    pub fn from_tensor(ctx: &CudaContext, t: &Tensor) -> Result<CudaBuffer> {
        match t.dtype() {
            DType::I8 | DType::U8 => {
                let bytes = byte_tensor_bytes(t)?.expect("8-bit dtype has byte storage");
                CudaBuffer::from_bytes(ctx, &bytes)
            }
            DType::F32 => {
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
            dtype => Err(Error::UnsupportedDtype {
                dtype,
                context: "CudaBuffer::from_tensor accepts f32 tensors and the raw bytes of \
                          I8/U8 tensors; convert other dtypes with to_dtype(DType::F32) first"
                    .into(),
            }),
        }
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

    /// The counters are process-wide, so tests that read them must not run
    /// concurrently with tests that allocate. Serialize the whole module
    /// (the harness runs test functions on parallel threads by default).
    static ACCOUNTING_LOCK: Mutex<()> = Mutex::new(());

    fn accounting_lock() -> MutexGuard<'static, ()> {
        ACCOUNTING_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A GPU context, or `None` on a machine without a driver.
    fn ctx_or_skip() -> Option<CudaContext> {
        CudaContext::new(0).ok()
    }

    fn baseline() {
        reset_memory_stats().expect("no CUDA buffer is live in this test");
        assert_eq!(memory_stats(), MemoryStats::default());
    }

    #[test]
    fn buffer_roundtrip_when_gpu_present() {
        let _guard = accounting_lock();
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
        let _guard = accounting_lock();
        if let Ok(ctx) = CudaContext::new(0) {
            assert!(CudaBuffer::alloc(&ctx, 0).is_err());
        }
    }

    #[test]
    fn byte_tensor_bytes_preserves_bit_patterns() {
        let i8s = Tensor::from_storage(
            Storage::I8(vec![-128, -3, -1, 0, 1, 7, 127]),
            Shape::new(vec![7]).unwrap(),
        )
        .unwrap();
        assert_eq!(
            byte_tensor_bytes(&i8s).unwrap().unwrap(),
            vec![128u8, 253, 255, 0, 1, 7, 127]
        );

        let u8s = Tensor::from_storage(
            Storage::U8(vec![0, 15, 128, 240, 255]),
            Shape::new(vec![5]).unwrap(),
        )
        .unwrap();
        assert_eq!(
            byte_tensor_bytes(&u8s).unwrap().unwrap(),
            vec![0u8, 15, 128, 240, 255]
        );

        // Offset views keep the element range, not the whole storage.
        let view = u8s.slice(0, 1, 4).unwrap();
        assert_eq!(
            byte_tensor_bytes(&view).unwrap().unwrap(),
            vec![15u8, 128, 240]
        );

        let f32s = Tensor::zeros(Shape::new(vec![2]).unwrap(), DType::F32).unwrap();
        assert!(byte_tensor_bytes(&f32s).unwrap().is_none());
    }

    #[test]
    fn integer_tensor_upload_roundtrips_raw_bytes_when_gpu_present() {
        let _guard = accounting_lock();
        let Ok(ctx) = CudaContext::new(0) else {
            return; // documented graceful skip on non-GPU machines
        };
        let codes = Tensor::from_storage(
            Storage::I8(vec![-128, -3, -1, 0, 1, 7, 127]),
            Shape::new(vec![7]).unwrap(),
        )
        .unwrap();
        let buf = CudaBuffer::from_tensor(&ctx, &codes).expect("I8 upload");
        assert_eq!(buf.len_bytes(), 7);
        let mut back = vec![0u8; 7];
        buf.copy_to_host(&mut back).unwrap();
        assert_eq!(back, vec![128u8, 253, 255, 0, 1, 7, 127]);

        let f64s = Tensor::zeros(Shape::new(vec![2]).unwrap(), DType::F64).unwrap();
        assert!(matches!(
            CudaBuffer::from_tensor(&ctx, &f64s),
            Err(Error::UnsupportedDtype { .. })
        ));
    }

    // ---- allocation accounting regressions (Phase 23.2) -------------------

    #[test]
    fn single_allocation_and_drop_are_counted_once() {
        let _guard = accounting_lock();
        let Some(ctx) = ctx_or_skip() else {
            return; // documented graceful skip on non-GPU machines
        };
        baseline();

        let buf = CudaBuffer::alloc(&ctx, 4096).expect("alloc");
        let live = memory_stats();
        assert_eq!(live.live_buffers, 1);
        assert_eq!(live.allocated_bytes, 4096);
        assert_eq!(live.total_allocations, 1);
        assert_eq!(live.total_frees, 0);
        assert_eq!(live.peak_bytes, 4096);
        assert_eq!(live.accounting_errors, 0);

        drop(buf);
        let after = memory_stats();
        assert_eq!(after.live_buffers, 0);
        assert_eq!(after.allocated_bytes, 0);
        assert_eq!(after.total_allocations, 1);
        assert_eq!(after.total_frees, 1);
        assert_eq!(after.peak_bytes, 4096, "peak must not shrink on free");
        assert!(after.is_balanced(), "stats after drop: {after:?}");
    }

    #[test]
    fn multiple_allocations_and_drops_are_counted_once() {
        let _guard = accounting_lock();
        let Some(ctx) = ctx_or_skip() else {
            return;
        };
        baseline();

        let sizes = [16usize, 64, 256, 1024, 4096];
        let bufs: Vec<CudaBuffer> = sizes
            .iter()
            .map(|&b| CudaBuffer::alloc(&ctx, b).expect("alloc"))
            .collect();
        let live = memory_stats();
        assert_eq!(live.live_buffers, sizes.len() as u64);
        assert_eq!(live.allocated_bytes, sizes.iter().sum::<usize>() as u64);
        assert_eq!(live.total_allocations, sizes.len() as u64);
        assert_eq!(live.peak_bytes, sizes.iter().sum::<usize>() as u64);

        drop(bufs);
        let after = memory_stats();
        assert_eq!(after.live_buffers, 0);
        assert_eq!(after.allocated_bytes, 0);
        assert_eq!(after.total_frees, sizes.len() as u64);
        assert!(after.is_balanced(), "stats after drop: {after:?}");
    }

    #[test]
    fn clones_and_views_share_one_allocation() {
        let _guard = accounting_lock();
        let Some(ctx) = ctx_or_skip() else {
            return;
        };
        baseline();

        let buf = CudaBuffer::alloc(&ctx, 4096).expect("alloc");
        let clone = buf.clone();
        let view = buf.sub(1024, 2048).expect("sub view");
        let view_clone = view.clone();

        // Four handles, one `cuMemAlloc`.
        let live = memory_stats();
        assert_eq!(
            live.live_buffers, 1,
            "handles must not each count: {live:?}"
        );
        assert_eq!(live.allocated_bytes, 4096);
        assert_eq!(live.total_allocations, 1);

        // Non-final drops leave the allocation and its counters alone.
        drop(clone);
        drop(view_clone);
        let mid = memory_stats();
        assert_eq!(mid.live_buffers, 1);
        assert_eq!(mid.allocated_bytes, 4096);
        assert_eq!(mid.total_frees, 0, "a handle drop is not a free: {mid:?}");

        drop(view);
        assert_eq!(memory_stats().live_buffers, 1);

        // The final reference releases it exactly once.
        drop(buf);
        let after = memory_stats();
        assert_eq!(after.live_buffers, 0);
        assert_eq!(after.allocated_bytes, 0);
        assert_eq!(after.total_frees, 1);
        assert!(after.is_balanced(), "stats after drop: {after:?}");
    }

    #[test]
    fn failed_allocation_is_not_counted() {
        let _guard = accounting_lock();
        let Some(ctx) = ctx_or_skip() else {
            return;
        };
        baseline();

        // Zero-sized allocations are refused before the driver is called.
        assert!(CudaBuffer::alloc(&ctx, 0).is_err());
        assert_eq!(memory_stats(), MemoryStats::default());

        // A request larger than the device fails in `cuMemAlloc`; nothing
        // may be recorded for it.
        let huge = (ctx.device_info().total_memory as usize)
            .saturating_mul(2)
            .max(1 << 40);
        let err = CudaBuffer::alloc(&ctx, huge).expect_err("oversized allocation must fail");
        assert!(
            matches!(err, Error::OutOfMemory { .. } | Error::Cuda(_)),
            "{err}"
        );
        let after = memory_stats();
        assert_eq!(after.live_buffers, 0);
        assert_eq!(after.allocated_bytes, 0);
        assert_eq!(after.total_allocations, 0);
        assert_eq!(after.accounting_errors, 0);
    }

    #[test]
    fn repeated_allocation_cycles_return_to_zero() {
        let _guard = accounting_lock();
        let Some(ctx) = ctx_or_skip() else {
            return;
        };
        baseline();

        for i in 0..100usize {
            let buf = CudaBuffer::alloc(&ctx, 1024 + i % 7).expect("alloc");
            let sub = buf.sub(0, buf.len_bytes()).expect("view");
            assert_eq!(memory_stats().live_buffers, 1);
            drop(sub);
            drop(buf);
            let stats = memory_stats();
            assert_eq!(stats.live_buffers, 0, "cycle {i}: {stats:?}");
            assert_eq!(stats.allocated_bytes, 0, "cycle {i}: {stats:?}");
        }
        let after = memory_stats();
        assert_eq!(after.total_allocations, 100);
        assert_eq!(after.total_frees, 100);
        assert_eq!(after.accounting_errors, 0);
        assert!(after.is_balanced(), "stats after cycles: {after:?}");
    }

    #[test]
    fn reset_refuses_to_rebase_under_live_buffers() {
        let _guard = accounting_lock();
        let Some(ctx) = ctx_or_skip() else {
            return;
        };
        baseline();

        let buf = CudaBuffer::alloc(&ctx, 128).expect("alloc");
        let err = reset_memory_stats().expect_err("reset under a live buffer must fail");
        assert!(matches!(err, Error::InvalidArgument(_)), "{err}");
        // The refused reset changed nothing.
        assert_eq!(memory_stats().live_buffers, 1);
        assert_eq!(memory_stats().allocated_bytes, 128);

        drop(buf);
        reset_memory_stats().expect("quiescent reset");
        assert_eq!(memory_stats(), MemoryStats::default());
    }

    #[test]
    fn unmatched_free_saturates_instead_of_wrapping() {
        let _guard = accounting_lock();
        baseline();

        // Simulate a free with no recorded allocation: the counters must stay
        // at zero (never 2^64 - n) and the imbalance must be reported.
        record_free(12);
        let stats = memory_stats();
        assert_eq!(stats.allocated_bytes, 0, "underflow wrapped: {stats:?}");
        assert_eq!(stats.live_buffers, 0, "underflow wrapped: {stats:?}");
        assert_eq!(stats.accounting_errors, 1);
        assert!(!stats.is_balanced());

        // A failed driver free is reported the same way.
        record_free_error();
        assert_eq!(memory_stats().accounting_errors, 2);

        baseline();
        assert_eq!(memory_stats(), MemoryStats::default());
    }

    #[test]
    fn accounting_helpers_are_consistent_under_threads() {
        let _guard = accounting_lock();
        baseline();

        let threads: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..500 {
                        record_alloc(64);
                        record_free(64);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().expect("accounting thread");
        }
        let stats = memory_stats();
        assert_eq!(stats.total_allocations, 4000);
        assert_eq!(stats.total_frees, 4000);
        assert_eq!(stats.live_buffers, 0);
        assert_eq!(stats.allocated_bytes, 0);
        assert_eq!(stats.accounting_errors, 0);
        baseline();
    }
}
