//! CUDA contexts: creation, current-thread binding, memory info.

use std::sync::Arc;

use t4_core::Result;

use crate::capability::Capability;
use crate::device::{enumerate_devices, validate_index, CudaDeviceInfo};
use crate::driver::{check, driver, CUcontext};

pub(crate) struct CtxInner {
    pub(crate) info: CudaDeviceInfo,
    pub(crate) ctx: CUcontext,
}

// A CUDA context handle is process-global, not thread-affine: every
// operation binds it to the calling thread with `cuCtxSetCurrent` before it
// touches device memory. Device memory itself is shared, so buffers can
// cross threads safely as long as each operation re-binds (which every
// `t4-cuda` entry point does).
unsafe impl Send for CtxInner {}
unsafe impl Sync for CtxInner {}

impl Drop for CtxInner {
    fn drop(&mut self) {
        // Best effort: bind then destroy. Driver refuses nothing fatal here.
        unsafe {
            let d = match driver() {
                Ok(d) => d,
                Err(_) => return,
            };
            let _ = (d.cu_ctx_set_current)(self.ctx);
            let _ = (d.cu_ctx_destroy)(self.ctx);
        }
    }
}

/// An owning CUDA context on a specific device.
///
/// All `t4-cuda` operations bind the context to the calling thread first
/// (`cuCtxSetCurrent`), so buffers and copies are self-contained.
#[derive(Clone)]
pub struct CudaContext {
    pub(crate) inner: Arc<CtxInner>,
}

impl CudaContext {
    /// Create a context on device `index` (0 = first GPU).
    ///
    /// Fails with a clear error when no NVIDIA driver is present, when
    /// the index does not exist, or when context creation is denied.
    pub fn new(index: usize) -> Result<CudaContext> {
        let dev = validate_index(index)?;
        let info = enumerate_devices()?
            .into_iter()
            .find(|d| d.index == index)
            .expect("validated index present");
        let d = driver()?;
        let mut ctx: CUcontext = std::ptr::null_mut();
        unsafe { check((d.cu_ctx_create)(&mut ctx, 0, dev))? };
        Ok(CudaContext {
            inner: Arc::new(CtxInner { info, ctx }),
        })
    }

    /// Device metadata for this context.
    pub fn device_info(&self) -> &CudaDeviceInfo {
        &self.inner.info
    }

    /// Compute capability of the underlying device.
    pub fn capability(&self) -> Capability {
        self.inner.info.capability()
    }

    /// Bind this context to the calling thread (internal).
    pub(crate) fn bind(&self) -> Result<()> {
        let d = driver()?;
        unsafe { check((d.cu_ctx_set_current)(self.inner.ctx)) }
    }

    /// Synchronize this context (block until every queued kernel/copy
    /// completes). Async launch errors surface here.
    pub fn synchronize(&self) -> Result<()> {
        self.bind()?;
        crate::driver::synchronize_current()
    }

    /// (free, total) VRAM in bytes on this device.
    pub fn mem_info(&self) -> Result<(u64, u64)> {
        self.bind()?;
        let d = driver()?;
        let (mut free, mut total) = (0usize, 0usize);
        unsafe { check((d.cu_mem_get_info)(&mut free, &mut total))? };
        Ok((free as u64, total as u64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_creation_degrades_gracefully() {
        match CudaContext::new(0) {
            Ok(ctx) => {
                let (free, total) = ctx.mem_info().expect("mem info on GPU machine");
                assert!(free <= total);
            }
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    msg.contains("CUDA driver") || msg.contains("device index"),
                    "unexpected error: {msg}"
                );
            }
        }
    }
}
