//! CUDA streams and events (v1.0.2).
//!
//! Phase 14 requires more than a default stream: overlapping copies,
//! measured kernel time and explicit synchronization. `CudaStream` owns a
//! driver stream on a context; `CudaEvent` is a timed marker. Both are
//! RAII and degrade to the same clear `Error::Cuda` as the rest of the
//! layer when no driver is present.

use std::sync::Arc;

use t4_core::Result;

use crate::context::CudaContext;
use crate::driver::{check, driver, CUevent, CUstream};

/// An owned CUDA stream.
pub struct CudaStream {
    ctx: Arc<crate::context::CtxInner>,
    stream: CUstream,
}

impl CudaStream {
    /// Create a stream on `ctx` (blocking sync flag).
    pub fn new(ctx: &CudaContext) -> Result<CudaStream> {
        ctx.bind()?;
        let d = driver()?;
        let mut stream: CUstream = std::ptr::null_mut();
        unsafe { check((d.cu_stream_create)(&mut stream, 0x01))? }; // CU_STREAM_NON_BLOCKING
        Ok(CudaStream {
            ctx: Arc::clone(&ctx.inner),
            stream,
        })
    }

    /// The raw stream handle (for kernel launches).
    pub fn handle(&self) -> CUstream {
        self.stream
    }

    /// Bind the owning context and synchronize this stream.
    pub fn synchronize(&self) -> Result<()> {
        let d = driver()?;
        unsafe {
            check((d.cu_ctx_set_current)(self.ctx.ctx))?;
            check((d.cu_stream_synchronize)(self.stream))
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                let _ = (d.cu_ctx_set_current)(self.ctx.ctx);
                let _ = (d.cu_stream_destroy)(self.stream);
            }
        }
    }
}

/// A CUDA event (timing / synchronization marker).
pub struct CudaEvent {
    event: CUevent,
}

impl CudaEvent {
    /// Create an event with timing enabled.
    pub fn new(ctx: &CudaContext) -> Result<CudaEvent> {
        ctx.bind()?;
        let d = driver()?;
        let mut event: CUevent = std::ptr::null_mut();
        // CU_EVENT_DEFAULT = 0 (timing enabled).
        unsafe { check((d.cu_event_create)(&mut event, 0))? };
        Ok(CudaEvent { event })
    }

    /// Record the event at the current point of `stream`.
    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        stream.synchronize().ok();
        let d = driver()?;
        unsafe { check((d.cu_event_record)(self.event, stream.handle())) }
    }

    /// Block until the event completes.
    pub fn synchronize(&self) -> Result<()> {
        let d = driver()?;
        unsafe { check((d.cu_event_synchronize)(self.event)) }
    }

    /// Milliseconds from `self` (earlier) to `later`.
    pub fn elapsed_ms(&self, later: &CudaEvent) -> Result<f32> {
        let d = driver()?;
        let mut ms = 0.0f32;
        unsafe { check((d.cu_event_elapsed_time)(&mut ms, self.event, later.event))? };
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                let _ = (d.cu_event_destroy)(self.event);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_and_event_when_gpu_present() {
        let ctx = match CudaContext::new(0) {
            Ok(c) => c,
            Err(_) => return, // no GPU: documented graceful skip
        };
        let stream = CudaStream::new(&ctx).unwrap();
        stream.synchronize().unwrap();
        let start = CudaEvent::new(&ctx).unwrap();
        let end = CudaEvent::new(&ctx).unwrap();
        start.record(&stream).unwrap();
        end.record(&stream).unwrap();
        end.synchronize().unwrap();
        let ms = start.elapsed_ms(&end).unwrap();
        assert!(ms >= 0.0);
    }
}
