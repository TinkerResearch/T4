//! `t4-cuda` — T4's CUDA integration layer (NVIDIA Driver API, loaded
//! dynamically).
//!
//! Design decisions:
//!
//! * **Dynamic loading.** The platform driver library (`nvcuda.dll` on
//!   Windows, `libcuda.dylib` on macOS, `libcuda.so.1` on Linux) is opened
//!   at runtime and every driver symbol is resolved with `_v2` fallbacks.
//!   The crate
//!   *builds and runs on machines with no NVIDIA driver and no CUDA
//!   toolkit* — everything then reports a clear, actionable error instead
//!   of crashing or pretending a GPU exists.
//! * **Driver API first.** Device discovery, contexts and memory use the
//!   driver API (no toolkit headers needed). Kernel compilation for the
//!   `t4-kernels` crate uses nvcc/CMake separately (see `kernels/`).
//! * **Honest status.** This layer is *compiled and unit-tested CPU-side*
//!   in the development sandbox used for Phases 1-2; runtime GPU
//!   behavior is exercised by `tests/gpu/gpu_smoke.rs` whenever a GPU is
//!   actually present. See IMPLEMENTATION_STATUS.md.
//!
//! Threading: contexts are bound per call (`cuCtxSetCurrent`), so operations
//! are safe to interleave single-threaded. The types are intentionally not
//! `Send`/`Sync` until the distributed engine (Phase 9) needs that.

pub mod buffer;
pub mod capability;
pub mod context;
pub mod device;
pub mod driver;
pub mod stream;

pub use buffer::{memory_stats, reset_memory_stats, CudaBuffer, MemoryStats, PinnedBuffer};
pub use capability::Capability;
pub use context::CudaContext;
pub use device::{cuda_available, device_count, enumerate_devices, CudaDeviceInfo};
pub use driver::{driver_available, synchronize_current};
pub use stream::{CudaEvent, CudaStream};

/// True when a usable CUDA driver plus at least one device is present.
pub fn is_gpu_available() -> bool {
    cuda_available()
}
