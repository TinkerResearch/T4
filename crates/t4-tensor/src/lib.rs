//! `t4-tensor` — the T4 tensor engine (CPU reference backend).
//!
//! This is T4's *own* tensor implementation: no framework underneath, no
//! PyTorch, no ndarray. It provides
//!
//! * typed [`Storage`] (F64/F32/F16/Bf16/I64/I32/I8/U8),
//! * [`Tensor`] with shapes, strides, views (transpose/permute/slice),
//! * NumPy-style broadcasting elementwise ops,
//! * a cache-blocked CPU matmul plus a naive reference matmul,
//! * reductions (`sum`/`mean`/`max`/`argmax`), numerically stable softmax,
//! * dtype conversion (including hand-written F16/Bf16 round-trips),
//! * transformer primitives in [`nn`]: SiLU, RMSNorm, RoPE, SwiGLU,
//!   causal masking and GQA attention (CPU reference implementations).
//!
//! FP16/BF16 arithmetic currently converts to f64/f32 compute and rounds
//! back on store — correctness first, speed later (Phase 8 kernels).
//!
//! The GPU counterpart lives in `t4-cuda` / `t4-kernels`.

pub mod device;
pub mod matmul;
pub mod nn;
pub mod ops;
pub mod reduce;
pub mod storage;
pub mod tensor;

pub use device::{
    device_backend, device_backend_installed, set_device_backend, AdamwParams, BinaryOp,
    CudaStorage, DeviceBackend, DeviceBuffer, DeviceView, ReduceOp, UnaryOp,
};
pub use storage::Storage;
pub use tensor::Tensor;
