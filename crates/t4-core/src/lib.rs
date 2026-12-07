//! `t4-core` — foundational types shared by every T4 crate.
//!
//! This crate deliberately has (almost) no dependencies: it defines the
//! vocabulary of the framework —
//!
//! * [`Device`] — where data lives (CPU today, CUDA GPUs through the
//!   `t4-cuda` crate),
//! * [`DType`] — element types (FP32/FP16/BF16/FP64 and integers),
//! * [`F16`] / [`Bf16`] — hand-written IEEE 754 half / bfloat16 formats
//!   with correct round-to-nearest-even conversions,
//! * [`Shape`] and the broadcasting rules used by the tensor engine,
//! * [`Error`] / [`Result`] — the unified error type across T4.
//!
//! Nothing in here allocates GPU memory or depends on CUDA.

pub mod device;
pub mod dtype;
pub mod error;
pub mod scalar;
pub mod shape;

pub use device::Device;
pub use dtype::DType;
pub use error::{Error, Result};
pub use scalar::{Bf16, F16};
pub use shape::{bcast_strides, broadcast_shapes, Shape};

/// Version of the T4 framework (matches the workspace version).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
