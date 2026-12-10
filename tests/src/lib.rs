//! Shared helpers for the T4 integration tests.
//!
//! Test layout (mirrors the repository structure the project brief asks
//! for):
//! * `tests/unit` — unit tests live inside each crate's `#[cfg(test)]`
//!   modules (this is the Rust convention; see crates/*/src/*.rs).
//! * `tests/integration` — cross-crate behavior: the tensor engine, the
//!   autograd engine, and a real end-to-end training run.
//! * `tests/gpu` — GPU tests that skip (with an explicit reason) when no
//!   NVIDIA driver is present.

pub mod gpu;
pub mod mlp;
