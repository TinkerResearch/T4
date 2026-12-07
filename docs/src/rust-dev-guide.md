# Rust Development Guide

## Workspace

13 crates; `cargo test --workspace` runs everything (122 tests at time
of writing). Dependency hygiene: thiserror/serde/pyo3 are the only
external crates; everything else is hand-rolled on purpose.

## Conventions

- `t4_core::Result` everywhere; errors are values, never swallowed.
- Tensors are immutable — ops return new tensors; only `Var::set_data`
  mutates (leaves, optimizer updates).
- Every numerical path has a naive reference + comparison test
  (`matmul` vs `matmul_naive` is the template).
- Autograd ops get central-difference gradient checks.
- Determinism is a feature: `Tensor::rand(seed)` is xorshift64*; training
  tests assert bit-identical reruns.

## Adding an op (tensor + autograd)

1. Forward in `t4-tensor/src/ops.rs` (or a new module) with guards
   (dtype, shape, device).
2. Unit tests with hand-computed values + a broadcast case.
3. Autograd twin in `t4-autograd/src/ops.rs`: capture owned `Var`
   clones/data clones, backward closure returns parent-shaped grads
   (`unbroadcast` for broadcast ops).
4. Gradient check via `check_grad` in the tests module.
5. Python exposure (if user-facing) in `crates/t4-python/src/lib.rs`.

## CUDA work

- Driver-API layer: `t4-cuda` (dlopen; see its module docs for the symbol
  fallback pattern).
- Kernels: add `.cu` with `extern "C"` launchers under `kernels/<area>/`,
  register a `KernelSpec` in `t4-kernels`, extend the FFI wrapper
  (feature-gated), and add a GPU test under `tests/gpu/` that skips with
  a reason when no driver exists.

## Testing layout

- Unit: `#[cfg(test)]` in each crate (the Rust convention).
- Integration: `tests/integration/*.rs` via the `t4-testsuite` package.
- GPU: `tests/gpu/gpu_smoke.rs` (skips honestly without a driver).
- Python: `tests/python_smoke.py`.

## Formatting & lints

`cargo fmt` before committing; keep new code clippy-clean.
