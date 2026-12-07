# Contributing to T4

## Ground rules

1. **No fake implementations.** A stub must raise
   `Error::NotImplemented` (or `NotImplementedError` on the Python side)
   with the roadmap phase that will deliver it. No silent no-ops.
2. **Every claim stays verifiable:** performance numbers come from the
   `t4-bench` harness, correctness claims from `cargo test`.
3. **No new mandatory dependencies** without discussion — the framework
   is deliberately dependency-light (thiserror, serde, pyo3 only today).
4. **CPU-only development must keep working**: GPU-only code goes behind
   the `cuda` / `cuda-kernels` features.

## Building and testing

```bash
cargo build                 # whole workspace, CPU-only
cargo test --workspace      # full suite (358 tests at time of writing)
cargo run -p t4-examples --bin tensor_basics
cargo run -p t4-examples --bin autograd_mlp
cargo run -p t4-examples --bin transformer_block
cargo run -p t4-examples --bin cuda_probe

cargo run -p t4-bench --release        # benchmarks; -- --json for JSON

cargo fmt                   # please format before PRs
cargo clippy                # keep new code warning-free
```

## Python extension

```bash
# With maturin (from python/, inside a virtualenv):
pip install maturin
maturin develop --release --features extension-module

# Without maturin:
cargo build -p t4-python --release
cp target/release/libt4_native.so python/t4/t4_native.abi3.so
PYTHONPATH=python python3 tests/python_smoke.py
```

The extension is abi3 (Python >= 3.8) — one .so for all CPython versions
of the same major.

## CUDA development (needs the NVIDIA toolkit)

```bash
# Kernel library (nvcc via CUDA_HOME, /usr/local/cuda or PATH):
cargo build -p t4-kernels --features cuda-kernels
# Architecture selection (defaults to sm_75):
T4_CUDA_ARCH=sm_80 cargo build -p t4-kernels --features cuda-kernels

# Or via the standalone CMake project:
cmake -S kernels -B build/kernels -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/kernels

# Memory engine GPU pool:
cargo build -p t4-memory --features cuda
```

Without a GPU / driver, `t4-cuda` still builds and its tests assert the
**documented** error messages; `tests/gpu/gpu_smoke.rs` skips with the
reason printed. Never mark GPU code "tested" unless it ran on GPU
hardware — IMPLEMENTATION_STATUS.md tracks exactly that.

## Conventions

* Rust edition 2021, MSRV 1.75; errors always through `t4_core::Result`.
* Tensors immutable; new ops return new tensors (see ARCHITECTURE.md).
* Numeric kernels get a naive CPU reference + a test comparing against it
  (see `matmul` vs `matmul_naive`).
* New dtypes/ops need: unit tests, autograd support with gradient checks,
  and documentation of precision semantics.
* Doc comments on public APIs; module-level docs explaining design
  decisions (the existing crates set the bar).
