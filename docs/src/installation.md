# Installation

## Prerequisites

- Rust 1.75+ (rustup recommended). No GPU or CUDA needed for the
  CPU-only build.
- Python 3.8+ only for the Python bindings (abi3 extension).

## Rust library

The crates are workspace-internal for now; git-dependency usage works
after the first publish (Phase 11). In-repo: add the crates as path
dependencies, e.g.:

```toml
[dependencies]
t4-tensor = { path = "../T4/crates/t4-tensor" }
t4-autograd = { path = "../T4/crates/t4-autograd" }
```

## Python package

```bash
pip install maturin
cd python
maturin develop --release --features extension-module   # in a virtualenv
# or build a wheel (the release artifact is built exactly this way):
maturin build --release -i python3 --features extension-module
# -> target/wheels/t4-1.0.0-cp38-abi3-*.whl
```

The `extension-module` feature is the standard PyO3 packaging split:
the wheel's cdylib must not link libpython, while `cargo test
-p t4-python` (without the feature) links it normally.

Manual (no maturin):

```bash
cargo build -p t4-python --release
cp target/release/libt4_native.so python/t4/t4_native.abi3.so
PYTHONPATH=python python3 -c "import t4; print(t4.device_info())"
```

## Optional CUDA components

- `t4-memory` device pool: `--features cuda`
- `t4-kernels` CUDA kernels: `--features cuda-kernels` (requires nvcc;
  set `T4_CUDA_ARCH`, default sm_75)
- PyPI/Conda publication is Phase 11.
