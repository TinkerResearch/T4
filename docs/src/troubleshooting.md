# Troubleshooting

## `ImportError: t4's native extension (t4_native) is not built`
Build it: `maturin develop --release` in `python/`, or
`cargo build -p t4-python --release` +
`cp target/release/libt4_native.so python/t4/t4_native.abi3.so`.

## `CUDA error: NVIDIA CUDA driver library not found`
Expected on machines without an NVIDIA driver. The CPU backend is fully
usable; install the driver for GPU features. This error is *by design*
the honest answer — not a crash.

## `NotImplemented: … (Phase N)`
Exactly what it says: that functionality is not implemented yet; the
message names the roadmap phase that delivers it. Nothing silently
no-ops.

## `the `cuda-kernels` feature requires nvcc`
Install the CUDA toolkit, or set `CUDA_HOME`/`CUDA_PATH`, or drop the
feature to build CPU-only. The build refuses to fake kernel support.

## `dtype mismatch: expected f32, got bf16 (…)`
Mixed-dtype arithmetic is rejected on purpose — call `to_dtype`
explicitly so precision changes are visible in your code.

## `shape dims must be >= 1`
T4 0.1 does not model empty tensors; zero-sized shapes are rejected up
front (documented in t4-core).

## Tests on a GPU-less machine show "GPU SMOKE: SKIP"
Correct behavior: the smoke test prints the reason and exits 0. GPU
results are only reported when they actually ran.

## Bit-exact expectations
`Tensor::rand(seed)` and training runs are deterministic (xorshift64*);
if you need different data, change the seed — never the code.
