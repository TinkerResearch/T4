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

## v1.0.2 — Common failures

- **`no assistant tokens survive truncation`** — the conversation is longer
  than `max_seq_length` and truncation removed the assistant turn. Raise
  the length, shorten earlier turns, or drop the sample.
- **`assistant_only_loss requires batches with labels`** — the text-only
  data path has no labels. Use a conversational dataset or set
  `assistant_only_loss=false`.
- **`non-finite gradient norm`** — the loss became NaN/Inf. Check labels
  (a fully ignored batch), learning rate, and quantization error; the
  trainer refuses to step rather than corrupt weights.
- **`resume configuration differs from the checkpoint`** — mode, batch
  size, accumulation, LR/schedule, optimizer, masking or sequence length
  changed. Start a new output directory or restore the original config.
- **`checkpoint ... is corrupt`** — a file's size/checksum disagrees with
  `manifest.json` (interrupted write). Delete that checkpoint; the trainer
  resumes from the newest valid one.
- **`payload-only QLoRA storage` on export/merge** — call
  `expand_quantized_base(&mut model)` first (the Python API does this for
  `save_pretrained` through a clear error rather than writing zeros).

