# Architecture Overview

See the repository's `ARCHITECTURE.md` for the full document (crate
graph, design decisions, training-step data flow). Summary:

- **t4-core** — vocabulary: Device, DType, hand-written F16/BF16, Shape +
  broadcasting rules, the error taxonomy.
- **t4-tensor** — immutable Arc-shared tensors, views, blocked matmul,
  reductions, softmax; the CPU reference backend; Phase 8: the flash
  attention family + one-pass fused kernels (the composites stay the
  oracles).
- **t4-autograd** — Var nodes with backward closures; reverse-mode
  backward with accumulation; Phase 8: recompute-in-backward
  checkpointing and the flash-attention node; single-threaded by
  design until Phase 9.
- **t4-cuda** — runtime driver loading via `libloading`; capability gating; buffers, pinned
  memory.
- **t4-kernels** — CUDA C++ kernel registry + nvcc/CMake build.
- **t4-memory** — pools, stats, peak/fragmentation metrics.
- **t4-quant** — the quantization engine (INT8 per-tensor/per-channel,
  group-wise INT4/NF4, `matmul_i8`, `linear_4bit`; Phase 8: double
  quantization — the group scales quantized to INT8 + one
  scale-of-scales, `linear_4bit_dq`).
- **t4-optim / t4-trainer / t4-models / t4-data / t4-distributed /
  t4-export** — engines (AdamW + 8-bit AdamW, the training loop incl.
  QLoRA mode, models + LoRA/QLoRA, the JSONL pipeline, honest
  single-process stubs, safetensors I/O).
- **t4-python** — abi3 PyO3 extension `t4_native` behind `python/t4`.
