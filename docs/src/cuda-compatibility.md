# CUDA Compatibility Guide

T4 does not assume all GPUs are equal. The rules enforced in code
(`t4-cuda::Capability`):

| Feature | Minimum SM | Notes |
| --- | --- | --- |
| FP16 storage | any (compute capable) | conversion always works |
| FP16 arithmetic | sm_53 (Pascal) | |
| INT8 DP4A | sm_61 (Pascal) | |
| BF16 arithmetic | sm_80 (Ampere) | T4/V100/GTX cannot — enforced |
| TF32 tensor cores | sm_80 | |
| Flash-Attention style (bf16) | sm_80 | |
| Hopper features (TMA/WGMMA) | sm_90 | future fast paths |

Colab-relevant consequences:

- **Colab T4 (sm_75)**: fp16 and int8 fine; **bf16 must not be used** —
  T4's capability check rejects it with an explicit error instead of
  silently producing garbage. QLoRA on T4 therefore uses fp16 storage.
- **Colab L4 (sm_89)**, **A100 (sm_80)**: bf16, TF32, flash-attention OK.
- **H100 (sm_90)**: all of the above + Hopper fast paths (future kernels).

## Driver/toolkit requirements

- `t4-cuda` needs the **driver** only (dlopen of `libcuda.so.1`) — no
  nvcc, no headers. No driver present? Every GPU call returns the
  documented error and the CPU backend keeps working.
- `t4-kernels --features cuda-kernels` needs the **toolkit** (nvcc) at
  build time; architecture via `T4_CUDA_ARCH` (default sm_75 to match
  the Colab T4 target).

## Graceful degradation contract

1. No driver → explicit `Cuda("NVIDIA CUDA driver library not found…")`
   error; `cuda_available()` returns False.
2. Bad device index → explicit range error.
3. OOM → `OutOfMemory` with requested + available bytes.
4. Unsupported precision on a detected GPU → capability error naming the
   required SM.
5. Kernels compiled without the feature → `NotImplemented` naming the
   rebuild command.

All five paths are unit-tested (CPU-side) in `t4-cuda`.
