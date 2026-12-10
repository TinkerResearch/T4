# Compatibility Matrix

**How to read this page.** T4 distinguishes five levels of support, and a
lower level is never presented as a higher one:

1. **Implemented** — the code exists and compiles.
2. **CPU validated** — exercised by the CPU test suite on this machine.
3. **CUDA compiled** — the CUDA source compiled with `nvcc` (requires the
   `cuda-kernels` feature and a CUDA toolkit).
4. **CUDA runtime validated** — executed on an NVIDIA GPU and compared
   with the CPU reference.
5. **End-to-end training validated** — a real pretrained model was
   fine-tuned and its adapter reloaded.

**v1.0.4 environment:** Linux x86_64, no NVIDIA driver, no GPU, no CUDA
toolkit, Rust 1.94, Python 3.13. Therefore every GPU row is at **CUDA
compiled at best**, and "CUDA compiled" itself was not verified here
because `nvcc` was unavailable. No row claims level 4 or 5 on GPU.

**Maintainer-reported T4 run (v1.0.3):** a Tesla T4 (sm_75, ~15 GiB,
CUDA 13.0) executed the CUDA validation suite, the GPU smoke test and
phases 3, 6, 7, 8 and 23 — 34/34 tests plus the Phase 23 end-to-end
report, with the memory-cleanup check balanced (11,218 allocations and
11,218 frees, zero accounting errors). That result was **not** reproduced
in the v1.0.4 build environment; re-run
`scripts/v104_colab_validation.sh` on the T4 to re-establish it.

## Platforms

| OS | CLI | Studio | Python wheel | CPU engine | CUDA loader | CUDA kernels |
| --- | --- | --- | --- | --- | --- | --- |
| Linux x86_64 | ✅ | ✅ | manylinux | ✅ | ✅ (not exercised without a driver) | compiled only with toolkit |
| macOS arm64/x86_64 | ✅ | ✅ | ✅ | ✅ | ✅ (`libcuda.dylib`) | not tested |
| Windows x86_64 | ✅ | ✅ | win_amd64 | ✅ | ✅ (`nvcuda.dll`) | not tested |

## GPUs

| GPU | Compute capability | FP16 | BF16 | TF32 | INT8 DP4A | Runtime validated |
| --- | --- | --- | --- | --- | --- | --- |
| NVIDIA T4 (Colab Free) | 7.5 | ✅ | ❌ (rejected) | ❌ | ✅ | **not yet** |
| L4 | 8.9 | ✅ | ✅ | ✅ | ✅ | **not yet** |
| A100 | 8.0 | ✅ | ✅ | ✅ | ✅ | **not yet** |
| RTX 30xx/40xx | 8.6/8.9 | ✅ | ✅ | ✅ | ✅ | **not yet** |
| V100 | 7.0 | ✅ | ❌ | ❌ | ✅ | **not yet** |
| H100 | 9.0 | ✅ | ✅ | ✅ | ✅ | **not yet** |

Run `tests/gpu/cuda_validation.rs` on the target GPU to move a row to
"runtime validated". The tests are `#[ignore]`d; a skip is never a pass.

## Architectures and precision

| Family | Config | Weights load | Forward/backward | LoRA/QLoRA | Assistant-only SFT | Export |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-2 | ✅ | ✅ single + sharded | ✅ | ✅ CPU validated | ✅ CPU validated | GGUF + HF |
| Llama | ✅ | ✅ tied/untied | ✅ | ✅ CPU validated | ✅ CPU validated | GGUF + HF |
| Mistral | ✅ | ✅ | ✅ (sliding window as seq limit) | ✅ CPU validated | ✅ CPU validated | GGUF + HF |
| Qwen / Qwen2 | ✅ | ✅ q/k/v biases | ✅ | ✅ CPU validated | ✅ CPU validated | GGUF + HF |
| Qwen3 | ❌ refused | — | — | — | — | — |
| Gemma | ❌ refused | — | — | — | — | — |

## Quantization

| Scheme | CPU validated | CUDA kernel | Runtime validated |
| --- | --- | --- | --- |
| INT8 per-tensor | ✅ | `matmul.cu` (tiled GEMM; INT8 path CPU reference) | not yet |
| INT8 per-channel | ✅ | — | — |
| INT4 group-wise | ✅ | `dequant_nf4.cu` (shared decoder) | not yet |
| NF4 group-wise | ✅ | `dequant_nf4.cu` | not yet |
| NF4 + double quantization | ✅ | `dequant_nf4_dq.cu` | not yet |
| Payload-only training storage | ✅ | `linear_4bit` CPU path; GPU kernel not yet | — |

## Rust and Python

| Component | Version | Status |
| --- | --- | --- |
| Rust (MSRV declared) | 1.94 | CI uses stable |
| Python | >= 3.8 (abi3) | wheel built for cp38-abi3 manylinux_2_34 |
| PyO3 | 0.23 | builds, tests pass |
| CUDA toolkit | 12.x (nvcc) | not present in this environment |

## CELL-3

| Step | Status |
| --- | --- |
| Load config/weights | implemented; not run on the real CELL-3 files |
| Tokenizer + chat template | implemented; depends on the checkpoint's files |
| NF4 + double quant | CPU validated on fixtures |
| LoRA injection + training | CPU validated on fixtures |
| Adapter save/reload/inference | CPU validated on fixtures |
| Real CELL-3 run | **BLOCKED** — the model was not supplied |
