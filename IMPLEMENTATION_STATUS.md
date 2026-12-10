# Implementation status — T4 v1.0.4

Last updated: 2026-12-10.

This is the single honest snapshot of what the repository ships and what it
has actually verified. The phase plan lives in `ROADMAP.md`; user-facing
documentation lives in `docs/src/`.

## Release status

| Area | Status | Evidence |
| --- | --- | --- |
| Rust workspace | ✅ builds | `cargo build --workspace --all-targets` |
| Test suite | ✅ all workspace tests pass, 0 failed, GPU-only ignored | `cargo test --workspace` (ignored = GPU-only suite, never counted as passed) |
| Lints / format | ✅ clean | `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check` |
| CPU supervised QLoRA | ✅ end-to-end | `tests/integration/supervised.rs`, `tests/python_v102.py` |
| Python bindings | ✅ v1.0.2 API preserved | abi3 wheel built + installed; smoke, model API and v1.0.2 workflow scripts pass |
| CLI | ✅ v1.0.2 surface preserved | `t4 demo` → conversational QLoRA → adapter export exercised |
| Desktop app | ✅ v1.0.3 UI/UX | Tauri 2 + Leptos (Rust/WASM); new design system, shell, pages and inspectors; `t4-studio --selftest` |
| CUDA runtime | ⚠️ implemented, T4-validated for v1.0.3, **not re-executed for v1.0.4** | v1.0.3 on a Tesla T4 (sm_75): 34/34 suites + the Phase 23 end-to-end report, maintainer-reported. This build environment has no GPU, so v1.0.4's re-run is the gate in `scripts/v104_colab_validation.sh` |
| Real HF models | ✅ loader path, ⚠️ real-model run | Llama/Mistral/Qwen/GPT-2 load+forward tested on fixtures; no network model downloaded here |
| CELL-3 integration | ⚠️ harness only | `examples/src/bin/cell3_finetune.rs`; the actual CELL-3 weights were not supplied, so no real run is claimed |

## Phases

| Phase | Status | Notes |
| --- | --- | --- |
| 1–13 | ✅ | preserved from v1.0.1; all 494 baseline tests still pass |
| 14. CUDA runtime validation | ⚠️ PARTIAL | driver/context/device/stream/event/memory-tracking/launch-validation implemented and CPU-tested; kernels compile only with `cuda-kernels`; **no GPU was available to execute them**. `tests/gpu/cuda_validation.rs` is `#[ignore]`d and must be run on hardware. |
| 15. Hugging Face compatibility | ✅ CPU-validated | tokenizer_config/special_tokens_map/added_tokens, chat templates (Jinja subset), special-token ids, encode/decode, model loading for GPT-2/Llama/Mistral/Qwen. No live Hub download (offline cache only, by design). |
| 16. Production QLoRA | ✅ CPU-validated | NF4/INT4/DQ quantization, payload-only storage, quantized-linear autograd, adapter-only training, AdamW/8-bit, dropout, save/load/merge. GPU kernels unverified. |
| 17. Training engine | ✅ | supervised loss with ignore index, assistant-only masking, packing with block-diagonal masks, eval, metrics, schedules, clipping, early stopping. |
| 18. Colab reliability | ✅ | atomic checkpoints, integrity manifests, scheduler/RNG/dataset state, corrupt-checkpoint rejection, config-fingerprint resume validation. |
| 19. GPU memory optimization | ⚠️ PARTIAL | payload-only storage + gradient checkpointing + memory reporting implemented; actual VRAM savings unmeasured without a GPU. |
| 20. CELL-3 integration | ⚠️ BLOCKED | workflow and synthetic smoke test implemented; actual CELL-3 model/tokenizer files were not provided, so the real run is not claimed. |
| 21. Benchmarks/compatibility | ⚠️ PARTIAL | CPU benchmarks and compatibility matrix updated; CUDA-vs-CPU and VRAM numbers require hardware. |
| 22. v1.0.3 desktop UI/UX | ✅ | T4 design system, grouped shell, dense tables and inspectors, training instrument, device monitor, log workspace and persistent settings. Frontend built with Trunk and exercised under Xvfb; no GPU. |
| 23. End-to-end GPU training | ⚠️ AWAITING HARDWARE | Device-resident tensors, GPU op backend, fused cross-entropy forward/backward, device AdamW, device LoRA/QLoRA, checkpoint restore and 17 acceptance tests are implemented and compile; CPU suites all pass. Phase 23.1 fixed checkpoint serialization (device tensors are downloaded at the safetensors boundary and every dtype is written bit-exactly instead of through `f64`). Phase 23.2 fixed the two remaining hardware failures: CUDA memory accounting is now mutex-guarded with checked, saturating, never-wrapping counters (`MemoryStats` gained `total_frees`/`accounting_errors`, `reset_memory_stats` refuses a rebase under live buffers, 8 new `t4-cuda` regressions), and the GPU report's workload is sized from optimizer updates instead of batches (3/2/2 floors, full FT 4 updates, LoRA/QLoRA 2 each) with per-mode finiteness/weight-movement/memory-cleanup gates. **No CUDA device or nvcc in this environment**, so the GPU path has not been executed: run `scripts/phase23_colab.sh` (or `notebooks/phase23_gpu_validation.ipynb`) on a Tesla T4 before calling it done. See `docs/phase23-gpu-training.md`. |

## What v1.0.4 changes

Hardening only: no architecture change, no new training feature, no format
change. Everything below is covered by a regression test.

- CLI flags are strict: an unknown flag, a value flag with no value,
  `--bool=true` or a stray positional is an error naming the flag (a typo
  such as `--assistant-only` used to swallow the next argument and train
  with defaults).
- `set_compute_dtype` converts injected LoRA/QLoRA adapters, not only the
  base (an F16 request after `enable_lora` used to break every adapter
  matmul on dtype).
- `compact_quantized_base` is idempotent: the double-quant halves are folded
  into the payload scales exactly once, and `quant_config()` still reports
  `double_quant`.
- `save_lora_adapter` writes the live rank/alpha/targets/dropout, and a
  resume compares `adapter_config.json` against the injected adapters
  (alpha was previously unvalidated because it changes no tensor shape).
- Python `resume_from_checkpoint` refuses a directory that is not the newest
  valid checkpoint, since the trainer would resume a different step.
- `python/pyproject.toml` declares `features = ["extension-module"]`, so the
  documented `maturin build --release` no longer fails the manylinux audit.
- `Tensor::allclose` treats NaN as a mismatch; `blocked_gemm` propagates
  `0 * NaN`/`0 * Inf`; `concat` refuses CUDA inputs instead of silently
  downloading them.
- Training clears the process-wide dropout flag on error paths.

## What v1.0.3 adds

- A T4 design system with shared surface, border, text, accent, state,
  spacing, type, control, radius and transition tokens.
- A grouped, resizable application shell with a command palette, breadcrumb
  top bar, persisted sidebar state and a global status bar.
- Purpose-built Overview, Models, Datasets, Training, Experiments,
  Evaluation, Checkpoints, Device Monitor, Logs, Settings and About pages.
- Contextual inspectors that read real model configs, dataset previews,
  experiment metrics and checkpoint manifests.
- Training configuration for scheduler, warmup, evaluation cadence and
  early stopping, with a live monitor driven by trainer events.
- A new T4 application icon and favicon generated from the supplied mark.
- The v1.0.2 engine, Python API, CLI and serialization formats are unchanged.

## What v1.0.2 adds

- Conversational data pipeline (`t4-data::conversation`) with chat-template
  rendering and `-100` assistant-only labels.
- Attention masks and per-batch position ids; packed conversations cannot
  attend across segment boundaries.
- Activation checkpointing wired into the model, including the frozen-input
  adapter case (`checkpoint_always`).
- LoRA dropout with deterministic, resume-stable masks.
- Payload-only QLoRA storage: the dense dequantized base is replaced by a
  broadcast-zero placeholder; forwards compute from packed 4-bit payloads.
- Atomic checkpoints with `manifest.json` (sizes + FNV-1a checksums),
  scheduler/RNG/dataset state, and validation on resume.
- Training metrics and evaluation.
- Python v1.0.2 API, CLI flags, Studio controls and an updated Colab
  notebook.
- CUDA streams/events, allocation counters and kernel launch validation.

## Known gaps

- **No GPU execution in this environment.** The v1.0.3 build environment
  had no NVIDIA driver, GPU or CUDA toolkit, and neither does this one; the
  maintainers' Tesla T4 run of v1.0.3 (34/34 suites + the Phase 23 report)
  is reported, not reproduced here, so no VRAM/throughput number is claimed
  and the compatibility matrix's GPU rows stay "not yet". Phase 23's
  device-resident training path and acceptance tests are hardware-gated
  (`T4_REQUIRE_GPU=1` turns a skip into a failure): run
  `scripts/v104_colab_validation.sh` on a Tesla T4.
- CELL-3's real weights/tokenizer were not supplied; the integration is a
  harness plus a synthetic smoke test.
- Hugging Face downloads are out of scope by the zero-dependency doctrine:
  populate the local hub cache with `huggingface-cli download` first.
- The distributed backend uses TCP, not NCCL.
- Greedy generation still has no KV cache.
