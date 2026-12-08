# Implementation status — T4 v1.0.2

Last updated: 2026-12-08.

This is the single honest snapshot of what the repository ships and what it
has actually verified. The phase plan lives in `ROADMAP.md`; user-facing
documentation lives in `docs/src/`.

## Release status

| Area | Status | Evidence |
| --- | --- | --- |
| Rust workspace | ✅ builds | `cargo build --workspace --all-targets` |
| Test suite | ✅ 516 passed, 0 failed, 10 ignored | `cargo test --workspace` (ignored = GPU-only suite, never counted as passed) |
| Lints / format | ✅ clean | `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check` |
| CPU supervised QLoRA | ✅ end-to-end | `tests/integration/supervised.rs`, `tests/python_v102.py` |
| Python bindings | ✅ v1.0.2 | abi3 wheel built + installed; smoke, model API and v1.0.2 workflow scripts pass |
| CLI | ✅ v1.0.2 | `t4 demo` → conversational QLoRA → adapter export exercised |
| Desktop app | ✅ v1.0.2 | Tauri 2 + Leptos (Rust/WASM); `t4-studio --selftest` |
| CUDA runtime | ⚠️ implemented, **not executed** | streams/events, memory tracking, launch validation, GPU suite compile; no GPU/driver in this environment |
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

- **No GPU execution.** No NVIDIA driver, GPU or CUDA toolkit was present.
  CUDA kernels were not run, no VRAM/throughput number is claimed, and the
  compatibility matrix's GPU rows remain "not yet". The GPU suite is
  hardware-gated and ignored by default.
- CELL-3's real weights/tokenizer were not supplied; the integration is a
  harness plus a synthetic smoke test.
- Hugging Face downloads are out of scope by the zero-dependency doctrine:
  populate the local hub cache with `huggingface-cli download` first.
- The distributed backend uses TCP, not NCCL.
- Greedy generation still has no KV cache.
