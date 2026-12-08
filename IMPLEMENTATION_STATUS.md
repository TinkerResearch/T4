# Implementation status — T4 v1.0.1

Last updated: 2026-12-08.

This file is the single, honest snapshot of what the repository ships and
what it has actually verified. The detailed phase plan and acceptance
criteria live in `ROADMAP.md`; user-facing documentation lives in
`docs/src/`.

## Release status

| Area | Status | Evidence |
| --- | --- | --- |
| Rust workspace | ✅ builds | `cargo build --workspace --all-targets` |
| Test suite | ✅ 494 passed, 0 failed | `cargo test --workspace` |
| Lints / format | ✅ clean | `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check` |
| CLI | ✅ v1.0.1 | `t4 --version`; `t4 demo` → `train` → `export` exercised end to end |
| Desktop app | ✅ v1.0.1 | `t4-studio --selftest` (demo checkpoint → LoRA → GGUF) and offscreen UI render tests |
| Python bindings | ✅ builds | maturin abi3 wheel path; smoke tests in CI |
| Linux | ✅ | installer, `.desktop` entry, CPU and optional CUDA driver loading |
| macOS | ✅ | installer, `.app` bundle, CPU and optional CUDA driver loading |
| Windows | ✅ | PowerShell installer, Start Menu shortcut, CPU and optional `nvcuda.dll` loading |
| CUDA kernel runtime | ⚠️ not verified | no GPU was available; CPU-side gating and driver-missing paths are tested |

## Phases

| Phase | Status | Notes |
| --- | --- | --- |
| 1. Foundation | ✅ | workspace, devices, CPU storage, CUDA init/allocation, bindings |
| 2. Tensor + autograd | ✅ | ops, matmul, reverse-mode autodiff, gradient checks |
| 3. Transformer engine | ✅ | RMSNorm, RoPE, SwiGLU, GQA attention; CPU reference fully differentiated |
| 4. Model loading | ✅ | safetensors, HF config/name mapping (GPT-2, Llama, Mistral, Qwen2), ByteLevel BPE |
| 5. Training | ✅ | AdamW, schedules, JSONL pipeline, accumulation, clipping, checkpoints, auto-recovery |
| 6. LoRA | ✅ | injection, frozen base, PEFT-style adapter save/load, merge with weight-equivalence checks |
| 7. QLoRA | ✅ | INT8/INT4/NF4 quantisation, 8-bit AdamW, quantised matmul, adapter save/load/merge |
| 8. GPU optimisation | ✅ code / ⚠️ runtime | flash attention, fused kernels, activation checkpointing, double quantisation |
| 9. Distributed | ✅ CPU | TCP ring all-reduce, sharded checkpoints, bit-identical replicas |
| 10. RL + multimodal | ✅ | reward model, DPO, GRPO, PPO, ViT-style vision tower |
| 11. Ecosystem | ✅ | CLI, Python API, GGUF, HF export, offline hub cache, docs |
| 12. v1.0 release | ✅ | clippy/CI gates, memory audit, packaging, benchmarks |
| 13. v1.0.1 desktop | ✅ | T4 Studio, `t4 demo`, cross-platform installers, CI matrix |

## Desktop app

`crates/t4-studio` is a native `eframe`/`egui` application with four
pages:

- **Overview** — checkpoint/dataset inspection, environment and quick start.
- **Fine-tune** — LoRA, QLoRA and full fine-tuning with live loss,
  throughput, logs, stop/reset, and optional export after training.
- **Export** — merge an adapter and write GGUF or a Hugging Face
  safetensors directory.
- **Settings** — persisted defaults.

It never blocks the UI thread: training and export run on worker threads
and report through channels. Settings are stored in the platform config
directory. The app works without a GPU and falls back to the CPU engine.

## Installers

- `scripts/install.sh` — Linux and macOS. Installs `t4` and
  `t4-studio`, a `.desktop` entry and SVG icon on Linux, or a minimal
  `.app` bundle on macOS. Supports `--prefix`, `--no-studio`,
  `--python`, `--uninstall`, `--purge`.
- `scripts/install.ps1` — Windows. Installs under
  `%LOCALAPPDATA%\T4`, adds the user PATH entry and a Start Menu
  shortcut. Supports `-NoStudio`, `-NoPath`, `-NoShortcut`, `-Python`,
  `-Uninstall`, `-Purge`.

Both scripts build from source with the locked dependency set.

## Known gaps

- CUDA kernels have not been executed on NVIDIA hardware in this
  release. The capability logic, loader error paths and CPU fallback are
  tested; the GPU compatibility matrix remains marked "not yet".
- The Studio loads local checkpoints only. It does not download from the
  Hugging Face Hub; use `huggingface-cli download` first.
- Greedy generation has no KV cache yet; long generations re-run the
  full forward pass.
- The distributed backend uses TCP, not NCCL.
- The PyPI upload requires credentials and is not part of the build.
