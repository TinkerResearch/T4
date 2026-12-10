## 1.0.4 (2026-12-10)

The hardening release. No architecture changes, no new training features:
the v1.0.3 engine, CLI surface, Python API and checkpoint formats are
preserved. This release fixes the correctness and usability defects found
in a full audit of the CPU path, the checkpoint path and the packaging,
and adds the regression tests that pin each one.

**GPU status:** the maintainers' Tesla T4 (sm_75) run of v1.0.3 passed
34/34 suites plus the Phase 23 end-to-end report. This release's build
environment has **no NVIDIA GPU**, so the CUDA suites were not re-executed
here; `scripts/v104_colab_validation.sh` runs every CPU gate and then
`scripts/phase23_colab.sh` on the T4. Nothing in this release touches the
CUDA kernels, the device backend or the launch configuration.

### Fixed

- **CLI flag parsing is strict** (`crates/t4-cli/src/flags.rs`). An unknown
  flag used to be treated as a value flag: `--assistant-only` (the real
  name is `--assistant-only-loss`) consumed `--epochs` as its value and the
  run continued with three epochs and no assistant-only masking — a silent
  misconfiguration. Unknown flags, a value flag with no value (or followed
  by another `--flag`), `--bool=true`, and stray positional arguments are
  now hard errors that name the flag and point at `t4 <command> --help`.
  Every subcommand declares its exact flag set, and `t4 <command> --help`
  prints the usage instead of failing.
- **`Flags::req` error text** no longer renders as `see t4  --help`.
- **`CausalLM::set_compute_dtype` converts injected adapters too**
  (`t4-models`). Requesting `float16` after `enable_lora` left `A`/`B` in
  F32, so every adapter matmul failed its dtype check. Adapters now follow
  the base, with a regression test.
- **`compact_quantized_base` is idempotent and keeps double-quant metadata**
  (`t4-models::qlora`). Folding the DQ halves into the payload scales was
  unconditional, so a second compaction — or a compact → expand → compact
  round trip — multiplied the scales twice and decoded the base to the
  wrong weights. The fold now happens once per block
  (`qlora_dq_folded`), `quant_config()` still reports `double_quant: true`,
  and `quantized_weights_dq()` omits already-folded blocks.
- **`save_lora_adapter` writes the live adapter configuration**
  (`t4-models::lora`): rank from `A`, alpha from `scale * rank`, the real
  target list and the real dropout, via the new `lora_config()`. The old
  summary assumed the first block carries adapters and hard-coded
  `dropout: 0.0`.
- **Resume validates `adapter_config.json`** (`t4-trainer`). Adapter
  shapes cannot catch an alpha change (alpha only rescales the forward), so
  a resume with the same rank but a different alpha used to continue
  silently on a different function. Rank, alpha and targets are now
  compared, and the quantization mismatch error reports `double_quant`.
- **Python `resume_from_checkpoint` refuses a stale directory**
  (`t4-python`). The trainer always resumes the newest valid
  `checkpoint-<step>` under the run directory, so passing an older one
  resumed a different step than requested. The call now fails and names the
  directory that would be used.
- **Python packaging builds as documented** (`python/pyproject.toml`).
  `maturin build --release` failed maturin's manylinux audit ("Your library
  links libpython") because the `extension-module` feature was only ever
  passed on the command line; it is now declared in `[tool.maturin]`, so
  the README, CONTRIBUTING and installation commands work verbatim.
  `cargo test -p t4-python` still links Python normally.
- **Python `enable_qlora(dropout=...)`** exposes the adapter dropout that
  the QLoRA injection already supported (and validates it like
  `enable_lora`).
- **`Tensor::allclose` / `broadcast_allclose` treat NaN as a mismatch**
  (`t4-tensor`). `NaN - y` is NaN and `NaN > tol` is false, so NaN compared
  "close" to any value. NumPy's default (`equal_nan=False`) is the
  reference; infinities still compare exactly.
- **`blocked_gemm` propagates non-finite products** (`t4-tensor::matmul`).
  The `if av == 0 { continue }` fast path skipped `0 * NaN` and
  `0 * Inf`, so a zero weight row could hide a non-finite activation and
  disagree with the naive reference and the CUDA kernels.
- **`concat` refuses CUDA inputs** (`t4-tensor::ops`) instead of silently
  downloading them and returning a host tensor inside a device graph. The
  op is a host-side reference path (rope and VLM are the only callers and
  both are CPU paths); the error says to move the inputs to the host first.
- **The fused host-reference primitives refuse device inputs**
  (`t4-autograd::nn`: `flash_attention`, `swiglu_fused`,
  `rmsnorm_residual`, `lora_linear_fused`). They call the host math in
  `t4_tensor::nn`, so a CUDA tensor used to produce a host result inside a
  device graph. They now return `UnsupportedDevice`; the model's device
  path composes device-aware primitives (`rms_norm`, `rope`, `attention`,
  `softmax`, `swiglu`) and is unchanged.
- **Training cannot leave dropout enabled on an error path**
  (`t4-trainer`). A failed micro-batch returned with the process-wide
  dropout flag still set; a `DropoutScope` guard now clears it on every
  exit, including `?`.
- **Demo chat template** (`t4_models::demo`) no longer pads role prefixes
  with runs of spaces.

### Added

- `scripts/v104_colab_validation.sh`: one command that runs the CPU gates
  (fmt, check, the full test suite), the CLI end-to-end gates (demo → LoRA →
  QLoRA + double quant → checkpoint resume → GGUF export, plus the strict
  flag refusal), the Python gates (wheel build, install, four binding
  suites) and, when a GPU is present, `scripts/phase23_colab.sh`. It writes
  `v104_validation_report.json` with per-gate status and exits non-zero on
  any failure. `T4_REQUIRE_GPU=1` turns the GPU skip into a failure.
- `LoraConfig`-equivalent introspection: `t4_models::lora::lora_config()`.
- `TransformerBlock`/`GptBlock::qlora_dq_folded`.
- Regression tests: strict flag parsing (6), CLI unknown-flag refusal,
  compute-dtype adapters, compact idempotence + DQ metadata, adapter-config
  mismatch on resume, NaN `allclose`, non-finite `blocked_gemm` products,
  CUDA `concat` refusal.

### Changed

- Workspace, Python package and `t4.__version__` are **1.0.4**.
- `docs/src/cli.md`, `docs/src/python-api.md`, `docs/src/training.md` and
  the troubleshooting guide document the strict flags, the accepted
  `Trainer` config keys and the resume validation rules.

## Unreleased — Phase 23 (end-to-end GPU training)

Device-resident training: tensors can now live on CUDA, and the model,
loss, optimizer and trainer follow them. CPU behaviour is unchanged and
remains the reference implementation. **CUDA execution is not yet
validated on hardware in this environment** — `scripts/phase23_colab.sh`
and `notebooks/phase23_gpu_validation.ipynb` are the gate.

### Fixed — Phase 23.2

- `t4-cuda`: CUDA allocation accounting can no longer underflow.
  `reset_memory_stats()` refuses to rebase while buffers are live (that
  rebase is what wrapped the counters under the parallel
  `cuda_validation` suite: `allocated_bytes: 18446744073709551604`), the
  counters live behind one mutex so a snapshot is always consistent, every
  update is checked (`checked_add` for allocation, saturating subtraction
  plus `accounting_errors` for a free that does not balance, never a silent
  wrap), and `MemoryStats` gained `total_frees`, `accounting_errors` and
  `is_balanced()`. `CudaBuffer` is `Clone`/`Debug`; a clone shares the one
  `cuMemAlloc` allocation. The `cuda_validation` suite serializes itself so
  `cargo test -- --ignored` is safe without `--test-threads=1`.
- `t4-examples`: the Phase 23 GPU report sizes its workload from required
  optimizer updates instead of batches. With `gradient_accumulation = 2`,
  the old 3/2/2 batch counts produced 2/1/1 updates; the report now feeds
  `required_steps * gradient_accumulation` batches (full FT 7 → 4 updates,
  LoRA/QLoRA 4 → 2 each), keeps the 3/2/2 floors, and gates every mode on
  finite losses and gradients, moved weights, `micro_batches == batches`,
  `global_step == optimizer_steps`, and device memory returning to its
  baseline with `accounting_errors == 0` after cleanup. The plan is mirrored
  on the CPU reference path by `tests/integration/phase23_workload.rs`
  (4/2/2 updates, finite losses, weights moved).
- `scripts/phase23_colab.sh`: `cuda_validation` runs with
  `--test-threads=1`, and a new `verify_report` step re-reads the JSON and
  fails the run unless `status == "pass"`, every mode met its optimizer
  floor and the memory-after-cleanup block is clean.

### Added

- `t4-tensor::device`: `DeviceBackend` trait (binary/unary/copy/reduce/
  matmul/softmax/rope/tile/gather/scatter/cross-entropy/dropout/adamw),
  `DeviceBuffer`, `DeviceView`, `CudaStorage`; `Storage::Cuda`; device-aware
  `Tensor` constructors, `to_device`, `device()`, `DeviceMismatch` errors.
- `t4-kernels`: CUDA backend (`gpu::GpuBackend`, `install_gpu_backend`) and
  nine new kernels — strided elementwise (broadcast binary + unary + copy),
  deterministic dropout mask, axis/global reductions, row gather/scatter
  (embedding), tiled-axis expansion (GQA), arbitrary/negative-position RoPE,
  and fused cross-entropy forward + backward.
- `t4-autograd`: device paths for `cross_entropy_last{,_masked}`, `dropout`
  and `clip_grad_norm`.
- `t4-optim`: fused device AdamW with device-resident moments; `AdamW8Bit`
  reports a clear `NotImplemented` on CUDA.
- `t4-models`: `CausalLM::to_device` / `CausalLM::device`; device embedding
  and arbitrary-position RoPE; attention masks uploaded explicitly.
- `t4-trainer`: checkpoint restore keeps parameters on their device.
- `tests/gpu/gpu_phase23.rs` (10 tests), `examples/src/bin/phase23_gpu_report.rs`,
  `scripts/phase23_colab.sh`, `notebooks/phase23_gpu_validation.ipynb`,
  `docs/phase23-gpu-training.md`.

### Changed

- `t4-cuda`: `CudaContext`/`CudaBuffer` are `Send + Sync` (contexts re-bound
  per operation); buffers are views over refcounted allocations
  (`CudaBuffer::sub`, `copy_from_device`), and the driver table gained
  `cuMemcpyDtoD`.

### Fixed after the v1.0.4 tag

- **The desktop bundles carry the release version**
  (`crates/t4-studio/tauri.conf.json`). Tauri cannot read the
  workspace-inherited `version.workspace = true`, so the bundle version is a
  literal, and it still said `1.0.3`: the v1.0.4 release attached
  `T4.Studio_1.0.3_*` bundles next to a 1.0.4 CLI and wheel. The literal is
  now `1.0.4`, and `release_meta::tauri_bundle_version_matches_the_crate_version`
  fails the build if it ever drifts from `CARGO_PKG_VERSION` again. Whether to
  re-cut the tag or ship 1.0.5 is the maintainers' call.

## 1.0.3 (2026-12-09)

The T4 Studio UI/UX release. The engine, Python API and CLI are preserved;
this release replaces the desktop frontend's generic dashboard composition
with a purpose-built machine-learning workspace.

### Added

- **T4 design system** (`crates/t4-studio-ui/styles.css`): shared tokens for
  surfaces, borders, text, accent, success/warning/error, spacing, type,
  control dimensions, radii and transitions; dark-first with a light theme.
- **Grouped application shell**: Workspace (Overview, Models, Datasets,
  Training, Experiments), Tools (Evaluation, Checkpoints, Device Monitor,
  Logs) and Application (Settings, About). Resizable, collapsible sidebar
  with persisted width; breadcrumb top bar; global command palette.
- **Contextual inspectors** for models, datasets, experiments, checkpoints
  and evaluations, with real configuration and artifact metadata.
- **Training instrument**: basic/advanced configuration, mode-aware LoRA and
  QLoRA controls, schedule/recovery/validation settings, live loss chart,
  step/epoch progress, throughput, memory and ETA, pause/resume/stop.
- **Device monitor** with CUDA availability, per-GPU telemetry, host CPU/RAM
  and explicit unavailable states; no fabricated zeroes.
- **Log workspace** with severity filtering, search, pause, auto-scroll,
  copy and clear.
- **Persistent settings** for theme, sidebar, storage paths, training
  defaults, logging and destructive-action confirmation.
- **New T4 application icon and favicon** generated from the supplied T4
  mark; the inline logo is shared by the shell, boot screen and About page.

### Changed

- Replaced the old dashboard with an engineering-focused Overview: active
  run, workspace totals, recent experiments/checkpoints, hardware and
  activity.
- Models and datasets now use dense tables plus inspectors instead of large
  cards; experiments and checkpoints expose duration, model and dataset
  context added to the shared Studio API.
- Training configuration exposes scheduler, warmup, evaluation cadence and
  early-stopping patience that the v1.0.2 trainer already implemented.
- Desktop application and workspace version are **1.0.3**; MSRV is Rust
  **1.94** (required by Tauri 2.13).

### Verified

- `cargo check --workspace`, `cargo test --workspace`, `cargo fmt --all
  -- --check` and `cargo clippy --workspace --all-targets -- -D warnings`
  pass.
- The Leptos frontend builds with Trunk 0.22.2 and the Tauri window was
  exercised under Xvfb (navigation, training configuration, empty states
  and live monitor).
- No GPU was available; CUDA status remains hardware-gated and unverified.

## 1.0.2 (2026-12-08)

The GPU-readiness and Hugging Face compatibility release. The headline is
not a new feature list — it is that the existing engine now runs the full
conversational QLoRA workflow end to end, with honest status for the parts
that need NVIDIA hardware.

### Added

- **Conversational supervised fine-tuning** (`t4-data::conversation`):
  `read_conversations` accepts `{"messages": [...]}`,
  `{"conversations": [{"from","value"}]}`, and `{"prompt","response"}`;
  `tokenize_conversations` renders each conversation through the model's
  **chat template** and emits per-position labels. With
  `assistant_only_loss = true` every non-assistant token is labelled
  `-100` (`t4_models::IGNORE_INDEX`), padding never contributes, and the
  loss is computed only over assistant tokens. Verified with real
  tokenized examples in `tests/integration/supervised.rs`.
- **Chat templates** (`t4-models::chat_template`): a dependency-free
  Jinja-subset renderer for the constructs real checkpoints use —
  `{{ expression }}`, `{% for %}`, `{% if/elif/else %}`, `{% set %}`,
  string concatenation, comparisons, `loop.index`, filters
  (`trim`, `lower`, `upper`, `length`, `safe`, `e`, `tojson`, `default`)
  and `raise_exception`. Templates come from `tokenizer_config.json`
  (`chat_template`, string or named list) or `chat_template.jinja`;
  built-in ChatML / Llama-3 / Mistral fallbacks cover checkpoints that
  ship none. Unknown constructs fail loudly.
- **Tokenizer configuration** (`t4-models::tokenizer_config`):
  `tokenizer_config.json`, `special_tokens_map.json` and
  `added_tokens.json` are read for BOS/EOS/PAD/UNK, model max length,
  additional special tokens and the chat template. `Tokenizer` gained
  `from_model_dir`, `bos/eos/pad/unk_token_id`, `special_tokens_map`,
  `encode_special`, `apply_chat_template` and `encode_chat`.
- **Supervised trainer** (`Trainer::train_supervised`,
  `train_supervised_with_eval`): rectangular batches carry `input_ids`,
  `labels`, `attention_mask`, `position_ids` and `segment_ids`.
  Assistant-only loss, padding masks, packed-conversation boundaries and
  activation checkpointing all run through one loop. Evaluation runs
  every `eval_every_steps` and drives optional early stopping.
- **Attention masks and position ids**: `CausalLM::forward_with_options`
  accepts an additive `[B,1,S,S]` mask and per-batch `[B,S]` position
  ids. `t4_data::build_attention_mask` produces a block-diagonal causal
  mask so packed conversations never attend across their boundary.
  Padding rows stay finite (diagonal allowed) instead of producing NaN.
- **Activation checkpointing wired into the model**:
  `CausalLM::set_gradient_checkpointing(true)` recomputes each block
  sublayer in backward. `checkpoint_always` keeps trainable LoRA
  adapters receiving gradients even when the block input is a frozen
  embedding (the case plain `checkpoint` would silently freeze).
- **LoRA dropout**: `LoraConfig.dropout` (default 0) applies inverted
  dropout to the adapter input with a deterministic per-micro-batch seed;
  a checkpointed recompute in backward sees the same mask.
- **Payload-only QLoRA storage** (`quantize_base`,
  `compact_quantized_base`, `expand_quantized_base`): the 4-bit base
  weights keep their shape contract but their dense data is replaced by a
  one-element broadcast zero; forwards compute straight from the packed
  payload through `t4_autograd::linear_4bit` (transient dequantization
  only in the backward). This removes the full-precision copy that the
  Phase 7 representation kept resident during training.
- **Checkpoint integrity and atomic writes** (`t4-trainer::checkpoint`):
  every checkpoint is written to a temporary sibling, fsynced and renamed;
  `manifest.json` records byte lengths and FNV-1a checksums for every file
  plus the config fingerprint and model/quant configs.
  `validate_checkpoint` re-checks all of it; `latest_valid_checkpoint`
  skips corrupt directories and reports them. Scheduler state, RNG seed
  and dataset position are persisted (`scheduler_state.json`,
  `rng_state`, `dataset_state.json`) and validated on resume.
- **Training metrics**: tokens processed, tokens/s, steps/s, elapsed
  time, gradient norm, eval losses and process peak RSS are returned in
  `TrainingRun::metrics` and the Python run dict.
- **Python v1.0.2 workflow**:
  `T4Model.from_pretrained(path, quantization="nf4", compute_dtype=...)`,
  `enable_lora(rank, alpha, dropout, ...)`, `Trainer(model,
  train_dataset=..., eval_dataset=..., max_seq_length=...,
  per_device_train_batch_size=..., gradient_accumulation_steps=...,
  num_train_epochs=..., gradient_checkpointing=True,
  assistant_only_loss=True)`, `trainer.train()`, `trainer.save_model()`,
  `trainer.resume_from_checkpoint()` and `T4Model.load_adapter()`. The
  older `Trainer(model, mode=...)` / `.train("data.jsonl")` surface still
  works unchanged.
- **CLI**: `--quantization nf4|int4`, `--precision fp32|fp16`,
  `--assistant-only-loss`, `--gradient-checkpointing`, `--packing`,
  `--max-seq-length`, `--eval-data`, `--eval-steps`, `--save-total-limit`
  and `--schedule`. Conversational datasets take the supervised path;
  text JSONL keeps the Phase 5 path.
- **Studio**: assistant-only loss, gradient checkpointing, packing and
  compact QLoRA storage are exposed in the Fine-tune page and persisted
  in Settings.
- **CUDA runtime hardening**: stream and event types
  (`CudaStream`, `CudaEvent`), context synchronization, process-wide
  allocation counters (`memory_stats`: allocated/peak/live/total) and
  launch validation (every kernel wrapper synchronizes so asynchronous
  launch errors surface as `Error::Cuda`).
- **Centralized GPU validation suite** (`tests/gpu/cuda_validation.rs`,
  `#[ignore]`d): every kernel is executed on a real GPU, compared with
  the CPU reference, tested at edge dimensions, exercised with invalid
  inputs, and measured with events; allocation-leak and timing probes are
  included. Run with
  `cargo test -p t4-testsuite --test cuda_validation --features t4-kernels/cuda-kernels -- --ignored --nocapture`.

### Fixed

- Padding rows in an additive attention mask could produce an all-`-inf`
  softmax row (NaN) that propagated into gradients; every query row now
  keeps at least its diagonal allowed.
- The Python tokenizer loaded only `tokenizer.json`, ignoring
  `tokenizer_config.json` (and therefore the chat template); it now loads
  the full model directory.
- `DType::parse` now accepts the common `fp32` / `fp16` / `fp64` aliases.
- Distributed checkpoints now carry the same manifest and runtime state
  as single-process ones, so crash recovery validates them.

### Verified in this environment

- `cargo build --workspace`, `cargo test --workspace`: **516 passed,
  0 failed, 10 ignored** (the ignored tests are the GPU-only validation
  suite; they are never reported as passed).
- `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo fmt --all -- --check`: clean.
- Python wheel `t4-1.0.2-cp38-abi3-manylinux_2_34_x86_64.whl` built and
  installed; `tests/python_smoke.py`, `tests/python_model_api.py` and the
  new `tests/python_v102.py` (quantized load, LoRA dropout, assistant-only
  loss, gradient checkpointing, eval, adapter save/reload, inference) all
  pass.
- CLI: `t4 demo` → conversational QLoRA with `--assistant-only-loss
  --gradient-checkpointing` → adapter export, exercised end to end.

### Not verified (no GPU in this environment)

- No NVIDIA driver, GPU or CUDA toolkit was available. The CUDA kernels
  were **not executed**, the new GPU suite was **not run**, and no VRAM,
  throughput or kernel-equivalence number is claimed. The suite is
  hardware-gated and ignored by default; run it on a T4 with the
  `cuda-kernels` feature to fill the compatibility matrix.

# Changelog

## 1.0.1 (2026-12-08)

The desktop release: T4 gets a native Studio, a zero-download demo, and
installers for all three desktop platforms.

### Added

- **T4 Studio (`crates/t4-studio`)** — a native desktop app built on
  `eframe`/`egui` (OpenGL, no webview, no local server, no telemetry).
  Overview, Fine-tune, Export and Settings pages; in-app file browser;
  live loss chart drawn from the real per-batch losses; colour-coded log
  console; progress, ETA and throughput; cooperative stop that still
  saves the trained weights; persisted JSON settings. The fine-tune
  worker is the same `t4-trainer` code path as the CLI.
- **`Trainer::train_with_callback`** — per-micro-batch `TrainProgress`
  and a `TrainControl::{Continue, Stop}` return, so any front-end can
  report live progress and cancel without killing the process.
  `TrainingRun::cancelled` records a cooperative stop; the final
  checkpoint is still written.
- **`t4 demo`** — writes a real, tiny Qwen2-shaped checkpoint
  (`config.json`, `model.safetensors`, `tokenizer.json`) plus a JSONL
  dataset, so the CLI and the Studio are usable with no download and no
  account.
- **Demo modules** — `t4_models::demo` (checkpoint writer, unit-norm
  layernorms) and `t4_data::demo` (corpus/JSONL writer), shared by the
  CLI, the Studio and the tests.
- **Installers** — `scripts/install.sh` (Linux/macOS) and
  `scripts/install.ps1` (Windows). Release builds, a Linux desktop
  entry + SVG icon, a macOS `T4 Studio.app` bundle, a Windows Start Menu
  shortcut, user-PATH wiring, optional Python install, and
  `--uninstall`/`-Uninstall` (plus `--purge`/`-Purge`).
- **Tokenizer-aware export** — `t4_models::export::copy_tokenizer`
  copies `tokenizer.json`, `tokenizer_config.json`,
  `special_tokens_map.json`, `vocab.json` and `merges.txt` into
  safetensors exports. `t4 train` (full mode and `--export
  safetensors`), `t4 export --format safetensors` and the Studio all use
  it, so an exported directory reloads and generates without manual
  copying.
- **Three-OS CI matrix** — the desktop job builds and self-tests the
  CLI and Studio on `ubuntu-latest`, `macos-latest` and
  `windows-latest`, in addition to the existing CPU, Python and
  benchmark jobs.
- Offscreen UI tests: every Studio page is rendered into an
  `egui::Context` in `cargo test`, and `t4-studio --selftest` runs a
  full demo fine-tune + GGUF export headlessly.

### Fixed

- **Cross-platform CUDA loading** — the driver layer now uses
  `libloading` and looks for `nvcuda.dll` (Windows), `libcuda.dylib`
  (macOS) and `libcuda.so.1`/`libcuda.so` (Linux) instead of calling
  `dlopen` with Linux-only names. CUDA remains optional and degrades to
  the CPU engine with the same actionable error.
- **Windows-safe paths** — model loading, safetensors export, the CLI
  (`train`, `generate`, `export`) and the Studio build paths with
  `Path::join` instead of `"{dir}/file"` strings.
- **`leak_probe` on macOS/Windows** — RSS is read from `ps` on macOS and
  the probe degrades to `-1` on Windows instead of panicking on
  `/proc/self/status`.
- **`t4-memory` test concurrency** — the shared global pool stats tests
  are serialized with a mutex guard, removing order-dependent flakes.
- **GGUF `general.version`** now reports `CARGO_PKG_VERSION` instead of
  a hardcoded `0.1.0`.
- Workspace MSRV raised to **1.85** (required by the desktop stack);
  removed an unused workspace dependency entry.

### Verified

- `cargo build --workspace` and the full `cargo test --workspace` suite
  (494 tests) pass on Linux (CPU, no NVIDIA driver).
- `cargo build --release --locked -p t4-cli -p t4-studio` produces
  `t4 1.0.1` and `t4-studio 1.0.1`; both binaries were exercised.
- `cargo check --target x86_64-pc-windows-gnu` and
  `cargo check --target aarch64-apple-darwin` pass for `t4-cli` and
  `t4-studio`.
- `scripts/install.sh` was run end to end into a temporary prefix
  (install, desktop entry, icon, `--version`, uninstall).
- `t4-studio --selftest` completes: demo checkpoint → LoRA fine-tune →
  adapter → GGUF.

## 1.0.0 (2026-12-07)

### Added

- **`RLTrainer` (Python)** — the Phase 10 RL engine through PyO3, the
  binding the v0.1.0 package stubbed: `train_reward_model` (Bradley-
  Terry over `(chosen, rejected)` token-id pairs), `train_dpo` (frozen
  reference — an explicit `T4Model` or an automatic **deep copy** of
  the policy; the reference can never alias the policy's `Rc` weights),
  `train_grpo` and `train_ppo` with **Python reward callables**
  (`([[ids per row]]) -> [float per row]`). Every config key of the
  Rust trainers is accepted; run dicts (`epoch_losses`, margins,
  `mean_rewards`, kls, clip fractions) come back as Python dicts.
  Rectangular-batch violations, ragged pairs and wrong-length rewards
  error loudly with the constraint named (the JSONL reader's doctrine).
- **`VLM` (Python)** — the Phase 10 vision-language model through
  PyO3: build over a deep copy of a `T4Model` (`VLM(vision_config,
  model, seed)`), `from_pretrained`/`save_pretrained` checkpoint round
  trip, `forward`/`loss`, image-conditioned `generate`, and multimodal
  `train` (AdamW + clipping over tower + projector + LM, returning
  per-step and per-epoch loss curves). Pixels arrive as `[B, C, H, W]`
  nested lists — JPEG/PNG decoding stays the documented non-goal.
- `tests/python_rl_api.py` + `tests/integration/python_rl_api.rs` —
  **42 checks** over the new surfaces in a real `python3` subprocess:
  reward-model accuracy 1.0 with falling loss, DPO margins rising with
  the explicit-reference path, GRPO reward improving with a Python
  reward callable, PPO improving with finite KLs and in-range clip
  fractions, VLM forward/loss/train-falls/generate/checkpoint
  bit-identity, and the full guard matrix (ragged pairs, prompt_len
  bounds, wrong-length rewards, rank-3 pixels, missing config keys).
- `examples/src/bin/leak_probe.rs` — the Phase 12 memory audit probe:
  3,000 forward/backward/optimizer cycles + 3,000 pooled tensor
  allocations with RSS sampled throughout. Measured on this machine:
  **RSS stable at 3.5 MB** across the settle phase (no autograd-graph
  or pool leaks; the number is printed by the probe, not asserted).
- BENCHMARKS.md — the v1.0.0 release recording (fresh `t4-bench`
  numbers, the leak-probe result, the audit findings).

### Changed

- **Workspace version 0.1.0 → 1.0.0** (all crates, the wheel, the CLI,
  `t4.version()`).
- **Zero clippy warnings** across `--workspace --all-targets` (the CI
  gate is `-D warnings`): explicit FFI annotations on all 18 CUDA
  driver `transmute`s, `Arc` → `Rc` for the deliberately
  single-threaded CUDA context (now enforced at compile time — the
  non-`Send` types cannot cross threads), NaN-preserving `clamp` guards
  via `partial_cmp`, `copy_from_slice` replacing manual copy loops,
  `enumerate` rewrites in the distributed/sampling/optim inner loops
  (RNG draw order bit-unchanged), and ~30 `Default::default()` +
  field-assignment sites rewritten as struct literals.
- **`cargo fmt` applied workspace-wide** (502 diffs; the CI fmt gate
  now passes).
- **Packaging fixed to the canonical path**: `python/pyproject.toml`
  corrected (`python-source`, module name `t4.t4_native`) and the
  PyO3 `extension-module` feature split added to `t4-python`
  (`maturin build --release --features extension-module` from `python/`
  — `cargo test` keeps linking Python normally). The hand-built wheel
  of Phase 11 is retired: the release wheel
  `t4-1.0.0-cp38-abi3-manylinux_2_34_x86_64.whl` is **built by maturin,
  installed into a fresh venv, and smoke-tested against the install**
  (24 checks + the model-API and RL/VLM suites).
- CI: the corrupted `branches: ain]` trigger fixed to `[main]`; the
  wheel-build step matches the verified invocation; the gates are
  real again (fmt + `clippy -D warnings` + tests + wheel smoke).
- `tests/integration/rl.rs` no longer leaks its fixture directories
  (the `Scratch` guard now drops the JSONL fixture; the loader cleans
  up after itself).

### Audited (Phase 12 hardening, findings recorded in BENCHMARKS.md)

- **Memory safety**: every `unsafe` block reviewed — all CUDA FFI
  signatures match the driver API (now with explicit annotations), all
  host↔device copies length-checked before the call, zero-size
  allocations rejected, `CudaBuffer`/`PinnedBuffer` own their pointers
  exclusively (no `Clone`), buffers hold `Rc<CtxInner>` so the context
  outlives every `cuMemFree`, and the driver handle is never unloaded
  (static `OnceLock`, avoiding unload races). The leak probe confirms
  the Rc autograd graph and the host pool recycle correctly.
- **Hardware compatibility**: this release was built and validated on
  a CPU-only sandbox (rustc 1.100.1). **No NVIDIA GPU was available —
  every runtime claim about the CUDA layer remains untested**: the
  driver/buffer code compiles and its CPU-side paths are unit-tested;
  the kernel-launch wrappers and the five GPU test suites skip with
  the exact reason printed. The GPU rows of the compatibility matrix
  stay honest (untested), exactly as in Phases 3-11.

## 0.1.0-phase11 (2026-12-07)

**Phase 11 (ecosystem) complete**: the `t4` CLI, the Python API finished
(`T4Model` + `Trainer` + `Tokenizer` through PyO3 + an installable abi3
wheel), the GGUF export engine, HF hub-cache resolution, VLM checkpoint
loading, the Colab notebook on the full surface, and the docs.

### Added

- `t4-export` — **the GGUF container engine** (`gguf`): a from-spec
  reader + writer for llama.cpp's model container — all twelve metadata
  value types plus arrays, F32/F16 tensors with 32-byte alignment,
  fastest-first dims, byte-level golden tests against an independent
  hand encoder, round-trip proofs over every value type, and honest
  errors (bad magic, v2, truncated, misaligned, quantized GGML types).
  `export_gguf` is the format-level front door; ONNX stays an explicit
  not-implemented error.
- `t4-models::export` — the model-level glue, both directions:
  - `to_gguf(model, path, name, f16)` — the canonical llama.cpp
    tensor-name scheme (`token_embd.weight`, `blk.N.attn_q.weight`, ...)
    + the `llama.*` architecture metadata; tied embeddings write one
    copy; adapter-injected models are refused (merge first); GPT-2 →
    GGUF is refused with the honest reason (unverified name scheme).
  - `from_gguf(path)` — reads the file back, rebuilds the config from
    the metadata, reverses the name map, reloads through the strict
    `from_weights` door.
  - `to_safetensors(model, dir)` — the HF-directory export
    (`config.json` via the new `ModelConfig::to_hf_json` +
    `model.safetensors`), omitting the tied `lm_head` duplicate by HF
    convention.
- `t4-models::hub` — **HF hub-cache resolution** (offline): `"org/name"`
  ids resolve against `$HF_HUB_CACHE`/`$HF_HOME`/`~/.cache/huggingface/hub`
  (`refs/main` → snapshot, completeness-checked), wired into
  `from_pretrained`; an uncached repo is an actionable error naming
  `huggingface-cli download <repo>`. No HTTPS by doctrine (no
  hand-rolled TLS client in a zero-dependency crate).
- `t4-models::vlm` — **vision-checkpoint loading**:
  `VisionEncoder::from_weights` + `Vlm::from_pretrained_dir`
  (`vision_config.json` + `vision.safetensors` under the Phase 10
  layout) with the strict-loader doctrine, and
  `Vlm::save_vision_checkpoint` as the inverse.
- `t4-cli` (new crate, binary `t4`) — the command line:
  `info` (probes, supported architectures), `generate` (tokenizer or
  raw ids), `train` (full/LoRA/QLoRA over a JSONL dataset, adapter
  artifacts, optional merged export), `export` (GGUF/HF, optional
  adapter merge first), `bench` (CPU matmul timings). Zero external
  dependencies; every failure is the library's own honest error and a
  non-zero exit.
- `t4-python` — **the model API through PyO3** (Phase 11's headline):
  `T4Model` (from_pretrained, forward/forward_last/generate, config,
  tokenizer, enable_lora/merge_lora/save/load_lora_adapter,
  enable_qlora/merge_qlora/save/load_qlora_adapter, save_pretrained,
  to_gguf), `Tokenizer` (encode/decode/token_to_id/vocab_size), and
  `Trainer` (the full `TrainerConfig` vocabulary + `seq_len`, over
  JSONL datasets, returning the run summary dict). The pure-Python
  package re-exports them; `RLTrainer`/`VLM` remain honest stubs naming
  the post-v0.1 binding work.
- Packaging: a **hand-built, installable abi3 wheel**
  (`t4-0.1.0-cp38-abi3-linux_x86_64.whl`, correct RECORD manifest;
  canonical path stays `maturin build`), verified by installing into a
  fresh venv.
- Tests: `tests/integration/export.rs` (GGUF/HF round trips, hub cache,
  refusals, trained-LoRA export flow), the VLM checkpoint round trip in
  `tests/integration/vlm.rs`, `tests/integration/python_api.rs` +
  `tests/python_model_api.py` (the Python surface, run in a real
  `python3` subprocess over a fixture), and `crates/t4-cli/tests/cli.rs`
  (7 subprocess tests of the real binary). The Colab notebook runs the
  full v0.1.0 surface (executed headlessly against the wheel).
- Docs: `docs/src/cli.md`, `docs/src/export.md`, the Python-API chapter
  rewritten for the real model/trainer surface, README quick starts
  (CLI/wheel/model-API), tests README.

### Changed

- `from_pretrained("org/name")` now resolves the local HF hub cache
  before erroring (the error names the command that fills the cache).
- `python/t4/__init__.py` — `T4Model`/`Trainer`/`Tokenizer` are the
  native classes; the old stub messages live on only for
  `RLTrainer`/`VLM` with post-v0.1 wording.
- `cargo test --workspace`: **485 tests, 0 failures** (was 451).

### Numerical evidence (highlights; full evidence in
IMPLEMENTATION_STATUS.md)

- GGUF round trip on a loaded Qwen2 fixture: **bit-identical logits**
  (F32); F16 halves the payload and stays inside a bounded 0.05 max
  drift; the exported file carries the llama.cpp name scheme and the
  `llama.*` metadata. HF-directory export → `from_pretrained` →
  identical logits, both families. Trained-LoRA → merge → GGUF →
  `from_gguf` → identical logits.
- Hub cache: a real on-disk `models--t4-tests--toy` layout feeds
  `from_pretrained("t4-tests/toy")` with logits identical to the
  direct load; an uncached repo errors with the exact command.
- VLM checkpoint round trip: `from_pretrained_dir` reproduces the
  fused forward **bit-identically** (and the tower alone).
- Python (in a real subprocess over the built extension): LoRA training
  through `Trainer` with falling epoch losses, adapter save → reload
  into a fresh base → identical logits, merge, `save_pretrained` →
  reload identical, `to_gguf` with the `GGUF` magic on disk, and the
  honest error surfaces.
- CLI (the real binary, subprocess tests): deterministic generate,
  3-epoch LoRA training with a falling loss curve and the adapter
  directory on disk, train→export→`from_pretrained` reload, non-zero
  exits with usage on every failure mode.

## 0.1.0-phase10 (2026-12-06)

**Phase 10 (RL & multimodal) complete**, all of it validated on this
machine: reward modeling, DPO, GRPO and PPO over loaded/toy causal LMs
through the public doors, plus the vision-language model — the tower
diffed against an independent f64 reference.

### Added

- `t4-autograd` / `t4-tensor` — the Phase 10 primitives (each tensor
  oracle + differentiable mirror, every backward central-difference
  checked):
  - `gather_log_softmax` — the selective log-softmax: `log π(a|s)` per
    position over `[..., V]` logits and integer targets (the negative
    of cross-entropy's rule, weighted per row — the one op DPO/GRPO
    and PPO's objectives all differentiate);
  - `log_softmax` — the full-row form (`dL/dx = g − p·Σg`);
  - `log_sigmoid` — the two-branch stable form (never exponentiates a
    positive number; the Bradley-Terry/DPO loss core);
  - `clamp` — PPO's ratio clip (zero gradient where saturated);
  - `concat` — concatenation along any axis (the VLM's image-prefix
    fusion; backward is a pure slice per parent).
- `t4-models` — the Phase 10 seams + the VLM:
  - `CausalLM::token_embed` / `trunk` / `head` / `forward_hidden` /
    `forward_from_embed` (both families; `forward` refactored onto
    them bit-identically — every existing test still green);
  - `vlm` module: `VisionConfig` / `VisionEncoder` (ViT-style: patchify
    → patch projection → learned positions → pre-LN non-causal blocks →
    final LN, composed from verified primitives), `Vlm` (projector +
    image-prefix fusion through the seams), `Vlm::causal_lm_loss` (the
    text-suffix next-token objective), `generate_greedy`
    (image-conditioned), `patchify`, and the honest `load_image_file`
    refusal.
- `t4-rl` (new crate) — the RL engine:
  - `rng::SplitMix64` + `sampling` — deterministic temperature
    multinomial token choice (`sample_token`, `sample` with per-step
    sampled log-probs);
  - `reward` — `ValueHead` (token values `[B,S]` / sequence rewards
    `[B]` over `forward_hidden`), `RewardModel`,
    `bradley_terry_loss`, `train_reward_model` (schedule + clipping +
    AdamW);
  - `dpo` — `masked_sequence_logprob` (the completion log-probability
    sum every objective shares), `completion_mask`, `dpo_loss`,
    `train_dpo` (frozen-reference guard included);
  - `grpo` — `group_advantages` (centered, optional std), `grpo_loss`
    (`−Â·log π` + β·k3 KL, detached estimator), `train_grpo`
    (group-sampled rollouts, deterministic per seed);
  - `ppo` — `gae` (hand-checked against three γ/λ settings), `Rollout`
    / `rollouts_with_values` (old log-probs + critic values + terminal
    rewards), `ppo_loss` (clipped surrogate via the composed
    `min(a,b)`, value loss, entropy bonus; clip-fraction / approx-KL
    diagnostics), `train_ppo` (actor + critic two-optimizer loop);
  - `data` — `read_preference_jsonl` + `make_preference_batches` (the
    rectangular constraint errors loudly), `PreferencePair`;
  - `freeze` / `unfreeze` over any `CausalLM`.
- Integration suites: `tests/integration/rl.rs` (reward model, DPO,
  GRPO, PPO and the JSONL pipeline, all on a **loaded** synthetic Qwen2
  checkpoint), `tests/integration/vlm.rs` (the vision tower + the fused
  VLM forward against an **independent f64 reference**, multimodal
  training, image-conditioned generation, guards).
- Examples: `dpo_train`, `grpo_train`, `ppo_train`, `vlm_train`.

### Changed

- `CausalLM::forward` (both families) now routes through the Phase 10
  seams — op order unchanged, results bit-identical (all Phase 4-9
  suites still green).

### Numerical evidence (highlights; the full evidence lives in
IMPLEMENTATION_STATUS.md)

- DPO on the loaded model: margins 0.19 → 10.5-style rises, accuracy
  1.0, frozen reference bit-unchanged; GRPO/PPO mean rewards rise on
  the synthetic preference environment; the reward model reaches 1.0
  pairwise accuracy and generalizes to fresh pairs; the vision tower
  matches the independent reference within 1e-9; multimodal training
  falls 4.14 → 2.31 (44%) on the toy VLM.


## 0.1.0-phase9 (2026-12-06)

**Phase 9 (Distributed) complete**, all of it validated end to end on
this machine — the transport is real TCP between real OS processes, so
nothing this phase shipped waits on a GPU: multi-process data-parallel
training with the ring all-reduce gradient sync and sharded distributed
checkpoints, plus the collectives layer and the process-group transport
underneath.

### Added

- `t4-distributed::transport` — the process-group layer:
  - `Group` — the transport-independent surface (send/recv between
    ranks, `Send + Sync` because collectives run one scoped thread per
    rank for full-duplex ring steps);
  - `TcpGroup` — the real thing: a full mesh of framed TCP connections
    over loopback (`[u32 BE length][payload]` frames), retry-based
    rendezvous (every rank binds its own listener first, then connects
    to the higher-ranked peers — no startup ordering assumed), read and
    write timeouts so a dead peer is a loud error, and send/recv halves
    of each peer link **separately locked** (`dup`'d handles) so
    world-2 rings can send to `next` and receive from `prev`
    concurrently (the same peer);
  - `InMemoryGroup` — the same semantics over per-(receiver, sender)
    blocking mailboxes, so the identical collective code is
    unit-testable in-process and then validated between processes;
  - `TcpGroup::from_env` — the conventional `T4_DDP_WORLD` /
    `T4_DDP_RANK` / `T4_DDP_PORT` launcher surface (missing variables
    are loud errors).
- `t4-distributed::collectives`:
  - `ring_allreduce_sum` — the classic two-phase ring all-reduce
    (reduce-scatter + all-gather): every rank moves `2·(world−1)/world`
    of the buffer and ends **bit-identical**; every ring step is a
    full-duplex scoped-thread exchange (`exchange`), so no send/recv
    ordering can deadlock;
  - `ring_allreduce_sum_inmem` / `naive_allreduce_sum_inmem` — the same
    schedule as a pure function over all ranks' buffers (the algorithm
    oracle) and its naive reference; validated against each other
    across worlds 1–6 with uneven chunk splits;
  - `barrier` (token check-in with rank 0, release broadcast), star-shaped
    `broadcast` and `all_gather_f64` (the control-plane collectives),
    `chunk_range` (the contiguous near-equal split, remainder to the
    earlier chunks).
- `t4-distributed::datapar` — the data-parallel layer:
  - `shard_batches` — rank's contiguous slice of the global stream;
    requires equal shards (`batches.len() % world == 0`) with the fix
    named in the error — the mean-of-means gradient identity needs them;
  - `seed_for_rank` — the documented splitmix64 derivation (rank-distinct,
    reproducible from `(base, world)`);
  - `GradientSyncer` — the trainer-facing contract (world/rank /
    `sync_gradients` / `barrier`), blanket-implemented for every `Group`;
  - `sync_gradients` — the protocol: manifest agreement (a parameter
    layout digest broadcast from rank 0 — differently-wired replicas are
    a loud error), the fused one-bucket gradient flattening (f64-widened),
    the ring all-reduce, the **mean** (sum ÷ world), and the storage-dtype
    write-back onto every leaf;
  - `sync_bytes_moved` — the ring's per-rank byte cost formula
    (`2·(world−1)/world` of the bucket), what the demo prints and
    BENCHMARKS.md records.
- `t4-distributed::checkpoint` — the sharded distributed-checkpoint
  format: rank 0 writes the weights (identical on every rank after the
  sync) + trainer state + `distributed.json` manifest (`format_version`,
  `world_size`, `weights_file`, shard list, entry count); **every rank
  writes its own `optimizer-shard-r{r}.safetensors`** slice of the
  optimizer state — an `m./v./t.` moment triple never splits across
  shards (assignment = `hash(param_name) % world`). `read_distributed_
  checkpoint` requires every shard, validates each entry's shard
  assignment, rejects duplicates and count mismatches, reassembles.
  Adapter runs name `adapter_model.safetensors` as the weights file.
- `t4-autograd` — `Var::set_grad` (the gradient-slot write-back with a
  shape guard; clipping uses the same door internally).
- `t4-trainer`:
  - `Trainer::train_distributed` — the Phase 5–7 loop over a process
    group: at every optimizer-step boundary, **before clipping** (the
    clip sees the global gradient), the manifest-checked fused-bucket
    ring-reduced mean gradient lands identically on every rank, so the
    deterministic optimizer keeps all replicas **bit-identical** — the
    DDP invariant the integration suite asserts; a barrier after every
    step keeps ranks in lockstep;
  - `save_checkpoint_ddp` / `restore_distributed_checkpoint` — the
    trainer-facing doors over the sharded format (world > 1; world 1
    writes/reads the ordinary single-process layouts): rank-0 weights +
    per-rank optimizer shards + the two write barriers that make the
    concurrent directory writes race-free; adapter runs carry the
    adapter weights + configs from rank 0 and shard the adapter-keyed
    moments the same way; the QLoRA quant-config validation matches the
    single-process restore;
  - the mode/batch guards of `Trainer::train` extracted into
    `validate_mode` / `validate_batches`, shared by both entry points
    (the single-process behavior is unchanged — the finetune/lora/qlora
    suites still pass bit-for-bit);
  - auto-recovery in distributed mode: every rank restores the latest
    sharded checkpoint independently from the same files (identical
    bytes in, identical state out) and the walk continues in lockstep.
- `tests/integration/distributed.rs` — the Phase 9 acceptance suite,
  **self-spawning**: the parent test process is rank 0 and re-executes
  the test binary as the worker ranks (env-var dispatch; a no-op in the
  normal suite). Five stories: (1) collectives over the wire (world 4)
  vs the locally computed naive sum, plus bit-identity with rank 0's
  reduction; (2) full-parameter DDP (world 4) on a loaded synthetic
  Qwen2 — replicas bit-identical, epoch loss strictly decreasing, the
  sharded checkpoint restoring bit-identically, and rank 0 ≡ the
  single-process run at `accum × world` (the mean-of-means gradient
  identity, max |Δw| 4.8e-8); (3) LoRA DDP (world 2) — base
  bit-unchanged, adapters bit-identical across ranks, adapter
  checkpoint sharded; (4) crash recovery — 1-epoch run → resume to the
  2-epoch horizon → every rank bit-identical to the uninterrupted run;
  (5) the honest error surfaces (uneven shards, NCCL pending-GPU).
- `examples/src/bin/distributed_dataparallel.rs` — the live demo:
  spawns `--world` copies of itself, trains replicas over shards,
  prints the equivalence check (bit-identical digests, the
  accum×world reference, the restored sharded checkpoint, the bytes
  moved per sync) and the honest toy-scale caveat.
- `t4-bench --dist` — the distributed-collectives benchmark
  (self-spawning): ring all-reduce bandwidth (algbw/busbw) and barrier
  latency for worlds 2/4/8 over 4 MiB buckets, TCP loopback, real
  processes per rank — every number printed at runtime, recorded in
  BENCHMARKS.md.

### Honest additions

- `t4_distributed::init_nccl` — the NCCL / driver-level GPU transport
  returns an explicit pending-GPU error (like every `.cu` runtime since
  Phase 3); the collective layer above the transport is validated, so
  NCCL slots in under the same `Group` surface when a GPU machine
  arrives. No new CUDA kernel this phase — there is no multi-GPU
  collective whose CPU counterpart is validated to hang a `.cu` on.
- The distributed optimizer state stays **replicated** per rank (classic
  DDP); the *checkpoints* are what is sharded. In-memory ZeRO sharding
  and tensor/pipeline parallelism are future work on the same `Group`
  seam.

### Tests

- 358 → 388 (`cargo test --workspace`): t4-distributed 2 → 24,
  t4-autograd +1 (`set_grad`), the new 7-test self-spawning integration
  suite; the prior suites unchanged and green (the trainer refactor is
  behavior-preserving: the finetune/lora/qlora acceptance numbers are
  the same).

## 0.1.0-phase8 (2026-12-06)

**Phase 8 (GPU optimization) complete** on the CPU paths it can be
validated on: flash attention with its recompute backward, fused kernels
with hand-derived backwards, activation checkpointing, double
quantization integrated into QLoRA — plus the three CUDA kernels wired
into the builds with GPU-machine equivalence tests, and the full
benchmark table against the recorded baseline.

### Added

- `t4-tensor::nn` — the flash-attention family:
  - `flash_attention` / `flash_attention_parts` — the online-softmax
    streaming algorithm over `[Br, Bk]` tiles: running max, running
    normalizer and running weighted value sum rescaled per tile — the
    output equals the reference attention mathematically while the
    `[S, S]` score/probability matrix is **never materialized** (the
    flash property), GQA is served straight from the kv heads (no
    expansion tensor), and causal KV tiles beyond the last query row are
    skipped outright. `flash_attention_parts` also returns the per-row
    logsumexp the backward needs;
  - `flash_attention_backward` — the FlashAttention-2 backward scheme:
    the delta trick (`D = rowsum(dO ⊙ O)` — exact, replacing the
    `rowsum(dP ⊙ P)` sweep), probabilities recomputed tile-by-tile under
    the saved `lse`, `dQ`/`dK`/`dV` accumulated into the KV heads
    directly. Validated against central differences and against the
    composite attention's gradients;
  - the one-pass fused kernels: `swiglu_fused` (`silu(gate)·up` in one
    traversal — 2.33× vs the composite), `rmsnorm_residual` (the
    decoder's `x + rms_norm(x)·w` in one traversal — 6.61× vs the
    broadcast chain) and `lora_linear_fused`
    (`x@Wᵀ + scale·(x@Aᵀ)@Bᵀ` — one output write, the `[n, out]` delta
    never materialized, 1.11× at rank 8).
- `t4-autograd` — the Phase 8 graph features:
  - `checkpoint` — recompute-in-backward activation checkpointing: the
    forward runs the wrapped function under a non-recording leaf
    (intermediates die immediately), the backward re-runs it seeded with
    the incoming gradient; gradients to the closure's captured Vars
    accumulate during the recompute; an input-independent function
    yields zeros; nesting compounds (the inner checkpoint exists only
    during the recompute). `graph_size` counts the tape — a 10-op chain
    collapses 11 → 2 nodes, measured;
  - the differentiable `flash_attention` (a custom-op node whose
    backward recomputes `(out, lse)` then runs the flash backward —
    recompute-in-backward *is* the flash backward's design);
  - differentiable `swiglu_fused` / `rmsnorm_residual` /
    `lora_linear_fused` with hand-derived backwards (formulas in the
    doc comments), every one central-difference-checked.
- `t4-quant` — double quantization (the QLoRA paper's DQ):
  - `DqScales` / `quantize_scales_dq` — the per-group F32 scales
    quantized per-tensor symmetric INT8 with one scale-of-scales
    (`sos = absmax/127`, codes `round(s/sos)` in `[-127, 127]`);
  - `Quantized4Dq` / `quantize_4bit_dq` / `dequantize_4bit_dq` /
    `dq_effective_scales` — the payload plus its quantized-scales half
    (the base's `scales` field keeps the exact F32 values — the
    reference);
  - `linear_4bit_dq` — the fused compute-from-payload kernel with the
    effective scales decoded inline (`sos·code`), the dequantized weight
    and the F32 scale tensor both never materialized;
  - `roundtrip_error_4bit_dq` — the bound-checked error story (4-bit
    round trip + `max_code·sos/2`).
- `t4-models::qlora` — QLoRA with double quantization:
  - `QloraConfig { double_quant: bool }` (serde default `false` — old
    JSON round-trips unchanged); when on, `enable_qlora` quantizes via
    `quantize_4bit_dq`, **swaps the weight Var's data for the DQ
    dequantization** (bit-exact from the payload), stores the payload +
    `DqScales` on the block (`qlora_dq`), and the injection report
    carries the flag and the DQ storage bytes;
  - `quant_config.json` gains `"double_quant"` (backwards compatible);
    `CausalLM::quantized_weights_dq()` is the fused-kernel surface;
    `merge_qlora` clears both halves; `save_qlora_adapter` /
    `load_qlora_adapter` round-trip the DQ state bit-identically
    (deterministic re-quantization).
- CUDA kernels, written from their mathematical definitions and wired
  into both build paths (build.rs + CMake):
  - `kernels/attention/flash_attn.cu` — the streaming flash kernel (one
    thread per query row: online softmax in registers/local memory, GQA
    + causal; `Dh ≤ 128` — the per-thread accumulator, an honest error
    beyond) with the `flash_attn_f32` wrapper;
  - `kernels/optimizers/adamw_f32.cu` — the fused AdamW update (one
    thread per element; `p`/`m`/`v` updated in place, bias corrections
    on the host) with the `adamw_f32` wrapper;
  - `kernels/quantization/dequant_nf4_dq.cu` — NF4 decode with the
    `sos·code` scales inline, with the `dequant_nf4_dq_f32` wrapper;
  - `tests/gpu/gpu_phase8.rs` — kernel-vs-CPU-reference equivalence on
    GPU machines, honest SKIP elsewhere (the Phase 3/6/7 pattern).
- `t4-bench` — the Phase 8 rows: flash vs reference attention, the
  fused kernels vs their composites, the AdamW step, and the
  checkpoint-recompute trade (BENCHMARKS.md holds the measured table
  against the recorded baseline).
- Acceptance suite `tests/integration/phase8.rs` (6 tests): flash
  forward + gradients vs the composite on GQA, flash-attention
  training (a distillation loop through the flash op), checkpoint
  training + tape collapse, the fused kernels' forwards + gradients,
  and the double-quantized QLoRA story end to end (from_pretrained →
  enable_qlora with DQ → trainer mode = Qlora → strictly decreasing
  epoch loss → base bit-unchanged → adapter round-trip bit-identical,
  the fused `linear_4bit_dq` matching the dequantized matmul the model
  runs).
- Example: `cargo run -p t4-examples --bin gpu_optimization` — the
  whole Phase 8 story live (values, gradients, timings, tape sizes, DQ
  bounds, the CUDA kernel registry).
- Tests: 318 → 358 (`cargo test --workspace`).

### Notes

- On the CPU reference engine the model forwards still compute through
  the dequantized weight Var; the packed payload (+ its DqScales) is
  the storage representation and the fused-kernel input —
  `linear_4bit_dq` is validated against exactly that dequantized
  matmul. The GPU-scheduled compute-from-payload kernels execute on GPU
  machines via `tests/gpu/gpu_phase8.rs`.
- The CPU AdamW was already a single fused f64 loop (no intermediate
  tensors); the fused-AdamW story is the GPU kernel.
- The flash CUDA kernel is deliberately reference-quality (one thread
  per query row): correctness-first, the crate doctrine — the
  warp/tensor-core FlashAttention-2 layout is future optimization work
  on top of the validated algorithm (the CPU implementation + GPU
  equivalence tests pin the math).
- Graph compilation (mentioned as "Phase 8" in the Phase 2 notes) is
  moved to Phase 11/12: eager mode plus the Phase 8 fused kernels and
  checkpointing deliver the roadmap's performance goals first; the
  honest boundary is documented in ROADMAP.md.

## 0.1.0-phase7 (2026-12-06)

**Phase 7 (QLoRA / quantization) complete** on the CPU path: the full
quantization engine (INT8 per-tensor/per-channel, group-wise INT4 and
NF4, quantized matmul kernels, 8-bit AdamW) and integrated QLoRA training
— adapter-only fine-tuning over a 4-bit-quantized frozen base, with the
same bit-exact serialization/recovery guarantees as every earlier phase.

### Added

- `t4-quant` — the complete engine:
  - `quantize_per_channel_i8` / `dequantize_i8_channel` — one symmetric
    scale per output feature of a `[out, in]` weight;
  - `quantize_4bit` / `dequantize_4bit` — group-wise 4-bit for both
    schemes: **INT4 symmetric** (codes `[-7, 7]`, `scale = amax/7`) and
    **NF4** (the 4-bit NormalFloat — 16 codes constructed from the
    definition: the normalized N(0,1) quantile midpoints of the 2^4+1
    level grid; no copied lookup table, every property tested). Packed
    2-nibbles-per-byte U8 payload + per-group F32 scales (groups tile the
    input features, QLoRA's blockwise scheme; trailing partial groups
    carry their own scale — no zero-padding). Corrupt INT4 payloads
    (nibble 15) are detected loudly;
  - `matmul_i8` — INT8×INT8 GEMM with i32 accumulation and the single
    `scale_a·scale_b` dequant; `linear_4bit` — the fused 4-bit linear
    (`x @ dequant(W)ᵀ` straight off the nibbles, group scales inline, the
    dequantized weight never materialized) — both validated against the
    full-precision f64/f32 references;
  - the old placeholder names (`quantize_per_tensor_i4`, `quantize_nf4`,
    `quantize_grouped`, `matmul_i8`) are now the real APIs (the
    placeholders only ever returned `NotImplemented`).
- `t4-optim` — `AdamW8Bit`: the exact AdamW update with block-wise
  INT8-quantized moment state (2048-element blocks, 2 bytes + 16 per
  block per element vs 16 bytes/element for F64 moments); first step
  bit-identical to AdamW's; name-keyed export/import round-trips exactly
  (re-quantization of the dequantized moments reproduces the codes).
  The `AdamLike` trait is the shared surface both optimizers implement.
- `t4-models::qlora` — QLoRA over the loaded models:
  - `QloraConfig { scheme, group_size, lora }`; `enable_qlora` quantizes
    the targeted base weights (deterministic, both weight orientations —
    GPT-2 Conv1D transposes to canonical `[out, in]`), **swaps each
    weight Var's data for the payload's dequantization** (bit-exact, in
    the Var's dtype — what the forwards compute with), stores the packed
    payload on the block, freezes the whole base, and injects the Phase 6
    adapters over the quantized base; the injection report carries the
    compression (full→packed bytes) and the max quantization error;
  - `merge_qlora` — `W ← W_deq + (α/r)·B·A` bit-exact, quantized state
    cleared, full-parameter model again;
  - `save_qlora_adapter` / `load_qlora_adapter` — the Phase 6 PEFT
    layout **plus `quant_config.json`** so a fresh copy of the original
    base re-quantizes identically (bit-identical logits);
  - `CausalLM::quantized_weights` / `quant_config` / `has_qlora` — the
    payload surfaces. The state machine never mixes: plain / lora / qlora
    refuse each other's operations with the right merge door named.
- `t4-trainer` — `mode = Qlora` (adapter-only training over the
  quantized frozen base, requiring the quantized state), QLoRA
  checkpoints (`adapter_model.safetensors` + adapter-keyed moments +
  `quant_config.json`) with **bit-exact auto-recovery** through
  deterministic re-quantization, and `OptimizerKind` (`adamw` — F64
  moments, the default, bit-identical to every pre-Phase-7 run; or
  `adamw8bit`) — the loop is generic over the `AdamLike` surface, and
  the checkpoint save/restore functions with it.
- CUDA kernel `kernels/quantization/dequant_nf4.cu` (the NF4 table +
  nibble decode + per-group scales → f32) with the `dequant_nf4_f32`
  launch wrapper, wired into both build paths (build.rs + CMake);
  `tests/gpu/gpu_phase7.rs` asserts kernel-vs-CPU-reference equivalence
  on GPU machines and skips honestly elsewhere.
- Acceptance suite `tests/integration/qlora.rs` (7 tests): a synthetic
  Qwen2 checkpoint loaded through the public `from_pretrained`, NF4
  group-8 quantization of all 7 projections per block (4.0x storage on
  the toy), payload/weight bit-consistency, the fused kernel agreeing
  with the dequantized matmul, adapter training with **strictly
  decreasing epoch loss** over the quantized base, quantized base
  bit-unchanged, bit-reproducible reruns, adapter save/reload
  bit-identical, merge weight-equivalence (bit-exact weights, F32-ULP
  logits), QLoRA crash → auto-recovery → bit-identical (including
  through `AdamW8Bit`), the GPT-2 Conv1D family, and the honest error
  surface.
- Example: `cargo run -p t4-examples --bin qlora_finetune` — the whole
  Phase 7 story live.
- Tests: 280 → 318 (`cargo test --workspace`).

### Notes

- On the CPU reference engine the model forwards compute through the
  dequantized weight Var (the f64-widened graph path — what QLoRA's
  numerics are); the packed payload is the storage representation and
  the fused-kernel input, and `linear_4bit` is validated against that
  dequantized matmul. The fully fused compute-from-payload kernels are
  the Phase 8 GPU-optimization deliverable.
- Reading external quantized checkpoint formats (bitsandbytes `4bit` /
  GPTQ directories) is Phase 11 interop; double quantization is Phase 8.
- The Python `T4Model.quantize` stub now points at the Rust path
  (PyO3 binding stays Phase 11).

## 0.1.0-phase6 (2026-12-06)

**Phase 6 (LoRA) complete** on the CPU path: injection into every linear
layer of both model families, adapter-only training through the trainer,
adapter serialization + reload, and merging with weight-equivalence
checks — the last item the v0.1 MVP brief was missing.

### Added

- `t4-autograd::Var::set_requires_grad` — the freeze/unfreeze primitive
  (interior-mutable flag): a frozen node stays in the graph but
  **cannot accumulate gradients**, so adapter-only training is a
  property of the computation graph, not a convention the optimizer is
  trusted to respect. Freezing also drops any stale gradient.
- `t4-models::lora` — the Phase 6 module:
  - `LoraConfig { rank, alpha, target_modules, seed }` (empty target
    list = all linear projections of the family; unknown names error
    with the valid list);
  - `LoraAdapter` — A `[rank, in]` (deterministic uniform
    `±1/sqrt(in)`, the Kaiming-uniform bound of the reference recipe),
    B `[out, rank]` **zero-initialized** (injection is a forward no-op),
    scale `α/r`; `delta(x) = (α/r)·x·Aᵀ·Bᵀ` differentiable through the
    normal autograd ops;
  - `enable_lora` — inject into the named targets and freeze the
    **whole** base (norms, embeddings, tied head, biases included);
    both weight orientations handled (HF `[out, in]` and GPT-2 Conv1D
    `[in, out]`); `WeightOrientation`-aware merge product;
  - `merge_lora` — `W ← W + (α/r)·B·A` per target (bit-exact
    arithmetic, orientation-aware), then unfreeze: the merged model
    is a plain full-parameter model again;
  - `save_lora_adapter` / `load_lora_adapter` — PEFT-style
    `adapter_model.safetensors` + `adapter_config.json` (full HF-style
    `...lora_A.weight` / `...lora_B.weight` names), strict reload into
    a fresh copy of the base (unknown tensor / missing adapter / shape
    mismatch = error), bit-identical logits after reload;
  - `CausalLM::lora_parameters()` / `has_lora()` — the adapter
    serialization surface, the adapter counterpart of
    `named_parameters()`.
- `t4-trainer` — `mode = Lora` now trains **adapters only** through the
  Phase 5 loop (AdamW + schedule, accumulation, clipping, `max_steps`)
  over `lora_parameters()`: LoRA checkpoints write
  `adapter_model.safetensors` + adapter-keyed AdamW moments +
  `trainer_state.json`, and auto-recovery stays **bit-exact**. Guards:
  `mode = Lora` without adapters, or with an unfrozen base, refuses;
  full-parameter modes refuse over an injected model; QLoRA remains the
  Phase 7 error.
- CUDA kernel `kernels/lora/lora_add.cu` (fused `out = base +
  (α/r)·delta`) with the `lora_add_f32` launch wrapper, wired into both
  build paths (build.rs + CMake); `tests/gpu/gpu_phase6.rs` asserts
  kernel-vs-CPU equivalence on GPU machines and skips honestly
  elsewhere.
- Acceptance suite `tests/integration/lora.rs` (6 tests): a synthetic
  Qwen2 checkpoint (GQA, q/k/v biases, tied embeddings) loaded through
  the public `from_pretrained`, LoRA on all 7 projections per block,
  adapter training with **strictly decreasing epoch loss
  4.1210 → 2.4979 (39.4% fall) over 56 steps**, base weights
  **bit-unchanged**, bit-reproducible reruns, adapter save/reload
  bit-identical, merge weight-equivalence (bit-exact weights, F32-ULP
  logits equivalence), LoRA-mode crash → auto-recovery → bit-identical,
  the GPT-2 Conv1D family, and the honest error surface.
- Example: `cargo run -p t4-examples --bin lora_finetune` — the whole
  Phase 6 story live: inject → adapter-only training (base proven
  bit-untouched) → save/reload → merge → crash/recovery → honest
  errors.
- Tests: 258 → 280 (`cargo test --workspace`).

### Notes

- The trainer's LoRA path and the whole Phase 6 stack are CPU-path
  only, like everything so far; the GPU LoRA kernel's runtime
  equivalence is asserted on GPU machines only (honest skip here).
- Python surface: `T4Model.enable_lora` remains the honest Phase 11
  stub, now saying that LoRA runs from Rust (`t4-models`/`t4-trainer`)
  and pointing there.
- Real checkpoints see adapter counts of 0.1–1% of the base; the toy
  acceptance model (hidden = 16, rank 8) is deliberately over-capacity —
  the exact-count assertion documents the toy's numbers instead.

## 0.1.0-phase5 (2026-12-06)

**Phase 5 (Training engine) complete** on the CPU path: AdamW, LR
schedulers, the dataset pipeline, the causal-LM loss, checkpointing and
auto-recovery — a full fine-tuning run of a loaded model with strictly
decreasing epoch loss, driven end to end through the public API.

### Added

- `t4-optim::AdamW` — implemented from the reference recipe (Loshchilov
  & Hutter 2019, as PyTorch/HF ship it): bias-corrected moments,
  **decoupled** weight decay, F64 moments regardless of the parameter's
  storage dtype (mixed-precision-safe), per-parameter step counters with
  PyTorch's "no grad, no aging" semantics, shape-change guards, and
  **name-keyed state export/import** so a checkpoint restores into a
  fresh process exactly. Tested against a hand-computed first step, the
  zero-gradient decoupled-decay case, F32 dtype preservation, and a
  fresh-vars import that lands bit-for-bit where the original run would.
- `t4-data` — the dataset half of the engine: `tokenize_records`
  (encode every record's `"text"` through the Phase 4 tokenizer),
  `pack_blocks` (nanoGPT-style concatenation into fixed-length blocks
  with separator boundaries — every position a training position, no
  padding, tail-drop accounted), `make_batches` (splitmix64-seeded
  Fisher–Yates shuffle, drop-last batching, `[batch, block]` I64
  tensors in exactly the shape `CausalLM::forward` expects).
- `t4-autograd::nn::causal_lm_loss` — next-token cross-entropy over
  every position of a batch, gradient-checked like the rest of the nn
  ops; the training loop's loss.
- `t4-trainer` — the engine itself: `Trainer::train` drives a loaded
  `CausalLM` through AdamW with an LR schedule (`LrScheduler`:
  constant, linear-warmup+linear-decay, cosine — the
  `get_*_schedule_with_warmup` family, with a documented one-step
  improvement over the reference's lr-0 first warmup update),
  **gradient accumulation** (loss scaled by 1/accum so accumulated
  grads are the mean; epoch-end flush of partial windows), global-norm
  clipping, `max_steps`; parameters deduplicated exactly like the
  reference's `parameters(remove_duplicate=True)` (the tied
  embedding/head is one optimizer entry); **checkpointing** —
  `model.safetensors` (HF names) + `optimizer.safetensors` (AdamW
  moments keyed by parameter name) + `trainer_state.json` (counters,
  LR, full loss curve) — and **auto-recovery**: `Trainer::train`
  restores the latest checkpoint and continues from the exact batch
  position, so a resumed run is **bit-identical** to an uninterrupted
  one. LoRA/QLoRA modes refuse with the Phase 6/7 errors.
- Acceptance suite `tests/integration/finetune.rs` (4 tests): a
  synthetic Qwen2 checkpoint (GQA, q/k/v biases, **tied** embeddings —
  so the dedup path runs for real) is written to disk and loaded
  through the public `from_pretrained`; a JSONL corpus is tokenized,
  packed and batched; the Trainer runs 7 epochs / 56 optimizer steps /
  7856 parameters: epoch-mean losses **strictly decrease**
  4.4882 → 4.1842 → 3.7436 → 3.2531 → 2.7984 → 2.4540 → 2.2644
  (49.5% fall); identical reruns are bit-equal in loss and weights; a
  simulated crash (final checkpoint removed) resumes from checkpoint-32
  into a curve and weights **bit-identical** to the uninterrupted run;
  the honest error surface asserts the Phase 6/7 refusals.
- Example: `cargo run -p t4-examples --bin finetune` — the whole story
  live: dataset → tokenizer → batches → training → checkpoints →
  simulated crash → bit-identical resume → honest errors.
- Tests: 229 → 258 (`cargo test --workspace`); Python smoke unchanged
  and green (the Python `Trainer` wrapper stays the honest Phase 11
  stub — the Rust engine is the validated path).

### Notes

- Training is CPU-path only, like everything so far: the trainer drives
  the reference CPU engine (f64-widened compute; see
  ARCHITECTURE.md); GPU training waits on Phase 8.
- Remote dataset/registry fetch is Phase 11: the data engine reads
  local JSONL today.

## 0.1.0-phase4 (2026-12-05)

**Phase 4 (Model loading) complete** on the CPU path: the safetensors
format engine, HF config parsing + weight-name mapping for two full model
families, ByteLevel-BPE tokenizer interop, and a
`supported_architectures()` that lists only what actually runs.

### Added

- `t4-export::safetensors` — reader **and** writer implemented from the
  public file-format spec (no external dependency): u64-LE header length,
  JSON header, dtype/shape/data-offset validation, `__metadata__`, all
  T4 dtypes. Golden hand-crafted bytes tests + round-trip for every dtype.
- `t4-models::config` — HF `config.json` parsing: `model_type` /
  `architectures[0]` detection, the Llama/Mistral/Qwen2 and GPT-2 field
  vocabularies (GQA, `head_dim` override, `tie_word_embeddings`,
  `sliding_window`, `n_embd`/`n_head`/`n_inner`...). Gemma (embedding
  scaling, softcapping), Qwen3 (QK-norm), and exotic GPT-2 attention
  flags are explicit refusals with reasons — never silent
  misinterpretation.
- `t4-models::loading` — `from_pretrained(dir)`: single-file and the
  sharded `model.safetensors.index.json` layout; strict per-tensor shape
  validation and dtype conversion (F16/BF16 checkpoints convert up);
  Qwen q/k/v biases mapped when present, `o_proj` bias rejected (no
  supported family ships one); tied-embedding semantics (the head shares
  the embedding node so gradients merge; a shipped lm_head that
  disagrees with the embedding is a named error); unknown tensors fail
  the load (an unread weight is a wrong model); the
  `self_attn.rotary_emb.inv_freq` non-persistent buffer is ignored
  explicitly.
- `t4-models::model` — `LlamaCausalLM` + the family-dispatching
  `CausalLM`: token embedding → blocks → final RMSNorm → LM head, fully
  differentiable (loaded models are training-ready), greedy generation
  with `max_position_embeddings` and Mistral sliding-window guards.
- `t4-models::gpt` — `GptCausalLM` + `GptBlock`: learned positions,
  LayerNorm, `gelu_new` MLP, HF Conv1D `[in, out]` weight orientation,
  tied head; both `transformer.`-prefixed and bare checkpoint names
  accepted.
- `t4-models::tokenizer` — ByteLevel-BPE interop: the GPT-2 regex
  pretokenizer (hand-rolled, contraction + whitespace backtracking cases
  tested), the byte↔unicode table built from its definition, merge
  ranks, added/special tokens, `encode`/`decode(skip_special)`;
  WordPiece/Unigram/SentencePiece and Metaspace variants refuse honestly.
- `t4-autograd::nn` — LayerNorm and `gelu_new` differentiable ops (the
  GPT-2 family path), gradient-checked like the rest.
- Acceptance suite `tests/integration/model_loading.rs` (6 tests): tiny
  synthetic Qwen2 and GPT-2 checkpoints are written to disk and loaded
  through the public `from_pretrained`, and their logits are matched
  against **independent reference implementations** — plain f64 loops
  sharing zero code with the engine (F32 loads: max diff ≤ 9e-9; an F64
  load is bit-exact; greedy decoding and its argmax order match the
  reference's). Also covered: the sharded index layout loading
  identically, F16 checkpoints converting on load, tokenizer
  encode → forward → generate → decode round trip, and full backward
  through loaded models (tied head included).
- Example: `cargo run -p t4-examples --bin model_loading`.
- Tests: 164 → 229 (`cargo test --workspace`).

### Notes

- Remote HF repo ids (`"Qwen/Qwen2.5-1.5B-Instruct"`) are refused
  honestly — download/resolution is Phase 11; pass a local directory.
- The Python `T4Model` wrapper remains the visible honest stub: the
  model API is exercised from Rust today; binding the Rc-based model
  graph through PyO3 is tracked with the Phase 11 API work.
- No GPU execution yet (unchanged since Phase 3; see
  IMPLEMENTATION_STATUS.md).

## 0.1.0-phase3 (2026-12-05)

**Phase 3 (Transformer engine) complete** on the CPU path: the Llama
decoder stack, written from its mathematical definitions, forward and
backward, plus the first five CUDA kernels.

### Added

- `t4-tensor::nn` (CPU references, the numerical oracle): SiLU, RMSNorm
  (hand-computed values tested), RoPE with rotate-half pairing
  (hand-computed, norm-preserving, inverse-rotation round-trip tested)
  and explicit-position variant, SwiGLU, causal additive mask, and
  scaled dot-product attention with GQA expansion and causal masking
  (hand-computed values, GQA==expanded-MHA equivalence, causality
  locality probe). `Tensor::tile_axis` (np.repeat semantics) as the GQA
  building block.
- `t4-autograd::nn` (differentiable mirrors, all central-difference
  gradient-checked): SiLU, RMSNorm (hand-derived backward), RoPE
  (backward = inverse rotation), SwiGLU, `tile_axis`, attention
  (composed from the already-verified primitives), and `embedding`
  (gather forward, scatter-add backward) — unblocking model-level
  forwards in Phase 4.
- `t4-models::TransformerBlock`: Llama-family pre-norm decoder layer
  (RMSNorm → Q/K/V/O projections in HF `[out, in]` orientation → RoPE →
  GQA causal attention → residual; RMSNorm → SwiGLU FFN → residual),
  deterministic fan-in-scaled init, `named_parameters()` with HF names,
  GPT rejected with an explicit Phase-4 error. Gradient-checked against
  central differences on **every** weight tensor and the input
  activations.
- CUDA kernels written from scratch: `rmsnorm.cu`, `rope.cu`,
  `softmax.cu`, `swiglu.cu`, `matmul.cu` (32x32-tiled GEMM), wired into
  build.rs and the CMake project, with feature-gated launch wrappers in
  `t4-kernels` (honest `NotImplemented` without the feature).
- Tests: 122 → 164 (`cargo test --workspace`), including
  `tests/integration/transformer_block.rs` (gradient check + distillation
  training through real SGD: loss 0.026 → 0.0025, 10.6x reduction) and
  `tests/gpu/gpu_phase3.rs` (kernel-vs-CPU-reference equivalence,
  explicit SKIP without a GPU driver).
- Example: `cargo run -p t4-examples --bin transformer_block` — builds a
  GQA block, gradient-spot-checks it, and trains it live.

### Notes

- The five CUDA kernels have **not** executed on a GPU in the dev
  sandbox (no NVIDIA driver); `tests/gpu/gpu_phase3.rs` validates them
  on GPU machines and skips honestly elsewhere. See
  IMPLEMENTATION_STATUS.md for exact boundaries.

## 0.1.0 (2026-12-05)

First public milestone: **Phase 1 (Foundation) and Phase 2 (Tensor +
Autograd) complete.**

### Added

- Rust workspace of 13 crates with strict dependency hygiene
  (`t4-core`, `t4-tensor`, `t4-autograd`, `t4-cuda`, `t4-kernels`,
  `t4-memory`, `t4-quant`, `t4-optim`, `t4-trainer`, `t4-models`,
  `t4-data`, `t4-distributed`, `t4-export`, `t4-python`).
- Tensor engine: F32/F64/F16/BF16/I64/I32/I8/U8 storage, NumPy-style
  broadcasting, zero-copy views (transpose/permute/slice), blocked CPU
  matmul (+ naive reference), batched matmul, reductions with keepdim,
  numerically stable softmax, `repeat_axis`, dtype conversion with
  hand-written F16/BF16 bit-level conversions.
- Autograd: reverse-mode differentiation over `Var` nodes, gradient
  accumulation (consumers + losses), broadcasting-aware gradient
  reduction, global-norm clipping, mixed-precision gradients, graph
  reclamation; validated by central-difference gradient checks.
- CUDA layer: driver-API bindings via dlopen with `_v2` symbol fallbacks,
  device enumeration + capability matrix, contexts, device buffers with
  alloc/copy/fill/readback, pinned host memory, OOM reporting with
  free/total info; graceful, documented no-driver behavior.
- Kernel engine: kernel registry with phase annotations, nvcc build script
  and CMake project, first CUDA C++ kernels (`fill`, `sum`).
- Memory engine: host pool with reuse stats and fragmentation metric,
  global allocation counters with peak tracking, feature-gated device
  pool.
- Quantization seed: per-tensor symmetric INT8 + error-bound validation.
- Optimizer: SGD (tested by the training integration tests); AdamW /
  Adafactor / 8-bit interfaces returning explicit Phase-5 errors.
- Python bindings (PyO3 abi3): `Tensor`, `Var` (with `backward`),
  autograd ops, `sgd_step`, `clip_grad_norm`, device probes; honest
  `T4Model` / `Trainer` API surface raising NotImplementedError.
- Integration tests: MLP trained on `y=sin(x)` (MSE 0.514→0.003),
  bit-reproducible training runs, broadcasting/gradcheck suites, GPU
  smoke test that skips with an explicit reason on non-GPU machines.
- Benchmark harness `t4-bench` with measured baseline (blocked matmul
  18.5 GFLOP/s vs naive 2.25 GFLOP/s on the dev sandbox).
- Documentation: README, ARCHITECTURE, ROADMAP, IMPLEMENTATION_STATUS,
  BENCHMARKS, CONTRIBUTING, mdBook sources, Colab notebook.

### Notes

- GPU execution has **not** been observed (no NVIDIA driver in the
  development sandbox); see IMPLEMENTATION_STATUS.md for the exact
  boundaries of what is verified.
