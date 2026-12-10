# T4 v1.0.4 — final polish, hardening and release preparation

Release candidate prepared on 2026-12-10 from the v1.0.3 tree.
Workspace / Python package / `t4.__version__`: **1.0.4**.

Scope discipline: this is a stabilization release. The architecture, the
public Rust and Python APIs, the CLI surface and every checkpoint format are
preserved. No CUDA kernel, launch configuration, device backend or
quantization format was modified. Every behavior change below has a
regression test.

---

## A. Audit report

### A.1 What was inspected

| Area | Files / suites read |
| --- | --- |
| Workspace & release config | `Cargo.toml`, `Cargo.lock`, per-crate manifests, `python/pyproject.toml`, `scripts/install.sh`, `scripts/install.ps1`, `.github/workflows` |
| Tensor engine | `t4-tensor`: `tensor.rs`, `ops.rs`, `matmul.rs`, `reduce.rs`, `nn.rs`, `device.rs` |
| Autograd | `t4-autograd`: `ops.rs`, `nn.rs`, `grad.rs`, `quantized.rs`, checkpointing, dropout |
| Quantization | `t4-quant`: NF4/INT4 pack/dequant, double quantization, INT8 moment state |
| Optimizer | `t4-optim`: `AdamW`, `AdamW8Bit`, schedules |
| Models | `t4-models`: `block.rs`, `gpt.rs`, `model.rs`, `lora.rs`, `qlora.rs`, `loading.rs`, `demo.rs`, `tokenizer.rs`, `export.rs`, `vlm.rs` |
| Training | `t4-trainer`: loop, accumulation, clipping, eval, early stop, checkpoint save/restore/resume |
| Distributed / RL / data | `t4-distributed`, `t4-rl`, `t4-data` (read, not changed) |
| Front doors | `t4-cli` (all subcommands), `t4-python` (bindings), `t4-studio` (backend commands) |
| Tests & docs | `tests/gpu/*`, `tests/integration/*`, `tests/python_*.py`, `README.md`, `CHANGELOG.md`, `IMPLEMENTATION_STATUS.md`, `docs/src/*` |

### A.2 Findings and disposition

Severity: **C**ritical (crash/corruption/wrong training), **H**igh (wrong
result, broken API), **M**edium (edge case, usability), **L**ow (docs, cleanup).

| # | Sev | Finding | Evidence | Status |
| --- | --- | --- | --- | --- |
| 1 | H | `t4-cli` parsed unknown flags as value flags. `--assistant-only` (real name `--assistant-only-loss`) consumed `--epochs`, and the run continued with 3 epochs and no assistant-only masking. Positional args were silently ignored. | `flags.rs` old parser: any `--x` not in the bool list took the next token as its value | **Fixed** — strict, per-subcommand flag sets; unknown flag / missing value / `--bool=value` / stray positional are errors naming the flag |
| 2 | H | `CausalLM::set_compute_dtype` converted the base weights but not injected LoRA adapters. Asking for `float16` after `enable_lora` left `A`/`B` in F32, so every adapter matmul failed the dtype check. | `model.rs` iterated base params only | **Fixed** — adapters are converted too; test `compute_dtype_converts_injected_adapters_too` |
| 3 | H | `compact_quantized_base` folded the double-quant halves into the payload scales unconditionally. A second compaction (or compact → expand → compact) multiplied the scales twice, so the base decoded to wrong weights. | `qlora.rs` fold had no guard | **Fixed** — `qlora_dq_folded` flag per block, idempotent, `quant_config()` still reports `double_quant`, `quantized_weights_dq()` skips folded blocks; test `compact_is_idempotent_and_keeps_double_quant_metadata` |
| 4 | H | A resumed run validated adapter *shapes* only. Alpha changes no tensor shape (it only rescales the forward), so a resume with a different alpha continued on a different function silently. | `t4-trainer` checkpoint restore | **Fixed** — `adapter_config.json` rank/alpha/targets compared on resume; mismatch refused with both configs in the message |
| 5 | M | Python `resume_from_checkpoint(dir)` accepted any valid checkpoint, but the trainer always resumes the *newest* one under the run directory, so passing an older directory resumed a different step than requested. | `t4-python` `resume_from_checkpoint` | **Fixed** — refuses a directory that is not the newest valid checkpoint and names the one that would be used |
| 6 | H | `maturin build --release` (the documented install command) failed maturin's manylinux audit: the cdylib linked `libpython` because `extension-module` was only ever passed on the command line. | `python/pyproject.toml` had no `features` | **Fixed** — `features = ["extension-module"]` declared; the wheel builds with the README command |
| 7 | H | `Tensor::allclose` / `broadcast_allclose` reported NaN as "close" to anything (`NaN - y` is NaN and `NaN > tol` is false). A NaN-producing regression could pass an `allclose` gate. | `tensor.rs` comparison loop | **Fixed** — NaN is always a mismatch (NumPy `equal_nan=False`); infinities still compare exactly; test |
| 8 | M | `blocked_gemm` skipped `av == 0` rows, so `0 * NaN` and `0 * Inf` never reached the accumulator and the CPU GEMM disagreed with `matmul_naive` and the CUDA kernels. | `matmul.rs` | **Fixed** — skip removed (also ~10 % faster, see §E); test `blocked_gemm_propagates_non_finite_products` |
| 9 | M | `t4_tensor::ops::concat` downloaded CUDA inputs and returned a host tensor, silently mixing devices inside a device graph. | `ops.rs` | **Fixed** — explicit `UnsupportedDevice` error (its callers are the host rope branch and the CPU-only VLM path) |
| 10 | M | A failed training micro-batch left the process-wide dropout flag set (early `?` return between `set_dropout_active(true)` and `(false)`). | `t4-trainer` loop | **Fixed** — `DropoutScope` RAII guard |
| 11 | M | `save_lora_adapter` wrote a hard-coded `dropout: 0.0` and derived the recipe from "the first block", which is wrong when the first block carries no adapters. | `lora.rs` | **Fixed** — `lora_config()` reads rank/alpha/targets/dropout from the live adapters |
| 12 | M | Python `enable_qlora` had no way to set adapter dropout, although the injection path supports it. | `t4-python` | **Fixed** — `dropout=` parameter, validated like `enable_lora` |
| 13 | M | The fused host-reference primitives (`flash_attention`, `swiglu_fused`, `rmsnorm_residual`, `lora_linear_fused`) called `t4_tensor::nn` host math on any input, so a device tensor produced a host result. | `t4-autograd/src/nn.rs` | **Fixed** — explicit `UnsupportedDevice` (the model's device path composes device-aware primitives and is untouched) |
| 14 | L | Several error strings contained runs of spaces from broken line continuations (`"…vocab {vocab}                  (or use…"`), and `Flags::req` rendered `see t4  --help`. | `nn.rs`, `tokenizer.rs`, `flags.rs` | **Fixed** |
| 15 | L | `docs/src/cli.md` documented `t4 export --input <adapter> --format hf`, but `--format` accepts only `gguf`/`safetensors` and `--input` needs a model directory. | docs vs `cmd_export.rs` | **Fixed** — correct merge-export example |
| 16 | L | `docs/src/training.md` still claimed "training runs on the CPU engine today; GPU training is Phase 8" and that the Python `Trainer` is "the visible API stub". Both were false after Phases 11 and 23. | docs | **Fixed** |
| 17 | L | The demo chat template padded role prefixes with runs of spaces. | `demo.rs` | **Fixed** |
| 18 | M | `t4 bench` / `t4 generate` accepted positionals silently, and `--bool=value` produced a misleading "unknown flag" message for a flag that exists. | `flags.rs` | **Fixed** — positionals refused; `--packing=true` now says the flag is boolean |

### A.3 Examined and found correct (no change made)

- **AdamW math**: bias correction, decoupled weight decay, per-parameter
  state keyed by name, F64 moments; covered by the existing gradient and
  resume tests. The `AdamW8Bit` state round-trip is covered too.
- **Gradient clipping**: `clip_grad_norm` computes the global L2 before
  scaling, has a device path, and a non-finite norm is a hard error (the
  trainer turns it into a message naming the step).
- **Loss guards**: non-finite loss and non-finite gradient norm both abort
  with actionable errors; no step is silently skipped.
- **Checkpoint boundary**: `safetensors::le_bytes_of` calls `to_cpu()` once
  per tensor and encodes the tensor's own dtype (F16/BF16 raw bits,
  integers via `to_i64s`), so nothing is widened through `f64`; device
  tensors are downloaded at the boundary only.
- **CUDA memory accounting**: mutex-guarded, checked/saturating counters,
  `reset_memory_stats` refuses a rebase under live buffers (Phase 23.2).
- **NF4/INT4**: pack/unpack and double-quant round trips are exact on the
  code path the model uses; `CudaBuffer::from_tensor` accepts packed
  I8/U8 payload bytes without widening.
- **Device/composite split**: `rms_norm`, `rope`, `attention`, `softmax`
  and `swiglu` are composites of device-aware primitives (the documented
  Phase 23 design). The audit confirmed the model's device path goes through
  them, which is why finding #13 deliberately excludes `attention`.

---

## B. Implementation report

| File | Change | Why |
| --- | --- | --- |
| `crates/t4-cli/src/flags.rs` | strict `parse(args, command, bool_keys, value_keys)`; command kept for `req`; boolean-with-value error; 7 unit tests | #1, #18 |
| `crates/t4-cli/src/{cmd_train,cmd_export,cmd_demo,cmd_generate,cmd_bench}.rs` | pass the subcommand name and the exact flag sets | #1 |
| `crates/t4-cli/src/main.rs` | `--help`/`-h` recognized anywhere; exit codes preserved (0 help, 1 runtime, 2 unknown subcommand) | #1 |
| `crates/t4-cli/tests/cli.rs` | `unknown_flag_is_refused_instead_of_silently_ignored` (runs the real binary) | #1 |
| `crates/t4-models/src/model.rs` | `set_compute_dtype` converts injected adapters; test | #2 |
| `crates/t4-models/src/{block.rs,gpt.rs,loading.rs}` | `qlora_dq_folded` field (default `false`) | #3 |
| `crates/t4-models/src/qlora.rs` | `BlockQuant` gains `is_payload_only`/`is_dq_folded`/`set_dq_folded`; idempotent compaction; `quant_config()` keeps `double_quant`; test | #3 |
| `crates/t4-models/src/lora.rs` | `lora_config()`; `save_lora_adapter` writes the live rank/alpha/targets/dropout; test | #11 |
| `crates/t4-models/src/demo.rs` | chat template whitespace | #17 |
| `crates/t4-trainer/src/lib.rs` | `adapter_config.json` comparison on resume (rank/alpha/targets); `double_quant` in the quant mismatch message; `DropoutScope` guard | #4, #10 |
| `crates/t4-python/src/lib.rs` | `resume_from_checkpoint` newest-checkpoint guard; `enable_qlora(dropout=…)` | #5, #12 |
| `crates/t4-tensor/src/tensor.rs` | NaN-safe `allclose`/`broadcast_allclose`; test | #7 |
| `crates/t4-tensor/src/matmul.rs` | `blocked_gemm` zero-skip removed; non-finite test | #8 |
| `crates/t4-tensor/src/ops.rs` | `concat` refuses device inputs; test | #9 |
| `crates/t4-autograd/src/nn.rs` | `require_host` guard on the four fused host-reference primitives; broken strings fixed | #13, #14 |
| `crates/t4-autograd/src/quantized.rs` | CUDA NF4-only error names the kernel | #14 |
| `crates/t4-models/src/tokenizer.rs` | broken error strings fixed | #14 |
| `python/pyproject.toml` | `features = ["extension-module"]` | #6 |
| `python/t4/__init__.py`, `Cargo.toml` | version 1.0.4 | release |
| `docs/src/{cli,python-api,training,troubleshooting,compatibility,gpu-support-matrix,installation,intro}.md` | strict flags, config-key table, resume rules, corrected export example, GPU status | #15, #16, docs |
| `README.md`, `CHANGELOG.md`, `IMPLEMENTATION_STATUS.md` | v1.0.4 state, honest GPU status | docs |
| `scripts/v104_colab_validation.sh` | new end-to-end gate (CPU + CLI + Python + GPU) with a JSON report | deliverable D |

Migration notes: none required. The only behavior changes a user can hit are
that a typo in a CLI flag is now an error (it used to run with defaults) and
that `concat` and the fused host primitives refuse device tensors instead of
downloading them. Both are deliberate.

---

## C. Test report

Environment: Linux x86_64 (2 vCPU), Rust 1.94.0, Python 3.13.15, **no NVIDIA
GPU, no CUDA toolkit**. Every command below was executed in this environment;
the GPU gate is reported as skipped, never as passed.

| Command | Result |
| --- | --- |
| `cargo fmt --all --check` | pass |
| `cargo check --workspace` | pass |
| `cargo test --workspace` | **579 passed, 0 failed, 10 ignored** (the ignored set is the hardware-gated `tests/gpu/*` suite) |
| `cargo clippy --workspace --all-targets -- -D warnings` | pass, 0 warnings |
| `cargo test -p t4-cli` | 8 integration tests pass |
| `cargo run -p t4-studio -- --selftest` | `T4 Studio self-test OK` (187 micro-batches, 94 steps, adapter + GGUF written) |
| `./scripts/v104_colab_validation.sh` | **14 gates passed, 0 failed, 1 skipped**, report `status: "pass"` |

CLI gates from the same script (real binary, demo checkpoint):

| Gate | Observed |
| --- | --- |
| `t4 demo` | 2 layers, hidden 16, vocab 97; 120 records |
| `t4 train --mode lora --epochs 2` | loss 4.6156 → 4.4779, 188 optimizer steps, 374 micro-batches |
| `t4 train --mode qlora --qlora-dq` | loss 4.6391, 94 optimizer steps |
| resume | `resumed from checkpoint-94` |
| strict flags | `unknown flag --assistant-only`, exit 1, nothing trained |
| `t4 export --format gguf` (base + adapter) | 27,264-byte GGUF |
| `t4 <cmd> --help` | usage for demo/train/generate/export/bench, exit 0 |
| `--packing=true` / positional | refused with a message naming the flag |

Python gates (wheel `t4-1.0.4-cp38-abi3-manylinux_2_34_x86_64.whl` built by
`maturin build --release`, installed with `pip`):

| Suite | Result |
| --- | --- |
| `tests/python_smoke.py` | pass |
| `tests/python_model_api.py` | pass (forward/generate/reload/merge/export/error paths) |
| `tests/python_v102.py` | pass (NF4 load → LoRA → train → eval → save → reload → infer) |
| `tests/python_rl_api.py` | pass (reward model, DPO, GRPO, PPO) |

Regression areas re-exercised by the suite: tensor arithmetic, backward
propagation (finite-difference gradchecks), AdamW, full fine-tuning, LoRA,
NF4/INT4 QLoRA (including double quantization), checkpoint save/restore,
checkpoint resume (bit-identical), memory cleanup (CPU pools), and the
CPU/device dispatch of the transformer.

Note on `t4-studio`: the Tauri shell links GTK 3 / WebKitGTK, so
`cargo test --workspace` needs `libgtk-3-dev` and `libwebkit2gtk-4.1-dev`
on Linux (installed here; documented in `docs/src/troubleshooting.md`). The
validation script detects the missing libraries and falls back to
`cargo test --workspace --exclude t4-studio` with an explicit note in the
report, so a headless runner cannot fail the gate on a system library.

**Not executed here:** any CUDA kernel, the `tests/gpu/*` suites, GPU
residency, GPU memory accounting under load, and CUDA checkpoint
serialization. These require the T4 handoff in §D.

All changes are in the working tree of `main`; nothing was committed,
pushed or released.

---

## D. GPU validation handoff (Tesla T4)

```bash
git clone https://github.com/TinkerResearch/T4 && cd T4
rustup toolchain install 1.94.0          # or any newer stable
pip install maturin

# full gate: CPU + CLI + Python, then the GPU suites when a GPU is visible
./scripts/v104_colab_validation.sh
```

- The script prints one line per gate, writes `v104_validation_report.json`
  (per-gate `status`, plus `passed`/`failed`/`skipped` lists) and exits
  non-zero if any gate fails. The last line is
  `T4 v1.0.4 VALIDATION: PASSED` or `…: FAILED`.
- With a GPU present it runs `scripts/phase23_colab.sh`, which builds
  `--features t4-kernels/cuda-kernels` for `T4_CUDA_ARCH=sm_75`, runs
  `cuda_validation` (serialized), `gpu_smoke`, phases 3/6/7/8, the 17 Phase
  23 tests and the Phase 23 end-to-end report, then re-reads the JSON and
  fails unless every mode met its optimizer-step floor and the memory block
  is clean.
- `T4_REQUIRE_GPU=1` turns the GPU skip into a failure (use it on the T4 so a
  missing driver cannot look like a pass).
- `T4_SKIP_CPU=1` re-runs only the GPU part.
- Expected on the T4, per the v1.0.3 run: 34/34 tests across
  `cuda_validation` (10), `gpu_smoke` (1), phases 3/6/7 (1 each), phase 8
  (3) and phase 23 (17), plus the Phase 23 report; memory cleanup balanced
  (allocations == frees, `accounting_errors == 0`, bytes back to baseline).

v1.0.4 changed no CUDA source, kernel, launch configuration or device
backend, so the GPU expectation is "same as v1.0.3". That is an expectation,
not a result: the v1.0.4 GPU run has not been performed.

---

## E. Performance report

Only one change had a plausible performance effect, and it was measured on
the CPU reference engine (`t4 bench --sizes 256,512`, 3 runs each, same
machine, same binary):

| Kernel | v1.0.3 code (with the `av == 0` skip) | v1.0.4 (skip removed) | Delta |
| --- | --- | --- | --- |
| matmul 256³ | 2.05 / 2.08 / 2.09 ms (≈16.2 GFLOP/s) | 1.81 / 1.83 / 1.87 ms (≈18.3 GFLOP/s) | ≈ −11 % time, +13 % throughput |
| matmul 512³ | 16.73 / 16.87 / 17.78 ms (≈15.7 GFLOP/s) | 15.10 / 15.37 / 15.44 ms (≈17.5 GFLOP/s) | ≈ −10 % time, +12 % throughput |

Dense operands (the realistic case) never take the zero branch, so the
comparison was pure overhead; the correctness fix is therefore also the
faster code. The numbers come from a 2-vCPU x86_64 container, not a T4, and
are not comparable to GPU throughput.

No other performance work was done. Nothing was optimized on speculation:
the audit found no evidence of avoidable synchronization or copies on the CPU
training path, and the CUDA path was both out of reach (no hardware) and out
of scope (unchanged). No claim is made about parity with Unsloth or any other
framework.

---

## F. Known limitations

1. **No GPU execution in this release environment.** The CUDA kernels, the
   device backend, GPU residency and GPU checkpointing are unverified for
   v1.0.4. They were validated on a Tesla T4 for v1.0.3 (34/34 + the Phase 23
   report, maintainer-reported) and no CUDA code changed since.
2. **VLM is CPU-only.** Its forward materializes host tensors; there is no
   device path and none is claimed.
3. **`concat` and the four fused host-reference primitives are host-only.**
   They now fail loudly on device tensors instead of silently downloading.
4. **`AdamW8Bit` is CPU-only**; it returns `NotImplemented` on CUDA rather
   than falling back.
5. **Greedy generation has no KV cache** (pre-existing, documented).
6. **Distributed training uses TCP, not NCCL.**
7. **Hugging Face downloads are out of scope** (local cache only, by design).
8. **CELL-3**: the integration is a harness plus a synthetic smoke test; the
   real CELL-3 weights/tokenizer were never supplied, so no real CELL-3 run
   is claimed.
9. **Studio**: the backend tests and the headless `--selftest` path are
   exercised; the WASM frontend was not rebuilt or visually verified here
   (`trunk` is not installed in this environment) and v1.0.4 does not touch
   `t4-studio-ui`.
10. **Python `Trainer` ignores unknown config keys** (Hugging Face style).
    That is intentional, but it means a misspelled key is silent; the
    accepted keys are now documented in `docs/src/python-api.md`.

---

## G. Release readiness

**Verdict: READY WITH KNOWN LIMITATIONS.**

- CPU, CLI, checkpoint and Python behavior: verified here, all green
  (579 tests, 14/14 gates, clippy clean).
- CUDA: unchanged code, unchanged kernels, previously verified on a Tesla T4
  for v1.0.3; **the v1.0.4 GPU re-run has not been done**. Publish only after
  `scripts/v104_colab_validation.sh` prints
  `T4 v1.0.4 VALIDATION: PASSED` on the T4 (with `T4_REQUIRE_GPU=1`).

### Release checklist

- [x] Version 1.0.4 in `Cargo.toml` (`[workspace.package]`), `Cargo.lock`,
      `python/pyproject.toml`, `python/t4/__init__.py`
- [x] `CHANGELOG.md` entry, `README.md`, `IMPLEMENTATION_STATUS.md`,
      `docs/src/*` updated to match the implementation
- [x] `cargo fmt --check`, `cargo check`, `cargo test`, `cargo clippy -D warnings`
- [x] CLI + Python end-to-end gates (`scripts/v104_colab_validation.sh`)
- [x] Wheel builds with the documented command (`maturin build --release`)
- [ ] GPU gate on the Tesla T4
      (`T4_REQUIRE_GPU=1 ./scripts/v104_colab_validation.sh`)
- [ ] Tag `v1.0.4` and let the `v*` CI job attach the installers, CLI
      binaries and wheel to the GitHub release
- [ ] Paste the T4 report (`v104_validation_report.json`) into the release
      notes

Nothing was pushed and no GitHub release was created.

---

## Post-tag fix (2026-12-10, after the v1.0.4 release was published)

Found while auditing the published release assets: `crates/t4-studio/tauri.conf.json`
still declared `"version": "1.0.3"`, so the release attached
`T4.Studio_1.0.3_amd64.AppImage`, `..._amd64.deb`, `..._x64.dmg` and
`..._x64-setup.exe` next to the 1.0.4 CLI binaries and the 1.0.4 wheel. Tauri
cannot read the workspace-inherited `version.workspace = true`, so this
literal is the only place the desktop version lives and nothing tied it to
`CARGO_PKG_VERSION`.

Fixed by setting the literal to `1.0.4` and adding
`release_meta::tauri_bundle_version_matches_the_crate_version` in
`crates/t4-studio/src/lib.rs`, which fails the build when the two disagree
(verified by flipping the literal back to `1.0.3`: the test fails with the
explanatory message). The stale `t4-1.0.3-cp38-abi3` wheel name in
`docs/src/installation.md` was corrected at the same time.

Re-cutting the `v1.0.4` tag or shipping `v1.0.5` with correct bundle names is
a maintainer decision; the engine, CLI, Python and checkpoint behaviour are
unaffected.
