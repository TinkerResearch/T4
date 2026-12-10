# Phase 23 — end-to-end GPU training

Status: **Phase 23.2 (CUDA memory accounting + training-report completion) is
implemented; awaiting the Tesla T4 gate.** The last real T4 run passed the CUDA
build, the GPU smoke test, phases 3/6/7/8, all 17 Phase 23 tests and the
Phase 23.1 checkpoint serialization fix. Two items failed:

* `cuda_validation::repeated_allocations_do_not_leak` reported
  `allocated_bytes: 18446744073709551604` / `live_buffers:
  18446744073709551613` — an unsigned counter wrapped below zero;
* the training report missed its optimizer-step minimums (full fine-tuning
  2/3, LoRA 1/2, NF4 QLoRA 1/2).

Both root causes are diagnosed and fixed in section 5.2. The CPU suites,
formatting and clippy pass in this environment; the CUDA *execution* has not
been re-run here (no driver, no GPU, no `nvcc`).
`scripts/phase23_colab.sh` / `notebooks/phase23_gpu_validation.ipynb` are the
gate, and Phase 23 is not complete until they pass on a Tesla T4.

This document is the Stage 1 deliverable (audit) plus the record of what was
built on top of it: sections 1–2 describe the execution path as v1.0.3 shipped
and exactly where it was CPU-only; sections 3–8 describe the implementation,
the tests, the validation that was actually performed, and what remains.

## 1. The execution path as it stands (v1.0.3)

```
Tensor (t4-tensor)            Storage = Vec<f64|f32|f16|bf16|i64|i32|i8|u8>
  |                           Device::Cpu only (Tensor::device() is a constant)
  v
Autograd (t4-autograd)        Var = { Tensor data, Option<Tensor> grad, History }
  |                           every op is a closure over Tensor primitives
  v
Model (t4-models)             LlamaCausalLM / GptCausalLM built from Var ops:
  |                           embedding, rms_norm, rope, attention, swiglu,
  |                           matmul, transpose, reshape
  v
LoRA / QLoRA (t4-models)      LoraAdapter::delta = (alpha/r) B(Ax) as Var ops;
  |                           QLoRA keeps the packed payload and computes
  |                           through the dequantized weight Var
  v
Loss (t4-autograd::nn)        causal_lm_loss -> narrow + cross_entropy_last
  |                           (custom forward/backward that calls to_f64s())
  v
Optimizer (t4-optim)          AdamW::step reads p.to_f64s()/g.to_f64s(),
  |                           keeps moments in Vec<f64>, writes back from_f64s
  v
Trainer (t4-trainer)          forward -> loss.item_f64() -> backward ->
                              clip_grad_norm (host L2) -> optimizer.step
                              -> checkpoint (safetensors on host)
```

`t4-cuda` (dynamic driver API) and `t4-kernels` (12 validated kernels) exist
and are exercised by `tests/gpu/*`, but nothing above the kernel-launch layer
ever calls them: every kernel test uploads a tensor with
`CudaBuffer::from_tensor`, launches, and downloads the result.

## 2. Findings — where the path is CPU-only

### 2.1 Blockers (architectural)

| # | Blocker | Consequence |
|---|---------|-------------|
| B1 | `Storage` has no device-backed variant; `Tensor::device()` returns `Device::Cpu` unconditionally and `Tensor::to_device(Cuda)` returns `UnsupportedDevice`. | No tensor can be device-resident, so nothing downstream can be. |
| B2 | Every op in `t4-tensor` (`ops::binary_impl`, `unary_impl`, `matmul`, `reduce::*`, `nn::rope_positions`, ...) reads `Storage` host slices directly. | Even a device tensor would silently compute on the host, or fail. |
| B3 | `t4-tensor` cannot depend on `t4-cuda`/`t4-kernels` (`t4-cuda` already depends on `t4-tensor`). | The GPU engine cannot be reached from the tensor methods by a static dependency edge. |
| B4 | `CudaBuffer` holds `Rc<CtxInner>` and is deliberately `!Send`/`!Sync`. | A `Tensor` holding a device buffer would stop being `Send`, which the trainer worker thread, the distributed engine and Studio rely on. |
| B5 | `t4-kernels` exposes forward-only launches (RMSNorm, RoPE, softmax, SwiGLU, GEMM, flash-attention, AdamW, NF4 dequant). | Backward needs elementwise add/sub/mul/div with broadcasting, unary math, strided copy (transpose/slice/contiguous), axis reductions, row gather/scatter (embedding), tiled-axis expansion (GQA), arbitrary-position RoPE (the inverse rotation), and cross-entropy. None of these exist. |

### 2.2 Implicit host round-trips on the training path

| Site | What it does today |
|------|--------------------|
| `Tensor::to_contiguous` / `to_f64s` / `get_flat` / `at` | widens through f64 on the host |
| `ops::binary_impl` | fast path reads f32 slices; general path walks an odometer in f64 |
| `ops::unary_impl` | per-element f64 closure |
| `reduce::*` | f64 host accumulation; `softmax` is composed of them |
| `matmul` | blocked CPU GEMM |
| `nn::rope_positions` | per-element cos/sin in f64 |
| `autograd::nn::cross_entropy_last{,_masked}` | `logits.to_contiguous().to_f64s()`, host softmax, host backward |
| `autograd::ops::dropout` | host mask generation (`to_f64s`), host backward |
| `optim::AdamW::step` | `to_f64s` params and grads, `Vec<f64>` moments, `from_f64s` write-back |
| `autograd::grad::clip_grad_norm` | host L2 over every gradient |
| `trainer` checkpoints | `safetensors::le_bytes_of` reads host slices |

### 2.3 Things that are already device-agnostic

* The autograd tape is built exclusively from `Tensor` primitives, so once
  the primitives dispatch to the GPU the model, LoRA/QLoRA and loss graphs run
  on device unchanged.
* The trainer loop only touches host data at `loss.item_f64()`, clipping and
  checkpointing.
* `causal_lm_loss` is `narrow` + `cross_entropy_last`; masks and position ids
  are constant integer tensors (they legitimately stay on the host).
* `rms_norm`, `swiglu`, `attention`, `log_softmax`, `mean_axis` are composites
  of primitives — they need no new kernels.

## 3. What was implemented

### 3.1 Device-resident storage with an invertible dependency (B1, B3)

`t4-tensor` gained `src/device.rs`:

```rust
pub trait DeviceBuffer: Send + Sync { len, dtype, device, download_f32, as_any }

pub struct CudaStorage { buf: Arc<dyn DeviceBuffer>, host: OnceLock<Vec<f32>> }

pub trait DeviceBackend: Send + Sync {
    fn binary(&self, op: BinaryOp, a: &DeviceView, b: &DeviceView, out_dims: &[usize])
        -> Result<Arc<dyn DeviceBuffer>>;
    fn unary(&self, op: UnaryOp, a: &DeviceView, scalar: f64, lo: f64, hi: f64) -> ...;
    fn copy(&self, a: &DeviceView, out_dims: &[usize]) -> ...;
    fn reduce(&self, op: ReduceOp, a: &DeviceView, axis: Option<usize>) -> ...;
    fn matmul / batched_matmul / softmax / rope / tile_axis / gather_rows /
       scatter_add_rows / cross_entropy / cross_entropy_backward / dropout / adamw
}
```

plus `set_device_backend` / `device_backend()` (installed once, `OnceLock`)
and `require_same_device` (mixed-device operands are a `DeviceMismatch`
error, never an implicit transfer).

`Storage` gained `Cuda(Arc<CudaStorage>)`. The host copy in `CudaStorage` is
lazily materialized and used **only** by host-facing reads (`to_f64s`,
`item_f64`, checkpoint writers, metrics); no arithmetic path reads it.

The dependency direction stays acyclic: `t4-tensor` defines the trait,
`t4-kernels` implements it (`gpu::GpuBackend`), and
`t4_kernels::install_gpu_backend()` installs it. Without an installed
backend every device operation reports `NotImplemented`; there is no CPU
fallback for a CUDA tensor.

### 3.2 Device-safe buffers (B4)

`CudaContext`/`CudaBuffer` moved from `Rc` to `Arc` and are `Send + Sync`
(every operation re-binds its context with `cuCtxSetCurrent` and the launch
wrappers synchronize). Buffers are now handles over refcounted allocations,
so `CudaBuffer::sub(byte_offset, len)` gives zero-copy slices — that is how
batched GEMM and every contiguous-fetch path avoid host round-trips — and
`copy_from_device` does the D2D copy the optimizer needs (`cuMemcpyDtoD`
was added to the driver table).

### 3.3 Op dispatch (B2)

| File | Op | Device implementation |
|------|----|----------------------|
| `ops.rs` | `binary_impl` (add/sub/mul/div, NumPy broadcast) | `t4_ew_binary_f32` |
| `ops.rs` | `unary_impl` (scalars, neg, exp, log, sqrt, tanh, sigmoid, abs, clamp, SiLU, GELU-new, log-sigmoid) | `t4_ew_unary_f32` |
| `tensor.rs` | `to_contiguous`/`contiguous`, `to_dtype`, `to_device`, `zeros/ones/full/rand`_on | `t4_copy_strided_f32`, H2D/D2H |
| `matmul.rs` | `matmul`, `batched_matmul` | `t4_matmul_f32` per batch on allocation views |
| `reduce.rs` | `sum/mean/max/min` (all and per-axis), `softmax`, `tile_axis`, `repeat_axis` | `t4_reduce_axis_f32`, `t4_reduce_all_f32`, `t4_softmax_f32`, `t4_tile_axis_f32` |
| `nn.rs` | `rope_positions` | `t4_rope_pos_f32` (per-batch and negative positions) |
| `autograd::nn` | `cross_entropy_last{,_masked}` | `t4_cross_entropy_f32` + `t4_cross_entropy_bwd_f32` |
| `autograd::ops` | `dropout` | `t4_dropout_f32` (same splitmix64 stream as the CPU mask) |
| `autograd::grad` | `clip_grad_norm` | device sum-of-squares + `MulScalar` rescale |
| `autograd::nn` | `embedding` | `t4_gather_rows_f32` / `t4_scatter_add_rows_f32` |
| `autograd::quantized` | `linear_4bit` (payload-only QLoRA) | NF4 payload + scales uploaded, `t4_dequant_nf4_f32`, device GEMM |
| `t4-optim` | `AdamW::step` | `t4_adamw_f32`, moments kept in device buffers |
| `t4-optim` | `AdamW8Bit::step` | explicit `NotImplemented` on CUDA |
| `t4-models` | `CausalLM::to_device` / `device()` | uploads all params + adapters once, before the loop |
| `t4-trainer` | `restore_checkpoint*` | restores onto the parameter's device |

Views (transpose/slice/offset) are passed as `DeviceView` (buffer + offset +
dims + strides). Ops whose kernels take a base pointer (`matmul`, `reduce`,
`softmax`, `rope`, `gather`) consume the view directly when it is contiguous
with zero offset and otherwise materialize a contiguous copy first — the copy
is a kernel, not a host round-trip.

The two legitimate uploads are explicit: token ids (needed by the embedding
gather and the loss kernels) and the constant additive attention mask, which
`attention_with_mask` uploads to the scores' device.

### 3.4 New kernels (all in `kernels/`, registered in `build.rs` + `CMakeLists.txt`)

| Kernel | File | Used by |
|--------|------|---------|
| `t4_ew_binary_f32`, `t4_ew_unary_f32`, `t4_copy_strided_f32`, `t4_dropout_f32` | `common/elementwise.cu` | every elementwise op, broadcast, transpose/contiguous, dropout |
| `t4_reduce_axis_f32`, `t4_reduce_all_f32` | `common/reduce_axis.cu` | loss mean, gradient norm, attention max/sum, softmax support |
| `t4_gather_rows_f32`, `t4_scatter_add_rows_f32`, `t4_tile_axis_f32` | `index/gather.cu` | embedding fwd/bwd, GQA KV expansion |
| `t4_rope_pos_f32` | `attention/rope_positions.cu` | RoPE forward and its inverse (negative positions) |
| `t4_cross_entropy_f32`, `t4_cross_entropy_bwd_f32` | `loss/cross_entropy.cu` | causal-LM loss value and `softmax - onehot` gradient |
| `t4_dequant_nf4_f32` (Phase 7, reused) | `quantization/dequant_nf4.cu` | payload-only QLoRA: dequantize the packed base on the device |

All index math is int64, sums accumulate in f64 (the CPU reference does),
and the dropout mask is bit-identical to the CPU stream. The existing
Phase 3–8 kernels were not modified except that `T4Broadcast` grew view
offsets.

### 3.5 Trainer loop

Unchanged. It reads `loss.item_f64()` (one scalar D2H per micro-batch) for
logging/early stopping and calls `clip_grad_norm` + `optimizer.step`, both of
which now follow the parameters' device. Gradient accumulation, accumulation
scaling and the scheduler stay on the host, where they belong.

## 4. Tests

`tests/gpu/gpu_phase23.rs` (registered as `[[test]] gpu_phase23`):

1. `gpu_tensor_alloc_and_arithmetic_match_cpu` — allocation, broadcast
   add/mul, GEMM, reduce, softmax, strided view vs CPU.
2. `gpu_transformer_forward_is_device_resident` — logits stay on the device
   and match the CPU forward of the same weights.
3. `gpu_causal_lm_loss_matches_cpu` — plain and masked (`-100`) losses.
4. `gpu_backward_produces_device_gradients` — every trainable parameter gets
   a finite, non-zero, device-resident gradient.
5. `gpu_adamw_updates_parameters_in_place_on_device` — clip + AdamW change
   parameters, device optimizer state is created.
6. `gpu_trainer_runs_multiple_steps_and_keeps_state_on_device` — 3 steps.
7. `gpu_lora_training_updates_only_adapters` — base bit-unchanged.
8. `gpu_qlora_nf4_training_runs_on_device` — NF4 base bit-unchanged, and the
   device forward (dequant kernel + GEMM) matches the CPU
   `t4_quant::linear_4bit` reference within 2e-3.
9. `gpu_checkpoint_round_trip_restores_device_state` — save, restore into a
   fresh model, bit-identical weights, device optimizer state, resumed step.
10. `gpu_matches_cpu_reference_for_forward_loss_grads_and_one_step` — forward,
    loss, every gradient and one AdamW step against the CPU reference.
11. `gpu_division_preserves_device_and_mismatch_still_errors` — division keeps
    device placement; mixed-device operands are a `DeviceMismatch`.
12. `gpu_division_forward_and_backward_stay_on_device` — division gradients on
    the device.
13. `gpu_normalization_constants_and_backward_stay_on_device` — normalization
    constants and their backward on the device.
14. `gpu_narrow_backward_scatters_on_device` — `narrow` backward scatter-adds
    on the device.
15. `gpu_checkpoint_serializes_cuda_f32_tensor` — a CUDA-backed F32 tensor is
    downloaded only at the save boundary: the file dtype stays `F32`, shape
    and payload are bit-identical, a strided device view serializes its
    logical order, and the tensor restores to CUDA with the same
    values/shape/dtype. (Phase 23.1 regression test.)
16. `gpu_checkpoint_dtype_coverage_and_explicit_unsupported_errors` — F64/I64
    uploads are refused with an error that names the F32-only device engine
    (never silently narrowed), while F64 and I64 tensors round-trip through
    the writer with their own width, including i64 values above 2^53.
    (Phase 23.1 regression test.)
17. `gpu_checkpoint_after_multiple_optimizer_steps_round_trips` — a 6-step run
    with `checkpoint_every_steps = 1` writes one checkpoint per step; the last
    one restores step counter, bit-identical weights and device optimizer
    state, and a resumed step stays on the device and moves the weights.
    (Phase 23.1 regression test.)

`crates/t4-export/src/safetensors.rs` also carries CPU-level regressions for
the same bug: `device_tensor_is_downloaded_at_the_serialization_boundary`,
`device_view_serializes_logical_order`, `strided_host_tensor_writes_logical_values`
and `integer_and_float_payloads_keep_every_bit` (i64 beyond 2^53, F16/BF16 raw
bit patterns including NaN payloads, I8 two's complement). The device cases use
a `DeviceBuffer` that reports `Device::Cuda` and serves the bytes a real buffer
would download; a checkpoint save runs no kernel, so this drives the exact
production `to_cpu` -> `le_bytes_of` path on a CPU-only host.

Tests skip with an explicit `GPU PHASE 23: SKIP — <reason>` line when no
device/backend is present. `T4_REQUIRE_GPU=1` (set by the Colab script) turns
a skip into a failure, so a broken build cannot masquerade as a pass.

Phase 23.2 adds two CPU-testable layers to that gate:

* `crates/t4-cuda/src/buffer.rs` — 8 allocation-accounting regressions (single
  alloc/free, several sizes, `Clone`/view sharing, failed allocation, 100
  alloc/drop cycles, reset-under-live-buffer, underflow saturation, 8-thread
  counter consistency). The GPU-gated ones skip explicitly without a driver;
  the counter-logic ones run everywhere.
* `crates/t4-trainer/src/lib.rs` —
  `optimizer_steps_are_window_based_not_batch_based` pins the batch →
  optimizer-step mapping (`3 batches / accum 2 → 2 steps`, `6 → 3`, `7 → 4`)
  that the GPU report's workload is derived from.
* `tests/integration/phase23_workload.rs` — the report's own plan
  (`required_steps * gradient_accumulation` batches, accumulation 2, the
  3/2/2 floors) executed on the CPU reference path over the demo checkpoint:
  full fine-tuning makes 4 updates, LoRA 2, NF4 QLoRA 2, every loss is finite
  and every mode moves a weight. This is the check that caught the
  fingerprint bug: adapter modes train `lora_parameters()`, so a fingerprint
  over `named_parameters()` alone reported "weights unchanged" for LoRA/QLoRA.

## 5. Validation status

Run locally for Phase 23.2 (this environment: no NVIDIA driver, no `nvcc`, no
GPU — `libcuda.so` is absent, and the GTK/WebKit development packages the Tauri
shell needs are not installed and cannot be added without root). The three
`t4-studio*` crates are therefore excluded from the workspace-wide commands
below; everything else builds and tests here:

| Check | Result |
|-------|--------|
| `cargo fmt --all -- --check` | clean |
| `cargo clippy --workspace --exclude t4-studio --exclude t4-studio-ui --exclude t4-studio-api --all-targets -- -D warnings` | clean (the full `--workspace` run fails at `glib-sys` because no `pkg-config`/GTK is installed in this sandbox — a build-environment limit, not a code finding) |
| `cargo test --workspace` (same three exclusions) | **564 passed, 0 failed, 10 ignored** (76 test binaries). The 10 ignored are `cuda_validation`'s `#[ignore]` GPU tests. The 564 include 24 GPU tests that printed `SKIP — no usable GPU ... (libcuda.so not found)` and returned: `gpu_smoke` 1, `gpu_phase3` 1, `gpu_phase6` 1, `gpu_phase7` 1, `gpu_phase8` 3, `gpu_phase23` 17. No GPU result is claimed for them. |
| `cargo test -p t4-cuda` (Phase 23.2 accounting) | 20 passed — 12 pre-existing + 8 new accounting regressions; the GPU-gated ones skip on this host |
| `cargo test -p t4-trainer optimizer_steps_are_window_based_not_batch_based` | 1 passed — pins the batch→optimizer-step mapping the report depends on |
| `cargo test -p t4-testsuite --test integration_phase23_workload` | 2 passed — the report's plan on the CPU path: 4 / 2 / 2 optimizer updates, finite losses, weights moved |
| `cargo test -p t4-tensor` (Phase 23.1 regression) | 74 passed — includes `strided_views_rematerialize_without_narrowing` |
| `cargo test -p t4-export` (Phase 23.1 regressions) | 22 passed, 0 failed — including the four new serialization tests |
| `cargo run -p t4-examples --bin phase23_gpu_report` | exit 2, `status: "not_run"` — reports the missing driver instead of a fake pass |
| `bash -n scripts/phase23_colab.sh` | clean; `verify_report` exercised against a passing and a failing sample report (exit 0 / 1) |
| `cargo build -p t4-kernels --features cuda-kernels` | **NOT RUN** — no `nvcc` in this environment |
| CUDA runtime tests on hardware | **NOT RUN** — must be re-run on the T4 gate |

Nothing in this document claims a GPU result that was not executed.

### 5.1 Phase 23.1 — CUDA checkpoint serialization fix

**Symptom.** The Phase 23 GPU suite as it then stood (14 tests) passed 13 on a
Tesla T4; `gpu_checkpoint_round_trip_restores_device_state` and the checkpoint
stage of `phase23_gpu_report` failed with

```
InvalidArgument("safetensors: storage/dtype inconsistency (f64 slice unavailable)")
```

**Root cause.** `save_checkpoint` writes `v.data()` for every parameter, so
with a CUDA model each entry is a `Storage::Cuda` tensor. The safetensors
encoder called `Tensor::to_contiguous()` — which correctly returns a *device*
tensor — and then asked the storage for a host slice
(`as_f32_slice`/`as_f64_slice`). `Storage::Cuda` has no host slice, so both
branches fell into one shared error closure whose text named `f64`; the
"inconsistency" was really "device storage, host-only accessor". Two further
latent bugs were found while tracing it:

* F16/BF16 and I64 went through `Storage::get_f64` and back, which silently
  loses NaN payloads and every i64 value above 2^53 — the file claimed
  `I64`/`F16` while carrying an f64 round trip.
* The F32/F64 branches copied the *whole* backing slice rather than the
  tensor's `offset..offset+numel` window, which would corrupt a contiguous
  view over a larger storage.

**Fix.**

1. `safetensors::le_bytes_of` is the single host boundary: it calls
   `Tensor::to_cpu()` (one download per tensor, cached by `CudaStorage`) and
   then encodes the tensor's logical elements in its own dtype — F64/F32 from
   typed host slices, F16/BF16 as raw `to_bits()`, integers through the new
   exact `Tensor::to_i64s()`. Nothing is widened through f64.
2. `Storage` gained typed host accessors (`as_f16_slice`, `as_bf16_slice`,
   `as_i64_slice`, `as_i32_slice`, `as_i8_slice`, `as_u8_slice`).
3. `Tensor::to_contiguous()` now materializes strided views per dtype
   (`rematerialize`), so a strided I64 view no longer loses values above 2^53
   and F16/BF16 views keep their raw bit patterns; `Tensor::to_i64s()` plus a
   crate-visible `flat_offset` (moved out of `reduce.rs`) give exact integer
   readout.
4. The encoder reads exactly `offset..offset+numel`, so views and offset
   tensors serialize their logical content.
5. Model export (`export::to_safetensors`, GGUF, `Vlm::save_vision_checkpoint`)
   moves tensors to the host *before* `to_dtype(DType::F32)`: `to_dtype`
   correctly refuses to reinterpret device storage, and export is a host
   boundary anyway.
6. Restore is unchanged in shape: `restore_checkpoint` installs each tensor on
   the parameter's device (`install_param` -> `to_device`), so a CUDA model
   stays CUDA and the AdamW moments are re-uploaded as device state.

**Audit of the other write paths.** Every safetensors and GGUF write goes
through `le_bytes_of`, so trainer checkpoints (`model.safetensors` +
`optimizer.safetensors`), LoRA/QLoRA adapter directories, distributed shards,
the demo checkpoint and the Studio export all inherit the fix. Optimizer
export already read device moments with `to_f64s()` (exact for the f32 moments
it stores) and re-uploads them on import.

**What stays GPU-resident.** Training, backward, clipping and AdamW never
touch this path; the only host transfers are `loss.item_f64()` (unchanged) and
the explicit checkpoint save/load boundary.

### 5.2 Phase 23.2 — CUDA memory accounting and the training report

Two independent defects blocked the Phase 23 gate. Neither was a kernel
problem: the kernels, the training loop and checkpoint serialization were
already correct.

#### A. CUDA memory accounting underflow

**Symptom.** `repeated_allocations_do_not_leak` (10-test `cuda_validation`
suite, run with `--ignored` on the T4) failed with

```
live_buffers: 18446744073709551613      // 0 - 3
allocated_bytes: 18446744073709551604   // 0 - 12
```

**Root cause — two bugs stacked.**

1. `reset_memory_stats()` zeroed four process-wide atomics unconditionally.
   `cuda_validation` runs its tests on parallel harness threads, and the
   other tests hold live `CudaBuffer`s across that reset. When those buffers
   dropped, `record_free` subtracted from counters that no longer contained
   their allocations. The deltas are small and test-order dependent — every
   buffer still live at the reset subtracts its own size when it drops, which
   is what the `-12` bytes / `-3` buffers on the T4 are (the sum of whatever
   was in flight, not a fixed number).
2. `record_free` used a bare `AtomicU64::fetch_sub`, so the wrap was silent —
   a broken counter looked like a huge live allocation instead of a failure.

The allocation path itself was already correct: one `record_alloc` per
successful `cuMemAlloc`, one `record_free` per successful `cuMemFree`, and
`CudaBuffer` views (`sub`, and now `Clone`) share a single
`Arc<Allocation>`, so a handle clone neither allocates nor frees.

**Fix.**

* The counters are one `Mutex<Counters>` instead of four independent atomics,
  so an allocation is either fully counted or not counted at all and a reader
  never sees bytes without the matching buffer count. Updates are thread-safe
  by construction.
* Every counter update is checked. `record_alloc` uses `checked_add` and
  panics with a named overflow rather than wrapping; `record_free`
  compares before subtracting and, on an unmatched free, *saturates* at zero,
  increments `accounting_errors`, and prints a diagnostic. A failed
  `cuMemFree` is reported the same way (the allocation stays counted, so the
  leak is visible).
* `reset_memory_stats()` returns `Result<()>` and refuses to rebase while any
  buffer is live — the exact operation that produced the wrap. `MemoryStats`
  gained `total_frees` and `accounting_errors`, plus `is_balanced()`.
* `CudaBuffer` is `Clone` (a handle clone on the same allocation) and `Debug`.
* The `cuda_validation` suite serializes itself with a static mutex, so
  `cargo test -- --ignored` is safe without `--test-threads=1`; the Colab
  script additionally passes `--test-threads=1`.

The leak probe keeps every original assertion and adds `total_frees == 200`,
`accounting_errors == 0`, `peak_bytes > 0` and `is_balanced()`. Nothing was
weakened.

**Regression tests** (`crates/t4-cuda/src/buffer.rs`, GPU-gated ones skip
explicitly on a machine without a driver):

| Test | Covers |
|------|--------|
| `single_allocation_and_drop_are_counted_once` | exactly one alloc + one free; peak keeps its high-water mark |
| `multiple_allocations_and_drops_are_counted_once` | five sizes, one count each, byte sum correct |
| `clones_and_views_share_one_allocation` | `Clone` + `sub` + clone-of-view: 4 handles, 1 allocation, non-final drops do not decrement, the last one frees once |
| `failed_allocation_is_not_counted` | zero-size and oversized (`OutOfMemory`) requests leave every counter at zero |
| `repeated_allocation_cycles_return_to_zero` | 100 alloc/view/drop cycles, stats at zero after each |
| `reset_refuses_to_rebase_under_live_buffers` | the Phase 23.2 root cause: reset under a live buffer errors and changes nothing |
| `unmatched_free_saturates_instead_of_wrapping` | the observed failure mode: counters stay at 0, `accounting_errors` increments |
| `accounting_helpers_are_consistent_under_threads` | 8 threads × 500 alloc/free: 4000/4000, zero live, zero errors |
| `repeated_allocations_do_not_leak` (`cuda_validation`) | the original 200-allocation probe, now with free/error/balance assertions |

#### B. Training report missed its optimizer-step minimums

**Symptom.** The report demanded 3 full-FT / 2 LoRA / 2 QLoRA optimizer
updates and measured 2/1/1.

**Root cause.** The workload was sized in *batches* but the requirement is in
*optimizer updates*. With `gradient_accumulation = 2`, the trainer performs an
update on every full window of two micro-batches plus an epoch-end flush of a
partial window. The report passed `steps = 3` (full) and `2` (adapters) as the
batch count, so full FT got 3 micro-batches → one window + one flush = **2**
updates, and each adapter mode got 2 micro-batches → one window = **1**
update. `run.steps_done` was counted correctly; the configuration was simply
too small. (The trainer's own accounting was verified, not assumed: the new
`optimizer_steps_are_window_based_not_batch_based` CPU test pins 3 batches →
2 steps, 2 → 1, 6 → 3, 7 → 4, 4 → 2.)

**Fix** (`examples/src/bin/phase23_gpu_report.rs`).

* The workload is derived from the required updates:
  `batches = required_steps * gradient_accumulation (+ extra)`. Full FT gets
  `3 * 2 + 1 = 7` batches (three full windows plus one leftover that exercises
  the epoch-end flush → 4 updates); LoRA and NF4 QLoRA get `2 * 2 = 4` batches
  (2 updates each). Gradient accumulation stays at 2 and the batch shape
  (`2 × 8` tokens) is unchanged.
* The thresholds are unchanged (3 / 2 / 2) and now live in named constants
  (`FULL_MIN_STEPS`, `ADAPTER_MIN_STEPS`) that the checks and the JSON report
  share.
* The report records `batches`, `micro_batches`, `optimizer_steps`,
  `required_optimizer_steps`, `global_step`, `gradient_accumulation`,
  `batch_size`, `epochs`, `weights_fingerprint_before/after`,
  `weights_changed` and `grad_norm_finite` per mode. The fingerprint covers
  the parameters the mode actually trains (`lora_parameters()` for LoRA/QLoRA,
  `named_parameters()` for full fine-tuning) — an earlier draft hashed only
  `named_parameters()` and would have reported "weights unchanged" for both
  adapter modes.
* One `check_run` now gates every mode on: parameters on the device, finite
  losses, a finite gradient norm, weights that actually moved (the optimizer
  really stepped), `optimizer_steps >= required`, `micro_batches == batches`,
  and `global_step == optimizer_steps`.
* The checkpoint stage runs 4 batches with `checkpoint_every_steps = 1` and
  requires at least two checkpoints.
* A new `memory_after_cleanup` block records the counters after every model is
  dropped and fails the report unless `live_buffers`/`allocated_bytes` returned
  to the pre-training baseline with `accounting_errors == 0`.

Nothing in the report fabricates a counter: every number comes from
`TrainingRun`, `TrainingMetrics` or `t4_cuda::memory_stats()`.

## 6. Colab handoff (mandatory gate)

Two equivalent entry points, both self-contained:

* `scripts/phase23_colab.sh` — detects the GPU, verifies sm_75, checks
  `nvcc`, installs Rust 1.94 if needed, builds with `cuda-kernels`, runs
  `cuda_validation` **with `--ignored --test-threads=1`** (its tests are
  `#[ignore]`d; without the flag the harness runs zero tests and still reports
  `ok`, and the memory probe needs a quiescent allocator), then
  `gpu_smoke`, `gpu_phase3/6/7/8` and the strict Phase 23 suite with
  `T4_REQUIRE_GPU=1`, then the training report, then a Python verification
  pass over that report. The summary prints exact
  `passed/failed/ignored/skipped` totals per suite and overall, and the run
  fails if anything is ignored or skipped — on a validated T4 host nothing may
  skip.
* `notebooks/phase23_gpu_validation.ipynb` — the same steps as cells, with
  `subprocess.run(..., check=True)` so a failure marks the cell failed, a
  JSON summary cell that asserts `status == "pass"` plus the per-mode
  optimizer-step floors and the memory-after-cleanup block, and an artifacts
  cell that packages the report for download.

The script's last gate is `verify_report`: it re-reads the JSON and fails the
run (nonzero exit) unless `status == "pass"`, every mode reached its optimizer
floor with finite losses/gradients and moved weights, `micro_batches ==
batches`, `memory_after_cleanup.returned_to_baseline` is true with
`accounting_errors == 0`, and the checkpoint resumed. A zero exit from the
binary alone is not enough.

```bash
# on a Colab T4 runtime (or any sm_75 host with CUDA 12 + nvcc)
git clone https://github.com/TinkerResearch/T4 && cd T4
./scripts/phase23_colab.sh

# the three gates on their own, for a focused re-run:
T4_REQUIRE_GPU=1 cargo test --release -p t4-testsuite \
  --features t4-kernels/cuda-kernels --test gpu_phase23 \
  -- --nocapture --test-threads=1
cargo test --release -p t4-testsuite --features t4-kernels/cuda-kernels \
  --test cuda_validation -- --ignored --nocapture --test-threads=1
cargo run --release -p t4-examples --features t4-kernels/cuda-kernels \
  --bin phase23_gpu_report -- --out phase23_gpu_report.json

# the CPU-side accounting and trainer regressions (no GPU needed):
cargo test -p t4-cuda buffer::tests
cargo test -p t4-trainer optimizer_steps_are_window_based_not_batch_based
```

`cuda_validation`'s memory probe is self-serializing, so `--test-threads=1`
is belt-and-braces; the flag is kept because a single device is shared anyway.

#### Report schema (per training mode)

| Field | Meaning |
|-------|---------|
| `batches` / `micro_batches` | training batches fed / micro-batches consumed (must match) |
| `batch_size`, `gradient_accumulation`, `epochs` | the workload, recorded not assumed |
| `optimizer_steps` (alias `steps_done`) | real AdamW updates |
| `required_optimizer_steps` | the floor this mode must reach (3 / 2 / 2) |
| `global_step` | trainer's global step (must equal `optimizer_steps`) |
| `first_loss`, `last_loss`, `micro_losses`, `epoch_losses` | loss trace |
| `losses_finite`, `grad_norm_finite`, `final_grad_norm` | numerical health |
| `weights_fingerprint_before/after`, `weights_changed` | the optimizer really moved the weights |
| `params_on_device/params_total`, `params_not_on_device` | device residency |
| `tokens`, `tokens_per_sec`, `steps_per_sec`, `elapsed_secs` | throughput |
| `t4_device_peak_bytes`, `t4_device_live_bytes`, `t4_device_live_buffers` | T4's own allocation counters (not total VRAM) |

Top level: `status` (`pass` / `fail` / `not_run`), `failures`, `cuda`,
`matmul`, `checkpoint`, and `memory_after_cleanup`
(`returned_to_baseline`, `accounting_errors`, live/baseline counters).
`nvidia-smi` numbers are printed alongside; they are the external VRAM
measure.

Phase 23 is **not** complete until that report is green on the T4.

## 7. Known limitations

* **F32 device tensors only.** F16/BF16/F64 CUDA storage is rejected with a
  clear error rather than silently converted. (A T4 has no BF16 anyway.)
* **Every launch synchronizes** (the existing wrapper contract), so this is a
  correctness-first reference path: the recorded tokens/sec are real but not
  optimized. Removing the per-launch sync is the first throughput task.
* **AdamW device moments are F32** while the CPU reference keeps F64. A few
  ulp of drift per step; the numerical test bounds it (2e-5 after one step).
* **Gradient accumulation, LR scheduling, clipping scalars and logging stay
  on the host** — only the sum-of-squares of the gradients is computed on the
  device.
* **Payload-only QLoRA dequantizes the packed weight on the device for every
  projection** — forward and backward each run `t4_dequant_nf4_f32` and keep
  the dense f32 weight only for the duration of one GEMM (the same transient
  the CPU path creates). The 4-bit VRAM saving therefore holds *between*
  ops, not during them; caching one dequantized weight per (layer, device),
  or fusing dequant into the GEMM, is the next optimization.
* **Flash-attention forward is not used by the training graph** (its backward
  is not implemented); the composite attention runs. The Phase 8 kernel is
  still validated standalone.
* **Batched GEMM launches one GEMM per batch element** — correct, not fast.
* **A device readback failure panics** with an explicit message: the
  host-facing read API (`to_f64s`) is infallible by long-standing signature,
  and a lost driver is unrecoverable at that point anyway.
* **No NCCL**: the distributed backend stays TCP and its gradient sync is
  host-side.

## 8. Remaining work

1. Re-run the Colab gate after the Phase 23.2 fixes and record the numbers
   (the last hardware run was: CUDA build, GPU smoke, phases 3/6/7/8 and
   17/17 Phase 23 tests green, with `repeated_allocations_do_not_leak` and the
   training report failing). Acceptance is 10/10 `cuda_validation`, 17/17
   Phase 23, 3/2/2 optimizer updates, `status: "pass"` and memory back to
   zero.
2. Remove the per-launch synchronization (one stream, async launches, sync at
   the step boundary) once correctness is proven.
3. F16 device tensors (halves both memory and bandwidth on a T4) with an f32
   master copy for the optimizer.
4. Batch the per-batch GEMMs, and use the flash-attention kernel with a
   device backward.
5. ~~Payload-only QLoRA on the device~~ — done: `linear_4bit` uploads the
   packed payload, runs `t4_dequant_nf4_f32` and GEMMs on the device. Next
   step is caching the dequantized weight per (layer, device) or fusing the
   dequant into the GEMM so it runs once per step instead of once per
   projection (forward and backward).
6. Device gradient accumulation (keep the accumulation buffer on the GPU and
   sync once per optimizer step).
7. Fuse the loss (logits -> loss -> dlogits) to avoid materializing the full
   `[tokens, vocab]` gradient.
