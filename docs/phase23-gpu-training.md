# Phase 23 — end-to-end GPU training

Status: **implemented; the Phase 23.1 checkpoint serialization fix is in,
awaiting re-validation on a Tesla T4.** The last real T4 run passed 13/14
Phase 23 GPU tests; the single failure was checkpoint serialization
(`InvalidArgument("safetensors: storage/dtype inconsistency (f64 slice
unavailable)")`), fixed as described in section 5.1. The CPU suites,
formatting and clippy pass here; the CUDA *execution* has not been re-run in
this environment (no driver, no GPU, no `nvcc`). `scripts/phase23_colab.sh` /
`notebooks/phase23_gpu_validation.ipynb` are the gate, and Phase 23 is not
complete until they pass on a Tesla T4.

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

## 5. Validation status

Run locally for Phase 23.1 (this environment: no NVIDIA driver, no `nvcc`, no
GPU — `libcuda.so` is absent). The Tauri/WebKit system libraries were installed
for this run, so the whole workspace builds and tests here:

| Check | Result |
|-------|--------|
| `cargo fmt --all -- --check` | clean |
| `cargo clippy --workspace --all-targets -- -D warnings` | clean |
| `cargo test --workspace` | **556 passed, 0 failed, 10 ignored** (82 test binaries). The 10 ignored are `cuda_validation`'s `#[ignore]` GPU tests. The 556 include 24 GPU tests that printed `SKIP — no usable GPU ... (libcuda.so not found)` and returned: `gpu_smoke` 1, `gpu_phase3` 1, `gpu_phase6` 1, `gpu_phase7` 1, `gpu_phase8` 3, `gpu_phase23` 17. No GPU result is claimed for them. |
| `cargo test -p t4-tensor` (Phase 23.1 regression) | 74 passed — includes `strided_views_rematerialize_without_narrowing` |
| `cargo test -p t4-export` (Phase 23.1 regressions) | 22 passed, 0 failed — including the four new serialization tests |
| `cargo run -p t4-examples --bin phase23_gpu_report` | exit 2, `status: "not_run"` — reports the missing driver instead of a fake pass |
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

## 6. Colab handoff (mandatory gate)

Two equivalent entry points, both self-contained:

* `scripts/phase23_colab.sh` — detects the GPU, verifies sm_75, checks
  `nvcc`, installs Rust 1.94 if needed, builds with `cuda-kernels`, runs
  `cuda_validation` **with `--ignored`** (its tests are `#[ignore]`d; without
  the flag the harness runs zero tests and still reports `ok`), then
  `gpu_smoke`, `gpu_phase3/6/7/8` and the strict Phase 23 suite with
  `T4_REQUIRE_GPU=1`, then the training report. The summary prints exact
  `passed/failed/ignored/skipped` totals per suite and overall, and the run
  fails if anything is ignored or skipped — on a validated T4 host nothing may
  skip.
* `notebooks/phase23_gpu_validation.ipynb` — the same steps as cells, with
  `subprocess.run(..., check=True)` so a failure marks the cell failed, a
  JSON summary cell that asserts `status == "pass"`, and an artifacts cell
  that packages the report for download.

```bash
# on a Colab T4 runtime (or any sm_75 host with CUDA 12 + nvcc)
git clone https://github.com/TinkerResearch/T4 && cd T4
./scripts/phase23_colab.sh

# the two gates on their own, for a focused re-run:
T4_REQUIRE_GPU=1 cargo test --release -p t4-testsuite \
  --features t4-kernels/cuda-kernels --test gpu_phase23 \
  -- --nocapture --test-threads=1
cargo run --release -p t4-examples --features t4-kernels/cuda-kernels \
  --bin phase23_gpu_report -- --out phase23_gpu_report.json

# the kernel suite (its tests are #[ignore]d — the flag is mandatory):
cargo test --release -p t4-testsuite --features t4-kernels/cuda-kernels \
  --test cuda_validation -- --ignored --nocapture
```

The report contains, per run: `params_on_device/params_total`, steps,
per-step losses, tokens/sec, steps/sec, `t4_device_peak_bytes` (T4's own
allocation counter — not total VRAM), the checkpoint round-trip result and a
`failures` list. `nvidia-smi` numbers are printed alongside; they are the
external VRAM measure.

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

1. Re-run the Colab gate after the Phase 23.1 checkpoint fix and record the
   numbers (the last hardware run was 13/14 before it).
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
