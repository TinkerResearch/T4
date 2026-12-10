# GPU Support Matrix

**Honest by policy:** the "verified" column only fills when T4 actually
ran on that GPU. Nothing below is claimed from the dev sandbox (which has
no GPU). The runtime capability logic itself is tested CPU-side.

**v1.0.4 release note (2026-12-10):** the hardening release does not
touch the CUDA kernels, the device backend or the launch configuration.
The maintainers' Tesla T4 (sm_75) run of v1.0.3 passed the CUDA
validation suite, the GPU smoke test and phases 3, 6, 7, 8 and 23
(34/34 + the Phase 23 report). That run was not repeated in this build
environment (no GPU), so the verified column is unchanged here and
`scripts/v104_colab_validation.sh` is the gate.

**v1.0.3 release note (2026-12-09):** the Studio UI/UX release does not
change the CUDA layer or the training backend. No GPU was available, so
the verified column remains empty and every GPU row keeps the same
hardware-gated status.

**v1.0.2 release note (2026-12-08):** the desktop release adds Windows,
macOS and Linux builds of T4 Studio. The CUDA loader now opens
`nvcuda.dll`, `libcuda.dylib` or `libcuda.so.1` with `libloading`, so
the same binary works on all three platforms and still falls back to
the CPU engine when no driver is present. No GPU was available for this
release either; the table below is unchanged.

**v1.0.0 release note (2026-12-07):** released and validated on a
CPU-only machine — the entire "Verified with T4?" column remains
*not yet*. No GPU was available for this release; the audit in
BENCHMARKS.md records exactly what was and was not exercised.

| GPU | SM | T4 capability logic | Verified with T4? |
| --- | --- | --- | --- |
| Colab T4 | 7.5 | fp16 ✅, int8-dp4a ✅, bf16 ❌ (enforced), tf32 ❌ | not yet |
| Colab L4 | 8.9 | fp16 ✅, bf16 ✅, tf32 ✅, flash-attn-bf16 ✅ | not yet |
| A100 | 8.0 | as L4 | not yet |
| RTX 30xx | 8.6 | as L4 | not yet |
| RTX 40xx | 8.9 | as L4 | not yet |
| H100 | 9.0 | all + Hopper paths | not yet |
| V100 | 7.0 | fp16 ✅, bf16 ❌, dp4a ✅ | not yet |
| GTX 10xx | 6.1 | fp16-arith ✅ (sm_53+), dp4a ✅ | not yet |

What *is* verified today, on CPU-only machines:

- driver-missing error paths (exact message),
- device index validation,
- capability gating logic (pure functions, unit-tested),
- buffer API compilation; runtime roundtrip auto-runs in
  `tests/gpu/gpu_smoke.rs` the moment a GPU is present.

## v1.0.2 status

The CUDA runtime gained streams/events, allocation/peak tracking and
launch validation, and every kernel has a hardware-gated equivalence test
in `tests/gpu/cuda_validation.rs`. **No GPU was available in the build
environment, so the table above is unchanged: no kernel was executed and
no VRAM/throughput number is claimed.** Run the suite on a T4 with:

```bash
cargo test -p t4-testsuite --test cuda_validation \
  --features t4-kernels/cuda-kernels -- --ignored --nocapture
```

The tests are `#[ignore]`d; a skipped GPU test is reported as ignored,
never as passed.
