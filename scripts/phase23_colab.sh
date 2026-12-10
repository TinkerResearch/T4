#!/usr/bin/env bash
# Phase 23 — end-to-end GPU training validation (Tesla T4 / sm_75).
#
# Runs the whole Phase 23 acceptance on a real CUDA host:
#   1. GPU + nvcc environment detection (and sm_75 verification);
#   2. a build with `cuda-kernels` enabled;
#   3. every existing CUDA suite (cuda_validation with `--ignored`, plus
#      gpu_smoke, phase3/6/7/8);
#   4. the Phase 23 device-training suite (strict: no silent skips);
#   5. a real tiny transformer training run (full FT, LoRA, NF4 QLoRA) that
#      writes a machine-readable JSON report.
#
# The summary reports exact passed/failed/ignored/skipped counts. Any
# ignored or skipped test fails the run: on a validated T4 host with
# `cuda-kernels` nothing may be skipped.
#
# Exit code: 0 only if every step passed. Usage:
#
#   ./scripts/phase23_colab.sh            # full run
#   T4_ALLOW_OTHER_GPU=1 ./scripts/phase23_colab.sh   # skip the sm_75 check
#
# The repo root is the directory above this script; override with T4_ROOT.

set -uo pipefail

T4_ROOT="${T4_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$T4_ROOT" || exit 2

FEATURE="t4-kernels/cuda-kernels"
REPORT="${T4_REPORT:-$T4_ROOT/phase23_gpu_report.json}"
FAILED=0
declare -a RESULTS=()

step() { printf '\n=== %s ===\n' "$*"; }
record() { RESULTS+=("$1: $2"); if [ "$2" != "PASS" ]; then FAILED=1; fi; }
run() { # run <label> <cmd...>
  local label="$1"; shift
  step "$label"
  if "$@"; then record "$label" "PASS"; else record "$label" "FAIL"; fi
}

# --- 1. environment ---------------------------------------------------------
step "GPU environment"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "FATAL: nvidia-smi not found — no NVIDIA GPU on this host."
  exit 2
fi
nvidia-smi || { echo "FATAL: nvidia-smi failed"; exit 2; }
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
GPU_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ')
echo "GPU: $GPU_NAME (compute capability ${GPU_CAP:-unknown})"
if [ -z "${GPU_CAP:-}" ]; then
  # Older drivers do not expose compute_cap; derive it from the name.
  case "$GPU_NAME" in
    *"Tesla T4"*) GPU_CAP="7.5" ;;
    *) GPU_CAP="unknown" ;;
  esac
fi
if [ "$GPU_CAP" != "7.5" ] && [ "${T4_ALLOW_OTHER_GPU:-0}" != "1" ]; then
  echo "FATAL: Phase 23 validation targets sm_75 (Tesla T4); this host reports $GPU_CAP."
  echo "       Set T4_ALLOW_OTHER_GPU=1 to run anyway (the kernels are portable, the"
  echo "       acceptance numbers in the docs are not)."
  exit 2
fi

if command -v nvcc >/dev/null 2>&1; then
  nvcc --version
else
  if [ -x /usr/local/cuda/bin/nvcc ]; then
    export PATH="/usr/local/cuda/bin:$PATH"
    nvcc --version
  else
    echo "FATAL: nvcc not found — install the CUDA toolkit (Colab ships it at /usr/local/cuda)."
    exit 2
  fi
fi

if ! command -v cargo >/dev/null 2>&1; then
  step "Installing Rust 1.94"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.94.0
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi
cargo --version
rustc --version

# --- 2. build with the kernels ---------------------------------------------
run "build (cuda-kernels)" cargo build --release -p t4-kernels --features "$FEATURE"

# --- 3+4. GPU suites -------------------------------------------------------
# `cuda_validation` is the one suite whose tests are `#[ignore]`d: without
# `--ignored` the harness runs zero tests and reports "ok", which is exactly
# the silent pass this script must not produce. Every other GPU suite
# self-skips (and prints `SKIP`), which is counted below and fails the run:
# on a validated T4 host with `cuda-kernels` nothing may skip.
TOTAL_PASSED=0
TOTAL_FAILED=0
TOTAL_IGNORED=0
TOTAL_SKIPPED=0

run_gpu_suite() { # run_gpu_suite <suite> <harness flags>
  local suite="$1"
  local flags="$2"
  step "$suite"
  local log
  log="$(mktemp)"
  local status="PASS"
  # shellcheck disable=SC2086
  if ! T4_REQUIRE_GPU=1 cargo test --release -p t4-testsuite --features "$FEATURE" \
       --test "$suite" -- $flags >"$log" 2>&1; then
    status="FAIL"
  fi
  cat "$log"
  local p f i
  read -r p f i < <(awk '/^test result:/ {p = $4; f = $6; i = $8} END {print p + 0, f + 0, i + 0}' "$log")
  p="${p:-0}"; f="${f:-0}"; i="${i:-0}"
  local skipped
  skipped="$(grep -c 'SKIP' "$log" || true)"
  TOTAL_PASSED=$((TOTAL_PASSED + p))
  TOTAL_FAILED=$((TOTAL_FAILED + f))
  TOTAL_IGNORED=$((TOTAL_IGNORED + i))
  TOTAL_SKIPPED=$((TOTAL_SKIPPED + skipped))
  local counts="passed=$p failed=$f ignored=$i skipped=$skipped"
  if [ "$status" = "PASS" ] && [ "$f" -eq 0 ] && [ "$i" -eq 0 ] && [ "$skipped" -eq 0 ]; then
    RESULTS+=("$suite: PASS ($counts)")
  else
    RESULTS+=("$suite: FAIL ($counts)")
    FAILED=1
  fi
  rm -f "$log"
}

run_gpu_suite cuda_validation "--ignored --nocapture --test-threads=1"
for suite in gpu_smoke gpu_phase3 gpu_phase6 gpu_phase7 gpu_phase8; do
  run_gpu_suite "$suite" "--nocapture"
done
run_gpu_suite gpu_phase23 "--nocapture --test-threads=1"

# --- 5. real training report ----------------------------------------------
step "phase23_gpu_report (full FT + LoRA + NF4 QLoRA + checkpoint)"
if cargo run --release -p t4-examples --features "$FEATURE" \
     --bin phase23_gpu_report -- --out "$REPORT"; then
  record "phase23_gpu_report" "PASS"
else
  record "phase23_gpu_report" "FAIL"
fi

# The binary exits nonzero on its own checks, but the report is the artifact:
# verify it here too, so a "status: fail" or a mode short of its optimizer-step
# floor can never slip through on a zero exit code.
verify_report() {
  step "report verification ($REPORT)"
  python3 - "$REPORT" <<'PY'
import json
import sys

path = sys.argv[1]
try:
    with open(path) as fh:
        report = json.load(fh)
except Exception as exc:  # missing or unparsable report
    print(f"FAIL: cannot read {path}: {exc}")
    sys.exit(1)

problems = []
if report.get("status") != "pass":
    problems.append(f"status={report.get('status')!r} failures={report.get('failures')}")

required = {"full_finetuning": 3, "lora": 2, "qlora_nf4": 2}
for key, minimum in required.items():
    run = report.get(key) or {}
    steps = run.get("optimizer_steps", run.get("steps_done", 0))
    print(f"{key}: {steps} optimizer step(s), {minimum} required, "
          f"micro-batches={run.get('micro_batches')}/{run.get('batches')}, "
          f"grad_norm={run.get('final_grad_norm')}")
    if steps < minimum:
        problems.append(f"{key}: {steps} optimizer step(s) < {minimum}")
    for flag in ("losses_finite", "grad_norm_finite", "weights_changed",
                 "all_params_on_device"):
        if not run.get(flag):
            problems.append(f"{key}: {flag} is false")
    if run.get("micro_batches") != run.get("batches"):
        problems.append(f"{key}: consumed {run.get('micro_batches')} micro-batches "
                        f"from {run.get('batches')} batches")

mem = report.get("memory_after_cleanup") or {}
print(f"memory after cleanup: {mem}")
if not mem.get("returned_to_baseline"):
    problems.append(f"device memory did not return to its baseline: {mem}")
if mem.get("accounting_errors", 0) != 0:
    problems.append(f"unbalanced CUDA frees: {mem.get('accounting_errors')}")

ckpt = report.get("checkpoint") or {}
if not ckpt.get("resumed_step_ok"):
    problems.append(f"checkpoint round-trip failed: {ckpt}")

if problems:
    print("\nREPORT VERIFICATION: FAILED")
    for p in problems:
        print(f"  - {p}")
    sys.exit(1)
print("\nREPORT VERIFICATION: PASSED")
PY
}

if verify_report; then
  record "report verification" "PASS"
else
  record "report verification" "FAIL"
fi

step "GPU memory after the run"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv

step "Summary"
for r in "${RESULTS[@]}"; do echo "  $r"; done
echo
echo "GPU test totals: passed=$TOTAL_PASSED failed=$TOTAL_FAILED ignored=$TOTAL_IGNORED skipped=$TOTAL_SKIPPED"
if [ -f "$REPORT" ]; then
  echo
  echo "Machine-readable report: $REPORT"
fi
if [ "$FAILED" -ne 0 ] || [ "$TOTAL_PASSED" -eq 0 ] \
   || [ "$TOTAL_FAILED" -ne 0 ] || [ "$TOTAL_SKIPPED" -ne 0 ] \
   || [ "$TOTAL_IGNORED" -ne 0 ]; then
  echo
  echo "PHASE 23 VALIDATION: FAILED"
  exit 1
fi
echo
echo "PHASE 23 VALIDATION: PASSED"
