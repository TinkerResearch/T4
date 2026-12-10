#!/usr/bin/env bash
# Phase 23 — end-to-end GPU training validation (Tesla T4 / sm_75).
#
# Runs the whole Phase 23 acceptance on a real CUDA host:
#   1. GPU + nvcc environment detection (and sm_75 verification);
#   2. a build with `cuda-kernels` enabled;
#   3. every existing CUDA suite (cuda_validation, gpu_smoke, phase3/6/7/8);
#   4. the new Phase 23 device-training suite (strict: no silent skips);
#   5. a real tiny transformer training run (full FT, LoRA, NF4 QLoRA) that
#      writes a machine-readable JSON report.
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

# --- 3. existing CUDA suites ----------------------------------------------
for suite in cuda_validation gpu_smoke gpu_phase3 gpu_phase6 gpu_phase7 gpu_phase8; do
  run "$suite" cargo test --release -p t4-testsuite --features "$FEATURE" --test "$suite" -- --nocapture
done

# --- 4. Phase 23 device-training suite -------------------------------------
step "gpu_phase23 (strict: T4_REQUIRE_GPU=1)"
if T4_REQUIRE_GPU=1 cargo test --release -p t4-testsuite --features "$FEATURE" \
     --test gpu_phase23 -- --nocapture --test-threads=1; then
  record "gpu_phase23" "PASS"
else
  record "gpu_phase23" "FAIL"
fi

# --- 5. real training report ----------------------------------------------
step "phase23_gpu_report (full FT + LoRA + NF4 QLoRA + checkpoint)"
if cargo run --release -p t4-examples --features "$FEATURE" \
     --bin phase23_gpu_report -- --out "$REPORT"; then
  record "phase23_gpu_report" "PASS"
else
  record "phase23_gpu_report" "FAIL"
fi

step "GPU memory after the run"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv

step "Summary"
for r in "${RESULTS[@]}"; do echo "  $r"; done
if [ -f "$REPORT" ]; then
  echo
  echo "Machine-readable report: $REPORT"
fi
if [ "$FAILED" -ne 0 ]; then
  echo
  echo "PHASE 23 VALIDATION: FAILED"
  exit 1
fi
echo
echo "PHASE 23 VALIDATION: PASSED"
