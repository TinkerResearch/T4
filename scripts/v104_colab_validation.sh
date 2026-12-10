#!/usr/bin/env bash
# T4 v1.0.4 release validation — CPU gates here, GPU gates on a Tesla T4.
#
#   ./scripts/v104_colab_validation.sh              # CPU gates; GPU gates if a GPU is present
#   T4_REQUIRE_GPU=1 ./scripts/v104_colab_validation.sh   # fail instead of skipping the GPU gates
#   T4_SKIP_CPU=1   ./scripts/v104_colab_validation.sh    # GPU gates only (fast re-run)
#
# What it does:
#   1. toolchain report (rustc/cargo/python);
#   2. CPU gates: `cargo fmt --check`, `cargo check --workspace`,
#      `cargo test --workspace` (exact pass/fail counts parsed from the harness);
#   3. CLI gates: demo workspace -> LoRA train -> QLoRA (NF4 + double quant)
#      train -> checkpoint resume -> GGUF export, plus the v1.0.4 strict-flag
#      refusal (an unknown flag must exit non-zero, not train with defaults);
#   4. Python gates: build the wheel with maturin, install it, run the four
#      binding suites against the demo checkpoint;
#   5. GPU gates: `scripts/phase23_colab.sh` (CUDA validation, gpu_smoke,
#      phase3/6/7/8, phase23 device training, memory cleanup, report checks).
#      Skipped with an explicit note when no NVIDIA GPU is present, unless
#      T4_REQUIRE_GPU=1.
#
# The summary is printed and written as JSON (`v104_validation_report.json`
# by default, override with T4_REPORT). Exit code 0 only if every gate that
# ran passed. A skipped GPU gate is reported as "skip", never as a pass.

set -uo pipefail

T4_ROOT="${T4_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$T4_ROOT" || exit 2

REPORT="${T4_REPORT:-$T4_ROOT/v104_validation_report.json}"
WORK="${T4_WORK:-$(mktemp -d)}"
mkdir -p "$WORK"
FEATURE="t4-kernels/cuda-kernels"
FAILED=0
declare -a ROWS=()

step() { printf '\n=== %s ===\n' "$*"; }
record() { # record <gate> <PASS|FAIL|SKIP> <detail>
  ROWS+=("$1|$2|$3")
  printf '  %-34s %-4s %s\n' "$1" "$2" "$3"
  if [ "$2" = "FAIL" ]; then FAILED=1; fi
}
run_gate() { # run_gate <gate> <cmd...>
  local gate="$1"; shift
  step "$gate"
  if "$@"; then record "$gate" PASS ""; else record "$gate" FAIL "see the log above"; fi
}

# --- 0. toolchain -----------------------------------------------------------
step "Toolchain"
rustc --version || true
cargo --version || true
python3 --version || true
GPU_PRESENT=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -q GPU; then
  GPU_PRESENT=1
  nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
else
  echo "no NVIDIA GPU visible (nvidia-smi missing or reports no device)"
fi
echo "work directory: $WORK"

# --- 1. CPU gates -----------------------------------------------------------
if [ "${T4_SKIP_CPU:-0}" != "1" ]; then
  run_gate "cargo fmt --check" cargo fmt --all --check
  run_gate "cargo check --workspace" cargo check --workspace

  # `t4-studio` links GTK/WebKit. On a headless box without the dev packages
  # the test binary cannot link, so exclude it explicitly instead of failing
  # the whole gate on a missing system library.
  TEST_TARGETS=(--workspace)
  TEST_NOTE=""
  if ! pkg-config --exists gtk+-3.0 2>/dev/null && ! ldconfig -p 2>/dev/null | grep -q "libgtk-3\.so"; then
    TEST_TARGETS=(--workspace --exclude t4-studio)
    TEST_NOTE=" (t4-studio excluded: GTK dev libs missing)"
    echo "note: GTK/WebKit dev libraries not found; t4-studio tests are excluded"
  fi

  step "cargo test --workspace"
  TEST_LOG="$WORK/cargo-test.log"
  if cargo test "${TEST_TARGETS[@]}" >"$TEST_LOG" 2>&1; then
    read -r p f i < <(awk '/^test result:/ {p += $4; f += $6; i += $8} END {print p + 0, f + 0, i + 0}' "$TEST_LOG")
    tail -n 5 "$TEST_LOG"
    if [ "${f:-1}" -eq 0 ] && [ "${p:-0}" -gt 0 ]; then
      record "cargo test --workspace" PASS "passed=$p failed=$f ignored=$i$TEST_NOTE"
    else
      record "cargo test --workspace" FAIL "passed=$p failed=$f ignored=$i$TEST_NOTE"
    fi
  else
    tail -n 40 "$TEST_LOG"
    record "cargo test --workspace" FAIL "the harness exited non-zero"
  fi

  # --- 2. CLI gates ---------------------------------------------------------
  step "CLI: build + demo workspace"
  if cargo build --release -p t4-cli; then
    T4="$T4_ROOT/target/release/t4"
    DEMO="$WORK/demo"
    if "$T4" demo --out "$DEMO"; then
      record "cli demo" PASS ""
    else
      record "cli demo" FAIL ""
    fi

    MODEL="$DEMO/model"
    DATA="$DEMO/dataset.jsonl"

    step "CLI: LoRA train"
    if "$T4" train --model "$MODEL" --data "$DATA" --mode lora --epochs 2 \
         --batch-size 2 --grad-accum 2 --seq-len 16 --out "$WORK/lora" | tee "$WORK/lora.log" \
       && grep -q "epoch mean losses" "$WORK/lora.log"; then
      record "cli train (lora)" PASS "$(grep 'epoch mean losses' "$WORK/lora.log" | head -n1)"
    else
      record "cli train (lora)" FAIL ""
    fi

    step "CLI: QLoRA (NF4 + double quant) train, then resume"
    QLORA_LOG="$WORK/qlora.log"
    if "$T4" train --model "$MODEL" --data "$DATA" --mode qlora --qlora-dq \
         --epochs 1 --batch-size 2 --grad-accum 2 --seq-len 16 --out "$WORK/qlora" \
         >"$QLORA_LOG" 2>&1; then
      record "cli train (qlora nf4 dq)" PASS "$(grep 'epoch mean losses' "$QLORA_LOG" | head -n1)"
    else
      tail -n 20 "$QLORA_LOG"
      record "cli train (qlora nf4 dq)" FAIL ""
    fi
    CKPT="$(ls -d "$WORK"/qlora/checkpoint-* 2>/dev/null | sort -V | tail -n1)"
    if [ -n "${CKPT:-}" ] && "$T4" train --model "$MODEL" --data "$DATA" --mode qlora \
         --qlora-dq --epochs 1 --batch-size 2 --grad-accum 2 --seq-len 16 \
         --out "$WORK/qlora" >"$WORK/resume.log" 2>&1; then
      if grep -q "resumed from $CKPT" "$WORK/resume.log"; then
        record "cli checkpoint resume" PASS "resumed from $(basename "$CKPT")"
      else
        cat "$WORK/resume.log"
        record "cli checkpoint resume" FAIL "no 'resumed from' line"
      fi
    else
      cat "$WORK/resume.log" 2>/dev/null
      record "cli checkpoint resume" FAIL ""
    fi

    step "CLI: strict flags (v1.0.4)"
    # `--assistant-only` is not a flag; it must be refused, not silently
    # swallow `--epochs` and train with defaults.
    if "$T4" train --model "$MODEL" --data "$DATA" --assistant-only --epochs 1 \
         --out "$WORK/strict" >"$WORK/strict.log" 2>&1; then
      record "cli strict flags" FAIL "an unknown flag was accepted"
    elif grep -q "unknown flag --assistant-only" "$WORK/strict.log" \
         && [ ! -d "$WORK/strict" ]; then
      record "cli strict flags" PASS "unknown flag refused, nothing trained"
    else
      cat "$WORK/strict.log"
      record "cli strict flags" FAIL "wrong error or a partial run"
    fi

    step "CLI: GGUF export of the base + trained adapter"
    if "$T4" export --model "$MODEL" --adapter "$WORK/lora/adapter" \
         --out "$WORK/model.gguf" --format gguf >"$WORK/gguf.log" 2>&1 \
       && [ -s "$WORK/model.gguf" ]; then
      record "cli export (gguf)" PASS "$(stat -c%s "$WORK/model.gguf") bytes"
    else
      tail -n 10 "$WORK/gguf.log"
      record "cli export (gguf)" FAIL ""
    fi
  else
    record "cli build" FAIL ""
  fi

  # --- 3. Python gates ------------------------------------------------------
  step "Python: wheel + binding suites"
  if python3 -m maturin --version >/dev/null 2>&1 || command -v maturin >/dev/null 2>&1; then
    MATURIN="python3 -m maturin"
    command -v maturin >/dev/null 2>&1 && MATURIN="maturin"
    if (cd python && $MATURIN build --release >"$WORK/maturin.log" 2>&1); then
      WHEEL="$(ls -t "$T4_ROOT"/target/wheels/t4-*.whl | head -n1)"
      if pip install --force-reinstall --no-deps "$WHEEL" >"$WORK/pip.log" 2>&1; then
        record "python wheel" PASS "$(basename "$WHEEL")"
        PY_FIXTURE="$WORK/demo/model"
        cp "$WORK/demo/dataset.jsonl" "$PY_FIXTURE/dataset.jsonl" 2>/dev/null
        if python3 tests/python_smoke.py >"$WORK/py-smoke.log" 2>&1; then
          record "python smoke" PASS ""
        else
          tail -n 20 "$WORK/py-smoke.log"
          record "python smoke" FAIL ""
        fi
        for suite in python_model_api python_v102 python_rl_api; do
          if python3 "tests/$suite.py" "$PY_FIXTURE" >"$WORK/py-$suite.log" 2>&1; then
            record "python $suite" PASS ""
          else
            tail -n 20 "$WORK/py-$suite.log"
            record "python $suite" FAIL ""
          fi
        done
      else
        tail -n 10 "$WORK/pip.log"
        record "python wheel" FAIL "pip install failed"
      fi
    else
      tail -n 20 "$WORK/maturin.log"
      record "python wheel" FAIL "maturin build failed"
    fi
  else
    record "python wheel" SKIP "maturin not installed (pip install maturin)"
  fi
fi

# --- 4. GPU gates -----------------------------------------------------------
step "GPU gates"
if [ "$GPU_PRESENT" -eq 1 ]; then
  if T4_ROOT="$T4_ROOT" "$T4_ROOT/scripts/phase23_colab.sh"; then
    record "phase23 gpu validation" PASS "34/34 suites + report verification"
  else
    record "phase23 gpu validation" FAIL "see the phase23 log above"
  fi
else
  if [ "${T4_REQUIRE_GPU:-0}" = "1" ]; then
    record "phase23 gpu validation" FAIL "T4_REQUIRE_GPU=1 but no NVIDIA GPU is visible"
  else
    record "phase23 gpu validation" SKIP "no NVIDIA GPU in this environment — run on a Tesla T4"
  fi
fi

# --- 5. report --------------------------------------------------------------
step "Summary"
for r in "${ROWS[@]}"; do printf '  %-34s %-4s %s\n' "${r%%|*}" "$(echo "$r" | cut -d'|' -f2)" "$(echo "$r" | cut -d'|' -f3)"; done

python3 - "$REPORT" "${ROWS[@]}" <<'PY'
import json
import sys
import time

path, rows = sys.argv[1], sys.argv[2:]
gates = []
for r in rows:
    name, status, detail = (r.split("|", 2) + ["", ""])[:3]
    gates.append({"gate": name, "status": status.lower(), "detail": detail})
failed = [g["gate"] for g in gates if g["status"] == "fail"]
skipped = [g["gate"] for g in gates if g["status"] == "skip"]
passed = [g["gate"] for g in gates if g["status"] == "pass"]
report = {
    "release": "v1.0.4",
    "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "status": "fail" if failed else ("pass" if passed else "inconclusive"),
    "gates": gates,
    "passed": passed,
    "failed": failed,
    "skipped": skipped,
}
with open(path, "w") as fh:
    json.dump(report, fh, indent=2)
print(f"\nmachine-readable report: {path}")
print(f"gates: {len(passed)} passed, {len(failed)} failed, {len(skipped)} skipped")
PY

if [ "$FAILED" -ne 0 ]; then
  echo
  echo "T4 v1.0.4 VALIDATION: FAILED"
  exit 1
fi
echo
echo "T4 v1.0.4 VALIDATION: PASSED"
exit 0
