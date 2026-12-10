# T4

T4 is an open-source LLM training framework built from scratch in Rust, with
Python bindings included. Its own tensor engine, its own autograd, its own CUDA
layer, all the way down — and a native desktop app for people who would rather
not live in a terminal.

**v1.0.4** is the hardening release: no architecture changes and no new
training features. It fixes the defects found in a full audit — strict CLI
flag parsing (a typo used to be swallowed and the run continued with
defaults), adapters following `set_compute_dtype`, idempotent QLoRA
compaction that keeps double-quant metadata, adapter-config validation on
resume, NaN-safe `allclose`, non-finite-safe `blocked_gemm`, and a maturin
configuration that makes the documented wheel build work. The engine,
Python API, CLI surface and checkpoint formats are preserved, including the
conversational QLoRA workflow (`from_pretrained(..., quantization="nf4")` →
`enable_lora` → `Trainer(...).train()` → `save_model`). See
[CHANGELOG.md](CHANGELOG.md) and [RELEASE_v1.0.4.md](RELEASE_v1.0.4.md).

**Status honesty:** the maintainers' Tesla T4 (sm_75) validation of v1.0.3
passed 34/34 suites plus the Phase 23 end-to-end report. This release was
prepared in an environment **without an NVIDIA GPU**, so the CUDA suites
were not re-executed here and nothing in this release changes the CUDA
kernels, the device backend or the launch configuration. Run
`./scripts/v104_colab_validation.sh` on the T4 to re-establish the GPU
result for v1.0.4; it prints and writes a machine-readable JSON report and
exits non-zero on any failure.

---

## Install

```bash
# Linux / macOS
./scripts/install.sh                 # CLI + Studio into ~/.local
./scripts/install.sh --no-studio     # CLI only

# Windows (PowerShell)
.\scripts\install.ps1               # CLI + Studio into %LOCALAPPDATA%\T4
```

Both scripts build release binaries, install them, and wire up a desktop entry
or Start Menu shortcut. They need Rust 1.94+ from <https://rustup.rs>; CUDA is
optional.

## Get started

**Desktop app:**
```bash
cd crates/t4-studio-ui && trunk build --release --dist ../t4-studio/dist && cd ../..
cargo run -p t4-studio
```

Press **Create demo workspace** on the Training page to get a real, tiny
checkpoint and dataset with no download. Then pick LoRA, press Start, and watch
the loss curve. See [docs/src/studio.md](docs/src/studio.md).

**Rust:**
```bash
cargo build          # CPU-only, no CUDA required
cargo test           # the full workspace suite
cargo run -p t4-examples --bin finetune       # train a loaded model end-to-end
cargo run -p t4-examples --bin lora_finetune  # LoRA
cargo run -p t4-examples --bin qlora_finetune # QLoRA
```

**CLI:**
```bash
cargo build -p t4-cli
./target/debug/t4 --help                      # per-command flags, strict parsing
./target/debug/t4 demo --out t4-demo          # tiny trainable checkpoint + data
./target/debug/t4 info
./target/debug/t4 generate --model ./model-dir --text "The capital of France is"
./target/debug/t4 train --model ./model-dir --data data.jsonl --mode lora --epochs 3
./target/debug/t4 export --model ./model-dir --adapter t4-output/adapter --out model.gguf
```

**Python:**
```bash
pip install maturin
cd python && maturin build --release -i python3   # wheel: target/wheels/t4-*.whl
pip install ../target/wheels/t4-*.whl
# for an editable install: cd python && maturin develop --release
```

The `extension-module` PyO3 feature is declared in `python/pyproject.toml`,
so those commands work as written (maturin's manylinux audit rejects a
cdylib that links `libpython`). `cargo test -p t4-python` still links Python
normally.

CI publishes downloadable build artifacts from every `t4-ci` run: Tauri
bundles (`t4-studio-linux-*`, `t4-studio-macos-*`, `t4-studio-windows-*`),
the per-platform CLI binaries (`t4-cli-*`) and the Python wheel
(`t4-python-wheel`). Open the workflow run and use the **Artifacts** section.
A `v*` tag also runs CI and attaches every artifact to that GitHub Release,
so the published releases carry the installers, CLI binaries and wheel.

```python
import t4

# v1.0.2 workflow, preserved in v1.0.3 (CPU-validated; GPU path hardware-gated)
model = t4.T4Model.from_pretrained("./model-dir", quantization="nf4")
model.enable_lora(rank=8, alpha=16.0, dropout=0.05)

trainer = t4.Trainer(
    model=model,
    train_dataset=[{"messages": [{"role": "user", "content": "hi"},
                                 {"role": "assistant", "content": "hello"}]}],
    max_seq_length=64,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    num_train_epochs=1,
    learning_rate=1e-3,
    gradient_checkpointing=True,
    assistant_only_loss=True,
)
run = trainer.train()
print(run["epoch_losses"], run["tokens_per_sec"])
trainer.save_model("./adapter")

# older text-JSONL API still works:
# run = t4.Trainer(model, mode="lora", epochs=3).train("data.jsonl")
```

---

## Platforms

| Component | Linux | macOS | Windows |
| --- | --- | --- | --- |
| CLI (`t4`) | yes | yes | yes |
| Studio (`t4-studio`) | yes | yes | yes |
| Python wheel | manylinux | arm64 / x86_64 | win_amd64 |
| CUDA backend | runtime-loaded* | runtime-loaded* | runtime-loaded* |

The CPU engine is the reference path on all three. The CUDA layer loads
`libcuda.so.1`, `libcuda.dylib` or `nvcuda.dll` at runtime and degrades to CPU
with a clear message when no driver is present.

\* The loader, device enumeration, capability gating, streams/events,
allocation tracking and launch validation are implemented and CPU-side
tested. The CUDA kernels were validated on a Tesla T4 (sm_75) for v1.0.3
(34/34 suites + the Phase 23 end-to-end report, maintainer-reported) and
were **not re-executed** for v1.0.4 (no GPU in this build environment).
The hardware-gated suite `tests/gpu/cuda_validation.rs` is `#[ignore]`d and
never counts as a pass. See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md)
and [RELEASE_v1.0.4.md](RELEASE_v1.0.4.md).

## Docs

- [docs/src/studio.md](docs/src/studio.md): the desktop app and its workflow
- [docs/src/installation.md](docs/src/installation.md): installers and build options
- [docs/src/architecture.md](docs/src/architecture.md): how the crates fit together
- [docs/src/roadmap.md](docs/src/roadmap.md): phase status and what is next
- [docs/src/benchmarks.md](docs/src/benchmarks.md): only numbers we actually measured
- [RELEASE_v1.0.4.md](RELEASE_v1.0.4.md): audit, test report, GPU handoff, known limitations
- [CHANGELOG.md](CHANGELOG.md): release notes

MIT licensed, see [LICENSE](LICENSE) for more information.
