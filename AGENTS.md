# AGENTS.md — working on T4

T4 is a Rust workspace: its own tensor engine, autograd, CUDA layer,
trainers, exporters, Python bindings, CLI, and a native desktop app.
There are no PyTorch or Unsloth dependencies.

## Build and test

```bash
cargo build --workspace
cargo test --workspace          # real engines; no mocks
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
```

- MSRV: Rust **1.88** (`rust-version` in the root `Cargo.toml`).
- Workspace version lives in `[workspace.package]`; all crates inherit it.
  Bump it there and in `python/pyproject.toml` + `python/t4/__init__.py`.
- The CPU engine is the reference path. CUDA is optional and must always
  degrade to a clear error, never a panic or a fake device.

## Desktop app (`crates/t4-studio`)

```bash
cargo run -p t4-studio                 # window
cargo run -p t4-studio -- --selftest   # headless demo fine-tune + GGUF
cargo test -p t4-studio                # includes offscreen UI render tests
```

- `eframe`/`egui` 0.29, glow backend, `default-features = false` plus
  `glow`, `default_fonts`, `x11`, `wayland`. Do not add `winit/default`
  as a workspace dependency feature (Cargo rejects slashes there).
- UI code lives in `app.rs`; reusable widgets in `widgets.rs`; colors in
  `theme.rs`; persisted settings in `settings.rs`; the worker-thread
  pipeline in `pipeline.rs`. Keep rendering and training separate: the
  worker sends `WorkerMsg`s, the UI drains them each frame.
- `StudioApp::draw` is reachable from the crate's tests so they can render every
  page into an offscreen `egui::Context`. Add a render test when adding a
  page or a stateful widget.
- The app must never block the UI thread on training, file dialogs, or
  network (there are no network calls).

## Demo workspace

`t4 demo --out DIR` writes a real Qwen2-shaped checkpoint
(`t4_models::demo`) and JSONL data (`t4_data::demo`). It is the shared
fixture for the CLI, Studio and tests; keep it small (2 layers, hidden
16, vocab 97) and keep the tokenizer real.

## Portability rules

- Build paths with `std::path::Path::join`, never `format!("{dir}/file")`.
- CUDA loading goes through `libloading`; library names are
  `nvcuda.dll`, `libcuda.dylib`, `libcuda.so.1`/`libcuda.so`.
- Do not read `/proc` outside Linux; see `examples/src/bin/leak_probe.rs`
  for the `ps` fallback.
- CI-relevant cross-checks:
  `cargo check --target x86_64-pc-windows-gnu -p t4-cli -p t4-studio`
  and
  `cargo check --target aarch64-apple-darwin -p t4-cli -p t4-studio`.

## Installers

- `scripts/install.sh` — Linux/macOS; prefix install, desktop entry/SVG
  icon or `.app` bundle, `--uninstall`, `--purge`, `--python`.
- `scripts/install.ps1` — Windows; `%LOCALAPPDATA%\T4`, Start Menu
  shortcut, user PATH, `-Uninstall`, `-Purge`, `-Python`.
- Test the Unix installer into a temporary prefix before shipping:
  `XDG_DATA_HOME=/tmp/t4/share ./scripts/install.sh --prefix /tmp/t4`.

## Gotchas

- `t4-memory` tests share global pool stats; they take a mutex guard.
- `Trainer::train_with_callback` reports per micro-batch progress and
  honors `TrainControl::Stop`; the final checkpoint is still written.
- Safetensors exports copy the tokenizer via
  `t4_models::export::copy_tokenizer`; do not hand-roll the file list.
- `t4-studio` is a binary crate; its tests live in the module files.
