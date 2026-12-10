# Installation

## Prerequisites

- Rust 1.88+ (rustup recommended). No GPU or CUDA toolkit needed for
  the CPU build; an NVIDIA driver is used automatically when present.
- Windows 10/11, macOS 11+, or a current Linux distribution. The Studio
  builds on all three; the CLI is portable Rust.
- Python 3.8+ only for the Python bindings (abi3 extension).

## One-command install

Linux and macOS:

```bash
git clone https://github.com/TinkerResearch/T4.git
cd T4
./scripts/install.sh                 # CLI + Studio, into ~/.local
./scripts/install.sh --no-studio     # CLI only
./scripts/install.sh --python        # also pip-install the Python package
./scripts/install.sh --prefix /opt/t4
./scripts/install.sh --uninstall
```

The installer builds release binaries, installs them under
`$PREFIX/bin`, writes a Linux desktop entry (with icon) or a macOS
`T4 Studio.app` bundle, and prints the `PATH` line if needed. It never
edits your shell profile.

Windows (PowerShell 5.1+):

```powershell
git clone https://github.com/TinkerResearch/T4.git
cd T4
.\scripts\install.ps1                 # CLI + Studio, into %LOCALAPPDATA%\T4
.\scripts\install.ps1 -NoStudio       # CLI only
.\scripts\install.ps1 -Python         # also pip-install the Python package
.\scripts\install.ps1 -Uninstall
```

The Windows installer adds `%LOCALAPPDATA%\T4\bin` to the user `PATH`
and creates a Start Menu shortcut (`-NoPath` / `-NoShortcut` opt out).
If PowerShell blocks local scripts, run it explicitly:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1
```

Either script requires `cargo` on `PATH`; it does not download or run a
Rust installer for you. Install Rust from <https://rustup.rs> first.

## T4 Studio

```bash
cd crates/t4-studio-ui && trunk build --release --dist ../t4-studio/dist && cd ../..
cargo run -p t4-studio                 # the desktop app
cargo run -p t4-studio -- --selftest   # headless end-to-end check
```

See [T4 Studio](studio.md) for the guided workflow. The app is a Tauri 2
window with a pure-Rust Leptos frontend — no JavaScript, Electron, or local
HTTP server.

## Rust library

The crates are workspace-internal; use path dependencies from a checkout,
e.g.:

```toml
[dependencies]
t4-tensor = { path = "../T4/crates/t4-tensor" }
t4-autograd = { path = "../T4/crates/t4-autograd" }
```

## Python package

```bash
pip install maturin
cd python
maturin develop --release --features extension-module   # in a virtualenv
# or build a wheel (the release artifact is built exactly this way):
maturin build --release -i python3 --features extension-module
# -> target/wheels/t4-1.0.4-cp38-abi3-*.whl
```

The `extension-module` feature is the standard PyO3 packaging split:
the wheel's cdylib must not link libpython, while `cargo test
-p t4-python` (without the feature) links it normally.

Manual (no maturin):

```bash
cargo build -p t4-python --release
# Linux
cp target/release/libt4_native.so python/t4/t4_native.abi3.so
# macOS
# cp target/release/libt4_native.dylib python/t4/t4_native.abi3.so
# Windows
# copy target\release\t4_native.dll python\t4\t4_native.pyd
PYTHONPATH=python python3 -c "import t4; print(t4.device_info())"
```

## Optional CUDA components

- `t4-memory` device pool: `--features cuda`
- `t4-kernels` CUDA kernels: `--features cuda-kernels` (requires nvcc;
  set `T4_CUDA_ARCH`, default sm_75). The build path is exercised on
  Linux; the kernels ran on a Tesla T4 (sm_75) for v1.0.3 and were not
  re-executed for v1.0.4 (no GPU in the release environment). Run
  `./scripts/v104_colab_validation.sh` to re-validate on hardware.
- PyPI/Conda publication is not part of this release; the wheel is the
  deliverable.
