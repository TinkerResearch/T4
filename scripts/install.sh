#!/usr/bin/env bash
# T4 installer for Linux and macOS.
#
# Builds the CLI and the Studio from source, then installs them under a
# prefix (default: ~/.local). Nothing is downloaded except Cargo
# dependencies; no account is required.
#
#   ./scripts/install.sh                 # CLI + Studio
#   ./scripts/install.sh --no-studio     # CLI only
#   ./scripts/install.sh --python        # also pip-install the Python wheel
#   ./scripts/install.sh --uninstall
#
# Requirements: Rust 1.88+ (https://rustup.rs), Trunk 0.22+ and a C
# toolchain. The CUDA layer loads the NVIDIA driver at runtime, so CUDA is
# optional.

set -eu

PREFIX="${T4_PREFIX:-$HOME/.local}"
WITH_STUDIO=1
WITH_PYTHON=0
UNINSTALL=0
PURGE=0

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    cat <<'TXT'

Options:
  --prefix DIR     Install prefix (default: $T4_PREFIX or ~/.local).
  --no-studio      Skip the desktop app.
  --python         pip-install the Python package after building.
  --uninstall      Remove the installed binaries and desktop entries.
  --purge          With --uninstall, also remove T4 Studio settings.
  -h, --help       Show this help.
TXT
}

while [ $# -gt 0 ]; do
    case "$1" in
        --prefix) PREFIX="${2:?--prefix needs a directory}"; shift 2 ;;
        --no-studio) WITH_STUDIO=0; shift ;;
        --python) WITH_PYTHON=1; shift ;;
        --uninstall) UNINSTALL=1; shift ;;
        --purge) PURGE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

BINDIR="$PREFIX/bin"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
DESKTOP_DIR="$DATA_HOME/applications"
ICON_DIR="$DATA_HOME/icons/hicolor/scalable/apps"
MAC_APP="$PREFIX/Applications/T4 Studio.app"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/Cargo.toml" | head -1)"

say() { printf '  %s\n' "$*"; }
step() { printf '\n\033[1;32m==>\033[0m %s\n' "$*"; }

remove_entries() {
    rm -f "$BINDIR/t4" "$BINDIR/t4-studio"
    rm -f "$DESKTOP_DIR/t4-studio.desktop"
    rm -f "$ICON_DIR/t4-studio.svg"
    rm -rf "$MAC_APP"
}

if [ "$UNINSTALL" = 1 ]; then
    step "Removing T4 from $PREFIX"
    remove_entries
    if [ "$PURGE" = 1 ]; then
        case "$(uname -s)" in
            Darwin) rm -rf "$HOME/Library/Application Support/t4-studio" ;;
            *) rm -rf "${XDG_CONFIG_HOME:-$HOME/.config}/t4-studio" ;;
        esac
        say "Removed Studio settings"
    fi
    say "Done. Your datasets and checkpoints were left untouched."
    exit 0
fi

case "$(uname -s)" in
    Linux|Darwin) ;;
    *) echo "This script supports Linux and macOS. On Windows use scripts/install.ps1." >&2; exit 1 ;;
esac

if ! command -v cargo >/dev/null 2>&1; then
    cat >&2 <<'TXT'
cargo was not found. Install the Rust toolchain first:

    https://rustup.rs

Then re-run this script. (T4 builds its own tensor engine; no Python
training stack is required.)
TXT
    exit 1
fi

cd "$ROOT"

if [ "$WITH_STUDIO" = 1 ]; then
    if ! command -v trunk >/dev/null 2>&1; then
        cat >&2 <<'TXT'
trunk was not found. It builds the T4 Studio Leptos frontend:

    cargo install trunk --locked --version 0.22.2

Install it, then re-run this script (or pass --no-studio for the CLI only).
TXT
        exit 1
    fi
    if command -v rustup >/dev/null 2>&1; then
        rustup target add wasm32-unknown-unknown >/dev/null 2>&1 || true
    fi
    step "Building the T4 Studio frontend"
    (cd "$ROOT/crates/t4-studio-ui" && trunk build --release --dist ../t4-studio/dist)
fi

step "Building T4 $VERSION (release)"
if [ "$WITH_STUDIO" = 1 ]; then
    cargo build --release --locked -p t4-cli -p t4-studio
else
    cargo build --release --locked -p t4-cli
fi

step "Installing into $PREFIX"
mkdir -p "$BINDIR"
install -m 755 target/release/t4 "$BINDIR/t4"
say "$BINDIR/t4"

if [ "$WITH_STUDIO" = 1 ]; then
    install -m 755 target/release/t4-studio "$BINDIR/t4-studio"
    say "$BINDIR/t4-studio"

    if [ "$(uname -s)" = "Darwin" ]; then
        mkdir -p "$MAC_APP/Contents/MacOS"
        cp target/release/t4-studio "$MAC_APP/Contents/MacOS/t4-studio"
        cat > "$MAC_APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>T4 Studio</string>
  <key>CFBundleDisplayName</key><string>T4 Studio</string>
  <key>CFBundleIdentifier</key><string>dev.t4.studio</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleExecutable</key><string>t4-studio</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
        say "$MAC_APP"
    else
        mkdir -p "$DESKTOP_DIR" "$ICON_DIR"
        cat > "$ICON_DIR/t4-studio.svg" <<'SVG'
<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">
  <rect x="2" y="2" width="60" height="60" rx="14" fill="#10161b" stroke="#2a3a34" stroke-width="2"/>
  <g fill="#3ddc97">
    <rect x="12" y="18" width="20" height="5" rx="1"/>
    <rect x="19" y="18" width="6" height="28" rx="1"/>
    <rect x="38" y="18" width="6" height="28" rx="1"/>
    <rect x="32" y="33" width="21" height="5" rx="1"/>
    <rect x="47" y="18" width="6" height="28" rx="1"/>
  </g>
</svg>
SVG
        cat > "$DESKTOP_DIR/t4-studio.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=T4 Studio
Comment=Fine-tune LLMs locally
Exec=$BINDIR/t4-studio
Icon=t4-studio
Terminal=false
Categories=Development;Science;Education;
Keywords=LLM;fine-tuning;LoRA;QLoRA;training;
DESKTOP
        say "$DESKTOP_DIR/t4-studio.desktop"
    fi
fi

if [ "$WITH_PYTHON" = 1 ]; then
    step "Installing the Python package"
    if ! command -v python3 >/dev/null 2>&1; then
        echo "python3 not found; skipping the Python package." >&2
    else
        python3 -m pip install --user "$ROOT/python"
    fi
fi

case ":$PATH:" in
    *":$BINDIR:"*) ;;
    *)
        printf '\nAdd %s to your PATH:\n\n    export PATH="%s:$PATH"\n' "$BINDIR" "$BINDIR"
        ;;
esac

step "Installed"
"$BINDIR/t4" --version
if [ "$WITH_STUDIO" = 1 ]; then
    "$BINDIR/t4-studio" --version
fi
say "Start the app with: t4-studio"
say "Try the zero-download demo: t4 demo --out t4-demo"
