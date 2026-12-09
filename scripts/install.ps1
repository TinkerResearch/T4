# T4 installer for Windows (PowerShell 5.1+).
#
# Builds the CLI and the Studio from source and installs them under
# %LOCALAPPDATA%\T4 by default. No account is required and nothing is
# downloaded except Cargo dependencies.
#
#   .\scripts\install.ps1                 # CLI + Studio
#   .\scripts\install.ps1 -NoStudio       # CLI only
#   .\scripts\install.ps1 -NoPath         # do not touch the user PATH
#   .\scripts\install.ps1 -Python         # also pip-install the Python package
#   .\scripts\install.ps1 -Uninstall
#
# Requirements: Rust 1.88+ (https://rustup.rs), Trunk 0.22+, the MSVC
# build tools, and an NVIDIA driver only if you want GPU acceleration. The
# CPU backend needs no CUDA toolkit.

[CmdletBinding()]
param(
    [string]$Prefix = (Join-Path $env:LOCALAPPDATA "T4"),
    [switch]$NoStudio,
    [switch]$NoPath,
    [switch]$NoShortcut,
    [switch]$Python,
    [switch]$Uninstall,
    [switch]$Purge,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$Text) {
    Write-Host ""
    Write-Host "==> $Text" -ForegroundColor Green
}

function Write-Item([string]$Text) {
    Write-Host "  $Text"
}

if ($Help) {
    Get-Content $PSCommandPath | Select-Object -First 18 | ForEach-Object {
        $_ -replace '^# ?', ''
    }
    exit 0
}

$BinDir = Join-Path $Prefix "bin"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$CargoToml = Join-Path $Root "Cargo.toml"
$Version = (Select-String -Path $CargoToml -Pattern '^version = "(.*)"' |
    Select-Object -First 1).Matches.Groups[1].Value
$StartMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
$Shortcut = Join-Path $StartMenu "T4 Studio.lnk"
$SettingsDir = Join-Path $env:APPDATA "t4-studio"

function Remove-FromUserPath([string]$Entry) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ([string]::IsNullOrEmpty($userPath)) { return }
    $parts = $userPath -split ';' | Where-Object { $_ -and $_ -ne $Entry }
    [Environment]::SetEnvironmentVariable("Path", ($parts -join ';'), "User")
}

if ($Uninstall) {
    Write-Step "Removing T4 from $Prefix"
    Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $BinDir "t4.exe")
    Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $BinDir "t4-studio.exe")
    Remove-Item -Force -ErrorAction SilentlyContinue $Shortcut
    if (-not $NoPath) { Remove-FromUserPath $BinDir }
    if ($Purge) {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $SettingsDir
        Write-Item "Removed Studio settings"
    }
    Write-Item "Done. Your datasets and checkpoints were left untouched."
    exit 0
}

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Host "cargo was not found. Install the Rust toolchain first:" -ForegroundColor Red
    Write-Host ""
    Write-Host "    https://rustup.rs"
    Write-Host ""
    Write-Host "Then open a new terminal and re-run this script."
    exit 1
}

Push-Location $Root
try {
    if (-not $NoStudio) {
        if (-not (Get-Command trunk -ErrorAction SilentlyContinue)) {
            Write-Host "trunk was not found. It builds the T4 Studio Leptos frontend:" -ForegroundColor Red
            Write-Host ""
            Write-Host "    cargo install trunk --locked --version 0.22.2"
            Write-Host ""
            Write-Host "Install it, then re-run this script (or pass -NoStudio for the CLI only)."
            exit 1
        }
        if (Get-Command rustup -ErrorAction SilentlyContinue) {
            & rustup target add wasm32-unknown-unknown | Out-Null
        }
        Write-Step "Building the T4 Studio frontend"
        Push-Location (Join-Path $Root "crates\t4-studio-ui")
        try {
            & trunk build --release --dist ../t4-studio/dist
            if ($LASTEXITCODE -ne 0) { throw "trunk build failed with exit code $LASTEXITCODE" }
        } finally {
            Pop-Location
        }
    }

    Write-Step "Building T4 $Version (release)"
    if ($NoStudio) {
        & cargo build --release --locked -p t4-cli
    } else {
        & cargo build --release --locked -p t4-cli -p t4-studio
    }
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }

    Write-Step "Installing into $Prefix"
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    Copy-Item -Force (Join-Path $Root "target\release\t4.exe") (Join-Path $BinDir "t4.exe")
    Write-Item (Join-Path $BinDir "t4.exe")

    if (-not $NoStudio) {
        Copy-Item -Force (Join-Path $Root "target\release\t4-studio.exe") (Join-Path $BinDir "t4-studio.exe")
        Write-Item (Join-Path $BinDir "t4-studio.exe")

        if (-not $NoShortcut) {
            New-Item -ItemType Directory -Force -Path $StartMenu | Out-Null
            $shell = New-Object -ComObject WScript.Shell
            $link = $shell.CreateShortcut($Shortcut)
            $link.TargetPath = Join-Path $BinDir "t4-studio.exe"
            $link.WorkingDirectory = $Prefix
            $link.Description = "Fine-tune LLMs locally with T4"
            $link.Save()
            Write-Item $Shortcut
        }
    }

    if (-not $NoPath) {
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        $already = ($userPath -split ';') -contains $BinDir
        if (-not $already) {
            $newPath = if ([string]::IsNullOrEmpty($userPath)) { $BinDir } else { "$userPath;$BinDir" }
            [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
            $env:Path = "$env:Path;$BinDir"
            Write-Item "Added $BinDir to the user PATH (open a new terminal to pick it up)"
        }
    }

    if ($Python) {
        Write-Step "Installing the Python package"
        if (Get-Command python -ErrorAction SilentlyContinue) {
            & python -m pip install --user (Join-Path $Root "python")
            if ($LASTEXITCODE -ne 0) { throw "pip install failed with exit code $LASTEXITCODE" }
        } else {
            Write-Host "python not found; skipping the Python package." -ForegroundColor Yellow
        }
    }
} finally {
    Pop-Location
}

Write-Step "Installed"
& (Join-Path $BinDir "t4.exe") --version
if (-not $NoStudio) {
    & (Join-Path $BinDir "t4-studio.exe") --version
}
Write-Item "Start the app from the Start Menu or with: t4-studio"
Write-Item "Try the zero-download demo: t4 demo --out t4-demo"
