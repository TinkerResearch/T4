#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

//! `t4-studio` — the Tauri 2 desktop shell for T4.
//!
//! Run it with no arguments for the window, `--selftest` for a headless
//! end-to-end fine-tune (demo checkpoint → LoRA adapter → GGUF).

const HELP: &str = "\
T4 Studio — native LLM fine-tuning for Windows, macOS and Linux.

USAGE:
    t4-studio              Open the desktop app.
    t4-studio --selftest   Run the full pipeline headlessly and exit.
    t4-studio --version    Print the version.
    t4-studio --help       This text.

The Studio writes a demo checkpoint and dataset on request (Models →
Create demo workspace), so it is usable with no downloads and no account.
";

#[cfg(windows)]
fn attach_parent_console() {
    use windows_sys::Win32::System::Console::{AttachConsole, ATTACH_PARENT_PROCESS};
    // SAFETY: no pointers are passed; this only attaches to an existing console.
    unsafe {
        AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

#[cfg(not(windows))]
fn attach_parent_console() {}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.is_empty() {
        attach_parent_console();
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{HELP}");
        return;
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("t4-studio {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if let Some(unknown) = args.iter().find(|a| {
        !matches!(
            a.as_str(),
            "--selftest" | "--version" | "-V" | "--help" | "-h"
        )
    }) {
        eprintln!("t4-studio: unknown argument `{unknown}`\n\n{HELP}");
        std::process::exit(2);
    }
    if args.iter().any(|a| a == "--selftest") {
        match t4_studio::pipeline::selftest() {
            Ok(report) => {
                println!("{report}");
                return;
            }
            Err(e) => {
                eprintln!("t4-studio self-test failed: {e}");
                std::process::exit(1);
            }
        }
    }

    t4_studio::run();
}
