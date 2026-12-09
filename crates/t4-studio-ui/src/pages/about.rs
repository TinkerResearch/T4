//! About T4: version, runtime, and an honest capability matrix.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{Badge, Icon, Logo, Panel, PanelHead};
use crate::pages::PageHeader;
use crate::services;
use crate::state::{format_bytes, AppCtx, Page, ToastKind};

#[component]
pub fn AboutPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let about = create_rw_signal(None::<t4_studio_api::AboutInfo>);

    spawn_local(async move {
        if let Ok(info) = api::get_about().await {
            about.set(Some(info));
        }
    });

    let diagnostics = move |_| {
        let sys = ctx.system.get_untracked();
        let about = about.get_untracked();
        let text = format!(
            "T4 Studio {}\nBackend: {}\nFrontend: {}\nBuild: {}\nOS: {} {}\nCPU: {}\nThreads: {}\nRAM: {}\nCUDA: {}\nData directory: {}",
            about.as_ref().map(|a| a.version.clone()).unwrap_or_else(|| env!("CARGO_PKG_VERSION").into()),
            about.as_ref().map(|a| a.backend.clone()).unwrap_or_default(),
            about.as_ref().map(|a| a.frontend.clone()).unwrap_or_default(),
            about.as_ref().map(|a| a.build_profile.clone()).unwrap_or_default(),
            sys.as_ref().map(|s| s.os.clone()).unwrap_or_default(),
            sys.as_ref().map(|s| s.arch.clone()).unwrap_or_default(),
            sys.as_ref().and_then(|s| s.cpu_model.clone()).unwrap_or_else(|| "unknown".into()),
            sys.as_ref().map(|s| s.cpu_threads).unwrap_or(0),
            sys.as_ref().and_then(|s| s.total_ram).map(format_bytes).unwrap_or_else(|| "unknown".into()),
            sys.as_ref().map(|s| if s.cuda_available { "available" } else { "unavailable" }).unwrap_or("unknown"),
            sys.as_ref().map(|s| s.data_dir.clone()).unwrap_or_default(),
        );
        services::copy_text(text);
        ctx.toast(ToastKind::Success, "Diagnostics copied");
    };

    let capabilities = [
        (
            "Model loading",
            "GPT-2, Llama, Mistral and Qwen configs; safetensors and shard indexes",
            "CPU-validated",
        ),
        (
            "Supervised fine-tuning",
            "LoRA, QLoRA and full fine-tuning with real loss curves",
            "CPU-validated",
        ),
        (
            "Quantization",
            "INT8, INT4, NF4 and double quantization",
            "CPU-validated",
        ),
        (
            "Training engine",
            "Gradient accumulation, clipping, schedules, eval and early stopping",
            "Available",
        ),
        (
            "Checkpointing",
            "Atomic writes, manifests, bit-exact recovery",
            "Available",
        ),
        (
            "Export",
            "GGUF and Hugging Face safetensors directories",
            "Available",
        ),
        (
            "Evaluation",
            "Held-out cross-entropy and perplexity",
            "Available",
        ),
        (
            "CUDA kernels",
            "Kernels compile and the loader is real",
            "Hardware-gated",
        ),
        (
            "Distributed training",
            "TCP data parallel from the CLI; no Studio launcher",
            "CLI only",
        ),
        (
            "RL and VLM",
            "DPO, GRPO, PPO and vision-language models",
            "Python/CLI",
        ),
    ];

    view! {
        <div class="page about-page">
            <PageHeader
                page=Page::About
                actions=view! {
                    <button class="btn btn-sm btn-secondary" on:click=diagnostics>
                        <Icon name="copy" size=14 />"Copy diagnostics"
                    </button>
                }.into_view()
            />
            <div class="about-hero">
                <div class="about-logo"><Logo width=104 /></div>
                <div class="about-copy">
                    <h2>"T4 Studio"</h2>
                    <p>"A native workspace for fine-tuning, evaluating and exporting language models with the T4 Rust engine."</p>
                    <div class="chip-row">
                        <Badge text=Signal::derive(move || format!("v{}", about.get().map(|a| a.version).unwrap_or_else(|| env!("CARGO_PKG_VERSION").into()))) tone="accent" />
                        <Badge text="Tauri 2" tone="muted" />
                        <Badge text="Leptos / WASM" tone="muted" />
                        <Badge text="MIT" tone="muted" />
                    </div>
                </div>
            </div>

            <div class="about-grid">
                <Panel>
                    <PanelHead title="Runtime" sub="What this window is running" />
                    <div class="panel-body">
                        <div class="config-table">
                            <span>"Backend"</span><span>{move || about.get().map(|a| a.backend).unwrap_or_else(|| "Tauri 2 · Rust".into())}</span>
                            <span>"Frontend"</span><span>{move || about.get().map(|a| a.frontend).unwrap_or_else(|| "Leptos 0.6 · WebAssembly".into())}</span>
                            <span>"Build profile"</span><span>{move || about.get().map(|a| a.build_profile).unwrap_or_else(|| "—".into())}</span>
                            <span>"License"</span><span>{move || about.get().map(|a| a.license).unwrap_or_else(|| "MIT".into())}</span>
                            <span>"Repository"</span><span class="mono">{move || about.get().map(|a| a.repo).unwrap_or_else(|| "https://github.com/TinkerResearch/T4".into())}</span>
                        </div>
                        <p class="hint">"The tensor engine, autograd, tokenizer, trainer and exporters are the same Rust crates used by the T4 CLI and Python bindings. No Python, PyTorch or Node runtime is involved in this window."</p>
                    </div>
                </Panel>
                <Panel>
                    <PanelHead title="This machine" sub="Detected at runtime" />
                    <div class="panel-body">
                        {move || {
                            let Some(sys) = ctx.system.get() else {
                                return view! { <div class="muted small">"Probing the host…"</div> }.into_view();
                            };
                            view! {
                                <div class="config-table">
                                    <span>"Operating system"</span><span>{format!("{} · {}", sys.os, sys.arch)}</span>
                                    <span>"CPU"</span><span>{sys.cpu_model.clone().unwrap_or_else(|| "Unknown".into())}</span>
                                    <span>"Threads"</span><span class="mono">{sys.cpu_threads}</span>
                                    <span>"System RAM"</span><span class="mono">{sys.total_ram.map(format_bytes).unwrap_or_else(|| "Unavailable".into())}</span>
                                    <span>"CUDA"</span><span>{if sys.cuda_available { "Available" } else { "Unavailable" }}</span>
                                    <span>"Data directory"</span><span class="mono">{sys.data_dir.clone()}</span>
                                </div>
                                <p class="hint">{if sys.cuda_available {
                                    "CUDA is enumerated. GPU kernels are implemented but have not been validated on this machine by the Studio."
                                } else {
                                    "No CUDA device was enumerated. Training runs on the CPU reference path; GPU metrics stay unavailable rather than showing zero."
                                }}</p>
                            }.into_view()
                        }}
                    </div>
                </Panel>
            </div>

            <Panel>
                <PanelHead title="Engine capabilities" sub="Status reflects what has actually been validated" />
                <div class="table-wrap">
                    <table class="data compact capability-table">
                        <thead><tr><th>"Area"</th><th>"What it does"</th><th>"Status"</th></tr></thead>
                        <tbody>
                            {capabilities.into_iter().map(|(area, detail, status)| {
                                let tone = match status {
                                    "Available" | "CPU-validated" => "ok",
                                    "Hardware-gated" => "warn",
                                    _ => "muted",
                                };
                                view! {
                                    <tr>
                                        <td class="cell-strong">{area}</td>
                                        <td class="muted">{detail}</td>
                                        <td><Badge text=status tone=tone /></td>
                                    </tr>
                                }
                            }).collect_view()}
                        </tbody>
                    </table>
                </div>
            </Panel>

            <Panel>
                <PanelHead title="Build" sub="For contributors" />
                <div class="panel-body">
                    <div class="build-commands mono">
                        <div>"cd crates/t4-studio-ui && trunk build --release --dist ../t4-studio/dist"</div>
                        <div>"cargo run -p t4-studio"</div>
                        <div>"cargo run -p t4-studio -- --selftest"</div>
                    </div>
                    <p class="hint">"The frontend is Rust compiled to WebAssembly with Trunk. A clean checkout compiles with a fallback page until the Trunk bundle exists."</p>
                </div>
            </Panel>
        </div>
    }
}
