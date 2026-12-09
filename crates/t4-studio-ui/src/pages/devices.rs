//! Hardware telemetry: CPU, memory, CUDA availability and per-GPU metrics.

use leptos::*;
use std::cell::Cell;
use std::rc::Rc;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{Badge, EmptyState, ErrorBanner, Icon, Loading, Meter, Panel, PanelHead};
use crate::pages::PageHeader;
use crate::state::{format_bytes, format_opt_bytes, format_opt_percent, AppCtx, Page};

#[component]
pub fn DevicesPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let system = create_rw_signal(ctx.system.get_untracked());
    let error = create_rw_signal(None::<String>);
    let loading = create_rw_signal(ctx.system.get_untracked().is_none());

    create_effect(move |_| {
        let _ = ctx.data_revision.get();
        loading.set(true);
        spawn_local(async move {
            match api::get_devices().await {
                Ok(info) => {
                    system.set(Some(info.clone()));
                    ctx.system.set(Some(info));
                    error.set(None);
                }
                Err(e) => error.set(Some(e)),
            }
            loading.set(false);
        });
    });

    let alive = Rc::new(Cell::new(true));
    let alive_cleanup = alive.clone();
    on_cleanup(move || alive_cleanup.set(false));
    spawn_local(async move {
        loop {
            gloo_timers::future::TimeoutFuture::new(2500).await;
            if !alive.get() {
                break;
            }
            if let Ok(info) = api::get_devices().await {
                system.set(Some(info.clone()));
                ctx.system.set(Some(info));
            }
        }
    });

    view! {
        <div class="page">
            <PageHeader
                page=Page::Devices
                actions=view! {
                    <button class="btn btn-sm btn-secondary" on:click=move |_| ctx.reload()><Icon name="refresh" size=14 />"Refresh"</button>
                }.into_view()
            />
            <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
            <Show when=move || loading.get() && system.get().is_none()><Loading rows=3 /></Show>
            <Show when=move || system.get().is_some()>
                {move || {
                    let Some(info) = system.get() else { return ().into_view() };
                    let gpu_count = info.devices.len();
                    let has_devices = !info.devices.is_empty();
                    let cuda = info.cuda_available;
                    let cuda_error = info.cuda_error.clone();
                    let devices = store_value(info.devices.clone());
                    let total_ram = info.total_ram;
                    let available_ram = info.available_ram;
                    let ram_pct = Signal::derive(move || match (total_ram, available_ram) {
                        (Some(total), Some(available)) if total > 0 => {
                            (total.saturating_sub(available) as f64 / total as f64) * 100.0
                        }
                        _ => 0.0,
                    });
                    view! {
                        <div class="stack">
                            <div class="stat-strip">
                                <div class="stat-cell static">
                                    <span class="stat-cell-icon"><Icon name="cpu" size=15 /></span>
                                    <span class=format!("stat-cell-value {}", if cuda { "tone-ok" } else { "tone-muted" })>{if cuda { "Available" } else { "Unavailable" }}</span>
                                    <span class="stat-cell-label">"CUDA"</span>
                                </div>
                                <div class="stat-cell static">
                                    <span class="stat-cell-icon"><Icon name="layers" size=15 /></span>
                                    <span class="stat-cell-value">{gpu_count}</span>
                                    <span class="stat-cell-label">"CUDA devices"</span>
                                </div>
                                <div class="stat-cell static">
                                    <span class="stat-cell-icon"><Icon name="activity" size=15 /></span>
                                    <span class="stat-cell-value">{info.cpu_threads}</span>
                                    <span class="stat-cell-label">"CPU threads"</span>
                                </div>
                                <div class="stat-cell static">
                                    <span class="stat-cell-icon"><Icon name="memory" size=15 /></span>
                                    <span class="stat-cell-value">{info.total_ram.map(format_bytes).unwrap_or_else(|| "—".into())}</span>
                                    <span class="stat-cell-label">"System RAM"</span>
                                </div>
                                <div class="stat-cell static">
                                    <span class="stat-cell-icon"><Icon name="activity" size=15 /></span>
                                    <span class="stat-cell-value">{format_opt_bytes(info.process_rss)}</span>
                                    <span class="stat-cell-label">"Process RSS"</span>
                                </div>
                            </div>

                            {if cuda {
                                ().into_view()
                            } else {
                                view! {
                                    <div class="notice">
                                        <Icon name="info" size=15 />
                                        <div>
                                            <strong>"CUDA is unavailable on this machine."</strong>
                                            <span title=cuda_error.clone().unwrap_or_default()>
                                                "Training uses the CPU reference path. GPU utilisation, VRAM and temperature stay unavailable rather than being reported as zero."
                                            </span>
                                        </div>
                                    </div>
                                }.into_view()
                            }}

                            <Show
                                when=move || has_devices
                                fallback=move || view! {
                                    <Panel>
                                        <EmptyState
                                            title="No CUDA device"
                                            body="No NVIDIA device was enumerated. CPU and system memory telemetry below is read from the OS."
                                            icon_name="cpu"
                                        />
                                    </Panel>
                                }
                            >
                                <For each=move || devices.with_value(|v| v.clone()) key=|g| g.index let:gpu>
                                    {
                                        let index = gpu.index;
                                        let name = gpu.name.clone();
                                        let capability = gpu.capability.clone();
                                        let total = gpu.total_memory;
                                        let used = gpu.used_memory;
                                        let free = gpu.free_memory;
                                        let utilization = gpu.utilization_percent;
                                        let temperature = gpu.temperature_c;
                                        let source = gpu.source.clone();
                                        let mem_pct = Signal::derive(move || {
                                            match (used, total) {
                                                (Some(used), total) if total > 0 => used as f64 / total as f64 * 100.0,
                                                _ => 0.0,
                                            }
                                        });
                                        let mem_label = Signal::derive(move || {
                                            match used {
                                                Some(used) => format!("{} / {}", format_bytes(used), format_bytes(total)),
                                                None => format!("— / {}", format_bytes(total)),
                                            }
                                        });
                                        view! {
                                            <Panel>
                                                <PanelHead
                                                    title=format!("GPU {index} · {name}")
                                                    actions=view! {
                                                        <Badge text=source.clone() tone="muted" />
                                                        <Badge text=capability.clone() tone="muted" />
                                                    }.into_view()
                                                />
                                                <div class="panel-body">
                                                    <Meter label="VRAM allocated" value=mem_pct display=mem_label />
                                                    <div class="metric-row">
                                                        <div class="metric"><span class="metric-label">"Total VRAM"</span><strong class="metric-value mono">{format_bytes(total)}</strong></div>
                                                        <div class="metric"><span class="metric-label">"Allocated"</span><strong class="metric-value mono">{format_opt_bytes(used)}</strong></div>
                                                        <div class="metric"><span class="metric-label">"Free"</span><strong class="metric-value mono">{format_opt_bytes(free)}</strong></div>
                                                        <div class="metric"><span class="metric-label">"GPU utilization"</span><strong class="metric-value mono">{format_opt_percent(utilization)}</strong></div>
                                                        <div class="metric"><span class="metric-label">"Temperature"</span><strong class="metric-value mono">{temperature.map(|v| format!("{v:.0} °C")).unwrap_or_else(|| "Unavailable".into())}</strong></div>
                                                        <div class="metric"><span class="metric-label">"Peak VRAM"</span><strong class="metric-value mono muted">"Not reported"</strong></div>
                                                    </div>
                                                    <p class="hint">"Utilisation, allocated VRAM and temperature come from NVML. Peak VRAM is not exposed by this backend, so it is labelled rather than invented."</p>
                                                </div>
                                            </Panel>
                                        }
                                    }
                                </For>
                            </Show>

                            <Panel>
                                <PanelHead title="Host" sub="CPU, memory and runtime" />
                                <div class="panel-body">
                                    <div class="kv-grid">
                                        <div class="kv wide"><span class="kv-label">"CPU"</span><span class="kv-value">{info.cpu_model.clone().unwrap_or_else(|| "Unknown".into())}</span></div>
                                        <div class="kv"><span class="kv-label">"Operating system"</span><span class="kv-value">{format!("{} · {}", info.os, info.arch)}</span></div>
                                        <div class="kv"><span class="kv-label">"Threads"</span><span class="kv-value mono">{info.cpu_threads}</span></div>
                                        <div class="kv"><span class="kv-label">"Total RAM"</span><span class="kv-value mono">{info.total_ram.map(format_bytes).unwrap_or_else(|| "Unavailable".into())}</span></div>
                                        <div class="kv"><span class="kv-label">"Available RAM"</span><span class="kv-value mono">{info.available_ram.map(format_bytes).unwrap_or_else(|| "Unavailable".into())}</span></div>
                                        <div class="kv"><span class="kv-label">"Process RSS"</span><span class="kv-value mono">{format_opt_bytes(info.process_rss)}</span></div>
                                        <div class="kv"><span class="kv-label">"T4 version"</span><span class="kv-value mono">{info.t4_version.clone()}</span></div>
                                        <div class="kv wide"><span class="kv-label">"Data directory"</span><span class="kv-value mono">{info.data_dir.clone()}</span></div>
                                    </div>
                                    <Meter
                                        label="System memory in use"
                                        value=ram_pct
                                        display=Signal::derive(move || match (total_ram, available_ram) {
                                            (Some(total), Some(available)) => format!(
                                                "{} / {}",
                                                format_bytes(total.saturating_sub(available)),
                                                format_bytes(total)
                                            ),
                                            _ => "Unavailable".into(),
                                        })
                                    />
                                    <p class="hint">"CPU and RAM are read from the OS. GPU metrics require a working NVIDIA driver and NVML; unsupported fields stay unavailable."</p>
                                </div>
                            </Panel>
                        </div>
                    }.into_view()
                }}
            </Show>
        </div>
    }
}
