//! Hardware and CUDA telemetry.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, EmptyState, ErrorBanner, Icon, Loading, Panel, PanelHead, ProgressBar,
};
use crate::pages::PageHeader;
use crate::state::{format_bytes, format_opt_bytes, format_opt_percent, AppCtx};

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

    spawn_local(async move {
        loop {
            gloo_timers::future::TimeoutFuture::new(2500).await;
            if let Ok(info) = api::get_devices().await {
                system.set(Some(info.clone()));
                ctx.system.set(Some(info));
            }
        }
    });

    view! {
        <PageHeader
            title="Devices"
            description="What the engine can actually use. Unsupported metrics are labelled, never shown as zero."
            actions=view! {
                <button class="btn btn-sm btn-ghost" on:click=move |_| ctx.reload()><Icon name="refresh" size=14 />"Refresh"</button>
            }.into_view()
        />
        <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
        <Show when=move || loading.get() && system.get().is_none()><Loading rows=3 /></Show>
        <Show when=move || system.get().is_some()>
            {move || {
                let Some(info) = system.get() else { return ().into_view() };
                let gpu_count = info.devices.len();
                let has_devices = !info.devices.is_empty();
                let devices = store_value(info.devices.clone());
                view! {
                    <div class="stack">
                        <div class="stat-grid four">
                            <div class="stat"><div class="stat-top"><span class="stat-label">"CUDA"</span><span class="stat-icon"><Icon name="cpu" size=14 /></span></div><div class="stat-value">{if info.cuda_available { "Available" } else { "Unavailable" }}</div><div class="stat-sub">{info.cuda_error.clone().unwrap_or_else(|| "Driver and device enumerated".into())}</div></div>
                            <div class="stat"><div class="stat-top"><span class="stat-label">"Devices"</span><span class="stat-icon"><Icon name="cpu" size=14 /></span></div><div class="stat-value">{gpu_count}</div><div class="stat-sub">"CUDA device(s) visible"</div></div>
                            <div class="stat"><div class="stat-top"><span class="stat-label">"CPU threads"</span><span class="stat-icon"><Icon name="activity" size=14 /></span></div><div class="stat-value">{info.cpu_threads}</div><div class="stat-sub">{info.cpu_model.clone().unwrap_or_else(|| "Unknown CPU".into())}</div></div>
                            <div class="stat"><div class="stat-top"><span class="stat-label">"System RAM"</span><span class="stat-icon"><Icon name="memory" size=14 /></span></div><div class="stat-value">{info.total_ram.map(format_bytes).unwrap_or_else(|| "Unavailable".into())}</div><div class="stat-sub">{format!("{} available", info.available_ram.map(format_bytes).unwrap_or_else(|| "—".into()))}</div></div>
                        </div>
                        <Show
                            when=move || has_devices
                            fallback=move || view! {
                                <Panel>
                                    <EmptyState
                                        title="No CUDA device"
                                        body="The trainer runs on the CPU. GPU utilisation, VRAM and temperature need a working NVIDIA driver and NVML; they are not reported as zero when unavailable."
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
                                    view! {
                                        <Panel>
                                            <PanelHead title=format!("GPU {index} · {name}") actions=view! {
                                                <Badge text=capability tone="muted" />
                                            }.into_view() />
                                            <div class="panel-body">
                                                <div class="metric-grid">
                                                    <div class="metric"><span>"VRAM total"</span><strong>{format_bytes(total)}</strong></div>
                                                    <div class="metric"><span>"VRAM used"</span><strong>{format_opt_bytes(used)}</strong></div>
                                                    <div class="metric"><span>"VRAM free"</span><strong>{format_opt_bytes(free)}</strong></div>
                                                    <div class="metric"><span>"Utilisation"</span><strong>{format_opt_percent(utilization)}</strong></div>
                                                    <div class="metric"><span>"Temperature"</span><strong>{temperature.map(|v| format!("{v:.0} °C")).unwrap_or_else(|| "Unavailable".into())}</strong></div>
                                                    <div class="metric"><span>"Telemetry"</span><strong>{source}</strong></div>
                                                </div>
                                                {used.map(move |used| view! {
                                                    <ProgressBar value=Signal::derive(move || {
                                                        if total == 0 { 0.0 } else { used as f64 / total as f64 * 100.0 }
                                                    }) />
                                                })}
                                            </div>
                                        </Panel>
                                    }
                                }
                            </For>
                        </Show>
                        <Panel>
                            <PanelHead title="Host" />
                            <div class="panel-body">
                                <div class="kv-grid">
                                    <div class="kv"><span class="kv-label">"OS"</span><span class="kv-value">{format!("{} · {}", info.os, info.arch)}</span></div>
                                    <div class="kv"><span class="kv-label">"CPU"</span><span class="kv-value">{info.cpu_model.clone().unwrap_or_else(|| "Unknown".into())}</span></div>
                                    <div class="kv"><span class="kv-label">"Threads"</span><span class="kv-value mono">{info.cpu_threads}</span></div>
                                    <div class="kv"><span class="kv-label">"Total RAM"</span><span class="kv-value mono">{info.total_ram.map(format_bytes).unwrap_or_else(|| "Unavailable".into())}</span></div>
                                    <div class="kv"><span class="kv-label">"Available RAM"</span><span class="kv-value mono">{info.available_ram.map(format_bytes).unwrap_or_else(|| "Unavailable".into())}</span></div>
                                    <div class="kv"><span class="kv-label">"Process RSS"</span><span class="kv-value mono">{format_opt_bytes(info.process_rss)}</span></div>
                                    <div class="kv wide"><span class="kv-label">"Data directory"</span><span class="kv-value mono">{info.data_dir.clone()}</span></div>
                                </div>
                                <p class="hint">"Utilisation, VRAM-in-use and temperature come from NVML. If the vendor library is absent, those fields stay unavailable. CPU and RAM are read from the OS."</p>
                            </div>
                        </Panel>
                    </div>
                }.into_view()
            }}
        </Show>
    }
}
