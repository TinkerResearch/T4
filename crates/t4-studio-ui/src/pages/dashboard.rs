//! Overview: counts, live training, hardware and recent activity.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, EmptyState, ErrorBanner, Icon, Loading, Panel, PanelHead, ProgressBar, Sparkline, Stat,
    StatePill,
};
use crate::pages::PageHeader;
use crate::state::{
    format_bytes, format_duration, format_float, format_ms, format_number, format_opt_bytes,
    format_opt_duration, format_opt_percent, state_label, AppCtx, ToastKind,
};

#[component]
pub fn DashboardPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let data = create_rw_signal(None::<t4_studio_api::Dashboard>);
    let error = create_rw_signal(None::<String>);
    let loading = create_rw_signal(true);

    create_effect(move |_| {
        let _ = ctx.data_revision.get();
        loading.set(true);
        spawn_local(async move {
            match api::get_dashboard().await {
                Ok(d) => {
                    data.set(Some(d));
                    error.set(None);
                }
                Err(e) => error.set(Some(e)),
            }
            loading.set(false);
        });
    });

    let stat = move |pick: fn(&t4_studio_api::Dashboard) -> String| {
        Signal::derive(move || data.get().map(|d| pick(&d)).unwrap_or_else(|| "—".into()))
    };
    let demo = move |_| {
        spawn_local(async move {
            match api::create_demo_workspace().await {
                Ok(model) => {
                    ctx.toast(
                        ToastKind::Success,
                        format!("Demo workspace ready: {}", model.name),
                    );
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
        });
    };
    let train = move |_| ctx.navigate(crate::state::Page::Training);

    view! {
        <PageHeader
            title="Dashboard"
            description="A live view of the workspace, the engine and the current run."
            actions=view! {
                <button class="btn btn-sm btn-ghost" on:click=demo>
                    <Icon name="zap" size=14 />
                    "Demo workspace"
                </button>
                <button class="btn btn-sm btn-primary" on:click=train>
                    <Icon name="play" size=14 />
                    "New run"
                </button>
            }.into_view()
        />
        <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
        <Show when=move || loading.get() && data.get().is_none()>
            <Loading rows=4 />
        </Show>
        <Show when=move || data.get().is_some()>
            <div class="stat-grid">
                <Stat label="Models" value=stat(|d| format_number(d.stats.models as u64)) sub=Signal::derive(move || "In the model directory".to_string()) icon_name="box" />
                <Stat label="Datasets" value=stat(|d| format_number(d.stats.datasets as u64)) sub=Signal::derive(move || "JSONL / conversations".to_string()) icon_name="database" />
                <Stat label="Experiments" value=stat(|d| format_number(d.stats.experiments as u64)) sub=Signal::derive(move || "Recorded runs".to_string()) icon_name="flask" />
                <Stat label="Checkpoints" value=stat(|d| format_number(d.stats.checkpoints as u64)) sub=Signal::derive(move || "Resumable state".to_string()) icon_name="history" />
                <Stat label="Evaluations" value=stat(|d| format_number(d.stats.evaluations as u64)) sub=Signal::derive(move || "Held-out measurements".to_string()) icon_name="gauge" />
                <Stat
                    label="GPU"
                    value=Signal::derive(move || {
                        ctx.system
                            .get()
                            .and_then(|s| s.devices.first().cloned())
                            .map(|g| {
                                g.utilization_percent
                                    .map(|v| format!("{v:.0}%"))
                                    .unwrap_or_else(|| "—".into())
                            })
                            .unwrap_or_else(|| "—".into())
                    })
                    sub=Signal::derive(move || {
                        ctx.system
                            .get()
                            .map(|s| {
                                if s.cuda_available {
                                    s.devices
                                        .first()
                                        .map(|g| g.name.clone())
                                        .unwrap_or_else(|| "CUDA".into())
                                } else {
                                    "No CUDA device".into()
                                }
                            })
                            .unwrap_or_else(|| "Checking…".into())
                    })
                    icon_name="cpu"
                />
            </div>

            <div class="dashboard-grid">
                <div class="stack">
                    <TrainingPanel />
                    <Panel>
                        <PanelHead title="Recent experiments" actions=view! {
                            <button class="btn btn-sm btn-ghost" on:click=move |_| ctx.navigate(crate::state::Page::Experiments)>
                                "View all" <Icon name="arrow-right" size=13 />
                            </button>
                        }.into_view() />
                        <Show
                            when=move || data.get().map(|d| !d.recent_experiments.is_empty()).unwrap_or(false)
                            fallback=|| view! {
                                <EmptyState title="No experiments yet" body="Start a run from the Training page. Every run is recorded with its full configuration." icon_name="flask" />
                            }
                        >
                            <table class="data">
                                <thead>
                                    <tr><th>"Run"</th><th>"Status"</th><th>"Model"</th><th class="num">"Steps"</th><th class="num">"Loss"</th><th>"Started"</th></tr>
                                </thead>
                                <tbody>
                                    <For
                                        each=move || data.get().map(|d| d.recent_experiments).unwrap_or_default()
                                        key=|e| e.id.clone()
                                        let:exp
                                    >
                                        <tr>
                                            <td class="mono">{exp.name.clone()}</td>
                                            <td><span class=format!("pill {}", crate::state::state_class(&exp.status))><span class="dot"></span>{state_label(&exp.status)}</span></td>
                                            <td class="muted">{exp.model_name.clone()}</td>
                                            <td class="num mono">{exp.steps}</td>
                                            <td class="num mono">{format_float(exp.final_loss, 4)}</td>
                                            <td class="muted">{format_ms(Some(exp.started_at_ms))}</td>
                                        </tr>
                                    </For>
                                </tbody>
                            </table>
                        </Show>
                    </Panel>
                </div>
                <div class="stack">
                    <SystemPanel />
                    <Panel>
                        <PanelHead title="Recent checkpoints" actions=view! {
                            <button class="btn btn-sm btn-ghost" on:click=move |_| ctx.navigate(crate::state::Page::Checkpoints)>
                                "View all" <Icon name="arrow-right" size=13 />
                            </button>
                        }.into_view() />
                        <Show
                            when=move || data.get().map(|d| !d.recent_checkpoints.is_empty()).unwrap_or(false)
                            fallback=|| view! {
                                <EmptyState title="No checkpoints" body="Checkpoints appear here as the trainer saves state." icon_name="history" />
                            }
                        >
                            <div class="list">
                                <For
                                    each=move || data.get().map(|d| d.recent_checkpoints).unwrap_or_default()
                                    key=|c| c.path.clone()
                                    let:ckpt
                                >
                                    <div class="list-row">
                                        <div class="list-main">
                                            <span class="mono">{ckpt.name.clone()}</span>
                                            <span class="muted">"step " {ckpt.step} " · " {ckpt.mode.clone()}</span>
                                        </div>
                                        <Badge text=format_bytes(ckpt.bytes) tone="muted" />
                                    </div>
                                </For>
                            </div>
                        </Show>
                    </Panel>
                    <Panel>
                        <PanelHead title="Latest logs" actions=view! {
                            <button class="btn btn-sm btn-ghost" on:click=move |_| ctx.navigate(crate::state::Page::Logs)>
                                "Open logs" <Icon name="arrow-right" size=13 />
                            </button>
                        }.into_view() />
                        <div class="log-tail">
                            <Show
                                when=move || !ctx.logs.get().is_empty()
                                fallback=|| view! { <div class="muted small">"No log lines yet."</div> }
                            >
                                <For
                                    each=move || {
                                        let logs = ctx.logs.get();
                                        logs.into_iter().rev().take(7).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>()
                                    }
                                    key=|l| l.seq
                                    let:line
                                >
                                    <div class=format!("log-line {}", line.level)>
                                        <span class="log-src">{line.source.clone()}</span>
                                        <span class="log-msg">{line.message.clone()}</span>
                                    </div>
                                </For>
                            </Show>
                        </div>
                    </Panel>
                </div>
            </div>
        </Show>
    }
}

#[component]
fn TrainingPanel() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let status = move || ctx.status.get();
    let progress = Signal::derive(move || {
        let s = status();
        if s.total_steps == 0 {
            0.0
        } else {
            s.step as f64 / s.total_steps as f64 * 100.0
        }
    });
    let pause = move |_| {
        spawn_local(async move {
            match api::pause_training().await {
                Ok(s) => ctx.status.set(s),
                Err(e) => ctx.error(e),
            }
        });
    };
    let resume = move |_| {
        spawn_local(async move {
            match api::resume_training().await {
                Ok(s) => ctx.status.set(s),
                Err(e) => ctx.error(e),
            }
        });
    };
    let stop = move |_| {
        spawn_local(async move {
            match api::stop_training().await {
                Ok(s) => ctx.status.set(s),
                Err(e) => ctx.error(e),
            }
        });
    };
    view! {
        <Panel class="training-panel">
            <PanelHead title="Live training" actions=view! {
                <Show when=move || status().can_pause>
                    <button class="btn btn-sm btn-ghost" on:click=pause><Icon name="pause" size=13 />"Pause"</button>
                </Show>
                <Show when=move || status().can_resume>
                    <button class="btn btn-sm btn-primary" on:click=resume><Icon name="play" size=13 />"Resume"</button>
                </Show>
                <Show when=move || status().can_stop>
                    <button class="btn btn-sm btn-danger" on:click=stop><Icon name="stop" size=13 />"Stop"</button>
                </Show>
            }.into_view() />
            <div class="panel-body">
                <div class="run-head">
                    <div class="run-state">
                        <StatePill state=Signal::derive(move || status().state) />
                        <span class="run-message">{move || status().message.unwrap_or_else(|| "No active run".into())}</span>
                    </div>
                    <span class="mono muted">{move || status().experiment_id.unwrap_or_default()}</span>
                </div>
                <ProgressBar value=progress />
                <div class="metric-grid">
                    <div class="metric"><span>"Loss"</span><strong>{move || format_float(status().loss, 4)}</strong></div>
                    <div class="metric"><span>"Val loss"</span><strong>{move || format_float(status().eval_loss, 4)}</strong></div>
                    <div class="metric"><span>"LR"</span><strong>{move || status().learning_rate.map(|v| format!("{v:.2e}")).unwrap_or_else(|| "—".into())}</strong></div>
                    <div class="metric"><span>"Step"</span><strong>{move || format!("{} / {}", status().step, status().total_steps)}</strong></div>
                    <div class="metric"><span>"Tokens/s"</span><strong>{move || status().tokens_per_sec.map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into())}</strong></div>
                    <div class="metric"><span>"Elapsed"</span><strong>{move || format_duration(status().elapsed_secs)}</strong></div>
                    <div class="metric"><span>"ETA"</span><strong>{move || format_opt_duration(status().eta_secs)}</strong></div>
                    <div class="metric"><span>"GPU"</span><strong>{move || format_opt_percent(status().gpu_utilization)}</strong></div>
                </div>
                <Show
                    when=move || !ctx.losses.get().is_empty()
                    fallback=|| view! { <div class="chart-empty">"The loss curve appears once the first micro-batch completes."</div> }
                >
                    <Sparkline data=Signal::derive(move || ctx.losses.get()) width=760.0 height=150.0 label="Training loss" />
                </Show>
            </div>
        </Panel>
    }
}

#[component]
fn SystemPanel() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    view! {
        <Panel>
            <PanelHead title="System" actions=view! {
                <button class="btn btn-sm btn-ghost" on:click=move |_| ctx.navigate(crate::state::Page::Devices)>
                    "Devices" <Icon name="arrow-right" size=13 />
                </button>
            }.into_view() />
            <div class="panel-body">
                <Show
                    when=move || ctx.system.get().is_some()
                    fallback=|| view! { <div class="muted small">"Reading host information…"</div> }
                >
                    <div class="kv-grid">
                        <div class="kv"><span class="kv-label">"CPU"</span><span class="kv-value">{move || ctx.system.get().and_then(|s| s.cpu_model).unwrap_or_else(|| "Unknown".into())}</span></div>
                        <div class="kv"><span class="kv-label">"Threads"</span><span class="kv-value">{move || ctx.system.get().map(|s| s.cpu_threads.to_string()).unwrap_or_default()}</span></div>
                        <div class="kv"><span class="kv-label">"RAM"</span><span class="kv-value">{move || ctx.system.get().map(|s| format!("{} / {}", s.available_ram.map(format_bytes).unwrap_or_else(|| "—".into()), s.total_ram.map(format_bytes).unwrap_or_else(|| "—".into()))).unwrap_or_default()}</span></div>
                        <div class="kv"><span class="kv-label">"Process"</span><span class="kv-value">{move || format_opt_bytes(ctx.system.get().and_then(|s| s.process_rss))}</span></div>
                        <div class="kv"><span class="kv-label">"CUDA"</span><span class="kv-value">{move || match ctx.system.get() { Some(s) if s.cuda_available => "Available".to_string(), Some(s) => s.cuda_error.unwrap_or_else(|| "Unavailable".into()), None => "—".into() }}</span></div>
                        <div class="kv"><span class="kv-label">"OS"</span><span class="kv-value">{move || ctx.system.get().map(|s| format!("{} · {}", s.os, s.arch)).unwrap_or_default()}</span></div>
                        <div class="kv wide"><span class="kv-label">"Data"</span><span class="kv-value mono">{move || ctx.system.get().map(|s| s.data_dir).unwrap_or_default()}</span></div>
                    </div>
                </Show>
            </div>
        </Panel>
    }
}
