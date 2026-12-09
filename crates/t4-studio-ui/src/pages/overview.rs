//! Overview: the active run, workspace state, hardware and recent activity.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, ChartSeries, EmptyState, ErrorBanner, Icon, KeyValue, LineChart, Loading, Metric, Panel,
    PanelHead, ProgressBar, StatePill,
};
use crate::pages::PageHeader;
use crate::state::{
    decimate_points, format_bytes, format_clock, format_duration, format_float, format_ms,
    format_opt_bytes, format_opt_duration, format_opt_percent, mode_label, state_label, AppCtx,
    Page, ToastKind,
};

#[component]
pub fn OverviewPage() -> impl IntoView {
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
                    ctx.system.set(Some(d.system.clone()));
                    data.set(Some(d));
                    error.set(None);
                }
                Err(e) => error.set(Some(e)),
            }
            loading.set(false);
        });
    });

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

    let stats = move |pick: fn(&t4_studio_api::DashboardStats) -> usize| {
        Signal::derive(move || data.get().map(|d| pick(&d.stats)).unwrap_or(0))
    };

    view! {
        <div class="page overview-page">
            <PageHeader
                page=Page::Overview
                actions=view! {
                    <button class="btn btn-secondary btn-sm" on:click=demo>
                        <Icon name="zap" size=14 />
                        "Demo workspace"
                    </button>
                    <button class="btn btn-primary btn-sm" on:click=move |_| ctx.navigate(Page::Training)>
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
                <div class="overview-top">
                    <RunPanel />
                    <SystemPanel />
                </div>

                <div class="stat-strip" aria-label="Workspace totals">
                    <StatCell label="Models" value=stats(|s| s.models) page=Page::Models icon_name="box" />
                    <StatCell label="Datasets" value=stats(|s| s.datasets) page=Page::Datasets icon_name="database" />
                    <StatCell label="Experiments" value=stats(|s| s.experiments) page=Page::Experiments icon_name="flask" />
                    <StatCell label="Checkpoints" value=stats(|s| s.checkpoints) page=Page::Checkpoints icon_name="history" />
                    <StatCell label="Evaluations" value=stats(|s| s.evaluations) page=Page::Evaluation icon_name="gauge" />
                </div>

                <div class="overview-bottom">
                    <div class="stack">
                        <RecentExperiments data=data />
                        <RecentCheckpoints data=data />
                    </div>
                    <ActivityPanel />
                </div>
            </Show>
        </div>
    }
}

#[component]
fn StatCell(
    label: &'static str,
    value: Signal<usize>,
    page: Page,
    icon_name: &'static str,
) -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    view! {
        <button class="stat-cell" on:click=move |_| ctx.navigate(page) title=format!("Open {}", page.title())>
            <span class="stat-cell-icon"><Icon name=icon_name size=15 /></span>
            <span class="stat-cell-value">{move || value.get()}</span>
            <span class="stat-cell-label">{label}</span>
            <Icon name="chevron-right" size=13 />
        </button>
    }
}

#[component]
fn RunPanel() -> impl IntoView {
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
    let series = Signal::derive(move || {
        let mut out = Vec::new();
        let train = decimate_points(&ctx.losses.get(), 700);
        if !train.is_empty() {
            out.push(ChartSeries {
                label: "Training loss".into(),
                color: "var(--chart-1)",
                points: train,
            });
        }
        let eval = ctx.eval_losses.get();
        if !eval.is_empty() {
            out.push(ChartSeries {
                label: "Validation loss".into(),
                color: "var(--chart-2)",
                points: eval.iter().map(|(step, v)| (*step as f64, *v)).collect(),
            });
        }
        out
    });

    view! {
        <Panel class="run-panel">
            <PanelHead
                title="Current run"
                sub="Live metrics from the trainer"
                actions=view! {
                    <Show when=move || status().can_pause>
                        <button class="btn btn-sm btn-ghost" on:click=pause><Icon name="pause" size=13 />"Pause"</button>
                    </Show>
                    <Show when=move || status().can_resume>
                        <button class="btn btn-sm btn-secondary" on:click=resume><Icon name="play" size=13 />"Resume"</button>
                    </Show>
                    <Show when=move || status().can_stop>
                        <button class="btn btn-sm btn-danger" on:click=stop><Icon name="stop" size=13 />"Stop"</button>
                    </Show>
                }.into_view()
            />
            <div class="panel-body">
                <Show
                    when=move || status().state != "idle"
                    fallback=move || view! {
                        <EmptyState
                            title="No run in progress"
                            body="Configure a model, dataset and adapter mode, then start a run. The live monitor appears here as soon as the trainer reports its first batch."
                            icon_name="activity"
                            action=view! {
                                <button class="btn btn-primary" on:click=move |_| ctx.navigate(Page::Training)>
                                    <Icon name="play" size=14 />"Open training"
                                </button>
                            }.into_view()
                        />
                    }
                >
                    <div class="run-head">
                        <div class="run-state">
                            <StatePill state=Signal::derive(move || status().state) />
                            <span class="run-name">
                                {move || status().experiment_id.unwrap_or_else(|| "—".into())}
                            </span>
                        </div>
                        <span class="run-message">{move || status().message.unwrap_or_default()}</span>
                    </div>
                    <ProgressBar value=progress />
                    <div class="run-progress-meta">
                        <span>{move || format!("Step {} / {}", status().step, status().total_steps)}</span>
                        <span>{move || format!("Epoch {} / {}", status().epoch, status().epochs)}</span>
                        <span>{move || format_opt_duration(status().eta_secs)} " remaining"</span>
                    </div>
                    <div class="metric-row">
                        <Metric label="Training loss" value=Signal::derive(move || format_float(status().loss, 4)) />
                        <Metric label="Validation loss" value=Signal::derive(move || format_float(status().eval_loss, 4)) />
                        <Metric label="Learning rate" value=Signal::derive(move || status().learning_rate.map(|v| format!("{v:.2e}")).unwrap_or_else(|| "—".into())) />
                        <Metric label="Throughput" value=Signal::derive(move || status().tokens_per_sec.map(|v| format!("{v:.0} tok/s")).unwrap_or_else(|| "—".into())) />
                        <Metric label="Elapsed" value=Signal::derive(move || format_duration(status().elapsed_secs)) />
                        <Metric label="GPU" value=Signal::derive(move || format_opt_percent(status().gpu_utilization)) />
                        <Metric label="VRAM" value=Signal::derive(move || format_opt_bytes(status().vram_used)) />
                        <Metric label="Best loss" value=Signal::derive(move || format_float(status().best_loss, 4)) />
                    </div>
                    <LineChart series=series height=190.0 x_label="micro-batch" />
                </Show>
            </div>
        </Panel>
    }
}

#[component]
fn SystemPanel() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let sys = move || ctx.system.get();
    let ram_pct = Signal::derive(move || {
        sys()
            .and_then(|s| match (s.total_ram, s.available_ram) {
                (Some(total), Some(available)) if total > 0 => {
                    Some(((total.saturating_sub(available)) as f64 / total as f64) * 100.0)
                }
                _ => None,
            })
            .unwrap_or(0.0)
    });
    view! {
        <Panel class="system-panel">
            <PanelHead
                title="System"
                actions=view! {
                    <button class="btn btn-sm btn-ghost" on:click=move |_| ctx.navigate(Page::Devices)>
                        "Device monitor" <Icon name="arrow-right" size=13 />
                    </button>
                }.into_view()
            />
            <div class="panel-body">
                <Show
                    when=move || sys().is_some()
                    fallback=|| view! { <Loading rows=3 /> }
                >
                    {move || {
                        let Some(s) = sys() else { return ().into_view() };
                        let cuda = s.cuda_available;
                        view! {
                            <div class="kv-grid compact">
                                <KeyValue label="CPU" value=Signal::derive({
                                    let cpu = s.cpu_model.clone().unwrap_or_else(|| "Unknown".into());
                                    move || cpu.clone()
                                }) wide=true />
                                <KeyValue label="Threads" value=Signal::derive({
                                    let threads = s.cpu_threads.to_string();
                                    move || threads.clone()
                                }) />
                                <KeyValue label="System RAM" value=Signal::derive({
                                    let total = s.total_ram.map(format_bytes).unwrap_or_else(|| "Unavailable".into());
                                    move || total.clone()
                                }) />
                                <KeyValue label="Available" value=Signal::derive({
                                    let available = s.available_ram.map(format_bytes).unwrap_or_else(|| "Unavailable".into());
                                    move || available.clone()
                                }) />
                                <KeyValue label="Process RSS" value=Signal::derive({
                                    let rss = format_opt_bytes(s.process_rss);
                                    move || rss.clone()
                                }) />
                                <KeyValue label="CUDA" value=Signal::derive({
                                    let value = if cuda { "Available".to_string() } else { "Unavailable".to_string() };
                                    move || value.clone()
                                }) />
                            </div>
                            <div class="meter">
                                <div class="meter-head">
                                    <span class="meter-label">"System memory in use"</span>
                                    <span class="meter-value">{move || format!("{:.0}%", ram_pct.get())}</span>
                                </div>
                                <ProgressBar value=ram_pct />
                            </div>
                            {if cuda {
                                ().into_view()
                            } else {
                                view! {
                                    <div class="notice subtle">
                                        <Icon name="info" size=14 />
                                        <span title=s.cuda_error.clone().unwrap_or_default()>
                                            "CUDA is unavailable. Training runs on the CPU reference path; GPU metrics stay unavailable rather than showing zero."
                                        </span>
                                    </div>
                                }.into_view()
                            }}
                            {if !s.devices.is_empty() {
                                view! {
                                    <div class="device-list">
                                        {s.devices.iter().map(|g| {
                                            view! {
                                                <div class="device-line">
                                                    <span class="device-line-name">{g.name.clone()}</span>
                                                    <span class="device-line-meta mono">
                                                        {g.used_memory.map(format_bytes).unwrap_or_else(|| "—".into())}
                                                        " / " {format_bytes(g.total_memory)}
                                                        " · " {format_opt_percent(g.utilization_percent)}
                                                    </span>
                                                </div>
                                            }
                                        }).collect_view()}
                                    </div>
                                }.into_view()
                            } else {
                                ().into_view()
                            }}
                        }.into_view()
                    }}
                </Show>
            </div>
        </Panel>
    }
}

#[component]
fn RecentExperiments(data: RwSignal<Option<t4_studio_api::Dashboard>>) -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let rows = move || data.get().map(|d| d.recent_experiments).unwrap_or_default();
    view! {
        <Panel>
            <PanelHead
                title="Recent experiments"
                actions=view! {
                    <button class="btn btn-sm btn-ghost" on:click=move |_| ctx.navigate(Page::Experiments)>
                        "All experiments" <Icon name="arrow-right" size=13 />
                    </button>
                }.into_view()
            />
            <Show
                when=move || !rows().is_empty()
                fallback=|| view! {
                    <EmptyState title="No experiments yet" body="Every run is recorded with its configuration, loss series and artifacts." icon_name="flask" />
                }
            >
                <div class="table-wrap">
                    <table class="data compact">
                        <thead>
                            <tr>
                                <th>"Run"</th>
                                <th>"Status"</th>
                                <th>"Mode"</th>
                                <th>"Model"</th>
                                <th class="num">"Loss"</th>
                                <th>"Started"</th>
                            </tr>
                        </thead>
                        <tbody>
                            <For each=rows key=|e| e.id.clone() let:exp>
                                {
                                    let id = exp.id.clone();
                                    view! {
                                        <tr class="selectable" on:click=move |_| {
                                            ctx.pending_experiment.set(Some(id.clone()));
                                            ctx.navigate(Page::Experiments);
                                        }>
                                            <td class="mono">{exp.name.clone()}</td>
                                            <td>
                                                <span class=format!("pill {}", crate::state::state_class(&exp.status))>
                                                    <span class="dot"></span>{state_label(&exp.status)}
                                                </span>
                                            </td>
                                            <td><Badge text=mode_label(&exp.mode) tone=crate::state::mode_tone(&exp.mode) /></td>
                                            <td class="muted">{exp.model_name.clone()}</td>
                                            <td class="num mono">{format_float(exp.final_loss, 4)}</td>
                                            <td class="muted nowrap">{format_ms(Some(exp.started_at_ms))}</td>
                                        </tr>
                                    }
                                }
                            </For>
                        </tbody>
                    </table>
                </div>
            </Show>
        </Panel>
    }
}

#[component]
fn RecentCheckpoints(data: RwSignal<Option<t4_studio_api::Dashboard>>) -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let rows = move || data.get().map(|d| d.recent_checkpoints).unwrap_or_default();
    view! {
        <Panel>
            <PanelHead
                title="Recent checkpoints"
                actions=view! {
                    <button class="btn btn-sm btn-ghost" on:click=move |_| ctx.navigate(Page::Checkpoints)>
                        "All checkpoints" <Icon name="arrow-right" size=13 />
                    </button>
                }.into_view()
            />
            <Show
                when=move || !rows().is_empty()
                fallback=|| view! {
                    <EmptyState title="No checkpoints" body="Checkpoints appear as the trainer saves state, including resumable adapter checkpoints." icon_name="history" />
                }
            >
                <div class="table-wrap">
                    <table class="data compact">
                        <thead>
                            <tr>
                                <th>"Checkpoint"</th>
                                <th>"Type"</th>
                                <th class="num">"Step"</th>
                                <th class="num">"Size"</th>
                                <th>"Saved"</th>
                            </tr>
                        </thead>
                        <tbody>
                            <For each=rows key=|c| c.path.clone() let:ckpt>
                                {
                                    let path = ckpt.path.clone();
                                    view! {
                                        <tr class="selectable" on:click=move |_| {
                                            ctx.pending_checkpoint.set(Some(path.clone()));
                                            ctx.navigate(Page::Checkpoints);
                                        }>
                                            <td class="mono">{ckpt.name.clone()}</td>
                                            <td><Badge text=mode_label(&ckpt.mode) tone=crate::state::mode_tone(&ckpt.mode) /></td>
                                            <td class="num mono">{ckpt.step}</td>
                                            <td class="num mono">{format_bytes(ckpt.bytes)}</td>
                                            <td class="muted nowrap">{format_ms(ckpt.modified_ms)}</td>
                                        </tr>
                                    }
                                }
                            </For>
                        </tbody>
                    </table>
                </div>
            </Show>
        </Panel>
    }
}

#[component]
fn ActivityPanel() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let lines = move || {
        ctx.logs
            .get()
            .into_iter()
            .rev()
            .take(14)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
    };
    view! {
        <Panel class="activity-panel">
            <PanelHead
                title="Activity"
                actions=view! {
                    <button class="btn btn-sm btn-ghost" on:click=move |_| ctx.navigate(Page::Logs)>
                        "Logs" <Icon name="arrow-right" size=13 />
                    </button>
                }.into_view()
            />
            <div class="activity-list">
                <Show
                    when=move || !lines().is_empty()
                    fallback=|| view! { <div class="muted small pad">"No log lines yet."</div> }
                >
                    <For each=lines key=|l| l.seq let:line>
                        <div class="activity-row">
                            <span class=format!("dot level-{}", line.level)></span>
                            <div class="activity-main">
                                <div class="activity-text">{line.message.clone()}</div>
                                <div class="activity-meta">
                                    <span>{line.source.clone()}</span>
                                    <span>{format_clock(line.at_ms)}</span>
                                </div>
                            </div>
                        </div>
                    </For>
                </Show>
            </div>
            <div class="panel-foot muted small">
                {move || format!("{} events buffered", ctx.logs.get().len())}
            </div>
        </Panel>
    }
}
