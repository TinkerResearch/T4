//! Experiment history, per-run metrics and configuration comparison.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, ChartSeries, ConfirmDialog, CopyButton, EmptyState, ErrorBanner, Icon, Loading, Panel,
    PanelHead, StatePill,
};
use crate::pages::PageHeader;
use crate::state::{
    format_bytes, format_duration, format_float, format_ms, mode_label, state_label, AppCtx, Page,
    ToastKind,
};

#[component]
pub fn ExperimentsPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let list = create_rw_signal(Vec::<t4_studio_api::ExperimentSummary>::new());
    let selected = create_rw_signal(None::<t4_studio_api::Experiment>);
    let compare = create_rw_signal(None::<t4_studio_api::Experiment>);
    let compare_id = create_rw_signal(String::new());
    let checkpoints = create_rw_signal(Vec::<t4_studio_api::CheckpointInfo>::new());
    let error = create_rw_signal(None::<String>);
    let loading = create_rw_signal(true);
    let search = create_rw_signal(String::new());
    let status_filter = create_rw_signal("all".to_string());
    let mode_filter = create_rw_signal("all".to_string());
    let confirm = create_rw_signal(None::<String>);
    let busy = create_rw_signal(false);

    let choose = move |id: String| {
        spawn_local(async move {
            match api::get_experiment(id).await {
                Ok(exp) => {
                    selected.set(Some(exp));
                    compare.set(None);
                    compare_id.set(String::new());
                }
                Err(e) => ctx.error(e),
            }
        });
    };

    create_effect(move |_| {
        let _ = ctx.data_revision.get();
        loading.set(true);
        spawn_local(async move {
            match api::list_experiments().await {
                Ok(items) => {
                    list.set(items);
                    error.set(None);
                }
                Err(e) => error.set(Some(e)),
            }
            if let Ok(c) = api::list_checkpoints().await {
                checkpoints.set(c);
            }
            if let Some(pending) = ctx.pending_experiment.get_untracked() {
                ctx.pending_experiment.set(None);
                if let Ok(exp) = api::get_experiment(pending).await {
                    selected.set(Some(exp));
                }
            } else if let Some(id) = selected.get_untracked().map(|e| e.id) {
                if let Ok(exp) = api::get_experiment(id).await {
                    selected.set(Some(exp));
                }
            }
            loading.set(false);
        });
    });

    create_effect(move |_| {
        let id = compare_id.get();
        if id.is_empty() {
            compare.set(None);
            return;
        }
        spawn_local(async move {
            match api::get_experiment(id).await {
                Ok(exp) => compare.set(Some(exp)),
                Err(e) => ctx.error(e),
            }
        });
    });

    let filtered = create_memo(move |_| {
        let q = search.get().to_lowercase();
        let status = status_filter.get();
        let mode = mode_filter.get();
        list.get()
            .into_iter()
            .filter(|e| {
                q.is_empty()
                    || e.name.to_lowercase().contains(&q)
                    || e.model_name.to_lowercase().contains(&q)
                    || e.dataset_name.to_lowercase().contains(&q)
                    || e.id.to_lowercase().contains(&q)
            })
            .filter(|e| status == "all" || e.status == status)
            .filter(|e| mode == "all" || e.mode == mode)
            .collect::<Vec<_>>()
    });

    let do_delete = move |_| {
        let Some(id) = confirm.get_untracked() else {
            return;
        };
        busy.set(true);
        spawn_local(async move {
            match api::delete_experiment(id.clone()).await {
                Ok(()) => {
                    ctx.toast(ToastKind::Warn, format!("Deleted experiment {id}"));
                    selected.set(None);
                    confirm.set(None);
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
            busy.set(false);
        });
    };

    view! {
        <div class="page">
            <PageHeader
                page=Page::Experiments
                actions=view! {
                    <button class="btn btn-sm btn-primary" on:click=move |_| ctx.navigate(Page::Training)>
                        <Icon name="play" size=14 />"New run"
                    </button>
                }.into_view()
            />
            <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
            <div class="toolbar">
                <div class="search-box">
                    <Icon name="search" size=14 />
                    <input class="input bare" placeholder="Search experiments, models or datasets…" prop:value=move || search.get() on:input=move |ev| search.set(event_target_value(&ev)) />
                </div>
                <div class="toolbar-right">
                    <span class="muted small">{move || format!("{} run(s)", filtered.get().len())}</span>
                    <select class="select" prop:value=move || status_filter.get() on:change=move |ev| status_filter.set(event_target_value(&ev))>
                        <option value="all" selected=move || status_filter.get() == "all">"All states"</option>
                        <option value="running" selected=move || status_filter.get() == "running">"Running"</option>
                        <option value="paused" selected=move || status_filter.get() == "paused">"Paused"</option>
                        <option value="finished" selected=move || status_filter.get() == "finished">"Finished"</option>
                        <option value="stopped" selected=move || status_filter.get() == "stopped">"Stopped"</option>
                        <option value="failed" selected=move || status_filter.get() == "failed">"Failed"</option>
                    </select>
                    <select class="select" prop:value=move || mode_filter.get() on:change=move |ev| mode_filter.set(event_target_value(&ev))>
                        <option value="all" selected=move || mode_filter.get() == "all">"All modes"</option>
                        <option value="lora" selected=move || mode_filter.get() == "lora">"LoRA"</option>
                        <option value="qlora" selected=move || mode_filter.get() == "qlora">"QLoRA"</option>
                        <option value="full" selected=move || mode_filter.get() == "full">"Full fine-tune"</option>
                    </select>
                </div>
            </div>
            <Show when=move || loading.get() && list.get().is_empty()><Loading rows=3 /></Show>
            <Show
                when=move || !filtered.get().is_empty()
                fallback=|| view! {
                    <Panel>
                        <EmptyState title="No experiments" body="Runs are recorded automatically when you start training, with their full configuration and loss series." icon_name="flask" />
                    </Panel>
                }
            >
                <div class="split wide-detail">
                    <Panel class="table-panel">
                        <div class="table-wrap">
                            <table class="data compact selectable experiments-table">
                                <thead>
                                    <tr>
                                        <th>"Experiment"</th>
                                        <th>"Status"</th>
                                        <th class="num">"Steps"</th>
                                        <th class="num">"Loss"</th>
                                        <th>"Created"</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    <For each=move || filtered.get() key=|e| e.id.clone() let:exp>
                                        {
                                            let id = exp.id.clone();
                                            let row_id = exp.id.clone();
                                            view! {
                                                <tr
                                                    class:selected=move || selected.get().map(|s| s.id == row_id).unwrap_or(false)
                                                    on:click=move |_| choose(id.clone())
                                                >
                                                    <td>
                                                        <div class="cell-main">
                                                            <span class="mono cell-strong">{exp.name.clone()}</span>
                                                            <Badge text=mode_label(&exp.mode) tone=crate::state::mode_tone(&exp.mode) />
                                                        </div>
                                                        <span class="cell-sub mono">{format!("{} · {}", exp.model_name, exp.dataset_name)}</span>
                                                        <span class="cell-sub mono">{format!("{} · {}", exp.id, format_duration(exp.elapsed_secs))}</span>
                                                    </td>
                                                    <td><span class=format!("pill {}", crate::state::state_class(&exp.status))><span class="dot"></span>{state_label(&exp.status)}</span></td>
                                                    <td class="num mono">{exp.steps}</td>
                                                    <td class="num mono">{format_float(exp.final_loss, 4)}</td>
                                                    <td class="muted nowrap">{format_ms(Some(exp.started_at_ms)).split(' ').next().unwrap_or("—").to_string()}</td>
                                                </tr>
                                            }
                                        }
                                    </For>
                                </tbody>
                            </table>
                        </div>
                    </Panel>
                    <ExperimentInspector
                        selected=selected
                        compare=compare
                        compare_id=compare_id
                        list=list
                        checkpoints=checkpoints
                        on_delete=Callback::new(move |_| {
                            if let Some(exp) = selected.get_untracked() {
                                confirm.set(Some(exp.id));
                            }
                        })
                    />
                </div>
            </Show>
            <ConfirmDialog
                title="Delete experiment?"
                body=Signal::derive(move || {
                    confirm.get().map(|id| format!("{id} and its output directory will be removed from disk. Checkpoints inside that directory are removed too.")).unwrap_or_default()
                })
                open=Signal::derive(move || confirm.get().is_some())
                busy=Signal::derive(move || busy.get())
                on_confirm=Callback::new(do_delete)
                on_cancel=Callback::new(move |_| confirm.set(None))
            />
        </div>
    }
}

#[component]
fn ExperimentInspector(
    selected: RwSignal<Option<t4_studio_api::Experiment>>,
    compare: RwSignal<Option<t4_studio_api::Experiment>>,
    compare_id: RwSignal<String>,
    list: RwSignal<Vec<t4_studio_api::ExperimentSummary>>,
    checkpoints: RwSignal<Vec<t4_studio_api::CheckpointInfo>>,
    on_delete: Callback<()>,
) -> impl IntoView {
    view! {
        <Panel class="detail inspector">
            <PanelHead title="Run detail" sub="Metrics, configuration and artifacts" />
            <Show
                when=move || selected.get().is_some()
                fallback=|| view! {
                    <div class="detail-empty"><Icon name="flask" size=20 /><p>"Select an experiment to see its configuration, metrics and checkpoints."</p></div>
                }
            >
                {move || {
                    let Some(exp) = selected.get() else { return ().into_view() };
                    let id = exp.id.clone();
                    let name = exp.name.clone();
                    let status = exp.status.clone();
                    let error = exp.error.clone();
                    let has_error = error.is_some();
                    let output_dir = exp.output_dir.clone();
                    let artifacts = exp.artifacts.clone();
                    let has_artifacts = !artifacts.is_empty();
                    let loss_series = exp.loss_series.clone();
                    let eval_losses = exp.eval_losses.clone();
                    let final_loss = exp.final_loss;
                    let best_loss = exp.best_loss;
                    let steps = exp.steps;
                    let micros = exp.micros;
                    let elapsed = exp.elapsed_secs;
                    let started = exp.started_at_ms;
                    let finished = exp.finished_at_ms;
                    let started_full = format_ms(Some(started));
                    let mut started_parts = started_full.split(' ');
                    let started_date = started_parts.next().unwrap_or("—").to_string();
                    let started_time = started_parts.next().unwrap_or("").to_string();
                    let finished_full = format_ms(finished);
                    let mut finished_parts = finished_full.split(' ');
                    let finished_date = finished_parts.next().unwrap_or("—").to_string();
                    let finished_time = finished_parts.next().unwrap_or("").to_string();
                    let cfg = exp.config.clone();
                    let compare_cfg = store_value(cfg.clone());
                    let cmp_final = exp.final_loss;
                    let cmp_best = exp.best_loss;
                    let cmp_steps = exp.steps;
                    let cmp_elapsed = exp.elapsed_secs;
                    let copy_id = id.clone();
                    let compare_options = store_value(
                        list.get()
                            .into_iter()
                            .filter(|e| e.id != id)
                            .collect::<Vec<_>>(),
                    );
                    let rows = checkpoints
                        .get()
                        .into_iter()
                        .filter(|c| c.experiment_id.as_deref() == Some(id.as_str()))
                        .collect::<Vec<_>>();
                    let has_rows = !rows.is_empty();
                    let rows = store_value(rows);
                    let chart_series = {
                        let loss = loss_series.clone();
                        let eval = eval_losses.clone();
                        move || {
                            let mut out = Vec::new();
                            if !loss.is_empty() {
                                out.push(ChartSeries {
                                    label: "Training loss".into(),
                                    color: "var(--chart-1)",
                                    points: loss.iter().enumerate().map(|(i, v)| (i as f64, *v)).collect(),
                                });
                            }
                            if !eval.is_empty() {
                                out.push(ChartSeries {
                                    label: "Validation loss".into(),
                                    color: "var(--chart-2)",
                                    points: eval.iter().map(|(step, v)| (*step as f64, *v)).collect(),
                                });
                            }
                            out
                        }
                    };
                    view! {
                        <div class="panel-body">
                            <div class="detail-title">
                                <div>
                                    <h3>{name}</h3>
                                    <span class="mono muted small">{id.clone()}</span>
                                </div>
                                <div class="row">
                                    <StatePill state=Signal::derive({
                                        let status = status.clone();
                                        move || status.clone()
                                    }) />
                                    <CopyButton text=Signal::derive(move || copy_id.clone()) label="ID" />
                                    <button class="btn btn-sm btn-danger" on:click=move |_| on_delete.call(())><Icon name="trash" size=13 />"Delete"</button>
                                </div>
                            </div>
                            <Show when=move || has_error>
                                <div class="banner error"><Icon name="alert" size=14 /><span>{error.clone().unwrap_or_default()}</span></div>
                            </Show>
                            <div class="metric-row">
                                <div class="metric"><span class="metric-label">"Final loss"</span><strong class="metric-value mono">{format_float(final_loss, 4)}</strong></div>
                                <div class="metric"><span class="metric-label">"Best loss"</span><strong class="metric-value mono">{format_float(best_loss, 4)}</strong></div>
                                <div class="metric"><span class="metric-label">"Steps"</span><strong class="metric-value mono">{steps}</strong></div>
                                <div class="metric"><span class="metric-label">"Micro-batches"</span><strong class="metric-value mono">{micros}</strong></div>
                                <div class="metric"><span class="metric-label">"Duration"</span><strong class="metric-value mono">{format_duration(elapsed)}</strong></div>
                                <div class="metric"><span class="metric-label">"Started"</span><strong class="metric-value mono small">{started_date}</strong><span class="metric-sub mono">{started_time}</span></div>
                                <div class="metric"><span class="metric-label">"Finished"</span><strong class="metric-value mono small">{finished_date}</strong><span class="metric-sub mono">{finished_time}</span></div>
                            </div>
                            <crate::components::LineChart series=Signal::derive(chart_series.clone()) height=200.0 x_label="micro-batch / step" />
                            <div class="section-title"><h3>"Configuration"</h3></div>
                            <div class="config-table">
                                <span>"Mode"</span><span class="mono">{mode_label(&cfg.mode)}</span>
                                <span>"Model"</span><span class="mono">{cfg.model_dir.clone()}</span>
                                <span>"Dataset"</span><span class="mono">{cfg.dataset_path.clone()}</span>
                                <span>"Epochs"</span><span class="mono">{cfg.epochs}</span>
                                <span>"Batch / accumulation"</span><span class="mono">{format!("{} / {}", cfg.batch_size, cfg.grad_accum)}</span>
                                <span>"Learning rate"</span><span class="mono">{format!("{:.3e}", cfg.learning_rate)}</span>
                                <span>"Scheduler / warmup"</span><span class="mono">{format!("{} / {}", cfg.scheduler, cfg.warmup_steps)}</span>
                                <span>"Sequence length"</span><span class="mono">{cfg.seq_len}</span>
                                <span>"Optimizer"</span><span class="mono">{cfg.optimizer.clone()}</span>
                                <span>"LoRA"</span><span class="mono">{format!("rank {} · alpha {}", cfg.lora_rank, cfg.lora_alpha)}</span>
                                <span>"Validation split"</span><span class="mono">{format!("{:.0}%", cfg.validation_split * 100.0)}</span>
                                <span>"Early stopping"</span><span class="mono">{if cfg.early_stopping_patience == 0 { "off".to_string() } else { format!("{} validations", cfg.early_stopping_patience) }}</span>
                                <span>"Precision / device"</span><span class="mono">{format!("{} / {}", cfg.precision, cfg.device)}</span>
                                <span>"Output"</span><span class="mono">{output_dir.clone()}</span>
                            </div>
                            <Show when=move || has_artifacts>
                                <div class="section-title"><h3>"Artifacts"</h3></div>
                                <div class="chip-row">
                                    {artifacts.iter().map(|a| view! { <Badge text=a.clone() tone="ok" /> }).collect_view()}
                                </div>
                            </Show>
                            <div class="section-title"><h3>"Checkpoints"</h3><p>"Resumable trainer state written by this run."</p></div>
                            <Show
                                when=move || has_rows
                                fallback=|| view! { <div class="muted small">"No checkpoints recorded for this run."</div> }
                            >
                                <table class="data compact">
                                    <thead><tr><th>"Name"</th><th class="num">"Step"</th><th>"Mode"</th><th class="num">"Size"</th></tr></thead>
                                    <tbody>
                                        <For each=move || rows.with_value(|v| v.clone()) key=|c| c.path.clone() let:ckpt>
                                            <tr>
                                                <td class="mono">{ckpt.name.clone()}</td>
                                                <td class="num mono">{ckpt.step}</td>
                                                <td><Badge text=mode_label(&ckpt.mode) tone=crate::state::mode_tone(&ckpt.mode) /></td>
                                                <td class="num mono">{format_bytes(ckpt.bytes)}</td>
                                            </tr>
                                        </For>
                                    </tbody>
                                </table>
                            </Show>
                            <div class="section-title"><h3>"Compare"</h3><p>"Select another run to compare configurations side by side."</p></div>
                            <select class="select" prop:value=move || compare_id.get() on:change=move |ev| compare_id.set(event_target_value(&ev))>
                                <option value="" selected=move || compare_id.get().is_empty()>"Choose a run…"</option>
                                <For each=move || compare_options.with_value(|v| v.clone()) key=|e| e.id.clone() let:e>
                                    <option value=e.id.clone()>{e.name.clone()}</option>
                                </For>
                            </select>
                            <Show when=move || compare.get().is_some()>
                                {move || {
                                    let Some(other) = compare.get() else { return ().into_view() };
                                    let left = compare_cfg.with_value(|c| c.clone());
                                    let right = other.config.clone();
                                    let rows = vec![
                                        ("Mode", mode_label(&left.mode).to_string(), mode_label(&right.mode).to_string()),
                                        ("Epochs", left.epochs.to_string(), right.epochs.to_string()),
                                        ("Batch size", left.batch_size.to_string(), right.batch_size.to_string()),
                                        ("Grad accumulation", left.grad_accum.to_string(), right.grad_accum.to_string()),
                                        ("Learning rate", format!("{:.3e}", left.learning_rate), format!("{:.3e}", right.learning_rate)),
                                        ("Scheduler", left.scheduler.clone(), right.scheduler.clone()),
                                        ("Warmup", left.warmup_steps.to_string(), right.warmup_steps.to_string()),
                                        ("Sequence length", left.seq_len.to_string(), right.seq_len.to_string()),
                                        ("Optimizer", left.optimizer.clone(), right.optimizer.clone()),
                                        ("LoRA rank", left.lora_rank.to_string(), right.lora_rank.to_string()),
                                        ("LoRA alpha", left.lora_alpha.to_string(), right.lora_alpha.to_string()),
                                        ("Validation split", format!("{:.0}%", left.validation_split * 100.0), format!("{:.0}%", right.validation_split * 100.0)),
                                        ("Final loss", format_float(cmp_final, 4), format_float(other.final_loss, 4)),
                                        ("Best loss", format_float(cmp_best, 4), format_float(other.best_loss, 4)),
                                        ("Steps", cmp_steps.to_string(), other.steps.to_string()),
                                        ("Duration", format_duration(cmp_elapsed), format_duration(other.elapsed_secs)),
                                    ];
                                    view! {
                                        <div class="table-wrap compare-table">
                                            <table class="data compact">
                                                <thead><tr><th>"Field"</th><th>"This run"</th><th>{other.name.clone()}</th></tr></thead>
                                                <tbody>
                                                    {rows.into_iter().map(|(label, a, b)| {
                                                        let differs = a != b;
                                                        view! {
                                                            <tr class:diff=differs>
                                                                <td class="muted">{label}</td>
                                                                <td class="mono">{a}</td>
                                                                <td class="mono">{b}</td>
                                                            </tr>
                                                        }
                                                    }).collect_view()}
                                                </tbody>
                                            </table>
                                        </div>
                                    }.into_view()
                                }}
                            </Show>
                        </div>
                    }.into_view()
                }}
            </Show>
        </Panel>
    }
}
