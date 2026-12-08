//! Experiment history and per-run detail.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, ConfirmDialog, CopyButton, EmptyState, ErrorBanner, Icon, Loading, Panel, Sparkline,
    StatePill,
};
use crate::pages::PageHeader;
use crate::state::{
    format_bytes, format_duration, format_float, format_ms, state_label, AppCtx, ToastKind,
};

#[component]
pub fn ExperimentsPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let list = create_rw_signal(Vec::<t4_studio_api::ExperimentSummary>::new());
    let selected = create_rw_signal(None::<t4_studio_api::Experiment>);
    let checkpoints = create_rw_signal(Vec::<t4_studio_api::CheckpointInfo>::new());
    let error = create_rw_signal(None::<String>);
    let loading = create_rw_signal(true);
    let confirm = create_rw_signal(None::<String>);
    let busy = create_rw_signal(false);

    create_effect(move |_| {
        let _ = ctx.data_revision.get();
        loading.set(true);
        spawn_local(async move {
            match api::list_experiments().await {
                Ok(items) => list.set(items),
                Err(e) => error.set(Some(e)),
            }
            if let Ok(c) = api::list_checkpoints().await {
                checkpoints.set(c);
            }
            if let Some(id) = selected.get_untracked().map(|e| e.id) {
                match api::get_experiment(id).await {
                    Ok(exp) => selected.set(Some(exp)),
                    Err(_) => selected.set(None),
                }
            }
            loading.set(false);
        });
    });

    let choose = move |id: String| {
        spawn_local(async move {
            match api::get_experiment(id).await {
                Ok(exp) => selected.set(Some(exp)),
                Err(e) => ctx.error(e),
            }
        });
    };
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
        <PageHeader
            title="Experiments"
            description="Every run with its full configuration, loss series and associated checkpoints."
            actions=view! {
                <button class="btn btn-sm btn-primary" on:click=move |_| ctx.navigate(crate::state::Page::Training)>
                    <Icon name="play" size=14 />"New run"
                </button>
            }.into_view()
        />
        <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
        <Show when=move || loading.get() && list.get().is_empty()><Loading rows=3 /></Show>
        <Show
            when=move || !list.get().is_empty()
            fallback=|| view! {
                <Panel>
                    <EmptyState title="No experiments" body="Runs are recorded automatically when you start training." icon_name="flask" />
                </Panel>
            }
        >
            <div class="split wide-detail">
                <Panel>
                    <table class="data selectable">
                        <thead>
                            <tr><th>"Run"</th><th>"Status"</th><th>"Mode"</th><th>"Model"</th><th class="num">"Steps"</th><th class="num">"Loss"</th><th>"Started"</th></tr>
                        </thead>
                        <tbody>
                            <For each=move || list.get() key=|e| e.id.clone() let:exp>
                                {
                                    let id = exp.id.clone();
                                    let row_id = exp.id.clone();
                                    view! {
                                        <tr
                                            class:selected=move || selected.get().map(|s| s.id == row_id).unwrap_or(false)
                                            on:click=move |_| choose(id.clone())
                                        >
                                            <td>
                                                <div class="cell-main"><span class="mono">{exp.name.clone()}</span></div>
                                                <span class="cell-sub mono">{exp.id.clone()}</span>
                                            </td>
                                            <td><span class=format!("pill {}", crate::state::state_class(&exp.status))><span class="dot"></span>{state_label(&exp.status)}</span></td>
                                            <td><Badge text=exp.mode.clone() tone="muted" /></td>
                                            <td class="muted">{exp.model_name.clone()}</td>
                                            <td class="num mono">{exp.steps}</td>
                                            <td class="num mono">{format_float(exp.final_loss, 4)}</td>
                                            <td class="muted">{format_ms(Some(exp.started_at_ms))}</td>
                                        </tr>
                                    }
                                }
                            </For>
                        </tbody>
                    </table>
                </Panel>
                <ExperimentDetail
                    selected=selected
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
                confirm.get().map(|id| format!("{id} and its output directory will be removed from disk.")).unwrap_or_default()
            })
            open=Signal::derive(move || confirm.get().is_some())
            busy=Signal::derive(move || busy.get())
            on_confirm=Callback::new(do_delete)
            on_cancel=Callback::new(move |_| confirm.set(None))
        />
    }
}

#[component]
fn ExperimentDetail(
    selected: RwSignal<Option<t4_studio_api::Experiment>>,
    checkpoints: RwSignal<Vec<t4_studio_api::CheckpointInfo>>,
    on_delete: Callback<()>,
) -> impl IntoView {
    view! {
        <Panel class="detail">
            <Show
                when=move || selected.get().is_some()
                fallback=|| view! {
                    <div class="detail-empty"><Icon name="flask" size=20 /><p>"Select an experiment to see its configuration and metrics."</p></div>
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
                    let has_loss = !loss_series.is_empty();
                    let eval_losses = exp.eval_losses.iter().map(|(_, v)| *v).collect::<Vec<_>>();
                    let has_eval = !eval_losses.is_empty();
                    let final_loss = exp.final_loss;
                    let best_loss = exp.best_loss;
                    let steps = exp.steps;
                    let micros = exp.micros;
                    let elapsed = exp.elapsed_secs;
                    let started = exp.started_at_ms;
                    let finished = exp.finished_at_ms;
                    let cfg = exp.config.clone();
                    let rows = checkpoints
                        .get()
                        .into_iter()
                        .filter(|c| c.experiment_id.as_deref() == Some(id.as_str()))
                        .collect::<Vec<_>>();
                    let has_rows = !rows.is_empty();
                    let rows = store_value(rows);
                    let copy_id = id.clone();
                    view! {
                        <div class="panel-body">
                            <div class="detail-title">
                                <div>
                                    <h3>{name}</h3>
                                    <span class="mono muted">{id.clone()}</span>
                                </div>
                                <div class="row">
                                    <StatePill state=Signal::derive({
                                        let status = status.clone();
                                        move || status.clone()
                                    }) />
                                    <button class="btn btn-sm btn-danger" on:click=move |_| on_delete.call(())><Icon name="trash" size=13 />"Delete"</button>
                                </div>
                            </div>
                            <Show when=move || has_error>
                                <div class="banner error"><Icon name="alert" size=14 /><span>{error.clone().unwrap_or_default()}</span></div>
                            </Show>
                            <div class="kv-grid">
                                <div class="kv"><span class="kv-label">"Mode"</span><span class="kv-value">{cfg.mode.clone()}</span></div>
                                <div class="kv"><span class="kv-label">"Final loss"</span><span class="kv-value mono">{format_float(final_loss, 4)}</span></div>
                                <div class="kv"><span class="kv-label">"Best loss"</span><span class="kv-value mono">{format_float(best_loss, 4)}</span></div>
                                <div class="kv"><span class="kv-label">"Steps"</span><span class="kv-value mono">{steps}</span></div>
                                <div class="kv"><span class="kv-label">"Micro-batches"</span><span class="kv-value mono">{micros}</span></div>
                                <div class="kv"><span class="kv-label">"Elapsed"</span><span class="kv-value mono">{format_duration(elapsed)}</span></div>
                                <div class="kv"><span class="kv-label">"Started"</span><span class="kv-value">{format_ms(Some(started))}</span></div>
                                <div class="kv"><span class="kv-label">"Finished"</span><span class="kv-value">{format_ms(finished)}</span></div>
                                <div class="kv wide"><span class="kv-label">"Output"</span><span class="kv-value mono">{output_dir}</span></div>
                            </div>
                            <Show when=move || has_loss>
                                <Sparkline data=Signal::derive({
                                    let data = loss_series.clone();
                                    move || data.clone()
                                }) width=760.0 height=140.0 label="Training loss" />
                            </Show>
                            <Show when=move || has_eval>
                                <Sparkline data=Signal::derive({
                                    let data = eval_losses.clone();
                                    move || data.clone()
                                }) width=760.0 height=90.0 color="var(--blue)" label="Validation loss" />
                            </Show>
                            <div class="section-title"><h3>"Configuration"</h3></div>
                            <div class="config-table">
                                <span>"Model"</span><span class="mono">{cfg.model_dir.clone()}</span>
                                <span>"Dataset"</span><span class="mono">{cfg.dataset_path.clone()}</span>
                                <span>"Epochs"</span><span class="mono">{cfg.epochs}</span>
                                <span>"Batch / accumulation"</span><span class="mono">{format!("{} / {}", cfg.batch_size, cfg.grad_accum)}</span>
                                <span>"Learning rate"</span><span class="mono">{format!("{:.3e}", cfg.learning_rate)}</span>
                                <span>"Sequence length"</span><span class="mono">{cfg.seq_len}</span>
                                <span>"Optimizer"</span><span class="mono">{cfg.optimizer.clone()}</span>
                                <span>"LoRA"</span><span class="mono">{format!("rank {} · alpha {}", cfg.lora_rank, cfg.lora_alpha)}</span>
                                <span>"Precision / device"</span><span class="mono">{format!("{} / {}", cfg.precision, cfg.device)}</span>
                                <span>"Validation split"</span><span class="mono">{format!("{:.0}%", cfg.validation_split * 100.0)}</span>
                                <span>"Checkpoint every"</span><span class="mono">{cfg.checkpoint_every}</span>
                                <span>"Seed"</span><span class="mono">{cfg.seed}</span>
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
                                                <td><Badge text=ckpt.mode.clone() tone="muted" /></td>
                                                <td class="num mono">{format_bytes(ckpt.bytes)}</td>
                                            </tr>
                                        </For>
                                    </tbody>
                                </table>
                            </Show>
                            <div class="row end">
                                <CopyButton text=Signal::derive({
                                    let id = copy_id.clone();
                                    move || id.clone()
                                }) label="Copy run id" />
                            </div>
                        </div>
                    }.into_view()
                }}
            </Show>
        </Panel>
    }
}
