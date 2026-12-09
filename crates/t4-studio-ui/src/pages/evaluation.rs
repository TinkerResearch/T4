//! Held-out evaluation: real loss and perplexity with the training tokenizer.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, ConfirmDialog, EmptyState, ErrorBanner, Field, Icon, Loading, Panel, PanelHead, Toggle,
};
use crate::pages::PageHeader;
use crate::state::{
    format_duration, format_float, format_ms, format_number, short_path, AppCtx, Page, ToastKind,
};

#[component]
pub fn EvaluationPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let models = create_rw_signal(Vec::<t4_studio_api::ModelInfo>::new());
    let datasets = create_rw_signal(Vec::<t4_studio_api::DatasetInfo>::new());
    let results = create_rw_signal(Vec::<t4_studio_api::EvaluationResult>::new());
    let cfg = create_rw_signal(t4_studio_api::EvaluationConfig::default());
    let selected = create_rw_signal(None::<t4_studio_api::EvaluationResult>);
    let error = create_rw_signal(None::<String>);
    let loading = create_rw_signal(true);
    let running = create_rw_signal(false);
    let confirm = create_rw_signal(None::<String>);
    let busy = create_rw_signal(false);
    let model_select = create_node_ref::<html::Select>();
    let dataset_select = create_node_ref::<html::Select>();

    create_effect(move |_| {
        let path = cfg.get().model_dir;
        let _ = models.get();
        if let Some(el) = model_select.get() {
            if el.value() != path {
                el.set_value(&path);
            }
        }
    });
    create_effect(move |_| {
        let path = cfg.get().dataset_path;
        let _ = datasets.get();
        if let Some(el) = dataset_select.get() {
            if el.value() != path {
                el.set_value(&path);
            }
        }
    });

    create_effect(move |_| {
        let _ = ctx.data_revision.get();
        loading.set(true);
        spawn_local(async move {
            if let Ok(m) = api::list_models().await {
                models.set(m);
            }
            if let Ok(d) = api::list_datasets().await {
                datasets.set(d);
            }
            match api::list_evaluations().await {
                Ok(r) => results.set(r),
                Err(e) => error.set(Some(e)),
            }
            loading.set(false);
        });
    });

    create_effect(move |_| {
        if let Some(path) = ctx.pending_eval_model.get() {
            cfg.update(|c| c.model_dir = path);
            ctx.pending_eval_model.set(None);
        }
        if let Some(path) = ctx.pending_eval_dataset.get() {
            cfg.update(|c| c.dataset_path = path);
            ctx.pending_eval_dataset.set(None);
        }
    });
    create_effect(move |_| {
        let ms = models.get();
        if cfg.get_untracked().model_dir.trim().is_empty() {
            if let Some(m) = ms.first() {
                cfg.update(|c| c.model_dir = m.path.clone());
            }
        }
    });
    create_effect(move |_| {
        let ds = datasets.get();
        if cfg.get_untracked().dataset_path.trim().is_empty() {
            if let Some(d) = ds.first() {
                cfg.update(|c| c.dataset_path = d.path.clone());
            }
        }
    });

    let run = move |_| {
        let config = cfg.get_untracked();
        if config.model_dir.trim().is_empty() || config.dataset_path.trim().is_empty() {
            ctx.error("Choose a model and an evaluation dataset first.");
            return;
        }
        running.set(true);
        spawn_local(async move {
            match api::run_evaluation(config).await {
                Ok(result) => {
                    ctx.toast(
                        ToastKind::Success,
                        format!(
                            "Evaluation finished: loss {}, perplexity {}",
                            format_float(result.loss, 4),
                            format_float(result.perplexity, 3)
                        ),
                    );
                    selected.set(Some(result));
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
            running.set(false);
        });
    };
    let browse_adapter = move |_| {
        spawn_local(async move {
            if let Ok(Some(path)) = api::pick_path("directory").await {
                cfg.update(|c| c.adapter_dir = path);
            }
        });
    };
    let do_delete = move |_| {
        let Some(id) = confirm.get_untracked() else {
            return;
        };
        busy.set(true);
        spawn_local(async move {
            match api::delete_evaluation(id.clone()).await {
                Ok(()) => {
                    ctx.toast(ToastKind::Warn, format!("Deleted evaluation {id}"));
                    selected.set(None);
                    confirm.set(None);
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
            busy.set(false);
        });
    };
    let max_ppl = create_memo(move |_| {
        results
            .get()
            .iter()
            .filter_map(|r| r.perplexity)
            .fold(0.0_f64, f64::max)
            .max(1e-6)
    });

    view! {
        <div class="page">
            <PageHeader page=Page::Evaluation />
            <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
            <Show
                when=move || !models.get().is_empty() && !datasets.get().is_empty()
                fallback=move || view! {
                    <Panel>
                        <EmptyState
                            title="Evaluation needs a model and a dataset"
                            body="Create the demo workspace or import a model and dataset. Evaluation uses the same tokenizer and loader as training."
                            icon_name="gauge"
                            action=view! {
                                <button class="btn btn-primary" on:click=move |_| ctx.navigate(Page::Training)>
                                    <Icon name="play" size=14 />"Open training"
                                </button>
                            }.into_view()
                        />
                    </Panel>
                }
            >
                <div class="training-grid">
                    <div class="config-col stack">
                        <Panel>
                            <PanelHead title="New evaluation" sub="Held-out loss and perplexity" />
                            <div class="panel-body form-grid">
                                <Field label="Model">
                                    <select node_ref=model_select class="select" prop:value=move || cfg.get().model_dir on:change=move |ev| { let v = event_target_value(&ev); cfg.update(|c| c.model_dir = v); }>
                                        <option value="" selected=move || cfg.get().model_dir.is_empty()>"Select a model…"</option>
                                        <For each=move || models.get() key=|m| m.path.clone() let:m>
                                            {
                                                let value = m.path.clone();
                                                let label = m.name.clone();
                                                let selected = m.path.clone();
                                                view! {
                                                    <option value=value selected=move || cfg.get().model_dir == selected>{label}</option>
                                                }
                                            }
                                        </For>
                                    </select>
                                </Field>
                                <Field label="Dataset">
                                    <select node_ref=dataset_select class="select" prop:value=move || cfg.get().dataset_path on:change=move |ev| { let v = event_target_value(&ev); cfg.update(|c| c.dataset_path = v); }>
                                        <option value="" selected=move || cfg.get().dataset_path.is_empty()>"Select a dataset…"</option>
                                        <For each=move || datasets.get() key=|d| d.path.clone() let:d>
                                            {
                                                let value = d.path.clone();
                                                let label = d.name.clone();
                                                let selected = d.path.clone();
                                                view! {
                                                    <option value=value selected=move || cfg.get().dataset_path == selected>{label}</option>
                                                }
                                            }
                                        </For>
                                    </select>
                                </Field>
                                <Field label="Adapter directory" hint="optional LoRA/QLoRA">
                                    <div class="input-row">
                                        <input class="input mono" prop:value=move || cfg.get().adapter_dir on:input=move |ev| { let v = event_target_value(&ev); cfg.update(|c| c.adapter_dir = v); } />
                                        <button class="btn btn-secondary" on:click=browse_adapter><Icon name="folder" size=14 /></button>
                                    </div>
                                </Field>
                                <Field label="Sequence length">
                                    <input class="input mono" type="number" min="2" prop:value=move || cfg.get().seq_len.to_string() on:input=move |ev| { if let Ok(v) = event_target_value(&ev).parse::<usize>() { cfg.update(|c| c.seq_len = v); } } />
                                </Field>
                                <Field label="Batch size">
                                    <input class="input mono" type="number" min="1" prop:value=move || cfg.get().batch_size.to_string() on:input=move |ev| { if let Ok(v) = event_target_value(&ev).parse::<usize>() { cfg.update(|c| c.batch_size = v); } } />
                                </Field>
                                <Field label="Max batches" hint="0 = all">
                                    <input class="input mono" type="number" min="0" prop:value=move || cfg.get().max_batches.to_string() on:input=move |ev| { if let Ok(v) = event_target_value(&ev).parse::<usize>() { cfg.update(|c| c.max_batches = v); } } />
                                </Field>
                                <Toggle label="Assistant-only loss" checked=Signal::derive(move || cfg.get().assistant_only_loss) on_change=Callback::new(move |v| cfg.update(|c| c.assistant_only_loss = v)) />
                            </div>
                            <div class="panel-foot row end">
                                <button class="btn btn-primary" disabled=move || running.get() on:click=run>
                                    <Icon name="gauge" size=14 />
                                    {move || if running.get() { "Evaluating…" } else { "Run evaluation" }}
                                </button>
                            </div>
                        </Panel>
                        <Panel>
                            <PanelHead title="History" sub="Every recorded measurement" />
                            <Show when=move || loading.get() && results.get().is_empty()><Loading rows=2 /></Show>
                            <Show
                                when=move || !results.get().is_empty()
                                fallback=|| view! { <div class="panel-body"><EmptyState title="No evaluations" body="Run an evaluation to record held-out loss and perplexity." icon_name="gauge" /></div> }
                            >
                                <div class="table-wrap">
                                    <table class="data compact selectable">
                                        <thead><tr><th>"Result"</th><th class="num">"Loss"</th><th class="num">"Perplexity"</th><th class="num">"Tokens"</th><th>"Created"</th></tr></thead>
                                        <tbody>
                                            <For each=move || results.get() key=|r| r.id.clone() let:r>
                                                {
                                                    let row = r.clone();
                                                    let row_id = r.id.clone();
                                                    view! {
                                                        <tr
                                                            class:selected=move || selected.get().map(|s| s.id == row_id).unwrap_or(false)
                                                            on:click=move |_| selected.set(Some(row.clone()))
                                                        >
                                                            <td>
                                                                <div class="cell-main"><span class="mono cell-strong">{r.id.clone()}</span></div>
                                                                <span class="cell-sub mono">{format!("{} · {} · {}", short_path(&r.model_dir, 22), short_path(&r.dataset_path, 22), format_duration(r.duration_secs))}</span>
                                                            </td>
                                                            <td class="num mono">{format_float(r.loss, 4)}</td>
                                                            <td class="num mono">{format_float(r.perplexity, 3)}</td>
                                                            <td class="num mono">{format_number(r.tokens as u64)}</td>
                                                            <td class="muted nowrap">{format_ms(Some(r.created_at_ms))}</td>
                                                        </tr>
                                                    }
                                                }
                                            </For>
                                        </tbody>
                                    </table>
                                </div>
                            </Show>
                        </Panel>
                        <Panel>
                            <PanelHead title="Perplexity comparison" sub="Lower is better" />
                            <div class="panel-body">
                                <Show when=move || !results.get().is_empty() fallback=|| view! { <div class="muted small">"Results appear here after the first evaluation."</div> }>
                                    <For each=move || results.get() key=|r| r.id.clone() let:r>
                                        {
                                            let ppl = r.perplexity.unwrap_or(0.0);
                                            let pct = (ppl / max_ppl.get() * 100.0).clamp(0.0, 100.0);
                                            view! {
                                                <div class="bar-row">
                                                    <span class="bar-label mono" title=r.id.clone()>{r.id.clone()}</span>
                                                    <div class="bar"><div class="bar-fill" style=format!("width:{pct:.1}%")></div></div>
                                                    <span class="bar-value mono">{format_float(r.perplexity, 3)}</span>
                                                </div>
                                            }
                                        }
                                    </For>
                                </Show>
                            </div>
                        </Panel>
                    </div>
                    <div class="monitor-col">
                        <Panel class="detail">
                            <PanelHead title="Result detail" />
                            <Show
                                when=move || selected.get().is_some()
                                fallback=|| view! { <div class="detail-empty"><Icon name="gauge" size=20 /><p>"Select a result to inspect its configuration."</p></div> }
                            >
                                {move || {
                                    let Some(r) = selected.get() else { return ().into_view() };
                                    let id = r.id.clone();
                                    let error = r.error.clone();
                                    let has_error = error.is_some();
                                    let model = r.model_dir.clone();
                                    let dataset = r.dataset_path.clone();
                                    let adapter = r.config.adapter_dir.clone();
                                    let seq_len = r.config.seq_len;
                                    let batch = r.config.batch_size;
                                    let max_batches = r.config.max_batches;
                                    let assistant = r.config.assistant_only_loss;
                                    let delete_id = id.clone();
                                    view! {
                                        <div class="panel-body">
                                            <div class="detail-title">
                                                <div>
                                                    <h3 class="mono">{id}</h3>
                                                    <Badge text="held-out" tone="info" />
                                                </div>
                                                <button class="btn btn-sm btn-danger" on:click=move |_| confirm.set(Some(delete_id.clone()))><Icon name="trash" size=13 />"Delete"</button>
                                            </div>
                                            <Show when=move || has_error>
                                                <div class="banner error"><Icon name="alert" size=14 /><span>{error.clone().unwrap_or_default()}</span></div>
                                            </Show>
                                            <div class="metric-row">
                                                <div class="metric"><span class="metric-label">"Loss"</span><strong class="metric-value mono">{format_float(r.loss, 4)}</strong></div>
                                                <div class="metric"><span class="metric-label">"Perplexity"</span><strong class="metric-value mono">{format_float(r.perplexity, 3)}</strong></div>
                                                <div class="metric"><span class="metric-label">"Tokens"</span><strong class="metric-value mono">{format_number(r.tokens as u64)}</strong></div>
                                                <div class="metric"><span class="metric-label">"Batches"</span><strong class="metric-value mono">{r.batches}</strong></div>
                                                <div class="metric"><span class="metric-label">"Duration"</span><strong class="metric-value mono">{format_duration(r.duration_secs)}</strong></div>
                                            </div>
                                            <div class="config-table">
                                                <span>"Model"</span><span class="mono">{model}</span>
                                                <span>"Dataset"</span><span class="mono">{dataset}</span>
                                                <span>"Adapter"</span><span class="mono">{if adapter.is_empty() { "—".to_string() } else { adapter }}</span>
                                                <span>"Sequence length"</span><span class="mono">{seq_len}</span>
                                                <span>"Batch size"</span><span class="mono">{batch}</span>
                                                <span>"Max batches"</span><span class="mono">{max_batches}</span>
                                                <span>"Assistant-only loss"</span><span class="mono">{if assistant { "yes" } else { "no" }}</span>
                                            </div>
                                        </div>
                                    }.into_view()
                                }}
                            </Show>
                        </Panel>
                        <Panel>
                            <PanelHead title="Method" />
                            <div class="panel-body">
                                <p class="hint">"Perplexity is exp(loss). Token counts come from the model tokenizer. Evaluation never simulates metrics: an unsupported model or dataset returns an error instead."</p>
                            </div>
                        </Panel>
                    </div>
                </div>
            </Show>
            <ConfirmDialog
                title="Delete evaluation?"
                body=Signal::derive(move || confirm.get().map(|id| format!("Evaluation {id} will be removed.")).unwrap_or_default())
                open=Signal::derive(move || confirm.get().is_some())
                busy=Signal::derive(move || busy.get())
                on_confirm=Callback::new(do_delete)
                on_cancel=Callback::new(move |_| confirm.set(None))
            />
        </div>
    }
}
