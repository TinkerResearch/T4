//! Held-out evaluation: real loss and perplexity, no simulated metrics.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, ConfirmDialog, EmptyState, ErrorBanner, Field, Icon, Loading, Panel, PanelHead,
};
use crate::pages::PageHeader;
use crate::state::{format_duration, format_float, format_ms, format_number, AppCtx, ToastKind};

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
        <PageHeader title="Evaluation" description="Measure held-out cross-entropy and perplexity with the same tokenizer and model loader used in training." />
        <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
        <div class="training-layout">
            <div class="stack">
                <Panel>
                    <PanelHead title="New evaluation" />
                    <div class="panel-body form-grid">
                        <Field label="Model">
                            <select class="select" prop:value=move || cfg.get().model_dir on:change=move |ev| { let v = event_target_value(&ev); cfg.update(|c| c.model_dir = v); }>
                                <For each=move || models.get() key=|m| m.path.clone() let:m>
                                    <option value=m.path.clone()>{m.name.clone()}</option>
                                </For>
                            </select>
                        </Field>
                        <Field label="Dataset">
                            <select class="select" prop:value=move || cfg.get().dataset_path on:change=move |ev| { let v = event_target_value(&ev); cfg.update(|c| c.dataset_path = v); }>
                                <For each=move || datasets.get() key=|d| d.path.clone() let:d>
                                    <option value=d.path.clone()>{d.name.clone()}</option>
                                </For>
                            </select>
                        </Field>
                        <Field label="Adapter directory" hint="optional LoRA/QLoRA">
                            <div class="input-row">
                                <input class="input mono" prop:value=move || cfg.get().adapter_dir on:input=move |ev| { let v = event_target_value(&ev); cfg.update(|c| c.adapter_dir = v); } />
                                <button class="btn btn-ghost" on:click=browse_adapter><Icon name="folder" size=14 /></button>
                            </div>
                        </Field>
                        <Field label="Sequence length">
                            <input class="input" type="number" min="2" prop:value=move || cfg.get().seq_len.to_string() on:input=move |ev| { if let Ok(v) = event_target_value(&ev).parse::<usize>() { cfg.update(|c| c.seq_len = v); } } />
                        </Field>
                        <Field label="Batch size">
                            <input class="input" type="number" min="1" prop:value=move || cfg.get().batch_size.to_string() on:input=move |ev| { if let Ok(v) = event_target_value(&ev).parse::<usize>() { cfg.update(|c| c.batch_size = v); } } />
                        </Field>
                        <Field label="Max batches" hint="0 = all">
                            <input class="input" type="number" min="0" prop:value=move || cfg.get().max_batches.to_string() on:input=move |ev| { if let Ok(v) = event_target_value(&ev).parse::<usize>() { cfg.update(|c| c.max_batches = v); } } />
                        </Field>
                        <label class="check"><input type="checkbox" prop:checked=move || cfg.get().assistant_only_loss on:change=move |ev| { let v = event_target_checked(&ev); cfg.update(|c| c.assistant_only_loss = v); } /><span>"Assistant-only loss"</span></label>
                    </div>
                    <div class="panel-body row end">
                        <button class="btn btn-primary" disabled=move || running.get() on:click=run>
                            <Icon name="gauge" size=14 />
                            {move || if running.get() { "Evaluating…" } else { "Run evaluation" }}
                        </button>
                    </div>
                </Panel>
                <Panel>
                    <PanelHead title="History" />
                    <Show when=move || loading.get() && results.get().is_empty()><Loading rows=2 /></Show>
                    <Show
                        when=move || !results.get().is_empty()
                        fallback=|| view! { <div class="panel-body"><EmptyState title="No evaluations" body="Run an evaluation to record held-out loss and perplexity." icon_name="gauge" /></div> }
                    >
                        <table class="data selectable">
                            <thead><tr><th>"ID"</th><th>"Model"</th><th class="num">"Loss"</th><th class="num">"Perplexity"</th><th class="num">"Tokens"</th><th>"Created"</th></tr></thead>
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
                                                <td class="mono">{r.id.clone()}</td>
                                                <td class="muted mono">{crate::state::short_path(&r.model_dir, 32)}</td>
                                                <td class="num mono">{format_float(r.loss, 4)}</td>
                                                <td class="num mono">{format_float(r.perplexity, 3)}</td>
                                                <td class="num mono">{format_number(r.tokens as u64)}</td>
                                                <td class="muted">{format_ms(Some(r.created_at_ms))}</td>
                                            </tr>
                                        }
                                    }
                                </For>
                            </tbody>
                        </table>
                    </Show>
                </Panel>
                <Panel>
                    <PanelHead title="Perplexity comparison" />
                    <div class="panel-body">
                        <Show when=move || !results.get().is_empty() fallback=|| view! { <div class="muted small">"Results appear here after the first evaluation."</div> }>
                            <For each=move || results.get() key=|r| r.id.clone() let:r>
                                {
                                    let ppl = r.perplexity.unwrap_or(0.0);
                                    let pct = (ppl / max_ppl.get() * 100.0).clamp(0.0, 100.0);
                                    view! {
                                        <div class="bar-row">
                                            <span class="bar-label mono">{r.id.clone()}</span>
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
            <div class="stack">
                <Panel class="detail">
                    <PanelHead title="Result" />
                    <Show
                        when=move || selected.get().is_some()
                        fallback=|| view! { <div class="detail-empty"><Icon name="gauge" size=20 /><p>"Select a result to inspect its configuration."</p></div> }
                    >
                        {move || {
                            let Some(r) = selected.get() else { return ().into_view() };
                            let id = r.id.clone();
                            let error = r.error.clone();
                            let has_error = error.is_some();
                            view! {
                                <div class="panel-body">
                                    <div class="detail-title"><h3 class="mono">{r.id.clone()}</h3><Badge text="held-out" tone="info" /></div>
                                    <Show when=move || has_error>
                                        <div class="banner error"><Icon name="alert" size=14 /><span>{error.clone().unwrap_or_default()}</span></div>
                                    </Show>
                                    <div class="metric-grid">
                                        <div class="metric"><span>"Loss"</span><strong>{format_float(r.loss, 4)}</strong></div>
                                        <div class="metric"><span>"Perplexity"</span><strong>{format_float(r.perplexity, 3)}</strong></div>
                                        <div class="metric"><span>"Tokens"</span><strong>{format_number(r.tokens as u64)}</strong></div>
                                        <div class="metric"><span>"Batches"</span><strong>{r.batches}</strong></div>
                                        <div class="metric"><span>"Duration"</span><strong>{format_duration(r.duration_secs)}</strong></div>
                                    </div>
                                    <div class="config-table">
                                        <span>"Model"</span><span class="mono">{r.model_dir.clone()}</span>
                                        <span>"Dataset"</span><span class="mono">{r.dataset_path.clone()}</span>
                                        <span>"Adapter"</span><span class="mono">{if r.config.adapter_dir.is_empty() { "—".to_string() } else { r.config.adapter_dir.clone() }}</span>
                                        <span>"Sequence length"</span><span class="mono">{r.config.seq_len}</span>
                                        <span>"Batch size"</span><span class="mono">{r.config.batch_size}</span>
                                        <span>"Max batches"</span><span class="mono">{r.config.max_batches}</span>
                                    </div>
                                    <div class="row end">
                                        <button class="btn btn-danger" on:click=move |_| confirm.set(Some(id.clone()))><Icon name="trash" size=14 />"Delete result"</button>
                                    </div>
                                </div>
                            }.into_view()
                        }}
                    </Show>
                </Panel>
                <Panel>
                    <PanelHead title="Notes" />
                    <div class="panel-body">
                        <p class="hint">"Perplexity is exp(loss). Token counts come from the model tokenizer. Evaluation never simulates metrics: an unsupported model or dataset returns an error instead."</p>
                    </div>
                </Panel>
            </div>
        </div>
        <ConfirmDialog
            title="Delete evaluation?"
            body=Signal::derive(move || confirm.get().map(|id| format!("Evaluation {id} will be removed.")).unwrap_or_default())
            open=Signal::derive(move || confirm.get().is_some())
            busy=Signal::derive(move || busy.get())
            on_confirm=Callback::new(do_delete)
            on_cancel=Callback::new(move |_| confirm.set(None))
        />
    }
}
