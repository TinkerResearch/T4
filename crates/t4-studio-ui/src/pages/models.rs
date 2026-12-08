//! Model browser, importer, inspector and deletion.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, ConfirmDialog, CopyButton, EmptyState, ErrorBanner, Icon, Loading, Panel, PanelHead,
};
use crate::pages::PageHeader;
use crate::state::{format_bytes, format_ms, format_number, short_path, AppCtx, ToastKind};

#[component]
pub fn ModelsPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let models = create_rw_signal(Vec::<t4_studio_api::ModelInfo>::new());
    let error = create_rw_signal(None::<String>);
    let loading = create_rw_signal(true);
    let search = create_rw_signal(String::new());
    let sort = create_rw_signal("name".to_string());
    let selected = create_rw_signal(None::<t4_studio_api::ModelInfo>);
    let confirm = create_rw_signal(None::<t4_studio_api::ModelInfo>);
    let busy = create_rw_signal(false);

    create_effect(move |_| {
        let _ = ctx.data_revision.get();
        loading.set(true);
        spawn_local(async move {
            match api::list_models().await {
                Ok(list) => {
                    if let Some(current) = selected.get_untracked() {
                        if let Some(fresh) = list.iter().find(|m| m.path == current.path) {
                            selected.set(Some(fresh.clone()));
                        } else {
                            selected.set(None);
                        }
                    }
                    models.set(list);
                    error.set(None);
                }
                Err(e) => error.set(Some(e)),
            }
            loading.set(false);
        });
    });

    let filtered = create_memo(move |_| {
        let q = search.get().to_lowercase();
        let mut list: Vec<t4_studio_api::ModelInfo> = models
            .get()
            .into_iter()
            .filter(|m| {
                q.is_empty()
                    || m.name.to_lowercase().contains(&q)
                    || m.architecture.to_lowercase().contains(&q)
                    || m.path.to_lowercase().contains(&q)
            })
            .collect();
        match sort.get().as_str() {
            "params" => list.sort_by_key(|a| std::cmp::Reverse(a.parameters)),
            "modified" => list.sort_by_key(|a| std::cmp::Reverse(a.modified_ms)),
            _ => list.sort_by_key(|a| a.name.to_lowercase()),
        }
        list
    });

    let import = move |_| {
        spawn_local(async move {
            match api::pick_path("directory").await {
                Ok(Some(path)) => match api::import_model(path, String::new()).await {
                    Ok(model) => {
                        ctx.toast(ToastKind::Success, format!("Imported {}", model.name));
                        selected.set(Some(model));
                        ctx.reload();
                    }
                    Err(e) => ctx.error(e),
                },
                Ok(None) => {}
                Err(e) => ctx.error(e),
            }
        });
    };
    let demo = move |_| {
        spawn_local(async move {
            match api::create_demo_workspace().await {
                Ok(model) => {
                    ctx.toast(ToastKind::Success, "Demo model and dataset created");
                    selected.set(Some(model));
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
        });
    };
    let do_delete = move |_| {
        let Some(model) = confirm.get_untracked() else {
            return;
        };
        busy.set(true);
        spawn_local(async move {
            match api::delete_model(model.path.clone()).await {
                Ok(()) => {
                    ctx.toast(ToastKind::Warn, format!("Deleted {}", model.name));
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
            title="Models"
            description="Model directories with real config, tokenizer and adapter metadata."
            actions=view! {
                <button class="btn btn-sm btn-ghost" on:click=demo><Icon name="zap" size=14 />"Demo"</button>
                <button class="btn btn-sm btn-primary" on:click=import><Icon name="upload" size=14 />"Import"</button>
            }.into_view()
        />
        <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
        <div class="toolbar">
            <div class="search-box">
                <Icon name="search" size=14 />
                <input
                    class="input bare"
                    placeholder="Search models…"
                    prop:value=move || search.get()
                    on:input=move |ev| search.set(event_target_value(&ev))
                />
            </div>
            <div class="toolbar-right">
                <span class="muted small">{move || format!("{} model(s)", filtered.get().len())}</span>
                <select
                    class="select"
                    prop:value=move || sort.get()
                    on:change=move |ev| sort.set(event_target_value(&ev))
                >
                    <option value="name">"Name"</option>
                    <option value="params">"Parameters"</option>
                    <option value="modified">"Modified"</option>
                </select>
            </div>
        </div>
        <Show when=move || loading.get() && models.get().is_empty()><Loading rows=3 /></Show>
        <Show
            when=move || !filtered.get().is_empty()
            fallback=move || view! {
                <Panel>
                    <EmptyState
                        title="No models yet"
                        body="Import a Hugging Face model directory or create the built-in demo workspace."
                        icon_name="box"
                        action=view! {
                            <button class="btn btn-primary" on:click=demo><Icon name="zap" size=14 />"Create demo workspace"</button>
                        }.into_view()
                    />
                </Panel>
            }
        >
            <div class="split">
                <Panel>
                    <table class="data selectable">
                        <thead>
                            <tr><th>"Model"</th><th>"Architecture"</th><th class="num">"Params"</th><th class="num">"Size"</th><th>"Modified"</th><th></th></tr>
                        </thead>
                        <tbody>
                            <For each=move || filtered.get() key=|m| m.path.clone() let:model>
                                {
                                    let row = model.clone();
                                    let row_path = model.path.clone();
                                    let delete_target = model.clone();
                                    let has_error = model.error.is_some();
                                    view! {
                                        <tr
                                            class:selected=move || selected.get().map(|s| s.path == row_path).unwrap_or(false)
                                            on:click=move |_| selected.set(Some(row.clone()))
                                        >
                                            <td>
                                                <div class="cell-main">
                                                    <span class="mono">{model.name.clone()}</span>
                                                    <Show when=move || has_error>
                                                        <Badge text="invalid" tone="danger" />
                                                    </Show>
                                                </div>
                                                <span class="cell-sub mono">{short_path(&model.path, 54)}</span>
                                            </td>
                                            <td class="muted">{model.architecture.clone()}</td>
                                            <td class="num mono">{format_number(model.parameters)}</td>
                                            <td class="num mono">{format_bytes(model.bytes_on_disk)}</td>
                                            <td class="muted">{format_ms(model.modified_ms)}</td>
                                            <td class="actions-cell">
                                                <button
                                                    class="icon-btn"
                                                    title="Delete model"
                                                    on:click=move |ev| {
                                                        ev.stop_propagation();
                                                        confirm.set(Some(delete_target.clone()));
                                                    }
                                                >
                                                    <Icon name="trash" size=14 />
                                                </button>
                                            </td>
                                        </tr>
                                    }
                                }
                            </For>
                        </tbody>
                    </table>
                </Panel>
                <ModelDetail selected=selected />
            </div>
        </Show>
        <ConfirmDialog
            title="Delete model?"
            body=Signal::derive(move || {
                confirm
                    .get()
                    .map(|m| format!("{} will be removed from disk. This cannot be undone.", m.path))
                    .unwrap_or_default()
            })
            open=Signal::derive(move || confirm.get().is_some())
            busy=Signal::derive(move || busy.get())
            on_confirm=Callback::new(do_delete)
            on_cancel=Callback::new(move |_| confirm.set(None))
        />
    }
}

#[component]
fn ModelDetail(selected: RwSignal<Option<t4_studio_api::ModelInfo>>) -> impl IntoView {
    view! {
        <Panel class="detail">
            <PanelHead title="Inspector" />
            <Show
                when=move || selected.get().is_some()
                fallback=|| view! {
                    <div class="detail-empty">
                        <Icon name="box" size=20 />
                        <p>"Select a model to inspect its configuration."</p>
                    </div>
                }
            >
                {move || {
                    let Some(m) = selected.get() else { return ().into_view() };
                    let name = m.name.clone();
                    let path = m.path.clone();
                    let copy_path = path.clone();
                    let architecture = m.architecture.clone();
                    let error = m.error.clone();
                    let has_error = error.is_some();
                    let has_adapter = m.has_adapter;
                    let has_quant = m.has_quant;
                    let has_tokenizer = m.has_tokenizer;
                    let parameters = format!(
                        "{}{}",
                        format_number(m.parameters),
                        if m.parameters_exact { "" } else { " (est.)" }
                    );
                    view! {
                        <div class="panel-body">
                            <div class="detail-title">
                                <h3 class="mono">{name}</h3>
                                <CopyButton text=Signal::derive(move || copy_path.clone()) label="Path" />
                            </div>
                            <Show when=move || has_error>
                                <div class="banner error"><Icon name="alert" size=14 /><span>{error.clone().unwrap_or_default()}</span></div>
                            </Show>
                            <div class="kv-grid">
                                <div class="kv"><span class="kv-label">"Architecture"</span><span class="kv-value">{architecture}</span></div>
                                <div class="kv"><span class="kv-label">"Parameters"</span><span class="kv-value mono">{parameters}</span></div>
                                <div class="kv"><span class="kv-label">"Layers"</span><span class="kv-value mono">{m.layers}</span></div>
                                <div class="kv"><span class="kv-label">"Hidden"</span><span class="kv-value mono">{m.hidden}</span></div>
                                <div class="kv"><span class="kv-label">"Heads / KV"</span><span class="kv-value mono">{format!("{} / {}", m.heads, m.kv_heads)}</span></div>
                                <div class="kv"><span class="kv-label">"Vocab"</span><span class="kv-value mono">{format_number(m.vocab as u64)}</span></div>
                                <div class="kv"><span class="kv-label">"Context"</span><span class="kv-value mono">{format_number(m.context as u64)}</span></div>
                                <div class="kv"><span class="kv-label">"On disk"</span><span class="kv-value mono">{format_bytes(m.bytes_on_disk)}</span></div>
                                <div class="kv wide"><span class="kv-label">"Directory"</span><span class="kv-value mono">{path}</span></div>
                            </div>
                            <div class="chip-row">
                                <Badge text=if has_tokenizer { "tokenizer" } else { "no tokenizer" } tone=if has_tokenizer { "ok" } else { "danger" } />
                                <Show when=move || has_adapter><Badge text="LoRA adapter" tone="info" /></Show>
                                <Show when=move || has_quant><Badge text="quantized" tone="info" /></Show>
                                <Badge text="f32 training" tone="muted" />
                            </div>
                        </div>
                    }.into_view()
                }}
            </Show>
        </Panel>
    }
}
