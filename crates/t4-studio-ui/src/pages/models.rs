//! Model library: a dense table with a contextual inspector.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, ConfirmDialog, CopyButton, EmptyState, ErrorBanner, Field, Icon, Loading, Modal, Panel,
    PanelHead,
};
use crate::pages::PageHeader;
use crate::state::{
    dtype_label, format_bytes, format_count, format_ms, format_number, short_path, AppCtx, Page,
    ToastKind,
};

#[component]
pub fn ModelsPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let models = create_rw_signal(Vec::<t4_studio_api::ModelInfo>::new());
    let error = create_rw_signal(None::<String>);
    let loading = create_rw_signal(true);
    let search = create_rw_signal(String::new());
    let architecture = create_rw_signal("all".to_string());
    let sort = create_rw_signal("name".to_string());
    let selected = create_rw_signal(None::<t4_studio_api::ModelInfo>);
    let confirm = create_rw_signal(None::<t4_studio_api::ModelInfo>);
    let busy = create_rw_signal(false);
    let import_open = create_rw_signal(false);
    let import_source = create_rw_signal(String::new());
    let import_name = create_rw_signal(String::new());
    let importing = create_rw_signal(false);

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

    let architectures = create_memo(move |_| {
        let mut values = models
            .get()
            .into_iter()
            .map(|m| m.architecture)
            .filter(|a| !a.is_empty() && a != "unknown")
            .collect::<Vec<_>>();
        values.sort();
        values.dedup();
        values
    });

    let filtered = create_memo(move |_| {
        let q = search.get().to_lowercase();
        let arch = architecture.get();
        let mut list: Vec<t4_studio_api::ModelInfo> = models
            .get()
            .into_iter()
            .filter(|m| {
                q.is_empty()
                    || m.name.to_lowercase().contains(&q)
                    || m.architecture.to_lowercase().contains(&q)
                    || m.path.to_lowercase().contains(&q)
            })
            .filter(|m| arch == "all" || m.architecture == arch)
            .collect();
        match sort.get().as_str() {
            "params" => list.sort_by_key(|a| std::cmp::Reverse(a.parameters)),
            "size" => list.sort_by_key(|a| std::cmp::Reverse(a.bytes_on_disk)),
            "modified" => list.sort_by_key(|a| std::cmp::Reverse(a.modified_ms)),
            _ => list.sort_by_key(|a| a.name.to_lowercase()),
        }
        list
    });

    let browse_import = move |_| {
        spawn_local(async move {
            if let Ok(Some(path)) = api::pick_path("directory").await {
                import_source.set(path);
            }
        });
    };
    let open_import = move |_| {
        import_source.set(String::new());
        import_name.set(String::new());
        import_open.set(true);
    };
    let do_import = move |_| {
        let source = import_source.get_untracked();
        if source.trim().is_empty() {
            ctx.error("Choose a model directory to import.");
            return;
        }
        let name = import_name.get_untracked();
        importing.set(true);
        spawn_local(async move {
            match api::import_model(source, name).await {
                Ok(model) => {
                    ctx.toast(ToastKind::Success, format!("Imported {}", model.name));
                    selected.set(Some(model));
                    import_open.set(false);
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
            importing.set(false);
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
        <div class="page">
            <PageHeader
                page=Page::Models
                actions=view! {
                    <button class="btn btn-sm btn-secondary" on:click=demo><Icon name="zap" size=14 />"Demo"</button>
                    <button class="btn btn-sm btn-primary" on:click=open_import><Icon name="upload" size=14 />"Import model"</button>
                }.into_view()
            />
            <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
            <div class="toolbar">
                <div class="search-box">
                    <Icon name="search" size=14 />
                    <input
                        class="input bare"
                        placeholder="Search models, architectures or paths…"
                        prop:value=move || search.get()
                        on:input=move |ev| search.set(event_target_value(&ev))
                    />
                </div>
                <div class="toolbar-right">
                    <span class="muted small">{move || format!("{} model(s)", filtered.get().len())}</span>
                    <select class="select" prop:value=move || architecture.get() on:change=move |ev| architecture.set(event_target_value(&ev))>
                        <option value="all" selected=move || architecture.get() == "all">"All architectures"</option>
                        <For each=move || architectures.get() key=|a| a.clone() let:arch>
                            <option value=arch.clone()>{arch}</option>
                        </For>
                    </select>
                    <select class="select" prop:value=move || sort.get() on:change=move |ev| sort.set(event_target_value(&ev))>
                        <option value="name" selected=move || sort.get() == "name">"Name"</option>
                        <option value="params" selected=move || sort.get() == "params">"Parameters"</option>
                        <option value="size" selected=move || sort.get() == "size">"Size on disk"</option>
                        <option value="modified" selected=move || sort.get() == "modified">"Modified"</option>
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
                            body="Import a Hugging Face model directory or create the built-in demo workspace. Model inspection reads the real config and safetensors headers."
                            icon_name="box"
                            action=view! {
                                <div class="row">
                                    <button class="btn btn-secondary" on:click=demo><Icon name="zap" size=14 />"Demo workspace"</button>
                                    <button class="btn btn-primary" on:click=open_import><Icon name="upload" size=14 />"Import model"</button>
                                </div>
                            }.into_view()
                        />
                    </Panel>
                }
            >
                <div class="split inspector-split">
                    <Panel class="table-panel">
                        <div class="table-wrap">
                            <table class="data selectable models-table">
                                <thead>
                                    <tr>
                                        <th>"Model"</th>
                                        <th>"Architecture"</th>
                                        <th class="num">"Parameters"</th>
                                        <th class="num">"Size"</th>
                                        <th>"Precision"</th>
                                        <th></th>
                                    </tr>
                                </thead>
                                <tbody>
                                    <For each=move || filtered.get() key=|m| m.path.clone() let:model>
                                        {
                                            let row = model.clone();
                                            let row_path = model.path.clone();
                                            let delete_target = model.clone();
                                            let has_error = model.error.is_some();
                                            let has_adapter = model.has_adapter;
                                            let has_quant = model.has_quant;
                                            let name = model.name.clone();
                                            let path = model.path.clone();
                                            let arch = model.architecture.clone();
                                            let dtype = dtype_label(&model.dtype);
                                            let params = format_count(model.parameters);
                                            let size = format_bytes(model.bytes_on_disk);
                                            let modified = format_ms(model.modified_ms);
                                            view! {
                                                <tr
                                                    class:selected=move || selected.get().map(|s| s.path == row_path).unwrap_or(false)
                                                    on:click=move |_| selected.set(Some(row.clone()))
                                                >
                                                    <td>
                                                        <div class="cell-main">
                                                            <span class="mono cell-strong">{name}</span>
                                                            <Show when=move || has_error>
                                                                <Badge text="invalid" tone="danger" />
                                                            </Show>
                                                        </div>
                                                        <span class="cell-sub mono" title=format!("{} · {}", path, modified)>{short_path(&path, 24)}</span>
                                                    </td>
                                                    <td class="muted">{arch}</td>
                                                    <td class="num mono">{params}</td>
                                                    <td class="num mono">{size}</td>
                                                    <td>
                                                        <div class="chip-row tight">
                                                            <Badge text=dtype tone="muted" />
                                                            <Show when=move || has_adapter>
                                                                <Badge text="adapter" tone="info" />
                                                            </Show>
                                                            <Show when=move || has_quant>
                                                                <Badge text="quantized" tone="accent" />
                                                            </Show>
                                                        </div>
                                                    </td>
                                                    <td class="actions-cell">
                                                        <button
                                                            class="icon-btn"
                                                            title="Delete model"
                                                            aria-label="Delete model"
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
                        </div>
                    </Panel>
                    <ModelInspector selected=selected on_delete=Callback::new(move |m| confirm.set(Some(m))) />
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
            <Modal title="Import model" open=Signal::derive(move || import_open.get()) on_close=Callback::new(move |_| import_open.set(false))>
                <div class="form-stack">
                    <Field label="Model directory" hint="must contain config.json">
                        <div class="input-row">
                            <input class="input mono" placeholder="/path/to/model" prop:value=move || import_source.get() on:input=move |ev| import_source.set(event_target_value(&ev)) />
                            <button class="btn btn-secondary" on:click=browse_import><Icon name="folder" size=14 />"Browse"</button>
                        </div>
                    </Field>
                    <Field label="Local name" hint="optional; defaults to the source directory name">
                        <input class="input" placeholder="my-model" prop:value=move || import_name.get() on:input=move |ev| import_name.set(event_target_value(&ev)) />
                    </Field>
                    <p class="hint">"Import copies the directory into the configured model library. No network download is performed."</p>
                </div>
                <div class="modal-actions">
                    <button class="btn btn-secondary" on:click=move |_| import_open.set(false)>"Cancel"</button>
                    <button class="btn btn-primary" disabled=move || importing.get() on:click=do_import>
                        {move || if importing.get() { "Importing…" } else { "Import" }}
                    </button>
                </div>
            </Modal>
        </div>
    }
}

#[component]
fn ModelInspector(
    selected: RwSignal<Option<t4_studio_api::ModelInfo>>,
    on_delete: Callback<t4_studio_api::ModelInfo>,
) -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    view! {
        <Panel class="detail inspector">
            <PanelHead title="Inspector" sub="Configuration read from disk" />
            <Show
                when=move || selected.get().is_some()
                fallback=|| view! {
                    <div class="detail-empty">
                        <Icon name="box" size=20 />
                        <p>"Select a model to inspect its architecture, tokenizer and adapter metadata."</p>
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
                    let dtype = dtype_label(&m.dtype);
                    let parameters = format!(
                        "{} ({})",
                        format_number(m.parameters),
                        if m.parameters_exact { "exact" } else { "estimated" }
                    );
                    let train_model = m.path.clone();
                    let eval_model = m.path.clone();
                    let delete_model = m.clone();
                    view! {
                        <div class="panel-body">
                            <div class="detail-title">
                                <div>
                                    <h3 class="mono">{name}</h3>
                                    <span class="muted small">{architecture}</span>
                                </div>
                                <CopyButton text=Signal::derive(move || copy_path.clone()) label="Path" />
                            </div>
                            <Show when=move || has_error>
                                <div class="banner error"><Icon name="alert" size=14 /><span>{error.clone().unwrap_or_default()}</span></div>
                            </Show>
                            <div class="kv-grid">
                                <div class="kv"><span class="kv-label">"Parameters"</span><span class="kv-value mono">{parameters.clone()}</span></div>
                                <div class="kv"><span class="kv-label">"On disk"</span><span class="kv-value mono">{format_bytes(m.bytes_on_disk)}</span></div>
                                <div class="kv"><span class="kv-label">"Layers"</span><span class="kv-value mono">{m.layers}</span></div>
                                <div class="kv"><span class="kv-label">"Hidden size"</span><span class="kv-value mono">{m.hidden}</span></div>
                                <div class="kv"><span class="kv-label">"Heads / KV"</span><span class="kv-value mono">{format!("{} / {}", m.heads, m.kv_heads)}</span></div>
                                <div class="kv"><span class="kv-label">"Vocabulary"</span><span class="kv-value mono">{format_number(m.vocab as u64)}</span></div>
                                <div class="kv"><span class="kv-label">"Context"</span><span class="kv-value mono">{format_number(m.context as u64)}</span></div>
                                <div class="kv"><span class="kv-label">"Declared dtype"</span><span class="kv-value mono">{dtype}</span></div>
                                <div class="kv wide"><span class="kv-label">"Directory"</span><span class="kv-value mono">{path}</span></div>
                            </div>
                            <div class="chip-row">
                                <Badge text=if has_tokenizer { "tokenizer" } else { "no tokenizer" } tone=if has_tokenizer { "ok" } else { "danger" } />
                                <Show when=move || has_adapter><Badge text="LoRA adapter" tone="info" /></Show>
                                <Show when=move || has_quant><Badge text="quantized base" tone="accent" /></Show>
                                <Badge text="CPU trainer" tone="muted" />
                            </div>
                            <div class="row detail-actions">
                                <button class="btn btn-primary btn-sm" on:click=move |_| ctx.train_with_model(train_model.clone())>
                                    <Icon name="play" size=13 />"Train"
                                </button>
                                <button class="btn btn-secondary btn-sm" on:click=move |_| ctx.evaluate_with_model(eval_model.clone())>
                                    <Icon name="gauge" size=13 />"Evaluate"
                                </button>
                                <button class="btn btn-danger btn-sm" on:click=move |_| on_delete.call(delete_model.clone())>
                                    <Icon name="trash" size=13 />"Delete"
                                </button>
                            </div>
                        </div>
                    }.into_view()
                }}
            </Show>
        </Panel>
    }
}
