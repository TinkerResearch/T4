//! Dataset library: validation, token accounting and real sample preview.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, ConfirmDialog, CopyButton, EmptyState, ErrorBanner, Field, Icon, Loading, Modal, Panel,
    PanelHead,
};
use crate::pages::PageHeader;
use crate::state::{format_bytes, format_ms, format_number, short_path, AppCtx, Page, ToastKind};

#[component]
pub fn DatasetsPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let datasets = create_rw_signal(Vec::<t4_studio_api::DatasetInfo>::new());
    let error = create_rw_signal(None::<String>);
    let loading = create_rw_signal(true);
    let search = create_rw_signal(String::new());
    let format_filter = create_rw_signal("all".to_string());
    let selected = create_rw_signal(None::<t4_studio_api::DatasetInfo>);
    let preview = create_rw_signal(None::<t4_studio_api::DatasetPreview>);
    let preview_error = create_rw_signal(None::<String>);
    let preview_loading = create_rw_signal(false);
    let confirm = create_rw_signal(None::<t4_studio_api::DatasetInfo>);
    let busy = create_rw_signal(false);
    let import_open = create_rw_signal(false);
    let import_source = create_rw_signal(String::new());
    let import_name = create_rw_signal(String::new());
    let importing = create_rw_signal(false);

    let load_preview = move |path: String| {
        preview_error.set(None);
        preview.set(None);
        preview_loading.set(true);
        spawn_local(async move {
            match api::preview_dataset(path, 40).await {
                Ok(p) => preview.set(Some(p)),
                Err(e) => preview_error.set(Some(e)),
            }
            preview_loading.set(false);
        });
    };

    create_effect(move |_| {
        let _ = ctx.data_revision.get();
        loading.set(true);
        spawn_local(async move {
            match api::list_datasets().await {
                Ok(list) => {
                    if let Some(current) = selected.get_untracked() {
                        if let Some(fresh) = list.iter().find(|d| d.path == current.path) {
                            selected.set(Some(fresh.clone()));
                        } else {
                            selected.set(None);
                            preview.set(None);
                        }
                    }
                    datasets.set(list);
                    error.set(None);
                }
                Err(e) => error.set(Some(e)),
            }
            loading.set(false);
        });
    });

    let formats = create_memo(move |_| {
        let mut values = datasets
            .get()
            .into_iter()
            .map(|d| d.format)
            .filter(|f| !f.is_empty() && f != "unknown")
            .collect::<Vec<_>>();
        values.sort();
        values.dedup();
        values
    });

    let filtered = create_memo(move |_| {
        let q = search.get().to_lowercase();
        let fmt = format_filter.get();
        datasets
            .get()
            .into_iter()
            .filter(|d| {
                q.is_empty()
                    || d.name.to_lowercase().contains(&q)
                    || d.format.to_lowercase().contains(&q)
                    || d.path.to_lowercase().contains(&q)
            })
            .filter(|d| fmt == "all" || d.format == fmt)
            .collect::<Vec<_>>()
    });

    let choose = move |dataset: t4_studio_api::DatasetInfo| {
        let path = dataset.path.clone();
        selected.set(Some(dataset));
        load_preview(path);
    };
    let validate = move |_| {
        let Some(d) = selected.get_untracked() else {
            return;
        };
        spawn_local(async move {
            match api::validate_dataset(d.path.clone()).await {
                Ok(info) => {
                    ctx.toast(
                        ToastKind::Success,
                        format!("{} is valid ({} records)", info.name, info.records),
                    );
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
        });
    };
    let open_import = move |_| {
        import_source.set(String::new());
        import_name.set(String::new());
        import_open.set(true);
    };
    let browse_import = move |_| {
        spawn_local(async move {
            if let Ok(Some(path)) = api::pick_path("dataset").await {
                import_source.set(path);
            }
        });
    };
    let do_import = move |_| {
        let source = import_source.get_untracked();
        if source.trim().is_empty() {
            ctx.error("Choose a .jsonl or .json dataset first.");
            return;
        }
        let name = import_name.get_untracked();
        importing.set(true);
        spawn_local(async move {
            match api::import_dataset(source, name).await {
                Ok(d) => {
                    ctx.toast(ToastKind::Success, format!("Imported {}", d.name));
                    selected.set(Some(d.clone()));
                    load_preview(d.path);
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
                Ok(_) => {
                    ctx.toast(ToastKind::Success, "Demo dataset created");
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
        });
    };
    let do_delete = move |_| {
        let Some(d) = confirm.get_untracked() else {
            return;
        };
        busy.set(true);
        spawn_local(async move {
            match api::delete_dataset(d.path.clone()).await {
                Ok(()) => {
                    ctx.toast(ToastKind::Warn, format!("Deleted {}", d.name));
                    selected.set(None);
                    preview.set(None);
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
                page=Page::Datasets
                actions=view! {
                    <button class="btn btn-sm btn-secondary" on:click=demo><Icon name="zap" size=14 />"Demo"</button>
                    <button class="btn btn-sm btn-primary" on:click=open_import><Icon name="upload" size=14 />"Import dataset"</button>
                }.into_view()
            />
            <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
            <div class="toolbar">
                <div class="search-box">
                    <Icon name="search" size=14 />
                    <input
                        class="input bare"
                        placeholder="Search datasets…"
                        prop:value=move || search.get()
                        on:input=move |ev| search.set(event_target_value(&ev))
                    />
                </div>
                <div class="toolbar-right">
                    <span class="muted small">{move || format!("{} dataset(s)", filtered.get().len())}</span>
                    <select class="select" prop:value=move || format_filter.get() on:change=move |ev| format_filter.set(event_target_value(&ev))>
                        <option value="all" selected=move || format_filter.get() == "all">"All formats"</option>
                        <For each=move || formats.get() key=|f| f.clone() let:fmt>
                            <option value=fmt.clone()>{fmt}</option>
                        </For>
                    </select>
                </div>
            </div>
            <Show when=move || loading.get() && datasets.get().is_empty()><Loading rows=3 /></Show>
            <Show
                when=move || !filtered.get().is_empty()
                fallback=move || view! {
                    <Panel>
                        <EmptyState
                            title="No datasets yet"
                            body="Import a JSONL file containing text records or conversations. The same loader the trainer uses validates it and counts tokens with a model tokenizer."
                            icon_name="database"
                            action=view! {
                                <div class="row">
                                    <button class="btn btn-secondary" on:click=demo><Icon name="zap" size=14 />"Demo dataset"</button>
                                    <button class="btn btn-primary" on:click=open_import><Icon name="upload" size=14 />"Import dataset"</button>
                                </div>
                            }.into_view()
                        />
                    </Panel>
                }
            >
                <div class="split inspector-split">
                    <Panel class="table-panel">
                        <div class="table-wrap">
                            <table class="data selectable datasets-table">
                                <thead>
                                    <tr>
                                        <th>"Dataset"</th>
                                        <th>"Format"</th>
                                        <th class="num">"Records"</th>
                                        <th class="num">"Tokens"</th>
                                        <th class="num">"Size"</th>
                                        <th></th>
                                    </tr>
                                </thead>
                                <tbody>
                                    <For each=move || filtered.get() key=|d| d.path.clone() let:d>
                                        {
                                            let row = d.clone();
                                            let row_path = d.path.clone();
                                            let delete_target = d.clone();
                                            let name = d.name.clone();
                                            let path = d.path.clone();
                                            let format = d.format.clone();
                                            let records = format_number(d.records);
                                            let tokens = d.tokens.map(format_number).unwrap_or_else(|| "—".into());
                                            let size = format_bytes(d.bytes);
                                            let valid = d.valid;
                                            let modified = format_ms(d.modified_ms);
                                            view! {
                                                <tr
                                                    class:selected=move || selected.get().map(|s| s.path == row_path).unwrap_or(false)
                                                    on:click=move |_| choose(row.clone())
                                                >
                                                    <td>
                                                        <div class="cell-main">
                                                            <span class="mono cell-strong">{name}</span>
                                                            <Badge text=if valid { "valid" } else { "invalid" } tone=if valid { "ok" } else { "danger" } />
                                                        </div>
                                                        <span class="cell-sub mono">{format!("{} · {}", short_path(&path, 18), modified.split(' ').next().unwrap_or(""))}</span>
                                                    </td>
                                                    <td class="muted">{format}</td>
                                                    <td class="num mono">{records}</td>
                                                    <td class="num mono">{tokens}</td>
                                                    <td class="num mono">{size}</td>
                                                    <td class="actions-cell">
                                                        <button
                                                            class="icon-btn"
                                                            title="Delete dataset"
                                                            aria-label="Delete dataset"
                                                            on:click=move |ev| { ev.stop_propagation(); confirm.set(Some(delete_target.clone())); }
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
                    <DatasetInspector
                        selected=selected
                        preview=preview
                        preview_error=preview_error
                        preview_loading=preview_loading
                        on_validate=Callback::new(validate)
                        on_refresh=Callback::new(move |_| {
                            if let Some(d) = selected.get_untracked() {
                                load_preview(d.path);
                            }
                        })
                        on_delete=Callback::new(move |d| confirm.set(Some(d)))
                    />
                </div>
            </Show>
            <ConfirmDialog
                title="Delete dataset?"
                body=Signal::derive(move || confirm.get().map(|d| format!("{} will be removed from disk. This cannot be undone.", d.path)).unwrap_or_default())
                open=Signal::derive(move || confirm.get().is_some())
                busy=Signal::derive(move || busy.get())
                on_confirm=Callback::new(do_delete)
                on_cancel=Callback::new(move |_| confirm.set(None))
            />
            <Modal title="Import dataset" open=Signal::derive(move || import_open.get()) on_close=Callback::new(move |_| import_open.set(false))>
                <div class="form-stack">
                    <Field label="Dataset file" hint=".jsonl or .json">
                        <div class="input-row">
                            <input class="input mono" placeholder="/path/to/data.jsonl" prop:value=move || import_source.get() on:input=move |ev| import_source.set(event_target_value(&ev)) />
                            <button class="btn btn-secondary" on:click=browse_import><Icon name="folder" size=14 />"Browse"</button>
                        </div>
                    </Field>
                    <Field label="Local name" hint="optional">
                        <input class="input" placeholder="my-dataset" prop:value=move || import_name.get() on:input=move |ev| import_name.set(event_target_value(&ev)) />
                    </Field>
                    <p class="hint">"Supported shapes: {\"text\": ...} records, {\"messages\": [...]} conversations, or prompt/response pairs."</p>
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
fn DatasetInspector(
    selected: RwSignal<Option<t4_studio_api::DatasetInfo>>,
    preview: RwSignal<Option<t4_studio_api::DatasetPreview>>,
    preview_error: RwSignal<Option<String>>,
    preview_loading: RwSignal<bool>,
    on_validate: Callback<()>,
    on_refresh: Callback<()>,
    on_delete: Callback<t4_studio_api::DatasetInfo>,
) -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let preview_rows = create_memo(move |_| {
        preview
            .get()
            .map(|p| p.rows.into_iter().enumerate().collect::<Vec<_>>())
            .unwrap_or_default()
    });
    view! {
        <Panel class="detail inspector">
            <PanelHead
                title="Inspector"
                sub="Records read by the trainer"
                actions=view! {
                    <button class="btn btn-sm btn-ghost" on:click=move |_| on_refresh.call(())><Icon name="refresh" size=13 />"Preview"</button>
                    <button class="btn btn-sm btn-ghost" on:click=move |_| on_validate.call(())><Icon name="check" size=13 />"Validate"</button>
                }.into_view()
            />
            <Show
                when=move || selected.get().is_some()
                fallback=|| view! {
                    <div class="detail-empty">
                        <Icon name="database" size=20 />
                        <p>"Select a dataset to inspect its records, token count and preview."</p>
                    </div>
                }
            >
                {move || {
                    let Some(d) = selected.get() else { return ().into_view() };
                    let name = d.name.clone();
                    let path = d.path.clone();
                    let copy_path = path.clone();
                    let format = d.format.clone();
                    let records = format_number(d.records);
                    let conversations = format_number(d.conversations);
                    let tokens = d.tokens.map(format_number).unwrap_or_else(|| "—".into());
                    let size = format_bytes(d.bytes);
                    let modified = format_ms(d.modified_ms);
                    let valid = d.valid;
                    let state = if valid { "valid" } else { "invalid" };
                    let tokenizer = d.tokenizer.clone().unwrap_or_else(|| "—".into());
                    let token_note = if d.tokens.is_none() {
                        "Token count is unavailable: add a model with a tokenizer, or use a file under 16 MiB."
                    } else {
                        "Tokens are counted with the first model tokenizer in the model library."
                    };
                    let train_path = d.path.clone();
                    let eval_path = d.path.clone();
                    let delete_dataset = d.clone();
                    view! {
                        <div class="panel-body">
                            <div class="detail-title">
                                <div>
                                    <h3 class="mono">{name}</h3>
                                    <span class="muted small">{format}</span>
                                </div>
                                <CopyButton text=Signal::derive(move || copy_path.clone()) label="Path" />
                            </div>
                            <div class="kv-grid">
                                <div class="kv"><span class="kv-label">"Records"</span><span class="kv-value mono">{records}</span></div>
                                <div class="kv"><span class="kv-label">"Conversations"</span><span class="kv-value mono">{conversations}</span></div>
                                <div class="kv"><span class="kv-label">"Tokens"</span><span class="kv-value mono">{tokens}</span></div>
                                <div class="kv"><span class="kv-label">"Size"</span><span class="kv-value mono">{size}</span></div>
                                <div class="kv"><span class="kv-label">"Modified"</span><span class="kv-value">{modified}</span></div>
                                <div class="kv"><span class="kv-label">"State"</span><span class="kv-value">{state}</span></div>
                                <div class="kv wide"><span class="kv-label">"Tokenizer"</span><span class="kv-value mono">{tokenizer}</span></div>
                                <div class="kv wide"><span class="kv-label">"File"</span><span class="kv-value mono">{path}</span></div>
                            </div>
                            <p class="hint">{token_note}</p>
                            <Show when=move || preview_error.get().is_some()>
                                <div class="banner error"><Icon name="alert" size=14 /><span>{move || preview_error.get().unwrap_or_default()}</span></div>
                            </Show>
                            <div class="section-title"><h3>"Sample preview"</h3><p>"The first 40 records, as the loader reads them."</p></div>
                            <Show
                                when=move || preview.get().is_some() && !preview_loading.get()
                                fallback=move || view! {
                                    <div class="chart-empty">{move || if preview_loading.get() { "Loading preview…".to_string() } else { "Select the dataset again or press Preview.".to_string() }}</div>
                                }
                            >
                                {move || {
                                    let Some(p) = preview.get() else { return ().into_view() };
                                    let columns = p.columns.clone();
                                    let total = p.total;
                                    view! {
                                        <div class="preview">
                                            <div class="preview-head">
                                                <span>"Records"</span>
                                                <span class="muted small">{format!("{} total", format_number(total))}</span>
                                            </div>
                                            <div class="preview-scroll">
                                                <table class="data compact preview-table">
                                                    <thead>
                                                        <tr>
                                                            <th class="num">"#"</th>
                                                            {columns.iter().map(|c| view!{<th>{c.clone()}</th>}).collect_view()}
                                                        </tr>
                                                    </thead>
                                                    <tbody>
                                                        <For each=move || preview_rows.get() key=|(i, _)| *i let:row>
                                                            <tr>
                                                                <td class="num muted">{row.0 + 1}</td>
                                                                {row.1.iter().cloned().map(|cell| view! { <td class="mono">{cell}</td> }).collect_view()}
                                                            </tr>
                                                        </For>
                                                    </tbody>
                                                </table>
                                            </div>
                                        </div>
                                    }.into_view()
                                }}
                            </Show>
                            <div class="row detail-actions">
                                <button class="btn btn-primary btn-sm" on:click=move |_| ctx.train_with_dataset(train_path.clone())>
                                    <Icon name="play" size=13 />"Train"
                                </button>
                                <button class="btn btn-secondary btn-sm" on:click=move |_| ctx.evaluate_with_dataset(eval_path.clone())>
                                    <Icon name="gauge" size=13 />"Evaluate"
                                </button>
                                <button class="btn btn-danger btn-sm" on:click=move |_| on_delete.call(delete_dataset.clone())>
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
