//! Dataset browser, validation and sample preview.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, ConfirmDialog, CopyButton, EmptyState, ErrorBanner, Icon, Loading, Panel, PanelHead,
};
use crate::pages::PageHeader;
use crate::state::{format_bytes, format_ms, format_number, short_path, AppCtx, ToastKind};

#[component]
pub fn DatasetsPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let datasets = create_rw_signal(Vec::<t4_studio_api::DatasetInfo>::new());
    let error = create_rw_signal(None::<String>);
    let loading = create_rw_signal(true);
    let search = create_rw_signal(String::new());
    let selected = create_rw_signal(None::<t4_studio_api::DatasetInfo>);
    let preview = create_rw_signal(None::<t4_studio_api::DatasetPreview>);
    let preview_error = create_rw_signal(None::<String>);
    let confirm = create_rw_signal(None::<t4_studio_api::DatasetInfo>);
    let busy = create_rw_signal(false);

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

    let filtered = create_memo(move |_| {
        let q = search.get().to_lowercase();
        datasets
            .get()
            .into_iter()
            .filter(|d| {
                q.is_empty()
                    || d.name.to_lowercase().contains(&q)
                    || d.format.to_lowercase().contains(&q)
                    || d.path.to_lowercase().contains(&q)
            })
            .collect::<Vec<_>>()
    });

    let load_preview = move |path: String| {
        preview_error.set(None);
        preview.set(None);
        spawn_local(async move {
            match api::preview_dataset(path, 25).await {
                Ok(p) => preview.set(Some(p)),
                Err(e) => preview_error.set(Some(e)),
            }
        });
    };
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
    let import = move |_| {
        spawn_local(async move {
            match api::pick_path("dataset").await {
                Ok(Some(path)) => match api::import_dataset(path, String::new()).await {
                    Ok(d) => {
                        ctx.toast(ToastKind::Success, format!("Imported {}", d.name));
                        selected.set(Some(d.clone()));
                        load_preview(d.path);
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
        <PageHeader
            title="Datasets"
            description="JSONL records or conversation datasets, validated by the same loader the trainer uses."
            actions=view! {
                <button class="btn btn-sm btn-ghost" on:click=demo><Icon name="zap" size=14 />"Demo"</button>
                <button class="btn btn-sm btn-primary" on:click=import><Icon name="upload" size=14 />"Import"</button>
            }.into_view()
        />
        <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
        <div class="toolbar">
            <div class="search-box">
                <Icon name="search" size=14 />
                <input class="input bare" placeholder="Search datasets…" prop:value=move || search.get() on:input=move |ev| search.set(event_target_value(&ev)) />
            </div>
            <span class="muted small">{move || format!("{} dataset(s)", filtered.get().len())}</span>
        </div>
        <Show when=move || loading.get() && datasets.get().is_empty()><Loading rows=3 /></Show>
        <Show
            when=move || !filtered.get().is_empty()
            fallback=move || view! {
                <Panel>
                    <EmptyState
                        title="No datasets yet"
                        body="Import a .jsonl file (text records or conversations) or create the demo dataset."
                        icon_name="database"
                        action=view! {
                            <button class="btn btn-primary" on:click=demo><Icon name="zap" size=14 />"Create demo dataset"</button>
                        }.into_view()
                    />
                </Panel>
            }
        >
            <div class="split">
                <Panel>
                    <table class="data selectable">
                        <thead>
                            <tr><th>"Dataset"</th><th>"Format"</th><th class="num">"Records"</th><th class="num">"Tokens"</th><th class="num">"Size"</th><th>"State"</th><th></th></tr>
                        </thead>
                        <tbody>
                            <For each=move || filtered.get() key=|d| d.path.clone() let:d>
                                {
                                    let row = d.clone();
                                    let row_path = d.path.clone();
                                    let delete_target = d.clone();
                                    view! {
                                        <tr
                                            class:selected=move || selected.get().map(|s| s.path == row_path).unwrap_or(false)
                                            on:click=move |_| choose(row.clone())
                                        >
                                            <td>
                                                <div class="cell-main"><span class="mono">{d.name.clone()}</span></div>
                                                <span class="cell-sub mono">{short_path(&d.path, 52)}</span>
                                            </td>
                                            <td class="muted">{d.format.clone()}</td>
                                            <td class="num mono">{format_number(d.records)}</td>
                                            <td class="num mono">{d.tokens.map(format_number).unwrap_or_else(|| "—".into())}</td>
                                            <td class="num mono">{format_bytes(d.bytes)}</td>
                                            <td>
                                                <Badge text=if d.valid { "valid" } else { "invalid" } tone=if d.valid { "ok" } else { "danger" } />
                                            </td>
                                            <td class="actions-cell">
                                                <button class="icon-btn" title="Delete dataset" on:click=move |ev| { ev.stop_propagation(); confirm.set(Some(delete_target.clone())); }>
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
                <DatasetDetail selected=selected preview=preview preview_error=preview_error on_validate=Callback::new(validate) on_refresh=Callback::new(move |_| {
                    if let Some(d) = selected.get_untracked() {
                        load_preview(d.path);
                    }
                }) />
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
    }
}

#[component]
fn DatasetDetail(
    selected: RwSignal<Option<t4_studio_api::DatasetInfo>>,
    preview: RwSignal<Option<t4_studio_api::DatasetPreview>>,
    preview_error: RwSignal<Option<String>>,
    on_validate: Callback<()>,
    on_refresh: Callback<()>,
) -> impl IntoView {
    let preview_rows = create_memo(move |_| {
        preview
            .get()
            .map(|p| p.rows.into_iter().enumerate().collect::<Vec<_>>())
            .unwrap_or_default()
    });
    view! {
        <Panel class="detail">
            <PanelHead title="Inspector" actions=view! {
                <button class="btn btn-sm btn-ghost" on:click=move |_| on_refresh.call(())><Icon name="refresh" size=13 />"Preview"</button>
                <button class="btn btn-sm btn-ghost" on:click=move |_| on_validate.call(())><Icon name="check" size=13 />"Validate"</button>
            }.into_view() />
            <Show
                when=move || selected.get().is_some()
                fallback=|| view! {
                    <div class="detail-empty">
                        <Icon name="database" size=20 />
                        <p>"Select a dataset to inspect its records."</p>
                    </div>
                }
            >
                {move || {
                    let Some(d) = selected.get() else { return ().into_view() };
                    let name = d.name.clone();
                    let path = d.path.clone();
                    let copy_path = path.clone();
                    let token_note = if d.tokens.is_none() {
                        "Token count is unavailable (no tokenizer in a model directory, or the file is over 16 MiB)."
                    } else {
                        "Tokens are counted with the first model tokenizer in the model directory."
                    };
                    view! {
                        <div class="panel-body">
                            <div class="detail-title">
                                <h3 class="mono">{name}</h3>
                                <CopyButton text=Signal::derive(move || copy_path.clone()) label="Path" />
                            </div>
                            <div class="kv-grid">
                                <div class="kv"><span class="kv-label">"Format"</span><span class="kv-value">{d.format.clone()}</span></div>
                                <div class="kv"><span class="kv-label">"Records"</span><span class="kv-value mono">{format_number(d.records)}</span></div>
                                <div class="kv"><span class="kv-label">"Conversations"</span><span class="kv-value mono">{format_number(d.conversations)}</span></div>
                                <div class="kv"><span class="kv-label">"Tokens"</span><span class="kv-value mono">{d.tokens.map(format_number).unwrap_or_else(|| "—".into())}</span></div>
                                <div class="kv"><span class="kv-label">"Size"</span><span class="kv-value mono">{format_bytes(d.bytes)}</span></div>
                                <div class="kv"><span class="kv-label">"Modified"</span><span class="kv-value">{format_ms(d.modified_ms)}</span></div>
                                <div class="kv wide"><span class="kv-label">"Tokenizer"</span><span class="kv-value mono">{d.tokenizer.clone().unwrap_or_else(|| "—".into())}</span></div>
                                <div class="kv wide"><span class="kv-label">"File"</span><span class="kv-value mono">{path}</span></div>
                            </div>
                            <p class="hint">{token_note}</p>
                            <Show when=move || preview_error.get().is_some()>
                                <div class="banner error"><Icon name="alert" size=14 /><span>{move || preview_error.get().unwrap_or_default()}</span></div>
                            </Show>
                            <Show when=move || preview.get().is_some()>
                                {move || {
                                    let Some(p) = preview.get() else { return ().into_view() };
                                    let columns = p.columns.clone();
                                    let total = p.total;
                                    view! {
                                        <div class="preview">
                                            <div class="preview-head">
                                                <span>"Preview"</span>
                                                <span class="muted small">{format!("{} total record(s)", total)}</span>
                                            </div>
                                            <div class="preview-scroll">
                                                <table class="data compact">
                                                    <thead><tr>{columns.iter().map(|c| view!{<th>{c.clone()}</th>}).collect_view()}</tr></thead>
                                                    <tbody>
                                                        <For each=move || preview_rows.get() key=|(i, _)| *i let:row>
                                                            <tr>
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
                        </div>
                    }.into_view()
                }}
            </Show>
        </Panel>
    }
}
