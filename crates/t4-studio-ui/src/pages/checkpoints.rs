//! Checkpoint browser with validation, inspection and merged export.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, ConfirmDialog, CopyButton, EmptyState, ErrorBanner, Field, Icon, Loading, Modal, Panel,
    PanelHead,
};
use crate::pages::PageHeader;
use crate::state::{format_bytes, format_ms, mode_label, short_path, AppCtx, Page, ToastKind};

fn join_path(dir: &str, name: &str) -> String {
    std::path::Path::new(dir)
        .join(name)
        .to_string_lossy()
        .into_owned()
}

#[component]
pub fn CheckpointsPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let checkpoints = create_rw_signal(Vec::<t4_studio_api::CheckpointInfo>::new());
    let error = create_rw_signal(None::<String>);
    let loading = create_rw_signal(true);
    let search = create_rw_signal(String::new());
    let type_filter = create_rw_signal("all".to_string());
    let selected = create_rw_signal(None::<t4_studio_api::CheckpointInfo>);
    let confirm = create_rw_signal(None::<t4_studio_api::CheckpointInfo>);
    let busy = create_rw_signal(false);
    let export_open = create_rw_signal(false);
    let export_format = create_rw_signal("gguf".to_string());
    let export_out = create_rw_signal(String::new());
    let export_name = create_rw_signal(String::new());
    let export_f16 = create_rw_signal(true);
    let export_busy = create_rw_signal(false);

    create_effect(move |_| {
        let _ = ctx.data_revision.get();
        loading.set(true);
        spawn_local(async move {
            match api::list_checkpoints().await {
                Ok(list) => {
                    if let Some(current) = selected.get_untracked() {
                        if let Some(fresh) = list.iter().find(|c| c.path == current.path) {
                            selected.set(Some(fresh.clone()));
                        } else {
                            selected.set(None);
                        }
                    }
                    if let Some(pending) = ctx.pending_checkpoint.get_untracked() {
                        ctx.pending_checkpoint.set(None);
                        if let Some(found) = list.iter().find(|c| c.path == pending) {
                            selected.set(Some(found.clone()));
                        }
                    }
                    checkpoints.set(list);
                    error.set(None);
                }
                Err(e) => error.set(Some(e)),
            }
            loading.set(false);
        });
    });

    let filtered = create_memo(move |_| {
        let q = search.get().to_lowercase();
        let kind = type_filter.get();
        checkpoints
            .get()
            .into_iter()
            .filter(|c| {
                q.is_empty()
                    || c.name.to_lowercase().contains(&q)
                    || c.path.to_lowercase().contains(&q)
                    || c.model_name
                        .as_deref()
                        .map(|m| m.to_lowercase().contains(&q))
                        .unwrap_or(false)
            })
            .filter(|c| kind == "all" || c.mode == kind)
            .collect::<Vec<_>>()
    });

    let validate = move |_| {
        let Some(c) = selected.get_untracked() else {
            return;
        };
        spawn_local(async move {
            match api::validate_checkpoint(c.path.clone()).await {
                Ok(info) => ctx.toast(
                    ToastKind::Success,
                    format!(
                        "{} is valid (step {}, {} files)",
                        info.name, info.step, info.files
                    ),
                ),
                Err(e) => ctx.error(e),
            }
        });
    };
    let load = move |_| {
        let Some(c) = selected.get_untracked() else {
            return;
        };
        spawn_local(async move {
            match api::load_checkpoint(c.path.clone()).await {
                Ok(info) => ctx.toast(
                    ToastKind::Success,
                    format!("{} is loadable (step {})", info.name, info.step),
                ),
                Err(e) => ctx.error(e),
            }
        });
    };
    let do_delete = move |_| {
        let Some(c) = confirm.get_untracked() else {
            return;
        };
        busy.set(true);
        spawn_local(async move {
            match api::delete_checkpoint(c.path.clone()).await {
                Ok(()) => {
                    ctx.toast(ToastKind::Warn, format!("Deleted {}", c.name));
                    selected.set(None);
                    confirm.set(None);
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
            busy.set(false);
        });
    };
    let open_export = move |_| {
        let Some(c) = selected.get_untracked() else {
            return;
        };
        let name = format!("{}-merged", c.name);
        let settings = ctx.settings.get_untracked();
        export_name.set(name.clone());
        export_format.set("gguf".into());
        export_out.set(join_path(&settings.export_dir, &format!("{name}.gguf")));
        export_f16.set(true);
        export_open.set(true);
    };
    let change_format = move |value: String| {
        export_format.set(value.clone());
        let name = export_name.get_untracked();
        let dir = ctx.settings.get_untracked().export_dir;
        if value == "gguf" {
            export_out.set(join_path(&dir, &format!("{name}.gguf")));
        } else {
            export_out.set(join_path(&dir, &name));
        }
    };
    let browse_export = move |_| {
        let kind = if export_format.get_untracked() == "gguf" {
            "any"
        } else {
            "directory"
        };
        spawn_local(async move {
            if let Ok(Some(path)) = api::pick_path(kind).await {
                export_out.set(path);
            }
        });
    };
    let run_export = move |_| {
        let Some(c) = selected.get_untracked() else {
            return;
        };
        let req = t4_studio_api::ExportCheckpointRequest {
            checkpoint: c.path.clone(),
            format: export_format.get_untracked(),
            out: export_out.get_untracked(),
            name: export_name.get_untracked(),
            f16: export_f16.get_untracked(),
        };
        export_busy.set(true);
        spawn_local(async move {
            match api::export_checkpoint(req).await {
                Ok(path) => {
                    export_open.set(false);
                    ctx.toast(ToastKind::Success, format!("Exported to {path}"));
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
            export_busy.set(false);
        });
    };

    view! {
        <div class="page">
            <PageHeader
                page=Page::Checkpoints
                actions=view! {
                    <button class="btn btn-sm btn-primary" disabled=move || selected.get().is_none() on:click=open_export>
                        <Icon name="download" size=14 />"Export"
                    </button>
                }.into_view()
            />
            <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
            <div class="toolbar">
                <div class="search-box">
                    <Icon name="search" size=14 />
                    <input class="input bare" placeholder="Search checkpoints, models or paths…" prop:value=move || search.get() on:input=move |ev| search.set(event_target_value(&ev)) />
                </div>
                <div class="toolbar-right">
                    <span class="muted small">{move || format!("{} checkpoint(s)", filtered.get().len())}</span>
                    <select class="select" prop:value=move || type_filter.get() on:change=move |ev| type_filter.set(event_target_value(&ev))>
                        <option value="all" selected=move || type_filter.get() == "all">"All types"</option>
                        <option value="lora" selected=move || type_filter.get() == "lora">"LoRA adapter"</option>
                        <option value="qlora" selected=move || type_filter.get() == "qlora">"QLoRA adapter"</option>
                        <option value="full" selected=move || type_filter.get() == "full">"Full fine-tune"</option>
                    </select>
                </div>
            </div>
            <Show when=move || loading.get() && checkpoints.get().is_empty()><Loading rows=3 /></Show>
            <Show
                when=move || !filtered.get().is_empty()
                fallback=|| view! {
                    <Panel>
                        <EmptyState title="No checkpoints" body="Checkpoints appear after a run saves state. Set 'Checkpoint every' in the Training page to save periodically." icon_name="history" />
                    </Panel>
                }
            >
                <div class="split inspector-split">
                    <Panel class="table-panel">
                        <div class="table-wrap">
                            <table class="data selectable">
                                <thead>
                                    <tr>
                                        <th>"Checkpoint"</th>
                                        <th>"Model"</th>
                                        <th>"Type"</th>
                                        <th class="num">"Step"</th>
                                        <th class="num">"Size"</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    <For each=move || filtered.get() key=|c| c.path.clone() let:c>
                                        {
                                            let row = c.clone();
                                            let row_path = c.path.clone();
                                            let model = c.model_name.clone().unwrap_or_else(|| "—".into());
                                            let experiment = c.experiment_id.clone().unwrap_or_else(|| "—".into());
                                            let mode = mode_label(&c.mode);
                                            let mode_tone = crate::state::mode_tone(&c.mode);
                                            let step = c.step;
                                            let size = format_bytes(c.bytes);
                                            let modified = format_ms(c.modified_ms);
                                            let valid = c.valid;
                                            view! {
                                                <tr
                                                    class:selected=move || selected.get().map(|s| s.path == row_path).unwrap_or(false)
                                                    on:click=move |_| selected.set(Some(row.clone()))
                                                >
                                                    <td>
                                                        <div class="cell-main">
                                                            <span class="mono cell-strong">{c.name.clone()}</span>
                                                            <Badge text=if valid { "valid" } else { "invalid" } tone=if valid { "ok" } else { "danger" } />
                                                        </div>
                                                        <span class="cell-sub mono">{format!("{} · {} · {}", short_path(&c.path, 14), short_path(&experiment, 16), modified)}</span>
                                                    </td>
                                                    <td class="muted">{model}</td>
                                                    <td><Badge text=mode tone=mode_tone /></td>
                                                    <td class="num mono">{step}</td>
                                                    <td class="num mono">{size}</td>
                                                </tr>
                                            }
                                        }
                                    </For>
                                </tbody>
                            </table>
                        </div>
                    </Panel>
                    <Panel class="detail inspector">
                        <PanelHead
                            title="Inspector"
                            sub="Manifest and recovery state"
                            actions=view! {
                                <button class="btn btn-sm btn-ghost" disabled=move || selected.get().is_none() on:click=validate><Icon name="check" size=13 />"Validate"</button>
                                <button class="btn btn-sm btn-ghost" disabled=move || selected.get().is_none() on:click=load><Icon name="refresh" size=13 />"Load"</button>
                            }.into_view()
                        />
                        <Show
                            when=move || selected.get().is_some()
                            fallback=|| view! {
                                <div class="detail-empty"><Icon name="history" size=20 /><p>"Select a checkpoint to validate, load or export it."</p></div>
                            }
                        >
                            {move || {
                                let Some(c) = selected.get() else { return ().into_view() };
                                let name = c.name.clone();
                                let path = c.path.clone();
                                let copy_path = path.clone();
                                let error = c.error.clone();
                                let has_error = error.is_some();
                                let experiment = c.experiment_id.clone().unwrap_or_else(|| "—".into());
                                let model = c.model_name.clone().unwrap_or_else(|| "—".into());
                                let mode = mode_label(&c.mode);
                                let mode_tone = crate::state::mode_tone(&c.mode);
                                let step = c.step;
                                let files = c.files;
                                let size = format_bytes(c.bytes);
                                let modified = format_ms(c.modified_ms);
                                let valid = c.valid;
                                let delete_target = c.clone();
                                view! {
                                    <div class="panel-body">
                                        <div class="detail-title">
                                            <div>
                                                <h3 class="mono">{name}</h3>
                                                <div class="chip-row tight">
                                                    <Badge text=mode tone=mode_tone />
                                                    <Badge text=if valid { "recoverable" } else { "incomplete" } tone=if valid { "ok" } else { "danger" } />
                                                </div>
                                            </div>
                                            <CopyButton text=Signal::derive(move || copy_path.clone()) label="Path" />
                                        </div>
                                        <Show when=move || has_error>
                                            <div class="banner error"><Icon name="alert" size=14 /><span>{error.clone().unwrap_or_default()}</span></div>
                                        </Show>
                                        <div class="kv-grid">
                                            <div class="kv"><span class="kv-label">"Model"</span><span class="kv-value">{model}</span></div>
                                            <div class="kv"><span class="kv-label">"Experiment"</span><span class="kv-value mono">{experiment}</span></div>
                                            <div class="kv"><span class="kv-label">"Step"</span><span class="kv-value mono">{step}</span></div>
                                            <div class="kv"><span class="kv-label">"Files"</span><span class="kv-value mono">{files}</span></div>
                                            <div class="kv"><span class="kv-label">"Size"</span><span class="kv-value mono">{size}</span></div>
                                            <div class="kv"><span class="kv-label">"Modified"</span><span class="kv-value">{modified}</span></div>
                                            <div class="kv wide"><span class="kv-label">"Path"</span><span class="kv-value mono">{path}</span></div>
                                        </div>
                                        <p class="hint">"Load verifies the checkpoint manifest and recovery state. To resume from it, enable Auto-resume on the Training page and start the run again."</p>
                                        <div class="row detail-actions">
                                            <button class="btn btn-primary btn-sm" on:click=open_export><Icon name="download" size=13 />"Export merged model"</button>
                                            <button class="btn btn-danger btn-sm" on:click=move |_| confirm.set(Some(delete_target.clone()))><Icon name="trash" size=13 />"Delete"</button>
                                        </div>
                                    </div>
                                }.into_view()
                            }}
                        </Show>
                    </Panel>
                </div>
            </Show>
            <ConfirmDialog
                title="Delete checkpoint?"
                body=Signal::derive(move || confirm.get().map(|c| format!("{} will be removed from disk.", c.path)).unwrap_or_default())
                open=Signal::derive(move || confirm.get().is_some())
                busy=Signal::derive(move || busy.get())
                on_confirm=Callback::new(do_delete)
                on_cancel=Callback::new(move |_| confirm.set(None))
            />
            <Modal title="Export merged model" open=Signal::derive(move || export_open.get()) on_close=Callback::new(move |_| export_open.set(false))>
                <div class="form-grid">
                    <Field label="Format">
                        <select class="select" prop:value=move || export_format.get() on:change=move |ev| change_format(event_target_value(&ev))>
                            <option value="gguf" selected=move || export_format.get() == "gguf">"GGUF"</option>
                            <option value="safetensors" selected=move || export_format.get() == "safetensors">"Safetensors directory"</option>
                        </select>
                    </Field>
                    <Field label="Model name">
                        <input class="input" prop:value=move || export_name.get() on:input=move |ev| export_name.set(event_target_value(&ev)) />
                    </Field>
                    <Field label="Destination">
                        <div class="input-row">
                            <input class="input mono" prop:value=move || export_out.get() on:input=move |ev| export_out.set(event_target_value(&ev)) />
                            <button class="btn btn-secondary" on:click=browse_export><Icon name="folder" size=14 /></button>
                        </div>
                    </Field>
                    <Show when=move || export_format.get() == "gguf">
                        <label class="check"><input type="checkbox" prop:checked=move || export_f16.get() on:change=move |ev| export_f16.set(event_target_checked(&ev)) /><span class="check-text">"Write f16 GGUF"</span></label>
                    </Show>
                </div>
                <p class="hint">"LoRA and QLoRA checkpoints are merged into the base model recorded by their experiment. A checkpoint with no experiment record cannot be exported because its base model is unknown."</p>
                <div class="modal-actions">
                    <button class="btn btn-secondary" on:click=move |_| export_open.set(false)>"Cancel"</button>
                    <button class="btn btn-primary" disabled=move || export_busy.get() on:click=run_export>
                        {move || if export_busy.get() { "Exporting…" } else { "Export" }}
                    </button>
                </div>
            </Modal>
        </div>
    }
}
