//! Checkpoint browser, validation and merged export.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{
    Badge, ConfirmDialog, CopyButton, EmptyState, ErrorBanner, Field, Icon, Loading, Modal, Panel,
    PanelHead,
};
use crate::pages::PageHeader;
use crate::state::{format_bytes, format_ms, short_path, AppCtx, ToastKind};

#[component]
pub fn CheckpointsPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let checkpoints = create_rw_signal(Vec::<t4_studio_api::CheckpointInfo>::new());
    let selected = create_rw_signal(None::<t4_studio_api::CheckpointInfo>);
    let error = create_rw_signal(None::<String>);
    let loading = create_rw_signal(true);
    let confirm = create_rw_signal(None::<t4_studio_api::CheckpointInfo>);
    let busy = create_rw_signal(false);
    let export_open = create_rw_signal(false);
    let export_format = create_rw_signal("gguf".to_string());
    let export_out = create_rw_signal(String::new());
    let export_name = create_rw_signal(String::new());
    let export_f16 = create_rw_signal(true);
    let export_busy = create_rw_signal(false);
    let export_result = create_rw_signal(None::<String>);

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
                    checkpoints.set(list);
                    error.set(None);
                }
                Err(e) => error.set(Some(e)),
            }
            loading.set(false);
        });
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
                Ok(info) => ctx.toast(ToastKind::Success, format!("Verified {}", info.name)),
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
        export_out.set(format!("{}/{name}.gguf", settings.export_dir));
        export_f16.set(true);
        export_result.set(None);
        export_open.set(true);
    };
    let change_format = move |value: String| {
        export_format.set(value.clone());
        let name = export_name.get_untracked();
        let dir = ctx.settings.get_untracked().export_dir;
        if value == "gguf" {
            export_out.set(format!("{dir}/{name}.gguf"));
        } else {
            export_out.set(format!("{dir}/{name}"));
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
                    export_result.set(Some(path.clone()));
                    export_open.set(false);
                    ctx.toast(ToastKind::Success, format!("Exported to {path}"));
                }
                Err(e) => ctx.error(e),
            }
            export_busy.set(false);
        });
    };

    view! {
        <PageHeader
            title="Checkpoints"
            description="Trainer state saved by real runs, with validation and merged export."
            actions=view! {
                <button class="btn btn-sm btn-primary" disabled=move || selected.get().is_none() on:click=open_export>
                    <Icon name="download" size=14 />"Export"
                </button>
            }.into_view()
        />
        <ErrorBanner message=Signal::derive(move || error.get()) on_retry=Callback::new(move |_| ctx.reload()) />
        <Show when=move || loading.get() && checkpoints.get().is_empty()><Loading rows=3 /></Show>
        <Show
            when=move || !checkpoints.get().is_empty()
            fallback=|| view! {
                <Panel>
                    <EmptyState title="No checkpoints" body="Checkpoints appear after a run saves state. Set 'Checkpoint every' on the Training page to save periodically." icon_name="history" />
                </Panel>
            }
        >
            <div class="split">
                <Panel>
                    <table class="data selectable">
                        <thead>
                            <tr><th>"Checkpoint"</th><th class="num">"Step"</th><th>"Mode"</th><th class="num">"Size"</th><th>"Modified"</th><th>"State"</th></tr>
                        </thead>
                        <tbody>
                            <For each=move || checkpoints.get() key=|c| c.path.clone() let:c>
                                {
                                    let row = c.clone();
                                    let row_path = c.path.clone();
                                    view! {
                                        <tr
                                            class:selected=move || selected.get().map(|s| s.path == row_path).unwrap_or(false)
                                            on:click=move |_| selected.set(Some(row.clone()))
                                        >
                                            <td>
                                                <div class="cell-main"><span class="mono">{c.name.clone()}</span></div>
                                                <span class="cell-sub mono">{short_path(&c.path, 50)}</span>
                                            </td>
                                            <td class="num mono">{c.step}</td>
                                            <td><Badge text=c.mode.clone() tone="muted" /></td>
                                            <td class="num mono">{format_bytes(c.bytes)}</td>
                                            <td class="muted">{format_ms(c.modified_ms)}</td>
                                            <td><Badge text=if c.valid { "valid" } else { "invalid" } tone=if c.valid { "ok" } else { "danger" } /></td>
                                        </tr>
                                    }
                                }
                            </For>
                        </tbody>
                    </table>
                </Panel>
                <Panel class="detail">
                    <PanelHead title="Inspector" actions=view! {
                        <button class="btn btn-sm btn-ghost" disabled=move || selected.get().is_none() on:click=validate><Icon name="check" size=13 />"Validate"</button>
                        <button class="btn btn-sm btn-ghost" disabled=move || selected.get().is_none() on:click=load><Icon name="refresh" size=13 />"Load"</button>
                    }.into_view() />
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
                            let export_path = export_result.get();
                            let has_export = export_path.is_some();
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
                                        <div class="kv"><span class="kv-label">"Step"</span><span class="kv-value mono">{c.step}</span></div>
                                        <div class="kv"><span class="kv-label">"Mode"</span><span class="kv-value">{c.mode.clone()}</span></div>
                                        <div class="kv"><span class="kv-label">"Files"</span><span class="kv-value mono">{c.files}</span></div>
                                        <div class="kv"><span class="kv-label">"Size"</span><span class="kv-value mono">{format_bytes(c.bytes)}</span></div>
                                        <div class="kv"><span class="kv-label">"Modified"</span><span class="kv-value">{format_ms(c.modified_ms)}</span></div>
                                        <div class="kv"><span class="kv-label">"Experiment"</span><span class="kv-value mono">{experiment}</span></div>
                                        <div class="kv wide"><span class="kv-label">"Path"</span><span class="kv-value mono">{path}</span></div>
                                    </div>
                                    <div class="row">
                                        <button class="btn btn-primary" on:click=open_export><Icon name="download" size=14 />"Export merged model"</button>
                                        <button class="btn btn-danger" on:click=move |_| { if let Some(c) = selected.get_untracked() { confirm.set(Some(c)); } }><Icon name="trash" size=14 />"Delete"</button>
                                    </div>
                                    <Show when=move || has_export>
                                        <div class="banner ok"><Icon name="check" size=14 /><span>"Exported: " {export_path.clone().unwrap_or_default()}</span></div>
                                    </Show>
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
                        <option value="gguf">"GGUF"</option>
                        <option value="safetensors">"Safetensors directory"</option>
                    </select>
                </Field>
                <Field label="Model name">
                    <input class="input" prop:value=move || export_name.get() on:input=move |ev| export_name.set(event_target_value(&ev)) />
                </Field>
                <Field label="Destination">
                    <div class="input-row">
                        <input class="input mono" prop:value=move || export_out.get() on:input=move |ev| export_out.set(event_target_value(&ev)) />
                        <button class="btn btn-ghost" on:click=browse_export><Icon name="folder" size=14 /></button>
                    </div>
                </Field>
                <Show when=move || export_format.get() == "gguf">
                    <label class="check"><input type="checkbox" prop:checked=move || export_f16.get() on:change=move |ev| export_f16.set(event_target_checked(&ev)) /><span>"Write f16 GGUF"</span></label>
                </Show>
            </div>
            <p class="hint">"LoRA/QLoRA checkpoints are merged into the base model recorded by their experiment. A checkpoint with no experiment record cannot be exported because its base model is unknown."</p>
            <div class="modal-actions">
                <button class="btn btn-ghost" on:click=move |_| export_open.set(false)>"Cancel"</button>
                <button class="btn btn-primary" disabled=move || export_busy.get() on:click=run_export>
                    {move || if export_busy.get() { "Exporting…" } else { "Export" }}
                </button>
            </div>
        </Modal>
    }
}
