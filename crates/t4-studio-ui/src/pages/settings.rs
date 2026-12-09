//! Settings: appearance, storage, training defaults, hardware and logging.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{Badge, Field, Icon, Panel, PanelHead, Toggle};
use crate::pages::PageHeader;
use crate::state::{format_bytes, AppCtx, Page, ToastKind};

#[component]
pub fn SettingsPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let form = create_rw_signal(ctx.settings.get_untracked());
    let section = create_rw_signal("appearance".to_string());
    let saving = create_rw_signal(false);
    let dirty = create_rw_signal(false);

    let browse = move |f: fn(&mut t4_studio_api::AppSettings, String), kind: &'static str| {
        spawn_local(async move {
            if let Ok(Some(path)) = api::pick_path(kind).await {
                form.update(|s| f(s, path));
                dirty.set(true);
            }
        });
    };
    let apply_theme = move |theme: String| {
        if let Some(root) = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.document_element())
        {
            let _ = root.set_attribute("data-theme", &theme);
        }
    };
    let save = move |_| {
        let mut next = form.get_untracked();
        next.last_training = ctx.settings.get_untracked().last_training;
        saving.set(true);
        spawn_local(async move {
            match api::save_settings(next).await {
                Ok(saved_settings) => {
                    apply_theme(saved_settings.theme.clone());
                    ctx.settings.set(saved_settings.clone());
                    ctx.sidebar_collapsed.set(saved_settings.sidebar_collapsed);
                    ctx.sidebar_width.set(saved_settings.sidebar_width as f64);
                    form.set(saved_settings);
                    dirty.set(false);
                    ctx.toast(ToastKind::Success, "Settings saved");
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
            saving.set(false);
        });
    };
    let reset = move |_| {
        spawn_local(async move {
            match api::reset_settings().await {
                Ok(defaults) => {
                    apply_theme(defaults.theme.clone());
                    ctx.settings.set(defaults.clone());
                    ctx.sidebar_collapsed.set(defaults.sidebar_collapsed);
                    ctx.sidebar_width.set(defaults.sidebar_width as f64);
                    form.set(defaults);
                    dirty.set(false);
                    ctx.toast(ToastKind::Info, "Settings reset to defaults");
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
        });
    };

    let sections = [
        ("appearance", "Appearance", "sun"),
        ("storage", "Storage", "folder"),
        ("training", "Training defaults", "activity"),
        ("hardware", "GPU and CUDA", "cpu"),
        ("logging", "Logging", "terminal"),
        ("application", "Application", "sliders"),
    ];

    view! {
        <div class="page">
            <PageHeader
                page=Page::Settings
                actions=view! {
                    <button class="btn btn-sm btn-ghost" on:click=reset><Icon name="refresh" size=14 />"Reset defaults"</button>
                    <button class="btn btn-sm btn-primary" disabled=move || saving.get() on:click=save>
                        <Icon name="check" size=14 />
                        {move || if saving.get() { "Saving…" } else if dirty.get() { "Save changes" } else { "Saved" }}
                    </button>
                }.into_view()
            />
            <div class="settings-layout">
                <nav class="settings-nav" aria-label="Settings sections">
                    {sections
                        .into_iter()
                        .map(|(key, label, icon_name)| {
                            view! {
                                <button
                                    class="settings-nav-item"
                                    class:active=move || section.get() == key
                                    on:click=move |_| section.set(key.to_string())
                                >
                                    <Icon name=icon_name size=15 />
                                    <span>{label}</span>
                                </button>
                            }
                        })
                        .collect_view()}
                </nav>
                <div class="settings-content">
                    {move || match section.get().as_str() {
                        "storage" => view! {
                            <Panel>
                                <PanelHead title="Storage" sub="Directories used by the workspace" />
                                <div class="panel-body form-stack">
                                    <Field label="Models" hint="imported model directories">
                                        <div class="input-row">
                                            <input class="input mono" prop:value=move || form.get().model_dir on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.model_dir = v); dirty.set(true); } />
                                            <button class="btn btn-secondary" on:click=move |_| browse(|s, v| s.model_dir = v, "directory")><Icon name="folder" size=14 /></button>
                                        </div>
                                    </Field>
                                    <Field label="Datasets" hint="JSONL and conversation files">
                                        <div class="input-row">
                                            <input class="input mono" prop:value=move || form.get().dataset_dir on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.dataset_dir = v); dirty.set(true); } />
                                            <button class="btn btn-secondary" on:click=move |_| browse(|s, v| s.dataset_dir = v, "directory")><Icon name="folder" size=14 /></button>
                                        </div>
                                    </Field>
                                    <Field label="Checkpoints" hint="resumable trainer state">
                                        <div class="input-row">
                                            <input class="input mono" prop:value=move || form.get().checkpoint_dir on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.checkpoint_dir = v); dirty.set(true); } />
                                            <button class="btn btn-secondary" on:click=move |_| browse(|s, v| s.checkpoint_dir = v, "directory")><Icon name="folder" size=14 /></button>
                                        </div>
                                    </Field>
                                    <Field label="Run output" hint="experiment directories">
                                        <div class="input-row">
                                            <input class="input mono" prop:value=move || form.get().output_dir on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.output_dir = v); dirty.set(true); } />
                                            <button class="btn btn-secondary" on:click=move |_| browse(|s, v| s.output_dir = v, "directory")><Icon name="folder" size=14 /></button>
                                        </div>
                                    </Field>
                                    <Field label="Exports" hint="GGUF and safetensors output">
                                        <div class="input-row">
                                            <input class="input mono" prop:value=move || form.get().export_dir on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.export_dir = v); dirty.set(true); } />
                                            <button class="btn btn-secondary" on:click=move |_| browse(|s, v| s.export_dir = v, "directory")><Icon name="folder" size=14 /></button>
                                        </div>
                                    </Field>
                                    <p class="hint">"Settings are stored as JSON in the platform configuration directory. Changes take effect after saving."</p>
                                </div>
                            </Panel>
                        }.into_view(),
                        "training" => view! {
                            <Panel>
                                <PanelHead title="Training defaults" sub="Used when a new run is configured" />
                                <div class="panel-body form-grid">
                                    <Field label="Device">
                                        <select class="select" on:change=move |ev| { let v = event_target_value(&ev); form.update(|s| s.default_device = v); dirty.set(true); }>
                                            <option value="cpu" selected=move || form.get().default_device == "cpu">"CPU"</option>
                                            <option value="cuda" disabled>"CUDA (not wired into training)"</option>
                                        </select>
                                    </Field>
                                    <Field label="Precision">
                                        <select class="select" on:change=move |ev| { let v = event_target_value(&ev); form.update(|s| s.default_precision = v); dirty.set(true); }>
                                            <option value="f32" selected=move || form.get().default_precision == "f32">"f32"</option>
                                            <option value="bf16" disabled>"bf16 (unavailable)"</option>
                                            <option value="fp16" disabled>"fp16 (unavailable)"</option>
                                        </select>
                                    </Field>
                                    <p class="hint span-2">"The current trainer is f32 on the CPU. Unsupported precisions are disabled instead of being silently accepted."</p>
                                </div>
                            </Panel>
                        }.into_view(),
                        "hardware" => view! {
                            <Panel>
                                <PanelHead title="GPU and CUDA" sub="Detected through the T4 CUDA loader and NVML" />
                                <div class="panel-body">
                                    {move || {
                                        let Some(sys) = ctx.system.get() else {
                                            return view! { <div class="muted small">"Probing the host…"</div> }.into_view();
                                        };
                                        let cuda = sys.cuda_available;
                                        let error = sys.cuda_error.clone();
                                        view! {
                                            <div class="kv-grid">
                                                <div class="kv"><span class="kv-label">"CUDA"</span><span class="kv-value">{if cuda { "Available" } else { "Unavailable" }}</span></div>
                                                <div class="kv"><span class="kv-label">"Devices"</span><span class="kv-value mono">{sys.devices.len()}</span></div>
                                                <div class="kv wide"><span class="kv-label">"CPU"</span><span class="kv-value">{sys.cpu_model.clone().unwrap_or_else(|| "Unknown".into())}</span></div>
                                                <div class="kv"><span class="kv-label">"Threads"</span><span class="kv-value mono">{sys.cpu_threads}</span></div>
                                                <div class="kv"><span class="kv-label">"System RAM"</span><span class="kv-value mono">{sys.total_ram.map(format_bytes).unwrap_or_else(|| "Unavailable".into())}</span></div>
                                            </div>
                                            {if cuda {
                                                ().into_view()
                                            } else {
                                                view! {
                                                    <div class="notice subtle">
                                                        <Icon name="info" size=14 />
                                                        <span title=error.unwrap_or_default()>"CUDA is unavailable. The CPU reference path is active and GPU metrics remain unavailable."</span>
                                                    </div>
                                                }.into_view()
                                            }}
                                            <div class="row">
                                                <button class="btn btn-secondary btn-sm" on:click=move |_| ctx.navigate(Page::Devices)>
                                                    <Icon name="cpu" size=14 />"Open device monitor"
                                                </button>
                                            </div>
                                        }.into_view()
                                    }}
                                </div>
                            </Panel>
                        }.into_view(),
                        "logging" => view! {
                            <Panel>
                                <PanelHead title="Logging" sub="Backend log stream and file mirror" />
                                <div class="panel-body form-grid">
                                    <Field label="Minimum level">
                                        <select class="select" on:change=move |ev| { let v = event_target_value(&ev); form.update(|s| s.min_log_level = v); dirty.set(true); }>
                                            <option value="debug" selected=move || form.get().min_log_level == "debug">"Debug"</option>
                                            <option value="info" selected=move || form.get().min_log_level == "info">"Info"</option>
                                            <option value="warn" selected=move || form.get().min_log_level == "warn">"Warning"</option>
                                            <option value="error" selected=move || form.get().min_log_level == "error">"Error"</option>
                                        </select>
                                    </Field>
                                    <Field label="Log file" hint="used when file logging is enabled">
                                        <div class="input-row">
                                            <input class="input mono" prop:value=move || form.get().log_file on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.log_file = v); dirty.set(true); } />
                                            <button class="btn btn-secondary" on:click=move |_| browse(|s, v| s.log_file = v, "any")><Icon name="folder" size=14 /></button>
                                        </div>
                                    </Field>
                                    <Toggle label="Auto-scroll the log viewer" checked=Signal::derive(move || form.get().auto_scroll_logs) on_change=Callback::new(move |v| { form.update(|s| s.auto_scroll_logs = v); dirty.set(true); }) />
                                    <Toggle label="Mirror logs to a file" checked=Signal::derive(move || form.get().log_to_file) on_change=Callback::new(move |v| { form.update(|s| s.log_to_file = v); dirty.set(true); }) />
                                </div>
                            </Panel>
                        }.into_view(),
                        "application" => view! {
                            <Panel>
                                <PanelHead title="Application" sub="Safety and product information" />
                                <div class="panel-body form-grid">
                                    <Toggle label="Confirm destructive actions" hint="delete, overwrite and reset" checked=Signal::derive(move || form.get().confirm_destructive) on_change=Callback::new(move |v| { form.update(|s| s.confirm_destructive = v); dirty.set(true); }) />
                                    <div class="row span-2">
                                        <button class="btn btn-secondary btn-sm" on:click=move |_| ctx.navigate(Page::About)>
                                            <Icon name="info" size=14 />"About T4"
                                        </button>
                                    </div>
                                </div>
                            </Panel>
                        }.into_view(),
                        _ => view! {
                            <Panel>
                                <PanelHead title="Appearance" sub="Theme and window defaults" />
                                <div class="panel-body form-grid">
                                    <Field label="Theme">
                                        <select class="select" on:change=move |ev| {
                                            let v = event_target_value(&ev);
                                            form.update(|s| s.theme = v.clone());
                                            apply_theme(v);
                                            dirty.set(true);
                                        }>
                                            <option value="dark" selected=move || form.get().theme == "dark">"Dark"</option>
                                            <option value="light" selected=move || form.get().theme == "light">"Light"</option>
                                        </select>
                                    </Field>
                                    <Field label="Sidebar width" hint="pixels">
                                        <input class="input mono" type="number" min="190" max="420" prop:value=move || format!("{:.0}", form.get().sidebar_width) on:input=move |ev| { if let Ok(v) = event_target_value(&ev).parse::<f32>() { let v = v.clamp(190.0, 420.0); form.update(|s| s.sidebar_width = v); ctx.sidebar_width.set(v as f64); dirty.set(true); } } />
                                    </Field>
                                    <Toggle label="Start with the sidebar collapsed" checked=Signal::derive(move || form.get().sidebar_collapsed) on_change=Callback::new(move |v| { form.update(|s| s.sidebar_collapsed = v); ctx.sidebar_collapsed.set(v); dirty.set(true); }) />
                                </div>
                            </Panel>
                        }.into_view(),
                    }}
                    <div class="settings-footer">
                        <Show when=move || dirty.get()>
                            <Badge text="Unsaved changes" tone="warn" />
                        </Show>
                        <span class="muted small">{move || if dirty.get() { "Changes are local until saved." } else { "All settings are saved." }}</span>
                    </div>
                </div>
            </div>
        </div>
    }
}
