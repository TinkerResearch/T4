//! Settings: appearance, directories, defaults and logging.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{Badge, Field, Icon, Panel, PanelHead};
use crate::pages::PageHeader;
use crate::state::{AppCtx, ToastKind};

#[component]
pub fn SettingsPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let form = create_rw_signal(ctx.settings.get_untracked());
    let about = create_rw_signal(None::<t4_studio_api::AboutInfo>);
    let saving = create_rw_signal(false);
    let saved = create_rw_signal(false);

    spawn_local(async move {
        if let Ok(info) = api::get_about().await {
            about.set(Some(info));
        }
    });

    let browse = move |f: fn(&mut t4_studio_api::AppSettings, String), kind: &'static str| {
        spawn_local(async move {
            if let Ok(Some(path)) = api::pick_path(kind).await {
                form.update(|s| f(s, path));
                saved.set(false);
            }
        });
    };
    let save = move |_| {
        let mut next = form.get_untracked();
        next.last_training = ctx.settings.get_untracked().last_training;
        saving.set(true);
        spawn_local(async move {
            match api::save_settings(next).await {
                Ok(saved_settings) => {
                    ctx.settings.set(saved_settings.clone());
                    ctx.sidebar_collapsed.set(saved_settings.sidebar_collapsed);
                    ctx.sidebar_width.set(saved_settings.sidebar_width as f64);
                    form.set(saved_settings);
                    saved.set(true);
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
                    ctx.settings.set(defaults.clone());
                    form.set(defaults);
                    saved.set(true);
                    ctx.toast(ToastKind::Info, "Settings reset to defaults");
                    ctx.reload();
                }
                Err(e) => ctx.error(e),
            }
        });
    };
    let apply_theme = move |theme: String| {
        form.update(|s| s.theme = theme.clone());
        if let Some(root) = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.document_element())
        {
            let _ = root.set_attribute("data-theme", &theme);
        }
        saved.set(false);
    };

    view! {
        <PageHeader
            title="Settings"
            description="Directories, defaults, appearance and logging. Everything is stored as JSON on this machine."
            actions=view! {
                <button class="btn btn-sm btn-ghost" on:click=reset><Icon name="refresh" size=14 />"Reset"</button>
                <button class="btn btn-sm btn-primary" disabled=move || saving.get() on:click=save>
                    <Icon name="check" size=14 />
                    {move || if saving.get() { "Saving…" } else if saved.get() { "Saved" } else { "Save" }}
                </button>
            }.into_view()
        />
        <div class="settings-grid">
            <div class="stack">
                <Panel>
                    <PanelHead title="Appearance" />
                    <div class="panel-body form-grid">
                        <Field label="Theme">
                            <select class="select" prop:value=move || form.get().theme on:change=move |ev| apply_theme(event_target_value(&ev))>
                                <option value="dark">"Dark (default)"</option>
                                <option value="light">"Light"</option>
                            </select>
                        </Field>
                        <Field label="Sidebar width" hint="px">
                            <input class="input" type="number" min="180" max="420" prop:value=move || format!("{:.0}", form.get().sidebar_width) on:input=move |ev| { if let Ok(v) = event_target_value(&ev).parse::<f32>() { form.update(|s| s.sidebar_width = v.clamp(180.0, 420.0)); ctx.sidebar_width.set(v.clamp(180.0, 420.0) as f64); saved.set(false); } } />
                        </Field>
                        <label class="check"><input type="checkbox" prop:checked=move || form.get().sidebar_collapsed on:change=move |ev| { let v = event_target_checked(&ev); form.update(|s| s.sidebar_collapsed = v); ctx.sidebar_collapsed.set(v); saved.set(false); } /><span>"Start with the sidebar collapsed"</span></label>
                        <label class="check"><input type="checkbox" prop:checked=move || form.get().confirm_destructive on:change=move |ev| { let v = event_target_checked(&ev); form.update(|s| s.confirm_destructive = v); saved.set(false); } /><span>"Confirm destructive actions"</span></label>
                    </div>
                </Panel>
                <Panel>
                    <PanelHead title="Directories" />
                    <div class="panel-body form-grid">
                        <Field label="Models">
                            <div class="input-row">
                                <input class="input mono" prop:value=move || form.get().model_dir on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.model_dir = v); saved.set(false); } />
                                <button class="btn btn-ghost" on:click=move |_| browse(|s, v| s.model_dir = v, "directory")><Icon name="folder" size=14 /></button>
                            </div>
                        </Field>
                        <Field label="Datasets">
                            <div class="input-row">
                                <input class="input mono" prop:value=move || form.get().dataset_dir on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.dataset_dir = v); saved.set(false); } />
                                <button class="btn btn-ghost" on:click=move |_| browse(|s, v| s.dataset_dir = v, "directory")><Icon name="folder" size=14 /></button>
                            </div>
                        </Field>
                        <Field label="Checkpoints">
                            <div class="input-row">
                                <input class="input mono" prop:value=move || form.get().checkpoint_dir on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.checkpoint_dir = v); saved.set(false); } />
                                <button class="btn btn-ghost" on:click=move |_| browse(|s, v| s.checkpoint_dir = v, "directory")><Icon name="folder" size=14 /></button>
                            </div>
                        </Field>
                        <Field label="Run output">
                            <div class="input-row">
                                <input class="input mono" prop:value=move || form.get().output_dir on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.output_dir = v); saved.set(false); } />
                                <button class="btn btn-ghost" on:click=move |_| browse(|s, v| s.output_dir = v, "directory")><Icon name="folder" size=14 /></button>
                            </div>
                        </Field>
                        <Field label="Exports">
                            <div class="input-row">
                                <input class="input mono" prop:value=move || form.get().export_dir on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.export_dir = v); saved.set(false); } />
                                <button class="btn btn-ghost" on:click=move |_| browse(|s, v| s.export_dir = v, "directory")><Icon name="folder" size=14 /></button>
                            </div>
                        </Field>
                    </div>
                </Panel>
                <Panel>
                    <PanelHead title="Defaults" />
                    <div class="panel-body form-grid">
                        <Field label="Device">
                            <select class="select" prop:value=move || form.get().default_device on:change=move |ev| { let v = event_target_value(&ev); form.update(|s| s.default_device = v); saved.set(false); }>
                                <option value="cpu">"CPU"</option>
                                <option value="cuda" disabled>"CUDA (not implemented)"</option>
                            </select>
                        </Field>
                        <Field label="Precision">
                            <select class="select" prop:value=move || form.get().default_precision on:change=move |ev| { let v = event_target_value(&ev); form.update(|s| s.default_precision = v); saved.set(false); }>
                                <option value="f32">"f32"</option>
                                <option value="bf16" disabled>"bf16 (unavailable)"</option>
                                <option value="fp16" disabled>"fp16 (unavailable)"</option>
                            </select>
                        </Field>
                    </div>
                </Panel>
            </div>
            <div class="stack">
                <Panel>
                    <PanelHead title="Logging" />
                    <div class="panel-body form-grid">
                        <Field label="Minimum level">
                            <select class="select" prop:value=move || form.get().min_log_level on:change=move |ev| { let v = event_target_value(&ev); form.update(|s| s.min_log_level = v); saved.set(false); }>
                                <option value="debug">"DEBUG"</option>
                                <option value="info">"INFO"</option>
                                <option value="warn">"WARN"</option>
                                <option value="error">"ERROR"</option>
                            </select>
                        </Field>
                        <label class="check"><input type="checkbox" prop:checked=move || form.get().auto_scroll_logs on:change=move |ev| { let v = event_target_checked(&ev); form.update(|s| s.auto_scroll_logs = v); saved.set(false); } /><span>"Auto-scroll the log viewer"</span></label>
                        <label class="check"><input type="checkbox" prop:checked=move || form.get().log_to_file on:change=move |ev| { let v = event_target_checked(&ev); form.update(|s| s.log_to_file = v); saved.set(false); } /><span>"Mirror logs to a file"</span></label>
                        <Field label="Log file">
                            <div class="input-row">
                                <input class="input mono" prop:value=move || form.get().log_file on:input=move |ev| { let v = event_target_value(&ev); form.update(|s| s.log_file = v); saved.set(false); } />
                                <button class="btn btn-ghost" on:click=move |_| browse(|s, v| s.log_file = v, "any")><Icon name="folder" size=14 /></button>
                            </div>
                        </Field>
                    </div>
                </Panel>
                <Panel>
                    <PanelHead title="Keyboard" />
                    <div class="panel-body">
                        <div class="shortcut-grid">
                            <span>"Command palette"</span><kbd>"⌘K / Ctrl+K"</kbd>
                            <span>"Toggle sidebar"</span><kbd>"⌘B / Ctrl+B"</kbd>
                            <span>"Dashboard"</span><kbd>"⌘1"</kbd>
                            <span>"Training"</span><kbd>"⌘4"</kbd>
                            <span>"Logs"</span><kbd>"⌘9"</kbd>
                            <span>"Settings"</span><kbd>"⌘0"</kbd>
                            <span>"Close dialog"</span><kbd>"Esc"</kbd>
                        </div>
                    </div>
                </Panel>
                <Panel>
                    <PanelHead title="About" />
                    <div class="panel-body">
                        <div class="about-row">
                            <div class="brand-mark large">"T4"</div>
                            <div>
                                <h3>"T4 Studio"</h3>
                                <p class="muted">{move || about.get().map(|a| a.version).unwrap_or_else(|| env!("CARGO_PKG_VERSION").into())}</p>
                            </div>
                            <Badge text="MIT" tone="muted" />
                        </div>
                        <div class="config-table">
                            <span>"Backend"</span><span>{move || about.get().map(|a| a.backend).unwrap_or_else(|| "Tauri 2 · Rust".into())}</span>
                            <span>"Frontend"</span><span>{move || about.get().map(|a| a.frontend).unwrap_or_else(|| "Leptos 0.6 · WebAssembly".into())}</span>
                            <span>"Build"</span><span>{move || about.get().map(|a| a.build_profile).unwrap_or_else(|| "—".into())}</span>
                            <span>"Repository"</span><span class="mono">{move || about.get().map(|a| a.repo).unwrap_or_else(|| "github.com/TinkerResearch/T4".into())}</span>
                        </div>
                        <p class="hint">"The training engine, CUDA loader, tokenizer and exporters are the same Rust crates used by the CLI and Python bindings. No Python, PyTorch or Node runtime is involved."</p>
                    </div>
                </Panel>
            </div>
        </div>
    }
}
