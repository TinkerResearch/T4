//! Streaming log viewer with severity filters and auto-scroll.

use leptos::*;
use wasm_bindgen::JsValue;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{Badge, EmptyState, Icon, Panel, PanelHead};
use crate::pages::PageHeader;
use crate::services;
use crate::state::{AppCtx, ToastKind};

fn time_only(ms: u64) -> String {
    let date = js_sys::Date::new(&JsValue::from_f64(ms as f64));
    let h = date.get_hours();
    let m = date.get_minutes();
    let s = date.get_seconds();
    format!("{h:02}:{m:02}:{s:02}")
}

fn rank(level: &str) -> u8 {
    match level.to_ascii_lowercase().as_str() {
        "error" => 4,
        "warn" | "warning" => 3,
        "info" | "ok" | "success" => 2,
        _ => 1,
    }
}

#[component]
pub fn LogsPage() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let search = create_rw_signal(String::new());
    let level = create_rw_signal(ctx.settings.get_untracked().min_log_level);
    let auto_scroll = create_rw_signal(ctx.settings.get_untracked().auto_scroll_logs);
    let list_ref = create_node_ref::<html::Div>();

    let filtered = create_memo(move |_| {
        let q = search.get().to_lowercase();
        let min = rank(&level.get());
        ctx.logs
            .get()
            .into_iter()
            .filter(|l| rank(&l.level) >= min)
            .filter(|l| {
                q.is_empty()
                    || l.message.to_lowercase().contains(&q)
                    || l.source.to_lowercase().contains(&q)
            })
            .collect::<Vec<_>>()
    });

    create_effect(move |_| {
        let _ = filtered.get();
        if auto_scroll.get() {
            if let Some(el) = list_ref.get() {
                el.set_scroll_top(el.scroll_height());
            }
        }
    });

    let copy = move |_| {
        let text = filtered
            .get_untracked()
            .iter()
            .map(|l| {
                format!(
                    "{} {} {} {}",
                    time_only(l.at_ms),
                    l.level,
                    l.source,
                    l.message
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        services::copy_text(text);
        ctx.toast(ToastKind::Success, "Visible logs copied");
    };
    let clear = move |_| {
        spawn_local(async move {
            match api::clear_logs().await {
                Ok(()) => {
                    ctx.logs.set(Vec::new());
                    ctx.toast(ToastKind::Info, "Log buffer cleared");
                }
                Err(e) => ctx.error(e),
            }
        });
    };
    let toggle_auto = move |ev: web_sys::Event| {
        let value = event_target_checked(&ev);
        auto_scroll.set(value);
        let mut settings = ctx.settings.get_untracked();
        settings.auto_scroll_logs = value;
        ctx.settings.set(settings.clone());
        spawn_local(async move {
            let _ = api::save_settings(settings).await;
        });
    };

    view! {
        <PageHeader
            title="Logs"
            description="Backend log stream: training, models, datasets, checkpoints and settings."
            actions=view! {
                <button class="btn btn-sm btn-ghost" on:click=copy><Icon name="copy" size=14 />"Copy"</button>
                <button class="btn btn-sm btn-danger" on:click=clear><Icon name="trash" size=14 />"Clear"</button>
            }.into_view()
        />
        <Panel class="logs-panel">
            <PanelHead title="Stream" actions=view! {
                <Badge text=Signal::derive(move || format!("{} lines", filtered.get().len())) tone="muted" />
            }.into_view() />
            <div class="toolbar logs-toolbar">
                <div class="search-box">
                    <Icon name="search" size=14 />
                    <input class="input bare" placeholder="Filter logs…" prop:value=move || search.get() on:input=move |ev| search.set(event_target_value(&ev)) />
                </div>
                <div class="toolbar-right">
                    <select class="select" prop:value=move || level.get() on:change=move |ev| level.set(event_target_value(&ev))>
                        <option value="debug">"DEBUG"</option>
                        <option value="info">"INFO"</option>
                        <option value="warn">"WARN"</option>
                        <option value="error">"ERROR"</option>
                    </select>
                    <label class="check inline"><input type="checkbox" prop:checked=move || auto_scroll.get() on:change=toggle_auto /><span>"Auto-scroll"</span></label>
                </div>
            </div>
            <div class="log-view" node_ref=list_ref>
                <Show
                    when=move || !filtered.get().is_empty()
                    fallback=|| view! {
                        <EmptyState title="No log lines" body="Logs appear as the backend works. Training, imports, validation and exports all write here." icon_name="terminal" />
                    }
                >
                    <For each=move || filtered.get() key=|l| l.seq let:line>
                        <div class=format!("log-row {}", line.level)>
                            <span class="log-time mono">{time_only(line.at_ms)}</span>
                            <span class=format!("log-level {}", line.level)>{line.level.to_uppercase()}</span>
                            <span class="log-source">{line.source.clone()}</span>
                            <span class="log-text">{line.message.clone()}</span>
                        </div>
                    </For>
                </Show>
            </div>
        </Panel>
    }
}
