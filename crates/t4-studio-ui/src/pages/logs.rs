//! Developer log viewer with severity filters, search, pause and auto-scroll.

use leptos::*;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{Badge, EmptyState, Icon, Panel, PanelHead};
use crate::pages::PageHeader;
use crate::services;
use crate::state::{format_clock, AppCtx, Page, ToastKind};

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
    let paused = create_rw_signal(false);
    let frozen = create_rw_signal(Vec::<t4_studio_api::LogEvent>::new());
    let list_ref = create_node_ref::<html::Div>();

    let displayed = create_memo(move |_| {
        if paused.get() {
            frozen.get()
        } else {
            ctx.logs.get()
        }
    });
    let filtered = create_memo(move |_| {
        let q = search.get().to_lowercase();
        let min = rank(&level.get());
        displayed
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
        if auto_scroll.get() && !paused.get() {
            if let Some(el) = list_ref.get() {
                el.set_scroll_top(el.scroll_height());
            }
        }
    });

    let toggle_pause = move |_| {
        if paused.get_untracked() {
            paused.set(false);
        } else {
            frozen.set(ctx.logs.get_untracked());
            paused.set(true);
        }
    };
    let copy = move |_| {
        let text = filtered
            .get_untracked()
            .iter()
            .map(|l| {
                format!(
                    "{} {:<5} {} {}",
                    format_clock(l.at_ms),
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
                    frozen.set(Vec::new());
                    ctx.toast(ToastKind::Info, "Log buffer cleared");
                }
                Err(e) => ctx.error(e),
            }
        });
    };
    let toggle_auto = move |_| {
        let value = !auto_scroll.get_untracked();
        auto_scroll.set(value);
        let mut settings = ctx.settings.get_untracked();
        settings.auto_scroll_logs = value;
        ctx.settings.set(settings.clone());
        spawn_local(async move {
            let _ = api::save_settings(settings).await;
        });
    };
    let set_level = move |value: String| {
        level.set(value.clone());
        let mut settings = ctx.settings.get_untracked();
        settings.min_log_level = value;
        ctx.settings.set(settings.clone());
        spawn_local(async move {
            let _ = api::save_settings(settings).await;
        });
    };

    view! {
        <div class="page logs-page">
            <PageHeader
                page=Page::Logs
                actions=view! {
                    <button class="btn btn-sm btn-secondary" on:click=toggle_pause>
                        {move || if paused.get() {
                            view! { <Icon name="play" size=14 /> }.into_view()
                        } else {
                            view! { <Icon name="pause" size=14 /> }.into_view()
                        }}
                        {move || if paused.get() { "Resume" } else { "Pause" }}
                    </button>
                    <button class="btn btn-sm btn-ghost" on:click=copy><Icon name="copy" size=14 />"Copy"</button>
                    <button class="btn btn-sm btn-danger" on:click=clear><Icon name="trash" size=14 />"Clear"</button>
                }.into_view()
            />
            <Panel class="logs-panel">
                <PanelHead
                    title="Backend stream"
                    actions=view! {
                        <Show when=move || paused.get()>
                            <Badge text="paused" tone="warn" />
                        </Show>
                        <Badge text=Signal::derive(move || format!("{} / {} lines", filtered.get().len(), displayed.get().len())) tone="muted" />
                    }.into_view()
                />
                <div class="toolbar logs-toolbar">
                    <div class="search-box">
                        <Icon name="search" size=14 />
                        <input class="input bare" placeholder="Filter by message or source…" prop:value=move || search.get() on:input=move |ev| search.set(event_target_value(&ev)) />
                    </div>
                    <div class="toolbar-right">
                        <div class="segmented compact">
                            <button class="seg-btn" class:active=move || level.get() == "debug" on:click=move |_| set_level("debug".into())>"All"</button>
                            <button class="seg-btn" class:active=move || level.get() == "info" on:click=move |_| set_level("info".into())>"Info"</button>
                            <button class="seg-btn" class:active=move || level.get() == "warn" on:click=move |_| set_level("warn".into())>"Warn"</button>
                            <button class="seg-btn" class:active=move || level.get() == "error" on:click=move |_| set_level("error".into())>"Error"</button>
                        </div>
                        <label class="check inline">
                            <input type="checkbox" prop:checked=move || auto_scroll.get() on:change=move |_| toggle_auto(()) />
                            <span class="check-text">"Auto-scroll"</span>
                        </label>
                    </div>
                </div>
                <div class="log-view" node_ref=list_ref>
                    <Show
                        when=move || !filtered.get().is_empty()
                        fallback=|| view! {
                            <EmptyState title="No log lines" body="Logs appear as the backend works. Training, imports, validation, exports and settings changes all write here." icon_name="terminal" />
                        }
                    >
                        <For each=move || filtered.get() key=|l| l.seq let:line>
                            <div class=format!("log-row {}", line.level)>
                                <span class="log-time mono">{format_clock(line.at_ms)}</span>
                                <span class=format!("log-level {}", line.level)>{line.level.to_uppercase()}</span>
                                <span class="log-source">{line.source.clone()}</span>
                                <span class="log-text">{line.message.clone()}</span>
                            </div>
                        </For>
                    </Show>
                </div>
            </Panel>
        </div>
    }
}
