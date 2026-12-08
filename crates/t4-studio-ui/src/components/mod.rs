//! Reusable UI pieces. Everything is a Rust component; CSS only styles.

use leptos::*;

pub use crate::icons::Icon;
use crate::services;
use crate::state::{format_float, loss_points, state_class, state_label, AppCtx, ToastKind};

#[component]
pub fn Panel(#[prop(optional)] class: Option<&'static str>, children: Children) -> impl IntoView {
    view! { <section class=format!("panel {}", class.unwrap_or(""))>{children()}</section> }
}

#[component]
pub fn PanelHead(
    title: impl IntoView + 'static,
    #[prop(optional)] actions: Option<View>,
) -> impl IntoView {
    view! {
        <header class="panel-head">
            <h2 class="panel-title">{title}</h2>
            {actions.map(|a| view! { <div class="panel-actions">{a}</div> })}
        </header>
    }
}

#[component]
pub fn Stat(
    label: &'static str,
    value: Signal<String>,
    #[prop(optional)] sub: Option<Signal<String>>,
    #[prop(default = "")] tone: &'static str,
    #[prop(default = "activity")] icon_name: &'static str,
) -> impl IntoView {
    view! {
        <div class=format!("stat {}", tone)>
            <div class="stat-top">
                <span class="stat-label">{label}</span>
                <span class="stat-icon"><Icon name=icon_name size=14 /></span>
            </div>
            <div class="stat-value">{move || value.get()}</div>
            {sub.map(|s| view! { <div class="stat-sub">{move || s.get()}</div> })}
        </div>
    }
}

#[component]
pub fn StatePill(state: Signal<String>) -> impl IntoView {
    view! {
        <span class=move || format!("pill {}", state_class(&state.get()))>
            <span class="dot"></span>
            {move || state_label(&state.get())}
        </span>
    }
}

#[component]
pub fn ProgressBar(value: Signal<f64>, #[prop(default = "")] tone: &'static str) -> impl IntoView {
    view! {
        <div class=format!("progress {}", tone)>
            <div
                class="progress-fill"
                style=move || format!("width:{:.2}%", value.get().clamp(0.0, 100.0))
            ></div>
        </div>
    }
}

#[component]
pub fn Badge(
    text: impl IntoView + 'static,
    #[prop(default = "")] tone: &'static str,
) -> impl IntoView {
    view! { <span class=format!("badge {}", tone)>{text}</span> }
}

#[component]
pub fn EmptyState(
    title: &'static str,
    body: &'static str,
    #[prop(default = "box")] icon_name: &'static str,
    #[prop(optional)] action: Option<View>,
) -> impl IntoView {
    view! {
        <div class="empty">
            <div class="empty-icon"><Icon name=icon_name size=22 /></div>
            <h3>{title}</h3>
            <p>{body}</p>
            {action.map(|a| view! { <div class="empty-action">{a}</div> })}
        </div>
    }
}

#[component]
pub fn Loading(#[prop(default = 3)] rows: usize) -> impl IntoView {
    view! {
        <div class="loading">
            {(0..rows)
                .map(|i| {
                    view! {
                        <div class="skeleton" style=format!("width:{}%", 96 - i * 11)></div>
                    }
                })
                .collect_view()}
        </div>
    }
}

#[component]
pub fn ErrorBanner(
    message: Signal<Option<String>>,
    #[prop(optional)] on_retry: Option<Callback<()>>,
) -> impl IntoView {
    view! {
        <Show when=move || message.get().is_some()>
            <div class="banner error">
                <Icon name="alert" size=15 />
                <span>{move || message.get().unwrap_or_default()}</span>
                {on_retry
                    .map(|cb| {
                        view! {
                            <button class="btn btn-sm btn-ghost" on:click=move |_| cb.call(())>
                                "Retry"
                            </button>
                        }
                    })}
            </div>
        </Show>
    }
}

#[component]
pub fn Modal(
    title: &'static str,
    open: Signal<bool>,
    on_close: Callback<()>,
    children: ChildrenFn,
) -> impl IntoView {
    view! {
        <Show when=move || open.get()>
            <div class="modal-backdrop" on:click=move |_| on_close.call(())>
                <div class="modal" on:click=|ev| ev.stop_propagation()>
                    <header class="modal-head">
                        <h2>{title}</h2>
                        <button class="icon-btn" title="Close" on:click=move |_| on_close.call(())>
                            <Icon name="x" size=16 />
                        </button>
                    </header>
                    <div class="modal-body">{children()}</div>
                </div>
            </div>
        </Show>
    }
}

#[component]
pub fn ConfirmDialog(
    title: &'static str,
    body: Signal<String>,
    open: Signal<bool>,
    busy: Signal<bool>,
    on_confirm: Callback<()>,
    on_cancel: Callback<()>,
) -> impl IntoView {
    view! {
        <Modal title=title open=open on_close=on_cancel>
            <p class="confirm-body">{move || body.get()}</p>
            <div class="modal-actions">
                <button class="btn btn-ghost" on:click=move |_| on_cancel.call(())>"Cancel"</button>
                <button
                    class="btn btn-danger"
                    disabled=move || busy.get()
                    on:click=move |_| on_confirm.call(())
                >
                    {move || if busy.get() { "Working…" } else { "Delete" }}
                </button>
            </div>
        </Modal>
    }
}

#[component]
pub fn Field(
    label: &'static str,
    #[prop(optional)] hint: Option<&'static str>,
    children: Children,
) -> impl IntoView {
    view! {
        <label class="field">
            <span class="field-label">
                {label}
                {hint.map(|h| view! { <span class="field-hint">{h}</span> })}
            </span>
            {children()}
        </label>
    }
}

#[component]
pub fn KeyValue(label: &'static str, value: Signal<String>) -> impl IntoView {
    view! {
        <div class="kv">
            <span class="kv-label">{label}</span>
            <span class="kv-value" title=move || value.get()>{move || value.get()}</span>
        </div>
    }
}

#[component]
pub fn Sparkline(
    data: Signal<Vec<f64>>,
    #[prop(default = 560.0)] width: f64,
    #[prop(default = 120.0)] height: f64,
    #[prop(default = "var(--green)")] color: &'static str,
    #[prop(optional)] label: Option<&'static str>,
) -> impl IntoView {
    let points = create_memo(move |_| loss_points(&data.get(), width, height));
    let last = create_memo(move |_| data.get().last().copied());
    let count = create_memo(move |_| data.get().len());
    view! {
        <div class="sparkline">
            <div class="sparkline-head">
                <span class="sparkline-label">{label.unwrap_or("Loss")}</span>
                <span class="sparkline-last">
                    {move || format_float(last.get(), 4)}
                    <span class="sparkline-count">{move || format!(" · {} pts", count.get())}</span>
                </span>
            </div>
            <svg
                class="sparkline-svg"
                viewBox=format!("0 0 {width} {height}")
                preserveAspectRatio="none"
            >
                <line x1="0" y1=format!("{}", height / 2.0) x2=format!("{width}") y2=format!("{}", height / 2.0) class="grid" />
                <line x1="0" y1=format!("{}", height / 4.0) x2=format!("{width}") y2=format!("{}", height / 4.0) class="grid" />
                <line x1="0" y1=format!("{}", height * 3.0 / 4.0) x2=format!("{width}") y2=format!("{}", height * 3.0 / 4.0) class="grid" />
                <polyline
                    points=move || points.get()
                    fill="none"
                    stroke=color
                    stroke-width="1.6"
                    vector-effect="non-scaling-stroke"
                    stroke-linejoin="round"
                    stroke-linecap="round"
                ></polyline>
            </svg>
        </div>
    }
}

#[component]
pub fn CopyButton(
    text: Signal<String>,
    #[prop(default = "Copy")] label: &'static str,
) -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    view! {
        <button
            class="btn btn-sm btn-ghost"
            on:click=move |_| {
                services::copy_text(text.get_untracked());
                ctx.toast(ToastKind::Success, "Copied to clipboard");
            }
        >
            <Icon name="copy" size=13 />
            {label}
        </button>
    }
}

#[component]
pub fn ToastHost() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    view! {
        <div class="toasts">
            <For each=move || ctx.toasts.get() key=|t| t.id let:toast>
                <div class=format!("toast {}", toast.kind.class())>
                    <span class="toast-dot"></span>
                    <span>{toast.message.clone()}</span>
                </div>
            </For>
        </div>
    }
}

#[component]
pub fn SectionTitle(
    title: &'static str,
    #[prop(optional)] sub: Option<&'static str>,
) -> impl IntoView {
    view! {
        <div class="section-title">
            <h3>{title}</h3>
            {sub.map(|s| view! { <p>{s}</p> })}
        </div>
    }
}
