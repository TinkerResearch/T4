//! Reusable T4 Studio components. Behaviour and styling live here so pages
//! only compose structure.

use leptos::*;

pub use crate::icons::Icon;
use crate::services;
use crate::state::{state_class, state_label, AppCtx, ToastKind};

/// The T4 mark. Kept inline so it follows the app theme without an asset load.
#[component]
pub fn Logo(#[prop(default = 24)] width: u32) -> impl IntoView {
    let height = ((width as f64) * 42.0 / 60.0).round() as u32;
    view! {
        <svg
            class="t4-logo"
            width=width.to_string()
            height=height.to_string()
            viewBox="0 0 60 42"
            fill="none"
            xmlns="http://www.w3.org/2000/svg"
            aria-label="T4"
            role="img"
        >
            <path d="M24 30H12V18H24V30Z" fill="#4B4646" />
            <path d="M6 0H12V12H24V18H12V30H24V36H6V18H0V12H6V0Z" fill="#B7B1B1" />
            <path d="M48 24H42V12H48V24Z" fill="#4B4646" />
            <path d="M36 6H42V24H48V6H54V24H60V30H54V36H48V30H36V6Z" fill="#F1ECEC" />
        </svg>
    }
}

#[component]
pub fn Panel(#[prop(optional)] class: Option<&'static str>, children: Children) -> impl IntoView {
    view! { <section class=format!("panel {}", class.unwrap_or(""))>{children()}</section> }
}

#[component]
pub fn PanelHead(
    title: impl IntoView + 'static,
    #[prop(optional)] sub: Option<&'static str>,
    #[prop(optional)] actions: Option<View>,
) -> impl IntoView {
    view! {
        <header class="panel-head">
            <div class="panel-heading">
                <h2 class="panel-title">{title}</h2>
                {sub.map(|s| view! { <span class="panel-sub">{s}</span> })}
            </div>
            {actions.map(|a| view! { <div class="panel-actions">{a}</div> })}
        </header>
    }
}

#[component]
pub fn Button(
    #[prop(default = "secondary")] variant: &'static str,
    #[prop(default = "md")] size: &'static str,
    #[prop(optional)] icon: Option<&'static str>,
    #[prop(optional)] disabled: Option<Signal<bool>>,
    #[prop(optional)] on_click: Option<Callback<()>>,
    children: Children,
) -> impl IntoView {
    let class = format!("btn btn-{variant} btn-{size}");
    view! {
        <button
            type="button"
            class=class
            disabled=move || disabled.map(|d| d.get()).unwrap_or(false)
            on:click=move |_| {
                if let Some(cb) = on_click {
                    cb.call(());
                }
            }
        >
            {icon.map(|name| view! { <Icon name=name size=14 /> })}
            {children()}
        </button>
    }
}

#[component]
pub fn IconButton(
    name: &'static str,
    label: &'static str,
    #[prop(optional)] disabled: Option<Signal<bool>>,
    #[prop(optional)] on_click: Option<Callback<()>>,
    #[prop(default = 15)] size: u32,
) -> impl IntoView {
    view! {
        <button
            type="button"
            class="icon-btn"
            title=label
            aria-label=label
            disabled=move || disabled.map(|d| d.get()).unwrap_or(false)
            on:click=move |_| {
                if let Some(cb) = on_click {
                    cb.call(());
                }
            }
        >
            <Icon name=name size=size />
        </button>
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
pub fn StatusPill(state: Signal<String>) -> impl IntoView {
    view! {
        <span class=move || format!("pill {}", state_class(&state.get()))>
            <span class="dot"></span>
            {move || state_label(&state.get())}
        </span>
    }
}

#[component]
pub fn StatePill(state: Signal<String>) -> impl IntoView {
    view! { <StatusPill state=state /> }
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
pub fn Meter(
    label: &'static str,
    value: Signal<f64>,
    display: Signal<String>,
    #[prop(default = "")] tone: &'static str,
) -> impl IntoView {
    view! {
        <div class="meter">
            <div class="meter-head">
                <span class="meter-label">{label}</span>
                <span class="meter-value">{move || display.get()}</span>
            </div>
            <ProgressBar value=value tone=tone />
        </div>
    }
}

#[component]
pub fn Metric(
    label: &'static str,
    value: Signal<String>,
    #[prop(optional)] sub: Option<Signal<String>>,
) -> impl IntoView {
    view! {
        <div class="metric">
            <span class="metric-label">{label}</span>
            <strong class="metric-value">{move || value.get()}</strong>
            {sub.map(|s| view! { <span class="metric-sub">{move || s.get()}</span> })}
        </div>
    }
}

#[component]
pub fn KeyValue(
    label: &'static str,
    value: Signal<String>,
    #[prop(default = false)] wide: bool,
) -> impl IntoView {
    view! {
        <div class=if wide { "kv wide" } else { "kv" }>
            <span class="kv-label">{label}</span>
            <span class="kv-value" title=move || value.get()>{move || value.get()}</span>
        </div>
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
pub fn Toggle(
    label: &'static str,
    checked: Signal<bool>,
    on_change: Callback<bool>,
    #[prop(optional)] hint: Option<&'static str>,
) -> impl IntoView {
    view! {
        <label class="check">
            <input
                type="checkbox"
                prop:checked=move || checked.get()
                on:change=move |ev| on_change.call(event_target_checked(&ev))
            />
            <span class="check-text">
                {label}
                {hint.map(|h| view! { <span class="check-hint">{h}</span> })}
            </span>
        </label>
    }
}

#[component]
pub fn Segmented(
    options: Vec<(&'static str, &'static str)>,
    value: Signal<String>,
    on_change: Callback<String>,
) -> impl IntoView {
    let options = store_value(options);
    view! {
        <div class="segmented" role="tablist">
            {options
                .with_value(|opts| {
                    opts.iter()
                        .map(|(key, label)| {
                            let key = *key;
                            let label = *label;
                            view! {
                                <button
                                    type="button"
                                    role="tab"
                                    class="seg-btn"
                                    class:active=move || value.get() == key
                                    aria-selected=move || (value.get() == key).to_string()
                                    on:click=move |_| on_change.call(key.to_string())
                                >
                                    {label}
                                </button>
                            }
                        })
                        .collect_view()
                })}
        </div>
    }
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
            <div class="empty-icon"><Icon name=icon_name size=20 /></div>
            <h3 class="empty-title">{title}</h3>
            <p class="empty-body">{body}</p>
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
                <button class="btn btn-secondary" on:click=move |_| on_cancel.call(())>"Cancel"</button>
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

#[derive(Clone, Debug, PartialEq)]
pub struct ChartSeries {
    pub label: String,
    pub color: &'static str,
    pub points: Vec<(f64, f64)>,
}

fn tick_label(value: f64, span: f64) -> String {
    let abs = value.abs();
    if abs >= 1000.0 {
        format!("{value:.0}")
    } else if span >= 10.0 {
        format!("{value:.1}")
    } else if span >= 1.0 {
        format!("{value:.2}")
    } else {
        format!("{value:.3}")
    }
}

/// A real line chart: actual points, readable axes and a legend. No simulated
/// series and no decorative gradients.
#[component]
pub fn LineChart(
    series: Signal<Vec<ChartSeries>>,
    #[prop(default = 220.0)] height: f64,
    #[prop(default = "step")] x_label: &'static str,
    #[prop(default = "")] y_label: &'static str,
) -> impl IntoView {
    let legend = move || {
        series
            .get()
            .into_iter()
            .map(|s| {
                view! {
                    <span class="legend-item">
                        <i class="legend-swatch" style=format!("background:{}", s.color)></i>
                        {s.label}
                    </span>
                }
            })
            .collect_view()
    };

    let plot = move || {
        let data = series.get();
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        for s in &data {
            for &(x, y) in &s.points {
                if x.is_finite() && y.is_finite() {
                    xmin = xmin.min(x);
                    xmax = xmax.max(x);
                    ymin = ymin.min(y);
                    ymax = ymax.max(y);
                }
            }
        }
        if !xmin.is_finite() || !ymin.is_finite() {
            return view! { <div class="chart-empty">"No data points yet."</div> }.into_view();
        }
        if (xmax - xmin).abs() < 1e-9 {
            xmax = xmin + 1.0;
        }
        let y_span = (ymax - ymin).max(1e-6);
        ymin -= y_span * 0.08;
        ymax += y_span * 0.08;
        let y_span = ymax - ymin;

        let w: f64 = 760.0;
        let h: f64 = height.max(120.0);
        let left: f64 = 56.0;
        let right: f64 = 14.0;
        let top: f64 = 12.0;
        let bottom: f64 = 28.0;
        let plot_w = (w - left - right).max(10.0);
        let plot_h = (h - top - bottom).max(10.0);
        let xmap = move |x: f64| left + (x - xmin) / (xmax - xmin) * plot_w;
        let ymap = move |y: f64| top + (1.0 - (y - ymin) / y_span) * plot_h;

        let y_ticks = (0..=4)
            .map(|i| {
                let v = ymin + y_span * i as f64 / 4.0;
                (v, ymap(v))
            })
            .collect::<Vec<_>>();
        let x_ticks = (0..=4)
            .map(|i| {
                let v = xmin + (xmax - xmin) * i as f64 / 4.0;
                (v, xmap(v))
            })
            .collect::<Vec<_>>();

        let grid = y_ticks
            .iter()
            .map(|(_, y)| {
                view! {
                    <line x1=left.to_string() x2=(left + plot_w).to_string()
                        y1=y.to_string() y2=y.to_string() class="grid-line" />
                }
            })
            .collect_view();
        let y_text = y_ticks
            .iter()
            .map(|(v, y)| {
                view! {
                    <text x=(left - 8.0).to_string() y=(y + 3.5).to_string()
                        class="axis-label" text-anchor="end">
                        {tick_label(*v, y_span)}
                    </text>
                }
            })
            .collect_view();
        let x_text = x_ticks
            .iter()
            .map(|(v, x)| {
                view! {
                    <text x=x.to_string() y=(h - 8.0).to_string()
                        class="axis-label" text-anchor="middle">
                        {format!("{v:.0}")}
                    </text>
                }
            })
            .collect_view();

        let lines = data
            .iter()
            .map(|s| {
                let points = s
                    .points
                    .iter()
                    .filter(|(x, y)| x.is_finite() && y.is_finite())
                    .map(|(x, y)| format!("{:.1},{:.1}", xmap(*x), ymap(*y)))
                    .collect::<Vec<_>>()
                    .join(" ");
                view! {
                    <polyline
                        points=points
                        fill="none"
                        stroke=s.color
                        stroke-width="1.6"
                        vector-effect="non-scaling-stroke"
                        stroke-linejoin="round"
                        stroke-linecap="round"
                    ></polyline>
                }
            })
            .collect_view();

        let y_title = if y_label.is_empty() {
            ().into_view()
        } else {
            let cy = top + plot_h / 2.0;
            view! {
                <text
                    x="14"
                    y=cy.to_string()
                    class="axis-title"
                    text-anchor="middle"
                    transform=format!("rotate(-90 14 {cy})")
                >
                    {y_label}
                </text>
            }
            .into_view()
        };

        view! {
            <svg class="chart-svg" viewBox=format!("0 0 {w} {h}") role="img" aria-label="Metrics chart">
                {grid}
                {y_text}
                {x_text}
                <text x=((left + plot_w) / 2.0).to_string() y=(h - 8.0).to_string()
                    class="axis-title" text-anchor="middle" dy="-12">{x_label}</text>
                {y_title}
                {lines}
            </svg>
        }
        .into_view()
    };

    view! {
        <div class="chart">
            <div class="chart-legend">{legend}</div>
            <div class="chart-body">{plot}</div>
        </div>
    }
}

#[component]
pub fn ToastHost() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    view! {
        <div class="toasts" aria-live="polite">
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
