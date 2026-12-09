//! Application shell: grouped sidebar, contextual top bar, status bar and the
//! global command palette.

use leptos::*;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::spawn_local;

use crate::api;
use crate::components::{Icon, Logo, StatePill, ToastHost};
use crate::pages::PageView;
use crate::state::{format_bytes, format_duration, state_label, AppCtx, NavGroup, Page};

fn save_ui(ctx: AppCtx) {
    let mut settings = ctx.settings.get_untracked();
    settings.sidebar_collapsed = ctx.sidebar_collapsed.get_untracked();
    settings.sidebar_width = ctx.sidebar_width.get_untracked() as f32;
    ctx.settings.set(settings.clone());
    spawn_local(async move {
        let _ = api::save_settings(settings).await;
    });
}

#[component]
pub fn AppShell() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let resizing = create_rw_signal(false);
    let start_x = create_rw_signal(0.0);
    let start_w = create_rw_signal(232.0);

    if let Some(window) = web_sys::window() {
        let handler =
            Closure::<dyn FnMut(web_sys::KeyboardEvent)>::new(move |ev: web_sys::KeyboardEvent| {
                let meta = ev.meta_key() || ev.ctrl_key();
                let key = ev.key();
                if meta && key.eq_ignore_ascii_case("k") {
                    ev.prevent_default();
                    ctx.command_open.update(|v| *v = !*v);
                    return;
                }
                if meta && key.eq_ignore_ascii_case("b") {
                    ev.prevent_default();
                    ctx.sidebar_collapsed.update(|v| *v = !*v);
                    save_ui(ctx);
                    return;
                }
                if meta {
                    if let Some(page) = Page::ALL
                        .into_iter()
                        .find(|p| p.shortcut() == Some(key.as_str()))
                    {
                        ev.prevent_default();
                        ctx.navigate(page);
                    }
                }
                if key == "Escape" {
                    ctx.command_open.set(false);
                }
            });
        let _ =
            window.add_event_listener_with_callback("keydown", handler.as_ref().unchecked_ref());
        handler.forget();
    }

    let on_move = move |ev: web_sys::PointerEvent| {
        if resizing.get_untracked() {
            let delta = ev.client_x() as f64 - start_x.get_untracked();
            let width = (start_w.get_untracked() + delta).clamp(190.0, 420.0);
            ctx.sidebar_width.set(width);
        }
    };
    let on_up = move |_| {
        if resizing.get_untracked() {
            resizing.set(false);
            save_ui(ctx);
        }
    };

    view! {
        <div class="app" on:pointermove=on_move on:pointerup=on_up>
            <Sidebar resizing=resizing start_x=start_x start_w=start_w />
            <div class="main">
                <Topbar />
                <main class="content">
                    {move || {
                        if ctx.ready.get() {
                            view! { <PageView /> }.into_view()
                        } else {
                            view! {
                                <div class="boot">
                                    <Logo width=52 />
                                    <div class="boot-text">"Starting the T4 engine…"</div>
                                </div>
                            }
                                .into_view()
                        }
                    }}
                </main>
                <StatusBar />
            </div>
            <CommandPalette />
            <ToastHost />
        </div>
    }
}

#[component]
fn Sidebar(
    resizing: RwSignal<bool>,
    start_x: RwSignal<f64>,
    start_w: RwSignal<f64>,
) -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let width = move || {
        if ctx.sidebar_collapsed.get() {
            62.0
        } else {
            ctx.sidebar_width.get()
        }
    };
    let group_block = move |group: NavGroup| {
        let collapsed = ctx.sidebar_collapsed.get();
        view! {
            <div class="nav-group">
                <div class="nav-group-label" class:hide=collapsed>
                    {group.label()}
                </div>
                <For
                    each=move || Page::ALL.into_iter().filter(move |p| p.group() == group)
                    key=|p| p.slug()
                    let:page
                >
                    <button
                        class="nav-item"
                        class:active=move || ctx.page.get() == page
                        aria-label=page.title()
                        data-tip=move || {
                            if ctx.sidebar_collapsed.get() {
                                page.title().to_string()
                            } else {
                                String::new()
                            }
                        }
                        aria-current=move || (ctx.page.get() == page).to_string()
                        on:click=move |_| ctx.navigate(page)
                    >
                        <span class="nav-icon"><Icon name=page.icon() size=16 /></span>
                        <span class="nav-label" class:hide=move || ctx.sidebar_collapsed.get()>
                            {page.title()}
                        </span>
                    </button>
                </For>
            </div>
        }
    };

    view! {
        <aside
            class="sidebar"
            class:collapsed=move || ctx.sidebar_collapsed.get()
            style=move || format!("width:{:.0}px", width())
        >
            <div class="brand">
                <div class="brand-logo"><Logo width=27 /></div>
                <div class="brand-text" class:hide=move || ctx.sidebar_collapsed.get()>
                    <strong>"T4 Studio"</strong>
                    <span>"Machine learning workspace"</span>
                </div>
            </div>
            <nav class="nav" aria-label="Primary">
                {NavGroup::ALL.into_iter().map(group_block).collect_view()}
            </nav>
            <div class="sidebar-foot">
                <div class="side-status" class:hide=move || ctx.sidebar_collapsed.get()>
                    <span class=move || format!("dot {}", if ctx.system.get().map(|s| s.cuda_available).unwrap_or(false) { "ok" } else { "" })></span>
                    <span class="side-status-text">
                        {move || {
                            ctx.system
                                .get()
                                .map(|s| {
                                    if s.cuda_available {
                                        s.devices
                                            .first()
                                            .map(|g| g.name.clone())
                                            .unwrap_or_else(|| "CUDA".into())
                                    } else {
                                        "CPU reference".into()
                                    }
                                })
                                .unwrap_or_else(|| "Connecting…".into())
                        }}
                    </span>
                    <span class="side-version">{format!("v{}", env!("CARGO_PKG_VERSION"))}</span>
                </div>
                <button
                    class="icon-btn side-collapse"
                    title="Toggle sidebar (Ctrl/Cmd+B)"
                    aria-label="Toggle sidebar"
                    on:click=move |_| {
                        ctx.sidebar_collapsed.update(|v| *v = !*v);
                        save_ui(ctx);
                    }
                >
                    <Icon name="panel-left" size=15 />
                </button>
            </div>
            <div
                class="resizer"
                class:hide=move || ctx.sidebar_collapsed.get()
                on:pointerdown=move |ev: web_sys::PointerEvent| {
                    ev.prevent_default();
                    resizing.set(true);
                    start_x.set(ev.client_x() as f64);
                    start_w.set(ctx.sidebar_width.get_untracked());
                }
            ></div>
        </aside>
    }
}

#[component]
fn Topbar() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    view! {
        <header class="topbar">
            <div class="crumbs" aria-label="Breadcrumb">
                <span class="crumb-root">{move || ctx.page.get().group().label()}</span>
                <span class="crumb-sep">"/"</span>
                <span class="crumb-current">{move || ctx.page.get().title()}</span>
            </div>
            <div class="topbar-actions">
                <button
                    class="search-trigger"
                    title="Search pages and actions"
                    on:click=move |_| ctx.command_open.set(true)
                >
                    <Icon name="search" size=14 />
                    <span>"Search"</span>
                    <kbd>"Ctrl K"</kbd>
                </button>
                <button
                    class="icon-btn"
                    title="Refresh page data"
                    aria-label="Refresh page data"
                    on:click=move |_| ctx.reload()
                >
                    <Icon name="refresh" size=15 />
                </button>
                <div class="topbar-run">
                    <StatePill state=Signal::derive(move || ctx.status.get().state) />
                </div>
            </div>
        </header>
    }
}

#[component]
fn StatusBar() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let system = move || ctx.system.get();
    let gpu = move || system().and_then(|s| s.devices.first().cloned());
    view! {
        <footer class="statusbar">
            <div class="status-left">
                <span class="status-item">
                    <span class="dot ok"></span>
                    "Engine online"
                </span>
                <span class="status-item">{format!("v{}", env!("CARGO_PKG_VERSION"))}</span>
                <span class="status-item">
                    {move || {
                        let s = system();
                        match s {
                            Some(s) if s.cuda_available => "CUDA detected".to_string(),
                            Some(_) => "CPU trainer".to_string(),
                            None => "Connecting".to_string(),
                        }
                    }}
                </span>
                <span class="status-item status-gpu">
                    {move || {
                        gpu()
                            .map(|g| {
                                let used = g.used_memory.map(format_bytes).unwrap_or_else(|| "—".into());
                                format!("{} · {} / {}", g.name, used, format_bytes(g.total_memory))
                            })
                            .unwrap_or_else(|| "No CUDA device".into())
                    }}
                </span>
            </div>
            <div class="status-right">
                <span class="status-item">
                    {move || {
                        let st = ctx.status.get();
                        if st.state == "idle" {
                            "No active run".to_string()
                        } else {
                            format!("{} · step {}/{}", state_label(&st.state), st.step, st.total_steps)
                        }
                    }}
                </span>
                <span class="status-item">
                    <Icon name="clock" size=11 />
                    {move || {
                        let st = ctx.status.get();
                        if st.state == "idle" {
                            "—".to_string()
                        } else {
                            format_duration(st.elapsed_secs)
                        }
                    }}
                </span>
            </div>
        </footer>
    }
}

#[component]
fn CommandPalette() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    let query = create_rw_signal(String::new());
    let input_ref = create_node_ref::<html::Input>();

    create_effect(move |_| {
        if ctx.command_open.get() {
            query.set(String::new());
            if let Some(el) = input_ref.get() {
                let _ = el.focus();
            }
        }
    });

    let pages = move || {
        let q = query.get().to_lowercase();
        Page::ALL
            .into_iter()
            .filter(|p| {
                q.is_empty()
                    || p.title().to_lowercase().contains(&q)
                    || p.description().to_lowercase().contains(&q)
                    || p.group().label().to_lowercase().contains(&q)
            })
            .collect::<Vec<_>>()
    };
    let actions = move || {
        let q = query.get().to_lowercase();
        let all = [
            ("demo", "Create demo workspace", "zap"),
            ("refresh", "Refresh workspace data", "refresh"),
            ("toggle", "Toggle the sidebar", "panel-left"),
        ];
        all.into_iter()
            .filter(|(_, label, _)| q.is_empty() || label.to_lowercase().contains(&q))
            .collect::<Vec<_>>()
    };
    let choose = move |page: Page| {
        ctx.navigate(page);
        ctx.command_open.set(false);
    };
    let run_action = move |action: &'static str| {
        ctx.command_open.set(false);
        match action {
            "demo" => {
                spawn_local(async move {
                    match api::create_demo_workspace().await {
                        Ok(model) => {
                            ctx.toast(
                                crate::state::ToastKind::Success,
                                format!("Demo workspace ready: {}", model.name),
                            );
                            ctx.reload();
                        }
                        Err(e) => ctx.error(e),
                    }
                });
            }
            "refresh" => ctx.reload(),
            "toggle" => {
                ctx.sidebar_collapsed.update(|v| *v = !*v);
                save_ui(ctx);
            }
            _ => {}
        }
    };

    view! {
        <Show when=move || ctx.command_open.get()>
            <div class="modal-backdrop" on:click=move |_| ctx.command_open.set(false)>
                <div class="palette" on:click=|ev| ev.stop_propagation()>
                    <div class="palette-input">
                        <Icon name="search" size=16 />
                        <input
                            node_ref=input_ref
                            class="input bare"
                            placeholder="Search pages and actions…"
                            prop:value=move || query.get()
                            on:input=move |ev| query.set(event_target_value(&ev))
                            on:keydown=move |ev: web_sys::KeyboardEvent| {
                                match ev.key().as_str() {
                                    "Escape" => ctx.command_open.set(false),
                                    "Enter" => {
                                        if let Some(page) = pages().first().copied() {
                                            choose(page);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        />
                        <kbd>"ESC"</kbd>
                    </div>
                    <div class="palette-list">
                        <div class="palette-section">"Pages"</div>
                        <For each=pages key=|p| p.slug() let:page>
                            <button class="palette-item" on:click=move |_| choose(page)>
                                <Icon name=page.icon() size=16 />
                                <span class="palette-item-main">
                                    <span class="palette-item-title">{page.title()}</span>
                                    <span class="palette-item-desc">{page.description()}</span>
                                </span>
                                <span class="palette-item-group">{page.group().label()}</span>
                                {page.shortcut().map(|k| view! { <kbd>{format!("Ctrl {k}")}</kbd> })}
                            </button>
                        </For>
                        <Show when=move || !actions().is_empty()>
                            <div class="palette-section">"Actions"</div>
                            <For each=actions key=|a| a.0 let:action>
                                <button class="palette-item" on:click=move |_| run_action(action.0)>
                                    <Icon name=action.2 size=16 />
                                    <span class="palette-item-main">
                                        <span class="palette-item-title">{action.1}</span>
                                    </span>
                                </button>
                            </For>
                        </Show>
                    </div>
                </div>
            </div>
        </Show>
    }
}
