//! T4 Studio frontend — Leptos (Rust → WebAssembly). There is no handwritten
//! JavaScript or TypeScript; Trunk only emits the wasm-bindgen loader.

mod api;
mod components;
mod icons;
mod layouts;
mod pages;
mod services;
mod state;

use leptos::*;
use t4_studio_api::{AppSettings, LogQuery, ProgressEvent, TrainingStatus};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::spawn_local;

use crate::layouts::AppShell;
use crate::state::{AppCtx, Page, ToastKind};

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
    mount_to_body(Root);
}

#[component]
fn Root() -> impl IntoView {
    let ctx = AppCtx::new(AppSettings::default());
    provide_context(ctx);
    bootstrap(ctx);
    view! { <AppShell /> }
}

fn apply_theme(theme: &str) {
    if let Some(root) = web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.document_element())
    {
        let _ = root.set_attribute("data-theme", theme);
    }
}

fn bootstrap(ctx: AppCtx) {
    spawn_local(async move {
        match api::get_settings().await {
            Ok(settings) => {
                apply_theme(&settings.theme);
                ctx.sidebar_collapsed.set(settings.sidebar_collapsed);
                ctx.sidebar_width
                    .set(settings.sidebar_width.clamp(190.0, 420.0) as f64);
                let last_page =
                    services::storage_get("t4.page").unwrap_or_else(|| settings.last_page.clone());
                if let Some(page) = Page::from_slug(&last_page) {
                    ctx.page.set(page);
                }
                ctx.settings.set(settings);
            }
            Err(e) => {
                ctx.startup_error.set(Some(e.clone()));
                ctx.error(e);
            }
        }
        if let Ok(status) = api::get_training_status().await {
            ctx.status.set(status);
        }
        if let Ok(info) = api::get_devices().await {
            ctx.system.set(Some(info));
        }
        if let Ok(logs) = api::get_logs(LogQuery {
            limit: 800,
            level: "debug".into(),
            search: String::new(),
        })
        .await
        {
            ctx.logs.set(logs);
        }
        ctx.ready.set(true);

        services::listen::<t4_studio_api::LogEvent>("t4://log", move |line| {
            ctx.logs.update(|logs| {
                logs.push(line);
                if logs.len() > 4000 {
                    logs.drain(0..1000);
                }
            });
        });
        services::listen::<TrainingStatus>("t4://training-status", move |status| {
            ctx.status.set(status);
        });
        services::listen::<ProgressEvent>("t4://training-progress", move |event| {
            let previous = ctx.status.get_untracked().experiment_id;
            if previous != event.status.experiment_id {
                ctx.losses.set(Vec::new());
                ctx.eval_losses.set(Vec::new());
            }
            ctx.status.set(event.status.clone());
            ctx.losses.update(|losses| {
                losses.push((event.micro_step, event.loss));
                if losses.len() > 4000 {
                    losses.drain(0..1000);
                }
            });
            if let Some(eval) = event.status.eval_loss {
                let step = event.micro_step;
                ctx.eval_losses.update(|values| {
                    if values.last().map(|(s, _)| *s) != Some(step) {
                        values.push((step, eval));
                        if values.len() > 2000 {
                            values.drain(0..500);
                        }
                    }
                });
            }
        });
        for event in [
            "t4://models-changed",
            "t4://datasets-changed",
            "t4://experiments-changed",
            "t4://checkpoints-changed",
            "t4://evaluations-changed",
        ] {
            services::listen::<serde_json::Value>(event, move |_| ctx.reload());
        }
        services::listen::<serde_json::Value>("t4://settings-changed", move |_| {
            spawn_local(async move {
                if let Ok(settings) = api::get_settings().await {
                    apply_theme(&settings.theme);
                    ctx.sidebar_collapsed.set(settings.sidebar_collapsed);
                    ctx.sidebar_width
                        .set(settings.sidebar_width.clamp(190.0, 420.0) as f64);
                    ctx.settings.set(settings);
                }
            });
        });

        // Status polling is only needed while a run is active; live loss and
        // logs arrive as Tauri events.
        spawn_local(async move {
            loop {
                gloo_timers::future::TimeoutFuture::new(1500).await;
                if ctx.active_run() {
                    if let Ok(status) = api::get_training_status().await {
                        ctx.status.set(status);
                    }
                }
            }
        });

        if ctx.startup_error.get_untracked().is_some() {
            ctx.toast(
                ToastKind::Warn,
                "Running in browser preview without the Tauri backend",
            );
        }
    });
}
