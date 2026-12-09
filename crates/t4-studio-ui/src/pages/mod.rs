//! Page components, one module per navigation destination.

pub mod about;
pub mod checkpoints;
pub mod datasets;
pub mod devices;
pub mod evaluation;
pub mod experiments;
pub mod logs;
pub mod models;
pub mod overview;
pub mod settings;
pub mod training;

use leptos::*;

use crate::state::{AppCtx, Page};

#[component]
pub fn PageView() -> impl IntoView {
    let ctx = expect_context::<AppCtx>();
    view! {
        {move || match ctx.page.get() {
            Page::Overview => view! { <overview::OverviewPage /> }.into_view(),
            Page::Models => view! { <models::ModelsPage /> }.into_view(),
            Page::Datasets => view! { <datasets::DatasetsPage /> }.into_view(),
            Page::Training => view! { <training::TrainingPage /> }.into_view(),
            Page::Experiments => view! { <experiments::ExperimentsPage /> }.into_view(),
            Page::Evaluation => view! { <evaluation::EvaluationPage /> }.into_view(),
            Page::Checkpoints => view! { <checkpoints::CheckpointsPage /> }.into_view(),
            Page::Devices => view! { <devices::DevicesPage /> }.into_view(),
            Page::Logs => view! { <logs::LogsPage /> }.into_view(),
            Page::Settings => view! { <settings::SettingsPage /> }.into_view(),
            Page::About => view! { <about::AboutPage /> }.into_view(),
        }}
    }
}

#[component]
pub fn PageHeader(page: Page, #[prop(optional)] actions: Option<View>) -> impl IntoView {
    view! {
        <div class="page-head">
            <div class="page-head-text">
                <h1 class="page-title">{page.title()}</h1>
                <p class="page-desc">{page.description()}</p>
            </div>
            {actions.map(|a| view! { <div class="page-actions">{a}</div> })}
        </div>
    }
}
