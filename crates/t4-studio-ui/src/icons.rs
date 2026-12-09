//! Lucide-style stroke icons, drawn inline so there are no font or image
//! dependencies and colours follow `currentColor`.

use leptos::*;

pub fn icon(name: &str, size: u32) -> View {
    let s = size.to_string();
    let common = format!(
        "<svg class=\"icon\" width=\"{s}\" height=\"{s}\" viewBox=\"0 0 24 24\" fill=\"none\" \
         stroke=\"currentColor\" stroke-width=\"1.6\" stroke-linecap=\"round\" \
         stroke-linejoin=\"round\""
    );
    match name {
        "dashboard" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><rect x=\"3\" y=\"3\" width=\"7\" height=\"7\" rx=\"1\"/><rect x=\"14\" y=\"3\" width=\"7\" height=\"7\" rx=\"1\"/><rect x=\"14\" y=\"14\" width=\"7\" height=\"7\" rx=\"1\"/><rect x=\"3\" y=\"14\" width=\"7\" height=\"7\" rx=\"1\"/></svg>")></span>
        }.into_view(),
        "box" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z\"/><path d=\"m3.3 7 8.7 5 8.7-5\"/><path d=\"M12 22V12\"/></svg>")></span>
        }.into_view(),
        "database" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><ellipse cx=\"12\" cy=\"5\" rx=\"9\" ry=\"3\"/><path d=\"M3 5v14a9 3 0 0 0 18 0V5\"/><path d=\"M3 12a9 3 0 0 0 18 0\"/></svg>")></span>
        }.into_view(),
        "activity" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M22 12h-4l-3 9L9 3l-3 9H2\"/></svg>")></span>
        }.into_view(),
        "flask" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M9 3h6\"/><path d=\"M10 3v6L5 19a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3L14 9V3\"/></svg>")></span>
        }.into_view(),
        "history" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8\"/><path d=\"M3 3v5h5\"/><path d=\"M12 7v5l4 2\"/></svg>")></span>
        }.into_view(),
        "gauge" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"m12 14 4-4\"/><path d=\"M3.34 19a10 10 0 1 1 17.32 0\"/></svg>")></span>
        }.into_view(),
        "cpu" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><rect x=\"4\" y=\"4\" width=\"16\" height=\"16\" rx=\"2\"/><rect x=\"9\" y=\"9\" width=\"6\" height=\"6\"/><path d=\"M9 2v2M15 2v2M9 20v2M15 20v2M2 9h2M2 15h2M20 9h2M20 15h2\"/></svg>")></span>
        }.into_view(),
        "terminal" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><polyline points=\"4 17 10 11 4 5\"/><line x1=\"12\" x2=\"20\" y1=\"19\" y2=\"19\"/></svg>")></span>
        }.into_view(),
        "sliders" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><line x1=\"4\" x2=\"4\" y1=\"21\" y2=\"14\"/><line x1=\"4\" x2=\"4\" y1=\"10\" y2=\"3\"/><line x1=\"12\" x2=\"12\" y1=\"21\" y2=\"12\"/><line x1=\"12\" x2=\"12\" y1=\"8\" y2=\"3\"/><line x1=\"20\" x2=\"20\" y1=\"21\" y2=\"16\"/><line x1=\"20\" x2=\"20\" y1=\"12\" y2=\"3\"/><line x1=\"2\" x2=\"6\" y1=\"14\" y2=\"14\"/><line x1=\"10\" x2=\"14\" y1=\"8\" y2=\"8\"/><line x1=\"18\" x2=\"22\" y1=\"16\" y2=\"16\"/></svg>")></span>
        }.into_view(),
        "search" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><circle cx=\"11\" cy=\"11\" r=\"8\"/><path d=\"m21 21-4.3-4.3\"/></svg>")></span>
        }.into_view(),
        "plus" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M5 12h14\"/><path d=\"M12 5v14\"/></svg>")></span>
        }.into_view(),
        "trash" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M3 6h18\"/><path d=\"M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6\"/><path d=\"M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2\"/></svg>")></span>
        }.into_view(),
        "refresh" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8\"/><path d=\"M21 3v5h-5\"/><path d=\"M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16\"/><path d=\"M8 16H3v5\"/></svg>")></span>
        }.into_view(),
        "play" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><polygon points=\"6 3 20 12 6 21 6 3\"/></svg>")></span>
        }.into_view(),
        "pause" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><rect x=\"6\" y=\"4\" width=\"4\" height=\"16\" rx=\"1\"/><rect x=\"14\" y=\"4\" width=\"4\" height=\"16\" rx=\"1\"/></svg>")></span>
        }.into_view(),
        "stop" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><rect x=\"5\" y=\"5\" width=\"14\" height=\"14\" rx=\"1\"/></svg>")></span>
        }.into_view(),
        "x" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M18 6 6 18\"/><path d=\"m6 6 12 12\"/></svg>")></span>
        }.into_view(),
        "check" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M20 6 9 17l-5-5\"/></svg>")></span>
        }.into_view(),
        "alert" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z\"/><path d=\"M12 9v4\"/><path d=\"M12 17h.01\"/></svg>")></span>
        }.into_view(),
        "folder" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z\"/></svg>")></span>
        }.into_view(),
        "upload" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4\"/><polyline points=\"17 8 12 3 7 8\"/><line x1=\"12\" x2=\"12\" y1=\"3\" y2=\"15\"/></svg>")></span>
        }.into_view(),
        "download" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4\"/><polyline points=\"7 10 12 15 17 10\"/><line x1=\"12\" x2=\"12\" y1=\"15\" y2=\"3\"/></svg>")></span>
        }.into_view(),
        "copy" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><rect width=\"14\" height=\"14\" x=\"8\" y=\"8\" rx=\"2\" ry=\"2\"/><path d=\"M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2\"/></svg>")></span>
        }.into_view(),
        "chevron-left" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"m15 18-6-6 6-6\"/></svg>")></span>
        }.into_view(),
        "chevron-right" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"m9 18 6-6-6-6\"/></svg>")></span>
        }.into_view(),
        "chevron-down" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"m6 9 6 6 6-6\"/></svg>")></span>
        }.into_view(),
        "panel-left" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><rect width=\"18\" height=\"18\" x=\"3\" y=\"3\" rx=\"2\"/><path d=\"M9 3v18\"/></svg>")></span>
        }.into_view(),
        "command" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M15 6v12a3 3 0 1 0 3-3H6a3 3 0 1 0 3 3V6a3 3 0 1 0-3 3h12a3 3 0 1 0-3-3\"/></svg>")></span>
        }.into_view(),
        "memory" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M6 19v-3M10 19v-3M14 19v-3M18 19v-3M8 11V9M16 11V9M12 11V9M2 15h20\"/><path d=\"M2 7a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v1.1a2 2 0 0 0 0 3.84V17a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-5.06a2 2 0 0 0 0-3.84Z\"/></svg>")></span>
        }.into_view(),
        "clock" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><circle cx=\"12\" cy=\"12\" r=\"10\"/><polyline points=\"12 6 12 12 16 14\"/></svg>")></span>
        }.into_view(),
        "info" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><circle cx=\"12\" cy=\"12\" r=\"10\"/><path d=\"M12 16v-4\"/><path d=\"M12 8h.01\"/></svg>")></span>
        }.into_view(),
        "arrow-right" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M5 12h14\"/><path d=\"m12 5 7 7-7 7\"/></svg>")></span>
        }.into_view(),
        "external" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M15 3h6v6\"/><path d=\"M10 14 21 3\"/><path d=\"M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6\"/></svg>")></span>
        }.into_view(),
        "more" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><circle cx=\"5\" cy=\"12\" r=\"1\"/><circle cx=\"12\" cy=\"12\" r=\"1\"/><circle cx=\"19\" cy=\"12\" r=\"1\"/></svg>")></span>
        }.into_view(),
        "zap" => view! {
            <span class="icon-wrap" inner_html=format!("{common}><path d=\"M13 2 3 14h9l-1 8 10-12h-9l1-8Z\"/></svg>")></span>
        }.into_view(),
        _ => view! {
            <span class="icon-wrap" inner_html=format!("{common}><circle cx=\"12\" cy=\"12\" r=\"9\"/></svg>")></span>
        }.into_view(),
    }
}

#[component]
pub fn Icon(name: &'static str, #[prop(default = 16)] size: u32) -> impl IntoView {
    icon(name, size)
}
