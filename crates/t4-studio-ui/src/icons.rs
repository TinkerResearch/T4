//! Inline stroke icons. No icon font, no image dependency; colours follow
//! `currentColor`.

use leptos::*;

macro_rules! glyph {
    ($common:expr, $body:expr) => {
        view! { <span class="icon-wrap" inner_html=format!("{}{}", $common, $body)></span> }
            .into_view()
    };
}

pub fn icon(name: &str, size: u32) -> View {
    let s = size.to_string();
    let common = format!(
        "<svg class=\"icon\" width=\"{s}\" height=\"{s}\" viewBox=\"0 0 24 24\" fill=\"none\" \
         stroke=\"currentColor\" stroke-width=\"1.6\" stroke-linecap=\"round\" \
         stroke-linejoin=\"round\""
    );
    match name {
        "overview" | "dashboard" => glyph!(common, "><rect x=\"3\" y=\"3\" width=\"7\" height=\"7\" rx=\"1\"/><rect x=\"14\" y=\"3\" width=\"7\" height=\"7\" rx=\"1\"/><rect x=\"14\" y=\"14\" width=\"7\" height=\"7\" rx=\"1\"/><rect x=\"3\" y=\"14\" width=\"7\" height=\"7\" rx=\"1\"/></svg>"),
        "box" => glyph!(common, "><path d=\"M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z\"/><path d=\"m3.3 7 8.7 5 8.7-5\"/><path d=\"M12 22V12\"/></svg>"),
        "database" => glyph!(common, "><ellipse cx=\"12\" cy=\"5\" rx=\"9\" ry=\"3\"/><path d=\"M3 5v14a9 3 0 0 0 18 0V5\"/><path d=\"M3 12a9 3 0 0 0 18 0\"/></svg>"),
        "activity" => glyph!(common, "><path d=\"M22 12h-4l-3 9L9 3l-3 9H2\"/></svg>"),
        "flask" => glyph!(common, "><path d=\"M9 3h6\"/><path d=\"M10 3v6L5 19a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3L14 9V3\"/></svg>"),
        "history" => glyph!(common, "><path d=\"M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8\"/><path d=\"M3 3v5h5\"/><path d=\"M12 7v5l4 2\"/></svg>"),
        "gauge" => glyph!(common, "><path d=\"m12 14 4-4\"/><path d=\"M3.34 19a10 10 0 1 1 17.32 0\"/></svg>"),
        "cpu" => glyph!(common, "><rect x=\"4\" y=\"4\" width=\"16\" height=\"16\" rx=\"2\"/><rect x=\"9\" y=\"9\" width=\"6\" height=\"6\"/><path d=\"M9 2v2M15 2v2M9 20v2M15 20v2M2 9h2M2 15h2M20 9h2M20 15h2\"/></svg>"),
        "terminal" => glyph!(common, "><polyline points=\"4 17 10 11 4 5\"/><line x1=\"12\" x2=\"20\" y1=\"19\" y2=\"19\"/></svg>"),
        "sliders" => glyph!(common, "><line x1=\"4\" x2=\"4\" y1=\"21\" y2=\"14\"/><line x1=\"4\" x2=\"4\" y1=\"10\" y2=\"3\"/><line x1=\"12\" x2=\"12\" y1=\"21\" y2=\"12\"/><line x1=\"12\" x2=\"12\" y1=\"8\" y2=\"3\"/><line x1=\"20\" x2=\"20\" y1=\"21\" y2=\"16\"/><line x1=\"20\" x2=\"20\" y1=\"12\" y2=\"3\"/><line x1=\"2\" x2=\"6\" y1=\"14\" y2=\"14\"/><line x1=\"10\" x2=\"14\" y1=\"8\" y2=\"8\"/><line x1=\"18\" x2=\"22\" y1=\"16\" y2=\"16\"/></svg>"),
        "search" => glyph!(common, "><circle cx=\"11\" cy=\"11\" r=\"8\"/><path d=\"m21 21-4.3-4.3\"/></svg>"),
        "plus" => glyph!(common, "><path d=\"M5 12h14\"/><path d=\"M12 5v14\"/></svg>"),
        "minus" => glyph!(common, "><path d=\"M5 12h14\"/></svg>"),
        "trash" => glyph!(common, "><path d=\"M3 6h18\"/><path d=\"M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6\"/><path d=\"M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2\"/></svg>"),
        "refresh" => glyph!(common, "><path d=\"M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8\"/><path d=\"M21 3v5h-5\"/><path d=\"M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16\"/><path d=\"M8 16H3v5\"/></svg>"),
        "play" => glyph!(common, "><polygon points=\"6 3 20 12 6 21 6 3\"/></svg>"),
        "pause" => glyph!(common, "><rect x=\"6\" y=\"4\" width=\"4\" height=\"16\" rx=\"1\"/><rect x=\"14\" y=\"4\" width=\"4\" height=\"16\" rx=\"1\"/></svg>"),
        "stop" => glyph!(common, "><rect x=\"5\" y=\"5\" width=\"14\" height=\"14\" rx=\"1\"/></svg>"),
        "x" => glyph!(common, "><path d=\"M18 6 6 18\"/><path d=\"m6 6 12 12\"/></svg>"),
        "check" => glyph!(common, "><path d=\"M20 6 9 17l-5-5\"/></svg>"),
        "alert" => glyph!(common, "><path d=\"m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z\"/><path d=\"M12 9v4\"/><path d=\"M12 17h.01\"/></svg>"),
        "folder" => glyph!(common, "><path d=\"M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z\"/></svg>"),
        "file" => glyph!(common, "><path d=\"M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z\"/><path d=\"M14 2v6h6\"/><path d=\"M8 13h8M8 17h6\"/></svg>"),
        "upload" => glyph!(common, "><path d=\"M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4\"/><polyline points=\"17 8 12 3 7 8\"/><line x1=\"12\" x2=\"12\" y1=\"3\" y2=\"15\"/></svg>"),
        "download" => glyph!(common, "><path d=\"M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4\"/><polyline points=\"7 10 12 15 17 10\"/><line x1=\"12\" x2=\"12\" y1=\"15\" y2=\"3\"/></svg>"),
        "copy" => glyph!(common, "><rect width=\"14\" height=\"14\" x=\"8\" y=\"8\" rx=\"2\" ry=\"2\"/><path d=\"M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2\"/></svg>"),
        "chevron-left" => glyph!(common, "><path d=\"m15 18-6-6 6-6\"/></svg>"),
        "chevron-right" => glyph!(common, "><path d=\"m9 18 6-6-6-6\"/></svg>"),
        "chevron-down" => glyph!(common, "><path d=\"m6 9 6 6 6-6\"/></svg>"),
        "chevron-up" => glyph!(common, "><path d=\"m18 15-6-6-6 6\"/></svg>"),
        "chevrons" => glyph!(common, "><path d=\"m7 15 5 5 5-5\"/><path d=\"m7 9 5-5 5 5\"/></svg>"),
        "panel-left" => glyph!(common, "><rect width=\"18\" height=\"18\" x=\"3\" y=\"3\" rx=\"2\"/><path d=\"M9 3v18\"/></svg>"),
        "command" => glyph!(common, "><path d=\"M15 6v12a3 3 0 1 0 3-3H6a3 3 0 1 0 3 3V6a3 3 0 1 0-3 3h12a3 3 0 1 0-3-3\"/></svg>"),
        "memory" => glyph!(common, "><path d=\"M6 19v-3M10 19v-3M14 19v-3M18 19v-3M8 11V9M16 11V9M12 11V9M2 15h20\"/><path d=\"M2 7a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v1.1a2 2 0 0 0 0 3.84V17a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-5.06a2 2 0 0 0 0-3.84Z\"/></svg>"),
        "clock" => glyph!(common, "><circle cx=\"12\" cy=\"12\" r=\"10\"/><polyline points=\"12 6 12 12 16 14\"/></svg>"),
        "info" => glyph!(common, "><circle cx=\"12\" cy=\"12\" r=\"10\"/><path d=\"M12 16v-4\"/><path d=\"M12 8h.01\"/></svg>"),
        "arrow-right" => glyph!(common, "><path d=\"M5 12h14\"/><path d=\"m12 5 7 7-7 7\"/></svg>"),
        "arrow-left" => glyph!(common, "><path d=\"M19 12H5\"/><path d=\"m12 19-7-7 7-7\"/></svg>"),
        "arrow-up" => glyph!(common, "><path d=\"m5 12 7-7 7 7\"/><path d=\"M12 19V5\"/></svg>"),
        "arrow-down" => glyph!(common, "><path d=\"M12 5v14\"/><path d=\"m19 12-7 7-7-7\"/></svg>"),
        "external" => glyph!(common, "><path d=\"M15 3h6v6\"/><path d=\"M10 14 21 3\"/><path d=\"M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6\"/></svg>"),
        "more" => glyph!(common, "><circle cx=\"5\" cy=\"12\" r=\"1\"/><circle cx=\"12\" cy=\"12\" r=\"1\"/><circle cx=\"19\" cy=\"12\" r=\"1\"/></svg>"),
        "zap" => glyph!(common, "><path d=\"M13 2 3 14h9l-1 8 10-12h-9l1-8Z\"/></svg>"),
        "filter" => glyph!(common, "><polygon points=\"22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3\"/></svg>"),
        "eye" => glyph!(common, "><path d=\"M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z\"/><circle cx=\"12\" cy=\"12\" r=\"3\"/></svg>"),
        "layers" => glyph!(common, "><path d=\"m12 2 9 5-9 5-9-5 9-5Z\"/><path d=\"m3 12 9 5 9-5\"/><path d=\"m3 17 9 5 9-5\"/></svg>"),
        "compare" => glyph!(common, "><path d=\"M12 3v18\"/><path d=\"M5 8 2 11l3 3\"/><path d=\"M19 8l3 3-3 3\"/><path d=\"M2 11h7M15 11h7\"/></svg>"),
        "sun" => glyph!(common, "><circle cx=\"12\" cy=\"12\" r=\"4\"/><path d=\"M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4\"/></svg>"),
        "moon" => glyph!(common, "><path d=\"M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z\"/></svg>"),
        "keyboard" => glyph!(common, "><rect x=\"2\" y=\"5\" width=\"20\" height=\"14\" rx=\"2\"/><path d=\"M6 9h.01M10 9h.01M14 9h.01M18 9h.01M6 13h.01M10 13h.01M14 13h.01M18 13h.01M7 17h10\"/></svg>"),
        "link" => glyph!(common, "><path d=\"M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71\"/><path d=\"M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71\"/></svg>"),
        "table" => glyph!(common, "><rect x=\"3\" y=\"3\" width=\"18\" height=\"18\" rx=\"2\"/><path d=\"M3 9h18M3 15h18M9 3v18\"/></svg>"),
        "maximize" => glyph!(common, "><path d=\"M8 3H5a2 2 0 0 0-2 2v3M16 3h3a2 2 0 0 1 2 2v3M8 21H5a2 2 0 0 1-2-2v-3M16 21h3a2 2 0 0 0 2-2v-3\"/></svg>"),
        "power" => glyph!(common, "><path d=\"M12 2v10\"/><path d=\"M18.4 6.6a9 9 0 1 1-12.8 0\"/></svg>"),
        "lock" => glyph!(common, "><rect x=\"3\" y=\"11\" width=\"18\" height=\"11\" rx=\"2\"/><path d=\"M7 11V7a5 5 0 0 1 10 0v4\"/></svg>"),
        _ => glyph!(common, "><circle cx=\"12\" cy=\"12\" r=\"9\"/></svg>"),
    }
}

#[component]
pub fn Icon(name: &'static str, #[prop(default = 16)] size: u32) -> impl IntoView {
    icon(name, size)
}
