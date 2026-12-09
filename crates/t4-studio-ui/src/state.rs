//! UI state shared through Leptos context.

use leptos::*;
use t4_studio_api::{AppSettings, LogEvent, SystemInfo, TrainingStatus};
use wasm_bindgen::JsValue;

use crate::services::storage_set;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Page {
    #[default]
    Dashboard,
    Models,
    Datasets,
    Training,
    Experiments,
    Checkpoints,
    Evaluation,
    Devices,
    Logs,
    Settings,
}

impl Page {
    pub const ALL: [Page; 10] = [
        Page::Dashboard,
        Page::Models,
        Page::Datasets,
        Page::Training,
        Page::Experiments,
        Page::Checkpoints,
        Page::Evaluation,
        Page::Devices,
        Page::Logs,
        Page::Settings,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            Page::Dashboard => "dashboard",
            Page::Models => "models",
            Page::Datasets => "datasets",
            Page::Training => "training",
            Page::Experiments => "experiments",
            Page::Checkpoints => "checkpoints",
            Page::Evaluation => "evaluation",
            Page::Devices => "devices",
            Page::Logs => "logs",
            Page::Settings => "settings",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Page::Dashboard => "Dashboard",
            Page::Models => "Models",
            Page::Datasets => "Datasets",
            Page::Training => "Training",
            Page::Experiments => "Experiments",
            Page::Checkpoints => "Checkpoints",
            Page::Evaluation => "Evaluation",
            Page::Devices => "Devices",
            Page::Logs => "Logs",
            Page::Settings => "Settings",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Page::Dashboard => "Workspace overview, live hardware and recent activity.",
            Page::Models => "Browse, import and inspect model checkpoints.",
            Page::Datasets => "Validate JSONL/conversation data and preview samples.",
            Page::Training => "Configure a run and watch loss, throughput and hardware live.",
            Page::Experiments => "Every run, its configuration and its metrics.",
            Page::Checkpoints => "Resumable trainer state and merged exports.",
            Page::Evaluation => "Measure held-out loss and perplexity on real data.",
            Page::Devices => "CPU, memory, CUDA and per-GPU telemetry.",
            Page::Logs => "Streaming backend logs with search and severity filters.",
            Page::Settings => "Directories, defaults, appearance and logging.",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Page::Dashboard => "dashboard",
            Page::Models => "box",
            Page::Datasets => "database",
            Page::Training => "activity",
            Page::Experiments => "flask",
            Page::Checkpoints => "history",
            Page::Evaluation => "gauge",
            Page::Devices => "cpu",
            Page::Logs => "terminal",
            Page::Settings => "sliders",
        }
    }

    pub fn shortcut(self) -> &'static str {
        match self {
            Page::Dashboard => "⌘1",
            Page::Models => "⌘2",
            Page::Datasets => "⌘3",
            Page::Training => "⌘4",
            Page::Experiments => "⌘5",
            Page::Checkpoints => "⌘6",
            Page::Evaluation => "⌘7",
            Page::Devices => "⌘8",
            Page::Logs => "⌘9",
            Page::Settings => "⌘0",
        }
    }

    pub fn from_slug(slug: &str) -> Option<Page> {
        Page::ALL.into_iter().find(|p| p.slug() == slug)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Toast {
    pub id: u32,
    pub kind: ToastKind,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToastKind {
    Info,
    Success,
    Warn,
    Error,
}

impl ToastKind {
    pub fn class(self) -> &'static str {
        match self {
            ToastKind::Info => "info",
            ToastKind::Success => "success",
            ToastKind::Warn => "warn",
            ToastKind::Error => "error",
        }
    }
}

#[derive(Clone, Copy)]
pub struct AppCtx {
    pub settings: RwSignal<AppSettings>,
    pub ready: RwSignal<bool>,
    pub page: RwSignal<Page>,
    pub status: RwSignal<TrainingStatus>,
    pub system: RwSignal<Option<SystemInfo>>,
    pub logs: RwSignal<Vec<LogEvent>>,
    pub losses: RwSignal<Vec<f64>>,
    pub eval_losses: RwSignal<Vec<(usize, f64)>>,
    pub toasts: RwSignal<Vec<Toast>>,
    pub data_revision: RwSignal<u32>,
    pub command_open: RwSignal<bool>,
    pub sidebar_collapsed: RwSignal<bool>,
    pub sidebar_width: RwSignal<f64>,
    pub startup_error: RwSignal<Option<String>>,
}

impl AppCtx {
    pub fn new(settings: AppSettings) -> Self {
        let collapsed = settings.sidebar_collapsed;
        let width = settings.sidebar_width.clamp(180.0, 420.0) as f64;
        Self {
            settings: create_rw_signal(settings),
            ready: create_rw_signal(false),
            page: create_rw_signal(Page::Dashboard),
            status: create_rw_signal(TrainingStatus::default()),
            system: create_rw_signal(None),
            logs: create_rw_signal(Vec::new()),
            losses: create_rw_signal(Vec::new()),
            eval_losses: create_rw_signal(Vec::new()),
            toasts: create_rw_signal(Vec::new()),
            data_revision: create_rw_signal(0),
            command_open: create_rw_signal(false),
            sidebar_collapsed: create_rw_signal(collapsed),
            sidebar_width: create_rw_signal(width),
            startup_error: create_rw_signal(None),
        }
    }

    pub fn navigate(self, page: Page) {
        self.page.set(page);
        storage_set("t4.page", page.slug());
        let mut settings = self.settings.get_untracked();
        settings.last_page = page.slug().into();
        self.settings.set(settings.clone());
        spawn_local(async move {
            let _ = crate::api::save_settings(settings).await;
        });
    }

    pub fn toast(self, kind: ToastKind, message: impl Into<String>) {
        let id = js_sys::Date::now() as u32;
        let toast = Toast {
            id,
            kind,
            message: message.into(),
        };
        self.toasts.update(|list| {
            list.push(toast);
            if list.len() > 4 {
                list.remove(0);
            }
        });
        let toasts = self.toasts;
        set_timeout(
            move || {
                toasts.update(|list| list.retain(|t| t.id != id));
            },
            std::time::Duration::from_millis(4800),
        );
    }

    pub fn error(self, message: impl Into<String>) {
        self.toast(ToastKind::Error, message);
    }

    pub fn reload(self) {
        self.data_revision.update(|n| *n += 1);
    }

    pub fn active_run(self) -> bool {
        matches!(
            self.status.get().state.as_str(),
            "running" | "paused" | "starting"
        )
    }
}

pub fn format_bytes(n: u64) -> String {
    match n {
        0..=1023 => format!("{n} B"),
        1024..=1_048_575 => format!("{:.1} KiB", n as f64 / 1024.0),
        1_048_576..=1_073_741_823 => format!("{:.1} MiB", n as f64 / 1_048_576.0),
        _ => format!("{:.2} GiB", n as f64 / 1_073_741_824.0),
    }
}

pub fn format_opt_bytes(n: Option<u64>) -> String {
    n.map(format_bytes).unwrap_or_else(|| "—".into())
}

pub fn format_opt_percent(n: Option<f32>) -> String {
    n.map(|v| format!("{v:.0}%")).unwrap_or_else(|| "—".into())
}

pub fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "—".into();
    }
    let total = secs.round() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}h {m:02}m")
    } else if m > 0 {
        format!("{m}m {s:02}s")
    } else {
        format!("{s}s")
    }
}

pub fn format_opt_duration(secs: Option<f64>) -> String {
    secs.map(format_duration).unwrap_or_else(|| "—".into())
}

pub fn format_number(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out.chars().rev().collect()
}

pub fn format_float(v: Option<f64>, places: usize) -> String {
    v.map(|v| format!("{v:.places$}"))
        .unwrap_or_else(|| "—".into())
}

pub fn format_ms(ms: Option<u64>) -> String {
    let Some(ms) = ms else {
        return "—".into();
    };
    let date = js_sys::Date::new(&JsValue::from_f64(ms as f64));
    date.to_locale_string("en-GB", &JsValue::UNDEFINED)
        .as_string()
        .unwrap_or_else(|| format!("{ms}"))
}

pub fn state_class(state: &str) -> &'static str {
    match state {
        "running" | "starting" => "running",
        "paused" => "paused",
        "finished" => "finished",
        "stopped" => "stopped",
        "failed" => "failed",
        _ => "idle",
    }
}

pub fn state_label(state: &str) -> &'static str {
    match state {
        "running" | "starting" => "Running",
        "paused" => "Paused",
        "finished" => "Finished",
        "stopped" => "Stopped",
        "failed" => "Failed",
        _ => "Idle",
    }
}

pub fn short_path(path: &str, max: usize) -> String {
    if path.chars().count() <= max {
        return path.to_string();
    }
    let tail: String = path
        .chars()
        .rev()
        .take(max.saturating_sub(1))
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    format!("…{tail}")
}

pub fn loss_points(data: &[f64], width: f64, height: f64) -> String {
    if data.is_empty() {
        return String::new();
    }
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in data {
        if v.is_finite() {
            min = min.min(v);
            max = max.max(v);
        }
    }
    if !min.is_finite() || !max.is_finite() {
        return String::new();
    }
    let span = (max - min).max(1e-6);
    let pad = 2.0;
    let w = (width - pad * 2.0).max(1.0);
    let h = (height - pad * 2.0).max(1.0);
    let n = data.len();
    data.iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, v)| {
            let x = pad
                + if n <= 1 {
                    0.0
                } else {
                    i as f64 / (n - 1) as f64 * w
                };
            let y = pad + (1.0 - (v - min) / span) * h;
            format!("{x:.1},{y:.1}")
        })
        .collect::<Vec<_>>()
        .join(" ")
}
