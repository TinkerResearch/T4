//! Application state shared through Leptos context.

use leptos::*;
use t4_studio_api::{AppSettings, LogEvent, SystemInfo, TrainingStatus};
use wasm_bindgen::JsValue;

use crate::services::storage_set;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavGroup {
    Workspace,
    Tools,
    Application,
}

impl NavGroup {
    pub const ALL: [NavGroup; 3] = [NavGroup::Workspace, NavGroup::Tools, NavGroup::Application];

    pub fn label(self) -> &'static str {
        match self {
            NavGroup::Workspace => "Workspace",
            NavGroup::Tools => "Tools",
            NavGroup::Application => "Application",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Page {
    #[default]
    Overview,
    Models,
    Datasets,
    Training,
    Experiments,
    Evaluation,
    Checkpoints,
    Devices,
    Logs,
    Settings,
    About,
}

impl Page {
    pub const ALL: [Page; 11] = [
        Page::Overview,
        Page::Models,
        Page::Datasets,
        Page::Training,
        Page::Experiments,
        Page::Evaluation,
        Page::Checkpoints,
        Page::Devices,
        Page::Logs,
        Page::Settings,
        Page::About,
    ];

    pub fn group(self) -> NavGroup {
        match self {
            Page::Overview | Page::Models | Page::Datasets | Page::Training | Page::Experiments => {
                NavGroup::Workspace
            }
            Page::Evaluation | Page::Checkpoints | Page::Devices | Page::Logs => NavGroup::Tools,
            Page::Settings | Page::About => NavGroup::Application,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Page::Overview => "overview",
            Page::Models => "models",
            Page::Datasets => "datasets",
            Page::Training => "training",
            Page::Experiments => "experiments",
            Page::Evaluation => "evaluation",
            Page::Checkpoints => "checkpoints",
            Page::Devices => "devices",
            Page::Logs => "logs",
            Page::Settings => "settings",
            Page::About => "about",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Page::Overview => "Overview",
            Page::Models => "Models",
            Page::Datasets => "Datasets",
            Page::Training => "Training",
            Page::Experiments => "Experiments",
            Page::Evaluation => "Evaluation",
            Page::Checkpoints => "Checkpoints",
            Page::Devices => "Device Monitor",
            Page::Logs => "Logs",
            Page::Settings => "Settings",
            Page::About => "About T4",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Page::Overview => "Workspace state, the active run and the engine's live telemetry.",
            Page::Models => {
                "Local checkpoints with real configuration, tokenizer and adapter metadata."
            }
            Page::Datasets => {
                "Validate JSONL or conversation data and inspect the exact training records."
            }
            Page::Training => {
                "Configure a run and monitor loss, throughput and hardware while it trains."
            }
            Page::Experiments => "Every recorded run, its configuration, metrics and artifacts.",
            Page::Evaluation => {
                "Held-out cross-entropy and perplexity measured with the training tokenizer."
            }
            Page::Checkpoints => "Resumable trainer state and merged model exports.",
            Page::Devices => "CPU, system memory, CUDA availability and per-GPU telemetry.",
            Page::Logs => "The backend log stream with severity filters and search.",
            Page::Settings => "Appearance, storage, training defaults and logging.",
            Page::About => "Version, engine capabilities and the runtime behind this window.",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Page::Overview => "overview",
            Page::Models => "box",
            Page::Datasets => "database",
            Page::Training => "activity",
            Page::Experiments => "flask",
            Page::Evaluation => "gauge",
            Page::Checkpoints => "history",
            Page::Devices => "cpu",
            Page::Logs => "terminal",
            Page::Settings => "sliders",
            Page::About => "info",
        }
    }

    pub fn shortcut(self) -> Option<&'static str> {
        match self {
            Page::Overview => Some("1"),
            Page::Models => Some("2"),
            Page::Datasets => Some("3"),
            Page::Training => Some("4"),
            Page::Experiments => Some("5"),
            Page::Evaluation => Some("6"),
            Page::Checkpoints => Some("7"),
            Page::Devices => Some("8"),
            Page::Logs => Some("9"),
            Page::Settings => Some("0"),
            Page::About => None,
        }
    }

    pub fn from_slug(slug: &str) -> Option<Page> {
        if slug == "dashboard" {
            return Some(Page::Overview);
        }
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
    pub losses: RwSignal<Vec<(usize, f64)>>,
    pub eval_losses: RwSignal<Vec<(usize, f64)>>,
    pub toasts: RwSignal<Vec<Toast>>,
    pub data_revision: RwSignal<u32>,
    pub command_open: RwSignal<bool>,
    pub sidebar_collapsed: RwSignal<bool>,
    pub sidebar_width: RwSignal<f64>,
    pub startup_error: RwSignal<Option<String>>,
    pub pending_model: RwSignal<Option<String>>,
    pub pending_dataset: RwSignal<Option<String>>,
    pub pending_eval_model: RwSignal<Option<String>>,
    pub pending_eval_dataset: RwSignal<Option<String>>,
    pub pending_experiment: RwSignal<Option<String>>,
    pub pending_checkpoint: RwSignal<Option<String>>,
}

impl AppCtx {
    pub fn new(settings: AppSettings) -> Self {
        let collapsed = settings.sidebar_collapsed;
        let width = settings.sidebar_width.clamp(180.0, 420.0) as f64;
        Self {
            settings: create_rw_signal(settings),
            ready: create_rw_signal(false),
            page: create_rw_signal(Page::Overview),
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
            pending_model: create_rw_signal(None),
            pending_dataset: create_rw_signal(None),
            pending_eval_model: create_rw_signal(None),
            pending_eval_dataset: create_rw_signal(None),
            pending_experiment: create_rw_signal(None),
            pending_checkpoint: create_rw_signal(None),
        }
    }

    pub fn navigate(self, page: Page) {
        self.page.set(page);
        storage_set("t4.page", page.slug());
    }

    pub fn train_with_model(self, path: String) {
        self.pending_model.set(Some(path));
        self.navigate(Page::Training);
    }

    pub fn train_with_dataset(self, path: String) {
        self.pending_dataset.set(Some(path));
        self.navigate(Page::Training);
    }

    pub fn evaluate_with_model(self, path: String) {
        self.pending_eval_model.set(Some(path));
        self.navigate(Page::Evaluation);
    }

    pub fn evaluate_with_dataset(self, path: String) {
        self.pending_eval_dataset.set(Some(path));
        self.navigate(Page::Evaluation);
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
        1_073_741_824..=1_099_511_627_775 => format!("{:.2} GiB", n as f64 / 1_073_741_824.0),
        _ => format!("{:.2} TiB", n as f64 / 1_099_511_627_776.0),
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

/// Compact parameter counts for dense tables: 124.4M, 1.21B.
pub fn format_count(n: u64) -> String {
    let f = n as f64;
    if f >= 1e12 {
        format!("{:.2}T", f / 1e12)
    } else if f >= 1e9 {
        format!("{:.2}B", f / 1e9)
    } else if f >= 1e6 {
        format!("{:.1}M", f / 1e6)
    } else if f >= 1e3 {
        format!("{:.1}K", f / 1e3)
    } else {
        n.to_string()
    }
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
    let y = date.get_full_year();
    let mo = date.get_month() + 1;
    let d = date.get_date();
    let h = date.get_hours();
    let mi = date.get_minutes();
    format!("{y}-{mo:02}-{d:02} {h:02}:{mi:02}")
}

pub fn format_clock(ms: u64) -> String {
    let date = js_sys::Date::new(&JsValue::from_f64(ms as f64));
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        date.get_hours(),
        date.get_minutes(),
        date.get_seconds(),
        date.get_milliseconds()
    )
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

pub fn mode_label(mode: &str) -> String {
    match mode {
        "lora" => "LoRA".into(),
        "qlora" => "QLoRA".into(),
        "full" => "Full fine-tune".into(),
        other => other.to_string(),
    }
}

pub fn mode_tone(mode: &str) -> &'static str {
    match mode {
        "lora" => "info",
        "qlora" => "accent",
        "full" => "warn",
        _ => "muted",
    }
}

pub fn dtype_label(dtype: &Option<String>) -> String {
    dtype
        .as_deref()
        .map(|d| d.trim_start_matches("torch.").to_ascii_uppercase())
        .filter(|d| !d.is_empty())
        .unwrap_or_else(|| "unknown".into())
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

/// Decimate a long series so a chart stays fast without losing its shape.
/// Each bucket keeps the last x and the mean y, so axes stay on real steps.
pub fn decimate_points(points: &[(usize, f64)], max_points: usize) -> Vec<(f64, f64)> {
    if max_points < 3 {
        return points.iter().map(|(x, y)| (*x as f64, *y)).collect();
    }
    if points.len() <= max_points {
        return points.iter().map(|(x, y)| (*x as f64, *y)).collect();
    }
    let stride = (points.len() as f64 / max_points as f64).ceil() as usize;
    let mut out = Vec::with_capacity(max_points);
    for chunk in points.chunks(stride) {
        let (x, sum, n) = chunk.iter().fold((0usize, 0.0, 0usize), |acc, (x, y)| {
            if y.is_finite() {
                (*x, acc.1 + y, acc.2 + 1)
            } else {
                acc
            }
        });
        if n > 0 {
            out.push((x as f64, sum / n as f64));
        }
    }
    if let Some((x, y)) = points.last() {
        let last = (*x as f64, *y);
        if out.last().copied() != Some(last) {
            out.push(last);
        }
    }
    out
}
