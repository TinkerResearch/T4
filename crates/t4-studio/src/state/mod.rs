//! Shared backend state: settings, the bounded log ring, and the live
//! training job handle.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use t4_studio_api::{AppSettings, LogEvent, LogQuery, TrainingStatus};
use tauri::{AppHandle, Emitter};

use crate::events;
use crate::settings;
use crate::util;

const LOG_RING: usize = 5_000;

#[derive(Default)]
pub struct TrainingRuntime {
    pub status: TrainingStatus,
    pub cancel: Option<Arc<AtomicBool>>,
    pub pause: Option<Arc<AtomicBool>>,
    pub experiment_id: Option<String>,
    pub losses: Vec<f64>,
    pub started: Option<Instant>,
}

impl TrainingRuntime {
    pub fn is_active(&self) -> bool {
        matches!(self.status.state.as_str(), "running" | "paused")
    }
}

pub struct AppState {
    pub settings: Mutex<AppSettings>,
    pub logs: Mutex<VecDeque<LogEvent>>,
    pub log_seq: AtomicU64,
    pub training: Mutex<TrainingRuntime>,
    pub app: OnceLock<AppHandle>,
    pub startup_warning: Mutex<Option<String>>,
    pub started: Instant,
}

impl AppState {
    pub fn new() -> Self {
        let (settings, warning) = settings::load();
        let _ = settings::ensure_dirs(&settings);
        Self {
            settings: Mutex::new(settings),
            logs: Mutex::new(VecDeque::with_capacity(256)),
            log_seq: AtomicU64::new(1),
            training: Mutex::new(TrainingRuntime {
                status: TrainingStatus {
                    state: "idle".into(),
                    can_pause: false,
                    can_resume: false,
                    can_stop: false,
                    ..Default::default()
                },
                ..Default::default()
            }),
            app: OnceLock::new(),
            startup_warning: Mutex::new(warning),
            started: Instant::now(),
        }
    }

    pub fn attach(&self, app: AppHandle) {
        let _ = self.app.set(app);
        if let Some(warning) = self.startup_warning.lock().ok().and_then(|mut w| w.take()) {
            self.log("warn", "settings", warning);
        }
        self.log(
            "info",
            "app",
            format!("T4 Studio {} started", env!("CARGO_PKG_VERSION")),
        );
    }

    pub fn settings(&self) -> AppSettings {
        self.settings
            .lock()
            .map(|s| s.clone())
            .unwrap_or_else(|_| settings::default_settings())
    }

    pub fn replace_settings(&self, next: AppSettings) -> AppSettings {
        let next = settings::normalize(next);
        if let Ok(mut guard) = self.settings.lock() {
            *guard = next.clone();
        }
        let _ = settings::save(&next);
        let _ = settings::ensure_dirs(&next);
        next
    }

    pub fn log(&self, level: &str, source: &str, message: impl Into<String>) {
        let message = message.into();
        let seq = self.log_seq.fetch_add(1, Ordering::Relaxed);
        let event = LogEvent {
            seq,
            at_ms: util::now_ms(),
            level: level.to_string(),
            source: source.to_string(),
            message,
        };

        if let Ok(mut ring) = self.logs.lock() {
            if ring.len() >= LOG_RING {
                ring.pop_front();
            }
            ring.push_back(event.clone());
        }

        let settings = self.settings();
        if settings.log_to_file && !settings.log_file.trim().is_empty() {
            use std::io::Write;
            if let Some(parent) = std::path::Path::new(&settings.log_file).parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&settings.log_file)
            {
                let _ = writeln!(
                    file,
                    "{} {} {} {}",
                    event.at_ms, event.level, event.source, event.message
                );
            }
        }

        if let Some(app) = self.app.get() {
            let _ = app.emit(events::LOG, &event);
        }
    }

    pub fn logs_snapshot(&self, query: &LogQuery) -> Vec<LogEvent> {
        let min = level_rank(&query.level);
        let needle = query.search.trim().to_lowercase();
        let Ok(ring) = self.logs.lock() else {
            return Vec::new();
        };
        let mut out: Vec<LogEvent> = ring
            .iter()
            .filter(|e| level_rank(&e.level) >= min)
            .filter(|e| {
                needle.is_empty()
                    || e.message.to_lowercase().contains(&needle)
                    || e.source.to_lowercase().contains(&needle)
            })
            .cloned()
            .collect();
        if out.len() > query.limit.max(1) {
            out = out.split_off(out.len() - query.limit.max(1));
        }
        out
    }

    pub fn clear_logs(&self) {
        if let Ok(mut ring) = self.logs.lock() {
            ring.clear();
        }
        self.log("info", "logs", "Log buffer cleared");
    }

    pub fn emit_status(&self) {
        let status = self
            .training
            .lock()
            .map(|t| t.status.clone())
            .unwrap_or_default();
        if let Some(app) = self.app.get() {
            let _ = app.emit(events::TRAINING_STATUS, &status);
        }
    }

    pub fn emit_progress(&self, event: &t4_studio_api::ProgressEvent) {
        if let Some(app) = self.app.get() {
            let _ = app.emit(events::TRAINING_PROGRESS, event);
        }
    }

    pub fn emit(&self, event: &str) {
        if let Some(app) = self.app.get() {
            let _ = app.emit(event, ());
        }
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

pub fn level_rank(level: &str) -> u8 {
    match level.to_ascii_lowercase().as_str() {
        "error" => 4,
        "warn" | "warning" => 3,
        "info" | "ok" | "success" => 2,
        _ => 1,
    }
}
