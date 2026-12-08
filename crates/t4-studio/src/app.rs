//! The Studio application: layout, navigation and the training page.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Align2, Color32, FontFamily, FontId, Layout, Margin, Rect, RichText, Rounding,
    ScrollArea, Sense, Stroke, TextStyle, Ui, Vec2,
};

use crate::pipeline::{
    self, ExportConfig, JobConfig, LogLevel, LogLine, Mode, Progress, RunSummary, WorkerMsg,
};
use crate::settings::{self, Settings};
use crate::theme::{self, Icon};
use crate::widgets::{self, FilePicker};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Page {
    Dashboard,
    FineTune,
    Export,
    Settings,
}

impl Page {
    fn key(self) -> &'static str {
        match self {
            Page::Dashboard => "dashboard",
            Page::FineTune => "finetune",
            Page::Export => "export",
            Page::Settings => "settings",
        }
    }
    fn from_key(s: &str) -> Page {
        match s {
            "finetune" => Page::FineTune,
            "export" => Page::Export,
            "settings" => Page::Settings,
            _ => Page::Dashboard,
        }
    }
    fn title(self) -> &'static str {
        match self {
            Page::Dashboard => "Overview",
            Page::FineTune => "Fine-tune",
            Page::Export => "Export",
            Page::Settings => "Settings",
        }
    }
    fn subtitle(self) -> &'static str {
        match self {
            Page::Dashboard => "Your local training workspace at a glance.",
            Page::FineTune => {
                "Pick a checkpoint and a dataset, then train adapters or the full model."
            }
            Page::Export => "Merge adapters and write a GGUF or Hugging Face directory.",
            Page::Settings => "Defaults, paths and build information.",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunState {
    Idle,
    Preparing,
    Running,
    Finished,
    Stopped,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PickTarget {
    Model,
    Dataset,
    Output,
    Adapter,
    ExportOut,
}

struct Hardware {
    os: &'static str,
    arch: &'static str,
    threads: usize,
    cuda: Vec<String>,
}

fn detect_hardware() -> Hardware {
    let devices = t4_cuda::enumerate_devices().unwrap_or_default();
    Hardware {
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        cuda: devices
            .iter()
            .map(|d| {
                format!(
                    "{} · {} · {} MiB",
                    d.name,
                    d.capability().describe(),
                    d.total_memory / 1024 / 1024
                )
            })
            .collect(),
    }
}

pub struct StudioApp {
    settings: Settings,
    page: Page,
    settings_dirty: bool,
    save_warning: Option<String>,
    hardware: Hardware,

    model_info: Option<Result<pipeline::ModelSummary, String>>,
    inspected_dir: String,
    dataset_info: Option<Result<(usize, u64), String>>,
    inspected_dataset: String,

    state: RunState,
    stage: String,
    logs: Vec<LogLine>,
    progress: Option<Progress>,
    losses: Vec<f64>,
    summary: Option<RunSummary>,
    error: Option<String>,
    rx: Option<Receiver<WorkerMsg>>,
    worker: Option<std::thread::JoinHandle<()>>,
    cancel: Arc<AtomicBool>,

    picker: Option<(PickTarget, FilePicker)>,
    demo_root: PathBuf,
    toast: Option<(String, Instant)>,

    export_state: RunState,
    export_logs: Vec<LogLine>,
    export_error: Option<String>,
    export_rx: Option<Receiver<WorkerMsg>>,
    export_done: Option<Receiver<Result<Vec<String>, String>>>,
}

impl StudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> StudioApp {
        theme::install(&cc.egui_ctx);
        Self::with_context(&cc.egui_ctx)
    }

    fn with_context(_ctx: &egui::Context) -> StudioApp {
        let (settings, save_warning) = settings::load();
        let page = Page::from_key(&settings.page);
        let hardware = detect_hardware();
        let mut app = StudioApp {
            settings,
            page,
            settings_dirty: false,
            save_warning,
            hardware,
            model_info: None,
            inspected_dir: String::new(),
            dataset_info: None,
            inspected_dataset: String::new(),
            state: RunState::Idle,
            stage: String::new(),
            logs: Vec::new(),
            progress: None,
            losses: Vec::new(),
            summary: None,
            error: None,
            rx: None,
            worker: None,
            cancel: Arc::new(AtomicBool::new(false)),
            picker: None,
            demo_root: pipeline::default_demo_root(),
            toast: None,
            export_state: RunState::Idle,
            export_logs: Vec::new(),
            export_error: None,
            export_rx: None,
            export_done: None,
        };
        app.inspect_inputs();
        app
    }

    // -- state helpers -----------------------------------------------------

    fn running(&self) -> bool {
        matches!(self.state, RunState::Preparing | RunState::Running)
    }

    fn toast(&mut self, text: impl Into<String>) {
        self.toast = Some((text.into(), Instant::now()));
    }

    fn apply_pick(&mut self, target: PickTarget, path: PathBuf) {
        let value = path.to_string_lossy().into_owned();
        match target {
            PickTarget::Model => self.settings.model_dir = value,
            PickTarget::Dataset => self.settings.dataset_path = value,
            PickTarget::Output => self.settings.output_dir = value,
            PickTarget::Adapter => self.settings.adapter_dir = value,
            PickTarget::ExportOut => self.settings.export_out = value,
        }
        self.settings_dirty = true;
        self.inspect_inputs();
    }

    fn inspect_inputs(&mut self) {
        if self.settings.model_dir != self.inspected_dir {
            self.inspected_dir = self.settings.model_dir.clone();
            self.model_info = if self.inspected_dir.trim().is_empty() {
                None
            } else {
                Some(pipeline::inspect_model(&self.inspected_dir))
            };
        }
        if self.settings.dataset_path != self.inspected_dataset {
            self.inspected_dataset = self.settings.dataset_path.clone();
            self.dataset_info = if self.inspected_dataset.trim().is_empty() {
                None
            } else {
                let p = PathBuf::from(&self.inspected_dataset);
                let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                Some(
                    t4_data::count_jsonl(&self.inspected_dataset)
                        .map(|n| (n, size))
                        .map_err(|e| e.to_string()),
                )
            };
        }
    }

    fn validate(&self) -> Option<String> {
        let s = &self.settings;
        if s.model_dir.trim().is_empty() {
            return Some("Choose a checkpoint directory (config.json + model.safetensors).".into());
        }
        if !Path::new(&s.model_dir).join("config.json").is_file() {
            return Some(format!(
                "{} has no config.json — pick a Hugging Face-format checkpoint.",
                s.model_dir
            ));
        }
        if !Path::new(&s.model_dir).join("tokenizer.json").is_file() {
            return Some(format!(
                "{} has no tokenizer.json — a fine-tuning checkpoint needs its tokenizer.",
                s.model_dir
            ));
        }
        if s.dataset_path.trim().is_empty() {
            return Some("Choose a JSONL dataset with a string \"text\" field per record.".into());
        }
        if !Path::new(&s.dataset_path).is_file() {
            return Some(format!("Dataset not found: {}", s.dataset_path));
        }
        if s.output_dir.trim().is_empty() {
            return Some("Choose an output directory.".into());
        }
        if s.epochs == 0 || s.batch_size == 0 || s.grad_accum == 0 {
            return Some("Epochs, batch size and gradient accumulation must be at least 1.".into());
        }
        if s.seq_len < 2 {
            return Some("Sequence length must be at least 2 tokens.".into());
        }
        if !(s.learning_rate > 0.0 && s.learning_rate <= 1.0) {
            return Some("Learning rate must be in (0, 1].".into());
        }
        if s.mode != "full" && s.lora_rank == 0 {
            return Some("LoRA rank must be at least 1.".into());
        }
        if s.mode == "qlora" && s.qlora_group == 0 {
            return Some("QLoRA group size must be at least 1.".into());
        }
        if let Some(Ok(info)) = &self.model_info {
            if s.mode == "full" && (info.has_adapter || info.has_quant) {
                return Some(
                    "This checkpoint already carries adapters; full fine-tuning needs the base \
                     model. Merge or reload it first."
                        .into(),
                );
            }
        }
        None
    }

    fn start_training(&mut self) {
        if self.running() {
            return;
        }
        if let Some(problem) = self.validate() {
            self.error = Some(problem);
            self.state = RunState::Failed;
            return;
        }
        let mode = Mode::parse(&self.settings.mode);
        let cfg = JobConfig {
            model_dir: self.settings.model_dir.clone(),
            dataset_path: self.settings.dataset_path.clone(),
            output_dir: self.settings.output_dir.clone(),
            mode,
            epochs: self.settings.epochs,
            batch_size: self.settings.batch_size,
            grad_accum: self.settings.grad_accum,
            learning_rate: self.settings.learning_rate,
            seq_len: self.settings.seq_len,
            lora_rank: self.settings.lora_rank,
            lora_alpha: self.settings.lora_alpha,
            qlora_group: self.settings.qlora_group,
            qlora_scheme: "nf4".into(),
            qlora_double_quant: self.settings.qlora_double_quant,
            optimizer: self.settings.optimizer.clone(),
            seed: self.settings.seed,
            max_grad_norm: self.settings.max_grad_norm,
            checkpoint_every: self.settings.checkpoint_every,
            resume: self.settings.resume,
            export_after: if self.settings.export_after.is_empty() {
                None
            } else {
                Some(self.settings.export_after.clone())
            },
            export_name: "t4-studio".into(),
            assistant_only_loss: self.settings.assistant_only_loss,
            gradient_checkpointing: self.settings.gradient_checkpointing,
            packing: self.settings.packing,
            compact_qlora: self.settings.compact_qlora,
        };
        let (tx, rx) = channel();
        self.cancel = Arc::new(AtomicBool::new(false));
        self.worker = Some(pipeline::spawn_training(cfg, tx, self.cancel.clone()));
        self.rx = Some(rx);
        self.logs.clear();
        self.losses.clear();
        self.progress = None;
        self.summary = None;
        self.error = None;
        self.stage = "Starting".into();
        self.state = RunState::Preparing;
        self.settings_dirty = true;
    }

    fn stop_training(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.stage = "Stopping after the current batch".into();
    }

    fn handle(&mut self, msg: WorkerMsg) {
        match msg {
            WorkerMsg::Log(line) => self.logs.push(line),
            WorkerMsg::Stage(stage) => {
                self.stage = stage;
                if self.state == RunState::Preparing {
                    self.state = RunState::Running;
                }
            }
            WorkerMsg::Progress(p) => {
                self.state = RunState::Running;
                self.stage = format!("Training · epoch {}/{}", p.epoch, p.epochs);
                self.losses.push(p.loss);
                self.progress = Some(p);
            }
            WorkerMsg::Finished(summary) => {
                self.state = if summary.cancelled {
                    RunState::Stopped
                } else {
                    RunState::Finished
                };
                self.stage = if summary.cancelled {
                    "Stopped".into()
                } else {
                    "Complete".into()
                };
                self.progress = None;
                self.summary = Some(summary.clone());
                self.toast(if summary.cancelled {
                    "Run stopped — trained weights saved."
                } else {
                    "Fine-tune complete."
                });
            }
            WorkerMsg::Failed(message) => {
                self.state = RunState::Failed;
                self.stage = "Failed".into();
                self.error = Some(message.clone());
                self.logs.push(LogLine {
                    level: LogLevel::Error,
                    text: message,
                    at_secs: 0.0,
                });
                self.toast("The run failed. See the log for the exact error.");
            }
        }
    }

    fn drain_worker(&mut self) {
        let mut messages = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                messages.push(msg);
            }
        }
        for msg in messages {
            self.handle(msg);
        }
        if self.worker.as_ref().is_some_and(|w| w.is_finished()) {
            if let Some(worker) = self.worker.take() {
                if worker.join().is_err()
                    && !matches!(
                        self.state,
                        RunState::Finished | RunState::Stopped | RunState::Failed
                    )
                {
                    self.state = RunState::Failed;
                    self.stage = "Failed".into();
                    self.error = Some("The training worker stopped unexpectedly.".into());
                    self.toast("The run failed. See the log for the exact error.");
                }
            }
            self.rx = None;
        }
    }

    fn create_demo(&mut self) {
        match pipeline::create_demo_workspace(&self.demo_root) {
            Ok(()) => {
                self.settings.use_demo_workspace(&self.demo_root);
                self.inspect_inputs();
                self.settings_dirty = true;
                self.toast(format!(
                    "Demo workspace ready at {}",
                    self.demo_root.display()
                ));
            }
            Err(e) => {
                self.error = Some(format!("Could not create the demo workspace: {e}"));
                self.toast("Demo workspace creation failed.");
            }
        }
    }

    // -- shell -------------------------------------------------------------

    fn sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("studio-nav")
            .exact_width(228.0)
            .resizable(false)
            .frame(
                egui::Frame::none()
                    .fill(theme::SIDEBAR)
                    .inner_margin(Margin::symmetric(14.0, 18.0)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(32.0, 32.0), Sense::hover());
                    ui.painter()
                        .rect_filled(rect, Rounding::same(8.0), theme::ACCENT);
                    ui.painter().text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        "T4",
                        FontId::new(15.0, FontFamily::Monospace),
                        Color32::from_rgb(0x04, 0x14, 0x0D),
                    );
                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("T4 Studio")
                                .size(15.0)
                                .strong()
                                .color(theme::TEXT),
                        );
                        ui.label(
                            RichText::new(concat!("v", env!("CARGO_PKG_VERSION")))
                                .size(10.5)
                                .color(theme::FAINT),
                        );
                    });
                });
                ui.add_space(18.0);

                for (page, icon, label) in [
                    (Page::Dashboard, Icon::Dashboard, "Overview"),
                    (Page::FineTune, Icon::Train, "Fine-tune"),
                    (Page::Export, Icon::Export, "Export"),
                    (Page::Settings, Icon::Settings, "Settings"),
                ] {
                    if theme::nav_row(ui, self.page == page, icon, label).clicked() {
                        self.page = page;
                        self.settings.page = page.key().into();
                        self.settings_dirty = true;
                    }
                    ui.add_space(2.0);
                }

                ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                    ui.label(
                        RichText::new("MIT licensed · Rust engine")
                            .size(10.5)
                            .color(theme::FAINT),
                    );
                    ui.add_space(10.0);
                    theme::divider(ui);
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "{} threads · {} {}",
                            self.hardware.threads, self.hardware.os, self.hardware.arch
                        ))
                        .size(11.0)
                        .color(theme::MUTED),
                    );
                    ui.horizontal(|ui| {
                        let color = if self.hardware.cuda.is_empty() {
                            theme::FAINT
                        } else {
                            theme::ACCENT
                        };
                        let (rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                        ui.painter().circle_filled(rect.center(), 3.0, color);
                        ui.label(
                            RichText::new(if self.hardware.cuda.is_empty() {
                                "CUDA not detected".to_string()
                            } else {
                                format!("{} CUDA device(s)", self.hardware.cuda.len())
                            })
                            .size(11.0)
                            .color(color),
                        );
                    });
                });
            });
    }

    fn header(&self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(self.page.title())
                        .size(23.0)
                        .strong()
                        .color(theme::TEXT),
                );
                ui.label(
                    RichText::new(self.page.subtitle())
                        .size(12.5)
                        .color(theme::MUTED),
                );
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (text, color) = self.status();
                theme::pill(ui, text, color);
            });
        });
        ui.add_space(14.0);
    }

    fn status(&self) -> (&'static str, Color32) {
        match self.state {
            RunState::Idle => ("Idle", theme::FAINT),
            RunState::Preparing => ("Preparing", theme::AMBER),
            RunState::Running => ("Training", theme::ACCENT),
            RunState::Finished => ("Complete", theme::ACCENT),
            RunState::Stopped => ("Stopped", theme::AMBER),
            RunState::Failed => ("Failed", theme::RED),
        }
    }

    // -- pages -------------------------------------------------------------

    fn dashboard(&mut self, ui: &mut Ui) {
        theme::card().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("Fine-tune LLMs on your own machine.")
                            .size(20.0)
                            .strong()
                            .color(theme::TEXT),
                    );
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(
                            "LoRA, QLoRA and full fine-tuning on T4's Rust engine — no Python \
                             training stack, no cloud account.",
                        )
                        .size(12.5)
                        .color(theme::MUTED),
                    );
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if theme::primary_button(ui, "Create demo workspace", true).clicked() {
                            self.create_demo();
                        }
                        if theme::ghost_button(ui, "Go to Fine-tune").clicked() {
                            self.page = Page::FineTune;
                            self.settings.page = "finetune".into();
                            self.settings_dirty = true;
                        }
                    });
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(120.0, 92.0), Sense::hover());
                    draw_monogram(ui.painter(), rect);
                });
            });
        });
        ui.add_space(12.0);

        // Workspace summary cards.
        ui.columns(3, |cols| {
            stat_card(
                &mut cols[0],
                "Checkpoint",
                match &self.model_info {
                    Some(Ok(info)) => info.architecture.to_uppercase(),
                    _ => "—".into(),
                },
                match &self.model_info {
                    Some(Ok(info)) => format!(
                        "{} layers · hidden {} · {}{} params",
                        info.layers,
                        info.hidden,
                        if info.params_exact { "" } else { "~" },
                        pipeline::human_count(info.params_estimate)
                    ),
                    Some(Err(_)) => "Cannot read config.json".into(),
                    None => "No checkpoint selected".into(),
                },
            );
            stat_card(
                &mut cols[1],
                "Dataset",
                match &self.dataset_info {
                    Some(Ok((n, _))) => format!("{n}"),
                    _ => "—".into(),
                },
                match &self.dataset_info {
                    Some(Ok((_, bytes))) => format!("records · {}", pipeline::human_bytes(*bytes)),
                    Some(Err(_)) => "Cannot read the dataset".into(),
                    None => "No JSONL selected".into(),
                },
            );
            stat_card(
                &mut cols[2],
                "Last run",
                match &self.summary {
                    Some(s) => format!("{:.3}", s.final_loss),
                    None => "—".into(),
                },
                match &self.summary {
                    Some(s) => format!("final loss · {} steps · {:.0}s", s.steps, s.elapsed_secs),
                    None => "No run in this session".into(),
                },
            );
        });
        ui.add_space(12.0);

        ui.columns(2, |cols| {
            theme::card().show(&mut cols[0], |ui| {
                theme::section(ui, "Quick start");
                let steps = [
                    ("1", "Choose a checkpoint", "A local HF directory: config.json, weights, tokenizer."),
                    ("2", "Point at a dataset", "JSONL with one {\"text\": \"...\"} object per line."),
                    ("3", "Train and export", "Adapters save to the output folder; GGUF export is one click."),
                ];
                for (n, title, body) in steps {
                    ui.horizontal(|ui| {
                        let (rect, _) =
                            ui.allocate_exact_size(Vec2::splat(22.0), Sense::hover());
                        ui.painter().circle_filled(
                            rect.center(),
                            10.0,
                            theme::ACCENT_SOFT,
                        );
                        ui.painter().text(
                            rect.center(),
                            Align2::CENTER_CENTER,
                            n,
                            FontId::new(11.0, FontFamily::Monospace),
                            theme::ACCENT,
                        );
                        ui.vertical(|ui| {
                            ui.label(RichText::new(title).size(12.5).color(theme::TEXT));
                            ui.label(RichText::new(body).size(11.0).color(theme::MUTED));
                        });
                    });
                    ui.add_space(6.0);
                }
                ui.add_space(4.0);
                ui.label(
                    RichText::new("Supported: Llama, Mistral, Qwen2, GPT-2 (local checkpoints).")
                        .size(11.0)
                        .color(theme::FAINT),
                );
            });

            theme::card().show(&mut cols[1], |ui| {
                theme::section(ui, "Environment");
                ui.horizontal(|ui| {
                    inline_icon(ui, Icon::Cpu, theme::MUTED, 15.0);
                    ui.label(
                        RichText::new(format!(
                            "{} · {} · {} logical cores",
                            self.hardware.os, self.hardware.arch, self.hardware.threads
                        ))
                        .size(12.0)
                        .color(theme::TEXT),
                    );
                });
                ui.add_space(6.0);
                if self.hardware.cuda.is_empty() {
                    ui.label(
                        RichText::new(
                            "No NVIDIA driver detected — the CPU engine is active. Training \
                             works, just slower.",
                        )
                        .size(11.5)
                        .color(theme::MUTED),
                    );
                } else {
                    for device in &self.hardware.cuda {
                        ui.label(
                            RichText::new(device)
                                .font(FontId::new(11.5, FontFamily::Monospace))
                                .color(theme::ACCENT),
                        );
                    }
                }
                ui.add_space(8.0);
                theme::divider(ui);
                ui.label(
                    RichText::new(
                        "Everything runs locally. Checkpoints and datasets never leave this machine.",
                    )
                    .size(11.0)
                    .color(theme::FAINT),
                );
            });
        });

        if let Some(summary) = &self.summary {
            ui.add_space(12.0);
            theme::card().show(ui, |ui| {
                ui.horizontal(|ui| {
                    theme::section(ui, "Last run");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{:.1}s", summary.elapsed_secs))
                                .font(FontId::new(11.0, FontFamily::Monospace))
                                .color(theme::MUTED),
                        );
                    });
                });
                widgets::loss_chart(ui, &self.losses, 130.0);
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{} batches · {} optimizer steps · best loss {:.4}{}",
                            summary.micros,
                            summary.steps,
                            summary.best_loss,
                            if summary.epoch_losses.len() >= 2 {
                                format!(
                                    " · epochs {:.3} → {:.3}",
                                    summary.epoch_losses[0],
                                    summary.epoch_losses[summary.epoch_losses.len() - 1]
                                )
                            } else {
                                String::new()
                            }
                        ))
                        .size(11.0)
                        .color(theme::MUTED),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if let Some(artifact) = summary.artifacts.first() {
                            ui.label(
                                RichText::new(artifact)
                                    .font(FontId::new(10.5, FontFamily::Monospace))
                                    .color(theme::FAINT),
                            );
                        }
                    });
                });
            });
        }
    }

    fn finetune(&mut self, ui: &mut Ui) {
        ui.columns(2, |cols| {
            // ---------------- left: configuration ----------------
            let left = &mut cols[0];

            theme::card().show(left, |ui| {
                theme::section(ui, "Data");
                if path_field(
                    ui,
                    "Checkpoint directory",
                    &mut self.settings.model_dir,
                    "path/to/model",
                ) {
                    self.picker = Some((
                        PickTarget::Model,
                        FilePicker::directory("Choose checkpoint", &self.settings.model_dir),
                    ));
                }
                if let Some(info) = &self.model_info {
                    match info {
                        Ok(info) => {
                            ui.horizontal_wrapped(|ui| {
                                small_badge(ui, &format!("{} layers", info.layers), theme::ACCENT);
                                small_badge(ui, &format!("hidden {}", info.hidden), theme::MUTED);
                                small_badge(
                                    ui,
                                    &format!("{} heads · {} kv", info.heads, info.kv_heads),
                                    theme::MUTED,
                                );
                                small_badge(ui, &format!("vocab {}", info.vocab), theme::MUTED);
                                small_badge(ui, &format!("ctx {}", info.context), theme::MUTED);
                                small_badge(
                                    ui,
                                    &format!(
                                        "{}{} params",
                                        if info.params_exact { "" } else { "~" },
                                        pipeline::human_count(info.params_estimate)
                                    ),
                                    theme::MUTED,
                                );
                                if info.bytes_on_disk > 0 {
                                    small_badge(
                                        ui,
                                        &pipeline::human_bytes(info.bytes_on_disk),
                                        theme::MUTED,
                                    );
                                }
                                if !info.has_tokenizer {
                                    small_badge(ui, "no tokenizer", theme::RED);
                                }
                            });
                        }
                        Err(e) => {
                            ui.label(RichText::new(e).size(11.0).color(theme::RED));
                        }
                    }
                }
                ui.add_space(10.0);

                if path_field(
                    ui,
                    "Dataset (JSONL)",
                    &mut self.settings.dataset_path,
                    "data.jsonl",
                ) {
                    self.picker = Some((
                        PickTarget::Dataset,
                        FilePicker::file(
                            "Choose dataset",
                            &self.settings.dataset_path,
                            &["jsonl", "json"],
                        ),
                    ));
                }
                if let Some(info) = &self.dataset_info {
                    match info {
                        Ok((n, bytes)) => ui.label(
                            RichText::new(format!(
                                "{n} records · {}",
                                pipeline::human_bytes(*bytes)
                            ))
                            .size(11.0)
                            .color(theme::MUTED),
                        ),
                        Err(e) => ui.label(RichText::new(e).size(11.0).color(theme::RED)),
                    };
                }
                ui.add_space(10.0);

                if path_field(
                    ui,
                    "Output directory",
                    &mut self.settings.output_dir,
                    "t4-output",
                ) {
                    self.picker = Some((
                        PickTarget::Output,
                        FilePicker::directory("Choose output folder", &self.settings.output_dir),
                    ));
                }
                ui.label(
                    RichText::new("Checkpoints, adapter and merged exports are written here.")
                        .size(10.5)
                        .color(theme::FAINT),
                );
            });

            left.add_space(12.0);
            theme::card().show(left, |ui| {
                theme::section(ui, "Method");
                segmented(ui, &mut self.settings.mode);
                ui.add_space(6.0);
                let explanation = match self.settings.mode.as_str() {
                    "qlora" => {
                        "4-bit quantized frozen base + LoRA adapters. Lowest memory, good for \
                         large checkpoints on modest hardware."
                    }
                    "full" => {
                        "Every weight is trained. Highest quality ceiling and memory use; the \
                         checkpoint must not already carry adapters."
                    }
                    _ => {
                        "Frozen base + trainable low-rank adapters. The default: small \
                         artifacts, fast steps, easy to merge."
                    }
                };
                ui.label(RichText::new(explanation).size(11.5).color(theme::MUTED));

                if self.settings.mode != "full" {
                    ui.add_space(10.0);
                    egui::Grid::new("lora-grid")
                        .num_columns(2)
                        .spacing([14.0, 8.0])
                        .show(ui, |ui| {
                            row_label(ui, "LoRA rank");
                            ui.add(
                                egui::DragValue::new(&mut self.settings.lora_rank)
                                    .range(1..=512)
                                    .speed(1.0),
                            );
                            ui.end_row();
                            row_label(ui, "LoRA alpha");
                            ui.add(
                                egui::DragValue::new(&mut self.settings.lora_alpha)
                                    .range(1.0..=1024.0)
                                    .speed(1.0)
                                    .max_decimals(1),
                            );
                            ui.end_row();
                        });
                }
                if self.settings.mode == "qlora" {
                    egui::Grid::new("qlora-grid")
                        .num_columns(2)
                        .spacing([14.0, 8.0])
                        .show(ui, |ui| {
                            row_label(ui, "Group size");
                            ui.add(
                                egui::DragValue::new(&mut self.settings.qlora_group)
                                    .range(1..=1024)
                                    .speed(1.0),
                            );
                            ui.end_row();
                            row_label(ui, "Double quantize");
                            ui.checkbox(&mut self.settings.qlora_double_quant, "");
                            ui.end_row();
                        });
                }
            });

            left.add_space(12.0);
            theme::card().show(left, |ui| {
                theme::section(ui, "Schedule");
                egui::Grid::new("schedule-grid")
                    .num_columns(2)
                    .spacing([14.0, 8.0])
                    .show(ui, |ui| {
                        row_label(ui, "Epochs");
                        ui.add(
                            egui::DragValue::new(&mut self.settings.epochs)
                                .range(1..=10_000)
                                .speed(1.0),
                        );
                        ui.end_row();
                        row_label(ui, "Batch size");
                        ui.add(
                            egui::DragValue::new(&mut self.settings.batch_size)
                                .range(1..=1024)
                                .speed(1.0),
                        );
                        ui.end_row();
                        row_label(ui, "Gradient accumulation");
                        ui.add(
                            egui::DragValue::new(&mut self.settings.grad_accum)
                                .range(1..=4096)
                                .speed(1.0),
                        );
                        ui.end_row();
                        row_label(ui, "Learning rate");
                        ui.add(
                            egui::DragValue::new(&mut self.settings.learning_rate)
                                .range(1e-6..=1.0)
                                .speed(1e-5)
                                .max_decimals(7),
                        );
                        ui.end_row();
                        row_label(ui, "Sequence length");
                        ui.add(
                            egui::DragValue::new(&mut self.settings.seq_len)
                                .range(2..=131_072)
                                .speed(1.0),
                        );
                        ui.end_row();
                        row_label(ui, "Assistant-only loss");
                        ui.checkbox(&mut self.settings.assistant_only_loss, "");
                        ui.end_row();
                        row_label(ui, "Gradient checkpointing");
                        ui.checkbox(&mut self.settings.gradient_checkpointing, "");
                        ui.end_row();
                        row_label(ui, "Packing");
                        ui.checkbox(&mut self.settings.packing, "");
                        ui.end_row();
                        row_label(ui, "Optimizer");
                        egui::ComboBox::from_id_salt("optimizer")
                            .selected_text(match self.settings.optimizer.as_str() {
                                "adamw8bit" => "AdamW 8-bit",
                                _ => "AdamW",
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut self.settings.optimizer,
                                    "adamw".into(),
                                    "AdamW",
                                );
                                ui.selectable_value(
                                    &mut self.settings.optimizer,
                                    "adamw8bit".into(),
                                    "AdamW 8-bit",
                                );
                            });
                        ui.end_row();
                    });

                ui.add_space(4.0);
                ui.collapsing("Advanced", |ui| {
                    egui::Grid::new("advanced-grid")
                        .num_columns(2)
                        .spacing([14.0, 8.0])
                        .show(ui, |ui| {
                            row_label(ui, "Seed");
                            ui.add(egui::DragValue::new(&mut self.settings.seed).speed(1.0));
                            ui.end_row();
                            row_label(ui, "Grad-norm clip");
                            ui.add(
                                egui::DragValue::new(&mut self.settings.max_grad_norm)
                                    .range(0.0..=1e6)
                                    .speed(0.1)
                                    .max_decimals(2),
                            );
                            ui.end_row();
                            row_label(ui, "Checkpoint every");
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::DragValue::new(&mut self.settings.checkpoint_every)
                                        .range(0..=1_000_000)
                                        .speed(1.0),
                                );
                                ui.label(
                                    RichText::new("steps (0 = off)")
                                        .size(10.5)
                                        .color(theme::FAINT),
                                );
                            });
                            ui.end_row();
                            row_label(ui, "Resume");
                            ui.checkbox(&mut self.settings.resume, "latest checkpoint");
                            ui.end_row();
                            row_label(ui, "Export after");
                            egui::ComboBox::from_id_salt("export-after")
                                .selected_text(match self.settings.export_after.as_str() {
                                    "gguf" => "GGUF",
                                    "safetensors" => "Safetensors",
                                    _ => "Do not export",
                                })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.settings.export_after,
                                        String::new(),
                                        "Do not export",
                                    );
                                    ui.selectable_value(
                                        &mut self.settings.export_after,
                                        "gguf".into(),
                                        "GGUF",
                                    );
                                    ui.selectable_value(
                                        &mut self.settings.export_after,
                                        "safetensors".into(),
                                        "Safetensors",
                                    );
                                });
                            ui.end_row();
                        });
                });
            });

            // ---------------- right: run ----------------
            let right = &mut cols[1];

            theme::card().show(right, |ui| {
                ui.horizontal(|ui| {
                    theme::section(ui, "Run");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (text, color) = self.status();
                        theme::pill(ui, text, color);
                    });
                });

                let p = self.progress.as_ref();
                let micro = p.map(|p| p.micro_step).unwrap_or(0);
                let total = p.map(|p| p.total_micros).unwrap_or(self.settings.epochs);
                let frac = if total > 0 {
                    (micro as f32 / total as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let bar = egui::ProgressBar::new(frac)
                    .fill(theme::ACCENT)
                    .desired_height(8.0)
                    .rounding(Rounding::same(4.0));
                ui.add(bar);
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(if self.stage.is_empty() {
                            "Ready".to_string()
                        } else {
                            self.stage.clone()
                        })
                        .size(11.0)
                        .color(theme::MUTED),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{micro}/{total} batches"))
                                .font(FontId::new(10.5, FontFamily::Monospace))
                                .color(theme::FAINT),
                        );
                    });
                });

                ui.add_space(12.0);
                egui::Grid::new("run-metrics")
                    .num_columns(3)
                    .spacing([26.0, 12.0])
                    .show(ui, |ui| {
                        let loss = p
                            .map(|p| format!("{:.4}", p.loss))
                            .or_else(|| {
                                self.summary
                                    .as_ref()
                                    .map(|s| format!("{:.4}", s.final_loss))
                            })
                            .unwrap_or_else(|| "—".into());
                        theme::metric(ui, "Loss", &loss, None);
                        theme::metric(
                            ui,
                            "Step",
                            &p.map(|p| p.optimizer_step.to_string())
                                .unwrap_or_else(|| "—".into()),
                            p.map(|p| format!("of {}", p.total_steps)).as_deref(),
                        );
                        theme::metric(
                            ui,
                            "Epoch",
                            &p.map(|p| format!("{}/{}", p.epoch, p.epochs))
                                .unwrap_or_else(|| "—".into()),
                            None,
                        );
                        ui.end_row();
                        theme::metric(
                            ui,
                            "Elapsed",
                            &p.map(|p| fmt_duration(p.elapsed_secs))
                                .unwrap_or_else(|| "—".into()),
                            None,
                        );
                        theme::metric(
                            ui,
                            "ETA",
                            &p.map(|p| {
                                if p.micro_step == 0 {
                                    "—".to_string()
                                } else {
                                    let per = p.elapsed_secs / p.micro_step as f64;
                                    fmt_duration(per * (p.total_micros - p.micro_step) as f64)
                                }
                            })
                            .unwrap_or_else(|| "—".into()),
                            None,
                        );
                        theme::metric(
                            ui,
                            "Throughput",
                            &p.map(|p| format!("{:.0}", p.tokens_per_sec))
                                .unwrap_or_else(|| "—".into()),
                            Some("tokens/s"),
                        );
                        ui.end_row();
                    });

                ui.add_space(14.0);
                ui.horizontal(|ui| {
                    if self.running() {
                        inline_icon(ui, Icon::Stop, theme::AMBER, 13.0);
                        if theme::ghost_button(ui, "Stop").clicked() {
                            self.stop_training();
                        }
                    } else {
                        inline_icon(ui, Icon::Play, theme::ACCENT, 13.0);
                        if theme::primary_button(ui, "Start fine-tune", true).clicked() {
                            self.start_training();
                        }
                    }
                    let reset = ui
                        .add_enabled_ui(!self.running(), |ui| {
                            theme::ghost_button(ui, "Reset").clicked()
                        })
                        .inner;
                    if reset {
                        self.state = RunState::Idle;
                        self.stage.clear();
                        self.progress = None;
                        self.losses.clear();
                        self.summary = None;
                        self.error = None;
                        self.logs.clear();
                    }
                });
            });

            if let Some(error) = &self.error {
                right.add_space(12.0);
                egui::Frame::none()
                    .fill(Color32::from_rgb(0x2A, 0x15, 0x16))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(0x5A, 0x25, 0x28)))
                    .rounding(Rounding::same(10.0))
                    .inner_margin(Margin::same(12.0))
                    .show(right, |ui| {
                        ui.horizontal(|ui| {
                            let (rect, _) =
                                ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
                            theme::icon(ui.painter(), rect, Icon::Warn, theme::RED);
                            ui.label(RichText::new(error).size(11.5).color(theme::RED));
                        });
                    });
            }

            right.add_space(12.0);
            theme::card().show(right, |ui| {
                theme::section(ui, "Loss");
                widgets::loss_chart(ui, &self.losses, 210.0);
            });

            right.add_space(12.0);
            theme::card().show(right, |ui| {
                theme::section(ui, "Log");
                widgets::log_view(ui, &self.logs, 170.0);
            });
        });
    }

    fn export_page(&mut self, ui: &mut Ui) {
        ui.columns(2, |cols| {
            let left = &mut cols[0];
            theme::card().show(left, |ui| {
                theme::section(ui, "Source");
                if path_field(
                    ui,
                    "Checkpoint directory",
                    &mut self.settings.model_dir,
                    "path/to/model",
                ) {
                    self.picker = Some((
                        PickTarget::Model,
                        FilePicker::directory("Choose checkpoint", &self.settings.model_dir),
                    ));
                }
                ui.add_space(8.0);
                if path_field(
                    ui,
                    "Adapter directory (optional)",
                    &mut self.settings.adapter_dir,
                    "output/adapter",
                ) {
                    self.picker = Some((
                        PickTarget::Adapter,
                        FilePicker::directory("Choose adapter", &self.settings.adapter_dir),
                    ));
                }
                ui.label(
                    RichText::new(
                        "Leave empty to export the checkpoint as-is. A LoRA or QLoRA adapter \
                         directory is merged into the base first.",
                    )
                    .size(10.5)
                    .color(theme::FAINT),
                );
            });

            left.add_space(12.0);
            theme::card().show(left, |ui| {
                theme::section(ui, "Destination");
                ui.horizontal(|ui| {
                    theme::field_label(ui, "Format");
                    egui::ComboBox::from_id_salt("export-format")
                        .selected_text(match self.settings.export_format.as_str() {
                            "safetensors" => "Safetensors (HF directory)",
                            _ => "GGUF (llama.cpp)",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.settings.export_format,
                                "gguf".into(),
                                "GGUF (llama.cpp)",
                            );
                            ui.selectable_value(
                                &mut self.settings.export_format,
                                "safetensors".into(),
                                "Safetensors (HF directory)",
                            );
                        });
                });
                if path_field(
                    ui,
                    if self.settings.export_format == "gguf" {
                        "Output file"
                    } else {
                        "Output directory"
                    },
                    &mut self.settings.export_out,
                    "t4-export",
                ) {
                    self.picker = Some((
                        PickTarget::ExportOut,
                        if self.settings.export_format == "gguf" {
                            FilePicker::file(
                                "Choose output file",
                                &self.settings.export_out,
                                &["gguf"],
                            )
                        } else {
                            FilePicker::directory("Choose output folder", &self.settings.export_out)
                        },
                    ));
                }
                ui.add_space(8.0);
                let busy = matches!(self.export_state, RunState::Preparing | RunState::Running);
                if theme::primary_button(ui, "Export model", !busy).clicked() {
                    self.start_export();
                }
                if let Some(error) = &self.export_error {
                    ui.add_space(6.0);
                    ui.label(RichText::new(error).size(11.0).color(theme::RED));
                }
            });

            let right = &mut cols[1];
            theme::card().show(right, |ui| {
                theme::section(ui, "Output");
                ui.label(
                    RichText::new(match self.export_state {
                        RunState::Idle => "Nothing exported yet.",
                        RunState::Preparing | RunState::Running => "Exporting…",
                        RunState::Finished => "Export complete.",
                        RunState::Stopped => "Export stopped.",
                        RunState::Failed => "Export failed.",
                    })
                    .size(12.0)
                    .color(match self.export_state {
                        RunState::Finished => theme::ACCENT,
                        RunState::Failed => theme::RED,
                        _ => theme::MUTED,
                    }),
                );
                ui.add_space(8.0);
                widgets::log_view(ui, &self.export_logs, 300.0);
            });
        });
    }

    fn start_export(&mut self) {
        if matches!(self.export_state, RunState::Preparing | RunState::Running) {
            return;
        }
        let cfg = ExportConfig {
            model_dir: self.settings.model_dir.clone(),
            adapter_dir: self.settings.adapter_dir.clone(),
            format: self.settings.export_format.clone(),
            out: self.settings.export_out.clone(),
            name: "t4-studio".into(),
            f16: false,
        };
        if cfg.model_dir.trim().is_empty() {
            self.export_error = Some("Choose a checkpoint directory first.".into());
            self.export_state = RunState::Failed;
            return;
        }
        if cfg.out.trim().is_empty() {
            self.export_error = Some("Choose an output path first.".into());
            self.export_state = RunState::Failed;
            return;
        }
        self.export_logs.clear();
        self.export_error = None;
        self.export_state = RunState::Preparing;
        let (tx, rx) = channel::<WorkerMsg>();
        let (done_tx, done_rx) = channel::<Result<Vec<String>, String>>();
        std::thread::spawn(move || {
            let result = pipeline::run_export(&cfg, &tx);
            // Drain log messages so the UI can keep them.
            let _ = tx.send(WorkerMsg::Stage("Done".into()));
            let _ = done_tx.send(result);
        });
        self.export_rx = Some(rx);
        self.export_done = Some(done_rx);
        self.settings_dirty = true;
    }

    fn drain_export(&mut self) {
        let mut messages = Vec::new();
        if let Some(rx) = &self.export_rx {
            while let Ok(msg) = rx.try_recv() {
                messages.push(msg);
            }
        }
        if !messages.is_empty() && self.export_state == RunState::Preparing {
            self.export_state = RunState::Running;
        }
        for msg in messages {
            match msg {
                WorkerMsg::Log(line) => self.export_logs.push(line),
                WorkerMsg::Stage(_) => {}
                WorkerMsg::Progress(_) => {}
                WorkerMsg::Finished(_) => {}
                WorkerMsg::Failed(e) => {
                    self.export_error = Some(e.clone());
                    self.export_logs.push(LogLine {
                        level: LogLevel::Error,
                        text: e,
                        at_secs: 0.0,
                    });
                    self.export_state = RunState::Failed;
                }
            }
        }
        if let Some(done) = &self.export_done {
            match done.try_recv() {
                Ok(Ok(_artifacts)) => {
                    self.export_state = RunState::Finished;
                    self.toast("Export complete.");
                    self.export_done = None;
                    self.export_rx = None;
                }
                Ok(Err(e)) => {
                    self.export_error = Some(e.clone());
                    self.export_logs.push(LogLine {
                        level: LogLevel::Error,
                        text: e,
                        at_secs: 0.0,
                    });
                    self.export_state = RunState::Failed;
                    self.export_done = None;
                    self.export_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    if matches!(self.export_state, RunState::Preparing | RunState::Running) {
                        self.export_state = RunState::Failed;
                        self.export_error = Some("The export worker stopped unexpectedly.".into());
                    }
                    self.export_done = None;
                    self.export_rx = None;
                }
            }
        }
    }

    fn settings_page(&mut self, ui: &mut Ui) {
        ui.columns(2, |cols| {
            theme::card().show(&mut cols[0], |ui| {
                theme::section(ui, "Defaults");
                ui.label(
                    RichText::new(
                        "These values seed every new fine-tune. The current run's settings live \
                         on the Fine-tune page.",
                    )
                    .size(11.5)
                    .color(theme::MUTED),
                );
                ui.add_space(8.0);
                egui::Grid::new("settings-grid")
                    .num_columns(2)
                    .spacing([14.0, 8.0])
                    .show(ui, |ui| {
                        row_label(ui, "Output directory");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.settings.output_dir)
                                .desired_width(220.0),
                        );
                        ui.end_row();
                        row_label(ui, "Export directory");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.settings.export_out)
                                .desired_width(220.0),
                        );
                        ui.end_row();
                        row_label(ui, "Seed");
                        ui.add(egui::DragValue::new(&mut self.settings.seed).speed(1.0));
                        ui.end_row();
                        row_label(ui, "Grad-norm clip");
                        ui.add(
                            egui::DragValue::new(&mut self.settings.max_grad_norm)
                                .range(0.0..=1e6)
                                .speed(0.1)
                                .max_decimals(2),
                        );
                        ui.end_row();
                    });
                ui.add_space(8.0);
                ui.label(
                    RichText::new(format!(
                        "Settings file: {}",
                        settings::config_path()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| "unavailable on this system".into())
                    ))
                    .size(10.5)
                    .color(theme::FAINT),
                );
                if let Some(warning) = &self.save_warning {
                    ui.label(RichText::new(warning).size(10.5).color(theme::AMBER));
                }
            });

            theme::card().show(&mut cols[1], |ui| {
                theme::section(ui, "About");
                ui.label(
                    RichText::new(format!("T4 Studio {}", env!("CARGO_PKG_VERSION")))
                        .size(16.0)
                        .strong()
                        .color(theme::TEXT),
                );
                ui.label(
                    RichText::new(
                        "A native desktop front-end for the T4 training engine. Tensors, \
                         autograd, optimizers and the CUDA layer are all implemented in Rust in \
                         this repository.",
                    )
                    .size(11.5)
                    .color(theme::MUTED),
                );
                ui.add_space(10.0);
                theme::divider(ui);
                for (k, v) in [
                    ("Engine", "t4-trainer (Rust, CPU reference backend)"),
                    ("Formats", "HF safetensors in, GGUF / HF out"),
                    ("Platforms", "Windows, macOS, Linux"),
                    ("License", "MIT"),
                ] {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(k).size(11.0).color(theme::FAINT));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(RichText::new(v).size(11.0).color(theme::TEXT));
                        });
                    });
                }
                ui.add_space(10.0);
                ui.label(
                    RichText::new(
                        "The CLI exposes the same engine: t4 train, t4 generate, t4 export, \
                         t4 demo.",
                    )
                    .size(10.5)
                    .color(theme::FAINT),
                );
            });
        });
    }

    fn toast_layer(&mut self, ctx: &egui::Context) {
        let Some((text, at)) = &self.toast else {
            return;
        };
        if at.elapsed() > Duration::from_secs(4) {
            self.toast = None;
            return;
        }
        egui::Area::new(egui::Id::new("toast"))
            .anchor(Align2::RIGHT_TOP, Vec2::new(-18.0, 18.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::none()
                    .fill(theme::SURFACE_HI)
                    .stroke(Stroke::new(1.0_f32, theme::ACCENT_SOFT))
                    .rounding(Rounding::same(10.0))
                    .inner_margin(Margin::symmetric(14.0, 10.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (rect, _) =
                                ui.allocate_exact_size(Vec2::splat(15.0), Sense::hover());
                            theme::icon(ui.painter(), rect, Icon::Check, theme::ACCENT);
                            ui.label(RichText::new(text).size(11.5).color(theme::TEXT));
                        });
                    });
            });
        ctx.request_repaint_after(Duration::from_millis(200));
    }
}

// ---------------------------------------------------------------------------
// eframe App
// ---------------------------------------------------------------------------

impl eframe::App for StudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.draw(ctx);
    }
}

impl StudioApp {
    fn draw(&mut self, ctx: &egui::Context) {
        let settings_before = serde_json::to_string(&self.settings).unwrap_or_default();
        self.drain_worker();
        self.drain_export();
        self.inspect_inputs();

        self.sidebar(ctx);

        egui::CentralPanel::default()
            .frame(
                egui::Frame::none()
                    .fill(theme::BG)
                    .inner_margin(Margin::symmetric(26.0, 20.0)),
            )
            .show(ctx, |ui| {
                self.header(ui);
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.page {
                        Page::Dashboard => self.dashboard(ui),
                        Page::FineTune => self.finetune(ui),
                        Page::Export => self.export_page(ui),
                        Page::Settings => self.settings_page(ui),
                    });
            });

        // File picker modal.
        let mut picked = None;
        let mut close = false;
        if let Some((target, picker)) = self.picker.as_mut() {
            if let Some(path) = picker.show(ctx) {
                picked = Some((*target, path));
            }
            close = !picker.open;
        }
        if let Some((target, path)) = picked {
            self.apply_pick(target, path);
            self.picker = None;
        } else if close {
            self.picker = None;
        }

        self.toast_layer(ctx);

        if self.running() {
            ctx.request_repaint_after(Duration::from_millis(120));
        }
        if matches!(self.export_state, RunState::Preparing | RunState::Running) {
            ctx.request_repaint_after(Duration::from_millis(120));
        }
        if serde_json::to_string(&self.settings).unwrap_or_default() != settings_before {
            self.settings_dirty = true;
        }
        if self.settings_dirty {
            if let Err(e) = settings::save(&self.settings) {
                self.save_warning = Some(e);
            }
            self.settings_dirty = false;
        }
    }
}

// ---------------------------------------------------------------------------
// Small UI helpers
// ---------------------------------------------------------------------------

fn path_field(ui: &mut Ui, label: &str, value: &mut String, hint: &str) -> bool {
    ui.horizontal(|ui| {
        inline_icon(ui, Icon::Folder, theme::FAINT, 12.0);
        ui.label(
            RichText::new(label)
                .text_style(TextStyle::Small)
                .color(theme::MUTED),
        );
    });
    let mut browse = false;
    ui.horizontal(|ui| {
        let width = (ui.available_width() - 78.0).max(120.0);
        ui.add(
            egui::TextEdit::singleline(value)
                .desired_width(width)
                .hint_text(hint)
                .font(FontId::new(11.5, FontFamily::Monospace)),
        );
        browse = ui
            .add(
                egui::Button::new(RichText::new("Browse").size(11.5).color(theme::TEXT))
                    .fill(theme::SURFACE_HI)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                    .rounding(Rounding::same(7.0))
                    .min_size(Vec2::new(66.0, 28.0)),
            )
            .clicked();
    });
    browse
}

fn row_label(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(11.5).color(theme::MUTED));
}

fn inline_icon(ui: &mut Ui, kind: Icon, color: Color32, size: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    theme::icon(ui.painter(), rect, kind, color);
}

fn small_badge(ui: &mut Ui, text: &str, color: Color32) {
    let galley = ui.painter().layout_no_wrap(
        text.to_string(),
        FontId::new(10.0, FontFamily::Proportional),
        color,
    );
    let size = galley.size() + Vec2::new(14.0, 6.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect_filled(
        rect,
        Rounding::same(6.0),
        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 18),
    );
    ui.painter()
        .galley(rect.min + Vec2::new(7.0, 3.0), galley, color);
}

fn segmented(ui: &mut Ui, current: &mut String) {
    let width = (ui.available_width() - 12.0) / 3.0;
    ui.horizontal(|ui| {
        for (key, label) in [("lora", "LoRA"), ("qlora", "QLoRA"), ("full", "Full")] {
            let selected = current == key;
            let text_color = if selected {
                theme::ACCENT
            } else {
                theme::MUTED
            };
            let button =
                egui::Button::new(RichText::new(label).size(12.0).color(text_color).strong())
                    .fill(if selected {
                        theme::ACCENT_SOFT
                    } else {
                        theme::SURFACE_HI
                    })
                    .stroke(Stroke::new(
                        1.0_f32,
                        if selected {
                            theme::ACCENT
                        } else {
                            theme::BORDER
                        },
                    ))
                    .rounding(Rounding::same(8.0))
                    .min_size(Vec2::new(width, 32.0));
            if ui.add(button).clicked() {
                *current = key.to_string();
            }
        }
    });
}

fn stat_card(ui: &mut Ui, label: &str, value: String, hint: String) {
    theme::card().show(ui, |ui| {
        ui.label(
            RichText::new(label.to_uppercase())
                .text_style(TextStyle::Name("section".into()))
                .color(theme::FAINT),
        );
        ui.add_space(2.0);
        ui.label(RichText::new(value).size(19.0).strong().color(theme::TEXT));
        ui.label(RichText::new(hint).size(10.5).color(theme::MUTED));
    });
}

fn fmt_duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "—".into();
    }
    let secs = secs.round() as u64;
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{}h {:02}m", secs / 3600, (secs % 3600) / 60)
    }
}

/// A small geometric T4 mark for the dashboard hero.
fn draw_monogram(painter: &egui::Painter, rect: Rect) {
    painter.rect_filled(rect, Rounding::same(14.0), theme::SURFACE_HI);
    painter.rect_stroke(
        rect,
        Rounding::same(14.0),
        Stroke::new(1.0_f32, theme::BORDER),
    );
    let inner = rect.shrink(18.0);
    let bar = inner.height() * 0.10;
    // "T"
    let t_left = inner.left();
    let t_top = inner.top() + inner.height() * 0.16;
    painter.rect_filled(
        Rect::from_min_size(
            egui::pos2(t_left, t_top),
            Vec2::new(inner.width() * 0.34, bar),
        ),
        Rounding::same(2.0),
        theme::ACCENT,
    );
    painter.rect_filled(
        Rect::from_min_size(
            egui::pos2(t_left + inner.width() * 0.14, t_top),
            Vec2::new(bar, inner.height() * 0.52),
        ),
        Rounding::same(2.0),
        theme::ACCENT,
    );
    // "4"
    let x = inner.left() + inner.width() * 0.56;
    painter.rect_filled(
        Rect::from_min_size(egui::pos2(x, t_top), Vec2::new(bar, inner.height() * 0.52)),
        Rounding::same(2.0),
        theme::ACCENT,
    );
    painter.rect_filled(
        Rect::from_min_size(
            egui::pos2(x + inner.width() * 0.20, t_top),
            Vec2::new(bar, inner.height() * 0.52),
        ),
        Rounding::same(2.0),
        theme::ACCENT,
    );
    painter.rect_filled(
        Rect::from_min_size(
            egui::pos2(x - inner.width() * 0.02, t_top + inner.height() * 0.24),
            Vec2::new(inner.width() * 0.26, bar),
        ),
        Rounding::same(2.0),
        theme::ACCENT,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx() -> egui::Context {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        ctx
    }

    fn render_all(app: &mut StudioApp, ctx: &egui::Context) {
        for page in [
            Page::Dashboard,
            Page::FineTune,
            Page::Export,
            Page::Settings,
        ] {
            app.page = page;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    egui::Pos2::ZERO,
                    Vec2::new(1240.0, 840.0),
                )),
                ..Default::default()
            };
            let output = ctx.run(input, |ctx| app.draw(ctx));
            assert!(
                !output.shapes.is_empty(),
                "page {page:?} produced no shapes"
            );
        }
    }

    #[test]
    fn renders_every_page_empty() {
        let ctx = test_ctx();
        let mut app = StudioApp::with_context(&ctx);
        app.settings = Settings::default();
        app.inspect_inputs();
        render_all(&mut app, &ctx);
    }

    #[test]
    fn renders_every_page_with_demo_and_live_progress() {
        let dir = std::env::temp_dir().join(format!("t4-studio-ui-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        pipeline::create_demo_workspace(&dir).unwrap();

        let ctx = test_ctx();
        let mut app = StudioApp::with_context(&ctx);
        app.settings = Settings::default();
        app.settings.use_demo_workspace(&dir);
        app.inspect_inputs();
        app.state = RunState::Running;
        app.stage = "Training · epoch 1/3".into();
        app.losses = (0..5_000).map(|i| 5.0 - i as f64 * 0.0002).collect();
        app.progress = Some(Progress {
            epoch: 1,
            epochs: 3,
            micro_step: 5_000,
            total_micros: 5_000,
            optimizer_step: 2_500,
            total_steps: 2_500,
            loss: 4.0,
            elapsed_secs: 2.4,
            tokens_per_sec: 410.0,
        });
        app.logs.push(LogLine {
            level: LogLevel::Ok,
            text: "Loaded demo checkpoint".into(),
            at_secs: 0.2,
        });
        render_all(&mut app, &ctx);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
