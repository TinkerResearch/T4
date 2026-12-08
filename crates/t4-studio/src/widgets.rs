//! Reusable Studio widgets: the live loss chart, the in-app file browser
//! and the log console.

use std::path::{Path, PathBuf};

use eframe::egui::{
    self, Align2, Color32, FontFamily, FontId, Pos2, Rect, Response, Rounding, Sense, Shape,
    Stroke, Ui, Vec2,
};

use crate::pipeline::{LogLevel, LogLine};
use crate::theme;

/// A live loss curve with a smoothed accent line, a soft fill, gridlines
/// and a hover read-out. No plot crate: this is ~80 lines of painter code
/// and matches the rest of the app exactly.
pub fn loss_chart(ui: &mut Ui, losses: &[f64], height: f32) -> Response {
    let width = ui.available_width();
    let (response, painter) = ui.allocate_painter(Vec2::new(width, height), Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, Rounding::same(10.0), theme::SURFACE_HI);
    painter.rect_stroke(
        rect,
        Rounding::same(10.0),
        Stroke::new(1.0_f32, theme::BORDER_SOFT),
    );

    let plot = rect.shrink2(Vec2::new(14.0, 12.0));
    // Grid.
    for i in 0..=3 {
        let y = plot.top() + plot.height() * i as f32 / 3.0;
        painter.line_segment(
            [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
            Stroke::new(1.0_f32, theme::BORDER_SOFT),
        );
    }

    if losses.len() < 2 {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            if losses.is_empty() {
                "The loss curve appears after the first batch"
            } else {
                "Waiting for the next batch…"
            },
            FontId::new(12.0, FontFamily::Proportional),
            theme::FAINT,
        );
        return response;
    }

    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in losses {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return response;
    }
    if (hi - lo).abs() < 1e-9 {
        lo -= 0.5;
        hi += 0.5;
    }
    let pad = (hi - lo) * 0.10;
    let (lo, hi) = (lo - pad, hi + pad);

    // Keep the chart responsive on long runs: draw at most ~1,200 samples,
    // always keeping the most recent loss.
    const MAX_POINTS: usize = 1_200;
    let sampled: Vec<f64> = if losses.len() > MAX_POINTS {
        let stride = losses.len().div_ceil(MAX_POINTS);
        let mut v: Vec<f64> = losses.iter().step_by(stride).copied().collect();
        if let Some(last) = losses.last() {
            v.push(*last);
        }
        v
    } else {
        losses.to_vec()
    };
    let losses = &sampled;
    let n = losses.len();
    let x_at = |i: usize| plot.left() + plot.width() * i as f32 / (n - 1) as f32;
    let y_at = |v: f64| {
        let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0) as f32;
        plot.bottom() - t * plot.height()
    };

    // Smoothed line (window 6) over the raw micro-losses.
    let smooth: Vec<f64> = (0..n)
        .map(|i| {
            let start = i.saturating_sub(5);
            let window = &losses[start..=i];
            window.iter().sum::<f64>() / window.len() as f64
        })
        .collect();

    // Soft fill under the smoothed curve, one trapezoid per segment.
    let fill = Color32::from_rgba_unmultiplied(
        theme::ACCENT.r(),
        theme::ACCENT.g(),
        theme::ACCENT.b(),
        22,
    );
    for i in 1..n {
        let (x0, x1) = (x_at(i - 1), x_at(i));
        let (y0, y1) = (y_at(smooth[i - 1]), y_at(smooth[i]));
        painter.add(Shape::convex_polygon(
            vec![
                Pos2::new(x0, y0),
                Pos2::new(x1, y1),
                Pos2::new(x1, plot.bottom()),
                Pos2::new(x0, plot.bottom()),
            ],
            fill,
            Stroke::NONE,
        ));
    }

    // Raw curve, faint.
    let raw: Vec<Pos2> = (0..n)
        .map(|i| Pos2::new(x_at(i), y_at(losses[i])))
        .collect();
    painter.add(Shape::line(
        raw,
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 18)),
    ));

    // Smoothed curve, accent.
    let line: Vec<Pos2> = (0..n)
        .map(|i| Pos2::new(x_at(i), y_at(smooth[i])))
        .collect();
    let last = *line.last().unwrap();
    painter.add(Shape::line(line, Stroke::new(1.8_f32, theme::ACCENT)));
    painter.circle_filled(last, 3.2, theme::ACCENT);

    // Axis labels.
    painter.text(
        Pos2::new(plot.left(), plot.top()),
        Align2::LEFT_TOP,
        format!("{:.3}", hi),
        FontId::new(9.5, FontFamily::Monospace),
        theme::FAINT,
    );
    painter.text(
        Pos2::new(plot.left(), plot.bottom()),
        Align2::LEFT_BOTTOM,
        format!("{:.3}", lo),
        FontId::new(9.5, FontFamily::Monospace),
        theme::FAINT,
    );
    painter.text(
        Pos2::new(plot.right(), plot.bottom()),
        Align2::RIGHT_BOTTOM,
        format!("{} batches", n),
        FontId::new(9.5, FontFamily::Monospace),
        theme::FAINT,
    );

    // Hover read-out.
    if let Some(pos) = response.hover_pos() {
        if plot.contains(pos) {
            let frac = ((pos.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
            let idx = ((frac * (n - 1) as f32).round() as usize).min(n - 1);
            let x = x_at(idx);
            let y = y_at(losses[idx]);
            painter.line_segment(
                [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
                Stroke::new(1.0_f32, theme::BORDER),
            );
            painter.circle_filled(Pos2::new(x, y), 3.5, theme::TEXT);
            let label = format!("batch {}  loss {:.4}", idx + 1, losses[idx]);
            let galley = painter.layout_no_wrap(
                label,
                FontId::new(10.5, FontFamily::Monospace),
                theme::TEXT,
            );
            let size = galley.size() + Vec2::new(14.0, 8.0);
            let mut origin = Pos2::new(x + 10.0, plot.top() + 6.0);
            if origin.x + size.x > rect.right() {
                origin.x = x - size.x - 10.0;
            }
            let box_rect = Rect::from_min_size(origin, size);
            painter.rect_filled(box_rect, Rounding::same(6.0), theme::BG);
            painter.rect_stroke(
                box_rect,
                Rounding::same(6.0),
                Stroke::new(1.0_f32, theme::BORDER),
            );
            painter.galley(origin + Vec2::new(7.0, 4.0), galley, theme::TEXT);
        }
    }
    response
}

// ---------------------------------------------------------------------------
// Log console
// ---------------------------------------------------------------------------

pub fn log_view(ui: &mut Ui, lines: &[LogLine], height: f32) {
    egui::Frame::none()
        .fill(Color32::from_rgb(0x08, 0x0B, 0x0E))
        .stroke(Stroke::new(1.0_f32, theme::BORDER_SOFT))
        .rounding(Rounding::same(10.0))
        .inner_margin(egui::Margin::same(12.0))
        .show(ui, |ui| {
            ui.set_min_height(height);
            ui.set_max_height(height);
            egui::ScrollArea::vertical()
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if lines.is_empty() {
                        ui.label(
                            egui::RichText::new(
                                "The run log appears here. Start a fine-tune to see each stage.",
                            )
                            .text_style(egui::TextStyle::Small)
                            .color(theme::FAINT)
                            .italics(),
                        );
                        return;
                    }
                    for line in lines {
                        let color = match line.level {
                            LogLevel::Info => theme::MUTED,
                            LogLevel::Ok => theme::ACCENT,
                            LogLevel::Warn => theme::AMBER,
                            LogLevel::Error => theme::RED,
                        };
                        ui.label(
                            egui::RichText::new(format!("{:>7.1}s  {}", line.at_secs, line.text))
                                .font(FontId::new(11.5, FontFamily::Monospace))
                                .color(color),
                        );
                    }
                });
        });
}

// ---------------------------------------------------------------------------
// File browser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickerMode {
    Directory,
    File,
}

struct Entry {
    name: String,
    path: PathBuf,
    is_dir: bool,
}

pub struct FilePicker {
    pub open: bool,
    title: String,
    mode: PickerMode,
    extensions: Vec<String>,
    dir: PathBuf,
    entries: Vec<Entry>,
    dirty: bool,
    selected: Option<PathBuf>,
}

impl FilePicker {
    pub fn directory(title: impl Into<String>, start: impl AsRef<Path>) -> Self {
        FilePicker {
            open: false,
            title: title.into(),
            mode: PickerMode::Directory,
            extensions: Vec::new(),
            dir: normalize_start(start.as_ref()),
            entries: Vec::new(),
            dirty: true,
            selected: None,
        }
    }

    pub fn file(title: impl Into<String>, start: impl AsRef<Path>, extensions: &[&str]) -> Self {
        FilePicker {
            open: false,
            title: title.into(),
            mode: PickerMode::File,
            extensions: extensions.iter().map(|s| s.to_lowercase()).collect(),
            dir: normalize_start(start.as_ref()),
            entries: Vec::new(),
            dirty: true,
            selected: None,
        }
    }

    fn refresh(&mut self) {
        self.entries.clear();
        if let Ok(read) = std::fs::read_dir(&self.dir) {
            for entry in read.flatten() {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') && name != ".env" {
                    continue;
                }
                let is_dir = path.is_dir();
                if !is_dir && self.mode == PickerMode::File && !self.extensions.is_empty() {
                    let ext = path
                        .extension()
                        .map(|e| e.to_string_lossy().to_lowercase())
                        .unwrap_or_default();
                    if !self.extensions.contains(&ext) {
                        continue;
                    }
                }
                self.entries.push(Entry { name, path, is_dir });
            }
        }
        self.entries.sort_by(|a, b| {
            b.is_dir
                .cmp(&a.is_dir)
                .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
        });
        self.dirty = false;
    }

    /// Render the modal. Returns a path exactly once, when confirmed.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<PathBuf> {
        if !self.open {
            return None;
        }
        if self.dirty {
            self.refresh();
        }
        let mut open = self.open;
        let mut chosen = None;
        egui::Window::new(self.title.clone())
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_size(Vec2::new(620.0, 460.0))
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .frame(
                egui::Frame::none()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                    .rounding(Rounding::same(12.0))
                    .inner_margin(egui::Margin::same(16.0)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if theme::ghost_button(ui, "↑ Up").clicked() {
                        if let Some(parent) = self.dir.parent() {
                            self.dir = parent.to_path_buf();
                            self.dirty = true;
                        }
                    }
                    ui.label(
                        egui::RichText::new(compact_path(&self.dir))
                            .font(FontId::new(11.5, FontFamily::Monospace))
                            .color(theme::MUTED),
                    );
                });
                ui.add_space(6.0);
                theme::divider(ui);
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .max_height(320.0)
                    .show(ui, |ui| {
                        let entries: Vec<(String, PathBuf, bool)> = self
                            .entries
                            .iter()
                            .map(|e| (e.name.clone(), e.path.clone(), e.is_dir))
                            .collect();
                        for (name, path, is_dir) in entries {
                            let label = if is_dir {
                                format!("▸  {name}/")
                            } else {
                                format!("   {name}")
                            };
                            let selected = self.selected.as_ref() == Some(&path);
                            let color = if is_dir { theme::TEXT } else { theme::MUTED };
                            let resp = ui.add(
                                egui::Button::new(
                                    egui::RichText::new(label)
                                        .font(FontId::new(12.5, FontFamily::Monospace))
                                        .color(color),
                                )
                                .fill(if selected {
                                    theme::ACCENT_SOFT
                                } else {
                                    Color32::TRANSPARENT
                                })
                                .stroke(Stroke::NONE)
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(ui.available_width(), 26.0)),
                            );
                            if resp.clicked() {
                                if is_dir {
                                    self.dir = path;
                                    self.selected = None;
                                    self.dirty = true;
                                } else {
                                    self.selected = Some(path);
                                }
                            }
                        }
                        if self.entries.is_empty() {
                            ui.add_space(10.0);
                            ui.label(
                                egui::RichText::new("This folder is empty.")
                                    .color(theme::FAINT)
                                    .italics(),
                            );
                        }
                    });
                ui.add_space(8.0);
                theme::divider(ui);
                ui.horizontal(|ui| {
                    let can_use_dir = self.mode == PickerMode::Directory;
                    if can_use_dir && theme::primary_button(ui, "Use this folder", true).clicked() {
                        chosen = Some(self.dir.clone());
                    }
                    if let Some(sel) = &self.selected {
                        if theme::primary_button(ui, "Select file", true).clicked() {
                            chosen = Some(sel.clone());
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::ghost_button(ui, "Cancel").clicked() {
                            self.open = false;
                        }
                    });
                });
            });
        if chosen.is_some() || !open {
            self.open = false;
        }
        chosen
    }
}

fn normalize_start(start: &Path) -> PathBuf {
    if start.is_dir() {
        return start.to_path_buf();
    }
    if let Some(parent) = start.parent() {
        if parent.is_dir() {
            return parent.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// Shorten a path from the left so it fits a single line.
fn compact_path(path: &Path) -> String {
    let s = path.to_string_lossy().into_owned();
    if s.chars().count() <= 70 {
        return s;
    }
    let tail: String = s
        .chars()
        .rev()
        .take(64)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("…{tail}")
}
