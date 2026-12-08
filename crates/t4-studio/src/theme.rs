//! T4 Studio's visual language: a restrained dark palette, soft cards,
//! hairline borders and one emerald accent. Everything here is drawn from
//! the same six colours so the app reads as one product rather than a
//! pile of widgets.

use egui::{
    epaint::PathShape, Align2, Color32, FontFamily, FontId, Frame, Margin, Pos2, Rect, Response,
    Rounding, Sense, Stroke, TextStyle, Ui, Vec2,
};

// -- palette ---------------------------------------------------------------
pub const BG: Color32 = Color32::from_rgb(0x0A, 0x0E, 0x12);
pub const SIDEBAR: Color32 = Color32::from_rgb(0x0D, 0x12, 0x17);
pub const SURFACE: Color32 = Color32::from_rgb(0x12, 0x18, 0x1E);
pub const SURFACE_HI: Color32 = Color32::from_rgb(0x18, 0x20, 0x27);
pub const BORDER: Color32 = Color32::from_rgb(0x23, 0x2C, 0x34);
pub const BORDER_SOFT: Color32 = Color32::from_rgb(0x1B, 0x23, 0x2A);
pub const TEXT: Color32 = Color32::from_rgb(0xE8, 0xEF, 0xF4);
pub const MUTED: Color32 = Color32::from_rgb(0x8B, 0x99, 0xA5);
pub const FAINT: Color32 = Color32::from_rgb(0x5B, 0x67, 0x71);
pub const ACCENT: Color32 = Color32::from_rgb(0x3D, 0xDC, 0x97);
pub const ACCENT_SOFT: Color32 = Color32::from_rgb(0x1E, 0x4D, 0x3B);
pub const AMBER: Color32 = Color32::from_rgb(0xE9, 0xB4, 0x4C);
pub const RED: Color32 = Color32::from_rgb(0xF0, 0x6B, 0x6B);

/// Install the global style. Called once at startup.
pub fn install(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    let mut v = egui::Visuals::dark();
    v.panel_fill = BG;
    v.window_fill = SURFACE;
    v.extreme_bg_color = Color32::from_rgb(0x08, 0x0B, 0x0E);
    v.faint_bg_color = SURFACE;
    v.code_bg_color = SURFACE_HI;
    v.window_stroke = Stroke::new(1.0_f32, BORDER);
    v.window_rounding = Rounding::same(12.0);
    v.menu_rounding = Rounding::same(10.0);
    v.popup_shadow = egui::epaint::Shadow {
        offset: Vec2::new(0.0, 8.0),
        blur: 24.0,
        spread: 0.0,
        color: Color32::from_black_alpha(120),
    };
    v.window_shadow = v.popup_shadow;
    v.selection.bg_fill = ACCENT_SOFT;
    v.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    v.hyperlink_color = ACCENT;
    v.slider_trailing_fill = true;

    v.widgets.noninteractive.bg_fill = SURFACE;
    v.widgets.noninteractive.weak_bg_fill = SURFACE;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SOFT);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    v.widgets.noninteractive.rounding = Rounding::same(8.0);

    v.widgets.inactive.bg_fill = SURFACE_HI;
    v.widgets.inactive.weak_bg_fill = SURFACE_HI;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    v.widgets.inactive.rounding = Rounding::same(8.0);

    v.widgets.hovered.bg_fill = Color32::from_rgb(0x1E, 0x28, 0x30);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(0x1E, 0x28, 0x30);
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT_SOFT);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT);
    v.widgets.hovered.rounding = Rounding::same(8.0);

    v.widgets.active.bg_fill = ACCENT_SOFT;
    v.widgets.active.weak_bg_fill = ACCENT_SOFT;
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.active.fg_stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.active.rounding = Rounding::same(8.0);

    v.widgets.open.bg_fill = SURFACE_HI;
    v.widgets.open.weak_bg_fill = SURFACE_HI;
    v.widgets.open.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.open.fg_stroke = Stroke::new(1.0_f32, TEXT);
    v.widgets.open.rounding = Rounding::same(8.0);

    style.visuals = v;
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 7.0);
    style.spacing.interact_size = Vec2::new(0.0, 30.0);
    style.spacing.indent = 18.0;
    style.text_styles = [
        (
            TextStyle::Heading,
            FontId::new(24.0, FontFamily::Proportional),
        ),
        (TextStyle::Body, FontId::new(14.0, FontFamily::Proportional)),
        (
            TextStyle::Button,
            FontId::new(14.0, FontFamily::Proportional),
        ),
        (
            TextStyle::Small,
            FontId::new(12.0, FontFamily::Proportional),
        ),
        (
            TextStyle::Monospace,
            FontId::new(12.5, FontFamily::Monospace),
        ),
        (
            TextStyle::Name("section".into()),
            FontId::new(11.0, FontFamily::Proportional),
        ),
        (
            TextStyle::Name("metric".into()),
            FontId::new(22.0, FontFamily::Monospace),
        ),
    ]
    .into();
    ctx.set_style(style);
}

/// A standard content card.
pub fn card() -> Frame {
    Frame::none()
        .fill(SURFACE)
        .stroke(Stroke::new(1.0_f32, BORDER_SOFT))
        .rounding(Rounding::same(12.0))
        .inner_margin(Margin::same(18.0))
}

/// Uppercase section label with a short accent rule.
pub fn section(ui: &mut Ui, text: &str) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(14.0, 2.0), Sense::hover());
        ui.painter().rect_filled(rect, Rounding::same(1.0), ACCENT);
        ui.add_space(2.0);
        ui.label(
            egui::RichText::new(text.to_uppercase())
                .text_style(TextStyle::Name("section".into()))
                .color(MUTED),
        );
    });
    ui.add_space(4.0);
}

/// Small field label above an input.
pub fn field_label(ui: &mut Ui, text: &str) {
    ui.label(
        egui::RichText::new(text)
            .text_style(TextStyle::Small)
            .color(MUTED),
    );
}

/// A rounded status pill with a leading dot.
pub fn pill(ui: &mut Ui, text: &str, color: Color32) {
    let font = FontId::new(11.5, FontFamily::Proportional);
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), font.clone(), color);
    let size = Vec2::new(galley.size().x + 28.0, 22.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect_filled(
        rect,
        Rounding::same(11.0),
        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 24),
    );
    ui.painter().rect_stroke(
        rect,
        Rounding::same(11.0),
        Stroke::new(
            1.0_f32,
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 70),
        ),
    );
    let dot = Pos2::new(rect.left() + 11.0, rect.center().y);
    ui.painter().circle_filled(dot, 3.0, color);
    ui.painter().galley(
        Pos2::new(rect.left() + 19.0, rect.center().y - galley.size().y / 2.0),
        galley,
        color,
    );
}

/// Hairline divider.
pub fn divider(ui: &mut Ui) {
    ui.add_space(2.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter()
        .rect_filled(rect, Rounding::same(0.0), BORDER_SOFT);
    ui.add_space(2.0);
}

/// A labelled metric block: small muted label, large monospace value.
pub fn metric(ui: &mut Ui, label: &str, value: &str, hint: Option<&str>) {
    ui.vertical(|ui| {
        ui.label(
            egui::RichText::new(label.to_uppercase())
                .text_style(TextStyle::Name("section".into()))
                .color(FAINT),
        );
        ui.add_space(1.0);
        ui.label(
            egui::RichText::new(value)
                .text_style(TextStyle::Name("metric".into()))
                .color(TEXT),
        );
        if let Some(hint) = hint {
            ui.label(
                egui::RichText::new(hint)
                    .text_style(TextStyle::Small)
                    .color(FAINT),
            );
        }
    });
}

/// Primary action button (filled accent).
pub fn primary_button(ui: &mut Ui, text: &str, enabled: bool) -> Response {
    let fill = if enabled { ACCENT } else { SURFACE_HI };
    let text_color = if enabled {
        Color32::from_rgb(0x04, 0x14, 0x0D)
    } else {
        FAINT
    };
    let stroke = if enabled {
        Stroke::new(0.0_f32, Color32::TRANSPARENT)
    } else {
        Stroke::new(1.0_f32, BORDER)
    };
    ui.add_enabled(
        enabled,
        egui::Button::new(
            egui::RichText::new(text)
                .text_style(TextStyle::Button)
                .color(text_color)
                .strong(),
        )
        .fill(fill)
        .stroke(stroke)
        .rounding(Rounding::same(9.0))
        .min_size(Vec2::new(0.0, 36.0)),
    )
}

/// Secondary action button (outlined).
pub fn ghost_button(ui: &mut Ui, text: &str) -> Response {
    ui.add(
        egui::Button::new(
            egui::RichText::new(text)
                .text_style(TextStyle::Button)
                .color(TEXT),
        )
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .rounding(Rounding::same(9.0))
        .min_size(Vec2::new(0.0, 34.0)),
    )
}

/// Icons, drawn with primitives so they inherit the palette exactly.
#[derive(Clone, Copy)]
pub enum Icon {
    Dashboard,
    Train,
    Export,
    Settings,
    Folder,
    Play,
    Stop,
    Cpu,
    Check,
    Warn,
}

pub fn icon(painter: &egui::Painter, rect: Rect, kind: Icon, color: Color32) {
    let s = rect.width().min(rect.height());
    let c = rect.center();
    let w = (s * 0.09).max(1.4);
    let stroke = Stroke::new(w, color);
    let r = |dx: f32, dy: f32| Pos2::new(c.x + dx * s, c.y + dy * s);
    match kind {
        Icon::Dashboard => {
            let g = s * 0.30;
            for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let center = Pos2::new(c.x + dx * g * 0.55, c.y + dy * g * 0.55);
                painter.rect_filled(
                    Rect::from_center_size(center, Vec2::splat(s * 0.30)),
                    Rounding::same(s * 0.06),
                    color,
                );
            }
        }
        Icon::Train => {
            for (i, y) in [-0.24f32, 0.0, 0.24].iter().enumerate() {
                painter.line_segment([r(-0.34, *y), r(0.34, *y)], Stroke::new(w * 0.8, color));
                let x = [-0.16f32, 0.14, -0.02][i];
                painter.circle_filled(r(x, *y), s * 0.075, color);
            }
        }
        Icon::Export => {
            let body = Rect::from_min_max(r(-0.30, -0.02), r(0.30, 0.30));
            painter.rect_stroke(body, Rounding::same(s * 0.05), stroke);
            painter.line_segment([r(0.0, 0.20), r(0.0, -0.28)], stroke);
            painter.line_segment([r(-0.13, -0.14), r(0.0, -0.29)], stroke);
            painter.line_segment([r(0.13, -0.14), r(0.0, -0.29)], stroke);
        }
        Icon::Settings => {
            painter.circle_stroke(c, s * 0.13, stroke);
            for i in 0..8 {
                let a = std::f32::consts::TAU * i as f32 / 8.0;
                let p0 = Pos2::new(c.x + a.cos() * s * 0.24, c.y + a.sin() * s * 0.24);
                let p1 = Pos2::new(c.x + a.cos() * s * 0.32, c.y + a.sin() * s * 0.32);
                painter.line_segment([p0, p1], stroke);
            }
        }
        Icon::Folder => {
            let body = Rect::from_min_max(r(-0.32, -0.16), r(0.32, 0.22));
            painter.rect_stroke(body, Rounding::same(s * 0.05), stroke);
            painter.line_segment([r(-0.32, -0.16), r(-0.32, -0.26)], stroke);
            painter.line_segment([r(-0.32, -0.26), r(-0.08, -0.26)], stroke);
            painter.line_segment([r(-0.08, -0.26), r(0.0, -0.16)], stroke);
        }
        Icon::Play => {
            let pts = vec![r(-0.14, -0.24), r(0.26, 0.0), r(-0.14, 0.24)];
            painter.add(PathShape::convex_polygon(pts, color, Stroke::NONE));
        }
        Icon::Stop => {
            painter.rect_filled(
                Rect::from_center_size(c, Vec2::splat(s * 0.40)),
                Rounding::same(s * 0.05),
                color,
            );
        }
        Icon::Cpu => {
            painter.rect_stroke(
                Rect::from_center_size(c, Vec2::splat(s * 0.44)),
                Rounding::same(s * 0.06),
                stroke,
            );
            painter.rect_filled(
                Rect::from_center_size(c, Vec2::splat(s * 0.16)),
                Rounding::same(s * 0.03),
                color,
            );
            for d in [-0.32f32, -0.11, 0.11, 0.32] {
                painter.line_segment([r(d, -0.30), r(d, -0.38)], stroke);
                painter.line_segment([r(d, 0.30), r(d, 0.38)], stroke);
                painter.line_segment([r(-0.30, d), r(-0.38, d)], stroke);
                painter.line_segment([r(0.30, d), r(0.38, d)], stroke);
            }
        }
        Icon::Check => {
            painter.line_segment([r(-0.24, 0.02), r(-0.05, 0.22)], stroke);
            painter.line_segment([r(-0.05, 0.22), r(0.26, -0.20)], stroke);
        }
        Icon::Warn => {
            painter.line_segment([r(0.0, -0.28), r(-0.30, 0.26)], stroke);
            painter.line_segment([r(0.0, -0.28), r(0.30, 0.26)], stroke);
            painter.line_segment([r(-0.30, 0.26), r(0.30, 0.26)], stroke);
            painter.line_segment([r(0.0, -0.10), r(0.0, 0.08)], stroke);
            painter.circle_filled(r(0.0, 0.17), s * 0.035, color);
        }
    }
}

/// Sidebar navigation row: icon + label, accent bar when active.
pub fn nav_row(ui: &mut Ui, active: bool, icon_kind: Icon, label: &str) -> Response {
    let height = 38.0;
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::click());
    let hovered = response.hovered();
    let bg = if active {
        SURFACE_HI
    } else if hovered {
        Color32::from_rgb(0x13, 0x19, 0x1F)
    } else {
        Color32::TRANSPARENT
    };
    if bg != Color32::TRANSPARENT {
        ui.painter()
            .rect_filled(rect.shrink2(Vec2::new(0.0, 1.0)), Rounding::same(8.0), bg);
    }
    if active {
        let bar = Rect::from_min_size(
            Pos2::new(rect.left() + 0.0, rect.center().y - 9.0),
            Vec2::new(2.5, 18.0),
        );
        ui.painter().rect_filled(bar, Rounding::same(1.5), ACCENT);
    }
    let icon_rect = Rect::from_center_size(
        Pos2::new(rect.left() + 26.0, rect.center().y),
        Vec2::splat(17.0),
    );
    icon(
        ui.painter(),
        icon_rect,
        icon_kind,
        if active { ACCENT } else { MUTED },
    );
    ui.painter().text(
        Pos2::new(rect.left() + 46.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::new(13.5, FontFamily::Proportional),
        if active { TEXT } else { MUTED },
    );
    response
}
