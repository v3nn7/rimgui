// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use core::fmt::Write as _;

use crate::context::Context;
use crate::draw::{DrawList, FontAtlas};
use crate::types::{Col, Color, DrawFlags, Rect, StackFmt, Style, Vec2, im_col32};

/// Default logical height (in pixels) for the bottom editor status/shortcut bar.
pub const DEFAULT_STATUS_BAR_HEIGHT: f32 = 24.0;

/// Upper display cap for FPS readouts before switching to `"9999+ FPS"`.
pub const MAX_DISPLAY_FPS: f32 = 9999.9;

const BAR_PAD_X: f32 = 10.0;
const STATUS_DOT_RADIUS: f32 = 3.5;
const STATUS_DOT_GAP: f32 = 6.0;
const DIVIDER_HALF_PAD: f32 = 8.0;
const SECTION_DIVIDER_W: f32 = DIVIDER_HALF_PAD * 2.0;
const KEY_PAD_X: f32 = 5.0;
const KEY_PAD_Y: f32 = 2.0;
const KEY_LABEL_GAP: f32 = 4.0;
const HINT_GAP: f32 = 10.0;
const KEY_ROUNDING: f32 = 3.0;
const METRIC_GAP: f32 = 12.0;

/// A single keyboard shortcut badge displayed in the bottom status bar.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ShortcutHint {
    pub key: &'static str,
    pub label: &'static str,
}

impl ShortcutHint {
    #[inline]
    pub const fn new(key: &'static str, label: &'static str) -> Self {
        Self { key, label }
    }
}

/// Persistent state rendered by [`draw_status_bar`].
#[derive(Clone, Debug, PartialEq)]
pub struct StatusBarState {
    pub status_text: String,
    pub status_col: u32,
    pub entity_count: usize,
    pub fps: f32,
    pub active_theme: &'static str,
    pub hints: Vec<ShortcutHint>,
}

impl Default for StatusBarState {
    fn default() -> Self {
        Self::new()
    }
}

impl StatusBarState {
    pub fn new() -> Self {
        Self {
            status_text: String::from("Ready"),
            status_col: im_col32(92, 204, 128, 255),
            entity_count: 0,
            fps: 60.0,
            active_theme: "Dark",
            hints: default_editor_hints(),
        }
    }

    /// Updates status text in place, reusing the existing `String` allocation.
    #[inline]
    pub fn set_status(&mut self, text: &str, col: u32) {
        self.status_text.clear();
        self.status_text.push_str(text);
        self.status_col = col;
    }
}

/// Standard editor shortcut hints suitable for a 3D viewport/scene editor.
pub fn default_editor_hints() -> Vec<ShortcutHint> {
    vec![
        ShortcutHint::new("W/E/R", "Gizmo"),
        ShortcutHint::new("Ctrl+Z", "Undo"),
        ShortcutHint::new("F", "Focus"),
        ShortcutHint::new("Space", "Play"),
    ]
}

/// Computes a bar rectangle anchored flush to the bottom edge of `display_size`.
#[inline]
pub fn status_bar_rect(display_size: Vec2, height: f32) -> Rect {
    let w = display_size.x.max(0.0);
    let h = height.max(0.0).min(display_size.y.max(0.0));
    Rect::from_coords(0.0, (display_size.y - h).max(0.0), w, display_size.y.max(0.0))
}

// ---------------------------------------------------------------------------
// Zero-allocation stack formatting helpers
// ---------------------------------------------------------------------------

/// Formats `fps` into `out` without heap allocation. Non-finite or negative
/// values become `"0.0 FPS"`, and values above [`MAX_DISPLAY_FPS`] become
/// `"9999+ FPS"`. Returns `false` only if `out` truncated the result.
pub fn format_fps_text<const N: usize>(out: &mut StackFmt<N>, fps: f32) -> bool {
    out.clear();
    if !fps.is_finite() || fps <= 0.0 {
        return write!(out, "0.0 FPS").is_ok();
    }
    if fps > MAX_DISPLAY_FPS {
        return write!(out, "9999+ FPS").is_ok();
    }
    write!(out, "{fps:.1} FPS").is_ok()
}

/// Formats an entity count (singular/plural) into `out` without heap allocation.
/// A `StackFmt<32>` holds even `usize::MAX` (`"18446744073709551615 ents"`).
pub fn format_entity_text<const N: usize>(out: &mut StackFmt<N>, count: usize) -> bool {
    out.clear();
    let suffix = if count == 1 { "ent" } else { "ents" };
    write!(out, "{count} {suffix}").is_ok()
}

/// Copies `theme` into `out` without heap allocation, truncating cleanly at a
/// UTF-8 character boundary if `theme.len() > N`.
pub fn format_theme_text<const N: usize>(out: &mut StackFmt<N>, theme: &str) -> bool {
    out.clear();
    if theme.is_empty() {
        return true;
    }
    write!(out, "{theme}").is_ok()
}

/// Formats the full right-aligned metrics summary into a single stack buffer.
pub fn format_metrics_summary<const N: usize>(
    out: &mut StackFmt<N>,
    state: &StatusBarState,
) -> bool {
    out.clear();
    let mut ok = true;
    if !state.active_theme.is_empty() {
        ok &= write!(out, "{} | ", state.active_theme).is_ok();
    }
    let suffix = if state.entity_count == 1 {
        "ent"
    } else {
        "ents"
    };
    ok &= write!(out, "{} {suffix} | ", state.entity_count).is_ok();
    if !state.fps.is_finite() || state.fps <= 0.0 {
        ok &= write!(out, "0.0 FPS").is_ok();
    } else if state.fps > MAX_DISPLAY_FPS {
        ok &= write!(out, "9999+ FPS").is_ok();
    } else {
        ok &= write!(out, "{:.1} FPS", state.fps).is_ok();
    }
    ok
}

// ---------------------------------------------------------------------------
// Theme-derived palette
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
struct StatusBarPalette {
    bg: u32,
    top_border: u32,
    divider: u32,
    text: u32,
    text_dim: u32,
    key_bg: u32,
    key_border: u32,
    key_shadow: u32,
    fps_good: u32,
    fps_warn: u32,
    fps_bad: u32,
}

impl StatusBarPalette {
    fn from_style(style: &Style) -> Self {
        let menu_bg = style.color_u32(Col::MenuBarBg);
        let window_bg = style.color_u32(Col::WindowBg);
        let text = style.color_u32(Col::Text);
        let text_dim = style.color_u32(Col::TextDisabled);
        let border = style.color_u32(Col::Border);
        let dark = is_dark_color(window_bg);

        let bg = if dark {
            blend_col32(menu_bg, im_col32(12, 13, 16, 255), 0.35)
        } else {
            blend_col32(menu_bg, im_col32(236, 238, 242, 255), 0.30)
        };
        let key_bg = if dark {
            blend_col32(bg, im_col32(255, 255, 255, 255), 0.10)
        } else {
            im_col32(252, 252, 254, 255)
        };
        let key_border = if dark {
            blend_col32(border, im_col32(255, 255, 255, 255), 0.18)
        } else {
            blend_col32(border, im_col32(0, 0, 0, 255), 0.22)
        };
        let key_shadow = if dark {
            im_col32(0, 0, 0, 110)
        } else {
            im_col32(0, 0, 0, 38)
        };
        let divider = Color::from_u32(border).with_alpha(if dark { 95 } else { 75 }).to_u32();
        let top_border = Color::from_u32(border).with_alpha(if dark { 150 } else { 110 }).to_u32();

        let (fps_good, fps_warn, fps_bad) = if dark {
            (
                im_col32(102, 214, 134, 255),
                im_col32(235, 192, 82, 255),
                im_col32(235, 98, 98, 255),
            )
        } else {
            (
                im_col32(34, 138, 66, 255),
                im_col32(176, 118, 12, 255),
                im_col32(190, 44, 44, 255),
            )
        };

        Self {
            bg,
            top_border,
            divider,
            text,
            text_dim,
            key_bg,
            key_border,
            key_shadow,
            fps_good,
            fps_warn,
            fps_bad,
        }
    }

    #[inline]
    fn fps_color(&self, fps: f32) -> u32 {
        if !fps.is_finite() || fps <= 0.0 {
            self.text_dim
        } else if fps >= 55.0 {
            self.fps_good
        } else if fps >= 30.0 {
            self.fps_warn
        } else {
            self.fps_bad
        }
    }
}

#[inline]
fn is_dark_color(col: u32) -> bool {
    let c = Color::from_u32(col);
    let lum = 0.299 * (c.r() as f32) + 0.587 * (c.g() as f32) + 0.114 * (c.b() as f32);
    lum < 128.0
}

#[inline]
fn blend_col32(a: u32, b: u32, t: f32) -> u32 {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    let ca = Color::from_u32(a);
    let cb = Color::from_u32(b);
    let lerp = |x: u8, y: u8| -> u8 { ((x as f32 * inv) + (y as f32 * t) + 0.5).clamp(0.0, 255.0) as u8 };
    im_col32(
        lerp(ca.r(), cb.r()),
        lerp(ca.g(), cb.g()),
        lerp(ca.b(), cb.b()),
        lerp(ca.a(), cb.a()),
    )
}

// ---------------------------------------------------------------------------
// Pure layout computation (zero allocations)
// ---------------------------------------------------------------------------

/// Computed non-overlapping regions for a single frame of the status bar.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StatusBarLayout {
    pub bar_rect: Rect,
    pub content_rect: Rect,
    pub has_status_dot: bool,
    pub status_dot_center: Vec2,
    pub status_text_rect: Rect,
    pub left_divider_x: Option<f32>,
    pub hints_clip_rect: Rect,
    pub right_divider_x: Option<f32>,
    pub metrics_rect: Rect,
    pub pill_min_y: f32,
    pub pill_max_y: f32,
}

/// Computed placement for one [`ShortcutHint`] inside `hints_clip_rect`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HintItemLayout {
    pub key_pill: Rect,
    pub key_text_pos: Vec2,
    pub label_pos: Vec2,
    pub has_key: bool,
    pub has_label: bool,
    pub next_cursor_x: f32,
}

#[derive(Copy, Clone, Debug)]
struct MetricsWidths {
    theme_w: f32,
    ent_w: f32,
    fps_w: f32,
    total_w: f32,
}

impl MetricsWidths {
    fn measure(fonts: &FontAtlas, theme: &str, ent: &str, fps: &str) -> Self {
        let theme_w = if theme.is_empty() {
            0.0
        } else {
            fonts.calc_text_size(theme).x
        };
        let ent_w = fonts.calc_text_size(ent).x;
        let fps_w = fonts.calc_text_size(fps).x;
        let total_w = if theme_w > 0.0 {
            theme_w + METRIC_GAP + ent_w + METRIC_GAP + fps_w
        } else {
            ent_w + METRIC_GAP + fps_w
        };
        Self {
            theme_w,
            ent_w,
            fps_w,
            total_w,
        }
    }
}

fn compute_layout(
    fonts: &FontAtlas,
    state: &StatusBarState,
    rect: Rect,
    metrics_w: f32,
) -> StatusBarLayout {
    let pad_x = BAR_PAD_X.min(rect.width() * 0.5).max(0.0);
    let content_rect = Rect::from_coords(
        rect.min.x + pad_x,
        rect.min.y,
        rect.max.x - pad_x,
        rect.max.y,
    );

    let metrics_min_x = (content_rect.max.x - metrics_w.max(0.0)).max(content_rect.min.x);
    let metrics_rect = Rect::from_coords(metrics_min_x, rect.min.y, content_rect.max.x, rect.max.y);

    let (left_max_x, right_divider_x) = if metrics_min_x - content_rect.min.x >= SECTION_DIVIDER_W {
        (
            metrics_min_x - SECTION_DIVIDER_W,
            Some(metrics_min_x - DIVIDER_HALF_PAD),
        )
    } else {
        (metrics_min_x, None)
    };

    let center_y = rect.center().y;
    let dot_diameter = STATUS_DOT_RADIUS * 2.0;
    let has_status_dot = left_max_x - content_rect.min.x >= dot_diameter;
    let status_dot_center = Vec2::new(content_rect.min.x + STATUS_DOT_RADIUS, center_y);

    let status_min_x = if has_status_dot {
        (content_rect.min.x + dot_diameter + STATUS_DOT_GAP).min(left_max_x)
    } else {
        content_rect.min.x
    };

    let status_avail = (left_max_x - status_min_x).max(0.0);
    let raw_status_w = if state.status_text.is_empty() {
        0.0
    } else {
        fonts.calc_text_size(&state.status_text).x
    };
    let status_w = if state.hints.is_empty() {
        raw_status_w.min(status_avail)
    } else {
        raw_status_w.min(status_avail * 0.45)
    };
    let status_text_rect = Rect::from_coords(
        status_min_x,
        rect.min.y,
        status_min_x + status_w,
        rect.max.y,
    );

    let has_left_content = has_status_dot || status_w > 0.0;
    let (hints_min_x, left_divider_x) = if !state.hints.is_empty() && has_left_content {
        let base_x = status_text_rect.max.x;
        if left_max_x - base_x >= SECTION_DIVIDER_W {
            (
                base_x + SECTION_DIVIDER_W,
                Some(base_x + DIVIDER_HALF_PAD),
            )
        } else {
            (left_max_x, None)
        }
    } else {
        (status_text_rect.max.x, None)
    };

    let hints_clip_rect = Rect::from_coords(hints_min_x, rect.min.y, left_max_x, rect.max.y);

    let text_h = fonts.font_size.max(1.0);
    let max_pill_h = (rect.height() - 4.0).max(0.0);
    let pill_h = (text_h + KEY_PAD_Y * 2.0).min(max_pill_h);
    let pill_min_y = center_y - pill_h * 0.5;
    let pill_max_y = pill_min_y + pill_h;

    StatusBarLayout {
        bar_rect: rect,
        content_rect,
        has_status_dot,
        status_dot_center,
        status_text_rect,
        left_divider_x,
        hints_clip_rect,
        right_divider_x,
        metrics_rect,
        pill_min_y,
        pill_max_y,
    }
}

/// Computes layout for a single shortcut hint starting at `cursor_x`.
/// Returns `None` if the hint is empty or does not fit inside `layout.hints_clip_rect`.
pub fn place_hint(
    fonts: &FontAtlas,
    layout: &StatusBarLayout,
    hint: ShortcutHint,
    cursor_x: f32,
) -> Option<HintItemLayout> {
    let has_key = !hint.key.is_empty();
    let has_label = !hint.label.is_empty();
    if !has_key && !has_label {
        return None;
    }

    let text_h = fonts.font_size.max(1.0);
    let pill_h = (layout.pill_max_y - layout.pill_min_y).max(0.0);
    let key_w = if has_key {
        fonts.calc_text_size(hint.key).x
    } else {
        0.0
    };
    let pill_w = if has_key {
        (key_w + KEY_PAD_X * 2.0).max(pill_h)
    } else {
        0.0
    };
    let label_w = if has_label {
        fonts.calc_text_size(hint.label).x
    } else {
        0.0
    };

    let item_w = if has_key && has_label {
        pill_w + KEY_LABEL_GAP + label_w
    } else {
        pill_w + label_w
    };

    if cursor_x < layout.hints_clip_rect.min.x || cursor_x + item_w > layout.hints_clip_rect.max.x
    {
        return None;
    }

    let key_pill = Rect::from_coords(
        cursor_x,
        layout.pill_min_y,
        cursor_x + pill_w,
        layout.pill_max_y,
    );
    let text_y = layout.bar_rect.center().y - text_h * 0.5;
    let key_text_pos = Vec2::new(
        key_pill.min.x + (pill_w - key_w) * 0.5,
        key_pill.center().y - text_h * 0.5,
    );
    let label_x = if has_key {
        key_pill.max.x + KEY_LABEL_GAP
    } else {
        cursor_x
    };

    Some(HintItemLayout {
        key_pill,
        key_text_pos,
        label_pos: Vec2::new(label_x, text_y),
        has_key,
        has_label,
        next_cursor_x: cursor_x + item_w + HINT_GAP,
    })
}

/// Computes the full status bar layout using the same zero-allocation stack
/// formatting buffers as [`draw_status_bar`].
pub fn compute_status_bar_layout(
    fonts: &FontAtlas,
    state: &StatusBarState,
    rect: Rect,
) -> StatusBarLayout {
    let mut theme_buf = StackFmt::<32>::new();
    let mut ent_buf = StackFmt::<32>::new();
    let mut fps_buf = StackFmt::<32>::new();
    format_theme_text(&mut theme_buf, state.active_theme);
    format_entity_text(&mut ent_buf, state.entity_count);
    format_fps_text(&mut fps_buf, state.fps);
    let widths = MetricsWidths::measure(
        fonts,
        theme_buf.as_str(),
        ent_buf.as_str(),
        fps_buf.as_str(),
    );
    compute_layout(fonts, state, rect, widths.total_w)
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

/// Renders the editor bottom status/shortcut bar onto `ctx.foreground_draw_list`
/// within `rect`. Zero heap allocations per call.
pub fn draw_status_bar(ctx: &mut Context, state: &StatusBarState, rect: Rect) {
    if rect.is_empty() {
        return;
    }

    let mut theme_buf = StackFmt::<32>::new();
    let mut ent_buf = StackFmt::<32>::new();
    let mut fps_buf = StackFmt::<32>::new();
    format_theme_text(&mut theme_buf, state.active_theme);
    format_entity_text(&mut ent_buf, state.entity_count);
    format_fps_text(&mut fps_buf, state.fps);

    let palette = StatusBarPalette::from_style(&ctx.style);
    let fonts = &ctx.fonts;
    let dl = &mut ctx.foreground_draw_list;

    let widths = MetricsWidths::measure(
        fonts,
        theme_buf.as_str(),
        ent_buf.as_str(),
        fps_buf.as_str(),
    );
    let layout = compute_layout(fonts, state, rect, widths.total_w);
    let text_h = fonts.font_size.max(1.0);
    let text_y = rect.center().y - text_h * 0.5;

    // Bar background and crisp top hairline.
    dl.push_clip_rect(rect.min, rect.max, true);
    dl.add_rect_filled(rect.min, rect.max, palette.bg);
    dl.add_line(
        Vec2::new(rect.min.x, rect.min.y),
        Vec2::new(rect.max.x, rect.min.y),
        palette.top_border,
        1.0,
    );

    // Left section: status indicator dot + status message.
    if layout.has_status_dot {
        let halo_col = Color::from_u32(state.status_col).with_alpha(64).to_u32();
        dl.add_circle_filled(layout.status_dot_center, STATUS_DOT_RADIUS + 1.5, halo_col);
        dl.add_circle_filled(
            layout.status_dot_center,
            STATUS_DOT_RADIUS,
            state.status_col,
        );
    }
    if !state.status_text.is_empty() && !layout.status_text_rect.is_empty() {
        dl.push_clip_rect(
            layout.status_text_rect.min,
            layout.status_text_rect.max,
            true,
        );
        dl.add_text_with_atlas(
            fonts,
            Vec2::new(layout.status_text_rect.min.x, text_y),
            palette.text,
            &state.status_text,
        );
        dl.pop_clip_rect();
    }

    // Middle section: crisp keycap pills + labels (only hints that fit completely).
    if !layout.hints_clip_rect.is_empty() && !state.hints.is_empty() {
        let mut cursor_x = layout.hints_clip_rect.min.x;
        let mut drew_any_hint = false;
        dl.push_clip_rect(
            layout.hints_clip_rect.min,
            layout.hints_clip_rect.max,
            true,
        );
        for &hint in &state.hints {
            let Some(item) = place_hint(fonts, &layout, hint, cursor_x) else {
                if !hint.key.is_empty() || !hint.label.is_empty() {
                    break;
                }
                continue;
            };
            drew_any_hint = true;
            if item.has_key && !item.key_pill.is_empty() {
                draw_keycap(dl, fonts, item.key_pill, item.key_text_pos, hint.key, &palette);
            }
            if item.has_label {
                dl.add_text_with_atlas(fonts, item.label_pos, palette.text_dim, hint.label);
            }
            cursor_x = item.next_cursor_x;
        }
        dl.pop_clip_rect();

        if drew_any_hint
            && let Some(div_x) = layout.left_divider_x
        {
            draw_divider(dl, div_x, rect.min.y, rect.max.y, palette.divider);
        }
    }

    // Right section: theme | entity count | FPS (right-to-left so FPS keeps priority).
    if let Some(div_x) = layout.right_divider_x {
        draw_divider(dl, div_x, rect.min.y, rect.max.y, palette.divider);
    }
    if !layout.metrics_rect.is_empty() {
        dl.push_clip_rect(layout.metrics_rect.min, layout.metrics_rect.max, true);
        let mut right_x = layout.metrics_rect.max.x;

        // FPS readout
        let fps_x = right_x - widths.fps_w;
        dl.add_text_with_atlas(
            fonts,
            Vec2::new(fps_x, text_y),
            palette.fps_color(state.fps),
            fps_buf.as_str(),
        );
        right_x = fps_x - METRIC_GAP * 0.5;
        draw_divider(dl, right_x, rect.min.y, rect.max.y, palette.divider);
        right_x -= METRIC_GAP * 0.5;

        // Entity count readout
        let ent_x = right_x - widths.ent_w;
        dl.add_text_with_atlas(
            fonts,
            Vec2::new(ent_x, text_y),
            palette.text_dim,
            ent_buf.as_str(),
        );

        // Active theme label (if present)
        if widths.theme_w > 0.0 {
            right_x = ent_x - METRIC_GAP * 0.5;
            draw_divider(dl, right_x, rect.min.y, rect.max.y, palette.divider);
            right_x -= METRIC_GAP * 0.5;
            let theme_x = right_x - widths.theme_w;
            dl.add_text_with_atlas(
                fonts,
                Vec2::new(theme_x, text_y),
                palette.text_dim,
                theme_buf.as_str(),
            );
        }

        dl.pop_clip_rect();
    }

    dl.pop_clip_rect();
}

#[inline]
fn draw_divider(dl: &mut DrawList, x: f32, y_min: f32, y_max: f32, col: u32) {
    let inset = 5.0_f32.min((y_max - y_min) * 0.25).max(0.0);
    if y_max - inset > y_min + inset {
        dl.add_line(
            Vec2::new(x, y_min + inset),
            Vec2::new(x, y_max - inset),
            col,
            1.0,
        );
    }
}

fn draw_keycap(
    dl: &mut DrawList,
    fonts: &FontAtlas,
    pill: Rect,
    text_pos: Vec2,
    key: &str,
    palette: &StatusBarPalette,
) {
    // Subtle bottom lip shadow for crisp tactile keycap look.
    let shadow_min = Vec2::new(pill.min.x, pill.min.y + 1.0);
    let shadow_max = Vec2::new(pill.max.x, pill.max.y + 1.0);
    dl.add_rect_filled_ex(
        shadow_min,
        shadow_max,
        palette.key_shadow,
        KEY_ROUNDING,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    dl.add_rect_filled_ex(
        pill.min,
        pill.max,
        palette.key_bg,
        KEY_ROUNDING,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    dl.add_rect_ex(
        pill.min,
        pill.max,
        palette.key_border,
        KEY_ROUNDING,
        DrawFlags::ROUND_CORNERS_ALL,
        1.0,
    );
    dl.add_text_with_atlas(fonts, text_pos, palette.text, key);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::FontGlyph;

    fn make_atlas_with_ascii() -> FontAtlas {
        let mut atlas = FontAtlas::new();
        atlas.tex_id = 7;
        for ch in ' '..='~' {
            atlas.glyphs.insert(
                ch,
                FontGlyph {
                    codepoint: ch,
                    advance_x: 7.0,
                    x0: 0.0,
                    y0: 1.0,
                    x1: 6.0,
                    y1: 11.0,
                    u0: 0.0,
                    v0: 0.0,
                    u1: 0.1,
                    v1: 0.1,
                },
            );
        }
        atlas
    }

    fn assert_indices_valid(dl: &DrawList) {
        for cmd in &dl.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= dl.idx_buffer.len(), "cmd idx range out of bounds");
            for &idx in &dl.idx_buffer[cmd.idx_offset as usize..end] {
                assert!(
                    (cmd.vtx_offset + idx) < dl.vtx_buffer.len() as u32,
                    "vertex index out of bounds"
                );
            }
        }
    }

    #[test]
    fn status_bar_defaults_and_set_status_reuses_capacity() {
        let mut state = StatusBarState::default();
        assert_eq!(state.status_text, "Ready");
        assert_eq!(state.active_theme, "Dark");
        assert!(!state.hints.is_empty());

        state.set_status("Compiling shader pipeline...", im_col32(255, 200, 0, 255));
        let cap = state.status_text.capacity();
        state.set_status("Saved", im_col32(90, 220, 120, 255));
        assert_eq!(state.status_text, "Saved");
        assert_eq!(state.status_text.capacity(), cap);
    }

    #[test]
    fn status_bar_rect_anchors_to_bottom() {
        let r = status_bar_rect(Vec2::new(1280.0, 720.0), DEFAULT_STATUS_BAR_HEIGHT);
        assert_eq!(r, Rect::from_coords(0.0, 696.0, 1280.0, 720.0));

        let clamped = status_bar_rect(Vec2::new(100.0, 10.0), 40.0);
        assert_eq!(clamped, Rect::from_coords(0.0, 0.0, 100.0, 10.0));

        let zero = status_bar_rect(Vec2::new(-5.0, 0.0), 24.0);
        assert!(zero.is_empty());
    }

    #[test]
    fn format_fps_handles_edge_and_non_finite_values() {
        let mut buf = StackFmt::<32>::new();
        assert!(format_fps_text(&mut buf, 59.96));
        assert_eq!(buf.as_str(), "60.0 FPS");

        assert!(format_fps_text(&mut buf, 0.0));
        assert_eq!(buf.as_str(), "0.0 FPS");

        assert!(format_fps_text(&mut buf, -42.5));
        assert_eq!(buf.as_str(), "0.0 FPS");

        assert!(format_fps_text(&mut buf, f32::NAN));
        assert_eq!(buf.as_str(), "0.0 FPS");

        assert!(format_fps_text(&mut buf, f32::INFINITY));
        assert_eq!(buf.as_str(), "0.0 FPS");

        assert!(format_fps_text(&mut buf, f32::NEG_INFINITY));
        assert_eq!(buf.as_str(), "0.0 FPS");

        assert!(format_fps_text(&mut buf, 12_345.0));
        assert_eq!(buf.as_str(), "9999+ FPS");

        // Tiny buffer truncates cleanly without panicking.
        let mut tiny = StackFmt::<4>::new();
        assert!(!format_fps_text(&mut tiny, 120.0));
        assert_eq!(tiny.as_str(), "120.");
    }

    #[test]
    fn format_entity_count_handles_singular_plural_and_usize_max() {
        let mut buf = StackFmt::<32>::new();
        assert!(format_entity_text(&mut buf, 0));
        assert_eq!(buf.as_str(), "0 ents");

        assert!(format_entity_text(&mut buf, 1));
        assert_eq!(buf.as_str(), "1 ent");

        assert!(format_entity_text(&mut buf, 42));
        assert_eq!(buf.as_str(), "42 ents");

        assert!(format_entity_text(&mut buf, usize::MAX));
        assert!(buf.as_str().ends_with(" ents"));
        assert!(buf.len() <= 32);
    }

    #[test]
    fn format_theme_truncates_utf8_safely_without_overflow() {
        let mut buf = StackFmt::<6>::new();
        assert!(!format_theme_text(&mut buf, "Ciemny\u{00E9}Motyw"));
        // Must remain valid UTF-8 and fit within 6 bytes.
        assert!(buf.len() <= 6);
        assert!(core::str::from_utf8(buf.as_str().as_bytes()).is_ok());

        let mut exact = StackFmt::<8>::new();
        assert!(format_theme_text(&mut exact, ""));
        assert!(exact.is_empty());
    }

    #[test]
    fn format_metrics_summary_never_panics_on_tiny_buffer() {
        let state = StatusBarState {
            status_text: String::from("OK"),
            status_col: im_col32(0, 255, 0, 255),
            entity_count: 1024,
            fps: 144.0,
            active_theme: "Classic",
            hints: Vec::new(),
        };
        let mut full = StackFmt::<96>::new();
        assert!(format_metrics_summary(&mut full, &state));
        assert_eq!(full.as_str(), "Classic | 1024 ents | 144.0 FPS");

        let mut tiny = StackFmt::<5>::new();
        assert!(!format_metrics_summary(&mut tiny, &state));
        assert_eq!(tiny.len(), 5);
        assert_eq!(tiny.as_str(), "Class");
    }

    #[test]
    fn layout_invariants_across_bar_widths_and_heights() {
        let fonts = FontAtlas::new();
        let state = StatusBarState {
            status_text: String::from("Building navigation mesh for scene level_04..."),
            status_col: im_col32(255, 190, 60, 255),
            entity_count: 12_345,
            fps: 59.9,
            active_theme: "Dark",
            hints: default_editor_hints(),
        };

        for width in [0.0, 1.0, 12.0, 40.0, 120.0, 260.0, 480.0, 800.0, 1280.0, 2560.0] {
            for height in [2.0, 8.0, 18.0, 24.0, 36.0] {
                let rect = Rect::from_coords(0.0, 0.0, width, height);
                let l = compute_status_bar_layout(&fonts, &state, rect);

                assert!(!l.content_rect.is_inverted());
                assert!(!l.status_text_rect.is_inverted());
                assert!(!l.hints_clip_rect.is_inverted());
                assert!(!l.metrics_rect.is_inverted());

                assert!(l.content_rect.min.x >= rect.min.x);
                assert!(l.content_rect.max.x <= rect.max.x);
                assert!(l.metrics_rect.min.x >= l.content_rect.min.x);
                assert!(l.metrics_rect.max.x <= l.content_rect.max.x);
                assert!(l.status_text_rect.min.x >= l.content_rect.min.x);
                assert!(l.status_text_rect.max.x <= l.hints_clip_rect.min.x + 1e-4);
                assert!(l.hints_clip_rect.max.x <= l.metrics_rect.min.x + 1e-4);
                assert!(l.pill_min_y >= rect.min.y - 1e-4);
                assert!(l.pill_max_y <= rect.max.y + 1e-4);
                assert!(l.pill_min_y <= l.pill_max_y);

                let mut cursor_x = l.hints_clip_rect.min.x;
                for &hint in &state.hints {
                    let Some(item) = place_hint(&fonts, &l, hint, cursor_x) else {
                        break;
                    };
                    assert!(item.key_pill.min.x >= l.hints_clip_rect.min.x - 1e-4);
                    assert!(item.key_pill.max.x <= l.hints_clip_rect.max.x + 1e-4);
                    assert!(item.key_pill.min.y >= rect.min.y - 1e-4);
                    assert!(item.key_pill.max.y <= rect.max.y + 1e-4);
                    assert!(item.next_cursor_x > cursor_x);
                    cursor_x = item.next_cursor_x;
                }
            }
        }
    }

    #[test]
    fn layout_clamps_long_status_and_omits_overflowing_hints() {
        let fonts = FontAtlas::new();
        let state = StatusBarState {
            status_text: "X".repeat(200),
            status_col: im_col32(90, 200, 120, 255),
            entity_count: 50,
            fps: 60.0,
            active_theme: "Dark",
            hints: default_editor_hints(),
        };
        let rect = Rect::from_coords(0.0, 0.0, 640.0, 24.0);
        let l = compute_status_bar_layout(&fonts, &state, rect);
        assert!(l.hints_clip_rect.width() > 0.0);
        assert!(l.status_text_rect.max.x <= l.hints_clip_rect.min.x);

        let mut fitted = 0usize;
        let mut cursor_x = l.hints_clip_rect.min.x;
        for &hint in &state.hints {
            let Some(item) = place_hint(&fonts, &l, hint, cursor_x) else {
                break;
            };
            fitted += 1;
            cursor_x = item.next_cursor_x;
        }
        assert!(fitted >= 1);
        assert!(fitted <= state.hints.len());
    }

    #[test]
    fn draw_status_bar_empty_rect_emits_nothing() {
        let mut ctx = Context::new();
        let state = StatusBarState::default();
        ctx.new_frame();
        draw_status_bar(&mut ctx, &state, Rect::from_coords(0.0, 0.0, 0.0, 24.0));
        draw_status_bar(&mut ctx, &state, Rect::from_coords(10.0, 20.0, 5.0, 40.0));
        assert!(ctx.foreground_draw_list.vtx_buffer.is_empty());
        assert!(ctx.foreground_draw_list.idx_buffer.is_empty());
    }

    #[test]
    fn draw_status_bar_emits_valid_geometry_and_text_quads() {
        let mut ctx = Context::new();
        ctx.fonts = make_atlas_with_ascii();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        let state = StatusBarState {
            status_text: String::from("Ready"),
            status_col: im_col32(92, 204, 128, 255),
            entity_count: 128,
            fps: 60.0,
            active_theme: "Dark",
            hints: default_editor_hints(),
        };

        ctx.new_frame();
        let rect = status_bar_rect(ctx.io.display_size, DEFAULT_STATUS_BAR_HEIGHT);
        draw_status_bar(&mut ctx, &state, rect);
        let dl = &ctx.foreground_draw_list;
        assert!(!dl.vtx_buffer.is_empty());
        assert!(!dl.idx_buffer.is_empty());
        assert_indices_valid(dl);
        // Should switch to the font texture (tex_id == 7) at least once for text quads.
        assert!(dl.cmd_buffer.iter().any(|c| c.texture_id == 7 && c.elem_count > 0));
    }

    #[test]
    fn draw_status_bar_works_across_all_builtin_themes() {
        let state = StatusBarState::default();
        let rect = Rect::from_coords(0.0, 696.0, 1024.0, 720.0);
        for style in [Style::dark(), Style::light(), Style::classic()] {
            let mut ctx = Context::new();
            ctx.style = style;
            ctx.io.display_size = Vec2::new(1024.0, 720.0);
            ctx.new_frame();
            draw_status_bar(&mut ctx, &state, rect);
            assert_indices_valid(&ctx.foreground_draw_list);
            assert!(!ctx.foreground_draw_list.vtx_buffer.is_empty());
        }
    }
}
