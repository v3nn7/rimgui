// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! In-game screen HUD widgets and toast notifications rendered through [`DrawList`].

use crate::draw::{DrawList, FontAtlas};
use crate::types::{
    DrawFlags, IM_COL32_A_MASK, IM_COL32_A_SHIFT, Rect, Vec2, im_col32, im_col32_a,
};

/// Default maximum number of simultaneous visible toasts in [`ToastQueue`].
pub const DEFAULT_TOAST_MAX_CAP: usize = 6;

/// Target fade-in duration for a toast notification, in seconds.
const TOAST_FADE_IN_SECS: f32 = 0.20;

/// Target fade-out duration for a toast notification, in seconds.
const TOAST_FADE_OUT_SECS: f32 = 0.45;

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Multiplies the alpha channel of a packed RGBA8 color by `factor` (clamped to `[0, 1]`).
#[inline]
fn scale_alpha(col: u32, factor: f32) -> u32 {
    let f = if factor.is_finite() {
        factor.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let a = ((im_col32_a(col) as f32) * f).round().clamp(0.0, 255.0) as u32;
    (col & !IM_COL32_A_MASK) | (a << IM_COL32_A_SHIFT)
}

/// Clamps a normalized progress/stat bar ratio to `[0.0, 1.0]`, mapping `NaN` to `0.0`.
#[inline]
pub fn clamp_bar_ratio(ratio: f32) -> f32 {
    if ratio.is_nan() {
        0.0
    } else {
        ratio.clamp(0.0, 1.0)
    }
}

/// Computes the effective `(fade_in, fade_out)` durations for a toast of `duration` seconds.
#[inline]
fn toast_fade_windows(duration: f32) -> (f32, f32) {
    if !duration.is_finite() || duration <= 0.0 {
        return (0.0, 0.0);
    }
    let fade_in = TOAST_FADE_IN_SECS.min(duration * 0.25);
    let fade_out = TOAST_FADE_OUT_SECS.min(duration * 0.35);
    (fade_in, fade_out)
}

// ---------------------------------------------------------------------------
// Toast notifications
// ---------------------------------------------------------------------------

/// Severity level controlling toast accent styling.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ToastLevel {
    #[default]
    Info,
    Success,
    Warning,
    Error,
}

impl ToastLevel {
    /// Returns the packed RGBA8 accent color associated with this level.
    #[inline]
    pub const fn accent_color(self) -> u32 {
        match self {
            Self::Info => im_col32(92, 168, 255, 255),
            Self::Success => im_col32(82, 209, 128, 255),
            Self::Warning => im_col32(245, 190, 65, 255),
            Self::Error => im_col32(235, 87, 87, 255),
        }
    }
}

/// Single toast notification entry tracked inside a [`ToastQueue`].
#[derive(Clone, Debug, PartialEq)]
pub struct ToastEntry {
    pub text: String,
    pub level: ToastLevel,
    pub elapsed: f32,
    pub duration: f32,
}

impl ToastEntry {
    /// Creates a new toast entry with `elapsed` initialized to `0.0`.
    pub fn new(text: impl Into<String>, level: ToastLevel, duration: f32) -> Self {
        let clamped_duration = if duration.is_finite() && duration > 0.0 {
            duration
        } else {
            0.0
        };
        Self {
            text: text.into(),
            level,
            elapsed: 0.0,
            duration: clamped_duration,
        }
    }

    /// Returns `true` once this toast has reached or exceeded its lifetime.
    #[inline]
    pub fn is_expired(&self) -> bool {
        !self.duration.is_finite()
            || !self.elapsed.is_finite()
            || self.duration <= 0.0
            || self.elapsed >= self.duration
    }

    /// Returns the normalized fade alpha in `[0.0, 1.0]` using a linear fade-in,
    /// full-opacity hold, and linear fade-out envelope.
    pub fn fade_alpha(&self) -> f32 {
        if self.is_expired() || self.elapsed < 0.0 {
            return 0.0;
        }
        let (fade_in, fade_out) = toast_fade_windows(self.duration);
        let remaining = self.duration - self.elapsed;
        let alpha_in = if fade_in > 0.0 && self.elapsed < fade_in {
            self.elapsed / fade_in
        } else {
            1.0
        };
        let alpha_out = if fade_out > 0.0 && remaining < fade_out {
            remaining / fade_out
        } else {
            1.0
        };
        alpha_in.min(alpha_out).clamp(0.0, 1.0)
    }
}

/// Bounded queue of transient in-game toast notifications.
#[derive(Clone, Debug)]
pub struct ToastQueue {
    entries: Vec<ToastEntry>,
    max_cap: usize,
}

impl Default for ToastQueue {
    fn default() -> Self {
        Self::new(DEFAULT_TOAST_MAX_CAP)
    }
}

impl ToastQueue {
    /// Creates a toast queue holding at most `max_cap` active entries (minimum 1).
    pub fn new(max_cap: usize) -> Self {
        let cap = max_cap.max(1);
        Self {
            entries: Vec::with_capacity(cap),
            max_cap: cap,
        }
    }

    #[inline]
    pub const fn max_cap(&self) -> usize {
        self.max_cap
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn entries(&self) -> &[ToastEntry] {
        &self.entries
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Enqueues a new toast, evicting the oldest entry if the queue is at capacity.
    pub fn push(&mut self, text: impl Into<String>, level: ToastLevel, duration: f32) {
        while self.entries.len() >= self.max_cap {
            self.entries.remove(0);
        }
        self.entries.push(ToastEntry::new(text, level, duration));
    }

    /// Advances all toast timers by `dt` seconds and removes expired entries.
    pub fn tick(&mut self, dt: f32) {
        let step = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        for entry in &mut self.entries {
            entry.elapsed += step;
        }
        self.entries.retain(|entry| !entry.is_expired());
    }

    /// Renders active toasts stacked upward from the bottom-right corner of `rect`
    /// with per-entry fade-in/fade-out alpha and a subtle slide-in transition.
    pub fn draw(&self, dl: &mut DrawList, fonts: &FontAtlas, rect: Rect) {
        if self.entries.is_empty() || rect.is_empty() {
            return;
        }

        const MARGIN: f32 = 12.0;
        const PAD_X: f32 = 12.0;
        const PAD_Y: f32 = 7.0;
        const ACCENT_W: f32 = 3.5;
        const GAP_Y: f32 = 6.0;
        const ROUNDING: f32 = 4.0;
        const MAX_WIDTH: f32 = 340.0;
        const MIN_WIDTH: f32 = 80.0;

        let max_toast_w = (rect.width() - MARGIN * 2.0).max(0.0).min(MAX_WIDTH);
        if max_toast_w <= ACCENT_W {
            return;
        }

        dl.push_clip_rect(rect.min, rect.max, true);

        let mut cursor_y = rect.max.y - MARGIN;
        let base_bg = im_col32(18, 22, 28, 228);
        let base_border = im_col32(255, 255, 255, 36);
        let base_text = im_col32(236, 240, 246, 255);

        for entry in self.entries.iter().rev() {
            let alpha = entry.fade_alpha();
            if alpha <= 0.0 {
                continue;
            }

            let text_sz = fonts.calc_text_size(&entry.text);
            let width =
                (ACCENT_W + PAD_X * 2.0 + text_sz.x).clamp(MIN_WIDTH.min(max_toast_w), max_toast_w);
            let height = text_sz.y.max(fonts.font_size) + PAD_Y * 2.0;

            if cursor_y - height < rect.min.y {
                break;
            }

            let (fade_in, _) = toast_fade_windows(entry.duration);
            let slide_x = if fade_in > 0.0 && entry.elapsed < fade_in {
                (1.0 - entry.elapsed / fade_in).clamp(0.0, 1.0) * 16.0
            } else {
                0.0
            };

            let x_max = rect.max.x - MARGIN + slide_x;
            let x_min = x_max - width;
            let y_max = cursor_y;
            let y_min = y_max - height;

            let p_min = Vec2::new(x_min, y_min);
            let p_max = Vec2::new(x_max, y_max);

            dl.add_rect_filled_ex(
                p_min,
                p_max,
                scale_alpha(base_bg, alpha),
                ROUNDING,
                DrawFlags::ROUND_CORNERS_ALL,
            );
            dl.add_rect_filled_ex(
                p_min,
                Vec2::new((x_min + ACCENT_W).min(x_max), y_max),
                scale_alpha(entry.level.accent_color(), alpha),
                ROUNDING,
                DrawFlags::ROUND_CORNERS_LEFT,
            );
            dl.add_rect_ex(
                p_min,
                p_max,
                scale_alpha(base_border, alpha),
                ROUNDING,
                DrawFlags::ROUND_CORNERS_ALL,
                1.0,
            );

            let text_pos = Vec2::new(x_min + ACCENT_W + PAD_X, y_min + (height - text_sz.y) * 0.5);
            dl.push_clip_rect(
                Vec2::new(x_min + ACCENT_W, y_min),
                Vec2::new((x_max - 4.0).max(x_min + ACCENT_W), y_max),
                true,
            );
            dl.add_text_with_atlas(fonts, text_pos, scale_alpha(base_text, alpha), &entry.text);
            dl.pop_clip_rect();

            cursor_y = y_min - GAP_Y;
        }

        dl.pop_clip_rect();
    }
}

// ---------------------------------------------------------------------------
// Screen-space HUD primitives
// ---------------------------------------------------------------------------

/// Draws a four-arm reticle crosshair centered at `center` with a dark contrast outline.
pub fn draw_crosshair(dl: &mut DrawList, center: Vec2, size: f32, gap: f32, col: u32) {
    if (col & IM_COL32_A_MASK) == 0 || !size.is_finite() || !gap.is_finite() {
        return;
    }
    let arm = size.max(0.0);
    let inner = gap.max(0.0);
    if arm <= 0.0 {
        return;
    }

    let shadow_col = scale_alpha(im_col32(0, 0, 0, im_col32_a(col)), 0.55);
    let arms = [
        (
            Vec2::new(center.x, center.y - inner - arm),
            Vec2::new(center.x, center.y - inner),
        ),
        (
            Vec2::new(center.x, center.y + inner),
            Vec2::new(center.x, center.y + inner + arm),
        ),
        (
            Vec2::new(center.x - inner - arm, center.y),
            Vec2::new(center.x - inner, center.y),
        ),
        (
            Vec2::new(center.x + inner, center.y),
            Vec2::new(center.x + inner + arm, center.y),
        ),
    ];

    for (p1, p2) in arms {
        dl.add_line(p1, p2, shadow_col, 3.0);
        dl.add_line(p1, p2, col, 1.5);
    }
}

/// Draws a horizontal stat/progress bar (e.g. health, stamina, loading) within `rect`.
///
/// `ratio` is clamped to `[0.0, 1.0]` (`NaN` maps to `0.0`).
#[allow(clippy::too_many_arguments)]
pub fn draw_stat_bar(
    dl: &mut DrawList,
    rect: Rect,
    ratio: f32,
    bg_col: u32,
    fill_col: u32,
    border_col: u32,
    rounding: f32,
) {
    if rect.is_empty() {
        return;
    }

    let max_r = rect.width().min(rect.height()) * 0.5;
    let r = if rounding.is_finite() {
        rounding.clamp(0.0, max_r)
    } else {
        0.0
    };
    let clamped = clamp_bar_ratio(ratio);

    dl.add_rect_filled_ex(rect.min, rect.max, bg_col, r, DrawFlags::ROUND_CORNERS_ALL);

    if clamped > 0.0 {
        let fill_w = rect.width() * clamped;
        let fill_max_x = (rect.min.x + fill_w).min(rect.max.x);
        if fill_max_x > rect.min.x {
            let fill_corners = if clamped >= 0.999 {
                DrawFlags::ROUND_CORNERS_ALL
            } else {
                DrawFlags::ROUND_CORNERS_LEFT
            };
            let fill_r = r.min(fill_w * 0.5);
            dl.add_rect_filled_ex(
                rect.min,
                Vec2::new(fill_max_x, rect.max.y),
                fill_col,
                fill_r,
                fill_corners,
            );
        }
    }

    if (border_col & IM_COL32_A_MASK) != 0 {
        dl.add_rect_ex(
            rect.min,
            rect.max,
            border_col,
            r,
            DrawFlags::ROUND_CORNERS_ALL,
            1.0,
        );
    }
}

/// Draws a compact FPS and frame-time telemetry badge inside `rect`.
pub fn draw_fps_badge(dl: &mut DrawList, fonts: &FontAtlas, rect: Rect, fps: f32, frame_ms: f32) {
    if rect.is_empty() {
        return;
    }

    let fps_val = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        0.0
    };
    let ms_val = if frame_ms.is_finite() && frame_ms > 0.0 {
        frame_ms
    } else {
        0.0
    };

    let status_col = if fps_val >= 55.0 {
        im_col32(82, 209, 128, 255)
    } else if fps_val >= 30.0 {
        im_col32(245, 190, 65, 255)
    } else {
        im_col32(235, 87, 87, 255)
    };

    let rounding = 4.0_f32.min(rect.height() * 0.5);
    dl.add_rect_filled_ex(
        rect.min,
        rect.max,
        im_col32(16, 20, 26, 212),
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    dl.add_rect_ex(
        rect.min,
        rect.max,
        im_col32(255, 255, 255, 38),
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
        1.0,
    );

    let dot_r = 3.5_f32.min((rect.height() * 0.25).max(0.5));
    let dot_center = Vec2::new(rect.min.x + 10.0, rect.center().y);
    let text_x = if dot_center.x + dot_r < rect.max.x {
        dl.add_circle_filled(dot_center, dot_r, status_col);
        dot_center.x + dot_r + 7.0
    } else {
        rect.min.x + 6.0
    };

    let label = format!("{fps_val:.0} FPS  {ms_val:.1} ms");
    let text_sz = fonts.calc_text_size(&label);
    let text_pos = Vec2::new(text_x, rect.min.y + (rect.height() - text_sz.y) * 0.5);

    dl.push_clip_rect(rect.min, rect.max, true);
    dl.add_text_with_atlas(fonts, text_pos, im_col32(236, 240, 246, 255), &label);
    dl.pop_clip_rect();
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_indices_valid(list: &DrawList) {
        for cmd in &list.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= list.idx_buffer.len(), "cmd idx range out of bounds");
            for &idx in &list.idx_buffer[cmd.idx_offset as usize..end] {
                assert!(
                    (cmd.vtx_offset + idx) < list.vtx_buffer.len() as u32,
                    "vertex index out of bounds"
                );
            }
        }
    }

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn toast_queue_respects_max_cap() {
        let mut q = ToastQueue::new(3);
        assert_eq!(q.max_cap(), 3);
        assert!(q.is_empty());

        q.push("one", ToastLevel::Info, 2.0);
        q.push("two", ToastLevel::Success, 2.0);
        q.push("three", ToastLevel::Warning, 2.0);
        q.push("four", ToastLevel::Error, 2.0);

        assert_eq!(q.len(), 3);
        let texts: Vec<&str> = q.entries().iter().map(|e| e.text.as_str()).collect();
        assert_eq!(texts, vec!["two", "three", "four"]);
    }

    #[test]
    fn toast_expiry_and_tick() {
        let mut q = ToastQueue::new(4);
        q.push("short", ToastLevel::Info, 1.0);
        q.push("long", ToastLevel::Success, 3.0);
        q.push("zero", ToastLevel::Error, 0.0);

        // Zero-duration toast expires immediately on tick; negative/NaN dt does not rewind.
        q.tick(-5.0);
        assert_eq!(q.len(), 2);
        q.tick(f32::NAN);
        assert_eq!(q.len(), 2);

        q.tick(0.6);
        assert_eq!(q.len(), 2);
        assert!(approx_eq(q.entries()[0].elapsed, 0.6, 1e-5));

        q.tick(0.45);
        assert_eq!(q.len(), 1);
        assert_eq!(q.entries()[0].text, "long");

        q.tick(2.0);
        assert!(q.is_empty());
    }

    #[test]
    fn toast_fade_alpha_curve() {
        let mut entry = ToastEntry::new("fade", ToastLevel::Info, 3.0);

        // At t = 0: fully transparent start of fade-in.
        assert_eq!(entry.fade_alpha(), 0.0);

        // Halfway through 0.20s fade-in.
        entry.elapsed = 0.10;
        assert!(approx_eq(entry.fade_alpha(), 0.5, 1e-4));

        // End of fade-in and mid hold plateau.
        entry.elapsed = 0.20;
        assert!(approx_eq(entry.fade_alpha(), 1.0, 1e-4));
        entry.elapsed = 1.50;
        assert!(approx_eq(entry.fade_alpha(), 1.0, 1e-4));

        // Start of 0.45s fade-out (3.0 - 0.45 = 2.55).
        entry.elapsed = 2.55;
        assert!(approx_eq(entry.fade_alpha(), 1.0, 1e-4));

        // Halfway through fade-out.
        entry.elapsed = 2.775;
        assert!(approx_eq(entry.fade_alpha(), 0.5, 1e-4));

        // Expired and beyond.
        entry.elapsed = 3.0;
        assert_eq!(entry.fade_alpha(), 0.0);
        entry.elapsed = 4.0;
        assert_eq!(entry.fade_alpha(), 0.0);

        // Invalid negative/NaN elapsed returns 0.
        entry.elapsed = -0.1;
        assert_eq!(entry.fade_alpha(), 0.0);
        entry.elapsed = f32::NAN;
        assert_eq!(entry.fade_alpha(), 0.0);

        // Short duration scales fade windows proportionally (0.4 -> in 0.10, out 0.14).
        let mut short = ToastEntry::new("brief", ToastLevel::Warning, 0.4);
        short.elapsed = 0.05;
        assert!(approx_eq(short.fade_alpha(), 0.5, 1e-4));
        short.elapsed = 0.20;
        assert!(approx_eq(short.fade_alpha(), 1.0, 1e-4));
        short.elapsed = 0.33;
        assert!(approx_eq(short.fade_alpha(), 0.5, 1e-4));
    }

    #[test]
    fn toast_draw_applies_fade_alpha_and_skips_expired() {
        let fonts = FontAtlas::new();
        let rect = Rect::from_coords(0.0, 0.0, 800.0, 600.0);
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();

        let mut q = ToastQueue::new(4);
        q.push("hello", ToastLevel::Success, 2.0);

        // At elapsed = 0.0, fade_alpha is 0 so nothing should be emitted.
        q.draw(&mut dl, &fonts, rect);
        assert!(dl.vtx_buffer.is_empty());

        // Halfway through fade-in (0.10s): vertices are emitted with reduced alpha.
        q.tick(0.10);
        q.draw(&mut dl, &fonts, rect);
        assert!(!dl.vtx_buffer.is_empty());
        assert_indices_valid(&dl);
        let max_alpha_in = dl
            .vtx_buffer
            .iter()
            .map(|v| im_col32_a(v.col))
            .max()
            .unwrap_or(0);
        assert!(max_alpha_in > 0 && max_alpha_in < 200);

        // Full plateau (0.50s): accent bar hits full alpha (255).
        dl.reset_for_new_frame();
        q.tick(0.40);
        q.draw(&mut dl, &fonts, rect);
        assert_indices_valid(&dl);
        let max_alpha_hold = dl
            .vtx_buffer
            .iter()
            .map(|v| im_col32_a(v.col))
            .max()
            .unwrap_or(0);
        assert_eq!(max_alpha_hold, 255);
    }

    #[test]
    fn bar_ratio_clamping() {
        assert_eq!(clamp_bar_ratio(-2.5), 0.0);
        assert_eq!(clamp_bar_ratio(f32::NEG_INFINITY), 0.0);
        assert_eq!(clamp_bar_ratio(f32::NAN), 0.0);
        assert_eq!(clamp_bar_ratio(0.0), 0.0);
        assert!(approx_eq(clamp_bar_ratio(0.37), 0.37, 1e-6));
        assert_eq!(clamp_bar_ratio(1.0), 1.0);
        assert_eq!(clamp_bar_ratio(4.2), 1.0);
        assert_eq!(clamp_bar_ratio(f32::INFINITY), 1.0);
    }

    #[test]
    fn draw_stat_bar_clamps_fill_bounds() {
        let rect = Rect::from_coords(10.0, 20.0, 210.0, 40.0);
        let bg = im_col32(20, 20, 20, 255);
        let fill = im_col32(0, 255, 0, 255);
        let border = im_col32(255, 255, 255, 255);

        // Empty rect emits nothing.
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        draw_stat_bar(&mut dl, Rect::ZERO, 0.5, bg, fill, border, 0.0);
        assert!(dl.vtx_buffer.is_empty());

        // Negative and NaN ratios emit background + border, no fill quad.
        for bad in [-0.5, f32::NAN, 0.0] {
            dl.reset_for_new_frame();
            draw_stat_bar(&mut dl, rect, bad, bg, fill, border, 0.0);
            assert_indices_valid(&dl);
            assert!(
                !dl.vtx_buffer.iter().any(|v| v.col == fill),
                "ratio {bad} should not emit fill vertices"
            );
        }

        // Half fill spans [10.0, 110.0].
        dl.reset_for_new_frame();
        draw_stat_bar(&mut dl, rect, 0.5, bg, fill, border, 0.0);
        assert_indices_valid(&dl);
        let fill_max_x = dl
            .vtx_buffer
            .iter()
            .filter(|v| v.col == fill)
            .map(|v| v.pos[0])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(approx_eq(fill_max_x, 110.0, 1e-4));

        // Over-1.0 ratio clamps cleanly to rect.max.x (210.0).
        dl.reset_for_new_frame();
        draw_stat_bar(&mut dl, rect, 2.5, bg, fill, border, 0.0);
        assert_indices_valid(&dl);
        let clamped_max_x = dl
            .vtx_buffer
            .iter()
            .filter(|v| v.col == fill)
            .map(|v| v.pos[0])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(approx_eq(clamped_max_x, rect.max.x, 1e-4));

        // Rounded bar produces valid indexed geometry.
        dl.reset_for_new_frame();
        draw_stat_bar(&mut dl, rect, 0.65, bg, fill, border, 6.0);
        assert_indices_valid(&dl);
        assert!(!dl.vtx_buffer.is_empty());
    }

    #[test]
    fn draw_crosshair_and_fps_badge_emit_valid_geometry() {
        let fonts = FontAtlas::new();
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();

        // Transparent or zero-size crosshair emits nothing.
        draw_crosshair(&mut dl, Vec2::new(100.0, 100.0), 8.0, 3.0, 0);
        draw_crosshair(
            &mut dl,
            Vec2::new(100.0, 100.0),
            0.0,
            3.0,
            im_col32(255, 255, 255, 255),
        );
        assert!(dl.vtx_buffer.is_empty());

        draw_crosshair(
            &mut dl,
            Vec2::new(400.0, 300.0),
            10.0,
            4.0,
            im_col32(255, 255, 255, 220),
        );
        assert!(!dl.vtx_buffer.is_empty());
        assert_indices_valid(&dl);

        let badge = Rect::from_coords(12.0, 12.0, 160.0, 38.0);
        for (fps, ms) in [(120.0, 8.3), (45.0, 22.2), (18.0, 55.6)] {
            dl.reset_for_new_frame();
            draw_fps_badge(&mut dl, &fonts, badge, fps, ms);
            assert!(!dl.vtx_buffer.is_empty());
            assert_indices_valid(&dl);
        }
    }
}
