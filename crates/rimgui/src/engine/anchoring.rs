// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Resolution anchoring, safe-area clamping, and non-compounding DPI/UI scale
//! helpers for game engines and resolution-independent HUDs.
//!
//! All functions are pure safe Rust with zero external dependencies and zero
//! per-frame heap allocations.

use crate::context::Context;
use crate::types::{Cond, Rect, Style, Vec2};

/// Nine-point anchor positions within a bounding rectangle.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Anchor {
    /// Top-left corner `(0.0, 0.0)`.
    #[default]
    TopLeft = 0,
    /// Top edge midpoint `(0.5, 0.0)`.
    TopCenter = 1,
    /// Top-right corner `(1.0, 0.0)`.
    TopRight = 2,
    /// Left edge midpoint `(0.0, 0.5)`.
    CenterLeft = 3,
    /// Exact center `(0.5, 0.5)`.
    Center = 4,
    /// Right edge midpoint `(1.0, 0.5)`.
    CenterRight = 5,
    /// Bottom-left corner `(0.0, 1.0)`.
    BottomLeft = 6,
    /// Bottom edge midpoint `(0.5, 1.0)`.
    BottomCenter = 7,
    /// Bottom-right corner `(1.0, 1.0)`.
    BottomRight = 8,
}

impl Anchor {
    /// All nine anchor variants in row-major order (top-left to bottom-right).
    pub const ALL: [Self; 9] = [
        Self::TopLeft,
        Self::TopCenter,
        Self::TopRight,
        Self::CenterLeft,
        Self::Center,
        Self::CenterRight,
        Self::BottomLeft,
        Self::BottomCenter,
        Self::BottomRight,
    ];

    /// Normalized pivot coordinates in `[0.0, 1.0]` matching this anchor.
    ///
    /// Pass directly to [`Context::set_next_window_pos_ex`] so the matching
    /// corner or edge of the window aligns with the resolved anchor point.
    #[inline]
    pub const fn pivot(&self) -> Vec2 {
        match self {
            Self::TopLeft => Vec2::new(0.0, 0.0),
            Self::TopCenter => Vec2::new(0.5, 0.0),
            Self::TopRight => Vec2::new(1.0, 0.0),
            Self::CenterLeft => Vec2::new(0.0, 0.5),
            Self::Center => Vec2::new(0.5, 0.5),
            Self::CenterRight => Vec2::new(1.0, 0.5),
            Self::BottomLeft => Vec2::new(0.0, 1.0),
            Self::BottomCenter => Vec2::new(0.5, 1.0),
            Self::BottomRight => Vec2::new(1.0, 1.0),
        }
    }
}

/// Computes the exact point inside `rect` corresponding to `anchor`.
#[inline]
pub fn anchor_point(rect: Rect, anchor: Anchor) -> Vec2 {
    let p = anchor.pivot();
    Vec2::new(
        rect.min.x + (rect.max.x - rect.min.x) * p.x,
        rect.min.y + (rect.max.y - rect.min.y) * p.y,
    )
}

/// Computes the anchored position inside `rect`, inset inward from anchored
/// edges by `margin`.
///
/// Edge coordinates (`pivot == 0.0` or `1.0`) shift toward the interior by
/// `+margin` or `-margin` respectively; centered axes (`pivot == 0.5`) are
/// unaffected by `margin`.
#[inline]
pub fn resolve_anchored_pos(rect: Rect, anchor: Anchor, margin: Vec2) -> Vec2 {
    let p = anchor.pivot();
    let base = anchor_point(rect, anchor);
    Vec2::new(
        base.x + (1.0 - 2.0 * p.x) * margin.x,
        base.y + (1.0 - 2.0 * p.y) * margin.y,
    )
}

/// Positions the next window relative to the full display rect
/// `(0, 0) .. ctx.io.display_size` using `anchor` and inward `margin`.
///
/// Automatically sets the window pivot to `anchor.pivot()`.
#[inline]
pub fn set_next_window_pos_anchor(ctx: &mut Context, anchor: Anchor, margin: Vec2, cond: Cond) {
    let rect = Rect::from_pos_size(Vec2::ZERO, ctx.io.display_size);
    set_next_window_pos_anchor_rect(ctx, rect, anchor, margin, cond);
}

/// Positions the next window relative to an arbitrary bounding `rect` using
/// `anchor` and inward `margin`.
///
/// Automatically sets the window pivot to `anchor.pivot()`.
#[inline]
pub fn set_next_window_pos_anchor_rect(
    ctx: &mut Context,
    rect: Rect,
    anchor: Anchor,
    margin: Vec2,
    cond: Cond,
) {
    let pos = resolve_anchored_pos(rect, anchor, margin);
    ctx.set_next_window_pos_ex(pos, cond, anchor.pivot());
}

/// Clamps `rect` into the safe area defined by `display_size` inset by
/// `padding` on all four sides.
///
/// If `rect` fits within the safe area, it is translated as needed while
/// preserving its width and height. If `rect` is larger than the safe area on
/// an axis, it is shrunk to span that axis's safe bounds. Negative `padding`
/// and `display_size` components are clamped to `0.0`. If `padding * 2` exceeds
/// `display_size` on an axis, the safe area collapses to the midpoint of that
/// axis so the returned rect remains inside `[0, display_size]`.
pub fn clamp_rect_to_safe_area(rect: Rect, display_size: Vec2, padding: Vec2) -> Rect {
    let disp_w = display_size.x.max(0.0);
    let disp_h = display_size.y.max(0.0);
    let pad_x = padding.x.max(0.0);
    let pad_y = padding.y.max(0.0);

    let safe_min_x = pad_x.min(disp_w * 0.5);
    let safe_min_y = pad_y.min(disp_h * 0.5);
    let safe_max_x = (disp_w - safe_min_x).max(safe_min_x);
    let safe_max_y = (disp_h - safe_min_y).max(safe_min_y);

    let safe_w = safe_max_x - safe_min_x;
    let safe_h = safe_max_y - safe_min_y;
    let w = rect.width().max(0.0);
    let h = rect.height().max(0.0);

    let (min_x, max_x) = if w >= safe_w {
        (safe_min_x, safe_max_x)
    } else {
        let clamped_min = rect.min.x.clamp(safe_min_x, safe_max_x - w);
        (clamped_min, clamped_min + w)
    };

    let (min_y, max_y) = if h >= safe_h {
        (safe_min_y, safe_max_y)
    } else {
        let clamped_min = rect.min.y.clamp(safe_min_y, safe_max_y - h);
        (clamped_min, clamped_min + h)
    };

    Rect::from_coords(min_x, min_y, max_x, max_y)
}

#[inline]
fn sanitize_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// Tracks an unscaled baseline [`Style`] and the active DPI/UI scale factor so
/// repeated scale updates never compound rounding error from
/// [`Style::scale_all_sizes`].
#[derive(Clone, Debug)]
pub struct DpiScaleState {
    /// Unscaled reference style captured at initialization or theme change.
    pub base_style: Style,
    /// Currently active positive finite scale factor (`1.0` = unscaled).
    pub current_scale: f32,
}

impl Default for DpiScaleState {
    fn default() -> Self {
        Self::new(Style::default())
    }
}

impl DpiScaleState {
    /// Creates a new tracker initialized from `base_style` at scale `1.0`.
    #[inline]
    pub fn new(base_style: Style) -> Self {
        Self {
            base_style,
            current_scale: 1.0,
        }
    }

    /// Captures `ctx.style` as the unscaled baseline at scale `1.0`.
    #[inline]
    pub fn from_context(ctx: &Context) -> Self {
        Self::new(ctx.style.clone())
    }

    /// Returns the currently applied scale factor.
    #[inline]
    pub fn current_scale(&self) -> f32 {
        self.current_scale
    }

    /// Returns a reference to the unscaled baseline style.
    #[inline]
    pub fn base_style(&self) -> &Style {
        &self.base_style
    }

    /// Replaces the unscaled baseline style (e.g. after switching themes).
    ///
    /// Does not modify `ctx.style` until [`Self::apply_scale`] is called.
    #[inline]
    pub fn set_base_style(&mut self, style: Style) {
        self.base_style = style;
    }

    /// Rebuilds `ctx.style` from `self.base_style` scaled by `scale` using
    /// [`Style::scale_all_sizes`].
    ///
    /// Always starts from `base_style` so calling this repeatedly with the same
    /// or changing scale factors never compounds rounding drift. Non-finite or
    /// non-positive scale factors fall back to `1.0`.
    pub fn apply_scale(&mut self, ctx: &mut Context, scale: f32) {
        let scale = sanitize_scale(scale);
        let mut scaled = self.base_style.clone();
        if (scale - 1.0).abs() > f32::EPSILON {
            scaled.scale_all_sizes(scale);
        }
        ctx.style = scaled;
        self.current_scale = scale;
    }

    /// Calls [`Self::apply_scale`] only if `scale` differs from
    /// `self.current_scale`. Returns `true` when `ctx.style` was updated.
    pub fn apply_scale_if_changed(&mut self, ctx: &mut Context, scale: f32) -> bool {
        let sanitized = sanitize_scale(scale);
        if (sanitized - self.current_scale).abs() <= f32::EPSILON {
            return false;
        }
        self.apply_scale(ctx, sanitized);
        true
    }

    /// Multiplies an unscaled scalar dimension by `self.current_scale`.
    #[inline]
    pub fn scaled_value(&self, base: f32) -> f32 {
        base * self.current_scale
    }

    /// Multiplies an unscaled [`Vec2`] dimension by `self.current_scale`.
    #[inline]
    pub fn scaled_vec2(&self, base: Vec2) -> Vec2 {
        base * self.current_scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NextWindowDataFlags;

    fn assert_vec2_approx(actual: Vec2, expected: Vec2) {
        assert!(
            (actual.x - expected.x).abs() < 1e-5 && (actual.y - expected.y).abs() < 1e-5,
            "expected ({}, {}), got ({}, {})",
            expected.x,
            expected.y,
            actual.x,
            actual.y
        );
    }

    fn assert_style_sizes_equal(a: &Style, b: &Style) {
        assert_vec2_approx(a.window_padding, b.window_padding);
        assert!((a.window_rounding - b.window_rounding).abs() < 1e-5);
        assert_vec2_approx(a.window_min_size, b.window_min_size);
        assert!((a.child_rounding - b.child_rounding).abs() < 1e-5);
        assert!((a.popup_rounding - b.popup_rounding).abs() < 1e-5);
        assert_vec2_approx(a.frame_padding, b.frame_padding);
        assert!((a.frame_rounding - b.frame_rounding).abs() < 1e-5);
        assert_vec2_approx(a.item_spacing, b.item_spacing);
        assert_vec2_approx(a.item_inner_spacing, b.item_inner_spacing);
        assert_vec2_approx(a.cell_padding, b.cell_padding);
        assert!((a.indent_spacing - b.indent_spacing).abs() < 1e-5);
        assert!((a.scrollbar_size - b.scrollbar_size).abs() < 1e-5);
        assert!((a.scrollbar_rounding - b.scrollbar_rounding).abs() < 1e-5);
        assert!((a.grab_min_size - b.grab_min_size).abs() < 1e-5);
        assert!((a.grab_rounding - b.grab_rounding).abs() < 1e-5);
        assert!((a.tab_rounding - b.tab_rounding).abs() < 1e-5);
        assert_vec2_approx(a.separator_text_padding, b.separator_text_padding);
        assert_vec2_approx(a.display_window_padding, b.display_window_padding);
        assert_vec2_approx(a.display_safe_area_padding, b.display_safe_area_padding);
        assert!((a.mouse_cursor_scale - b.mouse_cursor_scale).abs() < 1e-5);
    }

    #[test]
    fn all_nine_anchor_pivots() {
        let cases = [
            (Anchor::TopLeft, Vec2::new(0.0, 0.0)),
            (Anchor::TopCenter, Vec2::new(0.5, 0.0)),
            (Anchor::TopRight, Vec2::new(1.0, 0.0)),
            (Anchor::CenterLeft, Vec2::new(0.0, 0.5)),
            (Anchor::Center, Vec2::new(0.5, 0.5)),
            (Anchor::CenterRight, Vec2::new(1.0, 0.5)),
            (Anchor::BottomLeft, Vec2::new(0.0, 1.0)),
            (Anchor::BottomCenter, Vec2::new(0.5, 1.0)),
            (Anchor::BottomRight, Vec2::new(1.0, 1.0)),
        ];
        assert_eq!(Anchor::ALL.len(), cases.len());
        for (idx, (anchor, expected_pivot)) in cases.into_iter().enumerate() {
            assert_eq!(Anchor::ALL[idx], anchor);
            assert_vec2_approx(anchor.pivot(), expected_pivot);
        }
    }

    #[test]
    fn anchor_point_all_nine_positions() {
        let rect = Rect::from_coords(100.0, 200.0, 500.0, 600.0);
        let cases = [
            (Anchor::TopLeft, Vec2::new(100.0, 200.0)),
            (Anchor::TopCenter, Vec2::new(300.0, 200.0)),
            (Anchor::TopRight, Vec2::new(500.0, 200.0)),
            (Anchor::CenterLeft, Vec2::new(100.0, 400.0)),
            (Anchor::Center, Vec2::new(300.0, 400.0)),
            (Anchor::CenterRight, Vec2::new(500.0, 400.0)),
            (Anchor::BottomLeft, Vec2::new(100.0, 600.0)),
            (Anchor::BottomCenter, Vec2::new(300.0, 600.0)),
            (Anchor::BottomRight, Vec2::new(500.0, 600.0)),
        ];
        for (anchor, expected) in cases {
            assert_vec2_approx(anchor_point(rect, anchor), expected);
        }
    }

    #[test]
    fn resolve_anchored_pos_all_nine_with_margin() {
        let rect = Rect::from_coords(100.0, 200.0, 500.0, 600.0);
        let margin = Vec2::new(16.0, 24.0);
        let cases = [
            (Anchor::TopLeft, Vec2::new(116.0, 224.0)),
            (Anchor::TopCenter, Vec2::new(300.0, 224.0)),
            (Anchor::TopRight, Vec2::new(484.0, 224.0)),
            (Anchor::CenterLeft, Vec2::new(116.0, 400.0)),
            (Anchor::Center, Vec2::new(300.0, 400.0)),
            (Anchor::CenterRight, Vec2::new(484.0, 400.0)),
            (Anchor::BottomLeft, Vec2::new(116.0, 576.0)),
            (Anchor::BottomCenter, Vec2::new(300.0, 576.0)),
            (Anchor::BottomRight, Vec2::new(484.0, 576.0)),
        ];
        for (anchor, expected) in cases {
            assert_vec2_approx(resolve_anchored_pos(rect, anchor, margin), expected);
        }
    }

    #[test]
    fn set_next_window_pos_anchor_uses_display_size() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1920.0, 1080.0);
        set_next_window_pos_anchor(
            &mut ctx,
            Anchor::BottomRight,
            Vec2::new(20.0, 10.0),
            Cond::FIRST_USE_EVER,
        );
        assert!(
            ctx.next_window_data
                .flags
                .contains(NextWindowDataFlags::HAS_POS)
        );
        assert_vec2_approx(ctx.next_window_data.pos_val, Vec2::new(1900.0, 1070.0));
        assert_vec2_approx(ctx.next_window_data.pos_pivot_val, Vec2::new(1.0, 1.0));
        assert_eq!(ctx.next_window_data.pos_cond, Cond::FIRST_USE_EVER);
    }

    #[test]
    fn set_next_window_pos_anchor_rect_uses_custom_rect() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1920.0, 1080.0);
        let panel = Rect::from_coords(50.0, 40.0, 450.0, 340.0);
        set_next_window_pos_anchor_rect(
            &mut ctx,
            panel,
            Anchor::TopCenter,
            Vec2::new(12.0, 8.0),
            Cond::ALWAYS,
        );
        assert!(
            ctx.next_window_data
                .flags
                .contains(NextWindowDataFlags::HAS_POS)
        );
        assert_vec2_approx(ctx.next_window_data.pos_val, Vec2::new(250.0, 48.0));
        assert_vec2_approx(ctx.next_window_data.pos_pivot_val, Vec2::new(0.5, 0.0));
        assert_eq!(ctx.next_window_data.pos_cond, Cond::ALWAYS);
    }

    #[test]
    fn clamp_rect_inside_safe_area_unchanged() {
        let display = Vec2::new(1280.0, 720.0);
        let pad = Vec2::new(16.0, 12.0);
        let rect = Rect::from_pos_size(Vec2::new(100.0, 80.0), Vec2::new(200.0, 150.0));
        let clamped = clamp_rect_to_safe_area(rect, display, pad);
        assert_vec2_approx(clamped.min, rect.min);
        assert_vec2_approx(clamped.max, rect.max);
    }

    #[test]
    fn clamp_rect_overflowing_edges_preserves_size() {
        let display = Vec2::new(800.0, 600.0);
        let pad = Vec2::new(20.0, 10.0);

        let left_top = Rect::from_pos_size(Vec2::new(-50.0, -30.0), Vec2::new(120.0, 80.0));
        let clamped_lt = clamp_rect_to_safe_area(left_top, display, pad);
        assert_vec2_approx(clamped_lt.min, Vec2::new(20.0, 10.0));
        assert_vec2_approx(clamped_lt.size(), Vec2::new(120.0, 80.0));

        let right_bot = Rect::from_pos_size(Vec2::new(750.0, 560.0), Vec2::new(120.0, 80.0));
        let clamped_rb = clamp_rect_to_safe_area(right_bot, display, pad);
        assert_vec2_approx(clamped_rb.max, Vec2::new(780.0, 590.0));
        assert_vec2_approx(clamped_rb.size(), Vec2::new(120.0, 80.0));
    }

    #[test]
    fn clamp_rect_oversized_shrinks_to_safe_area() {
        let display = Vec2::new(400.0, 300.0);
        let pad = Vec2::new(25.0, 15.0);
        let huge = Rect::from_coords(-100.0, -50.0, 900.0, 700.0);
        let clamped = clamp_rect_to_safe_area(huge, display, pad);
        assert_vec2_approx(clamped.min, Vec2::new(25.0, 15.0));
        assert_vec2_approx(clamped.max, Vec2::new(375.0, 285.0));
    }

    #[test]
    fn clamp_rect_extreme_padding_and_negative_inputs() {
        let display = Vec2::new(100.0, 100.0);
        let rect = Rect::from_pos_size(Vec2::new(10.0, 10.0), Vec2::new(50.0, 50.0));

        // Padding larger than half the display collapses cleanly to midpoint.
        let collapsed = clamp_rect_to_safe_area(rect, display, Vec2::new(80.0, 80.0));
        assert_vec2_approx(collapsed.min, Vec2::new(50.0, 50.0));
        assert_vec2_approx(collapsed.max, Vec2::new(50.0, 50.0));

        // Negative padding behaves like zero padding.
        let neg_pad_rect = Rect::from_pos_size(Vec2::new(-5.0, 80.0), Vec2::new(40.0, 40.0));
        let clamped = clamp_rect_to_safe_area(neg_pad_rect, display, Vec2::new(-10.0, -10.0));
        assert_vec2_approx(clamped.min, Vec2::new(0.0, 60.0));
        assert_vec2_approx(clamped.max, Vec2::new(40.0, 100.0));

        // Zero display size yields empty rect at origin.
        let zero_disp = clamp_rect_to_safe_area(rect, Vec2::ZERO, Vec2::new(10.0, 10.0));
        assert_vec2_approx(zero_disp.min, Vec2::ZERO);
        assert_vec2_approx(zero_disp.max, Vec2::ZERO);

        // Inverted rect does not panic and normalizes size to zero.
        let inverted = Rect::from_coords(80.0, 80.0, 20.0, 20.0);
        let inv_clamped = clamp_rect_to_safe_area(inverted, display, Vec2::new(10.0, 10.0));
        assert!(!inv_clamped.is_inverted());
    }

    #[test]
    fn dpi_scale_state_repeated_scaling_no_drift() {
        let mut ctx = Context::new();
        let base = Style::dark();
        let mut expected_150 = base.clone();
        expected_150.scale_all_sizes(1.5);
        let mut expected_200 = base.clone();
        expected_200.scale_all_sizes(2.0);
        let mut expected_075 = base.clone();
        expected_075.scale_all_sizes(0.75);

        let mut dpi = DpiScaleState::from_context(&ctx);
        assert!((dpi.current_scale() - 1.0).abs() < 1e-5);

        // Apply 1.5x repeatedly — must never compound.
        for _ in 0..10 {
            dpi.apply_scale(&mut ctx, 1.5);
            assert_style_sizes_equal(&ctx.style, &expected_150);
            assert!((dpi.current_scale() - 1.5).abs() < 1e-5);
        }

        // Cycle across multiple scales and confirm exact match each time.
        for scale in [2.0, 0.75, 1.5, 2.0, 0.75, 1.5] {
            dpi.apply_scale(&mut ctx, scale);
            let target = if (scale - 1.5).abs() < 1e-5 {
                &expected_150
            } else if (scale - 2.0).abs() < 1e-5 {
                &expected_200
            } else {
                &expected_075
            };
            assert_style_sizes_equal(&ctx.style, target);
        }

        // Returning to 1.0 restores the exact unscaled base style.
        dpi.apply_scale(&mut ctx, 1.0);
        assert_style_sizes_equal(&ctx.style, &base);
        assert!((dpi.current_scale() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn dpi_scale_state_sanitizes_invalid_and_skips_unchanged() {
        let mut ctx = Context::new();
        let base = Style::dark();
        let mut dpi = DpiScaleState::new(base.clone());

        assert!(!dpi.apply_scale_if_changed(&mut ctx, 1.0));
        assert!(dpi.apply_scale_if_changed(&mut ctx, 2.0));
        assert!(!dpi.apply_scale_if_changed(&mut ctx, 2.0));
        assert_vec2_approx(dpi.scaled_vec2(Vec2::new(10.0, 5.0)), Vec2::new(20.0, 10.0));
        assert!((dpi.scaled_value(12.0) - 24.0).abs() < 1e-5);

        for bad in [0.0, -1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            dpi.apply_scale(&mut ctx, bad);
            assert!((dpi.current_scale() - 1.0).abs() < 1e-5);
            assert_style_sizes_equal(&ctx.style, &base);
        }

        let mut custom = Style::light();
        custom.window_padding = Vec2::new(10.0, 6.0);
        dpi.set_base_style(custom);
        dpi.apply_scale(&mut ctx, 1.5);
        assert_vec2_approx(ctx.style.window_padding, Vec2::new(15.0, 9.0));
    }
}
