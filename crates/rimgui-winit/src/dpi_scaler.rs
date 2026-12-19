// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use rimgui::{Context, Style, Vec2};

/// Minimum allowed monitor DPI scale factor.
pub const MIN_MONITOR_SCALE: f64 = 0.25;
/// Maximum allowed monitor DPI scale factor.
pub const MAX_MONITOR_SCALE: f64 = 8.0;

/// Minimum allowed user-configured UI zoom factor.
pub const MIN_USER_UI_SCALE: f32 = 0.5;
/// Maximum allowed user-configured UI zoom factor.
pub const MAX_USER_UI_SCALE: f32 = 4.0;

/// Clamps a monitor DPI scale into `[MIN_MONITOR_SCALE, MAX_MONITOR_SCALE]`.
///
/// Non-finite inputs (`NaN`, `inf`, `-inf`) fall back to `1.0`.
#[inline]
fn clamp_monitor_scale(scale: f64) -> f64 {
    if scale.is_finite() {
        scale.clamp(MIN_MONITOR_SCALE, MAX_MONITOR_SCALE)
    } else {
        1.0
    }
}

/// Clamps a user UI zoom factor into `[MIN_USER_UI_SCALE, MAX_USER_UI_SCALE]`.
///
/// Non-finite inputs (`NaN`, `inf`, `-inf`) fall back to `1.0`.
#[inline]
fn clamp_user_ui_scale(scale: f32) -> f32 {
    if scale.is_finite() {
        scale.clamp(MIN_USER_UI_SCALE, MAX_USER_UI_SCALE)
    } else {
        1.0
    }
}

/// Tracks monitor DPI scale and user UI zoom independently, applying
/// non-compounding style and framebuffer scaling to a [`Context`].
///
/// In RimGui's coordinate pipeline (`winit` -> `rimgui` -> `rimgui-wgpu`):
/// - `ctx.io.display_size` is expressed in OS logical pixels (`physical / monitor_scale`).
/// - `ctx.io.display_framebuffer_scale` carries `monitor_scale` so scissor rects
///   map logical coordinates to physical framebuffer pixels.
/// - `ctx.style` is always cloned from `base_style` and scaled by `user_ui_scale`
///   alone, preventing both double-DPI scaling on HiDPI monitors and compounding
///   truncation drift from repeated [`Style::scale_all_sizes`] calls.
/// - [`Self::effective_scale`] returns `monitor_scale * user_ui_scale`, the total
///   ratio from base UI logical units to physical pixels (useful for font atlas
///   rasterization or diagnostics).
#[derive(Clone, Debug)]
pub struct DpiScaler {
    monitor_scale: f64,
    user_ui_scale: f32,
    base_style: Style,
}

impl Default for DpiScaler {
    fn default() -> Self {
        Self::new(1.0, 1.0, Style::default())
    }
}

impl DpiScaler {
    /// Creates a new `DpiScaler`, clamping out-of-range scales and falling
    /// back to `1.0` for non-finite values.
    pub fn new(monitor_scale: f64, user_ui_scale: f32, base_style: Style) -> Self {
        Self {
            monitor_scale: clamp_monitor_scale(monitor_scale),
            user_ui_scale: clamp_user_ui_scale(user_ui_scale),
            base_style,
        }
    }

    /// Creates a `DpiScaler` initialized from `monitor_scale`, using `ctx.style`
    /// as the unscaled baseline and `user_ui_scale = 1.0`.
    pub fn from_context(monitor_scale: f64, ctx: &Context) -> Self {
        Self::new(monitor_scale, 1.0, ctx.style.clone())
    }

    /// Returns the clamped monitor DPI scale factor.
    #[inline]
    pub fn monitor_scale(&self) -> f64 {
        self.monitor_scale
    }

    /// Returns the clamped user UI zoom factor.
    #[inline]
    pub fn user_ui_scale(&self) -> f32 {
        self.user_ui_scale
    }

    /// Returns the unscaled baseline [`Style`] cloned on every [`Self::apply_to_context`].
    #[inline]
    pub fn base_style(&self) -> &Style {
        &self.base_style
    }

    /// Replaces the unscaled baseline [`Style`] (for example when switching themes).
    ///
    /// Call [`Self::apply_to_context`] afterward to push the rescaled style into
    /// the [`Context`].
    #[inline]
    pub fn set_base_style(&mut self, style: Style) {
        self.base_style = style;
    }

    /// Returns the combined effective scale (`monitor_scale * user_ui_scale`),
    /// representing physical pixels per base UI logical unit.
    #[inline]
    pub fn effective_scale(&self) -> f32 {
        (self.monitor_scale * f64::from(self.user_ui_scale)) as f32
    }

    /// Converts an OS logical coordinate or size to physical framebuffer pixels
    /// using `monitor_scale`.
    #[inline]
    pub fn logical_to_physical(&self, logical: Vec2) -> Vec2 {
        Vec2::new(
            (f64::from(logical.x) * self.monitor_scale) as f32,
            (f64::from(logical.y) * self.monitor_scale) as f32,
        )
    }

    /// Converts a physical framebuffer coordinate or size to OS logical pixels
    /// using `monitor_scale`.
    #[inline]
    pub fn physical_to_logical(&self, physical: Vec2) -> Vec2 {
        Vec2::new(
            (f64::from(physical.x) / self.monitor_scale) as f32,
            (f64::from(physical.y) / self.monitor_scale) as f32,
        )
    }

    /// Updates the monitor DPI scale (clamped to `[MIN_MONITOR_SCALE, MAX_MONITOR_SCALE]`).
    ///
    /// Returns `true` if the clamped scale changed from the previous value.
    pub fn update_monitor_scale(&mut self, scale: f64) -> bool {
        let clamped = clamp_monitor_scale(scale);
        if clamped.to_bits() == self.monitor_scale.to_bits() {
            return false;
        }
        self.monitor_scale = clamped;
        true
    }

    /// Updates the user UI zoom factor (clamped to `[MIN_USER_UI_SCALE, MAX_USER_UI_SCALE]`).
    ///
    /// Returns `true` if the clamped scale changed from the previous value.
    pub fn set_user_ui_scale(&mut self, scale: f32) -> bool {
        let clamped = clamp_user_ui_scale(scale);
        if clamped.to_bits() == self.user_ui_scale.to_bits() {
            return false;
        }
        self.user_ui_scale = clamped;
        true
    }

    /// Applies the current scaling state to `ctx` without compounding drift.
    ///
    /// Clones `base_style`, scales it by `user_ui_scale` (skipping
    /// [`Style::scale_all_sizes`] when `user_ui_scale == 1.0` so fractional
    /// baseline values are preserved verbatim), replaces `ctx.style`, and sets
    /// `ctx.io.display_framebuffer_scale` to `monitor_scale`.
    pub fn apply_to_context(&self, ctx: &mut Context) {
        let mut scaled = self.base_style.clone();
        if (self.user_ui_scale - 1.0).abs() > f32::EPSILON {
            scaled.scale_all_sizes(self.user_ui_scale);
        }
        ctx.style = scaled;
        ctx.io.display_framebuffer_scale = Vec2::splat(self.monitor_scale as f32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_style_bit_eq(actual: &Style, expected: &Style) {
        assert_eq!(actual.alpha.to_bits(), expected.alpha.to_bits());
        assert_eq!(
            actual.disabled_alpha.to_bits(),
            expected.disabled_alpha.to_bits()
        );
        assert_eq!(
            actual.window_padding.x.to_bits(),
            expected.window_padding.x.to_bits()
        );
        assert_eq!(
            actual.window_padding.y.to_bits(),
            expected.window_padding.y.to_bits()
        );
        assert_eq!(
            actual.window_rounding.to_bits(),
            expected.window_rounding.to_bits()
        );
        assert_eq!(
            actual.window_border_size.to_bits(),
            expected.window_border_size.to_bits()
        );
        assert_eq!(
            actual.window_min_size.x.to_bits(),
            expected.window_min_size.x.to_bits()
        );
        assert_eq!(
            actual.window_min_size.y.to_bits(),
            expected.window_min_size.y.to_bits()
        );
        assert_eq!(
            actual.window_title_align.x.to_bits(),
            expected.window_title_align.x.to_bits()
        );
        assert_eq!(
            actual.window_title_align.y.to_bits(),
            expected.window_title_align.y.to_bits()
        );
        assert_eq!(
            actual.child_rounding.to_bits(),
            expected.child_rounding.to_bits()
        );
        assert_eq!(
            actual.child_border_size.to_bits(),
            expected.child_border_size.to_bits()
        );
        assert_eq!(
            actual.popup_rounding.to_bits(),
            expected.popup_rounding.to_bits()
        );
        assert_eq!(
            actual.popup_border_size.to_bits(),
            expected.popup_border_size.to_bits()
        );
        assert_eq!(
            actual.frame_padding.x.to_bits(),
            expected.frame_padding.x.to_bits()
        );
        assert_eq!(
            actual.frame_padding.y.to_bits(),
            expected.frame_padding.y.to_bits()
        );
        assert_eq!(
            actual.frame_rounding.to_bits(),
            expected.frame_rounding.to_bits()
        );
        assert_eq!(
            actual.frame_border_size.to_bits(),
            expected.frame_border_size.to_bits()
        );
        assert_eq!(
            actual.item_spacing.x.to_bits(),
            expected.item_spacing.x.to_bits()
        );
        assert_eq!(
            actual.item_spacing.y.to_bits(),
            expected.item_spacing.y.to_bits()
        );
        assert_eq!(
            actual.item_inner_spacing.x.to_bits(),
            expected.item_inner_spacing.x.to_bits()
        );
        assert_eq!(
            actual.item_inner_spacing.y.to_bits(),
            expected.item_inner_spacing.y.to_bits()
        );
        assert_eq!(
            actual.indent_spacing.to_bits(),
            expected.indent_spacing.to_bits()
        );
        assert_eq!(
            actual.cell_padding.x.to_bits(),
            expected.cell_padding.x.to_bits()
        );
        assert_eq!(
            actual.cell_padding.y.to_bits(),
            expected.cell_padding.y.to_bits()
        );
        assert_eq!(
            actual.scrollbar_size.to_bits(),
            expected.scrollbar_size.to_bits()
        );
        assert_eq!(
            actual.scrollbar_rounding.to_bits(),
            expected.scrollbar_rounding.to_bits()
        );
        assert_eq!(
            actual.grab_min_size.to_bits(),
            expected.grab_min_size.to_bits()
        );
        assert_eq!(
            actual.grab_rounding.to_bits(),
            expected.grab_rounding.to_bits()
        );
        assert_eq!(
            actual.tab_rounding.to_bits(),
            expected.tab_rounding.to_bits()
        );
        assert_eq!(
            actual.tab_border_size.to_bits(),
            expected.tab_border_size.to_bits()
        );
        assert_eq!(
            actual.button_text_align.x.to_bits(),
            expected.button_text_align.x.to_bits()
        );
        assert_eq!(
            actual.button_text_align.y.to_bits(),
            expected.button_text_align.y.to_bits()
        );
        assert_eq!(
            actual.selectable_text_align.x.to_bits(),
            expected.selectable_text_align.x.to_bits()
        );
        assert_eq!(
            actual.selectable_text_align.y.to_bits(),
            expected.selectable_text_align.y.to_bits()
        );
        assert_eq!(
            actual.separator_text_border_size.to_bits(),
            expected.separator_text_border_size.to_bits()
        );
        assert_eq!(
            actual.separator_text_align.x.to_bits(),
            expected.separator_text_align.x.to_bits()
        );
        assert_eq!(
            actual.separator_text_align.y.to_bits(),
            expected.separator_text_align.y.to_bits()
        );
        assert_eq!(
            actual.separator_text_padding.x.to_bits(),
            expected.separator_text_padding.x.to_bits()
        );
        assert_eq!(
            actual.separator_text_padding.y.to_bits(),
            expected.separator_text_padding.y.to_bits()
        );
        assert_eq!(
            actual.display_window_padding.x.to_bits(),
            expected.display_window_padding.x.to_bits()
        );
        assert_eq!(
            actual.display_window_padding.y.to_bits(),
            expected.display_window_padding.y.to_bits()
        );
        assert_eq!(
            actual.display_safe_area_padding.x.to_bits(),
            expected.display_safe_area_padding.x.to_bits()
        );
        assert_eq!(
            actual.display_safe_area_padding.y.to_bits(),
            expected.display_safe_area_padding.y.to_bits()
        );
        assert_eq!(
            actual.mouse_cursor_scale.to_bits(),
            expected.mouse_cursor_scale.to_bits()
        );
        assert_eq!(actual.anti_aliased_lines, expected.anti_aliased_lines);
        assert_eq!(actual.anti_aliased_fill, expected.anti_aliased_fill);
        for (a, b) in actual.colors.iter().zip(expected.colors.iter()) {
            assert_eq!(a.x.to_bits(), b.x.to_bits());
            assert_eq!(a.y.to_bits(), b.y.to_bits());
            assert_eq!(a.z.to_bits(), b.z.to_bits());
            assert_eq!(a.w.to_bits(), b.w.to_bits());
        }
    }

    #[test]
    fn default_and_from_context_initialize_baseline() {
        let scaler = DpiScaler::default();
        assert_eq!(scaler.monitor_scale(), 1.0);
        assert_eq!(scaler.user_ui_scale(), 1.0);
        assert_eq!(scaler.effective_scale(), 1.0);

        let mut ctx = Context::new();
        ctx.style.window_padding = Vec2::new(10.5, 6.5);
        let from_ctx = DpiScaler::from_context(1.5, &ctx);
        assert_eq!(from_ctx.monitor_scale(), 1.5);
        assert_eq!(from_ctx.user_ui_scale(), 1.0);
        assert_eq!(from_ctx.effective_scale(), 1.5);
        assert_style_bit_eq(from_ctx.base_style(), &ctx.style);
    }

    #[test]
    fn clamps_out_of_range_and_non_finite_scales() {
        let mut scaler = DpiScaler::new(-2.0, 99.0, Style::dark());
        assert_eq!(scaler.monitor_scale(), MIN_MONITOR_SCALE);
        assert_eq!(scaler.user_ui_scale(), MAX_USER_UI_SCALE);

        assert!(!scaler.update_monitor_scale(0.0));
        assert_eq!(scaler.monitor_scale(), MIN_MONITOR_SCALE);

        assert!(scaler.update_monitor_scale(100.0));
        assert_eq!(scaler.monitor_scale(), MAX_MONITOR_SCALE);

        assert!(scaler.update_monitor_scale(f64::NAN));
        assert_eq!(scaler.monitor_scale(), 1.0);
        assert!(!scaler.update_monitor_scale(f64::INFINITY));
        assert_eq!(scaler.monitor_scale(), 1.0);
        assert!(!scaler.update_monitor_scale(f64::NEG_INFINITY));
        assert_eq!(scaler.monitor_scale(), 1.0);

        assert!(scaler.set_user_ui_scale(-10.0));
        assert_eq!(scaler.user_ui_scale(), MIN_USER_UI_SCALE);
        assert!(!scaler.set_user_ui_scale(0.1));
        assert_eq!(scaler.user_ui_scale(), MIN_USER_UI_SCALE);

        assert!(scaler.set_user_ui_scale(f32::MAX));
        assert_eq!(scaler.user_ui_scale(), MAX_USER_UI_SCALE);
        assert!(!scaler.set_user_ui_scale(10.0));
        assert_eq!(scaler.user_ui_scale(), MAX_USER_UI_SCALE);

        assert!(scaler.set_user_ui_scale(f32::NAN));
        assert_eq!(scaler.user_ui_scale(), 1.0);
        assert!(!scaler.set_user_ui_scale(f32::INFINITY));
        assert_eq!(scaler.user_ui_scale(), 1.0);
        assert!(!scaler.set_user_ui_scale(f32::NEG_INFINITY));
        assert_eq!(scaler.user_ui_scale(), 1.0);
    }

    #[test]
    fn logical_physical_round_trip() {
        let samples = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1280.0, 720.0),
            Vec2::new(317.5, 211.25),
            Vec2::new(-40.0, 19.75),
        ];
        for &mon_scale in &[0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0] {
            let scaler = DpiScaler::new(mon_scale, 1.75, Style::dark());
            for &logical in &samples {
                let physical = scaler.logical_to_physical(logical);
                let expected_x = (f64::from(logical.x) * mon_scale) as f32;
                let expected_y = (f64::from(logical.y) * mon_scale) as f32;
                assert!((physical.x - expected_x).abs() < 1e-4);
                assert!((physical.y - expected_y).abs() < 1e-4);

                let back = scaler.physical_to_logical(physical);
                assert!((back.x - logical.x).abs() < 1e-4);
                assert!((back.y - logical.y).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn zero_drift_across_repeated_scale_changes() {
        let mut base = Style::dark();
        // Include fractional baseline values to verify 1.0 skips floor().
        base.window_padding = Vec2::new(7.5, 9.25);
        base.frame_padding = Vec2::new(4.5, 3.5);
        base.scrollbar_size = 13.75;

        let mut scaler = DpiScaler::new(1.0, 1.0, base.clone());
        let mut ctx = Context::new();

        let monitor_seq = [1.0, 1.25, 1.5, 2.0, 1.75, 3.0, 1.0];
        let ui_seq = [1.0, 1.25, 1.5, 0.75, 2.0, 1.33, 0.6, 3.0, 1.7, 1.0];

        for pass in 0..50 {
            let mon = monitor_seq[pass % monitor_seq.len()];
            scaler.update_monitor_scale(mon);

            for &ui in &ui_seq {
                scaler.set_user_ui_scale(ui);
                scaler.apply_to_context(&mut ctx);

                let mut expected = base.clone();
                if (ui - 1.0).abs() > f32::EPSILON {
                    expected.scale_all_sizes(ui);
                }

                assert_style_bit_eq(&ctx.style, &expected);
                assert_style_bit_eq(scaler.base_style(), &base);
                assert_eq!(ctx.io.display_framebuffer_scale, Vec2::splat(mon as f32));
                assert_eq!(
                    scaler.effective_scale().to_bits(),
                    ((mon * f64::from(ui)) as f32).to_bits()
                );
            }

            // Final element of ui_seq is 1.0, so ctx.style must match base bit-for-bit.
            assert_style_bit_eq(&ctx.style, &base);
        }
    }

    #[test]
    fn set_base_style_updates_theme_while_preserving_zoom() {
        let mut scaler = DpiScaler::new(2.0, 1.5, Style::dark());
        let mut ctx = Context::new();
        scaler.apply_to_context(&mut ctx);

        let light = Style::light();
        scaler.set_base_style(light.clone());
        scaler.apply_to_context(&mut ctx);

        let mut expected = light;
        expected.scale_all_sizes(1.5);
        assert_style_bit_eq(&ctx.style, &expected);
        assert_eq!(ctx.io.display_framebuffer_scale, Vec2::splat(2.0));
        assert_eq!(scaler.effective_scale(), 3.0);
    }
}
