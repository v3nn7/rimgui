// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Curated game-engine editor [`Style`] presets and smooth frame-rate-independent
//! theme interpolation.
//!
//! Zero external dependencies, zero `unsafe`, zero global mutable state, and zero
//! heap allocations.

use crate::types::{Col, Style, Vec2, Vec4};

/// Default exponential smoothing rate for [`ThemeAnimator`].
pub const DEFAULT_THEME_LERP_SPEED: f32 = 10.0;

/// Default per-channel convergence epsilon for [`ThemeAnimator`].
pub const DEFAULT_THEME_EPSILON: f32 = 1e-3;

/// Curated editor theme presets spanning popular game engines and Dear ImGui defaults.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum EditorTheme {
    UnrealDark = 0,
    GodotSlate = 1,
    UnityCharcoal = 2,
    CyberAmber = 3,
    HighContrast = 4,
    #[default]
    DearDark = 5,
    DearLight = 6,
    DearClassic = 7,
}

impl EditorTheme {
    /// All available editor themes in display order.
    pub const ALL: [Self; 8] = [
        Self::UnrealDark,
        Self::GodotSlate,
        Self::UnityCharcoal,
        Self::CyberAmber,
        Self::HighContrast,
        Self::DearDark,
        Self::DearLight,
        Self::DearClassic,
    ];

    /// Human-readable display name for this theme.
    #[inline]
    pub const fn name(self) -> &'static str {
        theme_name(self)
    }

    /// Builds a complete [`Style`] (colors and layout metrics) for this theme.
    #[inline]
    pub fn to_style(self) -> Style {
        build_theme_style(self)
    }

    /// Returns `true` for dark-background themes.
    #[inline]
    pub const fn is_dark(self) -> bool {
        !matches!(self, Self::DearLight)
    }
}

/// Returns the human-readable display name for `theme`.
#[inline]
pub const fn theme_name(theme: EditorTheme) -> &'static str {
    match theme {
        EditorTheme::UnrealDark => "Unreal Dark",
        EditorTheme::GodotSlate => "Godot Slate",
        EditorTheme::UnityCharcoal => "Unity Charcoal",
        EditorTheme::CyberAmber => "Cyber Amber",
        EditorTheme::HighContrast => "High Contrast",
        EditorTheme::DearDark => "Dear Dark",
        EditorTheme::DearLight => "Dear Light",
        EditorTheme::DearClassic => "Dear Classic",
    }
}

/// Builds a complete [`Style`] configured for the requested [`EditorTheme`].
pub fn build_theme_style(theme: EditorTheme) -> Style {
    match theme {
        EditorTheme::UnrealDark => build_unreal_dark(),
        EditorTheme::GodotSlate => build_godot_slate(),
        EditorTheme::UnityCharcoal => build_unity_charcoal(),
        EditorTheme::CyberAmber => build_cyber_amber(),
        EditorTheme::HighContrast => build_high_contrast(),
        EditorTheme::DearDark => Style::dark(),
        EditorTheme::DearLight => Style::light(),
        EditorTheme::DearClassic => Style::classic(),
    }
}

#[inline]
const fn rgba(r: f32, g: f32, b: f32, a: f32) -> Vec4 {
    Vec4::new(r, g, b, a)
}

#[inline]
fn set_col(colors: &mut [Vec4; Col::COUNT], col: Col, value: Vec4) {
    colors[col.index()] = value;
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_vec2(a: Vec2, b: Vec2, t: f32) -> Vec2 {
    Vec2::new(lerp_f32(a.x, b.x, t), lerp_f32(a.y, b.y, t))
}

#[inline]
fn lerp_vec4_clamped(a: Vec4, b: Vec4, t: f32) -> Vec4 {
    Vec4::new(
        lerp_f32(a.x, b.x, t).clamp(0.0, 1.0),
        lerp_f32(a.y, b.y, t).clamp(0.0, 1.0),
        lerp_f32(a.z, b.z, t).clamp(0.0, 1.0),
        lerp_f32(a.w, b.w, t).clamp(0.0, 1.0),
    )
}

/// Returns the maximum absolute per-channel difference across all [`Col`] slots.
fn max_color_delta(a: &[Vec4; Col::COUNT], b: &[Vec4; Col::COUNT]) -> f32 {
    let mut max_d = 0.0_f32;
    for i in 0..Col::COUNT {
        let ca = a[i];
        let cb = b[i];
        let d = (ca.x - cb.x)
            .abs()
            .max((ca.y - cb.y).abs())
            .max((ca.z - cb.z).abs())
            .max((ca.w - cb.w).abs());
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

/// Returns the maximum absolute difference across all numeric layout fields of [`Style`].
fn max_metric_delta(a: &Style, b: &Style) -> f32 {
    let vec2_delta = |u: Vec2, v: Vec2| (u.x - v.x).abs().max((u.y - v.y).abs());
    let mut max_d = 0.0_f32;
    max_d = max_d.max((a.alpha - b.alpha).abs());
    max_d = max_d.max((a.disabled_alpha - b.disabled_alpha).abs());
    max_d = max_d.max(vec2_delta(a.window_padding, b.window_padding));
    max_d = max_d.max((a.window_rounding - b.window_rounding).abs());
    max_d = max_d.max((a.window_border_size - b.window_border_size).abs());
    max_d = max_d.max(vec2_delta(a.window_min_size, b.window_min_size));
    max_d = max_d.max(vec2_delta(a.window_title_align, b.window_title_align));
    max_d = max_d.max((a.child_rounding - b.child_rounding).abs());
    max_d = max_d.max((a.child_border_size - b.child_border_size).abs());
    max_d = max_d.max((a.popup_rounding - b.popup_rounding).abs());
    max_d = max_d.max((a.popup_border_size - b.popup_border_size).abs());
    max_d = max_d.max(vec2_delta(a.frame_padding, b.frame_padding));
    max_d = max_d.max((a.frame_rounding - b.frame_rounding).abs());
    max_d = max_d.max((a.frame_border_size - b.frame_border_size).abs());
    max_d = max_d.max(vec2_delta(a.item_spacing, b.item_spacing));
    max_d = max_d.max(vec2_delta(a.item_inner_spacing, b.item_inner_spacing));
    max_d = max_d.max((a.indent_spacing - b.indent_spacing).abs());
    max_d = max_d.max(vec2_delta(a.cell_padding, b.cell_padding));
    max_d = max_d.max((a.scrollbar_size - b.scrollbar_size).abs());
    max_d = max_d.max((a.scrollbar_rounding - b.scrollbar_rounding).abs());
    max_d = max_d.max((a.grab_min_size - b.grab_min_size).abs());
    max_d = max_d.max((a.grab_rounding - b.grab_rounding).abs());
    max_d = max_d.max((a.tab_rounding - b.tab_rounding).abs());
    max_d = max_d.max((a.tab_border_size - b.tab_border_size).abs());
    max_d = max_d.max(vec2_delta(a.button_text_align, b.button_text_align));
    max_d = max_d.max(vec2_delta(a.selectable_text_align, b.selectable_text_align));
    max_d = max_d.max((a.separator_text_border_size - b.separator_text_border_size).abs());
    max_d = max_d.max(vec2_delta(a.separator_text_align, b.separator_text_align));
    max_d = max_d.max(vec2_delta(a.separator_text_padding, b.separator_text_padding));
    max_d = max_d.max(vec2_delta(a.display_window_padding, b.display_window_padding));
    max_d = max_d.max(vec2_delta(a.display_safe_area_padding, b.display_safe_area_padding));
    max_d = max_d.max((a.mouse_cursor_scale - b.mouse_cursor_scale).abs());
    max_d
}

/// Linearly interpolates every palette slot in `current.colors` toward
/// `target.colors` by factor `t` (clamped to `[0.0, 1.0]`).
///
/// `NaN` or `t <= 0.0` leaves `current` unchanged; `t >= 1.0` snaps exactly to
/// `target.colors`.
pub fn lerp_style_colors(current: &mut Style, target: &Style, t: f32) {
    if t.is_nan() || t <= 0.0 {
        return;
    }
    if t >= 1.0 {
        current.colors = target.colors;
        return;
    }
    for i in 0..Col::COUNT {
        current.colors[i] = lerp_vec4_clamped(current.colors[i], target.colors[i], t);
    }
}

/// Linearly interpolates non-color layout metrics of `current` toward `target`
/// by factor `t` (clamped to `[0.0, 1.0]`).
///
/// Boolean flags (`anti_aliased_lines`, `anti_aliased_fill`) flip at `t >= 0.5`.
pub fn lerp_style_metrics(current: &mut Style, target: &Style, t: f32) {
    if t.is_nan() || t <= 0.0 {
        return;
    }
    if t >= 1.0 {
        let saved_colors = current.colors;
        *current = target.clone();
        current.colors = saved_colors;
        return;
    }
    current.alpha = lerp_f32(current.alpha, target.alpha, t);
    current.disabled_alpha = lerp_f32(current.disabled_alpha, target.disabled_alpha, t);
    current.window_padding = lerp_vec2(current.window_padding, target.window_padding, t);
    current.window_rounding = lerp_f32(current.window_rounding, target.window_rounding, t);
    current.window_border_size = lerp_f32(current.window_border_size, target.window_border_size, t);
    current.window_min_size = lerp_vec2(current.window_min_size, target.window_min_size, t);
    current.window_title_align = lerp_vec2(current.window_title_align, target.window_title_align, t);
    current.child_rounding = lerp_f32(current.child_rounding, target.child_rounding, t);
    current.child_border_size = lerp_f32(current.child_border_size, target.child_border_size, t);
    current.popup_rounding = lerp_f32(current.popup_rounding, target.popup_rounding, t);
    current.popup_border_size = lerp_f32(current.popup_border_size, target.popup_border_size, t);
    current.frame_padding = lerp_vec2(current.frame_padding, target.frame_padding, t);
    current.frame_rounding = lerp_f32(current.frame_rounding, target.frame_rounding, t);
    current.frame_border_size = lerp_f32(current.frame_border_size, target.frame_border_size, t);
    current.item_spacing = lerp_vec2(current.item_spacing, target.item_spacing, t);
    current.item_inner_spacing = lerp_vec2(current.item_inner_spacing, target.item_inner_spacing, t);
    current.indent_spacing = lerp_f32(current.indent_spacing, target.indent_spacing, t);
    current.cell_padding = lerp_vec2(current.cell_padding, target.cell_padding, t);
    current.scrollbar_size = lerp_f32(current.scrollbar_size, target.scrollbar_size, t);
    current.scrollbar_rounding = lerp_f32(current.scrollbar_rounding, target.scrollbar_rounding, t);
    current.grab_min_size = lerp_f32(current.grab_min_size, target.grab_min_size, t);
    current.grab_rounding = lerp_f32(current.grab_rounding, target.grab_rounding, t);
    current.tab_rounding = lerp_f32(current.tab_rounding, target.tab_rounding, t);
    current.tab_border_size = lerp_f32(current.tab_border_size, target.tab_border_size, t);
    current.button_text_align = lerp_vec2(current.button_text_align, target.button_text_align, t);
    current.selectable_text_align =
        lerp_vec2(current.selectable_text_align, target.selectable_text_align, t);
    current.separator_text_border_size = lerp_f32(
        current.separator_text_border_size,
        target.separator_text_border_size,
        t,
    );
    current.separator_text_align =
        lerp_vec2(current.separator_text_align, target.separator_text_align, t);
    current.separator_text_padding =
        lerp_vec2(current.separator_text_padding, target.separator_text_padding, t);
    current.display_window_padding =
        lerp_vec2(current.display_window_padding, target.display_window_padding, t);
    current.display_safe_area_padding = lerp_vec2(
        current.display_safe_area_padding,
        target.display_safe_area_padding,
        t,
    );
    current.mouse_cursor_scale = lerp_f32(current.mouse_cursor_scale, target.mouse_cursor_scale, t);
    if t >= 0.5 {
        current.anti_aliased_lines = target.anti_aliased_lines;
        current.anti_aliased_fill = target.anti_aliased_fill;
    }
}

/// Frame-rate-independent smooth theme transition controller.
///
/// Uses exponential decay (`1 - exp(-speed * delta_time)`) and snaps cleanly to
/// the target [`Style`] once all deltas fall within `epsilon`.
#[derive(Clone, Debug)]
pub struct ThemeAnimator {
    current_theme: EditorTheme,
    target_theme: EditorTheme,
    target_style: Style,
    /// Exponential smoothing rate (higher values converge faster).
    pub speed: f32,
    /// Per-channel / metric convergence threshold for exact snap.
    pub epsilon: f32,
    /// When `true`, layout metrics (rounding, padding, borders) transition alongside colors.
    pub interpolate_metrics: bool,
}

impl Default for ThemeAnimator {
    fn default() -> Self {
        Self::new(EditorTheme::default())
    }
}

impl ThemeAnimator {
    /// Creates an animator initialized and settled on `initial`.
    pub fn new(initial: EditorTheme) -> Self {
        Self {
            current_theme: initial,
            target_theme: initial,
            target_style: build_theme_style(initial),
            speed: DEFAULT_THEME_LERP_SPEED,
            epsilon: DEFAULT_THEME_EPSILON,
            interpolate_metrics: true,
        }
    }

    /// Sets the exponential smoothing rate (clamped `>= 0.0`).
    #[inline]
    pub fn with_speed(mut self, speed: f32) -> Self {
        self.speed = if speed.is_finite() {
            speed.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets whether non-color layout metrics are interpolated alongside colors.
    #[inline]
    pub fn with_metrics_interpolation(mut self, enabled: bool) -> Self {
        self.interpolate_metrics = enabled;
        self
    }

    /// Returns the last theme fully settled on.
    #[inline]
    pub const fn current_theme(&self) -> EditorTheme {
        self.current_theme
    }

    /// Returns the active target theme.
    #[inline]
    pub const fn target_theme(&self) -> EditorTheme {
        self.target_theme
    }

    /// Returns the cached target [`Style`].
    #[inline]
    pub fn target_style(&self) -> &Style {
        &self.target_style
    }

    /// Schedules a smooth transition toward `theme`.
    pub fn set_target(&mut self, theme: EditorTheme) {
        if self.target_theme == theme {
            return;
        }
        self.target_theme = theme;
        self.target_style = build_theme_style(theme);
    }

    /// Immediately snaps both the animator state and `style` to `theme`.
    pub fn set_immediate(&mut self, style: &mut Style, theme: EditorTheme) {
        self.target_theme = theme;
        self.current_theme = theme;
        self.target_style = build_theme_style(theme);
        *style = self.target_style.clone();
    }

    /// Returns `true` if `style` has not yet converged to the target style.
    pub fn is_animating(&self, style: &Style) -> bool {
        let eps = if self.epsilon.is_finite() {
            self.epsilon.max(0.0)
        } else {
            DEFAULT_THEME_EPSILON
        };
        if max_color_delta(&style.colors, &self.target_style.colors) > eps {
            return true;
        }
        self.interpolate_metrics && max_metric_delta(style, &self.target_style) > eps
    }

    /// Advances the transition toward `target_theme` by `delta_time` seconds.
    ///
    /// Returns `true` if `style` was updated during this call (still animating
    /// or snapped to target on this frame), or `false` if already settled or if
    /// `delta_time` / `speed` permits no progress.
    pub fn update(&mut self, style: &mut Style, delta_time: f32) -> bool {
        if delta_time.is_nan() || delta_time <= 0.0 {
            return false;
        }
        let speed = if self.speed.is_finite() {
            self.speed.max(0.0)
        } else {
            0.0
        };
        if speed == 0.0 {
            return false;
        }
        if !self.is_animating(style) {
            self.current_theme = self.target_theme;
            return false;
        }

        let t = if delta_time.is_infinite() {
            1.0
        } else {
            (1.0 - (-speed * delta_time).exp()).clamp(0.0, 1.0)
        };

        lerp_style_colors(style, &self.target_style, t);
        if self.interpolate_metrics {
            lerp_style_metrics(style, &self.target_style, t);
        }

        if !self.is_animating(style) {
            style.colors = self.target_style.colors;
            if self.interpolate_metrics {
                *style = self.target_style.clone();
            }
            self.current_theme = self.target_theme;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Curated Game-Engine Theme Builders
// ---------------------------------------------------------------------------

/// Deep charcoal surfaces with crisp UE5-inspired cobalt blue accents.
fn build_unreal_dark() -> Style {
    let mut s = Style::dark();
    s.window_padding = Vec2::new(8.0, 8.0);
    s.window_rounding = 2.0;
    s.window_border_size = 1.0;
    s.child_rounding = 2.0;
    s.child_border_size = 1.0;
    s.popup_rounding = 2.0;
    s.popup_border_size = 1.0;
    s.frame_padding = Vec2::new(6.0, 3.0);
    s.frame_rounding = 3.0;
    s.frame_border_size = 1.0;
    s.item_spacing = Vec2::new(8.0, 4.0);
    s.scrollbar_size = 12.0;
    s.scrollbar_rounding = 6.0;
    s.grab_min_size = 10.0;
    s.grab_rounding = 2.0;
    s.tab_rounding = 2.0;
    s.tab_border_size = 0.0;

    let c = &mut s.colors;
    let accent = rgba(0.055, 0.47, 0.83, 1.00);
    let accent_hover = rgba(0.14, 0.56, 0.92, 1.00);
    let accent_active = rgba(0.03, 0.38, 0.70, 1.00);
    let bg_panel = rgba(0.14, 0.14, 0.14, 1.00);
    let bg_recessed = rgba(0.06, 0.06, 0.06, 1.00);
    let border = rgba(0.24, 0.24, 0.24, 1.00);

    set_col(c, Col::Text, rgba(0.86, 0.86, 0.86, 1.00));
    set_col(c, Col::TextDisabled, rgba(0.45, 0.45, 0.45, 1.00));
    set_col(c, Col::WindowBg, bg_panel);
    set_col(c, Col::ChildBg, rgba(0.11, 0.11, 0.11, 1.00));
    set_col(c, Col::PopupBg, rgba(0.11, 0.11, 0.11, 0.98));
    set_col(c, Col::Border, border);
    set_col(c, Col::BorderShadow, rgba(0.00, 0.00, 0.00, 0.00));
    set_col(c, Col::FrameBg, bg_recessed);
    set_col(c, Col::FrameBgHovered, rgba(0.16, 0.16, 0.16, 1.00));
    set_col(c, Col::FrameBgActive, rgba(0.20, 0.22, 0.25, 1.00));
    set_col(c, Col::TitleBg, rgba(0.08, 0.08, 0.08, 1.00));
    set_col(c, Col::TitleBgActive, rgba(0.10, 0.10, 0.10, 1.00));
    set_col(c, Col::TitleBgCollapsed, rgba(0.08, 0.08, 0.08, 0.75));
    set_col(c, Col::MenuBarBg, rgba(0.09, 0.09, 0.09, 1.00));
    set_col(c, Col::ScrollbarBg, rgba(0.07, 0.07, 0.07, 0.60));
    set_col(c, Col::ScrollbarGrab, rgba(0.28, 0.28, 0.28, 1.00));
    set_col(c, Col::ScrollbarGrabHovered, rgba(0.38, 0.38, 0.38, 1.00));
    set_col(c, Col::ScrollbarGrabActive, accent);
    set_col(c, Col::CheckMark, accent_hover);
    set_col(c, Col::SliderGrab, rgba(0.45, 0.45, 0.45, 1.00));
    set_col(c, Col::SliderGrabActive, accent);
    set_col(c, Col::Button, rgba(0.22, 0.22, 0.22, 1.00));
    set_col(c, Col::ButtonHovered, rgba(0.30, 0.30, 0.30, 1.00));
    set_col(c, Col::ButtonActive, accent);
    set_col(c, Col::Header, rgba(0.20, 0.20, 0.20, 1.00));
    set_col(c, Col::HeaderHovered, rgba(0.055, 0.47, 0.83, 0.45));
    set_col(c, Col::HeaderActive, accent);
    set_col(c, Col::Separator, border);
    set_col(c, Col::SeparatorHovered, accent_hover);
    set_col(c, Col::SeparatorActive, accent_active);
    set_col(c, Col::ResizeGrip, rgba(0.35, 0.35, 0.35, 0.30));
    set_col(c, Col::ResizeGripHovered, accent_hover);
    set_col(c, Col::ResizeGripActive, accent);
    set_col(c, Col::InputTextCursor, rgba(0.95, 0.95, 0.95, 1.00));
    set_col(c, Col::Tab, rgba(0.09, 0.09, 0.09, 1.00));
    set_col(c, Col::TabHovered, rgba(0.20, 0.20, 0.20, 1.00));
    set_col(c, Col::TabSelected, bg_panel);
    set_col(c, Col::TabSelectedOverline, accent);
    set_col(c, Col::TabDimmed, rgba(0.07, 0.07, 0.07, 1.00));
    set_col(c, Col::TabDimmedSelected, rgba(0.12, 0.12, 0.12, 1.00));
    set_col(c, Col::TabDimmedSelectedOverline, rgba(0.25, 0.25, 0.25, 1.00));
    set_col(c, Col::PlotLines, rgba(0.55, 0.72, 0.90, 1.00));
    set_col(c, Col::PlotLinesHovered, accent_hover);
    set_col(c, Col::PlotHistogram, rgba(0.85, 0.62, 0.18, 1.00));
    set_col(c, Col::PlotHistogramHovered, rgba(0.96, 0.72, 0.22, 1.00));
    set_col(c, Col::TableHeaderBg, rgba(0.10, 0.10, 0.10, 1.00));
    set_col(c, Col::TableBorderStrong, rgba(0.26, 0.26, 0.26, 1.00));
    set_col(c, Col::TableBorderLight, rgba(0.18, 0.18, 0.18, 1.00));
    set_col(c, Col::TableRowBg, rgba(0.00, 0.00, 0.00, 0.00));
    set_col(c, Col::TableRowBgAlt, rgba(1.00, 1.00, 1.00, 0.03));
    set_col(c, Col::TextLink, accent_hover);
    set_col(c, Col::TextSelectedBg, rgba(0.055, 0.47, 0.83, 0.40));
    set_col(c, Col::TreeLines, rgba(0.30, 0.30, 0.30, 1.00));
    set_col(c, Col::DragDropTarget, rgba(0.95, 0.70, 0.12, 0.95));
    set_col(c, Col::NavCursor, accent_hover);
    set_col(c, Col::NavWindowingHighlight, rgba(1.00, 1.00, 1.00, 0.70));
    set_col(c, Col::NavWindowingDimBg, rgba(0.00, 0.00, 0.00, 0.45));
    set_col(c, Col::ModalWindowDimBg, rgba(0.00, 0.00, 0.00, 0.55));
    s
}

/// Cool blue-slate editor palette inspired by Godot 4.
fn build_godot_slate() -> Style {
    let mut s = Style::dark();
    s.window_padding = Vec2::new(8.0, 8.0);
    s.window_rounding = 3.0;
    s.window_border_size = 1.0;
    s.child_rounding = 3.0;
    s.child_border_size = 1.0;
    s.popup_rounding = 3.0;
    s.popup_border_size = 1.0;
    s.frame_padding = Vec2::new(6.0, 4.0);
    s.frame_rounding = 3.0;
    s.frame_border_size = 1.0;
    s.item_spacing = Vec2::new(8.0, 5.0);
    s.scrollbar_size = 12.0;
    s.scrollbar_rounding = 6.0;
    s.grab_min_size = 12.0;
    s.grab_rounding = 3.0;
    s.tab_rounding = 3.0;
    s.tab_border_size = 0.0;

    let c = &mut s.colors;
    let accent = rgba(0.28, 0.55, 0.75, 1.00);
    let accent_bright = rgba(0.41, 0.70, 0.91, 1.00);
    let bg_base = rgba(0.20, 0.23, 0.29, 1.00);
    let bg_dark = rgba(0.14, 0.16, 0.20, 1.00);
    let bg_mid = rgba(0.24, 0.27, 0.34, 1.00);
    let border = rgba(0.32, 0.37, 0.45, 0.85);

    set_col(c, Col::Text, rgba(0.88, 0.91, 0.95, 1.00));
    set_col(c, Col::TextDisabled, rgba(0.50, 0.55, 0.63, 1.00));
    set_col(c, Col::WindowBg, bg_base);
    set_col(c, Col::ChildBg, rgba(0.17, 0.19, 0.24, 1.00));
    set_col(c, Col::PopupBg, rgba(0.17, 0.20, 0.25, 0.98));
    set_col(c, Col::Border, border);
    set_col(c, Col::BorderShadow, rgba(0.00, 0.00, 0.00, 0.00));
    set_col(c, Col::FrameBg, bg_dark);
    set_col(c, Col::FrameBgHovered, rgba(0.23, 0.27, 0.34, 1.00));
    set_col(c, Col::FrameBgActive, rgba(0.28, 0.34, 0.43, 1.00));
    set_col(c, Col::TitleBg, bg_dark);
    set_col(c, Col::TitleBgActive, rgba(0.16, 0.21, 0.28, 1.00));
    set_col(c, Col::TitleBgCollapsed, rgba(0.14, 0.16, 0.20, 0.70));
    set_col(c, Col::MenuBarBg, rgba(0.16, 0.19, 0.24, 1.00));
    set_col(c, Col::ScrollbarBg, rgba(0.13, 0.15, 0.19, 0.60));
    set_col(c, Col::ScrollbarGrab, rgba(0.35, 0.40, 0.49, 1.00));
    set_col(c, Col::ScrollbarGrabHovered, rgba(0.45, 0.51, 0.62, 1.00));
    set_col(c, Col::ScrollbarGrabActive, accent_bright);
    set_col(c, Col::CheckMark, accent_bright);
    set_col(c, Col::SliderGrab, accent);
    set_col(c, Col::SliderGrabActive, accent_bright);
    set_col(c, Col::Button, bg_mid);
    set_col(c, Col::ButtonHovered, rgba(0.31, 0.36, 0.45, 1.00));
    set_col(c, Col::ButtonActive, accent);
    set_col(c, Col::Header, rgba(0.26, 0.31, 0.39, 0.85));
    set_col(c, Col::HeaderHovered, rgba(0.28, 0.55, 0.75, 0.50));
    set_col(c, Col::HeaderActive, accent);
    set_col(c, Col::Separator, border);
    set_col(c, Col::SeparatorHovered, accent_bright);
    set_col(c, Col::SeparatorActive, accent);
    set_col(c, Col::ResizeGrip, rgba(0.41, 0.70, 0.91, 0.25));
    set_col(c, Col::ResizeGripHovered, rgba(0.41, 0.70, 0.91, 0.65));
    set_col(c, Col::ResizeGripActive, accent_bright);
    set_col(c, Col::InputTextCursor, rgba(0.92, 0.95, 1.00, 1.00));
    set_col(c, Col::Tab, bg_dark);
    set_col(c, Col::TabHovered, rgba(0.28, 0.34, 0.43, 1.00));
    set_col(c, Col::TabSelected, bg_base);
    set_col(c, Col::TabSelectedOverline, accent_bright);
    set_col(c, Col::TabDimmed, rgba(0.13, 0.15, 0.19, 1.00));
    set_col(c, Col::TabDimmedSelected, rgba(0.18, 0.21, 0.27, 1.00));
    set_col(c, Col::TabDimmedSelectedOverline, rgba(0.28, 0.38, 0.48, 1.00));
    set_col(c, Col::PlotLines, rgba(0.49, 0.78, 0.95, 1.00));
    set_col(c, Col::PlotLinesHovered, rgba(0.68, 0.90, 1.00, 1.00));
    set_col(c, Col::PlotHistogram, rgba(0.42, 0.76, 0.62, 1.00));
    set_col(c, Col::PlotHistogramHovered, rgba(0.55, 0.88, 0.72, 1.00));
    set_col(c, Col::TableHeaderBg, rgba(0.16, 0.19, 0.25, 1.00));
    set_col(c, Col::TableBorderStrong, rgba(0.32, 0.38, 0.47, 1.00));
    set_col(c, Col::TableBorderLight, rgba(0.24, 0.28, 0.35, 1.00));
    set_col(c, Col::TableRowBg, rgba(0.00, 0.00, 0.00, 0.00));
    set_col(c, Col::TableRowBgAlt, rgba(0.75, 0.85, 1.00, 0.04));
    set_col(c, Col::TextLink, accent_bright);
    set_col(c, Col::TextSelectedBg, rgba(0.28, 0.55, 0.75, 0.45));
    set_col(c, Col::TreeLines, rgba(0.36, 0.42, 0.52, 0.80));
    set_col(c, Col::DragDropTarget, rgba(0.41, 0.70, 0.91, 0.95));
    set_col(c, Col::NavCursor, accent_bright);
    set_col(c, Col::NavWindowingHighlight, rgba(0.88, 0.94, 1.00, 0.70));
    set_col(c, Col::NavWindowingDimBg, rgba(0.10, 0.12, 0.16, 0.45));
    set_col(c, Col::ModalWindowDimBg, rgba(0.10, 0.12, 0.16, 0.55));
    s
}

/// Neutral charcoal editor palette modeled after Unity's dark theme.
fn build_unity_charcoal() -> Style {
    let mut s = Style::dark();
    s.window_padding = Vec2::new(6.0, 6.0);
    s.window_rounding = 1.0;
    s.window_border_size = 1.0;
    s.child_rounding = 1.0;
    s.child_border_size = 1.0;
    s.popup_rounding = 2.0;
    s.popup_border_size = 1.0;
    s.frame_padding = Vec2::new(5.0, 3.0);
    s.frame_rounding = 2.0;
    s.frame_border_size = 1.0;
    s.item_spacing = Vec2::new(6.0, 4.0);
    s.scrollbar_size = 13.0;
    s.scrollbar_rounding = 4.0;
    s.grab_min_size = 10.0;
    s.grab_rounding = 2.0;
    s.tab_rounding = 1.0;
    s.tab_border_size = 1.0;

    let c = &mut s.colors;
    let accent = rgba(0.17, 0.36, 0.53, 1.00);
    let accent_hover = rgba(0.23, 0.47, 0.69, 1.00);
    let bg_panel = rgba(0.22, 0.22, 0.22, 1.00);
    let bg_input = rgba(0.16, 0.16, 0.16, 1.00);
    let bg_chrome = rgba(0.19, 0.19, 0.19, 1.00);
    let border = rgba(0.11, 0.11, 0.11, 1.00);

    set_col(c, Col::Text, rgba(0.82, 0.82, 0.82, 1.00));
    set_col(c, Col::TextDisabled, rgba(0.49, 0.49, 0.49, 1.00));
    set_col(c, Col::WindowBg, bg_panel);
    set_col(c, Col::ChildBg, rgba(0.20, 0.20, 0.20, 1.00));
    set_col(c, Col::PopupBg, rgba(0.19, 0.19, 0.19, 0.98));
    set_col(c, Col::Border, border);
    set_col(c, Col::BorderShadow, rgba(0.00, 0.00, 0.00, 0.00));
    set_col(c, Col::FrameBg, bg_input);
    set_col(c, Col::FrameBgHovered, rgba(0.25, 0.25, 0.25, 1.00));
    set_col(c, Col::FrameBgActive, rgba(0.13, 0.13, 0.13, 1.00));
    set_col(c, Col::TitleBg, bg_chrome);
    set_col(c, Col::TitleBgActive, rgba(0.17, 0.17, 0.17, 1.00));
    set_col(c, Col::TitleBgCollapsed, rgba(0.19, 0.19, 0.19, 0.75));
    set_col(c, Col::MenuBarBg, bg_chrome);
    set_col(c, Col::ScrollbarBg, rgba(0.17, 0.17, 0.17, 0.80));
    set_col(c, Col::ScrollbarGrab, rgba(0.37, 0.37, 0.37, 1.00));
    set_col(c, Col::ScrollbarGrabHovered, rgba(0.45, 0.45, 0.45, 1.00));
    set_col(c, Col::ScrollbarGrabActive, rgba(0.54, 0.54, 0.54, 1.00));
    set_col(c, Col::CheckMark, rgba(0.84, 0.84, 0.84, 1.00));
    set_col(c, Col::SliderGrab, rgba(0.44, 0.44, 0.44, 1.00));
    set_col(c, Col::SliderGrabActive, accent_hover);
    set_col(c, Col::Button, rgba(0.34, 0.34, 0.34, 1.00));
    set_col(c, Col::ButtonHovered, rgba(0.40, 0.40, 0.40, 1.00));
    set_col(c, Col::ButtonActive, accent);
    set_col(c, Col::Header, rgba(0.28, 0.28, 0.28, 1.00));
    set_col(c, Col::HeaderHovered, rgba(0.33, 0.33, 0.33, 1.00));
    set_col(c, Col::HeaderActive, accent);
    set_col(c, Col::Separator, border);
    set_col(c, Col::SeparatorHovered, accent_hover);
    set_col(c, Col::SeparatorActive, accent);
    set_col(c, Col::ResizeGrip, rgba(0.40, 0.40, 0.40, 0.25));
    set_col(c, Col::ResizeGripHovered, accent_hover);
    set_col(c, Col::ResizeGripActive, accent);
    set_col(c, Col::InputTextCursor, rgba(0.90, 0.90, 0.90, 1.00));
    set_col(c, Col::Tab, bg_chrome);
    set_col(c, Col::TabHovered, rgba(0.29, 0.29, 0.29, 1.00));
    set_col(c, Col::TabSelected, rgba(0.24, 0.24, 0.24, 1.00));
    set_col(c, Col::TabSelectedOverline, accent_hover);
    set_col(c, Col::TabDimmed, rgba(0.17, 0.17, 0.17, 1.00));
    set_col(c, Col::TabDimmedSelected, rgba(0.21, 0.21, 0.21, 1.00));
    set_col(c, Col::TabDimmedSelectedOverline, rgba(0.30, 0.30, 0.30, 1.00));
    set_col(c, Col::PlotLines, rgba(0.55, 0.78, 0.55, 1.00));
    set_col(c, Col::PlotLinesHovered, rgba(0.70, 0.92, 0.70, 1.00));
    set_col(c, Col::PlotHistogram, rgba(0.34, 0.62, 0.85, 1.00));
    set_col(c, Col::PlotHistogramHovered, rgba(0.45, 0.74, 0.96, 1.00));
    set_col(c, Col::TableHeaderBg, rgba(0.18, 0.18, 0.18, 1.00));
    set_col(c, Col::TableBorderStrong, border);
    set_col(c, Col::TableBorderLight, rgba(0.15, 0.15, 0.15, 1.00));
    set_col(c, Col::TableRowBg, rgba(0.00, 0.00, 0.00, 0.00));
    set_col(c, Col::TableRowBgAlt, rgba(1.00, 1.00, 1.00, 0.025));
    set_col(c, Col::TextLink, rgba(0.42, 0.69, 0.95, 1.00));
    set_col(c, Col::TextSelectedBg, rgba(0.17, 0.36, 0.53, 0.65));
    set_col(c, Col::TreeLines, rgba(0.35, 0.35, 0.35, 0.80));
    set_col(c, Col::DragDropTarget, rgba(0.26, 0.59, 0.98, 0.90));
    set_col(c, Col::NavCursor, accent_hover);
    set_col(c, Col::NavWindowingHighlight, rgba(1.00, 1.00, 1.00, 0.65));
    set_col(c, Col::NavWindowingDimBg, rgba(0.00, 0.00, 0.00, 0.40));
    set_col(c, Col::ModalWindowDimBg, rgba(0.00, 0.00, 0.00, 0.50));
    s
}

/// Obsidian-black industrial shell with crisp phosphor amber highlights.
fn build_cyber_amber() -> Style {
    let mut s = Style::dark();
    s.window_padding = Vec2::new(8.0, 8.0);
    s.window_rounding = 0.0;
    s.window_border_size = 1.0;
    s.child_rounding = 0.0;
    s.child_border_size = 1.0;
    s.popup_rounding = 0.0;
    s.popup_border_size = 1.0;
    s.frame_padding = Vec2::new(5.0, 3.0);
    s.frame_rounding = 1.0;
    s.frame_border_size = 1.0;
    s.item_spacing = Vec2::new(8.0, 4.0);
    s.scrollbar_size = 11.0;
    s.scrollbar_rounding = 0.0;
    s.grab_min_size = 10.0;
    s.grab_rounding = 1.0;
    s.tab_rounding = 0.0;
    s.tab_border_size = 1.0;

    let c = &mut s.colors;
    let amber = rgba(0.96, 0.65, 0.14, 1.00);
    let amber_bright = rgba(1.00, 0.78, 0.28, 1.00);
    let amber_dim = rgba(0.42, 0.27, 0.07, 1.00);
    let bg_void = rgba(0.05, 0.06, 0.07, 1.00);
    let bg_panel = rgba(0.08, 0.09, 0.11, 0.98);
    let border = rgba(0.27, 0.22, 0.13, 0.90);

    set_col(c, Col::Text, rgba(0.95, 0.91, 0.82, 1.00));
    set_col(c, Col::TextDisabled, rgba(0.50, 0.44, 0.34, 1.00));
    set_col(c, Col::WindowBg, bg_panel);
    set_col(c, Col::ChildBg, rgba(0.06, 0.07, 0.09, 1.00));
    set_col(c, Col::PopupBg, rgba(0.06, 0.07, 0.09, 0.98));
    set_col(c, Col::Border, border);
    set_col(c, Col::BorderShadow, rgba(0.00, 0.00, 0.00, 0.00));
    set_col(c, Col::FrameBg, bg_void);
    set_col(c, Col::FrameBgHovered, rgba(0.18, 0.14, 0.08, 1.00));
    set_col(c, Col::FrameBgActive, rgba(0.28, 0.19, 0.07, 1.00));
    set_col(c, Col::TitleBg, bg_void);
    set_col(c, Col::TitleBgActive, rgba(0.17, 0.12, 0.05, 1.00));
    set_col(c, Col::TitleBgCollapsed, rgba(0.05, 0.06, 0.07, 0.80));
    set_col(c, Col::MenuBarBg, bg_void);
    set_col(c, Col::ScrollbarBg, rgba(0.04, 0.05, 0.06, 0.80));
    set_col(c, Col::ScrollbarGrab, rgba(0.38, 0.27, 0.10, 1.00));
    set_col(c, Col::ScrollbarGrabHovered, rgba(0.68, 0.46, 0.12, 1.00));
    set_col(c, Col::ScrollbarGrabActive, amber);
    set_col(c, Col::CheckMark, amber_bright);
    set_col(c, Col::SliderGrab, amber);
    set_col(c, Col::SliderGrabActive, amber_bright);
    set_col(c, Col::Button, rgba(0.22, 0.16, 0.07, 1.00));
    set_col(c, Col::ButtonHovered, rgba(0.55, 0.37, 0.09, 1.00));
    set_col(c, Col::ButtonActive, amber);
    set_col(c, Col::Header, rgba(0.24, 0.17, 0.06, 0.90));
    set_col(c, Col::HeaderHovered, rgba(0.96, 0.65, 0.14, 0.38));
    set_col(c, Col::HeaderActive, rgba(0.96, 0.65, 0.14, 0.68));
    set_col(c, Col::Separator, border);
    set_col(c, Col::SeparatorHovered, amber);
    set_col(c, Col::SeparatorActive, amber_bright);
    set_col(c, Col::ResizeGrip, rgba(0.96, 0.65, 0.14, 0.25));
    set_col(c, Col::ResizeGripHovered, rgba(0.96, 0.65, 0.14, 0.70));
    set_col(c, Col::ResizeGripActive, amber_bright);
    set_col(c, Col::InputTextCursor, amber_bright);
    set_col(c, Col::Tab, bg_void);
    set_col(c, Col::TabHovered, rgba(0.32, 0.22, 0.08, 1.00));
    set_col(c, Col::TabSelected, rgba(0.18, 0.13, 0.05, 1.00));
    set_col(c, Col::TabSelectedOverline, amber);
    set_col(c, Col::TabDimmed, rgba(0.04, 0.05, 0.06, 1.00));
    set_col(c, Col::TabDimmedSelected, rgba(0.12, 0.09, 0.04, 1.00));
    set_col(c, Col::TabDimmedSelectedOverline, amber_dim);
    set_col(c, Col::PlotLines, amber);
    set_col(c, Col::PlotLinesHovered, amber_bright);
    set_col(c, Col::PlotHistogram, rgba(0.90, 0.45, 0.10, 1.00));
    set_col(c, Col::PlotHistogramHovered, amber_bright);
    set_col(c, Col::TableHeaderBg, rgba(0.14, 0.11, 0.06, 1.00));
    set_col(c, Col::TableBorderStrong, rgba(0.42, 0.30, 0.12, 1.00));
    set_col(c, Col::TableBorderLight, rgba(0.22, 0.17, 0.09, 1.00));
    set_col(c, Col::TableRowBg, rgba(0.00, 0.00, 0.00, 0.00));
    set_col(c, Col::TableRowBgAlt, rgba(0.96, 0.65, 0.14, 0.04));
    set_col(c, Col::TextLink, amber_bright);
    set_col(c, Col::TextSelectedBg, rgba(0.96, 0.65, 0.14, 0.35));
    set_col(c, Col::TreeLines, amber_dim);
    set_col(c, Col::DragDropTarget, rgba(0.20, 0.90, 0.95, 0.95));
    set_col(c, Col::NavCursor, amber_bright);
    set_col(c, Col::NavWindowingHighlight, amber_bright);
    set_col(c, Col::NavWindowingDimBg, rgba(0.00, 0.00, 0.00, 0.50));
    set_col(c, Col::ModalWindowDimBg, rgba(0.00, 0.00, 0.00, 0.62));
    s
}

/// Pure-black accessibility theme with crisp white borders and vivid cyan/gold cues.
fn build_high_contrast() -> Style {
    let mut s = Style::dark();
    s.window_padding = Vec2::new(8.0, 8.0);
    s.window_rounding = 0.0;
    s.window_border_size = 1.0;
    s.child_rounding = 0.0;
    s.child_border_size = 1.0;
    s.popup_rounding = 0.0;
    s.popup_border_size = 1.0;
    s.frame_padding = Vec2::new(6.0, 4.0);
    s.frame_rounding = 0.0;
    s.frame_border_size = 1.0;
    s.item_spacing = Vec2::new(8.0, 5.0);
    s.scrollbar_size = 15.0;
    s.scrollbar_rounding = 0.0;
    s.grab_min_size = 14.0;
    s.grab_rounding = 0.0;
    s.tab_rounding = 0.0;
    s.tab_border_size = 1.0;

    let c = &mut s.colors;
    let black = rgba(0.00, 0.00, 0.00, 1.00);
    let white = rgba(1.00, 1.00, 1.00, 1.00);
    let cyan = rgba(0.00, 0.92, 1.00, 1.00);
    let yellow = rgba(1.00, 0.90, 0.00, 1.00);

    set_col(c, Col::Text, white);
    set_col(c, Col::TextDisabled, rgba(0.68, 0.68, 0.68, 1.00));
    set_col(c, Col::WindowBg, black);
    set_col(c, Col::ChildBg, black);
    set_col(c, Col::PopupBg, black);
    set_col(c, Col::Border, white);
    set_col(c, Col::BorderShadow, rgba(0.00, 0.00, 0.00, 0.00));
    set_col(c, Col::FrameBg, black);
    set_col(c, Col::FrameBgHovered, rgba(0.12, 0.12, 0.12, 1.00));
    set_col(c, Col::FrameBgActive, rgba(0.00, 0.25, 0.30, 1.00));
    set_col(c, Col::TitleBg, black);
    set_col(c, Col::TitleBgActive, rgba(0.00, 0.28, 0.34, 1.00));
    set_col(c, Col::TitleBgCollapsed, black);
    set_col(c, Col::MenuBarBg, black);
    set_col(c, Col::ScrollbarBg, black);
    set_col(c, Col::ScrollbarGrab, rgba(0.75, 0.75, 0.75, 1.00));
    set_col(c, Col::ScrollbarGrabHovered, cyan);
    set_col(c, Col::ScrollbarGrabActive, yellow);
    set_col(c, Col::CheckMark, yellow);
    set_col(c, Col::SliderGrab, cyan);
    set_col(c, Col::SliderGrabActive, yellow);
    set_col(c, Col::Button, rgba(0.08, 0.08, 0.08, 1.00));
    set_col(c, Col::ButtonHovered, rgba(0.00, 0.35, 0.42, 1.00));
    set_col(c, Col::ButtonActive, rgba(0.00, 0.55, 0.65, 1.00));
    set_col(c, Col::Header, rgba(0.10, 0.10, 0.10, 1.00));
    set_col(c, Col::HeaderHovered, rgba(0.00, 0.35, 0.42, 1.00));
    set_col(c, Col::HeaderActive, rgba(0.00, 0.52, 0.62, 1.00));
    set_col(c, Col::Separator, white);
    set_col(c, Col::SeparatorHovered, cyan);
    set_col(c, Col::SeparatorActive, yellow);
    set_col(c, Col::ResizeGrip, rgba(1.00, 1.00, 1.00, 0.45));
    set_col(c, Col::ResizeGripHovered, cyan);
    set_col(c, Col::ResizeGripActive, yellow);
    set_col(c, Col::InputTextCursor, yellow);
    set_col(c, Col::Tab, black);
    set_col(c, Col::TabHovered, rgba(0.00, 0.35, 0.42, 1.00));
    set_col(c, Col::TabSelected, rgba(0.00, 0.25, 0.30, 1.00));
    set_col(c, Col::TabSelectedOverline, yellow);
    set_col(c, Col::TabDimmed, black);
    set_col(c, Col::TabDimmedSelected, rgba(0.10, 0.10, 0.10, 1.00));
    set_col(c, Col::TabDimmedSelectedOverline, white);
    set_col(c, Col::PlotLines, cyan);
    set_col(c, Col::PlotLinesHovered, yellow);
    set_col(c, Col::PlotHistogram, yellow);
    set_col(c, Col::PlotHistogramHovered, white);
    set_col(c, Col::TableHeaderBg, rgba(0.12, 0.12, 0.12, 1.00));
    set_col(c, Col::TableBorderStrong, white);
    set_col(c, Col::TableBorderLight, rgba(0.75, 0.75, 0.75, 1.00));
    set_col(c, Col::TableRowBg, black);
    set_col(c, Col::TableRowBgAlt, rgba(1.00, 1.00, 1.00, 0.08));
    set_col(c, Col::TextLink, cyan);
    set_col(c, Col::TextSelectedBg, rgba(0.00, 0.55, 0.65, 0.75));
    set_col(c, Col::TreeLines, white);
    set_col(c, Col::DragDropTarget, yellow);
    set_col(c, Col::NavCursor, yellow);
    set_col(c, Col::NavWindowingHighlight, yellow);
    set_col(c, Col::NavWindowingDimBg, rgba(0.00, 0.00, 0.00, 0.65));
    set_col(c, Col::ModalWindowDimBg, rgba(0.00, 0.00, 0.00, 0.75));
    s
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_vec4_valid(v: Vec4, label: &str, col_idx: usize) {
        for (ch_idx, val) in [v.x, v.y, v.z, v.w].into_iter().enumerate() {
            assert!(
                val.is_finite() && (0.0..=1.0).contains(&val),
                "{label} col[{col_idx}] channel {ch_idx} out of [0, 1]: {val}"
            );
        }
    }

    #[test]
    fn all_themes_have_valid_rgba_ranges() {
        for theme in EditorTheme::ALL {
            let style = build_theme_style(theme);
            let label = theme_name(theme);
            assert!(style.alpha.is_finite() && style.alpha > 0.0 && style.alpha <= 1.0);
            assert!(style.disabled_alpha.is_finite() && (0.0..=1.0).contains(&style.disabled_alpha));

            for (idx, &col) in style.colors.iter().enumerate() {
                assert_vec4_valid(col, label, idx);
            }

            // Key visible surfaces/indicators must remain opaque/visible.
            assert!(style.color(Col::Text).w > 0.5, "{label} Text alpha too low");
            assert!(
                style.color(Col::WindowBg).w > 0.5,
                "{label} WindowBg alpha too low"
            );
            assert!(
                style.color(Col::TitleBgActive).w > 0.5,
                "{label} TitleBgActive alpha too low"
            );
            assert!(
                style.color(Col::CheckMark).w > 0.25,
                "{label} CheckMark alpha too low"
            );
        }
    }

    #[test]
    fn theme_names_are_non_empty_and_unique() {
        for (i, &a) in EditorTheme::ALL.iter().enumerate() {
            let na = theme_name(a);
            assert!(!na.is_empty());
            assert_eq!(na, a.name());
            for &b in &EditorTheme::ALL[i + 1..] {
                assert_ne!(na, theme_name(b));
            }
        }
    }

    #[test]
    fn dear_presets_match_core_styles() {
        assert_eq!(
            build_theme_style(EditorTheme::DearDark).colors,
            Style::dark().colors
        );
        assert_eq!(
            build_theme_style(EditorTheme::DearLight).colors,
            Style::light().colors
        );
        assert_eq!(
            build_theme_style(EditorTheme::DearClassic).colors,
            Style::classic().colors
        );
    }

    #[test]
    fn custom_themes_are_distinct() {
        let customs = [
            EditorTheme::UnrealDark,
            EditorTheme::GodotSlate,
            EditorTheme::UnityCharcoal,
            EditorTheme::CyberAmber,
            EditorTheme::HighContrast,
        ];
        for (i, &a) in customs.iter().enumerate() {
            let sa = build_theme_style(a);
            for &b in &customs[i + 1..] {
                let sb = build_theme_style(b);
                assert!(
                    max_color_delta(&sa.colors, &sb.colors) > 0.1,
                    "{} and {} are too similar",
                    theme_name(a),
                    theme_name(b)
                );
            }
        }
    }

    #[test]
    fn lerp_style_colors_endpoints_midpoint_and_clamping() {
        let start = build_theme_style(EditorTheme::DearDark);
        let end = build_theme_style(EditorTheme::DearLight);

        // t <= 0 and NaN are safe no-ops
        let mut s = start.clone();
        lerp_style_colors(&mut s, &end, 0.0);
        assert_eq!(s.colors, start.colors);
        lerp_style_colors(&mut s, &end, -5.0);
        assert_eq!(s.colors, start.colors);
        lerp_style_colors(&mut s, &end, f32::NAN);
        assert_eq!(s.colors, start.colors);

        // t = 0.5 lands midway between endpoints
        lerp_style_colors(&mut s, &end, 0.5);
        for i in 0..Col::COUNT {
            let a = start.colors[i];
            let b = end.colors[i];
            let m = s.colors[i];
            assert!((m.x - (a.x + b.x) * 0.5).abs() < 1e-6);
            assert!((m.y - (a.y + b.y) * 0.5).abs() < 1e-6);
            assert!((m.z - (a.z + b.z) * 0.5).abs() < 1e-6);
            assert!((m.w - (a.w + b.w) * 0.5).abs() < 1e-6);
        }

        // t >= 1.0 snaps exactly to target
        lerp_style_colors(&mut s, &end, 2.5);
        assert_eq!(s.colors, end.colors);
    }

    #[test]
    fn lerp_style_colors_converges_monotonically() {
        let mut current = build_theme_style(EditorTheme::UnrealDark);
        let target = build_theme_style(EditorTheme::CyberAmber);
        let mut prev_err = max_color_delta(&current.colors, &target.colors);
        assert!(prev_err > 0.1);

        for _ in 0..60 {
            lerp_style_colors(&mut current, &target, 0.2);
            let err = max_color_delta(&current.colors, &target.colors);
            assert!(err <= prev_err + 1e-7);
            prev_err = err;
        }
        assert!(prev_err < 1e-4, "remaining error too large: {prev_err}");
    }

    #[test]
    fn theme_animator_converges_over_delta_time() {
        let mut style = build_theme_style(EditorTheme::UnrealDark);
        let mut anim = ThemeAnimator::new(EditorTheme::UnrealDark).with_speed(12.0);
        let target_style = build_theme_style(EditorTheme::CyberAmber);

        assert!(!anim.is_animating(&style));
        assert!(!anim.update(&mut style, 1.0 / 60.0));

        anim.set_target(EditorTheme::CyberAmber);
        assert!(anim.is_animating(&style));

        // First step moves strictly toward target without overshooting.
        let initial_err = max_color_delta(&style.colors, &target_style.colors);
        assert!(anim.update(&mut style, 1.0 / 60.0));
        let mid_err = max_color_delta(&style.colors, &target_style.colors);
        assert!(mid_err < initial_err);
        assert!(mid_err > 0.0);

        // Converges cleanly within 1.5 seconds of simulated 60 Hz frames.
        for _ in 0..90 {
            let _ = anim.update(&mut style, 1.0 / 60.0);
        }
        assert!(!anim.is_animating(&style));
        assert_eq!(anim.current_theme(), EditorTheme::CyberAmber);
        assert_eq!(style.colors, target_style.colors);
        assert!(!anim.update(&mut style, 1.0 / 60.0));
    }

    #[test]
    fn theme_animator_handles_edge_delta_times_and_immediate() {
        let mut style = build_theme_style(EditorTheme::GodotSlate);
        let mut anim = ThemeAnimator::new(EditorTheme::GodotSlate);
        anim.set_target(EditorTheme::HighContrast);

        // Invalid or non-positive dt makes no progress.
        assert!(!anim.update(&mut style, 0.0));
        assert!(!anim.update(&mut style, -0.5));
        assert!(!anim.update(&mut style, f32::NAN));
        assert_eq!(style.colors, build_theme_style(EditorTheme::GodotSlate).colors);

        // +inf dt snaps immediately.
        assert!(anim.update(&mut style, f32::INFINITY));
        assert_eq!(style.colors, build_theme_style(EditorTheme::HighContrast).colors);
        assert!(!anim.is_animating(&style));

        // set_immediate snaps both state and style.
        anim.set_immediate(&mut style, EditorTheme::UnityCharcoal);
        assert_eq!(anim.current_theme(), EditorTheme::UnityCharcoal);
        assert_eq!(anim.target_theme(), EditorTheme::UnityCharcoal);
        assert_eq!(style.colors, build_theme_style(EditorTheme::UnityCharcoal).colors);
    }

    #[test]
    fn theme_animator_interpolates_metrics_when_enabled() {
        let mut style = build_theme_style(EditorTheme::GodotSlate);
        let target = build_theme_style(EditorTheme::HighContrast);
        let mut anim = ThemeAnimator::new(EditorTheme::GodotSlate)
            .with_speed(10.0)
            .with_metrics_interpolation(true);
        anim.set_target(EditorTheme::HighContrast);

        let start_rounding = style.window_rounding;
        assert!(start_rounding > target.window_rounding);

        assert!(anim.update(&mut style, 0.05));
        assert!(style.window_rounding < start_rounding);
        assert!(style.window_rounding > target.window_rounding);

        assert!(anim.update(&mut style, 10.0));
        assert_eq!(style.window_rounding, target.window_rounding);
        assert_eq!(style.tab_border_size, target.tab_border_size);
    }

    #[test]
    fn high_contrast_has_pure_black_bg_white_text_and_borders() {
        let hc = build_theme_style(EditorTheme::HighContrast);
        assert_eq!(hc.color(Col::WindowBg), Vec4::new(0.0, 0.0, 0.0, 1.0));
        assert_eq!(hc.color(Col::Text), Vec4::new(1.0, 1.0, 1.0, 1.0));
        assert!(hc.window_border_size >= 1.0);
        assert!(hc.frame_border_size >= 1.0);
        assert!(hc.tab_border_size >= 1.0);
    }
}
