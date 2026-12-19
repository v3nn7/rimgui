// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Radial pie menu widget (`ImGui::PieMenu`) with nested submenu navigation,
//! smooth sector expand animations, polar hit-testing, keyboard shortcuts, and
//! direct [`DrawList`] annular wedge tessellation.
//!
//! # Architecture
//!
//! - [`PieItem`]: Declarative menu item definition supporting labels, optional
//!   `##id` suffixes, shortcuts, tooltips, icons, badges, checked toggle state,
//!   disabled state, custom accent colors, proportional sector weights, and
//!   nested [`PieItem::children`] submenus.
//! - [`PieMenuConfig`]: Geometry, animation, interaction, keyboard navigation,
//!   and color configuration with sensible defaults and built-in presets
//!   ([`PieMenuConfig::compact`], [`PieMenuConfig::editor_radial`]).
//! - [`PieMenuState`]: Persistent menu state owning the open/close lifecycle,
//!   clamped screen anchor, nested submenu stack, per-sector expand animation
//!   progress, hover submenu delay timer, and reusable scratch buffers so
//!   steady-state frames perform zero heap allocations.
//! - Sector arc wedge geometry helpers emitting triangulated annular strips
//!   with optional anti-aliased fringes directly into [`DrawList`], handling
//!   arbitrary spans up to `2π` without convex-polygon hole artifacts.
//! - [`draw_pie_menu`] and [`draw_pie_menu_ex`]: Full per-frame widget entry
//!   points integrating input routing, keyboard navigation, animation stepping,
//!   and foreground draw list rendering.
//!
//! # Safety & Dependencies
//!
//! Pure safe Rust (Edition 2024) with zero external dependencies, zero `unsafe`,
//! zero mutable statics, and zero `Rc<RefCell<_>>`.

use core::f32::consts::{FRAC_PI_2, PI, TAU};

use crate::context::Context;
use crate::draw::{DrawList, DrawListFlags, FontAtlas};
use crate::types::{
    Col, DrawFlags, IM_COL32_A_MASK, IM_COL32_A_SHIFT, Key, MouseButton, Style, Vec2,
    find_rendered_text_end, im_col32, im_col32_a, im_col32_b, im_col32_g, im_col32_r,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default inner cutout radius in pixels (also acts as back-hub area when nested).
pub const DEFAULT_INNER_RADIUS: f32 = 34.0;

/// Default outer wedge radius in pixels at rest (before hover expansion).
pub const DEFAULT_OUTER_RADIUS: f32 = 122.0;

/// Default center deadzone radius in pixels where mouse input selects no sector.
pub const DEFAULT_DEADZONE_RADIUS: f32 = 28.0;

/// Default starting angle in radians (`-π/2`, i.e., 12 o'clock in +Y-down screen space).
pub const DEFAULT_START_ANGLE: f32 = -FRAC_PI_2;

/// Default pixel gap width between adjacent radial sector seams.
pub const DEFAULT_SECTOR_GAP: f32 = 3.0;

/// Default radial expansion in pixels applied to a hovered or focused sector.
pub const DEFAULT_HOVER_EXPAND_RADIUS: f32 = 10.0;

/// Default open/close animation speed (units per second, inverse duration).
pub const DEFAULT_OPEN_ANIM_SPEED: f32 = 9.0;

/// Default per-sector hover expansion animation speed (exponential damping rate).
pub const DEFAULT_HOVER_ANIM_SPEED: f32 = 16.0;

/// Default submenu transition animation speed (units per second).
pub const DEFAULT_SUBMENU_ANIM_SPEED: f32 = 11.0;

/// Default maximum arc tessellation chord error in pixels.
pub const DEFAULT_MAX_ARC_ERROR: f32 = 0.65;

/// Default minimum viewport margin in pixels when clamping the pie center.
pub const DEFAULT_VIEWPORT_MARGIN: f32 = 12.0;

/// Default safety cap on nested submenu stack depth.
pub const DEFAULT_MAX_SUBMENU_DEPTH: usize = 12;

/// Minimum angular span required for a sector to emit geometry or hit-test.
const MIN_SECTOR_SPAN: f32 = 1e-4;

/// Epsilon for radial division / degeneracy guards.
const GEOM_EPS: f32 = 1e-5;

/// Maximum arc segments permitted for a single sector.
const MAX_SECTOR_SEGMENTS: usize = 256;

/// Minimum arc segments emitted for a non-degenerate sector.
const MIN_SECTOR_SEGMENTS: usize = 4;

// ---------------------------------------------------------------------------
// Color & animation easing helpers
// ---------------------------------------------------------------------------

/// Linearly interpolates between two packed RGBA8 (`IM_COL32`) colors.
///
/// `t` is clamped to `[0.0, 1.0]`.
#[inline]
pub fn lerp_color(a: u32, b: u32, t: f32) -> u32 {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    let r = (im_col32_r(a) as f32 * inv + im_col32_r(b) as f32 * t + 0.5) as u8;
    let g = (im_col32_g(a) as f32 * inv + im_col32_g(b) as f32 * t + 0.5) as u8;
    let bl = (im_col32_b(a) as f32 * inv + im_col32_b(b) as f32 * t + 0.5) as u8;
    let al = (im_col32_a(a) as f32 * inv + im_col32_a(b) as f32 * t + 0.5) as u8;
    im_col32(r, g, bl, al)
}

/// Scales the alpha channel of a packed RGBA8 color by `alpha_mul` (clamped to `[0, 1]`).
#[inline]
pub fn mul_color_alpha(col: u32, alpha_mul: f32) -> u32 {
    let a = (im_col32_a(col) as f32 * alpha_mul.clamp(0.0, 1.0) + 0.5) as u8;
    (col & !IM_COL32_A_MASK) | ((a as u32) << IM_COL32_A_SHIFT)
}

/// Adjusts the RGB brightness of a packed RGBA8 color by `factor` while preserving alpha.
///
/// Values `< 1.0` darken; values `> 1.0` brighten (clamped to `255`).
#[inline]
pub fn adjust_color_brightness(col: u32, factor: f32) -> u32 {
    let f = factor.max(0.0);
    let r = (im_col32_r(col) as f32 * f + 0.5).clamp(0.0, 255.0) as u8;
    let g = (im_col32_g(col) as f32 * f + 0.5).clamp(0.0, 255.0) as u8;
    let b = (im_col32_b(col) as f32 * f + 0.5).clamp(0.0, 255.0) as u8;
    let a = im_col32_a(col);
    im_col32(r, g, b, a)
}

/// Replaces the alpha byte of a packed RGBA8 color.
#[inline]
const fn with_alpha_byte(col: u32, alpha: u8) -> u32 {
    (col & !IM_COL32_A_MASK) | ((alpha as u32) << IM_COL32_A_SHIFT)
}

/// Blends `rgb` into `base` at `strength` (`0.0..=1.0`), preserving `base`'s alpha.
#[inline]
fn tint_color_preserve_alpha(base: u32, accent: u32, strength: f32) -> u32 {
    let blended = lerp_color(base, accent, strength);
    with_alpha_byte(blended, im_col32_a(base))
}

/// Cubic ease-out curve (`0 -> 0`, `1 -> 1`), fast start and smooth settle.
#[inline]
pub fn ease_out_cubic(t: f32) -> f32 {
    let x = 1.0 - t.clamp(0.0, 1.0);
    1.0 - x * x * x
}

/// Cubic ease-in curve (`0 -> 0`, `1 -> 1`), slow start and fast finish.
#[inline]
pub fn ease_in_cubic(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * x
}

/// Back ease-out curve with subtle overshoot for snappy radial popup opening.
#[inline]
pub fn ease_out_back(t: f32, overshoot: f32) -> f32 {
    let x = t.clamp(0.0, 1.0) - 1.0;
    let c3 = overshoot + 1.0;
    1.0 + c3 * x * x * x + overshoot * x * x
}

/// Frame-rate-independent exponential damping step from `current` toward `target`.
#[inline]
pub fn approach_exp(current: f32, target: f32, speed: f32, dt: f32) -> f32 {
    if dt <= 0.0 || speed <= 0.0 || !dt.is_finite() || !speed.is_finite() {
        return current;
    }
    let factor = 1.0 - (-speed * dt).exp();
    current + (target - current) * factor.clamp(0.0, 1.0)
}

/// Linear step from `current` toward `target` bounded by `speed * dt`.
#[inline]
pub fn approach_linear(current: f32, target: f32, speed: f32, dt: f32) -> f32 {
    if dt <= 0.0 || speed <= 0.0 || !dt.is_finite() || !speed.is_finite() {
        return current;
    }
    let step = speed * dt;
    if target > current {
        (current + step).min(target)
    } else if target < current {
        (current - step).max(target)
    } else {
        target
    }
}

// ---------------------------------------------------------------------------
// Angle & polar geometry helpers
// ---------------------------------------------------------------------------

/// Normalizes an angle in radians into `[0, 2π)`.
///
/// Non-finite inputs return `0.0`.
#[inline]
pub fn normalize_angle_tau(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    let r = angle.rem_euclid(TAU);
    if r >= TAU { 0.0 } else { r }
}

/// Normalizes an angle in radians into `(-π, π]`.
///
/// Non-finite inputs return `0.0`.
#[inline]
pub fn normalize_angle_signed(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    let mut a = angle.rem_euclid(TAU);
    if a > PI {
        a -= TAU;
    }
    a
}

/// Computes the signed shortest angular difference from `from` to `to` in `(-π, π]`.
#[inline]
pub fn shortest_angular_delta(from: f32, to: f32) -> f32 {
    normalize_angle_signed(to - from)
}

/// Returns `true` if `angle` lies within the clockwise angular interval `[start, start + span]`.
///
/// Properly handles intervals that wrap across the `0 / 2π` boundary.
#[inline]
pub fn angle_in_sector(angle: f32, start: f32, span: f32) -> bool {
    if !angle.is_finite() || !start.is_finite() || !span.is_finite() || span <= 0.0 {
        return false;
    }
    if span >= TAU - GEOM_EPS {
        return true;
    }
    let rel = normalize_angle_tau(angle - start);
    rel <= span
}

/// Converts polar coordinates `(radius, angle_rad)` relative to `center` into screen space.
#[inline]
pub fn polar_to_cartesian(center: Vec2, radius: f32, angle_rad: f32) -> Vec2 {
    let (s, c) = angle_rad.sin_cos();
    Vec2::new(center.x + c * radius, center.y + s * radius)
}

/// Converts a Cartesian point relative to `center` into `(distance, angle_rad)` with
/// `angle_rad` in `[0, 2π)`.
#[inline]
pub fn cartesian_to_polar(center: Vec2, point: Vec2) -> (f32, f32) {
    let dx = point.x - center.x;
    let dy = point.y - center.y;
    let dist = (dx * dx + dy * dy).sqrt();
    let angle = normalize_angle_tau(dy.atan2(dx));
    (dist, angle)
}

/// Computes the half-angle inset (in radians) at `radius` corresponding to a constant
/// pixel seam width `gap_px` between adjacent sectors.
///
/// Returns `0.0` when `gap_px <= 0.0` or `radius` is too small; capped at `max_half_angle`.
#[inline]
pub fn calc_gap_half_angle(gap_px: f32, radius: f32, max_half_angle: f32) -> f32 {
    if gap_px <= 0.0 || radius <= GEOM_EPS || max_half_angle <= 0.0 {
        return 0.0;
    }
    let ratio = (gap_px * 0.5 / radius).clamp(0.0, 1.0);
    ratio.asin().min(max_half_angle)
}

/// Computes a smooth arc segment count for a sector spanning `span_rad` at `outer_radius`
/// given a maximum chord error `max_error` in pixels.
#[inline]
pub fn calc_sector_segment_count(outer_radius: f32, span_rad: f32, max_error: f32) -> usize {
    if !outer_radius.is_finite() || outer_radius <= 0.5 || !span_rad.is_finite() {
        return MIN_SECTOR_SEGMENTS;
    }
    let span = span_rad.abs().clamp(0.0, TAU);
    if span <= MIN_SECTOR_SPAN {
        return 1;
    }
    let err = if max_error.is_finite() && max_error > 0.05 {
        max_error.min(outer_radius)
    } else {
        DEFAULT_MAX_ARC_ERROR
    };
    let ratio = (1.0 - err / outer_radius).clamp(-1.0, 1.0);
    let step_angle = 2.0 * ratio.acos();
    if !step_angle.is_finite() || step_angle <= GEOM_EPS {
        return MAX_SECTOR_SEGMENTS;
    }
    let raw = (span / step_angle).ceil() as usize;
    raw.clamp(MIN_SECTOR_SEGMENTS, MAX_SECTOR_SEGMENTS)
}

/// Clamps a pie menu center so the full menu circle of radius `extent_radius` stays inside
/// `[margin, display_size - margin]` on each axis.
///
/// When the viewport is smaller than `2 * (extent_radius + margin)`, centers along that axis.
#[inline]
pub fn clamp_center_to_viewport(
    center: Vec2,
    extent_radius: f32,
    display_size: Vec2,
    margin: f32,
) -> Vec2 {
    let r = extent_radius.max(0.0) + margin.max(0.0);
    let clamp_axis = |val: f32, size: f32| -> f32 {
        if !size.is_finite() || size <= 0.0 {
            return val;
        }
        if size <= r * 2.0 {
            size * 0.5
        } else {
            val.clamp(r, size - r)
        }
    };
    Vec2::new(
        clamp_axis(center.x, display_size.x),
        clamp_axis(center.y, display_size.y),
    )
}

/// Computes the base vertex index for the upcoming `prim_reserve` batch, respecting any
/// non-zero `vtx_offset` on the active [`DrawCmd`].
#[inline]
fn begin_prim_batch(draw_list: &mut DrawList, idx_count: usize, vtx_count: usize) -> u32 {
    let vtx_len_before = draw_list.vtx_buffer.len() as u32;
    draw_list.prim_reserve(idx_count, vtx_count);
    let vtx_offset = draw_list.cmd_buffer.last().map_or(0, |cmd| cmd.vtx_offset);
    vtx_len_before.saturating_sub(vtx_offset)
}

// ---------------------------------------------------------------------------
// Public configuration & item types
// ---------------------------------------------------------------------------

/// A single item inside a radial pie menu.
#[derive(Clone, Debug, PartialEq)]
pub struct PieItem {
    /// Application-defined item identifier returned by [`draw_pie_menu`].
    pub id: u32,
    /// Display label; text after `##` is hidden when rendered (Dear ImGui convention).
    pub label: String,
    /// Optional short hotkey hint drawn below or beside the label (e.g. `"Ctrl+S"`).
    pub shortcut_hint: Option<String>,
    /// Optional tooltip displayed in the center pill or bottom banner when hovered.
    pub tooltip: Option<String>,
    /// Optional single-character icon glyph prepended to the label.
    pub icon_glyph: Option<char>,
    /// Optional compact badge string drawn near the sector rim (e.g. `"NEW"`, `"3"`).
    pub badge_text: Option<String>,
    /// Whether the item accepts pointer/keyboard interaction.
    pub enabled: bool,
    /// Whether the item renders a checked indicator (for toggles/radio choices).
    pub checked: bool,
    /// Optional accent color (`IM_COL32`) applied as a rim highlight and subtle tint.
    pub accent_color: Option<u32>,
    /// Proportional angular weight (`> 0.0`). Default `1.0` produces uniform sectors.
    pub weight: f32,
    /// If `true` (default), activating a leaf item closes the pie menu.
    pub close_on_select: bool,
    /// Nested submenu items entered when this item is activated.
    pub children: Vec<PieItem>,
}

impl PieItem {
    /// Creates an enabled leaf pie item with default weight `1.0`.
    pub fn new(id: u32, label: impl Into<String>) -> Self {
        Self {
            id,
            label: label.into(),
            shortcut_hint: None,
            tooltip: None,
            icon_glyph: None,
            badge_text: None,
            enabled: true,
            checked: false,
            accent_color: None,
            weight: 1.0,
            close_on_select: true,
            children: Vec::new(),
        }
    }

    /// Creates an enabled submenu item containing `children`.
    pub fn submenu(id: u32, label: impl Into<String>, children: Vec<PieItem>) -> Self {
        let mut item = Self::new(id, label);
        item.children = children;
        item.close_on_select = false;
        item
    }

    /// Creates a toggleable item with an initial `checked` state that stays open on click
    /// unless overridden with [`Self::with_close_on_select`].
    pub fn toggle(id: u32, label: impl Into<String>, checked: bool) -> Self {
        let mut item = Self::new(id, label);
        item.checked = checked;
        item.close_on_select = false;
        item
    }

    /// Attaches a shortcut hint string (builder method).
    #[must_use]
    pub fn with_shortcut(mut self, shortcut: impl Into<String>) -> Self {
        self.shortcut_hint = Some(shortcut.into());
        self
    }

    /// Attaches a hover tooltip string (builder method).
    #[must_use]
    pub fn with_tooltip(mut self, tooltip: impl Into<String>) -> Self {
        self.tooltip = Some(tooltip.into());
        self
    }

    /// Attaches a single-character icon glyph (builder method).
    #[must_use]
    pub fn with_icon(mut self, glyph: char) -> Self {
        self.icon_glyph = Some(glyph);
        self
    }

    /// Attaches a short badge label (builder method).
    #[must_use]
    pub fn with_badge(mut self, badge: impl Into<String>) -> Self {
        self.badge_text = Some(badge.into());
        self
    }

    /// Sets enabled state (builder method).
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets checked state (builder method).
    #[must_use]
    pub const fn with_checked(mut self, checked: bool) -> Self {
        self.checked = checked;
        self
    }

    /// Sets a custom packed RGBA8 accent color (builder method).
    #[must_use]
    pub const fn with_accent(mut self, color: u32) -> Self {
        self.accent_color = Some(color);
        self
    }

    /// Sets proportional angular sector weight (builder method).
    #[must_use]
    pub const fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }

    /// Sets whether activating this leaf item closes the pie menu (builder method).
    #[must_use]
    pub const fn with_close_on_select(mut self, close: bool) -> Self {
        self.close_on_select = close;
        self
    }

    /// Sets nested submenu children (builder method).
    #[must_use]
    pub fn with_children(mut self, children: Vec<PieItem>) -> Self {
        self.children = children;
        self
    }

    /// Returns `true` when this item has at least one nested submenu child.
    #[inline]
    pub fn has_children(&self) -> bool {
        !self.children.is_empty()
    }

    /// Returns the visible display portion of [`Self::label`] (before any `##`).
    #[inline]
    pub fn rendered_label(&self) -> &str {
        find_rendered_text_end(&self.label)
    }

    /// Returns a sanitized positive weight for angular layout (`1.0` if invalid/non-positive).
    #[inline]
    pub fn effective_weight(&self) -> f32 {
        if self.weight.is_finite() && self.weight > 0.0 {
            self.weight
        } else {
            1.0
        }
    }
}

/// How arrow keys move focus between sectors.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PieKeyNavMode {
    /// Selects the enabled sector whose mid-angle best matches the pressed arrow direction.
    #[default]
    Directional,
    /// Steps sequentially around the ring (`Right`/`Down` = next, `Left`/`Up` = previous).
    Sequential,
}

/// Mouse activation semantics for confirming a pie sector.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PieTriggerMode {
    /// Click (press down) on a sector to activate it.
    ClickToSelect,
    /// Release the mouse button while hovering a sector (hold-drag-release marking menu).
    ReleaseToSelect,
    /// Activate on either a fresh click or releasing after dragging outside the deadzone.
    #[default]
    ClickOrRelease,
}

/// Tracks which input modality last moved selection focus.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PieInputSource {
    #[default]
    None,
    Mouse,
    Keyboard,
}

/// Optional packed RGBA8 (`IM_COL32`) color overrides for [`PieMenuConfig`].
///
/// Any `None` entry falls back cleanly to the active [`Context::style`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PieMenuColors {
    pub dim_bg: Option<u32>,
    pub sector_fill: Option<u32>,
    pub sector_fill_outer: Option<u32>,
    pub sector_hovered: Option<u32>,
    pub sector_hovered_outer: Option<u32>,
    pub sector_disabled: Option<u32>,
    pub sector_checked: Option<u32>,
    pub sector_border: Option<u32>,
    pub sector_border_hovered: Option<u32>,
    pub text: Option<u32>,
    pub text_hovered: Option<u32>,
    pub text_disabled: Option<u32>,
    pub hub_fill: Option<u32>,
    pub hub_fill_hovered: Option<u32>,
    pub hub_border: Option<u32>,
    pub shadow: Option<u32>,
    pub chevron: Option<u32>,
    pub checkmark: Option<u32>,
    pub tooltip_bg: Option<u32>,
    pub tooltip_border: Option<u32>,
}

/// Concrete packed RGBA8 colors resolved from [`Style`] and [`PieMenuColors`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PieResolvedColors {
    pub dim_bg: u32,
    pub sector_fill: u32,
    pub sector_fill_outer: u32,
    pub sector_hovered: u32,
    pub sector_hovered_outer: u32,
    pub sector_disabled: u32,
    pub sector_checked: u32,
    pub sector_border: u32,
    pub sector_border_hovered: u32,
    pub text: u32,
    pub text_hovered: u32,
    pub text_disabled: u32,
    pub hub_fill: u32,
    pub hub_fill_hovered: u32,
    pub hub_border: u32,
    pub shadow: u32,
    pub chevron: u32,
    pub checkmark: u32,
    pub tooltip_bg: u32,
    pub tooltip_border: u32,
}

impl PieResolvedColors {
    /// Resolves effective pie menu colors from `style`, applying `overrides` and global `alpha`.
    pub fn resolve(style: &Style, overrides: &PieMenuColors, alpha: f32) -> Self {
        let a = alpha.clamp(0.0, 1.0);
        let popup_bg = style.color_u32(Col::PopupBg);
        let button = style.color_u32(Col::Button);
        let button_hov = style.color_u32(Col::ButtonHovered);
        let button_act = style.color_u32(Col::ButtonActive);
        let border = style.color_u32(Col::Border);
        let text = style.color_u32(Col::Text);
        let text_dis = style.color_u32(Col::TextDisabled);
        let check = style.color_u32(Col::CheckMark);

        let base_fill = overrides
            .sector_fill
            .unwrap_or_else(|| with_alpha_byte(adjust_color_brightness(popup_bg, 1.18), 232));
        let base_outer = overrides
            .sector_fill_outer
            .unwrap_or_else(|| adjust_color_brightness(base_fill, 0.88));
        let hov_fill = overrides
            .sector_hovered
            .unwrap_or_else(|| with_alpha_byte(lerp_color(button, button_hov, 0.72), 246));
        let hov_outer = overrides
            .sector_hovered_outer
            .unwrap_or_else(|| with_alpha_byte(adjust_color_brightness(hov_fill, 1.16), 252));

        Self {
            dim_bg: mul_color_alpha(overrides.dim_bg.unwrap_or(im_col32(0, 0, 0, 88)), a),
            sector_fill: mul_color_alpha(base_fill, a),
            sector_fill_outer: mul_color_alpha(base_outer, a),
            sector_hovered: mul_color_alpha(hov_fill, a),
            sector_hovered_outer: mul_color_alpha(hov_outer, a),
            sector_disabled: mul_color_alpha(
                overrides
                    .sector_disabled
                    .unwrap_or_else(|| with_alpha_byte(adjust_color_brightness(popup_bg, 0.82), 185)),
                a,
            ),
            sector_checked: mul_color_alpha(
                overrides
                    .sector_checked
                    .unwrap_or_else(|| with_alpha_byte(lerp_color(base_fill, button_act, 0.45), 240)),
                a,
            ),
            sector_border: mul_color_alpha(overrides.sector_border.unwrap_or(border), a),
            sector_border_hovered: mul_color_alpha(
                overrides
                    .sector_border_hovered
                    .unwrap_or_else(|| adjust_color_brightness(button_hov, 1.25)),
                a,
            ),
            text: mul_color_alpha(overrides.text.unwrap_or(text), a),
            text_hovered: mul_color_alpha(
                overrides
                    .text_hovered
                    .unwrap_or_else(|| adjust_color_brightness(text, 1.15)),
                a,
            ),
            text_disabled: mul_color_alpha(overrides.text_disabled.unwrap_or(text_dis), a),
            hub_fill: mul_color_alpha(
                overrides
                    .hub_fill
                    .unwrap_or_else(|| with_alpha_byte(adjust_color_brightness(popup_bg, 0.92), 235)),
                a,
            ),
            hub_fill_hovered: mul_color_alpha(
                overrides
                    .hub_fill_hovered
                    .unwrap_or_else(|| with_alpha_byte(button_hov, 240)),
                a,
            ),
            hub_border: mul_color_alpha(overrides.hub_border.unwrap_or(border), a),
            shadow: mul_color_alpha(overrides.shadow.unwrap_or(im_col32(0, 0, 0, 96)), a),
            chevron: mul_color_alpha(overrides.chevron.unwrap_or(text), a),
            checkmark: mul_color_alpha(overrides.checkmark.unwrap_or(check), a),
            tooltip_bg: mul_color_alpha(
                overrides
                    .tooltip_bg
                    .unwrap_or_else(|| with_alpha_byte(popup_bg, 244)),
                a,
            ),
            tooltip_border: mul_color_alpha(overrides.tooltip_border.unwrap_or(border), a),
        }
    }
}

/// Complete configuration for radial pie menu geometry, animation, input, and style.
#[derive(Clone, Debug, PartialEq)]
pub struct PieMenuConfig {
    /// Inner cutout radius in pixels. Setting `<= 0.5` draws full pie slices to center.
    pub inner_radius: f32,
    /// Outer sector radius in pixels at rest.
    pub outer_radius: f32,
    /// Center deadzone radius in pixels where pointer input does not highlight sectors.
    pub deadzone_radius: f32,
    /// Angle of sector 0's start boundary in radians (`-π/2` = top / 12 o'clock).
    pub start_angle: f32,
    /// Constant pixel gap between adjacent sector edges.
    pub sector_gap: f32,
    /// Extra outer radius added smoothly when a sector is hovered or focused.
    pub hover_expand_radius: f32,
    /// Optional subtle overshoot amount for opening scale animation (`0.0` = no overshoot).
    pub open_overshoot: f32,
    /// Open/close transition speed (inverse seconds).
    pub open_anim_speed: f32,
    /// Per-sector hover expand exponential damping speed.
    pub hover_anim_speed: f32,
    /// Submenu push/pop transition speed (inverse seconds).
    pub submenu_anim_speed: f32,
    /// Border stroke thickness for idle sectors.
    pub border_thickness: f32,
    /// Border stroke thickness for hovered/focused sectors.
    pub border_thickness_hovered: f32,
    /// Accent color rim band thickness in pixels (`0.0` disables accent band).
    pub accent_band_thickness: f32,
    /// Maximum chord error in pixels for automatic arc tessellation.
    pub max_arc_error: f32,
    /// Optional fixed arc segment count per sector (`None` = automatic from `max_arc_error`).
    pub fixed_arc_segments: Option<usize>,
    /// Minimum margin from viewport edges when clamping the menu center.
    pub viewport_margin: f32,
    /// Whether to clamp the menu center into `[0, display_size]`.
    pub clamp_to_viewport: bool,
    /// Whether to dim the background behind the open pie menu.
    pub dim_background: bool,
    /// Whether to render a soft multi-ring drop shadow beneath the sectors.
    pub draw_shadow: bool,
    /// Whether to render radial inner-to-outer sector fill gradients.
    pub draw_gradients: bool,
    /// Whether to draw numeric shortcut badges (`1`..`9`, `0`) on sectors.
    pub show_number_hints: bool,
    /// Whether to draw shortcut hint strings beneath sector labels.
    pub show_shortcut_hints: bool,
    /// Whether to draw tooltip pills for the currently hovered/focused sector.
    pub show_tooltips: bool,
    /// Whether to show the center hub circle / back button.
    pub show_center_hub: bool,
    /// Mouse button used to select/confirm sectors.
    pub select_mouse_button: MouseButton,
    /// Mouse button used to go back / cancel.
    pub cancel_mouse_button: MouseButton,
    /// Click vs hold-release selection behavior.
    pub trigger_mode: PieTriggerMode,
    /// Keyboard arrow navigation style.
    pub key_nav_mode: PieKeyNavMode,
    /// Enables number keys `1..=9` and `0` (index 9) for direct sector activation.
    pub enable_digit_keys: bool,
    /// Enables arrow keys, `Tab`/`Shift+Tab`, and `Enter`/`Space`.
    pub enable_keyboard_nav: bool,
    /// Enables mouse wheel cycling through enabled sectors.
    pub enable_wheel_nav: bool,
    /// Wraps sequential keyboard/wheel navigation past the first/last sector.
    pub wrap_navigation: bool,
    /// If `true`, `Escape` pops one submenu level instead of closing the whole menu.
    pub escape_pops_submenu: bool,
    /// If `true`, `Backspace` closes the menu when already at the root level.
    pub backspace_closes_root: bool,
    /// If `true`, clicking outside the outer radius closes the pie menu.
    pub close_on_click_outside: bool,
    /// Optional hover delay in seconds before auto-entering a hovered submenu sector.
    pub submenu_hover_delay: Option<f32>,
    /// Maximum nested submenu stack depth.
    pub max_submenu_depth: usize,
    /// Optional extra hit-test tolerance beyond the outer radius in pixels.
    pub outer_hit_padding: f32,
    /// Whether to center each sector on its start angle (`start_angle` is midpoint of item 0).
    pub center_first_sector: bool,
    /// Optional color overrides (falls back to `Context::style`).
    pub colors: PieMenuColors,
}

impl Default for PieMenuConfig {
    fn default() -> Self {
        Self {
            inner_radius: DEFAULT_INNER_RADIUS,
            outer_radius: DEFAULT_OUTER_RADIUS,
            deadzone_radius: DEFAULT_DEADZONE_RADIUS,
            start_angle: DEFAULT_START_ANGLE,
            sector_gap: DEFAULT_SECTOR_GAP,
            hover_expand_radius: DEFAULT_HOVER_EXPAND_RADIUS,
            open_overshoot: 0.85,
            open_anim_speed: DEFAULT_OPEN_ANIM_SPEED,
            hover_anim_speed: DEFAULT_HOVER_ANIM_SPEED,
            submenu_anim_speed: DEFAULT_SUBMENU_ANIM_SPEED,
            border_thickness: 1.25,
            border_thickness_hovered: 2.0,
            accent_band_thickness: 3.5,
            max_arc_error: DEFAULT_MAX_ARC_ERROR,
            fixed_arc_segments: None,
            viewport_margin: DEFAULT_VIEWPORT_MARGIN,
            clamp_to_viewport: true,
            dim_background: true,
            draw_shadow: true,
            draw_gradients: true,
            show_number_hints: true,
            show_shortcut_hints: false,
            show_tooltips: true,
            show_center_hub: true,
            select_mouse_button: MouseButton::Left,
            cancel_mouse_button: MouseButton::Right,
            trigger_mode: PieTriggerMode::ClickOrRelease,
            key_nav_mode: PieKeyNavMode::Directional,
            enable_digit_keys: true,
            enable_keyboard_nav: true,
            enable_wheel_nav: true,
            wrap_navigation: true,
            escape_pops_submenu: false,
            backspace_closes_root: false,
            close_on_click_outside: true,
            submenu_hover_delay: None,
            max_submenu_depth: DEFAULT_MAX_SUBMENU_DEPTH,
            outer_hit_padding: 24.0,
            center_first_sector: true,
            colors: PieMenuColors::default(),
        }
    }
}

impl PieMenuConfig {
    /// Returns a compact preset suited for tight inspector/viewport radial toolbars.
    pub fn compact() -> Self {
        Self {
            inner_radius: 22.0,
            outer_radius: 84.0,
            deadzone_radius: 18.0,
            sector_gap: 2.0,
            hover_expand_radius: 7.0,
            accent_band_thickness: 2.5,
            dim_background: false,
            show_number_hints: false,
            show_tooltips: false,
            outer_hit_padding: 16.0,
            ..Self::default()
        }
    }

    /// Returns a spacious preset tuned for editor marking menus with hold-release selection
    /// and automatic submenu hover opening.
    pub fn editor_radial() -> Self {
        Self {
            inner_radius: 40.0,
            outer_radius: 148.0,
            deadzone_radius: 32.0,
            sector_gap: 4.0,
            hover_expand_radius: 14.0,
            show_shortcut_hints: true,
            show_tooltips: true,
            trigger_mode: PieTriggerMode::ReleaseToSelect,
            submenu_hover_delay: Some(0.32),
            escape_pops_submenu: true,
            outer_hit_padding: 64.0,
            ..Self::default()
        }
    }

    /// Returns the maximum possible visual radius including hover expansion.
    #[inline]
    pub fn max_visual_radius(&self) -> f32 {
        self.outer_radius.max(0.0) + self.hover_expand_radius.max(0.0)
    }

    /// Returns the effective hit-test outer radius including [`Self::outer_hit_padding`].
    #[inline]
    pub fn max_hit_radius(&self) -> f32 {
        self.max_visual_radius() + self.outer_hit_padding.max(0.0)
    }

    /// Computes a clamped, sanitized `(inner, outer, deadzone)` radius triple.
    #[inline]
    pub fn sanitized_radii(&self) -> (f32, f32, f32) {
        let outer = if self.outer_radius.is_finite() {
            self.outer_radius.max(4.0)
        } else {
            DEFAULT_OUTER_RADIUS
        };
        let inner = if self.inner_radius.is_finite() {
            self.inner_radius.clamp(0.0, (outer - 2.0).max(0.0))
        } else {
            DEFAULT_INNER_RADIUS.min((outer - 2.0).max(0.0))
        };
        let deadzone = if self.deadzone_radius.is_finite() {
            self.deadzone_radius.clamp(0.0, outer)
        } else {
            DEFAULT_DEADZONE_RADIUS.min(outer)
        };
        (inner, outer, deadzone)
    }
}

// ---------------------------------------------------------------------------
// Sector layout & hit-testing types
// ---------------------------------------------------------------------------

/// Unpadded angular bounds for a single sector in clockwise radians (+Y down).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PieSectorAngles {
    pub start: f32,
    pub end: f32,
    pub mid: f32,
    pub span: f32,
}

/// Fully computed geometry for a single pie sector during a frame.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PieSectorGeometry {
    /// Sector index in the currently active item slice.
    pub index: usize,
    /// Full hit-testing angular bounds (no seam gap subtraction).
    pub hit_angles: PieSectorAngles,
    /// Gap-inset start angle on the inner arc.
    pub inner_start: f32,
    /// Gap-inset end angle on the inner arc.
    pub inner_end: f32,
    /// Gap-inset start angle on the outer arc.
    pub outer_start: f32,
    /// Gap-inset end angle on the outer arc.
    pub outer_end: f32,
    /// Effective inner radius (scaled by open animation).
    pub inner_radius: f32,
    /// Effective outer radius (scaled by open animation + hover expansion).
    pub outer_radius: f32,
    /// Current animated expansion factor in `[0.0, 1.0]`.
    pub expand: f32,
    /// Cartesian center point for placing the sector label/icon.
    pub label_center: Vec2,
    /// Cartesian anchor point near the inner rim for numeric hint badges.
    pub hint_pos: Vec2,
    /// Cartesian anchor point near the outer rim for submenu chevrons.
    pub chevron_pos: Vec2,
    /// Recommended arc segment count for this sector.
    pub segments: usize,
}

/// Result of polar hit-testing a point against the active pie menu.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PieHitTest {
    /// Outside the menu's maximum hit radius (or invalid mouse coordinates).
    Outside,
    /// Inside the center deadzone when at the root menu level.
    Deadzone,
    /// Inside the center hub while nested in a submenu (clicking pops back).
    BackHub,
    /// Inside sector `index` of the current menu level.
    Sector(usize),
}

/// High-level event produced by [`draw_pie_menu_ex`] during a single frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PieMenuEvent {
    /// No selection/navigation transition completed this frame.
    #[default]
    None,
    /// A leaf item with the given `id` was activated.
    Selected(u32),
    /// A submenu item with the given `id` was entered.
    EnteredSubmenu(u32),
    /// Navigation popped one level back up the submenu stack.
    PoppedSubmenu,
    /// The menu was dismissed/cancelled without selecting an item.
    Cancelled,
}

/// Stack entry representing an entered nested submenu level.
#[derive(Clone, Debug, PartialEq)]
pub struct PieSubmenuFrame {
    /// Item ID of the parent item whose `children` slice is currently displayed.
    pub parent_item_id: u32,
    /// Cached rendered label of the parent item for breadcrumb display.
    pub parent_label: String,
    /// Restored hover index when popping back to this level.
    pub saved_hovered_index: Option<usize>,
    /// Restored keyboard focus index when popping back to this level.
    pub saved_focused_index: Option<usize>,
}

// ---------------------------------------------------------------------------
// PieMenuState
// ---------------------------------------------------------------------------

/// Persistent state for a radial pie menu widget.
///
/// Store one `PieMenuState` per pie menu instance in your UI/app state and pass
/// it to [`draw_pie_menu`] or [`draw_pie_menu_ex`] every frame.
#[derive(Clone, Debug)]
pub struct PieMenuState {
    /// Configuration controlling layout, visuals, animations, and input.
    pub config: PieMenuConfig,
    /// Logical open state (stays `false` during closing fade-out animation).
    pub open: bool,
    /// Requested anchor position (before viewport clamping).
    pub anchor_pos: Vec2,
    /// Clamped screen-space center actually used for hit-testing and drawing.
    pub center: Vec2,
    /// Open/close animation progress in `[0.0, 1.0]`.
    pub open_progress: f32,
    /// Submenu transition progress in `[0.0, 1.0]` (resets to `0.0` on push/pop).
    pub submenu_progress: f32,
    /// Nested submenu navigation stack (empty when showing root items).
    pub submenu_stack: Vec<PieSubmenuFrame>,
    /// Per-sector hover/focus expansion progress in `[0.0, 1.0]`.
    pub sector_expand: Vec<f32>,
    /// Currently hovered sector index from pointer hit-testing.
    pub hovered_index: Option<usize>,
    /// Currently focused sector index (keyboard or synced with hover).
    pub focused_index: Option<usize>,
    /// Current pointer hit-test zone (updated every active frame).
    pub last_hit: PieHitTest,
    /// Input modality that most recently updated focus.
    pub input_source: PieInputSource,
    /// Most recently activated leaf item ID.
    pub last_selected_id: Option<u32>,
    /// Accumulator for optional `submenu_hover_delay` auto-entry.
    pub submenu_hover_timer: f32,
    /// Sector index currently being timed for submenu hover auto-entry.
    pub submenu_hover_target: Option<usize>,
    /// Suppresses immediate activation on the exact frame the menu was opened.
    pub opened_this_frame: bool,
    /// Tracks whether the pointer left the deadzone during the current press.
    pub dragged_past_deadzone: bool,
    /// Tracks whether the select button was already held when the menu opened.
    pub opened_with_button_down: bool,
    /// Monotonic count of frames rendered while open (useful for tests/diagnostics).
    pub frames_open: u64,
    /// Reusable geometry scratch buffer (zero heap alloc after warmup).
    layout_scratch: Vec<PieSectorGeometry>,
    /// Reusable polyline scratch buffer for stroked outlines / rims.
    outline_scratch: Vec<Vec2>,
}

impl Default for PieMenuState {
    fn default() -> Self {
        Self::new(PieMenuConfig::default())
    }
}

impl PieMenuState {
    /// Creates a closed pie menu state with the given configuration.
    pub fn new(config: PieMenuConfig) -> Self {
        Self {
            config,
            open: false,
            anchor_pos: Vec2::ZERO,
            center: Vec2::ZERO,
            open_progress: 0.0,
            submenu_progress: 1.0,
            submenu_stack: Vec::new(),
            sector_expand: Vec::new(),
            hovered_index: None,
            focused_index: None,
            last_hit: PieHitTest::Outside,
            input_source: PieInputSource::None,
            last_selected_id: None,
            submenu_hover_timer: 0.0,
            submenu_hover_target: None,
            opened_this_frame: false,
            dragged_past_deadzone: false,
            opened_with_button_down: false,
            frames_open: 0,
            layout_scratch: Vec::new(),
            outline_scratch: Vec::new(),
        }
    }

    /// Opens the pie menu centered at `pos` (clamped on the next frame if enabled).
    pub fn open_at(&mut self, pos: Vec2) {
        self.open = true;
        self.anchor_pos = pos;
        self.center = pos;
        self.submenu_stack.clear();
        self.sector_expand.clear();
        self.hovered_index = None;
        self.focused_index = None;
        self.last_hit = PieHitTest::Deadzone;
        self.input_source = PieInputSource::None;
        self.submenu_progress = 1.0;
        self.submenu_hover_timer = 0.0;
        self.submenu_hover_target = None;
        self.opened_this_frame = true;
        self.dragged_past_deadzone = false;
        self.opened_with_button_down = false;
        self.frames_open = 0;
    }

    /// Opens the pie menu centered at `pos` and clamps immediately against `display_size`.
    pub fn open_at_clamped(&mut self, pos: Vec2, display_size: Vec2) {
        self.open_at(pos);
        if self.config.clamp_to_viewport {
            self.center = clamp_center_to_viewport(
                pos,
                self.config.max_visual_radius(),
                display_size,
                self.config.viewport_margin,
            );
        }
    }

    /// Opens the pie menu at the current mouse position inside `ctx`.
    pub fn open_at_mouse(&mut self, ctx: &Context) {
        let pos = if ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) {
            ctx.io.mouse_pos
        } else {
            ctx.io.display_size * 0.5
        };
        self.open_at_clamped(pos, ctx.io.display_size);
        let btn = self.config.select_mouse_button.index();
        self.opened_with_button_down = ctx.io.mouse_down[btn];
    }

    /// Begins closing the pie menu (smoothly fades out unless already invisible).
    pub fn close(&mut self) {
        self.open = false;
        self.submenu_hover_timer = 0.0;
        self.submenu_hover_target = None;
        self.opened_this_frame = false;
        self.opened_with_button_down = false;
    }

    /// Immediately closes the pie menu and resets open animation progress to `0.0`.
    pub fn close_immediate(&mut self) {
        self.close();
        self.open_progress = 0.0;
        self.submenu_stack.clear();
        self.hovered_index = None;
        self.focused_index = None;
        self.last_hit = PieHitTest::Outside;
    }

    /// Returns `true` if the pie menu is logically open.
    #[inline]
    pub const fn is_open(&self) -> bool {
        self.open
    }

    /// Returns `true` if the pie menu is open or still fading out on screen.
    #[inline]
    pub fn is_visible(&self) -> bool {
        self.open || self.open_progress > 0.005
    }

    /// Returns the current nested submenu depth (`0` = root menu).
    #[inline]
    pub fn depth(&self) -> usize {
        self.submenu_stack.len()
    }

    /// Returns `true` when displaying a nested submenu rather than root items.
    #[inline]
    pub fn is_nested(&self) -> bool {
        !self.submenu_stack.is_empty()
    }

    /// Returns the currently highlighted sector index (keyboard focus takes priority when set).
    #[inline]
    pub fn active_sector_index(&self) -> Option<usize> {
        match self.input_source {
            PieInputSource::Keyboard => self.focused_index.or(self.hovered_index),
            PieInputSource::Mouse => self.hovered_index.or(self.focused_index),
            PieInputSource::None => self.focused_index.or(self.hovered_index),
        }
    }

    /// Pushes a nested submenu frame onto the stack if within `max_submenu_depth`.
    ///
    /// Returns `true` if the submenu was entered.
    pub fn push_submenu(&mut self, parent_item: &PieItem) -> bool {
        if !parent_item.has_children() {
            return false;
        }
        if self.submenu_stack.len() >= self.config.max_submenu_depth {
            return false;
        }
        let frame = PieSubmenuFrame {
            parent_item_id: parent_item.id,
            parent_label: parent_item.rendered_label().to_owned(),
            saved_hovered_index: self.hovered_index,
            saved_focused_index: self.focused_index,
        };
        self.submenu_stack.push(frame);
        self.hovered_index = None;
        self.focused_index = None;
        self.sector_expand.clear();
        self.submenu_progress = 0.0;
        self.submenu_hover_timer = 0.0;
        self.submenu_hover_target = None;
        self.dragged_past_deadzone = false;
        true
    }

    /// Pops one submenu level, restoring the parent's selection state.
    ///
    /// Returns `true` if a level was popped.
    pub fn pop_submenu(&mut self) -> bool {
        let Some(frame) = self.submenu_stack.pop() else {
            return false;
        };
        self.hovered_index = frame.saved_hovered_index;
        self.focused_index = frame.saved_focused_index;
        self.sector_expand.clear();
        self.submenu_progress = 0.0;
        self.submenu_hover_timer = 0.0;
        self.submenu_hover_target = None;
        self.dragged_past_deadzone = false;
        true
    }

    /// Pops all nested submenu levels back to the root menu.
    pub fn pop_to_root(&mut self) {
        if let Some(root_frame) = self.submenu_stack.first().cloned() {
            self.hovered_index = root_frame.saved_hovered_index;
            self.focused_index = root_frame.saved_focused_index;
        }
        self.submenu_stack.clear();
        self.sector_expand.clear();
        self.submenu_progress = 0.0;
        self.submenu_hover_timer = 0.0;
        self.submenu_hover_target = None;
        self.dragged_past_deadzone = false;
    }

    /// Collects the rendered parent labels from root down to the active submenu.
    pub fn breadcrumb_labels(&self) -> Vec<&str> {
        self.submenu_stack
            .iter()
            .map(|f| f.parent_label.as_str())
            .collect()
    }

    /// Returns the most recently computed sector geometry slice (from the last draw call).
    #[inline]
    pub fn last_layouts(&self) -> &[PieSectorGeometry] {
        &self.layout_scratch
    }

    /// Ensures `sector_expand` matches `item_count` without reallocating when shrinking.
    fn sync_sector_expand_len(&mut self, item_count: usize) {
        if self.sector_expand.len() != item_count {
            self.sector_expand.resize(item_count, 0.0);
        }
    }

    /// Advances open/close, submenu transition, and per-sector expand animations.
    pub fn advance_animations(&mut self, dt: f32, item_count: usize, highlighted: Option<usize>) {
        let clamped_dt = if dt.is_finite() {
            dt.clamp(0.0, 0.25)
        } else {
            0.0
        };

        let open_target = if self.open { 1.0 } else { 0.0 };
        self.open_progress = approach_linear(
            self.open_progress,
            open_target,
            self.config.open_anim_speed,
            clamped_dt,
        );

        self.submenu_progress = approach_linear(
            self.submenu_progress,
            1.0,
            self.config.submenu_anim_speed,
            clamped_dt,
        );

        self.sync_sector_expand_len(item_count);
        for (i, expand) in self.sector_expand.iter_mut().enumerate() {
            let target = if self.open && highlighted == Some(i) {
                1.0
            } else {
                0.0
            };
            *expand = approach_exp(*expand, target, self.config.hover_anim_speed, clamped_dt);
            if (*expand - target).abs() < 0.001 {
                *expand = target;
            }
        }
    }

    /// Releases heap capacity held in internal scratch buffers.
    pub fn clear_free_memory(&mut self) {
        self.layout_scratch.clear();
        self.layout_scratch.shrink_to_fit();
        self.outline_scratch.clear();
        self.outline_scratch.shrink_to_fit();
        self.sector_expand.clear();
        self.sector_expand.shrink_to_fit();
        self.submenu_stack.clear();
        self.submenu_stack.shrink_to_fit();
    }
}

// ---------------------------------------------------------------------------
// Submenu resolution & layout computation
// ---------------------------------------------------------------------------

/// Walks `root_items` along `stack`, truncating stale frames if an item ID disappeared
/// or lost its children. Returns the active menu level's item slice.
pub fn resolve_submenu_items<'a>(
    root_items: &'a [PieItem],
    stack: &mut Vec<PieSubmenuFrame>,
) -> &'a [PieItem] {
    let mut current = root_items;
    let mut valid_depth = 0;
    for frame in stack.iter() {
        if let Some(found) = current
            .iter()
            .find(|item| item.id == frame.parent_item_id && item.has_children())
        {
            current = &found.children;
            valid_depth += 1;
        } else {
            break;
        }
    }
    if valid_depth < stack.len() {
        stack.truncate(valid_depth);
    }
    current
}

/// Computes sector layout geometry for `items`, writing into `out` (cleared first) to avoid
/// per-frame allocations.
///
/// Supports uniform and proportional weighted sectors, constant-pixel radial gap insets,
/// opening scale animation, and per-sector hover expansion.
pub fn compute_sector_layouts(
    items: &[PieItem],
    center: Vec2,
    config: &PieMenuConfig,
    open_scale: f32,
    sector_expand: &[f32],
    out: &mut Vec<PieSectorGeometry>,
) {
    out.clear();
    let count = items.len();
    if count == 0 {
        return;
    }

    let scale = open_scale.max(0.0);
    let (base_inner, base_outer, _deadzone) = config.sanitized_radii();
    let total_weight: f32 = items.iter().map(PieItem::effective_weight).sum();
    let inv_weight = if total_weight > GEOM_EPS {
        1.0 / total_weight
    } else {
        1.0 / count as f32
    };

    let first_span = items[0].effective_weight() * inv_weight * TAU;
    let mut cursor = if config.center_first_sector {
        config.start_angle - first_span * 0.5
    } else {
        config.start_angle
    };

    let gap = if count > 1 && config.sector_gap > 0.0 {
        config.sector_gap
    } else {
        0.0
    };

    out.reserve(count);
    for (index, item) in items.iter().enumerate() {
        let span = item.effective_weight() * inv_weight * TAU;
        let start = cursor;
        let end = cursor + span;
        let mid = start + span * 0.5;
        cursor = end;

        let expand = sector_expand.get(index).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let inner_radius = base_inner * scale;
        let outer_radius = (base_outer + config.hover_expand_radius.max(0.0) * expand) * scale;

        let max_inset = (span * 0.45).max(0.0);
        let inner_inset = calc_gap_half_angle(gap, inner_radius.max(gap * 0.55), max_inset);
        let outer_inset = calc_gap_half_angle(gap, outer_radius.max(gap * 0.55), max_inset);

        let inner_start = start + inner_inset;
        let inner_end = end - inner_inset;
        let outer_start = start + outer_inset;
        let outer_end = end - outer_inset;

        let label_r = inner_radius + (outer_radius - inner_radius) * 0.56;
        let hint_r = inner_radius + (outer_radius - inner_radius) * 0.18;
        let chevron_r = outer_radius - 10.0 * scale.min(1.0).max(0.35);

        let segments = config
            .fixed_arc_segments
            .map(|n| n.clamp(1, MAX_SECTOR_SEGMENTS))
            .unwrap_or_else(|| {
                calc_sector_segment_count(outer_radius, (outer_end - outer_start).max(0.0), config.max_arc_error)
            });

        out.push(PieSectorGeometry {
            index,
            hit_angles: PieSectorAngles {
                start: normalize_angle_tau(start),
                end: normalize_angle_tau(end),
                mid: normalize_angle_tau(mid),
                span,
            },
            inner_start,
            inner_end,
            outer_start,
            outer_end,
            inner_radius,
            outer_radius,
            expand,
            label_center: polar_to_cartesian(center, label_r, mid),
            hint_pos: polar_to_cartesian(center, hint_r, mid),
            chevron_pos: polar_to_cartesian(center, chevron_r.max(inner_radius + 4.0), mid),
            segments,
        });
    }
}

// ---------------------------------------------------------------------------
// Hit-testing & keyboard navigation helpers
// ---------------------------------------------------------------------------

/// Maps a normalized or arbitrary angle in radians to the containing sector index.
///
/// Uses full un-gapped [`PieSectorGeometry::hit_angles`] so moving across thin radial
/// seams never flickers between `Some` and `None`.
pub fn angle_to_sector_index(angle: f32, layouts: &[PieSectorGeometry]) -> Option<usize> {
    if !angle.is_finite() || layouts.is_empty() {
        return None;
    }
    for (idx, geom) in layouts.iter().enumerate() {
        if angle_in_sector(angle, geom.hit_angles.start, geom.hit_angles.span) {
            return Some(idx);
        }
    }
    None
}

/// Hit-tests `point` against the radial menu centered at `center`.
///
/// - Distances below `deadzone_radius` return [`PieHitTest::BackHub`] when `has_parent`
///   is `true`, otherwise [`PieHitTest::Deadzone`].
/// - Distances above `outer_hit_radius` return [`PieHitTest::Outside`].
/// - Points inside the active annulus return [`PieHitTest::Sector`] using angle lookup.
pub fn hit_test_pie_sector(
    center: Vec2,
    point: Vec2,
    deadzone_radius: f32,
    outer_hit_radius: f32,
    has_parent: bool,
    layouts: &[PieSectorGeometry],
) -> PieHitTest {
    if !center.x.is_finite()
        || !center.y.is_finite()
        || !point.x.is_finite()
        || !point.y.is_finite()
    {
        return PieHitTest::Outside;
    }
    let (dist, angle) = cartesian_to_polar(center, point);
    if !dist.is_finite() {
        return PieHitTest::Outside;
    }
    if dist < deadzone_radius.max(0.0) {
        return if has_parent {
            PieHitTest::BackHub
        } else {
            PieHitTest::Deadzone
        };
    }
    if dist > outer_hit_radius.max(deadzone_radius.max(0.0)) {
        return PieHitTest::Outside;
    }
    match angle_to_sector_index(angle, layouts) {
        Some(idx) => PieHitTest::Sector(idx),
        None => PieHitTest::Outside,
    }
}

/// Finds the enabled sector whose mid-angle direction best aligns with `(dir_x, dir_y)`.
///
/// Prefers sectors strictly in the requested half-plane (`dot > 0.15`), avoiding staying
/// on `current` when another aligned candidate exists.
pub fn find_directional_sector(
    items: &[PieItem],
    layouts: &[PieSectorGeometry],
    dir_x: f32,
    dir_y: f32,
    current: Option<usize>,
) -> Option<usize> {
    let dir_len = (dir_x * dir_x + dir_y * dir_y).sqrt();
    if dir_len <= GEOM_EPS || items.is_empty() || layouts.is_empty() {
        return current;
    }
    let nx = dir_x / dir_len;
    let ny = dir_y / dir_len;

    let mut best_other: Option<(usize, f32)> = None;
    let mut best_any: Option<(usize, f32)> = None;

    for (idx, geom) in layouts.iter().enumerate() {
        let Some(item) = items.get(idx) else {
            continue;
        };
        if !item.enabled {
            continue;
        }
        let (sy, sx) = geom.hit_angles.mid.sin_cos();
        let dot = sx * nx + sy * ny;
        if best_any.is_none_or(|(_, score)| dot > score) {
            best_any = Some((idx, dot));
        }
        if Some(idx) != current && dot > 0.15 && best_other.is_none_or(|(_, score)| dot > score) {
            best_other = Some((idx, dot));
        }
    }

    best_other.or(best_any).map(|(idx, _)| idx)
}

/// Steps sequentially from `current` by `delta` (`+1` or `-1`), skipping disabled items.
pub fn find_next_enabled_sector(
    items: &[PieItem],
    current: Option<usize>,
    delta: isize,
    wrap: bool,
) -> Option<usize> {
    let len = items.len();
    if len == 0 {
        return None;
    }
    if delta == 0 {
        return current.filter(|&i| items.get(i).is_some_and(|it| it.enabled));
    }

    let step = if delta > 0 { 1isize } else { -1isize };
    let mut idx = match current {
        Some(c) if c < len => c as isize,
        _ => {
            return if step > 0 {
                items.iter().position(|it| it.enabled)
            } else {
                items.iter().rposition(|it| it.enabled)
            };
        }
    };

    for _ in 0..len {
        let next = idx + step;
        if next < 0 || next >= len as isize {
            if !wrap {
                return current.filter(|&i| items.get(i).is_some_and(|it| it.enabled));
            }
            idx = next.rem_euclid(len as isize);
        } else {
            idx = next;
        }
        if items[idx as usize].enabled {
            return Some(idx as usize);
        }
    }
    None
}

/// Maps digit keys `Key::Num1..=Key::Num9` to indices `0..=8` and `Key::Num0` to `9`.
#[inline]
pub const fn key_to_sector_digit(key: Key) -> Option<usize> {
    match key {
        Key::Num1 => Some(0),
        Key::Num2 => Some(1),
        Key::Num3 => Some(2),
        Key::Num4 => Some(3),
        Key::Num5 => Some(4),
        Key::Num6 => Some(5),
        Key::Num7 => Some(6),
        Key::Num8 => Some(7),
        Key::Num9 => Some(8),
        Key::Num0 => Some(9),
        _ => None,
    }
}

/// Returns the digit shortcut label (`'1'..='9'`, `'0'`) for sector `index` when `< 10`.
#[inline]
pub const fn sector_digit_char(index: usize) -> Option<char> {
    match index {
        0 => Some('1'),
        1 => Some('2'),
        2 => Some('3'),
        3 => Some('4'),
        4 => Some('5'),
        5 => Some('6'),
        6 => Some('7'),
        7 => Some('8'),
        8 => Some('9'),
        9 => Some('0'),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// DrawList sector arc wedge & vector chrome geometry
// ---------------------------------------------------------------------------

/// Draws a filled circular sector or annular wedge onto `draw_list`.
///
/// Convenience wrapper forwarding equal inner and outer colors to
/// [`add_pie_sector_filled_gradient`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn add_pie_sector_filled(
    draw_list: &mut DrawList,
    center: Vec2,
    inner_radius: f32,
    outer_radius: f32,
    inner_a_min: f32,
    inner_a_max: f32,
    outer_a_min: f32,
    outer_a_max: f32,
    col: u32,
    segments: usize,
) {
    add_pie_sector_filled_gradient(
        draw_list,
        center,
        inner_radius,
        outer_radius,
        inner_a_min,
        inner_a_max,
        outer_a_min,
        outer_a_max,
        col,
        col,
        segments,
    );
}

/// Draws a filled circular sector or annular wedge with a radial color gradient from
/// `col_inner` to `col_outer` directly into `draw_list`.
///
/// Uses a direct triangle strip (for rings) or center fan (for `inner_radius <= 0.5`)
/// so concave inner arcs render with zero convex-hull artifacts, plus optional 1-pixel
/// anti-aliased fringe edges when [`DrawListFlags::ANTI_ALIASED_FILL`] is set.
#[allow(clippy::too_many_arguments)]
pub fn add_pie_sector_filled_gradient(
    draw_list: &mut DrawList,
    center: Vec2,
    inner_radius: f32,
    outer_radius: f32,
    inner_a_min: f32,
    inner_a_max: f32,
    outer_a_min: f32,
    outer_a_max: f32,
    col_inner: u32,
    col_outer: u32,
    segments: usize,
) {
    if ((col_inner | col_outer) & IM_COL32_A_MASK) == 0 {
        return;
    }
    if !outer_radius.is_finite() || outer_radius <= 0.5 {
        return;
    }
    let outer_span = outer_a_max - outer_a_min;
    if !outer_span.is_finite() || outer_span <= MIN_SECTOR_SPAN {
        return;
    }

    let inner_r = inner_radius.max(0.0);
    let inner_span = (inner_a_max - inner_a_min).max(0.0);
    let segs = segments.clamp(1, MAX_SECTOR_SEGMENTS);
    let uv = draw_list.tex_uv_white_pixel;
    let use_aa = draw_list.flags.contains(DrawListFlags::ANTI_ALIASED_FILL);
    let aa = if use_aa { draw_list.fringe_scale.max(0.0) * 0.5 } else { 0.0 };
    let full_ring = outer_span >= TAU - 1e-3 && inner_span >= TAU - 1e-3;

    // Solid pie slice (triangle fan from center).
    if inner_r <= 0.5 || inner_r >= outer_radius - 0.5 {
        if inner_r >= outer_radius - 0.5 {
            return;
        }
        let outer_count = segs + 1;
        let (vtx_count, idx_count) = if use_aa {
            // center + outer solid ring + outer AA fringe ring
            // + (if not full circle: 2 extra radial edge fringe verts per seam)
            let radial_fringe_idx = if full_ring { 0 } else { 12 };
            let radial_fringe_vtx = if full_ring { 0 } else { 4 };
            (
                1 + outer_count * 2 + radial_fringe_vtx,
                segs * 3 + segs * 6 + radial_fringe_idx,
            )
        } else {
            (1 + outer_count, segs * 3)
        };

        let base = begin_prim_batch(draw_list, idx_count, vtx_count);
        draw_list.prim_write_vtx(center, uv, col_inner);

        let col_outer_trans = col_outer & !IM_COL32_A_MASK;
        let solid_r = (outer_radius - aa).max(0.5);
        let fringe_r = outer_radius + aa;
        for i in 0..=segs {
            let t = i as f32 / segs as f32;
            let a = outer_a_min + t * outer_span;
            let (sy, cx) = a.sin_cos();
            draw_list.prim_write_vtx(
                Vec2::new(center.x + cx * solid_r, center.y + sy * solid_r),
                uv,
                col_outer,
            );
            if use_aa {
                draw_list.prim_write_vtx(
                    Vec2::new(center.x + cx * fringe_r, center.y + sy * fringe_r),
                    uv,
                    col_outer_trans,
                );
            }
        }

        let stride = if use_aa { 2u32 } else { 1u32 };
        for i in 0..segs as u32 {
            let o0 = base + 1 + i * stride;
            let o1 = base + 1 + (i + 1) * stride;
            draw_list.prim_write_idx(base);
            draw_list.prim_write_idx(o0);
            draw_list.prim_write_idx(o1);
            if use_aa {
                draw_list.prim_write_idx(o0);
                draw_list.prim_write_idx(o0 + 1);
                draw_list.prim_write_idx(o1 + 1);
                draw_list.prim_write_idx(o0);
                draw_list.prim_write_idx(o1 + 1);
                draw_list.prim_write_idx(o1);
            }
        }

        if use_aa && !full_ring {
            let col_inner_trans = col_inner & !IM_COL32_A_MASK;
            let (sy0, cx0) = outer_a_min.sin_cos();
            let n0 = Vec2::new(sy0, -cx0) * aa;
            let (sy1, cx1) = outer_a_max.sin_cos();
            let n1 = Vec2::new(-sy1, cx1) * aa;

            let p0_out = Vec2::new(center.x + cx0 * solid_r, center.y + sy0 * solid_r);
            let p1_out = Vec2::new(center.x + cx1 * solid_r, center.y + sy1 * solid_r);
            let f_base = base + 1 + (outer_count as u32) * 2;
            draw_list.prim_write_vtx(center + n0, uv, col_inner_trans);
            draw_list.prim_write_vtx(p0_out + n0, uv, col_outer_trans);
            draw_list.prim_write_vtx(center + n1, uv, col_inner_trans);
            draw_list.prim_write_vtx(p1_out + n1, uv, col_outer_trans);

            let o_start = base + 1;
            let o_end = base + 1 + (segs as u32) * 2;
            draw_list.prim_write_idx(base);
            draw_list.prim_write_idx(f_base);
            draw_list.prim_write_idx(f_base + 1);
            draw_list.prim_write_idx(base);
            draw_list.prim_write_idx(f_base + 1);
            draw_list.prim_write_idx(o_start);

            draw_list.prim_write_idx(base);
            draw_list.prim_write_idx(o_end);
            draw_list.prim_write_idx(f_base + 3);
            draw_list.prim_write_idx(base);
            draw_list.prim_write_idx(f_base + 3);
            draw_list.prim_write_idx(f_base + 2);
        }
        return;
    }

    // Annular wedge (quad strip between inner arc and outer arc).
    let ring_pts = segs + 1;
    let use_inner_span = inner_span > MIN_SECTOR_SPAN;
    let a_in_start = if use_inner_span { inner_a_min } else { outer_a_min };
    let a_in_span = if use_inner_span { inner_span } else { outer_span };

    let radial_fringe_vtx = if use_aa && !full_ring { 8 } else { 0 };
    let radial_fringe_idx = if use_aa && !full_ring { 12 } else { 0 };
    let vtx_count = if use_aa {
        ring_pts * 4 + radial_fringe_vtx
    } else {
        ring_pts * 2
    };
    let idx_count = if use_aa {
        segs * 6 + segs * 12 + radial_fringe_idx
    } else {
        segs * 6
    };

    let base = begin_prim_batch(draw_list, idx_count, vtx_count);
    let col_inner_trans = col_inner & !IM_COL32_A_MASK;
    let col_outer_trans = col_outer & !IM_COL32_A_MASK;

    let half_thickness = (outer_radius - inner_r) * 0.5;
    let eff_aa = aa.min(half_thickness * 0.45).max(0.0);
    let r_in_solid = inner_r + eff_aa;
    let r_in_fringe = (inner_r - eff_aa).max(0.0);
    let r_out_solid = outer_radius - eff_aa;
    let r_out_fringe = outer_radius + eff_aa;

    let stride = if use_aa { 4u32 } else { 2u32 };
    for i in 0..=segs {
        let t = i as f32 / segs as f32;
        let ai = a_in_start + t * a_in_span;
        let ao = outer_a_min + t * outer_span;
        let (siy, cix) = ai.sin_cos();
        let (soy, cox) = ao.sin_cos();

        let p_in = Vec2::new(center.x + cix * r_in_solid, center.y + siy * r_in_solid);
        let p_out = Vec2::new(center.x + cox * r_out_solid, center.y + soy * r_out_solid);

        draw_list.prim_write_vtx(p_in, uv, col_inner);
        draw_list.prim_write_vtx(p_out, uv, col_outer);
        if use_aa {
            let p_in_f = Vec2::new(center.x + cix * r_in_fringe, center.y + siy * r_in_fringe);
            let p_out_f = Vec2::new(center.x + cox * r_out_fringe, center.y + soy * r_out_fringe);
            draw_list.prim_write_vtx(p_in_f, uv, col_inner_trans);
            draw_list.prim_write_vtx(p_out_f, uv, col_outer_trans);
        }
    }

    for i in 0..segs as u32 {
        let b0 = base + i * stride;
        let b1 = base + (i + 1) * stride;
        // Solid body quad (CW in screen coordinates).
        draw_list.prim_write_idx(b0);
        draw_list.prim_write_idx(b0 + 1);
        draw_list.prim_write_idx(b1 + 1);
        draw_list.prim_write_idx(b0);
        draw_list.prim_write_idx(b1 + 1);
        draw_list.prim_write_idx(b1);

        if use_aa {
            // Inner fringe quad.
            draw_list.prim_write_idx(b0 + 2);
            draw_list.prim_write_idx(b0);
            draw_list.prim_write_idx(b1);
            draw_list.prim_write_idx(b0 + 2);
            draw_list.prim_write_idx(b1);
            draw_list.prim_write_idx(b1 + 2);

            // Outer fringe quad.
            draw_list.prim_write_idx(b0 + 1);
            draw_list.prim_write_idx(b0 + 3);
            draw_list.prim_write_idx(b1 + 3);
            draw_list.prim_write_idx(b0 + 1);
            draw_list.prim_write_idx(b1 + 3);
            draw_list.prim_write_idx(b1 + 1);
        }
    }

    if use_aa && !full_ring {
        // Compute outward unit edge normals along start and end radial seams.
        let p_in0 = polar_to_cartesian(center, r_in_solid, a_in_start);
        let p_out0 = polar_to_cartesian(center, r_out_solid, outer_a_min);
        let d0 = p_out0 - p_in0;
        let len0 = d0.length().max(GEOM_EPS);
        let n0 = Vec2::new(d0.y / len0, -d0.x / len0) * eff_aa;

        let p_in1 = polar_to_cartesian(center, r_in_solid, a_in_start + a_in_span);
        let p_out1 = polar_to_cartesian(center, r_out_solid, outer_a_min + outer_span);
        let d1 = p_out1 - p_in1;
        let len1 = d1.length().max(GEOM_EPS);
        let n1 = Vec2::new(-d1.y / len1, d1.x / len1) * eff_aa;

        let f_base = base + (ring_pts as u32) * 4;
        draw_list.prim_write_vtx(p_in0, uv, col_inner);
        draw_list.prim_write_vtx(p_out0, uv, col_outer);
        draw_list.prim_write_vtx(p_in0 + n0, uv, col_inner_trans);
        draw_list.prim_write_vtx(p_out0 + n0, uv, col_outer_trans);

        draw_list.prim_write_vtx(p_in1, uv, col_inner);
        draw_list.prim_write_vtx(p_out1, uv, col_outer);
        draw_list.prim_write_vtx(p_in1 + n1, uv, col_inner_trans);
        draw_list.prim_write_vtx(p_out1 + n1, uv, col_outer_trans);

        draw_list.prim_write_idx(f_base);
        draw_list.prim_write_idx(f_base + 2);
        draw_list.prim_write_idx(f_base + 3);
        draw_list.prim_write_idx(f_base);
        draw_list.prim_write_idx(f_base + 3);
        draw_list.prim_write_idx(f_base + 1);

        draw_list.prim_write_idx(f_base + 4);
        draw_list.prim_write_idx(f_base + 5);
        draw_list.prim_write_idx(f_base + 7);
        draw_list.prim_write_idx(f_base + 4);
        draw_list.prim_write_idx(f_base + 7);
        draw_list.prim_write_idx(f_base + 6);
    }
}

/// Draws a closed stroked outline around a circular sector or annular wedge.
///
/// Reuses `scratch` across calls to avoid heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn add_pie_sector_outline(
    draw_list: &mut DrawList,
    center: Vec2,
    inner_radius: f32,
    outer_radius: f32,
    inner_a_min: f32,
    inner_a_max: f32,
    outer_a_min: f32,
    outer_a_max: f32,
    col: u32,
    thickness: f32,
    segments: usize,
    scratch: &mut Vec<Vec2>,
) {
    if (col & IM_COL32_A_MASK) == 0 || thickness <= 0.0 || outer_radius <= 0.5 {
        return;
    }
    let outer_span = outer_a_max - outer_a_min;
    if outer_span <= MIN_SECTOR_SPAN {
        return;
    }

    let inner_r = inner_radius.max(0.0);
    let inner_span = (inner_a_max - inner_a_min).max(0.0);
    let segs = segments.clamp(1, MAX_SECTOR_SEGMENTS);

    // Full 360-degree ring: draw two concentric circles without radial seam lines.
    if outer_span >= TAU - 1e-3 && (inner_r <= 0.5 || inner_span >= TAU - 1e-3) {
        draw_list.add_circle_ex(center, outer_radius, col, segs, thickness);
        if inner_r > 0.5 {
            draw_list.add_circle_ex(center, inner_r, col, segs, thickness);
        }
        return;
    }

    scratch.clear();
    // Outer arc CW (min -> max).
    for i in 0..=segs {
        let t = i as f32 / segs as f32;
        let a = outer_a_min + t * outer_span;
        scratch.push(polar_to_cartesian(center, outer_radius, a));
    }

    if inner_r <= 0.5 {
        scratch.push(center);
    } else {
        let a_in_min = if inner_span > MIN_SECTOR_SPAN {
            inner_a_min
        } else {
            outer_a_min
        };
        let a_in_span = if inner_span > MIN_SECTOR_SPAN {
            inner_span
        } else {
            outer_span
        };
        // Inner arc CCW (max -> min) to close the wedge loop cleanly.
        for i in (0..=segs).rev() {
            let t = i as f32 / segs as f32;
            let a = a_in_min + t * a_in_span;
            scratch.push(polar_to_cartesian(center, inner_r, a));
        }
    }

    draw_list.add_polyline(scratch, col, DrawFlags::CLOSED, thickness);
}

/// Draws a full decorative annulus (filled ring) around `center`.
#[inline]
pub fn add_pie_ring(
    draw_list: &mut DrawList,
    center: Vec2,
    inner_radius: f32,
    outer_radius: f32,
    col: u32,
    segments: usize,
) {
    add_pie_sector_filled(
        draw_list,
        center,
        inner_radius,
        outer_radius,
        0.0,
        TAU,
        0.0,
        TAU,
        col,
        segments,
    );
}

/// Draws a stroked circular arc band (used for sector accent strips and progress arcs).
#[allow(clippy::too_many_arguments)]
pub fn add_pie_ring_arc(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: f32,
    a_min: f32,
    a_max: f32,
    col: u32,
    thickness: f32,
    segments: usize,
) {
    if (col & IM_COL32_A_MASK) == 0 || radius <= 0.5 || thickness <= 0.0 {
        return;
    }
    if (a_max - a_min).abs() <= MIN_SECTOR_SPAN {
        return;
    }
    draw_list.path_clear();
    draw_list.path_arc_to(center, radius, a_min, a_max, segments.clamp(2, MAX_SECTOR_SEGMENTS));
    draw_list.path_stroke(col, DrawFlags::NONE, thickness);
}

/// Draws an outward-pointing submenu chevron triangle at `pos` oriented along `angle_rad`.
pub fn add_pie_submenu_chevron(
    draw_list: &mut DrawList,
    pos: Vec2,
    angle_rad: f32,
    size: f32,
    col: u32,
) {
    if (col & IM_COL32_A_MASK) == 0 || size <= 0.5 {
        return;
    }
    let (sy, cx) = angle_rad.sin_cos();
    let dir = Vec2::new(cx, sy);
    let perp = Vec2::new(-sy, cx);

    let tip = pos + dir * (size * 0.65);
    let base_center = pos - dir * (size * 0.45);
    let left = base_center - perp * (size * 0.55);
    let right = base_center + perp * (size * 0.55);
    // Ordered CW in screen space (+Y down): tip -> right -> left.
    draw_list.add_triangle_filled(tip, right, left, col);
}

/// Draws a crisp checkmark vector centered at `pos` scaled by `size`.
pub fn add_pie_checkmark(
    draw_list: &mut DrawList,
    pos: Vec2,
    size: f32,
    col: u32,
    thickness: f32,
) {
    if (col & IM_COL32_A_MASK) == 0 || size <= 1.0 {
        return;
    }
    let pts = [
        Vec2::new(pos.x - size * 0.42, pos.y + size * 0.02),
        Vec2::new(pos.x - size * 0.12, pos.y + size * 0.34),
        Vec2::new(pos.x + size * 0.45, pos.y - size * 0.32),
    ];
    draw_list.add_polyline(&pts, col, DrawFlags::NONE, thickness.max(1.0));
}

/// Draws a left-pointing back arrow chevron inside the center hub when nested in a submenu.
pub fn add_pie_back_arrow(
    draw_list: &mut DrawList,
    center: Vec2,
    size: f32,
    col: u32,
    thickness: f32,
) {
    if (col & IM_COL32_A_MASK) == 0 || size <= 1.0 {
        return;
    }
    let pts = [
        Vec2::new(center.x + size * 0.25, center.y - size * 0.45),
        Vec2::new(center.x - size * 0.28, center.y),
        Vec2::new(center.x + size * 0.25, center.y + size * 0.45),
    ];
    draw_list.add_polyline(&pts, col, DrawFlags::NONE, thickness.max(1.0));
}

/// Draws a soft layered radial drop shadow beneath the pie menu annulus.
pub fn add_pie_shadow_ring(
    draw_list: &mut DrawList,
    center: Vec2,
    inner_radius: f32,
    outer_radius: f32,
    shadow_col: u32,
    segments: usize,
) {
    if (shadow_col & IM_COL32_A_MASK) == 0 || outer_radius <= 1.0 {
        return;
    }
    let layers: [(f32, f32); 3] = [(12.0, 0.22), (7.0, 0.36), (3.0, 0.50)];
    for (spread, alpha_mul) in layers {
        let col = mul_color_alpha(shadow_col, alpha_mul);
        let r_in = (inner_radius - spread * 0.35).max(0.0);
        let r_out = outer_radius + spread;
        add_pie_ring(draw_list, center, r_in, r_out, col, segments.max(24));
    }
}

/// Renders centered single-line text using `fonts` at `center_pos`.
fn add_centered_text(
    draw_list: &mut DrawList,
    fonts: &FontAtlas,
    center_pos: Vec2,
    col: u32,
    text: &str,
) {
    if text.is_empty() || (col & IM_COL32_A_MASK) == 0 {
        return;
    }
    let size = fonts.calc_text_size(text);
    let pos = Vec2::new(center_pos.x - size.x * 0.5, center_pos.y - size.y * 0.5);
    draw_list.add_text_with_atlas(fonts, pos, col, text);
}

// ---------------------------------------------------------------------------
// High-level rendering
// ---------------------------------------------------------------------------

/// Renders the pie menu into `draw_list` using the precomputed `state.layout_scratch`.
#[allow(clippy::too_many_arguments)]
fn render_pie_menu(
    draw_list: &mut DrawList,
    fonts: &FontAtlas,
    display_size: Vec2,
    state: &mut PieMenuState,
    items: &[PieItem],
    colors: &PieResolvedColors,
    highlighted: Option<usize>,
    open_alpha: f32,
    open_scale: f32,
) {
    if open_alpha <= 0.004 || open_scale <= 0.02 {
        return;
    }

    let center = state.center;
    let (base_inner, base_outer, _deadzone) = state.config.sanitized_radii();
    let eff_inner = base_inner * open_scale;
    let eff_outer = base_outer * open_scale;

    // 1. Optional viewport background dim.
    if state.config.dim_background && (colors.dim_bg & IM_COL32_A_MASK) != 0 {
        draw_list.add_rect_filled(Vec2::ZERO, display_size, colors.dim_bg);
    }

    // 2. Soft drop shadow beneath the entire wheel.
    if state.config.draw_shadow {
        let shadow_segs = calc_sector_segment_count(eff_outer + 12.0, TAU, state.config.max_arc_error * 1.6);
        add_pie_shadow_ring(
            draw_list,
            center,
            eff_inner,
            eff_outer,
            colors.shadow,
            shadow_segs,
        );
    }

    // 3. Sector wedges (filled + gradient + accent rim + outline + badges + labels).
    let accent_thick = state.config.accent_band_thickness.max(0.0) * open_scale.min(1.0);
    for geom in &state.layout_scratch {
        let Some(item) = items.get(geom.index) else {
            continue;
        };
        let is_highlighted = highlighted == Some(geom.index) && item.enabled;

        let (mut col_in, mut col_out) = if !item.enabled {
            (
                colors.sector_disabled,
                adjust_color_brightness(colors.sector_disabled, 0.90),
            )
        } else if is_highlighted {
            (colors.sector_hovered, colors.sector_hovered_outer)
        } else if item.checked {
            (
                colors.sector_checked,
                adjust_color_brightness(colors.sector_checked, 1.08),
            )
        } else {
            (colors.sector_fill, colors.sector_fill_outer)
        };

        // Blend smoothly between resting and hovered fill during expand animation.
        if item.enabled && geom.expand > 0.01 && geom.expand < 0.99 {
            let base_in = if item.checked {
                colors.sector_checked
            } else {
                colors.sector_fill
            };
            let base_out = if item.checked {
                adjust_color_brightness(colors.sector_checked, 1.08)
            } else {
                colors.sector_fill_outer
            };
            col_in = lerp_color(base_in, colors.sector_hovered, geom.expand);
            col_out = lerp_color(base_out, colors.sector_hovered_outer, geom.expand);
        }

        if let Some(accent) = item.accent_color {
            let tint_strength = if is_highlighted { 0.34 } else { 0.14 };
            col_in = tint_color_preserve_alpha(col_in, accent, tint_strength * 0.6);
            col_out = tint_color_preserve_alpha(col_out, accent, tint_strength);
        }

        if state.config.draw_gradients {
            add_pie_sector_filled_gradient(
                draw_list,
                center,
                geom.inner_radius,
                geom.outer_radius,
                geom.inner_start,
                geom.inner_end,
                geom.outer_start,
                geom.outer_end,
                col_in,
                col_out,
                geom.segments,
            );
        } else {
            add_pie_sector_filled(
                draw_list,
                center,
                geom.inner_radius,
                geom.outer_radius,
                geom.inner_start,
                geom.inner_end,
                geom.outer_start,
                geom.outer_end,
                col_out,
                geom.segments,
            );
        }

        // Accent color rim arc along the outer perimeter of the sector.
        if accent_thick > 0.4 && (geom.outer_end - geom.outer_start) > MIN_SECTOR_SPAN {
            let rim_col = if let Some(accent) = item.accent_color {
                mul_color_alpha(accent, open_alpha * if item.enabled { 0.95 } else { 0.35 })
            } else if is_highlighted {
                colors.sector_border_hovered
            } else {
                0
            };
            if (rim_col & IM_COL32_A_MASK) != 0 {
                let rim_r = (geom.outer_radius - accent_thick * 0.5).max(geom.inner_radius + 1.0);
                add_pie_ring_arc(
                    draw_list,
                    center,
                    rim_r,
                    geom.outer_start,
                    geom.outer_end,
                    rim_col,
                    accent_thick,
                    geom.segments,
                );
            }
        }

        // Sector border outline.
        let border_col = if is_highlighted {
            colors.sector_border_hovered
        } else {
            colors.sector_border
        };
        let border_thick = if is_highlighted {
            state.config.border_thickness_hovered
        } else {
            state.config.border_thickness
        };
        add_pie_sector_outline(
            draw_list,
            center,
            geom.inner_radius,
            geom.outer_radius,
            geom.inner_start,
            geom.inner_end,
            geom.outer_start,
            geom.outer_end,
            border_col,
            border_thick,
            geom.segments,
            &mut state.outline_scratch,
        );

        // Text & chrome inside sector.
        let text_col = if !item.enabled {
            colors.text_disabled
        } else if is_highlighted {
            colors.text_hovered
        } else {
            colors.text
        };

        // Optional numeric hint badge near inner rim.
        if state.config.show_number_hints
            && let Some(digit) = sector_digit_char(geom.index)
        {
            let mut buf = [0u8; 4];
            let s = digit.encode_utf8(&mut buf);
            let badge_col = mul_color_alpha(text_col, 0.55);
            add_centered_text(draw_list, fonts, geom.hint_pos, badge_col, s);
        }

        // Primary label (with optional icon glyph prefix and shortcut hint below).
        let label = item.rendered_label();
        let label_y_offset = if state.config.show_shortcut_hints && item.shortcut_hint.is_some() {
            -fonts.font_size * 0.42
        } else {
            0.0
        };
        let label_pos = Vec2::new(geom.label_center.x, geom.label_center.y + label_y_offset);
        if let Some(glyph) = item.icon_glyph {
            let mut buf = [0u8; 4];
            let g_str = glyph.encode_utf8(&mut buf);
            let g_sz = fonts.calc_text_size(g_str);
            let l_sz = fonts.calc_text_size(label);
            let spacing = 4.0;
            let total_w = g_sz.x + spacing + l_sz.x;
            let x0 = label_pos.x - total_w * 0.5;
            let y0 = label_pos.y - fonts.font_size * 0.5;
            draw_list.add_text_with_atlas(fonts, Vec2::new(x0, y0), text_col, g_str);
            draw_list.add_text_with_atlas(
                fonts,
                Vec2::new(x0 + g_sz.x + spacing, y0),
                text_col,
                label,
            );
        } else {
            add_centered_text(draw_list, fonts, label_pos, text_col, label);
        }

        if state.config.show_shortcut_hints
            && let Some(ref shortcut) = item.shortcut_hint
        {
            let sc_pos = Vec2::new(
                geom.label_center.x,
                geom.label_center.y + fonts.font_size * 0.58,
            );
            let sc_col = mul_color_alpha(text_col, 0.62);
            add_centered_text(draw_list, fonts, sc_pos, sc_col, shortcut);
        }

        // Optional badge pill near upper-right offset from label.
        if let Some(ref badge) = item.badge_text
            && !badge.is_empty()
        {
            let b_sz = fonts.calc_text_size(badge);
            let b_center = Vec2::new(
                geom.label_center.x + b_sz.x * 0.5 + 10.0,
                geom.label_center.y - fonts.font_size * 0.85,
            );
            let pad = Vec2::new(4.0, 1.5);
            let b_min = b_center - b_sz * 0.5 - pad;
            let b_max = b_center + b_sz * 0.5 + pad;
            let bg = item
                .accent_color
                .map_or(colors.sector_border_hovered, |c| mul_color_alpha(c, open_alpha));
            draw_list.add_rect_filled_ex(b_min, b_max, bg, 4.0, DrawFlags::ROUND_CORNERS_ALL);
            add_centered_text(draw_list, fonts, b_center, colors.text_hovered, badge);
        }

        // Submenu outward chevron indicator.
        if item.has_children() {
            let chev_col = if item.enabled {
                colors.chevron
            } else {
                colors.text_disabled
            };
            add_pie_submenu_chevron(
                draw_list,
                geom.chevron_pos,
                geom.hit_angles.mid,
                7.0 * open_scale.min(1.0),
                chev_col,
            );
        }

        // Checkmark for toggle items.
        if item.checked {
            let check_pos = Vec2::new(
                geom.label_center.x - fonts.calc_text_size(label).x * 0.5 - 10.0,
                geom.label_center.y,
            );
            add_pie_checkmark(
                draw_list,
                check_pos,
                9.5 * open_scale.min(1.0),
                colors.checkmark,
                2.0,
            );
        }
    }

    // 4. Center hub (deadzone indicator or back button when nested in a submenu).
    if state.config.show_center_hub && eff_inner > 4.0 {
        let hub_r = (eff_inner - state.config.sector_gap.max(0.0) * 0.65).max(4.0);
        let back_hovered = state.is_nested() && state.last_hit == PieHitTest::BackHub;
        let hub_fill = if back_hovered {
            colors.hub_fill_hovered
        } else {
            colors.hub_fill
        };
        let hub_border = if back_hovered {
            colors.sector_border_hovered
        } else {
            colors.hub_border
        };
        draw_list.add_circle_filled_ex(center, hub_r, hub_fill, 32);
        draw_list.add_circle_ex(center, hub_r, hub_border, 32, 1.5);

        if state.is_nested() {
            add_pie_back_arrow(draw_list, center, hub_r * 0.55, colors.text_hovered, 2.0);
        } else {
            draw_list.add_circle_filled_ex(center, 3.0, colors.hub_border, 12);
        }
    }

    // 5. Tooltip / breadcrumb pill below the outer ring.
    if state.config.show_tooltips {
        let tooltip_text = highlighted
            .and_then(|idx| items.get(idx))
            .and_then(|item| item.tooltip.as_deref())
            .or_else(|| state.submenu_stack.last().map(|f| f.parent_label.as_str()));

        if let Some(tip) = tooltip_text
            && !tip.is_empty()
        {
            let tip_sz = fonts.calc_text_size(tip);
            let pad = Vec2::new(10.0, 5.0);
            let pill_y = center.y + eff_outer + state.config.hover_expand_radius.max(0.0) + 16.0;
            let pill_center = Vec2::new(center.x, pill_y);
            let p_min = Vec2::new(
                pill_center.x - tip_sz.x * 0.5 - pad.x,
                pill_center.y - tip_sz.y * 0.5 - pad.y,
            );
            let p_max = Vec2::new(
                pill_center.x + tip_sz.x * 0.5 + pad.x,
                pill_center.y + tip_sz.y * 0.5 + pad.y,
            );
            draw_list.add_rect_filled_ex(
                p_min,
                p_max,
                colors.tooltip_bg,
                6.0,
                DrawFlags::ROUND_CORNERS_ALL,
            );
            draw_list.add_rect_ex(
                p_min,
                p_max,
                colors.tooltip_border,
                6.0,
                DrawFlags::ROUND_CORNERS_ALL,
                1.0,
            );
            add_centered_text(draw_list, fonts, pill_center, colors.text, tip);
        }
    }
}

// ---------------------------------------------------------------------------
// High-level widget entry points (ImGui::PieMenu)
// ---------------------------------------------------------------------------

/// Runs and renders a radial pie menu on `ctx.foreground_draw_list`.
///
/// Returns `Some(item_id)` on the frame a leaf item is activated; returns `None` while
/// open, closed, navigating submenus, or cancelled. For full transition events use
/// [`draw_pie_menu_ex`].
pub fn draw_pie_menu(
    ctx: &mut Context,
    state: &mut PieMenuState,
    items: &[PieItem],
) -> Option<u32> {
    match draw_pie_menu_ex(ctx, state, items) {
        PieMenuEvent::Selected(id) => Some(id),
        _ => None,
    }
}

/// Runs input routing, submenu navigation, animations, and foreground rendering for a
/// radial pie menu, returning the detailed [`PieMenuEvent`] that occurred this frame.
pub fn draw_pie_menu_ex(
    ctx: &mut Context,
    state: &mut PieMenuState,
    root_items: &[PieItem],
) -> PieMenuEvent {
    if !state.is_visible() {
        return PieMenuEvent::None;
    }

    // Clamp center cleanly inside the current viewport.
    if state.config.clamp_to_viewport {
        state.center = clamp_center_to_viewport(
            state.anchor_pos,
            state.config.max_visual_radius(),
            ctx.io.display_size,
            state.config.viewport_margin,
        );
    } else {
        state.center = state.anchor_pos;
    }

    // Snapshot active slice length and resolve any stale submenu stack entries.
    let active_items = resolve_submenu_items(root_items, &mut state.submenu_stack);
    let item_count = active_items.len();

    let dt = ctx.io.delta_time;
    let (_inner_r, _outer_r, deadzone_r) = state.config.sanitized_radii();
    let max_hit_r = state.config.max_hit_radius();
    let has_parent = state.is_nested();
    let open_this_frame = state.opened_this_frame;
    state.opened_this_frame = false;

    let mut event = PieMenuEvent::None;
    let mut active_items_for_draw = active_items;

    // Only process user input while logically open.
    if state.open {
        state.frames_open = state.frames_open.saturating_add(1);
        ctx.io.want_capture_mouse = true;
        ctx.io.want_capture_keyboard = true;

        // Precompute hit-test layout at current animated scale.
        let open_scale = if state.config.open_overshoot > 0.0 {
            ease_out_back(state.open_progress, state.config.open_overshoot).max(0.05)
        } else {
            ease_out_cubic(state.open_progress).max(0.05)
        };
        let sub_scale = 0.85 + 0.15 * ease_out_cubic(state.submenu_progress);
        compute_sector_layouts(
            active_items,
            state.center,
            &state.config,
            open_scale * sub_scale,
            &state.sector_expand,
            &mut state.layout_scratch,
        );

        // Pointer hit-testing.
        let mouse_valid = ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos);
        let prev_hit = state.last_hit;
        let hit = if mouse_valid {
            hit_test_pie_sector(
                state.center,
                ctx.io.mouse_pos,
                deadzone_r,
                max_hit_r,
                has_parent,
                &state.layout_scratch,
            )
        } else {
            PieHitTest::Outside
        };
        state.last_hit = hit;

        let mouse_moved = ctx.io.mouse_delta.length_sqr() > 0.01 || hit != prev_hit;
        if mouse_valid && (mouse_moved || state.input_source == PieInputSource::None) {
            match hit {
                PieHitTest::Sector(idx) => {
                    state.hovered_index = Some(idx);
                    state.focused_index = Some(idx);
                    state.input_source = PieInputSource::Mouse;
                    if !open_this_frame
                        && ctx.io.mouse_down[state.config.select_mouse_button.index()]
                    {
                        state.dragged_past_deadzone = true;
                    }
                }
                PieHitTest::Deadzone | PieHitTest::BackHub | PieHitTest::Outside => {
                    if mouse_moved {
                        state.hovered_index = None;
                        if state.input_source == PieInputSource::Mouse {
                            state.focused_index = None;
                        }
                    }
                }
            }
        }

        // Optional hover delay auto-entry into submenu sectors.
        if let Some(delay) = state.config.submenu_hover_delay
            && delay >= 0.0
            && !open_this_frame
        {
            match hit {
                PieHitTest::Sector(idx)
                    if active_items
                        .get(idx)
                        .is_some_and(|it| it.enabled && it.has_children()) =>
                {
                    if state.submenu_hover_target == Some(idx) {
                        state.submenu_hover_timer += dt.max(0.0);
                        if state.submenu_hover_timer >= delay {
                            let target_item = &active_items[idx];
                            if state.push_submenu(target_item) {
                                event = PieMenuEvent::EnteredSubmenu(target_item.id);
                                active_items_for_draw =
                                    resolve_submenu_items(root_items, &mut state.submenu_stack);
                            }
                        }
                    } else {
                        state.submenu_hover_target = Some(idx);
                        state.submenu_hover_timer = 0.0;
                    }
                }
                _ => {
                    state.submenu_hover_target = None;
                    state.submenu_hover_timer = 0.0;
                }
            }
        }

        // Keyboard navigation & shortcuts.
        if event == PieMenuEvent::None && state.config.enable_keyboard_nav {
            // Cancel / Back.
            if ctx.io.is_key_pressed(Key::Escape, false) {
                if state.config.escape_pops_submenu && state.pop_submenu() {
                    event = PieMenuEvent::PoppedSubmenu;
                    active_items_for_draw =
                        resolve_submenu_items(root_items, &mut state.submenu_stack);
                } else {
                    state.close();
                    event = PieMenuEvent::Cancelled;
                }
            } else if ctx.io.is_key_pressed(Key::Backspace, false) {
                if state.pop_submenu() {
                    event = PieMenuEvent::PoppedSubmenu;
                    active_items_for_draw =
                        resolve_submenu_items(root_items, &mut state.submenu_stack);
                } else if state.config.backspace_closes_root {
                    state.close();
                    event = PieMenuEvent::Cancelled;
                }
            }

            // Direct digit keys 1..=9, 0.
            if event == PieMenuEvent::None && state.config.enable_digit_keys && state.open {
                let digits = [
                    Key::Num1,
                    Key::Num2,
                    Key::Num3,
                    Key::Num4,
                    Key::Num5,
                    Key::Num6,
                    Key::Num7,
                    Key::Num8,
                    Key::Num9,
                    Key::Num0,
                ];
                for key in digits {
                    if ctx.io.is_key_pressed(key, false)
                        && let Some(idx) = key_to_sector_digit(key)
                        && let Some(item) = active_items.get(idx)
                        && item.enabled
                    {
                        state.focused_index = Some(idx);
                        state.input_source = PieInputSource::Keyboard;
                        event = activate_pie_item(state, item);
                        if matches!(event, PieMenuEvent::EnteredSubmenu(_)) {
                            active_items_for_draw =
                                resolve_submenu_items(root_items, &mut state.submenu_stack);
                        }
                        break;
                    }
                }
            }

            // Arrow keys & Tab cycling.
            if event == PieMenuEvent::None && state.open {
                let left = ctx.io.is_key_pressed(Key::LeftArrow, true);
                let right = ctx.io.is_key_pressed(Key::RightArrow, true);
                let up = ctx.io.is_key_pressed(Key::UpArrow, true);
                let down = ctx.io.is_key_pressed(Key::DownArrow, true);
                let tab = ctx.io.is_key_pressed(Key::Tab, true);

                let new_focus = if tab {
                    let delta = if ctx.io.key_shift { -1 } else { 1 };
                    find_next_enabled_sector(
                        active_items,
                        state.active_sector_index(),
                        delta,
                        state.config.wrap_navigation,
                    )
                } else if left || right || up || down {
                    match state.config.key_nav_mode {
                        PieKeyNavMode::Directional => {
                            let dx = (i32::from(right) - i32::from(left)) as f32;
                            let dy = (i32::from(down) - i32::from(up)) as f32;
                            find_directional_sector(
                                active_items,
                                &state.layout_scratch,
                                dx,
                                dy,
                                state.active_sector_index(),
                            )
                        }
                        PieKeyNavMode::Sequential => {
                            let delta = if right || down { 1 } else { -1 };
                            find_next_enabled_sector(
                                active_items,
                                state.active_sector_index(),
                                delta,
                                state.config.wrap_navigation,
                            )
                        }
                    }
                } else {
                    None
                };

                if let Some(idx) = new_focus {
                    state.focused_index = Some(idx);
                    state.input_source = PieInputSource::Keyboard;
                }

                // Confirm focused item via Enter / Space / KeyPadEnter.
                let confirm = ctx.io.is_key_pressed(Key::Enter, false)
                    || ctx.io.is_key_pressed(Key::KeyPadEnter, false)
                    || ctx.io.is_key_pressed(Key::Space, false);
                if confirm
                    && let Some(idx) = state.active_sector_index()
                    && let Some(item) = active_items.get(idx)
                    && item.enabled
                {
                    event = activate_pie_item(state, item);
                    if matches!(event, PieMenuEvent::EnteredSubmenu(_)) {
                        active_items_for_draw =
                            resolve_submenu_items(root_items, &mut state.submenu_stack);
                    }
                }
            }
        }

        // Scroll wheel sequential cycling.
        if event == PieMenuEvent::None
            && state.open
            && state.config.enable_wheel_nav
            && ctx.io.mouse_wheel.abs() > 0.01
        {
            let delta = if ctx.io.mouse_wheel > 0.0 { -1 } else { 1 };
            if let Some(idx) = find_next_enabled_sector(
                active_items,
                state.active_sector_index(),
                delta,
                state.config.wrap_navigation,
            ) {
                state.focused_index = Some(idx);
                state.input_source = PieInputSource::Keyboard;
            }
        }

        // Mouse button confirm / back / cancel (debounced on opening frame).
        if event == PieMenuEvent::None && state.open && !open_this_frame {
            let sel_btn = state.config.select_mouse_button.index();
            let cancel_btn = state.config.cancel_mouse_button.index();
            let sel_clicked = ctx.io.mouse_clicked[sel_btn];
            let sel_released = ctx.io.mouse_released[sel_btn];
            let cancel_clicked = ctx.io.mouse_clicked[cancel_btn];

            if cancel_clicked {
                if state.pop_submenu() {
                    event = PieMenuEvent::PoppedSubmenu;
                    active_items_for_draw =
                        resolve_submenu_items(root_items, &mut state.submenu_stack);
                } else {
                    state.close();
                    event = PieMenuEvent::Cancelled;
                }
            } else {
                let trigger_click = match state.config.trigger_mode {
                    PieTriggerMode::ClickToSelect => sel_clicked,
                    PieTriggerMode::ReleaseToSelect => false,
                    PieTriggerMode::ClickOrRelease => sel_clicked,
                };
                let trigger_release = match state.config.trigger_mode {
                    PieTriggerMode::ClickToSelect => false,
                    PieTriggerMode::ReleaseToSelect => sel_released,
                    PieTriggerMode::ClickOrRelease => {
                        sel_released && (state.dragged_past_deadzone || state.opened_with_button_down)
                    }
                };

                if sel_released {
                    state.opened_with_button_down = false;
                }

                if trigger_click || trigger_release {
                    match hit {
                        PieHitTest::Sector(idx) => {
                            if let Some(item) = active_items.get(idx)
                                && item.enabled
                            {
                                event = activate_pie_item(state, item);
                                if matches!(event, PieMenuEvent::EnteredSubmenu(_)) {
                                    active_items_for_draw =
                                        resolve_submenu_items(root_items, &mut state.submenu_stack);
                                }
                            }
                        }
                        PieHitTest::BackHub => {
                            if trigger_click && state.pop_submenu() {
                                event = PieMenuEvent::PoppedSubmenu;
                                active_items_for_draw =
                                    resolve_submenu_items(root_items, &mut state.submenu_stack);
                            }
                        }
                        PieHitTest::Outside => {
                            if trigger_click && state.config.close_on_click_outside {
                                state.close();
                                event = PieMenuEvent::Cancelled;
                            }
                        }
                        PieHitTest::Deadzone => {}
                    }
                }
            }
        }
    }

    // Step animations and recompute final draw geometry using the active level.
    let draw_count = active_items_for_draw.len();
    let highlighted = state.active_sector_index().filter(|&i| i < draw_count);
    state.advance_animations(dt, draw_count.max(item_count), highlighted);

    let open_alpha = if state.open {
        ease_out_cubic(state.open_progress)
    } else {
        ease_in_cubic(state.open_progress)
    };
    let open_scale = if state.open && state.config.open_overshoot > 0.0 {
        ease_out_back(state.open_progress, state.config.open_overshoot).max(0.0)
    } else {
        open_alpha
    };
    let sub_scale = 0.85 + 0.15 * ease_out_cubic(state.submenu_progress);
    let draw_scale = open_scale * sub_scale;
    let draw_alpha = open_alpha * (0.25 + 0.75 * ease_out_cubic(state.submenu_progress));

    compute_sector_layouts(
        active_items_for_draw,
        state.center,
        &state.config,
        draw_scale,
        &state.sector_expand,
        &mut state.layout_scratch,
    );

    let resolved_colors = PieResolvedColors::resolve(&ctx.style, &state.config.colors, draw_alpha);
    let display_size = ctx.io.display_size;
    let draw_list = &mut ctx.foreground_draw_list;
    let fonts = &ctx.fonts;
    render_pie_menu(
        draw_list,
        fonts,
        display_size,
        state,
        active_items_for_draw,
        &resolved_colors,
        highlighted,
        draw_alpha,
        draw_scale,
    );

    event
}

/// Applies activation logic for an enabled `item` (submenu push vs leaf selection).
fn activate_pie_item(state: &mut PieMenuState, item: &PieItem) -> PieMenuEvent {
    if item.has_children() {
        if state.push_submenu(item) {
            PieMenuEvent::EnteredSubmenu(item.id)
        } else {
            PieMenuEvent::None
        }
    } else {
        state.last_selected_id = Some(item.id);
        if item.close_on_select {
            state.close();
        }
        PieMenuEvent::Selected(item.id)
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin_font::build_builtin_font_atlas;
    use crate::types::IM_COL32_WHITE;

    fn sample_items() -> Vec<PieItem> {
        vec![
            PieItem::new(1, "Cut").with_shortcut("Ctrl+X"),
            PieItem::new(2, "Copy").with_shortcut("Ctrl+C"),
            PieItem::new(3, "Paste").with_shortcut("Ctrl+V"),
            PieItem::new(4, "Delete").with_accent(im_col32(220, 70, 70, 255)),
        ]
    }

    fn nested_items() -> Vec<PieItem> {
        vec![
            PieItem::new(1, "Select"),
            PieItem::submenu(
                2,
                "Transform",
                vec![
                    PieItem::new(21, "Move"),
                    PieItem::new(22, "Rotate"),
                    PieItem::submenu(
                        23,
                        "Scale",
                        vec![
                            PieItem::new(231, "Uniform"),
                            PieItem::new(232, "Axis X"),
                        ],
                    ),
                ],
            ),
            PieItem::new(3, "Disabled").with_enabled(false),
            PieItem::toggle(4, "Snap", true),
        ]
    }

    fn make_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.io.delta_time = 1.0 / 60.0;
        let tex = build_builtin_font_atlas(&mut ctx.fonts, 1);
        assert!(tex.width > 0);
        ctx
    }

    fn assert_draw_list_valid(list: &DrawList) {
        let mut total_elems = 0usize;
        for cmd in &list.cmd_buffer {
            let start = cmd.idx_offset as usize;
            let end = start + cmd.elem_count as usize;
            assert!(
                end <= list.idx_buffer.len(),
                "DrawCmd index range {start}..{end} exceeds idx_buffer len {}",
                list.idx_buffer.len()
            );
            assert_eq!(cmd.elem_count % 3, 0, "elem_count must be multiple of 3");
            for &idx in &list.idx_buffer[start..end] {
                let abs_idx = cmd.vtx_offset as usize + idx as usize;
                assert!(
                    abs_idx < list.vtx_buffer.len(),
                    "vertex index {abs_idx} out of bounds ({})",
                    list.vtx_buffer.len()
                );
            }
            total_elems += cmd.elem_count as usize;
        }
        assert_eq!(
            total_elems,
            list.idx_buffer.len(),
            "sum of DrawCmd elem_count must match idx_buffer length"
        );
        for v in &list.vtx_buffer {
            assert!(v.pos[0].is_finite() && v.pos[1].is_finite(), "non-finite vertex pos");
            assert!(v.uv[0].is_finite() && v.uv[1].is_finite(), "non-finite vertex uv");
        }
    }

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    // -----------------------------------------------------------------------
    // Color & easing helpers
    // -----------------------------------------------------------------------

    #[test]
    fn color_helpers_blend_alpha_and_brightness() {
        let black = im_col32(0, 0, 0, 255);
        let white = im_col32(255, 255, 255, 255);
        assert_eq!(lerp_color(black, white, 0.0), black);
        assert_eq!(lerp_color(black, white, 1.0), white);
        assert_eq!(lerp_color(black, white, -5.0), black);
        assert_eq!(lerp_color(black, white, 5.0), white);
        let mid = lerp_color(black, white, 0.5);
        assert!((im_col32_r(mid) as i32 - 128).abs() <= 1);
        assert!((im_col32_g(mid) as i32 - 128).abs() <= 1);
        assert!((im_col32_b(mid) as i32 - 128).abs() <= 1);

        let half = mul_color_alpha(im_col32(100, 150, 200, 200), 0.5);
        assert_eq!(im_col32_r(half), 100);
        assert_eq!(im_col32_g(half), 150);
        assert_eq!(im_col32_b(half), 200);
        assert_eq!(im_col32_a(half), 100);

        let brighter = adjust_color_brightness(im_col32(100, 50, 200, 180), 2.0);
        assert_eq!(im_col32_r(brighter), 200);
        assert_eq!(im_col32_g(brighter), 100);
        assert_eq!(im_col32_b(brighter), 255);
        assert_eq!(im_col32_a(brighter), 180);

        let darker = adjust_color_brightness(im_col32(100, 100, 100, 255), 0.25);
        assert_eq!(im_col32_r(darker), 25);
        assert_eq!(im_col32_a(darker), 255);
    }

    #[test]
    fn easing_and_approach_curves() {
        assert_eq!(ease_out_cubic(0.0), 0.0);
        assert_eq!(ease_out_cubic(1.0), 1.0);
        assert!(ease_out_cubic(0.5) > 0.5);
        assert_eq!(ease_out_cubic(-1.0), 0.0);
        assert_eq!(ease_out_cubic(2.0), 1.0);

        assert_eq!(ease_in_cubic(0.0), 0.0);
        assert_eq!(ease_in_cubic(1.0), 1.0);
        assert!(ease_in_cubic(0.5) < 0.5);

        assert_eq!(ease_out_back(0.0, 1.0), 0.0);
        assert!(approx_eq(ease_out_back(1.0, 1.0), 1.0, 1e-5));
        assert!(ease_out_back(0.75, 1.5) > 1.0);

        assert_eq!(approach_linear(0.0, 1.0, 2.0, 0.25), 0.5);
        assert_eq!(approach_linear(0.8, 1.0, 2.0, 0.5), 1.0);
        assert_eq!(approach_linear(1.0, 0.0, 2.0, 0.25), 0.5);
        assert_eq!(approach_linear(0.2, 0.0, 2.0, 0.5), 0.0);
        assert_eq!(approach_linear(0.4, 0.9, 5.0, 0.0), 0.4);
        assert_eq!(approach_linear(0.4, 0.9, 5.0, f32::NAN), 0.4);

        // Exponential approach is frame-rate invariant across split steps.
        let one_step = approach_exp(0.0, 1.0, 8.0, 0.1);
        let two_steps = approach_exp(approach_exp(0.0, 1.0, 8.0, 0.05), 1.0, 8.0, 0.05);
        assert!(approx_eq(one_step, two_steps, 1e-5));
        assert!(one_step > 0.0 && one_step < 1.0);
        assert_eq!(approach_exp(0.3, 1.0, 0.0, 0.1), 0.3);
    }

    // -----------------------------------------------------------------------
    // Angle & polar geometry
    // -----------------------------------------------------------------------

    #[test]
    fn angle_normalization_and_wrap_around() {
        assert!(approx_eq(normalize_angle_tau(0.0), 0.0, 1e-6));
        assert!(approx_eq(normalize_angle_tau(-FRAC_PI_2), 3.0 * FRAC_PI_2, 1e-5));
        assert!(approx_eq(normalize_angle_tau(TAU + 0.5), 0.5, 1e-5));
        assert_eq!(normalize_angle_tau(f32::NAN), 0.0);
        assert_eq!(normalize_angle_tau(f32::INFINITY), 0.0);

        assert!(approx_eq(normalize_angle_signed(PI + 0.2), -PI + 0.2, 1e-5));
        assert!(approx_eq(shortest_angular_delta(TAU - 0.1, 0.1), 0.2, 1e-5));
        assert!(approx_eq(shortest_angular_delta(0.1, TAU - 0.1), -0.2, 1e-5));

        // Sector straddling 0 / TAU seam.
        assert!(angle_in_sector(0.05, TAU - 0.2, 0.4));
        assert!(angle_in_sector(TAU - 0.1, TAU - 0.2, 0.4));
        assert!(!angle_in_sector(1.0, TAU - 0.2, 0.4));
        assert!(angle_in_sector(2.3, 0.0, TAU));
        assert!(!angle_in_sector(0.0, 0.0, 0.0));
        assert!(!angle_in_sector(f32::NAN, 0.0, 1.0));
    }

    #[test]
    fn polar_cartesian_round_trip_and_clamp() {
        let center = Vec2::new(200.0, 150.0);
        for deg in [0.0_f32, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0] {
            let a = deg.to_radians();
            let p = polar_to_cartesian(center, 80.0, a);
            let (d, a2) = cartesian_to_polar(center, p);
            assert!(approx_eq(d, 80.0, 1e-4));
            assert!(shortest_angular_delta(a, a2).abs() < 1e-4);
        }

        // Viewport clamping at corners and undersized viewports.
        let clamped_tl = clamp_center_to_viewport(Vec2::new(5.0, 5.0), 100.0, Vec2::new(800.0, 600.0), 10.0);
        assert_eq!(clamped_tl, Vec2::new(110.0, 110.0));

        let clamped_br = clamp_center_to_viewport(Vec2::new(799.0, 599.0), 100.0, Vec2::new(800.0, 600.0), 10.0);
        assert_eq!(clamped_br, Vec2::new(690.0, 490.0));

        let centered_small = clamp_center_to_viewport(Vec2::new(10.0, 10.0), 200.0, Vec2::new(300.0, 250.0), 10.0);
        assert_eq!(centered_small, Vec2::new(150.0, 125.0));
    }

    #[test]
    fn sector_segment_count_scales_and_clamps() {
        let small = calc_sector_segment_count(20.0, FRAC_PI_2, 0.5);
        let large = calc_sector_segment_count(200.0, FRAC_PI_2, 0.5);
        assert!(small >= MIN_SECTOR_SEGMENTS);
        assert!(large > small);
        assert!(large <= MAX_SECTOR_SEGMENTS);
        assert_eq!(calc_sector_segment_count(0.0, PI, 0.5), MIN_SECTOR_SEGMENTS);
        assert_eq!(calc_sector_segment_count(100.0, 0.0, 0.5), 1);
    }

    // -----------------------------------------------------------------------
    // Item & config API
    // -----------------------------------------------------------------------

    #[test]
    fn pie_item_builders_and_label_hiding() {
        let item = PieItem::new(7, "Save##toolbar_save")
            .with_shortcut("Ctrl+S")
            .with_tooltip("Save document")
            .with_icon('S')
            .with_badge("1")
            .with_checked(true)
            .with_weight(2.5)
            .with_accent(im_col32(0, 200, 100, 255))
            .with_close_on_select(false);

        assert_eq!(item.id, 7);
        assert_eq!(item.rendered_label(), "Save");
        assert!(!item.has_children());
        assert!(item.checked);
        assert!(item.enabled);
        assert!(!item.close_on_select);
        assert_eq!(item.effective_weight(), 2.5);

        let bad_weight = PieItem::new(8, "Bad").with_weight(-3.0);
        assert_eq!(bad_weight.effective_weight(), 1.0);
        let nan_weight = PieItem::new(9, "NaN").with_weight(f32::NAN);
        assert_eq!(nan_weight.effective_weight(), 1.0);

        let sub = PieItem::submenu(10, "More", vec![PieItem::new(11, "Inner")]);
        assert!(sub.has_children());
        assert!(!sub.close_on_select);

        let compact = PieMenuConfig::compact();
        let editor = PieMenuConfig::editor_radial();
        assert!(compact.outer_radius < editor.outer_radius);
        assert_eq!(editor.trigger_mode, PieTriggerMode::ReleaseToSelect);
        assert!(editor.submenu_hover_delay.is_some());
    }

    // -----------------------------------------------------------------------
    // Sector layout & hit-testing
    // -----------------------------------------------------------------------

    #[test]
    fn compute_sector_layouts_uniform_and_weighted() {
        let items = sample_items();
        let cfg = PieMenuConfig::default();
        let mut out = Vec::new();
        compute_sector_layouts(&items, Vec2::new(400.0, 300.0), &cfg, 1.0, &[0.0, 1.0, 0.0, 0.0], &mut out);
        assert_eq!(out.len(), 4);

        // Sector 0 should be centered at -PI/2 (12 o'clock).
        assert!(shortest_angular_delta(out[0].hit_angles.mid, -FRAC_PI_2).abs() < 1e-4);
        // Equal weights => each spans PI/2.
        for g in &out {
            assert!(approx_eq(g.hit_angles.span, FRAC_PI_2, 1e-4));
            assert!(g.outer_start > g.hit_angles.start || (g.outer_end - g.outer_start) < g.hit_angles.span);
        }
        // Sector 1 has expand = 1.0 -> larger outer radius than sector 0.
        assert!(approx_eq(
            out[1].outer_radius - out[0].outer_radius,
            cfg.hover_expand_radius,
            1e-4
        ));
        // Constant pixel gap => larger angular inset on inner arc than outer arc.
        let inner_inset = out[0].inner_start - (cfg.start_angle - FRAC_PI_2 * 0.5);
        let outer_inset = out[0].outer_start - (cfg.start_angle - FRAC_PI_2 * 0.5);
        assert!(inner_inset > outer_inset);

        // Weighted sectors: [1, 3] => PI/2 and 3*PI/2.
        let weighted = vec![
            PieItem::new(1, "Small").with_weight(1.0),
            PieItem::new(2, "Large").with_weight(3.0),
        ];
        compute_sector_layouts(&weighted, Vec2::ZERO, &cfg, 1.0, &[], &mut out);
        assert!(approx_eq(out[0].hit_angles.span, FRAC_PI_2, 1e-4));
        assert!(approx_eq(out[1].hit_angles.span, 3.0 * FRAC_PI_2, 1e-4));

        // Single sector spans full TAU with zero gap inset.
        let single = vec![PieItem::new(1, "Only")];
        compute_sector_layouts(&single, Vec2::ZERO, &cfg, 1.0, &[], &mut out);
        assert!(approx_eq(out[0].hit_angles.span, TAU, 1e-4));
        assert!(approx_eq(out[0].outer_end - out[0].outer_start, TAU, 1e-4));

        // Empty slice clears output.
        compute_sector_layouts(&[], Vec2::ZERO, &cfg, 1.0, &[], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn hit_test_covers_all_zones_and_seams() {
        let items = sample_items();
        let cfg = PieMenuConfig::default();
        let center = Vec2::new(300.0, 300.0);
        let mut layouts = Vec::new();
        compute_sector_layouts(&items, center, &cfg, 1.0, &[], &mut layouts);

        // Center deadzone vs back hub.
        assert_eq!(
            hit_test_pie_sector(center, center + Vec2::new(5.0, 0.0), 28.0, 150.0, false, &layouts),
            PieHitTest::Deadzone
        );
        assert_eq!(
            hit_test_pie_sector(center, center + Vec2::new(5.0, 0.0), 28.0, 150.0, true, &layouts),
            PieHitTest::BackHub
        );
        // Outside hit radius.
        assert_eq!(
            hit_test_pie_sector(center, center + Vec2::new(200.0, 0.0), 28.0, 150.0, false, &layouts),
            PieHitTest::Outside
        );
        // NaN point is outside.
        assert_eq!(
            hit_test_pie_sector(center, Vec2::new(f32::NAN, 300.0), 28.0, 150.0, false, &layouts),
            PieHitTest::Outside
        );

        // Cardinal sectors: 0 = top, 1 = right, 2 = bottom, 3 = left.
        assert_eq!(
            hit_test_pie_sector(center, center + Vec2::new(0.0, -80.0), 28.0, 150.0, false, &layouts),
            PieHitTest::Sector(0)
        );
        assert_eq!(
            hit_test_pie_sector(center, center + Vec2::new(80.0, 0.0), 28.0, 150.0, false, &layouts),
            PieHitTest::Sector(1)
        );
        assert_eq!(
            hit_test_pie_sector(center, center + Vec2::new(0.0, 80.0), 28.0, 150.0, false, &layouts),
            PieHitTest::Sector(2)
        );
        assert_eq!(
            hit_test_pie_sector(center, center + Vec2::new(-80.0, 0.0), 28.0, 150.0, false, &layouts),
            PieHitTest::Sector(3)
        );
    }

    #[test]
    fn directional_and_sequential_keyboard_navigation() {
        let items = nested_items(); // 0: top, 1: right, 2: bottom (disabled), 3: left
        let cfg = PieMenuConfig::default();
        let mut layouts = Vec::new();
        compute_sector_layouts(&items, Vec2::ZERO, &cfg, 1.0, &[], &mut layouts);

        // Directional picks closest enabled sector in arrow direction.
        assert_eq!(find_directional_sector(&items, &layouts, 0.0, -1.0, None), Some(0));
        assert_eq!(find_directional_sector(&items, &layouts, 1.0, 0.0, None), Some(1));
        assert_eq!(find_directional_sector(&items, &layouts, -1.0, 0.0, None), Some(3));
        // Down points at disabled sector 2; best remaining enabled must not be 2.
        assert_ne!(find_directional_sector(&items, &layouts, 0.0, 1.0, None), Some(2));

        // Sequential skips disabled sector 2 and wraps cleanly.
        assert_eq!(find_next_enabled_sector(&items, Some(1), 1, true), Some(3));
        assert_eq!(find_next_enabled_sector(&items, Some(3), 1, true), Some(0));
        assert_eq!(find_next_enabled_sector(&items, Some(3), 1, false), Some(3));
        assert_eq!(find_next_enabled_sector(&items, Some(0), -1, true), Some(3));
        assert_eq!(find_next_enabled_sector(&items, None, 1, true), Some(0));
        assert_eq!(find_next_enabled_sector(&items, None, -1, true), Some(3));

        // All disabled returns None.
        let disabled = vec![PieItem::new(1, "A").with_enabled(false)];
        assert_eq!(find_next_enabled_sector(&disabled, None, 1, true), None);

        // Digit mapping.
        assert_eq!(key_to_sector_digit(Key::Num1), Some(0));
        assert_eq!(key_to_sector_digit(Key::Num9), Some(8));
        assert_eq!(key_to_sector_digit(Key::Num0), Some(9));
        assert_eq!(key_to_sector_digit(Key::A), None);
        assert_eq!(sector_digit_char(0), Some('1'));
        assert_eq!(sector_digit_char(9), Some('0'));
        assert_eq!(sector_digit_char(10), None);
    }

    // -----------------------------------------------------------------------
    // Submenu stack & state lifecycle
    // -----------------------------------------------------------------------

    #[test]
    fn submenu_stack_push_pop_stale_truncation_and_max_depth() {
        let root = nested_items();
        let mut state = PieMenuState::default();
        state.config.max_submenu_depth = 2;
        state.open_at(Vec2::new(400.0, 300.0));
        state.hovered_index = Some(1);
        state.focused_index = Some(1);

        // Leaf cannot push.
        assert!(!state.push_submenu(&root[0]));
        assert_eq!(state.depth(), 0);

        // Push level 1 (Transform).
        assert!(state.push_submenu(&root[1]));
        assert_eq!(state.depth(), 1);
        assert!(state.is_nested());
        assert_eq!(state.breadcrumb_labels(), vec!["Transform"]);
        let lvl1 = resolve_submenu_items(&root, &mut state.submenu_stack);
        assert_eq!(lvl1.len(), 3);

        // Push level 2 (Scale).
        assert!(state.push_submenu(&lvl1[2]));
        assert_eq!(state.depth(), 2);
        assert_eq!(state.breadcrumb_labels(), vec!["Transform", "Scale"]);

        // Max depth blocks deeper push.
        let deep = PieItem::submenu(99, "TooDeep", vec![PieItem::new(100, "Leaf")]);
        assert!(!state.push_submenu(&deep));
        assert_eq!(state.depth(), 2);

        // Pop restores parent selection.
        assert!(state.pop_submenu());
        assert_eq!(state.depth(), 1);
        assert!(state.pop_submenu());
        assert_eq!(state.depth(), 0);
        assert_eq!(state.hovered_index, Some(1));
        assert!(!state.pop_submenu());

        // Stale submenu ID truncates cleanly when root items change.
        assert!(state.push_submenu(&root[1]));
        let changed_root = sample_items();
        let resolved = resolve_submenu_items(&changed_root, &mut state.submenu_stack);
        assert_eq!(state.depth(), 0);
        assert_eq!(resolved.len(), changed_root.len());

        // Pop to root from nested.
        let mut s2 = PieMenuState::default();
        s2.open_at(Vec2::ZERO);
        assert!(s2.push_submenu(&root[1]));
        assert!(s2.push_submenu(&root[1].children[2]));
        s2.pop_to_root();
        assert_eq!(s2.depth(), 0);
    }

    // -----------------------------------------------------------------------
    // DrawList sector wedge & chrome geometry
    // -----------------------------------------------------------------------

    #[test]
    fn draw_list_sector_wedges_and_chrome_are_valid() {
        let mut list = DrawList::new();
        list.reset_for_new_frame();
        let center = Vec2::new(200.0, 200.0);

        // Annular wedge with AA enabled.
        add_pie_sector_filled_gradient(
            &mut list,
            center,
            30.0,
            100.0,
            0.1,
            1.4,
            0.05,
            1.45,
            im_col32(40, 60, 90, 255),
            im_col32(90, 140, 220, 255),
            16,
        );
        assert!(!list.vtx_buffer.is_empty());
        assert!(!list.idx_buffer.is_empty());
        assert_draw_list_valid(&list);

        // Full 360-degree ring.
        add_pie_ring(&mut list, center, 25.0, 45.0, im_col32(100, 100, 100, 200), 32);
        assert_draw_list_valid(&list);

        // Solid pie slice (inner_radius == 0).
        add_pie_sector_filled(
            &mut list,
            center,
            0.0,
            80.0,
            0.0,
            1.2,
            0.0,
            1.2,
            im_col32(255, 128, 0, 255),
            12,
        );
        assert_draw_list_valid(&list);

        // Non-AA path for both annular wedge and solid slice.
        list.flags = DrawListFlags::NONE;
        add_pie_sector_filled(
            &mut list,
            center,
            20.0,
            90.0,
            0.2,
            2.0,
            0.2,
            2.0,
            IM_COL32_WHITE,
            10,
        );
        add_pie_sector_filled(
            &mut list,
            center,
            0.0,
            50.0,
            0.0,
            TAU,
            0.0,
            TAU,
            IM_COL32_WHITE,
            16,
        );
        assert_draw_list_valid(&list);

        // Outlines, arcs, chevron, checkmark, back arrow, shadow ring.
        list.flags = DrawListFlags::ANTI_ALIASED_LINES | DrawListFlags::ANTI_ALIASED_FILL;
        let mut scratch = Vec::new();
        add_pie_sector_outline(
            &mut list,
            center,
            30.0,
            100.0,
            0.1,
            1.4,
            0.05,
            1.45,
            IM_COL32_WHITE,
            2.0,
            12,
            &mut scratch,
        );
        add_pie_sector_outline(
            &mut list,
            center,
            30.0,
            100.0,
            0.0,
            TAU,
            0.0,
            TAU,
            IM_COL32_WHITE,
            1.5,
            16,
            &mut scratch,
        );
        add_pie_ring_arc(&mut list, center, 95.0, -1.0, 0.5, IM_COL32_WHITE, 3.0, 12);
        add_pie_submenu_chevron(&mut list, Vec2::new(280.0, 200.0), 0.0, 8.0, IM_COL32_WHITE);
        add_pie_checkmark(&mut list, center, 10.0, im_col32(0, 255, 100, 255), 2.0);
        add_pie_back_arrow(&mut list, center, 12.0, IM_COL32_WHITE, 2.0);
        add_pie_shadow_ring(&mut list, center, 30.0, 100.0, im_col32(0, 0, 0, 120), 24);
        assert_draw_list_valid(&list);
    }

    #[test]
    fn draw_sector_skips_transparent_and_degenerate_inputs() {
        let mut list = DrawList::new();
        list.reset_for_new_frame();
        add_pie_sector_filled(&mut list, Vec2::ZERO, 10.0, 50.0, 0.0, 1.0, 0.0, 1.0, 0, 8);
        add_pie_sector_filled(&mut list, Vec2::ZERO, 10.0, 0.0, 0.0, 1.0, 0.0, 1.0, IM_COL32_WHITE, 8);
        add_pie_sector_filled(&mut list, Vec2::ZERO, 50.0, 50.0, 0.0, 1.0, 0.0, 1.0, IM_COL32_WHITE, 8);
        add_pie_sector_filled(&mut list, Vec2::ZERO, 10.0, 50.0, 1.0, 1.0, 1.0, 1.0, IM_COL32_WHITE, 8);
        assert!(list.vtx_buffer.is_empty());
        assert!(list.idx_buffer.is_empty());
    }

    #[test]
    fn sector_gradient_respects_nonzero_vtx_offset() {
        let mut list = DrawList::new();
        list.reset_for_new_frame();
        list.add_rect_filled(Vec2::ZERO, Vec2::new(10.0, 10.0), IM_COL32_WHITE);
        let before = list.vtx_buffer.len();
        add_pie_sector_filled_gradient(
            &mut list,
            Vec2::new(100.0, 100.0),
            20.0,
            60.0,
            0.0,
            1.0,
            0.0,
            1.0,
            im_col32(255, 0, 0, 255),
            im_col32(0, 0, 255, 255),
            6,
        );
        assert!(list.vtx_buffer.len() > before);
        assert_eq!(list.vtx_buffer[before].col, im_col32(255, 0, 0, 255));
        assert_eq!(list.vtx_buffer[before + 1].col, im_col32(0, 0, 255, 255));
        assert_draw_list_valid(&list);
    }

    // -----------------------------------------------------------------------
    // Full Context integration tests
    // -----------------------------------------------------------------------

    #[test]
    fn closed_pie_menu_draws_nothing_and_does_not_capture_input() {
        let mut ctx = make_ctx();
        let mut state = PieMenuState::default();
        let items = sample_items();

        ctx.new_frame();
        let res = draw_pie_menu(&mut ctx, &mut state, &items);
        assert_eq!(res, None);
        assert!(!ctx.io.want_capture_mouse);
        assert!(!ctx.io.want_capture_keyboard);
        assert!(ctx.foreground_draw_list.vtx_buffer.is_empty());
        ctx.end_frame();
    }

    #[test]
    fn mouse_click_selects_sector_and_debounces_opening_frame() {
        let mut ctx = make_ctx();
        let mut state = PieMenuState::default();
        let items = sample_items();

        // Open on frame 1 with mouse already pressing over top sector (0): must debounce.
        ctx.add_mouse_pos_event(400.0, 220.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        state.open_at(Vec2::new(400.0, 300.0));
        assert_eq!(draw_pie_menu(&mut ctx, &mut state, &items), None);
        assert!(ctx.io.want_capture_mouse);
        assert!(state.is_open());
        assert_draw_list_valid(&ctx.foreground_draw_list);
        ctx.end_frame();

        // Release mouse on frame 2 without dragging past opening frame (no click down after open).
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        assert_eq!(draw_pie_menu(&mut ctx, &mut state, &items), None);
        ctx.end_frame();

        // Hover right sector (index 1, id 2) and click.
        ctx.add_mouse_pos_event(480.0, 300.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        let selected = draw_pie_menu(&mut ctx, &mut state, &items);
        assert_eq!(selected, Some(2));
        assert_eq!(state.last_selected_id, Some(2));
        assert!(!state.is_open());
        ctx.end_frame();

        // Drain closing fade-out animation until invisible.
        for _ in 0..30 {
            ctx.new_frame();
            draw_pie_menu(&mut ctx, &mut state, &items);
            ctx.end_frame();
        }
        assert!(!state.is_visible());
    }

    #[test]
    fn release_to_select_mode_and_deadzone_ignore() {
        let mut ctx = make_ctx();
        let mut state = PieMenuState::new(PieMenuConfig {
            trigger_mode: PieTriggerMode::ReleaseToSelect,
            ..PieMenuConfig::default()
        });
        let items = sample_items();

        // Open and let debounce pass.
        ctx.new_frame();
        state.open_at(Vec2::new(400.0, 300.0));
        draw_pie_menu_ex(&mut ctx, &mut state, &items);
        ctx.end_frame();

        // Press inside deadzone -> no selection on release.
        ctx.add_mouse_pos_event(402.0, 302.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        assert_eq!(draw_pie_menu_ex(&mut ctx, &mut state, &items), PieMenuEvent::None);
        ctx.end_frame();

        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        assert_eq!(draw_pie_menu_ex(&mut ctx, &mut state, &items), PieMenuEvent::None);
        assert!(state.is_open());
        ctx.end_frame();

        // Press and move to bottom sector (index 2, id 3), release to select.
        ctx.add_mouse_pos_event(400.0, 385.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        assert_eq!(draw_pie_menu_ex(&mut ctx, &mut state, &items), PieMenuEvent::None);
        ctx.end_frame();

        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        assert_eq!(
            draw_pie_menu_ex(&mut ctx, &mut state, &items),
            PieMenuEvent::Selected(3)
        );
        ctx.end_frame();
    }

    #[test]
    fn nested_submenu_enter_hub_back_and_right_click_cancel() {
        let mut ctx = make_ctx();
        let mut state = PieMenuState::default();
        let items = nested_items();

        ctx.new_frame();
        state.open_at(Vec2::new(400.0, 300.0));
        draw_pie_menu_ex(&mut ctx, &mut state, &items);
        ctx.end_frame();

        // Click submenu sector (index 1: Transform, id 2).
        ctx.add_mouse_pos_event(480.0, 300.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        assert_eq!(
            draw_pie_menu_ex(&mut ctx, &mut state, &items),
            PieMenuEvent::EnteredSubmenu(2)
        );
        assert_eq!(state.depth(), 1);
        ctx.end_frame();

        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        draw_pie_menu_ex(&mut ctx, &mut state, &items);
        ctx.end_frame();

        // Click center back hub to pop to root.
        ctx.add_mouse_pos_event(400.0, 300.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        assert_eq!(
            draw_pie_menu_ex(&mut ctx, &mut state, &items),
            PieMenuEvent::PoppedSubmenu
        );
        assert_eq!(state.depth(), 0);
        ctx.end_frame();

        // Right-click at root cancels menu.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.add_mouse_button_event(MouseButton::Right, true);
        ctx.new_frame();
        assert_eq!(
            draw_pie_menu_ex(&mut ctx, &mut state, &items),
            PieMenuEvent::Cancelled
        );
        assert!(!state.is_open());
        ctx.end_frame();
    }

    #[test]
    fn submenu_hover_delay_auto_opens_child_level() {
        let mut ctx = make_ctx();
        let mut state = PieMenuState::new(PieMenuConfig {
            submenu_hover_delay: Some(0.1),
            ..PieMenuConfig::default()
        });
        let items = nested_items();

        ctx.new_frame();
        state.open_at(Vec2::new(400.0, 300.0));
        draw_pie_menu_ex(&mut ctx, &mut state, &items);
        ctx.end_frame();

        ctx.io.delta_time = 0.04;
        ctx.add_mouse_pos_event(480.0, 300.0);
        let mut entered = false;
        for _ in 0..5 {
            ctx.new_frame();
            if draw_pie_menu_ex(&mut ctx, &mut state, &items) == PieMenuEvent::EnteredSubmenu(2) {
                entered = true;
                ctx.end_frame();
                break;
            }
            ctx.end_frame();
        }
        assert!(entered);
        assert_eq!(state.depth(), 1);
    }

    #[test]
    fn keyboard_digits_arrows_tab_escape_and_backspace() {
        let mut ctx = make_ctx();
        let mut state = PieMenuState::new(PieMenuConfig {
            escape_pops_submenu: true,
            backspace_closes_root: true,
            ..PieMenuConfig::default()
        });
        let items = nested_items();

        ctx.new_frame();
        state.open_at(Vec2::new(400.0, 300.0));
        draw_pie_menu_ex(&mut ctx, &mut state, &items);
        ctx.end_frame();

        // Press '2' to enter Transform submenu.
        ctx.add_key_event(Key::Num2, true);
        ctx.new_frame();
        assert_eq!(
            draw_pie_menu_ex(&mut ctx, &mut state, &items),
            PieMenuEvent::EnteredSubmenu(2)
        );
        ctx.end_frame();
        ctx.add_key_event(Key::Num2, false);

        // Escape pops submenu when escape_pops_submenu == true.
        ctx.add_key_event(Key::Escape, true);
        ctx.new_frame();
        assert_eq!(
            draw_pie_menu_ex(&mut ctx, &mut state, &items),
            PieMenuEvent::PoppedSubmenu
        );
        ctx.end_frame();
        ctx.add_key_event(Key::Escape, false);

        // Press '3' (disabled item) -> ignored.
        ctx.add_key_event(Key::Num3, true);
        ctx.new_frame();
        assert_eq!(draw_pie_menu_ex(&mut ctx, &mut state, &items), PieMenuEvent::None);
        ctx.end_frame();
        ctx.add_key_event(Key::Num3, false);

        // Arrow right focuses sector 1; Enter enters submenu.
        ctx.add_key_event(Key::RightArrow, true);
        ctx.new_frame();
        draw_pie_menu_ex(&mut ctx, &mut state, &items);
        assert_eq!(state.focused_index, Some(1));
        ctx.end_frame();
        ctx.add_key_event(Key::RightArrow, false);

        // Tab skips disabled sector 2 -> lands on sector 3 (Snap toggle).
        ctx.add_key_event(Key::Tab, true);
        ctx.new_frame();
        draw_pie_menu_ex(&mut ctx, &mut state, &items);
        assert_eq!(state.focused_index, Some(3));
        ctx.end_frame();
        ctx.add_key_event(Key::Tab, false);

        // Enter activates Snap toggle (close_on_select == false -> stays open!).
        ctx.add_key_event(Key::Enter, true);
        ctx.new_frame();
        assert_eq!(
            draw_pie_menu_ex(&mut ctx, &mut state, &items),
            PieMenuEvent::Selected(4)
        );
        assert!(state.is_open());
        ctx.end_frame();
        ctx.add_key_event(Key::Enter, false);

        // Backspace at root closes when backspace_closes_root == true.
        ctx.add_key_event(Key::Backspace, true);
        ctx.new_frame();
        assert_eq!(
            draw_pie_menu_ex(&mut ctx, &mut state, &items),
            PieMenuEvent::Cancelled
        );
        assert!(!state.is_open());
        ctx.end_frame();
    }

    #[test]
    fn mouse_wheel_cycles_enabled_sectors_and_render_produces_draw_data() {
        let mut ctx = make_ctx();
        let mut state = PieMenuState::default();
        let items = nested_items();

        ctx.new_frame();
        state.open_at(Vec2::new(400.0, 300.0));
        draw_pie_menu(&mut ctx, &mut state, &items);
        ctx.end_frame();

        ctx.add_mouse_wheel_event(0.0, -1.0);
        ctx.new_frame();
        draw_pie_menu(&mut ctx, &mut state, &items);
        assert_eq!(state.focused_index, Some(0));
        ctx.end_frame();

        ctx.add_mouse_wheel_event(0.0, -1.0);
        ctx.new_frame();
        draw_pie_menu(&mut ctx, &mut state, &items);
        assert_eq!(state.focused_index, Some(1));
        ctx.end_frame();

        // Advance several frames and verify hover expansion increases smoothly.
        let mut prev_expand = state.sector_expand[1];
        for _ in 0..5 {
            ctx.new_frame();
            draw_pie_menu(&mut ctx, &mut state, &items);
            assert!(state.sector_expand[1] >= prev_expand);
            prev_expand = state.sector_expand[1];
            ctx.end_frame();
        }
        assert!(prev_expand > 0.3);

        let draw_data = ctx.render();
        assert!(draw_data.valid);
        assert!(!draw_data.vertices.is_empty());
        assert!(!draw_data.indices.is_empty());
        assert!(!draw_data.commands.is_empty());
    }

    #[test]
    fn click_outside_closes_when_enabled_and_stays_open_when_disabled() {
        let mut ctx = make_ctx();
        let mut state = PieMenuState::new(PieMenuConfig {
            close_on_click_outside: true,
            ..PieMenuConfig::default()
        });
        let items = sample_items();

        ctx.new_frame();
        state.open_at(Vec2::new(400.0, 300.0));
        draw_pie_menu_ex(&mut ctx, &mut state, &items);
        ctx.end_frame();

        ctx.add_mouse_pos_event(10.0, 10.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        assert_eq!(
            draw_pie_menu_ex(&mut ctx, &mut state, &items),
            PieMenuEvent::Cancelled
        );
        assert!(!state.is_open());
        ctx.end_frame();

        // Now with close_on_click_outside == false.
        state.config.close_on_click_outside = false;
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        state.open_at(Vec2::new(400.0, 300.0));
        draw_pie_menu_ex(&mut ctx, &mut state, &items);
        ctx.end_frame();

        ctx.add_mouse_pos_event(10.0, 10.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        assert_eq!(draw_pie_menu_ex(&mut ctx, &mut state, &items), PieMenuEvent::None);
        assert!(state.is_open());
        ctx.end_frame();
    }

    #[test]
    fn clear_free_memory_releases_scratch_buffers() {
        let mut ctx = make_ctx();
        let mut state = PieMenuState::default();
        let items = sample_items();
        ctx.new_frame();
        state.open_at(Vec2::new(400.0, 300.0));
        draw_pie_menu(&mut ctx, &mut state, &items);
        ctx.end_frame();

        assert!(!state.layout_scratch.is_empty());
        state.clear_free_memory();
        assert!(state.layout_scratch.is_empty());
        assert!(state.outline_scratch.is_empty());
        assert!(state.sector_expand.is_empty());
        assert!(state.submenu_stack.is_empty());
    }
}
