// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Interactive multi-stop RGBA gradient ramp editor widget.
//!
//! Provides a self-contained gradient data model, color interpolation math,
//! LUT baking, `DrawList` rendering primitives, and an immediate-mode editor
//! widget integrated with [`Context`]:
//!
//! - [`ColorKey`] and [`AlphaKey`] — independent RGB and alpha ramp stops with
//!   stable identifiers for drag/selection tracking across re-sorting.
//! - [`GradientBlendMode`] — [`Linear`](GradientBlendMode::Linear),
//!   [`Smooth`](GradientBlendMode::Smooth) (cubic Hermite smoothstep), and
//!   [`Step`](GradientBlendMode::Step) (constant hold).
//! - [`ColorSpaceMode`] — [`Srgb`](ColorSpaceMode::Srgb),
//!   [`LinearRgb`](ColorSpaceMode::LinearRgb), and [`Hsv`](ColorSpaceMode::Hsv)
//!   (shortest-arc hue interpolation).
//! - [`GradientPreset`] — `Fire`, `Sunset`, `Ocean`, `Neon`, and `Grayscale`.
//! - [`GradientState`] — stop add/move/delete/sort/reverse/distribute helpers,
//!   sampling (`sample`, `sample_rgb`, `sample_alpha`, `sample_col32`,
//!   `sample_rgba8`), and LUT baking (`bake_rgba8_lut`, `bake_rgba8_lut_into`,
//!   `bake_rgba8_lut_256`, `bake_col32_lut`).
//! - [`draw_gradient_editor`] / [`draw_gradient_editor_ex`] — interactive ramp
//!   bar with draggable triangular color/alpha markers, checkerboard alpha
//!   preview, double-click stop insertion, Shift snapping, vertical drag-off
//!   deletion, keyboard nudge/delete, blend/space selectors, preset bar, and
//!   selected-stop inspector.
//!
//! Zero external dependencies, zero `unsafe`, zero global mutable state, and
//! zero `Rc<RefCell<_>>`.

use core::fmt::Write as _;

use crate::context::Context;
use crate::draw::DrawList;
use crate::internal::ActiveIdSource;
use crate::types::{
    Col, DrawFlags, IM_COL32_A_MASK, IM_COL32_BLACK, IM_COL32_WHITE, ItemFlags, Key,
    MouseButton, MouseCursor, Rect, StackFmt, Vec2, im_col32,
};
use crate::widgets::{
    button_ex, color_edit3, hsv_to_rgb, rgb_to_hsv, separator, slider_float, small_button,
    text, text_disabled,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default width in texels for baked 1D gradient lookup tables.
pub const DEFAULT_LUT_SIZE: usize = 256;

/// Default height of the gradient ramp preview bar in pixels.
pub const DEFAULT_BAR_HEIGHT: f32 = 28.0;

/// Default height of the upper color and lower alpha marker tracks in pixels.
pub const DEFAULT_MARKER_HEIGHT: f32 = 12.0;

/// Default half-width of triangular stop marker handles in pixels.
pub const DEFAULT_MARKER_HALF_WIDTH: f32 = 6.0;

/// Default checkerboard square size in pixels behind translucent gradients.
pub const DEFAULT_CHECKER_SIZE: f32 = 6.0;

/// Default number of horizontal gradient slices drawn for smooth/linear ramps.
pub const DEFAULT_PREVIEW_SEGMENTS: usize = 64;

/// Default Shift-drag position snap increment in normalized `[0, 1]` units.
pub const DEFAULT_SNAP_STEP: f32 = 0.05;

/// Default vertical drag distance (px) outside a track to trigger pull-off deletion.
pub const DEFAULT_DELETE_DRAG_THRESHOLD_Y: f32 = 34.0;

/// Light square tint for the transparency checkerboard backdrop.
const CHECKER_LIGHT: u32 = im_col32(188, 188, 188, 255);

/// Dark square tint for the transparency checkerboard backdrop.
const CHECKER_DARK: u32 = im_col32(108, 108, 108, 255);

/// Border tint used when dragging a stop past the pull-off delete threshold.
const DELETE_HIGHLIGHT_COL: u32 = im_col32(235, 68, 68, 255);

/// Accent outline tint for the currently selected stop marker.
const SELECTED_OUTLINE_COL: u32 = im_col32(255, 210, 64, 255);

/// Soft outline tint for a hovered (non-selected) stop marker.
const HOVERED_OUTLINE_COL: u32 = im_col32(220, 235, 255, 255);

/// Subtle epsilon for exact tie/coincident stop comparisons.
const POS_EPS: f32 = 1e-6;

/// Luminance / saturation epsilon for achromatic HSV interpolation checks.
const ACHROMATIC_EPS: f32 = 1e-5;

/// Small default nudge increment for Left/Right arrow keyboard adjustments.
const KEY_NUDGE_NORMAL: f32 = 0.01;

/// Coarse nudge increment when holding Shift with Left/Right arrow keys.
const KEY_NUDGE_SHIFT: f32 = 0.05;

/// Fine nudge increment when holding Ctrl with Left/Right arrow keys.
const KEY_NUDGE_CTRL: f32 = 0.002;

// ---------------------------------------------------------------------------
// Blend mode, color space mode, presets, and selection types
// ---------------------------------------------------------------------------

/// Interpolation curve applied between adjacent gradient stops.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GradientBlendMode {
    /// Piecewise linear interpolation (`t`).
    #[default]
    Linear = 0,
    /// Cubic Hermite smoothstep interpolation (`t² · (3 − 2t)`).
    Smooth = 1,
    /// Constant hold (steps abruptly at the next stop position).
    Step = 2,
}

impl GradientBlendMode {
    /// All blend modes in UI display order.
    pub const ALL: [Self; 3] = [Self::Linear, Self::Smooth, Self::Step];

    /// Short human-readable label for buttons and tooltips.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Smooth => "Smooth",
            Self::Step => "Step",
        }
    }

    /// Evaluates the blend curve for local factor `t` clamped to `[0, 1]`.
    #[inline]
    pub fn apply(self, t: f32) -> f32 {
        let t = sanitize_unit(t);
        match self {
            Self::Linear => t,
            Self::Smooth => smoothstep(t),
            Self::Step => {
                if t >= 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// Color space used when interpolating between adjacent RGB [`ColorKey`]s.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorSpaceMode {
    /// Direct interpolation in gamma-encoded sRGB channels.
    #[default]
    Srgb = 0,
    /// Decode sRGB to linear light, interpolate, then re-encode to sRGB.
    LinearRgb = 1,
    /// Shortest-arc interpolation in HSV space (handles achromatic stops safely).
    Hsv = 2,
}

impl ColorSpaceMode {
    /// All supported color interpolation spaces in UI display order.
    pub const ALL: [Self; 3] = [Self::Srgb, Self::LinearRgb, Self::Hsv];

    /// Short human-readable label for buttons and tooltips.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Srgb => "sRGB",
            Self::LinearRgb => "Linear RGB",
            Self::Hsv => "HSV",
        }
    }
}

/// Built-in gradient ramp presets.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GradientPreset {
    /// Black → dark red → orange → bright yellow → white.
    Fire = 0,
    /// Deep indigo → magenta → coral → warm gold.
    Sunset = 1,
    /// Abyssal navy → teal → cerulean → seafoam white.
    Ocean = 2,
    /// Electric violet → hot pink → cyan → lime.
    Neon = 3,
    /// Pure black → pure white linear ramp.
    #[default]
    Grayscale = 4,
}

impl GradientPreset {
    /// All built-in presets in UI display order.
    pub const ALL: [Self; 5] = [
        Self::Fire,
        Self::Sunset,
        Self::Ocean,
        Self::Neon,
        Self::Grayscale,
    ];

    /// Short display label for preset buttons.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fire => "Fire",
            Self::Sunset => "Sunset",
            Self::Ocean => "Ocean",
            Self::Neon => "Neon",
            Self::Grayscale => "Gray",
        }
    }
}

/// Currently selected stop inside a [`GradientState`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum StopSelection {
    /// No stop is currently selected.
    #[default]
    None,
    /// Selected index into `GradientState::color_keys` (sorted order).
    Color(usize),
    /// Selected index into `GradientState::alpha_keys` (sorted order).
    Alpha(usize),
}

impl StopSelection {
    #[inline]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    pub const fn is_color(self) -> bool {
        matches!(self, Self::Color(_))
    }

    #[inline]
    pub const fn is_alpha(self) -> bool {
        matches!(self, Self::Alpha(_))
    }

    #[inline]
    pub const fn color_index(self) -> Option<usize> {
        match self {
            Self::Color(i) => Some(i),
            _ => None,
        }
    }

    #[inline]
    pub const fn alpha_index(self) -> Option<usize> {
        match self {
            Self::Alpha(i) => Some(i),
            _ => None,
        }
    }
}

/// Active mouse drag operation inside a [`GradientState`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GradientDragKind {
    /// No drag operation is active.
    #[default]
    None,
    /// Dragging the color stop with the given stable [`ColorKey::id`].
    ColorStop(u32),
    /// Dragging the alpha stop with the given stable [`AlphaKey::id`].
    AlphaStop(u32),
}

// ---------------------------------------------------------------------------
// ColorKey & AlphaKey
// ---------------------------------------------------------------------------

/// A single RGB stop on the gradient color track.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColorKey {
    /// Normalized stop position along the ramp in `[0.0, 1.0]`.
    pub position: f32,
    /// RGB color components in `[0.0, 1.0]` (sRGB).
    pub color: [f32; 3],
    /// Stable stop identifier assigned by [`GradientState`] to track identity across sorts.
    pub id: u32,
}

impl ColorKey {
    /// Creates a new color stop, clamping `position` and RGB channels to `[0.0, 1.0]`.
    /// NaN values are sanitized to `0.0`.
    #[inline]
    pub fn new(position: f32, color: [f32; 3]) -> Self {
        Self {
            position: sanitize_unit(position),
            color: [
                sanitize_unit(color[0]),
                sanitize_unit(color[1]),
                sanitize_unit(color[2]),
            ],
            id: 0,
        }
    }

    /// Creates a new color stop with an explicit stable `id`.
    #[inline]
    pub fn with_id(position: f32, color: [f32; 3], id: u32) -> Self {
        let mut key = Self::new(position, color);
        key.id = id;
        key
    }

    /// Creates a color stop from 8-bit RGB channels (`0..=255`).
    #[inline]
    pub fn from_rgb_u8(position: f32, r: u8, g: u8, b: u8) -> Self {
        const INV: f32 = 1.0 / 255.0;
        Self::new(position, [r as f32 * INV, g as f32 * INV, b as f32 * INV])
    }

    /// Creates a color stop from a packed `0xRRGGBB` integer literal.
    #[inline]
    pub fn from_hex(position: f32, hex: u32) -> Self {
        let r = ((hex >> 16) & 0xFF) as u8;
        let g = ((hex >> 8) & 0xFF) as u8;
        let b = (hex & 0xFF) as u8;
        Self::from_rgb_u8(position, r, g, b)
    }

    /// Converts this stop's RGB color to `[r, g, b]` bytes in `0..=255`.
    #[inline]
    pub fn to_rgb_u8(self) -> [u8; 3] {
        [
            f32_to_u8_sat(self.color[0]),
            f32_to_u8_sat(self.color[1]),
            f32_to_u8_sat(self.color[2]),
        ]
    }

    /// Packs this stop's RGB color with the provided `alpha` byte into `IM_COL32`.
    #[inline]
    pub fn to_col32(self, alpha: u8) -> u32 {
        let [r, g, b] = self.to_rgb_u8();
        im_col32(r, g, b, alpha)
    }

    /// Returns a copy with `position` and all RGB channels clamped/sanitized to `[0.0, 1.0]`.
    #[inline]
    pub fn sanitized(self) -> Self {
        Self::with_id(self.position, self.color, self.id)
    }
}

/// A single opacity stop on the gradient alpha track.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AlphaKey {
    /// Normalized stop position along the ramp in `[0.0, 1.0]`.
    pub position: f32,
    /// Opacity value in `[0.0, 1.0]` (`0.0` = transparent, `1.0` = opaque).
    pub alpha: f32,
    /// Stable stop identifier assigned by [`GradientState`] to track identity across sorts.
    pub id: u32,
}

impl AlphaKey {
    /// Creates a new alpha stop, clamping `position` and `alpha` to `[0.0, 1.0]`.
    /// NaN values are sanitized to `0.0`.
    #[inline]
    pub fn new(position: f32, alpha: f32) -> Self {
        Self {
            position: sanitize_unit(position),
            alpha: sanitize_unit(alpha),
            id: 0,
        }
    }

    /// Creates a new alpha stop with an explicit stable `id`.
    #[inline]
    pub fn with_id(position: f32, alpha: f32, id: u32) -> Self {
        let mut key = Self::new(position, alpha);
        key.id = id;
        key
    }

    /// Creates an alpha stop from an 8-bit opacity value (`0..=255`).
    #[inline]
    pub fn from_u8(position: f32, alpha: u8) -> Self {
        Self::new(position, alpha as f32 / 255.0)
    }

    /// Converts this stop's opacity to a byte in `0..=255`.
    #[inline]
    pub fn to_u8(self) -> u8 {
        f32_to_u8_sat(self.alpha)
    }

    /// Returns a copy with `position` and `alpha` clamped/sanitized to `[0.0, 1.0]`.
    #[inline]
    pub fn sanitized(self) -> Self {
        Self::with_id(self.position, self.alpha, self.id)
    }
}

// ---------------------------------------------------------------------------
// Configuration & Layout
// ---------------------------------------------------------------------------

/// Visual and interaction configuration for [`draw_gradient_editor`] and
/// [`draw_gradient_editor_ex`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GradientEditorConfig {
    /// Explicit widget width in pixels (`<= 0.0` fills available content region width).
    pub width: f32,
    /// Height of the gradient ramp bar in pixels.
    pub bar_height: f32,
    /// Height of the upper color and lower alpha marker tracks in pixels.
    pub marker_height: f32,
    /// Half-width of each triangular stop marker in pixels.
    pub marker_half_width: f32,
    /// Checkerboard tile size in pixels for visualizing transparency.
    pub checker_size: f32,
    /// Number of vertical quads used to approximate smooth/linear gradients.
    pub preview_segments: usize,
    /// Position snap increment applied when holding Shift while dragging (`0.0` disables).
    pub snap_step: f32,
    /// Whether to display the lower alpha stop track.
    pub show_alpha_track: bool,
    /// Whether to display blend mode, color space, reverse, distribute, and add controls.
    pub show_controls: bool,
    /// Whether to display the selected-stop inspector row (position, color/alpha, hex, delete).
    pub show_inspector: bool,
    /// Whether to display the built-in preset buttons row.
    pub show_presets: bool,
    /// Whether to draw subtle vertical tick marks at midpoints between adjacent stops.
    pub show_midpoints: bool,
    /// Whether the user may add or delete stops interactively.
    pub allow_add_remove: bool,
    /// Minimum number of color stops retained by guarded delete operations.
    pub min_color_stops: usize,
    /// Minimum number of alpha stops retained by guarded delete operations.
    pub min_alpha_stops: usize,
    /// Whether double-clicking the gradient bar inserts a new sampled stop.
    pub double_click_to_add: bool,
    /// Whether single-clicking an empty region of the marker track inserts a stop.
    pub single_click_track_to_add: bool,
    /// Vertical drag distance (px) away from a track to delete a stop (`<= 0.0` disables).
    pub delete_drag_threshold_y: f32,
}

impl Default for GradientEditorConfig {
    fn default() -> Self {
        Self {
            width: 0.0,
            bar_height: DEFAULT_BAR_HEIGHT,
            marker_height: DEFAULT_MARKER_HEIGHT,
            marker_half_width: DEFAULT_MARKER_HALF_WIDTH,
            checker_size: DEFAULT_CHECKER_SIZE,
            preview_segments: DEFAULT_PREVIEW_SEGMENTS,
            snap_step: DEFAULT_SNAP_STEP,
            show_alpha_track: true,
            show_controls: true,
            show_inspector: true,
            show_presets: true,
            show_midpoints: false,
            allow_add_remove: true,
            min_color_stops: 1,
            min_alpha_stops: 1,
            double_click_to_add: true,
            single_click_track_to_add: false,
            delete_drag_threshold_y: DEFAULT_DELETE_DRAG_THRESHOLD_Y,
        }
    }
}

/// Precomputed screen-space rectangles for the gradient ramp and its marker tracks.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GradientLayout {
    /// Combined bounding rectangle covering the color track, bar, and optional alpha track.
    pub total_rect: Rect,
    /// Upper marker track where RGB [`ColorKey`] handles sit.
    pub color_track_rect: Rect,
    /// Central gradient preview bar rectangle.
    pub bar_rect: Rect,
    /// Lower marker track where [`AlphaKey`] handles sit (empty when hidden).
    pub alpha_track_rect: Rect,
}

impl GradientLayout {
    /// Computes track and bar rectangles from a top-left `origin`, `width`, and `config`.
    pub fn compute(origin: Vec2, width: f32, config: &GradientEditorConfig) -> Self {
        let w = width.max(1.0);
        let marker_h = config.marker_height.max(6.0);
        let bar_h = config.bar_height.max(6.0);
        let pad_x = config.marker_half_width.max(2.0);
        let inner_w = (w - pad_x * 2.0).max(1.0);

        let bar_min_x = origin.x + pad_x;
        let bar_max_x = bar_min_x + inner_w;

        let color_track_rect =
            Rect::from_coords(origin.x, origin.y, origin.x + w, origin.y + marker_h);
        let bar_rect =
            Rect::from_coords(bar_min_x, color_track_rect.max.y, bar_max_x, color_track_rect.max.y + bar_h);
        let alpha_track_rect = if config.show_alpha_track {
            Rect::from_coords(origin.x, bar_rect.max.y, origin.x + w, bar_rect.max.y + marker_h)
        } else {
            Rect::from_coords(origin.x, bar_rect.max.y, origin.x + w, bar_rect.max.y)
        };
        let total_rect = Rect::from_coords(
            origin.x,
            origin.y,
            origin.x + w,
            alpha_track_rect.max.y,
        );

        Self {
            total_rect,
            color_track_rect,
            bar_rect,
            alpha_track_rect,
        }
    }

    /// Maps a normalized ramp position in `[0.0, 1.0]` to an X coordinate inside `bar_rect`.
    #[inline]
    pub fn pos_to_x(&self, pos: f32) -> f32 {
        let t = sanitize_unit(pos);
        self.bar_rect.min.x + t * self.bar_rect.width()
    }

    /// Maps a screen-space X coordinate onto a clamped ramp position in `[0.0, 1.0]`.
    #[inline]
    pub fn x_to_pos(&self, x: f32) -> f32 {
        let w = self.bar_rect.width();
        if w <= POS_EPS || !x.is_finite() {
            return 0.0;
        }
        ((x - self.bar_rect.min.x) / w).clamp(0.0, 1.0)
    }

    /// Bounding rectangle for a color stop marker at normalized `pos`.
    #[inline]
    pub fn color_marker_rect(&self, pos: f32, half_w: f32) -> Rect {
        let hw = half_w.max(3.0);
        let cx = self.pos_to_x(pos);
        Rect::from_coords(
            cx - hw,
            self.color_track_rect.min.y,
            cx + hw,
            self.color_track_rect.max.y,
        )
    }

    /// Bounding rectangle for an alpha stop marker at normalized `pos`.
    #[inline]
    pub fn alpha_marker_rect(&self, pos: f32, half_w: f32) -> Rect {
        let hw = half_w.max(3.0);
        let cx = self.pos_to_x(pos);
        Rect::from_coords(
            cx - hw,
            self.alpha_track_rect.min.y,
            cx + hw,
            self.alpha_track_rect.max.y,
        )
    }

    /// Clockwise triangle vertices for the downward-pointing tip of a color stop marker.
    #[inline]
    pub fn color_marker_triangle(&self, pos: f32, half_w: f32) -> [Vec2; 3] {
        let hw = half_w.max(3.0);
        let cx = self.pos_to_x(pos);
        let top_y = self.color_track_rect.min.y;
        let tip_y = self.color_track_rect.max.y;
        let body_bottom = top_y + (tip_y - top_y) * 0.55;
        [
            Vec2::new(cx - hw, body_bottom),
            Vec2::new(cx + hw, body_bottom),
            Vec2::new(cx, tip_y),
        ]
    }

    /// Clockwise triangle vertices for the upward-pointing tip of an alpha stop marker.
    #[inline]
    pub fn alpha_marker_triangle(&self, pos: f32, half_w: f32) -> [Vec2; 3] {
        let hw = half_w.max(3.0);
        let cx = self.pos_to_x(pos);
        let tip_y = self.alpha_track_rect.min.y;
        let bot_y = self.alpha_track_rect.max.y;
        let body_top = bot_y - (bot_y - tip_y) * 0.55;
        [
            Vec2::new(cx, tip_y),
            Vec2::new(cx + hw, body_top),
            Vec2::new(cx - hw, body_top),
        ]
    }
}

// ---------------------------------------------------------------------------
// Pure math, color space, snapping, and formatting helpers
// ---------------------------------------------------------------------------

/// Clamps `v` to `[0.0, 1.0]`, replacing `NaN` with `0.0` and infinities with bounds.
#[inline]
pub fn sanitize_unit(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

/// Converts a normalized float in `[0.0, 1.0]` to a saturated `u8` in `0..=255`.
#[inline]
pub fn f32_to_u8_sat(v: f32) -> u8 {
    (sanitize_unit(v) * 255.0 + 0.5) as u8
}

/// Converts an `[r, g, b, a]` float array in `[0, 1]` to `[u8; 4]` RGBA bytes.
#[inline]
pub fn rgba_f32_to_u8(rgba: [f32; 4]) -> [u8; 4] {
    [
        f32_to_u8_sat(rgba[0]),
        f32_to_u8_sat(rgba[1]),
        f32_to_u8_sat(rgba[2]),
        f32_to_u8_sat(rgba[3]),
    ]
}

/// Packs an `[r, g, b, a]` float color in `[0, 1]` into Dear ImGui's `IM_COL32` format.
#[inline]
pub fn rgba_f32_to_col32(rgba: [f32; 4]) -> u32 {
    let [r, g, b, a] = rgba_f32_to_u8(rgba);
    im_col32(r, g, b, a)
}

/// Cubic Hermite smoothstep curve (`t² · (3 − 2t)`) on `[0.0, 1.0]`.
#[inline]
pub fn smoothstep(t: f32) -> f32 {
    let t = sanitize_unit(t);
    t * t * (3.0 - 2.0 * t)
}

/// Snaps `pos` to the nearest multiple of `step` and clamps to `[0.0, 1.0]`.
/// When `step <= 0.0` or non-finite, returns `sanitize_unit(pos)` unchanged.
#[inline]
pub fn snap_position(pos: f32, step: f32) -> f32 {
    let p = sanitize_unit(pos);
    if !step.is_finite() || step <= 0.0 {
        return p;
    }
    ((p / step).round() * step).clamp(0.0, 1.0)
}

/// Converts a single sRGB channel in `[0, 1]` to linear light (IEC 61966-2-1).
#[inline]
pub fn srgb_to_linear_channel(c: f32) -> f32 {
    let c = sanitize_unit(c);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a single linear light channel in `[0, 1]` to gamma-encoded sRGB (IEC 61966-2-1).
#[inline]
pub fn linear_to_srgb_channel(c: f32) -> f32 {
    let c = sanitize_unit(c);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Interpolates between two sRGB triples `a` and `b` using `t` in `[0, 1]` and `space`.
pub fn interpolate_rgb(a: [f32; 3], b: [f32; 3], t: f32, space: ColorSpaceMode) -> [f32; 3] {
    let t = sanitize_unit(t);
    if t <= 0.0 {
        return [sanitize_unit(a[0]), sanitize_unit(a[1]), sanitize_unit(a[2])];
    }
    if t >= 1.0 {
        return [sanitize_unit(b[0]), sanitize_unit(b[1]), sanitize_unit(b[2])];
    }

    match space {
        ColorSpaceMode::Srgb => [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
        .map(sanitize_unit),
        ColorSpaceMode::LinearRgb => {
            let lr = srgb_to_linear_channel(a[0])
                + (srgb_to_linear_channel(b[0]) - srgb_to_linear_channel(a[0])) * t;
            let lg = srgb_to_linear_channel(a[1])
                + (srgb_to_linear_channel(b[1]) - srgb_to_linear_channel(a[1])) * t;
            let lb = srgb_to_linear_channel(a[2])
                + (srgb_to_linear_channel(b[2]) - srgb_to_linear_channel(a[2])) * t;
            [
                linear_to_srgb_channel(lr),
                linear_to_srgb_channel(lg),
                linear_to_srgb_channel(lb),
            ]
        }
        ColorSpaceMode::Hsv => {
            let (mut ha, mut sa, va) = rgb_to_hsv(
                sanitize_unit(a[0]),
                sanitize_unit(a[1]),
                sanitize_unit(a[2]),
            );
            let (mut hb, mut sb, vb) = rgb_to_hsv(
                sanitize_unit(b[0]),
                sanitize_unit(b[1]),
                sanitize_unit(b[2]),
            );

            // Preserve the chromatic endpoint's hue when the other endpoint is gray/black.
            // Pure black (v == 0) also has undefined saturation, so inherit it to avoid
            // desaturating ramps that fade to or from black.
            let a_achromatic = sa <= ACHROMATIC_EPS || va <= ACHROMATIC_EPS;
            let b_achromatic = sb <= ACHROMATIC_EPS || vb <= ACHROMATIC_EPS;
            if a_achromatic && !b_achromatic {
                ha = hb;
                if va <= ACHROMATIC_EPS {
                    sa = sb;
                }
            } else if b_achromatic && !a_achromatic {
                hb = ha;
                if vb <= ACHROMATIC_EPS {
                    sb = sa;
                }
            }

            let mut dh = hb - ha;
            if dh > 0.5 {
                dh -= 1.0;
            } else if dh < -0.5 {
                dh += 1.0;
            }
            let h = (ha + dh * t).rem_euclid(1.0);
            let s = (sa + (sb - sa) * t).clamp(0.0, 1.0);
            let v = (va + (vb - va) * t).clamp(0.0, 1.0);
            let (r, g, b) = hsv_to_rgb(h, s, v);
            [sanitize_unit(r), sanitize_unit(g), sanitize_unit(b)]
        }
    }
}

/// Computes a high-contrast outline color (black or white) for a swatch background.
#[inline]
pub fn contrast_outline_color(rgb: [f32; 3]) -> u32 {
    let luma = 0.2126 * srgb_to_linear_channel(rgb[0])
        + 0.7152 * srgb_to_linear_channel(rgb[1])
        + 0.0722 * srgb_to_linear_channel(rgb[2]);
    if luma > 0.42 {
        IM_COL32_BLACK
    } else {
        IM_COL32_WHITE
    }
}

/// Formats an RGB `[0, 1]` color as uppercase `#RRGGBB` into a fixed stack buffer.
pub fn format_hex_rgb(rgb: [f32; 3], out: &mut StackFmt<16>) {
    let r = f32_to_u8_sat(rgb[0]);
    let g = f32_to_u8_sat(rgb[1]);
    let b = f32_to_u8_sat(rgb[2]);
    out.clear();
    let _ = write!(out, "#{r:02X}{g:02X}{b:02X}");
}

/// Formats an RGBA `[0, 1]` color as uppercase `#RRGGBBAA` into a fixed stack buffer.
pub fn format_hex_rgba(rgba: [f32; 4], out: &mut StackFmt<16>) {
    let [r, g, b, a] = rgba_f32_to_u8(rgba);
    out.clear();
    let _ = write!(out, "#{r:02X}{g:02X}{b:02X}{a:02X}");
}

/// Parses `#RGB`, `#RRGGBB`, `RGB`, or `RRGGBB` hex strings into sRGB `[0, 1]`.
pub fn parse_hex_rgb(s: &str) -> Option<[f32; 3]> {
    let trimmed = s.trim();
    let hex = trimmed.strip_prefix('#').unwrap_or(trimmed);
    const INV: f32 = 1.0 / 255.0;
    match hex.len() {
        3 => {
            let mut chars = hex.bytes();
            let r = hex_nibble(chars.next()?)?;
            let g = hex_nibble(chars.next()?)?;
            let b = hex_nibble(chars.next()?)?;
            Some([
                ((r << 4) | r) as f32 * INV,
                ((g << 4) | g) as f32 * INV,
                ((b << 4) | b) as f32 * INV,
            ])
        }
        6 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            Some([r as f32 * INV, g as f32 * INV, b as f32 * INV])
        }
        _ => None,
    }
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// GradientState
// ---------------------------------------------------------------------------

/// Complete mutable state for an interactive multi-stop gradient ramp editor.
///
/// Color and alpha stops are stored independently and kept sorted by
/// `position` after every mutating operation. Each stop receives a unique
/// internal `id` so dragging and selection stay locked onto the same handle
/// even when stops cross over one another during sorting.
#[derive(Clone, Debug, PartialEq)]
pub struct GradientState {
    /// Sorted RGB color stops along `[0.0, 1.0]`.
    pub color_keys: Vec<ColorKey>,
    /// Sorted opacity stops along `[0.0, 1.0]`.
    pub alpha_keys: Vec<AlphaKey>,
    /// Curve applied between adjacent stops.
    pub blend_mode: GradientBlendMode,
    /// Color space used when interpolating RGB stops.
    pub color_space: ColorSpaceMode,
    /// Currently selected stop (color or alpha).
    pub selection: StopSelection,
    /// Active drag operation, if any.
    pub drag: GradientDragKind,
    /// `true` while dragging a stop far enough off-track to delete it on release.
    pub drag_pending_delete: bool,
    /// Default widget label/ID used by [`draw_gradient_editor`].
    pub label: String,
    /// Default visual and interaction configuration used by [`draw_gradient_editor`].
    pub config: GradientEditorConfig,
    next_id: u32,
    revision: u64,
}

impl Default for GradientState {
    fn default() -> Self {
        Self::new()
    }
}

impl GradientState {
    /// Creates a default black-to-white opaque linear gradient.
    pub fn new() -> Self {
        Self::preset_grayscale()
    }

    /// Creates a gradient initialized from a built-in [`GradientPreset`].
    pub fn from_preset(preset: GradientPreset) -> Self {
        match preset {
            GradientPreset::Fire => Self::preset_fire(),
            GradientPreset::Sunset => Self::preset_sunset(),
            GradientPreset::Ocean => Self::preset_ocean(),
            GradientPreset::Neon => Self::preset_neon(),
            GradientPreset::Grayscale => Self::preset_grayscale(),
        }
    }

    /// Creates a simple two-stop RGBA gradient from `start` (`t = 0`) to `end` (`t = 1`).
    pub fn two_color(start: [f32; 4], end: [f32; 4]) -> Self {
        let color_keys = vec![
            ColorKey::new(0.0, [start[0], start[1], start[2]]),
            ColorKey::new(1.0, [end[0], end[1], end[2]]),
        ];
        let alpha_keys = vec![AlphaKey::new(0.0, start[3]), AlphaKey::new(1.0, end[3])];
        Self::from_keys(color_keys, alpha_keys)
    }

    /// Constructs a state from arbitrary (possibly unsorted) color and alpha keys.
    ///
    /// Every stop is sanitized to `[0.0, 1.0]`, assigned a fresh unique ID, and sorted.
    pub fn from_keys(color_keys: Vec<ColorKey>, alpha_keys: Vec<AlphaKey>) -> Self {
        let mut state = Self {
            color_keys: Vec::with_capacity(color_keys.len()),
            alpha_keys: Vec::with_capacity(alpha_keys.len()),
            blend_mode: GradientBlendMode::Linear,
            color_space: ColorSpaceMode::Srgb,
            selection: StopSelection::None,
            drag: GradientDragKind::None,
            drag_pending_delete: false,
            label: String::from("Gradient"),
            config: GradientEditorConfig::default(),
            next_id: 1,
            revision: 1,
        };
        for k in color_keys {
            let id = state.alloc_id();
            state.color_keys.push(ColorKey::with_id(k.position, k.color, id));
        }
        for k in alpha_keys {
            let id = state.alloc_id();
            state.alpha_keys.push(AlphaKey::with_id(k.position, k.alpha, id));
        }
        state.sort_stops_internal();
        state
    }

    /// Fire preset: black → dark red → orange → bright yellow → white.
    pub fn preset_fire() -> Self {
        Self::from_keys(
            vec![
                ColorKey::from_hex(0.00, 0x0B0504),
                ColorKey::from_hex(0.28, 0x8F1108),
                ColorKey::from_hex(0.58, 0xE85D04),
                ColorKey::from_hex(0.84, 0xFFBA08),
                ColorKey::from_hex(1.00, 0xFFFBE6),
            ],
            vec![AlphaKey::new(0.0, 1.0), AlphaKey::new(1.0, 1.0)],
        )
    }

    /// Sunset preset: deep indigo → violet-magenta → coral → warm gold.
    pub fn preset_sunset() -> Self {
        Self::from_keys(
            vec![
                ColorKey::from_hex(0.00, 0x1B1464),
                ColorKey::from_hex(0.32, 0x8E24AA),
                ColorKey::from_hex(0.62, 0xEC407A),
                ColorKey::from_hex(0.82, 0xFF7043),
                ColorKey::from_hex(1.00, 0xFFD54F),
            ],
            vec![AlphaKey::new(0.0, 1.0), AlphaKey::new(1.0, 1.0)],
        )
    }

    /// Ocean preset: abyssal navy → deep teal → cerulean → seafoam white.
    pub fn preset_ocean() -> Self {
        Self::from_keys(
            vec![
                ColorKey::from_hex(0.00, 0x03045E),
                ColorKey::from_hex(0.30, 0x0077B6),
                ColorKey::from_hex(0.62, 0x00B4D8),
                ColorKey::from_hex(0.85, 0x90E0EF),
                ColorKey::from_hex(1.00, 0xCAF0F8),
            ],
            vec![AlphaKey::new(0.0, 1.0), AlphaKey::new(1.0, 1.0)],
        )
    }

    /// Neon preset: electric violet → hot pink → bright cyan → electric lime.
    pub fn preset_neon() -> Self {
        Self::from_keys(
            vec![
                ColorKey::from_hex(0.00, 0x7209B7),
                ColorKey::from_hex(0.34, 0xF72585),
                ColorKey::from_hex(0.68, 0x00F5D4),
                ColorKey::from_hex(1.00, 0xB5FF00),
            ],
            vec![AlphaKey::new(0.0, 1.0), AlphaKey::new(1.0, 1.0)],
        )
    }

    /// Grayscale preset: pure black to pure white, fully opaque.
    pub fn preset_grayscale() -> Self {
        Self::from_keys(
            vec![
                ColorKey::new(0.0, [0.0, 0.0, 0.0]),
                ColorKey::new(1.0, [1.0, 1.0, 1.0]),
            ],
            vec![AlphaKey::new(0.0, 1.0), AlphaKey::new(1.0, 1.0)],
        )
    }

    /// Replaces the stops with `preset` while keeping widget configuration and label.
    pub fn apply_preset(&mut self, preset: GradientPreset) {
        let p = Self::from_preset(preset);
        self.color_keys.clear();
        self.alpha_keys.clear();
        for k in p.color_keys {
            let id = self.alloc_id();
            self.color_keys.push(ColorKey::with_id(k.position, k.color, id));
        }
        for k in p.alpha_keys {
            let id = self.alloc_id();
            self.alpha_keys.push(AlphaKey::with_id(k.position, k.alpha, id));
        }
        self.selection = StopSelection::None;
        self.drag = GradientDragKind::None;
        self.drag_pending_delete = false;
        self.sort_stops_internal();
        self.bump_revision();
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    #[inline]
    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    #[inline]
    fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    fn sort_stops_internal(&mut self) {
        for k in &mut self.color_keys {
            k.position = sanitize_unit(k.position);
            k.color = [
                sanitize_unit(k.color[0]),
                sanitize_unit(k.color[1]),
                sanitize_unit(k.color[2]),
            ];
        }
        for k in &mut self.alpha_keys {
            k.position = sanitize_unit(k.position);
            k.alpha = sanitize_unit(k.alpha);
        }
        self.color_keys
            .sort_by(|a, b| a.position.total_cmp(&b.position));
        self.alpha_keys
            .sort_by(|a, b| a.position.total_cmp(&b.position));
    }

    /// Monotonically increasing counter incremented on every stop/mode mutation.
    /// Useful for invalidating cached GPU LUT textures.
    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns `true` if both `color_keys` and `alpha_keys` are sorted ascending.
    pub fn is_sorted(&self) -> bool {
        let colors_ok = self
            .color_keys
            .windows(2)
            .all(|w| w[0].position <= w[1].position);
        let alphas_ok = self
            .alpha_keys
            .windows(2)
            .all(|w| w[0].position <= w[1].position);
        colors_ok && alphas_ok
    }

    /// Sorts both color and alpha stops by position while preserving the selected stop's identity.
    pub fn sort_stops(&mut self) {
        let sel_id = match self.selection {
            StopSelection::Color(i) => self.color_keys.get(i).map(|k| (true, k.id)),
            StopSelection::Alpha(i) => self.alpha_keys.get(i).map(|k| (false, k.id)),
            StopSelection::None => None,
        };
        let was_sorted = self.is_sorted();
        self.sort_stops_internal();
        self.selection = match sel_id {
            Some((true, id)) => self
                .color_index_by_id(id)
                .map_or(StopSelection::None, StopSelection::Color),
            Some((false, id)) => self
                .alpha_index_by_id(id)
                .map_or(StopSelection::None, StopSelection::Alpha),
            None => StopSelection::None,
        };
        if !was_sorted {
            self.bump_revision();
        }
    }

    /// Looks up the current sorted index of a color stop by its stable `id`.
    #[inline]
    pub fn color_index_by_id(&self, id: u32) -> Option<usize> {
        self.color_keys.iter().position(|k| k.id == id)
    }

    /// Looks up the current sorted index of an alpha stop by its stable `id`.
    #[inline]
    pub fn alpha_index_by_id(&self, id: u32) -> Option<usize> {
        self.alpha_keys.iter().position(|k| k.id == id)
    }

    // -----------------------------------------------------------------------
    // Selection accessors
    // -----------------------------------------------------------------------

    #[inline]
    pub fn clear_selection(&mut self) {
        self.selection = StopSelection::None;
    }

    #[inline]
    pub fn selected_color_key(&self) -> Option<&ColorKey> {
        self.selection
            .color_index()
            .and_then(|i| self.color_keys.get(i))
    }

    #[inline]
    pub fn selected_color_key_mut(&mut self) -> Option<&mut ColorKey> {
        let idx = self.selection.color_index()?;
        self.color_keys.get_mut(idx)
    }

    #[inline]
    pub fn selected_alpha_key(&self) -> Option<&AlphaKey> {
        self.selection
            .alpha_index()
            .and_then(|i| self.alpha_keys.get(i))
    }

    #[inline]
    pub fn selected_alpha_key_mut(&mut self) -> Option<&mut AlphaKey> {
        let idx = self.selection.alpha_index()?;
        self.alpha_keys.get_mut(idx)
    }

    /// Advances selection to the next stop (cycles through color stops, then alpha stops).
    pub fn select_next_stop(&mut self) {
        let c_len = self.color_keys.len();
        let a_len = self.alpha_keys.len();
        if c_len == 0 && a_len == 0 {
            self.selection = StopSelection::None;
            return;
        }
        self.selection = match self.selection {
            StopSelection::None => {
                if c_len > 0 {
                    StopSelection::Color(0)
                } else {
                    StopSelection::Alpha(0)
                }
            }
            StopSelection::Color(i) => {
                if i + 1 < c_len {
                    StopSelection::Color(i + 1)
                } else if a_len > 0 {
                    StopSelection::Alpha(0)
                } else {
                    StopSelection::Color(0)
                }
            }
            StopSelection::Alpha(i) => {
                if i + 1 < a_len {
                    StopSelection::Alpha(i + 1)
                } else if c_len > 0 {
                    StopSelection::Color(0)
                } else {
                    StopSelection::Alpha(0)
                }
            }
        };
    }

    /// Moves selection to the previous stop (cycles backward through alpha and color stops).
    pub fn select_prev_stop(&mut self) {
        let c_len = self.color_keys.len();
        let a_len = self.alpha_keys.len();
        if c_len == 0 && a_len == 0 {
            self.selection = StopSelection::None;
            return;
        }
        self.selection = match self.selection {
            StopSelection::None => {
                if c_len > 0 {
                    StopSelection::Color(c_len - 1)
                } else {
                    StopSelection::Alpha(a_len - 1)
                }
            }
            StopSelection::Color(i) => {
                if i > 0 {
                    StopSelection::Color(i - 1)
                } else if a_len > 0 {
                    StopSelection::Alpha(a_len - 1)
                } else {
                    StopSelection::Color(c_len - 1)
                }
            }
            StopSelection::Alpha(i) => {
                if i > 0 {
                    StopSelection::Alpha(i - 1)
                } else if c_len > 0 {
                    StopSelection::Color(c_len - 1)
                } else {
                    StopSelection::Alpha(a_len - 1)
                }
            }
        };
    }

    // -----------------------------------------------------------------------
    // Mode setters
    // -----------------------------------------------------------------------

    /// Changes the interpolation blend mode and bumps `revision` if it changed.
    pub fn set_blend_mode(&mut self, mode: GradientBlendMode) -> bool {
        if self.blend_mode != mode {
            self.blend_mode = mode;
            self.bump_revision();
            true
        } else {
            false
        }
    }

    /// Changes the RGB interpolation color space and bumps `revision` if it changed.
    pub fn set_color_space(&mut self, space: ColorSpaceMode) -> bool {
        if self.color_space != space {
            self.color_space = space;
            self.bump_revision();
            true
        } else {
            false
        }
    }

    // -----------------------------------------------------------------------
    // Add / move / edit / delete stop operations
    // -----------------------------------------------------------------------

    /// Inserts a new RGB color stop, re-sorts, selects it, and returns its sorted index.
    pub fn add_color_key(&mut self, position: f32, color: [f32; 3]) -> usize {
        let id = self.alloc_id();
        self.color_keys.push(ColorKey::with_id(position, color, id));
        self.sort_stops_internal();
        let idx = self.color_index_by_id(id).unwrap_or(0);
        self.selection = StopSelection::Color(idx);
        self.bump_revision();
        idx
    }

    /// Inserts a new alpha stop, re-sorts, selects it, and returns its sorted index.
    pub fn add_alpha_key(&mut self, position: f32, alpha: f32) -> usize {
        let id = self.alloc_id();
        self.alpha_keys.push(AlphaKey::with_id(position, alpha, id));
        self.sort_stops_internal();
        let idx = self.alpha_index_by_id(id).unwrap_or(0);
        self.selection = StopSelection::Alpha(idx);
        self.bump_revision();
        idx
    }

    /// Inserts a new color stop at `position` initialized with the ramp's current color there.
    pub fn add_color_key_sampled(&mut self, position: f32) -> usize {
        let pos = sanitize_unit(position);
        let col = self.sample_rgb(pos);
        self.add_color_key(pos, col)
    }

    /// Inserts a new alpha stop at `position` initialized with the ramp's current alpha there.
    pub fn add_alpha_key_sampled(&mut self, position: f32) -> usize {
        let pos = sanitize_unit(position);
        let a = self.sample_alpha(pos);
        self.add_alpha_key(pos, a)
    }

    /// Moves color stop `idx` to `new_position`, re-sorts, and returns its new sorted index.
    ///
    /// Preserves selection identity if the moved stop was selected.
    pub fn move_color_key(&mut self, idx: usize, new_position: f32) -> Option<usize> {
        let key = self.color_keys.get_mut(idx)?;
        let target = sanitize_unit(new_position);
        let moved_id = key.id;
        let changed = (key.position - target).abs() > 0.0;
        key.position = target;
        let was_selected = self.selection == StopSelection::Color(idx);
        self.sort_stops();
        let new_idx = self.color_index_by_id(moved_id)?;
        if was_selected {
            self.selection = StopSelection::Color(new_idx);
        }
        if changed {
            self.bump_revision();
        }
        Some(new_idx)
    }

    /// Moves alpha stop `idx` to `new_position`, re-sorts, and returns its new sorted index.
    ///
    /// Preserves selection identity if the moved stop was selected.
    pub fn move_alpha_key(&mut self, idx: usize, new_position: f32) -> Option<usize> {
        let key = self.alpha_keys.get_mut(idx)?;
        let target = sanitize_unit(new_position);
        let moved_id = key.id;
        let changed = (key.position - target).abs() > 0.0;
        key.position = target;
        let was_selected = self.selection == StopSelection::Alpha(idx);
        self.sort_stops();
        let new_idx = self.alpha_index_by_id(moved_id)?;
        if was_selected {
            self.selection = StopSelection::Alpha(new_idx);
        }
        if changed {
            self.bump_revision();
        }
        Some(new_idx)
    }

    /// Updates the RGB color of stop `idx`. Returns `true` if the value changed.
    pub fn set_color_key_color(&mut self, idx: usize, color: [f32; 3]) -> bool {
        let Some(key) = self.color_keys.get_mut(idx) else {
            return false;
        };
        let sanitized = [
            sanitize_unit(color[0]),
            sanitize_unit(color[1]),
            sanitize_unit(color[2]),
        ];
        if key.color != sanitized {
            key.color = sanitized;
            self.bump_revision();
            true
        } else {
            false
        }
    }

    /// Updates the opacity of alpha stop `idx`. Returns `true` if the value changed.
    pub fn set_alpha_key_alpha(&mut self, idx: usize, alpha: f32) -> bool {
        let Some(key) = self.alpha_keys.get_mut(idx) else {
            return false;
        };
        let sanitized = sanitize_unit(alpha);
        if key.alpha != sanitized {
            key.alpha = sanitized;
            self.bump_revision();
            true
        } else {
            false
        }
    }

    /// Deletes color stop `idx` if doing so keeps at least `self.config.min_color_stops`.
    pub fn delete_color_key(&mut self, idx: usize) -> Option<ColorKey> {
        if self.color_keys.len() <= self.config.min_color_stops {
            return None;
        }
        self.remove_color_key_unchecked(idx)
    }

    /// Deletes alpha stop `idx` if doing so keeps at least `self.config.min_alpha_stops`.
    pub fn delete_alpha_key(&mut self, idx: usize) -> Option<AlphaKey> {
        if self.alpha_keys.len() <= self.config.min_alpha_stops {
            return None;
        }
        self.remove_alpha_key_unchecked(idx)
    }

    /// Removes color stop `idx` without enforcing `min_color_stops`.
    pub fn remove_color_key_unchecked(&mut self, idx: usize) -> Option<ColorKey> {
        if idx >= self.color_keys.len() {
            return None;
        }
        let removed = self.color_keys.remove(idx);
        if self.drag == GradientDragKind::ColorStop(removed.id) {
            self.drag = GradientDragKind::None;
            self.drag_pending_delete = false;
        }
        self.selection = match self.selection {
            StopSelection::Color(sel) if sel == idx => {
                if self.color_keys.is_empty() {
                    StopSelection::None
                } else {
                    StopSelection::Color(sel.min(self.color_keys.len() - 1))
                }
            }
            StopSelection::Color(sel) if sel > idx => StopSelection::Color(sel - 1),
            other => other,
        };
        self.bump_revision();
        Some(removed)
    }

    /// Removes alpha stop `idx` without enforcing `min_alpha_stops`.
    pub fn remove_alpha_key_unchecked(&mut self, idx: usize) -> Option<AlphaKey> {
        if idx >= self.alpha_keys.len() {
            return None;
        }
        let removed = self.alpha_keys.remove(idx);
        if self.drag == GradientDragKind::AlphaStop(removed.id) {
            self.drag = GradientDragKind::None;
            self.drag_pending_delete = false;
        }
        self.selection = match self.selection {
            StopSelection::Alpha(sel) if sel == idx => {
                if self.alpha_keys.is_empty() {
                    StopSelection::None
                } else {
                    StopSelection::Alpha(sel.min(self.alpha_keys.len() - 1))
                }
            }
            StopSelection::Alpha(sel) if sel > idx => StopSelection::Alpha(sel - 1),
            other => other,
        };
        self.bump_revision();
        Some(removed)
    }

    /// Deletes the currently selected stop (respecting minimum stop guards).
    pub fn delete_selected(&mut self) -> bool {
        match self.selection {
            StopSelection::Color(i) => self.delete_color_key(i).is_some(),
            StopSelection::Alpha(i) => self.delete_alpha_key(i).is_some(),
            StopSelection::None => false,
        }
    }

    /// Duplicates the currently selected stop shifted by `offset` (wraps back if > 1.0).
    pub fn duplicate_selected(&mut self, offset: f32) -> bool {
        match self.selection {
            StopSelection::Color(i) => {
                let Some(k) = self.color_keys.get(i).copied() else {
                    return false;
                };
                let mut np = k.position + offset;
                if np > 1.0 {
                    np = (k.position - offset).max(0.0);
                }
                self.add_color_key(np, k.color);
                true
            }
            StopSelection::Alpha(i) => {
                let Some(k) = self.alpha_keys.get(i).copied() else {
                    return false;
                };
                let mut np = k.position + offset;
                if np > 1.0 {
                    np = (k.position - offset).max(0.0);
                }
                self.add_alpha_key(np, k.alpha);
                true
            }
            StopSelection::None => false,
        }
    }

    /// Mirrors every stop position (`p → 1.0 − p`), re-sorts, and preserves selection identity.
    pub fn reverse(&mut self) {
        let sel_id = match self.selection {
            StopSelection::Color(i) => self.color_keys.get(i).map(|k| (true, k.id)),
            StopSelection::Alpha(i) => self.alpha_keys.get(i).map(|k| (false, k.id)),
            StopSelection::None => None,
        };
        for k in &mut self.color_keys {
            k.position = sanitize_unit(1.0 - k.position);
        }
        for k in &mut self.alpha_keys {
            k.position = sanitize_unit(1.0 - k.position);
        }
        self.sort_stops_internal();
        self.selection = match sel_id {
            Some((true, id)) => self
                .color_index_by_id(id)
                .map_or(StopSelection::None, StopSelection::Color),
            Some((false, id)) => self
                .alpha_index_by_id(id)
                .map_or(StopSelection::None, StopSelection::Alpha),
            None => StopSelection::None,
        };
        self.bump_revision();
    }

    /// Spaces all color stops and all alpha stops evenly across `[0.0, 1.0]`.
    pub fn distribute_evenly(&mut self) {
        let mut changed = false;
        let c_len = self.color_keys.len();
        if c_len == 1 {
            if self.color_keys[0].position != 0.5 {
                self.color_keys[0].position = 0.5;
                changed = true;
            }
        } else if c_len >= 2 {
            let denom = (c_len - 1) as f32;
            for (i, k) in self.color_keys.iter_mut().enumerate() {
                let p = i as f32 / denom;
                if (k.position - p).abs() > POS_EPS {
                    k.position = p;
                    changed = true;
                }
            }
        }

        let a_len = self.alpha_keys.len();
        if a_len == 1 {
            if self.alpha_keys[0].position != 0.5 {
                self.alpha_keys[0].position = 0.5;
                changed = true;
            }
        } else if a_len >= 2 {
            let denom = (a_len - 1) as f32;
            for (i, k) in self.alpha_keys.iter_mut().enumerate() {
                let p = i as f32 / denom;
                if (k.position - p).abs() > POS_EPS {
                    k.position = p;
                    changed = true;
                }
            }
        }

        if changed {
            self.bump_revision();
        }
    }

    // -----------------------------------------------------------------------
    // Sampling & LUT baking
    // -----------------------------------------------------------------------

    /// Evaluates the RGB color track at normalized parameter `t` in `[0.0, 1.0]`.
    ///
    /// Returns `[0.0, 0.0, 0.0]` when `color_keys` is empty.
    pub fn sample_rgb(&self, t: f32) -> [f32; 3] {
        let t = sanitize_unit(t);
        let keys = &self.color_keys;
        if keys.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        if keys.len() == 1 || t <= keys[0].position {
            return keys[0].color;
        }
        let last = keys.len() - 1;
        if t >= keys[last].position {
            return keys[last].color;
        }

        // Find the bracketing pair keys[i] <= t <= keys[i + 1].
        let mut i = 0;
        while i < last {
            let a = keys[i];
            let b = keys[i + 1];
            if t <= b.position {
                let span = b.position - a.position;
                if span <= POS_EPS {
                    // Exact coincident stops represent a hard step edge.
                    return if t < b.position { a.color } else { b.color };
                }
                let local_t = (t - a.position) / span;
                let shaped = self.blend_mode.apply(local_t);
                return interpolate_rgb(a.color, b.color, shaped, self.color_space);
            }
            i += 1;
        }
        keys[last].color
    }

    /// Evaluates the opacity track at normalized parameter `t` in `[0.0, 1.0]`.
    ///
    /// Returns `1.0` when `alpha_keys` is empty.
    pub fn sample_alpha(&self, t: f32) -> f32 {
        let t = sanitize_unit(t);
        let keys = &self.alpha_keys;
        if keys.is_empty() {
            return 1.0;
        }
        if keys.len() == 1 || t <= keys[0].position {
            return keys[0].alpha;
        }
        let last = keys.len() - 1;
        if t >= keys[last].position {
            return keys[last].alpha;
        }

        let mut i = 0;
        while i < last {
            let a = keys[i];
            let b = keys[i + 1];
            if t <= b.position {
                let span = b.position - a.position;
                if span <= POS_EPS {
                    return if t < b.position { a.alpha } else { b.alpha };
                }
                let local_t = (t - a.position) / span;
                let shaped = self.blend_mode.apply(local_t);
                return sanitize_unit(a.alpha + (b.alpha - a.alpha) * shaped);
            }
            i += 1;
        }
        keys[last].alpha
    }

    /// Evaluates the full RGBA color `[r, g, b, a]` at normalized parameter `t` in `[0.0, 1.0]`.
    #[inline]
    pub fn sample(&self, t: f32) -> [f32; 4] {
        let [r, g, b] = self.sample_rgb(t);
        let a = if self.color_keys.is_empty() && self.alpha_keys.is_empty() {
            0.0
        } else {
            self.sample_alpha(t)
        };
        [r, g, b, a]
    }

    /// Evaluates the gradient at `t` and packs the result as `IM_COL32` (`u32`).
    #[inline]
    pub fn sample_col32(&self, t: f32) -> u32 {
        rgba_f32_to_col32(self.sample(t))
    }

    /// Evaluates the gradient at `t` and returns quantized `[r, g, b, a]` bytes.
    #[inline]
    pub fn sample_rgba8(&self, t: f32) -> [u8; 4] {
        rgba_f32_to_u8(self.sample(t))
    }

    /// Fills `out` with evenly spaced RGBA float samples spanning `[0.0, 1.0]`.
    pub fn sample_into_slice(&self, out: &mut [[f32; 4]]) {
        let len = out.len();
        if len == 0 {
            return;
        }
        if len == 1 {
            out[0] = self.sample(0.0);
            return;
        }
        let inv = 1.0 / (len - 1) as f32;
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.sample(i as f32 * inv);
        }
    }

    /// Bakes the gradient into a tightly packed RGBA8 byte buffer of length `width * 4`.
    pub fn bake_rgba8_lut(&self, width: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(width.saturating_mul(4));
        self.bake_rgba8_lut_into(width, &mut out);
        out
    }

    /// Bakes the gradient into `out` (cleared and reused to avoid repeated allocations).
    pub fn bake_rgba8_lut_into(&self, width: usize, out: &mut Vec<u8>) {
        out.clear();
        if width == 0 {
            return;
        }
        out.reserve(width.saturating_mul(4));
        if width == 1 {
            let px = self.sample_rgba8(0.0);
            out.extend_from_slice(&px);
            return;
        }
        let inv = 1.0 / (width - 1) as f32;
        for i in 0..width {
            let px = self.sample_rgba8(i as f32 * inv);
            out.extend_from_slice(&px);
        }
    }

    /// Bakes the gradient into a fixed-size 256-texel RGBA8 lookup table (`1024` bytes).
    pub fn bake_rgba8_lut_256(&self) -> [u8; DEFAULT_LUT_SIZE * 4] {
        let mut lut = [0u8; DEFAULT_LUT_SIZE * 4];
        let inv = 1.0 / (DEFAULT_LUT_SIZE - 1) as f32;
        for i in 0..DEFAULT_LUT_SIZE {
            let px = self.sample_rgba8(i as f32 * inv);
            let base = i * 4;
            lut[base] = px[0];
            lut[base + 1] = px[1];
            lut[base + 2] = px[2];
            lut[base + 3] = px[3];
        }
        lut
    }

    /// Bakes the gradient into a `Vec<u32>` of packed `IM_COL32` texels.
    pub fn bake_col32_lut(&self, width: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(width);
        if width == 0 {
            return out;
        }
        if width == 1 {
            out.push(self.sample_col32(0.0));
            return out;
        }
        let inv = 1.0 / (width - 1) as f32;
        for i in 0..width {
            out.push(self.sample_col32(i as f32 * inv));
        }
        out
    }

    // -----------------------------------------------------------------------
    // Queries & hit-testing
    // -----------------------------------------------------------------------

    /// Returns `true` if any alpha stop has opacity `< 0.999`.
    #[inline]
    pub fn has_transparency(&self) -> bool {
        self.alpha_keys.iter().any(|k| k.alpha < 0.999)
    }

    /// Returns `true` if all color stops match within `1e-4` and all alpha stops match within `1e-4`.
    pub fn is_uniform(&self) -> bool {
        let colors_flat = match self.color_keys.first() {
            None => true,
            Some(first) => self.color_keys.iter().all(|k| {
                (k.color[0] - first.color[0]).abs() < 1e-4
                    && (k.color[1] - first.color[1]).abs() < 1e-4
                    && (k.color[2] - first.color[2]).abs() < 1e-4
            }),
        };
        let alphas_flat = match self.alpha_keys.first() {
            None => true,
            Some(first) => self
                .alpha_keys
                .iter()
                .all(|k| (k.alpha - first.alpha).abs() < 1e-4),
        };
        colors_flat && alphas_flat
    }

    /// Computes the arithmetic mean RGBA color across `samples` evenly spaced evaluations.
    pub fn average_color(&self, samples: usize) -> [f32; 4] {
        let n = samples.max(1);
        let mut sum = [0.0_f64; 4];
        if n == 1 {
            return self.sample(0.5);
        }
        let inv = 1.0 / (n - 1) as f32;
        for i in 0..n {
            let s = self.sample(i as f32 * inv);
            sum[0] += s[0] as f64;
            sum[1] += s[1] as f64;
            sum[2] += s[2] as f64;
            sum[3] += s[3] as f64;
        }
        let d = n as f64;
        [
            (sum[0] / d) as f32,
            (sum[1] / d) as f32,
            (sum[2] / d) as f32,
            (sum[3] / d) as f32,
        ]
    }

    /// Computes the largest single-channel step between consecutive samples (useful for continuity checks).
    pub fn estimate_max_channel_delta(&self, samples: usize) -> f32 {
        let n = samples.max(2);
        let inv = 1.0 / (n - 1) as f32;
        let mut prev = self.sample(0.0);
        let mut max_delta = 0.0_f32;
        for i in 1..n {
            let cur = self.sample(i as f32 * inv);
            for ch in 0..4 {
                let d = (cur[ch] - prev[ch]).abs();
                if d > max_delta {
                    max_delta = d;
                }
            }
            prev = cur;
        }
        max_delta
    }

    /// Finds the closest color stop whose position is within `tolerance` of `t`.
    pub fn find_color_key_near(&self, t: f32, tolerance: f32) -> Option<usize> {
        let t = sanitize_unit(t);
        let mut best: Option<(usize, f32)> = None;
        for (i, k) in self.color_keys.iter().enumerate() {
            let d = (k.position - t).abs();
            if d <= tolerance && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best.map(|(i, _)| i)
    }

    /// Finds the closest alpha stop whose position is within `tolerance` of `t`.
    pub fn find_alpha_key_near(&self, t: f32, tolerance: f32) -> Option<usize> {
        let t = sanitize_unit(t);
        let mut best: Option<(usize, f32)> = None;
        for (i, k) in self.alpha_keys.iter().enumerate() {
            let d = (k.position - t).abs();
            if d <= tolerance && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best.map(|(i, _)| i)
    }

    /// Hit-tests all color stop markers in `layout`, returning the closest match to `point`.
    pub fn hit_test_color_marker(
        &self,
        layout: &GradientLayout,
        point: Vec2,
        half_w: f32,
    ) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (i, k) in self.color_keys.iter().enumerate() {
            let r = layout.color_marker_rect(k.position, half_w);
            if r.contains(point) {
                let dx = (point.x - r.center().x).abs();
                if best.is_none_or(|(_, bd)| dx < bd) {
                    best = Some((i, dx));
                }
            }
        }
        best.map(|(i, _)| i)
    }

    /// Hit-tests all alpha stop markers in `layout`, returning the closest match to `point`.
    pub fn hit_test_alpha_marker(
        &self,
        layout: &GradientLayout,
        point: Vec2,
        half_w: f32,
    ) -> Option<usize> {
        if layout.alpha_track_rect.is_empty() {
            return None;
        }
        let mut best: Option<(usize, f32)> = None;
        for (i, k) in self.alpha_keys.iter().enumerate() {
            let r = layout.alpha_marker_rect(k.position, half_w);
            if r.contains(point) {
                let dx = (point.x - r.center().x).abs();
                if best.is_none_or(|(_, bd)| dx < bd) {
                    best = Some((i, dx));
                }
            }
        }
        best.map(|(i, _)| i)
    }
}

// ---------------------------------------------------------------------------
// DrawList rendering primitives
// ---------------------------------------------------------------------------

/// Draws a two-tone checkerboard filling `rect`, clipped cleanly to its bounds.
pub fn draw_checkerboard_rect(
    list: &mut DrawList,
    rect: Rect,
    cell_size: f32,
    col_a: u32,
    col_b: u32,
) {
    if rect.is_empty() || ((col_a | col_b) & IM_COL32_A_MASK) == 0 {
        return;
    }
    let cell = cell_size.max(2.0);
    list.push_clip_rect(rect.min, rect.max, true);
    let mut y = rect.min.y;
    let mut row = 0usize;
    while y < rect.max.y {
        let next_y = (y + cell).min(rect.max.y);
        let mut x = rect.min.x;
        let mut col_idx = row;
        while x < rect.max.x {
            let next_x = (x + cell).min(rect.max.x);
            let col = if (col_idx & 1) == 0 { col_a } else { col_b };
            list.add_rect_filled(Vec2::new(x, y), Vec2::new(next_x, next_y), col);
            x = next_x;
            col_idx += 1;
        }
        y = next_y;
        row += 1;
    }
    list.pop_clip_rect();
}

/// Renders the gradient ramp bar into `list` within `rect`.
///
/// Draws a transparency checkerboard underneath whenever any alpha stop is `< 1.0`.
/// In [`GradientBlendMode::Step`] mode, exact stop spans are emitted with zero
/// blending bleed; in `Linear`/`Smooth` modes, `segments` interpolated quad
/// strips are emitted across the bar width.
pub fn draw_gradient_bar(
    list: &mut DrawList,
    rect: Rect,
    state: &GradientState,
    segments: usize,
) {
    if rect.is_empty() {
        return;
    }
    if state.has_transparency() {
        let cell = state.config.checker_size.max(2.0);
        draw_checkerboard_rect(list, rect, cell, CHECKER_LIGHT, CHECKER_DARK);
    }

    let w = rect.width();
    if state.color_keys.is_empty() {
        list.add_rect_filled(rect.min, rect.max, IM_COL32_BLACK);
        return;
    }

    if state.blend_mode == GradientBlendMode::Step {
        // Collect unique sorted split positions from both tracks for crisp step boundaries.
        let mut splits: Vec<f32> = Vec::with_capacity(state.color_keys.len() + state.alpha_keys.len() + 2);
        splits.push(0.0);
        for k in &state.color_keys {
            splits.push(k.position);
        }
        for k in &state.alpha_keys {
            splits.push(k.position);
        }
        splits.push(1.0);
        splits.sort_by(|a, b| a.total_cmp(b));
        splits.dedup_by(|a, b| (*a - *b).abs() <= POS_EPS);

        for pair in splits.windows(2) {
            let t0 = pair[0];
            let t1 = pair[1];
            let mid = (t0 + t1) * 0.5;
            let col = state.sample_col32(mid);
            let x0 = rect.min.x + t0 * w;
            let x1 = rect.min.x + t1 * w;
            list.add_rect_filled(Vec2::new(x0, rect.min.y), Vec2::new(x1, rect.max.y), col);
        }
        return;
    }

    let segs = segments.clamp(1, 512);
    let inv = 1.0 / segs as f32;
    let mut t0 = 0.0_f32;
    let mut c0 = state.sample_col32(0.0);
    for i in 1..=segs {
        let t1 = i as f32 * inv;
        let c1 = state.sample_col32(t1);
        let x0 = rect.min.x + t0 * w;
        let x1 = rect.min.x + t1 * w;
        list.add_rect_filled_multi_color(
            Vec2::new(x0, rect.min.y),
            Vec2::new(x1, rect.max.y),
            c0,
            c1,
            c1,
            c0,
        );
        t0 = t1;
        c0 = c1;
    }
}

/// Renders a single RGB color stop marker on the upper track.
#[allow(clippy::too_many_arguments)]
pub fn draw_color_marker(
    list: &mut DrawList,
    layout: &GradientLayout,
    key: &ColorKey,
    half_w: f32,
    selected: bool,
    hovered: bool,
    pending_delete: bool,
) {
    let hw = half_w.max(3.0);
    let rect = layout.color_marker_rect(key.position, hw);
    let tri = layout.color_marker_triangle(key.position, hw);
    let swatch_bottom = tri[0].y;
    let swatch_min = rect.min;
    let swatch_max = Vec2::new(rect.max.x, swatch_bottom);

    let fill_col = key.to_col32(if pending_delete { 140 } else { 255 });
    let border_col = if pending_delete {
        DELETE_HIGHLIGHT_COL
    } else if selected {
        SELECTED_OUTLINE_COL
    } else if hovered {
        HOVERED_OUTLINE_COL
    } else {
        contrast_outline_color(key.color)
    };
    let thickness = if selected || pending_delete { 1.5 } else { 1.0 };

    list.add_rect_filled(swatch_min, swatch_max, fill_col);
    list.add_triangle_filled(tri[0], tri[1], tri[2], fill_col);
    list.add_rect_ex(swatch_min, swatch_max, border_col, 0.0, DrawFlags::NONE, thickness);
    list.add_triangle(tri[0], tri[1], tri[2], border_col, thickness);
}

/// Renders a single opacity stop marker on the lower track.
#[allow(clippy::too_many_arguments)]
pub fn draw_alpha_marker(
    list: &mut DrawList,
    layout: &GradientLayout,
    key: &AlphaKey,
    half_w: f32,
    selected: bool,
    hovered: bool,
    pending_delete: bool,
) {
    if layout.alpha_track_rect.is_empty() {
        return;
    }
    let hw = half_w.max(3.0);
    let rect = layout.alpha_marker_rect(key.position, hw);
    let tri = layout.alpha_marker_triangle(key.position, hw);
    let swatch_top = tri[1].y;
    let swatch_min = Vec2::new(rect.min.x, swatch_top);
    let swatch_max = rect.max;

    let g = key.to_u8();
    let fill_col = im_col32(g, g, g, if pending_delete { 140 } else { 255 });
    let border_col = if pending_delete {
        DELETE_HIGHLIGHT_COL
    } else if selected {
        SELECTED_OUTLINE_COL
    } else if hovered {
        HOVERED_OUTLINE_COL
    } else {
        contrast_outline_color([key.alpha, key.alpha, key.alpha])
    };
    let thickness = if selected || pending_delete { 1.5 } else { 1.0 };

    list.add_rect_filled(swatch_min, swatch_max, fill_col);
    list.add_triangle_filled(tri[0], tri[1], tri[2], fill_col);
    list.add_rect_ex(swatch_min, swatch_max, border_col, 0.0, DrawFlags::NONE, thickness);
    list.add_triangle(tri[0], tri[1], tri[2], border_col, thickness);
}

// ---------------------------------------------------------------------------
// Interactive Dear ImGui-style widget
// ---------------------------------------------------------------------------

/// Draws an interactive multi-stop gradient ramp editor using `state.label` and
/// `state.config`. Returns `true` if any stop, mode, or preset was modified.
#[inline]
pub fn draw_gradient_editor(ctx: &mut Context, state: &mut GradientState) -> bool {
    let cfg = state.config;
    let label = if state.label.is_empty() {
        "Gradient".to_owned()
    } else {
        state.label.clone()
    };
    draw_gradient_editor_ex(ctx, &label, state, &cfg)
}

/// Draws an interactive multi-stop gradient ramp editor with an explicit ID label
/// and [`GradientEditorConfig`]. Returns `true` if the gradient changed this frame.
pub fn draw_gradient_editor_ex(
    ctx: &mut Context,
    id_label: &str,
    state: &mut GradientState,
    config: &GradientEditorConfig,
) -> bool {
    if ctx.current_window().skip_items {
        return false;
    }

    let mut changed = false;
    ctx.begin_group();
    ctx.push_id_str(id_label);

    let avail_w = ctx.get_content_region_avail().x;
    let width = if config.width > 0.0 {
        config.width.max(40.0)
    } else {
        avail_w.max(80.0)
    };

    let origin = ctx.current_window().dc.cursor_pos;
    let window_idx = ctx.current_window_idx;
    let dl_idx = ctx.current_window().draw_list_idx;
    let id = ctx.current_window().get_id_str("##GradientRamp");
    let layout = GradientLayout::compute(origin, width, config);
    let total_size = layout.total_rect.size();

    ctx.item_size(total_size, 0.0);
    let visible = ctx.item_add(layout.total_rect, id);

    let mut hovered_color_idx: Option<usize> = None;
    let mut hovered_alpha_idx: Option<usize> = None;

    if visible {
        let hovered = ctx.item_hoverable(layout.total_rect, id, ItemFlags::NONE);
        let mouse_pos = ctx.io.mouse_pos;
        let mouse_valid = ctx.io.is_mouse_pos_valid(mouse_pos);
        let left_idx = MouseButton::Left.index();
        let left_clicked = ctx.io.mouse_clicked[left_idx];
        let left_down = ctx.io.mouse_down[left_idx];
        let left_released = ctx.io.mouse_released[left_idx];
        let left_double_clicked = ctx.io.mouse_double_clicked[left_idx];
        let shift = ctx.io.key_shift;
        let ctrl = ctx.io.key_ctrl;
        let half_w = config.marker_half_width.max(3.0);

        if hovered && mouse_valid {
            hovered_color_idx = state.hit_test_color_marker(&layout, mouse_pos, half_w);
            if hovered_color_idx.is_none() && config.show_alpha_track {
                hovered_alpha_idx = state.hit_test_alpha_marker(&layout, mouse_pos, half_w);
            }
        }

        let mut is_active = ctx.active_id == id;

        // Start dragging or insert a new stop on mouse press.
        if hovered && !is_active && mouse_valid && left_clicked {
            if let Some(cidx) = hovered_color_idx {
                state.selection = StopSelection::Color(cidx);
                state.drag = GradientDragKind::ColorStop(state.color_keys[cidx].id);
                state.drag_pending_delete = false;
                ctx.set_active_id(id, window_idx);
                ctx.active_id_mouse_button = Some(MouseButton::Left);
                ctx.active_id_source = ActiveIdSource::Mouse;
                is_active = true;
            } else if let Some(aidx) = hovered_alpha_idx {
                state.selection = StopSelection::Alpha(aidx);
                state.drag = GradientDragKind::AlphaStop(state.alpha_keys[aidx].id);
                state.drag_pending_delete = false;
                ctx.set_active_id(id, window_idx);
                ctx.active_id_mouse_button = Some(MouseButton::Left);
                ctx.active_id_source = ActiveIdSource::Mouse;
                is_active = true;
            } else if config.allow_add_remove && left_double_clicked && config.double_click_to_add {
                let t = if shift {
                    snap_position(layout.x_to_pos(mouse_pos.x), config.snap_step)
                } else {
                    layout.x_to_pos(mouse_pos.x)
                };
                if config.show_alpha_track && layout.alpha_track_rect.contains(mouse_pos) {
                    let new_idx = state.add_alpha_key_sampled(t);
                    state.drag = GradientDragKind::AlphaStop(state.alpha_keys[new_idx].id);
                } else if layout.bar_rect.contains(mouse_pos)
                    || layout.color_track_rect.contains(mouse_pos)
                {
                    let new_idx = state.add_color_key_sampled(t);
                    state.drag = GradientDragKind::ColorStop(state.color_keys[new_idx].id);
                }
                state.drag_pending_delete = false;
                ctx.mark_item_edited(id);
                changed = true;
            } else if config.allow_add_remove && config.single_click_track_to_add {
                let t = if shift {
                    snap_position(layout.x_to_pos(mouse_pos.x), config.snap_step)
                } else {
                    layout.x_to_pos(mouse_pos.x)
                };
                if layout.color_track_rect.contains(mouse_pos) {
                    let new_idx = state.add_color_key_sampled(t);
                    state.drag = GradientDragKind::ColorStop(state.color_keys[new_idx].id);
                    state.drag_pending_delete = false;
                    ctx.set_active_id(id, window_idx);
                    ctx.active_id_mouse_button = Some(MouseButton::Left);
                    ctx.active_id_source = ActiveIdSource::Mouse;
                    is_active = true;
                    ctx.mark_item_edited(id);
                    changed = true;
                } else if config.show_alpha_track && layout.alpha_track_rect.contains(mouse_pos) {
                    let new_idx = state.add_alpha_key_sampled(t);
                    state.drag = GradientDragKind::AlphaStop(state.alpha_keys[new_idx].id);
                    state.drag_pending_delete = false;
                    ctx.set_active_id(id, window_idx);
                    ctx.active_id_mouse_button = Some(MouseButton::Left);
                    ctx.active_id_source = ActiveIdSource::Mouse;
                    is_active = true;
                    ctx.mark_item_edited(id);
                    changed = true;
                }
            } else {
                // Click on empty bar clears selection (unless double-clicking to add).
                if layout.bar_rect.contains(mouse_pos) && !left_double_clicked {
                    state.clear_selection();
                }
            }
        }

        // Update active drag.
        if is_active {
            ctx.keep_alive_id(id);
            ctx.mouse_cursor = MouseCursor::ResizeEW;

            let raw_t = layout.x_to_pos(mouse_pos.x);
            let target_t = if shift {
                snap_position(raw_t, config.snap_step)
            } else {
                raw_t
            };

            let del_thresh = config.delete_drag_threshold_y;
            match state.drag {
                GradientDragKind::ColorStop(stop_id) => {
                    let can_delete = config.allow_add_remove
                        && del_thresh > 0.0
                        && state.color_keys.len() > config.min_color_stops;
                    let dist_y = (mouse_pos.y - layout.color_track_rect.center().y).abs();
                    state.drag_pending_delete = can_delete && dist_y > del_thresh;

                    if let Some(idx) = state.color_index_by_id(stop_id)
                        && !state.drag_pending_delete
                        && (state.color_keys[idx].position - target_t).abs() > POS_EPS
                    {
                        state.move_color_key(idx, target_t);
                        ctx.mark_item_edited(id);
                        changed = true;
                    }
                }
                GradientDragKind::AlphaStop(stop_id) => {
                    let can_delete = config.allow_add_remove
                        && del_thresh > 0.0
                        && state.alpha_keys.len() > config.min_alpha_stops;
                    let dist_y = (mouse_pos.y - layout.alpha_track_rect.center().y).abs();
                    state.drag_pending_delete = can_delete && dist_y > del_thresh;

                    if let Some(idx) = state.alpha_index_by_id(stop_id)
                        && !state.drag_pending_delete
                        && (state.alpha_keys[idx].position - target_t).abs() > POS_EPS
                    {
                        state.move_alpha_key(idx, target_t);
                        ctx.mark_item_edited(id);
                        changed = true;
                    }
                }
                GradientDragKind::None => {}
            }

            if left_released || !left_down {
                if state.drag_pending_delete {
                    match state.drag {
                        GradientDragKind::ColorStop(stop_id) => {
                            if let Some(idx) = state.color_index_by_id(stop_id)
                                && state.delete_color_key(idx).is_some()
                            {
                                ctx.mark_item_edited(id);
                                changed = true;
                            }
                        }
                        GradientDragKind::AlphaStop(stop_id) => {
                            if let Some(idx) = state.alpha_index_by_id(stop_id)
                                && state.delete_alpha_key(idx).is_some()
                            {
                                ctx.mark_item_edited(id);
                                changed = true;
                            }
                        }
                        GradientDragKind::None => {}
                    }
                }
                state.drag = GradientDragKind::None;
                state.drag_pending_delete = false;
                ctx.clear_active_id();
            }
        } else if hovered && (hovered_color_idx.is_some() || hovered_alpha_idx.is_some()) {
            ctx.mouse_cursor = MouseCursor::ResizeEW;
        }

        // Keyboard shortcuts when hovered (or active) and not typing in a text box.
        if (hovered || is_active) && !ctx.io.want_text_input && !state.selection.is_none() {
            if config.allow_add_remove
                && (ctx.io.is_key_pressed(Key::Delete, false)
                    || ctx.io.is_key_pressed(Key::Backspace, false))
                && state.delete_selected()
            {
                ctx.mark_item_edited(id);
                changed = true;
            }

            let step = if ctrl {
                KEY_NUDGE_CTRL
            } else if shift {
                KEY_NUDGE_SHIFT
            } else {
                KEY_NUDGE_NORMAL
            };

            let delta = if ctx.io.is_key_pressed(Key::LeftArrow, true) {
                -step
            } else if ctx.io.is_key_pressed(Key::RightArrow, true) {
                step
            } else {
                0.0
            };

            let jump: Option<f32> = if ctx.io.is_key_pressed(Key::Home, false) {
                Some(0.0)
            } else if ctx.io.is_key_pressed(Key::End, false) {
                Some(1.0)
            } else {
                None
            };

            if delta != 0.0 || jump.is_some() {
                match state.selection {
                    StopSelection::Color(idx) => {
                        if let Some(k) = state.color_keys.get(idx) {
                            let target = jump.unwrap_or(k.position + delta).clamp(0.0, 1.0);
                            if (target - k.position).abs() > POS_EPS {
                                state.move_color_key(idx, target);
                                ctx.mark_item_edited(id);
                                changed = true;
                            }
                        }
                    }
                    StopSelection::Alpha(idx) => {
                        if let Some(k) = state.alpha_keys.get(idx) {
                            let target = jump.unwrap_or(k.position + delta).clamp(0.0, 1.0);
                            if (target - k.position).abs() > POS_EPS {
                                state.move_alpha_key(idx, target);
                                ctx.mark_item_edited(id);
                                changed = true;
                            }
                        }
                    }
                    StopSelection::None => {}
                }
            }
        }

        // Render gradient ramp, border, midpoint ticks, and stop markers.
        let border_col = ctx.get_color_u32(if hovered || is_active {
            Col::ButtonHovered
        } else {
            Col::Border
        });
        let tick_col = im_col32(255, 255, 255, 110);
        let draw_list = &mut ctx.draw_lists[dl_idx];

        draw_gradient_bar(draw_list, layout.bar_rect, state, config.preview_segments);

        // Optional midpoint tick marks between adjacent color stops.
        if config.show_midpoints && state.color_keys.len() >= 2 {
            let y0 = layout.bar_rect.min.y;
            let y1 = y0 + 5.0;
            for pair in state.color_keys.windows(2) {
                let mid = (pair[0].position + pair[1].position) * 0.5;
                let mx = layout.pos_to_x(mid);
                draw_list.add_line(Vec2::new(mx, y0), Vec2::new(mx, y1), tick_col, 1.0);
            }
        }

        draw_list.add_rect_ex(
            layout.bar_rect.min,
            layout.bar_rect.max,
            border_col,
            0.0,
            DrawFlags::NONE,
            1.0,
        );

        // Draw non-selected markers first so the selected marker always stays on top.
        for (i, key) in state.color_keys.iter().enumerate() {
            if state.selection == StopSelection::Color(i) {
                continue;
            }
            let is_hov = hovered_color_idx == Some(i);
            draw_color_marker(draw_list, &layout, key, half_w, false, is_hov, false);
        }
        if let StopSelection::Color(sel) = state.selection
            && let Some(key) = state.color_keys.get(sel)
        {
            let pending =
                state.drag_pending_delete && state.drag == GradientDragKind::ColorStop(key.id);
            let is_hov = hovered_color_idx == Some(sel);
            draw_color_marker(draw_list, &layout, key, half_w, true, is_hov, pending);
        }

        if config.show_alpha_track {
            for (i, key) in state.alpha_keys.iter().enumerate() {
                if state.selection == StopSelection::Alpha(i) {
                    continue;
                }
                let is_hov = hovered_alpha_idx == Some(i);
                draw_alpha_marker(draw_list, &layout, key, half_w, false, is_hov, false);
            }
            if let StopSelection::Alpha(sel) = state.selection
                && let Some(key) = state.alpha_keys.get(sel)
            {
                let pending =
                    state.drag_pending_delete && state.drag == GradientDragKind::AlphaStop(key.id);
                let is_hov = hovered_alpha_idx == Some(sel);
                draw_alpha_marker(draw_list, &layout, key, half_w, true, is_hov, pending);
            }
        }
    }

    // Selected-stop inspector row.
    if config.show_inspector {
        let mut fmt = StackFmt::<16>::new();
        let inner_sp = ctx.style.item_inner_spacing.x;
        match state.selection {
            StopSelection::Color(idx) => {
                if let Some(key) = state.color_keys.get(idx).copied() {
                    let mut pos = key.position;
                    let mut col = key.color;

                    let _ = write!(&mut fmt, "C{idx}");
                    text(ctx, fmt.as_str());
                    ctx.same_line_ex(0.0, inner_sp);

                    ctx.set_next_item_width((width * 0.30).clamp(52.0, 120.0));
                    if slider_float(ctx, "##ColorStopPos", &mut pos, 0.0, 1.0) {
                        state.move_color_key(idx, pos);
                        changed = true;
                    }

                    ctx.same_line_ex(0.0, inner_sp);
                    fmt.clear();
                    format_hex_rgb(col, &mut fmt);
                    text_disabled(ctx, fmt.as_str());

                    if config.allow_add_remove {
                        ctx.same_line_ex(0.0, inner_sp);
                        if small_button(ctx, "Dup##C") {
                            state.duplicate_selected(0.05);
                            changed = true;
                        }
                        if state.color_keys.len() > config.min_color_stops {
                            ctx.same_line_ex(0.0, inner_sp);
                            if small_button(ctx, "Del##C")
                                && state.delete_selected()
                            {
                                changed = true;
                            }
                        }
                    }

                    ctx.set_next_item_width((width - 4.0).max(96.0));
                    if color_edit3(ctx, "##ColorStopRgb", &mut col)
                        && let StopSelection::Color(cur_idx) = state.selection
                        && state.set_color_key_color(cur_idx, col)
                    {
                        changed = true;
                    }
                }
            }
            StopSelection::Alpha(idx) => {
                if let Some(key) = state.alpha_keys.get(idx).copied() {
                    let mut pos = key.position;
                    let mut alpha = key.alpha;

                    let _ = write!(&mut fmt, "A{idx}");
                    text(ctx, fmt.as_str());
                    ctx.same_line_ex(0.0, inner_sp);

                    ctx.set_next_item_width((width * 0.32).clamp(52.0, 120.0));
                    if slider_float(ctx, "##AlphaStopPos", &mut pos, 0.0, 1.0) {
                        state.move_alpha_key(idx, pos);
                        changed = true;
                    }

                    ctx.same_line_ex(0.0, inner_sp);
                    ctx.set_next_item_width((width * 0.32).clamp(52.0, 120.0));
                    if slider_float(ctx, "Alpha##StopVal", &mut alpha, 0.0, 1.0)
                        && let StopSelection::Alpha(cur_idx) = state.selection
                        && state.set_alpha_key_alpha(cur_idx, alpha)
                    {
                        changed = true;
                    }

                    if config.allow_add_remove {
                        ctx.same_line_ex(0.0, inner_sp);
                        if small_button(ctx, "Dup##A") {
                            state.duplicate_selected(0.05);
                            changed = true;
                        }
                        if state.alpha_keys.len() > config.min_alpha_stops {
                            ctx.same_line_ex(0.0, inner_sp);
                            if small_button(ctx, "Del##A")
                                && state.delete_selected()
                            {
                                changed = true;
                            }
                        }
                    }
                }
            }
            StopSelection::None => {
                text_disabled(ctx, "Double-click bar to add stop; drag off to delete");
            }
        }
    }

    // Blend mode, color space, and utility buttons.
    if config.show_controls {
        let inner_sp = ctx.style.item_inner_spacing.x;
        for (i, mode) in GradientBlendMode::ALL.iter().copied().enumerate() {
            if i > 0 {
                ctx.same_line_ex(0.0, inner_sp);
            }
            let active = state.blend_mode == mode;
            if active {
                ctx.push_style_color(Col::Button, ctx.style.color(Col::ButtonActive));
            }
            if small_button(ctx, mode.as_str()) && state.set_blend_mode(mode) {
                changed = true;
            }
            if active {
                ctx.pop_style_color(1);
            }
        }

        ctx.same_line_ex(0.0, inner_sp * 2.0);
        if small_button(ctx, "Rev") {
            state.reverse();
            changed = true;
        }
        ctx.same_line_ex(0.0, inner_sp);
        if small_button(ctx, "Even") {
            state.distribute_evenly();
            changed = true;
        }
        if config.allow_add_remove {
            ctx.same_line_ex(0.0, inner_sp);
            if small_button(ctx, "+C") {
                state.add_color_key_sampled(0.5);
                changed = true;
            }
            if config.show_alpha_track {
                ctx.same_line_ex(0.0, inner_sp);
                if small_button(ctx, "+A") {
                    state.add_alpha_key_sampled(0.5);
                    changed = true;
                }
            }
        }

        // Color space selector row.
        for (i, space) in ColorSpaceMode::ALL.iter().copied().enumerate() {
            if i > 0 {
                ctx.same_line_ex(0.0, inner_sp);
            }
            let active = state.color_space == space;
            if active {
                ctx.push_style_color(Col::Button, ctx.style.color(Col::ButtonActive));
            }
            if small_button(ctx, space.as_str()) && state.set_color_space(space) {
                changed = true;
            }
            if active {
                ctx.pop_style_color(1);
            }
        }
    }

    // Built-in preset strip.
    if config.show_presets {
        separator(ctx);
        let inner_sp = ctx.style.item_inner_spacing.x;
        let btn_w = ((width - inner_sp * (GradientPreset::ALL.len() - 1) as f32)
            / GradientPreset::ALL.len() as f32)
            .floor()
            .max(32.0);
        for (i, preset) in GradientPreset::ALL.iter().copied().enumerate() {
            if i > 0 {
                ctx.same_line_ex(0.0, inner_sp);
            }
            if button_ex(ctx, preset.as_str(), Vec2::new(btn_w, 0.0)) {
                state.apply_preset(preset);
                changed = true;
            }
        }
    }

    ctx.pop_id();
    ctx.end_group();
    changed
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;

    fn make_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx
    }

    fn assert_close(a: f32, b: f32, eps: f32) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} to be within {eps} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    fn assert_rgb_close(a: [f32; 3], b: [f32; 3], eps: f32) {
        assert_close(a[0], b[0], eps);
        assert_close(a[1], b[1], eps);
        assert_close(a[2], b[2], eps);
    }

    fn assert_rgba_close(a: [f32; 4], b: [f32; 4], eps: f32) {
        assert_close(a[0], b[0], eps);
        assert_close(a[1], b[1], eps);
        assert_close(a[2], b[2], eps);
        assert_close(a[3], b[3], eps);
    }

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

    fn run_editor_frame(ctx: &mut Context, state: &mut GradientState) -> (bool, GradientLayout) {
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(360.0, 320.0), Cond::ALWAYS);
        ctx.begin("GradientTestWin");
        let origin = ctx.current_window().dc.cursor_pos;
        let width = if state.config.width > 0.0 {
            state.config.width
        } else {
            ctx.get_content_region_avail().x.max(80.0)
        };
        let layout = GradientLayout::compute(origin, width, &state.config);
        let changed = draw_gradient_editor(ctx, state);
        ctx.end();
        ctx.render();
        (changed, layout)
    }

    // -----------------------------------------------------------------------
    // Helper math & formatting tests
    // -----------------------------------------------------------------------

    #[test]
    fn sanitize_and_quantize_edge_cases() {
        assert_eq!(sanitize_unit(f32::NAN), 0.0);
        assert_eq!(sanitize_unit(f32::NEG_INFINITY), 0.0);
        assert_eq!(sanitize_unit(f32::INFINITY), 1.0);
        assert_eq!(sanitize_unit(-2.5), 0.0);
        assert_eq!(sanitize_unit(4.0), 1.0);
        assert_eq!(sanitize_unit(0.37), 0.37);

        assert_eq!(f32_to_u8_sat(0.0), 0);
        assert_eq!(f32_to_u8_sat(0.5), 128);
        assert_eq!(f32_to_u8_sat(1.0), 255);
        assert_eq!(f32_to_u8_sat(-0.2), 0);
        assert_eq!(f32_to_u8_sat(1.5), 255);
        assert_eq!(rgba_f32_to_u8([0.0, 0.5, 1.0, 1.0]), [0, 128, 255, 255]);
        assert_eq!(
            rgba_f32_to_col32([1.0, 0.0, 0.0, 1.0]),
            im_col32(255, 0, 0, 255)
        );
    }

    #[test]
    fn blend_mode_curves_and_smoothstep() {
        assert_eq!(GradientBlendMode::ALL.len(), 3);
        assert_eq!(GradientBlendMode::Linear.as_str(), "Linear");
        assert_eq!(GradientBlendMode::Smooth.as_str(), "Smooth");
        assert_eq!(GradientBlendMode::Step.as_str(), "Step");

        for mode in GradientBlendMode::ALL {
            assert_close(mode.apply(0.0), 0.0, 1e-6);
            assert_close(mode.apply(1.0), 1.0, 1e-6);
            assert_close(mode.apply(-1.0), 0.0, 1e-6);
            assert_close(mode.apply(2.0), 1.0, 1e-6);
        }
        assert_close(GradientBlendMode::Linear.apply(0.25), 0.25, 1e-6);
        assert_close(GradientBlendMode::Smooth.apply(0.5), 0.5, 1e-6);
        assert_close(GradientBlendMode::Smooth.apply(0.25), 0.15625, 1e-6);
        assert_close(GradientBlendMode::Smooth.apply(0.75), 0.84375, 1e-6);
        assert_close(GradientBlendMode::Step.apply(0.0), 0.0, 1e-6);
        assert_close(GradientBlendMode::Step.apply(0.9999), 0.0, 1e-6);
        assert_close(GradientBlendMode::Step.apply(1.0), 1.0, 1e-6);
    }

    #[test]
    fn snap_position_behavior() {
        assert_close(snap_position(0.23, 0.05), 0.25, 1e-6);
        assert_close(snap_position(0.21, 0.05), 0.20, 1e-6);
        assert_close(snap_position(0.99, 0.05), 1.0, 1e-6);
        assert_close(snap_position(-0.2, 0.05), 0.0, 1e-6);
        assert_close(snap_position(0.37, 0.0), 0.37, 1e-6);
        assert_close(snap_position(0.37, -1.0), 0.37, 1e-6);
        assert_close(snap_position(0.37, f32::NAN), 0.37, 1e-6);
    }

    #[test]
    fn srgb_linear_roundtrip_and_color_space_interpolation() {
        for i in 0..=20 {
            let v = i as f32 / 20.0;
            let lin = srgb_to_linear_channel(v);
            let back = linear_to_srgb_channel(lin);
            assert_close(back, v, 1e-5);
        }

        // Midpoint between black and white is brighter in linear RGB than sRGB.
        let srgb_mid = interpolate_rgb([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 0.5, ColorSpaceMode::Srgb);
        let lin_mid =
            interpolate_rgb([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 0.5, ColorSpaceMode::LinearRgb);
        assert_close(srgb_mid[0], 0.5, 1e-5);
        assert!(lin_mid[0] > 0.72 && lin_mid[0] < 0.75);

        // HSV shortest-arc across 0/1 wrap: red (h=0) -> magenta (h=5/6) should pass through hot pink (h~11/12).
        let hsv_mid = interpolate_rgb([1.0, 0.0, 0.0], [1.0, 0.0, 1.0], 0.5, ColorSpaceMode::Hsv);
        assert_close(hsv_mid[0], 1.0, 1e-4);
        assert_close(hsv_mid[1], 0.0, 1e-4);
        assert_close(hsv_mid[2], 0.5, 1e-4);

        // HSV with achromatic endpoint keeps hue of the chromatic endpoint.
        let gray_to_blue =
            interpolate_rgb([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5, ColorSpaceMode::Hsv);
        assert_rgb_close(gray_to_blue, [0.0, 0.0, 0.5], 1e-4);

        let red_to_white =
            interpolate_rgb([1.0, 0.0, 0.0], [1.0, 1.0, 1.0], 0.5, ColorSpaceMode::Hsv);
        assert_rgb_close(red_to_white, [1.0, 0.5, 0.5], 1e-4);
    }

    #[test]
    fn hex_format_parse_and_contrast_outline() {
        let mut buf = StackFmt::<16>::new();
        format_hex_rgb([1.0, 0.5, 0.0], &mut buf);
        assert_eq!(buf.as_str(), "#FF8000");
        format_hex_rgba([0.0, 1.0, 0.0, 0.5], &mut buf);
        assert_eq!(buf.as_str(), "#00FF0080");

        assert_rgb_close(parse_hex_rgb("#FF8000").unwrap(), [1.0, 128.0 / 255.0, 0.0], 1e-5);
        assert_rgb_close(parse_hex_rgb("00ff00").unwrap(), [0.0, 1.0, 0.0], 1e-5);
        assert_rgb_close(parse_hex_rgb("#f0a").unwrap(), [1.0, 0.0, 170.0 / 255.0], 1e-5);
        assert!(parse_hex_rgb("").is_none());
        assert!(parse_hex_rgb("#12345").is_none());
        assert!(parse_hex_rgb("#zzzzzz").is_none());

        assert_eq!(contrast_outline_color([1.0, 1.0, 1.0]), IM_COL32_BLACK);
        assert_eq!(contrast_outline_color([0.0, 0.0, 0.0]), IM_COL32_WHITE);
    }

    #[test]
    fn color_and_alpha_key_constructors() {
        let ck = ColorKey::from_hex(0.5, 0x336699);
        assert_close(ck.position, 0.5, 1e-6);
        assert_eq!(ck.to_rgb_u8(), [0x33, 0x66, 0x99]);
        assert_eq!(ck.to_col32(200), im_col32(0x33, 0x66, 0x99, 200));

        let bad = ColorKey::new(f32::NAN, [-1.0, 2.0, f32::NAN]);
        assert_eq!(bad.position, 0.0);
        assert_eq!(bad.color, [0.0, 1.0, 0.0]);

        let ak = AlphaKey::from_u8(1.5, 128);
        assert_eq!(ak.position, 1.0);
        assert_eq!(ak.to_u8(), 128);
    }

    // -----------------------------------------------------------------------
    // Presets & state construction
    // -----------------------------------------------------------------------

    #[test]
    fn all_presets_valid_sorted_and_distinct() {
        let mut midpoints = Vec::new();
        for preset in GradientPreset::ALL {
            let state = GradientState::from_preset(preset);
            assert!(state.color_keys.len() >= 2, "{preset:?} needs >= 2 color keys");
            assert!(state.alpha_keys.len() >= 2, "{preset:?} needs >= 2 alpha keys");
            assert!(state.is_sorted(), "{preset:?} should be sorted");
            assert!(!state.has_transparency());
            assert!(!state.is_uniform());

            for i in 0..=16 {
                let t = i as f32 / 16.0;
                let s = state.sample(t);
                for ch in s {
                    assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
                }
            }
            midpoints.push(state.sample_col32(0.5));
        }

        // All 5 presets produce distinct midpoint colors.
        for i in 0..midpoints.len() {
            for j in (i + 1)..midpoints.len() {
                assert_ne!(
                    midpoints[i], midpoints[j],
                    "presets {:?} and {:?} share midpoint",
                    GradientPreset::ALL[i],
                    GradientPreset::ALL[j]
                );
            }
        }
    }

    #[test]
    fn apply_preset_resets_selection_and_bumps_revision() {
        let mut state = GradientState::preset_grayscale();
        let rev0 = state.revision();
        state.selection = StopSelection::Color(0);
        state.drag = GradientDragKind::ColorStop(state.color_keys[0].id);
        state.drag_pending_delete = true;

        state.apply_preset(GradientPreset::Fire);
        assert!(state.revision() > rev0);
        assert_eq!(state.selection, StopSelection::None);
        assert_eq!(state.drag, GradientDragKind::None);
        assert!(!state.drag_pending_delete);
        assert_eq!(state.color_keys.len(), 5);
    }

    #[test]
    fn from_keys_sorts_unsorted_and_sanitizes() {
        let state = GradientState::from_keys(
            vec![
                ColorKey::new(0.8, [0.0, 0.0, 1.0]),
                ColorKey::new(-0.5, [1.0, 0.0, 0.0]),
                ColorKey::new(1.5, [0.0, 1.0, 0.0]),
            ],
            vec![
                AlphaKey::new(1.0, 0.2),
                AlphaKey::new(0.0, 0.9),
            ],
        );
        assert!(state.is_sorted());
        assert_eq!(state.color_keys[0].position, 0.0);
        assert_eq!(state.color_keys[1].position, 0.8);
        assert_eq!(state.color_keys[2].position, 1.0);
        assert_close(state.alpha_keys[0].alpha, 0.9, 1e-6);
        assert_close(state.alpha_keys[1].alpha, 0.2, 1e-6);
        assert!(state.has_transparency());
    }

    // -----------------------------------------------------------------------
    // Sampling & blend modes
    // -----------------------------------------------------------------------

    #[test]
    fn sample_empty_and_single_stop_edge_cases() {
        let empty = GradientState::from_keys(vec![], vec![]);
        assert_eq!(empty.sample(0.5), [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(empty.sample_alpha(0.5), 1.0);
        assert!(empty.is_uniform());

        let single = GradientState::from_keys(
            vec![ColorKey::new(0.4, [0.2, 0.6, 0.8])],
            vec![AlphaKey::new(0.7, 0.5)],
        );
        assert!(single.is_uniform());
        for t in [0.0, 0.2, 0.4, 0.7, 1.0] {
            assert_rgba_close(single.sample(t), [0.2, 0.6, 0.8, 0.5], 1e-6);
        }
    }

    #[test]
    fn sample_linear_smooth_step_modes() {
        let mut state = GradientState::two_color([0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]);

        state.set_blend_mode(GradientBlendMode::Linear);
        assert_rgba_close(state.sample(0.25), [0.25, 0.0, 0.0, 0.25], 1e-5);
        assert_rgba_close(state.sample(0.50), [0.50, 0.0, 0.0, 0.50], 1e-5);

        state.set_blend_mode(GradientBlendMode::Smooth);
        assert_rgba_close(state.sample(0.25), [0.15625, 0.0, 0.0, 0.15625], 1e-5);
        assert_rgba_close(state.sample(0.50), [0.50, 0.0, 0.0, 0.50], 1e-5);
        assert_rgba_close(state.sample(0.75), [0.84375, 0.0, 0.0, 0.84375], 1e-5);

        state.set_blend_mode(GradientBlendMode::Step);
        assert_rgba_close(state.sample(0.0), [0.0, 0.0, 0.0, 0.0], 1e-5);
        assert_rgba_close(state.sample(0.99), [0.0, 0.0, 0.0, 0.0], 1e-5);
        assert_rgba_close(state.sample(1.0), [1.0, 0.0, 0.0, 1.0], 1e-5);
    }

    #[test]
    fn sample_coincident_stops_create_hard_edge() {
        let state = GradientState::from_keys(
            vec![
                ColorKey::new(0.0, [1.0, 0.0, 0.0]),
                ColorKey::new(0.5, [1.0, 0.0, 0.0]),
                ColorKey::new(0.5, [0.0, 0.0, 1.0]),
                ColorKey::new(1.0, [0.0, 0.0, 1.0]),
            ],
            vec![AlphaKey::new(0.0, 1.0), AlphaKey::new(1.0, 1.0)],
        );
        assert_rgb_close(state.sample_rgb(0.49), [1.0, 0.0, 0.0], 1e-5);
        assert_rgb_close(state.sample_rgb(0.51), [0.0, 0.0, 1.0], 1e-5);
        assert!(state.estimate_max_channel_delta(200) > 0.99);
    }

    #[test]
    fn sample_clamps_out_of_range_and_uses_end_stops() {
        let state = GradientState::from_keys(
            vec![
                ColorKey::new(0.25, [1.0, 0.0, 0.0]),
                ColorKey::new(0.75, [0.0, 1.0, 0.0]),
            ],
            vec![AlphaKey::new(0.2, 0.3), AlphaKey::new(0.8, 0.9)],
        );
        assert_rgba_close(state.sample(-1.0), [1.0, 0.0, 0.0, 0.3], 1e-6);
        assert_rgba_close(state.sample(0.1), [1.0, 0.0, 0.0, 0.3], 1e-6);
        assert_rgba_close(state.sample(0.9), [0.0, 1.0, 0.0, 0.9], 1e-6);
        assert_rgba_close(state.sample(5.0), [0.0, 1.0, 0.0, 0.9], 1e-6);
    }

    #[test]
    fn continuity_check_for_smooth_and_linear_presets() {
        for preset in GradientPreset::ALL {
            let mut state = GradientState::from_preset(preset);
            assert!(state.estimate_max_channel_delta(256) < 0.05);
            state.set_blend_mode(GradientBlendMode::Smooth);
            assert!(state.estimate_max_channel_delta(256) < 0.08);
        }
    }

    // -----------------------------------------------------------------------
    // Stop manipulation (add / move / delete / sort / reverse / distribute)
    // -----------------------------------------------------------------------

    #[test]
    fn add_move_cross_sort_preserves_selection_identity() {
        let mut state = GradientState::preset_grayscale();
        let idx = state.add_color_key(0.3, [1.0, 0.0, 0.0]);
        assert_eq!(idx, 1);
        assert_eq!(state.selection, StopSelection::Color(1));
        let added_id = state.color_keys[idx].id;

        // Move past the white stop at 1.0? Clamp to 1.0; instead move to 0.0 and add stop at 0.5.
        let moved = state.move_color_key(idx, 0.0).unwrap();
        assert_eq!(state.color_keys[moved].id, added_id);
        assert_eq!(state.selection, StopSelection::Color(moved));
        assert!(state.is_sorted());

        // Move past stop at 1.0 isn't possible, so test crossing an interior stop.
        let mid_idx = state.add_color_key(0.7, [0.0, 1.0, 0.0]);
        state.selection = StopSelection::Color(mid_idx);
        let green_id = state.color_keys[mid_idx].id;
        let new_idx = state.move_color_key(mid_idx, 0.2).unwrap();
        assert_eq!(state.color_keys[new_idx].id, green_id);
        assert_eq!(state.selection, StopSelection::Color(new_idx));
        assert!(state.is_sorted());
    }

    #[test]
    fn delete_respects_min_stops_and_adjusts_selection() {
        let mut state = GradientState::preset_grayscale();
        state.config.min_color_stops = 1;
        state.config.min_alpha_stops = 1;

        state.selection = StopSelection::Color(1);
        assert!(state.delete_selected());
        assert_eq!(state.color_keys.len(), 1);
        assert_eq!(state.selection, StopSelection::Color(0));

        // Guard blocks removing the last remaining color stop.
        assert!(!state.delete_selected());
        assert_eq!(state.color_keys.len(), 1);

        // Unchecked removal clears the track and selection.
        assert!(state.remove_color_key_unchecked(0).is_some());
        assert!(state.color_keys.is_empty());
        assert_eq!(state.selection, StopSelection::None);
    }

    #[test]
    fn add_sampled_duplicate_reverse_distribute_and_cycle_selection() {
        let mut state = GradientState::two_color([0.0, 0.0, 0.0, 0.2], [1.0, 1.0, 1.0, 1.0]);
        let ci = state.add_color_key_sampled(0.5);
        assert_rgb_close(state.color_keys[ci].color, [0.5, 0.5, 0.5], 1e-5);
        let ai = state.add_alpha_key_sampled(0.5);
        assert_close(state.alpha_keys[ai].alpha, 0.6, 1e-5);

        assert!(state.duplicate_selected(0.1));
        assert_eq!(state.alpha_keys.len(), 4);

        state.distribute_evenly();
        assert_close(state.color_keys[0].position, 0.0, 1e-6);
        assert_close(state.color_keys[1].position, 0.5, 1e-6);
        assert_close(state.color_keys[2].position, 1.0, 1e-6);

        let before = state.sample_rgb(0.2);
        state.reverse();
        assert_rgb_close(state.sample_rgb(0.8), before, 1e-5);

        // Cycle forward and backward through every stop without panicking.
        state.clear_selection();
        let total = state.color_keys.len() + state.alpha_keys.len();
        for _ in 0..total {
            state.select_next_stop();
            assert!(!state.selection.is_none());
        }
        for _ in 0..total {
            state.select_prev_stop();
            assert!(!state.selection.is_none());
        }
    }

    // -----------------------------------------------------------------------
    // LUT baking tests
    // -----------------------------------------------------------------------

    #[test]
    fn bake_rgba8_lut_sizes_and_values() {
        let state = GradientState::two_color([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]);
        assert!(state.bake_rgba8_lut(0).is_empty());

        let lut1 = state.bake_rgba8_lut(1);
        assert_eq!(lut1, vec![255, 0, 0, 0]);

        let lut2 = state.bake_rgba8_lut(2);
        assert_eq!(lut2, vec![255, 0, 0, 0, 0, 0, 255, 255]);

        let mut reused = Vec::with_capacity(64);
        let ptr_before = reused.as_ptr();
        state.bake_rgba8_lut_into(16, &mut reused);
        assert_eq!(reused.len(), 64);
        assert_eq!(reused.as_ptr(), ptr_before);
        assert_eq!(&reused[0..4], &[255, 0, 0, 0]);
        assert_eq!(&reused[60..64], &[0, 0, 255, 255]);

        let fixed = state.bake_rgba8_lut_256();
        assert_eq!(fixed.len(), 256 * 4);
        assert_eq!(&fixed[0..4], &[255, 0, 0, 0]);
        assert_eq!(&fixed[255 * 4..256 * 4], &[0, 0, 255, 255]);

        let col32 = state.bake_col32_lut(3);
        assert_eq!(col32[0], im_col32(255, 0, 0, 0));
        assert_eq!(col32[1], im_col32(128, 0, 128, 128));
        assert_eq!(col32[2], im_col32(0, 0, 255, 255));

        let mut slice = [[0.0_f32; 4]; 3];
        state.sample_into_slice(&mut slice);
        assert_rgba_close(slice[1], [0.5, 0.0, 0.5, 0.5], 1e-5);
        assert_rgba_close(state.average_color(17), [0.5, 0.0, 0.5, 0.5], 1e-5);
    }

    // -----------------------------------------------------------------------
    // Layout, hit-testing, and DrawList rendering tests
    // -----------------------------------------------------------------------

    #[test]
    fn layout_roundtrip_and_marker_hit_testing() {
        let cfg = GradientEditorConfig::default();
        let layout = GradientLayout::compute(Vec2::new(20.0, 40.0), 212.0, &cfg);
        assert_close(layout.bar_rect.width(), 200.0, 1e-5);

        for i in 0..=10 {
            let t = i as f32 / 10.0;
            let x = layout.pos_to_x(t);
            assert_close(layout.x_to_pos(x), t, 1e-5);
        }

        let state = GradientState::preset_fire();
        let mid_marker_center = layout.color_marker_rect(state.color_keys[2].position, cfg.marker_half_width).center();
        assert_eq!(
            state.hit_test_color_marker(&layout, mid_marker_center, cfg.marker_half_width),
            Some(2)
        );
        let a0_center = layout.alpha_marker_rect(0.0, cfg.marker_half_width).center();
        assert_eq!(
            state.hit_test_alpha_marker(&layout, a0_center, cfg.marker_half_width),
            Some(0)
        );
        assert!(state.find_color_key_near(0.58, 0.01).is_some());
        assert!(state.find_alpha_key_near(0.5, 0.1).is_none());
    }

    #[test]
    fn draw_list_primitives_emit_valid_geometry_for_all_modes() {
        let cfg = GradientEditorConfig::default();
        let layout = GradientLayout::compute(Vec2::new(0.0, 0.0), 240.0, &cfg);

        for mode in GradientBlendMode::ALL {
            let mut state = GradientState::preset_sunset();
            state.set_alpha_key_alpha(0, 0.35);
            state.set_blend_mode(mode);

            let mut list = DrawList::new();
            draw_gradient_bar(&mut list, layout.bar_rect, &state, 32);
            draw_color_marker(&mut list, &layout, &state.color_keys[0], 6.0, true, false, false);
            draw_color_marker(&mut list, &layout, &state.color_keys[1], 6.0, false, true, true);
            draw_alpha_marker(&mut list, &layout, &state.alpha_keys[0], 6.0, true, false, false);
            assert!(list.vtx_buffer.len() > 16);
            assert!(list.idx_buffer.len() > 24);
            assert_indices_valid(&list);
        }
    }

    // -----------------------------------------------------------------------
    // Interactive Context widget tests
    // -----------------------------------------------------------------------

    #[test]
    fn widget_idle_frame_does_not_mutate_and_emits_valid_draw_data() {
        let mut ctx = make_ctx();
        let mut state = GradientState::preset_ocean();
        state.config.show_midpoints = true;
        let rev_before = state.revision();

        let (changed, _layout) = run_editor_frame(&mut ctx, &mut state);
        assert!(!changed);
        assert_eq!(state.revision(), rev_before);
        for dl in &ctx.draw_lists {
            assert_indices_valid(dl);
        }
    }

    #[test]
    fn widget_drag_color_marker_and_shift_snap() {
        let mut ctx = make_ctx();
        let mut state = GradientState::preset_grayscale();
        let (_, layout) = run_editor_frame(&mut ctx, &mut state);

        // Press on stop 0 at x = bar.min.x.
        let m0 = layout.color_marker_rect(0.0, state.config.marker_half_width).center();
        ctx.add_mouse_pos_event(m0.x, m0.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        let (_, layout) = run_editor_frame(&mut ctx, &mut state);
        assert_eq!(state.selection, StopSelection::Color(0));

        // Drag to 0.42 with Shift held -> snaps to 0.40.
        ctx.add_key_event(Key::LeftShift, true);
        let target_x = layout.pos_to_x(0.42);
        ctx.add_mouse_pos_event(target_x, m0.y);
        let (changed, _layout) = run_editor_frame(&mut ctx, &mut state);
        assert!(changed);
        assert_close(state.color_keys[0].position, 0.40, 1e-4);

        // Release mouse button.
        ctx.add_key_event(Key::LeftShift, false);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        let _ = run_editor_frame(&mut ctx, &mut state);
        assert_eq!(state.drag, GradientDragKind::None);
    }

    #[test]
    fn widget_vertical_pull_off_deletes_stop_on_release() {
        let mut ctx = make_ctx();
        let mut state = GradientState::preset_fire();
        assert_eq!(state.color_keys.len(), 5);
        let (_, layout) = run_editor_frame(&mut ctx, &mut state);

        let m2 = layout
            .color_marker_rect(state.color_keys[2].position, state.config.marker_half_width)
            .center();
        ctx.add_mouse_pos_event(m2.x, m2.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        let _ = run_editor_frame(&mut ctx, &mut state);

        // Pull well beyond delete_drag_threshold_y.
        ctx.add_mouse_pos_event(m2.x, m2.y + 80.0);
        let _ = run_editor_frame(&mut ctx, &mut state);
        assert!(state.drag_pending_delete);

        // Release deletes stop 2.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        let (changed, _layout) = run_editor_frame(&mut ctx, &mut state);
        assert!(changed);
        assert_eq!(state.color_keys.len(), 4);
        assert!(!state.drag_pending_delete);
    }

    #[test]
    fn widget_double_click_bar_adds_stop_and_keyboard_nudges_and_deletes() {
        let mut ctx = make_ctx();
        let mut state = GradientState::preset_grayscale();
        let (_, layout) = run_editor_frame(&mut ctx, &mut state);

        // Double-click center of gradient bar inserts a stop at 0.5.
        let bar_mid = layout.bar_rect.center();
        ctx.add_mouse_pos_event(bar_mid.x, bar_mid.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.io.mouse_double_clicked[MouseButton::Left.index()] = true;
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(360.0, 320.0), Cond::ALWAYS);
        ctx.begin("GradientTestWin");
        let added = draw_gradient_editor(&mut ctx, &mut state);
        ctx.end();
        ctx.render();

        assert!(added);
        assert_eq!(state.color_keys.len(), 3);
        assert_eq!(state.selection, StopSelection::Color(1));
        assert_close(state.color_keys[1].position, 0.5, 0.02);

        // Release button before keyboard nudge test.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        let _ = run_editor_frame(&mut ctx, &mut state);

        // Press RightArrow -> nudges right by 0.01.
        let before = state.color_keys[1].position;
        ctx.add_key_event(Key::RightArrow, true);
        let (nudged, _layout) = run_editor_frame(&mut ctx, &mut state);
        assert!(nudged);
        assert_close(state.color_keys[1].position, before + KEY_NUDGE_NORMAL, 1e-4);
        ctx.add_key_event(Key::RightArrow, false);
        let _ = run_editor_frame(&mut ctx, &mut state);

        // Press Home -> jumps to 0.0.
        ctx.add_key_event(Key::Home, true);
        let (jumped, _layout) = run_editor_frame(&mut ctx, &mut state);
        assert!(jumped);
        assert_close(state.color_keys[0].position, 0.0, 1e-6);
        ctx.add_key_event(Key::Home, false);
        let _ = run_editor_frame(&mut ctx, &mut state);

        // Press Delete -> removes selected stop.
        ctx.add_key_event(Key::Delete, true);
        let (deleted, _layout) = run_editor_frame(&mut ctx, &mut state);
        assert!(deleted);
        assert_eq!(state.color_keys.len(), 2);
    }

    #[test]
    fn widget_skips_cleanly_when_window_collapsed() {
        let mut ctx = make_ctx();
        let mut state = GradientState::preset_neon();
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 200.0), Cond::ALWAYS);
        ctx.begin("Collapsed");
        ctx.current_window_mut().skip_items = true;
        assert!(!draw_gradient_editor(&mut ctx, &mut state));
        ctx.end();
        ctx.render();
    }
}
