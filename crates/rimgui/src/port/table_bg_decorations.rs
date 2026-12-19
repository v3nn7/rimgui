// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Table visual decoration engine for RimGui.
//!
//! Provides pure safe-Rust, zero-dependency helpers for styling and rendering
//! table backgrounds, cell highlights, freeze-divider drop shadows, outer table
//! chrome, and rotated / angled column header labels directly onto a
//! [`DrawList`].
//!
//! # Architecture
//! - **Row striping & state blending** ([`RowStripeConfig`], [`RowBgInput`],
//!   [`CellHighlight`], [`compute_row_bg_color`], [`compute_row_bg_color_ex`]):
//!   compositing zebra stripes (with configurable group size and phase offset),
//!   explicit `TableBgTarget` overrides, hover/selected/active/focused/disabled
//!   states, and per-cell highlight overlays using `IM_COL32` packed RGBA8.
//! - **Freeze divider shadows** ([`FreezeShadowConfig`], [`FreezeDividerSpec`],
//!   [`draw_freeze_divider_shadow`], [`draw_freeze_corner_shadow`]): multi-band
//!   gradient drop shadows along frozen column/row boundaries with linear,
//!   quadratic, smoothstep, or exponential falloff curves and scroll-offset
//!   fade-in ramps.
//! - **Table outer chrome** ([`TableChromeConfig`], [`TableChromeMetrics`],
//!   [`draw_table_outer_chrome`]): outer drop shadow, backdrop fill, header and
//!   footer strip separators, optional accent bar, per-edge or rounded outer
//!   borders, inner bevel highlight, and focus outline ring.
//! - **Rotated / angled header labels** ([`RotatedHeaderTransform`],
//!   [`RotatedHeaderStyle`], [`RotatedHeaderLayout`],
//!   [`draw_rotated_header_label`]): orthonormal 2D rotated basis preserving
//!   clockwise screen-space glyph quad winding (`det == +1`), parallelogram
//!   anchoring, UTF-8 safe ellipsis truncation, baseline guide / underline, and
//!   upright sort indicators.
//!
//! All hot rendering paths perform zero heap allocations, use zero `unsafe`,
//! and require zero external crates.

use core::f32::consts::PI;

use crate::draw::{DrawList, FontAtlas, FontGlyph};
use crate::port::color_utils::{
    alpha_blend_colors, alpha_blend_colors_rgba, color_mul_alpha, color_with_alpha, lerp_color_u32,
};
use crate::tables::{SortDirection, TableBgTarget, TableFlags};
use crate::types::{
    DrawFlags, IM_COL32_A_MASK, IM_COL32_BLACK, IM_COL32_BLACK_TRANS, IM_COL32_WHITE, Rect, Vec2,
    find_rendered_text_end, im_col32, im_col32_a, im_col32_b, im_col32_g, im_col32_r,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default number of consecutive rows sharing a zebra stripe band.
pub const DEFAULT_STRIPE_GROUP_SIZE: u32 = 1;

/// Default width (in pixels) of a freeze-divider gradient shadow.
pub const DEFAULT_SHADOW_WIDTH: f32 = 10.0;

/// Default tessellation segment count for curved freeze-divider shadows.
pub const DEFAULT_SHADOW_SEGMENTS: u32 = 6;

/// Default scroll distance (in pixels) over which a freeze shadow fades in.
pub const DEFAULT_SHADOW_FADE_DISTANCE: f32 = 24.0;

/// Default outer corner rounding (in pixels) for table chrome.
pub const DEFAULT_OUTER_CORNER_ROUNDING: f32 = 3.0;

/// Default rotated header tilt in degrees (matching Dear ImGui's `+35°`).
pub const DEFAULT_HEADER_ANGLE_DEG: f32 = 35.0;

/// Minimum supported rotated header tilt in degrees.
pub const MIN_HEADER_ANGLE_DEG: f32 = -85.0;

/// Maximum supported rotated header tilt in degrees.
pub const MAX_HEADER_ANGLE_DEG: f32 = 85.0;

/// Default rotated header tilt in radians.
pub const DEFAULT_HEADER_ANGLE_RAD: f32 = DEFAULT_HEADER_ANGLE_DEG * (PI / 180.0);

/// Minimum supported rotated header tilt in radians.
pub const MIN_HEADER_ANGLE_RAD: f32 = MIN_HEADER_ANGLE_DEG * (PI / 180.0);

/// Maximum supported rotated header tilt in radians.
pub const MAX_HEADER_ANGLE_RAD: f32 = MAX_HEADER_ANGLE_DEG * (PI / 180.0);

/// Ellipsis string emitted when truncating overflowing rotated header labels.
const ELLIPSIS: &str = "...";

/// Reciprocal of `255.0` for packed byte normalization.
const INV_255: f32 = 1.0 / 255.0;

// ---------------------------------------------------------------------------
// Enums & lightweight flag types
// ---------------------------------------------------------------------------

/// Direction into which a freeze-divider shadow extends from the divider line.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShadowSide {
    /// Shadow extends to the right (`+X`) of a vertical frozen column divider.
    #[default]
    Right = 0,
    /// Shadow extends to the left (`-X`) of a right-pinned column divider.
    Left = 1,
    /// Shadow extends downward (`+Y`) from a horizontal frozen row divider.
    Bottom = 2,
    /// Shadow extends upward (`-Y`) from a bottom-pinned row divider.
    Top = 3,
}

impl ShadowSide {
    /// Returns `true` when the shadow is cast by a vertical divider line.
    #[inline]
    pub const fn is_vertical_divider(self) -> bool {
        matches!(self, Self::Right | Self::Left)
    }

    /// Returns `true` when the shadow is cast by a horizontal divider line.
    #[inline]
    pub const fn is_horizontal_divider(self) -> bool {
        matches!(self, Self::Bottom | Self::Top)
    }

    /// Returns the unit outward direction pointing from divider edge toward tail.
    #[inline]
    pub const fn outward_dir(self) -> Vec2 {
        match self {
            Self::Right => Vec2::new(1.0, 0.0),
            Self::Left => Vec2::new(-1.0, 0.0),
            Self::Bottom => Vec2::new(0.0, 1.0),
            Self::Top => Vec2::new(0.0, -1.0),
        }
    }
}

/// Opacity decay curve used when tessellating a freeze-divider shadow gradient.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShadowFalloff {
    /// Constant slope from `1.0` at the divider to `0.0` at the far edge.
    Linear = 0,
    /// Smooth quadratic decay `(1 - t)^2` (soft natural contact shadow).
    #[default]
    Quadratic = 1,
    /// Cubic Hermite smoothstep `1 - (3t^2 - 2t^3)`.
    Smoothstep = 2,
    /// Steep exponential approximation decaying tightly near the divider seam.
    Exponential = 3,
}

/// Compositing operator used when layering highlights onto a row background.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum HighlightBlendMode {
    /// Straight-alpha Porter-Duff `src-over`, preserving combined alpha.
    #[default]
    SrcOver = 0,
    /// Dear ImGui-style `ImAlphaBlendColors`, yielding opaque (`0xFF`) alpha.
    OpaqueOver = 1,
    /// Alpha-weighted additive brightening (saturated at 255 per channel).
    Additive = 2,
    /// Alpha-weighted multiplicative tinting.
    Multiply = 3,
}

/// Alignment anchor along the rotated baseline of an angled header label.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum HeaderTextAnchor {
    /// Anchors text near the bottom edge closest to the table body rows.
    #[default]
    BottomLeft = 0,
    /// Centers text along the full length of the slanted header strip.
    Center = 1,
    /// Anchors text near the outer top edge away from the table body rows.
    TopRight = 2,
}

/// Built-in visual style presets for [`TableChromeConfig`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ChromePreset {
    /// Minimal dark border with faint header separation.
    #[default]
    Subtle = 0,
    /// Elevated dark card look with outer drop shadow and crisp top highlight.
    Elevated = 1,
    /// Classic flat bordered table with strong perimeter lines.
    FlatBorder = 2,
    /// High-contrast accessible perimeter with thick border and focus ring.
    HighContrast = 3,
}

/// Bitmask describing row interaction and visual state flags.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct RowInteractionFlags(pub u32);

impl RowInteractionFlags {
    pub const NONE: Self = Self(0);
    pub const HOVERED: Self = Self(1 << 0);
    pub const SELECTED: Self = Self(1 << 1);
    pub const ACTIVE: Self = Self(1 << 2);
    pub const FOCUSED: Self = Self(1 << 3);
    pub const DISABLED: Self = Self(1 << 4);
    pub const HEADER: Self = Self(1 << 5);
    pub const PINNED: Self = Self(1 << 6);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

// ---------------------------------------------------------------------------
// Internal numeric & color helpers
// ---------------------------------------------------------------------------

#[inline]
fn f32_to_u8_rounded(v: f32) -> u8 {
    if v.is_nan() {
        return 0;
    }
    (v.clamp(0.0, 255.0) + 0.5) as u8
}

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

#[inline]
fn sanitize_non_neg(v: f32) -> f32 {
    if v.is_nan() || v < 0.0 { 0.0 } else { v }
}

#[inline]
fn is_valid_rect(r: Rect) -> bool {
    r.min.x.is_finite()
        && r.min.y.is_finite()
        && r.max.x.is_finite()
        && r.max.y.is_finite()
        && r.min.x < r.max.x
        && r.min.y < r.max.y
}

#[inline]
fn srgb_channel_to_linear(c: u8) -> f32 {
    let s = c as f32 * INV_255;
    if s <= 0.040_45 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Computes WCAG 2.1 relative luminance in `[0.0, 1.0]` for the RGB channels of `col`.
#[inline]
pub fn compute_relative_luminance(col: u32) -> f32 {
    let r = srgb_channel_to_linear(im_col32_r(col));
    let g = srgb_channel_to_linear(im_col32_g(col));
    let b = srgb_channel_to_linear(im_col32_b(col));
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Computes WCAG 2.1 contrast ratio in `[1.0, 21.0]` between two opaque colors.
#[inline]
pub fn contrast_ratio(fg: u32, bg: u32) -> f32 {
    let l1 = compute_relative_luminance(fg);
    let l2 = compute_relative_luminance(bg);
    let (lighter, darker) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (lighter + 0.05) / (darker + 0.05)
}

/// Composites `src` over `dst` according to `mode`.
///
/// When `mode` is [`HighlightBlendMode::SrcOver`] and `preserve_alpha` is `false`,
/// this falls back to [`alpha_blend_colors`] (opaque output matching Dear ImGui).
#[inline]
pub fn blend_decor_color(dst: u32, src: u32, mode: HighlightBlendMode, preserve_alpha: bool) -> u32 {
    let src_a = im_col32_a(src);
    if src_a == 0 {
        return match mode {
            HighlightBlendMode::OpaqueOver => dst | IM_COL32_A_MASK,
            _ => dst,
        };
    }

    match mode {
        HighlightBlendMode::SrcOver => {
            if preserve_alpha {
                alpha_blend_colors_rgba(dst, src)
            } else {
                alpha_blend_colors(dst, src)
            }
        }
        HighlightBlendMode::OpaqueOver => alpha_blend_colors(dst, src),
        HighlightBlendMode::Additive => {
            let t = src_a as f32 * INV_255;
            let r = im_col32_r(dst) as f32 + im_col32_r(src) as f32 * t;
            let g = im_col32_g(dst) as f32 + im_col32_g(src) as f32 * t;
            let b = im_col32_b(dst) as f32 + im_col32_b(src) as f32 * t;
            let a = if preserve_alpha {
                im_col32_a(dst).max(src_a)
            } else {
                0xFF
            };
            im_col32(
                f32_to_u8_rounded(r),
                f32_to_u8_rounded(g),
                f32_to_u8_rounded(b),
                a,
            )
        }
        HighlightBlendMode::Multiply => {
            let t = src_a as f32 * INV_255;
            let dr = im_col32_r(dst) as f32;
            let dg = im_col32_g(dst) as f32;
            let db = im_col32_b(dst) as f32;
            let mr = dr * (im_col32_r(src) as f32 * INV_255);
            let mg = dg * (im_col32_g(src) as f32 * INV_255);
            let mb = db * (im_col32_b(src) as f32 * INV_255);
            let r = dr + (mr - dr) * t;
            let g = dg + (mg - dg) * t;
            let b = db + (mb - db) * t;
            let a = if preserve_alpha { im_col32_a(dst) } else { 0xFF };
            im_col32(
                f32_to_u8_rounded(r),
                f32_to_u8_rounded(g),
                f32_to_u8_rounded(b),
                a,
            )
        }
    }
}

/// Returns `true` when `row_index` belongs to the alternate zebra stripe band.
///
/// Uses Euclidean remainder so negative virtual row indices alternate smoothly
/// without reversing parity across zero. Returns `false` when `group_size == 0`.
#[inline]
pub const fn is_alt_stripe_row(row_index: i32, group_size: u32, phase: u32) -> bool {
    if group_size == 0 {
        return false;
    }
    let gs = group_size as i64;
    let shifted = (row_index as i64) + (phase as i64);
    let band = shifted.div_euclid(gs);
    band.rem_euclid(2) == 1
}

/// Computes signed screen-space area of a 4-point polygon in `+Y` down coordinates.
///
/// Positive area indicates clockwise winding (the winding expected by `DrawList`).
#[inline]
fn quad_signed_area(pts: &[Vec2; 4]) -> f32 {
    let mut sum = 0.0_f32;
    for i in 0..4 {
        let p0 = pts[i];
        let p1 = pts[(i + 1) & 3];
        sum += p0.x * p1.y - p1.x * p0.y;
    }
    sum * 0.5
}

// ---------------------------------------------------------------------------
// Row striping & background color engine
// ---------------------------------------------------------------------------

/// Configuration controlling table row zebra striping and state tint blending.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RowStripeConfig {
    /// Base background color for even stripe bands (`TableBgTarget::RowBg0`).
    pub base_color: u32,
    /// Alternate background color for odd stripe bands (`TableBgTarget::RowBg1`).
    pub alt_color: u32,
    /// Optional hover overlay color blended over the row background.
    pub hover_color: u32,
    /// Optional selected overlay color blended over the row background.
    pub selected_color: u32,
    /// Optional active/pressed overlay color blended over selected/hover.
    pub active_color: u32,
    /// Optional subtle tint applied to the keyboard-focused row.
    pub focused_tint_color: u32,
    /// Enables alternating stripe bands when `alt_color` has non-zero alpha.
    pub zebra_enabled: bool,
    /// Number of consecutive rows per stripe band (`0` disables striping).
    pub stripe_group_size: u32,
    /// Phase offset added to `row_index` before stripe band calculation.
    pub stripe_phase: u32,
    /// Alpha multiplier applied to `hover_color` before blending (`[0, 1]`).
    pub hover_alpha_mul: f32,
    /// Alpha multiplier applied to `selected_color` before blending (`[0, 1]`).
    pub selected_alpha_mul: f32,
    /// Alpha multiplier applied to the final row color when disabled (`[0, 1]`).
    pub disabled_alpha_mul: f32,
    /// Compositing mode used for state overlays.
    pub blend_mode: HighlightBlendMode,
    /// When `true`, Porter-Duff `src-over` keeps combined alpha instead of forcing `0xFF`.
    pub preserve_alpha: bool,
}

impl Default for RowStripeConfig {
    #[inline]
    fn default() -> Self {
        Self::dark_theme()
    }
}

impl RowStripeConfig {
    /// Returns a balanced dark-theme zebra and selection palette.
    #[inline]
    pub const fn dark_theme() -> Self {
        Self {
            base_color: im_col32(28, 30, 35, 255),
            alt_color: im_col32(36, 39, 46, 255),
            hover_color: im_col32(72, 118, 178, 72),
            selected_color: im_col32(58, 128, 214, 128),
            active_color: im_col32(84, 152, 232, 160),
            focused_tint_color: im_col32(120, 180, 255, 36),
            zebra_enabled: true,
            stripe_group_size: DEFAULT_STRIPE_GROUP_SIZE,
            stripe_phase: 0,
            hover_alpha_mul: 1.0,
            selected_alpha_mul: 1.0,
            disabled_alpha_mul: 0.55,
            blend_mode: HighlightBlendMode::SrcOver,
            preserve_alpha: false,
        }
    }

    /// Returns a clean light-theme zebra and selection palette.
    #[inline]
    pub const fn light_theme() -> Self {
        Self {
            base_color: im_col32(252, 252, 253, 255),
            alt_color: im_col32(238, 241, 246, 255),
            hover_color: im_col32(66, 133, 244, 38),
            selected_color: im_col32(66, 133, 244, 82),
            active_color: im_col32(48, 110, 218, 116),
            focused_tint_color: im_col32(34, 96, 200, 28),
            zebra_enabled: true,
            stripe_group_size: DEFAULT_STRIPE_GROUP_SIZE,
            stripe_phase: 0,
            hover_alpha_mul: 1.0,
            selected_alpha_mul: 1.0,
            disabled_alpha_mul: 0.50,
            blend_mode: HighlightBlendMode::SrcOver,
            preserve_alpha: false,
        }
    }

    /// Returns a high-contrast accessible palette with stronger zebra delta.
    #[inline]
    pub const fn high_contrast() -> Self {
        Self {
            base_color: im_col32(10, 10, 12, 255),
            alt_color: im_col32(34, 36, 44, 255),
            hover_color: im_col32(255, 224, 64, 96),
            selected_color: im_col32(0, 168, 255, 160),
            active_color: im_col32(0, 212, 255, 192),
            focused_tint_color: im_col32(255, 255, 255, 48),
            zebra_enabled: true,
            stripe_group_size: DEFAULT_STRIPE_GROUP_SIZE,
            stripe_phase: 0,
            hover_alpha_mul: 1.0,
            selected_alpha_mul: 1.0,
            disabled_alpha_mul: 0.60,
            blend_mode: HighlightBlendMode::SrcOver,
            preserve_alpha: false,
        }
    }

    /// Creates a config with custom even/odd stripe colors, keeping dark state overlays.
    #[inline]
    pub const fn with_colors(mut self, base_color: u32, alt_color: u32) -> Self {
        self.base_color = base_color;
        self.alt_color = alt_color;
        self
    }

    /// Sets the number of rows grouped per stripe band (`0` disables zebra).
    #[inline]
    pub const fn with_group_size(mut self, group_size: u32) -> Self {
        self.stripe_group_size = group_size;
        self.zebra_enabled = group_size > 0;
        self
    }

    /// Sets the stripe phase offset used for stable scrolling or headers.
    #[inline]
    pub const fn with_phase(mut self, phase: u32) -> Self {
        self.stripe_phase = phase;
        self
    }

    /// Returns `true` when zebra striping is active and visibly distinct.
    #[inline]
    pub const fn is_striped(&self) -> bool {
        self.zebra_enabled
            && self.stripe_group_size > 0
            && (self.alt_color & IM_COL32_A_MASK) != 0
            && self.alt_color != self.base_color
    }
}

/// Extended per-row background inputs for [`compute_row_bg_color_ex`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RowBgInput {
    /// Logical row index (negative indices are supported via Euclidean parity).
    pub row_index: i32,
    /// Optional explicit `RowBg0` layer color (`0` = none).
    pub explicit_bg0: u32,
    /// Optional explicit `RowBg1` layer color (`0` = none).
    pub explicit_bg1: u32,
    /// Optional `CellBg` overlay color applied on top of row layers (`0` = none).
    pub cell_bg: u32,
    /// Active `TableBgTarget` slot associated with `explicit_bg0`/`explicit_bg1`/`cell_bg`.
    pub bg_target: TableBgTarget,
    /// Interaction state flags (`HOVERED`, `SELECTED`, `ACTIVE`, `FOCUSED`, `DISABLED`).
    pub flags: RowInteractionFlags,
}

impl RowBgInput {
    /// Creates a plain input for `row_index` with no overrides or interaction flags.
    #[inline]
    pub const fn for_row(row_index: i32) -> Self {
        Self {
            row_index,
            explicit_bg0: 0,
            explicit_bg1: 0,
            cell_bg: 0,
            bg_target: TableBgTarget::None,
            flags: RowInteractionFlags::NONE,
        }
    }

    /// Marks the row as hovered.
    #[inline]
    pub const fn with_hovered(mut self, hovered: bool) -> Self {
        self.flags = if hovered {
            self.flags.with(RowInteractionFlags::HOVERED)
        } else {
            self.flags.without(RowInteractionFlags::HOVERED)
        };
        self
    }

    /// Marks the row as selected.
    #[inline]
    pub const fn with_selected(mut self, selected: bool) -> Self {
        self.flags = if selected {
            self.flags.with(RowInteractionFlags::SELECTED)
        } else {
            self.flags.without(RowInteractionFlags::SELECTED)
        };
        self
    }

    /// Marks the row as active/pressed.
    #[inline]
    pub const fn with_active(mut self, active: bool) -> Self {
        self.flags = if active {
            self.flags.with(RowInteractionFlags::ACTIVE)
        } else {
            self.flags.without(RowInteractionFlags::ACTIVE)
        };
        self
    }

    /// Marks the row as keyboard-focused.
    #[inline]
    pub const fn with_focused(mut self, focused: bool) -> Self {
        self.flags = if focused {
            self.flags.with(RowInteractionFlags::FOCUSED)
        } else {
            self.flags.without(RowInteractionFlags::FOCUSED)
        };
        self
    }

    /// Marks the row as disabled/dimmed.
    #[inline]
    pub const fn with_disabled(mut self, disabled: bool) -> Self {
        self.flags = if disabled {
            self.flags.with(RowInteractionFlags::DISABLED)
        } else {
            self.flags.without(RowInteractionFlags::DISABLED)
        };
        self
    }

    /// Sets an explicit target color routed into the matching layer slot.
    #[inline]
    pub const fn with_target(mut self, target: TableBgTarget, color: u32) -> Self {
        self.bg_target = target;
        match target {
            TableBgTarget::None => {}
            TableBgTarget::RowBg0 => self.explicit_bg0 = color,
            TableBgTarget::RowBg1 => self.explicit_bg1 = color,
            TableBgTarget::CellBg => self.cell_bg = color,
        }
        self
    }
}

/// Visual highlight descriptor targeting a single table cell `(row, col)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CellHighlight {
    /// Target row index (`-1` matches any row when wildcard matching is desired).
    pub row: i32,
    /// Target column index (`-1` matches any column when wildcard matching is desired).
    pub col: i32,
    /// Fill color layered over the row background (`0` disables fill).
    pub fill_color: u32,
    /// Border stroke color (`0` disables outline).
    pub border_color: u32,
    /// Border stroke thickness in pixels.
    pub border_thickness: f32,
    /// Corner rounding applied to fill and outline.
    pub rounding: f32,
    /// Optional inward padding `(x, y)` shrinking the highlight rect inside the cell.
    pub inset: Vec2,
    /// Compositing mode used when blending `fill_color` onto the row background.
    pub blend_mode: HighlightBlendMode,
    /// Optional pulse modulation phase in `[0.0, 1.0]` (`0.0` = static full strength).
    pub pulse_phase: f32,
    /// Enables or suppresses this highlight entry.
    pub enabled: bool,
}

impl Default for CellHighlight {
    #[inline]
    fn default() -> Self {
        Self {
            row: 0,
            col: 0,
            fill_color: 0,
            border_color: 0,
            border_thickness: 1.0,
            rounding: 0.0,
            inset: Vec2::ZERO,
            blend_mode: HighlightBlendMode::SrcOver,
            pulse_phase: 0.0,
            enabled: true,
        }
    }
}

impl CellHighlight {
    /// Creates a solid/translucent fill highlight for cell `(row, col)`.
    #[inline]
    pub const fn fill(row: i32, col: i32, fill_color: u32) -> Self {
        Self {
            row,
            col,
            fill_color,
            border_color: 0,
            border_thickness: 0.0,
            rounding: 0.0,
            inset: Vec2::ZERO,
            blend_mode: HighlightBlendMode::SrcOver,
            pulse_phase: 0.0,
            enabled: true,
        }
    }

    /// Creates an outline-only highlight for cell `(row, col)`.
    #[inline]
    pub const fn outline(row: i32, col: i32, border_color: u32, thickness: f32) -> Self {
        Self {
            row,
            col,
            fill_color: 0,
            border_color,
            border_thickness: thickness,
            rounding: 0.0,
            inset: Vec2::ZERO,
            blend_mode: HighlightBlendMode::SrcOver,
            pulse_phase: 0.0,
            enabled: true,
        }
    }

    /// Creates a focused-cell highlight combining subtle fill and crisp outline.
    #[inline]
    pub const fn cell_focus(row: i32, col: i32, fill_color: u32, border_color: u32) -> Self {
        Self {
            row,
            col,
            fill_color,
            border_color,
            border_thickness: 1.5,
            rounding: 2.0,
            inset: Vec2::new(1.0, 1.0),
            blend_mode: HighlightBlendMode::SrcOver,
            pulse_phase: 0.0,
            enabled: true,
        }
    }

    /// Creates an amber search-match highlight preset for cell `(row, col)`.
    #[inline]
    pub const fn search_match(row: i32, col: i32) -> Self {
        Self {
            row,
            col,
            fill_color: im_col32(245, 194, 66, 92),
            border_color: im_col32(245, 194, 66, 220),
            border_thickness: 1.0,
            rounding: 2.0,
            inset: Vec2::new(0.5, 0.5),
            blend_mode: HighlightBlendMode::SrcOver,
            pulse_phase: 0.0,
            enabled: true,
        }
    }

    /// Returns `true` when this enabled highlight targets `(row, col)`.
    ///
    /// Negative coordinates on the highlight act as wildcards (`row == -1` matches
    /// an entire column; `col == -1` matches an entire row).
    #[inline]
    pub const fn matches(&self, row: i32, col: i32) -> bool {
        if !self.enabled {
            return false;
        }
        let row_ok = self.row < 0 || self.row == row;
        let col_ok = self.col < 0 || self.col == col;
        row_ok && col_ok
    }

    /// Computes the pulse attenuation factor in `[0.55, 1.0]` from `pulse_phase`.
    ///
    /// A phase of `0.0` returns `1.0` so static highlights stay at full opacity.
    #[inline]
    pub fn pulse_factor(&self) -> f32 {
        let p = sanitize_unit(self.pulse_phase);
        if p == 0.0 {
            1.0
        } else {
            let wave = 0.5 + 0.5 * (p * 2.0 * PI).cos();
            0.55 + 0.45 * wave
        }
    }

    /// Returns `fill_color` modulated by [`Self::pulse_factor`].
    #[inline]
    pub fn effective_fill_color(&self) -> u32 {
        if !self.enabled || (self.fill_color & IM_COL32_A_MASK) == 0 {
            return 0;
        }
        color_mul_alpha(self.fill_color, self.pulse_factor())
    }

    /// Returns `border_color` modulated by [`Self::pulse_factor`].
    #[inline]
    pub fn effective_border_color(&self) -> u32 {
        if !self.enabled
            || self.border_thickness <= 0.0
            || (self.border_color & IM_COL32_A_MASK) == 0
        {
            return 0;
        }
        color_mul_alpha(self.border_color, self.pulse_factor())
    }

    /// Applies `inset` to `cell_rect` and returns `None` if collapsed.
    #[inline]
    pub fn inset_rect(&self, cell_rect: Rect) -> Option<Rect> {
        let ix = sanitize_non_neg(self.inset.x);
        let iy = sanitize_non_neg(self.inset.y);
        let r = Rect::from_coords(
            cell_rect.min.x + ix,
            cell_rect.min.y + iy,
            cell_rect.max.x - ix,
            cell_rect.max.y - iy,
        );
        if is_valid_rect(r) { Some(r) } else { None }
    }
}

/// Computes the final packed row background color combining zebra striping,
/// an explicit [`TableBgTarget`] override, hover tint, and selected tint.
///
/// Layering order (back to front, matching Dear ImGui semantics):
/// 1. Base zebra stripe (`base_color` vs `alt_color` via `stripe_group_size` and `stripe_phase`)
/// 2. Explicit `target_color`:
///    - [`TableBgTarget::RowBg0`]: replaces the base row color directly when alpha > 0
///    - [`TableBgTarget::RowBg1`]: alpha-blended over the base row color
///    - [`TableBgTarget::CellBg`]: alpha-blended over the row color (after state tints if not row target)
///    - [`TableBgTarget::None`]: ignored
/// 3. `selected_color` (scaled by `selected_alpha_mul`) when `selected == true`
/// 4. `hover_color` (scaled by `hover_alpha_mul`) when `hovered == true`
/// 5. `CellBg` target override when `bg_target == TableBgTarget::CellBg`
pub fn compute_row_bg_color(
    row_index: i32,
    config: &RowStripeConfig,
    bg_target: TableBgTarget,
    target_color: u32,
    hovered: bool,
    selected: bool,
) -> u32 {
    let input = RowBgInput::for_row(row_index)
        .with_target(bg_target, target_color)
        .with_hovered(hovered)
        .with_selected(selected);
    compute_row_bg_color_ex(config, &input)
}

/// Computes the final packed row background color using the full [`RowBgInput`]
/// state including explicit `bg0`/`bg1`/`cell_bg` layers, active/focused states,
/// and disabled dimming.
pub fn compute_row_bg_color_ex(config: &RowStripeConfig, input: &RowBgInput) -> u32 {
    // 1. Zebra base color.
    let use_alt = config.zebra_enabled
        && (config.alt_color & IM_COL32_A_MASK) != 0
        && is_alt_stripe_row(input.row_index, config.stripe_group_size, config.stripe_phase);

    let mut color = if use_alt {
        config.alt_color
    } else {
        config.base_color
    };

    // 2. Explicit RowBg0 overrides base (preserving Dear ImGui's RowBg0 contract).
    if (input.explicit_bg0 & IM_COL32_A_MASK) != 0 {
        color = if im_col32_a(input.explicit_bg0) == 255 {
            input.explicit_bg0
        } else {
            blend_decor_color(color, input.explicit_bg0, config.blend_mode, config.preserve_alpha)
        };
    }

    // 3. Explicit RowBg1 blends on top of RowBg0 / zebra base.
    if (input.explicit_bg1 & IM_COL32_A_MASK) != 0 {
        color = blend_decor_color(
            color,
            input.explicit_bg1,
            config.blend_mode,
            config.preserve_alpha,
        );
    }

    // 4. Interaction state layers: selected -> hover -> active -> focused.
    if input.flags.contains(RowInteractionFlags::SELECTED)
        && (config.selected_color & IM_COL32_A_MASK) != 0
    {
        let sel = color_mul_alpha(config.selected_color, sanitize_unit(config.selected_alpha_mul));
        color = blend_decor_color(color, sel, config.blend_mode, config.preserve_alpha);
    }

    if input.flags.contains(RowInteractionFlags::HOVERED)
        && (config.hover_color & IM_COL32_A_MASK) != 0
    {
        let hov = color_mul_alpha(config.hover_color, sanitize_unit(config.hover_alpha_mul));
        color = blend_decor_color(color, hov, config.blend_mode, config.preserve_alpha);
    }

    if input.flags.contains(RowInteractionFlags::ACTIVE)
        && (config.active_color & IM_COL32_A_MASK) != 0
    {
        color = blend_decor_color(
            color,
            config.active_color,
            config.blend_mode,
            config.preserve_alpha,
        );
    }

    if input.flags.contains(RowInteractionFlags::FOCUSED)
        && (config.focused_tint_color & IM_COL32_A_MASK) != 0
    {
        color = blend_decor_color(
            color,
            config.focused_tint_color,
            config.blend_mode,
            config.preserve_alpha,
        );
    }

    // 5. Explicit CellBg overlay sits above row-level state tints.
    if (input.cell_bg & IM_COL32_A_MASK) != 0 {
        color = blend_decor_color(color, input.cell_bg, config.blend_mode, config.preserve_alpha);
    }

    // 6. Disabled dimming multiplies final alpha.
    if input.flags.contains(RowInteractionFlags::DISABLED) {
        color = color_mul_alpha(color, sanitize_unit(config.disabled_alpha_mul));
    }

    color
}

/// Computes the blended fill color for a cell given its underlying `row_bg`
/// and a [`CellHighlight`].
#[inline]
pub fn compute_cell_bg_color(row_bg: u32, highlight: &CellHighlight) -> u32 {
    let fill = highlight.effective_fill_color();
    if fill == 0 {
        return row_bg;
    }
    blend_decor_color(row_bg, fill, highlight.blend_mode, true)
}

/// Draws a full-width row background band onto `dl` and returns the resolved color.
#[allow(clippy::too_many_arguments)]
pub fn draw_row_bg_band(
    dl: &mut DrawList,
    row_rect: Rect,
    row_index: i32,
    config: &RowStripeConfig,
    bg_target: TableBgTarget,
    target_color: u32,
    hovered: bool,
    selected: bool,
) -> u32 {
    let col = compute_row_bg_color(row_index, config, bg_target, target_color, hovered, selected);
    if (col & IM_COL32_A_MASK) != 0 && is_valid_rect(row_rect) {
        dl.add_rect_filled(row_rect.min, row_rect.max, col);
    }
    col
}

/// Draws a [`CellHighlight`] fill and optional outline inside `cell_rect`.
///
/// When `row_bg` has non-zero alpha and `highlight.blend_mode` is not `SrcOver`,
/// the pre-blended color is emitted directly so additive/multiply modes render
/// identically on backends that only support standard alpha blending.
pub fn draw_cell_highlight(
    dl: &mut DrawList,
    cell_rect: Rect,
    highlight: &CellHighlight,
    row_bg: u32,
) {
    if !highlight.enabled {
        return;
    }
    let Some(rect) = highlight.inset_rect(cell_rect) else {
        return;
    };
    let rounding = sanitize_non_neg(highlight.rounding);
    let flags = if rounding >= 0.5 {
        DrawFlags::ROUND_CORNERS_ALL
    } else {
        DrawFlags::ROUND_CORNERS_NONE
    };

    let fill = highlight.effective_fill_color();
    if (fill & IM_COL32_A_MASK) != 0 {
        let emit_fill = match highlight.blend_mode {
            HighlightBlendMode::SrcOver => fill,
            HighlightBlendMode::OpaqueOver => alpha_blend_colors(row_bg, fill),
            HighlightBlendMode::Additive | HighlightBlendMode::Multiply => {
                if (row_bg & IM_COL32_A_MASK) != 0 {
                    blend_decor_color(row_bg, fill, highlight.blend_mode, true)
                } else {
                    fill
                }
            }
        };
        dl.add_rect_filled_ex(rect.min, rect.max, emit_fill, rounding, flags);
    }

    let border = highlight.effective_border_color();
    if (border & IM_COL32_A_MASK) != 0 && highlight.border_thickness > 0.0 {
        dl.add_rect_ex(
            rect.min,
            rect.max,
            border,
            rounding,
            flags,
            highlight.border_thickness,
        );
    }
}

/// Draws a crisp focus ring around a table row rectangle.
pub fn draw_row_focus_ring(
    dl: &mut DrawList,
    row_rect: Rect,
    color: u32,
    thickness: f32,
    rounding: f32,
) {
    if (color & IM_COL32_A_MASK) == 0 || thickness <= 0.0 || !is_valid_rect(row_rect) {
        return;
    }
    let r = sanitize_non_neg(rounding);
    let flags = if r >= 0.5 {
        DrawFlags::ROUND_CORNERS_ALL
    } else {
        DrawFlags::ROUND_CORNERS_NONE
    };
    dl.add_rect_ex(row_rect.min, row_rect.max, color, r, flags, thickness);
}

// ---------------------------------------------------------------------------
// Freeze divider shadow engine
// ---------------------------------------------------------------------------

/// Configuration controlling soft gradient shadows cast by frozen rows/columns.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FreezeShadowConfig {
    /// Total width/height (in pixels) the shadow extends away from the divider.
    pub width: f32,
    /// Number of gradient strips used to approximate `falloff` (`1` = linear quad).
    pub segments: u32,
    /// Peak opacity in `[0.0, 1.0]` right at the divider boundary.
    pub max_alpha: f32,
    /// Base RGB color of the shadow (alpha is replaced per band).
    pub color: u32,
    /// Alpha decay curve from divider edge (`t=0`) to far edge (`t=1`).
    pub falloff: ShadowFalloff,
    /// Scroll offset (in pixels) required to ramp the shadow from `0%` to `100%`.
    /// When `0.0`, the shadow is always rendered at full `max_alpha`.
    pub scroll_fade_distance: f32,
    /// Optional crisp seam line drawn directly on the divider (`0` disables).
    pub divider_line_color: u32,
    /// Thickness of the optional divider seam line in pixels.
    pub divider_line_thickness: f32,
    /// Optional trim inset along the start of the divider span.
    pub inset_start: f32,
    /// Optional trim inset along the end of the divider span.
    pub inset_end: f32,
    /// When `true`, clips shadow emission to `FreezeDividerSpec::clip_rect` if present.
    pub clip_to_rect: bool,
}

impl Default for FreezeShadowConfig {
    #[inline]
    fn default() -> Self {
        Self::for_dark_theme()
    }
}

impl FreezeShadowConfig {
    /// Subtle shadow preset suitable for light UI themes.
    #[inline]
    pub const fn for_light_theme() -> Self {
        Self {
            width: DEFAULT_SHADOW_WIDTH,
            segments: DEFAULT_SHADOW_SEGMENTS,
            max_alpha: 0.20,
            color: im_col32(20, 26, 38, 255),
            falloff: ShadowFalloff::Quadratic,
            scroll_fade_distance: DEFAULT_SHADOW_FADE_DISTANCE,
            divider_line_color: im_col32(180, 188, 200, 180),
            divider_line_thickness: 1.0,
            inset_start: 0.0,
            inset_end: 0.0,
            clip_to_rect: true,
        }
    }

    /// Crisp dark-theme shadow preset with subtle black falloff and seam line.
    #[inline]
    pub const fn for_dark_theme() -> Self {
        Self {
            width: DEFAULT_SHADOW_WIDTH,
            segments: DEFAULT_SHADOW_SEGMENTS,
            max_alpha: 0.45,
            color: IM_COL32_BLACK,
            falloff: ShadowFalloff::Quadratic,
            scroll_fade_distance: DEFAULT_SHADOW_FADE_DISTANCE,
            divider_line_color: im_col32(62, 68, 82, 220),
            divider_line_thickness: 1.0,
            inset_start: 0.0,
            inset_end: 0.0,
            clip_to_rect: true,
        }
    }

    /// Subtle low-opacity shadow with soft linear decay.
    #[inline]
    pub const fn subtle() -> Self {
        Self {
            width: 8.0,
            segments: 4,
            max_alpha: 0.22,
            color: IM_COL32_BLACK,
            falloff: ShadowFalloff::Linear,
            scroll_fade_distance: 16.0,
            divider_line_color: 0,
            divider_line_thickness: 0.0,
            inset_start: 0.0,
            inset_end: 0.0,
            clip_to_rect: true,
        }
    }

    /// Strong elevated shadow for deeply scrolled spreadsheets and data grids.
    #[inline]
    pub const fn strong() -> Self {
        Self {
            width: 16.0,
            segments: 8,
            max_alpha: 0.65,
            color: IM_COL32_BLACK,
            falloff: ShadowFalloff::Exponential,
            scroll_fade_distance: 32.0,
            divider_line_color: im_col32(82, 92, 112, 255),
            divider_line_thickness: 1.0,
            inset_start: 0.0,
            inset_end: 0.0,
            clip_to_rect: true,
        }
    }

    /// Returns the scroll-modulated peak alpha in `[0.0, 1.0]`.
    #[inline]
    pub fn effective_alpha(&self, scroll_offset: f32) -> f32 {
        sanitize_unit(self.max_alpha)
            * compute_shadow_scroll_factor(scroll_offset, self.scroll_fade_distance)
    }

    /// Evaluates the packed RGBA color at normalized distance `t` (`0` = divider, `1` = tail).
    #[inline]
    pub fn color_at(&self, t: f32, scroll_offset: f32) -> u32 {
        let strength = self.effective_alpha(scroll_offset) * eval_shadow_falloff(t, self.falloff);
        let a = f32_to_u8_rounded(strength * 255.0);
        color_with_alpha(self.color, a)
    }
}

/// Geometric placement of a single freeze divider line.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FreezeDividerSpec {
    /// Axis coordinate of the divider (`x` for `Right`/`Left`, `y` for `Bottom`/`Top`).
    pub divider_pos: f32,
    /// Minimum coordinate along the perpendicular axis (`y_min` or `x_min`).
    pub span_min: f32,
    /// Maximum coordinate along the perpendicular axis (`y_max` or `x_max`).
    pub span_max: f32,
    /// Direction into which the shadow falls.
    pub side: ShadowSide,
    /// Current scroll offset along the axis crossing this divider (pixels, `>= 0`).
    pub scroll_offset: f32,
    /// Optional scissor clip rectangle restricting shadow emission.
    pub clip_rect: Option<Rect>,
}

impl FreezeDividerSpec {
    /// Creates a vertical divider spec casting a shadow rightward (`+X`).
    #[inline]
    pub const fn vertical(x: f32, y_min: f32, y_max: f32, scroll_x: f32) -> Self {
        Self {
            divider_pos: x,
            span_min: y_min,
            span_max: y_max,
            side: ShadowSide::Right,
            scroll_offset: scroll_x,
            clip_rect: None,
        }
    }

    /// Creates a horizontal divider spec casting a shadow downward (`+Y`).
    #[inline]
    pub const fn horizontal(y: f32, x_min: f32, x_max: f32, scroll_y: f32) -> Self {
        Self {
            divider_pos: y,
            span_min: x_min,
            span_max: x_max,
            side: ShadowSide::Bottom,
            scroll_offset: scroll_y,
            clip_rect: None,
        }
    }

    /// Attaches an optional scissor clip rectangle.
    #[inline]
    pub const fn with_clip(mut self, clip_rect: Rect) -> Self {
        self.clip_rect = Some(clip_rect);
        self
    }

    /// Overrides the shadow cast direction.
    #[inline]
    pub const fn with_side(mut self, side: ShadowSide) -> Self {
        self.side = side;
        self
    }
}

/// Evaluates the normalized shadow decay factor in `[0.0, 1.0]`.
///
/// Guarantees `eval_shadow_falloff(0.0, _) == 1.0`, `eval_shadow_falloff(1.0, _) == 0.0`,
/// and monotonic non-increasing decay for all curves.
#[inline]
pub fn eval_shadow_falloff(t: f32, curve: ShadowFalloff) -> f32 {
    let t = sanitize_unit(t);
    let inv = 1.0 - t;
    match curve {
        ShadowFalloff::Linear => inv,
        ShadowFalloff::Quadratic => inv * inv,
        ShadowFalloff::Smoothstep => 1.0 - (t * t * (3.0 - 2.0 * t)),
        ShadowFalloff::Exponential => {
            // Normalized exp(-4t) mapped exactly to [1.0, 0.0].
            const END: f32 = 0.018_315_64; // e^-4
            const INV_SPAN: f32 = 1.0 / (1.0 - END);
            (((-4.0 * t).exp() - END) * INV_SPAN).clamp(0.0, 1.0)
        }
    }
}

/// Computes the smooth scroll fade-in ramp factor in `[0.0, 1.0]`.
///
/// Returns `1.0` when `fade_distance <= 0.0` (shadow always visible).
#[inline]
pub fn compute_shadow_scroll_factor(scroll_offset: f32, fade_distance: f32) -> f32 {
    if fade_distance.is_nan() || fade_distance <= 0.0 {
        return 1.0;
    }
    let s = if scroll_offset.is_nan() {
        0.0
    } else {
        scroll_offset.abs()
    };
    let t = (s / fade_distance).clamp(0.0, 1.0);
    // Ease-out ramp so even a few pixels of scrolling give immediate depth feedback.
    t * (2.0 - t)
}

/// Computes the screen-space rectangle covering normalized band `[t0, t1]` of a shadow.
pub fn compute_shadow_band_rect(
    spec: &FreezeDividerSpec,
    t0: f32,
    t1: f32,
    width: f32,
    inset_start: f32,
    inset_end: f32,
) -> Rect {
    let w = sanitize_non_neg(width);
    let d0 = sanitize_unit(t0) * w;
    let d1 = sanitize_unit(t1) * w;
    let lo = spec.span_min + sanitize_non_neg(inset_start);
    let hi = spec.span_max - sanitize_non_neg(inset_end);

    match spec.side {
        ShadowSide::Right => Rect::from_coords(spec.divider_pos + d0, lo, spec.divider_pos + d1, hi),
        ShadowSide::Left => Rect::from_coords(spec.divider_pos - d1, lo, spec.divider_pos - d0, hi),
        ShadowSide::Bottom => {
            Rect::from_coords(lo, spec.divider_pos + d0, hi, spec.divider_pos + d1)
        }
        ShadowSide::Top => Rect::from_coords(lo, spec.divider_pos - d1, hi, spec.divider_pos - d0),
    }
}

/// Draws a multi-band gradient drop shadow along a frozen column or row divider.
///
/// Returns the number of gradient bands actually emitted onto `dl`.
/// Performs zero heap allocations.
pub fn draw_freeze_divider_shadow(
    dl: &mut DrawList,
    spec: &FreezeDividerSpec,
    config: &FreezeShadowConfig,
) -> usize {
    if !spec.divider_pos.is_finite()
        || !spec.span_min.is_finite()
        || !spec.span_max.is_finite()
    {
        return 0;
    }

    let inset_s = sanitize_non_neg(config.inset_start);
    let inset_e = sanitize_non_neg(config.inset_end);
    let lo = spec.span_min + inset_s;
    let hi = spec.span_max - inset_e;
    if lo >= hi {
        return 0;
    }

    let pushed_clip = if config.clip_to_rect
        && let Some(cr) = spec.clip_rect
    {
        if !is_valid_rect(cr) {
            return 0;
        }
        dl.push_clip_rect(cr.min, cr.max, true);
        true
    } else {
        false
    };

    let mut bands_emitted = 0_usize;
    let width = sanitize_non_neg(config.width);
    let peak_alpha = config.effective_alpha(spec.scroll_offset);

    if width > 0.0 && peak_alpha > 0.0 {
        let segs = config.segments.clamp(1, 32);
        let inv_segs = 1.0 / segs as f32;

        for i in 0..segs {
            let t0 = i as f32 * inv_segs;
            let t1 = (i + 1) as f32 * inv_segs;
            let band = compute_shadow_band_rect(spec, t0, t1, width, inset_s, inset_e);
            if !is_valid_rect(band) {
                continue;
            }
            let c_near = config.color_at(t0, spec.scroll_offset);
            let c_far = config.color_at(t1, spec.scroll_offset);
            if ((c_near | c_far) & IM_COL32_A_MASK) == 0 {
                continue;
            }

            let (ul, ur, br, bl) = match spec.side {
                ShadowSide::Right => (c_near, c_far, c_far, c_near),
                ShadowSide::Left => (c_far, c_near, c_near, c_far),
                ShadowSide::Bottom => (c_near, c_near, c_far, c_far),
                ShadowSide::Top => (c_far, c_far, c_near, c_near),
            };
            dl.add_rect_filled_multi_color(band.min, band.max, ul, ur, br, bl);
            bands_emitted += 1;
        }
    }

    // Optional crisp divider seam drawn directly on top of the shadow start edge.
    let line_alpha_factor = if config.scroll_fade_distance > 0.0 {
        // Keep a subtle line even at rest by mixing 0.55 base visibility + 0.45 scroll ramp.
        0.55 + 0.45 * compute_shadow_scroll_factor(spec.scroll_offset, config.scroll_fade_distance)
    } else {
        1.0
    };
    let line_col = color_mul_alpha(config.divider_line_color, line_alpha_factor);
    if (line_col & IM_COL32_A_MASK) != 0 && config.divider_line_thickness > 0.0 {
        let (p1, p2) = if spec.side.is_vertical_divider() {
            (
                Vec2::new(spec.divider_pos, lo),
                Vec2::new(spec.divider_pos, hi),
            )
        } else {
            (
                Vec2::new(lo, spec.divider_pos),
                Vec2::new(hi, spec.divider_pos),
            )
        };
        dl.add_line(p1, p2, line_col, config.divider_line_thickness);
    }

    if pushed_clip {
        dl.pop_clip_rect();
    }
    bands_emitted
}

/// Draws a soft bilinear corner shadow patch where a frozen column divider and
/// frozen row divider intersect.
pub fn draw_freeze_corner_shadow(
    dl: &mut DrawList,
    corner: Vec2,
    size: Vec2,
    config: &FreezeShadowConfig,
    scroll_x: f32,
    scroll_y: f32,
) -> bool {
    let w = sanitize_non_neg(size.x);
    let h = sanitize_non_neg(size.y);
    if w <= 0.0 || h <= 0.0 {
        return false;
    }
    let ax = config.effective_alpha(scroll_x);
    let ay = config.effective_alpha(scroll_y);
    let peak = ax.min(ay) * 0.75;
    if peak <= 0.0 {
        return false;
    }
    let rect = Rect::from_pos_size(corner, Vec2::new(w, h));
    if !is_valid_rect(rect) {
        return false;
    }
    let c_corner = color_with_alpha(config.color, f32_to_u8_rounded(peak * 255.0));
    let c_zero = color_with_alpha(config.color, 0);
    if (c_corner & IM_COL32_A_MASK) == 0 {
        return false;
    }
    dl.add_rect_filled_multi_color(rect.min, rect.max, c_corner, c_zero, c_zero, c_zero);
    true
}

/// Draws both frozen column and frozen row shadows (plus their intersection
/// corner patch) clipped cleanly to `table_inner`.
///
/// Returns the total number of gradient bands emitted across all dividers.
pub fn draw_table_freeze_shadows(
    dl: &mut DrawList,
    table_inner: Rect,
    frozen_x: Option<f32>,
    frozen_y: Option<f32>,
    scroll_x: f32,
    scroll_y: f32,
    config: &FreezeShadowConfig,
) -> usize {
    if !is_valid_rect(table_inner) {
        return 0;
    }
    let mut total = 0_usize;

    if let Some(fx) = frozen_x
        && fx >= table_inner.min.x
        && fx <= table_inner.max.x
    {
        let spec = FreezeDividerSpec::vertical(fx, table_inner.min.y, table_inner.max.y, scroll_x)
            .with_clip(table_inner);
        total += draw_freeze_divider_shadow(dl, &spec, config);
    }

    if let Some(fy) = frozen_y
        && fy >= table_inner.min.y
        && fy <= table_inner.max.y
    {
        let spec =
            FreezeDividerSpec::horizontal(fy, table_inner.min.x, table_inner.max.x, scroll_y)
                .with_clip(table_inner);
        total += draw_freeze_divider_shadow(dl, &spec, config);
    }

    if let (Some(fx), Some(fy)) = (frozen_x, frozen_y)
        && fx >= table_inner.min.x
        && fx < table_inner.max.x
        && fy >= table_inner.min.y
        && fy < table_inner.max.y
    {
        let sw = sanitize_non_neg(config.width).min(table_inner.max.x - fx);
        let sh = sanitize_non_neg(config.width).min(table_inner.max.y - fy);
        if draw_freeze_corner_shadow(
            dl,
            Vec2::new(fx, fy),
            Vec2::new(sw, sh),
            config,
            scroll_x,
            scroll_y,
        ) {
            total += 1;
        }
    }

    total
}

// ---------------------------------------------------------------------------
// Table outer chrome engine
// ---------------------------------------------------------------------------

/// Styling configuration for [`draw_table_outer_chrome`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TableChromeConfig {
    /// Optional backdrop fill behind the entire table (`0` disables).
    pub bg_color: u32,
    /// Outer perimeter border color (`0` disables).
    pub border_color: u32,
    /// Outer perimeter border thickness in pixels.
    pub border_thickness: f32,
    /// Optional subtle inner top bevel highlight (`0` disables).
    pub inner_highlight_color: u32,
    /// Outer drop shadow base color (`0` disables).
    pub outer_shadow_color: u32,
    /// Radial spread (in pixels) of the outer drop shadow layers.
    pub outer_shadow_spread: f32,
    /// Positional offset of the outer drop shadow (e.g. `(0.0, 2.0)`).
    pub outer_shadow_offset: Vec2,
    /// Number of concentric shadow rings emitted (`1..=8`).
    pub outer_shadow_segments: u32,
    /// Corner rounding applied to backdrop, borders, and shadows.
    pub rounding: f32,
    /// Corner rounding mask flags.
    pub corner_flags: DrawFlags,
    /// Table border flags honoring `BORDERS_OUTER_H` and `BORDERS_OUTER_V`.
    pub border_flags: TableFlags,
    /// Optional header strip fill behind the header row (`0` disables).
    pub header_strip_color: u32,
    /// Height (in pixels) of the header strip band (`0` disables).
    pub header_strip_height: f32,
    /// Optional horizontal separator line under the header strip (`0` disables).
    pub header_separator_color: u32,
    /// Thickness of the header separator line.
    pub header_separator_thickness: f32,
    /// Optional horizontal separator line above the footer region (`0` disables).
    pub footer_separator_color: u32,
    /// Height (in pixels) of the footer band (`0` disables).
    pub footer_height: f32,
    /// Optional colored accent bar drawn along the top outer edge (`0` disables).
    pub accent_top_bar_color: u32,
    /// Height (in pixels) of the top accent bar.
    pub accent_top_bar_height: f32,
    /// Focus ring color drawn outside `outer_rect` when `is_focused == true`.
    pub focus_outline_color: u32,
    /// Focus ring stroke thickness in pixels.
    pub focus_outline_thickness: f32,
    /// Outward offset separating the focus ring from `outer_rect`.
    pub focus_outline_offset: f32,
    /// When `true`, draws the focus outline ring.
    pub is_focused: bool,
}

impl Default for TableChromeConfig {
    #[inline]
    fn default() -> Self {
        Self::from_preset(ChromePreset::Subtle)
    }
}

impl TableChromeConfig {
    /// Constructs a chrome configuration from one of the built-in [`ChromePreset`]s.
    pub const fn from_preset(preset: ChromePreset) -> Self {
        match preset {
            ChromePreset::Subtle => Self {
                bg_color: im_col32(24, 26, 30, 255),
                border_color: im_col32(56, 62, 74, 255),
                border_thickness: 1.0,
                inner_highlight_color: 0,
                outer_shadow_color: 0,
                outer_shadow_spread: 0.0,
                outer_shadow_offset: Vec2::ZERO,
                outer_shadow_segments: 0,
                rounding: DEFAULT_OUTER_CORNER_ROUNDING,
                corner_flags: DrawFlags::ROUND_CORNERS_ALL,
                border_flags: TableFlags::BORDERS_OUTER,
                header_strip_color: im_col32(34, 38, 46, 255),
                header_strip_height: 0.0,
                header_separator_color: im_col32(66, 72, 86, 255),
                header_separator_thickness: 1.0,
                footer_separator_color: im_col32(56, 62, 74, 255),
                footer_height: 0.0,
                accent_top_bar_color: 0,
                accent_top_bar_height: 0.0,
                focus_outline_color: im_col32(82, 152, 240, 210),
                focus_outline_thickness: 1.5,
                focus_outline_offset: 1.0,
                is_focused: false,
            },
            ChromePreset::Elevated => Self {
                bg_color: im_col32(26, 28, 34, 255),
                border_color: im_col32(68, 76, 92, 255),
                border_thickness: 1.0,
                inner_highlight_color: im_col32(255, 255, 255, 22),
                outer_shadow_color: im_col32(0, 0, 0, 96),
                outer_shadow_spread: 10.0,
                outer_shadow_offset: Vec2::new(0.0, 2.0),
                outer_shadow_segments: 5,
                rounding: 5.0,
                corner_flags: DrawFlags::ROUND_CORNERS_ALL,
                border_flags: TableFlags::BORDERS_OUTER,
                header_strip_color: im_col32(38, 42, 52, 255),
                header_strip_height: 0.0,
                header_separator_color: im_col32(78, 86, 104, 255),
                header_separator_thickness: 1.0,
                footer_separator_color: im_col32(64, 70, 84, 255),
                footer_height: 0.0,
                accent_top_bar_color: im_col32(76, 146, 238, 220),
                accent_top_bar_height: 2.0,
                focus_outline_color: im_col32(96, 168, 255, 235),
                focus_outline_thickness: 2.0,
                focus_outline_offset: 1.5,
                is_focused: false,
            },
            ChromePreset::FlatBorder => Self {
                bg_color: im_col32(28, 30, 34, 255),
                border_color: im_col32(84, 88, 98, 255),
                border_thickness: 1.0,
                inner_highlight_color: 0,
                outer_shadow_color: 0,
                outer_shadow_spread: 0.0,
                outer_shadow_offset: Vec2::ZERO,
                outer_shadow_segments: 0,
                rounding: 0.0,
                corner_flags: DrawFlags::ROUND_CORNERS_NONE,
                border_flags: TableFlags::BORDERS_OUTER,
                header_strip_color: im_col32(42, 46, 54, 255),
                header_strip_height: 0.0,
                header_separator_color: im_col32(92, 96, 106, 255),
                header_separator_thickness: 1.0,
                footer_separator_color: im_col32(84, 88, 98, 255),
                footer_height: 0.0,
                accent_top_bar_color: 0,
                accent_top_bar_height: 0.0,
                focus_outline_color: im_col32(100, 160, 240, 200),
                focus_outline_thickness: 1.0,
                focus_outline_offset: 0.0,
                is_focused: false,
            },
            ChromePreset::HighContrast => Self {
                bg_color: im_col32(12, 12, 14, 255),
                border_color: IM_COL32_WHITE,
                border_thickness: 2.0,
                inner_highlight_color: im_col32(255, 255, 255, 48),
                outer_shadow_color: 0,
                outer_shadow_spread: 0.0,
                outer_shadow_offset: Vec2::ZERO,
                outer_shadow_segments: 0,
                rounding: 0.0,
                corner_flags: DrawFlags::ROUND_CORNERS_NONE,
                border_flags: TableFlags::BORDERS_OUTER,
                header_strip_color: im_col32(32, 34, 42, 255),
                header_strip_height: 0.0,
                header_separator_color: IM_COL32_WHITE,
                header_separator_thickness: 2.0,
                footer_separator_color: IM_COL32_WHITE,
                footer_height: 0.0,
                accent_top_bar_color: im_col32(255, 212, 48, 255),
                accent_top_bar_height: 2.0,
                focus_outline_color: im_col32(255, 224, 64, 255),
                focus_outline_thickness: 2.0,
                focus_outline_offset: 2.0,
                is_focused: false,
            },
        }
    }

    /// Sets the header strip height (clamped non-negative).
    #[inline]
    pub const fn with_header_height(mut self, height: f32) -> Self {
        self.header_strip_height = height;
        self
    }

    /// Sets the footer band height (clamped non-negative).
    #[inline]
    pub const fn with_footer_height(mut self, height: f32) -> Self {
        self.footer_height = height;
        self
    }

    /// Enables or disables the focus outline ring.
    #[inline]
    pub const fn with_focused(mut self, focused: bool) -> Self {
        self.is_focused = focused;
        self
    }
}

/// Computed layout sub-rectangles and border visibility derived from a
/// [`TableChromeConfig`] and table outer bounding rectangle.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct TableChromeMetrics {
    /// Original table outer rectangle.
    pub outer_rect: Rect,
    /// Inner body rectangle after deducting header strip, footer, and border inset.
    pub body_rect: Rect,
    /// Header strip rectangle (empty when `header_strip_height <= 0`).
    pub header_rect: Rect,
    /// Footer band rectangle (empty when `footer_height <= 0`).
    pub footer_rect: Rect,
    /// Bounding rectangle enclosing the outer drop shadow (equals `outer_rect` if none).
    pub shadow_bounds: Rect,
    /// Whether horizontal outer edges (top/bottom) are drawn.
    pub draw_outer_h: bool,
    /// Whether vertical outer edges (left/right) are drawn.
    pub draw_outer_v: bool,
}

/// Computes chrome geometry metrics without emitting any draw commands.
pub fn compute_table_chrome_metrics(
    outer_rect: Rect,
    config: &TableChromeConfig,
) -> TableChromeMetrics {
    let valid = is_valid_rect(outer_rect);
    let draw_outer_h = config.border_flags.contains(TableFlags::BORDERS_OUTER_H);
    let draw_outer_v = config.border_flags.contains(TableFlags::BORDERS_OUTER_V);

    if !valid {
        return TableChromeMetrics {
            outer_rect,
            body_rect: Rect::ZERO,
            header_rect: Rect::ZERO,
            footer_rect: Rect::ZERO,
            shadow_bounds: outer_rect,
            draw_outer_h,
            draw_outer_v,
        };
    }

    let bt = if (config.border_color & IM_COL32_A_MASK) != 0 {
        sanitize_non_neg(config.border_thickness)
    } else {
        0.0
    };
    let inset_x = if draw_outer_v { bt } else { 0.0 };
    let inset_y = if draw_outer_h { bt } else { 0.0 };

    let inner_min_x = (outer_rect.min.x + inset_x).min(outer_rect.max.x);
    let inner_max_x = (outer_rect.max.x - inset_x).max(inner_min_x);
    let inner_min_y = (outer_rect.min.y + inset_y).min(outer_rect.max.y);
    let inner_max_y = (outer_rect.max.y - inset_y).max(inner_min_y);
    let avail_h = (inner_max_y - inner_min_y).max(0.0);

    let header_h = sanitize_non_neg(config.header_strip_height).min(avail_h);
    let footer_h = sanitize_non_neg(config.footer_height).min((avail_h - header_h).max(0.0));

    let header_rect = if header_h > 0.0 {
        Rect::from_coords(inner_min_x, inner_min_y, inner_max_x, inner_min_y + header_h)
    } else {
        Rect::from_coords(inner_min_x, inner_min_y, inner_max_x, inner_min_y)
    };

    let footer_rect = if footer_h > 0.0 {
        Rect::from_coords(inner_min_x, inner_max_y - footer_h, inner_max_x, inner_max_y)
    } else {
        Rect::from_coords(inner_min_x, inner_max_y, inner_max_x, inner_max_y)
    };

    let body_rect = Rect::from_coords(
        inner_min_x,
        inner_min_y + header_h,
        inner_max_x,
        inner_max_y - footer_h,
    );

    let spread = if (config.outer_shadow_color & IM_COL32_A_MASK) != 0
        && config.outer_shadow_segments > 0
    {
        sanitize_non_neg(config.outer_shadow_spread)
    } else {
        0.0
    };
    let shadow_bounds = if spread > 0.0 {
        let shifted = outer_rect.translate(config.outer_shadow_offset).expand(spread);
        let mut union = outer_rect;
        union.add_rect(shifted);
        union
    } else {
        outer_rect
    };

    TableChromeMetrics {
        outer_rect,
        body_rect,
        header_rect,
        footer_rect,
        shadow_bounds,
        draw_outer_h,
        draw_outer_v,
    }
}

/// Emits concentric soft outer drop shadow rings around `outer_rect`.
///
/// Returns the number of shadow rings emitted.
pub fn draw_table_outer_shadow(
    dl: &mut DrawList,
    outer_rect: Rect,
    config: &TableChromeConfig,
) -> usize {
    if !is_valid_rect(outer_rect)
        || (config.outer_shadow_color & IM_COL32_A_MASK) == 0
        || config.outer_shadow_segments == 0
    {
        return 0;
    }
    let spread = sanitize_non_neg(config.outer_shadow_spread);
    if spread <= 0.0 {
        return 0;
    }

    let base_rect = outer_rect.translate(config.outer_shadow_offset);
    let segs = config.outer_shadow_segments.clamp(1, 12);
    let rounding = sanitize_non_neg(config.rounding);
    let mut emitted = 0_usize;

    // Draw outermost ring first with decreasing alpha toward the edge.
    for i in (0..segs).rev() {
        let frac = (i + 1) as f32 / segs as f32;
        let expand_px = spread * frac;
        let falloff = (1.0 - frac + 1.0 / segs as f32).clamp(0.0, 1.0);
        let ring_alpha = (falloff * falloff) / (segs as f32 * 0.55).max(1.0);
        let col = color_mul_alpha(config.outer_shadow_color, ring_alpha);
        if (col & IM_COL32_A_MASK) == 0 {
            continue;
        }
        let r = base_rect.expand(expand_px);
        let ring_rounding = if rounding >= 0.5 {
            rounding + expand_px * 0.5
        } else {
            0.0
        };
        let flags = if ring_rounding >= 0.5 {
            config.corner_flags
        } else {
            DrawFlags::ROUND_CORNERS_NONE
        };
        dl.add_rect_filled_ex(r.min, r.max, col, ring_rounding, flags);
        emitted += 1;
    }
    emitted
}

/// Renders the complete outer chrome framing a table rectangle: drop shadow,
/// backdrop fill, header backing strip, top accent bar, header/footer
/// separators, outer borders, inner bevel highlight, and optional focus ring.
pub fn draw_table_outer_chrome(
    dl: &mut DrawList,
    outer_rect: Rect,
    config: &TableChromeConfig,
) -> TableChromeMetrics {
    let metrics = compute_table_chrome_metrics(outer_rect, config);
    if !is_valid_rect(outer_rect) {
        return metrics;
    }

    let rounding = sanitize_non_neg(config.rounding);
    let corner_flags = if rounding >= 0.5 {
        config.corner_flags
    } else {
        DrawFlags::ROUND_CORNERS_NONE
    };

    // 1. Outer drop shadow behind everything else.
    draw_table_outer_shadow(dl, outer_rect, config);

    // 2. Backdrop fill.
    if (config.bg_color & IM_COL32_A_MASK) != 0 {
        dl.add_rect_filled_ex(
            outer_rect.min,
            outer_rect.max,
            config.bg_color,
            rounding,
            corner_flags,
        );
    }

    // 3. Header backing strip (rounded on top corners only).
    if is_valid_rect(metrics.header_rect) && (config.header_strip_color & IM_COL32_A_MASK) != 0 {
        let hdr_flags = if rounding >= 0.5 {
            corner_flags & DrawFlags::ROUND_CORNERS_TOP
        } else {
            DrawFlags::ROUND_CORNERS_NONE
        };
        let hdr_rounding = if hdr_flags.is_empty() { 0.0 } else { rounding };
        dl.add_rect_filled_ex(
            metrics.header_rect.min,
            metrics.header_rect.max,
            config.header_strip_color,
            hdr_rounding,
            if hdr_flags.is_empty() {
                DrawFlags::ROUND_CORNERS_NONE
            } else {
                hdr_flags
            },
        );
    }

    // 4. Optional colored accent bar across the top edge.
    let accent_h = sanitize_non_neg(config.accent_top_bar_height).min(outer_rect.height());
    if accent_h > 0.0 && (config.accent_top_bar_color & IM_COL32_A_MASK) != 0 {
        let inset_x = if rounding >= 0.5 {
            (rounding * 0.35).min(outer_rect.width() * 0.25)
        } else {
            0.0
        };
        let bar_min = Vec2::new(outer_rect.min.x + inset_x, outer_rect.min.y);
        let bar_max = Vec2::new(outer_rect.max.x - inset_x, outer_rect.min.y + accent_h);
        if bar_min.x < bar_max.x && bar_min.y < bar_max.y {
            dl.add_rect_filled(bar_min, bar_max, config.accent_top_bar_color);
        }
    }

    // 5. Header and footer horizontal separator lines.
    if metrics.header_rect.height() > 0.0
        && (config.header_separator_color & IM_COL32_A_MASK) != 0
        && config.header_separator_thickness > 0.0
    {
        let y = metrics.header_rect.max.y;
        dl.add_line(
            Vec2::new(outer_rect.min.x, y),
            Vec2::new(outer_rect.max.x, y),
            config.header_separator_color,
            config.header_separator_thickness,
        );
    }

    if metrics.footer_rect.height() > 0.0
        && (config.footer_separator_color & IM_COL32_A_MASK) != 0
        && config.header_separator_thickness > 0.0
    {
        let y = metrics.footer_rect.min.y;
        dl.add_line(
            Vec2::new(outer_rect.min.x, y),
            Vec2::new(outer_rect.max.x, y),
            config.footer_separator_color,
            config.header_separator_thickness,
        );
    }

    // 6. Inner top bevel highlight line.
    if (config.inner_highlight_color & IM_COL32_A_MASK) != 0 {
        let inset_x = rounding.max(1.0).min(outer_rect.width() * 0.45);
        let y = outer_rect.min.y + 1.0;
        if y < outer_rect.max.y {
            dl.add_line(
                Vec2::new(outer_rect.min.x + inset_x, y),
                Vec2::new(outer_rect.max.x - inset_x, y),
                config.inner_highlight_color,
                1.0,
            );
        }
    }

    // 7. Outer perimeter borders honoring TableFlags::BORDERS_OUTER_H / _V.
    if (config.border_color & IM_COL32_A_MASK) != 0 && config.border_thickness > 0.0 {
        if metrics.draw_outer_h && metrics.draw_outer_v {
            dl.add_rect_ex(
                outer_rect.min,
                outer_rect.max,
                config.border_color,
                rounding,
                corner_flags,
                config.border_thickness,
            );
        } else {
            if metrics.draw_outer_h {
                dl.add_line(
                    Vec2::new(outer_rect.min.x, outer_rect.min.y),
                    Vec2::new(outer_rect.max.x, outer_rect.min.y),
                    config.border_color,
                    config.border_thickness,
                );
                dl.add_line(
                    Vec2::new(outer_rect.min.x, outer_rect.max.y - config.border_thickness),
                    Vec2::new(outer_rect.max.x, outer_rect.max.y - config.border_thickness),
                    config.border_color,
                    config.border_thickness,
                );
            }
            if metrics.draw_outer_v {
                dl.add_line(
                    Vec2::new(outer_rect.min.x, outer_rect.min.y),
                    Vec2::new(outer_rect.min.x, outer_rect.max.y),
                    config.border_color,
                    config.border_thickness,
                );
                dl.add_line(
                    Vec2::new(outer_rect.max.x - config.border_thickness, outer_rect.min.y),
                    Vec2::new(outer_rect.max.x - config.border_thickness, outer_rect.max.y),
                    config.border_color,
                    config.border_thickness,
                );
            }
        }
    }

    // 8. Focus outline ring drawn outside the perimeter.
    if config.is_focused
        && (config.focus_outline_color & IM_COL32_A_MASK) != 0
        && config.focus_outline_thickness > 0.0
    {
        let off = sanitize_non_neg(config.focus_outline_offset);
        let focus_rect = outer_rect.expand(off);
        let focus_rounding = if rounding >= 0.5 { rounding + off } else { 0.0 };
        let focus_flags = if focus_rounding >= 0.5 {
            corner_flags
        } else {
            DrawFlags::ROUND_CORNERS_NONE
        };
        dl.add_rect_ex(
            focus_rect.min,
            focus_rect.max,
            config.focus_outline_color,
            focus_rounding,
            focus_flags,
            config.focus_outline_thickness,
        );
    }

    metrics
}

// ---------------------------------------------------------------------------
// Rotated / angled header label transform math & renderer
// ---------------------------------------------------------------------------

/// Clamps an angled header tilt angle (in radians) to
/// `[MIN_HEADER_ANGLE_RAD, MAX_HEADER_ANGLE_RAD]`, mapping NaN to `0.0`.
#[inline]
pub fn clamp_header_angle_rad(angle_rad: f32) -> f32 {
    if angle_rad.is_nan() {
        0.0
    } else {
        angle_rad.clamp(MIN_HEADER_ANGLE_RAD, MAX_HEADER_ANGLE_RAD)
    }
}

/// Orthonormal 2D transform basis for rendering and hit-testing rotated table
/// header labels in screen space (`+X` right, `+Y` down).
///
/// Convention:
/// - `angle_rad == 0.0`: upright horizontal text (`axis_x = (+1, 0)`, `axis_y = (0, +1)`).
/// - `angle_rad > 0.0`: slanted right (`/`), baseline climbs bottom-left → top-right
///   (`axis_x = (sin_a, -cos_a)` for non-zero tilt from vertical).
/// - `angle_rad < 0.0`: slanted left (`\`), baseline descends top-left → bottom-right
///   (`axis_x = (-sin_a, cos_a)` so text always reads left-to-right upright).
/// - `axis_y` is always `+90°` clockwise from `axis_x` (`(-axis_x.y, axis_x.x)`),
///   guaranteeing `axis_x.x * axis_y.y - axis_x.y * axis_y.x == +1.0` so glyph
///   quads never invert or mirror.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RotatedHeaderTransform {
    /// Clamped tilt angle from vertical in radians.
    pub angle_rad: f32,
    /// `angle_rad.cos()` (strictly positive over `[-85°, +85°]`).
    pub cos_a: f32,
    /// `angle_rad.sin()`.
    pub sin_a: f32,
    /// Horizontal slant slope `tan(angle_rad)` (`dx` per unit upward `dy`).
    pub slope: f32,
    /// Unit text advance direction along the header baseline.
    pub axis_x: Vec2,
    /// Unit downward-from-baseline glyph axis (`det([axis_x, axis_y]) == +1`).
    pub axis_y: Vec2,
    /// Screen-space origin corresponding to local `(0, 0)`.
    pub pivot: Vec2,
    /// `true` when `angle_rad < 0.0` (backslash `\` slant).
    pub is_negative: bool,
}

impl RotatedHeaderTransform {
    /// Builds a rotated header transform from an angle in radians and pivot point.
    #[inline]
    pub fn from_angle_rad(angle_rad: f32, pivot: Vec2) -> Self {
        let clamped = clamp_header_angle_rad(angle_rad);
        let sin_a = clamped.sin();
        let cos_a = clamped.cos();
        let slope = if cos_a.abs() > 1e-6 {
            sin_a / cos_a
        } else {
            0.0
        };
        let is_negative = clamped < 0.0;

        // When angle is essentially 0°, keep strictly upright horizontal text so
        // ordinary headers stay readable rather than rotating 90° vertically.
        let axis_x = if clamped.abs() < 1e-4 {
            Vec2::new(1.0, 0.0)
        } else if is_negative {
            // Reads top-left -> bottom-right along the `\` slant.
            Vec2::new(-sin_a, cos_a)
        } else {
            // Reads bottom-left -> top-right along the `/` slant.
            Vec2::new(sin_a, -cos_a)
        };
        let axis_y = Vec2::new(-axis_x.y, axis_x.x);

        Self {
            angle_rad: clamped,
            cos_a,
            sin_a,
            slope,
            axis_x,
            axis_y,
            pivot,
            is_negative,
        }
    }

    /// Builds a rotated header transform from an angle in degrees and pivot point.
    #[inline]
    pub fn from_angle_deg(angle_deg: f32, pivot: Vec2) -> Self {
        Self::from_angle_rad(angle_deg * (PI / 180.0), pivot)
    }

    /// Builds an unrotated identity transform anchored at `pivot`.
    #[inline]
    pub const fn identity(pivot: Vec2) -> Self {
        Self {
            angle_rad: 0.0,
            cos_a: 1.0,
            sin_a: 0.0,
            slope: 0.0,
            axis_x: Vec2::new(1.0, 0.0),
            axis_y: Vec2::new(0.0, 1.0),
            pivot,
            is_negative: false,
        }
    }

    /// Returns a copy of this transform with a different screen-space pivot.
    #[inline]
    pub const fn with_pivot(mut self, pivot: Vec2) -> Self {
        self.pivot = pivot;
        self
    }

    /// Returns the determinant of the 2x2 basis matrix (`+1.0` invariant).
    #[inline]
    pub fn determinant(&self) -> f32 {
        self.axis_x.x * self.axis_y.y - self.axis_x.y * self.axis_y.x
    }

    /// Transforms a local direction/offset vector (ignoring pivot translation).
    #[inline]
    pub fn transform_vector(&self, local: Vec2) -> Vec2 {
        self.axis_x * local.x + self.axis_y * local.y
    }

    /// Transforms a local point into screen space.
    #[inline]
    pub fn transform_point(&self, local: Vec2) -> Vec2 {
        self.pivot + self.transform_vector(local)
    }

    /// Exact orthonormal inverse mapping a screen-space point back to local space.
    #[inline]
    pub fn inverse_transform_point(&self, world: Vec2) -> Vec2 {
        let d = world - self.pivot;
        Vec2::new(d.dot(self.axis_x), d.dot(self.axis_y))
    }

    /// Transforms an axis-aligned local rectangle into clockwise screen-space
    /// quad corners `[TL, TR, BR, BL]`.
    #[inline]
    pub fn rotated_rect_corners(&self, local_rect: Rect) -> [Vec2; 4] {
        [
            self.transform_point(local_rect.tl()),
            self.transform_point(local_rect.tr()),
            self.transform_point(local_rect.br()),
            self.transform_point(local_rect.bl()),
        ]
    }

    /// Computes the tight axis-aligned bounding box enclosing `local_rect` after rotation.
    pub fn rotated_rect_aabb(&self, local_rect: Rect) -> Rect {
        let corners = self.rotated_rect_corners(local_rect);
        let mut aabb = Rect::new(corners[0], corners[0]);
        for &p in &corners[1..] {
            aabb.add_point(p);
        }
        aabb
    }

    /// Tests whether screen-space `world` falls inside `local_rect` (half-open).
    #[inline]
    pub fn point_in_rotated_rect(&self, world: Vec2, local_rect: Rect) -> bool {
        local_rect.contains(self.inverse_transform_point(world))
    }
}

/// Visual styling descriptor for [`draw_rotated_header_label`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RotatedHeaderStyle {
    /// Tilt angle from vertical in radians (clamped to `[-85°, +85°]`).
    pub angle_rad: f32,
    /// Label glyph color.
    pub text_color: u32,
    /// Slanted parallelogram cell fill color (`0` disables background fill).
    pub bg_color: u32,
    /// Slanted cell border stroke color (`0` disables border).
    pub border_color: u32,
    /// Slanted cell border thickness in pixels.
    pub border_thickness: f32,
    /// Baseline anchor alignment along the slanted strip.
    pub anchor: HeaderTextAnchor,
    /// Padding `(along_baseline, cross_baseline)` in pixels.
    pub padding: Vec2,
    /// Optional extra minimum row height override (`0.0` = use computed height).
    pub min_row_height: f32,
    /// When `true`, draws a faint guide line along the rotated text baseline.
    pub draw_baseline_guide: bool,
    /// Color used when `draw_baseline_guide` is enabled.
    pub baseline_guide_color: u32,
    /// Optional underline drawn directly under the rotated text (`0` disables).
    pub underline_color: u32,
    /// Thickness of the optional rotated underline.
    pub underline_thickness: f32,
    /// Optional maximum label width along the baseline (`0.0` = unlimited).
    /// When exceeded, text is truncated at a UTF-8 boundary and suffixed with `"..."`.
    pub max_text_width: f32,
    /// Optional upright sort indicator triangle near the top edge of the cell.
    pub sort_direction: SortDirection,
    /// Color of the sort direction triangle indicator.
    pub sort_icon_color: u32,
}

impl Default for RotatedHeaderStyle {
    #[inline]
    fn default() -> Self {
        Self {
            angle_rad: DEFAULT_HEADER_ANGLE_RAD,
            text_color: im_col32(236, 240, 246, 255),
            bg_color: im_col32(40, 44, 54, 255),
            border_color: im_col32(72, 78, 92, 255),
            border_thickness: 1.0,
            anchor: HeaderTextAnchor::BottomLeft,
            padding: Vec2::new(6.0, 2.0),
            min_row_height: 0.0,
            draw_baseline_guide: false,
            baseline_guide_color: im_col32(180, 196, 224, 96),
            underline_color: 0,
            underline_thickness: 1.0,
            max_text_width: 0.0,
            sort_direction: SortDirection::None,
            sort_icon_color: im_col32(236, 240, 246, 230),
        }
    }
}

impl RotatedHeaderStyle {
    /// Creates a style configured with `angle_deg` degrees of tilt.
    #[inline]
    pub fn with_angle_deg(mut self, angle_deg: f32) -> Self {
        self.angle_rad = clamp_header_angle_rad(angle_deg * (PI / 180.0));
        self
    }

    /// Sets the label anchor mode along the slanted strip.
    #[inline]
    pub const fn with_anchor(mut self, anchor: HeaderTextAnchor) -> Self {
        self.anchor = anchor;
        self
    }

    /// Enables or sets the max label width before UTF-8 ellipsis truncation.
    #[inline]
    pub const fn with_max_width(mut self, max_text_width: f32) -> Self {
        self.max_text_width = max_text_width;
        self
    }

    /// Sets the sort indicator arrow direction and color.
    #[inline]
    pub const fn with_sort(mut self, dir: SortDirection, icon_color: u32) -> Self {
        self.sort_direction = dir;
        self.sort_icon_color = icon_color;
        self
    }
}

/// Complete layout geometry produced for a single rotated table header cell.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RotatedHeaderLayout {
    /// Four corners of the slanted parallelogram `[TL, TR, BR, BL]` (clockwise).
    pub cell_quad: [Vec2; 4],
    /// Rotated text rendering origin anchored to the glyph top-left baseline start.
    pub text_origin: Vec2,
    /// Measured unrotated text dimensions `(width, height)`.
    pub text_size: Vec2,
    /// Orthonormal rotated basis anchored at `text_origin`.
    pub transform: RotatedHeaderTransform,
    /// Tight axis-aligned bounding rectangle enclosing `cell_quad`.
    pub aabb: Rect,
    /// Minimum vertical row height required to fit the full label without clipping.
    pub required_row_height: f32,
    /// Byte length of the visible slice of the label (excluding any `"..."` ellipsis).
    pub displayed_len: usize,
    /// `true` when the label was truncated to fit `max_text_width`.
    pub truncated: bool,
}

impl RotatedHeaderLayout {
    /// Returns the signed screen-space area of `cell_quad` (positive for CW).
    #[inline]
    pub fn signed_area(&self) -> f32 {
        quad_signed_area(&self.cell_quad)
    }

    /// Tests whether screen-space point `p` lies inside the slanted header cell.
    #[inline]
    pub fn contains_point(&self, p: Vec2) -> bool {
        let y_top = self.cell_quad[0].y;
        let y_bot = self.cell_quad[3].y;
        if p.y < y_top || p.y >= y_bot {
            return false;
        }
        let x_shift = (y_bot - p.y) * self.transform.slope;
        let min_x = self.cell_quad[3].x + x_shift;
        let max_x = self.cell_quad[2].x + x_shift;
        p.x >= min_x && p.x < max_x
    }
}

/// Computes the vertical row height needed to display a rotated label of
/// unrotated `text_size` tilted at `angle_rad` without clipping.
#[inline]
pub fn compute_rotated_header_min_height(
    text_size: Vec2,
    angle_rad: f32,
    padding: Vec2,
) -> f32 {
    let w = sanitize_non_neg(text_size.x);
    let h = sanitize_non_neg(text_size.y);
    let pad_along = sanitize_non_neg(padding.x);
    let pad_cross = sanitize_non_neg(padding.y);
    let clamped = clamp_header_angle_rad(angle_rad);
    if clamped.abs() < 1e-4 {
        return h + pad_cross * 2.0;
    }
    let cos_a = clamped.cos();
    let sin_a = clamped.sin().abs();
    (w + pad_along * 2.0) * cos_a + h * sin_a
}

/// Computes the parallelogram cell geometry and aligned text origin for a
/// rotated column header.
///
/// The bottom edge stays anchored to `[col_min_x, col_max_x]` at `y_bot` where
/// it meets the table body; the top edge shifts horizontally by
/// `(y_bot - y_top) * tan(angle_rad)`.
pub fn compute_rotated_header_layout(
    col_min_x: f32,
    col_max_x: f32,
    y_top: f32,
    y_bot: f32,
    text_size: Vec2,
    style: &RotatedHeaderStyle,
) -> RotatedHeaderLayout {
    let width = (col_max_x - col_min_x).max(0.0);
    let height = (y_bot - y_top).max(0.0);
    let base_transform = RotatedHeaderTransform::from_angle_rad(style.angle_rad, Vec2::ZERO);
    let offset_x = if base_transform.angle_rad.abs() < 1e-4 {
        0.0
    } else {
        height * base_transform.slope
    };

    let p_tl = Vec2::new(col_min_x + offset_x, y_top);
    let p_tr = Vec2::new(col_max_x + offset_x, y_top);
    let p_br = Vec2::new(col_max_x, y_bot);
    let p_bl = Vec2::new(col_min_x, y_bot);
    let cell_quad = [p_tl, p_tr, p_br, p_bl];

    let mut aabb = Rect::new(p_tl, p_tl);
    for &p in &cell_quad[1..] {
        aabb.add_point(p);
    }

    let pad_along = sanitize_non_neg(style.padding.x);
    let pad_cross = sanitize_non_neg(style.padding.y);
    let required_row_height =
        compute_rotated_header_min_height(text_size, base_transform.angle_rad, style.padding)
            .max(sanitize_non_neg(style.min_row_height));

    let text_origin = if base_transform.angle_rad.abs() < 1e-4 {
        // Upright horizontal header label placement.
        let slack_x = (width - text_size.x - pad_along * 2.0).max(0.0);
        let x = match style.anchor {
            HeaderTextAnchor::BottomLeft => col_min_x + pad_along,
            HeaderTextAnchor::Center => col_min_x + pad_along + slack_x * 0.5,
            HeaderTextAnchor::TopRight => col_min_x + pad_along + slack_x,
        };
        let y = y_top + ((height - text_size.y) * 0.5).max(pad_cross);
        Vec2::new(x, y)
    } else {
        let slant_len = if base_transform.cos_a > 0.0 {
            height / base_transform.cos_a
        } else {
            height
        };
        let along_slack = (slant_len - text_size.x - pad_along * 2.0).max(0.0);
        let align_frac = match style.anchor {
            HeaderTextAnchor::BottomLeft => 0.0,
            HeaderTextAnchor::Center => 0.5,
            HeaderTextAnchor::TopRight => 1.0,
        };

        if base_transform.is_negative {
            let p_top_mid = Vec2::new(0.5 * (p_tl.x + p_tr.x), y_top);
            let along = pad_along + (1.0 - align_frac) * along_slack;
            p_top_mid + base_transform.axis_x * along - base_transform.axis_y * (0.5 * text_size.y)
        } else {
            let p_bot_mid = Vec2::new(0.5 * (p_bl.x + p_br.x), y_bot);
            let along = pad_along + align_frac * along_slack;
            p_bot_mid + base_transform.axis_x * along - base_transform.axis_y * (0.5 * text_size.y)
        }
    };

    let transform = base_transform.with_pivot(text_origin);

    RotatedHeaderLayout {
        cell_quad,
        text_origin,
        text_size,
        transform,
        aabb,
        required_row_height,
        displayed_len: 0,
        truncated: false,
    }
}

/// Transforms a single glyph's local box into clockwise screen-space quad
/// corners `[TL, TR, BR, BL]`.
#[inline]
pub fn compute_rotated_glyph_quad(
    origin: Vec2,
    transform: &RotatedHeaderTransform,
    glyph: &FontGlyph,
    pen_x: f32,
    pen_y: f32,
) -> [Vec2; 4] {
    let x0 = pen_x + glyph.x0;
    let x1 = pen_x + glyph.x1;
    let y0 = pen_y + glyph.y0;
    let y1 = pen_y + glyph.y1;
    [
        origin + transform.axis_x * x0 + transform.axis_y * y0,
        origin + transform.axis_x * x1 + transform.axis_y * y0,
        origin + transform.axis_x * x1 + transform.axis_y * y1,
        origin + transform.axis_x * x0 + transform.axis_y * y1,
    ]
}

/// Computes the advance width of `text` using `atlas` glyphs (or fallback advance).
#[inline]
fn measure_line_width(atlas: &FontAtlas, text: &str) -> f32 {
    let mut w = 0.0_f32;
    for ch in text.chars() {
        if ch == '\r' || ch == '\n' {
            continue;
        }
        w += atlas
            .glyph(ch)
            .map_or(atlas.fallback_advance_x, |g| g.advance_x);
    }
    w
}

/// Truncates `text` at a valid UTF-8 character boundary so that the prefix plus
/// `"..."` fits within `max_width`.
///
/// Returns `(byte_len, truncated)`. When `max_width <= 0.0` or the full text
/// already fits, returns `(text.len(), false)`.
pub fn truncate_label_to_width(atlas: &FontAtlas, text: &str, max_width: f32) -> (usize, bool) {
    if max_width.is_nan() || max_width <= 0.0 || text.is_empty() {
        return (text.len(), false);
    }
    let full_w = measure_line_width(atlas, text);
    if full_w <= max_width {
        return (text.len(), false);
    }

    let ellipsis_w = measure_line_width(atlas, ELLIPSIS);
    let budget = (max_width - ellipsis_w).max(0.0);
    if budget <= 0.0 {
        return (0, true);
    }

    let mut acc = 0.0_f32;
    let mut last_ok = 0_usize;
    for (byte_idx, ch) in text.char_indices() {
        let adv = atlas
            .glyph(ch)
            .map_or(atlas.fallback_advance_x, |g| g.advance_x);
        if acc + adv > budget {
            break;
        }
        acc += adv;
        last_ok = byte_idx + ch.len_utf8();
    }
    (last_ok, true)
}

/// Emits a single glyph sequence rotated along `transform` using `atlas`.
fn emit_rotated_str(
    dl: &mut DrawList,
    atlas: &FontAtlas,
    origin: Vec2,
    transform: &RotatedHeaderTransform,
    col: u32,
    text: &str,
    pen_x: &mut f32,
    pen_y: f32,
) {
    for ch in text.chars() {
        if ch == '\r' {
            continue;
        }
        if let Some(g) = atlas.glyph(ch) {
            if g.x1 > g.x0 && g.y1 > g.y0 {
                let [a, b, c, d] = compute_rotated_glyph_quad(origin, transform, g, *pen_x, pen_y);
                dl.prim_reserve(6, 4);
                dl.prim_quad_uv(
                    a,
                    b,
                    c,
                    d,
                    Vec2::new(g.u0, g.v0),
                    Vec2::new(g.u1, g.v0),
                    Vec2::new(g.u1, g.v1),
                    Vec2::new(g.u0, g.v1),
                    col,
                );
            }
            *pen_x += g.advance_x;
        } else {
            *pen_x += atlas.fallback_advance_x;
        }
    }
}

/// Draws a rotated or angled column header cell and label onto `dl`.
///
/// Features:
/// - Strips Dear ImGui `##id` suffixes via [`find_rendered_text_end`].
/// - Draws optional slanted parallelogram fill and crisp perimeter border.
/// - Applies UTF-8 safe ellipsis truncation when `style.max_text_width > 0.0`.
/// - Emits rotated glyph quads preserving clockwise winding (`det == +1`).
/// - Draws optional baseline guide, rotated underline, and upright sort triangle.
/// - Safe when `atlas.glyphs` is empty (computes full layout and draws chrome/guides).
pub fn draw_rotated_header_label(
    dl: &mut DrawList,
    atlas: &FontAtlas,
    cell_rect: Rect,
    label: &str,
    style: &RotatedHeaderStyle,
) -> RotatedHeaderLayout {
    let visible = find_rendered_text_end(label);
    let (trunc_len, truncated) = truncate_label_to_width(atlas, visible, style.max_text_width);
    let prefix = &visible[..trunc_len];

    let prefix_w = measure_line_width(atlas, prefix);
    let ellipsis_w = if truncated {
        measure_line_width(atlas, ELLIPSIS)
    } else {
        0.0
    };
    let text_size = Vec2::new(prefix_w + ellipsis_w, atlas.font_size);

    let mut layout = compute_rotated_header_layout(
        cell_rect.min.x,
        cell_rect.max.x,
        cell_rect.min.y,
        cell_rect.max.y,
        text_size,
        style,
    );
    layout.displayed_len = trunc_len;
    layout.truncated = truncated;

    // 1. Slanted cell background fill.
    if (style.bg_color & IM_COL32_A_MASK) != 0 && layout.signed_area() > 0.0 {
        dl.add_convex_poly_filled(&layout.cell_quad, style.bg_color);
    }

    // 2. Slanted cell border outline.
    if (style.border_color & IM_COL32_A_MASK) != 0
        && style.border_thickness > 0.0
        && layout.signed_area() > 0.0
    {
        dl.add_polyline(
            &layout.cell_quad,
            style.border_color,
            DrawFlags::CLOSED,
            style.border_thickness,
        );
    }

    // 3. Optional faint baseline guide line running across the slanted strip.
    if style.draw_baseline_guide && (style.baseline_guide_color & IM_COL32_A_MASK) != 0 {
        let p0 = layout.text_origin + layout.transform.axis_y * atlas.font_size;
        let p1 = p0 + layout.transform.axis_x * text_size.x.max(12.0);
        dl.add_line(p0, p1, style.baseline_guide_color, 1.0);
    }

    // 4. Optional rotated underline beneath label text.
    if (style.underline_color & IM_COL32_A_MASK) != 0
        && style.underline_thickness > 0.0
        && text_size.x > 0.0
    {
        let u0 = layout.text_origin + layout.transform.axis_y * (atlas.font_size + 1.0);
        let u1 = u0 + layout.transform.axis_x * text_size.x;
        dl.add_line(u0, u1, style.underline_color, style.underline_thickness);
    }

    // 5. Rotated text glyph quads (zero allocation).
    if (!prefix.is_empty() || truncated)
        && (style.text_color & IM_COL32_A_MASK) != 0
        && !atlas.glyphs.is_empty()
    {
        let pushed_tex = atlas.tex_id != dl.current_texture_id();
        if pushed_tex {
            dl.push_texture_id(atlas.tex_id);
        }
        let mut pen_x = 0.0_f32;
        emit_rotated_str(
            dl,
            atlas,
            layout.text_origin,
            &layout.transform,
            style.text_color,
            prefix,
            &mut pen_x,
            0.0,
        );
        if truncated {
            emit_rotated_str(
                dl,
                atlas,
                layout.text_origin,
                &layout.transform,
                style.text_color,
                ELLIPSIS,
                &mut pen_x,
                0.0,
            );
        }
        if pushed_tex {
            dl.pop_texture_id();
        }
    }

    // 6. Optional upright sort direction triangle near top edge of slanted cell.
    if style.sort_direction != SortDirection::None
        && (style.sort_icon_color & IM_COL32_A_MASK) != 0
        && cell_rect.width() > 0.0
        && cell_rect.height() > 0.0
    {
        let r = 3.5_f32
            .min(cell_rect.width() * 0.30)
            .min(cell_rect.height() * 0.22);
        if r > 0.5 {
            let cy = (cell_rect.min.y + 4.0 + r).min(0.5 * (cell_rect.min.y + cell_rect.max.y));
            let x_shift = (cell_rect.max.y - cy) * layout.transform.slope;
            let cx = 0.5 * (cell_rect.min.x + cell_rect.max.x) + x_shift;
            let (p0, p1, p2) = match style.sort_direction {
                SortDirection::Ascending => (
                    Vec2::new(cx, cy - r),
                    Vec2::new(cx + r, cy + r * 0.75),
                    Vec2::new(cx - r, cy + r * 0.75),
                ),
                SortDirection::Descending => (
                    Vec2::new(cx - r, cy - r * 0.75),
                    Vec2::new(cx + r, cy - r * 0.75),
                    Vec2::new(cx, cy + r),
                ),
                SortDirection::None => unreachable!(),
            };
            dl.add_triangle_filled(p0, p1, p2, style.sort_icon_color);
        }
    }

    layout
}

/// Draws adjacent slanted header cell backgrounds and borders for a full row
/// of columns in one pass.
///
/// Returns the number of non-degenerate columns emitted.
#[allow(clippy::too_many_arguments)]
pub fn draw_rotated_header_row_bg(
    dl: &mut DrawList,
    col_ranges: &[(f32, f32)],
    y_top: f32,
    y_bot: f32,
    angle_rad: f32,
    bg_colors: &[u32],
    default_bg: u32,
    border_color: u32,
    border_thickness: f32,
) -> usize {
    if col_ranges.is_empty() || y_top >= y_bot {
        return 0;
    }
    let transform = RotatedHeaderTransform::from_angle_rad(angle_rad, Vec2::ZERO);
    let offset_x = if transform.angle_rad.abs() < 1e-4 {
        0.0
    } else {
        (y_bot - y_top) * transform.slope
    };

    let mut drawn = 0_usize;
    for (idx, &(min_x, max_x)) in col_ranges.iter().enumerate() {
        if max_x <= min_x {
            continue;
        }
        let quad = [
            Vec2::new(min_x + offset_x, y_top),
            Vec2::new(max_x + offset_x, y_top),
            Vec2::new(max_x, y_bot),
            Vec2::new(min_x, y_bot),
        ];
        let bg = bg_colors.get(idx).copied().unwrap_or(default_bg);
        if (bg & IM_COL32_A_MASK) != 0 {
            dl.add_convex_poly_filled(&quad, bg);
        }
        if (border_color & IM_COL32_A_MASK) != 0 && border_thickness > 0.0 {
            dl.add_polyline(&quad, border_color, DrawFlags::CLOSED, border_thickness);
        }
        drawn += 1;
    }
    drawn
}

// ---------------------------------------------------------------------------
// Decoration pass summary
// ---------------------------------------------------------------------------

/// Lightweight telemetry snapshot produced by a table decoration pass.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TableDecorationStats {
    /// Vertices appended to the `DrawList` during the pass.
    pub vertices_added: usize,
    /// Indices appended to the `DrawList` during the pass.
    pub indices_added: usize,
    /// Number of gradient shadow bands emitted.
    pub shadow_bands: usize,
    /// Number of header cells emitted.
    pub headers_drawn: usize,
    /// Number of row background bands emitted.
    pub rows_drawn: usize,
    /// Number of cell highlights emitted.
    pub highlights_drawn: usize,
}

impl TableDecorationStats {
    /// Computes vertex/index deltas relative to a captured baseline.
    #[inline]
    pub fn delta_from(dl: &DrawList, before_vtx: usize, before_idx: usize) -> (usize, usize) {
        (
            dl.vtx_buffer.len().saturating_sub(before_vtx),
            dl.idx_buffer.len().saturating_sub(before_idx),
        )
    }
}

/// Ensures a transparent sentinel helper doesn't require callers to import `IM_COL32_BLACK_TRANS`.
#[inline]
pub const fn transparent_color() -> u32 {
    IM_COL32_BLACK_TRANS
}

/// Re-exports `lerp_color_u32` convenience for smooth row transition animations.
#[inline]
pub fn lerp_row_color(from: u32, to: u32, t: f32) -> u32 {
    lerp_color_u32(from, to, sanitize_unit(t))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_draw_list() -> DrawList {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        dl
    }

    fn test_atlas() -> FontAtlas {
        let mut atlas = FontAtlas::new();
        atlas.tex_id = 42;
        atlas.font_size = 14.0;
        atlas.fallback_advance_x = 7.0;
        for ch in (' '..='~').chain(['é', 'ü', 'Ω', '中'].into_iter()) {
            let adv = if ch == 'i' || ch == '.' { 4.0 } else { 8.0 };
            atlas.glyphs.insert(
                ch,
                FontGlyph {
                    codepoint: ch,
                    advance_x: adv,
                    x0: 0.0,
                    y0: 1.0,
                    x1: adv - 1.0,
                    y1: 12.0,
                    u0: 0.1,
                    v0: 0.2,
                    u1: 0.3,
                    v1: 0.4,
                },
            );
        }
        atlas
    }

    fn assert_draw_list_valid(dl: &DrawList) {
        let vtx_len = dl.vtx_buffer.len();
        for (i, v) in dl.vtx_buffer.iter().enumerate() {
            assert!(
                v.pos[0].is_finite() && v.pos[1].is_finite(),
                "vertex {i} has non-finite pos: {:?}",
                v.pos
            );
            assert!(
                v.uv[0].is_finite() && v.uv[1].is_finite(),
                "vertex {i} has non-finite uv: {:?}",
                v.uv
            );
        }
        for (i, &idx) in dl.idx_buffer.iter().enumerate() {
            assert!(
                (idx as usize) < vtx_len,
                "index {i} = {idx} out of bounds (vtx_len={vtx_len})"
            );
        }
        let mut total_elems = 0_usize;
        for cmd in &dl.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(
                end <= dl.idx_buffer.len(),
                "cmd range {}..{} exceeds idx_buffer len {}",
                cmd.idx_offset,
                end,
                dl.idx_buffer.len()
            );
            total_elems += cmd.elem_count as usize;
        }
        assert_eq!(total_elems, dl.idx_buffer.len());
    }

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    // -----------------------------------------------------------------------
    // Row striping & color blending tests
    // -----------------------------------------------------------------------

    #[test]
    fn stripe_parity_group_and_phase() {
        // Group size 1, phase 0
        assert!(!is_alt_stripe_row(0, 1, 0));
        assert!(is_alt_stripe_row(1, 1, 0));
        assert!(!is_alt_stripe_row(2, 1, 0));
        assert!(is_alt_stripe_row(-1, 1, 0));
        assert!(!is_alt_stripe_row(-2, 1, 0));

        // Group size 2
        assert!(!is_alt_stripe_row(0, 2, 0));
        assert!(!is_alt_stripe_row(1, 2, 0));
        assert!(is_alt_stripe_row(2, 2, 0));
        assert!(is_alt_stripe_row(3, 2, 0));
        assert!(!is_alt_stripe_row(4, 2, 0));
        assert!(is_alt_stripe_row(-1, 2, 0));
        assert!(is_alt_stripe_row(-2, 2, 0));
        assert!(!is_alt_stripe_row(-3, 2, 0));

        // Phase shift
        assert!(is_alt_stripe_row(0, 1, 1));
        assert!(!is_alt_stripe_row(1, 1, 1));

        // Disabled (group_size == 0)
        assert!(!is_alt_stripe_row(0, 0, 0));
        assert!(!is_alt_stripe_row(1, 0, 0));
        assert!(!is_alt_stripe_row(5, 0, 3));
    }

    #[test]
    fn row_stripe_config_presets_and_contrast() {
        let dark = RowStripeConfig::dark_theme();
        let light = RowStripeConfig::light_theme();
        let hc = RowStripeConfig::high_contrast();

        assert!(dark.is_striped());
        assert!(light.is_striped());
        assert!(hc.is_striped());

        let disabled = dark.with_group_size(0);
        assert!(!disabled.is_striped());

        let same_col = dark.with_colors(IM_COL32_BLACK, IM_COL32_BLACK);
        assert!(!same_col.is_striped());

        assert!(contrast_ratio(IM_COL32_WHITE, IM_COL32_BLACK) > 20.9);
        assert!(approx_eq(contrast_ratio(IM_COL32_BLACK, IM_COL32_BLACK), 1.0, 1e-4));
        assert!(contrast_ratio(IM_COL32_WHITE, dark.base_color) > 10.0);
        assert!(contrast_ratio(IM_COL32_BLACK, light.base_color) > 18.0);
    }

    #[test]
    fn compute_row_bg_zebra_and_targets() {
        let cfg = RowStripeConfig::dark_theme();
        assert_eq!(
            compute_row_bg_color(0, &cfg, TableBgTarget::None, 0, false, false),
            cfg.base_color
        );
        assert_eq!(
            compute_row_bg_color(1, &cfg, TableBgTarget::None, 0, false, false),
            cfg.alt_color
        );

        // Opaque RowBg0 replaces zebra completely.
        let red = im_col32(200, 40, 40, 255);
        assert_eq!(
            compute_row_bg_color(1, &cfg, TableBgTarget::RowBg0, red, false, false),
            red
        );

        // Semi-transparent RowBg1 blends over zebra base.
        let tint = im_col32(255, 255, 255, 128);
        let blended = compute_row_bg_color(0, &cfg, TableBgTarget::RowBg1, tint, false, false);
        assert!(im_col32_r(blended) > im_col32_r(cfg.base_color));
        assert!(im_col32_r(blended) < 255);
        assert_eq!(im_col32_a(blended), 255);

        // CellBg blends over hover+selected tints.
        let cell_green = im_col32(0, 255, 0, 128);
        let row_only = compute_row_bg_color(0, &cfg, TableBgTarget::None, 0, true, true);
        let with_cell = compute_row_bg_color(0, &cfg, TableBgTarget::CellBg, cell_green, true, true);
        assert!(im_col32_g(with_cell) > im_col32_g(row_only));
    }

    #[test]
    fn compute_row_bg_hover_selected_stacking_and_alpha_mul() {
        let mut cfg = RowStripeConfig::dark_theme();
        cfg.hover_color = im_col32(255, 0, 0, 100);
        cfg.selected_color = im_col32(0, 0, 255, 120);

        let plain = compute_row_bg_color(0, &cfg, TableBgTarget::None, 0, false, false);
        let hov = compute_row_bg_color(0, &cfg, TableBgTarget::None, 0, true, false);
        let sel = compute_row_bg_color(0, &cfg, TableBgTarget::None, 0, false, true);
        let both = compute_row_bg_color(0, &cfg, TableBgTarget::None, 0, true, true);

        assert!(im_col32_r(hov) > im_col32_r(plain));
        assert!(im_col32_b(sel) > im_col32_b(plain));
        assert!(im_col32_r(both) > im_col32_r(sel));
        assert!(im_col32_b(both) < im_col32_b(sel));

        // NaN alpha multiplier safely zeroes overlay contribution.
        cfg.hover_alpha_mul = f32::NAN;
        assert_eq!(
            compute_row_bg_color(0, &cfg, TableBgTarget::None, 0, true, false),
            plain
        );

        // Preserve alpha mode works with translucent base colors.
        cfg.base_color = im_col32(20, 20, 20, 100);
        cfg.hover_alpha_mul = 1.0;
        cfg.preserve_alpha = true;
        let trans_hov = compute_row_bg_color(0, &cfg, TableBgTarget::None, 0, true, false);
        assert!(im_col32_a(trans_hov) > 100);
        assert!(im_col32_a(trans_hov) < 255);
    }

    #[test]
    fn compute_row_bg_ex_active_focused_disabled() {
        let cfg = RowStripeConfig::dark_theme();
        let base_in = RowBgInput::for_row(0);
        let active_in = base_in.with_active(true);
        let focused_in = base_in.with_focused(true);
        let disabled_in = base_in.with_disabled(true);

        let c_base = compute_row_bg_color_ex(&cfg, &base_in);
        let c_active = compute_row_bg_color_ex(&cfg, &active_in);
        let c_focused = compute_row_bg_color_ex(&cfg, &focused_in);
        let c_disabled = compute_row_bg_color_ex(&cfg, &disabled_in);

        assert_ne!(c_base, c_active);
        assert_ne!(c_base, c_focused);
        assert!(im_col32_a(c_disabled) < im_col32_a(c_base));
        assert_eq!(transparent_color(), IM_COL32_BLACK_TRANS);
    }

    #[test]
    fn blend_modes_additive_multiply_opaque() {
        let dst = im_col32(100, 120, 140, 255);
        let src = im_col32(100, 200, 50, 128);

        let add = blend_decor_color(dst, src, HighlightBlendMode::Additive, true);
        assert!(im_col32_r(add) > 100);
        assert!(im_col32_g(add) > 120);
        assert_eq!(im_col32_a(add), 255);

        let mul = blend_decor_color(dst, src, HighlightBlendMode::Multiply, true);
        assert!(im_col32_r(mul) < 100);
        assert!(im_col32_b(mul) < 140);

        let opq = blend_decor_color(
            im_col32(10, 20, 30, 64),
            0,
            HighlightBlendMode::OpaqueOver,
            false,
        );
        assert_eq!(im_col32_a(opq), 255);

        let lerped = lerp_row_color(IM_COL32_BLACK, IM_COL32_WHITE, 0.5);
        assert!((im_col32_r(lerped) as i32 - 128).abs() <= 1);
    }

    #[test]
    fn cell_highlight_matching_pulse_and_draw() {
        let mut h = CellHighlight::cell_focus(
            3,
            2,
            im_col32(80, 160, 255, 80),
            im_col32(80, 160, 255, 255),
        );
        assert!(h.matches(3, 2));
        assert!(!h.matches(3, 1));
        assert!(!h.matches(2, 2));

        // Wildcard row match
        let col_hl = CellHighlight::fill(-1, 4, im_col32(255, 0, 0, 60));
        assert!(col_hl.matches(0, 4));
        assert!(col_hl.matches(99, 4));
        assert!(!col_hl.matches(0, 3));

        // Pulse modulation reduces alpha at phase=0.5
        assert!(approx_eq(h.pulse_factor(), 1.0, 1e-5));
        h.pulse_phase = 0.5;
        assert!(approx_eq(h.pulse_factor(), 0.55, 1e-4));
        assert!(im_col32_a(h.effective_fill_color()) < im_col32_a(h.fill_color));

        // Disabled highlight returns zero colors and never matches
        h.enabled = false;
        assert!(!h.matches(3, 2));
        assert_eq!(h.effective_fill_color(), 0);
        assert_eq!(h.effective_border_color(), 0);

        // Draw fill + outline + focus ring + row band
        let mut dl = test_draw_list();
        let cfg = RowStripeConfig::dark_theme();
        let rect = Rect::from_coords(10.0, 20.0, 110.0, 44.0);
        let row_col = draw_row_bg_band(&mut dl, rect, 1, &cfg, TableBgTarget::None, 0, true, false);
        assert_eq!(row_col, compute_row_bg_color(1, &cfg, TableBgTarget::None, 0, true, false));
        let vtx_after_row = dl.vtx_buffer.len();

        let search = CellHighlight::search_match(1, 0);
        draw_cell_highlight(&mut dl, rect, &search, row_col);
        assert!(dl.vtx_buffer.len() > vtx_after_row);
        assert_ne!(compute_cell_bg_color(row_col, &search), row_col);

        draw_row_focus_ring(&mut dl, rect, IM_COL32_WHITE, 1.5, 2.0);
        assert_draw_list_valid(&dl);
    }

    // -----------------------------------------------------------------------
    // Freeze divider shadow tests
    // -----------------------------------------------------------------------

    #[test]
    fn shadow_falloff_endpoints_and_monotonicity() {
        let curves = [
            ShadowFalloff::Linear,
            ShadowFalloff::Quadratic,
            ShadowFalloff::Smoothstep,
            ShadowFalloff::Exponential,
        ];
        for curve in curves {
            assert!(approx_eq(eval_shadow_falloff(0.0, curve), 1.0, 1e-4));
            assert!(approx_eq(eval_shadow_falloff(1.0, curve), 0.0, 1e-4));
            assert!(approx_eq(eval_shadow_falloff(-0.5, curve), 1.0, 1e-4));
            assert!(approx_eq(eval_shadow_falloff(1.5, curve), 0.0, 1e-4));
            assert!(approx_eq(eval_shadow_falloff(f32::NAN, curve), 1.0, 1e-4));

            let mut prev = 1.0_f32;
            for step in 1..=20 {
                let t = step as f32 / 20.0;
                let v = eval_shadow_falloff(t, curve);
                assert!(v <= prev + 1e-6, "curve {curve:?} not monotonic at t={t}");
                assert!((0.0..=1.0).contains(&v));
                prev = v;
            }
        }
    }

    #[test]
    fn shadow_scroll_fade_ramp() {
        assert!(approx_eq(compute_shadow_scroll_factor(0.0, 0.0), 1.0, 1e-5));
        assert!(approx_eq(compute_shadow_scroll_factor(0.0, 24.0), 0.0, 1e-5));
        assert!(approx_eq(compute_shadow_scroll_factor(24.0, 24.0), 1.0, 1e-5));
        assert!(approx_eq(compute_shadow_scroll_factor(100.0, 24.0), 1.0, 1e-5));
        let mid = compute_shadow_scroll_factor(12.0, 24.0);
        assert!(mid > 0.5 && mid < 1.0);
    }

    #[test]
    fn draw_freeze_divider_shadow_all_sides_and_scroll_gate() {
        let cfg = FreezeShadowConfig::for_dark_theme();
        let clip = Rect::from_coords(0.0, 0.0, 300.0, 200.0);

        // Zero scroll emits zero shadow bands when fade distance > 0.
        let mut dl_zero = test_draw_list();
        let spec_zero = FreezeDividerSpec::vertical(80.0, 0.0, 200.0, 0.0).with_clip(clip);
        let bands_zero = draw_freeze_divider_shadow(&mut dl_zero, &spec_zero, &cfg);
        assert_eq!(bands_zero, 0);
        assert_draw_list_valid(&dl_zero);

        // All 4 sides emit exact segment counts and keep monotonically decreasing alpha.
        for side in [
            ShadowSide::Right,
            ShadowSide::Left,
            ShadowSide::Bottom,
            ShadowSide::Top,
        ] {
            let mut dl = test_draw_list();
            let spec = FreezeDividerSpec {
                divider_pos: 100.0,
                span_min: 10.0,
                span_max: 190.0,
                side,
                scroll_offset: 30.0,
                clip_rect: Some(clip),
            };
            let bands = draw_freeze_divider_shadow(&mut dl, &spec, &cfg);
            assert_eq!(bands, cfg.segments as usize);
            assert_draw_list_valid(&dl);
        }

        // Combined table freeze shadows emit vertical + horizontal + corner patch.
        let mut dl_both = test_draw_list();
        let total = draw_table_freeze_shadows(
            &mut dl_both,
            clip,
            Some(90.0),
            Some(40.0),
            30.0,
            30.0,
            &cfg,
        );
        assert_eq!(total, cfg.segments as usize * 2 + 1);
        assert_draw_list_valid(&dl_both);

        // Degenerate span emits nothing.
        let mut dl_deg = test_draw_list();
        let spec_deg = FreezeDividerSpec::vertical(80.0, 100.0, 100.0, 50.0);
        assert_eq!(draw_freeze_divider_shadow(&mut dl_deg, &spec_deg, &cfg), 0);
        assert!(dl_deg.vtx_buffer.is_empty());
    }

    #[test]
    fn shadow_band_rect_geometry_all_directions() {
        let right = compute_shadow_band_rect(
            &FreezeDividerSpec::vertical(50.0, 0.0, 100.0, 10.0),
            0.0,
            0.5,
            10.0,
            2.0,
            4.0,
        );
        assert_eq!(right, Rect::from_coords(50.0, 2.0, 55.0, 96.0));

        let left = compute_shadow_band_rect(
            &FreezeDividerSpec::vertical(50.0, 0.0, 100.0, 10.0).with_side(ShadowSide::Left),
            0.0,
            0.5,
            10.0,
            0.0,
            0.0,
        );
        assert_eq!(left, Rect::from_coords(45.0, 0.0, 50.0, 100.0));

        let bottom = compute_shadow_band_rect(
            &FreezeDividerSpec::horizontal(40.0, 0.0, 200.0, 10.0),
            0.5,
            1.0,
            12.0,
            0.0,
            0.0,
        );
        assert_eq!(bottom, Rect::from_coords(0.0, 46.0, 200.0, 52.0));

        let top = compute_shadow_band_rect(
            &FreezeDividerSpec::horizontal(40.0, 0.0, 200.0, 10.0).with_side(ShadowSide::Top),
            0.0,
            1.0,
            12.0,
            0.0,
            0.0,
        );
        assert_eq!(top, Rect::from_coords(0.0, 28.0, 200.0, 40.0));
    }

    // -----------------------------------------------------------------------
    // Outer chrome tests
    // -----------------------------------------------------------------------

    #[test]
    fn table_chrome_metrics_and_presets() {
        let outer = Rect::from_coords(20.0, 30.0, 420.0, 330.0);
        let cfg = TableChromeConfig::from_preset(ChromePreset::Elevated)
            .with_header_height(28.0)
            .with_footer_height(22.0)
            .with_focused(true);

        let m = compute_table_chrome_metrics(outer, &cfg);
        assert!(m.draw_outer_h && m.draw_outer_v);
        assert!(approx_eq(m.header_rect.height(), 28.0, 1e-4));
        assert!(approx_eq(m.footer_rect.height(), 22.0, 1e-4));
        assert!(approx_eq(m.body_rect.min.y, m.header_rect.max.y, 1e-4));
        assert!(approx_eq(m.body_rect.max.y, m.footer_rect.min.y, 1e-4));
        assert!(m.shadow_bounds.width() > outer.width());

        // Per-axis border flags
        let mut h_only = TableChromeConfig::from_preset(ChromePreset::FlatBorder);
        h_only.border_flags = TableFlags::BORDERS_OUTER_H;
        let mh = compute_table_chrome_metrics(outer, &h_only);
        assert!(mh.draw_outer_h);
        assert!(!mh.draw_outer_v);
        assert!(approx_eq(mh.body_rect.min.x, outer.min.x, 1e-4));
        assert!(mh.body_rect.min.y > outer.min.y);
    }

    #[test]
    fn draw_table_outer_chrome_all_presets_and_empty_guard() {
        let outer = Rect::from_coords(16.0, 16.0, 316.0, 216.0);
        for preset in [
            ChromePreset::Subtle,
            ChromePreset::Elevated,
            ChromePreset::FlatBorder,
            ChromePreset::HighContrast,
        ] {
            let mut dl = test_draw_list();
            let cfg = TableChromeConfig::from_preset(preset)
                .with_header_height(24.0)
                .with_footer_height(18.0)
                .with_focused(true);
            let m = draw_table_outer_chrome(&mut dl, outer, &cfg);
            assert!(m.body_rect.height() > 0.0);
            assert!(!dl.vtx_buffer.is_empty());
            assert_draw_list_valid(&dl);
        }

        // Empty outer rect emits nothing.
        let mut dl_empty = test_draw_list();
        let cfg = TableChromeConfig::from_preset(ChromePreset::Elevated);
        draw_table_outer_chrome(&mut dl_empty, Rect::from_coords(10.0, 10.0, 10.0, 50.0), &cfg);
        assert!(dl_empty.vtx_buffer.is_empty());

        // Outer border horizontal-only path works without error.
        let mut dl_h = test_draw_list();
        let mut h_cfg = TableChromeConfig::from_preset(ChromePreset::FlatBorder);
        h_cfg.border_flags = TableFlags::BORDERS_OUTER_H;
        draw_table_outer_chrome(&mut dl_h, outer, &h_cfg);
        assert_draw_list_valid(&dl_h);
    }

    // -----------------------------------------------------------------------
    // Rotated / angled header transform & renderer tests
    // -----------------------------------------------------------------------

    #[test]
    fn rotated_header_transform_orthonormal_and_roundtrip() {
        let pivot = Vec2::new(120.0, 80.0);
        for deg in [-85.0_f32, -50.0, -35.0, -15.0, 0.0, 15.0, 35.0, 50.0, 85.0] {
            let tf = RotatedHeaderTransform::from_angle_deg(deg, pivot);
            assert!(approx_eq(tf.axis_x.length(), 1.0, 1e-5));
            assert!(approx_eq(tf.axis_y.length(), 1.0, 1e-5));
            assert!(approx_eq(tf.axis_x.dot(tf.axis_y), 0.0, 1e-5));
            assert!(approx_eq(tf.determinant(), 1.0, 1e-5));

            let local = Vec2::new(23.5, -7.25);
            let world = tf.transform_point(local);
            let back = tf.inverse_transform_point(world);
            assert!(approx_eq(back.x, local.x, 1e-4));
            assert!(approx_eq(back.y, local.y, 1e-4));

            // Rotated rect preserves CW winding and exact area.
            let local_rect = Rect::from_coords(0.0, 0.0, 40.0, 14.0);
            let corners = tf.rotated_rect_corners(local_rect);
            assert!(approx_eq(quad_signed_area(&corners), local_rect.area(), 1e-3));

            let aabb = tf.rotated_rect_aabb(local_rect);
            for c in corners {
                assert!(c.x >= aabb.min.x - 1e-4 && c.x <= aabb.max.x + 1e-4);
                assert!(c.y >= aabb.min.y - 1e-4 && c.y <= aabb.max.y + 1e-4);
            }

            let mid_world = tf.transform_point(local_rect.center());
            assert!(tf.point_in_rotated_rect(mid_world, local_rect));
            assert!(!tf.point_in_rotated_rect(tf.transform_point(Vec2::new(100.0, 0.0)), local_rect));
        }

        // Clamping & NaN safety.
        let clamped_hi = RotatedHeaderTransform::from_angle_deg(140.0, Vec2::ZERO);
        assert!(approx_eq(clamped_hi.angle_rad, MAX_HEADER_ANGLE_RAD, 1e-5));
        let clamped_nan = RotatedHeaderTransform::from_angle_rad(f32::NAN, Vec2::ZERO);
        assert_eq!(clamped_nan.angle_rad, 0.0);
    }

    #[test]
    fn rotated_header_layout_anchoring_and_hit_test() {
        let style = RotatedHeaderStyle::default().with_angle_deg(35.0);
        let text_size = Vec2::new(56.0, 14.0);
        let layout = compute_rotated_header_layout(100.0, 130.0, 20.0, 100.0, text_size, &style);

        // Bottom edge anchored to [100, 130] at y=100.
        assert_eq!(layout.cell_quad[3], Vec2::new(100.0, 100.0));
        assert_eq!(layout.cell_quad[2], Vec2::new(130.0, 100.0));
        // Top edge shifted right by height * tan(35°).
        let expected_dx = 80.0 * (35.0_f32 * PI / 180.0).tan();
        assert!(approx_eq(layout.cell_quad[0].x, 100.0 + expected_dx, 1e-3));
        assert!(approx_eq(layout.cell_quad[1].x, 130.0 + expected_dx, 1e-3));
        // Area equals width * height (shearing preserves area).
        assert!(approx_eq(layout.signed_area(), 30.0 * 80.0, 1e-2));

        // Hit-test tracks the slanted strip accurately.
        assert!(layout.contains_point(Vec2::new(115.0, 99.0)));
        assert!(!layout.contains_point(Vec2::new(101.0, 21.0)));
        assert!(layout.contains_point(Vec2::new(115.0 + expected_dx, 21.0)));

        // Negative angle symmetry for min height.
        let h_pos = compute_rotated_header_min_height(text_size, 0.6, style.padding);
        let h_neg = compute_rotated_header_min_height(text_size, -0.6, style.padding);
        assert!(approx_eq(h_pos, h_neg, 1e-5));
    }

    #[test]
    fn rotated_glyph_quad_preserves_area_and_winding() {
        let atlas = test_atlas();
        let g = atlas.glyph('A').unwrap();
        let expected_area = (g.x1 - g.x0) * (g.y1 - g.y0);
        for deg in [-45.0_f32, 0.0, 35.0, 60.0] {
            let tf = RotatedHeaderTransform::from_angle_deg(deg, Vec2::new(50.0, 50.0));
            let quad = compute_rotated_glyph_quad(Vec2::new(50.0, 50.0), &tf, g, 10.0, 0.0);
            assert!(approx_eq(quad_signed_area(&quad), expected_area, 1e-3));
        }
    }

    #[test]
    fn truncate_label_utf8_safe() {
        let atlas = test_atlas();
        let ascii = "ColumnHeader";
        assert_eq!(truncate_label_to_width(&atlas, ascii, 0.0), (ascii.len(), false));
        assert_eq!(truncate_label_to_width(&atlas, ascii, 500.0), (ascii.len(), false));

        let (len, truncated) = truncate_label_to_width(&atlas, ascii, 40.0);
        assert!(truncated);
        assert!(ascii.is_char_boundary(len));
        assert!(len < ascii.len());

        // Tiny budget returns empty prefix + truncated flag.
        assert_eq!(truncate_label_to_width(&atlas, ascii, 4.0), (0, true));

        // Multi-byte UTF-8 safety.
        let utf8 = "caféΩ中";
        let (ulen, utrunc) = truncate_label_to_width(&atlas, utf8, 36.0);
        assert!(utrunc);
        assert!(utf8.is_char_boundary(ulen));
    }

    #[test]
    fn draw_rotated_header_label_variants_and_id_stripping() {
        let atlas = test_atlas();
        let cell = Rect::from_coords(40.0, 10.0, 74.0, 90.0);

        for (deg, anchor, sort) in [
            (0.0, HeaderTextAnchor::Center, SortDirection::None),
            (35.0, HeaderTextAnchor::BottomLeft, SortDirection::Ascending),
            (-35.0, HeaderTextAnchor::TopRight, SortDirection::Descending),
        ] {
            let mut dl = test_draw_list();
            let mut style = RotatedHeaderStyle::default()
                .with_angle_deg(deg)
                .with_anchor(anchor)
                .with_sort(sort, IM_COL32_WHITE);
            style.draw_baseline_guide = true;
            style.underline_color = im_col32(120, 180, 255, 220);

            let layout = draw_rotated_header_label(&mut dl, &atlas, cell, "Score##col_1", &style);
            // "##col_1" stripped so only "Score" (5 bytes) is measured/displayed.
            assert_eq!(layout.displayed_len, 5);
            assert!(!layout.truncated);
            assert!(dl.vtx_buffer.len() >= 16);
            assert_draw_list_valid(&dl);
        }

        // Truncated header emits valid geometry and sets truncated flag.
        let mut dl_trunc = test_draw_list();
        let trunc_style = RotatedHeaderStyle::default().with_max_width(36.0);
        let t_layout = draw_rotated_header_label(
            &mut dl_trunc,
            &atlas,
            cell,
            "VeryLongHeaderName",
            &trunc_style,
        );
        assert!(t_layout.truncated);
        assert_draw_list_valid(&dl_trunc);

        // Empty atlas still produces layout & background cleanly.
        let empty_atlas = FontAtlas::new();
        let mut dl_empty = test_draw_list();
        let e_layout = draw_rotated_header_label(
            &mut dl_empty,
            &empty_atlas,
            cell,
            "NoFont",
            &RotatedHeaderStyle::default(),
        );
        assert_eq!(e_layout.displayed_len, 6);
        assert_draw_list_valid(&dl_empty);
    }

    #[test]
    fn draw_rotated_header_row_bg_adjacent_columns() {
        let mut dl = test_draw_list();
        let cols = [(0.0, 30.0), (30.0, 65.0), (65.0, 65.0), (65.0, 100.0)];
        let bgs = [
            im_col32(40, 44, 52, 255),
            im_col32(48, 52, 62, 255),
            im_col32(0, 0, 0, 0),
        ];
        let count = draw_rotated_header_row_bg(
            &mut dl,
            &cols,
            10.0,
            80.0,
            DEFAULT_HEADER_ANGLE_RAD,
            &bgs,
            im_col32(36, 40, 48, 255),
            im_col32(80, 86, 98, 255),
            1.0,
        );
        // Zero-width column (65.0, 65.0) is skipped.
        assert_eq!(count, 3);
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn full_table_decoration_integration_pass() {
        let mut dl = test_draw_list();
        let atlas = test_atlas();
        let outer = Rect::from_coords(10.0, 10.0, 410.0, 290.0);
        let chrome_cfg = TableChromeConfig::from_preset(ChromePreset::Elevated)
            .with_header_height(64.0)
            .with_footer_height(20.0)
            .with_focused(true);
        let stripe_cfg = RowStripeConfig::dark_theme();
        let shadow_cfg = FreezeShadowConfig::for_dark_theme();

        let metrics = draw_table_outer_chrome(&mut dl, outer, &chrome_cfg);
        let before_vtx = dl.vtx_buffer.len();
        let before_idx = dl.idx_buffer.len();

        // Angled headers
        let labels = ["ID", "Name", "Latency", "Errors"];
        let header_style = RotatedHeaderStyle::default().with_angle_deg(35.0);
        for (i, label) in labels.iter().enumerate() {
            let x0 = metrics.header_rect.min.x + i as f32 * 80.0;
            let cell = Rect::from_coords(x0, metrics.header_rect.min.y, x0 + 80.0, metrics.header_rect.max.y);
            draw_rotated_header_label(&mut dl, &atlas, cell, label, &header_style);
        }

        // Body zebra rows + highlight
        let row_h = 22.0;
        for row in 0..8_i32 {
            let y0 = metrics.body_rect.min.y + row as f32 * row_h;
            let r = Rect::from_coords(
                metrics.body_rect.min.x,
                y0,
                metrics.body_rect.max.x,
                y0 + row_h,
            );
            let bg = draw_row_bg_band(
                &mut dl,
                r,
                row,
                &stripe_cfg,
                TableBgTarget::None,
                0,
                row == 2,
                row == 4,
            );
            if row == 4 {
                let hl = CellHighlight::cell_focus(
                    4,
                    1,
                    im_col32(90, 170, 255, 70),
                    im_col32(120, 195, 255, 240),
                );
                let cell = Rect::from_coords(r.min.x + 80.0, r.min.y, r.min.x + 160.0, r.max.y);
                draw_cell_highlight(&mut dl, cell, &hl, bg);
            }
        }

        // Freeze shadows
        let bands = draw_table_freeze_shadows(
            &mut dl,
            metrics.body_rect,
            Some(metrics.body_rect.min.x + 80.0),
            Some(metrics.body_rect.min.y + row_h),
            32.0,
            24.0,
            &shadow_cfg,
        );
        assert!(bands > 0);

        let (dv, di) = TableDecorationStats::delta_from(&dl, before_vtx, before_idx);
        assert!(dv > 0 && di > 0);
        assert_draw_list_valid(&dl);
    }
}
