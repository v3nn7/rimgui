// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Multi-stop color gradients and physically smooth soft-shadow primitives for
//! [`DrawList`].
//!
//! All geometry is emitted in screen space (`+Y` down) with clockwise triangle
//! winding using the active 1x1 white-pixel UV coordinate
//! ([`DrawList::tex_uv_white_pixel`]), so gradients and shadows batch cleanly
//! with standard vector UI primitives in a single draw command.
//!
//! # Provided API
//!
//! ## Gradients
//! - [`GradientStop`], [`GradientRamp`], [`GradientInterpolation`],
//!   [`GradientSpread`]
//! - [`sample_gradient`], [`sample_gradient_ex`]
//! - [`add_linear_gradient_rect`], [`add_linear_gradient_rect_line`],
//!   [`add_linear_gradient_rect_two_color`]
//! - [`add_radial_gradient_circle`], [`add_radial_gradient_circle_ex`]
//! - [`add_conic_gradient_disc`], [`add_conic_gradient_disc_ex`],
//!   [`add_conic_gradient_ring`]
//! - [`add_rounded_gradient_rect`]
//!
//! ## Soft Shadows
//! - [`ShadowFalloff`], [`ShadowParams`]
//! - [`add_shadow_rect`] (true Euclidean SDF rounded-rect dilation)
//! - [`add_shadow_circle`] (concentric radial falloff & core-less glow)
//! - [`add_inner_shadow_rect`] (recessed inset shadow clipped to bounds)
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, and zero
//! `Rc<RefCell<_>>`.

use core::cmp::Ordering;
use core::f32::consts::{FRAC_PI_2, PI, TAU};

use crate::draw::{DrawList, DrawListFlags};
use crate::types::{
    DrawFlags, IM_COL32_A_MASK, Rect, Vec2, im_col32, im_col32_a, im_col32_b, im_col32_g,
    im_col32_r,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default segment count for radial gradient circles when `0` is passed.
pub const DEFAULT_RADIAL_SEGMENTS: usize = 48;

/// Default angular segment count for conic gradient discs when `0` is passed.
pub const DEFAULT_CONIC_SEGMENTS: usize = 64;

/// Minimum allowed radial/angular tessellation segment count.
pub const MIN_SEGMENT_COUNT: usize = 3;

/// Maximum allowed radial/angular tessellation segment count.
pub const MAX_SEGMENT_COUNT: usize = 512;

/// Default number of radial falloff rings for soft shadows.
pub const DEFAULT_SHADOW_RINGS: usize = 6;

/// Maximum number of radial falloff rings accepted by [`ShadowParams`].
pub const MAX_SHADOW_RINGS: usize = 32;

/// Default maximum radial chord error (pixels) for auto-tessellated corners.
const AUTO_CORNER_MAX_ERROR: f32 = 0.45;

/// Default Gaussian sharpness constant `k` in `exp(-k * t^2)`.
const GAUSSIAN_FALLOFF_K: f32 = 4.5;

/// Minimum normalized distance threshold used for geometry guards.
const GEOM_EPS: f32 = 1.0e-5;

/// Inverse of 255 for byte-to-float color conversion.
const INV_255: f32 = 1.0 / 255.0;

/// Maximum polygon vertices produced by clipping a quad against two planes.
const MAX_CLIP_QUAD_VERTS: usize = 8;

/// Default number of extra subdivisions when sampling non-linear gradients.
const NONLINEAR_BAND_SUBDIVISIONS: usize = 8;

// ---------------------------------------------------------------------------
// Interpolation, spread, and scalar math helpers
// ---------------------------------------------------------------------------

/// Color interpolation space used when sampling gradients.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GradientInterpolation {
    /// Direct interpolation in encoded sRGB byte space (matches typical GPU
    /// vertex color interpolation and is fastest for simple UI ramps).
    #[default]
    Srgb,
    /// Converts RGB channels from sRGB to linear light before interpolating,
    /// preventing muddy midtones between saturated complementary colors.
    LinearRgb,
    /// Premultiplies RGB by alpha before interpolating in sRGB space and
    /// unpremultiplies on output, preventing dark fringes when fading to
    /// transparent colors.
    PremultipliedAlpha,
}

/// Out-of-range gradient parameter behavior outside `[0.0, 1.0]`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GradientSpread {
    /// Clamps `t` to `[0.0, 1.0]` (extends end-stop colors outward).
    #[default]
    Clamp,
    /// Repeats `[0.0, 1.0)` periodically via Euclidean modulo.
    Repeat,
    /// Reflects back and forth smoothly (`0 -> 1 -> 0 -> 1`).
    Mirror,
}

impl GradientSpread {
    /// Maps an arbitrary finite or non-finite gradient coordinate `t` into
    /// `[0.0, 1.0]` according to this spread mode.
    #[inline]
    pub fn apply(self, t: f32) -> f32 {
        if t.is_nan() {
            return 0.0;
        }
        match self {
            Self::Clamp => t.clamp(0.0, 1.0),
            Self::Repeat => {
                if !t.is_finite() {
                    return if t.is_sign_positive() { 1.0 } else { 0.0 };
                }
                t.rem_euclid(1.0)
            }
            Self::Mirror => {
                if !t.is_finite() {
                    return 0.0;
                }
                let m = t.rem_euclid(2.0);
                if m <= 1.0 { m } else { 2.0 - m }
            }
        }
    }
}

#[inline]
fn clamp01(x: f32) -> f32 {
    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let x = clamp01(t);
    x * x * (3.0 - 2.0 * x)
}

#[inline]
fn f32_to_u8_sat(v: f32) -> u8 {
    if v.is_nan() || v <= 0.0 {
        0
    } else if v >= 1.0 {
        255
    } else {
        (v * 255.0 + 0.5) as u8
    }
}

/// Converts an encoded sRGB channel in `[0.0, 1.0]` to linear light using the
/// IEC 61966-2-1 transfer function.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let x = clamp01(c);
    if x <= 0.040_45 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a linear light channel in `[0.0, 1.0]` to encoded sRGB using the
/// IEC 61966-2-1 transfer function.
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let x = clamp01(c);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Replaces only the alpha byte of a packed `IM_COL32` color.
#[inline]
pub const fn color_with_alpha_u8(col: u32, alpha: u8) -> u32 {
    (col & !IM_COL32_A_MASK) | ((alpha as u32) << 24)
}

/// Returns the same RGB channels as `col` with alpha set to `0`.
#[inline]
pub const fn color_transparent_of(col: u32) -> u32 {
    col & !IM_COL32_A_MASK
}

/// Multiplies `col`'s alpha channel by `factor` (clamped to `[0.0, 1.0]`).
#[inline]
pub fn color_scale_alpha(col: u32, factor: f32) -> u32 {
    let f = clamp01(factor);
    let a = (im_col32_a(col) as f32 * f + 0.5).clamp(0.0, 255.0) as u8;
    color_with_alpha_u8(col, a)
}

/// Returns `true` when `col` has zero alpha.
#[inline]
pub const fn color_is_transparent(col: u32) -> bool {
    (col & IM_COL32_A_MASK) == 0
}

/// Interpolates between two packed `IM_COL32` colors in encoded sRGB space.
#[inline]
pub fn lerp_color_srgb(col_a: u32, col_b: u32, t: f32) -> u32 {
    let k = clamp01(t);
    if k <= 0.0 {
        return col_a;
    }
    if k >= 1.0 {
        return col_b;
    }
    let r = lerp_f32(im_col32_r(col_a) as f32, im_col32_r(col_b) as f32, k) + 0.5;
    let g = lerp_f32(im_col32_g(col_a) as f32, im_col32_g(col_b) as f32, k) + 0.5;
    let b = lerp_f32(im_col32_b(col_a) as f32, im_col32_b(col_b) as f32, k) + 0.5;
    let a = lerp_f32(im_col32_a(col_a) as f32, im_col32_a(col_b) as f32, k) + 0.5;
    im_col32(
        r.clamp(0.0, 255.0) as u8,
        g.clamp(0.0, 255.0) as u8,
        b.clamp(0.0, 255.0) as u8,
        a.clamp(0.0, 255.0) as u8,
    )
}

/// Interpolates between two packed `IM_COL32` colors using the requested
/// [`GradientInterpolation`] space.
#[inline]
pub fn lerp_color(col_a: u32, col_b: u32, t: f32, mode: GradientInterpolation) -> u32 {
    let k = clamp01(t);
    if k <= 0.0 {
        return col_a;
    }
    if k >= 1.0 {
        return col_b;
    }
    match mode {
        GradientInterpolation::Srgb => lerp_color_srgb(col_a, col_b, k),
        GradientInterpolation::LinearRgb => {
            let ra = srgb_to_linear(im_col32_r(col_a) as f32 * INV_255);
            let ga = srgb_to_linear(im_col32_g(col_a) as f32 * INV_255);
            let ba = srgb_to_linear(im_col32_b(col_a) as f32 * INV_255);
            let aa = im_col32_a(col_a) as f32 * INV_255;

            let rb = srgb_to_linear(im_col32_r(col_b) as f32 * INV_255);
            let gb = srgb_to_linear(im_col32_g(col_b) as f32 * INV_255);
            let bb = srgb_to_linear(im_col32_b(col_b) as f32 * INV_255);
            let ab = im_col32_a(col_b) as f32 * INV_255;

            im_col32(
                f32_to_u8_sat(linear_to_srgb(lerp_f32(ra, rb, k))),
                f32_to_u8_sat(linear_to_srgb(lerp_f32(ga, gb, k))),
                f32_to_u8_sat(linear_to_srgb(lerp_f32(ba, bb, k))),
                f32_to_u8_sat(lerp_f32(aa, ab, k)),
            )
        }
        GradientInterpolation::PremultipliedAlpha => {
            let aa = im_col32_a(col_a) as f32 * INV_255;
            let ab = im_col32_a(col_b) as f32 * INV_255;
            let a = lerp_f32(aa, ab, k);
            if a <= GEOM_EPS {
                // Keep averaged RGB so GPU interpolation from adjacent non-zero
                // vertices does not pull toward black.
                let r = lerp_f32(im_col32_r(col_a) as f32 * INV_255, im_col32_r(col_b) as f32 * INV_255, k);
                let g = lerp_f32(im_col32_g(col_a) as f32 * INV_255, im_col32_g(col_b) as f32 * INV_255, k);
                let b = lerp_f32(im_col32_b(col_a) as f32 * INV_255, im_col32_b(col_b) as f32 * INV_255, k);
                return im_col32(f32_to_u8_sat(r), f32_to_u8_sat(g), f32_to_u8_sat(b), 0);
            }
            let ra = im_col32_r(col_a) as f32 * INV_255 * aa;
            let ga = im_col32_g(col_a) as f32 * INV_255 * aa;
            let ba = im_col32_b(col_a) as f32 * INV_255 * aa;

            let rb = im_col32_r(col_b) as f32 * INV_255 * ab;
            let gb = im_col32_g(col_b) as f32 * INV_255 * ab;
            let bb = im_col32_b(col_b) as f32 * INV_255 * ab;

            let inv_a = a.recip();
            im_col32(
                f32_to_u8_sat(lerp_f32(ra, rb, k) * inv_a),
                f32_to_u8_sat(lerp_f32(ga, gb, k) * inv_a),
                f32_to_u8_sat(lerp_f32(ba, bb, k) * inv_a),
                f32_to_u8_sat(a),
            )
        }
    }
}

#[inline]
fn cmp_f32_total(a: f32, b: f32) -> Ordering {
    a.total_cmp(&b)
}

#[inline]
fn sanitize_stop_pos(pos: f32) -> f32 {
    clamp01(pos)
}

// ---------------------------------------------------------------------------
// GradientStop, GradientRamp, and sample_gradient
// ---------------------------------------------------------------------------

/// Single color stop in a multi-stop gradient ramp.
///
/// `pos` is normalized to `[0.0, 1.0]`, and `color` uses packed `IM_COL32`
/// RGBA8 layout (`R` in bits `0..8`, `A` in bits `24..32`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GradientStop {
    /// Normalized stop offset along the gradient axis in `[0.0, 1.0]`.
    pub pos: f32,
    /// Packed `IM_COL32` RGBA8 color at `pos`.
    pub color: u32,
}

impl GradientStop {
    /// Creates a gradient stop with `pos` clamped to `[0.0, 1.0]`.
    #[inline]
    pub const fn new(pos: f32, color: u32) -> Self {
        Self { pos, color }
    }

    /// Creates a gradient stop from individual RGBA8 channels.
    #[inline]
    pub const fn from_rgba(pos: f32, r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            pos,
            color: im_col32(r, g, b, a),
        }
    }

    /// Creates a fully opaque gradient stop from RGB8 channels.
    #[inline]
    pub const fn from_rgb(pos: f32, r: u8, g: u8, b: u8) -> Self {
        Self::from_rgba(pos, r, g, b, 255)
    }

    /// Returns a copy with `pos` clamped to `[0.0, 1.0]` (NaN mapped to `0.0`).
    #[inline]
    pub fn clamped(self) -> Self {
        Self {
            pos: sanitize_stop_pos(self.pos),
            color: self.color,
        }
    }

    /// Returns a copy with a replaced position.
    #[inline]
    pub const fn with_pos(self, pos: f32) -> Self {
        Self {
            pos,
            color: self.color,
        }
    }

    /// Returns a copy with a replaced alpha byte.
    #[inline]
    pub const fn with_alpha(self, alpha: u8) -> Self {
        Self {
            pos: self.pos,
            color: color_with_alpha_u8(self.color, alpha),
        }
    }

    /// Returns a copy with alpha scaled by `factor` in `[0.0, 1.0]`.
    #[inline]
    pub fn with_alpha_scale(self, factor: f32) -> Self {
        Self {
            pos: self.pos,
            color: color_scale_alpha(self.color, factor),
        }
    }
}

/// Ordered collection of [`GradientStop`] values with configurable
/// interpolation space and out-of-range spread mode.
///
/// Stops are kept sorted in ascending order of `pos` and clamped to
/// `[0.0, 1.0]`. Duplicate stop positions are preserved in insertion order,
/// allowing sharp hard-step transitions inside a single ramp.
#[derive(Clone, Debug, PartialEq)]
pub struct GradientRamp {
    stops: Vec<GradientStop>,
    interpolation: GradientInterpolation,
    spread: GradientSpread,
}

impl Default for GradientRamp {
    fn default() -> Self {
        Self::two_stop(im_col32(0, 0, 0, 255), im_col32(255, 255, 255, 255))
    }
}

impl GradientRamp {
    /// Creates an empty gradient ramp with default sRGB interpolation and
    /// clamp spread mode.
    #[inline]
    pub const fn new() -> Self {
        Self {
            stops: Vec::new(),
            interpolation: GradientInterpolation::Srgb,
            spread: GradientSpread::Clamp,
        }
    }

    /// Creates an empty gradient ramp pre-allocated for `capacity` stops.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            stops: Vec::with_capacity(capacity),
            interpolation: GradientInterpolation::Srgb,
            spread: GradientSpread::Clamp,
        }
    }

    /// Creates a two-stop gradient from `start_col` (`0.0`) to `end_col` (`1.0`).
    #[inline]
    pub fn two_stop(start_col: u32, end_col: u32) -> Self {
        Self {
            stops: vec![
                GradientStop::new(0.0, start_col),
                GradientStop::new(1.0, end_col),
            ],
            interpolation: GradientInterpolation::Srgb,
            spread: GradientSpread::Clamp,
        }
    }

    /// Creates a three-stop gradient across `0.0`, `0.5`, and `1.0`.
    #[inline]
    pub fn three_stop(start_col: u32, mid_col: u32, end_col: u32) -> Self {
        Self {
            stops: vec![
                GradientStop::new(0.0, start_col),
                GradientStop::new(0.5, mid_col),
                GradientStop::new(1.0, end_col),
            ],
            interpolation: GradientInterpolation::Srgb,
            spread: GradientSpread::Clamp,
        }
    }

    /// Builds a ramp from an arbitrary iterator of stops, clamping positions
    /// into `[0.0, 1.0]` and performing a stable sort by `pos`.
    pub fn from_stops<I>(stops: I) -> Self
    where
        I: IntoIterator<Item = GradientStop>,
    {
        let mut ramp = Self::new();
        for stop in stops {
            ramp.stops.push(stop.clamped());
        }
        ramp.sort_stops();
        ramp
    }

    /// Builds a ramp only if `stops` yields at least one element.
    pub fn try_from_stops<I>(stops: I) -> Option<Self>
    where
        I: IntoIterator<Item = GradientStop>,
    {
        let ramp = Self::from_stops(stops);
        if ramp.is_empty() { None } else { Some(ramp) }
    }

    /// Built-in warm sunset ramp (indigo -> magenta -> coral -> gold).
    pub fn sunset() -> Self {
        Self::from_stops([
            GradientStop::from_rgb(0.0, 46, 26, 71),
            GradientStop::from_rgb(0.35, 168, 46, 102),
            GradientStop::from_rgb(0.70, 240, 113, 74),
            GradientStop::from_rgb(1.0, 255, 214, 102),
        ])
    }

    /// Built-in ocean ramp (deep navy -> teal -> aqua -> seafoam).
    pub fn ocean() -> Self {
        Self::from_stops([
            GradientStop::from_rgb(0.0, 10, 36, 74),
            GradientStop::from_rgb(0.40, 17, 105, 142),
            GradientStop::from_rgb(0.78, 46, 196, 182),
            GradientStop::from_rgb(1.0, 203, 243, 240),
        ])
    }

    /// Built-in grayscale ramp from black (`0.0`) to white (`1.0`).
    pub fn grayscale() -> Self {
        Self::two_stop(im_col32(0, 0, 0, 255), im_col32(255, 255, 255, 255))
    }

    /// Built-in periodic 6-stop hue wheel ideal for conic discs.
    pub fn hue_wheel() -> Self {
        Self::from_stops([
            GradientStop::from_rgb(0.0 / 6.0, 255, 0, 0),
            GradientStop::from_rgb(1.0 / 6.0, 255, 255, 0),
            GradientStop::from_rgb(2.0 / 6.0, 0, 255, 0),
            GradientStop::from_rgb(3.0 / 6.0, 0, 255, 255),
            GradientStop::from_rgb(4.0 / 6.0, 0, 0, 255),
            GradientStop::from_rgb(5.0 / 6.0, 255, 0, 255),
            GradientStop::from_rgb(1.0, 255, 0, 0),
        ])
    }

    /// Built-in perceptually inspired viridis-style heat/data ramp.
    pub fn viridis() -> Self {
        Self::from_stops([
            GradientStop::from_rgb(0.0, 68, 1, 84),
            GradientStop::from_rgb(0.25, 59, 82, 139),
            GradientStop::from_rgb(0.50, 33, 145, 140),
            GradientStop::from_rgb(0.75, 94, 201, 98),
            GradientStop::from_rgb(1.0, 253, 231, 37),
        ])
    }

    /// Sets the interpolation color space (builder style).
    #[inline]
    pub const fn with_interpolation(mut self, interpolation: GradientInterpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    /// Sets the spread mode used outside `[0.0, 1.0]` (builder style).
    #[inline]
    pub const fn with_spread(mut self, spread: GradientSpread) -> Self {
        self.spread = spread;
        self
    }

    /// Mutably sets the interpolation color space.
    #[inline]
    pub fn set_interpolation(&mut self, interpolation: GradientInterpolation) {
        self.interpolation = interpolation;
    }

    /// Mutably sets the spread mode.
    #[inline]
    pub fn set_spread(&mut self, spread: GradientSpread) {
        self.spread = spread;
    }

    /// Returns the active interpolation color space.
    #[inline]
    pub const fn interpolation(&self) -> GradientInterpolation {
        self.interpolation
    }

    /// Returns the active spread mode.
    #[inline]
    pub const fn spread(&self) -> GradientSpread {
        self.spread
    }

    /// Inserts a stop while maintaining ascending stop order. Duplicate
    /// positions are appended after existing stops with the same `pos`.
    pub fn add_stop(&mut self, pos: f32, color: u32) -> &mut Self {
        let p = sanitize_stop_pos(pos);
        let idx = self.stops.partition_point(|s| s.pos <= p);
        self.stops.insert(idx, GradientStop::new(p, color));
        self
    }

    /// Convenience helper to insert an RGBA8 stop.
    #[inline]
    pub fn add_rgba(&mut self, pos: f32, r: u8, g: u8, b: u8, a: u8) -> &mut Self {
        self.add_stop(pos, im_col32(r, g, b, a))
    }

    /// Removes all stops from the ramp without releasing capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.stops.clear();
    }

    /// Returns the sorted stop slice.
    #[inline]
    pub fn stops(&self) -> &[GradientStop] {
        &self.stops
    }

    /// Returns the number of stops in this ramp.
    #[inline]
    pub fn len(&self) -> usize {
        self.stops.len()
    }

    /// Returns `true` if the ramp contains no stops.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    /// Re-sorts stops stably by clamped position.
    fn sort_stops(&mut self) {
        self.stops.sort_by(|a, b| cmp_f32_total(a.pos, b.pos));
    }

    /// Samples the ramp at parameter `t` using the configured spread mode and
    /// interpolation color space.
    #[inline]
    pub fn sample(&self, t: f32) -> u32 {
        sample_sorted_stops(&self.stops, t, self.interpolation, self.spread)
    }

    /// Samples the ramp for every parameter in `ts`, writing results into
    /// `out` (up to `ts.len().min(out.len())`).
    pub fn sample_many(&self, ts: &[f32], out: &mut [u32]) {
        let n = ts.len().min(out.len());
        for i in 0..n {
            out[i] = self.sample(ts[i]);
        }
    }

    /// Bakes this ramp into a uniformly spaced fixed-size lookup table.
    pub fn bake_lut<const N: usize>(&self) -> [u32; N] {
        let mut lut = [0u32; N];
        if N == 0 {
            return lut;
        }
        if N == 1 {
            lut[0] = self.sample(0.0);
            return lut;
        }
        let inv = 1.0 / (N - 1) as f32;
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = self.sample(i as f32 * inv);
        }
        lut
    }

    /// Returns a new ramp with stop positions mirrored (`pos -> 1.0 - pos`).
    pub fn reversed(&self) -> Self {
        let mut stops = Vec::with_capacity(self.stops.len());
        for s in self.stops.iter().rev() {
            stops.push(GradientStop::new(1.0 - s.pos, s.color));
        }
        Self {
            stops,
            interpolation: self.interpolation,
            spread: self.spread,
        }
    }

    /// Returns a new ramp with every stop's alpha multiplied by `alpha`.
    pub fn with_global_alpha(&self, alpha: f32) -> Self {
        let stops = self
            .stops
            .iter()
            .map(|s| s.with_alpha_scale(alpha))
            .collect();
        Self {
            stops,
            interpolation: self.interpolation,
            spread: self.spread,
        }
    }

    /// Returns `true` when the ramp is empty or every stop has zero alpha.
    #[inline]
    pub fn is_fully_transparent(&self) -> bool {
        self.stops.is_empty() || self.stops.iter().all(|s| color_is_transparent(s.color))
    }

    /// Returns `Some(col)` when every stop shares the exact same packed color.
    pub fn has_uniform_color(&self) -> Option<u32> {
        let first = self.stops.first()?.color;
        if self.stops.iter().all(|s| s.color == first) {
            Some(first)
        } else {
            None
        }
    }

    /// Computes a representative average color by sampling the ramp uniformly.
    pub fn average_color(&self, sample_count: usize) -> u32 {
        if self.stops.is_empty() {
            return 0;
        }
        if self.stops.len() == 1 {
            return self.stops[0].color;
        }
        let n = sample_count.max(4);
        let mut r = 0.0_f32;
        let mut g = 0.0_f32;
        let mut b = 0.0_f32;
        let mut a = 0.0_f32;
        let inv = 1.0 / n as f32;
        for i in 0..n {
            let col = self.sample(i as f32 * inv);
            r += im_col32_r(col) as f32;
            g += im_col32_g(col) as f32;
            b += im_col32_b(col) as f32;
            a += im_col32_a(col) as f32;
        }
        im_col32(
            (r * inv + 0.5).clamp(0.0, 255.0) as u8,
            (g * inv + 0.5).clamp(0.0, 255.0) as u8,
            (b * inv + 0.5).clamp(0.0, 255.0) as u8,
            (a * inv + 0.5).clamp(0.0, 255.0) as u8,
        )
    }

    /// Returns `true` when the ramp contains two or more stops at the exact
    /// same position (indicating a hard step discontinuity).
    pub fn has_hard_step(&self) -> bool {
        self.stops
            .windows(2)
            .any(|w| (w[1].pos - w[0].pos).abs() <= GEOM_EPS && w[1].color != w[0].color)
    }

    /// Returns `true` when intermediate tessellation bands should be inserted
    /// between stops to preserve interpolation curvature or spread wrapping.
    #[inline]
    fn needs_band_subdivision(&self) -> bool {
        self.interpolation != GradientInterpolation::Srgb
            || self.spread != GradientSpread::Clamp
    }
}

/// Fast path for sampling an already-sorted slice of [`GradientStop`]s.
fn sample_sorted_stops(
    stops: &[GradientStop],
    t: f32,
    interpolation: GradientInterpolation,
    spread: GradientSpread,
) -> u32 {
    let len = stops.len();
    if len == 0 {
        return 0;
    }
    if len == 1 {
        return stops[0].color;
    }
    let u = spread.apply(t);
    let first = stops[0];
    if u <= first.pos {
        return first.color;
    }
    let last = stops[len - 1];
    if u >= last.pos {
        return last.color;
    }
    // Find first stop strictly greater than `u`.
    let right_idx = stops.partition_point(|s| s.pos <= u);
    if right_idx == 0 {
        return first.color;
    }
    if right_idx >= len {
        return last.color;
    }
    let left = stops[right_idx - 1];
    let right = stops[right_idx];
    let span = right.pos - left.pos;
    if span <= GEOM_EPS {
        return right.color;
    }
    let local_t = (u - left.pos) / span;
    lerp_color(left.color, right.color, local_t, interpolation)
}

/// Samples a slice of [`GradientStop`]s at position `t` using direct sRGB
/// interpolation and clamp spread mode.
///
/// Unlike [`GradientRamp::sample`], this function tolerates unsorted slices
/// without allocating by finding the nearest bracketing stops in a single pass.
/// Returns `0` (`IM_COL32_BLACK_TRANS`) for an empty slice.
pub fn sample_gradient(stops: &[GradientStop], t: f32) -> u32 {
    sample_gradient_ex(
        stops,
        t,
        GradientInterpolation::Srgb,
        GradientSpread::Clamp,
    )
}

/// Extended version of [`sample_gradient`] with explicit interpolation space
/// and spread mode. Accepts sorted or unsorted stop slices with zero
/// allocations.
pub fn sample_gradient_ex(
    stops: &[GradientStop],
    t: f32,
    interpolation: GradientInterpolation,
    spread: GradientSpread,
) -> u32 {
    if stops.is_empty() {
        return 0;
    }
    if stops.len() == 1 {
        return stops[0].color;
    }
    let u = spread.apply(t);

    let mut lo: Option<GradientStop> = None;
    let mut hi: Option<GradientStop> = None;
    let mut min_stop = stops[0].clamped();
    let mut max_stop = min_stop;

    for &raw in stops {
        let s = raw.clamped();
        if s.pos < min_stop.pos {
            min_stop = s;
        }
        if s.pos > max_stop.pos {
            max_stop = s;
        }
        if s.pos <= u {
            match lo {
                None => lo = Some(s),
                Some(prev) if s.pos >= prev.pos => lo = Some(s),
                _ => {}
            }
        }
        if s.pos > u {
            match hi {
                None => hi = Some(s),
                Some(prev) if s.pos < prev.pos => hi = Some(s),
                _ => {}
            }
        }
    }

    let left = match lo {
        Some(l) => l,
        None => return min_stop.color,
    };
    let right = match hi {
        Some(r) => r,
        None => return max_stop.color,
    };
    let span = right.pos - left.pos;
    if span <= GEOM_EPS {
        return right.color;
    }
    lerp_color(left.color, right.color, (u - left.pos) / span, interpolation)
}

// ---------------------------------------------------------------------------
// Internal DrawList mesh & geometry helpers
// ---------------------------------------------------------------------------

#[inline]
fn begin_prim_mesh(draw_list: &mut DrawList, idx_count: usize, vtx_count: usize) -> (u32, Vec2) {
    debug_assert!(idx_count > 0 && vtx_count > 0);
    let base_abs = draw_list.vtx_buffer.len() as u32;
    draw_list.prim_reserve(idx_count, vtx_count);
    let vtx_offset = draw_list.cmd_buffer.last().map_or(0, |c| c.vtx_offset);
    let base_idx = base_abs.saturating_sub(vtx_offset);
    (base_idx, draw_list.tex_uv_white_pixel)
}

#[inline]
fn write_tri_indices(draw_list: &mut DrawList, a: u32, b: u32, c: u32) {
    draw_list.prim_write_idx(a);
    draw_list.prim_write_idx(b);
    draw_list.prim_write_idx(c);
}

#[inline]
fn write_quad_indices(draw_list: &mut DrawList, a: u32, b: u32, c: u32, d: u32) {
    draw_list.prim_write_idx(a);
    draw_list.prim_write_idx(b);
    draw_list.prim_write_idx(c);
    draw_list.prim_write_idx(a);
    draw_list.prim_write_idx(c);
    draw_list.prim_write_idx(d);
}

#[inline]
fn resolve_segments(radius: f32, requested: usize, default_segs: usize, max_err: f32) -> usize {
    if requested > 0 {
        return requested.clamp(MIN_SEGMENT_COUNT, MAX_SEGMENT_COUNT);
    }
    if !radius.is_finite() || radius <= 0.5 {
        return default_segs.clamp(MIN_SEGMENT_COUNT, MAX_SEGMENT_COUNT);
    }
    let ratio = (1.0 - max_err / radius).clamp(-1.0, 1.0);
    let denom = ratio.acos();
    if denom <= 0.0 || !denom.is_finite() {
        return MAX_SEGMENT_COUNT;
    }
    let raw = (PI / denom).ceil() as usize;
    let rounded = (raw.saturating_add(3)) & !3;
    rounded.clamp(12, MAX_SEGMENT_COUNT)
}

#[inline]
fn resolve_corner_segments(radius: f32, requested: usize) -> usize {
    if requested > 0 {
        return requested.clamp(1, MAX_SEGMENT_COUNT / 4);
    }
    if !radius.is_finite() || radius <= 0.5 {
        return 4;
    }
    let full = resolve_segments(radius, 0, 24, AUTO_CORNER_MAX_ERROR);
    (full / 4).clamp(3, 64)
}

#[inline]
fn fix_corner_flags(flags: DrawFlags) -> DrawFlags {
    if (flags & DrawFlags::ROUND_CORNERS_MASK).is_empty() {
        flags | DrawFlags::ROUND_CORNERS_ALL
    } else {
        flags
    }
}

/// Per-corner clamped rounding radii in clockwise order (`tl, tr, br, bl`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct CornerRadii {
    tl: f32,
    tr: f32,
    br: f32,
    bl: f32,
}

impl CornerRadii {
    const ZERO: Self = Self {
        tl: 0.0,
        tr: 0.0,
        br: 0.0,
        bl: 0.0,
    };

    fn from_rect(size: Vec2, rounding: f32, flags: DrawFlags) -> Self {
        if size.x <= 0.0 || size.y <= 0.0 || !rounding.is_finite() || rounding < 0.5 {
            return Self::ZERO;
        }
        let flags = fix_corner_flags(flags);
        if flags.contains(DrawFlags::ROUND_CORNERS_NONE) {
            return Self::ZERO;
        }
        let max_r = (size.x.min(size.y) * 0.5).max(0.0);
        let r = rounding.min(max_r);
        Self {
            tl: if flags.contains(DrawFlags::ROUND_CORNERS_TOP_LEFT) { r } else { 0.0 },
            tr: if flags.contains(DrawFlags::ROUND_CORNERS_TOP_RIGHT) { r } else { 0.0 },
            br: if flags.contains(DrawFlags::ROUND_CORNERS_BOTTOM_RIGHT) { r } else { 0.0 },
            bl: if flags.contains(DrawFlags::ROUND_CORNERS_BOTTOM_LEFT) { r } else { 0.0 },
        }
    }

    #[inline]
    fn max_radius(self) -> f32 {
        self.tl.max(self.tr).max(self.br).max(self.bl)
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.max_radius() < 0.5
    }

    #[inline]
    fn expanded(self, delta: f32) -> Self {
        Self {
            tl: (self.tl + delta).max(0.0),
            tr: (self.tr + delta).max(0.0),
            br: (self.br + delta).max(0.0),
            bl: (self.bl + delta).max(0.0),
        }
    }
}

/// Computes the gradient line `(p_start, p_end)` passing through the center of
/// `[p_min, p_max]` at `angle_rad` with CSS-matching extent
/// `|w * cos(a)| + |h * sin(a)|`.
#[inline]
fn css_gradient_line(p_min: Vec2, p_max: Vec2, angle_rad: f32) -> (Vec2, Vec2) {
    let center = Vec2::new((p_min.x + p_max.x) * 0.5, (p_min.y + p_max.y) * 0.5);
    let w = (p_max.x - p_min.x).max(0.0);
    let h = (p_max.y - p_min.y).max(0.0);
    let dir = Vec2::new(angle_rad.cos(), angle_rad.sin());
    let half_len = 0.5 * (w * dir.x.abs() + h * dir.y.abs());
    (center - dir * half_len, center + dir * half_len)
}

/// Collects sorted unique split parameters in `[0.0, 1.0]` covering all ramp
/// stop positions, endpoints, and optional intermediate subdivisions for
/// non-linear interpolation or repeating spread modes.
fn collect_ramp_splits(ramp: &GradientRamp, out: &mut Vec<f32>) {
    out.clear();
    out.push(0.0);
    for s in ramp.stops() {
        out.push(s.pos);
    }
    out.push(1.0);
    out.sort_by(|a, b| cmp_f32_total(*a, *b));
    // Keep only distinct positions separated by more than GEOM_EPS.
    let mut write = 0usize;
    for read in 0..out.len() {
        if write == 0 || out[read] - out[write - 1] > GEOM_EPS {
            out[write] = out[read];
            write += 1;
        }
    }
    out.truncate(write);

    if ramp.needs_band_subdivision() && out.len() >= 2 {
        let mut dense = Vec::with_capacity(out.len() * NONLINEAR_BAND_SUBDIVISIONS);
        for w in out.windows(2) {
            dense.push(w[0]);
            let step = (w[1] - w[0]) / NONLINEAR_BAND_SUBDIVISIONS as f32;
            if step > 1.0e-4 {
                for k in 1..NONLINEAR_BAND_SUBDIVISIONS {
                    dense.push(w[0] + step * k as f32);
                }
            }
        }
        dense.push(*out.last().unwrap());
        *out = dense;
    }
}

/// Clips a convex polygon against the half-space `dot(p - origin, dir) >= d_min`
/// writing the output vertices into `out` and returning the output count.
fn clip_poly_halfspace_ge(
    input: &[Vec2],
    origin: Vec2,
    dir: Vec2,
    d_min: f32,
    out: &mut [Vec2],
) -> usize {
    let n = input.len();
    if n == 0 {
        return 0;
    }
    let mut count = 0usize;
    let mut prev = input[n - 1];
    let mut prev_d = (prev - origin).dot(dir) - d_min;
    let mut prev_in = prev_d >= -GEOM_EPS;

    for &curr in input {
        let curr_d = (curr - origin).dot(dir) - d_min;
        let curr_in = curr_d >= -GEOM_EPS;
        if curr_in != prev_in {
            let denom = prev_d - curr_d;
            let t = if denom.abs() > GEOM_EPS {
                (prev_d / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            if count < out.len() {
                out[count] = prev + (curr - prev) * t;
                count += 1;
            }
        }
        if curr_in && count < out.len() {
            out[count] = curr;
            count += 1;
        }
        prev = curr;
        prev_d = curr_d;
        prev_in = curr_in;
    }
    count
}

/// Clips a convex polygon into the slab `d_lo <= dot(p - origin, dir) <= d_hi`.
fn clip_poly_slab(
    poly: &[Vec2],
    origin: Vec2,
    dir: Vec2,
    d_lo: f32,
    d_hi: f32,
    tmp_a: &mut Vec<Vec2>,
    tmp_b: &mut Vec<Vec2>,
) {
    tmp_a.clear();
    tmp_a.resize(poly.len() + 4, Vec2::ZERO);
    let n_a = clip_poly_halfspace_ge(poly, origin, dir, d_lo, tmp_a);
    tmp_a.truncate(n_a);
    if n_a < 3 {
        tmp_b.clear();
        return;
    }
    tmp_b.clear();
    tmp_b.resize(n_a + 4, Vec2::ZERO);
    let n_b = clip_poly_halfspace_ge(tmp_a, origin, -dir, -d_hi, tmp_b);
    tmp_b.truncate(n_b);
}

/// Removes consecutive duplicate vertices (and wrap-around duplicate) in place.
fn dedup_closed_poly(poly: &mut Vec<Vec2>) {
    let mut write = 0usize;
    for read in 0..poly.len() {
        let p = poly[read];
        if write == 0 || (p - poly[write - 1]).length_sqr() > GEOM_EPS * GEOM_EPS {
            poly[write] = p;
            write += 1;
        }
    }
    while write > 1 && (poly[write - 1] - poly[0]).length_sqr() <= GEOM_EPS * GEOM_EPS {
        write -= 1;
    }
    poly.truncate(write);
}

/// Emits a clockwise convex polygon fan using exact linear gradient colors for
/// each vertex.
fn emit_linear_band_poly(
    draw_list: &mut DrawList,
    poly: &[Vec2],
    origin: Vec2,
    dir: Vec2,
    inv_len: f32,
    ramp: &GradientRamp,
    hard_left_col: Option<u32>,
    hard_right_col: Option<u32>,
    t_lo: f32,
    t_hi: f32,
) {
    let n = poly.len();
    if n < 3 {
        return;
    }
    let idx_count = (n - 2) * 3;
    let (base, uv) = begin_prim_mesh(draw_list, idx_count, n);
    let span = (t_hi - t_lo).max(GEOM_EPS);
    for &p in poly {
        let raw_t = (p - origin).dot(dir) * inv_len;
        let col = if let (Some(cl), Some(cr)) = (hard_left_col, hard_right_col) {
            let k = ((raw_t - t_lo) / span).clamp(0.0, 1.0);
            lerp_color(cl, cr, k, ramp.interpolation())
        } else {
            ramp.sample(raw_t)
        };
        draw_list.prim_write_vtx(p, uv, col);
    }
    for i in 2..n {
        write_tri_indices(draw_list, base, base + (i - 1) as u32, base + i as u32);
    }
}

/// Resolves the colors immediately to the right of `t_lo` and immediately to
/// the left of `t_hi` inside a band `(t_lo, t_hi)` so duplicate-position hard
/// step stops stay razor sharp instead of bleeding across adjacent bands.
fn band_edge_colors(ramp: &GradientRamp, t_lo: f32, t_hi: f32) -> (Option<u32>, Option<u32>) {
    if !ramp.has_hard_step() || ramp.needs_band_subdivision() {
        return (None, None);
    }
    let stops = ramp.stops();
    let mid = 0.5 * (t_lo + t_hi);
    // Rightmost stop at or before `t_lo` gives the entering color of the band.
    let c_lo = {
        let idx = stops.partition_point(|s| s.pos <= t_lo + GEOM_EPS);
        if idx == 0 {
            stops[0].color
        } else if idx >= stops.len() {
            stops[stops.len() - 1].color
        } else {
            let s0 = stops[idx - 1];
            let s1 = stops[idx];
            if s1.pos - s0.pos <= GEOM_EPS {
                s1.color
            } else {
                let k = ((t_lo - s0.pos) / (s1.pos - s0.pos)).clamp(0.0, 1.0);
                lerp_color(s0.color, s1.color, k, ramp.interpolation())
            }
        }
    };
    // Leftmost stop at or after `t_hi` gives the exiting color of the band.
    let c_hi = {
        let idx = stops.partition_point(|s| s.pos < t_hi - GEOM_EPS);
        if idx == 0 {
            stops[0].color
        } else if idx >= stops.len() {
            stops[stops.len() - 1].color
        } else {
            let s_hi = stops[idx];
            if idx > 0 && s_hi.pos - stops[idx - 1].pos <= GEOM_EPS {
                stops[idx - 1].color
            } else if mid <= s_hi.pos && idx > 0 {
                let s0 = stops[idx - 1];
                let span = s_hi.pos - s0.pos;
                if span <= GEOM_EPS {
                    s0.color
                } else {
                    let k = ((t_hi - s0.pos) / span).clamp(0.0, 1.0);
                    lerp_color(s0.color, s_hi.color, k, ramp.interpolation())
                }
            } else {
                s_hi.color
            }
        }
    };
    (Some(c_lo), Some(c_hi))
}

/// Appends the clockwise rounded-rectangle perimeter for fixed corner arc
/// segment count `arc_segs` (producing exactly `4 * (arc_segs + 1)` vertices).
fn push_rounded_rect_ring(
    p_min: Vec2,
    p_max: Vec2,
    radii: CornerRadii,
    arc_segs: usize,
    out: &mut Vec<Vec2>,
) {
    let segs = arc_segs.max(1);
    let inv = 1.0 / segs as f32;

    // Top-left: PI -> 1.5*PI
    let c_tl = Vec2::new(p_min.x + radii.tl, p_min.y + radii.tl);
    for i in 0..=segs {
        let a = PI + FRAC_PI_2 * (i as f32 * inv);
        out.push(Vec2::new(c_tl.x + a.cos() * radii.tl, c_tl.y + a.sin() * radii.tl));
    }
    // Top-right: 1.5*PI -> 2*PI
    let c_tr = Vec2::new(p_max.x - radii.tr, p_min.y + radii.tr);
    for i in 0..=segs {
        let a = 1.5 * PI + FRAC_PI_2 * (i as f32 * inv);
        out.push(Vec2::new(c_tr.x + a.cos() * radii.tr, c_tr.y + a.sin() * radii.tr));
    }
    // Bottom-right: 0 -> 0.5*PI
    let c_br = Vec2::new(p_max.x - radii.br, p_max.y - radii.br);
    for i in 0..=segs {
        let a = FRAC_PI_2 * (i as f32 * inv);
        out.push(Vec2::new(c_br.x + a.cos() * radii.br, c_br.y + a.sin() * radii.br));
    }
    // Bottom-left: 0.5*PI -> PI
    let c_bl = Vec2::new(p_min.x + radii.bl, p_max.y - radii.bl);
    for i in 0..=segs {
        let a = FRAC_PI_2 + FRAC_PI_2 * (i as f32 * inv);
        out.push(Vec2::new(c_bl.x + a.cos() * radii.bl, c_bl.y + a.sin() * radii.bl));
    }
}

/// Appends a single Euclidean-dilated ring around a fixed core rounded rect
/// `(core_min, core_max)` with core radii `core_radii` expanded outward by
/// `dist`. Always emits `4 * (arc_segs + 1)` vertices matching
/// [`push_rounded_rect_ring`] topology 1:1.
fn push_dilated_rect_ring(
    core_min: Vec2,
    core_max: Vec2,
    core_radii: CornerRadii,
    dist: f32,
    arc_segs: usize,
    out: &mut Vec<Vec2>,
) {
    let segs = arc_segs.max(1);
    let inv = 1.0 / segs as f32;
    let r = core_radii.expanded(dist);

    // Fixed arc centers keep every corner ring strictly concentric and normal-aligned.
    let c_tl = Vec2::new(core_min.x + core_radii.tl, core_min.y + core_radii.tl);
    for i in 0..=segs {
        let a = PI + FRAC_PI_2 * (i as f32 * inv);
        out.push(Vec2::new(c_tl.x + a.cos() * r.tl, c_tl.y + a.sin() * r.tl));
    }
    let c_tr = Vec2::new(core_max.x - core_radii.tr, core_min.y + core_radii.tr);
    for i in 0..=segs {
        let a = 1.5 * PI + FRAC_PI_2 * (i as f32 * inv);
        out.push(Vec2::new(c_tr.x + a.cos() * r.tr, c_tr.y + a.sin() * r.tr));
    }
    let c_br = Vec2::new(core_max.x - core_radii.br, core_max.y - core_radii.br);
    for i in 0..=segs {
        let a = FRAC_PI_2 * (i as f32 * inv);
        out.push(Vec2::new(c_br.x + a.cos() * r.br, c_br.y + a.sin() * r.br));
    }
    let c_bl = Vec2::new(core_min.x + core_radii.bl, core_max.y - core_radii.bl);
    for i in 0..=segs {
        let a = FRAC_PI_2 + FRAC_PI_2 * (i as f32 * inv);
        out.push(Vec2::new(c_bl.x + a.cos() * r.bl, c_bl.y + a.sin() * r.bl));
    }
}

/// Builds a compact clockwise rounded-rect perimeter without duplicate vertices.
fn build_unique_rounded_rect_poly(
    p_min: Vec2,
    p_max: Vec2,
    radii: CornerRadii,
    arc_segs: usize,
    out: &mut Vec<Vec2>,
) {
    out.clear();
    let segs = arc_segs.max(1);
    let inv = 1.0 / segs as f32;

    if radii.tl >= 0.5 {
        let c = Vec2::new(p_min.x + radii.tl, p_min.y + radii.tl);
        for i in 0..=segs {
            let a = PI + FRAC_PI_2 * (i as f32 * inv);
            out.push(Vec2::new(c.x + a.cos() * radii.tl, c.y + a.sin() * radii.tl));
        }
    } else {
        out.push(p_min);
    }
    if radii.tr >= 0.5 {
        let c = Vec2::new(p_max.x - radii.tr, p_min.y + radii.tr);
        for i in 0..=segs {
            let a = 1.5 * PI + FRAC_PI_2 * (i as f32 * inv);
            out.push(Vec2::new(c.x + a.cos() * radii.tr, c.y + a.sin() * radii.tr));
        }
    } else {
        out.push(Vec2::new(p_max.x, p_min.y));
    }
    if radii.br >= 0.5 {
        let c = Vec2::new(p_max.x - radii.br, p_max.y - radii.br);
        for i in 0..=segs {
            let a = FRAC_PI_2 * (i as f32 * inv);
            out.push(Vec2::new(c.x + a.cos() * radii.br, c.y + a.sin() * radii.br));
        }
    } else {
        out.push(p_max);
    }
    if radii.bl >= 0.5 {
        let c = Vec2::new(p_min.x + radii.bl, p_max.y - radii.bl);
        for i in 0..=segs {
            let a = FRAC_PI_2 + FRAC_PI_2 * (i as f32 * inv);
            out.push(Vec2::new(c.x + a.cos() * radii.bl, c.y + a.sin() * radii.bl));
        }
    } else {
        out.push(Vec2::new(p_min.x, p_max.y));
    }
    dedup_closed_poly(out);
}

// ---------------------------------------------------------------------------
// Linear gradients
// ---------------------------------------------------------------------------

/// Draws a fast two-color axis-aligned linear gradient rectangle using
/// [`DrawList::add_rect_filled_multi_color`].
#[inline]
pub fn add_linear_gradient_rect_two_color(
    draw_list: &mut DrawList,
    p_min: Vec2,
    p_max: Vec2,
    col_start: u32,
    col_end: u32,
    horizontal: bool,
) {
    if p_min.x >= p_max.x || p_min.y >= p_max.y {
        return;
    }
    if color_is_transparent(col_start) && color_is_transparent(col_end) {
        return;
    }
    if horizontal {
        draw_list.add_rect_filled_multi_color(
            p_min, p_max, col_start, col_end, col_end, col_start,
        );
    } else {
        draw_list.add_rect_filled_multi_color(
            p_min, p_max, col_start, col_start, col_end, col_end,
        );
    }
}

/// Draws a multi-stop linear gradient filled rectangle oriented at `angle_rad`
/// (in radians, screen space: `0.0` = left-to-right, `FRAC_PI_2` = top-to-bottom).
///
/// The gradient line runs through the center of `[p_min, p_max]` with CSS-style
/// extent `|w * cos(a)| + |h * sin(a)|`, guaranteeing corner-to-corner coverage
/// at every angle.
pub fn add_linear_gradient_rect(
    draw_list: &mut DrawList,
    p_min: Vec2,
    p_max: Vec2,
    angle_rad: f32,
    ramp: &GradientRamp,
) {
    if p_min.x >= p_max.x || p_min.y >= p_max.y || ramp.is_fully_transparent() {
        return;
    }
    if let Some(uniform) = ramp.has_uniform_color() {
        draw_list.add_rect_filled(p_min, p_max, uniform);
        return;
    }
    let (p_start, p_end) = css_gradient_line(p_min, p_max, angle_rad);
    add_linear_gradient_rect_line(draw_list, p_min, p_max, p_start, p_end, ramp);
}

/// Draws a multi-stop linear gradient filled rectangle using explicit anchor
/// points `p_start` (`t = 0.0`) and `p_end` (`t = 1.0`).
///
/// Anchor points may lie inside, on, or outside `[p_min, p_max]`; positions
/// beyond `[0.0, 1.0]` are mapped using `ramp.spread()`.
pub fn add_linear_gradient_rect_line(
    draw_list: &mut DrawList,
    p_min: Vec2,
    p_max: Vec2,
    p_start: Vec2,
    p_end: Vec2,
    ramp: &GradientRamp,
) {
    if p_min.x >= p_max.x || p_min.y >= p_max.y || ramp.is_fully_transparent() {
        return;
    }
    if let Some(uniform) = ramp.has_uniform_color() {
        draw_list.add_rect_filled(p_min, p_max, uniform);
        return;
    }
    let axis = p_end - p_start;
    let len = axis.length();
    if len <= GEOM_EPS {
        draw_list.add_rect_filled(p_min, p_max, ramp.sample(1.0));
        return;
    }
    let dir = axis * len.recip();

    // Exact axis-aligned fast path emits strip quads with zero clipping overhead.
    if dir.y.abs() <= GEOM_EPS {
        emit_axis_aligned_linear_rect(draw_list, p_min, p_max, p_start.x, p_end.x, true, ramp);
        return;
    }
    if dir.x.abs() <= GEOM_EPS {
        emit_axis_aligned_linear_rect(draw_list, p_min, p_max, p_start.y, p_end.y, false, ramp);
        return;
    }

    let rect_poly = [
        p_min,
        Vec2::new(p_max.x, p_min.y),
        p_max,
        Vec2::new(p_min.x, p_max.y),
    ];
    let mut splits = Vec::new();
    collect_ramp_splits(ramp, &mut splits);
    emit_convex_poly_linear_gradient(draw_list, &rect_poly, p_start, dir, len, ramp, &mut splits);
}

/// Builds sorted gradient split parameters covering `[min_t, max_t]`,
/// subdividing periodic cycles when `ramp.spread()` repeats or mirrors.
fn collect_band_ts(
    min_t: f32,
    max_t: f32,
    ramp: &GradientRamp,
    splits: &[f32],
    out: &mut Vec<f32>,
) {
    out.clear();
    out.push(min_t);
    if ramp.spread() != GradientSpread::Clamp && (max_t - min_t) > 1.0 + GEOM_EPS {
        let start_k = min_t.floor() as i32;
        let end_k = max_t.ceil() as i32;
        let cycle_steps = NONLINEAR_BAND_SUBDIVISIONS.max(8);
        let inv_step = 1.0 / cycle_steps as f32;
        let max_cycles = 32;
        let cycles = (end_k - start_k).min(max_cycles);
        for c in 0..=cycles {
            let base_t = (start_k + c) as f32;
            for s in 0..cycle_steps {
                let t = base_t + s as f32 * inv_step;
                if t > min_t + GEOM_EPS && t < max_t - GEOM_EPS {
                    out.push(t);
                }
            }
        }
    } else {
        for &t in splits {
            if t > min_t + GEOM_EPS && t < max_t - GEOM_EPS {
                out.push(t);
            }
        }
    }
    out.push(max_t);
    out.sort_by(|a, b| cmp_f32_total(*a, *b));
}

/// Emits horizontal or vertical strip quads for an axis-aligned linear gradient.
fn emit_axis_aligned_linear_rect(
    draw_list: &mut DrawList,
    p_min: Vec2,
    p_max: Vec2,
    coord_start: f32,
    coord_end: f32,
    horizontal: bool,
    ramp: &GradientRamp,
) {
    let span = coord_end - coord_start;
    if span.abs() <= GEOM_EPS {
        draw_list.add_rect_filled(p_min, p_max, ramp.sample(1.0));
        return;
    }
    let (r_min, r_max) = if horizontal {
        (p_min.x, p_max.x)
    } else {
        (p_min.y, p_max.y)
    };
    let flipped = span < 0.0;
    let inv_span = span.recip();

    let mut splits = Vec::new();
    collect_ramp_splits(ramp, &mut splits);

    let t_a = (r_min - coord_start) * inv_span;
    let t_b = (r_max - coord_start) * inv_span;
    let (min_t, max_t) = if t_a <= t_b { (t_a, t_b) } else { (t_b, t_a) };
    let mut band_ts = Vec::with_capacity(splits.len() + 2);
    collect_band_ts(min_t, max_t, ramp, &splits, &mut band_ts);

    // Map split parameters onto rectangle axis coordinates and clamp to rect bounds.
    let mut cuts = Vec::with_capacity(band_ts.len() + 2);
    cuts.push(r_min);
    for &t in &band_ts {
        let c = coord_start + span * t;
        if c > r_min + GEOM_EPS && c < r_max - GEOM_EPS {
            cuts.push(c);
        }
    }
    cuts.push(r_max);
    cuts.sort_by(|a, b| cmp_f32_total(*a, *b));

    let band_count = cuts.len().saturating_sub(1);
    if band_count == 0 {
        return;
    }
    let idx_count = band_count * 6;
    let vtx_count = band_count * 4;
    let (base, uv) = begin_prim_mesh(draw_list, idx_count, vtx_count);

    for i in 0..band_count {
        let c0 = cuts[i];
        let c1 = cuts[i + 1];
        let t0 = (c0 - coord_start) * inv_span;
        let t1 = (c1 - coord_start) * inv_span;
        let (t_lo, t_hi) = if flipped { (t1, t0) } else { (t0, t1) };
        let (col0, col1) = if let (Some(cl), Some(cr)) = band_edge_colors(ramp, t_lo, t_hi) {
            if flipped { (cr, cl) } else { (cl, cr) }
        } else {
            (ramp.sample(t0), ramp.sample(t1))
        };

        let vb = base + (i * 4) as u32;
        if horizontal {
            draw_list.prim_write_vtx(Vec2::new(c0, p_min.y), uv, col0);
            draw_list.prim_write_vtx(Vec2::new(c1, p_min.y), uv, col1);
            draw_list.prim_write_vtx(Vec2::new(c1, p_max.y), uv, col1);
            draw_list.prim_write_vtx(Vec2::new(c0, p_max.y), uv, col0);
        } else {
            draw_list.prim_write_vtx(Vec2::new(p_min.x, c0), uv, col0);
            draw_list.prim_write_vtx(Vec2::new(p_max.x, c0), uv, col0);
            draw_list.prim_write_vtx(Vec2::new(p_max.x, c1), uv, col1);
            draw_list.prim_write_vtx(Vec2::new(p_min.x, c1), uv, col1);
        }
        write_quad_indices(draw_list, vb, vb + 1, vb + 2, vb + 3);
    }
}

/// Clips a clockwise convex polygon against every gradient band in `splits` and
/// emits exact per-band colored triangle fans.
fn emit_convex_poly_linear_gradient(
    draw_list: &mut DrawList,
    poly: &[Vec2],
    origin: Vec2,
    dir: Vec2,
    len: f32,
    ramp: &GradientRamp,
    splits: &mut Vec<f32>,
) {
    if poly.len() < 3 || len <= GEOM_EPS {
        return;
    }
    let inv_len = len.recip();
    let mut min_t = f32::INFINITY;
    let mut max_t = f32::NEG_INFINITY;
    for &p in poly {
        let t = (p - origin).dot(dir) * inv_len;
        if t < min_t {
            min_t = t;
        }
        if t > max_t {
            max_t = t;
        }
    }
    if max_t - min_t <= GEOM_EPS {
        let col = ramp.sample(0.5 * (min_t + max_t));
        if color_is_transparent(col) {
            return;
        }
        let n = poly.len();
        let (base, uv) = begin_prim_mesh(draw_list, (n - 2) * 3, n);
        for &p in poly {
            draw_list.prim_write_vtx(p, uv, col);
        }
        for i in 2..n {
            write_tri_indices(draw_list, base, base + (i - 1) as u32, base + i as u32);
        }
        return;
    }

    // Build sorted band parameters covering the full polygon including repeats.
    let mut band_ts = Vec::with_capacity(splits.len() + 2);
    collect_band_ts(min_t, max_t, ramp, splits, &mut band_ts);

    let mut tmp_a = Vec::with_capacity(poly.len() + MAX_CLIP_QUAD_VERTS);
    let mut tmp_b = Vec::with_capacity(poly.len() + MAX_CLIP_QUAD_VERTS);

    for w in band_ts.windows(2) {
        let t_lo = w[0];
        let t_hi = w[1];
        if t_hi - t_lo <= GEOM_EPS {
            continue;
        }
        clip_poly_slab(poly, origin, dir, t_lo * len, t_hi * len, &mut tmp_a, &mut tmp_b);
        dedup_closed_poly(&mut tmp_b);
        if tmp_b.len() < 3 {
            continue;
        }
        let (hard_l, hard_r) = band_edge_colors(ramp, t_lo, t_hi);
        emit_linear_band_poly(
            draw_list,
            &tmp_b,
            origin,
            dir,
            inv_len,
            ramp,
            hard_l,
            hard_r,
            t_lo,
            t_hi,
        );
    }
}

// ---------------------------------------------------------------------------
// Radial gradients
// ---------------------------------------------------------------------------

/// Draws a multi-stop radial gradient circle centered at `center` with outer
/// `radius`.
///
/// Concentric rings are placed at every stop position in `ramp` (plus optional
/// intermediate subdivisions for non-linear interpolation or repeating spreads),
/// producing exact per-stop color rings without radial banding.
/// Passing `num_segments == 0` selects an automatic segment count based on
/// `radius`.
pub fn add_radial_gradient_circle(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: f32,
    ramp: &GradientRamp,
    num_segments: usize,
) {
    add_radial_gradient_circle_ex(
        draw_list,
        center,
        radius,
        Vec2::ZERO,
        0.0,
        ramp,
        num_segments,
    );
}

/// Extended radial gradient circle supporting an off-center `focal_offset`
/// (relative to `center`) and an optional transparent inner hole
/// (`inner_radius > 0.0`).
#[allow(clippy::too_many_arguments)]
pub fn add_radial_gradient_circle_ex(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: f32,
    focal_offset: Vec2,
    inner_radius: f32,
    ramp: &GradientRamp,
    num_segments: usize,
) {
    if !radius.is_finite() || radius < 0.5 || ramp.is_fully_transparent() {
        return;
    }
    let r_in = if inner_radius.is_finite() && inner_radius > 0.0 {
        inner_radius.min(radius - GEOM_EPS).max(0.0)
    } else {
        0.0
    };
    let segs = resolve_segments(radius, num_segments, DEFAULT_RADIAL_SEGMENTS, AUTO_CORNER_MAX_ERROR);

    // Clamp focal point strictly inside the outer circle so rings never self-intersect.
    let focal_len = focal_offset.length();
    let max_focal = (radius - 0.5).max(0.0);
    let clamped_focal = if focal_len > max_focal && focal_len > GEOM_EPS {
        focal_offset * (max_focal / focal_len)
    } else {
        focal_offset
    };
    let focal = center + clamped_focal;

    let mut ring_ts = Vec::new();
    collect_ramp_splits(ramp, &mut ring_ts);
    if ring_ts.len() < 2 {
        ring_ts.clear();
        ring_ts.push(0.0);
        ring_ts.push(1.0);
    }

    // Handle optional hard steps by emitting duplicate ring entries at equal `t`.
    let mut ring_entries: Vec<(f32, u32)> = Vec::with_capacity(ring_ts.len() + ramp.len());
    if ramp.has_hard_step() && !ramp.needs_band_subdivision() {
        let stops = ramp.stops();
        for &t in &ring_ts {
            let mut found_dup = false;
            let first_idx = stops.partition_point(|s| s.pos < t - GEOM_EPS);
            if first_idx < stops.len() && (stops[first_idx].pos - t).abs() <= GEOM_EPS {
                let mut last_idx = first_idx;
                while last_idx + 1 < stops.len()
                    && (stops[last_idx + 1].pos - t).abs() <= GEOM_EPS
                {
                    last_idx += 1;
                }
                if last_idx > first_idx {
                    ring_entries.push((t, stops[first_idx].color));
                    ring_entries.push((t, stops[last_idx].color));
                    found_dup = true;
                }
            }
            if !found_dup {
                ring_entries.push((t, ramp.sample(t)));
            }
        }
    } else {
        for &t in &ring_ts {
            ring_entries.push((t, ramp.sample(t)));
        }
    }

    let unit_angles: Vec<Vec2> = (0..segs)
        .map(|i| {
            let a = TAU * (i as f32 / segs as f32);
            Vec2::new(a.cos(), a.sin())
        })
        .collect();

    if r_in <= GEOM_EPS {
        // Fan from focal point to ring 1, then quad strips outward.
        let center_col = ring_entries[0].1;
        let outer_rings = &ring_entries[1..];
        let ring_count = outer_rings.len();
        if ring_count == 0 {
            return;
        }
        let vtx_count = 1 + ring_count * segs;
        let idx_count = segs * 3 + (ring_count - 1) * segs * 6;
        let (base, uv) = begin_prim_mesh(draw_list, idx_count, vtx_count);

        draw_list.prim_write_vtx(focal, uv, center_col);
        for &(t, col) in outer_rings {
            let ring_center = focal + (center - focal) * t;
            let ring_r = radius * t;
            for &u in &unit_angles {
                draw_list.prim_write_vtx(ring_center + u * ring_r, uv, col);
            }
        }

        // Inner triangle fan (CW in +Y-down screen space).
        let r0_base = base + 1;
        for i in 0..segs {
            let next = if i + 1 == segs { 0 } else { i + 1 };
            write_tri_indices(draw_list, base, r0_base + i as u32, r0_base + next as u32);
        }
        // Outer concentric quad strips (CW in +Y-down screen space).
        for r in 0..(ring_count - 1) {
            let in_base = base + 1 + (r * segs) as u32;
            let out_base = in_base + segs as u32;
            for i in 0..segs {
                let next = if i + 1 == segs { 0 } else { i + 1 };
                let i0 = in_base + i as u32;
                let i1 = in_base + next as u32;
                let o0 = out_base + i as u32;
                let o1 = out_base + next as u32;
                write_quad_indices(draw_list, i0, o0, o1, i1);
            }
        }
    } else {
        // Hollow radial ring (annulus): only quad strips between `r_in` and `radius`.
        let ring_count = ring_entries.len();
        if ring_count < 2 {
            return;
        }
        let vtx_count = ring_count * segs;
        let idx_count = (ring_count - 1) * segs * 6;
        let (base, uv) = begin_prim_mesh(draw_list, idx_count, vtx_count);

        for &(t, col) in &ring_entries {
            let ring_center = focal + (center - focal) * t;
            let ring_r = lerp_f32(r_in, radius, t);
            for &u in &unit_angles {
                draw_list.prim_write_vtx(ring_center + u * ring_r, uv, col);
            }
        }
        for r in 0..(ring_count - 1) {
            let in_base = base + (r * segs) as u32;
            let out_base = in_base + segs as u32;
            for i in 0..segs {
                let next = if i + 1 == segs { 0 } else { i + 1 };
                let i0 = in_base + i as u32;
                let i1 = in_base + next as u32;
                let o0 = out_base + i as u32;
                let o1 = out_base + next as u32;
                write_quad_indices(draw_list, i0, o0, o1, i1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Conic (angular / sweep) gradients
// ---------------------------------------------------------------------------

/// Draws a full 360-degree conic (sweep) gradient disc centered at `center`.
///
/// `start_angle_rad` specifies where `t = 0.0` begins (`0.0` = +X axis,
/// `FRAC_PI_2` = +Y downward, `-FRAC_PI_2` = 12 o'clock).
pub fn add_conic_gradient_disc(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: f32,
    start_angle_rad: f32,
    ramp: &GradientRamp,
    num_segments: usize,
) {
    add_conic_gradient_disc_ex(
        draw_list,
        center,
        radius,
        0.0,
        start_angle_rad,
        TAU,
        None,
        ramp,
        num_segments,
    );
}

/// Convenience helper for drawing a hollow conic gradient ring / arc gauge.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn add_conic_gradient_ring(
    draw_list: &mut DrawList,
    center: Vec2,
    inner_radius: f32,
    outer_radius: f32,
    start_angle_rad: f32,
    sweep_angle_rad: f32,
    ramp: &GradientRamp,
    num_segments: usize,
) {
    add_conic_gradient_disc_ex(
        draw_list,
        center,
        outer_radius,
        inner_radius,
        start_angle_rad,
        sweep_angle_rad,
        None,
        ramp,
        num_segments,
    );
}

/// Extended conic gradient disc supporting an inner hole radius, partial arc
/// sweep angle, and explicit center vertex color override.
///
/// Hard-step stops (two stops with the same `pos`) emit duplicated seam
/// vertices so angular transitions stay razor-sharp.
#[allow(clippy::too_many_arguments)]
pub fn add_conic_gradient_disc_ex(
    draw_list: &mut DrawList,
    center: Vec2,
    outer_radius: f32,
    inner_radius: f32,
    start_angle_rad: f32,
    sweep_angle_rad: f32,
    center_color: Option<u32>,
    ramp: &GradientRamp,
    num_segments: usize,
) {
    if !outer_radius.is_finite()
        || outer_radius < 0.5
        || !sweep_angle_rad.is_finite()
        || sweep_angle_rad.abs() <= GEOM_EPS
        || ramp.is_fully_transparent()
    {
        return;
    }
    let sweep = sweep_angle_rad.clamp(-TAU, TAU);
    let ccw = sweep < 0.0;
    let r_in = if inner_radius.is_finite() && inner_radius > 0.0 {
        inner_radius.min(outer_radius - GEOM_EPS).max(0.0)
    } else {
        0.0
    };

    let segs = resolve_segments(
        outer_radius,
        num_segments,
        DEFAULT_CONIC_SEGMENTS,
        AUTO_CORNER_MAX_ERROR,
    );

    // Collect uniform angular samples merged with exact ramp stop parameters.
    let mut ts = Vec::with_capacity(segs + ramp.len() + 2);
    for i in 0..=segs {
        ts.push(i as f32 / segs as f32);
    }
    for s in ramp.stops() {
        ts.push(s.pos);
    }
    ts.sort_by(|a, b| cmp_f32_total(*a, *b));
    let mut write = 0usize;
    for read in 0..ts.len() {
        if write == 0 || ts[read] - ts[write - 1] > GEOM_EPS {
            ts[write] = ts[read];
            write += 1;
        }
    }
    ts.truncate(write);
    if ts.len() < 2 {
        return;
    }

    // Build explicit wedges `(t0, t1, col0, col1)` preserving hard steps.
    let has_hard = ramp.has_hard_step() && !ramp.needs_band_subdivision();
    let wedge_count = ts.len() - 1;
    let mut wedges: Vec<(f32, f32, u32, u32)> = Vec::with_capacity(wedge_count);
    for w in ts.windows(2) {
        let t0 = w[0];
        let t1 = w[1];
        if t1 - t0 <= GEOM_EPS {
            continue;
        }
        let (c0, c1) = if has_hard {
            if let (Some(cl), Some(cr)) = band_edge_colors(ramp, t0, t1) {
                (cl, cr)
            } else {
                (ramp.sample(t0), ramp.sample(t1))
            }
        } else {
            (ramp.sample(t0), ramp.sample(t1))
        };
        wedges.push((t0, t1, c0, c1));
    }
    if wedges.is_empty() {
        return;
    }

    let eff_wedges = wedges.len();
    if r_in <= GEOM_EPS {
        // Each wedge writes its own outer pair so hard seams never smear.
        let hub_col = center_color.unwrap_or_else(|| ramp.average_color(eff_wedges.max(12)));
        let vtx_count = 1 + eff_wedges * 2;
        let idx_count = eff_wedges * 3;
        let (base, uv) = begin_prim_mesh(draw_list, idx_count, vtx_count);

        draw_list.prim_write_vtx(center, uv, hub_col);
        for (i, &(t0, t1, c0, c1)) in wedges.iter().enumerate() {
            let a0 = start_angle_rad + sweep * t0;
            let a1 = start_angle_rad + sweep * t1;
            let p0 = Vec2::new(
                center.x + a0.cos() * outer_radius,
                center.y + a0.sin() * outer_radius,
            );
            let p1 = Vec2::new(
                center.x + a1.cos() * outer_radius,
                center.y + a1.sin() * outer_radius,
            );
            let vb = base + 1 + (i * 2) as u32;
            draw_list.prim_write_vtx(p0, uv, c0);
            draw_list.prim_write_vtx(p1, uv, c1);
            if ccw {
                write_tri_indices(draw_list, base, vb + 1, vb);
            } else {
                write_tri_indices(draw_list, base, vb, vb + 1);
            }
        }
    } else {
        // Hollow ring: independent quad per wedge for clean seams and exact arc.
        let vtx_count = eff_wedges * 4;
        let idx_count = eff_wedges * 6;
        let (base, uv) = begin_prim_mesh(draw_list, idx_count, vtx_count);

        for (i, &(t0, t1, c0, c1)) in wedges.iter().enumerate() {
            let a0 = start_angle_rad + sweep * t0;
            let a1 = start_angle_rad + sweep * t1;
            let d0 = Vec2::new(a0.cos(), a0.sin());
            let d1 = Vec2::new(a1.cos(), a1.sin());
            let vb = base + (i * 4) as u32;
            draw_list.prim_write_vtx(center + d0 * r_in, uv, c0);
            draw_list.prim_write_vtx(center + d0 * outer_radius, uv, c0);
            draw_list.prim_write_vtx(center + d1 * outer_radius, uv, c1);
            draw_list.prim_write_vtx(center + d1 * r_in, uv, c1);
            if ccw {
                write_quad_indices(draw_list, vb, vb + 3, vb + 2, vb + 1);
            } else {
                write_quad_indices(draw_list, vb, vb + 1, vb + 2, vb + 3);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rounded gradient rectangle
// ---------------------------------------------------------------------------

/// Draws a filled rounded rectangle shaded with an arbitrary-angle multi-stop
/// linear gradient.
///
/// Uses exact Sutherland-Hodgman slab clipping against the convex rounded
/// rectangle perimeter so stop transitions stay crisp across every corner and
/// angle. When `draw_list.flags` contains [`DrawListFlags::ANTI_ALIASED_FILL`],
/// a seamless outer fringe is emitted using the exact local gradient color with
/// zero alpha.
#[allow(clippy::too_many_arguments)]
pub fn add_rounded_gradient_rect(
    draw_list: &mut DrawList,
    p_min: Vec2,
    p_max: Vec2,
    rounding: f32,
    flags: DrawFlags,
    angle_rad: f32,
    ramp: &GradientRamp,
) {
    if p_min.x >= p_max.x || p_min.y >= p_max.y || ramp.is_fully_transparent() {
        return;
    }
    let size = p_max - p_min;
    let radii = CornerRadii::from_rect(size, rounding, flags);
    if radii.is_zero() {
        add_linear_gradient_rect(draw_list, p_min, p_max, angle_rad, ramp);
        return;
    }
    if let Some(uniform) = ramp.has_uniform_color() {
        draw_list.add_rect_filled_ex(p_min, p_max, uniform, rounding, flags);
        return;
    }

    let arc_segs = resolve_corner_segments(radii.max_radius(), 0);
    let mut perimeter = Vec::with_capacity(4 * (arc_segs + 1));
    build_unique_rounded_rect_poly(p_min, p_max, radii, arc_segs, &mut perimeter);
    if perimeter.len() < 3 {
        return;
    }

    let (p_start, p_end) = css_gradient_line(p_min, p_max, angle_rad);
    let axis = p_end - p_start;
    let len = axis.length();
    if len <= GEOM_EPS {
        draw_list.add_rect_filled_ex(p_min, p_max, ramp.sample(1.0), rounding, flags);
        return;
    }
    let dir = axis * len.recip();

    let mut splits = Vec::new();
    collect_ramp_splits(ramp, &mut splits);
    emit_convex_poly_linear_gradient(draw_list, &perimeter, p_start, dir, len, ramp, &mut splits);

    // Optional anti-aliased outer feather matching the exact local gradient color.
    if draw_list.flags.contains(DrawListFlags::ANTI_ALIASED_FILL) && draw_list.fringe_scale > 0.0 {
        emit_gradient_aa_fringe(
            draw_list,
            &perimeter,
            p_start,
            dir,
            len.recip(),
            ramp,
            draw_list.fringe_scale * 0.5,
        );
    }
}

/// Emits a thin transparent outer anti-aliasing fringe around a clockwise
/// convex polygon, preserving the local gradient RGB at each boundary vertex.
fn emit_gradient_aa_fringe(
    draw_list: &mut DrawList,
    poly: &[Vec2],
    origin: Vec2,
    dir: Vec2,
    inv_len: f32,
    ramp: &GradientRamp,
    half_fringe: f32,
) {
    let n = poly.len();
    if n < 3 || half_fringe <= 0.0 {
        return;
    }
    let mut normals = Vec::with_capacity(n);
    for i in 0..n {
        let next = if i + 1 == n { 0 } else { i + 1 };
        let d = poly[next] - poly[i];
        let l = d.length();
        if l > GEOM_EPS {
            // Outward normal for CW polygon in +Y-down screen space is (dy, -dx).
            normals.push(Vec2::new(d.y / l, -d.x / l));
        } else {
            normals.push(Vec2::ZERO);
        }
    }

    let (base, uv) = begin_prim_mesh(draw_list, n * 6, n * 2);
    for i in 0..n {
        let prev = if i == 0 { n - 1 } else { i - 1 };
        let avg = (normals[prev] + normals[i]) * 0.5;
        let avg_len_sq = avg.length_sqr();
        let miter = if avg_len_sq > 1.0e-4 {
            let inv = avg_len_sq.recip().min(4.0);
            avg * (inv * half_fringe)
        } else {
            Vec2::ZERO
        };
        let p_in = poly[i];
        let p_out = p_in + miter;
        let col = ramp.sample((p_in - origin).dot(dir) * inv_len);
        let col_trans = color_transparent_of(col);
        draw_list.prim_write_vtx(p_in, uv, col);
        draw_list.prim_write_vtx(p_out, uv, col_trans);
    }
    for i in 0..n {
        let next = if i + 1 == n { 0 } else { i + 1 };
        let i0 = base + (i * 2) as u32;
        let o0 = i0 + 1;
        let i1 = base + (next * 2) as u32;
        let o1 = i1 + 1;
        write_quad_indices(draw_list, i0, o0, o1, i1);
    }
}

// ---------------------------------------------------------------------------
// Soft shadow configuration (`ShadowFalloff` / `ShadowParams`)
// ---------------------------------------------------------------------------

/// Alpha falloff curve applied across a shadow's blur thickness from `t = 0.0`
/// (core boundary) to `t = 1.0` (outer edge).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShadowFalloff {
    /// Linear ramp `1.0 - t`.
    Linear,
    /// Quadratic decay `(1.0 - t)^2`.
    Quadratic,
    /// Hermite smoothstep `1.0 - (3t^2 - 2t^3)`.
    Smoothstep,
    /// Normalized truncated Gaussian `exp(-k * t^2)` mapped cleanly onto
    /// `f(0) = 1.0`, `f(1) = 0.0`.
    #[default]
    Gaussian,
}

impl ShadowFalloff {
    /// Evaluates the normalized shadow intensity in `[0.0, 1.0]` at distance
    /// ratio `t` (`0.0` = core edge, `1.0` = outer edge).
    ///
    /// Monotonically non-increasing for every variant.
    #[inline]
    pub fn eval(self, t: f32) -> f32 {
        let x = clamp01(t);
        if x <= 0.0 {
            return 1.0;
        }
        if x >= 1.0 {
            return 0.0;
        }
        match self {
            Self::Linear => 1.0 - x,
            Self::Quadratic => {
                let u = 1.0 - x;
                u * u
            }
            Self::Smoothstep => 1.0 - smoothstep01(x),
            Self::Gaussian => {
                let edge = (-GAUSSIAN_FALLOFF_K).exp();
                let val = (-GAUSSIAN_FALLOFF_K * x * x).exp();
                ((val - edge) / (1.0 - edge)).clamp(0.0, 1.0)
            }
        }
    }
}

/// Configuration for drop shadows, glows, and recessed inner shadows.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShadowParams {
    /// Peak shadow color and alpha in packed `IM_COL32` format.
    pub color: u32,
    /// Pixel displacement from the casting shape.
    pub offset: Vec2,
    /// Blur / feather radius in pixels.
    pub thickness: f32,
    /// Expands (positive) or shrinks (negative) the shadow core before blurring.
    pub spread: f32,
    /// Corner rounding radius matching the casting rectangle.
    pub rounding: f32,
    /// Corner flags controlling which rectangle corners are rounded.
    pub corner_flags: DrawFlags,
    /// Number of segments per rounded corner (`0` = automatic).
    pub segments: usize,
    /// Number of concentric falloff rings used for non-linear blur curves.
    pub rings: usize,
    /// Whether outer shadows fill the interior solid core behind the caster.
    pub fill_center: bool,
    /// Falloff curve from core boundary (`0.0`) to outer edge (`1.0`).
    pub falloff: ShadowFalloff,
}

impl Default for ShadowParams {
    fn default() -> Self {
        Self {
            color: im_col32(0, 0, 0, 128),
            offset: Vec2::new(0.0, 4.0),
            thickness: 16.0,
            spread: 0.0,
            rounding: 0.0,
            corner_flags: DrawFlags::ROUND_CORNERS_ALL,
            segments: 0,
            rings: DEFAULT_SHADOW_RINGS,
            fill_center: true,
            falloff: ShadowFalloff::Gaussian,
        }
    }
}

impl ShadowParams {
    /// Creates a shadow with explicit color and blur thickness and default
    /// Gaussian falloff.
    #[inline]
    pub fn new(color: u32, thickness: f32) -> Self {
        Self {
            color,
            thickness,
            ..Self::default()
        }
    }

    /// Creates a soft black drop shadow with the given offset, blur, and alpha.
    #[inline]
    pub fn drop_shadow(offset: Vec2, thickness: f32, alpha: u8) -> Self {
        Self {
            color: im_col32(0, 0, 0, alpha),
            offset,
            thickness,
            ..Self::default()
        }
    }

    /// Creates an un-offset colored glow around a shape.
    #[inline]
    pub fn glow(color: u32, thickness: f32) -> Self {
        Self {
            color,
            offset: Vec2::ZERO,
            thickness,
            fill_center: false,
            falloff: ShadowFalloff::Gaussian,
            ..Self::default()
        }
    }

    /// Creates an omnidirectional ambient shadow with subtle opacity.
    #[inline]
    pub fn ambient(thickness: f32, alpha: u8) -> Self {
        Self {
            color: im_col32(0, 0, 0, alpha),
            offset: Vec2::ZERO,
            thickness,
            falloff: ShadowFalloff::Smoothstep,
            ..Self::default()
        }
    }

    /// Creates a tight contact shadow anchored beneath an element.
    #[inline]
    pub fn contact(offset_y: f32, thickness: f32, alpha: u8) -> Self {
        Self {
            color: im_col32(0, 0, 0, alpha),
            offset: Vec2::new(0.0, offset_y),
            thickness,
            spread: -1.0,
            falloff: ShadowFalloff::Quadratic,
            ..Self::default()
        }
    }

    #[inline]
    pub const fn with_color(mut self, color: u32) -> Self {
        self.color = color;
        self
    }

    #[inline]
    pub const fn with_offset(mut self, offset: Vec2) -> Self {
        self.offset = offset;
        self
    }

    #[inline]
    pub const fn with_thickness(mut self, thickness: f32) -> Self {
        self.thickness = thickness;
        self
    }

    #[inline]
    pub const fn with_spread(mut self, spread: f32) -> Self {
        self.spread = spread;
        self
    }

    #[inline]
    pub const fn with_rounding(mut self, rounding: f32) -> Self {
        self.rounding = rounding;
        self
    }

    #[inline]
    pub const fn with_corner_flags(mut self, corner_flags: DrawFlags) -> Self {
        self.corner_flags = corner_flags;
        self
    }

    #[inline]
    pub const fn with_segments(mut self, segments: usize) -> Self {
        self.segments = segments;
        self
    }

    #[inline]
    pub const fn with_rings(mut self, rings: usize) -> Self {
        self.rings = rings;
        self
    }

    #[inline]
    pub const fn with_fill_center(mut self, fill_center: bool) -> Self {
        self.fill_center = fill_center;
        self
    }

    #[inline]
    pub const fn with_falloff(mut self, falloff: ShadowFalloff) -> Self {
        self.falloff = falloff;
        self
    }

    /// Returns the sanitized blur thickness (`>= 0.0`).
    #[inline]
    pub fn effective_thickness(&self) -> f32 {
        if self.thickness.is_finite() && self.thickness > 0.0 {
            self.thickness
        } else {
            0.0
        }
    }

    /// Returns the effective concentric ring count clamped to `1..=MAX_SHADOW_RINGS`.
    #[inline]
    pub fn effective_rings(&self) -> usize {
        self.rings.clamp(1, MAX_SHADOW_RINGS)
    }

    /// Evaluates the normalized alpha multiplier in `[0.0, 1.0]` at distance
    /// ratio `t` (`0.0` = core boundary, `1.0` = outer edge).
    #[inline]
    pub fn alpha_at(&self, t: f32) -> f32 {
        self.falloff.eval(t)
    }

    /// Returns the packed shadow color at distance ratio `t`.
    #[inline]
    pub fn color_at(&self, t: f32) -> u32 {
        if t >= 1.0 {
            return color_transparent_of(self.color);
        }
        color_scale_alpha(self.color, self.alpha_at(t))
    }

    /// Returns the outer axis-aligned bounding box covered by an outer shadow
    /// cast by `[p_min, p_max]`.
    #[inline]
    pub fn shadow_bounds(&self, p_min: Vec2, p_max: Vec2) -> Rect {
        let expand = self.spread + self.effective_thickness();
        Rect::new(
            p_min + self.offset - Vec2::splat(expand),
            p_max + self.offset + Vec2::splat(expand),
        )
    }
}

// ---------------------------------------------------------------------------
// Soft shadow primitives
// ---------------------------------------------------------------------------

/// Draws a soft outer drop shadow (or glow) for a rectangle using exact
/// Euclidean SDF ring dilation.
///
/// Even sharp rectangles (`params.rounding == 0.0`) expand smoothly into
/// circular corner fillets across the blur radius, matching physically blurred
/// drop shadows without miter spikes or sharp outer corners.
pub fn add_shadow_rect(
    draw_list: &mut DrawList,
    p_min: Vec2,
    p_max: Vec2,
    params: &ShadowParams,
) {
    if p_min.x >= p_max.x || p_min.y >= p_max.y || color_is_transparent(params.color) {
        return;
    }
    let thickness = params.effective_thickness();
    if thickness <= 0.0 && !params.fill_center {
        return;
    }

    let mut core_min = p_min + params.offset - Vec2::splat(params.spread);
    let mut core_max = p_max + params.offset + Vec2::splat(params.spread);

    // If negative spread collapses an axis, fold cleanly to the core midpoint.
    if core_min.x > core_max.x {
        let mx = 0.5 * (core_min.x + core_max.x);
        core_min.x = mx;
        core_max.x = mx;
    }
    if core_min.y > core_max.y {
        let my = 0.5 * (core_min.y + core_max.y);
        core_min.y = my;
        core_max.y = my;
    }

    let core_size = core_max - core_min;
    let base_rounding = (params.rounding + params.spread).max(0.0);
    let core_radii = CornerRadii::from_rect(core_size, base_rounding, params.corner_flags);

    // Crisp unblurred shadow fast path.
    if thickness <= GEOM_EPS {
        if params.fill_center && core_size.x > 0.0 && core_size.y > 0.0 {
            draw_list.add_rect_filled_ex(
                core_min,
                core_max,
                params.color,
                core_radii.max_radius(),
                params.corner_flags,
            );
        }
        return;
    }

    let arc_segs = resolve_corner_segments(core_radii.max_radius() + thickness, params.segments);
    let ring_pts = 4 * (arc_segs + 1);
    let rings = params.effective_rings();

    // Generate ring positions: k = 0 (core boundary) ..= rings (outer fade edge).
    let mut all_rings = Vec::with_capacity((rings + 1) * ring_pts);
    let mut ring_cols = Vec::with_capacity(rings + 1);
    for k in 0..=rings {
        let t = k as f32 / rings as f32;
        let dist = thickness * t;
        push_dilated_rect_ring(core_min, core_max, core_radii, dist, arc_segs, &mut all_rings);
        ring_cols.push(params.color_at(t));
    }

    let has_core_area = params.fill_center && core_size.x > GEOM_EPS && core_size.y > GEOM_EPS;
    let extra_center_vtx = usize::from(has_core_area);
    let center_tris = if has_core_area { ring_pts } else { 0 };

    let vtx_count = extra_center_vtx + (rings + 1) * ring_pts;
    let idx_count = center_tris * 3 + rings * ring_pts * 6;
    let (base, uv) = begin_prim_mesh(draw_list, idx_count, vtx_count);

    // Write ring vertices in order: ring 0 ..= ring N.
    for (k, &col) in ring_cols.iter().enumerate() {
        let start = k * ring_pts;
        for &p in &all_rings[start..start + ring_pts] {
            draw_list.prim_write_vtx(p, uv, col);
        }
    }
    let center_idx = if has_core_area {
        let idx = base + ((rings + 1) * ring_pts) as u32;
        let c = Vec2::new((core_min.x + core_max.x) * 0.5, (core_min.y + core_max.y) * 0.5);
        draw_list.prim_write_vtx(c, uv, ring_cols[0]);
        Some(idx)
    } else {
        None
    };

    // Emit optional core fill fan (CW in +Y-down screen space).
    if let Some(c_idx) = center_idx {
        for i in 0..ring_pts {
            let next = if i + 1 == ring_pts { 0 } else { i + 1 };
            write_tri_indices(draw_list, c_idx, base + i as u32, base + next as u32);
        }
    }

    // Emit concentric blur bands outward (CW in +Y-down screen space).
    for k in 0..rings {
        let in_base = base + (k * ring_pts) as u32;
        let out_base = in_base + ring_pts as u32;
        for i in 0..ring_pts {
            let next = if i + 1 == ring_pts { 0 } else { i + 1 };
            let i0 = in_base + i as u32;
            let i1 = in_base + next as u32;
            let o0 = out_base + i as u32;
            let o1 = out_base + next as u32;
            write_quad_indices(draw_list, i0, o0, o1, i1);
        }
    }
}

/// Draws a soft outer drop shadow (or radial glow) for a circle centered at
/// `center` with `radius`.
///
/// When `core_radius = (radius + params.spread).max(0.0)` collapses to zero,
/// the shadow renders cleanly as a radial glow fan starting directly at the
/// shifted center.
pub fn add_shadow_circle(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: f32,
    params: &ShadowParams,
) {
    if !radius.is_finite() || radius < 0.0 || color_is_transparent(params.color) {
        return;
    }
    let thickness = params.effective_thickness();
    let shadow_center = center + params.offset;
    let core_r = (radius + params.spread).max(0.0);

    if thickness <= GEOM_EPS {
        if params.fill_center && core_r >= 0.5 {
            draw_list.add_circle_filled_ex(shadow_center, core_r, params.color, params.segments);
        }
        return;
    }

    let outer_r = core_r + thickness;
    if outer_r < 0.5 {
        return;
    }
    let segs = resolve_segments(outer_r, params.segments, DEFAULT_RADIAL_SEGMENTS, AUTO_CORNER_MAX_ERROR);
    let rings = params.effective_rings();

    let unit_dirs: Vec<Vec2> = (0..segs)
        .map(|i| {
            let a = TAU * (i as f32 / segs as f32);
            Vec2::new(a.cos(), a.sin())
        })
        .collect();

    if core_r <= GEOM_EPS {
        // Pure radial glow starting at center vertex with peak alpha.
        let vtx_count = 1 + rings * segs;
        let idx_count = segs * 3 + (rings - 1) * segs * 6;
        let (base, uv) = begin_prim_mesh(draw_list, idx_count, vtx_count);

        draw_list.prim_write_vtx(shadow_center, uv, params.color_at(0.0));
        for k in 1..=rings {
            let t = k as f32 / rings as f32;
            let r = thickness * t;
            let col = params.color_at(t);
            for &u in &unit_dirs {
                draw_list.prim_write_vtx(shadow_center + u * r, uv, col);
            }
        }
        let r0_base = base + 1;
        for i in 0..segs {
            let next = if i + 1 == segs { 0 } else { i + 1 };
            write_tri_indices(draw_list, base, r0_base + i as u32, r0_base + next as u32);
        }
        for k in 0..(rings - 1) {
            let in_base = base + 1 + (k * segs) as u32;
            let out_base = in_base + segs as u32;
            for i in 0..segs {
                let next = if i + 1 == segs { 0 } else { i + 1 };
                write_quad_indices(
                    draw_list,
                    in_base + i as u32,
                    out_base + i as u32,
                    out_base + next as u32,
                    in_base + next as u32,
                );
            }
        }
        return;
    }

    let has_core = params.fill_center;
    let center_vtx = usize::from(has_core);
    let center_tris = if has_core { segs } else { 0 };
    let vtx_count = center_vtx + (rings + 1) * segs;
    let idx_count = center_tris * 3 + rings * segs * 6;
    let (base, uv) = begin_prim_mesh(draw_list, idx_count, vtx_count);

    for k in 0..=rings {
        let t = k as f32 / rings as f32;
        let r = core_r + thickness * t;
        let col = params.color_at(t);
        for &u in &unit_dirs {
            draw_list.prim_write_vtx(shadow_center + u * r, uv, col);
        }
    }
    let center_idx = if has_core {
        let idx = base + ((rings + 1) * segs) as u32;
        draw_list.prim_write_vtx(shadow_center, uv, params.color_at(0.0));
        Some(idx)
    } else {
        None
    };

    if let Some(c_idx) = center_idx {
        for i in 0..segs {
            let next = if i + 1 == segs { 0 } else { i + 1 };
            write_tri_indices(draw_list, c_idx, base + i as u32, base + next as u32);
        }
    }
    for k in 0..rings {
        let in_base = base + (k * segs) as u32;
        let out_base = in_base + segs as u32;
        for i in 0..segs {
            let next = if i + 1 == segs { 0 } else { i + 1 };
            write_quad_indices(
                draw_list,
                in_base + i as u32,
                out_base + i as u32,
                out_base + next as u32,
                in_base + next as u32,
            );
        }
    }
}

/// Draws a soft recessed **inner** shadow strictly inside `[p_min, p_max]`.
///
/// The outer boundary always stays flush with `[p_min, p_max]` (honoring
/// `params.rounding` and `params.corner_flags`), while the inner transparent
/// aperture shifts by `params.offset` and shrinks by
/// `params.thickness + params.spread`. Every vertex is guaranteed by convexity
/// to remain inside `[p_min, p_max]`.
pub fn add_inner_shadow_rect(
    draw_list: &mut DrawList,
    p_min: Vec2,
    p_max: Vec2,
    params: &ShadowParams,
) {
    if p_min.x >= p_max.x || p_min.y >= p_max.y || color_is_transparent(params.color) {
        return;
    }
    let thickness = params.effective_thickness();
    let inset = (thickness + params.spread).max(0.0);
    if inset <= GEOM_EPS && params.offset.length_sqr() <= GEOM_EPS {
        return;
    }

    let outer_size = p_max - p_min;
    let outer_radii = CornerRadii::from_rect(outer_size, params.rounding, params.corner_flags);

    // Compute inner transparent aperture clamped strictly inside [p_min, p_max].
    let mut inner_min = Vec2::new(
        (p_min.x + inset + params.offset.x).clamp(p_min.x, p_max.x),
        (p_min.y + inset + params.offset.y).clamp(p_min.y, p_max.y),
    );
    let mut inner_max = Vec2::new(
        (p_max.x - inset + params.offset.x).clamp(p_min.x, p_max.x),
        (p_max.y - inset + params.offset.y).clamp(p_min.y, p_max.y),
    );
    if inner_min.x > inner_max.x {
        let mx = (0.5 * (inner_min.x + inner_max.x)).clamp(p_min.x, p_max.x);
        inner_min.x = mx;
        inner_max.x = mx;
    }
    if inner_min.y > inner_max.y {
        let my = (0.5 * (inner_min.y + inner_max.y)).clamp(p_min.y, p_max.y);
        inner_min.y = my;
        inner_max.y = my;
    }

    let inner_size = inner_max - inner_min;
    let inner_base_r = (params.rounding - inset).max(0.0);
    let inner_radii = CornerRadii::from_rect(inner_size, inner_base_r, params.corner_flags);

    let arc_segs = resolve_corner_segments(outer_radii.max_radius(), params.segments);
    let ring_pts = 4 * (arc_segs + 1);
    let rings = params.effective_rings();

    let mut outer_ring = Vec::with_capacity(ring_pts);
    let mut inner_ring = Vec::with_capacity(ring_pts);
    push_rounded_rect_ring(p_min, p_max, outer_radii, arc_segs, &mut outer_ring);
    push_rounded_rect_ring(inner_min, inner_max, inner_radii, arc_segs, &mut inner_ring);

    let vtx_count = (rings + 1) * ring_pts;
    let idx_count = rings * ring_pts * 6;
    let (base, uv) = begin_prim_mesh(draw_list, idx_count, vtx_count);

    // Ring 0 sits on the outer frame (peak shadow alpha); ring `rings` sits on
    // the inner aperture (zero alpha).
    for k in 0..=rings {
        let t = k as f32 / rings as f32;
        let col = params.color_at(t);
        for i in 0..ring_pts {
            let p_out = outer_ring[i];
            let p_in = inner_ring[i];
            let pos = p_out + (p_in - p_out) * t;
            draw_list.prim_write_vtx(pos, uv, col);
        }
    }

    // Emit clockwise inward bands (outer k -> inner k+1).
    for k in 0..rings {
        let out_base = base + (k * ring_pts) as u32;
        let in_base = out_base + ring_pts as u32;
        for i in 0..ring_pts {
            let next = if i + 1 == ring_pts { 0 } else { i + 1 };
            write_quad_indices(
                draw_list,
                out_base + i as u32,
                out_base + next as u32,
                in_base + next as u32,
                in_base + i as u32,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Asserts structural integrity of every command, index, and vertex.
    fn assert_draw_list_valid(list: &DrawList) {
        let mut total_elems = 0usize;
        for (ci, cmd) in list.cmd_buffer.iter().enumerate() {
            let start = cmd.idx_offset as usize;
            let end = start + cmd.elem_count as usize;
            assert!(
                end <= list.idx_buffer.len(),
                "cmd[{ci}] index range {start}..{end} exceeds idx_buffer len {}",
                list.idx_buffer.len()
            );
            assert_eq!(
                cmd.elem_count % 3,
                0,
                "cmd[{ci}] elem_count {} is not a multiple of 3",
                cmd.elem_count
            );
            for &idx in &list.idx_buffer[start..end] {
                let abs = cmd.vtx_offset as usize + idx as usize;
                assert!(
                    abs < list.vtx_buffer.len(),
                    "cmd[{ci}] vertex index {abs} out of bounds (len {})",
                    list.vtx_buffer.len()
                );
            }
            total_elems += cmd.elem_count as usize;
        }
        assert_eq!(total_elems, list.idx_buffer.len());
        for (vi, v) in list.vtx_buffer.iter().enumerate() {
            assert!(
                v.pos[0].is_finite() && v.pos[1].is_finite(),
                "vtx[{vi}] has non-finite pos: {:?}",
                v.pos
            );
            assert!(
                v.uv[0].is_finite() && v.uv[1].is_finite(),
                "vtx[{vi}] has non-finite uv: {:?}",
                v.uv
            );
        }
    }

    fn assert_vertices_within(list: &DrawList, p_min: Vec2, p_max: Vec2, tol: f32) {
        for (i, v) in list.vtx_buffer.iter().enumerate() {
            assert!(
                v.pos[0] >= p_min.x - tol
                    && v.pos[0] <= p_max.x + tol
                    && v.pos[1] >= p_min.y - tol
                    && v.pos[1] <= p_max.y + tol,
                "vtx[{i}] pos {:?} outside [{p_min:?}, {p_max:?}] (tol={tol})",
                v.pos
            );
        }
    }

    fn assert_channel_near(actual: u32, expected: u32, tol: i32) {
        let dr = (im_col32_r(actual) as i32 - im_col32_r(expected) as i32).abs();
        let dg = (im_col32_g(actual) as i32 - im_col32_g(expected) as i32).abs();
        let db = (im_col32_b(actual) as i32 - im_col32_b(expected) as i32).abs();
        let da = (im_col32_a(actual) as i32 - im_col32_a(expected) as i32).abs();
        assert!(
            dr <= tol && dg <= tol && db <= tol && da <= tol,
            "color mismatch: actual=({},{},{},{}) expected=({},{},{},{}) tol={tol}",
            im_col32_r(actual),
            im_col32_g(actual),
            im_col32_b(actual),
            im_col32_a(actual),
            im_col32_r(expected),
            im_col32_g(expected),
            im_col32_b(expected),
            im_col32_a(expected),
        );
    }

    fn signed_tri_area(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    }

    /// Asserts no non-degenerate triangle is wound counter-clockwise in +Y-down
    /// screen space.
    fn assert_cw_winding(list: &DrawList) {
        for tri in list.idx_buffer.chunks_exact(3) {
            let a = list.vtx_buffer[tri[0] as usize].pos;
            let b = list.vtx_buffer[tri[1] as usize].pos;
            let c = list.vtx_buffer[tri[2] as usize].pos;
            let area = signed_tri_area(a, b, c);
            assert!(
                area >= -1.0e-3,
                "CCW triangle detected: area={area} pts=({a:?}, {b:?}, {c:?})"
            );
        }
    }

    #[test]
    fn gradient_ramp_sorting_clamping_and_helpers() {
        let mut ramp = GradientRamp::from_stops([
            GradientStop::from_rgba(1.5, 0, 0, 255, 255),
            GradientStop::from_rgba(-0.2, 255, 0, 0, 255),
            GradientStop::from_rgba(0.5, 0, 255, 0, 255),
            GradientStop::from_rgba(f32::NAN, 10, 20, 30, 255),
        ]);
        assert_eq!(ramp.len(), 4);
        assert_eq!(ramp.stops()[0].pos, 0.0);
        assert_eq!(ramp.stops()[1].pos, 0.0);
        assert_eq!(ramp.stops()[2].pos, 0.5);
        assert_eq!(ramp.stops()[3].pos, 1.0);

        let rev = ramp.reversed();
        assert_eq!(rev.stops()[0].color, im_col32(0, 0, 255, 255));
        assert_eq!(rev.stops()[3].color, im_col32(255, 0, 0, 255));

        let faded = ramp.with_global_alpha(0.5);
        assert!((im_col32_a(faded.sample(0.5)) as i32 - 128).abs() <= 1);

        let lut: [u32; 5] = ramp.bake_lut();
        assert_eq!(lut[2], im_col32(0, 255, 0, 255));
        assert_eq!(lut[4], im_col32(0, 0, 255, 255));

        let mut out = [0u32; 3];
        ramp.sample_many(&[0.0, 0.5, 1.0], &mut out);
        assert_eq!(out[1], im_col32(0, 255, 0, 255));
        assert_eq!(out[2], im_col32(0, 0, 255, 255));

        ramp.clear();
        assert!(ramp.is_empty());
        assert!(ramp.is_fully_transparent());
        assert_eq!(ramp.has_uniform_color(), None);

        let solid = GradientRamp::two_stop(im_col32(12, 34, 56, 255), im_col32(12, 34, 56, 255));
        assert_eq!(solid.has_uniform_color(), Some(im_col32(12, 34, 56, 255)));

        // Presets must be non-empty and opaque.
        for preset in [
            GradientRamp::sunset(),
            GradientRamp::ocean(),
            GradientRamp::grayscale(),
            GradientRamp::hue_wheel(),
            GradientRamp::viridis(),
        ] {
            assert!(!preset.is_empty());
            assert!(!preset.is_fully_transparent());
        }
    }

    #[test]
    fn sample_gradient_handles_unsorted_edges_and_modes() {
        let red = im_col32(255, 0, 0, 255);
        let green = im_col32(0, 255, 0, 255);
        let blue = im_col32(0, 0, 255, 255);

        assert_eq!(sample_gradient(&[], 0.5), 0);
        assert_eq!(sample_gradient(&[GradientStop::new(0.4, red)], 0.9), red);

        let unsorted = [
            GradientStop::new(1.0, blue),
            GradientStop::new(0.0, red),
            GradientStop::new(0.5, green),
        ];
        assert_eq!(sample_gradient(&unsorted, -1.0), red);
        assert_eq!(sample_gradient(&unsorted, 0.0), red);
        assert_eq!(sample_gradient(&unsorted, 0.5), green);
        assert_eq!(sample_gradient(&unsorted, 1.0), blue);
        assert_eq!(sample_gradient(&unsorted, 2.0), blue);
        assert_eq!(sample_gradient(&unsorted, f32::NAN), red);

        // LinearRgb midpoint between red and green is brighter than sRGB midpoint.
        let srgb_mid = sample_gradient_ex(
            &unsorted,
            0.25,
            GradientInterpolation::Srgb,
            GradientSpread::Clamp,
        );
        let lin_mid = sample_gradient_ex(
            &unsorted,
            0.25,
            GradientInterpolation::LinearRgb,
            GradientSpread::Clamp,
        );
        assert!(im_col32_r(lin_mid) > im_col32_r(srgb_mid));
        assert!(im_col32_g(lin_mid) > im_col32_g(srgb_mid));

        // Premultiplied alpha keeps pure red hue when fading to transparent black.
        let fade = [
            GradientStop::from_rgba(0.0, 255, 0, 0, 255),
            GradientStop::from_rgba(1.0, 0, 0, 0, 0),
        ];
        let pma_mid = sample_gradient_ex(
            &fade,
            0.5,
            GradientInterpolation::PremultipliedAlpha,
            GradientSpread::Clamp,
        );
        assert_channel_near(pma_mid, im_col32(255, 0, 0, 128), 2);

        // Repeat and Mirror spread modes.
        let two = [GradientStop::new(0.0, red), GradientStop::new(1.0, blue)];
        let rep = sample_gradient_ex(
            &two,
            1.25,
            GradientInterpolation::Srgb,
            GradientSpread::Repeat,
        );
        assert_channel_near(rep, sample_gradient(&two, 0.25), 1);

        let mir = sample_gradient_ex(
            &two,
            1.25,
            GradientInterpolation::Srgb,
            GradientSpread::Mirror,
        );
        assert_channel_near(mir, sample_gradient(&two, 0.75), 1);
    }

    #[test]
    fn hard_step_stop_transition_preserved() {
        let ramp = GradientRamp::from_stops([
            GradientStop::from_rgb(0.0, 255, 0, 0),
            GradientStop::from_rgb(0.5, 255, 0, 0),
            GradientStop::from_rgb(0.5, 0, 0, 255),
            GradientStop::from_rgb(1.0, 0, 0, 255),
        ]);
        assert!(ramp.has_hard_step());
        assert_eq!(ramp.sample(0.49), im_col32(255, 0, 0, 255));
        assert_eq!(ramp.sample(0.51), im_col32(0, 0, 255, 255));

        let mut list = DrawList::new();
        add_linear_gradient_rect(
            &mut list,
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 40.0),
            0.0,
            &ramp,
        );
        assert_draw_list_valid(&list);
        assert_cw_winding(&list);
        // Left band ends red, right band starts blue.
        assert_eq!(list.cmd_buffer.len(), 1);
        assert_eq!(list.vtx_buffer.len(), 8);
        assert_eq!(list.vtx_buffer[0].col, im_col32(255, 0, 0, 255));
        assert_eq!(list.vtx_buffer[1].col, im_col32(255, 0, 0, 255));
        assert_eq!(list.vtx_buffer[4].col, im_col32(0, 0, 255, 255));
        assert_eq!(list.vtx_buffer[5].col, im_col32(0, 0, 255, 255));
    }

    #[test]
    fn linear_gradient_rect_angles_and_early_outs() {
        let ramp = GradientRamp::sunset();
        let p_min = Vec2::new(10.0, 20.0);
        let p_max = Vec2::new(150.0, 90.0);

        for deg in [0.0_f32, 30.0, 45.0, 90.0, 135.0, 180.0, 240.0, 270.0, -35.0] {
            let mut list = DrawList::new();
            add_linear_gradient_rect(&mut list, p_min, p_max, deg.to_radians(), &ramp);
            assert_draw_list_valid(&list);
            assert_vertices_within(&list, p_min, p_max, 0.01);
            assert_cw_winding(&list);
            assert!(!list.vtx_buffer.is_empty());
        }

        // Non-linear + repeat mode.
        let repeat_lin = GradientRamp::ocean()
            .with_interpolation(GradientInterpolation::LinearRgb)
            .with_spread(GradientSpread::Repeat);
        let mut list = DrawList::new();
        add_linear_gradient_rect_line(
            &mut list,
            p_min,
            p_max,
            p_min,
            p_min + Vec2::new(40.0, 30.0),
            &repeat_lin,
        );
        assert_draw_list_valid(&list);
        assert_vertices_within(&list, p_min, p_max, 0.01);
        assert_cw_winding(&list);

        // Two-color fast path.
        let mut fast = DrawList::new();
        add_linear_gradient_rect_two_color(
            &mut fast,
            p_min,
            p_max,
            im_col32(255, 0, 0, 255),
            im_col32(0, 0, 255, 255),
            true,
        );
        assert_draw_list_valid(&fast);
        assert_eq!(fast.vtx_buffer.len(), 4);
        assert_eq!(fast.idx_buffer.len(), 6);

        // Degenerate / transparent early-outs emit nothing.
        let mut empty = DrawList::new();
        add_linear_gradient_rect(&mut empty, p_max, p_min, 0.5, &ramp);
        add_linear_gradient_rect(&mut empty, p_min, p_max, 0.5, &GradientRamp::new());
        add_linear_gradient_rect(
            &mut empty,
            p_min,
            p_max,
            0.5,
            &GradientRamp::two_stop(im_col32(0, 0, 0, 0), im_col32(255, 255, 255, 0)),
        );
        assert!(empty.vtx_buffer.is_empty());
        assert!(empty.idx_buffer.is_empty());
    }

    #[test]
    fn radial_gradient_circle_valid_and_alpha_falloff() {
        let ramp = GradientRamp::from_stops([
            GradientStop::from_rgba(0.0, 255, 200, 100, 255),
            GradientStop::from_rgba(0.5, 255, 100, 50, 128),
            GradientStop::from_rgba(1.0, 255, 0, 0, 0),
        ]);
        let center = Vec2::new(80.0, 60.0);
        let radius = 40.0;

        let mut list = DrawList::new();
        add_radial_gradient_circle(&mut list, center, radius, &ramp, 24);
        assert_draw_list_valid(&list);
        assert_cw_winding(&list);

        // 1 center + 2 rings * 24 segs = 49 vertices.
        assert_eq!(list.vtx_buffer.len(), 1 + 2 * 24);
        assert_eq!(im_col32_a(list.vtx_buffer[0].col), 255);
        assert_eq!(im_col32_a(list.vtx_buffer[1].col), 128);
        assert_eq!(im_col32_a(list.vtx_buffer[1 + 24].col), 0);

        for v in &list.vtx_buffer {
            let d = (Vec2::new(v.pos[0], v.pos[1]) - center).length();
            assert!(d <= radius + 0.01, "vertex distance {d} exceeded radius {radius}");
        }

        // Extended focal offset + inner hole.
        let mut ex = DrawList::new();
        add_radial_gradient_circle_ex(
            &mut ex,
            center,
            radius,
            Vec2::new(12.0, -8.0),
            10.0,
            &ramp,
            0,
        );
        assert_draw_list_valid(&ex);
        assert_cw_winding(&ex);
        assert!(!ex.vtx_buffer.is_empty());

        // Early-outs.
        let mut empty = DrawList::new();
        add_radial_gradient_circle(&mut empty, center, 0.0, &ramp, 16);
        add_radial_gradient_circle(&mut empty, center, -5.0, &ramp, 16);
        assert!(empty.vtx_buffer.is_empty());
    }

    #[test]
    fn conic_gradient_disc_and_ring_valid_with_hard_seams() {
        let ramp = GradientRamp::hue_wheel();
        let center = Vec2::new(100.0, 100.0);

        let mut list = DrawList::new();
        add_conic_gradient_disc(&mut list, center, 50.0, -FRAC_PI_2, &ramp, 36);
        assert_draw_list_valid(&list);
        assert_cw_winding(&list);
        for v in &list.vtx_buffer {
            let d = (Vec2::new(v.pos[0], v.pos[1]) - center).length();
            assert!(d <= 50.01);
        }

        // Hard-step conic disc preserves distinct seam colors at 0.5.
        let split = GradientRamp::from_stops([
            GradientStop::from_rgb(0.0, 255, 0, 0),
            GradientStop::from_rgb(0.5, 255, 0, 0),
            GradientStop::from_rgb(0.5, 0, 255, 0),
            GradientStop::from_rgb(1.0, 0, 255, 0),
        ]);
        let mut hard = DrawList::new();
        add_conic_gradient_disc(&mut hard, center, 30.0, 0.0, &split, 4);
        assert_draw_list_valid(&hard);
        assert_cw_winding(&hard);
        let has_red = hard.vtx_buffer.iter().any(|v| v.col == im_col32(255, 0, 0, 255));
        let has_green = hard.vtx_buffer.iter().any(|v| v.col == im_col32(0, 255, 0, 255));
        assert!(has_red && has_green);

        // Partial hollow conic ring (both CW and CCW sweeps).
        let mut ring_cw = DrawList::new();
        add_conic_gradient_ring(&mut ring_cw, center, 20.0, 40.0, 0.0, PI, &ramp, 24);
        assert_draw_list_valid(&ring_cw);
        assert_cw_winding(&ring_cw);

        let mut ring_ccw = DrawList::new();
        add_conic_gradient_ring(&mut ring_ccw, center, 20.0, 40.0, 0.0, -PI, &ramp, 24);
        assert_draw_list_valid(&ring_ccw);
        assert_cw_winding(&ring_ccw);
    }

    #[test]
    fn rounded_gradient_rect_valid_across_corner_flags() {
        let ramp = GradientRamp::viridis();
        let p_min = Vec2::new(20.0, 30.0);
        let p_max = Vec2::new(180.0, 110.0);

        for flags in [
            DrawFlags::ROUND_CORNERS_ALL,
            DrawFlags::ROUND_CORNERS_TOP,
            DrawFlags::ROUND_CORNERS_LEFT,
            DrawFlags::ROUND_CORNERS_NONE,
        ] {
            let mut list = DrawList::new();
            add_rounded_gradient_rect(&mut list, p_min, p_max, 14.0, flags, 0.6, &ramp);
            assert_draw_list_valid(&list);
            // Allow half-fringe margin for AA border vertices.
            assert_vertices_within(&list, p_min, p_max, 2.0);
            assert_cw_winding(&list);
            assert!(!list.vtx_buffer.is_empty());
        }

        // Without AA, every vertex lies strictly inside [p_min, p_max].
        let mut crisp = DrawList::new();
        crisp.flags = DrawListFlags::NONE;
        add_rounded_gradient_rect(
            &mut crisp,
            p_min,
            p_max,
            16.0,
            DrawFlags::ROUND_CORNERS_ALL,
            0.0,
            &ramp,
        );
        assert_draw_list_valid(&crisp);
        assert_vertices_within(&crisp, p_min, p_max, 0.01);
        assert_cw_winding(&crisp);
    }

    #[test]
    fn shadow_falloff_curves_monotonic_and_bounded() {
        for falloff in [
            ShadowFalloff::Linear,
            ShadowFalloff::Quadratic,
            ShadowFalloff::Smoothstep,
            ShadowFalloff::Gaussian,
        ] {
            assert_eq!(falloff.eval(0.0), 1.0);
            assert_eq!(falloff.eval(1.0), 0.0);
            assert_eq!(falloff.eval(-0.5), 1.0);
            assert_eq!(falloff.eval(1.5), 0.0);
            let mut prev = 1.0_f32;
            for i in 1..=20 {
                let t = i as f32 / 20.0;
                let v = falloff.eval(t);
                assert!(v <= prev + 1.0e-6, "{falloff:?} non-monotonic at t={t}: {v} > {prev}");
                assert!((0.0..=1.0).contains(&v));
                prev = v;
            }
        }

        let p = ShadowParams::drop_shadow(Vec2::new(2.0, 6.0), 12.0, 200)
            .with_spread(3.0)
            .with_rounding(8.0);
        let bounds = p.shadow_bounds(Vec2::new(10.0, 20.0), Vec2::new(110.0, 80.0));
        assert_eq!(bounds.min, Vec2::new(-3.0, 11.0));
        assert_eq!(bounds.max, Vec2::new(127.0, 101.0));
    }

    #[test]
    fn shadow_rect_valid_bounds_and_alpha_falloff() {
        let p_min = Vec2::new(50.0, 50.0);
        let p_max = Vec2::new(200.0, 130.0);
        let params = ShadowParams::drop_shadow(Vec2::new(4.0, 8.0), 20.0, 180)
            .with_rounding(10.0)
            .with_spread(2.0)
            .with_rings(5)
            .with_segments(4)
            .with_falloff(ShadowFalloff::Gaussian);

        let mut list = DrawList::new();
        add_shadow_rect(&mut list, p_min, p_max, &params);
        assert_draw_list_valid(&list);
        assert_cw_winding(&list);

        let bounds = params.shadow_bounds(p_min, p_max);
        assert_vertices_within(&list, bounds.min, bounds.max, 0.05);

        // Verify strictly non-increasing alpha across rings 0..=5.
        let ring_pts = 4 * (4 + 1);
        let mut prev_alpha = 255u8;
        for k in 0..=5 {
            let a = im_col32_a(list.vtx_buffer[k * ring_pts].col);
            assert!(a <= prev_alpha, "ring {k} alpha {a} > prev {prev_alpha}");
            if k == 0 {
                assert_eq!(a, 180);
            }
            if k == 5 {
                assert_eq!(a, 0);
            }
            prev_alpha = a;
        }

        // Hollow shadow (fill_center = false) omits center vertex and fan.
        let mut hollow = DrawList::new();
        add_shadow_rect(&mut hollow, p_min, p_max, &params.with_fill_center(false));
        assert_draw_list_valid(&hollow);
        assert_cw_winding(&hollow);
        assert_eq!(hollow.vtx_buffer.len(), list.vtx_buffer.len() - 1);

        // Sharp corners & partial flags & negative spread.
        let sharp = ShadowParams::ambient(14.0, 120)
            .with_rounding(0.0)
            .with_corner_flags(DrawFlags::ROUND_CORNERS_NONE)
            .with_spread(-4.0);
        let mut sharp_list = DrawList::new();
        add_shadow_rect(&mut sharp_list, p_min, p_max, &sharp);
        assert_draw_list_valid(&sharp_list);
        assert_cw_winding(&sharp_list);

        // Unblurred shadow fast path.
        let mut crisp = DrawList::new();
        add_shadow_rect(&mut crisp, p_min, p_max, &params.with_thickness(0.0));
        assert_draw_list_valid(&crisp);
        assert!(!crisp.vtx_buffer.is_empty());

        // Early-outs.
        let mut empty = DrawList::new();
        add_shadow_rect(&mut empty, p_max, p_min, &params);
        add_shadow_rect(&mut empty, p_min, p_max, &params.with_color(0));
        assert!(empty.vtx_buffer.is_empty());
    }

    #[test]
    fn shadow_circle_valid_and_alpha_falloff() {
        let center = Vec2::new(120.0, 90.0);
        let radius = 32.0;
        let params = ShadowParams::drop_shadow(Vec2::new(0.0, 6.0), 18.0, 160)
            .with_rings(6)
            .with_segments(24)
            .with_falloff(ShadowFalloff::Smoothstep);

        let mut list = DrawList::new();
        add_shadow_circle(&mut list, center, radius, &params);
        assert_draw_list_valid(&list);
        assert_cw_winding(&list);

        let shadow_center = center + params.offset;
        for v in &list.vtx_buffer {
            let d = (Vec2::new(v.pos[0], v.pos[1]) - shadow_center).length();
            assert!(d <= radius + params.thickness + 0.05);
        }

        let mut prev_alpha = 255u8;
        for k in 0..=6 {
            let a = im_col32_a(list.vtx_buffer[k * 24].col);
            assert!(a <= prev_alpha);
            if k == 0 {
                assert_eq!(a, 160);
            }
            if k == 6 {
                assert_eq!(a, 0);
            }
            prev_alpha = a;
        }

        // Core-less radial glow (radius == 0).
        let glow_params = ShadowParams::glow(im_col32(80, 180, 255, 220), 24.0)
            .with_rings(4)
            .with_segments(16);
        let mut glow = DrawList::new();
        add_shadow_circle(&mut glow, center, 0.0, &glow_params);
        assert_draw_list_valid(&glow);
        assert_cw_winding(&glow);
        assert_eq!(im_col32_a(glow.vtx_buffer[0].col), 220);
        assert_eq!(im_col32_a(glow.vtx_buffer.last().unwrap().col), 0);
    }

    #[test]
    fn inner_shadow_rect_stays_inside_bounds_with_alpha_falloff() {
        let p_min = Vec2::new(40.0, 40.0);
        let p_max = Vec2::new(220.0, 140.0);
        let params = ShadowParams::drop_shadow(Vec2::new(0.0, 5.0), 16.0, 190)
            .with_rounding(12.0)
            .with_rings(5)
            .with_segments(4)
            .with_falloff(ShadowFalloff::Quadratic);

        let mut list = DrawList::new();
        add_inner_shadow_rect(&mut list, p_min, p_max, &params);
        assert_draw_list_valid(&list);
        assert_cw_winding(&list);
        assert_vertices_within(&list, p_min, p_max, 0.02);

        let ring_pts = 4 * (4 + 1);
        let mut prev_alpha = 255u8;
        for k in 0..=5 {
            let a = im_col32_a(list.vtx_buffer[k * ring_pts].col);
            assert!(a <= prev_alpha, "inner ring {k} alpha {a} > prev {prev_alpha}");
            if k == 0 {
                assert_eq!(a, 190);
            }
            if k == 5 {
                assert_eq!(a, 0);
            }
            prev_alpha = a;
        }

        // Huge thickness + extreme offset must collapse safely inside bounds.
        let extreme = ShadowParams::drop_shadow(Vec2::new(40.0, -30.0), 300.0, 200)
            .with_rounding(8.0)
            .with_rings(4)
            .with_segments(3);
        let mut ex_list = DrawList::new();
        add_inner_shadow_rect(&mut ex_list, p_min, p_max, &extreme);
        assert_draw_list_valid(&ex_list);
        assert_vertices_within(&ex_list, p_min, p_max, 0.02);
        assert_cw_winding(&ex_list);

        // Zero inset & offset emits nothing.
        let mut empty = DrawList::new();
        add_inner_shadow_rect(
            &mut empty,
            p_min,
            p_max,
            &ShadowParams::default()
                .with_thickness(0.0)
                .with_spread(0.0)
                .with_offset(Vec2::ZERO),
        );
        assert!(empty.vtx_buffer.is_empty());
    }

    #[test]
    fn combined_scene_with_white_pixel_uv_and_clip_rect() {
        let mut list = DrawList::new();
        list.tex_uv_white_pixel = Vec2::new(0.25, 0.75);
        list.reset_for_new_frame();
        list.push_clip_rect(Vec2::new(0.0, 0.0), Vec2::new(400.0, 300.0), false);

        let shadow = ShadowParams::drop_shadow(Vec2::new(0.0, 6.0), 16.0, 140).with_rounding(10.0);
        add_shadow_rect(&mut list, Vec2::new(20.0, 20.0), Vec2::new(200.0, 120.0), &shadow);
        add_rounded_gradient_rect(
            &mut list,
            Vec2::new(20.0, 20.0),
            Vec2::new(200.0, 120.0),
            10.0,
            DrawFlags::ROUND_CORNERS_ALL,
            0.35,
            &GradientRamp::sunset(),
        );
        add_inner_shadow_rect(
            &mut list,
            Vec2::new(20.0, 20.0),
            Vec2::new(200.0, 120.0),
            &ShadowParams::ambient(10.0, 90).with_rounding(10.0),
        );
        add_shadow_circle(
            &mut list,
            Vec2::new(280.0, 70.0),
            35.0,
            &ShadowParams::glow(im_col32(46, 196, 182, 160), 18.0),
        );
        add_radial_gradient_circle(
            &mut list,
            Vec2::new(280.0, 70.0),
            35.0,
            &GradientRamp::ocean(),
            0,
        );
        add_conic_gradient_disc(
            &mut list,
            Vec2::new(280.0, 200.0),
            45.0,
            -FRAC_PI_2,
            &GradientRamp::hue_wheel(),
            0,
        );
        add_linear_gradient_rect(
            &mut list,
            Vec2::new(20.0, 160.0),
            Vec2::new(200.0, 240.0),
            FRAC_PI_2,
            &GradientRamp::viridis(),
        );
        list.pop_clip_rect();

        assert_draw_list_valid(&list);
        assert_cw_winding(&list);
        for v in &list.vtx_buffer {
            assert_eq!(v.uv, [0.25, 0.75]);
        }
    }
}
