// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Color harmony generation, WCAG 2.1 contrast & accessibility helpers,
//! CSS color parsing/formatting, and curated palette presets.
//!
//! All packed colors follow RimGui / Dear ImGui's `IM_COL32` byte layout
//! (`R` in bits `0..8`, `G` in `8..16`, `B` in `16..24`, `A` in `24..32`),
//! matching [`Color`] and [`Vec4`].
//!
//! # Color Conventions
//!
//! - [`Color`] / `u32`: 8-bit sRGB channels packed as `IM_COL32`.
//! - [`Vec4`]: normalized sRGB channels `(r, g, b, a)` in `[0.0, 1.0]`.
//! - [`Hsl`]: hue in degrees `[0.0, 360.0)`, saturation in `[0.0, 1.0]`,
//!   lightness in `[0.0, 1.0]`, and alpha in `[0.0, 1.0]`.
//! - Relative luminance and contrast ratios follow WCAG 2.1 using the exact
//!   IEC 61966-2-1 sRGB transfer functions from [`crate::port::color_utils`].

use core::f32::consts::PI;
use core::fmt;

use crate::port::color_utils::{
    alpha_blend_colors, color_convert_float4_to_u32, color_convert_u32_to_float4,
    linear_to_srgb_channel, parse_hex_color_ex, srgb_to_linear_channel,
};
use crate::types::{Color, Vec4, im_col32};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// WCAG 2.1 minimum contrast ratio for normal-sized text at Level AA.
pub const WCAG_AA_NORMAL: f32 = 4.5;

/// WCAG 2.1 minimum contrast ratio for large text (or non-text UI) at Level AA.
pub const WCAG_AA_LARGE: f32 = 3.0;

/// WCAG 2.1 minimum contrast ratio for normal-sized text at Level AAA.
pub const WCAG_AAA_NORMAL: f32 = 7.0;

/// WCAG 2.1 minimum contrast ratio for large text at Level AAA.
pub const WCAG_AAA_LARGE: f32 = 4.5;

/// WCAG 2.1 SC 1.4.11 minimum contrast ratio for UI components and graphics.
pub const WCAG_UI_COMPONENT: f32 = 3.0;

/// Minimum possible WCAG contrast ratio (identical luminance).
pub const WCAG_MIN_CONTRAST: f32 = 1.0;

/// Maximum possible WCAG contrast ratio (pure white vs. pure black).
pub const WCAG_MAX_CONTRAST: f32 = 21.0;

/// Relative luminance red coefficient (Rec. 709 / sRGB primaries).
const LUMA_R: f32 = 0.2126;

/// Relative luminance green coefficient (Rec. 709 / sRGB primaries).
const LUMA_G: f32 = 0.7152;

/// Relative luminance blue coefficient (Rec. 709 / sRGB primaries).
const LUMA_B: f32 = 0.0722;

/// Luminance offset in the WCAG 2.1 contrast formula.
const WCAG_LUMA_OFFSET: f64 = 0.05;

/// Default hue spread (in degrees) for [`HarmonyMode::Analogous`].
pub const DEFAULT_ANALOGOUS_SPREAD_DEG: f32 = 30.0;

/// Default hue spread (in degrees) around the complement for
/// [`HarmonyMode::SplitComplementary`].
pub const DEFAULT_SPLIT_COMPLEMENTARY_SPREAD_DEG: f32 = 30.0;

/// Default hue offset (in degrees) for [`HarmonyMode::Tetradic`] (square scheme).
pub const DEFAULT_TETRADIC_ANGLE_DEG: f32 = 90.0;

/// Default minimum lightness for [`HarmonyMode::Monochromatic`] ramps.
pub const DEFAULT_MONO_MIN_LIGHTNESS: f32 = 0.15;

/// Default maximum lightness for [`HarmonyMode::Monochromatic`] ramps.
pub const DEFAULT_MONO_MAX_LIGHTNESS: f32 = 0.88;

/// Default number of swatches generated for [`HarmonyMode::Monochromatic`].
pub const DEFAULT_MONO_COUNT: usize = 5;

/// Small epsilon used to guard chroma/lightness divisions.
const CHROMA_EPS: f32 = 1e-6;

/// Small epsilon used to avoid floating-point false negatives at WCAG thresholds.
const WCAG_EPS: f32 = 1e-5;

/// Named lightness steps matching standard UI design-system scales (`50..=900`).
pub const NAMED_SCALE_WEIGHTS: [u16; 10] = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900];

/// Target HSL lightness values corresponding to [`NAMED_SCALE_WEIGHTS`].
const NAMED_SCALE_LIGHTNESS: [f32; 10] = [0.96, 0.90, 0.80, 0.70, 0.60, 0.50, 0.41, 0.32, 0.23, 0.15];

// Canonical static hue-offset slices returned by [`HarmonyMode::hue_offsets`].
const OFFSETS_COMPLEMENTARY: &[f32] = &[0.0, 180.0];
const OFFSETS_ANALOGOUS: &[f32] = &[-30.0, 0.0, 30.0];
const OFFSETS_TRIADIC: &[f32] = &[0.0, 120.0, 240.0];
const OFFSETS_TETRADIC: &[f32] = &[0.0, 90.0, 180.0, 270.0];
const OFFSETS_SPLIT_COMPLEMENTARY: &[f32] = &[0.0, 150.0, 210.0];
const OFFSETS_MONOCHROMATIC: &[f32] = &[0.0];

// ---------------------------------------------------------------------------
// Hue & scalar helpers
// ---------------------------------------------------------------------------

#[inline]
fn clamp_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else if v.is_sign_positive() && v.is_infinite() {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Normalizes an angle in degrees into the half-open interval `[0.0, 360.0)`.
///
/// Non-finite inputs (`NaN`, `±Inf`) return `0.0`.
#[inline]
pub fn normalize_hue(degrees: f32) -> f32 {
    if !degrees.is_finite() {
        return 0.0;
    }
    let wrapped = degrees.rem_euclid(360.0);
    // Floating-point edge case: tiny negative values can yield 360.0 after rem_euclid.
    if wrapped >= 360.0 || wrapped < 0.0 {
        0.0
    } else {
        wrapped
    }
}

/// Returns the shortest angular distance in degrees (`[0.0, 180.0]`) between two hues.
#[inline]
pub fn hue_distance(a_deg: f32, b_deg: f32) -> f32 {
    let diff = (normalize_hue(a_deg) - normalize_hue(b_deg)).abs();
    diff.min(360.0 - diff)
}

/// Interpolates between two hues in degrees along the shortest arc around the wheel.
///
/// `t` is clamped to `[0.0, 1.0]`.
#[inline]
pub fn lerp_hue(a_deg: f32, b_deg: f32, t: f32) -> f32 {
    let t = clamp_unit(t);
    let a = normalize_hue(a_deg);
    let b = normalize_hue(b_deg);
    let mut delta = b - a;
    if delta > 180.0 {
        delta -= 360.0;
    } else if delta < -180.0 {
        delta += 360.0;
    }
    normalize_hue(a + delta * t)
}

/// Returns `true` if `hue_deg` lies in the traditionally warm range (`[0, 90)` or `[300, 360)`).
#[inline]
pub fn is_warm_hue(hue_deg: f32) -> bool {
    let h = normalize_hue(hue_deg);
    h < 90.0 || h >= 300.0
}

/// Returns `true` if `hue_deg` lies in the traditionally cool range (`[90, 300)`).
#[inline]
pub fn is_cool_hue(hue_deg: f32) -> bool {
    !is_warm_hue(hue_deg)
}

// ---------------------------------------------------------------------------
// HSL representation & exact sRGB <-> HSL conversions
// ---------------------------------------------------------------------------

/// Color represented in cylindrical HSL (Hue, Saturation, Lightness) plus Alpha.
///
/// - `h`: hue angle in degrees, normally `[0.0, 360.0)`.
/// - `s`: saturation in `[0.0, 1.0]`.
/// - `l`: lightness in `[0.0, 1.0]`.
/// - `a`: alpha in `[0.0, 1.0]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Hsl {
    pub h: f32,
    pub s: f32,
    pub l: f32,
    pub a: f32,
}

impl Default for Hsl {
    fn default() -> Self {
        Self::new(0.0, 0.0, 0.0, 1.0)
    }
}

impl Hsl {
    /// Creates an [`Hsl`] color with hue wrapped to `[0, 360)` and `s`/`l`/`a`
    /// clamped to `[0, 1]`.
    #[inline]
    pub fn new(h: f32, s: f32, l: f32, a: f32) -> Self {
        Self {
            h: normalize_hue(h),
            s: clamp_unit(s),
            l: clamp_unit(l),
            a: clamp_unit(a),
        }
    }

    /// Creates an opaque [`Hsl`] color (`a = 1.0`).
    #[inline]
    pub fn rgb(h: f32, s: f32, l: f32) -> Self {
        Self::new(h, s, l, 1.0)
    }

    /// Converts a packed [`Color`] from sRGB to [`Hsl`].
    #[inline]
    pub fn from_color(color: Color) -> Self {
        rgb_vec4_to_hsl(color.to_vec4())
    }

    /// Converts a packed `IM_COL32` value from sRGB to [`Hsl`].
    #[inline]
    pub fn from_u32(packed: u32) -> Self {
        rgb_vec4_to_hsl(color_convert_u32_to_float4(packed))
    }

    /// Converts a normalized sRGB [`Vec4`] to [`Hsl`].
    #[inline]
    pub fn from_vec4(v: Vec4) -> Self {
        rgb_vec4_to_hsl(v)
    }

    /// Converts this [`Hsl`] color to a normalized sRGB [`Vec4`].
    #[inline]
    pub fn to_vec4(self) -> Vec4 {
        hsl_to_rgb_vec4(self.h, self.s, self.l, self.a)
    }

    /// Converts this [`Hsl`] color to a packed [`Color`].
    #[inline]
    pub fn to_color(self) -> Color {
        Color::from_vec4(self.to_vec4())
    }

    /// Converts this [`Hsl`] color to a packed `IM_COL32` value.
    #[inline]
    pub fn to_u32(self) -> u32 {
        color_convert_float4_to_u32(self.to_vec4())
    }

    /// Returns a normalized copy with `h` in `[0, 360)` and `s`/`l`/`a` in `[0, 1]`.
    #[inline]
    pub fn normalized(self) -> Self {
        Self::new(self.h, self.s, self.l, self.a)
    }

    /// Returns a copy with its hue rotated by `delta_deg` degrees.
    #[inline]
    pub fn rotate_hue(self, delta_deg: f32) -> Self {
        Self::new(self.h + delta_deg, self.s, self.l, self.a)
    }

    /// Returns a copy with saturation replaced (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn with_saturation(self, s: f32) -> Self {
        Self::new(self.h, s, self.l, self.a)
    }

    /// Returns a copy with lightness replaced (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn with_lightness(self, l: f32) -> Self {
        Self::new(self.h, self.s, l, self.a)
    }

    /// Returns a copy with alpha replaced (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn with_alpha(self, a: f32) -> Self {
        Self::new(self.h, self.s, self.l, a)
    }

    /// Increases lightness by `amount` (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn lighten(self, amount: f32) -> Self {
        self.with_lightness(self.l + amount)
    }

    /// Decreases lightness by `amount` (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn darken(self, amount: f32) -> Self {
        self.with_lightness(self.l - amount)
    }

    /// Increases saturation by `amount` (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn saturate(self, amount: f32) -> Self {
        self.with_saturation(self.s + amount)
    }

    /// Decreases saturation by `amount` (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn desaturate(self, amount: f32) -> Self {
        self.with_saturation(self.s - amount)
    }

    /// Returns `true` if saturation is negligible (grayscale / neutral).
    #[inline]
    pub fn is_achromatic(self) -> bool {
        self.s <= CHROMA_EPS || self.l <= CHROMA_EPS || self.l >= 1.0 - CHROMA_EPS
    }

    /// Interpolates between two [`Hsl`] colors using shortest-arc hue blending.
    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let t = clamp_unit(t);
        let h = if self.is_achromatic() {
            other.h
        } else if other.is_achromatic() {
            self.h
        } else {
            lerp_hue(self.h, other.h, t)
        };
        Self::new(
            h,
            lerp_f32(self.s, other.s, t),
            lerp_f32(self.l, other.l, t),
            lerp_f32(self.a, other.a, t),
        )
    }
}

impl From<Color> for Hsl {
    #[inline]
    fn from(c: Color) -> Self {
        Self::from_color(c)
    }
}

impl From<Hsl> for Color {
    #[inline]
    fn from(hsl: Hsl) -> Self {
        hsl.to_color()
    }
}

impl From<Vec4> for Hsl {
    #[inline]
    fn from(v: Vec4) -> Self {
        Self::from_vec4(v)
    }
}

impl From<Hsl> for Vec4 {
    #[inline]
    fn from(hsl: Hsl) -> Self {
        hsl.to_vec4()
    }
}

/// Converts a normalized sRGB [`Vec4`] to [`Hsl`] using the standard W3C / CSS
/// formula. Channels are clamped to `[0.0, 1.0]`.
pub fn rgb_vec4_to_hsl(c: Vec4) -> Hsl {
    let r = clamp_unit(c.x);
    let g = clamp_unit(c.y);
    let b = clamp_unit(c.z);
    let a = clamp_unit(c.w);

    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let l = (max + min) * 0.5;

    if delta <= CHROMA_EPS {
        return Hsl {
            h: 0.0,
            s: 0.0,
            l,
            a,
        };
    }

    let denom = 1.0 - (2.0 * l - 1.0).abs();
    let s = if denom <= CHROMA_EPS {
        0.0
    } else {
        (delta / denom).clamp(0.0, 1.0)
    };

    let h6 = if max == r {
        ((g - b) / delta).rem_euclid(6.0)
    } else if max == g {
        (b - r) / delta + 2.0
    } else {
        (r - g) / delta + 4.0
    };

    Hsl {
        h: normalize_hue(h6 * 60.0),
        s,
        l,
        a,
    }
}

/// Converts HSL `(h in degrees, s in 0..=1, l in 0..=1, a in 0..=1)` to a
/// normalized sRGB [`Vec4`].
pub fn hsl_to_rgb_vec4(h_deg: f32, s: f32, l: f32, a: f32) -> Vec4 {
    let h = normalize_hue(h_deg);
    let s = clamp_unit(s);
    let l = clamp_unit(l);
    let a = clamp_unit(a);

    if s <= CHROMA_EPS {
        return Vec4::new(l, l, l, a);
    }

    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let h_sector = h / 60.0;
    let x = c * (1.0 - ((h_sector.rem_euclid(2.0)) - 1.0).abs());
    let (r1, g1, b1) = if h_sector < 1.0 {
        (c, x, 0.0)
    } else if h_sector < 2.0 {
        (x, c, 0.0)
    } else if h_sector < 3.0 {
        (0.0, c, x)
    } else if h_sector < 4.0 {
        (0.0, x, c)
    } else if h_sector < 5.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };

    let m = l - c * 0.5;
    Vec4::new(
        (r1 + m).clamp(0.0, 1.0),
        (g1 + m).clamp(0.0, 1.0),
        (b1 + m).clamp(0.0, 1.0),
        a,
    )
}

/// Shifts a [`Color`]'s hue by `delta_deg` degrees while preserving saturation,
/// lightness, and alpha.
#[inline]
pub fn rotate_color_hue(color: Color, delta_deg: f32) -> Color {
    Hsl::from_color(color).rotate_hue(delta_deg).to_color()
}

/// Returns the exact complementary color (`+180°` hue shift).
#[inline]
pub fn complement_color(color: Color) -> Color {
    rotate_color_hue(color, 180.0)
}

// ---------------------------------------------------------------------------
// Color harmony modes & palette generation
// ---------------------------------------------------------------------------

/// Classic geometric color-wheel harmony schemes.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum HarmonyMode {
    /// Two hues separated by `180°`.
    #[default]
    Complementary,
    /// Adjacent hues clustered around the base hue (default `±30°`).
    Analogous,
    /// Three hues evenly spaced around the wheel (`0°`, `+120°`, `+240°`).
    Triadic,
    /// Four hues forming two complementary pairs (default square: `0°`, `+90°`, `+180°`, `+270°`).
    Tetradic,
    /// Base hue paired with the two hues flanking its complement (default `+150°`, `+210°`).
    SplitComplementary,
    /// Single hue varied across a lightness ramp.
    Monochromatic,
}

impl HarmonyMode {
    /// All harmony modes in canonical display order.
    pub const ALL: &'static [Self] = &[
        Self::Complementary,
        Self::Analogous,
        Self::Triadic,
        Self::Tetradic,
        Self::SplitComplementary,
        Self::Monochromatic,
    ];

    /// Human-readable label for UI selectors.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Complementary => "Complementary",
            Self::Analogous => "Analogous",
            Self::Triadic => "Triadic",
            Self::Tetradic => "Tetradic",
            Self::SplitComplementary => "Split Complementary",
            Self::Monochromatic => "Monochromatic",
        }
    }

    /// Short description suitable for tooltips or documentation.
    #[inline]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Complementary => "Two opposite hues (180 deg) for maximum contrast.",
            Self::Analogous => "Neighboring hues for calm, cohesive gradients.",
            Self::Triadic => "Three evenly spaced hues (120 deg) for vibrant balance.",
            Self::Tetradic => "Four hues forming two complementary pairs.",
            Self::SplitComplementary => "Base hue plus two neighbors of its complement.",
            Self::Monochromatic => "Single hue across a balanced lightness ramp.",
        }
    }

    /// Default number of swatches produced by [`generate_palette`].
    #[inline]
    pub const fn default_count(self) -> usize {
        match self {
            Self::Complementary => 2,
            Self::Analogous => 3,
            Self::Triadic => 3,
            Self::Tetradic => 4,
            Self::SplitComplementary => 3,
            Self::Monochromatic => DEFAULT_MONO_COUNT,
        }
    }

    /// Default hue offsets in degrees relative to the base color's hue.
    #[inline]
    pub const fn hue_offsets(self) -> &'static [f32] {
        match self {
            Self::Complementary => OFFSETS_COMPLEMENTARY,
            Self::Analogous => OFFSETS_ANALOGOUS,
            Self::Triadic => OFFSETS_TRIADIC,
            Self::Tetradic => OFFSETS_TETRADIC,
            Self::SplitComplementary => OFFSETS_SPLIT_COMPLEMENTARY,
            Self::Monochromatic => OFFSETS_MONOCHROMATIC,
        }
    }

    /// Returns `true` when this mode varies hue rather than only lightness.
    #[inline]
    pub const fn is_hue_based(self) -> bool {
        !matches!(self, Self::Monochromatic)
    }
}

impl fmt::Display for HarmonyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Customization parameters for [`generate_palette_ex`] and
/// [`generate_palette_count`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HarmonyConfig {
    /// Angular distance on each side of the base hue for [`HarmonyMode::Analogous`].
    pub analogous_spread_deg: f32,
    /// Angular distance on each side of `base + 180°` for
    /// [`HarmonyMode::SplitComplementary`].
    pub split_complementary_spread_deg: f32,
    /// Angle between the first and second hue for [`HarmonyMode::Tetradic`].
    /// `90.0` gives a square harmony; `60.0` gives a classic rectangular harmony.
    pub tetradic_angle_deg: f32,
    /// Darkest lightness bound for [`HarmonyMode::Monochromatic`] (`0.0..=1.0`).
    pub mono_min_lightness: f32,
    /// Brightest lightness bound for [`HarmonyMode::Monochromatic`] (`0.0..=1.0`).
    pub mono_max_lightness: f32,
    /// Optional saturation reduction applied toward extreme lightness steps
    /// in [`HarmonyMode::Monochromatic`] (`0.0..=1.0`).
    pub mono_saturation_falloff: f32,
    /// When `true`, generated swatches keep the base color's alpha channel.
    /// When `false`, swatches are emitted fully opaque (`alpha = 255`).
    pub preserve_alpha: bool,
}

impl Default for HarmonyConfig {
    fn default() -> Self {
        Self {
            analogous_spread_deg: DEFAULT_ANALOGOUS_SPREAD_DEG,
            split_complementary_spread_deg: DEFAULT_SPLIT_COMPLEMENTARY_SPREAD_DEG,
            tetradic_angle_deg: DEFAULT_TETRADIC_ANGLE_DEG,
            mono_min_lightness: DEFAULT_MONO_MIN_LIGHTNESS,
            mono_max_lightness: DEFAULT_MONO_MAX_LIGHTNESS,
            mono_saturation_falloff: 0.0,
            preserve_alpha: true,
        }
    }
}

impl HarmonyConfig {
    /// Sets the angular spread for [`HarmonyMode::Analogous`].
    #[inline]
    pub fn with_analogous_spread(mut self, degrees: f32) -> Self {
        self.analogous_spread_deg = degrees;
        self
    }

    /// Sets the angular spread around the complement for
    /// [`HarmonyMode::SplitComplementary`].
    #[inline]
    pub fn with_split_spread(mut self, degrees: f32) -> Self {
        self.split_complementary_spread_deg = degrees;
        self
    }

    /// Sets the secondary angle for [`HarmonyMode::Tetradic`].
    #[inline]
    pub fn with_tetradic_angle(mut self, degrees: f32) -> Self {
        self.tetradic_angle_deg = degrees;
        self
    }

    /// Sets the lightness range for [`HarmonyMode::Monochromatic`].
    #[inline]
    pub fn with_mono_range(mut self, min_l: f32, max_l: f32) -> Self {
        self.mono_min_lightness = min_l;
        self.mono_max_lightness = max_l;
        self
    }

    /// Sets the saturation falloff at ramp extremes for [`HarmonyMode::Monochromatic`].
    #[inline]
    pub fn with_mono_saturation_falloff(mut self, falloff: f32) -> Self {
        self.mono_saturation_falloff = falloff;
        self
    }

    /// Controls whether the base color's alpha channel is preserved in outputs.
    #[inline]
    pub fn with_preserve_alpha(mut self, preserve: bool) -> Self {
        self.preserve_alpha = preserve;
        self
    }

    /// Returns a validated copy with finite, properly ordered bounds.
    pub fn sanitized(self) -> Self {
        let analogous = if self.analogous_spread_deg.is_finite() {
            self.analogous_spread_deg.abs().clamp(1.0, 120.0)
        } else {
            DEFAULT_ANALOGOUS_SPREAD_DEG
        };
        let split = if self.split_complementary_spread_deg.is_finite() {
            self.split_complementary_spread_deg.abs().clamp(1.0, 90.0)
        } else {
            DEFAULT_SPLIT_COMPLEMENTARY_SPREAD_DEG
        };
        let tetradic = if self.tetradic_angle_deg.is_finite() {
            self.tetradic_angle_deg.abs().clamp(10.0, 170.0)
        } else {
            DEFAULT_TETRADIC_ANGLE_DEG
        };
        let raw_min = clamp_unit(self.mono_min_lightness);
        let raw_max = clamp_unit(self.mono_max_lightness);
        let (mono_min, mono_max) = if raw_min <= raw_max {
            (raw_min, raw_max)
        } else {
            (raw_max, raw_min)
        };
        let falloff = clamp_unit(self.mono_saturation_falloff);
        Self {
            analogous_spread_deg: analogous,
            split_complementary_spread_deg: split,
            tetradic_angle_deg: tetradic,
            mono_min_lightness: mono_min,
            mono_max_lightness: mono_max,
            mono_saturation_falloff: falloff,
            preserve_alpha: self.preserve_alpha,
        }
    }
}

/// Generates a harmonious palette of colors from `base` using default
/// [`HarmonyConfig`] parameters.
#[inline]
pub fn generate_palette(base: Color, mode: HarmonyMode) -> Vec<Color> {
    generate_palette_ex(base, mode, HarmonyConfig::default())
}

/// Generates a harmonious palette from `base` using custom [`HarmonyConfig`].
#[inline]
pub fn generate_palette_ex(base: Color, mode: HarmonyMode, config: HarmonyConfig) -> Vec<Color> {
    generate_palette_count(base, mode, mode.default_count(), config)
}

/// Generates a harmonious palette with an explicit swatch count `count`.
///
/// Behavior by mode:
/// - `count == 0`: returns an empty vector.
/// - `count == 1`: returns `[base]` (with alpha controlled by `preserve_alpha`).
/// - [`HarmonyMode::Monochromatic`]: `count` evenly spaced lightness steps
///   spanning `[mono_min_lightness, mono_max_lightness]`, optionally tapering
///   saturation at the dark and light extremes.
/// - [`HarmonyMode::Analogous`]: `count` evenly spaced hues spanning
///   `[base.h - spread, base.h + spread]`.
/// - Other hue-based modes: emits the canonical harmony hues first; any extra
///   swatches beyond the canonical count cycle through those anchor hues with
///   alternating lighter/darker variations.
pub fn generate_palette_count(
    base: Color,
    mode: HarmonyMode,
    count: usize,
    config: HarmonyConfig,
) -> Vec<Color> {
    if count == 0 {
        return Vec::new();
    }
    let cfg = config.sanitized();
    let alpha_u8 = if cfg.preserve_alpha { base.a() } else { 255 };
    let base_alpha = alpha_u8 as f32 / 255.0;
    let base_hsl = Hsl::from_color(base).with_alpha(base_alpha);

    if count == 1 {
        return vec![base.with_alpha(alpha_u8)];
    }

    match mode {
        HarmonyMode::Monochromatic => {
            let mut out = Vec::with_capacity(count);
            let denom = (count - 1) as f32;
            for i in 0..count {
                let t = i as f32 / denom;
                let l = lerp_f32(cfg.mono_min_lightness, cfg.mono_max_lightness, t);
                // Distance from midpoint in [0, 1]; 0 at center, 1 at extremes.
                let edge_dist = (t * 2.0 - 1.0).abs();
                let s = base_hsl.s * (1.0 - cfg.mono_saturation_falloff * edge_dist);
                out.push(Hsl::new(base_hsl.h, s, l, base_alpha).to_color());
            }
            out
        }
        HarmonyMode::Analogous => {
            let mut out = Vec::with_capacity(count);
            let denom = (count - 1) as f32;
            for i in 0..count {
                let t = i as f32 / denom;
                let offset = lerp_f32(-cfg.analogous_spread_deg, cfg.analogous_spread_deg, t);
                out.push(base_hsl.rotate_hue(offset).to_color());
            }
            out
        }
        HarmonyMode::Complementary
        | HarmonyMode::Triadic
        | HarmonyMode::Tetradic
        | HarmonyMode::SplitComplementary => {
            let anchors: [f32; 4] = match mode {
                HarmonyMode::Complementary => [0.0, 180.0, 0.0, 0.0],
                HarmonyMode::Triadic => [0.0, 120.0, 240.0, 0.0],
                HarmonyMode::Tetradic => [
                    0.0,
                    cfg.tetradic_angle_deg,
                    180.0,
                    180.0 + cfg.tetradic_angle_deg,
                ],
                HarmonyMode::SplitComplementary => [
                    0.0,
                    180.0 - cfg.split_complementary_spread_deg,
                    180.0 + cfg.split_complementary_spread_deg,
                    0.0,
                ],
                HarmonyMode::Analogous | HarmonyMode::Monochromatic => unreachable!(),
            };
            let anchor_count = mode.default_count();
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let offset = anchors[i % anchor_count];
                let tier = i / anchor_count;
                if tier == 0 {
                    out.push(base_hsl.rotate_hue(offset).to_color());
                } else {
                    // Alternate brightening and darkening for extended swatches so
                    // each additional swatch stays visually distinct.
                    let step = ((tier + 1) / 2) as f32 * 0.14;
                    let signed = if tier % 2 == 1 { step } else { -step };
                    let target_l = (base_hsl.l + signed).clamp(0.10, 0.92);
                    out.push(
                        base_hsl
                            .rotate_hue(offset)
                            .with_lightness(target_l)
                            .to_color(),
                    );
                }
            }
            out
        }
    }
}

/// Convenience wrapper generating a palette of packed `IM_COL32` values.
#[inline]
pub fn generate_palette_u32(base: u32, mode: HarmonyMode) -> Vec<u32> {
    generate_palette(Color::from_u32(base), mode)
        .into_iter()
        .map(Color::to_u32)
        .collect()
}

/// Convenience wrapper generating a palette of normalized sRGB [`Vec4`] values.
#[inline]
pub fn generate_palette_vec4(base: Vec4, mode: HarmonyMode) -> Vec<Vec4> {
    generate_palette(Color::from_vec4(base), mode)
        .into_iter()
        .map(Color::to_vec4)
        .collect()
}

/// Generates `steps` tints by interpolating `base` toward pure white in sRGB.
pub fn generate_tints(base: Color, steps: usize) -> Vec<Color> {
    generate_gradient(base, Color::WHITE.with_alpha(base.a()), steps)
}

/// Generates `steps` shades by interpolating `base` toward pure black in sRGB.
pub fn generate_shades(base: Color, steps: usize) -> Vec<Color> {
    generate_gradient(base, Color::BLACK.with_alpha(base.a()), steps)
}

/// Generates `steps` tones by interpolating `base` toward neutral mid-gray (`#808080`).
pub fn generate_tones(base: Color, steps: usize) -> Vec<Color> {
    generate_gradient(base, Color::from_rgba(128, 128, 128, base.a()), steps)
}

/// Generates a full lightness ramp of `steps` colors from light (`0.94`) to dark (`0.14`)
/// sharing the hue and saturation of `base`.
pub fn generate_ramp(base: Color, steps: usize) -> Vec<Color> {
    if steps == 0 {
        return Vec::new();
    }
    let hsl = Hsl::from_color(base);
    if steps == 1 {
        return vec![base];
    }
    let mut out = Vec::with_capacity(steps);
    let denom = (steps - 1) as f32;
    for i in 0..steps {
        let t = i as f32 / denom;
        let l = lerp_f32(0.94, 0.14, t);
        out.push(hsl.with_lightness(l).to_color());
    }
    out
}

/// Generates a 10-step design-system scale (`50, 100, 200, ..., 900`) derived
/// from `base`'s hue and saturation (alpha preserved).
pub fn generate_named_scale(base: Color) -> [(u16, Color); 10] {
    let hsl = Hsl::from_color(base);
    core::array::from_fn(|i| {
        (
            NAMED_SCALE_WEIGHTS[i],
            hsl.with_lightness(NAMED_SCALE_LIGHTNESS[i]).to_color(),
        )
    })
}

/// Generates an evenly spaced sRGB gradient from `start` to `end` with `steps` colors.
pub fn generate_gradient(start: Color, end: Color, steps: usize) -> Vec<Color> {
    if steps == 0 {
        return Vec::new();
    }
    if steps == 1 {
        return vec![start];
    }
    let a = start.to_vec4();
    let b = end.to_vec4();
    let denom = (steps - 1) as f32;
    (0..steps)
        .map(|i| {
            let t = i as f32 / denom;
            Color::from_vec4(Vec4::new(
                lerp_f32(a.x, b.x, t),
                lerp_f32(a.y, b.y, t),
                lerp_f32(a.z, b.z, t),
                lerp_f32(a.w, b.w, t),
            ))
        })
        .collect()
}

/// Generates a gamma-correct linear-RGB gradient from `start` to `end`.
pub fn generate_gradient_linear(start: Color, end: Color, steps: usize) -> Vec<Color> {
    if steps == 0 {
        return Vec::new();
    }
    if steps == 1 {
        return vec![start];
    }
    let a = start.to_vec4();
    let b = end.to_vec4();
    let a_lin = (
        srgb_to_linear_channel(a.x),
        srgb_to_linear_channel(a.y),
        srgb_to_linear_channel(a.z),
    );
    let b_lin = (
        srgb_to_linear_channel(b.x),
        srgb_to_linear_channel(b.y),
        srgb_to_linear_channel(b.z),
    );
    let denom = (steps - 1) as f32;
    (0..steps)
        .map(|i| {
            let t = i as f32 / denom;
            Color::from_vec4(Vec4::new(
                linear_to_srgb_channel(lerp_f32(a_lin.0, b_lin.0, t)),
                linear_to_srgb_channel(lerp_f32(a_lin.1, b_lin.1, t)),
                linear_to_srgb_channel(lerp_f32(a_lin.2, b_lin.2, t)),
                lerp_f32(a.w, b.w, t),
            ))
        })
        .collect()
}

/// Generates a gradient from `start` to `end` interpolated in HSL space using
/// shortest-arc hue blending.
pub fn generate_gradient_hsl(start: Color, end: Color, steps: usize) -> Vec<Color> {
    if steps == 0 {
        return Vec::new();
    }
    if steps == 1 {
        return vec![start];
    }
    let a = Hsl::from_color(start);
    let b = Hsl::from_color(end);
    let denom = (steps - 1) as f32;
    (0..steps)
        .map(|i| a.lerp(b, i as f32 / denom).to_color())
        .collect()
}

/// Sorts a palette slice in place from darkest to brightest WCAG relative luminance.
pub fn sort_palette_by_luminance(palette: &mut [Color]) {
    palette.sort_by(|a, b| relative_luminance(*a).total_cmp(&relative_luminance(*b)));
}

/// Sorts a palette slice in place by HSL hue (`0..360`), breaking ties by lightness.
pub fn sort_palette_by_hue(palette: &mut [Color]) {
    palette.sort_by(|a, b| {
        let ha = Hsl::from_color(*a);
        let hb = Hsl::from_color(*b);
        ha.h.total_cmp(&hb.h).then_with(|| ha.l.total_cmp(&hb.l))
    });
}

// ---------------------------------------------------------------------------
// WCAG 2.1 contrast, conformance levels & text color suggestion
// ---------------------------------------------------------------------------

/// WCAG 2.1 conformance level for contrast between foreground and background.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WcagLevel {
    /// Below Level AA contrast threshold.
    #[default]
    Fail,
    /// Meets Level AA (`>= 4.5:1` normal text, `>= 3.0:1` large text).
    AA,
    /// Meets Level AAA (`>= 7.0:1` normal text, `>= 4.5:1` large text).
    AAA,
}

impl WcagLevel {
    /// Returns `true` if this level is at least [`WcagLevel::AA`].
    #[inline]
    pub const fn passes(self) -> bool {
        !matches!(self, Self::Fail)
    }

    /// Returns `true` if this level meets AA requirements (`AA` or `AAA`).
    #[inline]
    pub const fn passes_aa(self) -> bool {
        self.passes()
    }

    /// Returns `true` if this level meets AAA requirements.
    #[inline]
    pub const fn passes_aaa(self) -> bool {
        matches!(self, Self::AAA)
    }

    /// Short uppercase badge label (`"FAIL"`, `"AA"`, or `"AAA"`).
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fail => "FAIL",
            Self::AA => "AA",
            Self::AAA => "AAA",
        }
    }
}

impl fmt::Display for WcagLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Text size classification used by WCAG 2.1 contrast thresholds.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextSize {
    /// Regular body text (`< 18pt` regular, or `< 14pt` bold).
    #[default]
    Normal,
    /// Large text (`>= 18pt` regular, or `>= 14pt` bold).
    Large,
}

impl TextSize {
    /// Minimum contrast ratio for Level AA.
    #[inline]
    pub const fn aa_threshold(self) -> f32 {
        match self {
            Self::Normal => WCAG_AA_NORMAL,
            Self::Large => WCAG_AA_LARGE,
        }
    }

    /// Minimum contrast ratio for Level AAA.
    #[inline]
    pub const fn aaa_threshold(self) -> f32 {
        match self {
            Self::Normal => WCAG_AAA_NORMAL,
            Self::Large => WCAG_AAA_LARGE,
        }
    }

    /// Classifies a font point size and weight according to WCAG 2.1 (`18pt`
    /// regular or `14pt` bold is considered large).
    #[inline]
    pub fn classify(pt_size: f32, is_bold: bool) -> Self {
        if Self::is_large_text(pt_size, is_bold) {
            Self::Large
        } else {
            Self::Normal
        }
    }

    /// Returns `true` when `pt_size` / `is_bold` qualifies as WCAG large text.
    #[inline]
    pub fn is_large_text(pt_size: f32, is_bold: bool) -> bool {
        if !pt_size.is_finite() {
            return false;
        }
        if is_bold {
            pt_size >= 14.0
        } else {
            pt_size >= 18.0
        }
    }
}

/// Full WCAG 2.1 contrast evaluation report for a foreground/background pair.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ContrastReport {
    pub foreground: Color,
    pub background: Color,
    pub fg_luminance: f32,
    pub bg_luminance: f32,
    pub ratio: f32,
    pub normal_level: WcagLevel,
    pub large_level: WcagLevel,
}

impl ContrastReport {
    /// Returns the conformance level for the given [`TextSize`].
    #[inline]
    pub const fn level_for(&self, size: TextSize) -> WcagLevel {
        match size {
            TextSize::Normal => self.normal_level,
            TextSize::Large => self.large_level,
        }
    }

    /// Returns `true` if the pair meets WCAG 2.1 SC 1.4.11 non-text UI contrast (`>= 3.0:1`).
    #[inline]
    pub fn passes_ui_component(&self) -> bool {
        self.ratio + WCAG_EPS >= WCAG_UI_COMPONENT
    }
}

/// Computes WCAG 2.1 relative luminance (`0.0` black .. `1.0` white) for a
/// normalized sRGB [`Vec4`]. Alpha is ignored.
#[inline]
pub fn relative_luminance_vec4(c: Vec4) -> f32 {
    let r = srgb_to_linear_channel(clamp_unit(c.x));
    let g = srgb_to_linear_channel(clamp_unit(c.y));
    let b = srgb_to_linear_channel(clamp_unit(c.z));
    (LUMA_R * r + LUMA_G * g + LUMA_B * b).clamp(0.0, 1.0)
}

/// Computes WCAG 2.1 relative luminance (`0.0..=1.0`) for a packed [`Color`].
#[inline]
pub fn relative_luminance(c: Color) -> f32 {
    relative_luminance_vec4(c.to_vec4())
}

/// Computes WCAG 2.1 relative luminance (`0.0..=1.0`) for a packed `IM_COL32`.
#[inline]
pub fn relative_luminance_u32(c: u32) -> f32 {
    relative_luminance_vec4(color_convert_u32_to_float4(c))
}

/// Computes the WCAG 2.1 contrast ratio from two precomputed relative luminances.
///
/// The result is symmetric and always lies in `[1.0, 21.0]`.
#[inline]
pub fn wcag_contrast_ratio_luminance(l1: f32, l2: f32) -> f32 {
    let a = clamp_unit(l1) as f64;
    let b = clamp_unit(l2) as f64;
    let (lighter, darker) = if a >= b { (a, b) } else { (b, a) };
    let ratio = (lighter + WCAG_LUMA_OFFSET) / (darker + WCAG_LUMA_OFFSET);
    (ratio as f32).clamp(WCAG_MIN_CONTRAST, WCAG_MAX_CONTRAST)
}

/// Computes the WCAG 2.1 contrast ratio (`1.0..=21.0`) between two packed
/// [`Color`] values treating both as opaque (symmetric).
///
/// For translucent foreground colors rendered over an opaque background, use
/// [`wcag_contrast_ratio_composited`].
#[inline]
pub fn wcag_contrast_ratio(a: Color, b: Color) -> f32 {
    wcag_contrast_ratio_luminance(relative_luminance(a), relative_luminance(b))
}

/// Computes the WCAG 2.1 contrast ratio (`1.0..=21.0`) for packed `IM_COL32` colors.
#[inline]
pub fn wcag_contrast_ratio_u32(a: u32, b: u32) -> f32 {
    wcag_contrast_ratio_luminance(relative_luminance_u32(a), relative_luminance_u32(b))
}

/// Computes the WCAG 2.1 contrast ratio (`1.0..=21.0`) for normalized sRGB [`Vec4`]s.
#[inline]
pub fn wcag_contrast_ratio_vec4(a: Vec4, b: Vec4) -> f32 {
    wcag_contrast_ratio_luminance(relative_luminance_vec4(a), relative_luminance_vec4(b))
}

/// Computes the WCAG 2.1 contrast ratio after alpha-compositing `fg` over `bg`.
#[inline]
pub fn wcag_contrast_ratio_composited(fg: Color, bg: Color) -> f32 {
    let effective_fg = Color::from_u32(alpha_blend_colors(bg.to_u32(), fg.to_u32()));
    wcag_contrast_ratio(effective_fg, bg)
}

/// Maps a WCAG contrast ratio to its [`WcagLevel`] conformance grade.
#[inline]
pub fn wcag_level(ratio: f32, large_text: bool) -> WcagLevel {
    if !ratio.is_finite() {
        return WcagLevel::Fail;
    }
    let (aa, aaa) = if large_text {
        (WCAG_AA_LARGE, WCAG_AAA_LARGE)
    } else {
        (WCAG_AA_NORMAL, WCAG_AAA_NORMAL)
    };
    if ratio + WCAG_EPS >= aaa {
        WcagLevel::AAA
    } else if ratio + WCAG_EPS >= aa {
        WcagLevel::AA
    } else {
        WcagLevel::Fail
    }
}

/// Maps a WCAG contrast ratio to its [`WcagLevel`] using [`TextSize`].
#[inline]
pub fn wcag_level_for_size(ratio: f32, size: TextSize) -> WcagLevel {
    wcag_level(ratio, matches!(size, TextSize::Large))
}

/// Evaluates the [`WcagLevel`] directly for two opaque colors.
#[inline]
pub fn wcag_level_for_colors(fg: Color, bg: Color, large_text: bool) -> WcagLevel {
    wcag_level(wcag_contrast_ratio(fg, bg), large_text)
}

/// Produces a complete [`ContrastReport`] for an opaque foreground/background pair.
pub fn evaluate_contrast(fg: Color, bg: Color) -> ContrastReport {
    let fg_l = relative_luminance(fg);
    let bg_l = relative_luminance(bg);
    let ratio = wcag_contrast_ratio_luminance(fg_l, bg_l);
    ContrastReport {
        foreground: fg,
        background: bg,
        fg_luminance: fg_l,
        bg_luminance: bg_l,
        ratio,
        normal_level: wcag_level(ratio, false),
        large_level: wcag_level(ratio, true),
    }
}

/// Produces a complete [`ContrastReport`] after compositing translucent `fg` over `bg`.
pub fn evaluate_contrast_composited(fg: Color, bg: Color) -> ContrastReport {
    let effective_fg = Color::from_u32(alpha_blend_colors(bg.to_u32(), fg.to_u32()));
    evaluate_contrast(effective_fg, bg)
}

/// Returns `true` if `color` is perceptually light (black text has higher WCAG
/// contrast than white text against it).
#[inline]
pub fn is_light_color(color: Color) -> bool {
    let l = relative_luminance(color);
    wcag_contrast_ratio_luminance(l, 0.0) >= wcag_contrast_ratio_luminance(l, 1.0)
}

/// Returns `true` if `color` is perceptually dark (white text has strictly higher
/// WCAG contrast than black text against it).
#[inline]
pub fn is_dark_color(color: Color) -> bool {
    !is_light_color(color)
}

/// Suggests whichever of [`Color::BLACK`] or [`Color::WHITE`] yields the higher
/// WCAG 2.1 contrast ratio against `bg`.
///
/// The crossover occurs at relative luminance `sqrt(1.05 * 0.05) - 0.05 ≈ 0.1791`.
#[inline]
pub fn suggest_readable_text_color(bg: Color) -> Color {
    let bg_l = relative_luminance(bg);
    let black_ratio = wcag_contrast_ratio_luminance(0.0, bg_l);
    let white_ratio = wcag_contrast_ratio_luminance(1.0, bg_l);
    if black_ratio >= white_ratio {
        Color::BLACK
    } else {
        Color::WHITE
    }
}

/// Picks the color from `candidates` that achieves the highest WCAG contrast
/// ratio against `bg`. Returns `None` if `candidates` is empty.
pub fn suggest_readable_text_color_from(bg: Color, candidates: &[Color]) -> Option<Color> {
    let bg_l = relative_luminance(bg);
    let mut best: Option<(Color, f32)> = None;
    for &cand in candidates {
        let ratio = wcag_contrast_ratio_luminance(relative_luminance(cand), bg_l);
        match best {
            Some((_, best_ratio)) if ratio <= best_ratio => {}
            _ => best = Some((cand, ratio)),
        }
    }
    best.map(|(c, _)| c)
}

/// Binary-searches HSL lightness in one direction (`toward_white = true` searches
/// `[start_l, 1.0]`, `false` searches `[0.0, start_l]`) for the color closest to
/// `start_l` that meets `target_ratio` against `bg`.
fn search_lightness_for_contrast(
    hsl: Hsl,
    bg_l: f32,
    target_ratio: f32,
    toward_white: bool,
) -> Option<(Color, f32)> {
    let extreme_l = if toward_white { 1.0 } else { 0.0 };
    let extreme_col = hsl.with_lightness(extreme_l).to_color();
    let extreme_ratio = wcag_contrast_ratio_luminance(relative_luminance(extreme_col), bg_l);
    if extreme_ratio + WCAG_EPS < target_ratio {
        return None;
    }

    let mut near = hsl.l;
    let mut far = extreme_l;
    let mut best = extreme_col;
    for _ in 0..20 {
        let mid = (near + far) * 0.5;
        let cand = hsl.with_lightness(mid).to_color();
        let ratio = wcag_contrast_ratio_luminance(relative_luminance(cand), bg_l);
        if ratio + WCAG_EPS >= target_ratio {
            best = cand;
            far = mid;
        } else {
            near = mid;
        }
    }

    let shift = (Hsl::from_color(best).l - hsl.l).abs();
    Some((best, shift))
}

/// Adjusts `fg`'s HSL lightness while preserving its hue, saturation, and alpha
/// so that it achieves at least `target_ratio` against `bg`.
///
/// - If `fg` already satisfies `target_ratio`, it is returned unchanged.
/// - Searches both lighter and darker directions and chooses the minimal shift
///   that satisfies `target_ratio`.
/// - If neither direction can reach `target_ratio` (e.g. a very high target on
///   mid-gray), returns whichever of black or white provides the best contrast
///   (preserving `fg`'s alpha).
pub fn adjust_color_for_contrast(fg: Color, bg: Color, target_ratio: f32) -> Color {
    let target = if target_ratio.is_finite() {
        target_ratio.clamp(WCAG_MIN_CONTRAST, WCAG_MAX_CONTRAST)
    } else {
        WCAG_AA_NORMAL
    };
    let bg_l = relative_luminance(bg);
    if wcag_contrast_ratio_luminance(relative_luminance(fg), bg_l) + WCAG_EPS >= target {
        return fg;
    }

    let hsl = Hsl::from_color(fg);
    let lighter = search_lightness_for_contrast(hsl, bg_l, target, true);
    let darker = search_lightness_for_contrast(hsl, bg_l, target, false);

    match (lighter, darker) {
        (Some((lc, ld)), Some((dc, dd))) => {
            if ld <= dd {
                lc
            } else {
                dc
            }
        }
        (Some((lc, _)), None) => lc,
        (None, Some((dc, _))) => dc,
        (None, None) => suggest_readable_text_color(bg).with_alpha(fg.a()),
    }
}

/// Convenience alias for [`adjust_color_for_contrast`] emphasizing text color
/// selection with a preferred tint.
#[inline]
pub fn suggest_readable_text_color_with_target(
    bg: Color,
    preferred_fg: Color,
    target_ratio: f32,
) -> Color {
    adjust_color_for_contrast(preferred_fg, bg, target_ratio)
}

/// Adjusts every color in `palette` so it achieves at least `min_ratio` contrast
/// against `bg`.
pub fn ensure_min_contrast_palette(bg: Color, palette: &[Color], min_ratio: f32) -> Vec<Color> {
    palette
        .iter()
        .map(|&c| adjust_color_for_contrast(c, bg, min_ratio))
        .collect()
}

/// Finds the distinct pair of indices `(i, j)` in `palette` with the highest
/// WCAG contrast ratio, returning `(i, j, ratio)`.
///
/// Returns `None` if `palette.len() < 2`.
pub fn find_best_background_pair(palette: &[Color]) -> Option<(usize, usize, f32)> {
    if palette.len() < 2 {
        return None;
    }
    let lumas: Vec<f32> = palette.iter().copied().map(relative_luminance).collect();
    let mut best: Option<(usize, usize, f32)> = None;
    for i in 0..lumas.len() {
        for j in (i + 1)..lumas.len() {
            let ratio = wcag_contrast_ratio_luminance(lumas[i], lumas[j]);
            match best {
                Some((_, _, best_ratio)) if ratio <= best_ratio => {}
                _ => best = Some((i, j, ratio)),
            }
        }
    }
    best
}

/// Lists all unordered index pairs `(i, j)` (`i < j`) in `palette` whose contrast
/// ratio meets or exceeds `min_ratio`.
pub fn accessible_pairs(palette: &[Color], min_ratio: f32) -> Vec<(usize, usize, f32)> {
    let target = if min_ratio.is_finite() {
        min_ratio
    } else {
        WCAG_AA_NORMAL
    };
    let lumas: Vec<f32> = palette.iter().copied().map(relative_luminance).collect();
    let mut pairs = Vec::new();
    for i in 0..lumas.len() {
        for j in (i + 1)..lumas.len() {
            let ratio = wcag_contrast_ratio_luminance(lumas[i], lumas[j]);
            if ratio + WCAG_EPS >= target {
                pairs.push((i, j, ratio));
            }
        }
    }
    pairs
}

// ---------------------------------------------------------------------------
// CSS color parsing & formatting
// ---------------------------------------------------------------------------

/// Error returned when [`parse_css_color`] or [`parse_css_angle_deg`] fails.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CssColorError {
    /// Input string was empty or whitespace-only.
    Empty,
    /// Malformed `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA` hex color.
    InvalidHex,
    /// Unrecognized color syntax or missing parentheses.
    InvalidSyntax,
    /// Unsupported CSS color function name (only `rgb`, `rgba`, `hsl`, `hsla`).
    UnsupportedFunction,
    /// Wrong number of channel arguments.
    InvalidComponentCount,
    /// Invalid numeric literal (or non-finite value).
    InvalidNumber,
    /// Missing or mismatched unit (e.g., missing `%` on HSL saturation/lightness
    /// or mixing percentages and numbers in legacy comma-separated `rgb()`).
    InvalidUnit,
    /// Malformed angle or unsupported angle unit.
    InvalidAngle,
}

impl CssColorError {
    /// Short human-readable diagnostic message.
    pub const fn message(self) -> &'static str {
        match self {
            Self::Empty => "CSS color string is empty",
            Self::InvalidHex => "invalid CSS hex color (expected #RGB, #RGBA, #RRGGBB, or #RRGGBBAA)",
            Self::InvalidSyntax => "invalid CSS color syntax",
            Self::UnsupportedFunction => "unsupported CSS color function",
            Self::InvalidComponentCount => "invalid number of CSS color components",
            Self::InvalidNumber => "invalid numeric component in CSS color",
            Self::InvalidUnit => "invalid or mismatched unit in CSS color",
            Self::InvalidAngle => "invalid angle value or unit in CSS color",
        }
    }
}

impl fmt::Display for CssColorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl core::error::Error for CssColorError {}

/// Strict ASCII decimal float parser that rejects `NaN`, `inf`, underscores, and
/// non-ASCII digits.
fn parse_strict_f32(s: &str) -> Option<f32> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0;
    if bytes[i] == b'+' || bytes[i] == b'-' {
        i += 1;
        if i >= bytes.len() {
            return None;
        }
    }

    let mut has_digits = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        has_digits = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_digits = true;
            i += 1;
        }
    }
    if !has_digits {
        return None;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let mut has_exp_digits = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_exp_digits = true;
            i += 1;
        }
        if !has_exp_digits {
            return None;
        }
    }
    if i != bytes.len() {
        return None;
    }

    let val = s.parse::<f32>().ok()?;
    if val.is_finite() { Some(val) } else { None }
}

/// Parses a CSS angle token (`deg`, `rad`, `grad`, `turn`, or bare degrees) and
/// normalizes the result into `[0.0, 360.0)`.
pub fn parse_css_angle_deg(input: &str) -> Result<f32, CssColorError> {
    let s = input.trim();
    if s.is_empty() {
        return Err(CssColorError::InvalidAngle);
    }
    let lower = s.to_ascii_lowercase();
    let (num_str, scale) = if let Some(rest) = lower.strip_suffix("deg") {
        (rest, 1.0)
    } else if let Some(rest) = lower.strip_suffix("grad") {
        (rest, 0.9)
    } else if let Some(rest) = lower.strip_suffix("rad") {
        (rest, 180.0 / PI)
    } else if let Some(rest) = lower.strip_suffix("turn") {
        (rest, 360.0)
    } else {
        (lower.as_str(), 1.0)
    };

    let raw = parse_strict_f32(num_str).ok_or(CssColorError::InvalidAngle)?;
    Ok(normalize_hue(raw * scale))
}

fn parse_percent_unit(token: &str) -> Result<f32, CssColorError> {
    let num_str = token
        .strip_suffix('%')
        .ok_or(CssColorError::InvalidUnit)?;
    let val = parse_strict_f32(num_str).ok_or(CssColorError::InvalidNumber)?;
    Ok((val * 0.01).clamp(0.0, 1.0))
}

fn parse_alpha_token(token: &str) -> Result<f32, CssColorError> {
    if let Some(num_str) = token.strip_suffix('%') {
        let val = parse_strict_f32(num_str).ok_or(CssColorError::InvalidNumber)?;
        Ok((val * 0.01).clamp(0.0, 1.0))
    } else {
        let val = parse_strict_f32(token).ok_or(CssColorError::InvalidNumber)?;
        Ok(val.clamp(0.0, 1.0))
    }
}

fn parse_rgb_channel(token: &str) -> Result<(f32, bool), CssColorError> {
    if let Some(num_str) = token.strip_suffix('%') {
        let val = parse_strict_f32(num_str).ok_or(CssColorError::InvalidNumber)?;
        Ok(((val * 0.01).clamp(0.0, 1.0), true))
    } else {
        let val = parse_strict_f32(token).ok_or(CssColorError::InvalidNumber)?;
        Ok(((val / 255.0).clamp(0.0, 1.0), false))
    }
}

/// Splits CSS function arguments into `(components, optional_alpha, is_legacy_comma)`.
fn split_css_function_args(body: &str) -> Result<(Vec<&str>, Option<&str>, bool), CssColorError> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(CssColorError::InvalidComponentCount);
    }

    let has_comma = trimmed.contains(',');
    let has_slash = trimmed.contains('/');

    if has_comma {
        if has_slash {
            return Err(CssColorError::InvalidSyntax);
        }
        let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if parts.iter().any(|p| p.is_empty()) {
            return Err(CssColorError::InvalidSyntax);
        }
        match parts.len() {
            3 => Ok((parts, None, true)),
            4 => {
                let alpha = parts[3];
                Ok((parts[..3].to_vec(), Some(alpha), true))
            }
            _ => Err(CssColorError::InvalidComponentCount),
        }
    } else if has_slash {
        let mut sides = trimmed.split('/');
        let left = sides.next().unwrap_or("").trim();
        let right = sides.next().unwrap_or("").trim();
        if sides.next().is_some() || left.is_empty() || right.is_empty() {
            return Err(CssColorError::InvalidSyntax);
        }
        let components: Vec<&str> = left.split_whitespace().collect();
        let alpha_parts: Vec<&str> = right.split_whitespace().collect();
        if alpha_parts.len() != 1 {
            return Err(CssColorError::InvalidSyntax);
        }
        if components.len() != 3 {
            return Err(CssColorError::InvalidComponentCount);
        }
        Ok((components, Some(alpha_parts[0]), false))
    } else {
        let components: Vec<&str> = trimmed.split_whitespace().collect();
        if components.len() != 3 {
            return Err(CssColorError::InvalidComponentCount);
        }
        Ok((components, None, false))
    }
}

fn parse_rgb_function(body: &str) -> Result<Color, CssColorError> {
    let (channels, alpha_tok, is_legacy) = split_css_function_args(body)?;
    let (r, r_pct) = parse_rgb_channel(channels[0])?;
    let (g, g_pct) = parse_rgb_channel(channels[1])?;
    let (b, b_pct) = parse_rgb_channel(channels[2])?;

    // Legacy comma syntax forbids mixing percentage and numeric RGB channels.
    if is_legacy && !(r_pct == g_pct && g_pct == b_pct) {
        return Err(CssColorError::InvalidUnit);
    }

    let a = match alpha_tok {
        Some(tok) => parse_alpha_token(tok)?,
        None => 1.0,
    };

    Ok(Color::from_vec4(Vec4::new(r, g, b, a)))
}

fn parse_hsl_function(body: &str) -> Result<Color, CssColorError> {
    let (channels, alpha_tok, _is_legacy) = split_css_function_args(body)?;
    let h = parse_css_angle_deg(channels[0])?;
    let s = parse_percent_unit(channels[1])?;
    let l = parse_percent_unit(channels[2])?;
    let a = match alpha_tok {
        Some(tok) => parse_alpha_token(tok)?,
        None => 1.0,
    };
    Ok(Hsl::new(h, s, l, a).to_color())
}

fn parse_basic_css_keyword(lower: &str) -> Option<Color> {
    match lower {
        "transparent" => Some(Color::TRANSPARENT),
        "black" => Some(Color::BLACK),
        "white" => Some(Color::WHITE),
        "red" => Some(Color::from_rgb(255, 0, 0)),
        "green" => Some(Color::from_rgb(0, 128, 0)),
        "lime" => Some(Color::from_rgb(0, 255, 0)),
        "blue" => Some(Color::from_rgb(0, 0, 255)),
        "yellow" => Some(Color::from_rgb(255, 255, 0)),
        "cyan" | "aqua" => Some(Color::from_rgb(0, 255, 255)),
        "magenta" | "fuchsia" => Some(Color::from_rgb(255, 0, 255)),
        "gray" | "grey" => Some(Color::from_rgb(128, 128, 128)),
        "silver" => Some(Color::from_rgb(192, 192, 192)),
        "maroon" => Some(Color::from_rgb(128, 0, 0)),
        "olive" => Some(Color::from_rgb(128, 128, 0)),
        "purple" => Some(Color::from_rgb(128, 0, 128)),
        "teal" => Some(Color::from_rgb(0, 128, 128)),
        "navy" => Some(Color::from_rgb(0, 0, 128)),
        "orange" => Some(Color::from_rgb(255, 165, 0)),
        _ => None,
    }
}

/// Parses a CSS color string into a packed [`Color`].
///
/// Supported formats (case-insensitive, surrounding whitespace ignored):
/// - Hex: `#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa` (leading `#` required)
/// - RGB: `rgb(r, g, b)`, `rgba(r, g, b, a)`, `rgb(r g b)`, `rgb(r g b / a)`
///   (channels as numbers `0..255` or percentages `0%..100%`; alpha as float or `%`)
/// - HSL: `hsl(h, s%, l%)`, `hsla(h, s%, l%, a)`, `hsl(h s% l%)`, `hsl(h s% l% / a)`
///   (hue in bare degrees or `deg` / `rad` / `grad` / `turn`; alpha as float or `%`)
/// - Basic CSS keywords: `transparent`, `black`, `white`, `red`, `green`,
///   `lime`, `blue`, `yellow`, `cyan`/`aqua`, `magenta`/`fuchsia`, `gray`/`grey`,
///   `silver`, `maroon`, `olive`, `purple`, `teal`, `navy`, `orange`.
pub fn parse_css_color(input: &str) -> Result<Color, CssColorError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(CssColorError::Empty);
    }

    if trimmed.starts_with('#') {
        return parse_hex_color_ex(trimmed, true, 0xFF)
            .map(Color::from_u32)
            .ok_or(CssColorError::InvalidHex);
    }

    if let Some(open_idx) = trimmed.find('(') {
        if !trimmed.ends_with(')') {
            return Err(CssColorError::InvalidSyntax);
        }
        let name = trimmed[..open_idx].trim().to_ascii_lowercase();
        let body = &trimmed[open_idx + 1..trimmed.len() - 1];
        if name.is_empty() || body.contains('(') || body.contains(')') {
            return Err(CssColorError::InvalidSyntax);
        }
        return match name.as_str() {
            "rgb" | "rgba" => parse_rgb_function(body),
            "hsl" | "hsla" => parse_hsl_function(body),
            _ => Err(CssColorError::UnsupportedFunction),
        };
    }

    let lower = trimmed.to_ascii_lowercase();
    parse_basic_css_keyword(&lower).ok_or(CssColorError::InvalidSyntax)
}

/// Parses a CSS color string into a packed `IM_COL32` value.
#[inline]
pub fn parse_css_color_u32(input: &str) -> Result<u32, CssColorError> {
    parse_css_color(input).map(Color::to_u32)
}

/// Parses a CSS color string into a normalized sRGB [`Vec4`].
#[inline]
pub fn parse_css_color_vec4(input: &str) -> Result<Vec4, CssColorError> {
    parse_css_color(input).map(Color::to_vec4)
}

/// Formats `color` as uppercase CSS `#RRGGBB`.
#[inline]
pub fn format_css_hex_rgb(color: Color) -> String {
    format!("#{:02X}{:02X}{:02X}", color.r(), color.g(), color.b())
}

/// Formats `color` as uppercase CSS `#RRGGBBAA`.
#[inline]
pub fn format_css_hex_rgba(color: Color) -> String {
    format!(
        "#{:02X}{:02X}{:02X}{:02X}",
        color.r(),
        color.g(),
        color.b(),
        color.a()
    )
}

/// Formats `color` as CSS `rgb(r, g, b)`.
#[inline]
pub fn format_css_rgb(color: Color) -> String {
    format!("rgb({}, {}, {})", color.r(), color.g(), color.b())
}

/// Formats `color` as CSS `rgba(r, g, b, a)` with alpha formatted to up to 3 decimals.
pub fn format_css_rgba(color: Color) -> String {
    let a = color.a() as f32 / 255.0;
    format!(
        "rgba({}, {}, {}, {})",
        color.r(),
        color.g(),
        color.b(),
        format_alpha_compact(a)
    )
}

/// Formats `color` as CSS `hsl(h, s%, l%)`.
pub fn format_css_hsl(color: Color) -> String {
    let hsl = Hsl::from_color(color);
    let h = normalize_hue(hsl.h.round());
    let s = (hsl.s * 100.0).round();
    let l = (hsl.l * 100.0).round();
    format!("hsl({h:.0}, {s:.0}%, {l:.0}%)")
}

/// Formats `color` as CSS `hsla(h, s%, l%, a)`.
pub fn format_css_hsla(color: Color) -> String {
    let hsl = Hsl::from_color(color);
    let h = normalize_hue(hsl.h.round());
    let s = (hsl.s * 100.0).round();
    let l = (hsl.l * 100.0).round();
    format!("hsla({h:.0}, {s:.0}%, {l:.0}%, {})", format_alpha_compact(hsl.a))
}

fn format_alpha_compact(a: f32) -> String {
    let clamped = clamp_unit(a);
    let raw = format!("{clamped:.3}");
    let trimmed = raw.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

// ---------------------------------------------------------------------------
// Curated palette presets
// ---------------------------------------------------------------------------

/// A curated, static color palette preset suitable for UI theming, charts, or
/// swatch pickers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PalettePreset {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub is_dark_ui: bool,
    pub colors: &'static [Color],
}

impl PalettePreset {
    /// Returns the number of swatches in this preset.
    #[inline]
    pub const fn len(&self) -> usize {
        self.colors.len()
    }

    /// Returns `true` if this preset contains no colors.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.colors.is_empty()
    }

    /// Returns the swatch at `index`, if present.
    #[inline]
    pub fn get(&self, index: usize) -> Option<Color> {
        self.colors.get(index).copied()
    }

    /// Returns the primary swatch (index `0`), falling back to black.
    #[inline]
    pub fn primary(&self) -> Color {
        self.get(0).unwrap_or(Color::BLACK)
    }

    /// Returns the secondary swatch (index `1`), falling back to primary.
    #[inline]
    pub fn secondary(&self) -> Color {
        self.get(1).unwrap_or_else(|| self.primary())
    }

    /// Returns the accent swatch (index `2`), falling back to secondary.
    #[inline]
    pub fn accent(&self) -> Color {
        self.get(2).unwrap_or_else(|| self.secondary())
    }

    /// Returns the suggested background swatch (last entry).
    #[inline]
    pub fn background(&self) -> Color {
        self.colors.last().copied().unwrap_or(if self.is_dark_ui {
            Color::from_rgb(24, 24, 28)
        } else {
            Color::from_rgb(248, 248, 250)
        })
    }

    /// Returns a readable text color (`BLACK` or `WHITE`) for [`Self::background`].
    #[inline]
    pub fn text_on_background(&self) -> Color {
        suggest_readable_text_color(self.background())
    }
}

const COLORS_OCEAN_BREEZE: &[Color] = &[
    Color(im_col32(0x00, 0x77, 0xB6, 0xFF)),
    Color(im_col32(0x00, 0xB4, 0xD8, 0xFF)),
    Color(im_col32(0x90, 0xE0, 0xEF, 0xFF)),
    Color(im_col32(0x02, 0x3E, 0x8A, 0xFF)),
    Color(im_col32(0xCA, 0xF0, 0xF8, 0xFF)),
];

const COLORS_SUNSET_EMBER: &[Color] = &[
    Color(im_col32(0xE6, 0x39, 0x46, 0xFF)),
    Color(im_col32(0xF4, 0xA2, 0x61, 0xFF)),
    Color(im_col32(0xE9, 0xC4, 0x6A, 0xFF)),
    Color(im_col32(0x2A, 0x9D, 0x8F, 0xFF)),
    Color(im_col32(0x26, 0x46, 0x53, 0xFF)),
];

const COLORS_FOREST_MOSS: &[Color] = &[
    Color(im_col32(0x2D, 0x6A, 0x4F, 0xFF)),
    Color(im_col32(0x52, 0xB7, 0x88, 0xFF)),
    Color(im_col32(0x95, 0xD5, 0xB2, 0xFF)),
    Color(im_col32(0x1B, 0x43, 0x32, 0xFF)),
    Color(im_col32(0xD8, 0xF3, 0xDC, 0xFF)),
];

const COLORS_NORD_FROST: &[Color] = &[
    Color(im_col32(0x88, 0xC0, 0xD0, 0xFF)),
    Color(im_col32(0x81, 0xA1, 0xC1, 0xFF)),
    Color(im_col32(0x5E, 0x81, 0xAC, 0xFF)),
    Color(im_col32(0x8F, 0xBC, 0xBB, 0xFF)),
    Color(im_col32(0xEC, 0xEF, 0xF4, 0xFF)),
    Color(im_col32(0x2E, 0x34, 0x40, 0xFF)),
];

const COLORS_DRACULA_NIGHT: &[Color] = &[
    Color(im_col32(0xBD, 0x93, 0xF9, 0xFF)),
    Color(im_col32(0xFF, 0x79, 0xC6, 0xFF)),
    Color(im_col32(0x8B, 0xE9, 0xFD, 0xFF)),
    Color(im_col32(0x50, 0xFA, 0x7B, 0xFF)),
    Color(im_col32(0xF1, 0xFA, 0x8C, 0xFF)),
    Color(im_col32(0x28, 0x2A, 0x36, 0xFF)),
];

const COLORS_SOLARIZED_DARK: &[Color] = &[
    Color(im_col32(0x26, 0x8B, 0xD2, 0xFF)),
    Color(im_col32(0x2A, 0xA1, 0x98, 0xFF)),
    Color(im_col32(0xB5, 0x89, 0x00, 0xFF)),
    Color(im_col32(0xCB, 0x4B, 0x16, 0xFF)),
    Color(im_col32(0x85, 0x99, 0x00, 0xFF)),
    Color(im_col32(0x00, 0x2B, 0x36, 0xFF)),
];

const COLORS_SOLARIZED_LIGHT: &[Color] = &[
    Color(im_col32(0x26, 0x8B, 0xD2, 0xFF)),
    Color(im_col32(0x2A, 0xA1, 0x98, 0xFF)),
    Color(im_col32(0xB5, 0x89, 0x00, 0xFF)),
    Color(im_col32(0xD3, 0x36, 0x82, 0xFF)),
    Color(im_col32(0x6C, 0x71, 0xC4, 0xFF)),
    Color(im_col32(0xFD, 0xF6, 0xE3, 0xFF)),
];

const COLORS_GRUVBOX_WARM: &[Color] = &[
    Color(im_col32(0xFE, 0x80, 0x19, 0xFF)),
    Color(im_col32(0xFA, 0xBD, 0x2F, 0xFF)),
    Color(im_col32(0xB8, 0xBB, 0x26, 0xFF)),
    Color(im_col32(0x83, 0xA5, 0x98, 0xFF)),
    Color(im_col32(0xFB, 0x49, 0x34, 0xFF)),
    Color(im_col32(0x28, 0x28, 0x28, 0xFF)),
];

const COLORS_PASTEL_SPRING: &[Color] = &[
    Color(im_col32(0xFF, 0xB5, 0xA7, 0xFF)),
    Color(im_col32(0xFC, 0xD5, 0xCE, 0xFF)),
    Color(im_col32(0xB8, 0xE0, 0xD2, 0xFF)),
    Color(im_col32(0xD6, 0xEA, 0xDF, 0xFF)),
    Color(im_col32(0xF8, 0xED, 0xEB, 0xFF)),
];

const COLORS_CYBERPUNK_NEON: &[Color] = &[
    Color(im_col32(0xFF, 0x2A, 0x85, 0xFF)),
    Color(im_col32(0x00, 0xF5, 0xD4, 0xFF)),
    Color(im_col32(0xFE, 0xE4, 0x40, 0xFF)),
    Color(im_col32(0x9B, 0x5D, 0xE5, 0xFF)),
    Color(im_col32(0x10, 0x0B, 0x20, 0xFF)),
];

const COLORS_EARTH_TONES: &[Color] = &[
    Color(im_col32(0x8C, 0x5E, 0x3C, 0xFF)),
    Color(im_col32(0xC2, 0x9B, 0x61, 0xFF)),
    Color(im_col32(0x6B, 0x70, 0x5C, 0xFF)),
    Color(im_col32(0xA5, 0xA5, 0x8D, 0xFF)),
    Color(im_col32(0xF0, 0xEB, 0xE3, 0xFF)),
];

/// Colorblind-safe qualitative palette by Masataka Okabe & Kei Ito (8 colors).
const COLORS_OKABE_ITO: &[Color] = &[
    Color(im_col32(0xE6, 0x9F, 0x00, 0xFF)), // Orange
    Color(im_col32(0x56, 0xB4, 0xE9, 0xFF)), // Sky blue
    Color(im_col32(0x00, 0x9E, 0x73, 0xFF)), // Bluish green
    Color(im_col32(0xF0, 0xE4, 0x42, 0xFF)), // Yellow
    Color(im_col32(0x00, 0x72, 0xB2, 0xFF)), // Blue
    Color(im_col32(0xD5, 0x5E, 0x00, 0xFF)), // Vermillion
    Color(im_col32(0xCC, 0x79, 0xA7, 0xFF)), // Reddish purple
    Color(im_col32(0x00, 0x00, 0x00, 0xFF)), // Black
];

pub const PRESET_OCEAN_BREEZE: PalettePreset = PalettePreset {
    id: "ocean_breeze",
    name: "Ocean Breeze",
    description: "Cool coastal blues and sea-foam highlights.",
    is_dark_ui: false,
    colors: COLORS_OCEAN_BREEZE,
};

pub const PRESET_SUNSET_EMBER: PalettePreset = PalettePreset {
    id: "sunset_ember",
    name: "Sunset Ember",
    description: "Warm coral, amber, and twilight teal accents.",
    is_dark_ui: true,
    colors: COLORS_SUNSET_EMBER,
};

pub const PRESET_FOREST_MOSS: PalettePreset = PalettePreset {
    id: "forest_moss",
    name: "Forest Moss",
    description: "Botanical greens with soft sage backgrounds.",
    is_dark_ui: false,
    colors: COLORS_FOREST_MOSS,
};

pub const PRESET_NORD_FROST: PalettePreset = PalettePreset {
    id: "nord_frost",
    name: "Nord Frost",
    description: "Arctic slate dark theme with crisp glacier blues.",
    is_dark_ui: true,
    colors: COLORS_NORD_FROST,
};

pub const PRESET_DRACULA_NIGHT: PalettePreset = PalettePreset {
    id: "dracula_night",
    name: "Dracula Night",
    description: "High-contrast dark palette with violet and pink accents.",
    is_dark_ui: true,
    colors: COLORS_DRACULA_NIGHT,
};

pub const PRESET_SOLARIZED_DARK: PalettePreset = PalettePreset {
    id: "solarized_dark",
    name: "Solarized Dark",
    description: "Balanced dark teal base with precision-tuned accents.",
    is_dark_ui: true,
    colors: COLORS_SOLARIZED_DARK,
};

pub const PRESET_SOLARIZED_LIGHT: PalettePreset = PalettePreset {
    id: "solarized_light",
    name: "Solarized Light",
    description: "Warm parchment base paired with calibrated accents.",
    is_dark_ui: false,
    colors: COLORS_SOLARIZED_LIGHT,
};

pub const PRESET_GRUVBOX_WARM: PalettePreset = PalettePreset {
    id: "gruvbox_warm",
    name: "Gruvbox Warm",
    description: "Retro earthy dark theme with amber and olive tones.",
    is_dark_ui: true,
    colors: COLORS_GRUVBOX_WARM,
};

pub const PRESET_PASTEL_SPRING: PalettePreset = PalettePreset {
    id: "pastel_spring",
    name: "Pastel Spring",
    description: "Soft blush and mint tones for light, airy interfaces.",
    is_dark_ui: false,
    colors: COLORS_PASTEL_SPRING,
};

pub const PRESET_CYBERPUNK_NEON: PalettePreset = PalettePreset {
    id: "cyberpunk_neon",
    name: "Cyberpunk Neon",
    description: "Electric magenta, cyan, and yellow over deep indigo.",
    is_dark_ui: true,
    colors: COLORS_CYBERPUNK_NEON,
};

pub const PRESET_EARTH_TONES: PalettePreset = PalettePreset {
    id: "earth_tones",
    name: "Earth Tones",
    description: "Muted terracotta, ochre, olive, and linen neutrals.",
    is_dark_ui: false,
    colors: COLORS_EARTH_TONES,
};

pub const PRESET_OKABE_ITO: PalettePreset = PalettePreset {
    id: "okabe_ito",
    name: "Okabe-Ito",
    description: "Colorblind-safe 8-color categorical visualization palette.",
    is_dark_ui: true,
    colors: COLORS_OKABE_ITO,
};

/// All built-in curated palette presets.
pub const PALETTE_PRESETS: &[PalettePreset] = &[
    PRESET_OCEAN_BREEZE,
    PRESET_SUNSET_EMBER,
    PRESET_FOREST_MOSS,
    PRESET_NORD_FROST,
    PRESET_DRACULA_NIGHT,
    PRESET_SOLARIZED_DARK,
    PRESET_SOLARIZED_LIGHT,
    PRESET_GRUVBOX_WARM,
    PRESET_PASTEL_SPRING,
    PRESET_CYBERPUNK_NEON,
    PRESET_EARTH_TONES,
    PRESET_OKABE_ITO,
];

/// Looks up a built-in [`PalettePreset`] by `id` or `name` (case-insensitive).
pub fn find_preset(id_or_name: &str) -> Option<&'static PalettePreset> {
    let query = id_or_name.trim();
    PALETTE_PRESETS.iter().find(|p| {
        p.id.eq_ignore_ascii_case(query) || p.name.eq_ignore_ascii_case(query)
    })
}

/// Iterates over the display names of all built-in palette presets.
pub fn preset_names() -> impl Iterator<Item = &'static str> {
    PALETTE_PRESETS.iter().map(|p| p.name)
}

/// Iterates over built-in presets designed for dark UI surfaces.
pub fn dark_ui_presets() -> impl Iterator<Item = &'static PalettePreset> {
    PALETTE_PRESETS.iter().filter(|p| p.is_dark_ui)
}

/// Iterates over built-in presets designed for light UI surfaces.
pub fn light_ui_presets() -> impl Iterator<Item = &'static PalettePreset> {
    PALETTE_PRESETS.iter().filter(|p| !p.is_dark_ui)
}

// ---------------------------------------------------------------------------
// Color mixing, golden-angle distinct series & 60-30-10 composition
// ---------------------------------------------------------------------------

/// Golden angle in degrees (`360 * (1 - 1/phi) ≈ 137.50776°`), maximizing angular
/// separation between successive generated categorical colors.
pub const GOLDEN_ANGLE_DEG: f32 = 137.507_77;

/// Mixes two colors in sRGB space (`t = 0` yields `a`, `t = 1` yields `b`).
#[inline]
pub fn mix_srgb(a: Color, b: Color, t: f32) -> Color {
    let t = clamp_unit(t);
    let va = a.to_vec4();
    let vb = b.to_vec4();
    Color::from_vec4(Vec4::new(
        lerp_f32(va.x, vb.x, t),
        lerp_f32(va.y, vb.y, t),
        lerp_f32(va.z, vb.z, t),
        lerp_f32(va.w, vb.w, t),
    ))
}

/// Mixes two colors in gamma-correct linear RGB space (`t` clamped to `[0, 1]`).
#[inline]
pub fn mix_linear(a: Color, b: Color, t: f32) -> Color {
    let t = clamp_unit(t);
    let va = a.to_vec4();
    let vb = b.to_vec4();
    Color::from_vec4(Vec4::new(
        linear_to_srgb_channel(lerp_f32(
            srgb_to_linear_channel(va.x),
            srgb_to_linear_channel(vb.x),
            t,
        )),
        linear_to_srgb_channel(lerp_f32(
            srgb_to_linear_channel(va.y),
            srgb_to_linear_channel(vb.y),
            t,
        )),
        linear_to_srgb_channel(lerp_f32(
            srgb_to_linear_channel(va.z),
            srgb_to_linear_channel(vb.z),
            t,
        )),
        lerp_f32(va.w, vb.w, t),
    ))
}

/// Mixes two colors in HSL space using shortest-arc hue interpolation.
#[inline]
pub fn mix_hsl(a: Color, b: Color, t: f32) -> Color {
    Hsl::from_color(a).lerp(Hsl::from_color(b), t).to_color()
}

/// Lightens `color` by mixing it toward white by `amount` (`0..=1`, alpha preserved).
#[inline]
pub fn tint(color: Color, amount: f32) -> Color {
    mix_srgb(color, Color::WHITE.with_alpha(color.a()), amount)
}

/// Darkens `color` by mixing it toward black by `amount` (`0..=1`, alpha preserved).
#[inline]
pub fn shade(color: Color, amount: f32) -> Color {
    mix_srgb(color, Color::BLACK.with_alpha(color.a()), amount)
}

/// Mutes `color` by mixing it toward neutral mid-gray (`#808080`) by `amount`.
#[inline]
pub fn tone(color: Color, amount: f32) -> Color {
    mix_srgb(color, Color::from_rgba(128, 128, 128, color.a()), amount)
}

/// Generates `count` visually distinct categorical colors by stepping around the
/// hue wheel using [`GOLDEN_ANGLE_DEG`] with gentle lightness alternation.
///
/// Ideal for charts, tags, node graphs, and diagnostic overlays.
pub fn generate_distinct_palette(
    count: usize,
    start_hue_deg: f32,
    saturation: f32,
    lightness: f32,
) -> Vec<Color> {
    if count == 0 {
        return Vec::new();
    }
    let s = clamp_unit(saturation);
    let base_l = clamp_unit(lightness);
    let h0 = normalize_hue(start_hue_deg);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let h = normalize_hue(h0 + (i as f32) * GOLDEN_ANGLE_DEG);
        // Subtle 3-level lightness cycle helps distinguish close hues.
        let l_shift = match i % 3 {
            0 => 0.0,
            1 => 0.07,
            _ => -0.07,
        };
        let l = (base_l + l_shift).clamp(0.12, 0.88);
        out.push(Hsl::rgb(h, s, l).to_color());
    }
    out
}

/// Palette allocation following the classic 60-30-10 interior/UI design rule.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ColorRule603010 {
    /// Dominant background / canvas color (~60% visual area).
    pub dominant: Color,
    /// Secondary structural / card color (~30% visual area).
    pub secondary: Color,
    /// High-emphasis call-to-action / highlight color (~10% visual area).
    pub accent: Color,
}

impl ColorRule603010 {
    /// Returns the proportional weights `(dominant, secondary, accent)`.
    pub const fn weights() -> (f32, f32, f32) {
        (0.60, 0.30, 0.10)
    }

    /// Returns a readable text color (`BLACK` or `WHITE`) for the dominant area.
    #[inline]
    pub fn on_dominant(&self) -> Color {
        suggest_readable_text_color(self.dominant)
    }

    /// Returns a readable text color (`BLACK` or `WHITE`) for the secondary area.
    #[inline]
    pub fn on_secondary(&self) -> Color {
        suggest_readable_text_color(self.secondary)
    }

    /// Returns a readable text color (`BLACK` or `WHITE`) for the accent area.
    #[inline]
    pub fn on_accent(&self) -> Color {
        suggest_readable_text_color(self.accent)
    }
}

/// Builds a [`ColorRule603010`] composition from a seed color using `mode`.
pub fn build_60_30_10_scheme(seed: Color, dark_mode: bool, mode: HarmonyMode) -> ColorRule603010 {
    let base_hsl = Hsl::from_color(seed);
    let palette = generate_palette_count(seed, mode, 3, HarmonyConfig::default());
    let neutral_sat = (base_hsl.s * 0.12).clamp(0.02, 0.10);
    let dominant = if dark_mode {
        Hsl::rgb(base_hsl.h, neutral_sat, 0.11).to_color()
    } else {
        Hsl::rgb(base_hsl.h, neutral_sat, 0.96).to_color()
    };
    let secondary = Hsl::from_color(palette[1])
        .with_saturation((base_hsl.s * 0.45).clamp(0.10, 0.55))
        .with_lightness(if dark_mode { 0.24 } else { 0.86 })
        .to_color();
    let accent = palette[2 % palette.len()].with_alpha(255);
    ColorRule603010 {
        dominant,
        secondary,
        accent,
    }
}

// ---------------------------------------------------------------------------
// Palette contrast matrix & harmony diagnostics
// ---------------------------------------------------------------------------

/// Summary statistics characterizing the hue, lightness, saturation, and
/// contrast distribution of a color palette.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HarmonyAnalysis {
    pub count: usize,
    pub avg_saturation: f32,
    pub min_luminance: f32,
    pub max_luminance: f32,
    pub warm_count: usize,
    pub cool_count: usize,
    pub achromatic_count: usize,
    pub max_contrast_ratio: f32,
    pub min_contrast_ratio: f32,
    pub aa_pair_count: usize,
    pub aaa_pair_count: usize,
}

/// Computes descriptive harmony and accessibility statistics for `palette`.
///
/// Returns `None` if `palette` is empty.
pub fn analyze_palette_harmony(palette: &[Color]) -> Option<HarmonyAnalysis> {
    if palette.is_empty() {
        return None;
    }
    let mut sum_sat = 0.0_f32;
    let mut min_l = f32::INFINITY;
    let mut max_l = f32::NEG_INFINITY;
    let mut warm = 0usize;
    let mut cool = 0usize;
    let mut achromatic = 0usize;

    let mut lumas = Vec::with_capacity(palette.len());
    for &c in palette {
        let hsl = Hsl::from_color(c);
        sum_sat += hsl.s;
        if hsl.is_achromatic() {
            achromatic += 1;
        } else if is_warm_hue(hsl.h) {
            warm += 1;
        } else {
            cool += 1;
        }
        let l = relative_luminance(c);
        min_l = min_l.min(l);
        max_l = max_l.max(l);
        lumas.push(l);
    }

    let mut max_ratio = WCAG_MIN_CONTRAST;
    let mut min_ratio = if palette.len() >= 2 {
        WCAG_MAX_CONTRAST
    } else {
        WCAG_MIN_CONTRAST
    };
    let mut aa_pairs = 0usize;
    let mut aaa_pairs = 0usize;

    for i in 0..lumas.len() {
        for j in (i + 1)..lumas.len() {
            let ratio = wcag_contrast_ratio_luminance(lumas[i], lumas[j]);
            max_ratio = max_ratio.max(ratio);
            min_ratio = min_ratio.min(ratio);
            if ratio + WCAG_EPS >= WCAG_AA_NORMAL {
                aa_pairs += 1;
            }
            if ratio + WCAG_EPS >= WCAG_AAA_NORMAL {
                aaa_pairs += 1;
            }
        }
    }

    Some(HarmonyAnalysis {
        count: palette.len(),
        avg_saturation: sum_sat / palette.len() as f32,
        min_luminance: min_l,
        max_luminance: max_l,
        warm_count: warm,
        cool_count: cool,
        achromatic_count: achromatic,
        max_contrast_ratio: max_ratio,
        min_contrast_ratio: min_ratio,
        aa_pair_count: aa_pairs,
        aaa_pair_count: aaa_pairs,
    })
}

/// Pairwise `N x N` WCAG 2.1 contrast matrix for a palette.
#[derive(Clone, Debug, PartialEq)]
pub struct ContrastMatrix {
    size: usize,
    ratios: Vec<f32>,
}

impl ContrastMatrix {
    /// Computes the full symmetric contrast matrix for `palette`.
    pub fn from_palette(palette: &[Color]) -> Self {
        let size = palette.len();
        let lumas: Vec<f32> = palette.iter().copied().map(relative_luminance).collect();
        let mut ratios = vec![WCAG_MIN_CONTRAST; size * size];
        for i in 0..size {
            for j in (i + 1)..size {
                let r = wcag_contrast_ratio_luminance(lumas[i], lumas[j]);
                ratios[i * size + j] = r;
                ratios[j * size + i] = r;
            }
        }
        Self { size, ratios }
    }

    /// Number of colors along each axis.
    #[inline]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Returns the contrast ratio between swatch `i` and swatch `j`, if in bounds.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> Option<f32> {
        if i < self.size && j < self.size {
            Some(self.ratios[i * self.size + j])
        } else {
            None
        }
    }

    /// Returns the [`WcagLevel`] between swatch `i` and swatch `j`, if in bounds.
    #[inline]
    pub fn level(&self, i: usize, j: usize, large_text: bool) -> Option<WcagLevel> {
        self.get(i, j).map(|r| wcag_level(r, large_text))
    }

    /// Returns the highest-contrast distinct pair `(i, j, ratio)`.
    pub fn best_pair(&self) -> Option<(usize, usize, f32)> {
        if self.size < 2 {
            return None;
        }
        let mut best: Option<(usize, usize, f32)> = None;
        for i in 0..self.size {
            for j in (i + 1)..self.size {
                let r = self.ratios[i * self.size + j];
                match best {
                    Some((_, _, br)) if r <= br => {}
                    _ => best = Some((i, j, r)),
                }
            }
        }
        best
    }

    /// Returns the lowest-contrast distinct pair `(i, j, ratio)`.
    pub fn worst_pair(&self) -> Option<(usize, usize, f32)> {
        if self.size < 2 {
            return None;
        }
        let mut worst: Option<(usize, usize, f32)> = None;
        for i in 0..self.size {
            for j in (i + 1)..self.size {
                let r = self.ratios[i * self.size + j];
                match worst {
                    Some((_, _, wr)) if r >= wr => {}
                    _ => worst = Some((i, j, r)),
                }
            }
        }
        worst
    }

    /// Counts distinct unordered pairs meeting at least `min_ratio`.
    pub fn count_pairs_at_least(&self, min_ratio: f32) -> usize {
        let mut count = 0usize;
        for i in 0..self.size {
            for j in (i + 1)..self.size {
                if self.ratios[i * self.size + j] + WCAG_EPS >= min_ratio {
                    count += 1;
                }
            }
        }
        count
    }
}

/// Formats `color` as modern CSS Color 4 space-separated `rgb(r g b)` or
/// `rgb(r g b / a)` when translucent.
pub fn format_css_rgb_space(color: Color) -> String {
    if color.a() == 255 {
        format!("rgb({} {} {})", color.r(), color.g(), color.b())
    } else {
        let a = color.a() as f32 / 255.0;
        format!(
            "rgb({} {} {} / {})",
            color.r(),
            color.g(),
            color.b(),
            format_alpha_compact(a)
        )
    }
}

/// Formats `color` as modern CSS Color 4 space-separated `hsl(h s% l%)` or
/// `hsl(h s% l% / a)` when translucent.
pub fn format_css_hsl_space(color: Color) -> String {
    let hsl = Hsl::from_color(color);
    let h = normalize_hue(hsl.h.round());
    let s = (hsl.s * 100.0).round();
    let l = (hsl.l * 100.0).round();
    if color.a() == 255 {
        format!("hsl({h:.0} {s:.0}% {l:.0}%)")
    } else {
        format!(
            "hsl({h:.0} {s:.0}% {l:.0}% / {})",
            format_alpha_compact(hsl.a)
        )
    }
}

/// Formats `color` as the shortest lossless uppercase CSS hex string:
/// `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA`.
pub fn format_css_hex_shortest(color: Color) -> String {
    let (r, g, b, a) = (color.r(), color.g(), color.b(), color.a());
    let short_rgb = (r % 17 == 0) && (g % 17 == 0) && (b % 17 == 0);
    if a == 255 {
        if short_rgb {
            format!("#{:X}{:X}{:X}", r / 17, g / 17, b / 17)
        } else {
            format_css_hex_rgb(color)
        }
    } else if short_rgb && (a % 17 == 0) {
        format!("#{:X}{:X}{:X}{:X}", r / 17, g / 17, b / 17, a / 17)
    } else {
        format_css_hex_rgba(color)
    }
}

// ---------------------------------------------------------------------------
// Accessible UI theme synthesis
// ---------------------------------------------------------------------------

/// A minimal semantic UI color theme synthesized from a seed color and a
/// [`HarmonyMode`], with WCAG AA foreground colors guaranteed for every slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AccessibleUiTheme {
    pub primary: Color,
    pub on_primary: Color,
    pub secondary: Color,
    pub on_secondary: Color,
    pub accent: Color,
    pub on_accent: Color,
    pub background: Color,
    pub surface: Color,
    pub on_surface: Color,
    pub border: Color,
}

/// Synthesizes an [`AccessibleUiTheme`] from `seed` using `mode`.
///
/// Every foreground (`on_primary`, `on_secondary`, `on_accent`, `on_surface`)
/// is guaranteed to achieve at least [`WCAG_AA_NORMAL`] (`4.5:1`) contrast
/// against its corresponding surface. `on_surface` also meets AA against
/// `background`.
pub fn build_accessible_theme(seed: Color, dark_mode: bool, mode: HarmonyMode) -> AccessibleUiTheme {
    let palette = generate_palette_count(seed, mode, 3, HarmonyConfig::default());
    let base_hsl = Hsl::from_color(seed);
    let neutral_sat = (base_hsl.s * 0.15).clamp(0.02, 0.12);

    let (background, surface, border) = if dark_mode {
        (
            Hsl::rgb(base_hsl.h, neutral_sat, 0.10).to_color(),
            Hsl::rgb(base_hsl.h, neutral_sat, 0.15).to_color(),
            Hsl::rgb(base_hsl.h, neutral_sat, 0.28).to_color(),
        )
    } else {
        (
            Hsl::rgb(base_hsl.h, neutral_sat, 0.96).to_color(),
            Hsl::rgb(base_hsl.h, neutral_sat, 0.92).to_color(),
            Hsl::rgb(base_hsl.h, neutral_sat, 0.78).to_color(),
        )
    };

    let primary = palette[0].with_alpha(255);
    let secondary = palette[1].with_alpha(255);
    let accent = palette[2].with_alpha(255);

    let on_primary = suggest_readable_text_color(primary);
    let on_secondary = suggest_readable_text_color(secondary);
    let on_accent = suggest_readable_text_color(accent);

    let preferred_text = if dark_mode {
        Hsl::rgb(base_hsl.h, neutral_sat, 0.92).to_color()
    } else {
        Hsl::rgb(base_hsl.h, neutral_sat, 0.12).to_color()
    };
    let on_surface = adjust_color_for_contrast(preferred_text, surface, WCAG_AA_NORMAL);

    AccessibleUiTheme {
        primary,
        on_primary,
        secondary,
        on_secondary,
        accent,
        on_accent,
        background,
        surface,
        on_surface,
        border,
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn hue_approx_eq(a: f32, b: f32, eps: f32) -> bool {
        hue_distance(a, b) <= eps
    }

    // --- Hue helpers -------------------------------------------------------

    #[test]
    fn hue_normalization_and_distance() {
        assert!(approx_eq(normalize_hue(0.0), 0.0, 1e-6));
        assert!(approx_eq(normalize_hue(360.0), 0.0, 1e-6));
        assert!(approx_eq(normalize_hue(725.5), 5.5, 1e-5));
        assert!(approx_eq(normalize_hue(-30.0), 330.0, 1e-5));
        assert!(approx_eq(normalize_hue(-390.0), 330.0, 1e-5));
        assert_eq!(normalize_hue(f32::NAN), 0.0);
        assert_eq!(normalize_hue(f32::INFINITY), 0.0);
        assert_eq!(normalize_hue(f32::NEG_INFINITY), 0.0);

        assert!(approx_eq(hue_distance(10.0, 350.0), 20.0, 1e-5));
        assert!(approx_eq(hue_distance(0.0, 180.0), 180.0, 1e-5));
        assert!(approx_eq(hue_distance(90.0, 90.0), 0.0, 1e-5));
        assert!(approx_eq(hue_distance(270.0, 30.0), 120.0, 1e-5));

        assert!(hue_approx_eq(lerp_hue(350.0, 10.0, 0.5), 0.0, 1e-4));
        assert!(hue_approx_eq(lerp_hue(10.0, 350.0, 0.5), 0.0, 1e-4));
        assert!(hue_approx_eq(lerp_hue(0.0, 120.0, 0.25), 30.0, 1e-4));
        assert!(hue_approx_eq(lerp_hue(0.0, 120.0, -1.0), 0.0, 1e-4));
        assert!(hue_approx_eq(lerp_hue(0.0, 120.0, 2.0), 120.0, 1e-4));

        assert!(is_warm_hue(0.0));
        assert!(is_warm_hue(45.0));
        assert!(is_warm_hue(330.0));
        assert!(is_cool_hue(120.0));
        assert!(is_cool_hue(210.0));
        assert!(is_cool_hue(299.9));
    }

    // --- HSL <-> RGB conversions ------------------------------------------

    #[test]
    fn hsl_rgb_primaries_and_roundtrip() {
        let cases = [
            (Color::from_rgb(255, 0, 0), 0.0, 1.0, 0.5),
            (Color::from_rgb(255, 255, 0), 60.0, 1.0, 0.5),
            (Color::from_rgb(0, 255, 0), 120.0, 1.0, 0.5),
            (Color::from_rgb(0, 255, 255), 180.0, 1.0, 0.5),
            (Color::from_rgb(0, 0, 255), 240.0, 1.0, 0.5),
            (Color::from_rgb(255, 0, 255), 300.0, 1.0, 0.5),
            (Color::BLACK, 0.0, 0.0, 0.0),
            (Color::WHITE, 0.0, 0.0, 1.0),
        ];

        for (col, eh, es, el) in cases {
            let hsl = Hsl::from_color(col);
            assert!(hue_approx_eq(hsl.h, eh, 1e-3), "col={col:?} h={}", hsl.h);
            assert!(approx_eq(hsl.s, es, 1e-3), "col={col:?} s={}", hsl.s);
            assert!(approx_eq(hsl.l, el, 1e-3), "col={col:?} l={}", hsl.l);
            assert_eq!(hsl.to_color(), col);
        }

        // Sweep hue/sat/light grid across all 6 hue sectors.
        for h_step in 0..36 {
            let h = (h_step * 10) as f32;
            for &s in &[0.0, 0.25, 0.65, 1.0] {
                for &l in &[0.15, 0.5, 0.85] {
                    let src = Hsl::new(h, s, l, 0.75);
                    let rgb = src.to_vec4();
                    assert!(approx_eq(rgb.w, 0.75, 1e-6));
                    let back = Hsl::from_vec4(rgb);
                    assert!(approx_eq(back.l, l, 1e-4));
                    assert!(approx_eq(back.s, s, 1e-4));
                    if s > 0.01 {
                        assert!(hue_approx_eq(back.h, h, 0.05));
                    }
                    assert!(approx_eq(back.a, 0.75, 1e-6));
                }
            }
        }

        // Exhaustive 8-bit grayscale roundtrip.
        for v in 0..=255u8 {
            let c = Color::from_rgba(v, v, v, v);
            let hsl = Hsl::from_color(c);
            assert!(hsl.is_achromatic());
            assert_eq!(hsl.to_color(), c);
        }
    }

    #[test]
    fn hsl_builders_and_lerp() {
        let base = Hsl::new(350.0, 0.8, 0.5, 0.6);
        assert!(hue_approx_eq(base.rotate_hue(30.0).h, 20.0, 1e-4));
        assert!(approx_eq(base.lighten(0.2).l, 0.7, 1e-5));
        assert!(approx_eq(base.lighten(5.0).l, 1.0, 1e-5));
        assert!(approx_eq(base.darken(0.3).l, 0.2, 1e-5));
        assert!(approx_eq(base.darken(5.0).l, 0.0, 1e-5));
        assert!(approx_eq(base.saturate(0.1).s, 0.9, 1e-5));
        assert!(approx_eq(base.desaturate(0.5).s, 0.3, 1e-5));
        assert!(approx_eq(base.with_alpha(2.0).a, 1.0, 1e-5));

        // Lerp between chromatic and achromatic preserves the chromatic hue.
        let red = Hsl::rgb(0.0, 1.0, 0.5);
        let white = Hsl::rgb(180.0, 0.0, 1.0);
        let mid = red.lerp(white, 0.5);
        assert!(hue_approx_eq(mid.h, 0.0, 1e-4));
        assert!(approx_eq(mid.s, 0.5, 1e-5));
        assert!(approx_eq(mid.l, 0.75, 1e-5));

        // Packed helpers.
        let c = Color::from_rgb(255, 0, 0);
        let comp = complement_color(c);
        assert_eq!(comp, Color::from_rgb(0, 255, 255));
        assert_eq!(rotate_color_hue(c, 120.0), Color::from_rgb(0, 255, 0));
        assert_eq!(Hsl::from_u32(c.to_u32()).to_u32(), c.to_u32());
    }

    // --- Harmony generation -----------------------------------------------

    #[test]
    fn harmony_mode_metadata() {
        assert_eq!(HarmonyMode::ALL.len(), 6);
        assert_eq!(HarmonyMode::Complementary.default_count(), 2);
        assert_eq!(HarmonyMode::Analogous.default_count(), 3);
        assert_eq!(HarmonyMode::Triadic.default_count(), 3);
        assert_eq!(HarmonyMode::Tetradic.default_count(), 4);
        assert_eq!(HarmonyMode::SplitComplementary.default_count(), 3);
        assert_eq!(HarmonyMode::Monochromatic.default_count(), 5);
        assert!(!HarmonyMode::Monochromatic.is_hue_based());
        assert!(HarmonyMode::Triadic.is_hue_based());
        assert_eq!(HarmonyMode::SplitComplementary.to_string(), "Split Complementary");
        assert_eq!(HarmonyMode::Complementary.hue_offsets(), &[0.0, 180.0]);
        assert_eq!(HarmonyMode::Triadic.hue_offsets(), &[0.0, 120.0, 240.0]);
    }

    #[test]
    fn generate_palette_all_six_modes() {
        let base = Hsl::new(30.0, 0.85, 0.50, 0.8).to_color();
        let base_h = Hsl::from_color(base).h;
        let expected_alpha = base.a();

        // Complementary: [base, base + 180]
        let comp = generate_palette(base, HarmonyMode::Complementary);
        assert_eq!(comp.len(), 2);
        assert!(hue_approx_eq(Hsl::from_color(comp[0]).h, base_h, 1.0));
        assert!(hue_approx_eq(Hsl::from_color(comp[1]).h, base_h + 180.0, 1.0));
        assert!(comp.iter().all(|c| c.a() == expected_alpha));

        // Analogous: [-30, 0, +30]
        let ana = generate_palette(base, HarmonyMode::Analogous);
        assert_eq!(ana.len(), 3);
        assert!(hue_approx_eq(Hsl::from_color(ana[0]).h, base_h - 30.0, 1.0));
        assert!(hue_approx_eq(Hsl::from_color(ana[1]).h, base_h, 1.0));
        assert!(hue_approx_eq(Hsl::from_color(ana[2]).h, base_h + 30.0, 1.0));

        // Triadic: [0, 120, 240]
        let tri = generate_palette(base, HarmonyMode::Triadic);
        assert_eq!(tri.len(), 3);
        assert!(hue_approx_eq(Hsl::from_color(tri[0]).h, base_h, 1.0));
        assert!(hue_approx_eq(Hsl::from_color(tri[1]).h, base_h + 120.0, 1.0));
        assert!(hue_approx_eq(Hsl::from_color(tri[2]).h, base_h + 240.0, 1.0));

        // Tetradic (square): [0, 90, 180, 270]
        let tet = generate_palette(base, HarmonyMode::Tetradic);
        assert_eq!(tet.len(), 4);
        for (i, &deg) in [0.0, 90.0, 180.0, 270.0].iter().enumerate() {
            assert!(hue_approx_eq(Hsl::from_color(tet[i]).h, base_h + deg, 1.0));
        }

        // Split-complementary: [0, 150, 210]
        let split = generate_palette(base, HarmonyMode::SplitComplementary);
        assert_eq!(split.len(), 3);
        assert!(hue_approx_eq(Hsl::from_color(split[0]).h, base_h, 1.0));
        assert!(hue_approx_eq(Hsl::from_color(split[1]).h, base_h + 150.0, 1.0));
        assert!(hue_approx_eq(Hsl::from_color(split[2]).h, base_h + 210.0, 1.0));

        // Monochromatic: same hue, strictly ascending lightness.
        let mono = generate_palette(base, HarmonyMode::Monochromatic);
        assert_eq!(mono.len(), 5);
        let mut prev_l = -1.0;
        for c in &mono {
            let hsl = Hsl::from_color(*c);
            assert!(hue_approx_eq(hsl.h, base_h, 1.5));
            assert!(hsl.l > prev_l);
            prev_l = hsl.l;
            assert_eq!(c.a(), expected_alpha);
        }

        // Wrapper equivalence.
        assert_eq!(
            generate_palette_u32(base.to_u32(), HarmonyMode::Triadic),
            tri.iter().map(|c| c.to_u32()).collect::<Vec<_>>()
        );
        assert_eq!(
            generate_palette_vec4(base.to_vec4(), HarmonyMode::Triadic).len(),
            3
        );
    }

    #[test]
    fn harmony_config_and_custom_counts() {
        let base = Color::from_rgba(40, 120, 220, 128);
        let base_h = Hsl::from_color(base).h;

        // Edge counts: 0 and 1.
        assert!(generate_palette_count(base, HarmonyMode::Triadic, 0, HarmonyConfig::default()).is_empty());
        let one = generate_palette_count(
            base,
            HarmonyMode::Triadic,
            1,
            HarmonyConfig::default().with_preserve_alpha(false),
        );
        assert_eq!(one, vec![base.with_alpha(255)]);

        // Rectangular tetradic (60 deg) + opaque override.
        let cfg = HarmonyConfig::default()
            .with_tetradic_angle(60.0)
            .with_preserve_alpha(false);
        let rect = generate_palette_ex(base, HarmonyMode::Tetradic, cfg);
        assert_eq!(rect.len(), 4);
        assert!(hue_approx_eq(Hsl::from_color(rect[1]).h, base_h + 60.0, 1.0));
        assert!(hue_approx_eq(Hsl::from_color(rect[3]).h, base_h + 240.0, 1.0));
        assert!(rect.iter().all(|c| c.a() == 255));

        // Extended count beyond canonical triadic length generates distinct tiers.
        let ext = generate_palette_count(base, HarmonyMode::Triadic, 6, HarmonyConfig::default());
        assert_eq!(ext.len(), 6);
        assert_ne!(ext[0], ext[3]);
        assert!(hue_approx_eq(Hsl::from_color(ext[0]).h, Hsl::from_color(ext[3]).h, 1.5));

        // Monochromatic saturation falloff tapers extreme swatches.
        let mono_cfg = HarmonyConfig::default()
            .with_mono_range(0.8, 0.2) // intentionally inverted; sanitized swaps
            .with_mono_saturation_falloff(0.5);
        let mono = generate_palette_count(base, HarmonyMode::Monochromatic, 5, mono_cfg);
        let edge_s = Hsl::from_color(mono[0]).s;
        let mid_s = Hsl::from_color(mono[2]).s;
        assert!(edge_s < mid_s);
        assert!(Hsl::from_color(mono[0]).l < Hsl::from_color(mono[4]).l);
    }

    #[test]
    fn tints_shades_tones_ramps_and_sorting() {
        let blue = Color::from_rgb(0, 100, 220);

        let tints = generate_tints(blue, 4);
        assert_eq!(tints.len(), 4);
        assert_eq!(tints[0], blue);
        assert_eq!(tints[3], Color::WHITE);

        let shades = generate_shades(blue, 4);
        assert_eq!(shades.len(), 4);
        assert_eq!(shades[0], blue);
        assert_eq!(shades[3], Color::BLACK);

        let tones = generate_tones(blue, 3);
        assert_eq!(tones[2], Color::from_rgb(128, 128, 128));

        let ramp = generate_ramp(blue, 5);
        assert_eq!(ramp.len(), 5);
        assert!(relative_luminance(ramp[0]) > relative_luminance(ramp[4]));

        let scale = generate_named_scale(blue);
        assert_eq!(scale[0].0, 50);
        assert_eq!(scale[5].0, 500);
        assert_eq!(scale[9].0, 900);
        for w in scale.windows(2) {
            assert!(relative_luminance(w[0].1) > relative_luminance(w[1].1));
        }

        // Linear gradient midpoint between black and white is brighter in sRGB (~188) than 128.
        let lin = generate_gradient_linear(Color::BLACK, Color::WHITE, 3);
        assert!(lin[1].r() > 180 && lin[1].r() < 195);

        let hsl_grad = generate_gradient_hsl(Color::RED, Color::GREEN, 3);
        assert!(hue_approx_eq(Hsl::from_color(hsl_grad[1]).h, 60.0, 1.0));

        // Sorting helpers.
        let mut by_l = [Color::WHITE, Color::from_rgb(128, 128, 128), Color::BLACK];
        sort_palette_by_luminance(&mut by_l);
        assert_eq!(by_l, [Color::BLACK, Color::from_rgb(128, 128, 128), Color::WHITE]);

        let mut by_h = [Color::BLUE, Color::RED, Color::GREEN];
        sort_palette_by_hue(&mut by_h);
        assert_eq!(by_h, [Color::RED, Color::GREEN, Color::BLUE]);
    }

    // --- WCAG 2.1 luminance & contrast ------------------------------------

    #[test]
    fn wcag_luminance_and_contrast_reference_values() {
        assert_eq!(relative_luminance(Color::BLACK), 0.0);
        assert!(approx_eq(relative_luminance(Color::WHITE), 1.0, 1e-6));
        assert!(approx_eq(relative_luminance(Color::RED), 0.2126, 1e-5));
        assert!(approx_eq(relative_luminance(Color::GREEN), 0.7152, 1e-5));
        assert!(approx_eq(relative_luminance(Color::BLUE), 0.0722, 1e-5));
        // Mid-grey #808080: (128/255) = 0.50196 -> linear ≈ 0.21586.
        assert!(approx_eq(relative_luminance(Color::from_rgb(128, 128, 128)), 0.215_86, 1e-4));

        // Max and min contrast.
        assert!(approx_eq(wcag_contrast_ratio(Color::WHITE, Color::BLACK), 21.0, 1e-5));
        assert!(approx_eq(wcag_contrast_ratio(Color::BLACK, Color::WHITE), 21.0, 1e-5));
        assert!(approx_eq(wcag_contrast_ratio(Color::RED, Color::RED), 1.0, 1e-6));

        // Symmetry and bounds for representative pairs.
        let a = Color::from_rgb(0x1E, 0x3A, 0x8A);
        let b = Color::from_rgb(0xFB, 0xBF, 0x24);
        assert!(approx_eq(wcag_contrast_ratio(a, b), wcag_contrast_ratio(b, a), 1e-6));
        assert_eq!(wcag_contrast_ratio_u32(a.to_u32(), b.to_u32()), wcag_contrast_ratio(a, b));
        assert!(approx_eq(wcag_contrast_ratio_vec4(a.to_vec4(), b.to_vec4()), wcag_contrast_ratio(a, b), 1e-5));

        // Composited contrast for translucent white over black is lower than 21:1.
        let half_white = Color::from_rgba(255, 255, 255, 128);
        let comp_ratio = wcag_contrast_ratio_composited(half_white, Color::BLACK);
        assert!(comp_ratio > 4.0 && comp_ratio < 6.0);
        let report = evaluate_contrast_composited(half_white, Color::BLACK);
        assert!(report.passes_ui_component());
        assert!(approx_eq(report.ratio, comp_ratio, 1e-6));
    }

    #[test]
    fn wcag_levels_and_text_size() {
        assert_eq!(wcag_level(1.0, false), WcagLevel::Fail);
        assert_eq!(wcag_level(2.99, true), WcagLevel::Fail);
        assert_eq!(wcag_level(3.0, true), WcagLevel::AA);
        assert_eq!(wcag_level(3.0, false), WcagLevel::Fail);
        assert_eq!(wcag_level(4.49, false), WcagLevel::Fail);
        assert_eq!(wcag_level(4.5, false), WcagLevel::AA);
        assert_eq!(wcag_level(4.5, true), WcagLevel::AAA);
        assert_eq!(wcag_level(6.99, false), WcagLevel::AA);
        assert_eq!(wcag_level(7.0, false), WcagLevel::AAA);
        assert_eq!(wcag_level(f32::NAN, false), WcagLevel::Fail);

        assert!(WcagLevel::Fail < WcagLevel::AA && WcagLevel::AA < WcagLevel::AAA);
        assert!(!WcagLevel::Fail.passes());
        assert!(WcagLevel::AA.passes_aa() && !WcagLevel::AA.passes_aaa());
        assert!(WcagLevel::AAA.passes_aa() && WcagLevel::AAA.passes_aaa());
        assert_eq!(WcagLevel::AAA.to_string(), "AAA");

        assert!(!TextSize::is_large_text(17.9, false));
        assert!(TextSize::is_large_text(18.0, false));
        assert!(!TextSize::is_large_text(13.9, true));
        assert!(TextSize::is_large_text(14.0, true));
        assert_eq!(TextSize::classify(14.0, true), TextSize::Large);
        assert_eq!(TextSize::classify(14.0, false), TextSize::Normal);

        assert_eq!(
            wcag_level_for_colors(Color::BLACK, Color::WHITE, false),
            WcagLevel::AAA
        );
        assert_eq!(
            wcag_level_for_size(4.5, TextSize::Large),
            WcagLevel::AAA
        );
    }

    #[test]
    fn suggest_and_adjust_contrast_helpers() {
        assert_eq!(suggest_readable_text_color(Color::WHITE), Color::BLACK);
        assert_eq!(suggest_readable_text_color(Color::BLACK), Color::WHITE);
        assert_eq!(suggest_readable_text_color(Color::from_rgb(255, 255, 0)), Color::BLACK);
        assert_eq!(suggest_readable_text_color(Color::from_rgb(0, 0, 128)), Color::WHITE);
        assert!(is_light_color(Color::WHITE));
        assert!(is_dark_color(Color::BLACK));

        // Mid-grey crossover check: chosen text always has >= contrast of the other.
        for v in 0..=255u8 {
            let bg = Color::from_rgb(v, v, v);
            let chosen = suggest_readable_text_color(bg);
            let other = if chosen == Color::BLACK {
                Color::WHITE
            } else {
                Color::BLACK
            };
            assert!(wcag_contrast_ratio(chosen, bg) >= wcag_contrast_ratio(other, bg));
            assert!(wcag_contrast_ratio(chosen, bg) >= WCAG_AA_NORMAL - 1e-4);
        }

        // Custom candidate selection.
        let bg = Color::from_rgb(16, 20, 28);
        let cands = [Color::from_rgb(40, 40, 50), Color::from_rgb(240, 230, 200)];
        assert_eq!(suggest_readable_text_color_from(bg, &cands), Some(cands[1]));
        assert_eq!(suggest_readable_text_color_from(bg, &[]), None);

        // Adjust low-contrast blue text on white to meet AA and AAA while preserving hue.
        let pale_blue = Color::from_rgb(130, 170, 255);
        let aa_fg = adjust_color_for_contrast(pale_blue, Color::WHITE, WCAG_AA_NORMAL);
        assert!(wcag_contrast_ratio(aa_fg, Color::WHITE) >= WCAG_AA_NORMAL - 1e-4);
        assert!(hue_approx_eq(Hsl::from_color(aa_fg).h, Hsl::from_color(pale_blue).h, 3.0));

        let aaa_fg = suggest_readable_text_color_with_target(Color::WHITE, pale_blue, WCAG_AAA_NORMAL);
        assert!(wcag_contrast_ratio(aaa_fg, Color::WHITE) >= WCAG_AAA_NORMAL - 1e-4);

        // Already-accessible color is returned unchanged.
        assert_eq!(adjust_color_for_contrast(Color::BLACK, Color::WHITE, WCAG_AAA_NORMAL), Color::BLACK);

        // Batch adjustment & pair finder.
        let raw_palette = [
            Color::from_rgb(160, 170, 180),
            Color::from_rgb(180, 140, 150),
            Color::from_rgb(20, 20, 24),
        ];
        let adjusted = ensure_min_contrast_palette(Color::WHITE, &raw_palette, WCAG_AA_NORMAL);
        for c in adjusted {
            assert!(wcag_contrast_ratio(c, Color::WHITE) >= WCAG_AA_NORMAL - 1e-4);
        }

        let pair_palette = [Color::from_rgb(250, 250, 250), Color::from_rgb(240, 240, 240), Color::BLACK];
        let (i, j, ratio) = find_best_background_pair(&pair_palette).unwrap();
        assert_eq!((i, j), (0, 2));
        assert!(ratio > 19.0);
        assert!(find_best_background_pair(&[Color::BLACK]).is_none());

        let pairs = accessible_pairs(&pair_palette, WCAG_AAA_NORMAL);
        assert_eq!(pairs.len(), 2);
    }

    // --- CSS parsing & formatting -----------------------------------------

    #[test]
    fn parse_css_hex_forms() {
        assert_eq!(parse_css_color("#fff"), Ok(Color::WHITE));
        assert_eq!(parse_css_color("#F0A"), Ok(Color::from_rgb(0xFF, 0x00, 0xAA)));
        assert_eq!(parse_css_color("#f0a8"), Ok(Color::from_rgba(0xFF, 0x00, 0xAA, 0x88)));
        assert_eq!(parse_css_color("  #1a2B3c  "), Ok(Color::from_rgb(0x1A, 0x2B, 0x3C)));
        assert_eq!(
            parse_css_color("#11223344"),
            Ok(Color::from_rgba(0x11, 0x22, 0x33, 0x44))
        );

        // Missing '#' must be rejected in strict CSS parsing.
        assert!(parse_css_color("ff00aa").is_err());
        assert_eq!(parse_css_color("#"), Err(CssColorError::InvalidHex));
        assert_eq!(parse_css_color("#12"), Err(CssColorError::InvalidHex));
        assert_eq!(parse_css_color("#12345"), Err(CssColorError::InvalidHex));
        assert_eq!(parse_css_color("#1234567"), Err(CssColorError::InvalidHex));
        assert_eq!(parse_css_color("#GGGGGG"), Err(CssColorError::InvalidHex));
        assert_eq!(parse_css_color("##FF0000"), Err(CssColorError::InvalidHex));
    }

    #[test]
    fn parse_css_rgb_and_rgba() {
        assert_eq!(parse_css_color("rgb(255, 128, 0)"), Ok(Color::from_rgb(255, 128, 0)));
        assert_eq!(parse_css_color("RGB( 0 , 255 , 128 )"), Ok(Color::from_rgb(0, 255, 128)));
        assert_eq!(
            parse_css_color("rgba(255, 0, 128, 0.5)"),
            Ok(Color::from_rgba(255, 0, 128, 128))
        );
        assert_eq!(
            parse_css_color("rgb(100%, 50%, 0%)"),
            Ok(Color::from_rgb(255, 128, 0))
        );
        assert_eq!(
            parse_css_color("rgba(100%, 0%, 0%, 50%)"),
            Ok(Color::from_rgba(255, 0, 0, 128))
        );
        // Modern CSS Color 4 space + slash syntax.
        assert_eq!(parse_css_color("rgb(12 34 56)"), Ok(Color::from_rgb(12, 34, 56)));
        assert_eq!(
            parse_css_color("rgb(255 0 255 / 0.2)"),
            Ok(Color::from_rgba(255, 0, 255, 51))
        );
        assert_eq!(
            parse_css_color("rgba(100% 50% 0% / 50%)"),
            Ok(Color::from_rgba(255, 128, 0, 128))
        );
        // Out-of-range clamping.
        assert_eq!(parse_css_color("rgb(300, -20, 128)"), Ok(Color::from_rgb(255, 0, 128)));
        // Scientific notation & floats.
        assert_eq!(parse_css_color("rgb(1e2, 2e2, 5e1)"), Ok(Color::from_rgb(100, 200, 50)));

        // Legacy comma syntax forbids mixing % and numbers.
        assert_eq!(parse_css_color("rgb(100%, 128, 0)"), Err(CssColorError::InvalidUnit));
        // Wrong argument counts & malformed literals.
        assert_eq!(parse_css_color("rgb(1, 2)"), Err(CssColorError::InvalidComponentCount));
        assert_eq!(parse_css_color("rgb(1, 2, 3, 4, 5)"), Err(CssColorError::InvalidComponentCount));
        assert_eq!(parse_css_color("rgb(NaN, 0, 0)"), Err(CssColorError::InvalidNumber));
        assert_eq!(parse_css_color("rgb(inf, 0, 0)"), Err(CssColorError::InvalidNumber));
        assert_eq!(parse_css_color("rgb(1, 2, 3,)"), Err(CssColorError::InvalidSyntax));
    }

    #[test]
    fn parse_css_hsl_and_hsla() {
        assert_eq!(parse_css_color("hsl(0, 100%, 50%)"), Ok(Color::RED));
        assert_eq!(parse_css_color("hsl(120deg, 100%, 50%)"), Ok(Color::GREEN));
        assert_eq!(parse_css_color("hsl(240, 100%, 50%)"), Ok(Color::BLUE));
        assert_eq!(
            parse_css_color("hsla(180, 100%, 50%, 0.5)"),
            Ok(Color::from_rgba(0, 255, 255, 128))
        );
        // Modern space + slash syntax and angle units.
        assert_eq!(parse_css_color("hsl(0.5turn 100% 50%)"), Ok(Color::from_rgb(0, 255, 255)));
        assert_eq!(parse_css_color("hsl(200grad 100% 50%)"), Ok(Color::from_rgb(0, 255, 255)));
        assert_eq!(parse_css_color("hsl(-120deg 100% 50%)"), Ok(Color::BLUE));
        assert_eq!(parse_css_color("hsl(480deg 100% 50%)"), Ok(Color::GREEN));
        assert_eq!(
            parse_css_color("hsl(3.1415927rad 100% 50% / 50%)"),
            Ok(Color::from_rgba(0, 255, 255, 128))
        );

        assert!(approx_eq(parse_css_angle_deg("0.25turn").unwrap(), 90.0, 1e-4));
        assert!(approx_eq(parse_css_angle_deg("100grad").unwrap(), 90.0, 1e-4));
        assert!(approx_eq(parse_css_angle_deg("360deg").unwrap(), 0.0, 1e-4));
        assert_eq!(parse_css_angle_deg("10px"), Err(CssColorError::InvalidAngle));

        // Missing '%' on saturation/lightness rejected.
        assert_eq!(parse_css_color("hsl(120, 100, 50%)"), Err(CssColorError::InvalidUnit));
        assert_eq!(parse_css_color("hsl(120, 100%, 50)"), Err(CssColorError::InvalidUnit));
    }

    #[test]
    fn parse_css_keywords_errors_and_formatters() {
        assert_eq!(parse_css_color("transparent"), Ok(Color::TRANSPARENT));
        assert_eq!(parse_css_color("Orange"), Ok(Color::from_rgb(255, 165, 0)));
        assert_eq!(parse_css_color("AQUA"), Ok(Color::from_rgb(0, 255, 255)));
        assert_eq!(parse_css_color("grey"), Ok(Color::from_rgb(128, 128, 128)));

        assert_eq!(parse_css_color(""), Err(CssColorError::Empty));
        assert_eq!(parse_css_color("   "), Err(CssColorError::Empty));
        assert_eq!(parse_css_color("oklch(0.7 0.2 120)"), Err(CssColorError::UnsupportedFunction));
        assert_eq!(parse_css_color("rgb(0, 0, 0"), Err(CssColorError::InvalidSyntax));
        assert_eq!(parse_css_color("not-a-color"), Err(CssColorError::InvalidSyntax));

        let c = Color::from_rgba(0x1A, 0x80, 0xFF, 0x80);
        assert_eq!(format_css_hex_rgb(c), "#1A80FF");
        assert_eq!(format_css_hex_rgba(c), "#1A80FF80");
        assert_eq!(format_css_rgb(c), "rgb(26, 128, 255)");
        assert_eq!(format_css_rgba(c), "rgba(26, 128, 255, 0.502)");
        assert_eq!(parse_css_color(&format_css_hex_rgba(c)), Ok(c));
        assert_eq!(parse_css_color(&format_css_rgb(c)), Ok(c.with_alpha(255)));
        assert_eq!(parse_css_color(&format_css_rgba(c)), Ok(c));

        let hsl_str = format_css_hsl(Color::RED);
        assert_eq!(hsl_str, "hsl(0, 100%, 50%)");
        assert_eq!(parse_css_color(&hsl_str), Ok(Color::RED));
        let hsla_str = format_css_hsla(Color::from_rgba(0, 255, 0, 0));
        assert_eq!(hsla_str, "hsla(120, 100%, 50%, 0)");
        assert_eq!(parse_css_color(&hsla_str), Ok(Color::from_rgba(0, 255, 0, 0)));

        assert_eq!(parse_css_color_u32("#FF0000"), Ok(Color::RED.to_u32()));
        assert_eq!(parse_css_color_vec4("#FFFFFF"), Ok(Vec4::ONE));
    }

    // --- Presets & accessible UI theme ------------------------------------

    #[test]
    fn palette_presets_integrity_and_lookup() {
        assert!(PALETTE_PRESETS.len() >= 12);
        assert_eq!(PRESET_OKABE_ITO.len(), 8);

        for (idx, preset) in PALETTE_PRESETS.iter().enumerate() {
            assert!(!preset.is_empty());
            assert!(!preset.id.is_empty());
            assert!(!preset.name.is_empty());
            assert!(!preset.description.is_empty());
            // Unique IDs.
            for other in &PALETTE_PRESETS[idx + 1..] {
                assert_ne!(preset.id, other.id);
            }
            // Background text helper always meets AA.
            assert!(
                wcag_contrast_ratio(preset.text_on_background(), preset.background())
                    >= WCAG_AA_NORMAL - 1e-4
            );
            assert_eq!(find_preset(preset.id), Some(preset));
            assert_eq!(find_preset(&preset.name.to_uppercase()), Some(preset));
        }

        assert_eq!(find_preset("nonexistent"), None);
        assert_eq!(preset_names().count(), PALETTE_PRESETS.len());
        let dark_count = dark_ui_presets().count();
        let light_count = light_ui_presets().count();
        assert!(dark_count > 0 && light_count > 0);
        assert_eq!(dark_count + light_count, PALETTE_PRESETS.len());
    }

    #[test]
    fn accessible_theme_always_meets_wcag_aa() {
        let seeds = [
            Color::from_rgb(255, 0, 0),
            Color::from_rgb(255, 220, 40),
            Color::from_rgb(30, 144, 255),
            Color::from_rgb(16, 185, 129),
            Color::from_rgb(124, 58, 237),
            Color::from_rgb(128, 128, 128),
        ];

        for seed in seeds {
            for &dark in &[false, true] {
                for &mode in HarmonyMode::ALL {
                    let theme = build_accessible_theme(seed, dark, mode);
                    assert!(wcag_contrast_ratio(theme.on_primary, theme.primary) >= WCAG_AA_NORMAL - 1e-4);
                    assert!(wcag_contrast_ratio(theme.on_secondary, theme.secondary) >= WCAG_AA_NORMAL - 1e-4);
                    assert!(wcag_contrast_ratio(theme.on_accent, theme.accent) >= WCAG_AA_NORMAL - 1e-4);
                    assert!(wcag_contrast_ratio(theme.on_surface, theme.surface) >= WCAG_AA_NORMAL - 1e-4);
                }
            }
        }
    }

    // --- Mixing, distinct palettes, 60-30-10 & diagnostics ----------------

    #[test]
    fn mixing_and_tint_shade_tone() {
        let a = Color::from_rgb(0, 0, 0);
        let b = Color::from_rgb(200, 100, 50);
        assert_eq!(mix_srgb(a, b, 0.0), a);
        assert_eq!(mix_srgb(a, b, 1.0), b);
        assert_eq!(mix_srgb(a, b, 0.5), Color::from_rgb(100, 50, 25));

        let lin_mid = mix_linear(Color::BLACK, Color::WHITE, 0.5);
        assert!(lin_mid.r() > 180 && lin_mid.r() < 195);

        let hsl_mid = mix_hsl(Color::RED, Color::BLUE, 0.5);
        // Shortest arc from 0 to 240 goes backward through 300 (magenta).
        assert!(hue_approx_eq(Hsl::from_color(hsl_mid).h, 300.0, 1.0));

        let c = Color::from_rgba(60, 120, 200, 180);
        assert_eq!(tint(c, 0.0), c);
        assert_eq!(tint(c, 1.0), Color::WHITE.with_alpha(180));
        assert_eq!(shade(c, 1.0), Color::BLACK.with_alpha(180));
        assert_eq!(tone(c, 1.0), Color::from_rgba(128, 128, 128, 180));
    }

    #[test]
    fn golden_angle_distinct_palette_and_60_30_10() {
        assert!(generate_distinct_palette(0, 0.0, 0.7, 0.5).is_empty());
        let distinct = generate_distinct_palette(8, 25.0, 0.72, 0.52);
        assert_eq!(distinct.len(), 8);
        // Adjacent golden-angle hues stay well separated (~137.5 deg).
        for w in distinct.windows(2) {
            let dist = hue_distance(Hsl::from_color(w[0]).h, Hsl::from_color(w[1]).h);
            assert!(dist > 130.0 && dist < 145.0, "dist={dist}");
        }
        // Deterministic across repeated calls.
        assert_eq!(distinct, generate_distinct_palette(8, 25.0, 0.72, 0.52));

        assert_eq!(ColorRule603010::weights(), (0.60, 0.30, 0.10));
        for &dark in &[false, true] {
            let rule = build_60_30_10_scheme(
                Color::from_rgb(59, 130, 246),
                dark,
                HarmonyMode::SplitComplementary,
            );
            assert!(wcag_contrast_ratio(rule.on_dominant(), rule.dominant) >= WCAG_AA_NORMAL - 1e-4);
            assert!(wcag_contrast_ratio(rule.on_secondary(), rule.secondary) >= WCAG_AA_NORMAL - 1e-4);
            assert!(wcag_contrast_ratio(rule.on_accent(), rule.accent) >= WCAG_AA_NORMAL - 1e-4);
        }
    }

    #[test]
    fn harmony_analysis_and_contrast_matrix() {
        assert!(analyze_palette_harmony(&[]).is_none());
        let single = analyze_palette_harmony(&[Color::WHITE]).unwrap();
        assert_eq!(single.count, 1);
        assert_eq!(single.achromatic_count, 1);
        assert_eq!(single.max_contrast_ratio, WCAG_MIN_CONTRAST);
        assert_eq!(single.min_contrast_ratio, WCAG_MIN_CONTRAST);

        let pal = [Color::RED, Color::BLUE, Color::WHITE, Color::BLACK];
        let stats = analyze_palette_harmony(&pal).unwrap();
        assert_eq!(stats.count, 4);
        assert_eq!(stats.warm_count, 1);
        assert_eq!(stats.cool_count, 1);
        assert_eq!(stats.achromatic_count, 2);
        assert!(approx_eq(stats.max_contrast_ratio, 21.0, 1e-4));
        assert!(stats.aa_pair_count >= 2);
        assert!(stats.aaa_pair_count >= 1);

        let matrix = ContrastMatrix::from_palette(&pal);
        assert_eq!(matrix.size(), 4);
        assert_eq!(matrix.get(4, 0), None);
        assert!(approx_eq(matrix.get(0, 0).unwrap(), 1.0, 1e-6));
        assert!(approx_eq(matrix.get(2, 3).unwrap(), 21.0, 1e-4));
        assert_eq!(matrix.get(0, 2), matrix.get(2, 0));
        assert_eq!(matrix.level(2, 3, false), Some(WcagLevel::AAA));
        assert_eq!(matrix.best_pair().map(|(i, j, _)| (i, j)), Some((2, 3)));
        assert!(matrix.worst_pair().is_some());
        assert_eq!(matrix.count_pairs_at_least(WCAG_AA_NORMAL), stats.aa_pair_count);
    }

    #[test]
    fn css_modern_formatters_and_edge_cases() {
        assert_eq!(format_css_hex_shortest(Color::WHITE), "#FFF");
        assert_eq!(format_css_hex_shortest(Color::from_rgb(0x11, 0x22, 0x33)), "#123");
        assert_eq!(format_css_hex_shortest(Color::from_rgb(0x12, 0x34, 0x56)), "#123456");
        assert_eq!(
            format_css_hex_shortest(Color::from_rgba(0x11, 0x22, 0x33, 0x44)),
            "#1234"
        );
        assert_eq!(
            format_css_hex_shortest(Color::from_rgba(0x11, 0x22, 0x33, 0x45)),
            "#11223345"
        );

        let opaque = Color::from_rgb(12, 34, 56);
        assert_eq!(format_css_rgb_space(opaque), "rgb(12 34 56)");
        assert_eq!(parse_css_color(&format_css_rgb_space(opaque)), Ok(opaque));

        let semi = Color::from_rgba(255, 0, 128, 128);
        let rgb_space = format_css_rgb_space(semi);
        assert!(rgb_space.starts_with("rgb(255 0 128 / "));
        assert_eq!(parse_css_color(&rgb_space), Ok(semi));

        let hsl_space = format_css_hsl_space(Color::GREEN);
        assert_eq!(hsl_space, "hsl(120 100% 50%)");
        assert_eq!(parse_css_color(&hsl_space), Ok(Color::GREEN));
        let hsla_space = format_css_hsl_space(Color::from_rgba(0, 255, 0, 0));
        assert_eq!(hsla_space, "hsl(120 100% 50% / 0)");
        assert_eq!(parse_css_color(&hsla_space), Ok(Color::from_rgba(0, 255, 0, 0)));

        // Strict error cases & Display/Error trait impls.
        let err = parse_css_color("rgb(1 2 3 / 0.5 / 0.2)").unwrap_err();
        assert_eq!(err, CssColorError::InvalidSyntax);
        assert!(!err.to_string().is_empty());
        let _: &dyn core::error::Error = &err;

        assert_eq!(parse_css_color("rgb(1, 2, 3 / 0.5)"), Err(CssColorError::InvalidSyntax));
        assert_eq!(parse_css_color("rgb(rgb(0,0,0))"), Err(CssColorError::InvalidSyntax));
        assert_eq!(parse_css_color("hsl(+120DEG 100% 50%)"), Ok(Color::GREEN));
        assert_eq!(parse_css_color("rgb(0, 0, 255, .5)"), Ok(Color::from_rgba(0, 0, 255, 128)));
        assert_eq!(parse_css_color("rgb(255., 0, 0)"), Ok(Color::RED));
    }

    #[test]
    fn sanitize_and_edge_case_coverage() {
        let dirty = HarmonyConfig {
            analogous_spread_deg: f32::NAN,
            split_complementary_spread_deg: -500.0,
            tetradic_angle_deg: f32::INFINITY,
            mono_min_lightness: 0.9,
            mono_max_lightness: 0.1,
            mono_saturation_falloff: 5.0,
            preserve_alpha: false,
        };
        let clean = dirty.sanitized();
        assert_eq!(clean.analogous_spread_deg, DEFAULT_ANALOGOUS_SPREAD_DEG);
        assert_eq!(clean.split_complementary_spread_deg, 90.0);
        assert_eq!(clean.tetradic_angle_deg, DEFAULT_TETRADIC_ANGLE_DEG);
        assert_eq!(clean.mono_min_lightness, 0.1);
        assert_eq!(clean.mono_max_lightness, 0.9);
        assert_eq!(clean.mono_saturation_falloff, 1.0);

        // Gradient edge cases & wraparound hue interpolation.
        assert!(generate_gradient(Color::BLACK, Color::WHITE, 0).is_empty());
        assert_eq!(generate_gradient(Color::RED, Color::BLUE, 1), vec![Color::RED]);
        assert!(generate_gradient_linear(Color::BLACK, Color::WHITE, 0).is_empty());
        assert_eq!(generate_gradient_linear(Color::RED, Color::BLUE, 1), vec![Color::RED]);
        assert!(generate_gradient_hsl(Color::BLACK, Color::WHITE, 0).is_empty());
        assert_eq!(generate_gradient_hsl(Color::RED, Color::BLUE, 1), vec![Color::RED]);
        let wrap = generate_gradient_hsl(
            Hsl::rgb(350.0, 1.0, 0.5).to_color(),
            Hsl::rgb(10.0, 1.0, 0.5).to_color(),
            3,
        );
        assert!(hue_approx_eq(Hsl::from_color(wrap[1]).h, 0.0, 1.5));

        // WCAG luminance NaN & clamping safety.
        assert_eq!(wcag_contrast_ratio_luminance(f32::NAN, 1.0), 21.0);
        assert_eq!(wcag_contrast_ratio_luminance(-5.0, 5.0), 21.0);

        // Fallback when target contrast is impossible on mid-gray.
        let mid_gray = Color::from_rgb(128, 128, 128);
        let fallback = adjust_color_for_contrast(Color::from_rgba(120, 120, 120, 200), mid_gray, 21.0);
        assert_eq!(fallback.a(), 200);
        assert!(fallback.with_alpha(255) == Color::BLACK || fallback.with_alpha(255) == Color::WHITE);

        // Preset accessors.
        assert_eq!(PRESET_OKABE_ITO.primary(), Color::from_rgb(0xE6, 0x9F, 0x00));
        assert_eq!(PRESET_OKABE_ITO.secondary(), Color::from_rgb(0x56, 0xB4, 0xE9));
        assert_eq!(PRESET_OKABE_ITO.accent(), Color::from_rgb(0x00, 0x9E, 0x73));
        assert_eq!(PRESET_OKABE_ITO.get(99), None);

        // ContrastReport fields.
        let rep = evaluate_contrast(Color::BLACK, Color::WHITE);
        assert_eq!(rep.level_for(TextSize::Normal), WcagLevel::AAA);
        assert_eq!(rep.level_for(TextSize::Large), WcagLevel::AAA);
        assert!(rep.passes_ui_component());
        assert_eq!(rep.fg_luminance, 0.0);
        assert!(approx_eq(rep.bg_luminance, 1.0, 1e-6));
    }
}
