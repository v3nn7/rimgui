// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Extended color science, perceptual color spaces, color difference metrics,
//! blackbody temperature conversion, and color vision deficiency (CVD) simulation.
//!
//! This module is completely self-contained (zero external dependencies, zero
//! `unsafe`) and provides exact conversions across:
//!
//! - **sRGB** (gamma-encoded IEC 61966-2-1, `[0.0, 1.0]`) and **Linear RGB**
//!   (scene-linear, unclamped extended variant included)
//! - **HSL** and **HSV** (hue in degrees `[0.0, 360.0)`, saturation/lightness/value
//!   in `[0.0, 1.0]`)
//! - **OKLab** and **OKLCH** (Björn Ottosson's 2020 perceptual color space with
//!   hue in degrees `[0.0, 360.0)` and chroma-preserving sRGB gamut mapping)
//! - **CIE XYZ**, **CIE `L*a*b*`**, and **CIE `L*C*h°`** (CIE 1931 2° standard
//!   observer, default **D65** illuminant, optional **D50** white point)
//! - **Delta-E** color difference metrics: **CIE76** and full **CIEDE2000**
//!   (Sharma, Wu & Dalal 2005, including parametric `kL`/`kC`/`kH` weights),
//!   plus Euclidean **OKLab** distance
//! - **CMYK** subtractive color model with optional gray-component replacement
//! - **Kelvin blackbody temperature** to RGB via the Kim et al. (2002) Planckian
//!   locus spline, Tanner Helland ramp, and **McCamy (1992)** CCT estimator
//! - **CVD colorblind simulation matrices** ([`CvdKind::Protanopia`],
//!   [`CvdKind::Deuteranopia`], [`CvdKind::Tritanopia`],
//!   [`CvdKind::Achromatopsia`]) in linear light with severity scaling
//! - **WCAG 2.1** relative luminance, contrast ratio, and AA/AAA helpers
//!
//! Intermediate matrix multiplies, transfer functions, and CIEDE2000 terms
//! are computed in `f64` for tight numerical stability and sub-`1e-5` roundtrip
//! accuracy while keeping public color structs compact (`f32`, `Copy`).

use core::fmt;

// ===========================================================================
// Mathematical constants & CIE reference illuminants
// ===========================================================================

/// Exact CIE 1931 2° standard observer D65 white point derived from
/// chromaticity `(x = 0.3127, y = 0.3290)` so `sRGB(1, 1, 1)` maps cleanly to
/// `Lab(100, 0, 0)`.
pub const D65_WHITE: WhitePoint = WhitePoint {
    x: 0.950_455_927_051_671_6,
    y: 1.0,
    z: 1.089_057_750_759_878_4,
};

/// Standard CIE 1931 2° observer D50 white point (ICC profile connection space,
/// chromaticity `(x = 0.3457, y = 0.3585)`).
pub const D50_WHITE: WhitePoint = WhitePoint {
    x: 0.964_295_676_429_567_7,
    y: 1.0,
    z: 0.825_104_602_510_460_3,
};

/// Exact CIE Lab piecewise threshold `epsilon = (6 / 29)^3 = 216 / 24389`.
const LAB_EPSILON: f64 = 216.0 / 24389.0;

/// Exact CIE Lab linear slope `kappa = (29 / 3)^3 = 24389 / 27`.
const LAB_KAPPA: f64 = 24389.0 / 27.0;

/// Cube-root threshold `6 / 29` corresponding to `LAB_EPSILON^(1/3)`.
const LAB_DELTA: f64 = 6.0 / 29.0;

/// Exact sRGB -> XYZ (D65) matrix derived from IEC 61966-2-1 primaries
/// `R(0.64, 0.33)`, `G(0.30, 0.60)`, `B(0.15, 0.06)` and `D65_WHITE`.
const M_SRGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.4123907992659593, 0.357584339383878, 0.1804807884018343],
    [0.21263900587151024, 0.715168678767756, 0.07219231536073371],
    [0.019330818715591822, 0.11919477979462598, 0.9505321522496607],
];

/// Exact inverse of [`M_SRGB_TO_XYZ`]: XYZ (D65) -> linear sRGB.
const M_XYZ_TO_SRGB: [[f64; 3]; 3] = [
    [3.2409699419045226, -1.537383177570094, -0.49861076029300344],
    [-0.9692436362808796, 1.8759675015077204, 0.0415550574071756],
    [0.05563007969699363, -0.2039769588889765, 1.0569715142428784],
];

/// OKLab step 1 matrix: linear sRGB -> cone responses LMS (Ottosson 2020).
const M_SRGB_TO_OKLMS: [[f64; 3]; 3] = [
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
];

/// OKLab step 2 matrix: non-linear LMS' -> OKLab (Ottosson 2020).
const M_OKLMS_TO_OKLAB: [[f64; 3]; 3] = [
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
];

/// Exact inverse of [`M_OKLMS_TO_OKLAB`]: OKLab -> non-linear LMS'.
const M_OKLAB_TO_OKLMS: [[f64; 3]; 3] = [
    [0.9999999984505199, 0.39633779217376786, 0.2158037580607588],
    [1.0000000088817607, -0.10556134232365634, -0.0638541747717059],
    [1.000000054672411, -0.08948418209496577, -1.291485537864092],
];

/// Exact inverse of [`M_SRGB_TO_OKLMS`]: linear LMS -> linear sRGB.
const M_OKLMS_TO_SRGB: [[f64; 3]; 3] = [
    [4.076741661347994, -3.3077115904081933, 0.23096992872942784],
    [-1.2684380040921761, 2.6097574006633715, -0.34131939631021946],
    [-0.004196086541837046, -0.7034186144594494, 1.7076147009309446],
];

/// Viénot, Brettel & Mollon (1999) linear-space Protanopia simulation matrix.
const CVD_PROTANOPIA: [[f32; 3]; 3] = [
    [0.152_286, 1.052_583, -0.204_868],
    [0.114_503, 0.786_281, 0.099_216],
    [-0.003_882, -0.048_116, 1.051_998],
];

/// Viénot, Brettel & Mollon (1999) linear-space Deuteranopia simulation matrix.
const CVD_DEUTERANOPIA: [[f32; 3]; 3] = [
    [0.367_322, 0.860_646, -0.227_968],
    [0.280_085, 0.672_501, 0.047_413],
    [-0.011_820, 0.042_940, 0.968_881],
];

/// Brettel / Viénot-style linear-space Tritanopia simulation matrix.
const CVD_TRITANOPIA: [[f32; 3]; 3] = [
    [1.255_528, -0.076_749, -0.178_779],
    [-0.078_411, 0.930_809, 0.147_602],
    [0.004_733, 0.691_367, 0.303_900],
];

/// Rec. 709 / sRGB relative luminance weights used for Achromatopsia and WCAG 2.1.
const LUMA_R: f64 = 0.2126;
const LUMA_G: f64 = 0.7152;
const LUMA_B: f64 = 0.0722;

/// Linear-space Achromatopsia matrix (complete rod monochromacy).
const CVD_ACHROMATOPSIA: [[f32; 3]; 3] = [
    [0.212_6, 0.715_2, 0.072_2],
    [0.212_6, 0.715_2, 0.072_2],
    [0.212_6, 0.715_2, 0.072_2],
];

/// 3x3 identity matrix.
const MAT3_IDENTITY_F32: [[f32; 3]; 3] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

/// Precomputed `25^7` constant used in CIEDE2000 chroma weighting.
const POW25_7: f64 = 6_103_515_625.0;

// ===========================================================================
// Scalar helpers
// ===========================================================================

#[inline]
fn clamp01_f32(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

#[inline]
fn clamp01_f64(v: f64) -> f64 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn mul_mat3_f64(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn u8_to_unit_f32(v: u8) -> f32 {
    v as f32 / 255.0
}

#[inline]
fn unit_f32_to_u8(v: f32) -> u8 {
    (clamp01_f32(v) * 255.0 + 0.5) as u8
}

/// Normalizes an angle in degrees to `[0.0, 360.0)`. Returns `0.0` for NaN or
/// non-finite values.
#[inline]
pub fn normalize_hue_deg(hue: f32) -> f32 {
    if !hue.is_finite() {
        return 0.0;
    }
    let wrapped = hue.rem_euclid(360.0);
    if wrapped >= 360.0 || wrapped == -0.0 {
        0.0
    } else {
        wrapped
    }
}

/// Returns the shortest signed angular delta in degrees from `from` to `to`,
/// in the range `[-180.0, 180.0]`.
#[inline]
pub fn shortest_hue_delta_deg(from: f32, to: f32) -> f32 {
    let mut delta = normalize_hue_deg(to) - normalize_hue_deg(from);
    if delta > 180.0 {
        delta -= 360.0;
    } else if delta < -180.0 {
        delta += 360.0;
    }
    delta
}

/// Interpolates between two hue angles (in degrees) along the shortest arc on
/// the color wheel, returning a normalized hue in `[0.0, 360.0)`.
#[inline]
pub fn lerp_hue_deg(from: f32, to: f32, t: f32) -> f32 {
    normalize_hue_deg(from + shortest_hue_delta_deg(from, to) * t)
}

// ===========================================================================
// Core color types
// ===========================================================================

/// Reference white point in CIE XYZ tristimulus coordinates (`Y = 1.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhitePoint {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl WhitePoint {
    /// Creates a new reference white point from CIE XYZ tristimulus values.
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Creates a reference white point from CIE 1931 `(x, y)` chromaticity with
    /// normalized luminance `Y = 1.0`.
    #[inline]
    pub fn from_xy(x: f64, y: f64) -> Self {
        let inv_y = 1.0 / y;
        Self {
            x: x * inv_y,
            y: 1.0,
            z: (1.0 - x - y) * inv_y,
        }
    }
}

impl Default for WhitePoint {
    #[inline]
    fn default() -> Self {
        D65_WHITE
    }
}

/// Gamma-encoded sRGB color with channels nominally in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Srgb {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

impl Srgb {
    /// Pure black `(0, 0, 0)`.
    pub const BLACK: Self = Self::new(0.0, 0.0, 0.0);
    /// Pure white `(1, 1, 1)`.
    pub const WHITE: Self = Self::new(1.0, 1.0, 1.0);
    /// Primary red `(1, 0, 0)`.
    pub const RED: Self = Self::new(1.0, 0.0, 0.0);
    /// Primary green `(0, 1, 0)`.
    pub const GREEN: Self = Self::new(0.0, 1.0, 0.0);
    /// Primary blue `(0, 0, 1)`.
    pub const BLUE: Self = Self::new(0.0, 0.0, 1.0);

    /// Constructs a new sRGB color.
    #[inline]
    pub const fn new(r: f32, g: f32, b: f32) -> Self {
        Self { r, g, b }
    }

    /// Constructs an sRGB color from 8-bit integer channels.
    #[inline]
    pub fn from_u8(r: u8, g: u8, b: u8) -> Self {
        Self::new(u8_to_unit_f32(r), u8_to_unit_f32(g), u8_to_unit_f32(b))
    }

    /// Quantizes channels to 8-bit sRGB bytes (clamped and rounded to nearest).
    #[inline]
    pub fn to_u8(self) -> [u8; 3] {
        [
            unit_f32_to_u8(self.r),
            unit_f32_to_u8(self.g),
            unit_f32_to_u8(self.b),
        ]
    }

    /// Constructs an sRGB color from a packed `0x00RRGGBB` integer.
    #[inline]
    pub fn from_hex_u24(hex: u32) -> Self {
        Self::from_u8(
            ((hex >> 16) & 0xFF) as u8,
            ((hex >> 8) & 0xFF) as u8,
            (hex & 0xFF) as u8,
        )
    }

    /// Packs this sRGB color into `0x00RRGGBB`.
    #[inline]
    pub fn to_hex_u24(self) -> u32 {
        let [r, g, b] = self.to_u8();
        ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
    }

    /// Clamps each channel to `[0.0, 1.0]` (replacing NaN with `0.0`).
    #[inline]
    pub fn clamp(self) -> Self {
        Self::new(clamp01_f32(self.r), clamp01_f32(self.g), clamp01_f32(self.b))
    }

    /// Returns `true` if all channels are finite and within `[0.0, 1.0]`.
    #[inline]
    pub fn is_in_gamut(self) -> bool {
        self.is_finite()
            && (0.0..=1.0).contains(&self.r)
            && (0.0..=1.0).contains(&self.g)
            && (0.0..=1.0).contains(&self.b)
    }

    /// Returns `true` if all channels are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.r.is_finite() && self.g.is_finite() && self.b.is_finite()
    }

    /// Attaches an alpha channel to produce an [`Rgba`] color.
    #[inline]
    pub const fn with_alpha(self, a: f32) -> Rgba {
        Rgba::new(self.r, self.g, self.b, a)
    }

    /// Component-wise linear interpolation in gamma-encoded sRGB space.
    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self::new(
            lerp_f32(self.r, other.r, t),
            lerp_f32(self.g, other.g, t),
            lerp_f32(self.b, other.b, t),
        )
    }

    /// Returns the maximum absolute per-channel difference between two colors.
    #[inline]
    pub fn max_channel_diff(self, other: Self) -> f32 {
        (self.r - other.r)
            .abs()
            .max((self.g - other.g).abs())
            .max((self.b - other.b).abs())
    }

    /// Converts to linear RGB (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn to_linear(self) -> LinearRgb {
        srgb_to_linear(self)
    }

    /// Converts to WCAG 2.1 relative luminance in `[0.0, 1.0]`.
    #[inline]
    pub fn relative_luminance(self) -> f32 {
        relative_luminance(self)
    }
}

/// Gamma-encoded sRGB color with a linear alpha channel.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rgba {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Rgba {
    /// Constructs a new RGBA color.
    #[inline]
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    /// Constructs an RGBA color from an [`Srgb`] triple and alpha.
    #[inline]
    pub const fn from_srgb(rgb: Srgb, a: f32) -> Self {
        Self::new(rgb.r, rgb.g, rgb.b, a)
    }

    /// Drops the alpha channel and returns the [`Srgb`] color.
    #[inline]
    pub const fn to_srgb(self) -> Srgb {
        Srgb::new(self.r, self.g, self.b)
    }

    /// Constructs an RGBA color from 8-bit integer channels.
    #[inline]
    pub fn from_u8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self::new(
            u8_to_unit_f32(r),
            u8_to_unit_f32(g),
            u8_to_unit_f32(b),
            u8_to_unit_f32(a),
        )
    }

    /// Quantizes channels to 8-bit bytes `[r, g, b, a]`.
    #[inline]
    pub fn to_u8(self) -> [u8; 4] {
        [
            unit_f32_to_u8(self.r),
            unit_f32_to_u8(self.g),
            unit_f32_to_u8(self.b),
            unit_f32_to_u8(self.a),
        ]
    }

    /// Decodes a packed `IM_COL32` integer (`R` in bits `0..8`, `G` `8..16`,
    /// `B` `16..24`, `A` `24..32`).
    #[inline]
    pub fn from_im_col32(packed: u32) -> Self {
        Self::from_u8(
            (packed & 0xFF) as u8,
            ((packed >> 8) & 0xFF) as u8,
            ((packed >> 16) & 0xFF) as u8,
            ((packed >> 24) & 0xFF) as u8,
        )
    }

    /// Encodes to a packed `IM_COL32` integer (`R` in bits `0..8`, `G` `8..16`,
    /// `B` `16..24`, `A` `24..32`).
    #[inline]
    pub fn to_im_col32(self) -> u32 {
        let [r, g, b, a] = self.to_u8();
        (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
    }

    /// Clamps all channels to `[0.0, 1.0]`.
    #[inline]
    pub fn clamp(self) -> Self {
        Self::new(
            clamp01_f32(self.r),
            clamp01_f32(self.g),
            clamp01_f32(self.b),
            clamp01_f32(self.a),
        )
    }

    /// Premultiplies RGB channels by alpha.
    #[inline]
    pub fn premultiply(self) -> Self {
        let a = clamp01_f32(self.a);
        Self::new(self.r * a, self.g * a, self.b * a, a)
    }

    /// Unpremultiplies RGB channels by alpha. Returns transparent black if `a <= 0`.
    #[inline]
    pub fn unpremultiply(self) -> Self {
        let a = clamp01_f32(self.a);
        if a <= 1e-6 {
            Self::new(0.0, 0.0, 0.0, 0.0)
        } else {
            let inv = 1.0 / a;
            Self::new(self.r * inv, self.g * inv, self.b * inv, a)
        }
    }

    /// Porter-Duff `source-over` compositing of `self` over `dst` in linear light.
    pub fn blend_over_linear(self, dst: Self) -> Self {
        let src_a = clamp01_f32(self.a) as f64;
        let dst_a = clamp01_f32(dst.a) as f64;
        let out_a = src_a + dst_a * (1.0 - src_a);
        if out_a <= 1e-12 {
            return Self::new(0.0, 0.0, 0.0, 0.0);
        }
        let s = srgb_to_linear_f64(self.to_srgb());
        let d = srgb_to_linear_f64(dst.to_srgb());
        let inv_a = 1.0 / out_a;
        let r = (s[0] * src_a + d[0] * dst_a * (1.0 - src_a)) * inv_a;
        let g = (s[1] * src_a + d[1] * dst_a * (1.0 - src_a)) * inv_a;
        let b = (s[2] * src_a + d[2] * dst_a * (1.0 - src_a)) * inv_a;
        let out = linear_f64_to_srgb([r, g, b]);
        Self::from_srgb(out, out_a as f32)
    }
}

/// Scene-linear sRGB color (unclamped to support wide-gamut & HDR roundtrips).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LinearRgb {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

impl LinearRgb {
    /// Constructs a new linear RGB color.
    #[inline]
    pub const fn new(r: f32, g: f32, b: f32) -> Self {
        Self { r, g, b }
    }

    /// Clamps each channel to `[0.0, 1.0]`.
    #[inline]
    pub fn clamp(self) -> Self {
        Self::new(clamp01_f32(self.r), clamp01_f32(self.g), clamp01_f32(self.b))
    }

    /// Returns `true` if all channels are finite and within `[0.0, 1.0]`.
    #[inline]
    pub fn is_in_gamut(self) -> bool {
        self.is_finite()
            && (0.0..=1.0).contains(&self.r)
            && (0.0..=1.0).contains(&self.g)
            && (0.0..=1.0).contains(&self.b)
    }

    /// Returns `true` if all channels are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.r.is_finite() && self.g.is_finite() && self.b.is_finite()
    }

    /// Computes linear luminance using Rec. 709 / sRGB primaries.
    #[inline]
    pub fn luminance(self) -> f32 {
        (LUMA_R * self.r as f64 + LUMA_G * self.g as f64 + LUMA_B * self.b as f64) as f32
    }

    /// Scales all channels uniformly by `factor`.
    #[inline]
    pub fn scale(self, factor: f32) -> Self {
        Self::new(self.r * factor, self.g * factor, self.b * factor)
    }

    /// Component-wise linear interpolation.
    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self::new(
            lerp_f32(self.r, other.r, t),
            lerp_f32(self.g, other.g, t),
            lerp_f32(self.b, other.b, t),
        )
    }

    /// Returns the maximum absolute per-channel difference between two colors.
    #[inline]
    pub fn max_channel_diff(self, other: Self) -> f32 {
        (self.r - other.r)
            .abs()
            .max((self.g - other.g).abs())
            .max((self.b - other.b).abs())
    }

    /// Converts to gamma-encoded sRGB, clamping to `[0.0, 1.0]`.
    #[inline]
    pub fn to_srgb(self) -> Srgb {
        linear_to_srgb(self)
    }
}

/// Cylindrical Hue-Saturation-Lightness color (`h` in `[0, 360)`, `s`/`l` in `[0, 1]`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Hsl {
    pub h: f32,
    pub s: f32,
    pub l: f32,
}

impl Hsl {
    /// Constructs a new HSL color with normalized hue.
    #[inline]
    pub fn new(h: f32, s: f32, l: f32) -> Self {
        Self {
            h: normalize_hue_deg(h),
            s,
            l,
        }
    }

    /// Normalizes hue to `[0, 360)` and clamps saturation/lightness to `[0, 1]`.
    #[inline]
    pub fn clamp(self) -> Self {
        Self {
            h: normalize_hue_deg(self.h),
            s: clamp01_f32(self.s),
            l: clamp01_f32(self.l),
        }
    }

    /// Interpolates between two HSL colors along the shortest hue arc.
    #[inline]
    pub fn lerp_shortest(self, other: Self, t: f32) -> Self {
        Self {
            h: lerp_hue_deg(self.h, other.h, t),
            s: lerp_f32(self.s, other.s, t),
            l: lerp_f32(self.l, other.l, t),
        }
    }
}

/// Cylindrical Hue-Saturation-Value color (`h` in `[0, 360)`, `s`/`v` in `[0, 1]`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Hsv {
    pub h: f32,
    pub s: f32,
    pub v: f32,
}

impl Hsv {
    /// Constructs a new HSV color with normalized hue.
    #[inline]
    pub fn new(h: f32, s: f32, v: f32) -> Self {
        Self {
            h: normalize_hue_deg(h),
            s,
            v,
        }
    }

    /// Normalizes hue to `[0, 360)` and clamps saturation/value to `[0, 1]`.
    #[inline]
    pub fn clamp(self) -> Self {
        Self {
            h: normalize_hue_deg(self.h),
            s: clamp01_f32(self.s),
            v: clamp01_f32(self.v),
        }
    }

    /// Interpolates between two HSV colors along the shortest hue arc.
    #[inline]
    pub fn lerp_shortest(self, other: Self, t: f32) -> Self {
        Self {
            h: lerp_hue_deg(self.h, other.h, t),
            s: lerp_f32(self.s, other.s, t),
            v: lerp_f32(self.v, other.v, t),
        }
    }
}

/// Björn Ottosson's perceptual OKLab color (`l` in `[0, 1]`, `a`/`b` approx `[-0.4, 0.4]`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Oklab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

impl Oklab {
    /// Constructs a new OKLab color.
    #[inline]
    pub const fn new(l: f32, a: f32, b: f32) -> Self {
        Self { l, a, b }
    }

    /// Euclidean perceptual distance in OKLab space.
    #[inline]
    pub fn distance(self, other: Self) -> f32 {
        let dl = (self.l - other.l) as f64;
        let da = (self.a - other.a) as f64;
        let db = (self.b - other.b) as f64;
        (dl * dl + da * da + db * db).sqrt() as f32
    }

    /// Chroma magnitude `sqrt(a^2 + b^2)`.
    #[inline]
    pub fn chroma(self) -> f32 {
        (self.a as f64).hypot(self.b as f64) as f32
    }

    /// Linearly interpolates between two OKLab colors.
    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self::new(
            lerp_f32(self.l, other.l, t),
            lerp_f32(self.a, other.a, t),
            lerp_f32(self.b, other.b, t),
        )
    }
}

/// Polar form of OKLab (`l` in `[0, 1]`, `c >= 0`, `h` in `[0, 360)` degrees).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Oklch {
    pub l: f32,
    pub c: f32,
    pub h: f32,
}

impl Oklch {
    /// Constructs a new OKLCH color with normalized hue and non-negative chroma.
    #[inline]
    pub fn new(l: f32, c: f32, h: f32) -> Self {
        Self {
            l,
            c: if c.is_nan() { 0.0 } else { c.max(0.0) },
            h: normalize_hue_deg(h),
        }
    }

    /// Interpolates between two OKLCH colors along the shortest hue arc.
    /// When either endpoint is nearly achromatic, its hue is inherited from
    /// the chromatic endpoint to avoid arbitrary hue rotation through gray.
    #[inline]
    pub fn lerp_shortest(self, other: Self, t: f32) -> Self {
        const ACHROMATIC_EPS: f32 = 1e-4;
        let h = if self.c < ACHROMATIC_EPS {
            other.h
        } else if other.c < ACHROMATIC_EPS {
            self.h
        } else {
            lerp_hue_deg(self.h, other.h, t)
        };
        Self::new(
            lerp_f32(self.l, other.l, t),
            lerp_f32(self.c, other.c, t),
            h,
        )
    }

    /// Returns `true` if this OKLCH color converts inside the `[0, 1]` sRGB gamut.
    #[inline]
    pub fn is_in_srgb_gamut(self) -> bool {
        oklab_to_linear(oklch_to_oklab(self)).is_in_gamut()
    }

    /// Converts to sRGB using chroma-preserving gamut mapping if outside `[0, 1]`.
    #[inline]
    pub fn to_srgb_gamut_mapped(self) -> Srgb {
        oklch_to_srgb_gamut_mapped(self)
    }
}

/// CIE 1931 XYZ tristimulus color (D65 2° standard observer, `Y = 1.0` diffuse white).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Xyz {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Xyz {
    /// Constructs a new CIE XYZ tristimulus color.
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Returns CIE 1931 `(x, y)` chromaticity coordinates, or `None` for black.
    #[inline]
    pub fn xy_chromaticity(self) -> Option<(f32, f32)> {
        let sum = self.x as f64 + self.y as f64 + self.z as f64;
        if sum.abs() < 1e-12 || !sum.is_finite() {
            None
        } else {
            Some(((self.x as f64 / sum) as f32, (self.y as f64 / sum) as f32))
        }
    }

    /// Constructs CIE XYZ from chromaticity `(x, y)` and luminance `Y`.
    #[inline]
    pub fn from_xyy(x: f32, y: f32, big_y: f32) -> Self {
        let y64 = y as f64;
        if y64.abs() < 1e-12 {
            return Self::new(0.0, 0.0, 0.0);
        }
        let scale = big_y as f64 / y64;
        let x64 = x as f64;
        Self::new(
            (x64 * scale) as f32,
            big_y,
            ((1.0 - x64 - y64) * scale) as f32,
        )
    }
}

/// CIE `L*a*b*` perceptual color (D65 2° observer by default; `l` in `[0, 100]`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Lab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

impl Lab {
    /// Constructs a new CIE `L*a*b*` color.
    #[inline]
    pub const fn new(l: f32, a: f32, b: f32) -> Self {
        Self { l, a, b }
    }

    /// Metric chroma `C* = sqrt(a*^2 + b*^2)`.
    #[inline]
    pub fn chroma(self) -> f32 {
        (self.a as f64).hypot(self.b as f64) as f32
    }

    /// Metric hue angle `h°` in `[0.0, 360.0)`.
    #[inline]
    pub fn hue_deg(self) -> f32 {
        if self.a == 0.0 && self.b == 0.0 {
            0.0
        } else {
            normalize_hue_deg((self.b as f64).atan2(self.a as f64).to_degrees() as f32)
        }
    }

    /// Linearly interpolates between two CIE `L*a*b*` colors.
    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self::new(
            lerp_f32(self.l, other.l, t),
            lerp_f32(self.a, other.a, t),
            lerp_f32(self.b, other.b, t),
        )
    }
}

/// Cylindrical CIE `L*C*h°` color (polar representation of CIE `L*a*b*`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Lch {
    pub l: f32,
    pub c: f32,
    pub h: f32,
}

impl Lch {
    /// Constructs a new CIE `L*C*h°` color with normalized hue.
    #[inline]
    pub fn new(l: f32, c: f32, h: f32) -> Self {
        Self {
            l,
            c: if c.is_nan() { 0.0 } else { c.max(0.0) },
            h: normalize_hue_deg(h),
        }
    }

    /// Interpolates between two CIE `L*C*h°` colors along the shortest hue arc.
    #[inline]
    pub fn lerp_shortest(self, other: Self, t: f32) -> Self {
        const ACHROMATIC_EPS: f32 = 1e-4;
        let h = if self.c < ACHROMATIC_EPS {
            other.h
        } else if other.c < ACHROMATIC_EPS {
            self.h
        } else {
            lerp_hue_deg(self.h, other.h, t)
        };
        Self::new(
            lerp_f32(self.l, other.l, t),
            lerp_f32(self.c, other.c, t),
            h,
        )
    }
}

/// Subtractive Cyan-Magenta-Yellow-Key(Black) color with channels in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Cmyk {
    pub c: f32,
    pub m: f32,
    pub y: f32,
    pub k: f32,
}

impl Cmyk {
    /// Constructs a new CMYK color.
    #[inline]
    pub const fn new(c: f32, m: f32, y: f32, k: f32) -> Self {
        Self { c, m, y, k }
    }

    /// Clamps each ink channel to `[0.0, 1.0]`.
    #[inline]
    pub fn clamp(self) -> Self {
        Self::new(
            clamp01_f32(self.c),
            clamp01_f32(self.m),
            clamp01_f32(self.y),
            clamp01_f32(self.k),
        )
    }

    /// Returns total ink coverage `C + M + Y + K` (in `[0.0, 4.0]`).
    #[inline]
    pub fn total_ink_coverage(self) -> f32 {
        self.c + self.m + self.y + self.k
    }
}

/// Types of color vision deficiency supported by the simulation matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CvdKind {
    /// Missing or non-functional L-cones (red-blind).
    Protanopia,
    /// Missing or non-functional M-cones (green-blind).
    Deuteranopia,
    /// Missing or non-functional S-cones (blue-yellow blind).
    Tritanopia,
    /// Complete absence of cone color discrimination (monochromacy).
    Achromatopsia,
}

impl CvdKind {
    /// All supported CVD simulation types in canonical order.
    pub const ALL: [Self; 4] = [
        Self::Protanopia,
        Self::Deuteranopia,
        Self::Tritanopia,
        Self::Achromatopsia,
    ];

    /// Short display label for UI selectors.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Protanopia => "Protanopia",
            Self::Deuteranopia => "Deuteranopia",
            Self::Tritanopia => "Tritanopia",
            Self::Achromatopsia => "Achromatopsia",
        }
    }

    /// Concise physiological description suitable for tooltips.
    #[inline]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Protanopia => "Red-blind (L-cone deficiency)",
            Self::Deuteranopia => "Green-blind (M-cone deficiency)",
            Self::Tritanopia => "Blue-yellow blind (S-cone deficiency)",
            Self::Achromatopsia => "Total color blindness (luminance only)",
        }
    }
}

impl fmt::Display for CvdKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ===========================================================================
// 1. sRGB <-> Linear RGB (IEC 61966-2-1)
// ===========================================================================

#[inline]
fn srgb_to_linear_f64_channel(c: f64) -> f64 {
    let abs = c.abs();
    let lin = if abs <= 0.04045 {
        abs / 12.92
    } else {
        ((abs + 0.055) / 1.055).powf(2.4)
    };
    lin.copysign(c)
}

#[inline]
fn linear_to_srgb_f64_channel(c: f64) -> f64 {
    let abs = c.abs();
    let enc = if abs <= 0.0031308 {
        abs * 12.92
    } else {
        1.055 * abs.powf(1.0 / 2.4) - 0.055
    };
    enc.copysign(c)
}

#[inline]
fn srgb_to_linear_f64(c: Srgb) -> [f64; 3] {
    [
        srgb_to_linear_f64_channel(c.r as f64),
        srgb_to_linear_f64_channel(c.g as f64),
        srgb_to_linear_f64_channel(c.b as f64),
    ]
}

#[inline]
fn linear_f64_to_srgb(v: [f64; 3]) -> Srgb {
    Srgb::new(
        clamp01_f64(linear_to_srgb_f64_channel(v[0])) as f32,
        clamp01_f64(linear_to_srgb_f64_channel(v[1])) as f32,
        clamp01_f64(linear_to_srgb_f64_channel(v[2])) as f32,
    )
}

#[inline]
fn linear_f64_to_srgb_unclamped(v: [f64; 3]) -> Srgb {
    Srgb::new(
        linear_to_srgb_f64_channel(v[0]) as f32,
        linear_to_srgb_f64_channel(v[1]) as f32,
        linear_to_srgb_f64_channel(v[2]) as f32,
    )
}

/// Converts a single gamma-encoded sRGB channel (clamped to `[0.0, 1.0]`) to
/// scene-linear light using the exact IEC 61966-2-1 transfer function.
#[inline]
pub fn srgb_channel_to_linear(c: f32) -> f32 {
    srgb_to_linear_f64_channel(clamp01_f32(c) as f64) as f32
}

/// Converts a single scene-linear channel (clamped to `[0.0, 1.0]`) to
/// gamma-encoded sRGB using the exact IEC 61966-2-1 transfer function.
#[inline]
pub fn linear_channel_to_srgb(c: f32) -> f32 {
    linear_to_srgb_f64_channel(clamp01_f32(c) as f64) as f32
}

/// Sign-preserving extended sRGB -> linear transfer (handles values outside `[0, 1]`).
#[inline]
pub fn srgb_channel_to_linear_unclamped(c: f32) -> f32 {
    if !c.is_finite() {
        return 0.0;
    }
    srgb_to_linear_f64_channel(c as f64) as f32
}

/// Sign-preserving extended linear -> sRGB transfer (handles values outside `[0, 1]`).
#[inline]
pub fn linear_channel_to_srgb_unclamped(c: f32) -> f32 {
    if !c.is_finite() {
        return 0.0;
    }
    linear_to_srgb_f64_channel(c as f64) as f32
}

/// Converts a gamma-encoded [`Srgb`] color (clamped to `[0, 1]`) to [`LinearRgb`].
#[inline]
pub fn srgb_to_linear(c: Srgb) -> LinearRgb {
    LinearRgb::new(
        srgb_channel_to_linear(c.r),
        srgb_channel_to_linear(c.g),
        srgb_channel_to_linear(c.b),
    )
}

/// Converts a [`LinearRgb`] color (clamped to `[0, 1]`) to gamma-encoded [`Srgb`].
#[inline]
pub fn linear_to_srgb(c: LinearRgb) -> Srgb {
    Srgb::new(
        linear_channel_to_srgb(c.r),
        linear_channel_to_srgb(c.g),
        linear_channel_to_srgb(c.b),
    )
}

/// Converts an extended [`Srgb`] color to [`LinearRgb`] without clamping.
#[inline]
pub fn srgb_to_linear_unclamped(c: Srgb) -> LinearRgb {
    LinearRgb::new(
        srgb_channel_to_linear_unclamped(c.r),
        srgb_channel_to_linear_unclamped(c.g),
        srgb_channel_to_linear_unclamped(c.b),
    )
}

/// Converts an extended [`LinearRgb`] color to [`Srgb`] without clamping.
#[inline]
pub fn linear_to_srgb_unclamped(c: LinearRgb) -> Srgb {
    Srgb::new(
        linear_channel_to_srgb_unclamped(c.r),
        linear_channel_to_srgb_unclamped(c.g),
        linear_channel_to_srgb_unclamped(c.b),
    )
}

// ===========================================================================
// 2. sRGB <-> HSL <-> HSV
// ===========================================================================

/// Converts a gamma-encoded [`Srgb`] color to [`Hsl`].
/// Achromatic colors (`max == min`) return `h = 0.0, s = 0.0`.
pub fn srgb_to_hsl(c: Srgb) -> Hsl {
    let r = clamp01_f32(c.r) as f64;
    let g = clamp01_f32(c.g) as f64;
    let b = clamp01_f32(c.b) as f64;

    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let l = 0.5 * (max + min);

    if delta <= 1e-12 {
        return Hsl::new(0.0, 0.0, l as f32);
    }

    let denom = 1.0 - (2.0 * l - 1.0).abs();
    let s = if denom <= 1e-12 {
        0.0
    } else {
        (delta / denom).clamp(0.0, 1.0)
    };

    let h = if (max - r).abs() <= 1e-12 {
        60.0 * (((g - b) / delta).rem_euclid(6.0))
    } else if (max - g).abs() <= 1e-12 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };

    Hsl::new(h as f32, s as f32, l as f32)
}

/// Converts an [`Hsl`] color to gamma-encoded [`Srgb`].
pub fn hsl_to_srgb(c: Hsl) -> Srgb {
    let h = normalize_hue_deg(c.h) as f64;
    let s = clamp01_f32(c.s) as f64;
    let l = clamp01_f32(c.l) as f64;

    if s <= 1e-12 {
        let g = l as f32;
        return Srgb::new(g, g, g);
    }

    let chroma = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let h_prime = h / 60.0;
    let x = chroma * (1.0 - (h_prime.rem_euclid(2.0) - 1.0).abs());
    let (r1, g1, b1) = match h_prime.floor() as i32 {
        0 => (chroma, x, 0.0),
        1 => (x, chroma, 0.0),
        2 => (0.0, chroma, x),
        3 => (0.0, x, chroma),
        4 => (x, 0.0, chroma),
        _ => (chroma, 0.0, x),
    };
    let m = l - 0.5 * chroma;
    Srgb::new((r1 + m) as f32, (g1 + m) as f32, (b1 + m) as f32).clamp()
}

/// Converts a gamma-encoded [`Srgb`] color to [`Hsv`].
/// Achromatic colors (`max == min`) return `h = 0.0, s = 0.0`.
pub fn srgb_to_hsv(c: Srgb) -> Hsv {
    let r = clamp01_f32(c.r) as f64;
    let g = clamp01_f32(c.g) as f64;
    let b = clamp01_f32(c.b) as f64;

    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;

    if delta <= 1e-12 {
        return Hsv::new(0.0, 0.0, max as f32);
    }

    let s = if max <= 1e-12 { 0.0 } else { delta / max };
    let h = if (max - r).abs() <= 1e-12 {
        60.0 * (((g - b) / delta).rem_euclid(6.0))
    } else if (max - g).abs() <= 1e-12 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };

    Hsv::new(h as f32, s as f32, max as f32)
}

/// Converts an [`Hsv`] color to gamma-encoded [`Srgb`].
pub fn hsv_to_srgb(c: Hsv) -> Srgb {
    let h = normalize_hue_deg(c.h) as f64;
    let s = clamp01_f32(c.s) as f64;
    let v = clamp01_f32(c.v) as f64;

    if s <= 1e-12 {
        let g = v as f32;
        return Srgb::new(g, g, g);
    }

    let chroma = v * s;
    let h_prime = h / 60.0;
    let x = chroma * (1.0 - (h_prime.rem_euclid(2.0) - 1.0).abs());
    let (r1, g1, b1) = match h_prime.floor() as i32 {
        0 => (chroma, x, 0.0),
        1 => (x, chroma, 0.0),
        2 => (0.0, chroma, x),
        3 => (0.0, x, chroma),
        4 => (x, 0.0, chroma),
        _ => (chroma, 0.0, x),
    };
    let m = v - chroma;
    Srgb::new((r1 + m) as f32, (g1 + m) as f32, (b1 + m) as f32).clamp()
}

/// Converts directly from [`Hsl`] to [`Hsv`] without passing through sRGB.
#[inline]
pub fn hsl_to_hsv(c: Hsl) -> Hsv {
    let h = normalize_hue_deg(c.h);
    let s_l = clamp01_f32(c.s) as f64;
    let l = clamp01_f32(c.l) as f64;

    let v = l + s_l * l.min(1.0 - l);
    let s_v = if v <= 1e-12 {
        0.0
    } else {
        2.0 * (1.0 - l / v)
    };
    Hsv::new(h, s_v as f32, v as f32)
}

/// Converts directly from [`Hsv`] to [`Hsl`] without passing through sRGB.
#[inline]
pub fn hsv_to_hsl(c: Hsv) -> Hsl {
    let h = normalize_hue_deg(c.h);
    let s_v = clamp01_f32(c.s) as f64;
    let v = clamp01_f32(c.v) as f64;

    let l = v * (1.0 - 0.5 * s_v);
    let denom = l.min(1.0 - l);
    let s_l = if denom <= 1e-12 {
        0.0
    } else {
        (v - l) / denom
    };
    Hsl::new(h, s_l as f32, l as f32)
}

// ===========================================================================
// 3. Linear RGB / sRGB <-> OKLab <-> OKLCH
// ===========================================================================

/// Converts a [`LinearRgb`] color to Björn Ottosson's [`Oklab`].
#[inline]
pub fn linear_to_oklab(c: LinearRgb) -> Oklab {
    let lms = mul_mat3_f64(M_SRGB_TO_OKLMS, [c.r as f64, c.g as f64, c.b as f64]);
    let lms_cbrt = [lms[0].cbrt(), lms[1].cbrt(), lms[2].cbrt()];
    let lab = mul_mat3_f64(M_OKLMS_TO_OKLAB, lms_cbrt);
    Oklab::new(lab[0] as f32, lab[1] as f32, lab[2] as f32)
}

/// Converts an [`Oklab`] color to scene-linear [`LinearRgb`] (unclamped).
#[inline]
pub fn oklab_to_linear(c: Oklab) -> LinearRgb {
    let lms_cbrt = mul_mat3_f64(M_OKLAB_TO_OKLMS, [c.l as f64, c.a as f64, c.b as f64]);
    let lms = [
        lms_cbrt[0] * lms_cbrt[0] * lms_cbrt[0],
        lms_cbrt[1] * lms_cbrt[1] * lms_cbrt[1],
        lms_cbrt[2] * lms_cbrt[2] * lms_cbrt[2],
    ];
    let rgb = mul_mat3_f64(M_OKLMS_TO_SRGB, lms);
    LinearRgb::new(rgb[0] as f32, rgb[1] as f32, rgb[2] as f32)
}

/// Converts a gamma-encoded [`Srgb`] color to [`Oklab`].
#[inline]
pub fn srgb_to_oklab(c: Srgb) -> Oklab {
    let lin = srgb_to_linear_f64(c);
    let lms = mul_mat3_f64(M_SRGB_TO_OKLMS, lin);
    let lms_cbrt = [lms[0].cbrt(), lms[1].cbrt(), lms[2].cbrt()];
    let lab = mul_mat3_f64(M_OKLMS_TO_OKLAB, lms_cbrt);
    Oklab::new(lab[0] as f32, lab[1] as f32, lab[2] as f32)
}

/// Converts an [`Oklab`] color to gamma-encoded [`Srgb`], clamping to `[0, 1]`.
#[inline]
pub fn oklab_to_srgb(c: Oklab) -> Srgb {
    let lin = oklab_to_linear(c);
    linear_f64_to_srgb([lin.r as f64, lin.g as f64, lin.b as f64])
}

/// Converts an [`Oklab`] color to extended [`Srgb`] without clamping.
#[inline]
pub fn oklab_to_srgb_unclamped(c: Oklab) -> Srgb {
    let lin = oklab_to_linear(c);
    linear_f64_to_srgb_unclamped([lin.r as f64, lin.g as f64, lin.b as f64])
}

/// Converts [`Oklab`] to its polar form [`Oklch`].
#[inline]
pub fn oklab_to_oklch(c: Oklab) -> Oklch {
    let a = c.a as f64;
    let b = c.b as f64;
    let chroma = a.hypot(b);
    let hue = if chroma <= 1e-7 {
        0.0
    } else {
        b.atan2(a).to_degrees() as f32
    };
    Oklch::new(c.l, chroma as f32, hue)
}

/// Converts polar [`Oklch`] back to Cartesian [`Oklab`].
#[inline]
pub fn oklch_to_oklab(c: Oklch) -> Oklab {
    let chroma = c.c.max(0.0) as f64;
    let rad = (normalize_hue_deg(c.h) as f64).to_radians();
    let (sin_h, cos_h) = rad.sin_cos();
    Oklab::new(c.l, (chroma * cos_h) as f32, (chroma * sin_h) as f32)
}

/// Converts a gamma-encoded [`Srgb`] color to [`Oklch`].
#[inline]
pub fn srgb_to_oklch(c: Srgb) -> Oklch {
    oklab_to_oklch(srgb_to_oklab(c))
}

/// Converts an [`Oklch`] color to gamma-encoded [`Srgb`] (channel-clamped).
#[inline]
pub fn oklch_to_srgb(c: Oklch) -> Srgb {
    oklab_to_srgb(oklch_to_oklab(c))
}

/// Maps an [`Oklch`] color into the `[0, 1]` sRGB gamut via binary search on
/// chroma, preserving perceptual lightness `L` and hue `H`.
pub fn oklch_to_srgb_gamut_mapped(c: Oklch) -> Srgb {
    if c.l <= 0.0 {
        return Srgb::BLACK;
    }
    if c.l >= 1.0 {
        return Srgb::WHITE;
    }

    let direct = oklch_to_oklab(c);
    let direct_lin = oklab_to_linear(direct);
    if direct_lin.is_in_gamut() {
        return linear_to_srgb(direct_lin);
    }

    let mut lo = 0.0_f32;
    let mut hi = c.c.max(0.0);
    let hue = normalize_hue_deg(c.h);
    let mut best = oklab_to_linear(Oklab::new(c.l, 0.0, 0.0));

    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        let candidate = oklab_to_linear(oklch_to_oklab(Oklch::new(c.l, mid, hue)));
        if candidate.is_in_gamut() {
            lo = mid;
            best = candidate;
        } else {
            hi = mid;
        }
    }

    linear_to_srgb(best).clamp()
}

/// Perceptually mixes two sRGB colors in OKLab space.
#[inline]
pub fn mix_oklab(a: Srgb, b: Srgb, t: f32) -> Srgb {
    oklab_to_srgb(srgb_to_oklab(a).lerp(srgb_to_oklab(b), t))
}

/// Perceptually mixes two sRGB colors in OKLCH space along the shortest hue arc,
/// with chroma-preserving gamut mapping into sRGB.
#[inline]
pub fn mix_oklch(a: Srgb, b: Srgb, t: f32) -> Srgb {
    oklch_to_srgb_gamut_mapped(srgb_to_oklch(a).lerp_shortest(srgb_to_oklch(b), t))
}

// ===========================================================================
// 4. Linear RGB / sRGB <-> CIE XYZ <-> CIE Lab <-> CIE Lch
// ===========================================================================

/// Converts scene-linear sRGB to CIE 1931 XYZ (D65 2° standard observer).
#[inline]
pub fn linear_to_xyz(c: LinearRgb) -> Xyz {
    let xyz = mul_mat3_f64(M_SRGB_TO_XYZ, [c.r as f64, c.g as f64, c.b as f64]);
    Xyz::new(xyz[0] as f32, xyz[1] as f32, xyz[2] as f32)
}

/// Converts CIE 1931 XYZ (D65 2° standard observer) to scene-linear sRGB (unclamped).
#[inline]
pub fn xyz_to_linear(c: Xyz) -> LinearRgb {
    let rgb = mul_mat3_f64(M_XYZ_TO_SRGB, [c.x as f64, c.y as f64, c.z as f64]);
    LinearRgb::new(rgb[0] as f32, rgb[1] as f32, rgb[2] as f32)
}

/// Converts gamma-encoded [`Srgb`] to CIE 1931 [`Xyz`] (D65).
#[inline]
pub fn srgb_to_xyz(c: Srgb) -> Xyz {
    let lin = srgb_to_linear_f64(c);
    let xyz = mul_mat3_f64(M_SRGB_TO_XYZ, lin);
    Xyz::new(xyz[0] as f32, xyz[1] as f32, xyz[2] as f32)
}

/// Converts CIE 1931 [`Xyz`] (D65) to gamma-encoded [`Srgb`] (clamped to `[0, 1]`).
#[inline]
pub fn xyz_to_srgb(c: Xyz) -> Srgb {
    let rgb = mul_mat3_f64(M_XYZ_TO_SRGB, [c.x as f64, c.y as f64, c.z as f64]);
    linear_f64_to_srgb(rgb)
}

/// Converts CIE 1931 [`Xyz`] (D65) to extended [`Srgb`] without clamping.
#[inline]
pub fn xyz_to_srgb_unclamped(c: Xyz) -> Srgb {
    let rgb = mul_mat3_f64(M_XYZ_TO_SRGB, [c.x as f64, c.y as f64, c.z as f64]);
    linear_f64_to_srgb_unclamped(rgb)
}

#[inline]
fn lab_f(t: f64) -> f64 {
    if t > LAB_EPSILON {
        t.cbrt()
    } else {
        (LAB_KAPPA * t + 16.0) / 116.0
    }
}

#[inline]
fn lab_f_inv(t: f64) -> f64 {
    if t > LAB_DELTA {
        t * t * t
    } else {
        (116.0 * t - 16.0) / LAB_KAPPA
    }
}

/// Converts CIE 1931 [`Xyz`] to CIE `L*a*b*` relative to the given [`WhitePoint`].
#[inline]
pub fn xyz_to_lab_with_white(c: Xyz, white: WhitePoint) -> Lab {
    let fx = lab_f(c.x as f64 / white.x);
    let fy = lab_f(c.y as f64 / white.y);
    let fz = lab_f(c.z as f64 / white.z);
    let l = 116.0 * fy - 16.0;
    let a = 500.0 * (fx - fy);
    let b = 200.0 * (fy - fz);
    Lab::new(l as f32, a as f32, b as f32)
}

/// Converts CIE `L*a*b*` to CIE 1931 [`Xyz`] relative to the given [`WhitePoint`].
#[inline]
pub fn lab_to_xyz_with_white(c: Lab, white: WhitePoint) -> Xyz {
    let fy = (c.l as f64 + 16.0) / 116.0;
    let fx = c.a as f64 / 500.0 + fy;
    let fz = fy - c.b as f64 / 200.0;
    Xyz::new(
        (lab_f_inv(fx) * white.x) as f32,
        (lab_f_inv(fy) * white.y) as f32,
        (lab_f_inv(fz) * white.z) as f32,
    )
}

/// Converts CIE 1931 [`Xyz`] to CIE `L*a*b*` under the D65 illuminant.
#[inline]
pub fn xyz_to_lab(c: Xyz) -> Lab {
    xyz_to_lab_with_white(c, D65_WHITE)
}

/// Converts CIE `L*a*b*` (D65) to CIE 1931 [`Xyz`].
#[inline]
pub fn lab_to_xyz(c: Lab) -> Xyz {
    lab_to_xyz_with_white(c, D65_WHITE)
}

/// Converts gamma-encoded [`Srgb`] directly to CIE `L*a*b*` (D65).
#[inline]
pub fn srgb_to_lab(c: Srgb) -> Lab {
    xyz_to_lab(srgb_to_xyz(c))
}

/// Converts CIE `L*a*b*` (D65) to gamma-encoded [`Srgb`] (clamped to `[0, 1]`).
#[inline]
pub fn lab_to_srgb(c: Lab) -> Srgb {
    xyz_to_srgb(lab_to_xyz(c))
}

/// Converts CIE `L*a*b*` (D65) to extended [`Srgb`] without clamping.
#[inline]
pub fn lab_to_srgb_unclamped(c: Lab) -> Srgb {
    xyz_to_srgb_unclamped(lab_to_xyz(c))
}

/// Converts CIE `L*a*b*` to cylindrical CIE `L*C*h°`.
#[inline]
pub fn lab_to_lch(c: Lab) -> Lch {
    let a = c.a as f64;
    let b = c.b as f64;
    let chroma = a.hypot(b);
    let hue = if chroma <= 1e-7 {
        0.0
    } else {
        b.atan2(a).to_degrees() as f32
    };
    Lch::new(c.l, chroma as f32, hue)
}

/// Converts cylindrical CIE `L*C*h°` back to CIE `L*a*b*`.
#[inline]
pub fn lch_to_lab(c: Lch) -> Lab {
    let chroma = c.c.max(0.0) as f64;
    let rad = (normalize_hue_deg(c.h) as f64).to_radians();
    let (sin_h, cos_h) = rad.sin_cos();
    Lab::new(c.l, (chroma * cos_h) as f32, (chroma * sin_h) as f32)
}

/// Converts gamma-encoded [`Srgb`] to CIE `L*C*h°` (D65).
#[inline]
pub fn srgb_to_lch(c: Srgb) -> Lch {
    lab_to_lch(srgb_to_lab(c))
}

/// Converts CIE `L*C*h°` (D65) to gamma-encoded [`Srgb`] (clamped to `[0, 1]`).
#[inline]
pub fn lch_to_srgb(c: Lch) -> Srgb {
    lab_to_srgb(lch_to_lab(c))
}

// ===========================================================================
// 5. Color difference metrics: Delta-E (CIE76, CIEDE2000, OKLab)
// ===========================================================================

/// Computes the classic CIE76 color difference `Delta E*ab` (Euclidean distance
/// in CIE `L*a*b*`).
#[inline]
pub fn delta_e_cie76(a: Lab, b: Lab) -> f32 {
    let dl = (a.l - b.l) as f64;
    let da = (a.a - b.a) as f64;
    let db = (a.b - b.b) as f64;
    (dl * dl + da * da + db * db).sqrt() as f32
}

/// Convenience wrapper computing CIE76 `Delta E*ab` between two sRGB colors.
#[inline]
pub fn delta_e_cie76_srgb(a: Srgb, b: Srgb) -> f32 {
    delta_e_cie76(srgb_to_lab(a), srgb_to_lab(b))
}

/// Computes the exact CIEDE2000 color difference in `f64` precision with
/// configurable parametric weights `(k_l, k_c, k_h)` following Sharma, Wu &
/// Dalal (2005). Standard graphic arts weights are `(1.0, 1.0, 1.0)`.
pub fn delta_e_ciede2000_f64(
    a: (f64, f64, f64),
    b: (f64, f64, f64),
    k_l: f64,
    k_c: f64,
    k_h: f64,
) -> f64 {
    let (l1, a1, b1) = a;
    let (l2, a2, b2) = b;

    let c1 = a1.hypot(b1);
    let c2 = a2.hypot(b2);
    let c_bar = 0.5 * (c1 + c2);
    let c_bar7 = c_bar.powi(7);
    let g = 0.5 * (1.0 - (c_bar7 / (c_bar7 + POW25_7)).sqrt());

    let a1_p = (1.0 + g) * a1;
    let a2_p = (1.0 + g) * a2;
    let c1_p = a1_p.hypot(b1);
    let c2_p = a2_p.hypot(b2);

    let h1_p = if a1_p == 0.0 && b1 == 0.0 {
        0.0
    } else {
        b1.atan2(a1_p).to_degrees().rem_euclid(360.0)
    };
    let h2_p = if a2_p == 0.0 && b2 == 0.0 {
        0.0
    } else {
        b2.atan2(a2_p).to_degrees().rem_euclid(360.0)
    };

    let delta_l_p = l2 - l1;
    let delta_c_p = c2_p - c1_p;

    let c_prod = c1_p * c2_p;
    let delta_h_deg = if c_prod == 0.0 {
        0.0
    } else {
        let diff = h2_p - h1_p;
        if diff.abs() <= 180.0 {
            diff
        } else if diff > 180.0 {
            diff - 360.0
        } else {
            diff + 360.0
        }
    };
    let delta_h_p = 2.0 * c_prod.sqrt() * (0.5 * delta_h_deg).to_radians().sin();

    let l_bar_p = 0.5 * (l1 + l2);
    let c_bar_p = 0.5 * (c1_p + c2_p);
    let h_bar_p = if c_prod == 0.0 {
        h1_p + h2_p
    } else {
        let abs_diff = (h1_p - h2_p).abs();
        let sum = h1_p + h2_p;
        if abs_diff <= 180.0 {
            0.5 * sum
        } else if sum < 360.0 {
            0.5 * (sum + 360.0)
        } else {
            0.5 * (sum - 360.0)
        }
    };

    let t = 1.0 - 0.17 * (h_bar_p - 30.0).to_radians().cos()
        + 0.24 * (2.0 * h_bar_p).to_radians().cos()
        + 0.32 * (3.0 * h_bar_p + 6.0).to_radians().cos()
        - 0.20 * (4.0 * h_bar_p - 63.0).to_radians().cos();

    let delta_theta = 30.0 * (-((h_bar_p - 275.0) / 25.0).powi(2)).exp();
    let c_bar_p7 = c_bar_p.powi(7);
    let r_c = 2.0 * (c_bar_p7 / (c_bar_p7 + POW25_7)).sqrt();
    let l50 = l_bar_p - 50.0;
    let s_l = 1.0 + (0.015 * l50 * l50) / (20.0 + l50 * l50).sqrt();
    let s_c = 1.0 + 0.045 * c_bar_p;
    let s_h = 1.0 + 0.015 * c_bar_p * t;
    let r_t = -(2.0 * delta_theta).to_radians().sin() * r_c;

    let term_l = delta_l_p / (k_l * s_l);
    let term_c = delta_c_p / (k_c * s_c);
    let term_h = delta_h_p / (k_h * s_h);

    (term_l * term_l + term_c * term_c + term_h * term_h + r_t * term_c * term_h)
        .max(0.0)
        .sqrt()
}

/// Computes CIEDE2000 `Delta E00` between two CIE `L*a*b*` colors using standard
/// parametric weights `(kL = 1, kC = 1, kH = 1)`.
#[inline]
pub fn delta_e_ciede2000(a: Lab, b: Lab) -> f32 {
    delta_e_ciede2000_f64(
        (a.l as f64, a.a as f64, a.b as f64),
        (b.l as f64, b.a as f64, b.b as f64),
        1.0,
        1.0,
        1.0,
    ) as f32
}

/// Computes CIEDE2000 `Delta E00` with custom parametric weights `(k_l, k_c, k_h)`.
#[inline]
pub fn delta_e_ciede2000_weighted(a: Lab, b: Lab, k_l: f32, k_c: f32, k_h: f32) -> f32 {
    delta_e_ciede2000_f64(
        (a.l as f64, a.a as f64, a.b as f64),
        (b.l as f64, b.a as f64, b.b as f64),
        k_l as f64,
        k_c as f64,
        k_h as f64,
    ) as f32
}

/// Convenience wrapper computing CIEDE2000 `Delta E00` between two sRGB colors.
#[inline]
pub fn delta_e_ciede2000_srgb(a: Srgb, b: Srgb) -> f32 {
    delta_e_ciede2000(srgb_to_lab(a), srgb_to_lab(b))
}

/// Computes Euclidean distance in OKLab space (scaled roughly `[0.0, ~1.5]`).
#[inline]
pub fn delta_e_oklab(a: Oklab, b: Oklab) -> f32 {
    a.distance(b)
}

// ===========================================================================
// 6. sRGB <-> CMYK
// ===========================================================================

/// Converts gamma-encoded [`Srgb`] to subtractive [`Cmyk`].
/// Pure black returns `(0, 0, 0, 1)`.
#[inline]
pub fn srgb_to_cmyk(c: Srgb) -> Cmyk {
    srgb_to_cmyk_gcr(c, 1.0)
}

/// Converts gamma-encoded [`Srgb`] to [`Cmyk`] with configurable gray-component
/// replacement (`black_gen` in `[0.0, 1.0]`, where `1.0` produces standard full
/// undercolor removal and `0.0` produces pure CMY with `K = 0`).
#[inline]
pub fn srgb_to_cmyk_gcr(c: Srgb, black_gen: f32) -> Cmyk {
    let r = clamp01_f32(c.r) as f64;
    let g = clamp01_f32(c.g) as f64;
    let b = clamp01_f32(c.b) as f64;
    let gen_k = clamp01_f32(black_gen) as f64;

    let max_rgb = r.max(g).max(b);
    let k_max = 1.0 - max_rgb;
    let k = k_max * gen_k;

    if k >= 1.0 - 1e-12 {
        return Cmyk::new(0.0, 0.0, 0.0, 1.0);
    }

    let inv = 1.0 / (1.0 - k);
    let cyan = ((1.0 - r - k) * inv).clamp(0.0, 1.0);
    let magenta = ((1.0 - g - k) * inv).clamp(0.0, 1.0);
    let yellow = ((1.0 - b - k) * inv).clamp(0.0, 1.0);

    Cmyk::new(cyan as f32, magenta as f32, yellow as f32, k as f32)
}

/// Converts subtractive [`Cmyk`] back to gamma-encoded [`Srgb`].
#[inline]
pub fn cmyk_to_srgb(c: Cmyk) -> Srgb {
    let cyan = clamp01_f32(c.c) as f64;
    let magenta = clamp01_f32(c.m) as f64;
    let yellow = clamp01_f32(c.y) as f64;
    let k = clamp01_f32(c.k) as f64;
    let one_minus_k = 1.0 - k;

    Srgb::new(
        ((1.0 - cyan) * one_minus_k) as f32,
        ((1.0 - magenta) * one_minus_k) as f32,
        ((1.0 - yellow) * one_minus_k) as f32,
    )
    .clamp()
}

// ===========================================================================
// 7. Blackbody color temperature: Kelvin <-> RGB
// ===========================================================================

/// Computes CIE 1931 `(x, y)` chromaticity on the Planckian locus for a color
/// temperature in Kelvin using the Kim et al. (2002) cubic spline approximation
/// (valid for `1667K..=25000K`, clamped outside that range).
pub fn kelvin_to_xy(kelvin: f32) -> (f32, f32) {
    let t = if kelvin.is_finite() {
        (kelvin as f64).clamp(1667.0, 25_000.0)
    } else {
        6504.0
    };
    let t2 = t * t;
    let t3 = t2 * t;

    let x = if t <= 4000.0 {
        -0.266_123_9e9 / t3 - 0.234_358_9e6 / t2 + 0.877_695_6e3 / t + 0.179_910
    } else {
        -3.025_846_9e9 / t3 + 2.107_037_9e6 / t2 + 0.222_634_7e3 / t + 0.240_390
    };

    let x2 = x * x;
    let x3 = x2 * x;
    let y = if t <= 2222.0 {
        -1.106_381_4 * x3 - 1.348_110_20 * x2 + 2.185_558_32 * x - 0.202_196_83
    } else if t <= 4000.0 {
        -0.954_947_6 * x3 - 1.374_185_93 * x2 + 2.091_370_15 * x - 0.167_488_67
    } else {
        3.081_758_0 * x3 - 5.873_386_70 * x2 + 3.751_129_97 * x - 0.370_014_83
    };

    (x as f32, y as f32)
}

/// Converts a blackbody color temperature in Kelvin to normalized scene-linear
/// [`LinearRgb`] (max channel scaled to `1.0`) via the Kim et al. (2002)
/// Planckian locus chromaticity.
pub fn kelvin_to_linear(kelvin: f32) -> LinearRgb {
    let (x, y) = kelvin_to_xy(kelvin);
    let xyz = Xyz::from_xyy(x, y, 1.0);
    let raw = xyz_to_linear(xyz);
    let r = raw.r.max(0.0);
    let g = raw.g.max(0.0);
    let b = raw.b.max(0.0);
    let max_c = r.max(g).max(b);
    if max_c <= 1e-12 {
        LinearRgb::new(1.0, 1.0, 1.0)
    } else {
        let inv = 1.0 / max_c;
        LinearRgb::new(r * inv, g * inv, b * inv)
    }
}

/// Converts a blackbody color temperature in Kelvin (`1667K..=25000K`) to a
/// peak-normalized gamma-encoded [`Srgb`] color via the CIE Planckian locus.
#[inline]
pub fn kelvin_to_srgb(kelvin: f32) -> Srgb {
    linear_to_srgb(kelvin_to_linear(kelvin))
}

/// Converts a blackbody color temperature in Kelvin (`1000K..=40000K`) to
/// gamma-encoded [`Srgb`] using Tanner Helland's fast curve fit.
pub fn kelvin_to_srgb_helland(kelvin: f32) -> Srgb {
    let temp = if kelvin.is_finite() {
        (kelvin as f64).clamp(1000.0, 40_000.0) / 100.0
    } else {
        65.0
    };

    let r = if temp <= 66.0 {
        255.0
    } else {
        329.698_727_446 * (temp - 60.0).powf(-0.133_204_759_2)
    };

    let g = if temp <= 66.0 {
        99.470_802_586_1 * temp.ln() - 161.119_568_166_1
    } else {
        288.122_169_528_3 * (temp - 60.0).powf(-0.075_514_849_2)
    };

    let b = if temp >= 66.0 {
        255.0
    } else if temp <= 19.0 {
        0.0
    } else {
        138.517_731_223_1 * (temp - 10.0).ln() - 305.044_792_730_7
    };

    Srgb::new(
        (r.clamp(0.0, 255.0) / 255.0) as f32,
        (g.clamp(0.0, 255.0) / 255.0) as f32,
        (b.clamp(0.0, 255.0) / 255.0) as f32,
    )
}

/// Estimates correlated color temperature (CCT) in Kelvin from an sRGB color
/// using McCamy's (1992) cubic polynomial. Most accurate in `2500K..=15000K`.
/// Returns `None` for pure black or degenerate chromaticity.
pub fn estimate_cct_mccamy(c: Srgb) -> Option<f32> {
    let xyz = srgb_to_xyz(c);
    let (x, y) = xyz.xy_chromaticity()?;
    let denom = 0.1858 - y as f64;
    if denom.abs() < 1e-9 {
        return None;
    }
    let n = (x as f64 - 0.3320) / denom;
    let cct = 449.0 * n * n * n + 3525.0 * n * n + 6823.3 * n + 5520.33;
    if cct.is_finite() {
        Some(cct as f32)
    } else {
        None
    }
}

// ===========================================================================
// 8. Color Vision Deficiency (CVD) simulation matrices
// ===========================================================================

/// Applies a 3x3 color matrix to a [`LinearRgb`] color.
#[inline]
pub fn apply_color_matrix(c: LinearRgb, mat: [[f32; 3]; 3]) -> LinearRgb {
    let r = c.r as f64;
    let g = c.g as f64;
    let b = c.b as f64;
    LinearRgb::new(
        (mat[0][0] as f64 * r + mat[0][1] as f64 * g + mat[0][2] as f64 * b) as f32,
        (mat[1][0] as f64 * r + mat[1][1] as f64 * g + mat[1][2] as f64 * b) as f32,
        (mat[2][0] as f64 * r + mat[2][1] as f64 * g + mat[2][2] as f64 * b) as f32,
    )
}

/// Returns the canonical 3x3 linear-RGB simulation matrix for full-severity
/// color vision deficiency of the given [`CvdKind`].
#[inline]
pub const fn cvd_matrix(kind: CvdKind) -> [[f32; 3]; 3] {
    match kind {
        CvdKind::Protanopia => CVD_PROTANOPIA,
        CvdKind::Deuteranopia => CVD_DEUTERANOPIA,
        CvdKind::Tritanopia => CVD_TRITANOPIA,
        CvdKind::Achromatopsia => CVD_ACHROMATOPSIA,
    }
}

/// Returns a severity-interpolated 3x3 linear-RGB CVD simulation matrix
/// (`severity` clamped to `[0.0, 1.0]`, where `0.0` is identity and `1.0` is
/// full dichromacy/achromatopsia).
#[inline]
pub fn cvd_matrix_with_severity(kind: CvdKind, severity: f32) -> [[f32; 3]; 3] {
    let s = clamp01_f32(severity);
    let target = cvd_matrix(kind);
    let mut out = [[0.0_f32; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = lerp_f32(MAT3_IDENTITY_F32[row][col], target[row][col], s);
        }
    }
    out
}

/// Simulates full-severity color vision deficiency on a scene-linear color
/// (output clamped to `[0.0, 1.0]`).
#[inline]
pub fn simulate_cvd_linear(color: LinearRgb, kind: CvdKind) -> LinearRgb {
    apply_color_matrix(color, cvd_matrix(kind)).clamp()
}

/// Simulates severity-scaled color vision deficiency on a scene-linear color
/// (output clamped to `[0.0, 1.0]`).
#[inline]
pub fn simulate_cvd_linear_severity(color: LinearRgb, kind: CvdKind, severity: f32) -> LinearRgb {
    apply_color_matrix(color, cvd_matrix_with_severity(kind, severity)).clamp()
}

/// Simulates full-severity color vision deficiency on a gamma-encoded [`Srgb`]
/// color by converting to linear light, applying the matrix, and re-encoding.
#[inline]
pub fn simulate_cvd_srgb(color: Srgb, kind: CvdKind) -> Srgb {
    linear_to_srgb(simulate_cvd_linear(srgb_to_linear(color), kind))
}

/// Simulates severity-scaled color vision deficiency on a gamma-encoded [`Srgb`]
/// color in linear light.
#[inline]
pub fn simulate_cvd_srgb_severity(color: Srgb, kind: CvdKind, severity: f32) -> Srgb {
    linear_to_srgb(simulate_cvd_linear_severity(
        srgb_to_linear(color),
        kind,
        severity,
    ))
}

/// Simulates severity-scaled color vision deficiency on an [`Rgba`] color while
/// preserving its alpha channel untouched.
#[inline]
pub fn simulate_cvd_rgba(color: Rgba, kind: CvdKind, severity: f32) -> Rgba {
    Rgba::from_srgb(
        simulate_cvd_srgb_severity(color.to_srgb(), kind, severity),
        color.a,
    )
}

// ===========================================================================
// 9. WCAG 2.1 luminance & contrast helpers
// ===========================================================================

/// Computes WCAG 2.1 relative luminance in `[0.0, 1.0]` for an sRGB color.
#[inline]
pub fn relative_luminance(c: Srgb) -> f32 {
    let r = srgb_channel_to_linear(c.r) as f64;
    let g = srgb_channel_to_linear(c.g) as f64;
    let b = srgb_channel_to_linear(c.b) as f64;
    (LUMA_R * r + LUMA_G * g + LUMA_B * b).clamp(0.0, 1.0) as f32
}

/// Computes the WCAG 2.1 contrast ratio between two sRGB colors in `[1.0, 21.0]`.
#[inline]
pub fn contrast_ratio(fg: Srgb, bg: Srgb) -> f32 {
    let l1 = relative_luminance(fg) as f64;
    let l2 = relative_luminance(bg) as f64;
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    ((hi + 0.05) / (lo + 0.05)) as f32
}

/// Returns `true` if `fg` on `bg` satisfies WCAG 2.1 Level AA (`>= 4.5:1` for
/// normal text, `>= 3.0:1` for large text).
#[inline]
pub fn meets_wcag_aa(fg: Srgb, bg: Srgb, large_text: bool) -> bool {
    let threshold = if large_text { 3.0 } else { 4.5 };
    contrast_ratio(fg, bg) >= threshold
}

/// Returns `true` if `fg` on `bg` satisfies WCAG 2.1 Level AAA (`>= 7.0:1` for
/// normal text, `>= 4.5:1` for large text).
#[inline]
pub fn meets_wcag_aaa(fg: Srgb, bg: Srgb, large_text: bool) -> bool {
    let threshold = if large_text { 4.5 } else { 7.0 };
    contrast_ratio(fg, bg) >= threshold
}

/// Picks whichever candidate (`dark` or `light`) achieves higher WCAG 2.1
/// contrast ratio against `background`.
#[inline]
pub fn pick_contrasting_text(background: Srgb, dark: Srgb, light: Srgb) -> Srgb {
    if contrast_ratio(dark, background) >= contrast_ratio(light, background) {
        dark
    } else {
        light
    }
}

// ===========================================================================
// Ergonomic From implementations
// ===========================================================================

impl From<Srgb> for LinearRgb {
    #[inline]
    fn from(c: Srgb) -> Self {
        srgb_to_linear(c)
    }
}

impl From<LinearRgb> for Srgb {
    #[inline]
    fn from(c: LinearRgb) -> Self {
        linear_to_srgb(c)
    }
}

impl From<Srgb> for Hsl {
    #[inline]
    fn from(c: Srgb) -> Self {
        srgb_to_hsl(c)
    }
}

impl From<Hsl> for Srgb {
    #[inline]
    fn from(c: Hsl) -> Self {
        hsl_to_srgb(c)
    }
}

impl From<Srgb> for Hsv {
    #[inline]
    fn from(c: Srgb) -> Self {
        srgb_to_hsv(c)
    }
}

impl From<Hsv> for Srgb {
    #[inline]
    fn from(c: Hsv) -> Self {
        hsv_to_srgb(c)
    }
}

impl From<Hsl> for Hsv {
    #[inline]
    fn from(c: Hsl) -> Self {
        hsl_to_hsv(c)
    }
}

impl From<Hsv> for Hsl {
    #[inline]
    fn from(c: Hsv) -> Self {
        hsv_to_hsl(c)
    }
}

impl From<Srgb> for Oklab {
    #[inline]
    fn from(c: Srgb) -> Self {
        srgb_to_oklab(c)
    }
}

impl From<Oklab> for Srgb {
    #[inline]
    fn from(c: Oklab) -> Self {
        oklab_to_srgb(c)
    }
}

impl From<LinearRgb> for Oklab {
    #[inline]
    fn from(c: LinearRgb) -> Self {
        linear_to_oklab(c)
    }
}

impl From<Oklab> for LinearRgb {
    #[inline]
    fn from(c: Oklab) -> Self {
        oklab_to_linear(c)
    }
}

impl From<Oklab> for Oklch {
    #[inline]
    fn from(c: Oklab) -> Self {
        oklab_to_oklch(c)
    }
}

impl From<Oklch> for Oklab {
    #[inline]
    fn from(c: Oklch) -> Self {
        oklch_to_oklab(c)
    }
}

impl From<Srgb> for Oklch {
    #[inline]
    fn from(c: Srgb) -> Self {
        srgb_to_oklch(c)
    }
}

impl From<Oklch> for Srgb {
    #[inline]
    fn from(c: Oklch) -> Self {
        oklch_to_srgb(c)
    }
}

impl From<LinearRgb> for Xyz {
    #[inline]
    fn from(c: LinearRgb) -> Self {
        linear_to_xyz(c)
    }
}

impl From<Xyz> for LinearRgb {
    #[inline]
    fn from(c: Xyz) -> Self {
        xyz_to_linear(c)
    }
}

impl From<Srgb> for Xyz {
    #[inline]
    fn from(c: Srgb) -> Self {
        srgb_to_xyz(c)
    }
}

impl From<Xyz> for Srgb {
    #[inline]
    fn from(c: Xyz) -> Self {
        xyz_to_srgb(c)
    }
}

impl From<Xyz> for Lab {
    #[inline]
    fn from(c: Xyz) -> Self {
        xyz_to_lab(c)
    }
}

impl From<Lab> for Xyz {
    #[inline]
    fn from(c: Lab) -> Self {
        lab_to_xyz(c)
    }
}

impl From<Srgb> for Lab {
    #[inline]
    fn from(c: Srgb) -> Self {
        srgb_to_lab(c)
    }
}

impl From<Lab> for Srgb {
    #[inline]
    fn from(c: Lab) -> Self {
        lab_to_srgb(c)
    }
}

impl From<Lab> for Lch {
    #[inline]
    fn from(c: Lab) -> Self {
        lab_to_lch(c)
    }
}

impl From<Lch> for Lab {
    #[inline]
    fn from(c: Lch) -> Self {
        lch_to_lab(c)
    }
}

impl From<Srgb> for Lch {
    #[inline]
    fn from(c: Srgb) -> Self {
        srgb_to_lch(c)
    }
}

impl From<Lch> for Srgb {
    #[inline]
    fn from(c: Lch) -> Self {
        lch_to_srgb(c)
    }
}

impl From<Srgb> for Cmyk {
    #[inline]
    fn from(c: Srgb) -> Self {
        srgb_to_cmyk(c)
    }
}

impl From<Cmyk> for Srgb {
    #[inline]
    fn from(c: Cmyk) -> Self {
        cmyk_to_srgb(c)
    }
}

// ===========================================================================
// Exhaustive unit tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close_f32(actual: f32, expected: f32, eps: f32, label: &str) {
        assert!(
            (actual - expected).abs() <= eps,
            "{label}: actual={actual} expected={expected} diff={} eps={eps}",
            (actual - expected).abs()
        );
    }

    fn assert_close_f64(actual: f64, expected: f64, eps: f64, label: &str) {
        assert!(
            (actual - expected).abs() <= eps,
            "{label}: actual={actual} expected={expected} diff={} eps={eps}",
            (actual - expected).abs()
        );
    }

    fn assert_srgb_close(actual: Srgb, expected: Srgb, eps: f32, label: &str) {
        let diff = actual.max_channel_diff(expected);
        assert!(
            diff <= eps,
            "{label}: actual={actual:?} expected={expected:?} max_diff={diff} eps={eps}"
        );
    }

    fn sample_rgb_grid(steps: usize) -> Vec<Srgb> {
        let mut out = Vec::with_capacity(steps * steps * steps);
        let denom = (steps - 1) as f32;
        for r in 0..steps {
            for g in 0..steps {
                for b in 0..steps {
                    out.push(Srgb::new(r as f32 / denom, g as f32 / denom, b as f32 / denom));
                }
            }
        }
        out
    }

    // -----------------------------------------------------------------------
    // Hue & scalar helpers
    // -----------------------------------------------------------------------

    #[test]
    fn hue_normalization_and_shortest_arc() {
        assert_close_f32(normalize_hue_deg(0.0), 0.0, 1e-6, "0");
        assert_close_f32(normalize_hue_deg(360.0), 0.0, 1e-6, "360");
        assert_close_f32(normalize_hue_deg(725.5), 5.5, 1e-5, "725.5");
        assert_close_f32(normalize_hue_deg(-30.0), 330.0, 1e-5, "-30");
        assert_close_f32(normalize_hue_deg(-360.0), 0.0, 1e-5, "-360");
        assert_close_f32(normalize_hue_deg(f32::NAN), 0.0, 1e-6, "NaN");
        assert_close_f32(normalize_hue_deg(f32::INFINITY), 0.0, 1e-6, "Inf");

        assert_close_f32(shortest_hue_delta_deg(350.0, 10.0), 20.0, 1e-5, "wrap+");
        assert_close_f32(shortest_hue_delta_deg(10.0, 350.0), -20.0, 1e-5, "wrap-");
        assert_close_f32(shortest_hue_delta_deg(90.0, 180.0), 90.0, 1e-5, "90->180");
        assert_close_f32(lerp_hue_deg(350.0, 10.0, 0.5), 0.0, 1e-5, "lerp 350->10");
        assert_close_f32(lerp_hue_deg(350.0, 30.0, 0.5), 10.0, 1e-5, "lerp 350->30");
    }

    // -----------------------------------------------------------------------
    // Packing & RGBA helpers
    // -----------------------------------------------------------------------

    #[test]
    fn hex_u24_and_im_col32_roundtrip() {
        let samples = [
            0x00_000000,
            0x00_FFFFFF,
            0x00_FF8040,
            0x00_123456,
            0x00_ABCDEF,
            0x00_010203,
        ];
        for hex in samples {
            let c = Srgb::from_hex_u24(hex);
            assert_eq!(c.to_hex_u24(), hex, "hex roundtrip failed for {hex:#08x}");
        }

        let packed_samples = [0xFF_00_00_00, 0x80_33_66_99, 0xFF_FF_EE_DD, 0x00_11_22_33];
        for p in packed_samples {
            let c = Rgba::from_im_col32(p);
            assert_eq!(c.to_im_col32(), p, "im_col32 roundtrip failed for {p:#010x}");
        }
    }

    #[test]
    fn rgba_premultiply_and_blend_over_linear() {
        let c = Rgba::new(0.8, 0.4, 0.2, 0.5);
        let pre = c.premultiply();
        assert_close_f32(pre.r, 0.4, 1e-6, "pre.r");
        assert_close_f32(pre.g, 0.2, 1e-6, "pre.g");
        assert_close_f32(pre.b, 0.1, 1e-6, "pre.b");
        let unpre = pre.unpremultiply();
        assert_srgb_close(unpre.to_srgb(), c.to_srgb(), 1e-5, "unpre");

        let zero_a = Rgba::new(0.5, 0.5, 0.5, 0.0).unpremultiply();
        assert_eq!(zero_a, Rgba::new(0.0, 0.0, 0.0, 0.0));

        let black = Rgba::from_srgb(Srgb::BLACK, 1.0);
        let white_half = Rgba::from_srgb(Srgb::WHITE, 0.5);
        let blended = white_half.blend_over_linear(black);
        // Linear 0.5 encoded back to sRGB is ~0.73536 (noticeably brighter than naive 0.5).
        assert_close_f32(blended.r, linear_channel_to_srgb(0.5), 1e-5, "blend linear 0.5");
        assert_close_f32(blended.a, 1.0, 1e-6, "blend alpha");

        // Opaque source completely replaces destination.
        let red_opaque = Rgba::from_srgb(Srgb::RED, 1.0);
        let over_blue = red_opaque.blend_over_linear(Rgba::from_srgb(Srgb::BLUE, 1.0));
        assert_srgb_close(over_blue.to_srgb(), Srgb::RED, 1e-6, "opaque over");
    }

    // -----------------------------------------------------------------------
    // 1. sRGB <-> Linear RGB tests
    // -----------------------------------------------------------------------

    #[test]
    fn srgb_linear_endpoints_and_threshold_continuity() {
        assert_close_f32(srgb_channel_to_linear(0.0), 0.0, 1e-7, "0");
        assert_close_f32(srgb_channel_to_linear(1.0), 1.0, 1e-7, "1");
        assert_close_f32(linear_channel_to_srgb(0.0), 0.0, 1e-7, "inv 0");
        assert_close_f32(linear_channel_to_srgb(1.0), 1.0, 1e-7, "inv 1");

        // Exact piecewise continuity near 0.04045 / 0.0031308.
        let below = srgb_channel_to_linear(0.04044);
        let above = srgb_channel_to_linear(0.04046);
        assert!(
            (above - below).abs() < 5e-5,
            "sRGB->linear discontinuity: below={below} above={above}"
        );

        let inv_below = linear_channel_to_srgb(0.0031307);
        let inv_above = linear_channel_to_srgb(0.0031309);
        assert!(
            (inv_above - inv_below).abs() < 5e-5,
            "linear->sRGB discontinuity: below={inv_below} above={inv_above}"
        );

        // Published midpoint reference: sRGB 0.5 -> linear ~0.21404114.
        assert_close_f32(srgb_channel_to_linear(0.5), 0.214_041_14, 1e-6, "mid sRGB->lin");
        assert_close_f32(linear_channel_to_srgb(0.5), 0.735_356_9, 1e-6, "mid lin->sRGB");
    }

    #[test]
    fn srgb_linear_dense_roundtrip_and_extended_values() {
        for i in 0..=1000 {
            let v = i as f32 / 1000.0;
            let lin = srgb_channel_to_linear(v);
            let back = linear_channel_to_srgb(lin);
            assert_close_f32(back, v, 1e-6, "srgb->lin->srgb");

            let enc = linear_channel_to_srgb(v);
            let back_lin = srgb_channel_to_linear(enc);
            assert_close_f32(back_lin, v, 1e-6, "lin->srgb->lin");
        }

        // Extended HDR and negative out-of-gamut sign-preserving roundtrips.
        for &v in &[-2.5_f32, -0.5, -0.02, 0.0, 0.02, 1.0, 1.5, 4.0] {
            let lin = srgb_channel_to_linear_unclamped(v);
            let back = linear_channel_to_srgb_unclamped(lin);
            assert_close_f32(back, v, 1e-5, "extended roundtrip");
        }

        // Clamping guards NaN and out-of-range inputs.
        assert_eq!(srgb_channel_to_linear(f32::NAN), 0.0);
        assert_eq!(srgb_channel_to_linear(-0.5), 0.0);
        assert_eq!(srgb_channel_to_linear(2.0), 1.0);
    }

    // -----------------------------------------------------------------------
    // 2. sRGB <-> HSL <-> HSV tests
    // -----------------------------------------------------------------------

    #[test]
    fn hsl_and_hsv_known_primaries_and_grays() {
        let cases = [
            (Srgb::BLACK, Hsl::new(0.0, 0.0, 0.0), Hsv::new(0.0, 0.0, 0.0)),
            (Srgb::WHITE, Hsl::new(0.0, 0.0, 1.0), Hsv::new(0.0, 0.0, 1.0)),
            (Srgb::RED, Hsl::new(0.0, 1.0, 0.5), Hsv::new(0.0, 1.0, 1.0)),
            (Srgb::new(1.0, 1.0, 0.0), Hsl::new(60.0, 1.0, 0.5), Hsv::new(60.0, 1.0, 1.0)),
            (Srgb::GREEN, Hsl::new(120.0, 1.0, 0.5), Hsv::new(120.0, 1.0, 1.0)),
            (Srgb::new(0.0, 1.0, 1.0), Hsl::new(180.0, 1.0, 0.5), Hsv::new(180.0, 1.0, 1.0)),
            (Srgb::BLUE, Hsl::new(240.0, 1.0, 0.5), Hsv::new(240.0, 1.0, 1.0)),
            (Srgb::new(1.0, 0.0, 1.0), Hsl::new(300.0, 1.0, 0.5), Hsv::new(300.0, 1.0, 1.0)),
            (Srgb::new(0.5, 0.5, 0.5), Hsl::new(0.0, 0.0, 0.5), Hsv::new(0.0, 0.0, 0.5)),
        ];

        for (rgb, exp_hsl, exp_hsv) in cases {
            let hsl = srgb_to_hsl(rgb);
            assert_close_f32(hsl.h, exp_hsl.h, 1e-4, "hsl.h");
            assert_close_f32(hsl.s, exp_hsl.s, 1e-5, "hsl.s");
            assert_close_f32(hsl.l, exp_hsl.l, 1e-5, "hsl.l");
            assert_srgb_close(hsl_to_srgb(hsl), rgb, 1e-5, "hsl->srgb");

            let hsv = srgb_to_hsv(rgb);
            assert_close_f32(hsv.h, exp_hsv.h, 1e-4, "hsv.h");
            assert_close_f32(hsv.s, exp_hsv.s, 1e-5, "hsv.s");
            assert_close_f32(hsv.v, exp_hsv.v, 1e-5, "hsv.v");
            assert_srgb_close(hsv_to_srgb(hsv), rgb, 1e-5, "hsv->srgb");
        }
    }

    #[test]
    fn hsl_hsv_full_grid_and_cross_roundtrip() {
        for rgb in sample_rgb_grid(9) {
            let hsl = srgb_to_hsl(rgb);
            let rgb_from_hsl = hsl_to_srgb(hsl);
            assert_srgb_close(rgb_from_hsl, rgb, 1e-5, "srgb->hsl->srgb");

            let hsv = srgb_to_hsv(rgb);
            let rgb_from_hsv = hsv_to_srgb(hsv);
            assert_srgb_close(rgb_from_hsv, rgb, 1e-5, "srgb->hsv->srgb");

            let hsv_via_hsl = hsl_to_hsv(hsl);
            assert_srgb_close(hsv_to_srgb(hsv_via_hsl), rgb, 1e-5, "srgb->hsl->hsv->srgb");

            let hsl_via_hsv = hsv_to_hsl(hsv);
            assert_srgb_close(hsl_to_srgb(hsl_via_hsv), rgb, 1e-5, "srgb->hsv->hsl->srgb");
        }

        // Direct fine sweep over all 360 hue degrees.
        for deg in 0..360 {
            let h = deg as f32;
            let hsl = Hsl::new(h, 0.75, 0.45);
            let back_hsl = hsv_to_hsl(hsl_to_hsv(hsl));
            assert_close_f32(shortest_hue_delta_deg(hsl.h, back_hsl.h), 0.0, 1e-3, "h roundtrip");
            assert_close_f32(back_hsl.s, hsl.s, 1e-5, "s roundtrip");
            assert_close_f32(back_hsl.l, hsl.l, 1e-5, "l roundtrip");
        }
    }

    // -----------------------------------------------------------------------
    // 3. OKLab <-> OKLCH tests
    // -----------------------------------------------------------------------

    #[test]
    fn oklab_reference_values() {
        let white = srgb_to_oklab(Srgb::WHITE);
        assert_close_f32(white.l, 1.0, 1e-5, "white.l");
        assert_close_f32(white.a, 0.0, 1e-5, "white.a");
        assert_close_f32(white.b, 0.0, 1e-5, "white.b");

        let black = srgb_to_oklab(Srgb::BLACK);
        assert_close_f32(black.l, 0.0, 1e-6, "black.l");
        assert_close_f32(black.a, 0.0, 1e-6, "black.a");
        assert_close_f32(black.b, 0.0, 1e-6, "black.b");

        let red = srgb_to_oklab(Srgb::RED);
        assert_close_f32(red.l, 0.627_955, 1e-5, "red.l");
        assert_close_f32(red.a, 0.224_863, 1e-5, "red.a");
        assert_close_f32(red.b, 0.125_846, 1e-5, "red.b");

        let green = srgb_to_oklab(Srgb::GREEN);
        assert_close_f32(green.l, 0.866_440, 1e-5, "green.l");
        assert_close_f32(green.a, -0.233_888, 1e-5, "green.a");
        assert_close_f32(green.b, 0.179_498, 1e-5, "green.b");

        let blue = srgb_to_oklab(Srgb::BLUE);
        assert_close_f32(blue.l, 0.452_014, 1e-5, "blue.l");
        assert_close_f32(blue.a, -0.032_457, 1e-5, "blue.a");
        assert_close_f32(blue.b, -0.311_528, 1e-5, "blue.b");
    }

    #[test]
    fn oklab_oklch_full_grid_roundtrip() {
        for rgb in sample_rgb_grid(10) {
            let lin = srgb_to_linear(rgb);
            let lab = linear_to_oklab(lin);
            let lin_back = oklab_to_linear(lab);
            assert!(
                lin.max_channel_diff(lin_back) <= 2e-5,
                "lin->oklab->lin failed: {lin:?} -> {lin_back:?}"
            );

            let rgb_back = oklab_to_srgb(srgb_to_oklab(rgb));
            assert_srgb_close(rgb_back, rgb, 2e-5, "srgb->oklab->srgb");

            let lch = oklab_to_oklch(lab);
            let lab_from_lch = oklch_to_oklab(lch);
            assert_close_f32(lab_from_lch.l, lab.l, 1e-5, "oklch.l");
            assert_close_f32(lab_from_lch.a, lab.a, 1e-5, "oklch.a");
            assert_close_f32(lab_from_lch.b, lab.b, 1e-5, "oklch.b");

            let rgb_from_lch = oklch_to_srgb(srgb_to_oklch(rgb));
            assert_srgb_close(rgb_from_lch, rgb, 2e-5, "srgb->oklch->srgb");
        }
    }

    #[test]
    fn oklch_gamut_mapping_and_mixing() {
        let vivid_oog = Oklch::new(0.7, 0.45, 145.0);
        assert!(!vivid_oog.is_in_srgb_gamut());

        let mapped = oklch_to_srgb_gamut_mapped(vivid_oog);
        assert!(mapped.is_in_gamut());

        // Preserves lightness L and hue H closely while reducing chroma.
        let mapped_lch = srgb_to_oklch(mapped);
        assert_close_f32(mapped_lch.l, vivid_oog.l, 1e-3, "mapped.l");
        assert_close_f32(
            shortest_hue_delta_deg(mapped_lch.h, vivid_oog.h),
            0.0,
            0.5,
            "mapped.h",
        );
        assert!(mapped_lch.c < vivid_oog.c && mapped_lch.c > 0.05);

        // Edge lightnesses map to black/white cleanly.
        assert_eq!(oklch_to_srgb_gamut_mapped(Oklch::new(0.0, 0.3, 40.0)), Srgb::BLACK);
        assert_eq!(oklch_to_srgb_gamut_mapped(Oklch::new(1.0, 0.3, 40.0)), Srgb::WHITE);

        // Mixing endpoints match inputs.
        assert_srgb_close(mix_oklab(Srgb::RED, Srgb::BLUE, 0.0), Srgb::RED, 1e-5, "mix 0");
        assert_srgb_close(mix_oklab(Srgb::RED, Srgb::BLUE, 1.0), Srgb::BLUE, 1e-5, "mix 1");
        let mid_oklch = mix_oklch(Srgb::RED, Srgb::BLUE, 0.5);
        assert!(mid_oklch.is_in_gamut());
        assert!(srgb_to_oklab(mid_oklch).l > 0.45 && srgb_to_oklab(mid_oklch).l < 0.65);

        // Neutral gray mixed with saturated color keeps hue steady in OKLCH.
        let gray = Srgb::new(0.5, 0.5, 0.5);
        let tinted = mix_oklch(gray, Srgb::BLUE, 0.5);
        let blue_h = srgb_to_oklch(Srgb::BLUE).h;
        assert_close_f32(
            shortest_hue_delta_deg(srgb_to_oklch(tinted).h, blue_h),
            0.0,
            1.0,
            "achromatic endpoint keeps hue",
        );
    }

    // -----------------------------------------------------------------------
    // 4. CIE XYZ <-> CIE Lab <-> CIE Lch tests
    // -----------------------------------------------------------------------

    #[test]
    fn cie_xyz_and_lab_reference_values() {
        let white_xyz = srgb_to_xyz(Srgb::WHITE);
        assert_close_f32(white_xyz.x, D65_WHITE.x as f32, 1e-5, "D65.x");
        assert_close_f32(white_xyz.y, 1.0, 1e-6, "D65.y");
        assert_close_f32(white_xyz.z, D65_WHITE.z as f32, 1e-5, "D65.z");

        let white_lab = xyz_to_lab(white_xyz);
        assert_close_f32(white_lab.l, 100.0, 1e-4, "white Lab.l");
        assert_close_f32(white_lab.a, 0.0, 1e-4, "white Lab.a");
        assert_close_f32(white_lab.b, 0.0, 1e-4, "white Lab.b");

        let black_lab = srgb_to_lab(Srgb::BLACK);
        assert_close_f32(black_lab.l, 0.0, 1e-5, "black Lab.l");
        assert_close_f32(black_lab.a, 0.0, 1e-5, "black Lab.a");
        assert_close_f32(black_lab.b, 0.0, 1e-5, "black Lab.b");

        let red = srgb_to_lab(Srgb::RED);
        assert_close_f32(red.l, 53.2371, 1e-3, "red Lab.l");
        assert_close_f32(red.a, 80.0901, 1e-3, "red Lab.a");
        assert_close_f32(red.b, 67.2033, 1e-3, "red Lab.b");

        let green = srgb_to_lab(Srgb::GREEN);
        assert_close_f32(green.l, 87.7355, 1e-3, "green Lab.l");
        assert_close_f32(green.a, -86.1816, 1e-3, "green Lab.a");
        assert_close_f32(green.b, 83.1866, 1e-3, "green Lab.b");

        let blue = srgb_to_lab(Srgb::BLUE);
        assert_close_f32(blue.l, 32.3009, 1e-3, "blue Lab.l");
        assert_close_f32(blue.a, 79.1953, 1e-3, "blue Lab.a");
        assert_close_f32(blue.b, -107.8555, 1e-3, "blue Lab.b");
    }

    #[test]
    fn cie_xyz_lab_lch_full_grid_roundtrip() {
        for rgb in sample_rgb_grid(10) {
            let lin = srgb_to_linear(rgb);
            let xyz = linear_to_xyz(lin);
            let lin_back = xyz_to_linear(xyz);
            assert!(
                lin.max_channel_diff(lin_back) <= 2e-5,
                "lin->xyz->lin failed: {lin:?} -> {lin_back:?}"
            );

            let lab = xyz_to_lab(xyz);
            let xyz_back = lab_to_xyz(lab);
            assert_close_f32(xyz_back.x, xyz.x, 2e-5, "lab->xyz.x");
            assert_close_f32(xyz_back.y, xyz.y, 2e-5, "lab->xyz.y");
            assert_close_f32(xyz_back.z, xyz.z, 2e-5, "lab->xyz.z");

            let rgb_back = lab_to_srgb(srgb_to_lab(rgb));
            assert_srgb_close(rgb_back, rgb, 2e-5, "srgb->lab->srgb");

            let lch = lab_to_lch(lab);
            let lab_from_lch = lch_to_lab(lch);
            assert_close_f32(lab_from_lch.l, lab.l, 1e-3, "lch->lab.l");
            assert_close_f32(lab_from_lch.a, lab.a, 1e-3, "lch->lab.a");
            assert_close_f32(lab_from_lch.b, lab.b, 1e-3, "lch->lab.b");

            // D50 white point roundtrip.
            let lab50 = xyz_to_lab_with_white(xyz, D50_WHITE);
            let xyz50_back = lab_to_xyz_with_white(lab50, D50_WHITE);
            assert_close_f32(xyz50_back.x, xyz.x, 2e-5, "d50 xyz.x");
            assert_close_f32(xyz50_back.y, xyz.y, 2e-5, "d50 xyz.y");
            assert_close_f32(xyz50_back.z, xyz.z, 2e-5, "d50 xyz.z");
        }

        // Exact continuity across LAB_EPSILON.
        let eps = LAB_EPSILON;
        assert_close_f64(lab_f(eps), LAB_DELTA, 1e-12, "lab_f continuity");
        assert_close_f64(lab_f_inv(LAB_DELTA), eps, 1e-12, "lab_f_inv continuity");

        // xyY roundtrip & black chromaticity.
        assert_eq!(Xyz::new(0.0, 0.0, 0.0).xy_chromaticity(), None);
        let white_xy = srgb_to_xyz(Srgb::WHITE).xy_chromaticity().unwrap();
        assert_close_f32(white_xy.0, 0.3127, 1e-4, "D65 chrom x");
        assert_close_f32(white_xy.1, 0.3290, 1e-4, "D65 chrom y");
    }

    // -----------------------------------------------------------------------
    // 5. Delta-E tests (CIE76 + all 34 Sharma 2005 CIEDE2000 reference pairs)
    // -----------------------------------------------------------------------

    #[test]
    fn delta_e_cie76_properties() {
        let black = srgb_to_lab(Srgb::BLACK);
        let white = srgb_to_lab(Srgb::WHITE);
        let red = srgb_to_lab(Srgb::RED);

        assert_close_f32(delta_e_cie76(red, red), 0.0, 1e-6, "identity");
        assert_close_f32(delta_e_cie76(black, white), 100.0, 1e-3, "black->white");
        assert_close_f32(delta_e_cie76(red, white), delta_e_cie76(white, red), 1e-5, "sym");

        // Triangle inequality.
        let d_bw = delta_e_cie76(black, white);
        let d_br = delta_e_cie76(black, red);
        let d_rw = delta_e_cie76(red, white);
        assert!(d_bw <= d_br + d_rw + 1e-4);
    }

    #[test]
    fn delta_e_ciede2000_sharma_2005_all_34_pairs() {
        // Official dataset from Sharma, Wu & Dalal (2005), Color Res. Appl. 30(1):21-30.
        let cases: [((f64, f64, f64), (f64, f64, f64), f64); 34] = [
            ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
            ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
            ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
            ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
            ((50.0, -1.1848, -84.8006), (50.0, 0.0, -82.7485), 1.0000),
            ((50.0, -0.9009, -85.5211), (50.0, 0.0, -82.7485), 1.0000),
            ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
            ((50.0, -1.0, 2.0), (50.0, 0.0, 0.0), 2.3669),
            ((50.0, 2.4900, -0.0010), (50.0, -2.4900, 0.0009), 7.1792),
            ((50.0, 2.4900, -0.0010), (50.0, -2.4900, 0.0010), 7.1792),
            ((50.0, 2.4900, -0.0010), (50.0, -2.4900, 0.0011), 7.2195),
            ((50.0, 2.4900, -0.0010), (50.0, -2.4900, 0.0012), 7.2195),
            ((50.0, -0.0010, 2.4900), (50.0, 0.0009, -2.4900), 4.8045),
            ((50.0, -0.0010, 2.4900), (50.0, 0.0010, -2.4900), 4.8045),
            ((50.0, -0.0010, 2.4900), (50.0, 0.0011, -2.4900), 4.7461),
            ((50.0, 2.5000, 0.0000), (50.0, 0.0000, -2.5000), 4.3065),
            ((50.0, 2.5000, 0.0000), (73.0, 25.0, -18.0), 27.1492),
            ((50.0, 2.5000, 0.0000), (61.0, -5.0, 29.0), 22.8977),
            ((50.0, 2.5000, 0.0000), (56.0, -27.0, -3.0), 31.9030),
            ((50.0, 2.5000, 0.0000), (58.0, 24.0, 15.0), 19.4535),
            ((50.0, 2.5000, 0.0000), (50.0, 3.1736, 0.5854), 1.0000),
            ((50.0, 2.5000, 0.0000), (50.0, 3.2972, 0.0000), 1.0000),
            ((50.0, 2.5000, 0.0000), (50.0, 1.8634, 0.5757), 1.0000),
            ((50.0, 2.5000, 0.0000), (50.0, 3.2592, 0.3350), 1.0000),
            ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
            ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
            ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
            ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
            ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
            ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
            ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
            ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
            ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
            ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
        ];

        for (idx, (a, b, expected)) in cases.iter().enumerate() {
            let actual = delta_e_ciede2000_f64(*a, *b, 1.0, 1.0, 1.0);
            assert_close_f64(actual, *expected, 6e-5, &format!("Sharma pair {}", idx + 1));
            let sym = delta_e_ciede2000_f64(*b, *a, 1.0, 1.0, 1.0);
            assert_close_f64(actual, sym, 1e-12, &format!("Sharma symmetry {}", idx + 1));
        }

        // Identity & parametric weights sanity.
        let red = srgb_to_lab(Srgb::RED);
        let orange = srgb_to_lab(Srgb::new(1.0, 0.5, 0.0));
        assert_close_f32(delta_e_ciede2000(red, red), 0.0, 1e-6, "dE00 identity");
        assert!(
            delta_e_ciede2000_weighted(red, orange, 2.0, 1.0, 1.0)
                <= delta_e_ciede2000(red, orange) + 1e-6
        );
        assert!(delta_e_ciede2000_srgb(Srgb::BLACK, Srgb::WHITE) > 99.0);
        assert!(delta_e_oklab(srgb_to_oklab(Srgb::BLACK), srgb_to_oklab(Srgb::WHITE)) > 0.99);
    }

    // -----------------------------------------------------------------------
    // 6. CMYK tests
    // -----------------------------------------------------------------------

    #[test]
    fn cmyk_primaries_black_white_and_grid_roundtrip() {
        assert_eq!(srgb_to_cmyk(Srgb::BLACK), Cmyk::new(0.0, 0.0, 0.0, 1.0));
        assert_eq!(srgb_to_cmyk(Srgb::WHITE), Cmyk::new(0.0, 0.0, 0.0, 0.0));
        assert_eq!(srgb_to_cmyk(Srgb::RED), Cmyk::new(0.0, 1.0, 1.0, 0.0));
        assert_eq!(srgb_to_cmyk(Srgb::GREEN), Cmyk::new(1.0, 0.0, 1.0, 0.0));
        assert_eq!(srgb_to_cmyk(Srgb::BLUE), Cmyk::new(1.0, 1.0, 0.0, 0.0));

        for rgb in sample_rgb_grid(9) {
            let cmyk = srgb_to_cmyk(rgb);
            assert!(cmyk.total_ink_coverage() <= 3.0001);
            let back = cmyk_to_srgb(cmyk);
            assert_srgb_close(back, rgb, 1e-5, "srgb->cmyk->srgb");

            // GCR variation should still roundtrip cleanly to the same sRGB color.
            let gcr_half = srgb_to_cmyk_gcr(rgb, 0.5);
            assert_srgb_close(cmyk_to_srgb(gcr_half), rgb, 1e-5, "gcr 0.5 roundtrip");
            assert!(gcr_half.k <= cmyk.k + 1e-6);
        }
    }

    // -----------------------------------------------------------------------
    // 7. Kelvin blackbody temperature tests
    // -----------------------------------------------------------------------

    #[test]
    fn kelvin_blackbody_curve_and_mccamy_roundtrip() {
        // Warm temperatures are reddish (R > B); cool temperatures are bluish (B > R).
        let warm = kelvin_to_srgb(2000.0);
        assert!(warm.r > warm.g && warm.g > warm.b, "2000K should be orange: {warm:?}");

        let candle = kelvin_to_srgb(2700.0);
        assert!(candle.r > candle.b);

        let daylight = kelvin_to_srgb(6504.0);
        assert!(
            daylight.r > 0.9 && daylight.g > 0.9 && daylight.b > 0.9,
            "6504K should be near white: {daylight:?}"
        );

        let sky = kelvin_to_srgb(15_000.0);
        assert!(sky.b > sky.r, "15000K should be bluish: {sky:?}");

        // Monotonic decrease of R/B ratio as temperature increases.
        let mut prev_ratio = f32::INFINITY;
        for &t in &[1800.0, 2500.0, 3500.0, 5000.0, 6500.0, 9000.0, 14_000.0, 22_000.0] {
            let lin = kelvin_to_linear(t);
            let ratio = lin.r / lin.b.max(1e-4);
            assert!(ratio < prev_ratio, "R/B not monotonic at {t}K: {ratio} >= {prev_ratio}");
            prev_ratio = ratio;
        }

        // McCamy CCT estimator roundtrips Kim (2002) Planckian locus closely.
        for &t in &[2700.0_f32, 3200.0, 4000.0, 5000.0, 6504.0, 8000.0, 10_000.0] {
            let (x, y) = kelvin_to_xy(t);
            let xyz = Xyz::from_xyy(x, y, 1.0);
            let est = estimate_cct_mccamy(xyz_to_srgb(xyz)).expect("CCT should be defined");
            assert!(
                (est - t).abs() <= 250.0,
                "McCamy CCT mismatch at {t}K: estimated {est}K"
            );
        }

        // Helland approximation sanity.
        let h_warm = kelvin_to_srgb_helland(2000.0);
        let h_day = kelvin_to_srgb_helland(6500.0);
        let h_cool = kelvin_to_srgb_helland(15_000.0);
        assert!(h_warm.r > h_warm.b);
        assert!(h_day.r > 0.95 && h_day.g > 0.95 && h_day.b > 0.95);
        assert!(h_cool.b > h_cool.r);
        assert!(kelvin_to_srgb(f32::NAN).is_in_gamut());
        assert_eq!(estimate_cct_mccamy(Srgb::BLACK), None);
    }

    // -----------------------------------------------------------------------
    // 8. CVD simulation tests
    // -----------------------------------------------------------------------

    #[test]
    fn cvd_matrices_preserve_neutrals_and_respect_severity() {
        for kind in CvdKind::ALL {
            let m = cvd_matrix(kind);
            for (row_idx, row) in m.iter().enumerate() {
                let sum: f32 = row.iter().sum();
                assert_close_f32(
                    sum,
                    1.0,
                    1e-5,
                    &format!("{} row {row_idx} sum", kind.name()),
                );
            }

            // Severity 0.0 is exact identity; severity 1.0 matches full simulation.
            let sample = Srgb::new(0.85, 0.25, 0.45);
            assert_srgb_close(
                simulate_cvd_srgb_severity(sample, kind, 0.0),
                sample,
                1e-5,
                "severity 0 identity",
            );
            assert_srgb_close(
                simulate_cvd_srgb_severity(sample, kind, 1.0),
                simulate_cvd_srgb(sample, kind),
                1e-6,
                "severity 1 full",
            );

            // Alpha is preserved untouched.
            let rgba = sample.with_alpha(0.37);
            assert_close_f32(
                simulate_cvd_rgba(rgba, kind, 0.75).a,
                0.37,
                1e-6,
                "alpha preserved",
            );

            // Neutral grays stay neutral under every CVD matrix.
            for g in [0.0_f32, 0.2, 0.5, 0.8, 1.0] {
                let gray = Srgb::new(g, g, g);
                let sim = simulate_cvd_srgb(gray, kind);
                assert_srgb_close(sim, gray, 1e-4, "neutral preservation");
            }
        }
    }

    #[test]
    fn cvd_physiological_confusion_and_achromatopsia() {
        // Pure red and pure green become much closer under Protanopia and Deuteranopia
        // than under normal vision.
        let normal_rg = delta_e_ciede2000_srgb(Srgb::RED, Srgb::GREEN);
        let protan_rg = delta_e_ciede2000_srgb(
            simulate_cvd_srgb(Srgb::RED, CvdKind::Protanopia),
            simulate_cvd_srgb(Srgb::GREEN, CvdKind::Protanopia),
        );
        let deutan_rg = delta_e_ciede2000_srgb(
            simulate_cvd_srgb(Srgb::RED, CvdKind::Deuteranopia),
            simulate_cvd_srgb(Srgb::GREEN, CvdKind::Deuteranopia),
        );
        assert!(protan_rg < normal_rg * 0.55, "protan_rg={protan_rg} normal={normal_rg}");
        assert!(deutan_rg < normal_rg * 0.5, "deutan_rg={deutan_rg} normal={normal_rg}");

        // Tritanopia compresses blue vs green dramatically.
        let normal_bg = delta_e_ciede2000_srgb(Srgb::BLUE, Srgb::GREEN);
        let tritan_bg = delta_e_ciede2000_srgb(
            simulate_cvd_srgb(Srgb::BLUE, CvdKind::Tritanopia),
            simulate_cvd_srgb(Srgb::GREEN, CvdKind::Tritanopia),
        );
        assert!(tritan_bg < normal_bg * 0.65, "tritan_bg={tritan_bg} normal={normal_bg}");

        // Achromatopsia collapses every color to its exact WCAG linear luminance.
        for rgb in [Srgb::RED, Srgb::GREEN, Srgb::BLUE, Srgb::new(0.9, 0.4, 0.2)] {
            let sim = simulate_cvd_srgb(rgb, CvdKind::Achromatopsia);
            let expected = linear_channel_to_srgb(relative_luminance(rgb));
            assert_srgb_close(
                sim,
                Srgb::new(expected, expected, expected),
                1e-5,
                "achromatopsia luminance",
            );
        }

        // Display names are populated.
        assert_eq!(format!("{}", CvdKind::Protanopia), "Protanopia");
        assert!(!CvdKind::Tritanopia.description().is_empty());
    }

    // -----------------------------------------------------------------------
    // 9. WCAG contrast helpers
    // -----------------------------------------------------------------------

    #[test]
    fn wcag_luminance_and_contrast_thresholds() {
        assert_close_f32(relative_luminance(Srgb::BLACK), 0.0, 1e-6, "black luma");
        assert_close_f32(relative_luminance(Srgb::WHITE), 1.0, 1e-6, "white luma");
        assert_close_f32(contrast_ratio(Srgb::BLACK, Srgb::WHITE), 21.0, 1e-3, "max contrast");
        assert_close_f32(contrast_ratio(Srgb::WHITE, Srgb::BLACK), 21.0, 1e-3, "sym contrast");
        assert_close_f32(contrast_ratio(Srgb::RED, Srgb::RED), 1.0, 1e-5, "same contrast");

        assert!(meets_wcag_aa(Srgb::BLACK, Srgb::WHITE, false));
        assert!(meets_wcag_aaa(Srgb::BLACK, Srgb::WHITE, false));
        assert!(!meets_wcag_aa(Srgb::new(0.6, 0.6, 0.6), Srgb::WHITE, false));
        assert!(meets_wcag_aa(
            Srgb::new(0.55, 0.55, 0.55),
            Srgb::WHITE,
            true
        ));

        assert_eq!(
            pick_contrasting_text(Srgb::new(0.1, 0.1, 0.1), Srgb::BLACK, Srgb::WHITE),
            Srgb::WHITE
        );
        assert_eq!(
            pick_contrasting_text(Srgb::new(0.95, 0.95, 0.95), Srgb::BLACK, Srgb::WHITE),
            Srgb::BLACK
        );
    }

    // -----------------------------------------------------------------------
    // 10. Trait conversions smoke test
    // -----------------------------------------------------------------------

    #[test]
    fn from_trait_conversions_chain_cleanly() {
        let seed = Srgb::from_hex_u24(0x3A_9B_DC);
        let lin: LinearRgb = seed.into();
        let xyz: Xyz = lin.into();
        let lab: Lab = xyz.into();
        let lch: Lch = lab.into();
        let back_lab: Lab = lch.into();
        let back_srgb: Srgb = back_lab.into();
        assert_srgb_close(back_srgb, seed, 2e-5, "From chain XYZ/Lab/Lch");

        let ok: Oklab = seed.into();
        let oklch: Oklch = ok.into();
        let back_ok: Srgb = oklch.into();
        assert_srgb_close(back_ok, seed, 2e-5, "From chain OKLab/OKLCH");

        let cmyk: Cmyk = seed.into();
        let back_cmyk: Srgb = cmyk.into();
        assert_srgb_close(back_cmyk, seed, 1e-5, "From chain CMYK");

        let hsl: Hsl = seed.into();
        let hsv: Hsv = hsl.into();
        let back_hsv: Srgb = hsv.into();
        assert_srgb_close(back_hsv, seed, 1e-5, "From chain HSL/HSV");
    }
}
