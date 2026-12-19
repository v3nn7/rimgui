// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! `ImPlot`-style scientific colormaps, 2D scalar heatmap rendering, colorbar
//! legends, and marching-squares contour line extraction on [`DrawList`].
//!
//! This module is pure safe Rust with zero external dependencies and zero
//! `unsafe`, `static mut`, or `Rc<RefCell<...>>` usage.
//!
//! # Key items
//!
//! - [`Colormap`]: 9 standard scientific palettes (`Viridis`, `Plasma`,
//!   `Inferno`, `Magma`, `Turbo`, `Coolwarm`, `Gray`, `Hot`, `Jet`).
//! - [`sample_colormap`]: continuous RGB/RGBA sampling with clamping and NaN
//!   safety.
//! - [`HeatmapGrid`]: row-major 2D scalar field with domain bounds, bilinear
//!   sampling, statistics, gradients, flips, transpose, and box blur.
//! - [`draw_heatmap`]: flat or bilinearly smoothed heatmap renderer with cell
//!   gaps, grid lines, border, out-of-range colors, discrete bins, hover
//!   highlight, and optional numeric cell labels.
//! - [`draw_colorbar_legend`]: vertical or horizontal continuous/discrete
//!   colorbar with ticks, labels, and an optional hover value marker.
//! - [`draw_contour_lines`]: marching-squares iso-contour extractor with
//!   center-average saddle disambiguation and polyline stitching.

use crate::draw::{DrawList, FontAtlas};
use crate::types::{Color, DrawFlags, IM_COL32_A_MASK, Rect, Vec2, im_col32};

// ---------------------------------------------------------------------------
// Colormap lookup tables (sRGB in [0.0, 1.0], evenly spaced on t in [0.0, 1.0])
// ---------------------------------------------------------------------------

/// Matplotlib Viridis (11 evenly spaced sRGB stops).
const VIRIDIS_STOPS: &[[f32; 3]] = &[
    [0.267_004, 0.004_874, 0.329_415], // t = 0.0
    [0.282_327, 0.140_926, 0.457_517], // t = 0.1
    [0.253_935, 0.265_254, 0.529_983], // t = 0.2
    [0.206_756, 0.371_758, 0.553_117], // t = 0.3
    [0.163_625, 0.471_133, 0.558_148], // t = 0.4
    [0.127_568, 0.566_949, 0.550_556], // t = 0.5
    [0.134_692, 0.658_636, 0.517_649], // t = 0.6
    [0.266_941, 0.748_751, 0.440_573], // t = 0.7
    [0.477_504, 0.821_444, 0.318_195], // t = 0.8
    [0.741_388, 0.873_449, 0.149_561], // t = 0.9
    [0.993_248, 0.906_157, 0.143_936], // t = 1.0
];

/// Matplotlib Plasma (11 evenly spaced sRGB stops).
const PLASMA_STOPS: &[[f32; 3]] = &[
    [0.050_383, 0.029_803, 0.527_975], // t = 0.0
    [0.254_627, 0.013_882, 0.615_419], // t = 0.1
    [0.417_642, 0.000_564, 0.658_390], // t = 0.2
    [0.562_738, 0.051_545, 0.641_509], // t = 0.3
    [0.692_840, 0.165_141, 0.564_522], // t = 0.4
    [0.798_216, 0.280_197, 0.469_538], // t = 0.5
    [0.881_443, 0.392_529, 0.383_229], // t = 0.6
    [0.949_217, 0.517_763, 0.295_662], // t = 0.7
    [0.988_260, 0.652_325, 0.211_364], // t = 0.8
    [0.988_648, 0.809_579, 0.145_357], // t = 0.9
    [0.940_015, 0.975_158, 0.131_326], // t = 1.0
];

/// Matplotlib Inferno (11 evenly spaced sRGB stops).
const INFERNO_STOPS: &[[f32; 3]] = &[
    [0.001_462, 0.000_466, 0.013_866], // t = 0.0
    [0.087_411, 0.044_556, 0.224_813], // t = 0.1
    [0.258_234, 0.038_571, 0.406_485], // t = 0.2
    [0.416_331, 0.090_203, 0.432_943], // t = 0.3
    [0.578_304, 0.148_039, 0.404_411], // t = 0.4
    [0.735_683, 0.215_906, 0.330_245], // t = 0.5
    [0.865_006, 0.316_822, 0.226_055], // t = 0.6
    [0.954_506, 0.468_744, 0.099_874], // t = 0.7
    [0.987_622, 0.645_320, 0.039_886], // t = 0.8
    [0.964_394, 0.843_848, 0.273_391], // t = 0.9
    [0.988_362, 0.998_364, 0.644_924], // t = 1.0
];

/// Matplotlib Magma (11 evenly spaced sRGB stops).
const MAGMA_STOPS: &[[f32; 3]] = &[
    [0.001_462, 0.000_466, 0.013_866], // t = 0.0
    [0.078_815, 0.054_184, 0.211_667], // t = 0.1
    [0.232_077, 0.059_889, 0.437_695], // t = 0.2
    [0.390_384, 0.100_379, 0.501_864], // t = 0.3
    [0.550_287, 0.161_158, 0.505_719], // t = 0.4
    [0.716_387, 0.214_982, 0.475_290], // t = 0.5
    [0.870_593, 0.289_310, 0.409_039], // t = 0.6
    [0.968_203, 0.446_069, 0.360_016], // t = 0.7
    [0.996_341, 0.660_969, 0.451_160], // t = 0.8
    [0.996_898, 0.816_505, 0.573_698], // t = 0.9
    [0.987_053, 0.991_438, 0.749_504], // t = 1.0
];

/// Google AI Turbo (17 evenly spaced sRGB stops, Anton Mikhailov).
const TURBO_STOPS: &[[f32; 3]] = &[
    [0.189_950, 0.071_760, 0.232_170], // 0/16
    [0.251_070, 0.252_370, 0.633_740], // 1/16
    [0.281_010, 0.464_890, 0.935_560], // 2/16
    [0.236_700, 0.642_120, 0.987_270], // 3/16
    [0.130_490, 0.793_110, 0.896_600], // 4/16
    [0.133_390, 0.903_510, 0.692_970], // 5/16
    [0.336_330, 0.968_590, 0.471_890], // 6/16
    [0.585_250, 0.986_920, 0.264_440], // 7/16
    [0.764_020, 0.946_700, 0.205_980], // 8/16
    [0.907_080, 0.835_930, 0.223_370], // 9/16
    [0.984_190, 0.684_520, 0.208_980], // 10/16
    [0.985_950, 0.517_770, 0.139_460], // 11/16
    [0.923_410, 0.351_510, 0.066_670], // 12/16
    [0.808_760, 0.184_990, 0.017_250], // 13/16
    [0.665_090, 0.088_230, 0.008_250], // 14/16
    [0.549_400, 0.036_920, 0.007_940], // 15/16
    [0.479_600, 0.015_830, 0.010_550], // 16/16
];

/// Moreland Coolwarm diverging palette (11 evenly spaced sRGB stops).
const COOLWARM_STOPS: &[[f32; 3]] = &[
    [0.229_806, 0.298_718, 0.753_683], // t = 0.0
    [0.348_486, 0.464_892, 0.888_688], // t = 0.1
    [0.483_854, 0.622_050, 0.974_808], // t = 0.2
    [0.623_960, 0.750_299, 0.999_907], // t = 0.3
    [0.754_133, 0.834_242, 0.960_949], // t = 0.4
    [0.865_006, 0.865_006, 0.865_006], // t = 0.5 (neutral gray)
    [0.946_909, 0.799_589, 0.727_933], // t = 0.6
    [0.968_203, 0.676_631, 0.562_564], // t = 0.7
    [0.928_880, 0.517_763, 0.402_759], // t = 0.8
    [0.837_163, 0.326_700, 0.264_702], // t = 0.9
    [0.705_673, 0.015_556, 0.150_233], // t = 1.0
];

/// Linear grayscale ramp (black -> white).
const GRAY_STOPS: &[[f32; 3]] = &[
    [0.0, 0.0, 0.0], // t = 0.0
    [1.0, 1.0, 1.0], // t = 1.0
];

/// Classic black-body Hot ramp (black -> red -> yellow -> white at 0, 1/3, 2/3, 1).
const HOT_STOPS: &[[f32; 3]] = &[
    [0.0, 0.0, 0.0], // t = 0.0
    [1.0, 0.0, 0.0], // t = 1/3
    [1.0, 1.0, 0.0], // t = 2/3
    [1.0, 1.0, 1.0], // t = 1.0
];

/// Classic MATLAB/ImPlot Jet rainbow ramp (9 evenly spaced stops at k/8).
const JET_STOPS: &[[f32; 3]] = &[
    [0.0, 0.0, 0.5], // 0/8
    [0.0, 0.0, 1.0], // 1/8
    [0.0, 0.5, 1.0], // 2/8
    [0.0, 1.0, 1.0], // 3/8
    [0.5, 1.0, 0.5], // 4/8
    [1.0, 1.0, 0.0], // 5/8
    [1.0, 0.5, 0.0], // 6/8
    [1.0, 0.0, 0.0], // 7/8
    [0.5, 0.0, 0.0], // 8/8
];

// ---------------------------------------------------------------------------
// Colormap enum and sampling API
// ---------------------------------------------------------------------------

/// Built-in scientific colormap presets matching `ImPlot`'s standard suite.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Colormap {
    /// Perceptually uniform purple-blue-green-yellow palette.
    #[default]
    Viridis,
    /// Perceptually uniform indigo-magenta-orange-yellow palette.
    Plasma,
    /// Perceptually uniform black-purple-orange-yellow palette.
    Inferno,
    /// Perceptually uniform black-violet-rose-cream palette.
    Magma,
    /// High-contrast improved rainbow palette (Mikhailov).
    Turbo,
    /// Diverging blue-neutral-red palette (Moreland).
    Coolwarm,
    /// Linear black-to-white grayscale ramp.
    Gray,
    /// Black-red-yellow-white thermal ramp.
    Hot,
    /// Classic dark-blue to cyan to yellow to dark-red rainbow ramp.
    Jet,
}

impl Colormap {
    /// All built-in colormaps in canonical order.
    pub const ALL: [Self; 9] = [
        Self::Viridis,
        Self::Plasma,
        Self::Inferno,
        Self::Magma,
        Self::Turbo,
        Self::Coolwarm,
        Self::Gray,
        Self::Hot,
        Self::Jet,
    ];

    /// Human-readable display name matching `ImPlot` conventions.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Viridis => "Viridis",
            Self::Plasma => "Plasma",
            Self::Inferno => "Inferno",
            Self::Magma => "Magma",
            Self::Turbo => "Turbo",
            Self::Coolwarm => "Coolwarm",
            Self::Gray => "Gray",
            Self::Hot => "Hot",
            Self::Jet => "Jet",
        }
    }

    /// Returns `true` for perceptually uniform sequential palettes.
    #[inline]
    pub const fn is_perceptually_uniform(self) -> bool {
        matches!(
            self,
            Self::Viridis | Self::Plasma | Self::Inferno | Self::Magma
        )
    }

    /// Returns `true` for diverging palettes centered at `t = 0.5`.
    #[inline]
    pub const fn is_diverging(self) -> bool {
        matches!(self, Self::Coolwarm)
    }

    /// Returns `true` for sequential palettes (monotonic lightness intent).
    #[inline]
    pub const fn is_sequential(self) -> bool {
        matches!(
            self,
            Self::Viridis | Self::Plasma | Self::Inferno | Self::Magma | Self::Gray | Self::Hot
        )
    }

    /// Returns `true` for multi-hue rainbow palettes.
    #[inline]
    pub const fn is_rainbow(self) -> bool {
        matches!(self, Self::Turbo | Self::Jet)
    }

    /// Returns the evenly spaced sRGB control stops defining this colormap.
    #[inline]
    pub const fn stops(self) -> &'static [[f32; 3]] {
        match self {
            Self::Viridis => VIRIDIS_STOPS,
            Self::Plasma => PLASMA_STOPS,
            Self::Inferno => INFERNO_STOPS,
            Self::Magma => MAGMA_STOPS,
            Self::Turbo => TURBO_STOPS,
            Self::Coolwarm => COOLWARM_STOPS,
            Self::Gray => GRAY_STOPS,
            Self::Hot => HOT_STOPS,
            Self::Jet => JET_STOPS,
        }
    }

    /// Samples the colormap at normalized position `t` (clamped to `[0, 1]`).
    ///
    /// Non-finite `t` values (`NaN`) map to `0.0`.
    #[inline]
    pub fn sample_rgb(self, t: f32) -> [f32; 3] {
        sample_stops_rgb(self.stops(), clamp_unit_nan_zero(t))
    }

    /// Samples the colormap with optional reversal (`1.0 - t`).
    #[inline]
    pub fn sample_rgb_reversed(self, t: f32, reversed: bool) -> [f32; 3] {
        let clamped = clamp_unit_nan_zero(t);
        let mapped = if reversed { 1.0 - clamped } else { clamped };
        sample_stops_rgb(self.stops(), mapped)
    }

    /// Samples the colormap and returns floating-point `[r, g, b, a]`.
    #[inline]
    pub fn sample_rgba(self, t: f32, alpha: f32) -> [f32; 4] {
        let rgb = self.sample_rgb(t);
        [rgb[0], rgb[1], rgb[2], clamp_unit_nan_zero(alpha)]
    }

    /// Samples the colormap and returns an opaque [`Color`].
    #[inline]
    pub fn sample_color(self, t: f32) -> Color {
        rgb_to_color_u32(self.sample_rgb(t), 255)
    }

    /// Samples the colormap and returns a packed opaque RGBA8 `u32`.
    #[inline]
    pub fn sample_col32(self, t: f32) -> u32 {
        rgb_to_col32(self.sample_rgb(t), 255)
    }

    /// Samples the colormap with explicit packed alpha `0..=255`.
    #[inline]
    pub fn sample_col32_alpha(self, t: f32, alpha: u8) -> u32 {
        rgb_to_col32(self.sample_rgb(t), alpha)
    }

    /// Quantizes `t` into `bins` discrete color bands and returns a [`Color`].
    ///
    /// If `bins <= 1`, returns the continuous sample.
    #[inline]
    pub fn sample_discrete(self, t: f32, bins: usize) -> Color {
        let q = quantize_t(clamp_unit_nan_zero(t), bins);
        self.sample_color(q)
    }

    /// Bakes a packed RGBA8 lookup table of length `steps`.
    ///
    /// Returns an empty `Vec` when `steps == 0`. For `steps == 1`, samples `t = 0.0`.
    pub fn bake_lut(self, steps: usize) -> Vec<u32> {
        if steps == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(steps);
        if steps == 1 {
            out.push(self.sample_col32(0.0));
            return out;
        }
        let denom = (steps - 1) as f32;
        for i in 0..steps {
            out.push(self.sample_col32(i as f32 / denom));
        }
        out
    }

    /// Bakes a flat RGBA8 byte buffer (`steps * 4` bytes) suitable for GPU upload.
    pub fn bake_lut_rgba8(self, steps: usize) -> Vec<u8> {
        if steps == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(steps * 4);
        let denom = if steps > 1 { (steps - 1) as f32 } else { 1.0 };
        for i in 0..steps {
            let t = if steps > 1 { i as f32 / denom } else { 0.0 };
            let rgb = self.sample_rgb(t);
            out.push(f32_to_u8(rgb[0]));
            out.push(f32_to_u8(rgb[1]));
            out.push(f32_to_u8(rgb[2]));
            out.push(255);
        }
        out
    }
}

/// Samples a [`Colormap`] at normalized parameter `t` (clamped to `[0, 1]`).
///
/// Matches `ImPlot::SampleColormap`.
#[inline]
pub fn sample_colormap(colormap: Colormap, t: f32) -> Color {
    colormap.sample_color(t)
}

/// Samples a [`Colormap`] at `t`, returning linear-interpolated sRGB `[r, g, b]`.
#[inline]
pub fn sample_colormap_rgb(colormap: Colormap, t: f32) -> [f32; 3] {
    colormap.sample_rgb(t)
}

/// Samples a [`Colormap`] at `t`, returning a packed opaque `IM_COL32` value.
#[inline]
pub fn sample_colormap_col32(colormap: Colormap, t: f32) -> u32 {
    colormap.sample_col32(t)
}

/// Samples a [`Colormap`] with explicit reversal and alpha channel.
#[inline]
pub fn sample_colormap_col32_ex(colormap: Colormap, t: f32, reversed: bool, alpha: u8) -> u32 {
    rgb_to_col32(colormap.sample_rgb_reversed(t, reversed), alpha)
}

/// Normalizes `value` into `[v_min, v_max]` linearly and samples `colormap`.
#[inline]
pub fn sample_colormap_range(colormap: Colormap, value: f32, v_min: f32, v_max: f32) -> Color {
    let t = ValueScale::Linear.normalize(value, v_min, v_max);
    colormap.sample_color(t)
}

/// Linearly interpolates two packed `IM_COL32` RGBA8 colors.
#[inline]
pub fn lerp_color_u32(a: u32, b: u32, t: f32) -> u32 {
    let u = clamp_unit_nan_zero(t);
    let inv = 1.0 - u;
    let ar = (a & 0xFF) as f32;
    let ag = ((a >> 8) & 0xFF) as f32;
    let ab = ((a >> 16) & 0xFF) as f32;
    let aa = ((a >> 24) & 0xFF) as f32;

    let br = (b & 0xFF) as f32;
    let bg = ((b >> 8) & 0xFF) as f32;
    let bb = ((b >> 16) & 0xFF) as f32;
    let ba = ((b >> 24) & 0xFF) as f32;

    let r = (ar * inv + br * u + 0.5).clamp(0.0, 255.0) as u8;
    let g = (ag * inv + bg * u + 0.5).clamp(0.0, 255.0) as u8;
    let bl = (ab * inv + bb * u + 0.5).clamp(0.0, 255.0) as u8;
    let al = (aa * inv + ba * u + 0.5).clamp(0.0, 255.0) as u8;
    im_col32(r, g, bl, al)
}

/// Computes WCAG 2.x relative luminance of an sRGB triple in `[0, 1]`.
#[inline]
pub fn relative_luminance_rgb(rgb: [f32; 3]) -> f32 {
    fn channel_to_linear(c: f32) -> f32 {
        let s = c.clamp(0.0, 1.0);
        if s <= 0.040_45 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }
    0.212_6 * channel_to_linear(rgb[0])
        + 0.715_2 * channel_to_linear(rgb[1])
        + 0.072_2 * channel_to_linear(rgb[2])
}

/// Chooses dark or light text color for maximum legibility on `bg_rgb`.
#[inline]
pub fn contrasting_label_color(bg_rgb: [f32; 3]) -> u32 {
    if relative_luminance_rgb(bg_rgb) > 0.36 {
        im_col32(18, 18, 22, 240)
    } else {
        im_col32(246, 246, 250, 245)
    }
}

// ---------------------------------------------------------------------------
// Value scaling & normalization
// ---------------------------------------------------------------------------

/// Mapping mode between scalar data values and normalized colormap coordinate `t`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum ValueScale {
    /// Standard affine mapping `[v_min, v_max] -> [0, 1]`.
    #[default]
    Linear,
    /// Logarithmic mapping for strictly positive ranges.
    Log,
    /// Symmetric logarithmic mapping with linear threshold around zero.
    SymLog(f32),
    /// Piecewise linear diverging mapping pinning `center` to `t = 0.5`.
    Diverging { center: f32 },
}

impl ValueScale {
    /// Maps a scalar `value` into normalized `[0.0, 1.0]` space.
    ///
    /// Returns `f32::NAN` when `value` itself is `NaN`. Degenerate ranges map to `0.5`.
    pub fn normalize(self, value: f32, v_min: f32, v_max: f32) -> f32 {
        if value.is_nan() {
            return f32::NAN;
        }
        let raw = self.normalize_unclamped(value, v_min, v_max);
        if raw.is_nan() {
            0.5
        } else {
            raw.clamp(0.0, 1.0)
        }
    }

    /// Maps a scalar `value` without clamping to `[0, 1]`, allowing out-of-range checks.
    pub fn normalize_unclamped(self, value: f32, v_min: f32, v_max: f32) -> f32 {
        if value.is_nan() {
            return f32::NAN;
        }
        match self {
            Self::Linear => {
                let span = v_max - v_min;
                if span.abs() <= f32::EPSILON {
                    0.5
                } else {
                    (value - v_min) / span
                }
            }
            Self::Log => {
                let lo = v_min.max(1e-30);
                let hi = v_max.max(lo * (1.0 + 1e-6));
                let l_lo = lo.ln();
                let l_hi = hi.ln();
                let span = l_hi - l_lo;
                if span.abs() <= f32::EPSILON {
                    0.5
                } else if value <= 0.0 {
                    -1.0
                } else {
                    (value.ln() - l_lo) / span
                }
            }
            Self::SymLog(thresh) => {
                let k = thresh.abs().max(1e-12);
                let s_min = symlog_fwd(v_min, k);
                let s_max = symlog_fwd(v_max, k);
                let span = s_max - s_min;
                if span.abs() <= f32::EPSILON {
                    0.5
                } else {
                    (symlog_fwd(value, k) - s_min) / span
                }
            }
            Self::Diverging { center } => {
                if value <= center {
                    let span = center - v_min;
                    if span.abs() <= f32::EPSILON {
                        0.5
                    } else {
                        0.5 * (value - v_min) / span
                    }
                } else {
                    let span = v_max - center;
                    if span.abs() <= f32::EPSILON {
                        0.5
                    } else {
                        0.5 + 0.5 * (value - center) / span
                    }
                }
            }
        }
    }

    /// Inverse of [`Self::normalize`]: converts `t` in `[0, 1]` back to data space.
    pub fn denormalize(self, t: f32, v_min: f32, v_max: f32) -> f32 {
        let u = clamp_unit_nan_zero(t);
        match self {
            Self::Linear => v_min + (v_max - v_min) * u,
            Self::Log => {
                let lo = v_min.max(1e-30);
                let hi = v_max.max(lo);
                (lo.ln() + (hi.ln() - lo.ln()) * u).exp()
            }
            Self::SymLog(thresh) => {
                let k = thresh.abs().max(1e-12);
                let s_min = symlog_fwd(v_min, k);
                let s_max = symlog_fwd(v_max, k);
                symlog_inv(s_min + (s_max - s_min) * u, k)
            }
            Self::Diverging { center } => {
                if u <= 0.5 {
                    v_min + (center - v_min) * (u * 2.0)
                } else {
                    center + (v_max - center) * ((u - 0.5) * 2.0)
                }
            }
        }
    }
}

#[inline]
fn symlog_fwd(x: f32, thresh: f32) -> f32 {
    x.signum() * (1.0 + x.abs() / thresh).ln()
}

#[inline]
fn symlog_inv(y: f32, thresh: f32) -> f32 {
    y.signum() * thresh * (y.abs().exp() - 1.0)
}

// ---------------------------------------------------------------------------
// HeatmapGrid
// ---------------------------------------------------------------------------

/// Summary statistics over finite values in a [`HeatmapGrid`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct HeatmapStats {
    /// Minimum finite value (`0.0` if no finite values exist).
    pub min: f32,
    /// Maximum finite value (`0.0` if no finite values exist).
    pub max: f32,
    /// Arithmetic mean of finite values.
    pub mean: f32,
    /// Population standard deviation of finite values.
    pub std_dev: f32,
    /// Count of finite cells (`is_finite()`).
    pub finite_count: usize,
    /// Count of non-finite cells (`NaN`, `+inf`, `-inf`).
    pub non_finite_count: usize,
}

/// Color-mapping parameters used by [`HeatmapGrid::to_rgba8`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HeatmapColorOptions {
    pub scale: ValueScale,
    pub reverse_colormap: bool,
    pub alpha: u8,
    pub nan_color: u32,
    pub below_color: Option<u32>,
    pub above_color: Option<u32>,
    pub discrete_bins: usize,
}

impl Default for HeatmapColorOptions {
    fn default() -> Self {
        Self {
            scale: ValueScale::Linear,
            reverse_colormap: false,
            alpha: 255,
            nan_color: im_col32(80, 0, 80, 255),
            below_color: None,
            above_color: None,
            discrete_bins: 0,
        }
    }
}

/// Row-major 2D scalar data grid with optional domain coordinate bounds.
///
/// Elements are addressed as `values[row * cols + col]`.
#[derive(Clone, Debug, PartialEq)]
pub struct HeatmapGrid {
    rows: usize,
    cols: usize,
    values: Vec<f32>,
    x_min: f32,
    x_max: f32,
    y_min: f32,
    y_max: f32,
}

impl HeatmapGrid {
    /// Creates a grid from a row-major `Vec<f32>`.
    ///
    /// Returns `None` if `rows.checked_mul(cols) != Some(values.len())`.
    pub fn new(rows: usize, cols: usize, values: Vec<f32>) -> Option<Self> {
        let expected = rows.checked_mul(cols)?;
        if values.len() != expected {
            return None;
        }
        Some(Self {
            rows,
            cols,
            values,
            x_min: 0.0,
            x_max: cols as f32,
            y_min: 0.0,
            y_max: rows as f32,
        })
    }

    /// Creates a `rows x cols` grid filled with `fill`.
    pub fn filled(rows: usize, cols: usize, fill: f32) -> Self {
        let len = rows.checked_mul(cols).expect("HeatmapGrid size overflow");
        Self {
            rows,
            cols,
            values: vec![fill; len],
            x_min: 0.0,
            x_max: cols as f32,
            y_min: 0.0,
            y_max: rows as f32,
        }
    }

    /// Creates a `rows x cols` grid filled with zeros.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::filled(rows, cols, 0.0)
    }

    /// Constructs a grid by evaluating `f(row, col)` for every cell.
    pub fn from_fn<F>(rows: usize, cols: usize, mut f: F) -> Self
    where
        F: FnMut(usize, usize) -> f32,
    {
        let len = rows.checked_mul(cols).expect("HeatmapGrid size overflow");
        let mut values = Vec::with_capacity(len);
        for r in 0..rows {
            for c in 0..cols {
                values.push(f(r, c));
            }
        }
        Self {
            rows,
            cols,
            values,
            x_min: 0.0,
            x_max: cols as f32,
            y_min: 0.0,
            y_max: rows as f32,
        }
    }

    /// Constructs a grid by sampling `f(x, y)` at cell centers across a domain.
    pub fn from_domain_fn<F>(
        rows: usize,
        cols: usize,
        x_min: f32,
        x_max: f32,
        y_min: f32,
        y_max: f32,
        mut f: F,
    ) -> Self
    where
        F: FnMut(f32, f32) -> f32,
    {
        let len = rows.checked_mul(cols).expect("HeatmapGrid size overflow");
        let mut values = Vec::with_capacity(len);
        let dx = if cols > 0 {
            (x_max - x_min) / cols as f32
        } else {
            0.0
        };
        let dy = if rows > 0 {
            (y_max - y_min) / rows as f32
        } else {
            0.0
        };
        for r in 0..rows {
            let y = y_min + (r as f32 + 0.5) * dy;
            for c in 0..cols {
                let x = x_min + (c as f32 + 0.5) * dx;
                values.push(f(x, y));
            }
        }
        Self {
            rows,
            cols,
            values,
            x_min,
            x_max,
            y_min,
            y_max,
        }
    }

    /// Generates a smooth multi-peak synthetic Gaussian test field.
    pub fn gaussian_peaks(rows: usize, cols: usize) -> Self {
        Self::from_domain_fn(rows, cols, -3.0, 3.0, -3.0, 3.0, |x, y| {
            let p1 = 3.0 * (1.0 - x).powi(2) * (-(x * x) - (y + 1.0).powi(2)).exp();
            let p2 = -10.0 * (x / 5.0 - x.powi(3) - y.powi(5)) * (-(x * x) - y * y).exp();
            let p3 = -(1.0 / 3.0) * (-(x + 1.0).powi(2) - y * y).exp();
            p1 + p2 + p3
        })
    }

    /// Sets custom domain coordinate bounds `(x_min, x_max, y_min, y_max)`.
    #[inline]
    pub fn with_domain(mut self, x_min: f32, x_max: f32, y_min: f32, y_max: f32) -> Self {
        self.x_min = x_min;
        self.x_max = x_max;
        self.y_min = y_min;
        self.y_max = y_max;
        self
    }

    /// Number of rows in the grid.
    #[inline]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns in the grid.
    #[inline]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Total number of cells (`rows * cols`).
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` when either dimension is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    /// Immutable view of the backing row-major buffer.
    #[inline]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Mutable view of the backing row-major buffer.
    #[inline]
    pub fn values_mut(&mut self) -> &mut [f32] {
        &mut self.values
    }

    /// Returns domain bounds `(x_min, x_max, y_min, y_max)`.
    #[inline]
    pub const fn domain(&self) -> (f32, f32, f32, f32) {
        (self.x_min, self.x_max, self.y_min, self.y_max)
    }

    /// Returns the value at `(row, col)` if in bounds.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<f32> {
        if row < self.rows && col < self.cols {
            Some(self.values[row * self.cols + col])
        } else {
            None
        }
    }

    /// Returns the value at `(row, col)` clamping indices to grid edges.
    ///
    /// Returns `f32::NAN` if the grid is empty.
    #[inline]
    pub fn get_clamped(&self, row: isize, col: isize) -> f32 {
        if self.is_empty() {
            return f32::NAN;
        }
        let r = row.clamp(0, (self.rows - 1) as isize) as usize;
        let c = col.clamp(0, (self.cols - 1) as isize) as usize;
        self.values[r * self.cols + c]
    }

    /// Sets the value at `(row, col)`. Returns `false` if out of bounds.
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: f32) -> bool {
        if row < self.rows && col < self.cols {
            self.values[row * self.cols + col] = value;
            true
        } else {
            false
        }
    }

    /// Returns a contiguous slice covering `row`.
    #[inline]
    pub fn row_slice(&self, row: usize) -> Option<&[f32]> {
        if row < self.rows {
            let start = row * self.cols;
            Some(&self.values[start..start + self.cols])
        } else {
            None
        }
    }

    /// Computes the domain-space center of cell `(row, col)`.
    #[inline]
    pub fn cell_center_domain(&self, row: usize, col: usize) -> Vec2 {
        if self.is_empty() {
            return Vec2::new(self.x_min, self.y_min);
        }
        let u = (col as f32 + 0.5) / self.cols as f32;
        let v = (row as f32 + 0.5) / self.rows as f32;
        Vec2::new(
            self.x_min + (self.x_max - self.x_min) * u,
            self.y_min + (self.y_max - self.y_min) * v,
        )
    }

    /// Bilinearly samples normalized coordinates `(u, v)` in `[0, 1] x [0, 1]`.
    ///
    /// Samples are mapped to cell centers so `u = 0.5 / cols` hits column 0
    /// and `u = 1 - 0.5 / cols` hits column `cols - 1`, clamping at edges.
    pub fn sample_bilinear(&self, u: f32, v: f32) -> f32 {
        if self.is_empty() || u.is_nan() || v.is_nan() {
            return f32::NAN;
        }
        let fx = (u.clamp(0.0, 1.0) * self.cols as f32 - 0.5).clamp(0.0, (self.cols - 1) as f32);
        let fy = (v.clamp(0.0, 1.0) * self.rows as f32 - 0.5).clamp(0.0, (self.rows - 1) as f32);

        let c0 = fx.floor() as usize;
        let r0 = fy.floor() as usize;
        let c1 = (c0 + 1).min(self.cols - 1);
        let r1 = (r0 + 1).min(self.rows - 1);

        let tx = fx - c0 as f32;
        let ty = fy - r0 as f32;

        let v00 = self.values[r0 * self.cols + c0];
        let v10 = self.values[r0 * self.cols + c1];
        let v01 = self.values[r1 * self.cols + c0];
        let v11 = self.values[r1 * self.cols + c1];

        let top = v00 + (v10 - v00) * tx;
        let bot = v01 + (v11 - v01) * tx;
        top + (bot - top) * ty
    }

    /// Bilinearly samples domain coordinates `(x, y)` inside `self.domain()`.
    pub fn sample_bilinear_domain(&self, x: f32, y: f32) -> f32 {
        let sx = self.x_max - self.x_min;
        let sy = self.y_max - self.y_min;
        let u = if sx.abs() <= f32::EPSILON {
            0.5
        } else {
            (x - self.x_min) / sx
        };
        let v = if sy.abs() <= f32::EPSILON {
            0.5
        } else {
            (y - self.y_min) / sy
        };
        self.sample_bilinear(u, v)
    }

    /// Returns `(min, max)` over finite values, or `None` if no finite values exist.
    pub fn min_max(&self) -> Option<(f32, f32)> {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut found = false;
        for &v in &self.values {
            if v.is_finite() {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
                found = true;
            }
        }
        if found { Some((min_v, max_v)) } else { None }
    }

    /// Computes summary statistics across finite values in the grid.
    pub fn stats(&self) -> HeatmapStats {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut sum = 0.0_f64;
        let mut finite_count = 0_usize;
        let mut non_finite_count = 0_usize;

        for &v in &self.values {
            if v.is_finite() {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
                sum += v as f64;
                finite_count += 1;
            } else {
                non_finite_count += 1;
            }
        }

        if finite_count == 0 {
            return HeatmapStats {
                min: 0.0,
                max: 0.0,
                mean: 0.0,
                std_dev: 0.0,
                finite_count: 0,
                non_finite_count,
            };
        }

        let mean = sum / finite_count as f64;
        let mut var_sum = 0.0_f64;
        for &v in &self.values {
            if v.is_finite() {
                let d = v as f64 - mean;
                var_sum += d * d;
            }
        }
        let std_dev = (var_sum / finite_count as f64).sqrt() as f32;

        HeatmapStats {
            min: min_v,
            max: max_v,
            mean: mean as f32,
            std_dev,
            finite_count,
            non_finite_count,
        }
    }

    /// Returns a safe non-degenerate `(v_min, v_max)` range for rendering.
    pub fn auto_range(&self) -> (f32, f32) {
        match self.min_max() {
            Some((lo, hi)) if (hi - lo).abs() > f32::EPSILON => (lo, hi),
            Some((lo, _)) => (lo - 0.5, lo + 0.5),
            None => (0.0, 1.0),
        }
    }

    /// Returns the transposed grid (`cols x rows`) with swapped domain axes.
    pub fn transpose(&self) -> Self {
        let mut values = vec![0.0_f32; self.values.len()];
        for r in 0..self.rows {
            for c in 0..self.cols {
                values[c * self.rows + r] = self.values[r * self.cols + c];
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            values,
            x_min: self.y_min,
            x_max: self.y_max,
            y_min: self.x_min,
            y_max: self.x_max,
        }
    }

    /// Returns a copy with rows reversed vertically.
    pub fn flip_vertical(&self) -> Self {
        let mut values = vec![0.0_f32; self.values.len()];
        for r in 0..self.rows {
            let src = (self.rows - 1 - r) * self.cols;
            let dst = r * self.cols;
            values[dst..dst + self.cols].copy_from_slice(&self.values[src..src + self.cols]);
        }
        Self {
            rows: self.rows,
            cols: self.cols,
            values,
            x_min: self.x_min,
            x_max: self.x_max,
            y_min: self.y_min,
            y_max: self.y_max,
        }
    }

    /// Returns a copy with columns reversed horizontally.
    pub fn flip_horizontal(&self) -> Self {
        let mut values = vec![0.0_f32; self.values.len()];
        for r in 0..self.rows {
            let base = r * self.cols;
            for c in 0..self.cols {
                values[base + c] = self.values[base + (self.cols - 1 - c)];
            }
        }
        Self {
            rows: self.rows,
            cols: self.cols,
            values,
            x_min: self.x_min,
            x_max: self.x_max,
            y_min: self.y_min,
            y_max: self.y_max,
        }
    }

    /// Applies a clamped box blur kernel of half-width `radius`, ignoring non-finite samples.
    pub fn box_blur(&self, radius: usize) -> Self {
        if radius == 0 || self.is_empty() {
            return self.clone();
        }
        let rad = radius as isize;
        let mut values = Vec::with_capacity(self.values.len());
        for r in 0..self.rows as isize {
            for c in 0..self.cols as isize {
                let mut sum = 0.0_f32;
                let mut count = 0_usize;
                for dr in -rad..=rad {
                    for dc in -rad..=rad {
                        let v = self.get_clamped(r + dr, c + dc);
                        if v.is_finite() {
                            sum += v;
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    values.push(sum / count as f32);
                } else {
                    values.push(f32::NAN);
                }
            }
        }
        Self {
            rows: self.rows,
            cols: self.cols,
            values,
            x_min: self.x_min,
            x_max: self.x_max,
            y_min: self.y_min,
            y_max: self.y_max,
        }
    }

    /// Computes finite-difference gradient `(df/dx, df/dy)` at cell `(row, col)`.
    ///
    /// Uses central differences in the interior and one-sided differences at edges.
    pub fn gradient_at(&self, row: usize, col: usize) -> Vec2 {
        if self.is_empty() || row >= self.rows || col >= self.cols {
            return Vec2::ZERO;
        }
        let dx_step = (self.x_max - self.x_min) / self.cols.max(1) as f32;
        let dy_step = (self.y_max - self.y_min) / self.rows.max(1) as f32;

        let gx = if self.cols < 2 || dx_step.abs() <= f32::EPSILON {
            0.0
        } else if col == 0 {
            (self.values[row * self.cols + 1] - self.values[row * self.cols]) / dx_step
        } else if col == self.cols - 1 {
            (self.values[row * self.cols + col] - self.values[row * self.cols + col - 1]) / dx_step
        } else {
            (self.values[row * self.cols + col + 1] - self.values[row * self.cols + col - 1])
                / (2.0 * dx_step)
        };

        let gy = if self.rows < 2 || dy_step.abs() <= f32::EPSILON {
            0.0
        } else if row == 0 {
            (self.values[self.cols + col] - self.values[col]) / dy_step
        } else if row == self.rows - 1 {
            (self.values[row * self.cols + col] - self.values[(row - 1) * self.cols + col])
                / dy_step
        } else {
            (self.values[(row + 1) * self.cols + col] - self.values[(row - 1) * self.cols + col])
                / (2.0 * dy_step)
        };

        Vec2::new(gx, gy)
    }

    /// Computes a grid containing the gradient magnitude `sqrt(gx^2 + gy^2)` per cell.
    pub fn gradient_magnitude_grid(&self) -> Self {
        Self::from_fn(self.rows, self.cols, |r, c| self.gradient_at(r, c).length())
            .with_domain(self.x_min, self.x_max, self.y_min, self.y_max)
    }

    /// Hit-tests a screen position `pos` against a rendered heatmap `rect`.
    pub fn hit_test_cell(&self, rect: Rect, pos: Vec2, flip_y: bool) -> Option<HeatmapCellHit> {
        if self.is_empty() || rect.is_empty() || !rect.contains(pos) {
            return None;
        }
        let u = ((pos.x - rect.min.x) / rect.width()).clamp(0.0, 1.0 - f32::EPSILON);
        let v_screen = ((pos.y - rect.min.y) / rect.height()).clamp(0.0, 1.0 - f32::EPSILON);

        let col = ((u * self.cols as f32) as usize).min(self.cols - 1);
        let row_screen = ((v_screen * self.rows as f32) as usize).min(self.rows - 1);
        let row = if flip_y {
            self.rows - 1 - row_screen
        } else {
            row_screen
        };

        let cell_w = rect.width() / self.cols as f32;
        let cell_h = rect.height() / self.rows as f32;
        let cell_min = Vec2::new(
            rect.min.x + col as f32 * cell_w,
            rect.min.y + row_screen as f32 * cell_h,
        );
        let cell_rect = Rect::from_pos_size(cell_min, Vec2::new(cell_w, cell_h));

        Some(HeatmapCellHit {
            row,
            col,
            value: self.values[row * self.cols + col],
            rect: cell_rect,
            domain_pos: self.cell_center_domain(row, col),
        })
    }

    /// Rasterizes the grid into a tightly packed RGBA8 byte buffer (`rows * cols * 4`).
    pub fn to_rgba8(
        &self,
        colormap: Colormap,
        v_min: f32,
        v_max: f32,
        opts: HeatmapColorOptions,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.values.len() * 4);
        for &val in &self.values {
            let col = map_value_to_col32(
                val,
                v_min,
                v_max,
                colormap,
                opts.scale,
                opts.reverse_colormap,
                opts.alpha,
                opts.nan_color,
                opts.below_color,
                opts.above_color,
                opts.discrete_bins,
            );
            out.push((col & 0xFF) as u8);
            out.push(((col >> 8) & 0xFF) as u8);
            out.push(((col >> 16) & 0xFF) as u8);
            out.push(((col >> 24) & 0xFF) as u8);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Heatmap rendering
// ---------------------------------------------------------------------------

/// Configuration options for [`draw_heatmap`] and [`draw_heatmap_with_atlas`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HeatmapOptions {
    /// Colormap used to map scalar values to colors.
    pub colormap: Colormap,
    /// Optional explicit lower bound; `None` auto-ranges from finite data.
    pub v_min: Option<f32>,
    /// Optional explicit upper bound; `None` auto-ranges from finite data.
    pub v_max: Option<f32>,
    /// Value normalization mode.
    pub scale: ValueScale,
    /// Reverses the colormap direction (`t -> 1.0 - t`).
    pub reverse_colormap: bool,
    /// When `true`, row `0` renders at the bottom (mathematical Y-up plots).
    pub flip_y: bool,
    /// When `true`, shades each cell with bilinear corner vertex colors.
    pub smooth: bool,
    /// Global alpha multiplier (`0..=255`) for mapped cell colors.
    pub alpha: u8,
    /// Fill color used for `NaN` and infinite cells.
    pub nan_color: u32,
    /// Optional fill color for values strictly below `v_min`.
    pub below_color: Option<u32>,
    /// Optional fill color for values strictly above `v_max`.
    pub above_color: Option<u32>,
    /// Pixel inset gap between adjacent cells (`0.0` for seamless tiling).
    pub cell_gap: f32,
    /// Optional overlay color for internal grid lines.
    pub grid_line_color: Option<u32>,
    /// Stroke thickness for internal grid lines.
    pub grid_line_thickness: f32,
    /// Optional outer frame border color.
    pub border_color: Option<u32>,
    /// Stroke thickness for the outer frame border.
    pub border_thickness: f32,
    /// Enables numeric cell value labels (rendered by [`draw_heatmap_with_atlas`]).
    pub show_labels: bool,
    /// Number of decimal digits for cell labels.
    pub label_decimals: usize,
    /// Explicit label color; `None` selects high-contrast light/dark automatically.
    pub label_color_override: Option<u32>,
    /// Minimum cell dimensions required before emitting a cell label.
    pub min_label_cell_size: Vec2,
    /// Quantizes the colormap into discrete bins (`0` = continuous).
    pub discrete_bins: usize,
    /// Optional hovered `(row, col)` cell highlighted with a border outline.
    pub hover_highlight_cell: Option<(usize, usize)>,
    /// Stroke color for the hover highlight outline.
    pub hover_highlight_color: u32,
    /// Stroke thickness for the hover highlight outline.
    pub hover_highlight_thickness: f32,
}

impl Default for HeatmapOptions {
    fn default() -> Self {
        Self {
            colormap: Colormap::Viridis,
            v_min: None,
            v_max: None,
            scale: ValueScale::Linear,
            reverse_colormap: false,
            flip_y: false,
            smooth: false,
            alpha: 255,
            nan_color: im_col32(64, 0, 64, 255),
            below_color: None,
            above_color: None,
            cell_gap: 0.0,
            grid_line_color: None,
            grid_line_thickness: 1.0,
            border_color: Some(im_col32(180, 180, 190, 220)),
            border_thickness: 1.0,
            show_labels: false,
            label_decimals: 2,
            label_color_override: None,
            min_label_cell_size: Vec2::new(28.0, 16.0),
            discrete_bins: 0,
            hover_highlight_cell: None,
            hover_highlight_color: im_col32(255, 255, 255, 255),
            hover_highlight_thickness: 2.0,
        }
    }
}

/// Result of hit-testing a pointer against a rendered heatmap rectangle.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HeatmapCellHit {
    pub row: usize,
    pub col: usize,
    pub value: f32,
    pub rect: Rect,
    pub domain_pos: Vec2,
}

/// Diagnostic summary returned by [`draw_heatmap`] and [`draw_heatmap_with_atlas`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct HeatmapRenderReport {
    pub cells_drawn: usize,
    pub non_finite_cells: usize,
    pub v_min: f32,
    pub v_max: f32,
    pub labels_drawn: usize,
    pub clipped_out: usize,
}

/// Draws a 2D scalar heatmap inside `rect` on `draw_list`.
pub fn draw_heatmap(
    draw_list: &mut DrawList,
    rect: Rect,
    grid: &HeatmapGrid,
    opts: &HeatmapOptions,
) -> HeatmapRenderReport {
    draw_heatmap_internal(draw_list, None, rect, grid, opts)
}

/// Draws a 2D scalar heatmap inside `rect` on `draw_list`, emitting cell text
/// labels with `atlas` when `opts.show_labels` is enabled.
pub fn draw_heatmap_with_atlas(
    draw_list: &mut DrawList,
    atlas: &FontAtlas,
    rect: Rect,
    grid: &HeatmapGrid,
    opts: &HeatmapOptions,
) -> HeatmapRenderReport {
    draw_heatmap_internal(draw_list, Some(atlas), rect, grid, opts)
}

fn draw_heatmap_internal(
    draw_list: &mut DrawList,
    atlas: Option<&FontAtlas>,
    rect: Rect,
    grid: &HeatmapGrid,
    opts: &HeatmapOptions,
) -> HeatmapRenderReport {
    let (auto_min, auto_max) = grid.auto_range();
    let v_min = opts.v_min.unwrap_or(auto_min);
    let v_max = opts.v_max.unwrap_or(auto_max);

    let mut report = HeatmapRenderReport {
        cells_drawn: 0,
        non_finite_cells: 0,
        v_min,
        v_max,
        labels_drawn: 0,
        clipped_out: 0,
    };

    if grid.is_empty() || rect.is_empty() {
        return report;
    }

    let cell_w = rect.width() / grid.cols() as f32;
    let cell_h = rect.height() / grid.rows() as f32;
    let half_gap = (opts.cell_gap.max(0.0) * 0.5).min(cell_w.min(cell_h) * 0.45);
    let clip = draw_list.current_clip_rect();

    for r in 0..grid.rows() {
        let row_screen = if opts.flip_y {
            grid.rows() - 1 - r
        } else {
            r
        };
        let y0 = rect.min.y + row_screen as f32 * cell_h + half_gap;
        let y1 = rect.min.y + (row_screen + 1) as f32 * cell_h - half_gap;

        for c in 0..grid.cols() {
            let x0 = rect.min.x + c as f32 * cell_w + half_gap;
            let x1 = rect.min.x + (c + 1) as f32 * cell_w - half_gap;
            let cell_rect = Rect::from_coords(x0, y0, x1, y1);

            if !cell_rect.overlaps(clip) {
                report.clipped_out += 1;
                continue;
            }

            let val = grid.values[r * grid.cols + c];
            if !val.is_finite() {
                report.non_finite_cells += 1;
            }

            let base_col = map_value_to_col32(
                val,
                v_min,
                v_max,
                opts.colormap,
                opts.scale,
                opts.reverse_colormap,
                opts.alpha,
                opts.nan_color,
                opts.below_color,
                opts.above_color,
                opts.discrete_bins,
            );

            if opts.smooth && val.is_finite() {
                let (v_tl, v_tr, v_br, v_bl) = corner_values_for_cell(grid, r, c, opts.flip_y);
                let col_tl = map_corner(v_tl, val, v_min, v_max, opts);
                let col_tr = map_corner(v_tr, val, v_min, v_max, opts);
                let col_br = map_corner(v_br, val, v_min, v_max, opts);
                let col_bl = map_corner(v_bl, val, v_min, v_max, opts);
                draw_list.add_rect_filled_multi_color(
                    cell_rect.min,
                    cell_rect.max,
                    col_tl,
                    col_tr,
                    col_br,
                    col_bl,
                );
            } else {
                draw_list.add_rect_filled(cell_rect.min, cell_rect.max, base_col);
            }

            report.cells_drawn += 1;

            if opts.show_labels
                && let Some(font) = atlas
                && cell_w >= opts.min_label_cell_size.x
                && cell_h >= opts.min_label_cell_size.y
            {
                let text = format_compact_value(val, opts.label_decimals);
                let text_size = font.calc_text_size(&text);
                let text_pos = Vec2::new(
                    cell_rect.center().x - text_size.x * 0.5,
                    cell_rect.center().y - text_size.y * 0.5,
                );
                let label_col = opts.label_color_override.unwrap_or_else(|| {
                    let bg = [
                        (base_col & 0xFF) as f32 / 255.0,
                        ((base_col >> 8) & 0xFF) as f32 / 255.0,
                        ((base_col >> 16) & 0xFF) as f32 / 255.0,
                    ];
                    contrasting_label_color(bg)
                });
                draw_list.add_text_with_atlas(font, text_pos, label_col, &text);
                report.labels_drawn += 1;
            }
        }
    }

    if let Some(grid_col) = opts.grid_line_color
        && (grid_col & IM_COL32_A_MASK) != 0
        && opts.grid_line_thickness > 0.0
    {
        for c in 1..grid.cols() {
            let x = rect.min.x + c as f32 * cell_w;
            draw_list.add_line(
                Vec2::new(x, rect.min.y),
                Vec2::new(x, rect.max.y),
                grid_col,
                opts.grid_line_thickness,
            );
        }
        for r in 1..grid.rows() {
            let y = rect.min.y + r as f32 * cell_h;
            draw_list.add_line(
                Vec2::new(rect.min.x, y),
                Vec2::new(rect.max.x, y),
                grid_col,
                opts.grid_line_thickness,
            );
        }
    }

    if let Some((hr, hc)) = opts.hover_highlight_cell
        && hr < grid.rows()
        && hc < grid.cols()
        && (opts.hover_highlight_color & IM_COL32_A_MASK) != 0
        && opts.hover_highlight_thickness > 0.0
    {
        let row_screen = if opts.flip_y {
            grid.rows() - 1 - hr
        } else {
            hr
        };
        let p_min = Vec2::new(
            rect.min.x + hc as f32 * cell_w,
            rect.min.y + row_screen as f32 * cell_h,
        );
        let p_max = Vec2::new(p_min.x + cell_w, p_min.y + cell_h);
        draw_list.add_rect_ex(
            p_min,
            p_max,
            opts.hover_highlight_color,
            0.0,
            DrawFlags::NONE,
            opts.hover_highlight_thickness,
        );
    }

    if let Some(border_col) = opts.border_color
        && (border_col & IM_COL32_A_MASK) != 0
        && opts.border_thickness > 0.0
    {
        draw_list.add_rect_ex(
            rect.min,
            rect.max,
            border_col,
            0.0,
            DrawFlags::NONE,
            opts.border_thickness,
        );
    }

    report
}

fn corner_values_for_cell(
    grid: &HeatmapGrid,
    r: usize,
    c: usize,
    flip_y: bool,
) -> (f32, f32, f32, f32) {
    let ri = r as isize;
    let ci = c as isize;
    let fallback = grid.values[r * grid.cols + c];
    let avg_corner = |dr: isize, dc: isize| -> f32 {
        let samples = [
            grid.get_clamped(ri, ci),
            grid.get_clamped(ri, ci + dc),
            grid.get_clamped(ri + dr, ci),
            grid.get_clamped(ri + dr, ci + dc),
        ];
        let mut sum = 0.0_f32;
        let mut count = 0_usize;
        for s in samples {
            if s.is_finite() {
                sum += s;
                count += 1;
            }
        }
        if count > 0 { sum / count as f32 } else { fallback }
    };

    let c_neg_neg = avg_corner(-1, -1);
    let c_neg_pos = avg_corner(-1, 1);
    let c_pos_pos = avg_corner(1, 1);
    let c_pos_neg = avg_corner(1, -1);

    if flip_y {
        // Screen top is higher row index (+1), screen bottom is lower row index (-1).
        (c_pos_neg, c_pos_pos, c_neg_pos, c_neg_neg)
    } else {
        (c_neg_neg, c_neg_pos, c_pos_pos, c_pos_neg)
    }
}

#[inline]
fn map_corner(corner: f32, fallback: f32, v_min: f32, v_max: f32, opts: &HeatmapOptions) -> u32 {
    let v = if corner.is_finite() { corner } else { fallback };
    map_value_to_col32(
        v,
        v_min,
        v_max,
        opts.colormap,
        opts.scale,
        opts.reverse_colormap,
        opts.alpha,
        opts.nan_color,
        opts.below_color,
        opts.above_color,
        opts.discrete_bins,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn map_value_to_col32(
    value: f32,
    v_min: f32,
    v_max: f32,
    colormap: Colormap,
    scale: ValueScale,
    reverse: bool,
    alpha: u8,
    nan_color: u32,
    below_color: Option<u32>,
    above_color: Option<u32>,
    discrete_bins: usize,
) -> u32 {
    if !value.is_finite() {
        return nan_color;
    }
    let t_raw = scale.normalize_unclamped(value, v_min, v_max);
    if t_raw.is_nan() {
        return nan_color;
    }
    if t_raw < 0.0
        && let Some(c) = below_color
    {
        return c;
    }
    if t_raw > 1.0
        && let Some(c) = above_color
    {
        return c;
    }
    let t_clamped = quantize_t(t_raw.clamp(0.0, 1.0), discrete_bins);
    sample_colormap_col32_ex(colormap, t_clamped, reverse, alpha)
}

// ---------------------------------------------------------------------------
// Colorbar legend
// ---------------------------------------------------------------------------

/// Orientation of a colorbar legend strip.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorbarOrientation {
    /// Bottom corresponds to `v_min`, top corresponds to `v_max`.
    #[default]
    Vertical,
    /// Left corresponds to `v_min`, right corresponds to `v_max`.
    Horizontal,
}

/// Configuration for [`draw_colorbar_legend`] and [`draw_colorbar_legend_with_atlas`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColorbarOptions {
    pub colormap: Colormap,
    pub v_min: f32,
    pub v_max: f32,
    pub scale: ValueScale,
    pub orientation: ColorbarOrientation,
    pub reverse_colormap: bool,
    pub alpha: u8,
    /// Number of gradient quads emitted for continuous ramps.
    pub segments: usize,
    /// When `> 0`, renders stepped discrete bands instead of smooth interpolation.
    pub discrete_bins: usize,
    /// Number of tick marks distributed across `[v_min, v_max]`.
    pub tick_count: usize,
    pub tick_length: f32,
    pub tick_color: u32,
    pub tick_thickness: f32,
    pub border_color: u32,
    pub border_thickness: f32,
    pub label_color: u32,
    pub label_decimals: usize,
    pub label_padding: f32,
    pub show_ticks: bool,
    pub show_labels: bool,
    /// Optional indicator line highlighting a specific value (e.g. hovered cell).
    pub marker_value: Option<f32>,
    pub marker_color: u32,
    pub marker_thickness: f32,
}

impl Default for ColorbarOptions {
    fn default() -> Self {
        Self {
            colormap: Colormap::Viridis,
            v_min: 0.0,
            v_max: 1.0,
            scale: ValueScale::Linear,
            orientation: ColorbarOrientation::Vertical,
            reverse_colormap: false,
            alpha: 255,
            segments: 64,
            discrete_bins: 0,
            tick_count: 5,
            tick_length: 5.0,
            tick_color: im_col32(210, 210, 220, 255),
            tick_thickness: 1.0,
            border_color: im_col32(190, 190, 200, 255),
            border_thickness: 1.0,
            label_color: im_col32(230, 230, 238, 255),
            label_decimals: 2,
            label_padding: 4.0,
            show_ticks: true,
            show_labels: true,
            marker_value: None,
            marker_color: im_col32(255, 255, 255, 255),
            marker_thickness: 2.0,
        }
    }
}

/// Computed metadata for a single colorbar tick mark.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorbarTick {
    pub value: f32,
    pub normalized: f32,
    pub pos: Vec2,
    pub label: String,
}

/// Computes tick positions and formatted labels for a colorbar spanning `rect`.
pub fn compute_colorbar_ticks(rect: Rect, opts: &ColorbarOptions) -> Vec<ColorbarTick> {
    if opts.tick_count == 0 || rect.is_empty() {
        return Vec::new();
    }
    let mut ticks = Vec::with_capacity(opts.tick_count);
    for i in 0..opts.tick_count {
        let t = if opts.tick_count == 1 {
            0.5
        } else {
            i as f32 / (opts.tick_count - 1) as f32
        };
        let value = opts.scale.denormalize(t, opts.v_min, opts.v_max);
        let pos = match opts.orientation {
            ColorbarOrientation::Vertical => {
                Vec2::new(rect.max.x, rect.max.y - t * rect.height())
            }
            ColorbarOrientation::Horizontal => {
                Vec2::new(rect.min.x + t * rect.width(), rect.max.y)
            }
        };
        ticks.push(ColorbarTick {
            value,
            normalized: t,
            pos,
            label: format_compact_value(value, opts.label_decimals),
        });
    }
    ticks
}

/// Draws a colorbar legend without requiring a [`FontAtlas`].
///
/// Returns the computed [`ColorbarTick`] descriptors for optional external labeling.
pub fn draw_colorbar_legend(
    draw_list: &mut DrawList,
    rect: Rect,
    opts: &ColorbarOptions,
) -> Vec<ColorbarTick> {
    draw_colorbar_internal(draw_list, None, rect, opts)
}

/// Draws a colorbar legend with tick labels rendered via `atlas`.
pub fn draw_colorbar_legend_with_atlas(
    draw_list: &mut DrawList,
    atlas: &FontAtlas,
    rect: Rect,
    opts: &ColorbarOptions,
) -> Vec<ColorbarTick> {
    draw_colorbar_internal(draw_list, Some(atlas), rect, opts)
}

fn draw_colorbar_internal(
    draw_list: &mut DrawList,
    atlas: Option<&FontAtlas>,
    rect: Rect,
    opts: &ColorbarOptions,
) -> Vec<ColorbarTick> {
    if rect.is_empty() {
        return Vec::new();
    }

    if opts.discrete_bins > 0 {
        let bins = opts.discrete_bins;
        for i in 0..bins {
            let t0 = i as f32 / bins as f32;
            let t1 = (i + 1) as f32 / bins as f32;
            let t_mid = (t0 + t1) * 0.5;
            let col = sample_colormap_col32_ex(
                opts.colormap,
                t_mid,
                opts.reverse_colormap,
                opts.alpha,
            );
            match opts.orientation {
                ColorbarOrientation::Vertical => {
                    let y_bot = rect.max.y - t0 * rect.height();
                    let y_top = rect.max.y - t1 * rect.height();
                    draw_list.add_rect_filled(
                        Vec2::new(rect.min.x, y_top),
                        Vec2::new(rect.max.x, y_bot),
                        col,
                    );
                }
                ColorbarOrientation::Horizontal => {
                    let x0 = rect.min.x + t0 * rect.width();
                    let x1 = rect.min.x + t1 * rect.width();
                    draw_list.add_rect_filled(
                        Vec2::new(x0, rect.min.y),
                        Vec2::new(x1, rect.max.y),
                        col,
                    );
                }
            }
        }
    } else {
        let segs = opts.segments.max(1);
        for i in 0..segs {
            let t0 = i as f32 / segs as f32;
            let t1 = (i + 1) as f32 / segs as f32;
            let c0 =
                sample_colormap_col32_ex(opts.colormap, t0, opts.reverse_colormap, opts.alpha);
            let c1 =
                sample_colormap_col32_ex(opts.colormap, t1, opts.reverse_colormap, opts.alpha);
            match opts.orientation {
                ColorbarOrientation::Vertical => {
                    let y_bot = rect.max.y - t0 * rect.height();
                    let y_top = rect.max.y - t1 * rect.height();
                    draw_list.add_rect_filled_multi_color(
                        Vec2::new(rect.min.x, y_top),
                        Vec2::new(rect.max.x, y_bot),
                        c1,
                        c1,
                        c0,
                        c0,
                    );
                }
                ColorbarOrientation::Horizontal => {
                    let x0 = rect.min.x + t0 * rect.width();
                    let x1 = rect.min.x + t1 * rect.width();
                    draw_list.add_rect_filled_multi_color(
                        Vec2::new(x0, rect.min.y),
                        Vec2::new(x1, rect.max.y),
                        c0,
                        c1,
                        c1,
                        c0,
                    );
                }
            }
        }
    }

    if (opts.border_color & IM_COL32_A_MASK) != 0 && opts.border_thickness > 0.0 {
        draw_list.add_rect_ex(
            rect.min,
            rect.max,
            opts.border_color,
            0.0,
            DrawFlags::NONE,
            opts.border_thickness,
        );
    }

    let ticks = compute_colorbar_ticks(rect, opts);
    if opts.show_ticks || (opts.show_labels && atlas.is_some()) {
        for tick in &ticks {
            if opts.show_ticks
                && (opts.tick_color & IM_COL32_A_MASK) != 0
                && opts.tick_thickness > 0.0
            {
                let end = match opts.orientation {
                    ColorbarOrientation::Vertical => {
                        Vec2::new(tick.pos.x + opts.tick_length, tick.pos.y)
                    }
                    ColorbarOrientation::Horizontal => {
                        Vec2::new(tick.pos.x, tick.pos.y + opts.tick_length)
                    }
                };
                draw_list.add_line(tick.pos, end, opts.tick_color, opts.tick_thickness);
            }

            if opts.show_labels
                && let Some(font) = atlas
            {
                let text_size = font.calc_text_size(&tick.label);
                let text_pos = match opts.orientation {
                    ColorbarOrientation::Vertical => Vec2::new(
                        tick.pos.x + opts.tick_length + opts.label_padding,
                        tick.pos.y - text_size.y * 0.5,
                    ),
                    ColorbarOrientation::Horizontal => Vec2::new(
                        tick.pos.x - text_size.x * 0.5,
                        tick.pos.y + opts.tick_length + opts.label_padding,
                    ),
                };
                draw_list.add_text_with_atlas(font, text_pos, opts.label_color, &tick.label);
            }
        }
    }

    if let Some(marker_val) = opts.marker_value
        && marker_val.is_finite()
        && (opts.marker_color & IM_COL32_A_MASK) != 0
        && opts.marker_thickness > 0.0
    {
        let t = opts.scale.normalize(marker_val, opts.v_min, opts.v_max);
        match opts.orientation {
            ColorbarOrientation::Vertical => {
                let y = rect.max.y - t * rect.height();
                draw_list.add_line(
                    Vec2::new(rect.min.x - 2.0, y),
                    Vec2::new(rect.max.x + 2.0, y),
                    opts.marker_color,
                    opts.marker_thickness,
                );
            }
            ColorbarOrientation::Horizontal => {
                let x = rect.min.x + t * rect.width();
                draw_list.add_line(
                    Vec2::new(x, rect.min.y - 2.0),
                    Vec2::new(x, rect.max.y + 2.0),
                    opts.marker_color,
                    opts.marker_thickness,
                );
            }
        }
    }

    ticks
}

// ---------------------------------------------------------------------------
// Marching-squares contour lines
// ---------------------------------------------------------------------------

/// Rendering and extraction options for [`draw_contour_lines`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ContourOptions {
    /// Number of evenly spaced interior iso-levels when auto-generating levels.
    pub levels: usize,
    /// Optional explicit range lower bound; `None` uses `grid.auto_range()`.
    pub v_min: Option<f32>,
    /// Optional explicit range upper bound; `None` uses `grid.auto_range()`.
    pub v_max: Option<f32>,
    /// Must match the heatmap's `flip_y` setting so contours align with cells.
    pub flip_y: bool,
    /// Explicit contour color; `None` samples `colormap` at each level's height.
    pub color: Option<u32>,
    /// Colormap used when `color` is `None`.
    pub colormap: Colormap,
    /// Reverses `colormap` direction when coloring contour levels.
    pub reverse_colormap: bool,
    /// Stroke thickness for minor contour lines.
    pub thickness: f32,
    /// Emphasize every `major_every`-th level using `major_thickness` (`0` = disabled).
    pub major_every: usize,
    /// Stroke thickness for emphasized major contour lines.
    pub major_thickness: f32,
    /// Uses cell center bilinear average `(tl + tr + br + bl) * 0.25` to
    /// disambiguate marching-squares saddle cases (5 and 10).
    pub saddle_asymptotic_decider: bool,
    /// Stitches adjacent segments into continuous polylines before stroking.
    pub stitch_polylines: bool,
    /// Alpha applied when coloring contours from `colormap`.
    pub alpha: u8,
}

impl Default for ContourOptions {
    fn default() -> Self {
        Self {
            levels: 8,
            v_min: None,
            v_max: None,
            flip_y: false,
            color: Some(im_col32(255, 255, 255, 190)),
            colormap: Colormap::Viridis,
            reverse_colormap: false,
            thickness: 1.0,
            major_every: 4,
            major_thickness: 2.0,
            saddle_asymptotic_decider: true,
            stitch_polylines: true,
            alpha: 230,
        }
    }
}

/// Extracted contour segments belonging to a single iso-level.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContourLineSet {
    pub level: f32,
    pub normalized: f32,
    pub segments: Vec<[Vec2; 2]>,
}

/// Computes `count` evenly spaced interior iso-levels across `(v_min, v_max)`.
pub fn compute_contour_levels(
    grid: &HeatmapGrid,
    count: usize,
    v_min: Option<f32>,
    v_max: Option<f32>,
) -> Vec<f32> {
    if count == 0 {
        return Vec::new();
    }
    let (auto_min, auto_max) = grid.auto_range();
    let lo = v_min.unwrap_or(auto_min);
    let hi = v_max.unwrap_or(auto_max);
    let span = hi - lo;
    if span.abs() <= f32::EPSILON {
        return Vec::new();
    }
    let mut levels = Vec::with_capacity(count);
    for i in 1..=count {
        let t = i as f32 / (count + 1) as f32;
        levels.push(lo + span * t);
    }
    levels
}

/// Evaluates marching squares on a single cell in local `[0, 1] x [0, 1]` space.
///
/// Corners are ordered:
/// - `tl` = `(0, 0)` (bit 3 / `0b1000`)
/// - `tr` = `(1, 0)` (bit 2 / `0b0100`)
/// - `br` = `(1, 1)` (bit 1 / `0b0010`)
/// - `bl` = `(0, 1)` (bit 0 / `0b0001`)
///
/// Returns `(segments, count)` where `count` is `0`, `1`, or `2`.
/// If any corner is non-finite or `level` is non-finite, returns `count = 0`.
pub fn marching_squares_cell(
    tl: f32,
    tr: f32,
    br: f32,
    bl: f32,
    level: f32,
    use_center_decider: bool,
) -> ([([f32; 2], [f32; 2]); 2], usize) {
    let empty = ([([0.0, 0.0], [0.0, 0.0]); 2], 0);
    if !tl.is_finite() || !tr.is_finite() || !br.is_finite() || !bl.is_finite() || !level.is_finite()
    {
        return empty;
    }

    let mut mask = 0_u8;
    if bl >= level {
        mask |= 1;
    }
    if br >= level {
        mask |= 2;
    }
    if tr >= level {
        mask |= 4;
    }
    if tl >= level {
        mask |= 8;
    }

    if mask == 0 || mask == 15 {
        return empty;
    }

    let top = [iso_interp(tl, tr, level), 0.0];
    let right = [1.0, iso_interp(tr, br, level)];
    let bottom = [iso_interp(bl, br, level), 1.0];
    let left = [0.0, iso_interp(tl, bl, level)];

    let one = |a: [f32; 2], b: [f32; 2]| ([(a, b), ([0.0, 0.0], [0.0, 0.0])], 1);
    let two = |a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]| ([(a, b), (c, d)], 2);

    match mask {
        1 | 14 => one(left, bottom),
        2 | 13 => one(bottom, right),
        3 | 12 => one(left, right),
        4 | 11 => one(top, right),
        5 => {
            // bl & tr high (saddle)
            let center_high = use_center_decider && ((tl + tr + br + bl) * 0.25) >= level;
            if center_high {
                two(left, top, bottom, right)
            } else {
                two(left, bottom, top, right)
            }
        }
        6 | 9 => one(top, bottom),
        7 | 8 => one(left, top),
        10 => {
            // tl & br high (saddle)
            let center_high = use_center_decider && ((tl + tr + br + bl) * 0.25) >= level;
            if center_high {
                two(left, bottom, top, right)
            } else {
                two(left, top, bottom, right)
            }
        }
        _ => empty,
    }
}

/// Extracts marching-squares contour segments at a single iso-level in screen space.
///
/// Sample nodes are placed at heatmap cell centers so contours align directly
/// with rendered heatmap cells. Requires at least a `2 x 2` grid.
pub fn extract_contour_segments(
    grid: &HeatmapGrid,
    rect: Rect,
    level: f32,
    flip_y: bool,
    use_center_decider: bool,
) -> Vec<[Vec2; 2]> {
    if grid.rows() < 2 || grid.cols() < 2 || rect.is_empty() || !level.is_finite() {
        return Vec::new();
    }

    let cell_w = rect.width() / grid.cols() as f32;
    let cell_h = rect.height() / grid.rows() as f32;
    let mut segments = Vec::new();

    for r in 0..(grid.rows() - 1) {
        let base0 = r * grid.cols();
        let base1 = (r + 1) * grid.cols();
        for c in 0..(grid.cols() - 1) {
            let tl = grid.values[base0 + c];
            let tr = grid.values[base0 + c + 1];
            let br = grid.values[base1 + c + 1];
            let bl = grid.values[base1 + c];

            let (pairs, count) = marching_squares_cell(tl, tr, br, bl, level, use_center_decider);
            for (p0, p1) in pairs.iter().take(count) {
                let a = map_cell_local_to_screen(rect, r, c, cell_w, cell_h, *p0, flip_y);
                let b = map_cell_local_to_screen(rect, r, c, cell_w, cell_h, *p1, flip_y);
                if (b - a).length_sqr() > 1e-8 {
                    segments.push([a, b]);
                }
            }
        }
    }

    segments
}

/// Extracts contour segment sets for every level in `levels`.
pub fn extract_all_contours(
    grid: &HeatmapGrid,
    rect: Rect,
    levels: &[f32],
    flip_y: bool,
    use_center_decider: bool,
) -> Vec<ContourLineSet> {
    let (v_min, v_max) = grid.auto_range();
    let span = v_max - v_min;
    levels
        .iter()
        .map(|&level| {
            let normalized = if span.abs() <= f32::EPSILON {
                0.5
            } else {
                ((level - v_min) / span).clamp(0.0, 1.0)
            };
            let segments = extract_contour_segments(grid, rect, level, flip_y, use_center_decider);
            ContourLineSet {
                level,
                normalized,
                segments,
            }
        })
        .collect()
}

/// Stitches unordered contour segments into continuous polylines by matching
/// endpoints within `epsilon`.
pub fn stitch_contour_segments(segments: &[[Vec2; 2]], epsilon: f32) -> Vec<Vec<Vec2>> {
    if segments.is_empty() {
        return Vec::new();
    }
    let eps_sq = epsilon.max(0.0) * epsilon.max(0.0);
    let mut used = vec![false; segments.len()];
    let mut polylines = Vec::new();

    for start in 0..segments.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut chain = vec![segments[start][0], segments[start][1]];

        // Extend forward from chain end.
        loop {
            let tail = *chain.last().expect("chain non-empty");
            let mut found = None;
            for i in 0..segments.len() {
                if used[i] {
                    continue;
                }
                let seg = segments[i];
                if (seg[0] - tail).length_sqr() <= eps_sq {
                    found = Some((i, seg[1]));
                    break;
                }
                if (seg[1] - tail).length_sqr() <= eps_sq {
                    found = Some((i, seg[0]));
                    break;
                }
            }
            if let Some((idx, next_pt)) = found {
                used[idx] = true;
                chain.push(next_pt);
            } else {
                break;
            }
        }

        // Extend backward from chain start.
        loop {
            let head = chain[0];
            let mut found = None;
            for i in 0..segments.len() {
                if used[i] {
                    continue;
                }
                let seg = segments[i];
                if (seg[0] - head).length_sqr() <= eps_sq {
                    found = Some((i, seg[1]));
                    break;
                }
                if (seg[1] - head).length_sqr() <= eps_sq {
                    found = Some((i, seg[0]));
                    break;
                }
            }
            if let Some((idx, prev_pt)) = found {
                used[idx] = true;
                chain.insert(0, prev_pt);
            } else {
                break;
            }
        }

        polylines.push(chain);
    }

    polylines
}

/// Computes auto-spaced iso-levels and draws marching-squares contour lines on `draw_list`.
///
/// Returns the total number of line segments emitted.
pub fn draw_contour_lines(
    draw_list: &mut DrawList,
    rect: Rect,
    grid: &HeatmapGrid,
    opts: &ContourOptions,
) -> usize {
    let levels = compute_contour_levels(grid, opts.levels, opts.v_min, opts.v_max);
    draw_contour_lines_at_levels(draw_list, rect, grid, &levels, opts)
}

/// Draws marching-squares contour lines at caller-specified iso-levels.
///
/// Returns the total number of line segments emitted.
pub fn draw_contour_lines_at_levels(
    draw_list: &mut DrawList,
    rect: Rect,
    grid: &HeatmapGrid,
    levels: &[f32],
    opts: &ContourOptions,
) -> usize {
    if levels.is_empty() || grid.rows() < 2 || grid.cols() < 2 || rect.is_empty() {
        return 0;
    }

    let (auto_min, auto_max) = grid.auto_range();
    let v_min = opts.v_min.unwrap_or(auto_min);
    let v_max = opts.v_max.unwrap_or(auto_max);
    let span = v_max - v_min;
    let mut total_segments = 0_usize;

    for (idx, &level) in levels.iter().enumerate() {
        let t = if span.abs() <= f32::EPSILON {
            0.5
        } else {
            ((level - v_min) / span).clamp(0.0, 1.0)
        };
        let col = opts
            .color
            .unwrap_or_else(|| sample_colormap_col32_ex(opts.colormap, t, opts.reverse_colormap, opts.alpha));
        if (col & IM_COL32_A_MASK) == 0 {
            continue;
        }

        let is_major = opts.major_every > 0 && ((idx + 1) % opts.major_every == 0);
        let thickness = if is_major {
            opts.major_thickness
        } else {
            opts.thickness
        };
        if thickness <= 0.0 {
            continue;
        }

        let segs = extract_contour_segments(
            grid,
            rect,
            level,
            opts.flip_y,
            opts.saddle_asymptotic_decider,
        );
        total_segments += segs.len();

        if opts.stitch_polylines {
            let eps = (rect.width().max(rect.height()) * 1e-4).max(1e-3);
            let chains = stitch_contour_segments(&segs, eps);
            for chain in &chains {
                if chain.len() < 2 {
                    continue;
                }
                let first = chain[0];
                let last = *chain.last().expect("chain len >= 2");
                if chain.len() >= 4 && (first - last).length_sqr() <= eps * eps {
                    draw_list.add_polyline(&chain[..chain.len() - 1], col, DrawFlags::CLOSED, thickness);
                } else {
                    draw_list.add_polyline(chain, col, DrawFlags::NONE, thickness);
                }
            }
        } else {
            for &[a, b] in &segs {
                draw_list.add_line(a, b, col, thickness);
            }
        }
    }

    total_segments
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn clamp_unit_nan_zero(t: f32) -> f32 {
    if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) }
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (clamp_unit_nan_zero(v) * 255.0 + 0.5) as u8
}

#[inline]
fn rgb_to_col32(rgb: [f32; 3], alpha: u8) -> u32 {
    im_col32(f32_to_u8(rgb[0]), f32_to_u8(rgb[1]), f32_to_u8(rgb[2]), alpha)
}

#[inline]
fn rgb_to_color_u32(rgb: [f32; 3], alpha: u8) -> Color {
    Color::from_u32(rgb_to_col32(rgb, alpha))
}

#[inline]
fn sample_stops_rgb(stops: &[[f32; 3]], t: f32) -> [f32; 3] {
    let n = stops.len();
    if n == 0 {
        return [0.0, 0.0, 0.0];
    }
    if n == 1 || t <= 0.0 {
        return stops[0];
    }
    if t >= 1.0 {
        return stops[n - 1];
    }
    let scaled = t * (n - 1) as f32;
    let i0 = (scaled.floor() as usize).min(n - 2);
    let frac = scaled - i0 as f32;
    let a = stops[i0];
    let b = stops[i0 + 1];
    [
        a[0] + (b[0] - a[0]) * frac,
        a[1] + (b[1] - a[1]) * frac,
        a[2] + (b[2] - a[2]) * frac,
    ]
}

#[inline]
fn quantize_t(t: f32, bins: usize) -> f32 {
    if bins <= 1 {
        return t;
    }
    let idx = (t * bins as f32).floor().clamp(0.0, (bins - 1) as f32);
    (idx + 0.5) / bins as f32
}

#[inline]
fn iso_interp(v0: f32, v1: f32, level: f32) -> f32 {
    let denom = v1 - v0;
    if denom.abs() <= 1e-12 {
        0.5
    } else {
        ((level - v0) / denom).clamp(0.0, 1.0)
    }
}

#[inline]
fn map_cell_local_to_screen(
    rect: Rect,
    row: usize,
    col: usize,
    cell_w: f32,
    cell_h: f32,
    local: [f32; 2],
    flip_y: bool,
) -> Vec2 {
    let x = rect.min.x + (col as f32 + 0.5 + local[0]) * cell_w;
    let y = if flip_y {
        rect.max.y - (row as f32 + 0.5 + local[1]) * cell_h
    } else {
        rect.min.y + (row as f32 + 0.5 + local[1]) * cell_h
    };
    Vec2::new(x, y)
}

fn format_compact_value(value: f32, decimals: usize) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }
    if value.is_infinite() {
        return if value.is_sign_positive() {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    let d = decimals.min(6);
    let cleaned = if value.abs() < 0.5 * 10.0_f32.powi(-(d as i32)) {
        0.0
    } else {
        value
    };
    format!("{cleaned:.d$}")
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::FontGlyph;
    use crate::types::{im_col32_a, im_col32_b, im_col32_g, im_col32_r};

    fn assert_close(a: f32, b: f32, eps: f32) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} ~= {b} (diff = {}, eps = {eps})",
            (a - b).abs()
        );
    }

    fn assert_draw_list_valid(list: &DrawList) {
        for cmd in &list.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(
                end <= list.idx_buffer.len(),
                "cmd index range {end} exceeds idx_buffer len {}",
                list.idx_buffer.len()
            );
            for &idx in &list.idx_buffer[cmd.idx_offset as usize..end] {
                assert!(
                    (cmd.vtx_offset + idx) < list.vtx_buffer.len() as u32,
                    "vertex index {} out of bounds (len = {})",
                    cmd.vtx_offset + idx,
                    list.vtx_buffer.len()
                );
            }
        }
    }

    fn test_font_atlas() -> FontAtlas {
        let mut atlas = FontAtlas::new();
        atlas.tex_id = 7;
        for ch in "0123456789.-+NaInf ".chars() {
            atlas.glyphs.insert(
                ch,
                FontGlyph {
                    codepoint: ch,
                    advance_x: 7.0,
                    x0: 0.0,
                    y0: 0.0,
                    x1: 6.0,
                    y1: 11.0,
                    u0: 0.0,
                    v0: 0.0,
                    u1: 1.0,
                    v1: 1.0,
                },
            );
        }
        atlas
    }

    // --- Colormap metadata & sampling ---

    #[test]
    fn colormap_all_has_unique_names_and_valid_stops() {
        assert_eq!(Colormap::ALL.len(), 9);
        for (i, &cm) in Colormap::ALL.iter().enumerate() {
            assert!(!cm.name().is_empty());
            for &other in &Colormap::ALL[i + 1..] {
                assert_ne!(cm, other);
                assert_ne!(cm.name(), other.name());
            }
            let stops = cm.stops();
            assert!(stops.len() >= 2);
            for &[r, g, b] in stops {
                assert!((0.0..=1.0).contains(&r));
                assert!((0.0..=1.0).contains(&g));
                assert!((0.0..=1.0).contains(&b));
            }
        }
    }

    #[test]
    fn colormap_classification_flags() {
        assert!(Colormap::Viridis.is_perceptually_uniform());
        assert!(Colormap::Plasma.is_perceptually_uniform());
        assert!(Colormap::Inferno.is_perceptually_uniform());
        assert!(Colormap::Magma.is_perceptually_uniform());
        assert!(!Colormap::Jet.is_perceptually_uniform());
        assert!(!Colormap::Turbo.is_perceptually_uniform());

        assert!(Colormap::Coolwarm.is_diverging());
        assert!(!Colormap::Viridis.is_diverging());

        assert!(Colormap::Turbo.is_rainbow());
        assert!(Colormap::Jet.is_rainbow());
        assert!(!Colormap::Gray.is_rainbow());

        assert!(Colormap::Gray.is_sequential());
        assert!(Colormap::Hot.is_sequential());
        assert!(!Colormap::Coolwarm.is_sequential());
    }

    #[test]
    fn sample_colormap_matches_endpoints_and_clamps() {
        for &cm in &Colormap::ALL {
            let stops = cm.stops();
            let first = cm.sample_rgb(0.0);
            let last = cm.sample_rgb(1.0);
            assert_eq!(first, stops[0]);
            assert_eq!(last, stops[stops.len() - 1]);

            assert_eq!(cm.sample_rgb(-5.0), first);
            assert_eq!(cm.sample_rgb(f32::NEG_INFINITY), first);
            assert_eq!(cm.sample_rgb(f32::NAN), first);
            assert_eq!(cm.sample_rgb(9.5), last);
            assert_eq!(cm.sample_rgb(f32::INFINITY), last);

            let c0 = sample_colormap(cm, 0.0);
            assert_eq!(c0.a(), 255);
            assert_eq!(c0.to_u32(), sample_colormap_col32(cm, 0.0));
        }
    }

    #[test]
    fn gray_hot_jet_analytic_values() {
        // Gray is strictly linear.
        for i in 0..=10 {
            let t = i as f32 / 10.0;
            let rgb = Colormap::Gray.sample_rgb(t);
            assert_close(rgb[0], t, 1e-6);
            assert_close(rgb[1], t, 1e-6);
            assert_close(rgb[2], t, 1e-6);
        }

        // Hot matches clamp(3t), clamp(3t-1), clamp(3t-2).
        for i in 0..=12 {
            let t = i as f32 / 12.0;
            let rgb = Colormap::Hot.sample_rgb(t);
            assert_close(rgb[0], (3.0 * t).clamp(0.0, 1.0), 1e-5);
            assert_close(rgb[1], (3.0 * t - 1.0).clamp(0.0, 1.0), 1e-5);
            assert_close(rgb[2], (3.0 * t - 2.0).clamp(0.0, 1.0), 1e-5);
        }

        // Jet key landmarks.
        assert_eq!(Colormap::Jet.sample_rgb(0.0), [0.0, 0.0, 0.5]);
        assert_eq!(Colormap::Jet.sample_rgb(0.125), [0.0, 0.0, 1.0]);
        assert_eq!(Colormap::Jet.sample_rgb(0.375), [0.0, 1.0, 1.0]);
        assert_eq!(Colormap::Jet.sample_rgb(0.625), [1.0, 1.0, 0.0]);
        assert_eq!(Colormap::Jet.sample_rgb(0.875), [1.0, 0.0, 0.0]);
        assert_eq!(Colormap::Jet.sample_rgb(1.0), [0.5, 0.0, 0.0]);
    }

    #[test]
    fn coolwarm_center_is_neutral_and_endpoints_oppose() {
        let low = Colormap::Coolwarm.sample_rgb(0.0);
        let mid = Colormap::Coolwarm.sample_rgb(0.5);
        let high = Colormap::Coolwarm.sample_rgb(1.0);
        assert!(low[2] > low[0], "low end must be cool/blue");
        assert!(high[0] > high[2], "high end must be warm/red");
        assert_close(mid[0], mid[1], 1e-5);
        assert_close(mid[1], mid[2], 1e-5);
    }

    #[test]
    fn sample_colormap_reversed_and_alpha_and_discrete() {
        let a = sample_colormap_col32_ex(Colormap::Plasma, 0.25, false, 128);
        let b = sample_colormap_col32_ex(Colormap::Plasma, 0.75, true, 128);
        assert_eq!(a, b);
        assert_eq!(im_col32_a(a), 128);

        let d0 = Colormap::Gray.sample_discrete(0.01, 4);
        let d1 = Colormap::Gray.sample_discrete(0.24, 4);
        let d2 = Colormap::Gray.sample_discrete(0.26, 4);
        assert_eq!(d0, d1, "values in same bin must share color");
        assert_ne!(d1, d2, "adjacent bins must differ");

        // 0 or 1 bins behave continuously.
        assert_eq!(
            Colormap::Viridis.sample_discrete(0.42, 1),
            Colormap::Viridis.sample_color(0.42)
        );
    }

    #[test]
    fn bake_lut_and_rgba8_consistency() {
        assert!(Colormap::Viridis.bake_lut(0).is_empty());
        assert!(Colormap::Viridis.bake_lut_rgba8(0).is_empty());

        let lut1 = Colormap::Magma.bake_lut(1);
        assert_eq!(lut1, vec![Colormap::Magma.sample_col32(0.0)]);

        let lut = Colormap::Inferno.bake_lut(33);
        let bytes = Colormap::Inferno.bake_lut_rgba8(33);
        assert_eq!(lut.len(), 33);
        assert_eq!(bytes.len(), 33 * 4);
        for (i, &packed) in lut.iter().enumerate() {
            assert_eq!(bytes[i * 4], im_col32_r(packed));
            assert_eq!(bytes[i * 4 + 1], im_col32_g(packed));
            assert_eq!(bytes[i * 4 + 2], im_col32_b(packed));
            assert_eq!(bytes[i * 4 + 3], 255);
        }
    }

    #[test]
    fn perceptually_uniform_palettes_monotonic_luminance() {
        for cm in [
            Colormap::Viridis,
            Colormap::Plasma,
            Colormap::Inferno,
            Colormap::Magma,
            Colormap::Gray,
        ] {
            let mut prev_l = -1.0_f32;
            for i in 0..=20 {
                let t = i as f32 / 20.0;
                let lum = relative_luminance_rgb(cm.sample_rgb(t));
                assert!(
                    lum + 1e-3 >= prev_l,
                    "{}: luminance dropped at t={t}: {prev_l} -> {lum}",
                    cm.name()
                );
                prev_l = lum;
            }
        }
    }

    #[test]
    fn sample_range_and_lerp_and_contrast_helpers() {
        let c = sample_colormap_range(Colormap::Gray, 50.0, 0.0, 100.0);
        assert_eq!(c, Colormap::Gray.sample_color(0.5));

        let black = im_col32(0, 0, 0, 0);
        let white = im_col32(255, 255, 255, 255);
        let mid = lerp_color_u32(black, white, 0.5);
        assert!((127..=128).contains(&im_col32_r(mid)));
        assert!((127..=128).contains(&im_col32_g(mid)));
        assert!((127..=128).contains(&im_col32_b(mid)));
        assert!((127..=128).contains(&im_col32_a(mid)));

        let on_dark = contrasting_label_color([0.0, 0.0, 0.0]);
        let on_light = contrasting_label_color([1.0, 1.0, 1.0]);
        assert!(im_col32_r(on_dark) > 200);
        assert!(im_col32_r(on_light) < 50);

        let rgb = sample_colormap_rgb(Colormap::Viridis, 0.5);
        assert_eq!(rgb, Colormap::Viridis.sample_rgb(0.5));
        let rgba = Colormap::Viridis.sample_rgba(0.5, 0.25);
        assert_eq!([rgba[0], rgba[1], rgba[2]], rgb);
        assert_close(rgba[3], 0.25, 1e-6);
    }

    // --- ValueScale ---

    #[test]
    fn value_scale_roundtrips() {
        let scales = [
            ValueScale::Linear,
            ValueScale::Log,
            ValueScale::SymLog(0.5),
            ValueScale::Diverging { center: 2.0 },
        ];
        for scale in scales {
            let (lo, hi, samples): (f32, f32, &[f32]) = match scale {
                ValueScale::Log => (1.0, 1000.0, &[1.0, 10.0, 31.622_776, 100.0, 1000.0]),
                ValueScale::SymLog(_) => (-100.0, 100.0, &[-100.0, -10.0, 0.0, 10.0, 100.0]),
                ValueScale::Diverging { .. } => (-6.0, 10.0, &[-6.0, -2.0, 2.0, 6.0, 10.0]),
                ValueScale::Linear => (-4.0, 8.0, &[-4.0, 0.0, 2.0, 5.0, 8.0]),
            };
            for &v in samples {
                let t = scale.normalize(v, lo, hi);
                assert!((0.0..=1.0).contains(&t));
                let back = scale.denormalize(t, lo, hi);
                assert_close(back, v, 1e-2);
            }
            assert!(scale.normalize(f32::NAN, lo, hi).is_nan());
        }

        // Diverging pins center to 0.5 exactly.
        assert_close(
            ValueScale::Diverging { center: 2.0 }.normalize(2.0, -100.0, 10.0),
            0.5,
            1e-6,
        );
        // Log treats non-positive values as below range.
        assert!(ValueScale::Log.normalize_unclamped(0.0, 1.0, 10.0) < 0.0);
        // Degenerate linear range returns 0.5.
        assert_eq!(ValueScale::Linear.normalize(5.0, 5.0, 5.0), 0.5);
    }

    // --- HeatmapGrid ---

    #[test]
    fn heatmap_grid_constructors_and_accessors() {
        assert!(HeatmapGrid::new(2, 3, vec![1.0, 2.0]).is_none());
        let mut grid = HeatmapGrid::new(2, 3, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        assert_eq!(grid.rows(), 2);
        assert_eq!(grid.cols(), 3);
        assert_eq!(grid.len(), 6);
        assert!(!grid.is_empty());
        assert_eq!(grid.get(1, 2), Some(5.0));
        assert_eq!(grid.get(2, 0), None);
        assert_eq!(grid.get_clamped(-5, 99), 2.0);
        assert_eq!(grid.row_slice(1), Some(&[3.0, 4.0, 5.0][..]));
        assert_eq!(grid.row_slice(2), None);
        assert!(grid.set(0, 1, 9.0));
        assert!(!grid.set(5, 0, 1.0));
        assert_eq!(grid.values()[1], 9.0);
        grid.values_mut()[1] = 1.0;

        let z = HeatmapGrid::zeros(3, 4);
        assert_eq!(z.min_max(), Some((0.0, 0.0)));
        assert_eq!(z.auto_range(), (-0.5, 0.5));

        let empty = HeatmapGrid::zeros(0, 3);
        assert!(empty.is_empty());
        assert_eq!(empty.min_max(), None);
        assert_eq!(empty.auto_range(), (0.0, 1.0));
        assert!(empty.get_clamped(0, 0).is_nan());
    }

    #[test]
    fn heatmap_grid_stats_ignore_non_finite() {
        let grid = HeatmapGrid::new(
            2,
            3,
            vec![1.0, f32::NAN, 3.0, f32::INFINITY, 5.0, f32::NEG_INFINITY],
        )
        .unwrap();
        let st = grid.stats();
        assert_eq!(st.finite_count, 3);
        assert_eq!(st.non_finite_count, 3);
        assert_close(st.min, 1.0, 1e-6);
        assert_close(st.max, 5.0, 1e-6);
        assert_close(st.mean, 3.0, 1e-6);
        assert_close(st.std_dev, (8.0_f32 / 3.0).sqrt(), 1e-5);
    }

    #[test]
    fn heatmap_grid_bilinear_and_domain_sampling() {
        let grid = HeatmapGrid::new(2, 2, vec![0.0, 10.0, 20.0, 30.0])
            .unwrap()
            .with_domain(-1.0, 1.0, 0.0, 2.0);
        assert_eq!(grid.domain(), (-1.0, 1.0, 0.0, 2.0));
        assert_close(grid.sample_bilinear(0.25, 0.25), 0.0, 1e-5);
        assert_close(grid.sample_bilinear(0.75, 0.25), 10.0, 1e-5);
        assert_close(grid.sample_bilinear(0.25, 0.75), 20.0, 1e-5);
        assert_close(grid.sample_bilinear(0.75, 0.75), 30.0, 1e-5);
        assert_close(grid.sample_bilinear(0.5, 0.5), 15.0, 1e-5);
        assert_close(grid.sample_bilinear_domain(0.0, 1.0), 15.0, 1e-5);
        assert!(grid.sample_bilinear(f32::NAN, 0.5).is_nan());

        let c00 = grid.cell_center_domain(0, 0);
        assert_close(c00.x, -0.5, 1e-5);
        assert_close(c00.y, 0.5, 1e-5);
    }

    #[test]
    fn heatmap_grid_transforms_blur_and_gradient() {
        let grid = HeatmapGrid::from_fn(3, 4, |r, c| (r * 10 + c) as f32);
        let tr = grid.transpose();
        assert_eq!((tr.rows(), tr.cols()), (4, 3));
        assert_eq!(tr.get(3, 2), grid.get(2, 3));

        let fv = grid.flip_vertical();
        assert_eq!(fv.get(0, 2), grid.get(2, 2));
        assert_eq!(fv.flip_vertical(), grid);

        let fh = grid.flip_horizontal();
        assert_eq!(fh.get(1, 0), grid.get(1, 3));
        assert_eq!(fh.flip_horizontal(), grid);

        let blurred = HeatmapGrid::filled(5, 5, 7.5).box_blur(2);
        for &v in blurred.values() {
            assert_close(v, 7.5, 1e-5);
        }

        // Linear plane f(x, y) = 2x + 3y has constant gradient (2, 3).
        let plane = HeatmapGrid::from_domain_fn(6, 6, 0.0, 6.0, 0.0, 6.0, |x, y| 2.0 * x + 3.0 * y);
        let g = plane.gradient_at(2, 3);
        assert_close(g.x, 2.0, 1e-4);
        assert_close(g.y, 3.0, 1e-4);
        let mag = plane.gradient_magnitude_grid();
        assert_close(mag.get(2, 3).unwrap(), 13.0_f32.sqrt(), 1e-4);
    }

    #[test]
    fn heatmap_grid_hit_test_and_flip_y() {
        let grid = HeatmapGrid::from_fn(2, 4, |r, c| (r * 4 + c) as f32);
        let rect = Rect::from_coords(100.0, 50.0, 300.0, 150.0);

        assert!(grid.hit_test_cell(rect, Vec2::new(50.0, 60.0), false).is_none());

        let hit_top = grid.hit_test_cell(rect, Vec2::new(110.0, 60.0), false).unwrap();
        assert_eq!((hit_top.row, hit_top.col), (0, 0));
        assert_eq!(hit_top.value, 0.0);

        let hit_flipped = grid.hit_test_cell(rect, Vec2::new(110.0, 60.0), true).unwrap();
        assert_eq!((hit_flipped.row, hit_flipped.col), (1, 0));
        assert_eq!(hit_flipped.value, 4.0);
    }

    #[test]
    fn heatmap_grid_to_rgba8_handles_nan_and_out_of_range() {
        let grid = HeatmapGrid::new(1, 4, vec![-5.0, 0.5, 5.0, f32::NAN]).unwrap();
        let opts = HeatmapColorOptions {
            nan_color: im_col32(10, 20, 30, 255),
            below_color: Some(im_col32(1, 2, 3, 255)),
            above_color: Some(im_col32(250, 240, 230, 255)),
            ..HeatmapColorOptions::default()
        };
        let bytes = grid.to_rgba8(Colormap::Gray, 0.0, 1.0, opts);
        assert_eq!(&bytes[0..4], &[1, 2, 3, 255]);
        assert_eq!(&bytes[8..12], &[250, 240, 230, 255]);
        assert_eq!(&bytes[12..16], &[10, 20, 30, 255]);
        assert!((127..=128).contains(&bytes[4]));
    }

    // --- draw_heatmap ---

    #[test]
    fn draw_heatmap_flat_smooth_grid_border_and_hover() {
        let grid = HeatmapGrid::new(3, 4, vec![
            0.0, 1.0, 2.0, 3.0,
            4.0, f32::NAN, 6.0, 7.0,
            8.0, 9.0, 10.0, 11.0,
        ])
        .unwrap();
        let rect = Rect::from_coords(10.0, 20.0, 210.0, 170.0);

        let mut dl_flat = DrawList::new();
        dl_flat.reset_for_new_frame();
        let opts_flat = HeatmapOptions {
            grid_line_color: Some(im_col32(0, 0, 0, 128)),
            hover_highlight_cell: Some((1, 2)),
            cell_gap: 2.0,
            ..HeatmapOptions::default()
        };
        let report_flat = draw_heatmap(&mut dl_flat, rect, &grid, &opts_flat);
        assert_eq!(report_flat.cells_drawn, 12);
        assert_eq!(report_flat.non_finite_cells, 1);
        assert_eq!(report_flat.labels_drawn, 0);
        assert_eq!(report_flat.v_min, 0.0);
        assert_eq!(report_flat.v_max, 11.0);
        assert_draw_list_valid(&dl_flat);

        let mut dl_smooth = DrawList::new();
        dl_smooth.reset_for_new_frame();
        let opts_smooth = HeatmapOptions {
            smooth: true,
            flip_y: true,
            colormap: Colormap::Turbo,
            ..HeatmapOptions::default()
        };
        let report_smooth = draw_heatmap(&mut dl_smooth, rect, &grid, &opts_smooth);
        assert_eq!(report_smooth.cells_drawn, 12);
        assert_draw_list_valid(&dl_smooth);
    }

    #[test]
    fn draw_heatmap_with_atlas_emits_labels_when_cells_fit() {
        let atlas = test_font_atlas();
        let grid = HeatmapGrid::new(2, 2, vec![0.25, 0.75, 1.5, 2.0]).unwrap();
        let rect = Rect::from_coords(0.0, 0.0, 200.0, 120.0);
        let opts = HeatmapOptions {
            show_labels: true,
            label_decimals: 2,
            ..HeatmapOptions::default()
        };
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let report = draw_heatmap_with_atlas(&mut dl, &atlas, rect, &grid, &opts);
        assert_eq!(report.cells_drawn, 4);
        assert_eq!(report.labels_drawn, 4);
        assert_draw_list_valid(&dl);

        // Tiny rect suppresses labels.
        let tiny = Rect::from_coords(0.0, 0.0, 20.0, 10.0);
        let mut dl2 = DrawList::new();
        dl2.reset_for_new_frame();
        let r2 = draw_heatmap_with_atlas(&mut dl2, &atlas, tiny, &grid, &opts);
        assert_eq!(r2.labels_drawn, 0);
    }

    #[test]
    fn draw_heatmap_clipping_and_empty_inputs() {
        let grid = HeatmapGrid::zeros(2, 2);
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let empty_rep = draw_heatmap(&mut dl, Rect::ZERO, &grid, &HeatmapOptions::default());
        assert_eq!(empty_rep.cells_drawn, 0);

        dl.push_clip_rect(Vec2::new(500.0, 500.0), Vec2::new(600.0, 600.0), false);
        let clipped_rep = draw_heatmap(
            &mut dl,
            Rect::from_coords(0.0, 0.0, 100.0, 100.0),
            &grid,
            &HeatmapOptions::default(),
        );
        dl.pop_clip_rect();
        assert_eq!(clipped_rep.cells_drawn, 0);
        assert_eq!(clipped_rep.clipped_out, 4);
    }

    // --- draw_colorbar_legend ---

    #[test]
    fn colorbar_vertical_horizontal_discrete_and_marker() {
        let atlas = test_font_atlas();

        let v_opts = ColorbarOptions {
            colormap: Colormap::Plasma,
            v_min: -10.0,
            v_max: 10.0,
            tick_count: 5,
            marker_value: Some(2.5),
            ..ColorbarOptions::default()
        };
        let v_rect = Rect::from_coords(20.0, 10.0, 44.0, 210.0);
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let ticks = draw_colorbar_legend_with_atlas(&mut dl, &atlas, v_rect, &v_opts);
        assert_eq!(ticks.len(), 5);
        assert_close(ticks[0].value, -10.0, 1e-5);
        assert_close(ticks[0].pos.y, 210.0, 1e-4);
        assert_close(ticks[4].value, 10.0, 1e-5);
        assert_close(ticks[4].pos.y, 10.0, 1e-4);
        assert_eq!(ticks[2].label, "0.00");
        assert_draw_list_valid(&dl);

        let h_opts = ColorbarOptions {
            orientation: ColorbarOrientation::Horizontal,
            discrete_bins: 6,
            tick_count: 3,
            marker_value: Some(0.5),
            ..ColorbarOptions::default()
        };
        let h_rect = Rect::from_coords(10.0, 20.0, 210.0, 40.0);
        let mut dl_h = DrawList::new();
        dl_h.reset_for_new_frame();
        let h_ticks = draw_colorbar_legend(&mut dl_h, h_rect, &h_opts);
        assert_eq!(h_ticks.len(), 3);
        assert_close(h_ticks[0].pos.x, 10.0, 1e-4);
        assert_close(h_ticks[2].pos.x, 210.0, 1e-4);
        assert_draw_list_valid(&dl_h);
    }

    // --- Marching squares & contours ---

    #[test]
    fn marching_squares_all_16_cases_and_complement_symmetry() {
        // Cases 0 and 15 produce zero segments.
        assert_eq!(marching_squares_cell(0.0, 0.0, 0.0, 0.0, 0.5, true).1, 0);
        assert_eq!(marching_squares_cell(1.0, 1.0, 1.0, 1.0, 0.5, true).1, 0);

        // Non-finite inputs produce zero segments.
        assert_eq!(marching_squares_cell(f32::NAN, 1.0, 0.0, 0.0, 0.5, true).1, 0);
        assert_eq!(marching_squares_cell(0.0, 1.0, 0.0, 0.0, f32::NAN, true).1, 0);

        // Check non-saddle masks 1..=14 and complement symmetry (5 & 10 tested separately).
        for mask in 1_u8..15 {
            if mask == 5 || mask == 10 {
                continue;
            }
            let v = |bit: u8| if (mask & bit) != 0 { 1.0 } else { 0.0 };
            let (segs_a, cnt_a) =
                marching_squares_cell(v(8), v(4), v(2), v(1), 0.5, false);
            assert_eq!(cnt_a, 1, "non-saddle mask {mask} must produce 1 segment");

            let inv = !mask & 0x0F;
            let vi = |bit: u8| if (inv & bit) != 0 { 1.0 } else { 0.0 };
            let (segs_b, cnt_b) =
                marching_squares_cell(vi(8), vi(4), vi(2), vi(1), 0.5, false);
            assert_eq!(cnt_a, cnt_b, "complement pair {mask}/{inv} count mismatch");
            for i in 0..cnt_a {
                assert_close(segs_a[i].0[0], segs_b[i].0[0], 1e-6);
                assert_close(segs_a[i].0[1], segs_b[i].0[1], 1e-6);
                assert_close(segs_a[i].1[0], segs_b[i].1[0], 1e-6);
                assert_close(segs_a[i].1[1], segs_b[i].1[1], 1e-6);
            }
        }
    }

    #[test]
    fn marching_squares_saddle_disambiguation() {
        let assert_seg = |got: ([f32; 2], [f32; 2]), exp: ([f32; 2], [f32; 2])| {
            assert_close(got.0[0], exp.0[0], 1e-5);
            assert_close(got.0[1], exp.0[1], 1e-5);
            assert_close(got.1[0], exp.1[0], 1e-5);
            assert_close(got.1[1], exp.1[1], 1e-5);
        };

        // Mask 5: tl=0, tr=1, br=0, bl=1 at level 0.4:
        // top=(0.4,0), right=(1,0.6), bottom=(0.6,1), left=(0,0.4).
        let (sep, cnt_sep) = marching_squares_cell(0.0, 1.0, 0.0, 1.0, 0.4, false);
        assert_eq!(cnt_sep, 2);
        // Without decider: (left, bottom) and (top, right).
        assert_seg(sep[0], ([0.0, 0.4], [0.6, 1.0]));
        assert_seg(sep[1], ([0.4, 0.0], [1.0, 0.6]));

        // With decider, average is 0.5 >= 0.4 -> connected high diagonal (bl-tr).
        let (conn, cnt_conn) = marching_squares_cell(0.0, 1.0, 0.0, 1.0, 0.4, true);
        assert_eq!(cnt_conn, 2);
        assert_seg(conn[0], ([0.0, 0.4], [0.4, 0.0]));
        assert_seg(conn[1], ([0.6, 1.0], [1.0, 0.6]));

        // Mask 10: tl=1, tr=0, br=1, bl=0 at level 0.4:
        // top=(0.6,0), right=(1,0.4), bottom=(0.4,1), left=(0,0.6).
        // With decider, average is 0.5 >= 0.4 -> connected high diagonal (tl-br).
        let (conn10, cnt10) = marching_squares_cell(1.0, 0.0, 1.0, 0.0, 0.4, true);
        assert_eq!(cnt10, 2);
        assert_seg(conn10[0], ([0.0, 0.6], [0.4, 1.0]));
        assert_seg(conn10[1], ([0.6, 0.0], [1.0, 0.4]));

        // Mask 10 without decider isolates high corners (tl, br).
        let (sep10, cnt_sep10) = marching_squares_cell(1.0, 0.0, 1.0, 0.0, 0.4, false);
        assert_eq!(cnt_sep10, 2);
        assert_seg(sep10[0], ([0.0, 0.6], [0.6, 0.0]));
        assert_seg(sep10[1], ([0.4, 1.0], [1.0, 0.4]));
    }

    #[test]
    fn contour_extraction_linear_plane_and_stitching() {
        // Horizontal ramp f(r, c) = c across 4x5 grid.
        let grid = HeatmapGrid::from_fn(4, 5, |_r, c| c as f32);
        let rect = Rect::from_coords(0.0, 0.0, 100.0, 80.0);
        // Level 1.5 sits halfway between col 1 center (30) and col 2 center (50) => x = 40.
        let segs = extract_contour_segments(&grid, rect, 1.5, false, true);
        assert_eq!(segs.len(), 3);
        for &[a, b] in &segs {
            assert_close(a.x, 40.0, 1e-4);
            assert_close(b.x, 40.0, 1e-4);
        }

        let chains = stitch_contour_segments(&segs, 1e-3);
        assert_eq!(chains.len(), 1);
        assert_eq!(chains[0].len(), 4);
        assert_close(chains[0][0].y, 10.0, 1e-4);
        assert_close(chains[0][3].y, 70.0, 1e-4);

        let sets = extract_all_contours(&grid, rect, &[0.5, 1.5, 2.5], false, true);
        assert_eq!(sets.len(), 3);
        for s in &sets {
            assert_eq!(s.segments.len(), 3);
        }
    }

    #[test]
    fn contour_gaussian_peaks_closed_loops_and_draw_list() {
        let grid = HeatmapGrid::gaussian_peaks(24, 24);
        let rect = Rect::from_coords(10.0, 10.0, 250.0, 250.0);
        let levels = compute_contour_levels(&grid, 6, None, None);
        assert_eq!(levels.len(), 6);

        let mut dl_stitched = DrawList::new();
        dl_stitched.reset_for_new_frame();
        let opts_stitched = ContourOptions {
            levels: 6,
            color: None,
            colormap: Colormap::Hot,
            major_every: 2,
            stitch_polylines: true,
            flip_y: true,
            ..ContourOptions::default()
        };
        let n1 = draw_contour_lines(&mut dl_stitched, rect, &grid, &opts_stitched);
        assert!(n1 > 0);
        assert_draw_list_valid(&dl_stitched);

        let mut dl_raw = DrawList::new();
        dl_raw.reset_for_new_frame();
        let opts_raw = ContourOptions {
            stitch_polylines: false,
            ..opts_stitched
        };
        let n2 = draw_contour_lines_at_levels(&mut dl_raw, rect, &grid, &levels, &opts_raw);
        assert_eq!(n1, n2);
        assert_draw_list_valid(&dl_raw);

        // Edge case: 1x1 grid yields zero contour segments.
        let tiny = HeatmapGrid::filled(1, 1, 5.0);
        assert_eq!(draw_contour_lines(&mut dl_raw, rect, &tiny, &opts_raw), 0);
        assert!(!compute_contour_levels(&tiny, 4, None, None).is_empty());
    }

    #[test]
    fn format_compact_value_handles_special_floats() {
        assert_eq!(format_compact_value(f32::NAN, 2), "NaN");
        assert_eq!(format_compact_value(f32::INFINITY, 2), "inf");
        assert_eq!(format_compact_value(f32::NEG_INFINITY, 2), "-inf");
        assert_eq!(format_compact_value(-0.000_1, 2), "0.00");
        assert_eq!(format_compact_value(3.141_59, 3), "3.142");
    }
}
