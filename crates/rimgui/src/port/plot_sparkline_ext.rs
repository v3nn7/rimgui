// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! `ImPlot`-style mini chart and sparkline toolkit built directly on [`DrawList`].
//!
//! Provides pure-Rust, zero-dependency 2D charting primitives suitable for telemetry
//! overlays, diagnostics windows, profilers, and compact financial dashboards:
//!
//! - [`AxisRange`] & [`AxisScale`] (`Linear`, `Log10`) for double-precision domain math
//!   with projection to screen-space [`Vec2`] coordinates.
//! - [`NiceTicks`] & [`compute_nice_ticks`] implementing Heckbert's *Nice Numbers for
//!   Graph Labels* algorithm, plus [`compute_log_ticks`] for decade axes.
//! - [`PlotSeries`] & [`OhlcBar`] data descriptors with bounds, statistics, lookup,
//!   moving average ([`compute_sma`], [`compute_ema`]), and OLS [`compute_linear_regression`].
//! - Complete chart renderers returning optional interactive hover readouts:
//!   - [`draw_multi_line_chart`]
//!   - [`draw_stacked_area_chart`]
//!   - [`draw_grouped_bar_chart`]
//!   - [`draw_scatter_plot`]
//!   - [`draw_candlestick_chart`]
//! - Compact inline sparkline helpers: [`draw_sparkline`], [`draw_sparkline_bars`],
//!   and [`draw_sparkline_range_band`].
//! - Interactive hover crosshair and floating tooltip readout helpers:
//!   [`HoverReadout`], [`CrosshairStyle`], [`compute_crosshair_readout`],
//!   [`compute_ohlc_readout`], and [`draw_crosshair_overlay`].
//!
//! All data-domain calculations use `f64` to preserve precision for large coordinates
//! (such as Unix timestamps or wide dynamic ranges) before converting to `f32` pixels.
//! Optional text rendering uses [`FontAtlas`] when provided; passing `None` renders
//! all geometry, grid lines, ticks, legends, crosshair lines, and tooltip backgrounds
//! without requiring a loaded font rasterizer.

use crate::draw::{DrawList, FontAtlas};
use crate::types::{
    DrawFlags, IM_COL32_A_MASK, Rect, Vec2, im_col32, im_col32_a, im_col32_b, im_col32_g,
    im_col32_r,
};

// ---------------------------------------------------------------------------
// Color & low-level geometry helpers
// ---------------------------------------------------------------------------

/// Default qualitative palette inspired by ImPlot / Tableau-10.
pub const DEFAULT_PLOT_PALETTE: [u32; 10] = [
    im_col32(78, 121, 167, 255),  // steel blue
    im_col32(242, 142, 43, 255),  // amber orange
    im_col32(225, 87, 89, 255),   // coral red
    im_col32(118, 183, 178, 255), // teal
    im_col32(89, 161, 79, 255),   // meadow green
    im_col32(237, 201, 72, 255),  // warm gold
    im_col32(176, 122, 161, 255), // muted purple
    im_col32(255, 157, 167, 255), // soft rose
    im_col32(156, 117, 95, 255),  // chestnut
    im_col32(186, 176, 172, 255), // warm gray
];

/// Returns a color from [`DEFAULT_PLOT_PALETTE`], wrapping cyclically.
#[inline]
pub const fn palette_color(index: usize) -> u32 {
    DEFAULT_PLOT_PALETTE[index % DEFAULT_PLOT_PALETTE.len()]
}

/// Multiplies a packed RGBA8 color's alpha channel by `alpha_mul` (clamped to `[0, 1]`).
#[inline]
pub fn with_alpha_mul(col: u32, alpha_mul: f32) -> u32 {
    let a = (im_col32_a(col) as f32 * alpha_mul.clamp(0.0, 1.0)).round() as u8;
    im_col32(im_col32_r(col), im_col32_g(col), im_col32_b(col), a)
}

/// Replaces a packed RGBA8 color's alpha channel with `alpha`.
#[inline]
pub const fn with_alpha(col: u32, alpha: u8) -> u32 {
    (col & !IM_COL32_A_MASK) | ((alpha as u32) << 24)
}

/// Linearly interpolates two packed RGBA8 colors.
#[inline]
pub fn lerp_col32(a: u32, b: u32, t: f32) -> u32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |c0: u8, c1: u8| -> u8 { (c0 as f32 + (c1 as f32 - c0 as f32) * t).round() as u8 };
    im_col32(
        mix(im_col32_r(a), im_col32_r(b)),
        mix(im_col32_g(a), im_col32_g(b)),
        mix(im_col32_b(a), im_col32_b(b)),
        mix(im_col32_a(a), im_col32_a(b)),
    )
}

/// Draws a dashed line segment between `p1` and `p2`.
pub fn draw_dashed_line(
    dl: &mut DrawList,
    p1: Vec2,
    p2: Vec2,
    col: u32,
    thickness: f32,
    dash_len: f32,
    gap_len: f32,
) {
    if (col & IM_COL32_A_MASK) == 0 || dash_len <= 0.0 {
        return;
    }
    let delta = p2 - p1;
    let total = delta.length();
    if total <= 1e-4 || !total.is_finite() {
        return;
    }
    let dir = delta / total;
    let step = dash_len + gap_len.max(0.0);
    if step <= dash_len {
        dl.add_line(p1, p2, col, thickness);
        return;
    }
    let mut dist = 0.0_f32;
    while dist < total {
        let end = (dist + dash_len).min(total);
        dl.add_line(p1 + dir * dist, p1 + dir * end, col, thickness);
        dist += step;
    }
}

/// Draws a filled vertical strip trapezoid handling winding order safely even if
/// the upper and lower edges swap or pinch (bowtie crossing).
fn draw_vertical_trapezoid(
    dl: &mut DrawList,
    x0: f32,
    x1: f32,
    y0_a: f32,
    y0_b: f32,
    y1_a: f32,
    y1_b: f32,
    col: u32,
) {
    if (col & IM_COL32_A_MASK) == 0 || (x1 - x0).abs() <= 1e-5 {
        return;
    }
    // Order left -> right.
    let (lx, rx, ly_a, ly_b, ry_a, ry_b) = if x0 <= x1 {
        (x0, x1, y0_a, y0_b, y1_a, y1_b)
    } else {
        (x1, x0, y1_a, y1_b, y0_a, y0_b)
    };
    let d0 = ly_b - ly_a; // positive => a is above b in screen coords (+Y down)
    let d1 = ry_b - ry_a;

    // Split at crossing if signs strictly oppose.
    if (d0 > 1e-5 && d1 < -1e-5) || (d0 < -1e-5 && d1 > 1e-5) {
        let t = (d0 / (d0 - d1)).clamp(0.0, 1.0);
        let mx = lx + (rx - lx) * t;
        let my = ly_a + (ry_a - ly_a) * t;
        let (lt, lb) = if ly_a <= ly_b { (ly_a, ly_b) } else { (ly_b, ly_a) };
        let (rt, rb) = if ry_a <= ry_b { (ry_a, ry_b) } else { (ry_b, ry_a) };
        if lb - lt > 1e-4 && mx - lx > 1e-4 {
            dl.add_triangle_filled(Vec2::new(lx, lt), Vec2::new(mx, my), Vec2::new(lx, lb), col);
        }
        if rb - rt > 1e-4 && rx - mx > 1e-4 {
            dl.add_triangle_filled(Vec2::new(mx, my), Vec2::new(rx, rt), Vec2::new(rx, rb), col);
        }
        return;
    }

    let (lt, lb) = if ly_a <= ly_b { (ly_a, ly_b) } else { (ly_b, ly_a) };
    let (rt, rb) = if ry_a <= ry_b { (ry_a, ry_b) } else { (ry_b, ry_a) };
    let h0 = lb - lt;
    let h1 = rb - rt;
    if h0 <= 1e-4 && h1 <= 1e-4 {
        return;
    }
    if h0 <= 1e-4 {
        dl.add_triangle_filled(Vec2::new(lx, lt), Vec2::new(rx, rt), Vec2::new(rx, rb), col);
    } else if h1 <= 1e-4 {
        dl.add_triangle_filled(Vec2::new(lx, lt), Vec2::new(rx, rt), Vec2::new(lx, lb), col);
    } else {
        // Clockwise in screen coordinates (+Y down): TL -> TR -> BR -> BL.
        let pts = [
            Vec2::new(lx, lt),
            Vec2::new(rx, rt),
            Vec2::new(rx, rb),
            Vec2::new(lx, lb),
        ];
        dl.add_convex_poly_filled(&pts, col);
    }
}

/// Optional text rendering helper that silently no-ops when `atlas` is `None`.
#[inline]
fn draw_text_opt(dl: &mut DrawList, atlas: Option<&FontAtlas>, pos: Vec2, col: u32, text: &str) {
    if let Some(a) = atlas {
        dl.add_text_with_atlas(a, pos, col, text);
    }
}

/// Estimates text size using `atlas`, or falls back to a fixed monospace heuristic.
#[inline]
fn measure_text_opt(atlas: Option<&FontAtlas>, text: &str) -> Vec2 {
    if let Some(a) = atlas {
        a.calc_text_size(text)
    } else {
        let mut max_cols = 0usize;
        let mut lines = 1usize;
        let mut cur = 0usize;
        for ch in text.chars() {
            if ch == '\n' {
                max_cols = max_cols.max(cur);
                cur = 0;
                lines += 1;
            } else if ch != '\r' {
                cur += 1;
            }
        }
        max_cols = max_cols.max(cur);
        Vec2::new(max_cols as f32 * 7.0, lines as f32 * 13.0)
    }
}

// ---------------------------------------------------------------------------
// AxisScale, AxisRange, NiceTicks, compute_nice_ticks
// ---------------------------------------------------------------------------

/// Scaling mode for a plot axis.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AxisScale {
    /// Standard linear mapping.
    #[default]
    Linear,
    /// Base-10 logarithmic mapping (values must be strictly positive).
    Log10,
}

/// Closed domain interval `[min, max]` for a plot axis, stored in `f64`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AxisRange {
    pub min: f64,
    pub max: f64,
}

impl Default for AxisRange {
    #[inline]
    fn default() -> Self {
        Self { min: 0.0, max: 1.0 }
    }
}

impl AxisRange {
    /// Standard unit interval `[0, 1]`.
    pub const UNIT: Self = Self { min: 0.0, max: 1.0 };

    /// Creates a new axis range without reordering.
    #[inline]
    pub const fn new(min: f64, max: f64) -> Self {
        Self { min, max }
    }

    /// Creates a normalized axis range ordering `a` and `b` so `min <= max`.
    #[inline]
    pub fn ordered(a: f64, b: f64) -> Self {
        if a <= b {
            Self { min: a, max: b }
        } else {
            Self { min: b, max: a }
        }
    }

    /// Returns `true` if both bounds are finite and `min <= max`.
    #[inline]
    pub fn is_valid(self) -> bool {
        self.min.is_finite() && self.max.is_finite() && self.min <= self.max
    }

    /// Returns `true` if both bounds are finite and `max > min`.
    #[inline]
    pub fn has_positive_span(self) -> bool {
        self.min.is_finite() && self.max.is_finite() && self.max > self.min
    }

    /// Returns `max - min`.
    #[inline]
    pub fn span(self) -> f64 {
        self.max - self.min
    }

    /// Returns the midpoint `(min + max) * 0.5`.
    #[inline]
    pub fn center(self) -> f64 {
        (self.min + self.max) * 0.5
    }

    /// Returns `true` if `value` lies within `[min, max]`.
    #[inline]
    pub fn contains(self, value: f64) -> bool {
        value >= self.min && value <= self.max
    }

    /// Clamps `value` into `[min, max]`.
    #[inline]
    pub fn clamp(self, value: f64) -> f64 {
        value.clamp(self.min, self.max)
    }

    /// Computes a tight range enclosing all finite values in `values`.
    /// Returns `None` if no finite value is present.
    pub fn from_values(values: &[f64]) -> Option<Self> {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut found = false;
        for &v in values {
            if v.is_finite() {
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
                found = true;
            }
        }
        if found { Some(Self { min, max }) } else { None }
    }

    /// Computes a tight range enclosing all strictly positive finite values.
    pub fn from_positive_values(values: &[f64]) -> Option<Self> {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut found = false;
        for &v in values {
            if v.is_finite() && v > 0.0 {
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
                found = true;
            }
        }
        if found { Some(Self { min, max }) } else { None }
    }

    /// Returns the union enclosing both `self` and `other`.
    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Expands `self` to include `value` if finite.
    #[inline]
    pub fn include(&mut self, value: f64) {
        if value.is_finite() {
            if value < self.min {
                self.min = value;
            }
            if value > self.max {
                self.max = value;
            }
        }
    }

    /// Ensures a degenerate (`min == max`) or inverted range expands to a non-zero span.
    pub fn ensure_nonzero(self) -> Self {
        if !self.min.is_finite() || !self.max.is_finite() {
            return Self::UNIT;
        }
        let ordered = Self::ordered(self.min, self.max);
        let span = ordered.span();
        if span > 1e-12 {
            return ordered;
        }
        let pad = if ordered.min.abs() > 1.0 {
            ordered.min.abs() * 0.1
        } else {
            0.5
        };
        Self {
            min: ordered.min - pad,
            max: ordered.max + pad,
        }
    }

    /// Ensures a positive log10 range with non-zero span.
    pub fn ensure_positive_log(self) -> Self {
        let fallback = Self { min: 1.0, max: 10.0 };
        if !self.min.is_finite() || !self.max.is_finite() {
            return fallback;
        }
        let mut lo = self.min.min(self.max);
        let mut hi = self.min.max(self.max);
        if hi <= 0.0 {
            return fallback;
        }
        if lo <= 0.0 {
            lo = (hi * 1e-3).max(1e-12);
        }
        if hi <= lo * (1.0 + 1e-9) {
            lo *= 0.5;
            hi *= 2.0;
        }
        Self { min: lo, max: hi }
    }

    /// Adds fractional padding on both ends (e.g., `0.05` adds 5% below and above).
    #[inline]
    pub fn padded(self, frac: f64) -> Self {
        let base = self.ensure_nonzero();
        let pad = base.span() * frac.max(0.0);
        Self {
            min: base.min - pad,
            max: base.max + pad,
        }
    }

    /// Returns a range expanded by `pad` so that `0.0` is included.
    #[inline]
    pub fn include_zero(self) -> Self {
        Self {
            min: self.min.min(0.0),
            max: self.max.max(0.0),
        }
    }

    /// Translates the range by `delta`.
    #[inline]
    pub fn pan(self, delta: f64) -> Self {
        Self {
            min: self.min + delta,
            max: self.max + delta,
        }
    }

    /// Zooms the range around `pivot` by `factor` (`factor > 1` zooms in, `< 1` zooms out).
    #[inline]
    pub fn zoom(self, factor: f64, pivot: f64) -> Self {
        let f = if factor.is_finite() && factor > 1e-9 {
            factor
        } else {
            1.0
        };
        Self {
            min: pivot + (self.min - pivot) / f,
            max: pivot + (self.max - pivot) / f,
        }
    }

    /// Maps a data value to normalized `[0, 1]` ratio along this range.
    pub fn normalize(self, value: f64, scale: AxisScale) -> f64 {
        match scale {
            AxisScale::Linear => {
                let s = self.span();
                if s.abs() <= 1e-15 || !s.is_finite() {
                    0.5
                } else {
                    (value - self.min) / s
                }
            }
            AxisScale::Log10 => {
                let r = self.ensure_positive_log();
                if !value.is_finite() || value <= 0.0 {
                    0.0
                } else {
                    let lo = r.min.log10();
                    let hi = r.max.log10();
                    let span = hi - lo;
                    if span.abs() <= 1e-15 {
                        0.5
                    } else {
                        (value.log10() - lo) / span
                    }
                }
            }
        }
    }

    /// Maps a normalized `[0, 1]` ratio back to a data value along this range.
    pub fn denormalize(self, t: f64, scale: AxisScale) -> f64 {
        match scale {
            AxisScale::Linear => self.min + (self.max - self.min) * t,
            AxisScale::Log10 => {
                let r = self.ensure_positive_log();
                let lo = r.min.log10();
                let hi = r.max.log10();
                10.0_f64.powf(lo + (hi - lo) * t)
            }
        }
    }

    /// Projects a data X coordinate into pixel X inside `rect`.
    #[inline]
    pub fn data_to_screen_x(self, x: f64, rect: Rect, scale: AxisScale) -> f32 {
        let t = self.normalize(x, scale) as f32;
        rect.min.x + t * rect.width()
    }

    /// Projects a data Y coordinate into pixel Y inside `rect` (inverted: max at top).
    #[inline]
    pub fn data_to_screen_y(self, y: f64, rect: Rect, scale: AxisScale) -> f32 {
        let t = self.normalize(y, scale) as f32;
        rect.max.y - t * rect.height()
    }

    /// Unprojects a pixel X coordinate inside `rect` into data X.
    #[inline]
    pub fn screen_to_data_x(self, sx: f32, rect: Rect, scale: AxisScale) -> f64 {
        let w = rect.width();
        let t = if w.abs() <= 1e-6 {
            0.5
        } else {
            ((sx - rect.min.x) / w) as f64
        };
        self.denormalize(t, scale)
    }

    /// Unprojects a pixel Y coordinate inside `rect` into data Y (max at top).
    #[inline]
    pub fn screen_to_data_y(self, sy: f32, rect: Rect, scale: AxisScale) -> f64 {
        let h = rect.height();
        let t = if h.abs() <= 1e-6 {
            0.5
        } else {
            ((rect.max.y - sy) / h) as f64
        };
        self.denormalize(t, scale)
    }

    /// Returns a human-readable rounded `AxisRange` using [`compute_nice_ticks`].
    #[inline]
    pub fn snapped_nice(self, max_ticks: usize) -> Self {
        let ticks = compute_nice_ticks(self, max_ticks);
        ticks.range()
    }
}

/// Output of [`compute_nice_ticks`] or [`compute_log_ticks`].
#[derive(Clone, Debug, PartialEq)]
pub struct NiceTicks {
    /// Nice lower bound `<=` requested `min` (for linear ticks).
    pub min: f64,
    /// Nice upper bound `>=` requested `max` (for linear ticks).
    pub max: f64,
    /// Uniform spacing between adjacent linear ticks (`0.0` for log decade ticks).
    pub step: f64,
    /// Recommended number of fractional decimal places for displaying tick labels.
    pub decimals: usize,
    /// Ordered tick positions in data space.
    pub values: Vec<f64>,
}

impl NiceTicks {
    /// Returns `AxisRange::new(self.min, self.max)`.
    #[inline]
    pub const fn range(&self) -> AxisRange {
        AxisRange {
            min: self.min,
            max: self.max,
        }
    }

    /// Returns `true` if there are no tick values.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Returns the number of tick values.
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Formats the tick at `index` using [`format_tick_value`].
    pub fn format_label(&self, index: usize) -> Option<String> {
        self.values
            .get(index)
            .map(|&v| format_tick_value(v, self.decimals))
    }

    /// Formats all tick values into strings.
    pub fn format_all_labels(&self) -> Vec<String> {
        self.values
            .iter()
            .map(|&v| format_tick_value(v, self.decimals))
            .collect()
    }
}

/// Heckbert's `nicenum(x, round)` helper.
///
/// Rounds `x` to a "nice" number of the form `{1, 2, 5} * 10^n` (when `round` is
/// `true`) or finds the smallest nice number `>= x` (when `round` is `false`).
pub fn nice_num(x: f64, round: bool) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    let exp = x.log10().floor();
    let f = x / 10.0_f64.powf(exp);
    let nf = if round {
        if f < 1.5 {
            1.0
        } else if f < 3.0 {
            2.0
        } else if f < 7.0 {
            5.0
        } else {
            10.0
        }
    } else if f <= 1.0 {
        1.0
    } else if f <= 2.0 {
        2.0
    } else if f <= 5.0 {
        5.0
    } else {
        10.0
    };
    nf * 10.0_f64.powf(exp)
}

/// Computes clean linear axis ticks covering `range` using Heckbert's algorithm.
///
/// Always returns finite, strictly increasing ticks with at least two entries.
/// `max_ticks` is clamped to `[2, 64]`.
pub fn compute_nice_ticks(range: AxisRange, max_ticks: usize) -> NiceTicks {
    let target = max_ticks.clamp(2, 64);
    let safe = range.ensure_nonzero();
    let nice_range = nice_num(safe.span(), false);
    let step = nice_num(nice_range / (target - 1) as f64, true);

    let nice_min = (safe.min / step).floor() * step;
    let nice_max = (safe.max / step).ceil() * step;

    let decimals = if step >= 1.0 {
        0
    } else {
        ((-step.log10()).ceil() as isize).clamp(0, 9) as usize
    };

    let mut values = Vec::with_capacity(target + 2);
    let eps = step * 0.5;
    let mut i = 0_usize;
    loop {
        let raw = nice_min + i as f64 * step;
        if raw > nice_max + eps || i > 128 {
            break;
        }
        // Snap near-zero floating point dust to exact 0.0.
        let v = if raw.abs() < step * 1e-9 { 0.0 } else { raw };
        values.push(v);
        i += 1;
    }
    if values.len() < 2 {
        values.clear();
        values.push(nice_min);
        values.push(nice_min + step);
    }

    NiceTicks {
        min: nice_min,
        max: nice_max.max(nice_min + step),
        step,
        decimals,
        values,
    }
}

/// Computes base-10 logarithmic decade ticks covering a positive `range`.
pub fn compute_log_ticks(range: AxisRange) -> NiceTicks {
    let safe = range.ensure_positive_log();
    let min_exp = safe.min.log10().floor() as i32;
    let max_exp = safe.max.log10().ceil() as i32;
    let clamped_max = max_exp.max(min_exp + 1).min(min_exp + 64);

    let mut values = Vec::with_capacity((clamped_max - min_exp + 1) as usize);
    for e in min_exp..=clamped_max {
        values.push(10.0_f64.powi(e));
    }
    let decimals = if min_exp < 0 {
        (-min_exp).min(9) as usize
    } else {
        0
    };

    NiceTicks {
        min: 10.0_f64.powi(min_exp),
        max: 10.0_f64.powi(clamped_max),
        step: 0.0,
        decimals,
        values,
    }
}

/// Formats a numeric tick value cleanly, stripping redundant `-0` and using
/// scientific notation for extreme magnitudes.
pub fn format_tick_value(value: f64, decimals: usize) -> String {
    if !value.is_finite() {
        return if value.is_nan() {
            "NaN".to_string()
        } else if value.is_sign_positive() {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    let v = if value == 0.0 { 0.0 } else { value };
    let abs = v.abs();
    if abs != 0.0 && !(1e-4..1e7).contains(&abs) {
        return format!("{v:.2e}");
    }
    let d = decimals.min(9);
    let mut s = format!("{v:.d$}");
    if s == "-0" || s.starts_with("-0.") && s[3..].chars().all(|c| c == '0') {
        s.remove(0);
    }
    s
}

// ---------------------------------------------------------------------------
// Statistics & smoothing helpers
// ---------------------------------------------------------------------------

/// Result of an ordinary least squares (OLS) linear regression `y = slope * x + intercept`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LinearRegression {
    pub slope: f64,
    pub intercept: f64,
    /// Coefficient of determination `R^2` in `[0, 1]` (or `0.0` if degenerate).
    pub r_squared: f64,
}

impl LinearRegression {
    /// Evaluates the fitted line at `x`.
    #[inline]
    pub fn eval(self, x: f64) -> f64 {
        self.slope * x + self.intercept
    }
}

/// Computes an OLS linear fit across finite `(xs[i], ys[i])` pairs.
/// Returns `None` if fewer than 2 valid points exist or all `x` values are identical.
pub fn compute_linear_regression(xs: &[f64], ys: &[f64]) -> Option<LinearRegression> {
    let n_total = xs.len().min(ys.len());
    let mut count = 0.0_f64;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for i in 0..n_total {
        let x = xs[i];
        let y = ys[i];
        if x.is_finite() && y.is_finite() {
            count += 1.0;
            sum_x += x;
            sum_y += y;
        }
    }
    if count < 2.0 {
        return None;
    }
    let mean_x = sum_x / count;
    let mean_y = sum_y / count;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    let mut syy = 0.0_f64;
    for i in 0..n_total {
        let x = xs[i];
        let y = ys[i];
        if x.is_finite() && y.is_finite() {
            let dx = x - mean_x;
            let dy = y - mean_y;
            sxx += dx * dx;
            sxy += dx * dy;
            syy += dy * dy;
        }
    }
    if sxx.abs() <= 1e-18 {
        return None;
    }
    let slope = sxy / sxx;
    let intercept = mean_y - slope * mean_x;
    let r_squared = if syy.abs() <= 1e-18 {
        1.0
    } else {
        ((sxy * sxy) / (sxx * syy)).clamp(0.0, 1.0)
    };
    Some(LinearRegression {
        slope,
        intercept,
        r_squared,
    })
}

/// Computes a simple moving average (SMA) of length `window`.
/// Positions before `window - 1` hold `f64::NAN`.
pub fn compute_sma(values: &[f64], window: usize) -> Vec<f64> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    let w = window.max(1);
    let mut out = vec![f64::NAN; n];
    if w > n {
        return out;
    }
    let mut sum = 0.0_f64;
    let mut nan_count = 0_usize;
    for i in 0..n {
        let v = values[i];
        if v.is_finite() {
            sum += v;
        } else {
            nan_count += 1;
        }
        if i >= w {
            let prev = values[i - w];
            if prev.is_finite() {
                sum -= prev;
            } else {
                nan_count -= 1;
            }
        }
        if i + 1 >= w && nan_count == 0 {
            out[i] = sum / w as f64;
        }
    }
    out
}

/// Computes an exponential moving average (EMA) with smoothing factor `alpha = 2 / (period + 1)`.
/// Seeds from the first finite value; preserves `f64::NAN` prior to the seed or on non-finite input.
pub fn compute_ema(values: &[f64], period: usize) -> Vec<f64> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    let k = 2.0 / (period.max(1) as f64 + 1.0);
    let mut out = vec![f64::NAN; n];
    let mut prev: Option<f64> = None;
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let ema = match prev {
            None => v,
            Some(p) => v * k + p * (1.0 - k),
        };
        prev = Some(ema);
        out[i] = ema;
    }
    out
}

// ---------------------------------------------------------------------------
// Marker shapes, Legend, Theme, Layout
// ---------------------------------------------------------------------------

/// Point marker shapes supported by line and scatter charts.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MarkerShape {
    #[default]
    None,
    Circle,
    CircleFilled,
    Square,
    SquareFilled,
    Diamond,
    DiamondFilled,
    Triangle,
    TriangleFilled,
    Cross,
    Plus,
}

/// Renders a marker glyph centered at `center` with half-extent `radius`.
pub fn draw_marker(
    dl: &mut DrawList,
    center: Vec2,
    shape: MarkerShape,
    radius: f32,
    col: u32,
    thickness: f32,
) {
    if shape == MarkerShape::None || radius <= 0.0 || (col & IM_COL32_A_MASK) == 0 {
        return;
    }
    match shape {
        MarkerShape::None => {}
        MarkerShape::Circle => dl.add_circle_ex(center, radius, col, 12, thickness),
        MarkerShape::CircleFilled => dl.add_circle_filled_ex(center, radius, col, 12),
        MarkerShape::Square => dl.add_rect_ex(
            center - Vec2::splat(radius),
            center + Vec2::splat(radius),
            col,
            0.0,
            DrawFlags::NONE,
            thickness,
        ),
        MarkerShape::SquareFilled => {
            dl.add_rect_filled(center - Vec2::splat(radius), center + Vec2::splat(radius), col);
        }
        MarkerShape::Diamond => {
            let pts = [
                Vec2::new(center.x, center.y - radius),
                Vec2::new(center.x + radius, center.y),
                Vec2::new(center.x, center.y + radius),
                Vec2::new(center.x - radius, center.y),
            ];
            dl.add_polyline(&pts, col, DrawFlags::CLOSED, thickness);
        }
        MarkerShape::DiamondFilled => {
            let pts = [
                Vec2::new(center.x, center.y - radius),
                Vec2::new(center.x + radius, center.y),
                Vec2::new(center.x, center.y + radius),
                Vec2::new(center.x - radius, center.y),
            ];
            dl.add_convex_poly_filled(&pts, col);
        }
        MarkerShape::Triangle => {
            let h = radius * 0.9;
            dl.add_triangle(
                Vec2::new(center.x, center.y - radius),
                Vec2::new(center.x + radius, center.y + h),
                Vec2::new(center.x - radius, center.y + h),
                col,
                thickness,
            );
        }
        MarkerShape::TriangleFilled => {
            let h = radius * 0.9;
            dl.add_triangle_filled(
                Vec2::new(center.x, center.y - radius),
                Vec2::new(center.x + radius, center.y + h),
                Vec2::new(center.x - radius, center.y + h),
                col,
            );
        }
        MarkerShape::Cross => {
            let r = radius * 0.85;
            dl.add_line(
                Vec2::new(center.x - r, center.y - r),
                Vec2::new(center.x + r, center.y + r),
                col,
                thickness,
            );
            dl.add_line(
                Vec2::new(center.x + r, center.y - r),
                Vec2::new(center.x - r, center.y + r),
                col,
                thickness,
            );
        }
        MarkerShape::Plus => {
            dl.add_line(
                Vec2::new(center.x - radius, center.y),
                Vec2::new(center.x + radius, center.y),
                col,
                thickness,
            );
            dl.add_line(
                Vec2::new(center.x, center.y - radius),
                Vec2::new(center.x, center.y + radius),
                col,
                thickness,
            );
        }
    }
}

/// Legend corner placement inside a chart frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LegendPosition {
    None,
    #[default]
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

/// Visual theme colors shared across all charts in this module.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PlotTheme {
    pub background: u32,
    pub plot_background: u32,
    pub border: u32,
    pub grid_major: u32,
    pub grid_minor: u32,
    pub axis_line: u32,
    pub text: u32,
    pub text_muted: u32,
    pub legend_bg: u32,
    pub legend_border: u32,
    pub tooltip_bg: u32,
    pub tooltip_border: u32,
    pub crosshair_line: u32,
    pub zero_line: u32,
    pub rounding: u8,
}

impl Default for PlotTheme {
    fn default() -> Self {
        Self::dark()
    }
}

impl PlotTheme {
    /// Default dark theme matching Dear ImGui's `StyleColorsDark`.
    pub const fn dark() -> Self {
        Self {
            background: im_col32(22, 24, 28, 255),
            plot_background: im_col32(15, 17, 21, 255),
            border: im_col32(62, 68, 81, 255),
            grid_major: im_col32(55, 62, 74, 150),
            grid_minor: im_col32(42, 47, 56, 90),
            axis_line: im_col32(120, 128, 142, 220),
            text: im_col32(230, 234, 240, 255),
            text_muted: im_col32(150, 158, 172, 255),
            legend_bg: im_col32(20, 22, 26, 215),
            legend_border: im_col32(82, 89, 102, 200),
            tooltip_bg: im_col32(18, 20, 24, 235),
            tooltip_border: im_col32(110, 120, 138, 235),
            crosshair_line: im_col32(215, 220, 230, 175),
            zero_line: im_col32(140, 148, 162, 180),
            rounding: 3,
        }
    }

    /// Clean light theme matching Dear ImGui's `StyleColorsLight`.
    pub const fn light() -> Self {
        Self {
            background: im_col32(246, 247, 249, 255),
            plot_background: im_col32(255, 255, 255, 255),
            border: im_col32(198, 204, 214, 255),
            grid_major: im_col32(210, 216, 224, 180),
            grid_minor: im_col32(232, 236, 242, 140),
            axis_line: im_col32(120, 128, 140, 230),
            text: im_col32(30, 34, 42, 255),
            text_muted: im_col32(98, 106, 120, 255),
            legend_bg: im_col32(252, 253, 255, 225),
            legend_border: im_col32(182, 190, 202, 220),
            tooltip_bg: im_col32(250, 251, 253, 245),
            tooltip_border: im_col32(140, 150, 168, 240),
            crosshair_line: im_col32(60, 70, 88, 165),
            zero_line: im_col32(130, 138, 152, 190),
            rounding: 3,
        }
    }
}

/// Padding in pixels between the outer chart frame and the inner plot canvas.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChartMargins {
    pub left: f32,
    pub right: f32,
    pub top: f32,
    pub bottom: f32,
}

impl Default for ChartMargins {
    fn default() -> Self {
        Self {
            left: 52.0,
            right: 14.0,
            top: 22.0,
            bottom: 26.0,
        }
    }
}

impl ChartMargins {
    /// Compact margins suitable for embedded mini charts or sparklines with axes.
    pub const fn compact() -> Self {
        Self {
            left: 36.0,
            right: 8.0,
            top: 8.0,
            bottom: 18.0,
        }
    }

    /// Zero margins (plot fills the entire frame).
    pub const fn zero() -> Self {
        Self {
            left: 0.0,
            right: 0.0,
            top: 0.0,
            bottom: 0.0,
        }
    }
}

/// Resolved frame and inner plot canvas rectangles.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChartLayout {
    pub frame_rect: Rect,
    pub plot_rect: Rect,
}

impl ChartLayout {
    /// Computes the inner plot area from `frame_rect` and `margins`, clamping
    /// margins gracefully when the frame is very small.
    pub fn compute(frame_rect: Rect, margins: ChartMargins) -> Self {
        let min_x = (frame_rect.min.x + margins.left.max(0.0)).min(frame_rect.max.x);
        let max_x = (frame_rect.max.x - margins.right.max(0.0)).max(min_x);
        let min_y = (frame_rect.min.y + margins.top.max(0.0)).min(frame_rect.max.y);
        let max_y = (frame_rect.max.y - margins.bottom.max(0.0)).max(min_y);
        Self {
            frame_rect,
            plot_rect: Rect::from_coords(min_x, min_y, max_x, max_y),
        }
    }
}

// ---------------------------------------------------------------------------
// PlotSeries & OhlcBar
// ---------------------------------------------------------------------------

/// A borrowed XY data series with styling metadata.
///
/// When `xs` is empty, implicit indices `0.0, 1.0, 2.0, ...` are used for the
/// X coordinates of `ys`.
#[derive(Clone, Debug, PartialEq)]
pub struct PlotSeries<'a> {
    pub name: &'a str,
    pub xs: &'a [f64],
    pub ys: &'a [f64],
    pub color: u32,
    pub line_thickness: f32,
    pub fill_alpha: f32,
    pub marker: MarkerShape,
    pub marker_size: f32,
    pub visible: bool,
}

impl<'a> PlotSeries<'a> {
    /// Creates a series with implicit integer X indices `0..ys.len()`.
    #[inline]
    pub const fn new(name: &'a str, ys: &'a [f64], color: u32) -> Self {
        Self {
            name,
            xs: &[],
            ys,
            color,
            line_thickness: 1.75,
            fill_alpha: 0.0,
            marker: MarkerShape::None,
            marker_size: 3.5,
            visible: true,
        }
    }

    /// Creates a series with explicit `xs` and `ys` slices.
    #[inline]
    pub const fn with_xy(name: &'a str, xs: &'a [f64], ys: &'a [f64], color: u32) -> Self {
        Self {
            name,
            xs,
            ys,
            color,
            line_thickness: 1.75,
            fill_alpha: 0.0,
            marker: MarkerShape::None,
            marker_size: 3.5,
            visible: true,
        }
    }

    #[inline]
    pub const fn with_thickness(mut self, thickness: f32) -> Self {
        self.line_thickness = thickness;
        self
    }

    #[inline]
    pub const fn with_fill_alpha(mut self, alpha: f32) -> Self {
        self.fill_alpha = alpha;
        self
    }

    #[inline]
    pub const fn with_marker(mut self, marker: MarkerShape, size: f32) -> Self {
        self.marker = marker;
        self.marker_size = size;
        self
    }

    #[inline]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Effective number of points in this series.
    #[inline]
    pub fn len(&self) -> usize {
        if self.xs.is_empty() {
            self.ys.len()
        } else {
            self.xs.len().min(self.ys.len())
        }
    }

    /// Returns `true` if this series has zero points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the X coordinate at `index` (explicit or implicit `index as f64`).
    #[inline]
    pub fn x_at(&self, index: usize) -> f64 {
        if self.xs.is_empty() {
            index as f64
        } else {
            self.xs[index]
        }
    }

    /// Returns the `(x, y)` pair at `index`, if in bounds.
    #[inline]
    pub fn point_at(&self, index: usize) -> Option<(f64, f64)> {
        if index < self.len() {
            Some((self.x_at(index), self.ys[index]))
        } else {
            None
        }
    }

    /// Computes tight `(x_range, y_range)` over all finite points.
    pub fn bounds(&self) -> Option<(AxisRange, AxisRange)> {
        let n = self.len();
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        let mut found = false;
        for i in 0..n {
            let x = self.x_at(i);
            let y = self.ys[i];
            if x.is_finite() && y.is_finite() {
                x_min = x_min.min(x);
                x_max = x_max.max(x);
                y_min = y_min.min(y);
                y_max = y_max.max(y);
                found = true;
            }
        }
        if found {
            Some((AxisRange::new(x_min, x_max), AxisRange::new(y_min, y_max)))
        } else {
            None
        }
    }

    /// Arithmetic mean of all finite Y values.
    pub fn mean_y(&self) -> Option<f64> {
        let n = self.len();
        let mut sum = 0.0_f64;
        let mut count = 0_usize;
        for i in 0..n {
            let y = self.ys[i];
            if y.is_finite() {
                sum += y;
                count += 1;
            }
        }
        if count > 0 {
            Some(sum / count as f64)
        } else {
            None
        }
    }

    /// Finds the finite point whose X coordinate is closest to `target_x`.
    pub fn nearest_by_x(&self, target_x: f64) -> Option<(usize, f64, f64)> {
        if !target_x.is_finite() {
            return None;
        }
        let n = self.len();
        let mut best: Option<(usize, f64, f64, f64)> = None;
        for i in 0..n {
            let x = self.x_at(i);
            let y = self.ys[i];
            if !x.is_finite() || !y.is_finite() {
                continue;
            }
            let dist = (x - target_x).abs();
            if best.is_none_or(|b| dist < b.3) {
                best = Some((i, x, y, dist));
            }
        }
        best.map(|(i, x, y, _)| (i, x, y))
    }

    /// Linearly interpolates `y` at `target_x` assuming `xs` are non-decreasing.
    pub fn sample_linear(&self, target_x: f64) -> Option<f64> {
        let n = self.len();
        if n == 0 || !target_x.is_finite() {
            return None;
        }
        let mut prev: Option<(f64, f64)> = None;
        for i in 0..n {
            let x = self.x_at(i);
            let y = self.ys[i];
            if !x.is_finite() || !y.is_finite() {
                continue;
            }
            if (x - target_x).abs() <= 1e-12 {
                return Some(y);
            }
            if x > target_x {
                return match prev {
                    None => Some(y),
                    Some((px, py)) => {
                        let dx = x - px;
                        if dx.abs() <= 1e-15 {
                            Some(y)
                        } else {
                            let t = (target_x - px) / dx;
                            Some(py + (y - py) * t)
                        }
                    }
                };
            }
            prev = Some((x, y));
        }
        prev.map(|(_, py)| py)
    }
}

/// Computes combined `(x_range, y_range)` across all visible series.
pub fn compute_series_bounds(series: &[PlotSeries<'_>]) -> Option<(AxisRange, AxisRange)> {
    let mut acc: Option<(AxisRange, AxisRange)> = None;
    for s in series {
        if !s.visible {
            continue;
        }
        if let Some((xr, yr)) = s.bounds() {
            acc = Some(match acc {
                None => (xr, yr),
                Some((ax, ay)) => (ax.union(xr), ay.union(yr)),
            });
        }
    }
    acc
}

/// One financial OHLC (Open-High-Low-Close) candlestick bar with optional volume.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct OhlcBar {
    pub x: f64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

impl OhlcBar {
    /// Creates an OHLC bar with `volume = 0.0`.
    #[inline]
    pub const fn new(x: f64, open: f64, high: f64, low: f64, close: f64) -> Self {
        Self {
            x,
            open,
            high,
            low,
            close,
            volume: 0.0,
        }
    }

    /// Creates an OHLC bar including volume.
    #[inline]
    pub const fn with_volume(
        x: f64,
        open: f64,
        high: f64,
        low: f64,
        close: f64,
        volume: f64,
    ) -> Self {
        Self {
            x,
            open,
            high,
            low,
            close,
            volume,
        }
    }

    /// Returns `true` if all OHLC prices and `x` are finite.
    #[inline]
    pub fn is_valid(self) -> bool {
        self.x.is_finite()
            && self.open.is_finite()
            && self.high.is_finite()
            && self.low.is_finite()
            && self.close.is_finite()
    }

    /// Returns `true` when `close > open`.
    #[inline]
    pub fn is_bullish(self) -> bool {
        self.close > self.open
    }

    /// Returns `true` when `close < open`.
    #[inline]
    pub fn is_bearish(self) -> bool {
        self.close < self.open
    }

    /// Returns `true` when `close == open`.
    #[inline]
    pub fn is_doji(self) -> bool {
        (self.close - self.open).abs() <= 1e-12
    }

    /// Lower edge of the candle body (`min(open, close)`).
    #[inline]
    pub fn body_min(self) -> f64 {
        self.open.min(self.close)
    }

    /// Upper edge of the candle body (`max(open, close)`).
    #[inline]
    pub fn body_max(self) -> f64 {
        self.open.max(self.close)
    }

    /// Total high-to-low price spread.
    #[inline]
    pub fn total_range(self) -> f64 {
        (self.high - self.low).max(0.0)
    }

    /// Classic typical price `(high + low + close) / 3`.
    #[inline]
    pub fn typical_price(self) -> f64 {
        (self.high + self.low + self.close) / 3.0
    }

    /// Midpoint `(high + low) * 0.5`.
    #[inline]
    pub fn mid_price(self) -> f64 {
        (self.high + self.low) * 0.5
    }
}

/// Computes `(x_range, price_range, max_volume)` across valid OHLC bars.
pub fn compute_ohlc_bounds(bars: &[OhlcBar]) -> Option<(AxisRange, AxisRange, f64)> {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    let mut max_vol = 0.0_f64;
    let mut found = false;
    for &b in bars {
        if !b.is_valid() {
            continue;
        }
        x_min = x_min.min(b.x);
        x_max = x_max.max(b.x);
        let lo = b.low.min(b.open).min(b.close).min(b.high);
        let hi = b.high.max(b.open).max(b.close).max(b.low);
        y_min = y_min.min(lo);
        y_max = y_max.max(hi);
        if b.volume.is_finite() && b.volume > max_vol {
            max_vol = b.volume;
        }
        found = true;
    }
    if found {
        Some((AxisRange::new(x_min, x_max), AxisRange::new(y_min, y_max), max_vol))
    } else {
        None
    }
}

/// Estimates the median positive spacing between consecutive OHLC `x` values.
fn estimate_bar_spacing(bars: &[OhlcBar]) -> f64 {
    if bars.len() < 2 {
        return 1.0;
    }
    let mut diffs = Vec::with_capacity(bars.len() - 1);
    for pair in bars.windows(2) {
        let d = (pair[1].x - pair[0].x).abs();
        if d.is_finite() && d > 1e-12 {
            diffs.push(d);
        }
    }
    if diffs.is_empty() {
        return 1.0;
    }
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    diffs[diffs.len() / 2]
}

// ---------------------------------------------------------------------------
// Interactive hover crosshair & tooltip readout
// ---------------------------------------------------------------------------

/// Visual configuration for hover crosshair lines and tooltip boxes.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CrosshairStyle {
    pub enabled: bool,
    pub show_vertical: bool,
    pub show_horizontal: bool,
    pub dashed: bool,
    pub dash_len: f32,
    pub gap_len: f32,
    pub thickness: f32,
    pub show_markers: bool,
    pub marker_radius: f32,
    pub show_tooltip: bool,
    pub tooltip_offset: Vec2,
    pub tooltip_padding: Vec2,
    pub snap_to_data: bool,
    pub value_decimals: usize,
}

impl Default for CrosshairStyle {
    fn default() -> Self {
        Self {
            enabled: true,
            show_vertical: true,
            show_horizontal: true,
            dashed: true,
            dash_len: 4.0,
            gap_len: 3.0,
            thickness: 1.0,
            show_markers: true,
            marker_radius: 4.0,
            show_tooltip: true,
            tooltip_offset: Vec2::new(12.0, 12.0),
            tooltip_padding: Vec2::new(8.0, 6.0),
            snap_to_data: true,
            value_decimals: 2,
        }
    }
}

/// One series entry captured inside a [`HoverReadout`].
#[derive(Clone, Debug, PartialEq)]
pub struct SeriesReadout {
    pub series_index: usize,
    pub point_index: usize,
    pub name: String,
    pub color: u32,
    pub x: f64,
    pub y: f64,
    /// Stacked cumulative value when produced by [`draw_stacked_area_chart`].
    pub stacked_y: Option<f64>,
    pub screen_pos: Vec2,
}

/// Financial OHLC entry captured when hovering a candlestick chart.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OhlcReadout {
    pub bar_index: usize,
    pub bar: OhlcBar,
    pub screen_x: f32,
}

/// Interactive crosshair readout returned by chart draw functions when the cursor
/// lies inside the plot area.
#[derive(Clone, Debug, PartialEq)]
pub struct HoverReadout {
    pub screen_pos: Vec2,
    pub data_x: f64,
    pub data_y: f64,
    pub header: String,
    pub entries: Vec<SeriesReadout>,
    pub ohlc: Option<OhlcReadout>,
    pub tooltip_rect: Rect,
}

/// Clamps a floating tooltip box of size `size` so it stays inside `bounds`,
/// flipping across `anchor` when close to the right or bottom edge.
pub fn place_tooltip_rect(anchor: Vec2, size: Vec2, offset: Vec2, bounds: Rect) -> Rect {
    let mut x = anchor.x + offset.x;
    let mut y = anchor.y + offset.y;
    if x + size.x > bounds.max.x {
        x = anchor.x - offset.x - size.x;
    }
    if y + size.y > bounds.max.y {
        y = anchor.y - offset.y - size.y;
    }
    let max_x = (bounds.max.x - size.x).max(bounds.min.x);
    let max_y = (bounds.max.y - size.y).max(bounds.min.y);
    x = x.clamp(bounds.min.x, max_x);
    y = y.clamp(bounds.min.y, max_y);
    Rect::from_pos_size(Vec2::new(x, y), size)
}

/// Computes a crosshair readout for line/bar/scatter series at `mouse_pos`.
pub fn compute_crosshair_readout(
    plot_rect: Rect,
    x_range: AxisRange,
    y_range: AxisRange,
    x_scale: AxisScale,
    y_scale: AxisScale,
    series: &[PlotSeries<'_>],
    mouse_pos: Vec2,
    nearest_only: bool,
    style: &CrosshairStyle,
) -> Option<HoverReadout> {
    if !style.enabled || plot_rect.is_empty() || !plot_rect.contains(mouse_pos) {
        return None;
    }
    let data_x = x_range.screen_to_data_x(mouse_pos.x, plot_rect, x_scale);
    let data_y = y_range.screen_to_data_y(mouse_pos.y, plot_rect, y_scale);

    let mut entries = Vec::new();
    let mut snap_x: Option<f64> = None;
    let mut snap_sx: Option<f32> = None;

    if nearest_only {
        let mut best: Option<(f32, SeriesReadout)> = None;
        for (si, s) in series.iter().enumerate() {
            if !s.visible {
                continue;
            }
            for pi in 0..s.len() {
                let x = s.x_at(pi);
                let y = s.ys[pi];
                if !x.is_finite() || !y.is_finite() {
                    continue;
                }
                let sp = Vec2::new(
                    x_range.data_to_screen_x(x, plot_rect, x_scale),
                    y_range.data_to_screen_y(y, plot_rect, y_scale),
                );
                let d2 = (sp - mouse_pos).length_sqr();
                if best.as_ref().is_none_or(|b| d2 < b.0) {
                    best = Some((
                        d2,
                        SeriesReadout {
                            series_index: si,
                            point_index: pi,
                            name: s.name.to_string(),
                            color: s.color,
                            x,
                            y,
                            stacked_y: None,
                            screen_pos: sp,
                        },
                    ));
                }
            }
        }
        if let Some((_, entry)) = best {
            snap_x = Some(entry.x);
            snap_sx = Some(entry.screen_pos.x);
            entries.push(entry);
        }
    } else {
        for (si, s) in series.iter().enumerate() {
            if !s.visible {
                continue;
            }
            if let Some((pi, x, y)) = s.nearest_by_x(data_x) {
                let sp = Vec2::new(
                    x_range.data_to_screen_x(x, plot_rect, x_scale),
                    y_range.data_to_screen_y(y, plot_rect, y_scale),
                );
                if snap_x.is_none() {
                    snap_x = Some(x);
                    snap_sx = Some(sp.x);
                }
                entries.push(SeriesReadout {
                    series_index: si,
                    point_index: pi,
                    name: s.name.to_string(),
                    color: s.color,
                    x,
                    y,
                    stacked_y: None,
                    screen_pos: sp,
                });
            }
        }
    }

    let (eff_x, eff_sx) = if style.snap_to_data {
        (snap_x.unwrap_or(data_x), snap_sx.unwrap_or(mouse_pos.x))
    } else {
        (data_x, mouse_pos.x)
    };
    let screen_pos = Vec2::new(eff_sx, mouse_pos.y);
    let header = format!("x = {}", format_tick_value(eff_x, style.value_decimals));

    Some(HoverReadout {
        screen_pos,
        data_x: eff_x,
        data_y,
        header,
        entries,
        ohlc: None,
        tooltip_rect: Rect::ZERO,
    })
}

/// Computes a crosshair readout for OHLC candlestick bars at `mouse_pos`.
pub fn compute_ohlc_readout(
    plot_rect: Rect,
    x_range: AxisRange,
    y_range: AxisRange,
    bars: &[OhlcBar],
    mouse_pos: Vec2,
    style: &CrosshairStyle,
) -> Option<HoverReadout> {
    if !style.enabled || plot_rect.is_empty() || !plot_rect.contains(mouse_pos) {
        return None;
    }
    let data_x = x_range.screen_to_data_x(mouse_pos.x, plot_rect, AxisScale::Linear);
    let data_y = y_range.screen_to_data_y(mouse_pos.y, plot_rect, AxisScale::Linear);

    let mut best: Option<(usize, OhlcBar, f64)> = None;
    for (i, &b) in bars.iter().enumerate() {
        if !b.is_valid() {
            continue;
        }
        let dist = (b.x - data_x).abs();
        if best.is_none_or(|prev| dist < prev.2) {
            best = Some((i, b, dist));
        }
    }

    let (ohlc, eff_x, eff_sx) = if let Some((idx, bar, _)) = best {
        let sx = x_range.data_to_screen_x(bar.x, plot_rect, AxisScale::Linear);
        (
            Some(OhlcReadout {
                bar_index: idx,
                bar,
                screen_x: sx,
            }),
            if style.snap_to_data { bar.x } else { data_x },
            if style.snap_to_data { sx } else { mouse_pos.x },
        )
    } else {
        (None, data_x, mouse_pos.x)
    };

    let header = format!("x = {}", format_tick_value(eff_x, style.value_decimals));
    Some(HoverReadout {
        screen_pos: Vec2::new(eff_sx, mouse_pos.y),
        data_x: eff_x,
        data_y,
        header,
        entries: Vec::new(),
        ohlc,
        tooltip_rect: Rect::ZERO,
    })
}

/// Renders crosshair guide lines, highlight markers, and a clamped floating tooltip box.
/// Updates `readout.tooltip_rect` with the placed tooltip bounds.
pub fn draw_crosshair_overlay(
    dl: &mut DrawList,
    plot_rect: Rect,
    bounds_rect: Rect,
    atlas: Option<&FontAtlas>,
    theme: &PlotTheme,
    style: &CrosshairStyle,
    readout: &mut HoverReadout,
) {
    if !style.enabled || plot_rect.is_empty() {
        return;
    }

    let line_col = theme.crosshair_line;
    if style.show_vertical {
        let p1 = Vec2::new(readout.screen_pos.x, plot_rect.min.y);
        let p2 = Vec2::new(readout.screen_pos.x, plot_rect.max.y);
        if style.dashed {
            draw_dashed_line(dl, p1, p2, line_col, style.thickness, style.dash_len, style.gap_len);
        } else {
            dl.add_line(p1, p2, line_col, style.thickness);
        }
    }
    if style.show_horizontal {
        let p1 = Vec2::new(plot_rect.min.x, readout.screen_pos.y);
        let p2 = Vec2::new(plot_rect.max.x, readout.screen_pos.y);
        if style.dashed {
            draw_dashed_line(dl, p1, p2, line_col, style.thickness, style.dash_len, style.gap_len);
        } else {
            dl.add_line(p1, p2, line_col, style.thickness);
        }
    }

    if style.show_markers {
        for e in &readout.entries {
            if plot_rect.contains(e.screen_pos) {
                dl.add_circle_filled_ex(e.screen_pos, style.marker_radius, e.color, 12);
                dl.add_circle_ex(e.screen_pos, style.marker_radius + 1.0, theme.text, 12, 1.0);
            }
        }
    }

    if !style.show_tooltip {
        readout.tooltip_rect = Rect::ZERO;
        return;
    }

    // Build tooltip lines.
    let mut lines: Vec<(Option<u32>, String)> = Vec::new();
    lines.push((None, readout.header.clone()));
    if let Some(o) = readout.ohlc {
        let d = style.value_decimals;
        lines.push((None, format!("O: {}", format_tick_value(o.bar.open, d))));
        lines.push((None, format!("H: {}", format_tick_value(o.bar.high, d))));
        lines.push((None, format!("L: {}", format_tick_value(o.bar.low, d))));
        lines.push((None, format!("C: {}", format_tick_value(o.bar.close, d))));
        if o.bar.volume > 0.0 {
            lines.push((None, format!("V: {}", format_tick_value(o.bar.volume, 0))));
        }
    } else {
        let d = style.value_decimals;
        for e in &readout.entries {
            let label = if let Some(sy) = e.stacked_y {
                format!(
                    "{}: {} (sum {})",
                    e.name,
                    format_tick_value(e.y, d),
                    format_tick_value(sy, d)
                )
            } else {
                format!("{}: {}", e.name, format_tick_value(e.y, d))
            };
            lines.push((Some(e.color), label));
        }
    }

    let swatch_w = 12.0_f32;
    let line_h = atlas.map_or(13.0, |a| a.font_size) + 3.0;
    let mut max_w = 0.0_f32;
    for (sw, text) in &lines {
        let tw = measure_text_opt(atlas, text).x + if sw.is_some() { swatch_w } else { 0.0 };
        max_w = max_w.max(tw);
    }
    let tip_size = Vec2::new(
        max_w + style.tooltip_padding.x * 2.0,
        lines.len() as f32 * line_h + style.tooltip_padding.y * 2.0 - 2.0,
    );
    let tip_rect = place_tooltip_rect(readout.screen_pos, tip_size, style.tooltip_offset, bounds_rect);
    readout.tooltip_rect = tip_rect;

    dl.add_rect_filled_ex(
        tip_rect.min,
        tip_rect.max,
        theme.tooltip_bg,
        theme.rounding as f32,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    dl.add_rect_ex(
        tip_rect.min,
        tip_rect.max,
        theme.tooltip_border,
        theme.rounding as f32,
        DrawFlags::ROUND_CORNERS_ALL,
        1.0,
    );

    let mut y = tip_rect.min.y + style.tooltip_padding.y;
    for (i, (sw, text)) in lines.iter().enumerate() {
        let mut x = tip_rect.min.x + style.tooltip_padding.x;
        if let Some(col) = *sw {
            let sw_rect_min = Vec2::new(x, y + (line_h - 9.0) * 0.5);
            let sw_rect_max = sw_rect_min + Vec2::new(7.0, 7.0);
            dl.add_rect_filled(sw_rect_min, sw_rect_max, col);
            x += swatch_w;
        }
        let col = if i == 0 { theme.text_muted } else { theme.text };
        draw_text_opt(dl, atlas, Vec2::new(x, y), col, text);
        y += line_h;
    }
}

// ---------------------------------------------------------------------------
// Shared frame, axes, grid, and legend rendering
// ---------------------------------------------------------------------------

/// Shared frame and axis configuration embedded by every full chart renderer.
#[derive(Clone, Debug, PartialEq)]
pub struct ChartStyle<'a> {
    pub title: &'a str,
    pub margins: ChartMargins,
    pub theme: PlotTheme,
    pub x_scale: AxisScale,
    pub y_scale: AxisScale,
    pub x_range: Option<AxisRange>,
    pub y_range: Option<AxisRange>,
    pub x_ticks: usize,
    pub y_ticks: usize,
    pub show_grid: bool,
    pub show_axis_labels: bool,
    pub show_zero_line: bool,
    pub legend: LegendPosition,
    pub crosshair: CrosshairStyle,
}

impl<'a> Default for ChartStyle<'a> {
    fn default() -> Self {
        Self {
            title: "",
            margins: ChartMargins::default(),
            theme: PlotTheme::default(),
            x_scale: AxisScale::Linear,
            y_scale: AxisScale::Linear,
            x_range: None,
            y_range: None,
            x_ticks: 6,
            y_ticks: 5,
            show_grid: true,
            show_axis_labels: true,
            show_zero_line: true,
            legend: LegendPosition::TopLeft,
            crosshair: CrosshairStyle::default(),
        }
    }
}

/// Draws the outer chart frame, title, inner plot background, and border.
fn draw_chart_frame(
    dl: &mut DrawList,
    layout: &ChartLayout,
    atlas: Option<&FontAtlas>,
    style: &ChartStyle<'_>,
) {
    let r = style.theme.rounding as f32;
    dl.add_rect_filled_ex(
        layout.frame_rect.min,
        layout.frame_rect.max,
        style.theme.background,
        r,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    dl.add_rect_ex(
        layout.frame_rect.min,
        layout.frame_rect.max,
        style.theme.border,
        r,
        DrawFlags::ROUND_CORNERS_ALL,
        1.0,
    );
    if !layout.plot_rect.is_empty() {
        dl.add_rect_filled(layout.plot_rect.min, layout.plot_rect.max, style.theme.plot_background);
    }
    if !style.title.is_empty() {
        let ts = measure_text_opt(atlas, style.title);
        let tx = layout.plot_rect.center().x - ts.x * 0.5;
        let ty = layout.frame_rect.min.y + ((style.margins.top - ts.y) * 0.5).max(2.0);
        draw_text_opt(dl, atlas, Vec2::new(tx, ty), style.theme.text, style.title);
    }
}

/// Draws X and Y grid lines, tick marks, optional zero line, and numeric tick labels.
#[allow(clippy::too_many_arguments)]
fn draw_axes_and_grid(
    dl: &mut DrawList,
    layout: &ChartLayout,
    atlas: Option<&FontAtlas>,
    style: &ChartStyle<'_>,
    x_range: AxisRange,
    y_range: AxisRange,
    x_ticks: &NiceTicks,
    y_ticks: &NiceTicks,
    draw_x_labels: bool,
) {
    let pr = layout.plot_rect;
    if pr.is_empty() {
        return;
    }

    let font_h = atlas.map_or(13.0, |a| a.font_size);

    // Grid lines
    if style.show_grid {
        for &xv in &x_ticks.values {
            let sx = x_range.data_to_screen_x(xv, pr, style.x_scale);
            if sx >= pr.min.x - 0.5 && sx <= pr.max.x + 0.5 {
                dl.add_line(
                    Vec2::new(sx, pr.min.y),
                    Vec2::new(sx, pr.max.y),
                    style.theme.grid_major,
                    1.0,
                );
            }
        }
        for &yv in &y_ticks.values {
            let sy = y_range.data_to_screen_y(yv, pr, style.y_scale);
            if sy >= pr.min.y - 0.5 && sy <= pr.max.y + 0.5 {
                dl.add_line(
                    Vec2::new(pr.min.x, sy),
                    Vec2::new(pr.max.x, sy),
                    style.theme.grid_major,
                    1.0,
                );
            }
        }
    }

    // Highlight y = 0 reference line for linear axes spanning zero.
    if style.show_zero_line && style.y_scale == AxisScale::Linear && y_range.min < 0.0 && y_range.max > 0.0 {
        let sy = y_range.data_to_screen_y(0.0, pr, AxisScale::Linear);
        dl.add_line(
            Vec2::new(pr.min.x, sy),
            Vec2::new(pr.max.x, sy),
            style.theme.zero_line,
            1.25,
        );
    }

    // Plot border
    dl.add_rect_ex(pr.min, pr.max, style.theme.axis_line, 0.0, DrawFlags::NONE, 1.0);

    // Tick marks & labels
    if style.show_axis_labels {
        for (i, &yv) in y_ticks.values.iter().enumerate() {
            let sy = y_range.data_to_screen_y(yv, pr, style.y_scale);
            if sy < pr.min.y - 0.5 || sy > pr.max.y + 0.5 {
                continue;
            }
            dl.add_line(
                Vec2::new(pr.min.x - 4.0, sy),
                Vec2::new(pr.min.x, sy),
                style.theme.axis_line,
                1.0,
            );
            if let Some(label) = y_ticks.format_label(i) {
                let lw = measure_text_opt(atlas, &label).x;
                let lx = (pr.min.x - 7.0 - lw).max(layout.frame_rect.min.x + 2.0);
                let ly = (sy - font_h * 0.5).clamp(layout.frame_rect.min.y, layout.frame_rect.max.y - font_h);
                draw_text_opt(dl, atlas, Vec2::new(lx, ly), style.theme.text_muted, &label);
            }
        }
        if draw_x_labels {
            for (i, &xv) in x_ticks.values.iter().enumerate() {
                let sx = x_range.data_to_screen_x(xv, pr, style.x_scale);
                if sx < pr.min.x - 0.5 || sx > pr.max.x + 0.5 {
                    continue;
                }
                dl.add_line(
                    Vec2::new(sx, pr.max.y),
                    Vec2::new(sx, pr.max.y + 4.0),
                    style.theme.axis_line,
                    1.0,
                );
                if let Some(label) = x_ticks.format_label(i) {
                    let lw = measure_text_opt(atlas, &label).x;
                    let lx = (sx - lw * 0.5)
                        .clamp(layout.frame_rect.min.x + 2.0, (layout.frame_rect.max.x - lw - 2.0).max(layout.frame_rect.min.x + 2.0));
                    let ly = pr.max.y + 6.0;
                    draw_text_opt(dl, atlas, Vec2::new(lx, ly), style.theme.text_muted, &label);
                }
            }
        }
    }
}

/// Draws a compact legend box with color swatches inside `plot_rect`.
fn draw_legend(
    dl: &mut DrawList,
    plot_rect: Rect,
    atlas: Option<&FontAtlas>,
    theme: &PlotTheme,
    position: LegendPosition,
    items: &[(&str, u32)],
) {
    if position == LegendPosition::None || items.is_empty() || plot_rect.is_empty() {
        return;
    }
    let font_h = atlas.map_or(13.0, |a| a.font_size);
    let row_h = font_h + 3.0;
    let pad = Vec2::new(7.0, 5.0);
    let swatch = 8.0_f32;
    let gap = 5.0_f32;

    let mut max_w = 0.0_f32;
    for &(label, _) in items {
        let tw = measure_text_opt(atlas, label).x;
        max_w = max_w.max(swatch + gap + tw);
    }
    let size = Vec2::new(max_w + pad.x * 2.0, items.len() as f32 * row_h + pad.y * 2.0 - 2.0);
    if size.x > plot_rect.width() || size.y > plot_rect.height() {
        return;
    }
    let margin = 6.0_f32;
    let pos = match position {
        LegendPosition::None => return,
        LegendPosition::TopLeft => Vec2::new(plot_rect.min.x + margin, plot_rect.min.y + margin),
        LegendPosition::TopRight => Vec2::new(plot_rect.max.x - margin - size.x, plot_rect.min.y + margin),
        LegendPosition::BottomLeft => Vec2::new(plot_rect.min.x + margin, plot_rect.max.y - margin - size.y),
        LegendPosition::BottomRight => Vec2::new(plot_rect.max.x - margin - size.x, plot_rect.max.y - margin - size.y),
    };
    let rect = Rect::from_pos_size(pos, size);
    dl.add_rect_filled_ex(
        rect.min,
        rect.max,
        theme.legend_bg,
        theme.rounding as f32,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    dl.add_rect_ex(
        rect.min,
        rect.max,
        theme.legend_border,
        theme.rounding as f32,
        DrawFlags::ROUND_CORNERS_ALL,
        1.0,
    );

    let mut y = rect.min.y + pad.y;
    for &(label, col) in items {
        let sx = rect.min.x + pad.x;
        let sy = y + (row_h - swatch) * 0.5;
        dl.add_rect_filled(Vec2::new(sx, sy), Vec2::new(sx + swatch, sy + swatch), col);
        draw_text_opt(dl, atlas, Vec2::new(sx + swatch + gap, y), theme.text, label);
        y += row_h;
    }
}

/// Computes ticks appropriate for `scale` (`Linear` or `Log10`).
#[inline]
fn ticks_for_scale(range: AxisRange, scale: AxisScale, target: usize) -> NiceTicks {
    match scale {
        AxisScale::Linear => compute_nice_ticks(range, target),
        AxisScale::Log10 => compute_log_ticks(range),
    }
}

// ---------------------------------------------------------------------------
// 1. Multi-line chart
// ---------------------------------------------------------------------------

/// Configuration for [`draw_multi_line_chart`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LineChartConfig<'a> {
    pub style: ChartStyle<'a>,
    /// Draws a faint translucent fill from each series down to the baseline.
    pub fill_area_alpha: f32,
    /// Optional Y baseline for area fills (defaults to `y_range.min`).
    pub fill_baseline: Option<f64>,
    /// If true, draws horizontal-then-vertical step segments instead of diagonal lines.
    pub stepped: bool,
}

/// Draws a multi-series line chart with optional area fill, markers, nice-tick axes,
/// legend, and interactive hover crosshair readout.
pub fn draw_multi_line_chart(
    dl: &mut DrawList,
    frame_rect: Rect,
    atlas: Option<&FontAtlas>,
    series: &[PlotSeries<'_>],
    mouse_pos: Option<Vec2>,
    config: &LineChartConfig<'_>,
) -> Option<HoverReadout> {
    if frame_rect.is_empty() {
        return None;
    }
    let layout = ChartLayout::compute(frame_rect, config.style.margins);
    draw_chart_frame(dl, &layout, atlas, &config.style);

    let (auto_x, auto_y) = compute_series_bounds(series)
        .unwrap_or((AxisRange::new(0.0, 10.0), AxisRange::new(0.0, 1.0)));

    let raw_x = config.style.x_range.unwrap_or(auto_x);
    let raw_y = config.style.y_range.unwrap_or_else(|| auto_y.padded(0.06));
    let x_ticks = ticks_for_scale(raw_x, config.style.x_scale, config.style.x_ticks);
    let y_ticks = ticks_for_scale(raw_y, config.style.y_scale, config.style.y_ticks);
    let x_range = config.style.x_range.unwrap_or(raw_x.ensure_nonzero());
    let y_range = config.style.y_range.unwrap_or_else(|| y_ticks.range());

    draw_axes_and_grid(dl, &layout, atlas, &config.style, x_range, y_range, &x_ticks, &y_ticks, true);

    let pr = layout.plot_rect;
    if !pr.is_empty() {
        dl.push_clip_rect(pr.min, pr.max, true);
        let base_val = config.fill_baseline.unwrap_or(y_range.min);
        let base_sy = y_range
            .data_to_screen_y(base_val, pr, config.style.y_scale)
            .clamp(pr.min.y, pr.max.y);

        let mut poly: Vec<Vec2> = Vec::new();
        for s in series {
            if !s.visible || s.is_empty() {
                continue;
            }
            poly.clear();
            let area_alpha = if s.fill_alpha > 0.0 {
                s.fill_alpha
            } else {
                config.fill_area_alpha
            };
            let fill_col = with_alpha_mul(s.color, area_alpha);

            for i in 0..s.len() {
                let x = s.x_at(i);
                let y = s.ys[i];
                if !x.is_finite() || !y.is_finite()
                    || (config.style.x_scale == AxisScale::Log10 && x <= 0.0)
                    || (config.style.y_scale == AxisScale::Log10 && y <= 0.0)
                {
                    if poly.len() >= 2 {
                        dl.add_polyline(&poly, s.color, DrawFlags::NONE, s.line_thickness);
                    }
                    poly.clear();
                    continue;
                }
                let pt = Vec2::new(
                    x_range.data_to_screen_x(x, pr, config.style.x_scale),
                    y_range.data_to_screen_y(y, pr, config.style.y_scale),
                );
                if let Some(&prev) = poly.last() {
                    if config.stepped {
                        let elbow = Vec2::new(pt.x, prev.y);
                        if area_alpha > 0.0 {
                            draw_vertical_trapezoid(dl, prev.x, elbow.x, prev.y, base_sy, elbow.y, base_sy, fill_col);
                        }
                        poly.push(elbow);
                    } else if area_alpha > 0.0 {
                        draw_vertical_trapezoid(dl, prev.x, pt.x, prev.y, base_sy, pt.y, base_sy, fill_col);
                    }
                }
                poly.push(pt);
            }
            if poly.len() >= 2 {
                dl.add_polyline(&poly, s.color, DrawFlags::NONE, s.line_thickness);
            }

            if s.marker != MarkerShape::None {
                for i in 0..s.len() {
                    let x = s.x_at(i);
                    let y = s.ys[i];
                    if !x.is_finite() || !y.is_finite() {
                        continue;
                    }
                    let pt = Vec2::new(
                        x_range.data_to_screen_x(x, pr, config.style.x_scale),
                        y_range.data_to_screen_y(y, pr, config.style.y_scale),
                    );
                    draw_marker(dl, pt, s.marker, s.marker_size, s.color, 1.25);
                }
            }
        }
        dl.pop_clip_rect();
    }

    let legend_items: Vec<(&str, u32)> = series
        .iter()
        .filter(|s| s.visible && !s.name.is_empty())
        .map(|s| (s.name, s.color))
        .collect();
    draw_legend(dl, pr, atlas, &config.style.theme, config.style.legend, &legend_items);

    if let Some(mp) = mouse_pos {
        if let Some(mut readout) = compute_crosshair_readout(
            pr,
            x_range,
            y_range,
            config.style.x_scale,
            config.style.y_scale,
            series,
            mp,
            false,
            &config.style.crosshair,
        ) {
            draw_crosshair_overlay(
                dl,
                pr,
                layout.frame_rect,
                atlas,
                &config.style.theme,
                &config.style.crosshair,
                &mut readout,
            );
            return Some(readout);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 2. Stacked area chart
// ---------------------------------------------------------------------------

/// Configuration for [`draw_stacked_area_chart`].
#[derive(Clone, Debug, PartialEq)]
pub struct StackedAreaConfig<'a> {
    pub style: ChartStyle<'a>,
    /// Fill opacity multiplier applied to each stacked band.
    pub fill_alpha: f32,
    /// Draws crisp line strokes along the upper edge of every band.
    pub show_outlines: bool,
    pub outline_thickness: f32,
    /// When `true`, normalizes every column so the stack sums to `100.0` (%).
    pub normalized_100: bool,
}

impl<'a> Default for StackedAreaConfig<'a> {
    fn default() -> Self {
        Self {
            style: ChartStyle::default(),
            fill_alpha: 0.72,
            show_outlines: true,
            outline_thickness: 1.25,
            normalized_100: false,
        }
    }
}

/// Computes cumulative stacked bands `[low, high]` for every visible series across `count` columns.
/// Non-finite and negative entries are clamped to `0.0` for monotonic stacking.
pub fn compute_stacked_bands(
    series: &[PlotSeries<'_>],
    normalized_100: bool,
) -> (Vec<f64>, Vec<Vec<(f64, f64)>>, f64) {
    let visible: Vec<&PlotSeries<'_>> = series.iter().filter(|s| s.visible).collect();
    let count = visible.iter().map(|s| s.len()).max().unwrap_or(0);
    if count == 0 || visible.is_empty() {
        return (Vec::new(), Vec::new(), 1.0);
    }

    let mut xs = Vec::with_capacity(count);
    let mut totals = vec![0.0_f64; count];
    for c in 0..count {
        let x = visible
            .iter()
            .find_map(|s| if c < s.len() && s.x_at(c).is_finite() { Some(s.x_at(c)) } else { None })
            .unwrap_or(c as f64);
        xs.push(x);
        for s in &visible {
            if c < s.len() {
                let v = s.ys[c];
                if v.is_finite() && v > 0.0 {
                    totals[c] += v;
                }
            }
        }
    }

    let mut bands = vec![Vec::with_capacity(count); visible.len()];
    let mut running = vec![0.0_f64; count];
    let mut max_sum = 0.0_f64;

    for (si, s) in visible.iter().enumerate() {
        for c in 0..count {
            let raw = if c < s.len() && s.ys[c].is_finite() && s.ys[c] > 0.0 {
                s.ys[c]
            } else {
                0.0
            };
            let v = if normalized_100 {
                if totals[c] > 0.0 {
                    raw / totals[c] * 100.0
                } else {
                    0.0
                }
            } else {
                raw
            };
            let lo = running[c];
            let hi = lo + v;
            running[c] = hi;
            max_sum = max_sum.max(hi);
            bands[si].push((lo, hi));
        }
    }

    let y_max = if normalized_100 {
        100.0
    } else if max_sum > 0.0 {
        max_sum
    } else {
        1.0
    };
    (xs, bands, y_max)
}

/// Draws a stacked area chart (absolute or 100% normalized) with outlines,
/// nice-tick axes, legend, and hover crosshair readout showing individual and cumulative values.
pub fn draw_stacked_area_chart(
    dl: &mut DrawList,
    frame_rect: Rect,
    atlas: Option<&FontAtlas>,
    series: &[PlotSeries<'_>],
    mouse_pos: Option<Vec2>,
    config: &StackedAreaConfig<'_>,
) -> Option<HoverReadout> {
    if frame_rect.is_empty() {
        return None;
    }
    let layout = ChartLayout::compute(frame_rect, config.style.margins);
    draw_chart_frame(dl, &layout, atlas, &config.style);

    let visible_indices: Vec<usize> = series
        .iter()
        .enumerate()
        .filter(|(_, s)| s.visible)
        .map(|(i, _)| i)
        .collect();
    let (xs, bands, max_y) = compute_stacked_bands(series, config.normalized_100);

    let auto_x = AxisRange::from_values(&xs).unwrap_or(AxisRange::new(0.0, 1.0));
    let auto_y = AxisRange::new(0.0, max_y);
    let raw_x = config.style.x_range.unwrap_or(auto_x);
    let raw_y = config.style.y_range.unwrap_or(auto_y);
    let x_ticks = ticks_for_scale(raw_x, config.style.x_scale, config.style.x_ticks);
    let y_ticks = ticks_for_scale(raw_y, config.style.y_scale, config.style.y_ticks);
    let x_range = config.style.x_range.unwrap_or_else(|| raw_x.ensure_nonzero());
    let y_range = config.style.y_range.unwrap_or_else(|| {
        if config.normalized_100 {
            AxisRange::new(0.0, 100.0)
        } else {
            AxisRange::new(0.0, y_ticks.max)
        }
    });

    draw_axes_and_grid(dl, &layout, atlas, &config.style, x_range, y_range, &x_ticks, &y_ticks, true);

    let pr = layout.plot_rect;
    if !pr.is_empty() && !xs.is_empty() {
        dl.push_clip_rect(pr.min, pr.max, true);
        let mut top_line = Vec::with_capacity(xs.len());
        for (bi, &si) in visible_indices.iter().enumerate() {
            let s = &series[si];
            let fill_col = with_alpha_mul(s.color, config.fill_alpha);
            let band = &bands[bi];
            top_line.clear();

            for i in 0..xs.len() {
                let sx = x_range.data_to_screen_x(xs[i], pr, config.style.x_scale);
                let (lo, hi) = band[i];
                let sy_lo = y_range.data_to_screen_y(lo, pr, config.style.y_scale);
                let sy_hi = y_range.data_to_screen_y(hi, pr, config.style.y_scale);
                if i > 0 {
                    let px = x_range.data_to_screen_x(xs[i - 1], pr, config.style.x_scale);
                    let (plo, phi) = band[i - 1];
                    let psy_lo = y_range.data_to_screen_y(plo, pr, config.style.y_scale);
                    let psy_hi = y_range.data_to_screen_y(phi, pr, config.style.y_scale);
                    draw_vertical_trapezoid(dl, px, sx, psy_hi, psy_lo, sy_hi, sy_lo, fill_col);
                }
                top_line.push(Vec2::new(sx, sy_hi));
            }
            if config.show_outlines && top_line.len() >= 2 {
                dl.add_polyline(&top_line, s.color, DrawFlags::NONE, config.outline_thickness);
            }
        }
        dl.pop_clip_rect();
    }

    let legend_items: Vec<(&str, u32)> = visible_indices
        .iter()
        .filter(|&&i| !series[i].name.is_empty())
        .map(|&i| (series[i].name, series[i].color))
        .collect();
    draw_legend(dl, pr, atlas, &config.style.theme, config.style.legend, &legend_items);

    if let Some(mp) = mouse_pos {
        if config.style.crosshair.enabled && !pr.is_empty() && pr.contains(mp) && !xs.is_empty() {
            let data_x = x_range.screen_to_data_x(mp.x, pr, config.style.x_scale);
            let data_y = y_range.screen_to_data_y(mp.y, pr, config.style.y_scale);
            let mut best_c = 0_usize;
            let mut best_d = f64::INFINITY;
            for (c, &x) in xs.iter().enumerate() {
                let d = (x - data_x).abs();
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            let cx = xs[best_c];
            let csx = x_range.data_to_screen_x(cx, pr, config.style.x_scale);
            let mut entries = Vec::with_capacity(visible_indices.len());
            for (bi, &si) in visible_indices.iter().enumerate() {
                let s = &series[si];
                let (lo, hi) = bands[bi][best_c];
                let val = hi - lo;
                let sp = Vec2::new(csx, y_range.data_to_screen_y(hi, pr, config.style.y_scale));
                entries.push(SeriesReadout {
                    series_index: si,
                    point_index: best_c,
                    name: s.name.to_string(),
                    color: s.color,
                    x: cx,
                    y: val,
                    stacked_y: Some(hi),
                    screen_pos: sp,
                });
            }
            let mut readout = HoverReadout {
                screen_pos: Vec2::new(
                    if config.style.crosshair.snap_to_data { csx } else { mp.x },
                    mp.y,
                ),
                data_x: if config.style.crosshair.snap_to_data { cx } else { data_x },
                data_y,
                header: format!("x = {}", format_tick_value(cx, config.style.crosshair.value_decimals)),
                entries,
                ohlc: None,
                tooltip_rect: Rect::ZERO,
            };
            draw_crosshair_overlay(
                dl,
                pr,
                layout.frame_rect,
                atlas,
                &config.style.theme,
                &config.style.crosshair,
                &mut readout,
            );
            return Some(readout);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 3. Grouped bar chart
// ---------------------------------------------------------------------------

/// Configuration for [`draw_grouped_bar_chart`].
#[derive(Clone, Debug, PartialEq)]
pub struct GroupedBarConfig<'a> {
    pub style: ChartStyle<'a>,
    /// Optional labels for each category slot along the X axis.
    pub category_labels: &'a [&'a str],
    /// Fraction of category slot width occupied by bars (0.1..=1.0).
    pub group_fill_ratio: f32,
    /// Horizontal pixel gap between bars inside the same group.
    pub inner_gap: f32,
    /// Optional rounded top/bottom corners on each bar.
    pub bar_rounding: f32,
    /// Draws a 1px outline around each bar.
    pub draw_outlines: bool,
    /// Highlights the hovered category column with a faint translucent band.
    pub highlight_hover_group: bool,
}

impl<'a> Default for GroupedBarConfig<'a> {
    fn default() -> Self {
        Self {
            style: ChartStyle::default(),
            category_labels: &[],
            group_fill_ratio: 0.78,
            inner_gap: 2.0,
            bar_rounding: 2.0,
            draw_outlines: false,
            highlight_hover_group: true,
        }
    }
}

/// Draws a multi-series grouped bar chart with baseline support for negative values,
/// category labels, legend, hover group highlight, and tooltip readout.
pub fn draw_grouped_bar_chart(
    dl: &mut DrawList,
    frame_rect: Rect,
    atlas: Option<&FontAtlas>,
    series: &[PlotSeries<'_>],
    mouse_pos: Option<Vec2>,
    config: &GroupedBarConfig<'_>,
) -> Option<HoverReadout> {
    if frame_rect.is_empty() {
        return None;
    }
    let layout = ChartLayout::compute(frame_rect, config.style.margins);
    draw_chart_frame(dl, &layout, atlas, &config.style);

    let visible_indices: Vec<usize> = series
        .iter()
        .enumerate()
        .filter(|(_, s)| s.visible)
        .map(|(i, _)| i)
        .collect();
    let num_groups = visible_indices
        .iter()
        .map(|&i| series[i].len())
        .max()
        .unwrap_or(0)
        .max(config.category_labels.len());
    let num_bars = visible_indices.len().max(1);

    let mut y_range_auto = AxisRange::new(0.0, 1.0);
    let mut found_y = false;
    for &si in &visible_indices {
        for &v in series[si].ys {
            if v.is_finite() {
                if !found_y {
                    y_range_auto = AxisRange::new(v.min(0.0), v.max(0.0));
                    found_y = true;
                } else {
                    y_range_auto.include(v);
                }
            }
        }
    }
    let raw_y = config.style.y_range.unwrap_or_else(|| y_range_auto.include_zero().ensure_nonzero());
    let y_ticks = ticks_for_scale(raw_y, config.style.y_scale, config.style.y_ticks);
    let y_range = config.style.y_range.unwrap_or_else(|| y_ticks.range());
    let x_range = AxisRange::new(0.0, num_groups.max(1) as f64);
    let x_ticks = NiceTicks {
        min: x_range.min,
        max: x_range.max,
        step: 1.0,
        decimals: 0,
        values: (0..num_groups).map(|i| i as f64 + 0.5).collect(),
    };

    draw_axes_and_grid(
        dl,
        &layout,
        atlas,
        &config.style,
        x_range,
        y_range,
        &NiceTicks {
            min: x_range.min,
            max: x_range.max,
            step: 1.0,
            decimals: 0,
            values: Vec::new(),
        },
        &y_ticks,
        false,
    );

    let pr = layout.plot_rect;
    let hovered_group = mouse_pos.and_then(|mp| {
        if !pr.is_empty() && pr.contains(mp) && num_groups > 0 {
            let slot = ((mp.x - pr.min.x) / pr.width() * num_groups as f32).floor() as isize;
            if slot >= 0 && (slot as usize) < num_groups {
                Some(slot as usize)
            } else {
                None
            }
        } else {
            None
        }
    });

    if !pr.is_empty() && num_groups > 0 {
        let group_w = pr.width() / num_groups as f32;
        let fill_ratio = config.group_fill_ratio.clamp(0.1, 1.0);
        let cluster_w = group_w * fill_ratio;
        let total_gaps = config.inner_gap.max(0.0) * (num_bars.saturating_sub(1) as f32);
        let bar_w = ((cluster_w - total_gaps) / num_bars as f32).max(1.0);
        let baseline_y = y_range
            .data_to_screen_y(0.0, pr, config.style.y_scale)
            .clamp(pr.min.y, pr.max.y);

        dl.push_clip_rect(pr.min, pr.max, true);
        if config.highlight_hover_group {
            if let Some(hg) = hovered_group {
                let gx0 = pr.min.x + hg as f32 * group_w;
                dl.add_rect_filled(
                    Vec2::new(gx0, pr.min.y),
                    Vec2::new(gx0 + group_w, pr.max.y),
                    with_alpha_mul(config.style.theme.text, 0.06),
                );
            }
        }

        for g in 0..num_groups {
            let group_left = pr.min.x + g as f32 * group_w + (group_w - cluster_w) * 0.5;
            for (bi, &si) in visible_indices.iter().enumerate() {
                let s = &series[si];
                if g >= s.len() {
                    continue;
                }
                let v = s.ys[g];
                if !v.is_finite() {
                    continue;
                }
                let bx0 = group_left + bi as f32 * (bar_w + config.inner_gap.max(0.0));
                let bx1 = bx0 + bar_w;
                let vy = y_range.data_to_screen_y(v, pr, config.style.y_scale);
                let (top, bot, flags) = if vy <= baseline_y {
                    (vy, baseline_y, DrawFlags::ROUND_CORNERS_TOP)
                } else {
                    (baseline_y, vy, DrawFlags::ROUND_CORNERS_BOTTOM)
                };
                if bot - top > 0.25 {
                    dl.add_rect_filled_ex(
                        Vec2::new(bx0, top),
                        Vec2::new(bx1, bot),
                        s.color,
                        config.bar_rounding,
                        flags,
                    );
                    if config.draw_outlines {
                        dl.add_rect_ex(
                            Vec2::new(bx0, top),
                            Vec2::new(bx1, bot),
                            with_alpha_mul(config.style.theme.text, 0.35),
                            config.bar_rounding,
                            flags,
                            1.0,
                        );
                    }
                }
            }
        }
        dl.pop_clip_rect();

        // Category labels along X axis
        if config.style.show_axis_labels {
            let max_labels = (pr.width() / 42.0).floor().max(1.0) as usize;
            let stride = ((num_groups + max_labels - 1) / max_labels).max(1);
            for (g, &gx) in x_ticks.values.iter().enumerate().step_by(stride) {
                let sx = x_range.data_to_screen_x(gx, pr, AxisScale::Linear);
                let label = config
                    .category_labels
                    .get(g)
                    .copied()
                    .unwrap_or("");
                let owned;
                let text = if label.is_empty() {
                    owned = g.to_string();
                    owned.as_str()
                } else {
                    label
                };
                let lw = measure_text_opt(atlas, text).x;
                let lx = (sx - lw * 0.5).clamp(
                    layout.frame_rect.min.x + 2.0,
                    (layout.frame_rect.max.x - lw - 2.0).max(layout.frame_rect.min.x + 2.0),
                );
                draw_text_opt(dl, atlas, Vec2::new(lx, pr.max.y + 6.0), config.style.theme.text_muted, text);
            }
        }
    }

    let legend_items: Vec<(&str, u32)> = visible_indices
        .iter()
        .filter(|&&i| !series[i].name.is_empty())
        .map(|&i| (series[i].name, series[i].color))
        .collect();
    draw_legend(dl, pr, atlas, &config.style.theme, config.style.legend, &legend_items);

    if let (Some(mp), Some(hg)) = (mouse_pos, hovered_group) {
        if config.style.crosshair.enabled {
            let group_w = pr.width() / num_groups.max(1) as f32;
            let center_sx = pr.min.x + (hg as f32 + 0.5) * group_w;
            let mut entries = Vec::with_capacity(visible_indices.len());
            for &si in &visible_indices {
                let s = &series[si];
                if hg < s.len() && s.ys[hg].is_finite() {
                    let y = s.ys[hg];
                    entries.push(SeriesReadout {
                        series_index: si,
                        point_index: hg,
                        name: s.name.to_string(),
                        color: s.color,
                        x: hg as f64,
                        y,
                        stacked_y: None,
                        screen_pos: Vec2::new(center_sx, y_range.data_to_screen_y(y, pr, config.style.y_scale)),
                    });
                }
            }
            let header = config
                .category_labels
                .get(hg)
                .copied()
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("Group {hg}"));
            let mut readout = HoverReadout {
                screen_pos: Vec2::new(center_sx, mp.y),
                data_x: hg as f64,
                data_y: y_range.screen_to_data_y(mp.y, pr, config.style.y_scale),
                header,
                entries,
                ohlc: None,
                tooltip_rect: Rect::ZERO,
            };
            let mut bar_ch = config.style.crosshair;
            bar_ch.show_markers = false;
            draw_crosshair_overlay(
                dl,
                pr,
                layout.frame_rect,
                atlas,
                &config.style.theme,
                &bar_ch,
                &mut readout,
            );
            return Some(readout);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 4. Scatter plot
// ---------------------------------------------------------------------------

/// Configuration for [`draw_scatter_plot`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScatterPlotConfig<'a> {
    pub style: ChartStyle<'a>,
    /// Draws an ordinary least squares (OLS) trendline per visible series.
    pub show_trendlines: bool,
    pub trendline_thickness: f32,
}

/// Draws a multi-series XY scatter plot with customizable marker shapes, optional
/// OLS regression trendlines, nice-tick axes, legend, and nearest-point hover readout.
pub fn draw_scatter_plot(
    dl: &mut DrawList,
    frame_rect: Rect,
    atlas: Option<&FontAtlas>,
    series: &[PlotSeries<'_>],
    mouse_pos: Option<Vec2>,
    config: &ScatterPlotConfig<'_>,
) -> Option<HoverReadout> {
    if frame_rect.is_empty() {
        return None;
    }
    let layout = ChartLayout::compute(frame_rect, config.style.margins);
    draw_chart_frame(dl, &layout, atlas, &config.style);

    let (auto_x, auto_y) = compute_series_bounds(series)
        .unwrap_or((AxisRange::new(0.0, 1.0), AxisRange::new(0.0, 1.0)));
    let raw_x = config.style.x_range.unwrap_or_else(|| auto_x.padded(0.06));
    let raw_y = config.style.y_range.unwrap_or_else(|| auto_y.padded(0.06));
    let x_ticks = ticks_for_scale(raw_x, config.style.x_scale, config.style.x_ticks);
    let y_ticks = ticks_for_scale(raw_y, config.style.y_scale, config.style.y_ticks);
    let x_range = config.style.x_range.unwrap_or_else(|| x_ticks.range());
    let y_range = config.style.y_range.unwrap_or_else(|| y_ticks.range());

    draw_axes_and_grid(dl, &layout, atlas, &config.style, x_range, y_range, &x_ticks, &y_ticks, true);

    let pr = layout.plot_rect;
    if !pr.is_empty() {
        dl.push_clip_rect(pr.min, pr.max, true);
        let mut xs_buf = Vec::new();
        for s in series {
            if !s.visible {
                continue;
            }
            let shape = if s.marker == MarkerShape::None {
                MarkerShape::CircleFilled
            } else {
                s.marker
            };
            let radius = s.marker_size.max(1.5);
            for i in 0..s.len() {
                let x = s.x_at(i);
                let y = s.ys[i];
                if !x.is_finite()
                    || !y.is_finite()
                    || (config.style.x_scale == AxisScale::Log10 && x <= 0.0)
                    || (config.style.y_scale == AxisScale::Log10 && y <= 0.0)
                {
                    continue;
                }
                let pt = Vec2::new(
                    x_range.data_to_screen_x(x, pr, config.style.x_scale),
                    y_range.data_to_screen_y(y, pr, config.style.y_scale),
                );
                draw_marker(dl, pt, shape, radius, s.color, s.line_thickness.max(1.0));
            }

            if config.show_trendlines && config.style.x_scale == AxisScale::Linear && config.style.y_scale == AxisScale::Linear {
                let fit = if s.xs.is_empty() {
                    xs_buf.clear();
                    xs_buf.extend((0..s.len()).map(|i| i as f64));
                    compute_linear_regression(&xs_buf, s.ys)
                } else {
                    compute_linear_regression(s.xs, s.ys)
                };
                if let Some(reg) = fit {
                    let y0 = reg.eval(x_range.min);
                    let y1 = reg.eval(x_range.max);
                    let p0 = Vec2::new(pr.min.x, y_range.data_to_screen_y(y0, pr, AxisScale::Linear));
                    let p1 = Vec2::new(pr.max.x, y_range.data_to_screen_y(y1, pr, AxisScale::Linear));
                    let thick = if config.trendline_thickness > 0.0 {
                        config.trendline_thickness
                    } else {
                        1.5
                    };
                    draw_dashed_line(dl, p0, p1, with_alpha_mul(s.color, 0.85), thick, 5.0, 3.0);
                }
            }
        }
        dl.pop_clip_rect();
    }

    let legend_items: Vec<(&str, u32)> = series
        .iter()
        .filter(|s| s.visible && !s.name.is_empty())
        .map(|s| (s.name, s.color))
        .collect();
    draw_legend(dl, pr, atlas, &config.style.theme, config.style.legend, &legend_items);

    if let Some(mp) = mouse_pos {
        if let Some(mut readout) = compute_crosshair_readout(
            pr,
            x_range,
            y_range,
            config.style.x_scale,
            config.style.y_scale,
            series,
            mp,
            true,
            &config.style.crosshair,
        ) {
            draw_crosshair_overlay(
                dl,
                pr,
                layout.frame_rect,
                atlas,
                &config.style.theme,
                &config.style.crosshair,
                &mut readout,
            );
            return Some(readout);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 5. Candlestick (OHLC) chart
// ---------------------------------------------------------------------------

/// Configuration for [`draw_candlestick_chart`].
#[derive(Clone, Debug, PartialEq)]
pub struct CandlestickConfig<'a> {
    pub style: ChartStyle<'a>,
    pub bullish_color: u32,
    pub bearish_color: u32,
    pub doji_color: u32,
    /// When `true`, bullish candles render hollow with a colored outline.
    pub hollow_bullish: bool,
    /// Body width as a fraction of inter-bar spacing (`0.1..=0.95`).
    pub body_width_ratio: f32,
    pub wick_thickness: f32,
    /// Renders a volume histogram in the bottom slice of the plot canvas when volumes > 0.
    pub show_volume: bool,
    /// Fraction of plot height reserved for volume bars (`0.1..=0.4`).
    pub volume_height_ratio: f32,
    /// Optional simple moving average overlay period (0 disables).
    pub sma_period: usize,
    pub sma_color: u32,
}

impl<'a> Default for CandlestickConfig<'a> {
    fn default() -> Self {
        Self {
            style: ChartStyle::default(),
            bullish_color: im_col32(38, 166, 154, 255),
            bearish_color: im_col32(239, 83, 80, 255),
            doji_color: im_col32(180, 188, 200, 255),
            hollow_bullish: false,
            body_width_ratio: 0.68,
            wick_thickness: 1.25,
            show_volume: true,
            volume_height_ratio: 0.22,
            sma_period: 0,
            sma_color: im_col32(237, 201, 72, 230),
        }
    }
}

/// Draws a financial OHLC candlestick chart with wicks, optional hollow bullish bodies,
/// optional volume sub-pane, optional SMA overlay, nice-tick axes, and OHLC hover readout.
pub fn draw_candlestick_chart(
    dl: &mut DrawList,
    frame_rect: Rect,
    atlas: Option<&FontAtlas>,
    bars: &[OhlcBar],
    mouse_pos: Option<Vec2>,
    config: &CandlestickConfig<'_>,
) -> Option<HoverReadout> {
    if frame_rect.is_empty() {
        return None;
    }
    let layout = ChartLayout::compute(frame_rect, config.style.margins);
    draw_chart_frame(dl, &layout, atlas, &config.style);

    let spacing = estimate_bar_spacing(bars);
    let (auto_x, auto_y, max_vol) = compute_ohlc_bounds(bars)
        .unwrap_or((AxisRange::new(0.0, 1.0), AxisRange::new(0.0, 1.0), 0.0));
    let padded_x = AxisRange::new(auto_x.min - spacing * 0.6, auto_x.max + spacing * 0.6);
    let raw_x = config.style.x_range.unwrap_or(padded_x);
    let raw_y = config.style.y_range.unwrap_or_else(|| auto_y.padded(0.06));
    let x_ticks = compute_nice_ticks(raw_x, config.style.x_ticks);
    let y_ticks = compute_nice_ticks(raw_y, config.style.y_ticks);
    let x_range = raw_x.ensure_nonzero();
    let y_range = config.style.y_range.unwrap_or_else(|| y_ticks.range());

    let pr = layout.plot_rect;
    let has_vol = config.show_volume && max_vol > 0.0 && !pr.is_empty();
    let price_rect = if has_vol {
        let vh = pr.height() * config.volume_height_ratio.clamp(0.08, 0.45);
        Rect::from_coords(pr.min.x, pr.min.y, pr.max.x, (pr.max.y - vh - 4.0).max(pr.min.y + 4.0))
    } else {
        pr
    };
    let vol_rect = Rect::from_coords(pr.min.x, price_rect.max.y, pr.max.x, pr.max.y);

    if has_vol {
        let price_layout = ChartLayout {
            frame_rect: layout.frame_rect,
            plot_rect: price_rect,
        };
        draw_axes_and_grid(dl, &price_layout, atlas, &config.style, x_range, y_range, &x_ticks, &y_ticks, false);
        dl.add_line(
            Vec2::new(pr.min.x, price_rect.max.y),
            Vec2::new(pr.max.x, price_rect.max.y),
            config.style.theme.grid_minor,
            1.0,
        );
        dl.add_rect_ex(pr.min, pr.max, config.style.theme.axis_line, 0.0, DrawFlags::NONE, 1.0);
        if config.style.show_axis_labels {
            for (i, &xv) in x_ticks.values.iter().enumerate() {
                let sx = x_range.data_to_screen_x(xv, pr, AxisScale::Linear);
                if sx < pr.min.x - 0.5 || sx > pr.max.x + 0.5 {
                    continue;
                }
                dl.add_line(
                    Vec2::new(sx, pr.max.y),
                    Vec2::new(sx, pr.max.y + 4.0),
                    config.style.theme.axis_line,
                    1.0,
                );
                if let Some(label) = x_ticks.format_label(i) {
                    let lw = measure_text_opt(atlas, &label).x;
                    let lx = (sx - lw * 0.5).clamp(
                        layout.frame_rect.min.x + 2.0,
                        (layout.frame_rect.max.x - lw - 2.0).max(layout.frame_rect.min.x + 2.0),
                    );
                    draw_text_opt(dl, atlas, Vec2::new(lx, pr.max.y + 6.0), config.style.theme.text_muted, &label);
                }
            }
        }
    } else {
        draw_axes_and_grid(dl, &layout, atlas, &config.style, x_range, y_range, &x_ticks, &y_ticks, true);
    }

    if !pr.is_empty() && !bars.is_empty() {
        let px_per_unit = pr.width() / x_range.span() as f32;
        let half_body = (spacing as f32 * px_per_unit * config.body_width_ratio.clamp(0.1, 0.95) * 0.5).max(1.0);

        dl.push_clip_rect(pr.min, pr.max, true);
        for &b in bars {
            if !b.is_valid() {
                continue;
            }
            let sx = x_range.data_to_screen_x(b.x, pr, AxisScale::Linear);
            let sy_high = y_range.data_to_screen_y(b.high, price_rect, AxisScale::Linear);
            let sy_low = y_range.data_to_screen_y(b.low, price_rect, AxisScale::Linear);
            let sy_open = y_range.data_to_screen_y(b.open, price_rect, AxisScale::Linear);
            let sy_close = y_range.data_to_screen_y(b.close, price_rect, AxisScale::Linear);

            let (col, is_bull, is_doji) = if b.is_doji() {
                (config.doji_color, false, true)
            } else if b.is_bullish() {
                (config.bullish_color, true, false)
            } else {
                (config.bearish_color, false, false)
            };

            // High-low wick
            dl.add_line(
                Vec2::new(sx, sy_high),
                Vec2::new(sx, sy_low),
                col,
                config.wick_thickness,
            );

            // Body
            let top = sy_open.min(sy_close);
            let bot = sy_open.max(sy_close);
            if is_doji || (bot - top) < 1.0 {
                dl.add_line(
                    Vec2::new(sx - half_body, top),
                    Vec2::new(sx + half_body, top),
                    col,
                    1.5,
                );
            } else if is_bull && config.hollow_bullish {
                dl.add_rect_filled(
                    Vec2::new(sx - half_body, top),
                    Vec2::new(sx + half_body, bot),
                    config.style.theme.plot_background,
                );
                dl.add_rect_ex(
                    Vec2::new(sx - half_body, top),
                    Vec2::new(sx + half_body, bot),
                    col,
                    0.0,
                    DrawFlags::NONE,
                    1.25,
                );
            } else {
                dl.add_rect_filled(
                    Vec2::new(sx - half_body, top),
                    Vec2::new(sx + half_body, bot),
                    col,
                );
            }

            // Optional volume bar
            if has_vol && b.volume.is_finite() && b.volume > 0.0 {
                let frac = (b.volume / max_vol).clamp(0.0, 1.0) as f32;
                let vy = vol_rect.max.y - frac * vol_rect.height();
                dl.add_rect_filled(
                    Vec2::new(sx - half_body, vy),
                    Vec2::new(sx + half_body, vol_rect.max.y),
                    with_alpha_mul(col, 0.35),
                );
            }
        }

        // Optional SMA overlay on closing prices
        if config.sma_period >= 2 && bars.len() >= config.sma_period {
            let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
            let sma = compute_sma(&closes, config.sma_period);
            let mut line = Vec::with_capacity(bars.len());
            for (b, &m) in bars.iter().zip(sma.iter()) {
                if b.is_valid() && m.is_finite() {
                    line.push(Vec2::new(
                        x_range.data_to_screen_x(b.x, pr, AxisScale::Linear),
                        y_range.data_to_screen_y(m, price_rect, AxisScale::Linear),
                    ));
                } else if line.len() >= 2 {
                    dl.add_polyline(&line, config.sma_color, DrawFlags::NONE, 1.5);
                    line.clear();
                } else {
                    line.clear();
                }
            }
            if line.len() >= 2 {
                dl.add_polyline(&line, config.sma_color, DrawFlags::NONE, 1.5);
            }
        }
        dl.pop_clip_rect();
    }

    if let Some(mp) = mouse_pos {
        if let Some(mut readout) = compute_ohlc_readout(pr, x_range, y_range, bars, mp, &config.style.crosshair) {
            if has_vol {
                readout.data_y = y_range.screen_to_data_y(mp.y, price_rect, AxisScale::Linear);
            }
            draw_crosshair_overlay(
                dl,
                pr,
                layout.frame_rect,
                atlas,
                &config.style.theme,
                &config.style.crosshair,
                &mut readout,
            );
            return Some(readout);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 6. Compact sparkline helpers
// ---------------------------------------------------------------------------

/// Styling options for inline sparklines.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SparklineStyle {
    pub line_color: u32,
    pub fill_alpha: f32,
    pub thickness: f32,
    pub background: u32,
    pub show_min_max_dots: bool,
    pub show_last_dot: bool,
    pub dot_radius: f32,
    pub min_color: u32,
    pub max_color: u32,
    pub range_override: Option<AxisRange>,
}

impl Default for SparklineStyle {
    fn default() -> Self {
        Self {
            line_color: im_col32(98, 176, 255, 255),
            fill_alpha: 0.22,
            thickness: 1.5,
            background: im_col32(20, 22, 26, 180),
            show_min_max_dots: true,
            show_last_dot: true,
            dot_radius: 2.5,
            min_color: im_col32(225, 87, 89, 255),
            max_color: im_col32(89, 161, 79, 255),
            range_override: None,
        }
    }
}

/// Draws a compact inline sparkline with optional translucent fill and min/max/last markers.
pub fn draw_sparkline(dl: &mut DrawList, rect: Rect, values: &[f64], style: &SparklineStyle) {
    if rect.is_empty() {
        return;
    }
    if (style.background & IM_COL32_A_MASK) != 0 {
        dl.add_rect_filled_ex(rect.min, rect.max, style.background, 2.0, DrawFlags::ROUND_CORNERS_ALL);
    }
    if values.is_empty() {
        return;
    }
    let y_range = style
        .range_override
        .unwrap_or_else(|| AxisRange::from_values(values).unwrap_or(AxisRange::UNIT))
        .ensure_nonzero();
    let pad = 2.0_f32;
    let inner = Rect::from_coords(
        rect.min.x + pad,
        rect.min.y + pad,
        (rect.max.x - pad).max(rect.min.x + pad),
        (rect.max.y - pad).max(rect.min.y + pad),
    );
    let x_range = AxisRange::new(0.0, (values.len().saturating_sub(1)).max(1) as f64);
    let fill_col = with_alpha_mul(style.line_color, style.fill_alpha);

    let mut min_pt: Option<(f64, Vec2)> = None;
    let mut max_pt: Option<(f64, Vec2)> = None;
    let mut last_pt: Option<Vec2> = None;
    let mut poly = Vec::with_capacity(values.len());

    dl.push_clip_rect(rect.min, rect.max, true);
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            if poly.len() >= 2 {
                dl.add_polyline(&poly, style.line_color, DrawFlags::NONE, style.thickness);
            }
            poly.clear();
            continue;
        }
        let pt = Vec2::new(
            x_range.data_to_screen_x(i as f64, inner, AxisScale::Linear),
            y_range.data_to_screen_y(v, inner, AxisScale::Linear),
        );
        if style.fill_alpha > 0.0 {
            if let Some(&prev) = poly.last() {
                draw_vertical_trapezoid(dl, prev.x, pt.x, prev.y, inner.max.y, pt.y, inner.max.y, fill_col);
            }
        }
        if min_pt.is_none_or(|m| v < m.0) {
            min_pt = Some((v, pt));
        }
        if max_pt.is_none_or(|m| v > m.0) {
            max_pt = Some((v, pt));
        }
        last_pt = Some(pt);
        poly.push(pt);
    }
    if poly.len() >= 2 {
        dl.add_polyline(&poly, style.line_color, DrawFlags::NONE, style.thickness);
    }
    if style.show_min_max_dots {
        if let Some((_, p)) = min_pt {
            dl.add_circle_filled_ex(p, style.dot_radius, style.min_color, 10);
        }
        if let Some((_, p)) = max_pt {
            dl.add_circle_filled_ex(p, style.dot_radius, style.max_color, 10);
        }
    }
    if style.show_last_dot {
        if let Some(p) = last_pt {
            dl.add_circle_filled_ex(p, style.dot_radius, style.line_color, 10);
        }
    }
    dl.pop_clip_rect();
}

/// Draws a compact inline bar sparkline (histogram), coloring negative values distinctly.
pub fn draw_sparkline_bars(
    dl: &mut DrawList,
    rect: Rect,
    values: &[f64],
    pos_color: u32,
    neg_color: u32,
    gap: f32,
) {
    if rect.is_empty() || values.is_empty() {
        return;
    }
    let y_range = AxisRange::from_values(values)
        .unwrap_or(AxisRange::UNIT)
        .include_zero()
        .ensure_nonzero();
    let base_y = y_range
        .data_to_screen_y(0.0, rect, AxisScale::Linear)
        .clamp(rect.min.y, rect.max.y);
    let slot_w = rect.width() / values.len() as f32;
    let bar_w = (slot_w - gap.max(0.0)).max(1.0);

    dl.push_clip_rect(rect.min, rect.max, true);
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let x0 = rect.min.x + i as f32 * slot_w + (slot_w - bar_w) * 0.5;
        let x1 = x0 + bar_w;
        let y = y_range.data_to_screen_y(v, rect, AxisScale::Linear);
        let (top, bot, col) = if v >= 0.0 {
            (y, base_y, pos_color)
        } else {
            (base_y, y, neg_color)
        };
        if bot - top > 0.25 {
            dl.add_rect_filled(Vec2::new(x0, top), Vec2::new(x1, bot), col);
        }
    }
    dl.pop_clip_rect();
}

/// Draws a shaded min/max target band behind a sparkline or series.
pub fn draw_sparkline_range_band(
    dl: &mut DrawList,
    rect: Rect,
    y_range: AxisRange,
    band_low: f64,
    band_high: f64,
    col: u32,
) {
    if rect.is_empty() || (col & IM_COL32_A_MASK) == 0 {
        return;
    }
    let lo = band_low.min(band_high);
    let hi = band_low.max(band_high);
    let top = y_range
        .data_to_screen_y(hi, rect, AxisScale::Linear)
        .clamp(rect.min.y, rect.max.y);
    let bot = y_range
        .data_to_screen_y(lo, rect, AxisScale::Linear)
        .clamp(rect.min.y, rect.max.y);
    if bot > top {
        dl.add_rect_filled(Vec2::new(rect.min.x, top), Vec2::new(rect.max.x, bot), col);
    }
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_draw_list_valid(dl: &DrawList) {
        for cmd in &dl.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(
                end <= dl.idx_buffer.len(),
                "cmd idx range out of bounds: {end} > {}",
                dl.idx_buffer.len()
            );
            for &idx in &dl.idx_buffer[cmd.idx_offset as usize..end] {
                assert!(
                    (cmd.vtx_offset + idx) < dl.vtx_buffer.len() as u32,
                    "vertex index out of bounds: {} >= {}",
                    cmd.vtx_offset + idx,
                    dl.vtx_buffer.len()
                );
            }
        }
    }

    fn make_rect() -> Rect {
        Rect::from_coords(10.0, 20.0, 310.0, 220.0)
    }

    // --- Color helpers ---

    #[test]
    fn color_helpers_alpha_and_lerp() {
        let c = im_col32(100, 150, 200, 200);
        let halved = with_alpha_mul(c, 0.5);
        assert_eq!(im_col32_r(halved), 100);
        assert_eq!(im_col32_g(halved), 150);
        assert_eq!(im_col32_b(halved), 200);
        assert_eq!(im_col32_a(halved), 100);
        assert_eq!(im_col32_a(with_alpha(c, 42)), 42);
        assert_eq!(im_col32_a(with_alpha_mul(c, 5.0)), 200);
        assert_eq!(im_col32_a(with_alpha_mul(c, -2.0)), 0);

        let a = im_col32(0, 100, 200, 255);
        let b = im_col32(100, 200, 0, 55);
        let mid = lerp_col32(a, b, 0.5);
        assert_eq!(im_col32_r(mid), 50);
        assert_eq!(im_col32_g(mid), 150);
        assert_eq!(im_col32_b(mid), 100);
        assert_eq!(im_col32_a(mid), 155);
        assert_eq!(lerp_col32(a, b, -1.0), a);
        assert_eq!(lerp_col32(a, b, 2.0), b);
    }

    #[test]
    fn palette_wraps_cyclically() {
        assert_eq!(palette_color(0), palette_color(DEFAULT_PLOT_PALETTE.len()));
        assert_eq!(palette_color(3), palette_color(3 + DEFAULT_PLOT_PALETTE.len() * 4));
    }

    // --- AxisRange & projection ---

    #[test]
    fn axis_range_basics_and_edge_cases() {
        let r = AxisRange::ordered(10.0, -5.0);
        assert_eq!(r.min, -5.0);
        assert_eq!(r.max, 10.0);
        assert_eq!(r.span(), 15.0);
        assert_eq!(r.center(), 2.5);
        assert!(r.is_valid());
        assert!(r.has_positive_span());
        assert!(r.contains(0.0));
        assert!(!r.contains(11.0));
        assert_eq!(r.clamp(99.0), 10.0);
        assert_eq!(r.clamp(-99.0), -5.0);

        assert_eq!(AxisRange::from_values(&[]), None);
        assert_eq!(AxisRange::from_values(&[f64::NAN, f64::INFINITY]), None);
        let from_vals = AxisRange::from_values(&[f64::NAN, 4.0, -2.0, 9.0, f64::NEG_INFINITY]).unwrap();
        assert_eq!(from_vals, AxisRange::new(-2.0, 9.0));

        let pos = AxisRange::from_positive_values(&[-3.0, 0.0, 0.5, 50.0]).unwrap();
        assert_eq!(pos, AxisRange::new(0.5, 50.0));
        assert_eq!(AxisRange::from_positive_values(&[-1.0, 0.0]), None);

        let degenerate = AxisRange::new(5.0, 5.0).ensure_nonzero();
        assert!(degenerate.span() > 0.0);
        assert!(degenerate.min < 5.0 && degenerate.max > 5.0);

        let nan_range = AxisRange::new(f64::NAN, 10.0).ensure_nonzero();
        assert_eq!(nan_range, AxisRange::UNIT);

        let zoomed = AxisRange::new(0.0, 10.0).zoom(2.0, 5.0);
        assert!((zoomed.min - 2.5).abs() < 1e-12);
        assert!((zoomed.max - 7.5).abs() < 1e-12);

        let panned = zoomed.pan(3.0);
        assert!((panned.min - 5.5).abs() < 1e-12);
        assert!((panned.max - 10.5).abs() < 1e-12);

        let u = AxisRange::new(1.0, 3.0).union(AxisRange::new(-4.0, 2.0));
        assert_eq!(u, AxisRange::new(-4.0, 3.0));
        let mut inc = AxisRange::new(0.0, 1.0);
        inc.include(f64::NAN);
        inc.include(5.0);
        inc.include(-2.0);
        assert_eq!(inc, AxisRange::new(-2.0, 5.0));
        assert_eq!(AxisRange::new(2.0, 5.0).include_zero(), AxisRange::new(0.0, 5.0));
    }

    #[test]
    fn axis_screen_roundtrip_linear_and_log() {
        let rect = make_rect();
        let rx = AxisRange::new(-20.0, 80.0);
        let ry = AxisRange::new(100.0, 500.0);
        for &v in &[-20.0, 0.0, 30.0, 80.0] {
            let sx = rx.data_to_screen_x(v, rect, AxisScale::Linear);
            let back = rx.screen_to_data_x(sx, rect, AxisScale::Linear);
            assert!((back - v).abs() < 1e-4, "linear X roundtrip failed: {v} -> {back}");
        }
        for &v in &[100.0, 250.0, 500.0] {
            let sy = ry.data_to_screen_y(v, rect, AxisScale::Linear);
            let back = ry.screen_to_data_y(sy, rect, AxisScale::Linear);
            assert!((back - v).abs() < 1e-3, "linear Y roundtrip failed: {v} -> {back}");
        }
        // Y axis is inverted (max at min.y, min at max.y).
        assert!((ry.data_to_screen_y(500.0, rect, AxisScale::Linear) - rect.min.y).abs() < 1e-4);
        assert!((ry.data_to_screen_y(100.0, rect, AxisScale::Linear) - rect.max.y).abs() < 1e-4);

        let rlog = AxisRange::new(1.0, 1000.0);
        for &v in &[1.0, 10.0, 100.0, 1000.0] {
            let sy = rlog.data_to_screen_y(v, rect, AxisScale::Log10);
            let back = rlog.screen_to_data_y(sy, rect, AxisScale::Log10);
            assert!((back / v - 1.0).abs() < 1e-4, "log10 Y roundtrip failed: {v} -> {back}");
        }
    }

    // --- NiceTicks & formatting ---

    #[test]
    fn nice_num_and_compute_nice_ticks() {
        assert!((nice_num(1.2, true) - 1.0).abs() < 1e-12);
        assert!((nice_num(2.4, true) - 2.0).abs() < 1e-12);
        assert!((nice_num(4.8, true) - 5.0).abs() < 1e-12);
        assert!((nice_num(8.5, true) - 10.0).abs() < 1e-12);
        assert!((nice_num(1.2, false) - 2.0).abs() < 1e-12);
        assert!((nice_num(2.4, false) - 5.0).abs() < 1e-12);
        assert!((nice_num(6.0, false) - 10.0).abs() < 1e-12);
        assert_eq!(nice_num(0.0, true), 1.0);
        assert_eq!(nice_num(-5.0, false), 1.0);

        let cases = [
            (AxisRange::new(0.0, 100.0), 5),
            (AxisRange::new(-3.7, 14.2), 6),
            (AxisRange::new(0.0012, 0.0048), 5),
            (AxisRange::new(1_000_000.0, 1_000_500.0), 6),
            (AxisRange::new(7.0, 7.0), 5),
            (AxisRange::new(f64::NAN, f64::INFINITY), 4),
            (AxisRange::new(-50.0, -12.0), 1), // clamped to 2
        ];
        for (range, n) in cases {
            let ticks = compute_nice_ticks(range, n);
            assert!(ticks.len() >= 2);
            assert!(ticks.step > 0.0 && ticks.step.is_finite());
            assert!(ticks.min < ticks.max);
            for w in ticks.values.windows(2) {
                assert!(w[1] > w[0], "ticks not strictly increasing: {:?}", ticks.values);
            }
            if range.is_valid() && range.has_positive_span() {
                assert!(ticks.min <= range.min + ticks.step * 1e-9);
                assert!(ticks.max >= range.max - ticks.step * 1e-9);
            }
            assert_eq!(ticks.format_all_labels().len(), ticks.len());
        }
    }

    #[test]
    fn compute_log_ticks_decades() {
        let ticks = compute_log_ticks(AxisRange::new(0.3, 250.0));
        assert_eq!(ticks.values, vec![0.1, 1.0, 10.0, 100.0, 1000.0]);
        assert_eq!(ticks.decimals, 1);
        assert!((ticks.min - 0.1).abs() < 1e-12);
        assert!((ticks.max - 1000.0).abs() < 1e-12);

        let fallback = compute_log_ticks(AxisRange::new(-5.0, -1.0));
        assert!(fallback.len() >= 2 && fallback.min > 0.0);
    }

    #[test]
    fn format_tick_value_handles_specials_and_neg_zero() {
        assert_eq!(format_tick_value(-0.0, 0), "0");
        assert_eq!(format_tick_value(-0.0001, 2), "0.00");
        assert_eq!(format_tick_value(12.3456, 2), "12.35");
        assert_eq!(format_tick_value(f64::NAN, 2), "NaN");
        assert_eq!(format_tick_value(f64::INFINITY, 2), "inf");
        assert_eq!(format_tick_value(f64::NEG_INFINITY, 2), "-inf");
        assert!(format_tick_value(1.5e9, 2).contains('e'));
        assert!(format_tick_value(2.5e-6, 2).contains('e'));
    }

    // --- Regression, SMA, EMA ---

    #[test]
    fn linear_regression_exact_fit() {
        let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
        let ys = [2.0, 5.0, 8.0, 11.0, 14.0];
        let reg = compute_linear_regression(&xs, &ys).unwrap();
        assert!((reg.slope - 3.0).abs() < 1e-12);
        assert!((reg.intercept - 2.0).abs() < 1e-12);
        assert!((reg.r_squared - 1.0).abs() < 1e-12);
        assert!((reg.eval(10.0) - 32.0).abs() < 1e-12);

        assert_eq!(compute_linear_regression(&[1.0], &[2.0]), None);
        assert_eq!(compute_linear_regression(&[3.0, 3.0], &[1.0, 2.0]), None);
    }

    #[test]
    fn sma_and_ema_correctness() {
        let vals = [1.0, 2.0, 3.0, 4.0, 5.0];
        let sma = compute_sma(&vals, 3);
        assert!(sma[0].is_nan() && sma[1].is_nan());
        assert!((sma[2] - 2.0).abs() < 1e-12);
        assert!((sma[3] - 3.0).abs() < 1e-12);
        assert!((sma[4] - 4.0).abs() < 1e-12);
        assert!(compute_sma(&[], 3).is_empty());

        let with_nan = [1.0, f64::NAN, 3.0, 4.0, 5.0];
        let sma_nan = compute_sma(&with_nan, 2);
        assert!(sma_nan[1].is_nan() && sma_nan[2].is_nan());
        assert!((sma_nan[3] - 3.5).abs() < 1e-12);

        let ema = compute_ema(&[10.0, 20.0, 30.0], 3);
        // k = 2 / 4 = 0.5
        assert!((ema[0] - 10.0).abs() < 1e-12);
        assert!((ema[1] - 15.0).abs() < 1e-12);
        assert!((ema[2] - 22.5).abs() < 1e-12);
        assert!(compute_ema(&[], 3).is_empty());
    }

    // --- PlotSeries & OhlcBar ---

    #[test]
    fn plot_series_queries_and_interpolation() {
        let ys = [10.0, 20.0, 40.0, 30.0];
        let s = PlotSeries::new("cpu", &ys, palette_color(0))
            .with_thickness(2.0)
            .with_fill_alpha(0.2)
            .with_marker(MarkerShape::Diamond, 4.0);
        assert_eq!(s.len(), 4);
        assert!(!s.is_empty());
        assert_eq!(s.point_at(2), Some((2.0, 40.0)));
        assert_eq!(s.point_at(9), None);
        assert_eq!(s.bounds(), Some((AxisRange::new(0.0, 3.0), AxisRange::new(10.0, 40.0))));
        assert!((s.mean_y().unwrap() - 25.0).abs() < 1e-12);
        assert_eq!(s.nearest_by_x(1.4), Some((1, 1.0, 20.0)));
        assert!((s.sample_linear(1.5).unwrap() - 30.0).abs() < 1e-12);
        assert!((s.sample_linear(-5.0).unwrap() - 10.0).abs() < 1e-12);
        assert!((s.sample_linear(99.0).unwrap() - 30.0).abs() < 1e-12);

        let hidden = PlotSeries::new("hidden", &[999.0], palette_color(1)).with_visible(false);
        let (_, combined_y) = compute_series_bounds(&[s, hidden]).unwrap();
        assert_eq!(combined_y, AxisRange::new(10.0, 40.0));
    }

    #[test]
    fn ohlc_bar_helpers_and_bounds() {
        let bull = OhlcBar::with_volume(1.0, 100.0, 112.0, 98.0, 109.0, 500.0);
        let bear = OhlcBar::with_volume(2.0, 109.0, 111.0, 95.0, 97.0, 800.0);
        let doji = OhlcBar::new(3.0, 97.0, 101.0, 93.0, 97.0);
        assert!(bull.is_bullish() && !bull.is_bearish() && !bull.is_doji());
        assert!(bear.is_bearish() && !bear.is_bullish() && !bear.is_doji());
        assert!(doji.is_doji());
        assert_eq!(bull.body_min(), 100.0);
        assert_eq!(bull.body_max(), 109.0);
        assert_eq!(bull.total_range(), 14.0);
        assert!((bull.typical_price() - (112.0 + 98.0 + 109.0) / 3.0).abs() < 1e-12);
        assert_eq!(bull.mid_price(), 105.0);

        let (xr, yr, max_vol) = compute_ohlc_bounds(&[bull, bear, doji]).unwrap();
        assert_eq!(xr, AxisRange::new(1.0, 3.0));
        assert_eq!(yr, AxisRange::new(93.0, 112.0));
        assert_eq!(max_vol, 800.0);
        assert_eq!(compute_ohlc_bounds(&[]), None);
    }

    // --- Stacked math ---

    #[test]
    fn compute_stacked_bands_absolute_and_100() {
        let a = PlotSeries::new("A", &[10.0, 20.0, -5.0], palette_color(0));
        let b = PlotSeries::new("B", &[30.0, 20.0, 10.0], palette_color(1));
        let (xs, bands, max_y) = compute_stacked_bands(&[a.clone(), b.clone()], false);
        assert_eq!(xs, vec![0.0, 1.0, 2.0]);
        assert_eq!(bands[0], vec![(0.0, 10.0), (0.0, 20.0), (0.0, 0.0)]);
        assert_eq!(bands[1], vec![(10.0, 40.0), (20.0, 40.0), (0.0, 10.0)]);
        assert_eq!(max_y, 40.0);

        let (_, pct, pct_max) = compute_stacked_bands(&[a, b], true);
        assert_eq!(pct_max, 100.0);
        assert!((pct[0][0].1 - 25.0).abs() < 1e-9);
        assert!((pct[1][0].1 - 100.0).abs() < 1e-9);
        assert!((pct[0][1].1 - 50.0).abs() < 1e-9);
        assert!((pct[1][2].1 - 100.0).abs() < 1e-9);
    }

    // --- Chart rendering & crosshair tests ---

    #[test]
    fn multi_line_chart_renders_and_returns_readout() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let s1 = PlotSeries::new("CPU", &[12.0, 28.0, 45.0, 32.0, 60.0], palette_color(0))
            .with_marker(MarkerShape::CircleFilled, 3.0);
        let s2 = PlotSeries::new("MEM", &[40.0, 42.0, 44.0, 47.0, 51.0], palette_color(1));
        let mut cfg = LineChartConfig::default();
        cfg.style.title = "System";
        cfg.fill_area_alpha = 0.2;

        let rect = make_rect();
        let mouse = rect.center();
        let readout = draw_multi_line_chart(&mut dl, rect, None, &[s1, s2], Some(mouse), &cfg);
        assert!(readout.is_some());
        let r = readout.unwrap();
        assert_eq!(r.entries.len(), 2);
        assert!(rect.contains_rect(r.tooltip_rect) || r.tooltip_rect.width() > 0.0);
        assert_draw_list_valid(&dl);
        assert!(!dl.vtx_buffer.is_empty());

        // Stepped mode + NaN gap + empty input
        let gap = PlotSeries::new("GAP", &[1.0, f64::NAN, 3.0, 4.0], palette_color(2));
        cfg.stepped = true;
        let _ = draw_multi_line_chart(&mut dl, rect, None, &[gap], None, &cfg);
        let _ = draw_multi_line_chart(&mut dl, rect, None, &[], None, &cfg);
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn stacked_area_chart_renders_abs_and_pct() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let s1 = PlotSeries::new("Net", &[5.0, 8.0, 6.0, 12.0], palette_color(0));
        let s2 = PlotSeries::new("Disk", &[3.0, 4.0, 9.0, 5.0], palette_color(3));
        let rect = make_rect();
        let mut cfg = StackedAreaConfig::default();
        let r1 = draw_stacked_area_chart(&mut dl, rect, None, &[s1.clone(), s2.clone()], Some(rect.center()), &cfg);
        assert!(r1.is_some());
        assert!(r1.unwrap().entries[1].stacked_y.is_some());

        cfg.normalized_100 = true;
        let r2 = draw_stacked_area_chart(&mut dl, rect, None, &[s1, s2], None, &cfg);
        assert!(r2.is_none());
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn grouped_bar_chart_handles_negatives_and_hover() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let s1 = PlotSeries::new("Q1", &[12.0, -4.0, 18.0, 9.0], palette_color(0));
        let s2 = PlotSeries::new("Q2", &[8.0, 6.0, -2.0, 15.0], palette_color(1));
        let rect = make_rect();
        let mut cfg = GroupedBarConfig::default();
        cfg.category_labels = &["N", "S", "E", "W"];
        cfg.draw_outlines = true;
        let r = draw_grouped_bar_chart(&mut dl, rect, None, &[s1, s2], Some(rect.center()), &cfg);
        assert!(r.is_some());
        assert_eq!(r.unwrap().entries.len(), 2);
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn scatter_plot_all_markers_and_trendline() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
        let ys = [1.0, 2.2, 2.9, 4.1, 5.0];
        let all_shapes = [
            MarkerShape::Circle,
            MarkerShape::CircleFilled,
            MarkerShape::Square,
            MarkerShape::SquareFilled,
            MarkerShape::Diamond,
            MarkerShape::DiamondFilled,
            MarkerShape::Triangle,
            MarkerShape::TriangleFilled,
            MarkerShape::Cross,
            MarkerShape::Plus,
        ];
        let series: Vec<PlotSeries<'_>> = all_shapes
            .iter()
            .enumerate()
            .map(|(i, &m)| {
                PlotSeries::with_xy("pt", &xs, &ys, palette_color(i)).with_marker(m, 3.5)
            })
            .collect();
        let mut cfg = ScatterPlotConfig::default();
        cfg.show_trendlines = true;
        let rect = make_rect();
        let r = draw_scatter_plot(&mut dl, rect, None, &series, Some(rect.center()), &cfg);
        assert!(r.is_some());
        assert_eq!(r.unwrap().entries.len(), 1);
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn candlestick_chart_with_volume_and_sma() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let bars = [
            OhlcBar::with_volume(0.0, 100.0, 105.0, 98.0, 104.0, 1200.0),
            OhlcBar::with_volume(1.0, 104.0, 108.0, 102.0, 103.0, 900.0),
            OhlcBar::with_volume(2.0, 103.0, 106.0, 99.0, 103.0, 700.0),
            OhlcBar::with_volume(3.0, 103.0, 111.0, 102.0, 110.0, 1800.0),
            OhlcBar::with_volume(4.0, 110.0, 113.0, 107.0, 108.0, 1100.0),
        ];
        let mut cfg = CandlestickConfig::default();
        cfg.hollow_bullish = true;
        cfg.sma_period = 3;
        let rect = make_rect();
        let r = draw_candlestick_chart(&mut dl, rect, None, &bars, Some(rect.center()), &cfg);
        assert!(r.is_some());
        assert!(r.unwrap().ohlc.is_some());
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn sparklines_and_range_band_valid() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let rect = Rect::from_coords(0.0, 0.0, 120.0, 32.0);
        let values = [1.0, 3.0, 2.0, 5.0, f64::NAN, 4.0, 6.0, 3.0];
        draw_sparkline_range_band(
            &mut dl,
            rect,
            AxisRange::new(0.0, 6.0),
            2.0,
            4.5,
            im_col32(80, 180, 120, 40),
        );
        draw_sparkline(&mut dl, rect, &values, &SparklineStyle::default());
        draw_sparkline_bars(
            &mut dl,
            Rect::from_coords(0.0, 40.0, 120.0, 72.0),
            &[-2.0, 1.0, 4.0, -1.0, 3.0, 0.0],
            palette_color(4),
            palette_color(2),
            1.5,
        );
        // Degenerate zero-size rects must be harmless no-ops.
        draw_sparkline(&mut dl, Rect::ZERO, &values, &SparklineStyle::default());
        draw_sparkline_bars(&mut dl, Rect::ZERO, &values, palette_color(0), palette_color(2), 1.0);
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn tooltip_placement_clamps_and_flips_at_edges() {
        let bounds = Rect::from_coords(0.0, 0.0, 200.0, 100.0);
        let sz = Vec2::new(80.0, 40.0);
        let off = Vec2::new(10.0, 10.0);
        let br = place_tooltip_rect(Vec2::new(190.0, 90.0), sz, off, bounds);
        assert!(bounds.contains_rect(br), "tooltip escaped bounds: {br:?}");
        let tl = place_tooltip_rect(Vec2::new(5.0, 5.0), sz, off, bounds);
        assert!(bounds.contains_rect(tl), "tooltip escaped bounds: {tl:?}");
    }

    #[test]
    fn charts_tolerate_degenerate_rects() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let tiny = Rect::from_coords(10.0, 10.0, 10.0, 10.0);
        let s = [PlotSeries::new("x", &[1.0, 2.0], palette_color(0))];
        assert!(draw_multi_line_chart(&mut dl, tiny, None, &s, Some(tiny.min), &LineChartConfig::default()).is_none());
        assert!(draw_stacked_area_chart(&mut dl, tiny, None, &s, Some(tiny.min), &StackedAreaConfig::default()).is_none());
        assert!(draw_grouped_bar_chart(&mut dl, tiny, None, &s, Some(tiny.min), &GroupedBarConfig::default()).is_none());
        assert!(draw_scatter_plot(&mut dl, tiny, None, &s, Some(tiny.min), &ScatterPlotConfig::default()).is_none());
        assert!(draw_candlestick_chart(&mut dl, tiny, None, &[], Some(tiny.min), &CandlestickConfig::default()).is_none());
        assert_draw_list_valid(&dl);
    }
}
