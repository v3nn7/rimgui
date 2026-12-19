// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Full-featured 2D vector path stroker for [`DrawList`].
//!
//! Pure safe Rust implementation providing high-quality polyline, closed-loop,
//! and dashed-path stroking with:
//!
//! - [`LineJoin`]: `Miter` (with exact SVG/Canvas2D miter-limit fallback to
//!   `Bevel`), `Bevel`, and `Round`.
//! - [`LineCap`]: `Butt`, `Square`, and `Round`.
//! - [`DashPattern`]: alternating on/off intervals with odd-length doubling,
//!   signed phase offset, corner-preserving dash subpaths, seam merging on
//!   closed loops, optional `dash_cap` override, and segment-count safety caps.
//! - Anti-aliased fringe expansion matching `rimgui`'s `fringe_scale` contract
//!   (alpha-scaled centerline for thin strokes `<= fringe_scale`, crisp solid
//!   core + 1-fringe zero-alpha ramp for thicker strokes).
//! - Non-overlapping solid core decomposition for clean rendering of both
//!   opaque and semi-transparent strokes without double-blended inner corners.
//! - Consistent clockwise screen-space triangle winding (`+X` right, `+Y` down,
//!   positive signed area matching [`DrawList`]).
//! - Reusable [`StrokeScratch`] buffers and [`PathStroker`] helper for zero
//!   heap allocations per frame after warmup.
//!
//! # Coordinate & Winding Convention
//!
//! `rimgui` uses screen coordinates with `+X` pointing right and `+Y` pointing
//! down. For a segment direction `d = (dx, dy)`, the left-hand unit normal is
//! `n = (dy, -dx)` (pointing up for a rightward horizontal segment). A positive
//! 2D cross product `cross2(d1, d2) > 0` corresponds to a right (clockwise on
//! screen) turn whose outer corner lies on the `+n` side. Every emitted
//! triangle has non-negative signed area under
//! `(b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) >= 0`.
//!
//! # Miter-Limit Convention
//!
//! Following SVG, HTML5 Canvas2D, and Direct2D, `miter_limit` limits the ratio
//! `miter_length / stroke_width = 1.0 / sin(interior_angle / 2.0)`. For a 90°
//! corner, `miter_ratio = sqrt(2) ≈ 1.4142`. When `miter_ratio > miter_limit`
//! (or on a 180° hairpin reversal), the join falls back to [`LineJoin::Bevel`].

use core::f32::consts::PI;

use crate::draw::DrawList;
use crate::types::{IM_COL32_A_MASK, Rect, Vec2};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default miter-limit ratio matching SVG, Canvas2D, and Direct2D.
pub const DEFAULT_MITER_LIMIT: f32 = 4.0;

/// Default maximum radial chord error (in pixels) for round caps and joins.
pub const DEFAULT_ROUND_MAX_ERROR: f32 = 0.30;

/// Default minimum segment count for a round cap or round join arc.
pub const DEFAULT_ROUND_MIN_SEGMENTS: usize = 2;

/// Default maximum segment count for a round cap or round join arc.
pub const DEFAULT_ROUND_MAX_SEGMENTS: usize = 64;

/// Default distance threshold for collapsing consecutive duplicate points.
pub const DEFAULT_DEDUP_EPSILON: f32 = 1e-4;

/// Default `|cross(d1, d2)|` threshold for treating a corner as collinear.
pub const DEFAULT_COLLINEAR_EPSILON: f32 = 1e-5;

/// Default anti-aliasing fringe width when no [`DrawList`] is supplied.
pub const DEFAULT_FRINGE_SCALE: f32 = 1.0;

/// Default upper bound on dash subpaths emitted from a single dashed call.
pub const DEFAULT_MAX_DASH_SEGMENTS: usize = 65_536;

/// Minimum allowable normalized length squared for segment directions.
const MIN_LEN_SQ: f32 = 1e-12;

/// Minimum denominator allowed when computing miter ratios.
const MITER_COS_EPS: f32 = 1e-6;

/// Tolerance for remaining dash interval exhaustion.
const DASH_EPS: f32 = 1e-6;

/// Trim-sum factor preventing adjacent inner miters from crossing on a segment.
const TRIM_CLAMP_FACTOR: f32 = 0.999;

// ---------------------------------------------------------------------------
// Public Enums
// ---------------------------------------------------------------------------

/// Terminal cap shape drawn at the open endpoints of a stroked polyline.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LineCap {
    /// Flat cap ending flush at the endpoint vertex.
    #[default]
    Butt,
    /// Flat cap extending past the endpoint by half the stroke width.
    Square,
    /// Semicircular cap centered at the endpoint with radius `thickness * 0.5`.
    Round,
}

impl LineCap {
    /// Returns `true` if this cap extends geometry past the nominal endpoint.
    #[inline]
    pub const fn is_extended(self) -> bool {
        matches!(self, Self::Square | Self::Round)
    }

    /// Returns the cap extension length as a multiple of stroke `thickness`
    /// (`0.0` for `Butt`, `0.5` for `Square` and `Round`).
    #[inline]
    pub const fn extension_factor(self) -> f32 {
        match self {
            Self::Butt => 0.0,
            Self::Square | Self::Round => 0.5,
        }
    }

    /// Returns the extension distance in pixels for a given stroke `thickness`.
    #[inline]
    pub fn extension_for_thickness(self, thickness: f32) -> f32 {
        if thickness.is_finite() && thickness > 0.0 {
            thickness * self.extension_factor()
        } else {
            0.0
        }
    }
}

/// Corner join shape connecting two adjacent segments of a stroked path.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LineJoin {
    /// Sharp corner formed by intersecting outer offset lines, falling back
    /// to [`LineJoin::Bevel`] when `miter_ratio > miter_limit`.
    #[default]
    Miter,
    /// Flat chamfer connecting the two outer segment endpoints directly.
    Bevel,
    /// Circular arc centered at the corner vertex sweeping between the two
    /// outer segment normals.
    Round,
}

impl LineJoin {
    /// Returns `true` if this join can fall back to [`LineJoin::Bevel`] based
    /// on the miter limit.
    #[inline]
    pub const fn uses_miter_limit(self) -> bool {
        matches!(self, Self::Miter)
    }
}

// ---------------------------------------------------------------------------
// DashPattern
// ---------------------------------------------------------------------------

/// Repeating dash/gap sequence for [`stroke_dashed_polyline`] and
/// [`stroke_dashed_closed_loop`].
///
/// Even indices (`0, 2, 4, ...`) are drawn ("on") intervals and odd indices
/// (`1, 3, 5, ...`) are gaps ("off"). Following SVG and Canvas2D conventions,
/// odd-length interval lists repeat twice so that each full cycle ends on a gap
/// and returns cleanly to an "on" interval.
///
/// A positive `offset` advances forward into the pattern (matching SVG
/// `stroke-dashoffset` and Canvas2D `lineDashOffset`). Negative or large
/// offsets are wrapped modulo the effective pattern period.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DashPattern {
    /// Alternating on/off interval lengths in pixels.
    pub intervals: Vec<f32>,
    /// Phase offset into the repeating pattern in pixels.
    pub offset: f32,
}

impl DashPattern {
    /// Creates a dash pattern from an explicit list of alternating on/off lengths.
    #[inline]
    pub fn new(intervals: Vec<f32>) -> Self {
        Self {
            intervals,
            offset: 0.0,
        }
    }

    /// Creates an empty (solid) dash pattern.
    #[inline]
    pub const fn solid() -> Self {
        Self {
            intervals: Vec::new(),
            offset: 0.0,
        }
    }

    /// Creates a uniform dashed pattern `[dash, gap]`.
    #[inline]
    pub fn dashed(dash: f32, gap: f32) -> Self {
        Self {
            intervals: vec![dash, gap],
            offset: 0.0,
        }
    }

    /// Creates a dotted pattern `[0.0, spacing]` intended for use with
    /// [`LineCap::Round`] or [`LineCap::Square`].
    #[inline]
    pub fn dotted(spacing: f32) -> Self {
        Self {
            intervals: vec![0.0, spacing],
            offset: 0.0,
        }
    }

    /// Creates a dash-dot pattern `[dash, gap, dot, gap]`.
    #[inline]
    pub fn dash_dot(dash: f32, gap: f32, dot: f32) -> Self {
        Self {
            intervals: vec![dash, gap, dot, gap],
            offset: 0.0,
        }
    }

    /// Creates a dash-dot-dot pattern `[dash, gap, dot, gap, dot, gap]`.
    #[inline]
    pub fn dash_dot_dot(dash: f32, gap: f32, dot: f32) -> Self {
        Self {
            intervals: vec![dash, gap, dot, gap, dot, gap],
            offset: 0.0,
        }
    }

    /// Sets the pattern phase offset in pixels.
    #[inline]
    pub fn with_offset(mut self, offset: f32) -> Self {
        self.offset = if offset.is_finite() { offset } else { 0.0 };
        self
    }

    /// Populates `out` with a sanitized, even-length repeating cycle of
    /// non-negative finite intervals and returns the total cycle period.
    ///
    /// Returns `0.0` (and leaves `out` empty) when the pattern should be
    /// rendered as a solid stroke.
    pub fn normalize_into(&self, out: &mut Vec<f32>) -> f32 {
        out.clear();
        if self.intervals.is_empty() {
            return 0.0;
        }

        let mut sum = 0.0_f32;
        out.reserve(self.intervals.len() * 2);
        for &raw in &self.intervals {
            let v = if raw.is_finite() && raw > 0.0 {
                raw
            } else {
                0.0
            };
            out.push(v);
            sum += v;
        }

        if sum <= 0.0 || !sum.is_finite() {
            out.clear();
            return 0.0;
        }

        if out.len() % 2 == 1 {
            let orig_len = out.len();
            for i in 0..orig_len {
                let v = out[i];
                out.push(v);
            }
            sum *= 2.0;
        }

        if !sum.is_finite() || sum <= 0.0 {
            out.clear();
            return 0.0;
        }
        sum
    }

    /// Returns a sanitized copy with an even-length cycle of non-negative
    /// finite intervals and a finite offset.
    pub fn sanitized(&self) -> Self {
        let mut normalized = Vec::new();
        let _period = self.normalize_into(&mut normalized);
        let offset = if self.offset.is_finite() {
            self.offset
        } else {
            0.0
        };
        Self {
            intervals: normalized,
            offset,
        }
    }

    /// Returns `true` when this pattern contains no positive interval length
    /// and therefore strokes solidly.
    pub fn is_solid(&self) -> bool {
        let mut buf = Vec::new();
        self.normalize_into(&mut buf) <= 0.0
    }

    /// Computes the total period of one full (even-length) repeating cycle.
    /// Returns `0.0` for solid patterns.
    pub fn period(&self) -> f32 {
        let mut buf = Vec::new();
        self.normalize_into(&mut buf)
    }

    /// Evaluates the dash state at arc-length `distance` along a path.
    ///
    /// Returns `Some((is_on, interval_idx, remaining))` where:
    /// - `is_on`: `true` if `distance` falls inside a drawn dash interval.
    /// - `interval_idx`: index into the normalized even-length cycle.
    /// - `remaining`: distance left in the active interval before transition.
    ///
    /// Returns `None` if the pattern is solid.
    pub fn eval_phase(&self, distance: f32) -> Option<(bool, usize, f32)> {
        let mut cycle = Vec::new();
        let period = self.normalize_into(&mut cycle);
        if period <= 0.0 {
            return None;
        }
        let d = if distance.is_finite() { distance } else { 0.0 };
        let off = if self.offset.is_finite() {
            self.offset
        } else {
            0.0
        };
        Some(eval_cycle_phase(&cycle, period, off + d))
    }
}

/// Evaluates the normalized dash cycle at `raw_phase` (wrapped via `rem_euclid`).
fn eval_cycle_phase(cycle: &[f32], period: f32, raw_phase: f32) -> (bool, usize, f32) {
    debug_assert!(!cycle.is_empty() && cycle.len() % 2 == 0 && period > 0.0);
    let mut phase = raw_phase.rem_euclid(period);
    for (idx, &len) in cycle.iter().enumerate() {
        if len <= 0.0 {
            continue;
        }
        if phase < len {
            return (idx % 2 == 0, idx, len - phase);
        }
        phase -= len;
    }
    // Floating-point remainder landed right on the cycle boundary; pick the
    // first positive interval starting from index 0.
    for (idx, &len) in cycle.iter().enumerate() {
        if len > 0.0 {
            return (idx % 2 == 0, idx, len);
        }
    }
    (true, 0, period)
}

// ---------------------------------------------------------------------------
// StrokeOptions
// ---------------------------------------------------------------------------

/// Configuration controlling stroke width, caps, joins, miter limiting,
/// anti-aliasing fringe expansion, and tessellation quality.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StrokeOptions {
    /// Full stroke width in pixels. Non-positive or non-finite values emit nothing.
    pub thickness: f32,
    /// Cap shape emitted at open polyline endpoints.
    pub line_cap: LineCap,
    /// Corner join shape emitted between adjacent segments.
    pub line_join: LineJoin,
    /// Maximum allowed `miter_length / stroke_width` before falling back to bevel.
    pub miter_limit: f32,
    /// Enables outer anti-aliasing fringe expansion.
    pub anti_aliased: bool,
    /// Optional explicit AA fringe width in pixels. When `None`, `DrawList`
    /// functions read `draw_list.fringe_scale` and standalone mesh builders
    /// use [`DEFAULT_FRINGE_SCALE`].
    pub fringe_scale: Option<f32>,
    /// Maximum radial chord error (pixels) for tessellating round arcs.
    pub round_arc_max_error: f32,
    /// Minimum arc segment count for round caps and joins.
    pub round_min_segments: usize,
    /// Maximum arc segment count for round caps and joins.
    pub round_max_segments: usize,
    /// Consecutive points closer than this distance (pixels) are merged.
    pub dedup_epsilon: f32,
    /// Threshold on `|cross2(d1, d2)|` below which adjacent edges are collinear.
    pub collinear_epsilon: f32,
    /// Optional cap override applied to individual dash subpaths.
    pub dash_cap: Option<LineCap>,
    /// If `true`, offsets every input point by `(+0.5, +0.5)` for crisp 1px
    /// pixel-center alignment.
    pub snap_endpoints_half_pixel: bool,
    /// If `true`, a degenerate zero-length path with `Square` or `Round` cap
    /// renders a centered dot or square of size `thickness`.
    pub preserve_zero_length_dots: bool,
    /// Safety limit on how many dash subpaths may be generated by one call.
    pub max_dash_segments: usize,
}

impl Default for StrokeOptions {
    #[inline]
    fn default() -> Self {
        Self {
            thickness: 1.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            miter_limit: DEFAULT_MITER_LIMIT,
            anti_aliased: true,
            fringe_scale: None,
            round_arc_max_error: DEFAULT_ROUND_MAX_ERROR,
            round_min_segments: DEFAULT_ROUND_MIN_SEGMENTS,
            round_max_segments: DEFAULT_ROUND_MAX_SEGMENTS,
            dedup_epsilon: DEFAULT_DEDUP_EPSILON,
            collinear_epsilon: DEFAULT_COLLINEAR_EPSILON,
            dash_cap: None,
            snap_endpoints_half_pixel: false,
            preserve_zero_length_dots: true,
            max_dash_segments: DEFAULT_MAX_DASH_SEGMENTS,
        }
    }
}

impl StrokeOptions {
    /// Creates default stroke options with the specified `thickness`.
    #[inline]
    pub fn new(thickness: f32) -> Self {
        Self {
            thickness,
            ..Self::default()
        }
    }

    /// Sets the endpoint [`LineCap`].
    #[inline]
    pub const fn with_cap(mut self, line_cap: LineCap) -> Self {
        self.line_cap = line_cap;
        self
    }

    /// Sets the corner [`LineJoin`].
    #[inline]
    pub const fn with_join(mut self, line_join: LineJoin) -> Self {
        self.line_join = line_join;
        self
    }

    /// Sets the miter-limit ratio. Values below `1.0` are clamped to `1.0` when sanitized.
    #[inline]
    pub const fn with_miter_limit(mut self, miter_limit: f32) -> Self {
        self.miter_limit = miter_limit;
        self
    }

    /// Enables or disables anti-aliased fringe expansion.
    #[inline]
    pub const fn with_aa(mut self, anti_aliased: bool) -> Self {
        self.anti_aliased = anti_aliased;
        self
    }

    /// Overrides the anti-aliasing fringe scale in pixels.
    #[inline]
    pub const fn with_fringe_scale(mut self, fringe_scale: f32) -> Self {
        self.fringe_scale = Some(fringe_scale);
        self
    }

    /// Sets the maximum chord error for round cap/join arc tessellation.
    #[inline]
    pub const fn with_round_error(mut self, max_error: f32) -> Self {
        self.round_arc_max_error = max_error;
        self
    }

    /// Sets the inclusive `[min, max]` segment count bounds for round arcs.
    #[inline]
    pub fn with_round_segment_bounds(mut self, min_segs: usize, max_segs: usize) -> Self {
        let lo = min_segs.max(1);
        let hi = max_segs.max(lo);
        self.round_min_segments = lo;
        self.round_max_segments = hi;
        self
    }

    /// Sets the consecutive-point deduplication threshold.
    #[inline]
    pub const fn with_dedup_epsilon(mut self, eps: f32) -> Self {
        self.dedup_epsilon = eps;
        self
    }

    /// Sets the collinearity threshold on `|cross2(d1, d2)|`.
    #[inline]
    pub const fn with_collinear_epsilon(mut self, eps: f32) -> Self {
        self.collinear_epsilon = eps;
        self
    }

    /// Overrides the cap style used on individual dash subpaths.
    #[inline]
    pub const fn with_dash_cap(mut self, dash_cap: LineCap) -> Self {
        self.dash_cap = Some(dash_cap);
        self
    }

    /// Enables or disables half-pixel endpoint snapping (`+0.5, +0.5`).
    #[inline]
    pub const fn with_half_pixel_snap(mut self, enabled: bool) -> Self {
        self.snap_endpoints_half_pixel = enabled;
        self
    }

    /// Enables or disables dot rendering for zero-length paths with `Round`/`Square` caps.
    #[inline]
    pub const fn with_zero_length_dots(mut self, enabled: bool) -> Self {
        self.preserve_zero_length_dots = enabled;
        self
    }

    /// Sets the maximum number of dash subpaths emitted for a dashed path.
    #[inline]
    pub const fn with_max_dash_segments(mut self, limit: usize) -> Self {
        self.max_dash_segments = limit;
        self
    }

    /// Returns the effective cap applied to dash subpaths.
    #[inline]
    pub const fn effective_dash_cap(&self) -> LineCap {
        match self.dash_cap {
            Some(c) => c,
            None => self.line_cap,
        }
    }

    /// Returns the effective anti-aliasing fringe scale given a fallback value.
    #[inline]
    pub fn effective_fringe_scale(&self, fallback: f32) -> f32 {
        let raw = self.fringe_scale.unwrap_or(fallback);
        if raw.is_finite() && raw > 0.0 {
            raw
        } else {
            0.0
        }
    }

    /// Returns a copy with all numeric fields validated and clamped to safe ranges.
    pub fn sanitized(&self) -> Self {
        let thickness = if self.thickness.is_finite() && self.thickness > 0.0 {
            self.thickness
        } else {
            0.0
        };
        let miter_limit = if self.miter_limit.is_finite() {
            self.miter_limit.max(1.0)
        } else if self.miter_limit.is_sign_positive() {
            f32::MAX
        } else {
            DEFAULT_MITER_LIMIT
        };
        let fringe_scale = self
            .fringe_scale
            .map(|f| if f.is_finite() && f > 0.0 { f } else { 0.0 });
        let round_arc_max_error =
            if self.round_arc_max_error.is_finite() && self.round_arc_max_error > 0.0 {
                self.round_arc_max_error
            } else {
                DEFAULT_ROUND_MAX_ERROR
            };
        let round_min_segments = self.round_min_segments.max(1);
        let round_max_segments = self.round_max_segments.max(round_min_segments);
        let dedup_epsilon = if self.dedup_epsilon.is_finite() && self.dedup_epsilon >= 0.0 {
            self.dedup_epsilon
        } else {
            DEFAULT_DEDUP_EPSILON
        };
        let collinear_epsilon =
            if self.collinear_epsilon.is_finite() && self.collinear_epsilon >= 0.0 {
                self.collinear_epsilon.min(0.5)
            } else {
                DEFAULT_COLLINEAR_EPSILON
            };
        let max_dash_segments = self.max_dash_segments.max(1);

        Self {
            thickness,
            line_cap: self.line_cap,
            line_join: self.line_join,
            miter_limit,
            anti_aliased: self.anti_aliased,
            fringe_scale,
            round_arc_max_error,
            round_min_segments,
            round_max_segments,
            dedup_epsilon,
            collinear_epsilon,
            dash_cap: self.dash_cap,
            snap_endpoints_half_pixel: self.snap_endpoints_half_pixel,
            preserve_zero_length_dots: self.preserve_zero_length_dots,
            max_dash_segments,
        }
    }
}

// ---------------------------------------------------------------------------
// StrokeStats
// ---------------------------------------------------------------------------

/// Diagnostic counters and bounding box collected while stroking a path.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct StrokeStats {
    /// Number of input vertices passed to the stroker.
    pub input_points: usize,
    /// Number of vertices remaining after non-finite filtering and deduplication.
    pub cleaned_points: usize,
    /// Number of non-degenerate line segments stroked.
    pub segment_count: usize,
    /// Total vertices emitted for this stroke.
    pub vertex_count: usize,
    /// Total indices emitted for this stroke.
    pub index_count: usize,
    /// Total triangles emitted (`index_count / 3`).
    pub triangle_count: usize,
    /// Count of corners stroked with an un-clamped miter join.
    pub miter_joins: usize,
    /// Count of miter corners that exceeded `miter_limit` (or reversed 180°)
    /// and fell back to bevel.
    pub miter_fallbacks: usize,
    /// Count of corners stroked as bevel (including miter fallbacks).
    pub bevel_joins: usize,
    /// Count of corners stroked as round.
    pub round_joins: usize,
    /// Count of corners where short-segment trimming was disabled to prevent folding.
    pub clamped_joins: usize,
    /// Number of endpoint caps emitted (0 for closed loops).
    pub caps_emitted: usize,
    /// Number of dash subpaths stroked (1 for solid strokes that emitted geometry).
    pub dash_subpaths: usize,
    /// Total arc length of the cleaned input path in pixels.
    pub total_length: f32,
    /// Axis-aligned bounding box covering all emitted vertices (including AA fringe).
    pub bounds: Option<Rect>,
}

impl StrokeStats {
    /// Merges counters and bounds from `other` into `self`.
    pub fn accumulate(&mut self, other: &StrokeStats) {
        self.segment_count += other.segment_count;
        self.vertex_count += other.vertex_count;
        self.index_count += other.index_count;
        self.triangle_count += other.triangle_count;
        self.miter_joins += other.miter_joins;
        self.miter_fallbacks += other.miter_fallbacks;
        self.bevel_joins += other.bevel_joins;
        self.round_joins += other.round_joins;
        self.clamped_joins += other.clamped_joins;
        self.caps_emitted += other.caps_emitted;
        self.dash_subpaths += other.dash_subpaths;
        self.total_length += other.total_length;
        self.bounds = match (self.bounds, other.bounds) {
            (Some(a), Some(b)) => Some(Rect::new(a.min.min(b.min), a.max.max(b.max))),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
    }
}

// ---------------------------------------------------------------------------
// StrokeVertex, StrokeMesh & StrokeScratch
// ---------------------------------------------------------------------------

/// A single position + packed RGBA8 vertex emitted by the stroker.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct StrokeVertex {
    pub pos: Vec2,
    pub col: u32,
}

/// Reusable indexed triangle mesh produced by the stroker before optional
/// upload to a [`DrawList`].
#[derive(Clone, Debug, Default)]
pub struct StrokeMesh {
    pub vertices: Vec<StrokeVertex>,
    pub indices: Vec<u32>,
    pub stats: StrokeStats,
}

impl StrokeMesh {
    /// Creates an empty mesh with zero initial allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            stats: StrokeStats {
                input_points: 0,
                cleaned_points: 0,
                segment_count: 0,
                vertex_count: 0,
                index_count: 0,
                triangle_count: 0,
                miter_joins: 0,
                miter_fallbacks: 0,
                bevel_joins: 0,
                round_joins: 0,
                clamped_joins: 0,
                caps_emitted: 0,
                dash_subpaths: 0,
                total_length: 0.0,
                bounds: None,
            },
        }
    }

    /// Clears mesh geometry and stats while retaining allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.stats = StrokeStats::default();
    }

    /// Releases heap memory owned by this mesh.
    pub fn clear_free_memory(&mut self) {
        self.clear();
        self.vertices.shrink_to_fit();
        self.indices.shrink_to_fit();
    }

    /// Returns `true` when no triangles are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Returns the number of indexed triangles stored in this mesh.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Computes the exact axis-aligned bounding box of all stored vertices.
    pub fn bounds(&self) -> Option<Rect> {
        let first = self.vertices.first()?;
        let mut min = first.pos;
        let mut max = first.pos;
        for v in &self.vertices[1..] {
            min = min.min(v.pos);
            max = max.max(v.pos);
        }
        Some(Rect::new(min, max))
    }

    /// Computes the total signed screen-space area of all triangles.
    ///
    /// Positive values indicate clockwise winding under `+X` right, `+Y` down.
    pub fn signed_area(&self) -> f32 {
        let mut area2 = 0.0_f32;
        for tri in self.indices.chunks_exact(3) {
            let a = self.vertices[tri[0] as usize].pos;
            let b = self.vertices[tri[1] as usize].pos;
            let c = self.vertices[tri[2] as usize].pos;
            area2 += signed_area_2(a, b, c);
        }
        area2 * 0.5
    }

    /// Computes the signed area of triangles whose vertices are all non-zero alpha.
    pub fn opaque_core_area(&self) -> f32 {
        let mut area2 = 0.0_f32;
        for tri in self.indices.chunks_exact(3) {
            let va = self.vertices[tri[0] as usize];
            let vb = self.vertices[tri[1] as usize];
            let vc = self.vertices[tri[2] as usize];
            if (va.col & IM_COL32_A_MASK) != 0
                && (vb.col & IM_COL32_A_MASK) != 0
                && (vc.col & IM_COL32_A_MASK) != 0
            {
                area2 += signed_area_2(va.pos, vb.pos, vc.pos);
            }
        }
        area2 * 0.5
    }

    /// Returns `true` if every index refers to an existing vertex and the index
    /// count is a multiple of 3.
    pub fn all_indices_valid(&self) -> bool {
        if self.indices.len() % 3 != 0 {
            return false;
        }
        let vlen = self.vertices.len();
        self.indices.iter().all(|&i| (i as usize) < vlen)
    }

    /// Returns `true` if every vertex coordinate is finite (no NaN or Inf).
    pub fn all_vertices_finite(&self) -> bool {
        self.vertices.iter().all(|v| is_finite_vec2(v.pos))
    }

    /// Returns `true` if every triangle has signed double-area `>= -eps`
    /// (consistent CW screen-space winding).
    pub fn has_cw_winding(&self, eps: f32) -> bool {
        if !self.all_indices_valid() {
            return false;
        }
        for tri in self.indices.chunks_exact(3) {
            let a = self.vertices[tri[0] as usize].pos;
            let b = self.vertices[tri[1] as usize].pos;
            let c = self.vertices[tri[2] as usize].pos;
            if signed_area_2(a, b, c) < -eps {
                return false;
            }
        }
        true
    }

    /// Counts how many triangles have strictly zero-alpha on at least one vertex.
    pub fn fringe_triangle_count(&self) -> usize {
        let mut count = 0;
        for tri in self.indices.chunks_exact(3) {
            let ca = self.vertices[tri[0] as usize].col & IM_COL32_A_MASK;
            let cb = self.vertices[tri[1] as usize].col & IM_COL32_A_MASK;
            let cc = self.vertices[tri[2] as usize].col & IM_COL32_A_MASK;
            if ca == 0 || cb == 0 || cc == 0 {
                count += 1;
            }
        }
        count
    }

    /// Counts vertices whose alpha byte equals zero.
    pub fn zero_alpha_vertex_count(&self) -> usize {
        self.vertices
            .iter()
            .filter(|v| (v.col & IM_COL32_A_MASK) == 0)
            .count()
    }

    /// Uploads this mesh into `draw_list` using a single `prim_reserve` call.
    pub fn write_to_draw_list(&self, draw_list: &mut DrawList) {
        if self.indices.is_empty() || self.vertices.is_empty() {
            return;
        }
        let uv = draw_list.tex_uv_white_pixel;
        let abs_vtx_base = draw_list.vtx_buffer.len() as u32;
        draw_list.prim_reserve(self.indices.len(), self.vertices.len());
        let cmd_vtx_offset = draw_list.cmd_buffer.last().map_or(0, |c| c.vtx_offset);
        let base = abs_vtx_base
            .checked_sub(cmd_vtx_offset)
            .expect("DrawCmd vtx_offset exceeds DrawList vertex buffer length");

        for v in &self.vertices {
            draw_list.prim_write_vtx(v.pos, uv, v.col);
        }
        for &idx in &self.indices {
            draw_list.prim_write_idx(base + idx);
        }
    }

    #[inline]
    fn push_vertex(&mut self, pos: Vec2, col: u32) -> u32 {
        let idx = self.vertices.len() as u32;
        self.vertices.push(StrokeVertex { pos, col });
        idx
    }

    /// Emits a triangle while enforcing non-negative CW screen-space winding.
    #[inline]
    fn push_tri_cw(&mut self, a: u32, b: u32, c: u32) {
        let pa = self.vertices[a as usize].pos;
        let pb = self.vertices[b as usize].pos;
        let pc = self.vertices[c as usize].pos;
        if signed_area_2(pa, pb, pc) >= 0.0 {
            self.indices.push(a);
            self.indices.push(b);
            self.indices.push(c);
        } else {
            self.indices.push(a);
            self.indices.push(c);
            self.indices.push(b);
        }
    }

    /// Emits two CW triangles covering quad `(a, b, c, d)` split along `(a, c)`.
    #[inline]
    fn push_quad_cw(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.push_tri_cw(a, b, c);
        self.push_tri_cw(a, c, d);
    }

    /// Finalizes `stats` counts and bounding box from the current buffers.
    fn finalize_stats(&mut self) {
        self.stats.vertex_count = self.vertices.len();
        self.stats.index_count = self.indices.len();
        self.stats.triangle_count = self.indices.len() / 3;
        self.stats.bounds = self.bounds();
    }
}

/// Reusable scratch buffers allowing zero heap allocations per frame after warmup.
#[derive(Clone, Debug, Default)]
pub struct StrokeScratch {
    cleaned: Vec<Vec2>,
    edges: Vec<EdgeData>,
    joins: Vec<JoinInfo>,
    dash_cycle: Vec<f32>,
    subpath: Vec<Vec2>,
    first_closed_run: Vec<Vec2>,
    pub mesh: StrokeMesh,
}

impl StrokeScratch {
    /// Creates an empty scratch container.
    #[inline]
    pub const fn new() -> Self {
        Self {
            cleaned: Vec::new(),
            edges: Vec::new(),
            joins: Vec::new(),
            dash_cycle: Vec::new(),
            subpath: Vec::new(),
            first_closed_run: Vec::new(),
            mesh: StrokeMesh::new(),
        }
    }

    /// Clears all working buffers and output mesh while keeping allocated capacity.
    pub fn clear(&mut self) {
        self.cleaned.clear();
        self.edges.clear();
        self.joins.clear();
        self.dash_cycle.clear();
        self.subpath.clear();
        self.first_closed_run.clear();
        self.mesh.clear();
    }

    /// Clears all buffers and releases heap memory.
    pub fn clear_free_memory(&mut self) {
        self.clear();
        self.cleaned.shrink_to_fit();
        self.edges.shrink_to_fit();
        self.joins.shrink_to_fit();
        self.dash_cycle.shrink_to_fit();
        self.subpath.shrink_to_fit();
        self.first_closed_run.shrink_to_fit();
        self.mesh.clear_free_memory();
    }
}

/// Reusable stateful stroker holding [`StrokeScratch`] and default [`StrokeOptions`].
#[derive(Clone, Debug, Default)]
pub struct PathStroker {
    pub options: StrokeOptions,
    pub scratch: StrokeScratch,
}

impl PathStroker {
    /// Creates a new `PathStroker` with the given default options.
    #[inline]
    pub const fn new(options: StrokeOptions) -> Self {
        Self {
            options,
            scratch: StrokeScratch::new(),
        }
    }

    /// Strokes an open polyline into `draw_list` reusing internal buffers.
    #[inline]
    pub fn stroke_polyline(&mut self, draw_list: &mut DrawList, points: &[Vec2], col: u32) -> StrokeStats {
        stroke_polyline_scratch(draw_list, points, col, &self.options, &mut self.scratch)
    }

    /// Strokes a closed loop into `draw_list` reusing internal buffers.
    #[inline]
    pub fn stroke_closed_loop(&mut self, draw_list: &mut DrawList, points: &[Vec2], col: u32) -> StrokeStats {
        stroke_closed_loop_scratch(draw_list, points, col, &self.options, &mut self.scratch)
    }

    /// Strokes a dashed open polyline into `draw_list` reusing internal buffers.
    #[inline]
    pub fn stroke_dashed_polyline(
        &mut self,
        draw_list: &mut DrawList,
        points: &[Vec2],
        col: u32,
        dash: &DashPattern,
    ) -> StrokeStats {
        stroke_dashed_polyline_scratch(draw_list, points, col, dash, &self.options, &mut self.scratch)
    }

    /// Strokes a dashed closed loop into `draw_list` reusing internal buffers.
    #[inline]
    pub fn stroke_dashed_closed_loop(
        &mut self,
        draw_list: &mut DrawList,
        points: &[Vec2],
        col: u32,
        dash: &DashPattern,
    ) -> StrokeStats {
        stroke_dashed_closed_loop_scratch(
            draw_list,
            points,
            col,
            dash,
            &self.options,
            &mut self.scratch,
        )
    }

    /// Clears scratch buffers while preserving capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.scratch.clear();
    }

    /// Releases all heap memory owned by scratch buffers.
    #[inline]
    pub fn clear_free_memory(&mut self) {
        self.scratch.clear_free_memory();
    }
}

// ---------------------------------------------------------------------------
// Internal Geometry Helpers
// ---------------------------------------------------------------------------

#[inline]
fn cross2(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

/// Twice the signed screen-space area of triangle `(a, b, c)` (`+` is CW on +Y down).
#[inline]
fn signed_area_2(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

#[inline]
fn is_finite_vec2(v: Vec2) -> bool {
    v.x.is_finite() && v.y.is_finite()
}

#[inline]
fn lerp_vec2(a: Vec2, b: Vec2, t: f32) -> Vec2 {
    Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

/// Left-hand unit normal matching `DrawList::add_polyline`: `Vec2::new(d.y, -d.x)`.
#[inline]
fn left_normal(dir: Vec2) -> Vec2 {
    Vec2::new(dir.y, -dir.x)
}

/// Normalizes `v`, returning `(unit_dir, length)`. Returns `None` if degenerate.
#[inline]
fn normalize_with_len(v: Vec2) -> Option<(Vec2, f32)> {
    let len_sq = v.length_sqr();
    if !len_sq.is_finite() || len_sq <= MIN_LEN_SQ {
        return None;
    }
    let len = len_sq.sqrt();
    let inv = len.recip();
    Some((Vec2::new(v.x * inv, v.y * inv), len))
}

#[inline]
fn transparent_color(col: u32) -> u32 {
    col & !IM_COL32_A_MASK
}

#[inline]
fn scale_color_alpha(col: u32, factor: f32) -> u32 {
    let orig_a = (col >> 24) as f32;
    let scaled_a = (orig_a * factor.clamp(0.0, 1.0)).round() as u32;
    (col & !IM_COL32_A_MASK) | (scaled_a.min(255) << 24)
}

/// Computes the segment count for a circular arc of `radius` and `angle_span`
/// within `options.round_arc_max_error`, clamped to `[min_segments, max_segments]`.
fn calc_arc_segments(radius: f32, angle_span: f32, options: &StrokeOptions) -> usize {
    let lo = options.round_min_segments.max(1);
    let hi = options.round_max_segments.max(lo);
    let span = angle_span.abs().clamp(0.0, core::f32::consts::TAU);
    if !radius.is_finite() || radius <= 0.0 || span <= 1e-5 {
        return lo;
    }
    let err = options.round_arc_max_error.max(1e-4).min(radius);
    let cos_half = (1.0 - err / radius).clamp(-1.0, 1.0);
    let max_step = 2.0 * cos_half.acos();
    if !max_step.is_finite() || max_step <= 1e-5 {
        return hi;
    }
    let segs = (span / max_step).ceil() as usize;
    segs.clamp(lo, hi)
}

// ---------------------------------------------------------------------------
// StrokeGeometry (AA fringe & color scaling)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
struct StrokeGeometry {
    /// Nominal stroke half-width (`thickness * 0.5`).
    half_width: f32,
    /// Solid core half-width (`0.0` for thin AA lines).
    half_inner: f32,
    /// Total half-width including AA fringe (`== half_inner` when non-AA).
    half_outer: f32,
    /// AA fringe thickness (`half_outer - half_inner`).
    fringe_width: f32,
    /// Color of the solid core (alpha-scaled when `thickness < fringe_scale`).
    core_col: u32,
    /// Zero-alpha color used on outer AA fringe vertices.
    fringe_col: u32,
    /// Whether AA fringe triangles should be emitted.
    use_aa: bool,
}

impl StrokeGeometry {
    fn from_options(options: &StrokeOptions, col: u32, fallback_fringe: f32) -> Option<Self> {
        if (col & IM_COL32_A_MASK) == 0 || !options.thickness.is_finite() || options.thickness <= 0.0
        {
            return None;
        }
        let half_width = options.thickness * 0.5;
        let aa_scale = if options.anti_aliased {
            options.effective_fringe_scale(fallback_fringe)
        } else {
            0.0
        };

        if aa_scale > 0.0 {
            let fringe_col = transparent_color(col);
            if options.thickness > aa_scale {
                let half_inner = (options.thickness - aa_scale) * 0.5;
                let half_outer = half_inner + aa_scale;
                Some(Self {
                    half_width,
                    half_inner,
                    half_outer,
                    fringe_width: aa_scale,
                    core_col: col,
                    fringe_col,
                    use_aa: true,
                })
            } else {
                let ratio = (options.thickness / aa_scale).clamp(0.0, 1.0);
                let core_col = scale_color_alpha(col, ratio);
                if (core_col & IM_COL32_A_MASK) == 0 {
                    return None;
                }
                Some(Self {
                    half_width,
                    half_inner: 0.0,
                    half_outer: aa_scale,
                    fringe_width: aa_scale,
                    core_col,
                    fringe_col,
                    use_aa: true,
                })
            }
        } else {
            Some(Self {
                half_width,
                half_inner: half_width,
                half_outer: half_width,
                fringe_width: 0.0,
                core_col: col,
                fringe_col: transparent_color(col),
                use_aa: false,
            })
        }
    }

    #[inline]
    fn is_thin_aa(&self) -> bool {
        self.use_aa && self.half_inner <= 0.0
    }
}

// ---------------------------------------------------------------------------
// Edge & Join Analysis
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default)]
struct EdgeData {
    p0: Vec2,
    p1: Vec2,
    dir: Vec2,
    normal: Vec2,
    len: f32,
}

#[derive(Copy, Clone, Debug, Default)]
struct JoinInfo {
    /// `+1.0` for right turn (CW on screen, outer is `+n`),
    /// `-1.0` for left turn (CCW on screen, outer is `-n`),
    /// `0.0` for collinear straight continuation.
    side: f32,
    /// `true` if consecutive edges reverse direction (~180° hairpin).
    reversal: bool,
    /// `true` if trimming was clamped to avoid folding short segments.
    clamped: bool,
    /// Outward unit bisector direction (`Vec2::ZERO` for collinear/reversal).
    miter_dir: Vec2,
    /// `1.0 / sin(interior_angle / 2.0)` (`>= 1.0`, `INFINITY` on reversal).
    miter_ratio: f32,
    /// `true` if `options.line_join == LineJoin::Miter` triggered fallback to `Bevel`.
    miter_fallback: bool,
    /// Resolved join style after applying miter-limit fallback.
    effective_join: LineJoin,
    /// Trim distance along edge directions for the solid core inner corner.
    t_trim_inner: f32,
    /// Trim distance along edge directions for the outer AA fringe inner corner.
    t_trim_outer: f32,
    /// Whether this vertex has an interior join (false for open endpoints).
    present: bool,
}

/// Filters non-finite coordinates, optionally snaps by `+0.5`, and collapses
/// consecutive points closer than `dedup_epsilon`.
fn clean_path_points(points: &[Vec2], closed: bool, options: &StrokeOptions, out: &mut Vec<Vec2>) {
    out.clear();
    let offset = if options.snap_endpoints_half_pixel {
        Vec2::splat(0.5)
    } else {
        Vec2::ZERO
    };
    let eps_sq = options.dedup_epsilon * options.dedup_epsilon;

    out.reserve(points.len());
    for &raw in points {
        if !is_finite_vec2(raw) {
            continue;
        }
        let p = raw + offset;
        if let Some(&prev) = out.last() {
            let d = p - prev;
            if d.length_sqr() <= eps_sq {
                continue;
            }
        }
        out.push(p);
    }

    if closed {
        while out.len() > 1 {
            let d = *out.last().unwrap() - out[0];
            if d.length_sqr() <= eps_sq {
                out.pop();
            } else {
                break;
            }
        }
    }
}

/// Builds per-segment directions, left normals, and lengths, returning total path length.
fn build_edge_data(cleaned: &[Vec2], closed: bool, out: &mut Vec<EdgeData>) -> f32 {
    out.clear();
    let n = cleaned.len();
    if n < 2 {
        return 0.0;
    }
    let edge_count = if closed { n } else { n - 1 };
    out.reserve(edge_count);
    let mut total_len = 0.0_f32;
    for i in 0..edge_count {
        let p0 = cleaned[i];
        let p1 = cleaned[(i + 1) % n];
        if let Some((dir, len)) = normalize_with_len(p1 - p0) {
            out.push(EdgeData {
                p0,
                p1,
                dir,
                normal: left_normal(dir),
                len,
            });
            total_len += len;
        }
    }
    total_len
}

/// Computes `JoinInfo` for every vertex in `cleaned`.
///
/// For open polylines, indices `0` and `n - 1` have `present = false`.
/// For closed loops, every index `0..edges.len()` joins edge `(i + m - 1) % m`
/// to edge `i`.
fn compute_joins(
    edges: &[EdgeData],
    closed: bool,
    geom: &StrokeGeometry,
    options: &StrokeOptions,
    out: &mut Vec<JoinInfo>,
) {
    out.clear();
    let m = edges.len();
    if m == 0 {
        return;
    }
    let v_count = if closed { m } else { m + 1 };
    out.resize(v_count, JoinInfo::default());

    let start_idx = if closed { 0 } else { 1 };
    let end_idx = if closed { m } else { m };

    for i in start_idx..end_idx {
        let e_prev = edges[(i + m - 1) % m];
        let e_next = edges[i];
        let cross = cross2(e_prev.dir, e_next.dir);
        let dot = e_prev.dir.dot(e_next.dir).clamp(-1.0, 1.0);

        let mut info = JoinInfo {
            present: true,
            effective_join: options.line_join,
            ..JoinInfo::default()
        };

        if cross.abs() <= options.collinear_epsilon {
            if dot >= 0.0 {
                // Straight continuation.
                info.side = 0.0;
                info.miter_ratio = 1.0;
                info.miter_dir = e_prev.normal;
                info.effective_join = LineJoin::Miter;
            } else {
                // 180-degree hairpin reversal.
                info.reversal = true;
                info.clamped = true;
                info.side = 1.0;
                info.miter_ratio = f32::INFINITY;
                if options.line_join == LineJoin::Miter {
                    info.miter_fallback = true;
                    info.effective_join = LineJoin::Bevel;
                }
            }
            out[i] = info;
            continue;
        }

        let side = if cross > 0.0 { 1.0 } else { -1.0 };
        let outer_n1 = e_prev.normal * side;
        let outer_n2 = e_next.normal * side;
        let bisector = outer_n1 + outer_n2;
        let bis_len = bisector.length();

        if bis_len <= MITER_COS_EPS {
            // Near-180-degree reversal numerically collapsed.
            info.reversal = true;
            info.clamped = true;
            info.side = side;
            info.miter_ratio = f32::INFINITY;
            if options.line_join == LineJoin::Miter {
                info.miter_fallback = true;
                info.effective_join = LineJoin::Bevel;
            }
            out[i] = info;
            continue;
        }

        let miter_dir = bisector / bis_len;
        let cos_half = miter_dir.dot(outer_n1);
        let miter_ratio = if cos_half > MITER_COS_EPS {
            1.0 / cos_half
        } else {
            f32::INFINITY
        };

        // tan(turn_angle / 2) = sqrt((1 - dot) / (1 + dot))
        let denom = 1.0 + dot;
        let tan_half = if denom > MITER_COS_EPS {
            ((1.0 - dot).max(0.0) / denom).sqrt()
        } else {
            f32::INFINITY
        };

        info.side = side;
        info.miter_dir = miter_dir;
        info.miter_ratio = miter_ratio;

        if options.line_join == LineJoin::Miter && miter_ratio > options.miter_limit {
            info.miter_fallback = true;
            info.effective_join = LineJoin::Bevel;
        }

        if tan_half.is_finite() {
            info.t_trim_inner = geom.half_inner * tan_half;
            info.t_trim_outer = geom.half_outer * tan_half;
            if info.t_trim_outer > e_prev.len * TRIM_CLAMP_FACTOR
                || info.t_trim_outer > e_next.len * TRIM_CLAMP_FACTOR
            {
                info.clamped = true;
                info.t_trim_inner = 0.0;
                info.t_trim_outer = 0.0;
            }
        } else {
            info.clamped = true;
        }

        out[i] = info;
    }

    // Clamp adjacent trims on any segment where the two ends would cross.
    for s in 0..m {
        let j_start = s;
        let j_end = if closed { (s + 1) % m } else { s + 1 };
        let limit = edges[s].len * TRIM_CLAMP_FACTOR;
        let sum_out = out[j_start].t_trim_outer + out[j_end].t_trim_outer;
        let sum_in = out[j_start].t_trim_inner + out[j_end].t_trim_inner;
        if sum_out > limit || sum_in > limit {
            if out[j_start].present && out[j_start].side != 0.0 {
                out[j_start].clamped = true;
                out[j_start].t_trim_inner = 0.0;
                out[j_start].t_trim_outer = 0.0;
            }
            if out[j_end].present && out[j_end].side != 0.0 {
                out[j_end].clamped = true;
                out[j_end].t_trim_inner = 0.0;
                out[j_end].t_trim_outer = 0.0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Arc, Cap, Dot & Join Emitters
// ---------------------------------------------------------------------------

/// Emits a circular sector fan (and optional concentric AA fringe annulus)
/// centered at `center`, sweeping from unit vector `u_start` toward orthogonal
/// unit vector `u_tangent` over `angle_span` radians.
#[allow(clippy::too_many_arguments)]
fn emit_arc_sector(
    mesh: &mut StrokeMesh,
    center: Vec2,
    u_start: Vec2,
    u_tangent: Vec2,
    angle_span: f32,
    geom: &StrokeGeometry,
    options: &StrokeOptions,
) {
    let segs = calc_arc_segments(geom.half_outer, angle_span, options);
    if segs == 0 {
        return;
    }

    let c_idx = mesh.push_vertex(center, geom.core_col);
    let inv_segs = (segs as f32).recip();

    if geom.is_thin_aa() {
        let mut prev_fringe = None;
        for i in 0..=segs {
            let theta = angle_span * (i as f32 * inv_segs);
            let dir = u_start * theta.cos() + u_tangent * theta.sin();
            let f_idx = mesh.push_vertex(center + dir * geom.half_outer, geom.fringe_col);
            if let Some(pf) = prev_fringe {
                mesh.push_tri_cw(c_idx, pf, f_idx);
            }
            prev_fringe = Some(f_idx);
        }
        return;
    }

    let mut prev_core = None;
    let mut prev_fringe = None;
    for i in 0..=segs {
        let theta = angle_span * (i as f32 * inv_segs);
        let dir = u_start * theta.cos() + u_tangent * theta.sin();
        let ci = mesh.push_vertex(center + dir * geom.half_inner, geom.core_col);
        let fi = if geom.use_aa {
            Some(mesh.push_vertex(center + dir * geom.half_outer, geom.fringe_col))
        } else {
            None
        };

        if let Some(pc) = prev_core {
            mesh.push_tri_cw(c_idx, pc, ci);
            if let (Some(pf), Some(cf)) = (prev_fringe, fi) {
                mesh.push_quad_cw(pc, pf, cf, ci);
            }
        }
        prev_core = Some(ci);
        prev_fringe = fi;
    }
}

/// Emits a zero-length dot (`Square` or `Round`) centered at `center`.
fn emit_zero_length_dot(
    mesh: &mut StrokeMesh,
    center: Vec2,
    cap: LineCap,
    geom: &StrokeGeometry,
    options: &StrokeOptions,
) {
    match cap {
        LineCap::Butt => {}
        LineCap::Square => {
            let r_in = geom.half_inner;
            let r_out = geom.half_outer;
            if geom.is_thin_aa() {
                let c = mesh.push_vertex(center, geom.core_col);
                let o0 = mesh.push_vertex(center + Vec2::new(-r_out, -r_out), geom.fringe_col);
                let o1 = mesh.push_vertex(center + Vec2::new(r_out, -r_out), geom.fringe_col);
                let o2 = mesh.push_vertex(center + Vec2::new(r_out, r_out), geom.fringe_col);
                let o3 = mesh.push_vertex(center + Vec2::new(-r_out, r_out), geom.fringe_col);
                mesh.push_tri_cw(c, o0, o1);
                mesh.push_tri_cw(c, o1, o2);
                mesh.push_tri_cw(c, o2, o3);
                mesh.push_tri_cw(c, o3, o0);
            } else {
                let i0 = mesh.push_vertex(center + Vec2::new(-r_in, -r_in), geom.core_col);
                let i1 = mesh.push_vertex(center + Vec2::new(r_in, -r_in), geom.core_col);
                let i2 = mesh.push_vertex(center + Vec2::new(r_in, r_in), geom.core_col);
                let i3 = mesh.push_vertex(center + Vec2::new(-r_in, r_in), geom.core_col);
                mesh.push_quad_cw(i0, i1, i2, i3);
                if geom.use_aa {
                    let o0 = mesh.push_vertex(center + Vec2::new(-r_out, -r_out), geom.fringe_col);
                    let o1 = mesh.push_vertex(center + Vec2::new(r_out, -r_out), geom.fringe_col);
                    let o2 = mesh.push_vertex(center + Vec2::new(r_out, r_out), geom.fringe_col);
                    let o3 = mesh.push_vertex(center + Vec2::new(-r_out, r_out), geom.fringe_col);
                    mesh.push_quad_cw(i0, o0, o1, i1);
                    mesh.push_quad_cw(i1, o1, o2, i2);
                    mesh.push_quad_cw(i2, o2, o3, i3);
                    mesh.push_quad_cw(i3, o3, o0, i0);
                }
            }
            mesh.stats.caps_emitted += 1;
        }
        LineCap::Round => {
            emit_arc_sector(
                mesh,
                center,
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, 1.0),
                core::f32::consts::TAU,
                geom,
                options,
            );
            mesh.stats.caps_emitted += 1;
        }
    }
}

/// Emits an endpoint cap at `pos` extending outward along unit vector `out_dir`.
/// `normal` is perpendicular to `out_dir` (the segment's left-hand unit normal).
fn emit_cap(
    mesh: &mut StrokeMesh,
    pos: Vec2,
    out_dir: Vec2,
    normal: Vec2,
    cap: LineCap,
    geom: &StrokeGeometry,
    options: &StrokeOptions,
) {
    let r_in = geom.half_inner;
    let r_out = geom.half_outer;
    let fw = geom.fringe_width;

    match cap {
        LineCap::Butt => {
            if !geom.use_aa {
                return;
            }
            if geom.is_thin_aa() {
                let c = mesh.push_vertex(pos, geom.core_col);
                let lo = mesh.push_vertex(pos + normal * r_out, geom.fringe_col);
                let ro = mesh.push_vertex(pos - normal * r_out, geom.fringe_col);
                let lo_end = mesh.push_vertex(pos + normal * r_out + out_dir * fw, geom.fringe_col);
                let ro_end = mesh.push_vertex(pos - normal * r_out + out_dir * fw, geom.fringe_col);
                mesh.push_tri_cw(c, lo, lo_end);
                mesh.push_tri_cw(c, lo_end, ro_end);
                mesh.push_tri_cw(c, ro_end, ro);
            } else {
                let l_in = mesh.push_vertex(pos + normal * r_in, geom.core_col);
                let r_in_v = mesh.push_vertex(pos - normal * r_in, geom.core_col);
                let l_side = mesh.push_vertex(pos + normal * r_out, geom.fringe_col);
                let r_side = mesh.push_vertex(pos - normal * r_out, geom.fringe_col);
                let l_end = mesh.push_vertex(pos + normal * r_in + out_dir * fw, geom.fringe_col);
                let r_end = mesh.push_vertex(pos - normal * r_in + out_dir * fw, geom.fringe_col);
                mesh.push_quad_cw(l_in, l_end, r_end, r_in_v);
                mesh.push_tri_cw(l_in, l_side, l_end);
                mesh.push_tri_cw(r_in_v, r_end, r_side);
            }
            mesh.stats.caps_emitted += 1;
        }
        LineCap::Square => {
            if geom.is_thin_aa() {
                let c = mesh.push_vertex(pos, geom.core_col);
                let lo = mesh.push_vertex(pos + normal * r_out, geom.fringe_col);
                let ro = mesh.push_vertex(pos - normal * r_out, geom.fringe_col);
                let lo_end =
                    mesh.push_vertex(pos + normal * r_out + out_dir * r_out, geom.fringe_col);
                let ro_end =
                    mesh.push_vertex(pos - normal * r_out + out_dir * r_out, geom.fringe_col);
                mesh.push_tri_cw(c, lo, lo_end);
                mesh.push_tri_cw(c, lo_end, ro_end);
                mesh.push_tri_cw(c, ro_end, ro);
            } else {
                let l0 = mesh.push_vertex(pos + normal * r_in, geom.core_col);
                let r0 = mesh.push_vertex(pos - normal * r_in, geom.core_col);
                let pc = pos + out_dir * r_in;
                let l1 = mesh.push_vertex(pc + normal * r_in, geom.core_col);
                let r1 = mesh.push_vertex(pc - normal * r_in, geom.core_col);
                mesh.push_quad_cw(l0, l1, r1, r0);

                if geom.use_aa {
                    let lo0 = mesh.push_vertex(pos + normal * r_out, geom.fringe_col);
                    let ro0 = mesh.push_vertex(pos - normal * r_out, geom.fringe_col);
                    let pc_out = pos + out_dir * r_out;
                    let lo1 = mesh.push_vertex(pc_out + normal * r_out, geom.fringe_col);
                    let ro1 = mesh.push_vertex(pc_out - normal * r_out, geom.fringe_col);
                    mesh.push_quad_cw(l0, lo0, lo1, l1);
                    mesh.push_quad_cw(l1, lo1, ro1, r1);
                    mesh.push_quad_cw(r1, ro1, ro0, r0);
                }
            }
            mesh.stats.caps_emitted += 1;
        }
        LineCap::Round => {
            emit_arc_sector(mesh, pos, normal, out_dir, PI, geom, options);
            mesh.stats.caps_emitted += 1;
        }
    }
}

/// Emits the outer corner join geometry at vertex `v` connecting `e_prev` to `e_next`.
fn emit_outer_join(
    mesh: &mut StrokeMesh,
    v: Vec2,
    e_prev: &EdgeData,
    e_next: &EdgeData,
    info: &JoinInfo,
    geom: &StrokeGeometry,
    options: &StrokeOptions,
) {
    if !info.present {
        return;
    }

    if info.side == 0.0 && !info.reversal {
        return;
    }

    // Track statistics for every non-collinear corner.
    if info.clamped {
        mesh.stats.clamped_joins += 1;
    }
    if info.miter_fallback {
        mesh.stats.miter_fallbacks += 1;
    }

    match info.effective_join {
        LineJoin::Miter => {
            mesh.stats.miter_joins += 1;
            // For non-clamped miter corners, segments already share the exact
            // miter tip vertex. Only clamped miters need an explicit outer fill.
            if !info.clamped {
                return;
            }
            let outer_n1 = e_prev.normal * info.side;
            let outer_n2 = e_next.normal * info.side;
            let vc = mesh.push_vertex(v, geom.core_col);
            if geom.is_thin_aa() {
                let f1 = mesh.push_vertex(v + outer_n1 * geom.half_outer, geom.fringe_col);
                let ft = mesh.push_vertex(
                    v + info.miter_dir * (geom.half_outer * info.miter_ratio),
                    geom.fringe_col,
                );
                let f2 = mesh.push_vertex(v + outer_n2 * geom.half_outer, geom.fringe_col);
                mesh.push_tri_cw(vc, f1, ft);
                mesh.push_tri_cw(vc, ft, f2);
            } else {
                let p1 = mesh.push_vertex(v + outer_n1 * geom.half_inner, geom.core_col);
                let pt = mesh.push_vertex(
                    v + info.miter_dir * (geom.half_inner * info.miter_ratio),
                    geom.core_col,
                );
                let p2 = mesh.push_vertex(v + outer_n2 * geom.half_inner, geom.core_col);
                mesh.push_tri_cw(vc, p1, pt);
                mesh.push_tri_cw(vc, pt, p2);
                if geom.use_aa {
                    let f1 = mesh.push_vertex(v + outer_n1 * geom.half_outer, geom.fringe_col);
                    let ft = mesh.push_vertex(
                        v + info.miter_dir * (geom.half_outer * info.miter_ratio),
                        geom.fringe_col,
                    );
                    let f2 = mesh.push_vertex(v + outer_n2 * geom.half_outer, geom.fringe_col);
                    mesh.push_quad_cw(p1, f1, ft, pt);
                    mesh.push_quad_cw(pt, ft, f2, p2);
                }
            }
        }
        LineJoin::Bevel => {
            mesh.stats.bevel_joins += 1;
            if info.reversal {
                // Flat cap flush at the hairpin vertex so there is zero protrusion.
                if geom.use_aa {
                    emit_cap(mesh, v, e_prev.dir, e_prev.normal, LineCap::Butt, geom, options);
                }
                return;
            }
            let outer_n1 = e_prev.normal * info.side;
            let outer_n2 = e_next.normal * info.side;
            let vc = mesh.push_vertex(v, geom.core_col);

            if geom.is_thin_aa() {
                let f1 = mesh.push_vertex(v + outer_n1 * geom.half_outer, geom.fringe_col);
                let f2 = mesh.push_vertex(v + outer_n2 * geom.half_outer, geom.fringe_col);
                mesh.push_tri_cw(vc, f1, f2);
            } else {
                let p1_pos = v + outer_n1 * geom.half_inner;
                let p2_pos = v + outer_n2 * geom.half_inner;
                let p1 = mesh.push_vertex(p1_pos, geom.core_col);
                let p2 = mesh.push_vertex(p2_pos, geom.core_col);
                mesh.push_tri_cw(vc, p1, p2);

                if geom.use_aa {
                    let f1 = mesh.push_vertex(v + outer_n1 * geom.half_outer, geom.fringe_col);
                    let f2 = mesh.push_vertex(v + outer_n2 * geom.half_outer, geom.fringe_col);
                    let bevel_n = if let Some((bdir, _)) = normalize_with_len(p2_pos - p1_pos) {
                        // Outward unit normal pointing along the miter bisector.
                        let cand = left_normal(bdir);
                        if cand.dot(info.miter_dir) >= 0.0 {
                            cand
                        } else {
                            -cand
                        }
                    } else {
                        info.miter_dir
                    };
                    let bf1 = mesh.push_vertex(p1_pos + bevel_n * geom.fringe_width, geom.fringe_col);
                    let bf2 = mesh.push_vertex(p2_pos + bevel_n * geom.fringe_width, geom.fringe_col);
                    mesh.push_tri_cw(p1, f1, bf1);
                    mesh.push_quad_cw(p1, bf1, bf2, p2);
                    mesh.push_tri_cw(p2, bf2, f2);
                }
            }
        }
        LineJoin::Round => {
            mesh.stats.round_joins += 1;
            if info.reversal {
                emit_arc_sector(mesh, v, e_prev.normal, e_prev.dir, PI, geom, options);
                return;
            }
            let u0 = e_prev.normal * info.side;
            let u1 = e_next.normal * info.side;
            let dot = u0.dot(u1).clamp(-1.0, 1.0);
            let angle = dot.acos();
            let proj = u1 - u0 * dot;
            if let Some((tangent, _)) = normalize_with_len(proj) {
                emit_arc_sector(mesh, v, u0, tangent, angle, geom, options);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Segment Core + Fringe Builder (Non-Overlapping Decomposition)
// ---------------------------------------------------------------------------

/// Computes the left and right vertices at one end of segment `edge`, given
/// the adjacent `join` info.
///
/// `is_end` is `false` for `edge.p0` (start of segment) and `true` for
/// `edge.p1` (end of segment).
#[inline]
fn segment_end_offsets(
    edge: &EdgeData,
    join: &JoinInfo,
    radius: f32,
    is_end: bool,
    is_outer_fringe: bool,
) -> (Vec2, Vec2) {
    let p = if is_end { edge.p1 } else { edge.p0 };
    let n = edge.normal;
    let default_pair = (p + n * radius, p - n * radius);

    if !join.present || join.clamped || join.reversal || join.side == 0.0 || radius <= 0.0 {
        return default_pair;
    }

    let trim = if is_outer_fringe {
        join.t_trim_outer
    } else {
        join.t_trim_inner
    };
    let sign_along = if is_end { -1.0 } else { 1.0 };
    let inner_shift = edge.dir * (sign_along * trim);
    let outer_is_miter = join.effective_join == LineJoin::Miter;
    let outer_shift = if outer_is_miter { -inner_shift } else { Vec2::ZERO };

    if join.side > 0.0 {
        // Right turn: +n (left) is OUTER, -n (right) is INNER.
        let left = p + n * radius + outer_shift;
        let right = p - n * radius + inner_shift;
        (left, right)
    } else {
        // Left turn: +n (left) is INNER, -n (right) is OUTER.
        let left = p + n * radius + inner_shift;
        let right = p - n * radius + outer_shift;
        (left, right)
    }
}

/// Emits the solid core and AA fringe quads for every segment, followed by
/// non-miter outer joins and (for open paths) endpoint caps.
fn emit_stroked_edges(
    edges: &[EdgeData],
    joins: &[JoinInfo],
    closed: bool,
    cap: LineCap,
    geom: &StrokeGeometry,
    options: &StrokeOptions,
    mesh: &mut StrokeMesh,
) {
    let m = edges.len();
    if m == 0 {
        return;
    }

    for s in 0..m {
        let edge = &edges[s];
        let j_start = &joins[s];
        let j_end = &joins[if closed { (s + 1) % m } else { s + 1 }];

        if geom.is_thin_aa() {
            let (sl_out, sr_out) = segment_end_offsets(edge, j_start, geom.half_outer, false, true);
            let (el_out, er_out) = segment_end_offsets(edge, j_end, geom.half_outer, true, true);

            let v_sc = mesh.push_vertex(edge.p0, geom.core_col);
            let v_ec = mesh.push_vertex(edge.p1, geom.core_col);
            let v_sl = mesh.push_vertex(sl_out, geom.fringe_col);
            let v_el = mesh.push_vertex(el_out, geom.fringe_col);
            let v_sr = mesh.push_vertex(sr_out, geom.fringe_col);
            let v_er = mesh.push_vertex(er_out, geom.fringe_col);

            // Left fringe strip + right fringe strip sharing the centerline.
            mesh.push_quad_cw(v_sl, v_el, v_ec, v_sc);
            mesh.push_quad_cw(v_sc, v_ec, v_er, v_sr);
        } else {
            let (sl_in, sr_in) = segment_end_offsets(edge, j_start, geom.half_inner, false, false);
            let (el_in, er_in) = segment_end_offsets(edge, j_end, geom.half_inner, true, false);

            let v_sl_in = mesh.push_vertex(sl_in, geom.core_col);
            let v_el_in = mesh.push_vertex(el_in, geom.core_col);
            let v_er_in = mesh.push_vertex(er_in, geom.core_col);
            let v_sr_in = mesh.push_vertex(sr_in, geom.core_col);

            // Solid core quad.
            mesh.push_quad_cw(v_sl_in, v_el_in, v_er_in, v_sr_in);

            // Non-clamped non-miter corners pull the inner corner back along
            // the edge while leaving the outer corner flush at `v + outer_n * r`.
            // Fill the small inner wedge connecting `(p_inner, p_outer, v)` so
            // the segment meets the Bevel/Round join seamlessly with zero overlap.
            if j_start.present
                && !j_start.clamped
                && !j_start.reversal
                && j_start.side != 0.0
                && j_start.effective_join != LineJoin::Miter
            {
                let v_center = mesh.push_vertex(edge.p0, geom.core_col);
                if j_start.side > 0.0 {
                    mesh.push_tri_cw(v_sl_in, v_center, v_sr_in);
                } else {
                    mesh.push_tri_cw(v_sl_in, v_sr_in, v_center);
                }
            }
            if j_end.present
                && !j_end.clamped
                && !j_end.reversal
                && j_end.side != 0.0
                && j_end.effective_join != LineJoin::Miter
            {
                let v_center = mesh.push_vertex(edge.p1, geom.core_col);
                if j_end.side > 0.0 {
                    mesh.push_tri_cw(v_el_in, v_er_in, v_center);
                } else {
                    mesh.push_tri_cw(v_el_in, v_center, v_er_in);
                }
            }

            if geom.use_aa {
                let (sl_out, sr_out) =
                    segment_end_offsets(edge, j_start, geom.half_outer, false, true);
                let (el_out, er_out) =
                    segment_end_offsets(edge, j_end, geom.half_outer, true, true);

                let v_sl_out = mesh.push_vertex(sl_out, geom.fringe_col);
                let v_el_out = mesh.push_vertex(el_out, geom.fringe_col);
                let v_er_out = mesh.push_vertex(er_out, geom.fringe_col);
                let v_sr_out = mesh.push_vertex(sr_out, geom.fringe_col);

                mesh.push_quad_cw(v_sl_out, v_el_out, v_el_in, v_sl_in);
                mesh.push_quad_cw(v_sr_in, v_er_in, v_er_out, v_sr_out);
            }
        }
    }

    // Emit outer join geometry at every corner.
    let join_start = if closed { 0 } else { 1 };
    let join_end = if closed { m } else { m };
    for i in join_start..join_end {
        let e_prev = &edges[(i + m - 1) % m];
        let e_next = &edges[i];
        emit_outer_join(mesh, e_next.p0, e_prev, e_next, &joins[i], geom, options);
    }

    // Emit start and end caps for open paths.
    if !closed {
        let first = &edges[0];
        emit_cap(mesh, first.p0, -first.dir, first.normal, cap, geom, options);
        let last = &edges[m - 1];
        emit_cap(mesh, last.p1, last.dir, last.normal, cap, geom, options);
    }

    mesh.stats.segment_count += m;
}

/// Appends a single solid (open or closed) subpath into `scratch.mesh`.
fn append_solid_subpath(
    points: &[Vec2],
    closed: bool,
    cap: LineCap,
    geom: &StrokeGeometry,
    options: &StrokeOptions,
    scratch: &mut StrokeScratch,
    already_cleaned: bool,
) -> f32 {
    if !already_cleaned {
        clean_path_points(points, closed, options, &mut scratch.cleaned);
    }

    let cleaned_len = scratch.cleaned.len();
    if cleaned_len == 0 {
        return 0.0;
    }

    if cleaned_len == 1 {
        if options.preserve_zero_length_dots {
            emit_zero_length_dot(&mut scratch.mesh, scratch.cleaned[0], cap, geom, options);
            scratch.mesh.stats.dash_subpaths += 1;
        }
        return 0.0;
    }

    let total_len = build_edge_data(&scratch.cleaned, closed, &mut scratch.edges);
    if scratch.edges.is_empty() {
        return 0.0;
    }

    compute_joins(
        &scratch.edges,
        closed,
        geom,
        options,
        &mut scratch.joins,
    );
    emit_stroked_edges(
        &scratch.edges,
        &scratch.joins,
        closed,
        cap,
        geom,
        options,
        &mut scratch.mesh,
    );
    scratch.mesh.stats.dash_subpaths += 1;
    total_len
}

// ---------------------------------------------------------------------------
// Dashed Path Decomposition
// ---------------------------------------------------------------------------

/// Splits the cleaned path in `scratch.cleaned` into dashed open subpaths and
/// strokes each active run into `scratch.mesh`.
fn append_dashed_path(
    closed: bool,
    dash: &DashPattern,
    geom: &StrokeGeometry,
    options: &StrokeOptions,
    scratch: &mut StrokeScratch,
) {
    let cleaned_len = scratch.cleaned.len();
    if cleaned_len == 0 {
        return;
    }
    let dash_cap = options.effective_dash_cap();

    if cleaned_len == 1 {
        if options.preserve_zero_length_dots {
            emit_zero_length_dot(&mut scratch.mesh, scratch.cleaned[0], dash_cap, geom, options);
            scratch.mesh.stats.dash_subpaths += 1;
        }
        return;
    }

    let period = dash.normalize_into(&mut scratch.dash_cycle);
    if period <= 0.0 {
        // Empty or all-zero pattern degrades cleanly to a solid stroke.
        let total_len = build_edge_data(&scratch.cleaned, closed, &mut scratch.edges);
        if !scratch.edges.is_empty() {
            compute_joins(&scratch.edges, closed, geom, options, &mut scratch.joins);
            emit_stroked_edges(
                &scratch.edges,
                &scratch.joins,
                closed,
                options.line_cap,
                geom,
                options,
                &mut scratch.mesh,
            );
            scratch.mesh.stats.total_length += total_len;
            scratch.mesh.stats.dash_subpaths += 1;
        }
        return;
    }

    let total_len = build_edge_data(&scratch.cleaned, closed, &mut scratch.edges);
    scratch.mesh.stats.total_length += total_len;
    if scratch.edges.is_empty() {
        return;
    }

    let cycle_len = scratch.dash_cycle.len();
    let offset = if dash.offset.is_finite() {
        dash.offset
    } else {
        0.0
    };
    let (mut is_on, mut interval_idx, mut remaining) =
        eval_cycle_phase(&scratch.dash_cycle, period, offset);

    // Move edges out locally so we can freely reuse scratch.edges while
    // stroking each emitted dash subpath.
    let path_edges = core::mem::take(&mut scratch.edges);
    let dash_cycle = core::mem::take(&mut scratch.dash_cycle);
    scratch.subpath.clear();
    scratch.first_closed_run.clear();

    let starts_on = is_on;
    let mut is_first_run = true;
    let mut emitted_runs = 0usize;
    let max_runs = options.max_dash_segments.max(1);

    let flush_run = |run: &mut Vec<Vec2>,
                     emitted: &mut usize,
                     scratch: &mut StrokeScratch| {
        if run.is_empty() || *emitted >= max_runs {
            run.clear();
            return;
        }
        if run.len() == 1 {
            if options.preserve_zero_length_dots && dash_cap.is_extended() {
                emit_zero_length_dot(&mut scratch.mesh, run[0], dash_cap, geom, options);
                scratch.mesh.stats.dash_subpaths += 1;
                *emitted += 1;
            }
            run.clear();
            return;
        }
        let _ = build_edge_data(run, false, &mut scratch.edges);
        if !scratch.edges.is_empty() {
            compute_joins(&scratch.edges, false, geom, options, &mut scratch.joins);
            emit_stroked_edges(
                &scratch.edges,
                &scratch.joins,
                false,
                dash_cap,
                geom,
                options,
                &mut scratch.mesh,
            );
            scratch.mesh.stats.dash_subpaths += 1;
            *emitted += 1;
        }
        run.clear();
    };

    'outer: for edge in &path_edges {
        let mut dist = 0.0_f32;
        while dist < edge.len - DASH_EPS {
            if remaining <= DASH_EPS {
                if is_on && !scratch.subpath.is_empty() {
                    if closed && is_first_run && starts_on {
                        // Hold the initial ON run so it can merge with a trailing
                        // ON run across the closing seam.
                        core::mem::swap(&mut scratch.first_closed_run, &mut scratch.subpath);
                        scratch.subpath.clear();
                    } else {
                        let mut run = core::mem::take(&mut scratch.subpath);
                        flush_run(&mut run, &mut emitted_runs, scratch);
                        scratch.subpath = run;
                        if emitted_runs >= max_runs {
                            break 'outer;
                        }
                    }
                    is_first_run = false;
                }

                // Advance to the next strictly positive interval (handling
                // zero-length dot intervals like `[0.0, 8.0]`).
                let mut steps = 0usize;
                loop {
                    interval_idx = (interval_idx + 1) % cycle_len;
                    is_on = interval_idx % 2 == 0;
                    remaining = dash_cycle[interval_idx];
                    steps += 1;
                    if remaining > DASH_EPS {
                        break;
                    }
                    if is_on && options.preserve_zero_length_dots && dash_cap.is_extended() {
                        let p = lerp_vec2(edge.p0, edge.p1, (dist / edge.len).clamp(0.0, 1.0));
                        emit_zero_length_dot(&mut scratch.mesh, p, dash_cap, geom, options);
                        scratch.mesh.stats.dash_subpaths += 1;
                        emitted_runs += 1;
                        if emitted_runs >= max_runs {
                            break 'outer;
                        }
                    }
                    if steps > cycle_len {
                        break 'outer;
                    }
                }
                continue;
            }

            let step = remaining.min(edge.len - dist);
            let t0 = (dist / edge.len).clamp(0.0, 1.0);
            let t1 = ((dist + step) / edge.len).clamp(0.0, 1.0);
            let p0 = lerp_vec2(edge.p0, edge.p1, t0);
            let p1 = lerp_vec2(edge.p0, edge.p1, t1);

            if is_on {
                if scratch.subpath.is_empty() {
                    scratch.subpath.push(p0);
                } else {
                    let prev = *scratch.subpath.last().unwrap();
                    if (p0 - prev).length_sqr() > MIN_LEN_SQ {
                        scratch.subpath.push(p0);
                    }
                }
                let prev = *scratch.subpath.last().unwrap();
                if (p1 - prev).length_sqr() > MIN_LEN_SQ {
                    scratch.subpath.push(p1);
                }
            }

            dist += step;
            remaining -= step;
        }
    }

    // Handle trailing ON run (and closed-loop seam merging).
    if closed && !scratch.first_closed_run.is_empty() {
        if is_on && !scratch.subpath.is_empty() {
            // Check whether the trailing run ended right on the start vertex.
            let tail_end = *scratch.subpath.last().unwrap();
            let head_start = scratch.first_closed_run[0];
            if (tail_end - head_start).length_sqr() <= options.dedup_epsilon.max(1e-3).powi(2) {
                let mut merged = core::mem::take(&mut scratch.subpath);
                for &p in &scratch.first_closed_run[1..] {
                    merged.push(p);
                }
                scratch.first_closed_run.clear();
                // Check if the entire closed loop stayed ON with no gaps.
                let full_loop = merged.len() >= 3
                    && (*merged.last().unwrap() - merged[0]).length_sqr()
                        <= options.dedup_epsilon.max(1e-3).powi(2);
                if full_loop {
                    merged.pop();
                    let _ = build_edge_data(&merged, true, &mut scratch.edges);
                    if !scratch.edges.is_empty() {
                        compute_joins(&scratch.edges, true, geom, options, &mut scratch.joins);
                        emit_stroked_edges(
                            &scratch.edges,
                            &scratch.joins,
                            true,
                            dash_cap,
                            geom,
                            options,
                            &mut scratch.mesh,
                        );
                        scratch.mesh.stats.dash_subpaths += 1;
                    }
                } else {
                    flush_run(&mut merged, &mut emitted_runs, scratch);
                }
                scratch.subpath = merged;
            } else {
                let mut first = core::mem::take(&mut scratch.first_closed_run);
                flush_run(&mut first, &mut emitted_runs, scratch);
                let mut tail = core::mem::take(&mut scratch.subpath);
                flush_run(&mut tail, &mut emitted_runs, scratch);
                scratch.first_closed_run = first;
                scratch.subpath = tail;
            }
        } else {
            let mut first = core::mem::take(&mut scratch.first_closed_run);
            flush_run(&mut first, &mut emitted_runs, scratch);
            scratch.first_closed_run = first;
        }
    } else if !scratch.subpath.is_empty() {
        let mut tail = core::mem::take(&mut scratch.subpath);
        flush_run(&mut tail, &mut emitted_runs, scratch);
        scratch.subpath = tail;
    }

    // Restore reusable buffers so capacity is retained.
    scratch.edges = path_edges;
    scratch.dash_cycle = dash_cycle;
}

// ---------------------------------------------------------------------------
// Public Standalone Mesh Builders
// ---------------------------------------------------------------------------

/// Builds an open polyline stroke mesh into `scratch.mesh` and returns its stats.
pub fn build_polyline_mesh(
    points: &[Vec2],
    col: u32,
    options: &StrokeOptions,
    scratch: &mut StrokeScratch,
) -> StrokeStats {
    build_polyline_mesh_with_fringe(points, col, options, DEFAULT_FRINGE_SCALE, scratch)
}

/// Builds a closed-loop stroke mesh into `scratch.mesh` and returns its stats.
pub fn build_closed_loop_mesh(
    points: &[Vec2],
    col: u32,
    options: &StrokeOptions,
    scratch: &mut StrokeScratch,
) -> StrokeStats {
    build_closed_loop_mesh_with_fringe(points, col, options, DEFAULT_FRINGE_SCALE, scratch)
}

/// Builds a dashed open polyline stroke mesh into `scratch.mesh`.
pub fn build_dashed_polyline_mesh(
    points: &[Vec2],
    col: u32,
    dash: &DashPattern,
    options: &StrokeOptions,
    scratch: &mut StrokeScratch,
) -> StrokeStats {
    build_dashed_mesh_with_fringe(points, false, col, dash, options, DEFAULT_FRINGE_SCALE, scratch)
}

/// Builds a dashed closed-loop stroke mesh into `scratch.mesh`.
pub fn build_dashed_closed_loop_mesh(
    points: &[Vec2],
    col: u32,
    dash: &DashPattern,
    options: &StrokeOptions,
    scratch: &mut StrokeScratch,
) -> StrokeStats {
    build_dashed_mesh_with_fringe(points, true, col, dash, options, DEFAULT_FRINGE_SCALE, scratch)
}

fn build_polyline_mesh_with_fringe(
    points: &[Vec2],
    col: u32,
    options: &StrokeOptions,
    fallback_fringe: f32,
    scratch: &mut StrokeScratch,
) -> StrokeStats {
    scratch.mesh.clear();
    scratch.mesh.stats.input_points = points.len();
    let opts = options.sanitized();
    let Some(geom) = StrokeGeometry::from_options(&opts, col, fallback_fringe) else {
        return scratch.mesh.stats;
    };
    clean_path_points(points, false, &opts, &mut scratch.cleaned);
    scratch.mesh.stats.cleaned_points = scratch.cleaned.len();
    let total_len = append_solid_subpath(&[], false, opts.line_cap, &geom, &opts, scratch, true);
    scratch.mesh.stats.total_length = total_len;
    scratch.mesh.finalize_stats();
    scratch.mesh.stats
}

fn build_closed_loop_mesh_with_fringe(
    points: &[Vec2],
    col: u32,
    options: &StrokeOptions,
    fallback_fringe: f32,
    scratch: &mut StrokeScratch,
) -> StrokeStats {
    scratch.mesh.clear();
    scratch.mesh.stats.input_points = points.len();
    let opts = options.sanitized();
    let Some(geom) = StrokeGeometry::from_options(&opts, col, fallback_fringe) else {
        return scratch.mesh.stats;
    };
    clean_path_points(points, true, &opts, &mut scratch.cleaned);
    scratch.mesh.stats.cleaned_points = scratch.cleaned.len();
    let total_len = append_solid_subpath(&[], true, LineCap::Butt, &geom, &opts, scratch, true);
    scratch.mesh.stats.total_length = total_len;
    scratch.mesh.finalize_stats();
    scratch.mesh.stats
}

fn build_dashed_mesh_with_fringe(
    points: &[Vec2],
    closed: bool,
    col: u32,
    dash: &DashPattern,
    options: &StrokeOptions,
    fallback_fringe: f32,
    scratch: &mut StrokeScratch,
) -> StrokeStats {
    scratch.mesh.clear();
    scratch.mesh.stats.input_points = points.len();
    let opts = options.sanitized();
    let Some(geom) = StrokeGeometry::from_options(&opts, col, fallback_fringe) else {
        return scratch.mesh.stats;
    };
    clean_path_points(points, closed, &opts, &mut scratch.cleaned);
    scratch.mesh.stats.cleaned_points = scratch.cleaned.len();
    append_dashed_path(closed, dash, &geom, &opts, scratch);
    scratch.mesh.finalize_stats();
    scratch.mesh.stats
}

// ---------------------------------------------------------------------------
// Public DrawList Free Functions
// ---------------------------------------------------------------------------

/// Strokes an open polyline directly into `draw_list`.
pub fn stroke_polyline(draw_list: &mut DrawList, points: &[Vec2], col: u32, options: &StrokeOptions) {
    let _ = stroke_polyline_with_stats(draw_list, points, col, options);
}

/// Strokes an open polyline into `draw_list` and returns diagnostic [`StrokeStats`].
pub fn stroke_polyline_with_stats(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    options: &StrokeOptions,
) -> StrokeStats {
    let mut scratch = StrokeScratch::new();
    stroke_polyline_scratch(draw_list, points, col, options, &mut scratch)
}

/// Strokes an open polyline into `draw_list` reusing caller-owned `scratch` buffers.
pub fn stroke_polyline_scratch(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    options: &StrokeOptions,
    scratch: &mut StrokeScratch,
) -> StrokeStats {
    let stats = build_polyline_mesh_with_fringe(points, col, options, draw_list.fringe_scale, scratch);
    scratch.mesh.write_to_draw_list(draw_list);
    stats
}

/// Strokes a dashed open polyline directly into `draw_list`.
pub fn stroke_dashed_polyline(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    dash: &DashPattern,
    options: &StrokeOptions,
) {
    let _ = stroke_dashed_polyline_with_stats(draw_list, points, col, dash, options);
}

/// Strokes a dashed open polyline into `draw_list` and returns diagnostic [`StrokeStats`].
pub fn stroke_dashed_polyline_with_stats(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    dash: &DashPattern,
    options: &StrokeOptions,
) -> StrokeStats {
    let mut scratch = StrokeScratch::new();
    stroke_dashed_polyline_scratch(draw_list, points, col, dash, options, &mut scratch)
}

/// Strokes a dashed open polyline into `draw_list` reusing caller-owned `scratch` buffers.
pub fn stroke_dashed_polyline_scratch(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    dash: &DashPattern,
    options: &StrokeOptions,
    scratch: &mut StrokeScratch,
) -> StrokeStats {
    let stats = build_dashed_mesh_with_fringe(
        points,
        false,
        col,
        dash,
        options,
        draw_list.fringe_scale,
        scratch,
    );
    scratch.mesh.write_to_draw_list(draw_list);
    stats
}

/// Strokes a closed loop directly into `draw_list`.
pub fn stroke_closed_loop(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    options: &StrokeOptions,
) {
    let _ = stroke_closed_loop_with_stats(draw_list, points, col, options);
}

/// Strokes a closed loop into `draw_list` and returns diagnostic [`StrokeStats`].
pub fn stroke_closed_loop_with_stats(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    options: &StrokeOptions,
) -> StrokeStats {
    let mut scratch = StrokeScratch::new();
    stroke_closed_loop_scratch(draw_list, points, col, options, &mut scratch)
}

/// Strokes a closed loop into `draw_list` reusing caller-owned `scratch` buffers.
pub fn stroke_closed_loop_scratch(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    options: &StrokeOptions,
    scratch: &mut StrokeScratch,
) -> StrokeStats {
    let stats =
        build_closed_loop_mesh_with_fringe(points, col, options, draw_list.fringe_scale, scratch);
    scratch.mesh.write_to_draw_list(draw_list);
    stats
}

/// Strokes a dashed closed loop directly into `draw_list`.
pub fn stroke_dashed_closed_loop(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    dash: &DashPattern,
    options: &StrokeOptions,
) {
    let _ = stroke_dashed_closed_loop_with_stats(draw_list, points, col, dash, options);
}

/// Strokes a dashed closed loop into `draw_list` and returns diagnostic [`StrokeStats`].
pub fn stroke_dashed_closed_loop_with_stats(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    dash: &DashPattern,
    options: &StrokeOptions,
) -> StrokeStats {
    let mut scratch = StrokeScratch::new();
    stroke_dashed_closed_loop_scratch(draw_list, points, col, dash, options, &mut scratch)
}

/// Strokes a dashed closed loop into `draw_list` reusing caller-owned `scratch` buffers.
pub fn stroke_dashed_closed_loop_scratch(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    dash: &DashPattern,
    options: &StrokeOptions,
    scratch: &mut StrokeScratch,
) -> StrokeStats {
    let stats = build_dashed_mesh_with_fringe(
        points,
        true,
        col,
        dash,
        options,
        draw_list.fringe_scale,
        scratch,
    );
    scratch.mesh.write_to_draw_list(draw_list);
    stats
}

// ---------------------------------------------------------------------------
// DrawList Convenience Methods
// ---------------------------------------------------------------------------

impl DrawList {
    /// Strokes an open polyline using [`StrokeOptions`].
    #[inline]
    pub fn stroke_polyline(&mut self, points: &[Vec2], col: u32, options: &StrokeOptions) {
        stroke_polyline(self, points, col, options);
    }

    /// Strokes a dashed open polyline using [`DashPattern`] and [`StrokeOptions`].
    #[inline]
    pub fn stroke_dashed_polyline(
        &mut self,
        points: &[Vec2],
        col: u32,
        dash: &DashPattern,
        options: &StrokeOptions,
    ) {
        stroke_dashed_polyline(self, points, col, dash, options);
    }

    /// Strokes a closed polygon loop using [`StrokeOptions`].
    #[inline]
    pub fn stroke_closed_loop(&mut self, points: &[Vec2], col: u32, options: &StrokeOptions) {
        stroke_closed_loop(self, points, col, options);
    }

    /// Strokes a dashed closed polygon loop using [`DashPattern`] and [`StrokeOptions`].
    #[inline]
    pub fn stroke_dashed_closed_loop(
        &mut self,
        points: &[Vec2],
        col: u32,
        dash: &DashPattern,
        options: &StrokeOptions,
    ) {
        stroke_dashed_closed_loop(self, points, col, dash, options);
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{IM_COL32_WHITE, im_col32, im_col32_a};

    const EPS: f32 = 1e-3;

    fn assert_approx(actual: f32, expected: f32, tol: f32) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (diff={}, tol={tol})",
            (actual - expected).abs()
        );
    }

    fn assert_rect_approx(actual: Rect, expected: Rect, tol: f32) {
        assert_approx(actual.min.x, expected.min.x, tol);
        assert_approx(actual.min.y, expected.min.y, tol);
        assert_approx(actual.max.x, expected.max.x, tol);
        assert_approx(actual.max.y, expected.max.y, tol);
    }

    fn assert_draw_list_valid(dl: &DrawList) {
        assert_eq!(dl.idx_buffer.len() % 3, 0);
        let mut total_elems = 0_u32;
        for cmd in &dl.cmd_buffer {
            total_elems += cmd.elem_count;
            let start = cmd.idx_offset as usize;
            let end = start + cmd.elem_count as usize;
            assert!(end <= dl.idx_buffer.len());
            for &idx in &dl.idx_buffer[start..end] {
                let abs = (cmd.vtx_offset + idx) as usize;
                assert!(abs < dl.vtx_buffer.len(), "index {abs} out of range");
                let p = dl.vtx_buffer[abs].pos;
                assert!(p[0].is_finite() && p[1].is_finite());
            }
        }
        assert_eq!(total_elems as usize, dl.idx_buffer.len());
    }

    fn draw_list_winding_ok(dl: &DrawList, eps: f32) -> bool {
        for tri in dl.idx_buffer.chunks_exact(3) {
            let a = dl.vtx_buffer[tri[0] as usize].pos;
            let b = dl.vtx_buffer[tri[1] as usize].pos;
            let c = dl.vtx_buffer[tri[2] as usize].pos;
            let area2 = signed_area_2(Vec2::from(a), Vec2::from(b), Vec2::from(c));
            if area2 < -eps {
                return false;
            }
        }
        true
    }

    #[test]
    fn options_and_enums_defaults_and_sanitization() {
        assert!(!LineCap::Butt.is_extended());
        assert!(LineCap::Square.is_extended());
        assert!(LineCap::Round.is_extended());
        assert_eq!(LineCap::Butt.extension_for_thickness(10.0), 0.0);
        assert_eq!(LineCap::Square.extension_for_thickness(10.0), 5.0);
        assert_eq!(LineCap::Round.extension_for_thickness(10.0), 5.0);
        assert_eq!(LineCap::Round.extension_for_thickness(-3.0), 0.0);

        assert!(LineJoin::Miter.uses_miter_limit());
        assert!(!LineJoin::Bevel.uses_miter_limit());
        assert!(!LineJoin::Round.uses_miter_limit());

        let dirty = StrokeOptions {
            thickness: f32::NAN,
            miter_limit: 0.2,
            fringe_scale: Some(-2.0),
            round_arc_max_error: -1.0,
            round_min_segments: 0,
            round_max_segments: 0,
            dedup_epsilon: f32::INFINITY,
            collinear_epsilon: 2.0,
            max_dash_segments: 0,
            ..StrokeOptions::default()
        };
        let clean = dirty.sanitized();
        assert_eq!(clean.thickness, 0.0);
        assert_eq!(clean.miter_limit, 1.0);
        assert_eq!(clean.fringe_scale, Some(0.0));
        assert_eq!(clean.round_arc_max_error, DEFAULT_ROUND_MAX_ERROR);
        assert_eq!(clean.round_min_segments, 1);
        assert_eq!(clean.round_max_segments, 1);
        assert_eq!(clean.dedup_epsilon, DEFAULT_DEDUP_EPSILON);
        assert!(clean.collinear_epsilon <= 0.5);
        assert_eq!(clean.max_dash_segments, 1);

        let built = StrokeOptions::new(6.0)
            .with_cap(LineCap::Round)
            .with_join(LineJoin::Bevel)
            .with_miter_limit(3.0)
            .with_aa(false)
            .with_dash_cap(LineCap::Square)
            .with_round_segment_bounds(4, 16);
        assert_eq!(built.thickness, 6.0);
        assert_eq!(built.line_cap, LineCap::Round);
        assert_eq!(built.effective_dash_cap(), LineCap::Square);
        assert_eq!(built.line_join, LineJoin::Bevel);
        assert_eq!(built.round_min_segments, 4);
        assert_eq!(built.round_max_segments, 16);
    }

    #[test]
    fn dash_pattern_normalization_and_phase() {
        assert!(DashPattern::solid().is_solid());
        assert_eq!(DashPattern::solid().period(), 0.0);
        assert!(DashPattern::new(vec![0.0, -5.0, f32::NAN]).is_solid());

        // Odd-length pattern doubles per SVG/Canvas2D spec.
        let odd = DashPattern::new(vec![10.0, 4.0, 2.0]);
        let san = odd.sanitized();
        assert_eq!(san.intervals, vec![10.0, 4.0, 2.0, 10.0, 4.0, 2.0]);
        assert_approx(odd.period(), 32.0, EPS);

        // Positive and negative offset wrapping.
        let p = DashPattern::dashed(10.0, 5.0).with_offset(12.0);
        assert_eq!(p.eval_phase(0.0), Some((false, 1, 3.0)));
        assert_eq!(p.eval_phase(3.0), Some((true, 0, 10.0)));

        let neg = DashPattern::dashed(10.0, 5.0).with_offset(-5.0);
        assert_eq!(neg.eval_phase(0.0), Some((false, 1, 5.0)));

        let big = DashPattern::dashed(10.0, 5.0).with_offset(150.0);
        assert_eq!(big.eval_phase(0.0), Some((true, 0, 10.0)));
    }

    #[test]
    fn segment_caps_bounds_area_and_winding() {
        let pts = [Vec2::new(10.0, 20.0), Vec2::new(110.0, 20.0)];
        let thickness = 10.0;
        let r = thickness * 0.5;
        let mut scratch = StrokeScratch::new();

        // Butt cap (non-AA)
        let opts_butt = StrokeOptions::new(thickness).with_cap(LineCap::Butt).with_aa(false);
        let stats_butt = build_polyline_mesh(&pts, IM_COL32_WHITE, &opts_butt, &mut scratch);
        assert!(scratch.mesh.all_indices_valid());
        assert!(scratch.mesh.all_vertices_finite());
        assert!(scratch.mesh.has_cw_winding(1e-4));
        assert_eq!(stats_butt.caps_emitted, 0);
        assert_rect_approx(
            stats_butt.bounds.unwrap(),
            Rect::from_coords(10.0, 20.0 - r, 110.0, 20.0 + r),
            EPS,
        );
        assert_approx(scratch.mesh.signed_area(), 100.0 * thickness, 1e-2);
        assert_eq!(scratch.mesh.zero_alpha_vertex_count(), 0);

        // Square cap (non-AA)
        let opts_sq = StrokeOptions::new(thickness).with_cap(LineCap::Square).with_aa(false);
        let stats_sq = build_polyline_mesh(&pts, IM_COL32_WHITE, &opts_sq, &mut scratch);
        assert!(scratch.mesh.has_cw_winding(1e-4));
        assert_eq!(stats_sq.caps_emitted, 2);
        assert_rect_approx(
            stats_sq.bounds.unwrap(),
            Rect::from_coords(10.0 - r, 20.0 - r, 110.0 + r, 20.0 + r),
            EPS,
        );
        assert_approx(scratch.mesh.signed_area(), 110.0 * thickness, 1e-2);

        // Round cap (non-AA)
        let opts_rd = StrokeOptions::new(thickness)
            .with_cap(LineCap::Round)
            .with_aa(false)
            .with_round_error(0.05)
            .with_round_segment_bounds(16, 128);
        let stats_rd = build_polyline_mesh(&pts, IM_COL32_WHITE, &opts_rd, &mut scratch);
        assert!(scratch.mesh.has_cw_winding(1e-4));
        assert_eq!(stats_rd.caps_emitted, 2);
        assert_rect_approx(
            stats_rd.bounds.unwrap(),
            Rect::from_coords(10.0 - r, 20.0 - r, 110.0 + r, 20.0 + r),
            0.05,
        );
        let expected_round_area = 100.0 * thickness + PI * r * r;
        assert_approx(scratch.mesh.signed_area(), expected_round_area, 1.5);
    }

    #[test]
    fn right_angle_joins_exact_area_and_winding() {
        let thickness = 20.0;
        let r = thickness * 0.5;
        let l1 = 100.0;
        let l2 = 80.0;

        // Test both right turn (CW) and left turn (CCW).
        let right_turn = [
            Vec2::new(0.0, 0.0),
            Vec2::new(l1, 0.0),
            Vec2::new(l1, l2),
        ];
        let left_turn = [
            Vec2::new(0.0, 0.0),
            Vec2::new(l1, 0.0),
            Vec2::new(l1, -l2),
        ];
        let mut scratch = StrokeScratch::new();

        for pts in [&right_turn, &left_turn] {
            // Miter
            let opts_m = StrokeOptions::new(thickness).with_join(LineJoin::Miter).with_aa(false);
            let sm = build_polyline_mesh(pts, IM_COL32_WHITE, &opts_m, &mut scratch);
            assert!(scratch.mesh.has_cw_winding(1e-3));
            assert_eq!(sm.miter_joins, 1);
            assert_eq!(sm.miter_fallbacks, 0);
            assert_approx(scratch.mesh.signed_area(), 2.0 * r * (l1 + l2), 0.1);

            // Bevel
            let opts_b = StrokeOptions::new(thickness).with_join(LineJoin::Bevel).with_aa(false);
            let sb = build_polyline_mesh(pts, IM_COL32_WHITE, &opts_b, &mut scratch);
            assert!(scratch.mesh.has_cw_winding(1e-3));
            assert_eq!(sb.bevel_joins, 1);
            assert_approx(
                scratch.mesh.signed_area(),
                2.0 * r * (l1 + l2) - 0.5 * r * r,
                0.1,
            );

            // Round
            let opts_r = StrokeOptions::new(thickness)
                .with_join(LineJoin::Round)
                .with_aa(false)
                .with_round_error(0.02)
                .with_round_segment_bounds(16, 128);
            let sr = build_polyline_mesh(pts, IM_COL32_WHITE, &opts_r, &mut scratch);
            assert!(scratch.mesh.has_cw_winding(1e-3));
            assert_eq!(sr.round_joins, 1);
            let expected = 2.0 * r * (l1 + l2) - (1.0 - PI * 0.25) * r * r;
            assert_approx(scratch.mesh.signed_area(), expected, 1.0);
        }
    }

    #[test]
    fn miter_limit_exact_threshold_and_fallback() {
        // 90-degree corner has miter_ratio = sqrt(2) ≈ 1.41421356.
        let pts = [
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 100.0),
        ];
        let mut scratch = StrokeScratch::new();

        let opts_keep = StrokeOptions::new(10.0)
            .with_join(LineJoin::Miter)
            .with_miter_limit(1.42)
            .with_aa(false);
        let sk = build_polyline_mesh(&pts, IM_COL32_WHITE, &opts_keep, &mut scratch);
        assert_eq!(sk.miter_joins, 1);
        assert_eq!(sk.miter_fallbacks, 0);
        assert_eq!(sk.bevel_joins, 0);
        assert_approx(sk.bounds.unwrap().max.x, 105.0, EPS);
        assert_approx(sk.bounds.unwrap().min.y, -5.0, EPS);

        let opts_fall = StrokeOptions::new(10.0)
            .with_join(LineJoin::Miter)
            .with_miter_limit(1.41)
            .with_aa(false);
        let sf = build_polyline_mesh(&pts, IM_COL32_WHITE, &opts_fall, &mut scratch);
        assert_eq!(sf.miter_joins, 0);
        assert_eq!(sf.miter_fallbacks, 1);
        assert_eq!(sf.bevel_joins, 1);
        assert!(scratch.mesh.has_cw_winding(1e-3));

        // Acute spike: interior angle ~11.4 deg -> miter_ratio ~10.0 > default 4.0.
        let spike = [
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(2.0, 20.0),
        ];
        let opts_spike = StrokeOptions::new(10.0).with_join(LineJoin::Miter).with_aa(true);
        let ss = build_polyline_mesh(&spike, IM_COL32_WHITE, &opts_spike, &mut scratch);
        assert_eq!(ss.miter_fallbacks, 1);
        assert!(scratch.mesh.all_vertices_finite());
        assert!(scratch.mesh.has_cw_winding(1e-3));
        // Outer corner must not spike past vertex + moderate thickness margin.
        assert!(ss.bounds.unwrap().max.x < 115.0);
    }

    #[test]
    fn reversal_hairpin_all_joins() {
        let pts = [
            Vec2::new(0.0, 0.0),
            Vec2::new(80.0, 0.0),
            Vec2::new(0.0, 0.0),
        ];
        let mut scratch = StrokeScratch::new();

        // Miter falls back cleanly on 180-degree reversal.
        let sm = build_polyline_mesh(
            &pts,
            IM_COL32_WHITE,
            &StrokeOptions::new(8.0).with_join(LineJoin::Miter).with_aa(true),
            &mut scratch,
        );
        assert_eq!(sm.miter_fallbacks, 1);
        assert_eq!(sm.clamped_joins, 1);
        assert!(scratch.mesh.all_vertices_finite());
        assert!(scratch.mesh.has_cw_winding(1e-3));

        // Round reversal emits semicircular cap past x=80.
        let sr = build_polyline_mesh(
            &pts,
            IM_COL32_WHITE,
            &StrokeOptions::new(8.0).with_join(LineJoin::Round).with_aa(false),
            &mut scratch,
        );
        assert_eq!(sr.round_joins, 1);
        assert!(sr.bounds.unwrap().max.x > 83.5);
        assert!(scratch.mesh.has_cw_winding(1e-3));
    }

    #[test]
    fn aa_fringe_expansion_thick_and_thin() {
        let pts = [Vec2::new(0.0, 50.0), Vec2::new(100.0, 50.0)];
        let mut scratch = StrokeScratch::new();

        // Thick AA stroke: thickness=10, fringe=1 -> half_inner=4.5, half_outer=5.5.
        let thick_opts = StrokeOptions::new(10.0)
            .with_cap(LineCap::Butt)
            .with_aa(true)
            .with_fringe_scale(1.0);
        let st = build_polyline_mesh(&pts, IM_COL32_WHITE, &thick_opts, &mut scratch);
        assert!(scratch.mesh.has_cw_winding(1e-3));
        assert!(scratch.mesh.zero_alpha_vertex_count() > 0);
        assert!(scratch.mesh.fringe_triangle_count() > 0);
        assert_rect_approx(
            st.bounds.unwrap(),
            Rect::from_coords(-1.0, 44.5, 101.0, 55.5),
            EPS,
        );
        // Core solid area matches 100 * (10 - 1) = 900.
        assert_approx(scratch.mesh.opaque_core_area(), 900.0, 1e-1);

        // Thin AA stroke: thickness=0.5, fringe=1.0 -> alpha scaled to ~128, half_outer=1.0.
        let thin_opts = StrokeOptions::new(0.5)
            .with_cap(LineCap::Butt)
            .with_aa(true)
            .with_fringe_scale(1.0);
        let sn = build_polyline_mesh(&pts, im_col32(255, 128, 64, 255), &thin_opts, &mut scratch);
        assert!(scratch.mesh.has_cw_winding(1e-3));
        assert_rect_approx(
            sn.bounds.unwrap(),
            Rect::from_coords(-1.0, 49.0, 101.0, 51.0),
            EPS,
        );
        let max_alpha = scratch
            .mesh
            .vertices
            .iter()
            .map(|v| im_col32_a(v.col))
            .max()
            .unwrap();
        assert!((126..=129).contains(&max_alpha), "expected ~128, got {max_alpha}");
        assert!(scratch.mesh.zero_alpha_vertex_count() > 0);
    }

    #[test]
    fn closed_loop_and_short_segment_clamping() {
        let square = [
            Vec2::new(10.0, 10.0),
            Vec2::new(110.0, 10.0),
            Vec2::new(110.0, 110.0),
            Vec2::new(10.0, 110.0),
        ];
        let mut scratch = StrokeScratch::new();
        let opts = StrokeOptions::new(10.0)
            .with_join(LineJoin::Miter)
            .with_aa(false);
        let stats = build_closed_loop_mesh(&square, IM_COL32_WHITE, &opts, &mut scratch);
        assert_eq!(stats.caps_emitted, 0);
        assert_eq!(stats.segment_count, 4);
        assert_eq!(stats.miter_joins, 4);
        assert!(scratch.mesh.has_cw_winding(1e-3));
        assert_rect_approx(
            stats.bounds.unwrap(),
            Rect::from_coords(5.0, 5.0, 115.0, 115.0),
            EPS,
        );
        // Area of square frame = 110^2 - 90^2 = 12100 - 8100 = 4000.
        assert_approx(scratch.mesh.signed_area(), 4000.0, 0.5);

        // Tiny closed square whose side < thickness triggers safe trim clamping.
        let tiny = [
            Vec2::new(0.0, 0.0),
            Vec2::new(4.0, 0.0),
            Vec2::new(4.0, 4.0),
            Vec2::new(0.0, 4.0),
        ];
        let st = build_closed_loop_mesh(&tiny, IM_COL32_WHITE, &opts, &mut scratch);
        assert!(st.clamped_joins > 0);
        assert!(scratch.mesh.all_indices_valid());
        assert!(scratch.mesh.all_vertices_finite());
        assert!(scratch.mesh.has_cw_winding(1e-3));

        // Duplicate closing vertex matches non-duplicated closed loop.
        let dup = [
            square[0],
            square[1],
            square[2],
            square[3],
            square[0],
        ];
        let sd = build_closed_loop_mesh(&dup, IM_COL32_WHITE, &opts, &mut scratch);
        assert_eq!(sd.cleaned_points, 4);
        assert_eq!(sd.segment_count, 4);
    }

    #[test]
    fn dashed_polyline_and_closed_seam_merge() {
        let mut scratch = StrokeScratch::new();
        let opts = StrokeOptions::new(6.0)
            .with_cap(LineCap::Butt)
            .with_join(LineJoin::Miter)
            .with_aa(false);

        // 100px line with [20, 10] -> [0..20], [30..50], [60..80], [90..100] => 4 dashes.
        let line = [Vec2::new(0.0, 0.0), Vec2::new(100.0, 0.0)];
        let dash = DashPattern::dashed(20.0, 10.0);
        let sd = build_dashed_polyline_mesh(&line, IM_COL32_WHITE, &dash, &opts, &mut scratch);
        assert_eq!(sd.dash_subpaths, 4);
        assert!(scratch.mesh.has_cw_winding(1e-3));
        assert_approx(scratch.mesh.signed_area(), 70.0 * 6.0, 0.1);

        // Dash bending around a 90-degree corner preserves the Miter join.
        let corner = [
            Vec2::new(0.0, 0.0),
            Vec2::new(30.0, 0.0),
            Vec2::new(30.0, 30.0),
        ];
        let sc = build_dashed_polyline_mesh(
            &corner,
            IM_COL32_WHITE,
            &DashPattern::dashed(50.0, 10.0),
            &opts,
            &mut scratch,
        );
        assert_eq!(sc.dash_subpaths, 1);
        assert_eq!(sc.miter_joins, 1);

        // Solid fallback on empty dash pattern.
        let ss = build_dashed_polyline_mesh(
            &corner,
            IM_COL32_WHITE,
            &DashPattern::solid(),
            &opts,
            &mut scratch,
        );
        assert_eq!(ss.dash_subpaths, 1);
        assert_eq!(ss.miter_joins, 1);

        // Closed square perimeter = 400. Offset into last dash merges across seam.
        let sq = [
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(0.0, 100.0),
        ];
        let seam_dash = DashPattern::dashed(80.0, 20.0).with_offset(40.0);
        let s_seam =
            build_dashed_closed_loop_mesh(&sq, IM_COL32_WHITE, &seam_dash, &opts, &mut scratch);
        // 4 cycles around perimeter, seam joins the final 40px + initial 40px into 1 dash.
        assert_eq!(s_seam.dash_subpaths, 4);
        assert!(scratch.mesh.has_cw_winding(1e-3));

        // Safety cap prevents unbounded dash emission.
        let capped = StrokeOptions::new(2.0).with_max_dash_segments(5).with_aa(false);
        let tiny_dash = DashPattern::dashed(1.0, 1.0);
        let s_cap = build_dashed_polyline_mesh(&line, IM_COL32_WHITE, &tiny_dash, &capped, &mut scratch);
        assert_eq!(s_cap.dash_subpaths, 5);
    }

    #[test]
    fn degenerate_inputs_and_draw_list_integration() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let mut stroker = PathStroker::new(StrokeOptions::new(4.0).with_cap(LineCap::Round));

        // Empty and fully transparent inputs emit nothing.
        assert_eq!(stroker.stroke_polyline(&mut dl, &[], IM_COL32_WHITE).vertex_count, 0);
        assert_eq!(
            stroker
                .stroke_polyline(&mut dl, &[Vec2::ZERO, Vec2::new(10.0, 0.0)], 0x00FF_FFFF)
                .vertex_count,
            0
        );

        // NaN / duplicate filtering + zero-length dot with Round cap.
        let dot_pts = [
            Vec2::new(f32::NAN, 0.0),
            Vec2::new(25.0, 25.0),
            Vec2::new(25.0, 25.0),
        ];
        let sdot = stroker.stroke_polyline(&mut dl, &dot_pts, IM_COL32_WHITE);
        assert_eq!(sdot.cleaned_points, 1);
        assert_eq!(sdot.caps_emitted, 1);
        assert!(sdot.vertex_count > 0);

        // Existing geometry prior to stroking keeps vertex base index accurate.
        dl.add_rect_filled(Vec2::new(0.0, 0.0), Vec2::new(5.0, 5.0), IM_COL32_WHITE);
        let pre_idx = dl.idx_buffer.len();
        dl.stroke_polyline(
            &[Vec2::new(10.0, 10.0), Vec2::new(50.0, 10.0), Vec2::new(50.0, 40.0)],
            IM_COL32_WHITE,
            &StrokeOptions::new(6.0).with_join(LineJoin::Round).with_cap(LineCap::Square),
        );
        dl.stroke_dashed_polyline(
            &[Vec2::new(0.0, 80.0), Vec2::new(120.0, 80.0)],
            im_col32(255, 200, 50, 220),
            &DashPattern::dash_dot(16.0, 6.0, 4.0),
            &StrokeOptions::new(3.0).with_dash_cap(LineCap::Round),
        );
        dl.stroke_closed_loop(
            &[
                Vec2::new(20.0, 120.0),
                Vec2::new(80.0, 120.0),
                Vec2::new(50.0, 170.0),
            ],
            IM_COL32_WHITE,
            &StrokeOptions::new(5.0).with_join(LineJoin::Bevel),
        );
        dl.stroke_dashed_closed_loop(
            &[
                Vec2::new(120.0, 120.0),
                Vec2::new(180.0, 120.0),
                Vec2::new(180.0, 180.0),
                Vec2::new(120.0, 180.0),
            ],
            IM_COL32_WHITE,
            &DashPattern::dashed(15.0, 8.0),
            &StrokeOptions::new(3.0).with_join(LineJoin::Miter),
        );
        assert!(dl.idx_buffer.len() > pre_idx);
        assert_draw_list_valid(&dl);
        assert!(draw_list_winding_ok(&dl, 1e-3));

        // Verify scratch buffer capacity reuse across repeated frames.
        let mut scratch = StrokeScratch::new();
        let poly = [
            Vec2::new(0.0, 0.0),
            Vec2::new(40.0, 0.0),
            Vec2::new(40.0, 40.0),
            Vec2::new(80.0, 40.0),
        ];
        let opts = StrokeOptions::new(4.0).with_join(LineJoin::Round);
        let _ = build_polyline_mesh(&poly, IM_COL32_WHITE, &opts, &mut scratch);
        let v_cap = scratch.mesh.vertices.capacity();
        let i_cap = scratch.mesh.indices.capacity();
        let _ = build_polyline_mesh(&poly, IM_COL32_WHITE, &opts, &mut scratch);
        assert_eq!(scratch.mesh.vertices.capacity(), v_cap);
        assert_eq!(scratch.mesh.indices.capacity(), i_cap);
    }
}
