// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Fast circle LUT arc emission, elliptical arcs, and rounded polygon chamfer helpers.
//!
//! Pure safe Rust 1:1 port of Dear ImGui's `ImDrawListSharedData` arc lookup table,
//! `ImDrawList::PathArcToFast` / `_PathArcToFastEx`, `ImDrawList::PathEllipticalArcTo`,
//! `ImDrawList::AddEllipse` / `AddEllipseFilled`, plus reusable polygon fillet/chamfer
//! builders that operate without heap allocations after buffer warmup.

use core::f32::consts::{PI, TAU};
use std::sync::OnceLock;

use crate::draw::DrawList;
use crate::types::{DrawFlags, IM_COL32_A_MASK, Vec2};

// ---------------------------------------------------------------------------
// Constants matching Dear ImGui's ImDrawListSharedData configuration
// ---------------------------------------------------------------------------

/// Number of precomputed unit-circle samples (`IM_DRAWLIST_ARCFAST_TABLE_SIZE`).
/// Must be a multiple of 4 so quadrant boundaries land on exact table entries.
pub const ARCFAST_TABLE_SIZE: usize = 48;

/// Maximum sample index wrap modulus (`IM_DRAWLIST_ARCFAST_SAMPLE_MAX`).
pub const ARCFAST_SAMPLE_MAX: usize = ARCFAST_TABLE_SIZE;

/// Minimum automatic circle tessellation segment count (`IM_DRAWLIST_CIRCLE_AUTO_SEGMENT_MIN`).
pub const CIRCLE_AUTO_SEGMENT_MIN: usize = 4;

/// Maximum automatic circle tessellation segment count (`IM_DRAWLIST_CIRCLE_AUTO_SEGMENT_MAX`).
pub const CIRCLE_AUTO_SEGMENT_MAX: usize = 512;

/// Number of integer-radius entries cached in [`ArcFastTable::circle_segment_counts`].
pub const CIRCLE_SEGMENT_COUNTS_LEN: usize = 64;

/// Default maximum radial tessellation error in pixels (`ImGuiStyle::CircleTessellationMaxError`).
pub const DEFAULT_CIRCLE_TESSELLATION_MAX_ERROR: f32 = 0.30;

const GEOM_EPS: f32 = 1e-5;

// ---------------------------------------------------------------------------
// Circle tessellation helpers (IM_DRAWLIST_CIRCLE_AUTO_SEGMENT_*)
// ---------------------------------------------------------------------------

/// Computes the automatic segment count for a circle of `radius` and `max_error`
/// (`IM_DRAWLIST_CIRCLE_AUTO_SEGMENT_CALC`).
///
/// The result is rounded up to an even integer and clamped to
/// `[CIRCLE_AUTO_SEGMENT_MIN, CIRCLE_AUTO_SEGMENT_MAX]`.
#[inline]
pub fn calc_circle_auto_segment_count(radius: f32, max_error: f32) -> usize {
    if !radius.is_finite() || radius <= 0.0 {
        return CIRCLE_AUTO_SEGMENT_MIN;
    }
    let err = if max_error.is_finite() && max_error > 0.0 {
        max_error.min(radius)
    } else {
        return CIRCLE_AUTO_SEGMENT_MAX;
    };
    let ratio = (1.0 - err / radius).clamp(-1.0, 1.0);
    let denom = ratio.acos();
    if denom <= 0.0 || !denom.is_finite() {
        return CIRCLE_AUTO_SEGMENT_MAX;
    }
    let raw = (PI / denom).ceil() as usize;
    // IM_ROUNDUP_TO_EVEN(raw)
    let even = (raw.saturating_add(1) / 2) * 2;
    even.clamp(CIRCLE_AUTO_SEGMENT_MIN, CIRCLE_AUTO_SEGMENT_MAX)
}

/// Computes the maximum radius representable by `num_segments` within `max_error`
/// (`IM_DRAWLIST_CIRCLE_AUTO_SEGMENT_CALC_R`).
#[inline]
pub fn calc_circle_auto_segment_radius(num_segments: usize, max_error: f32) -> f32 {
    let n = (num_segments as f32).max(PI);
    let denom = 1.0 - (PI / n).cos();
    if denom <= 0.0 {
        f32::INFINITY
    } else {
        max_error / denom
    }
}

/// Computes the chord approximation error metric for `num_segments` and `radius`
/// (`IM_DRAWLIST_CIRCLE_AUTO_SEGMENT_CALC_ERROR`).
#[inline]
pub fn calc_circle_auto_segment_error(num_segments: usize, radius: f32) -> f32 {
    let n = (num_segments as f32).max(PI);
    (1.0 - (PI / n).cos()) / radius
}

/// Computes an appropriate segment count for a partial circular arc spanning `angle_span` radians.
#[inline]
fn calc_arc_segment_count_for_span(radius: f32, angle_span: f32, max_error: f32) -> usize {
    let full = calc_circle_auto_segment_count(radius, max_error) as f32;
    let span = angle_span.abs().clamp(0.0, TAU);
    ((full * (span / TAU)).ceil() as usize).max(1)
}

// ---------------------------------------------------------------------------
// Precomputed fast circle LUT (ImDrawListSharedData::ArcFastVtx)
// ---------------------------------------------------------------------------

/// Precomputed unit-circle sample lookup table and cached auto-segment counts,
/// matching Dear ImGui's `ImDrawListSharedData` arc tables.
#[derive(Clone, Debug)]
pub struct ArcFastTable {
    /// Unit-circle vertices `(cos(a), sin(a))` sampled uniformly across `[0, 2*PI)`.
    pub vtx: [Vec2; ARCFAST_TABLE_SIZE],
    /// Cached automatic segment counts indexed by `ceil(radius)` for `0..64`.
    pub circle_segment_counts: [u16; CIRCLE_SEGMENT_COUNTS_LEN],
    /// Current tessellation max error used to populate `circle_segment_counts`.
    pub circle_segment_max_error: f32,
    /// Maximum radius for which [`Self::vtx`] stays within `circle_segment_max_error`.
    pub arc_fast_radius_cutoff: f32,
}

impl Default for ArcFastTable {
    fn default() -> Self {
        Self::new(DEFAULT_CIRCLE_TESSELLATION_MAX_ERROR)
    }
}

impl ArcFastTable {
    /// Builds a new LUT with the given circle tessellation maximum error.
    pub fn new(max_error: f32) -> Self {
        let mut vtx = [Vec2::ZERO; ARCFAST_TABLE_SIZE];
        let inv_size = TAU / ARCFAST_TABLE_SIZE as f32;
        for (i, slot) in vtx.iter_mut().enumerate() {
            let a = i as f32 * inv_size;
            *slot = Vec2::new(a.cos(), a.sin());
        }
        let mut table = Self {
            vtx,
            circle_segment_counts: [0; CIRCLE_SEGMENT_COUNTS_LEN],
            circle_segment_max_error: -1.0,
            arc_fast_radius_cutoff: 0.0,
        };
        table.set_circle_tessellation_max_error(max_error);
        table
    }

    /// Recomputes `circle_segment_counts` and `arc_fast_radius_cutoff` for `max_error`
    /// (`ImDrawListSharedData::SetCircleTessellationMaxError`).
    pub fn set_circle_tessellation_max_error(&mut self, max_error: f32) {
        if self.circle_segment_max_error == max_error {
            return;
        }
        self.circle_segment_max_error = max_error;
        for (i, slot) in self.circle_segment_counts.iter_mut().enumerate() {
            *slot = if i > 0 {
                calc_circle_auto_segment_count(i as f32, max_error) as u16
            } else {
                ARCFAST_SAMPLE_MAX as u16
            };
        }
        self.arc_fast_radius_cutoff = calc_circle_auto_segment_radius(ARCFAST_SAMPLE_MAX, max_error);
    }

    /// Returns the automatic circle segment count using cached values when possible
    /// (`ImDrawList::_CalcCircleAutoSegmentCount`).
    #[inline]
    pub fn calc_circle_auto_segment_count(&self, radius: f32) -> usize {
        if !radius.is_finite() || radius < 0.0 {
            return CIRCLE_AUTO_SEGMENT_MIN;
        }
        let radius_idx = (radius + 0.999_999) as usize;
        if radius_idx < CIRCLE_SEGMENT_COUNTS_LEN {
            self.circle_segment_counts[radius_idx] as usize
        } else {
            calc_circle_auto_segment_count(radius, self.circle_segment_max_error)
        }
    }

    /// Returns the shared process-wide default table initialized lazily via `OnceLock`.
    #[inline]
    pub fn default_shared() -> &'static Self {
        static DEFAULT_TABLE: OnceLock<ArcFastTable> = OnceLock::new();
        DEFAULT_TABLE.get_or_init(ArcFastTable::default)
    }
}

// ---------------------------------------------------------------------------
// Fast arc path API (PathArcToFast / _PathArcToFastEx)
// ---------------------------------------------------------------------------

fn emit_arc_fast(
    table: &ArcFastTable,
    center: Vec2,
    radius: f32,
    a_min_sample: i32,
    a_max_sample: i32,
    mut a_step: i32,
    mut emit: impl FnMut(Vec2),
) -> usize {
    if !radius.is_finite() || radius < 0.5 {
        emit(center);
        return 1;
    }

    // Calculate arc auto segment step size when unspecified.
    if a_step <= 0 {
        let segs = table.calc_circle_auto_segment_count(radius) as i32;
        a_step = (ARCFAST_SAMPLE_MAX as i32) / segs.max(1);
    }

    // Clamp step size so no segment exceeds one quarter of the circle.
    a_step = a_step.clamp(1, (ARCFAST_TABLE_SIZE / 4) as i32);

    let a_min = a_min_sample as i64;
    let a_max = a_max_sample as i64;
    let sample_range = (a_max - a_min).abs();
    let a_next_step = a_step as i64;
    let mut step = a_step as i64;

    let mut extra_max_sample = false;
    let mut estimated_samples = (sample_range + 1) as usize;
    if step > 1 {
        estimated_samples = (sample_range / step + 1) as usize;
        let overstep = sample_range % step;
        if overstep > 0 {
            extra_max_sample = true;
            estimated_samples += 1;
            // Distribute the first step evenly to avoid one long and one tiny segment.
            if sample_range > 0 {
                step -= (step - overstep) / 2;
            }
        }
    }

    let table_max = ARCFAST_SAMPLE_MAX as i64;
    let mut sample_index = a_min.rem_euclid(table_max);
    let mut emitted = 0usize;

    if a_max >= a_min {
        let mut a = a_min;
        while a <= a_max {
            if sample_index >= table_max {
                sample_index -= table_max;
            }
            let s = table.vtx[sample_index as usize];
            emit(Vec2::new(center.x + s.x * radius, center.y + s.y * radius));
            emitted += 1;
            a += step;
            sample_index += step;
            step = a_next_step;
        }
    } else {
        let mut a = a_min;
        while a >= a_max {
            if sample_index < 0 {
                sample_index += table_max;
            }
            let s = table.vtx[sample_index as usize];
            emit(Vec2::new(center.x + s.x * radius, center.y + s.y * radius));
            emitted += 1;
            a -= step;
            sample_index -= step;
            step = a_next_step;
        }
    }

    if extra_max_sample {
        let normalized_max = a_max.rem_euclid(table_max) as usize;
        let s = table.vtx[normalized_max];
        emit(Vec2::new(center.x + s.x * radius, center.y + s.y * radius));
        emitted += 1;
    }

    debug_assert_eq!(emitted, estimated_samples);
    emitted
}

/// Appends precomputed unit-circle arc vertices into `out` without allocating after warmup.
pub fn arc_fast_to_buf(
    out: &mut Vec<Vec2>,
    table: &ArcFastTable,
    center: Vec2,
    radius: f32,
    a_min_sample: i32,
    a_max_sample: i32,
    a_step: i32,
) {
    if radius.is_finite() && radius >= 0.5 {
        let range = (a_max_sample as i64 - a_min_sample as i64).unsigned_abs() as usize;
        out.reserve(range.min(ARCFAST_SAMPLE_MAX * 2) + 2);
    }
    emit_arc_fast(
        table,
        center,
        radius,
        a_min_sample,
        a_max_sample,
        a_step,
        |pt| out.push(pt),
    );
}

/// Appends a fast arc using clock-face 12-division indices (`ImDrawList::PathArcToFast`).
#[inline]
pub fn path_arc_to_fast(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: f32,
    a_min_of_12: i32,
    a_max_of_12: i32,
) {
    let scale = (ARCFAST_SAMPLE_MAX / 12) as i32;
    path_arc_to_fast_ex(
        draw_list,
        center,
        radius,
        a_min_of_12 * scale,
        a_max_of_12 * scale,
        0,
    );
}

/// Appends a fast arc using full LUT sample indices and optional step size
/// (`ImDrawList::_PathArcToFastEx`).
#[inline]
pub fn path_arc_to_fast_ex(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: f32,
    a_min_sample: i32,
    a_max_sample: i32,
    a_step: i32,
) {
    path_arc_to_fast_ex_with_table(
        draw_list,
        ArcFastTable::default_shared(),
        center,
        radius,
        a_min_sample,
        a_max_sample,
        a_step,
    );
}

/// Appends a fast arc using a caller-supplied [`ArcFastTable`].
#[inline]
pub fn path_arc_to_fast_ex_with_table(
    draw_list: &mut DrawList,
    table: &ArcFastTable,
    center: Vec2,
    radius: f32,
    a_min_sample: i32,
    a_max_sample: i32,
    a_step: i32,
) {
    emit_arc_fast(
        table,
        center,
        radius,
        a_min_sample,
        a_max_sample,
        a_step,
        |pt| draw_list.path_line_to(pt),
    );
}

/// Draws a 1px circle outline using the precomputed fast LUT.
#[inline]
pub fn add_circle_fast(draw_list: &mut DrawList, center: Vec2, radius: f32, col: u32) {
    add_circle_fast_ex(draw_list, center, radius, col, 1.0);
}

/// Draws a circle outline using the precomputed fast LUT.
pub fn add_circle_fast_ex(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: f32,
    col: u32,
    thickness: f32,
) {
    if (col & IM_COL32_A_MASK) == 0 || !radius.is_finite() || radius < 0.5 {
        return;
    }
    let table = ArcFastTable::default_shared();
    let segs = table.calc_circle_auto_segment_count(radius);
    let step = ((ARCFAST_SAMPLE_MAX / segs.max(1)) as i32).clamp(1, (ARCFAST_TABLE_SIZE / 4) as i32);
    let a_max = ARCFAST_SAMPLE_MAX as i32 - step;
    path_arc_to_fast_ex_with_table(draw_list, table, center, radius - 0.5, 0, a_max, step);
    draw_list.path_stroke(col, DrawFlags::CLOSED, thickness);
}

/// Draws a filled circle using the precomputed fast LUT.
pub fn add_circle_filled_fast(draw_list: &mut DrawList, center: Vec2, radius: f32, col: u32) {
    if (col & IM_COL32_A_MASK) == 0 || !radius.is_finite() || radius < 0.5 {
        return;
    }
    let table = ArcFastTable::default_shared();
    let segs = table.calc_circle_auto_segment_count(radius);
    let step = ((ARCFAST_SAMPLE_MAX / segs.max(1)) as i32).clamp(1, (ARCFAST_TABLE_SIZE / 4) as i32);
    let a_max = ARCFAST_SAMPLE_MAX as i32 - step;
    path_arc_to_fast_ex_with_table(draw_list, table, center, radius, 0, a_max, step);
    draw_list.path_fill_convex(col);
}

// ---------------------------------------------------------------------------
// Elliptical arc API (PathEllipticalArcTo / AddEllipse / AddEllipseFilled)
// ---------------------------------------------------------------------------

fn emit_elliptical_arc(
    center: Vec2,
    radius: Vec2,
    rot: f32,
    a_min: f32,
    a_max: f32,
    num_segments: usize,
    mut emit: impl FnMut(Vec2),
) {
    if !radius.x.is_finite() || !radius.y.is_finite() || !rot.is_finite() {
        return;
    }
    let max_r = radius.x.abs().max(radius.y.abs());
    if max_r < 0.001 {
        emit(center);
        return;
    }

    let segs = if num_segments == 0 {
        ArcFastTable::default_shared().calc_circle_auto_segment_count(max_r)
    } else {
        num_segments
    };

    let cos_rot = rot.cos();
    let sin_rot = rot.sin();
    let inv_segs = 1.0 / segs as f32;
    let span = a_max - a_min;

    for i in 0..=segs {
        let a = a_min + (i as f32 * inv_segs) * span;
        let rx = a.cos() * radius.x;
        let ry = a.sin() * radius.y;
        emit(Vec2::new(
            center.x + rx * cos_rot - ry * sin_rot,
            center.y + rx * sin_rot + ry * cos_rot,
        ));
    }
}

/// Appends rotated elliptical arc vertices into `out` without allocating after warmup.
#[allow(clippy::too_many_arguments)]
pub fn elliptical_arc_to_buf(
    out: &mut Vec<Vec2>,
    center: Vec2,
    radius: Vec2,
    rot: f32,
    a_min: f32,
    a_max: f32,
    num_segments: usize,
) {
    if num_segments > 0 {
        out.reserve(num_segments + 1);
    }
    emit_elliptical_arc(center, radius, rot, a_min, a_max, num_segments, |pt| {
        out.push(pt);
    });
}

/// Appends a rotated elliptical arc with automatic segment count
/// (`ImDrawList::PathEllipticalArcTo` with default `num_segments = 0`).
#[inline]
pub fn path_elliptical_arc_to(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: Vec2,
    rot: f32,
    a_min: f32,
    a_max: f32,
) {
    path_elliptical_arc_to_ex(draw_list, center, radius, rot, a_min, a_max, 0);
}

/// Appends a rotated elliptical arc with explicit segment count
/// (`ImDrawList::PathEllipticalArcTo`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn path_elliptical_arc_to_ex(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: Vec2,
    rot: f32,
    a_min: f32,
    a_max: f32,
    num_segments: usize,
) {
    emit_elliptical_arc(center, radius, rot, a_min, a_max, num_segments, |pt| {
        draw_list.path_line_to(pt);
    });
}

/// Draws an unrotated 1px ellipse outline (`ImDrawList::AddEllipse` with defaults).
#[inline]
pub fn add_ellipse(draw_list: &mut DrawList, center: Vec2, radius: Vec2, col: u32) {
    add_ellipse_ex(draw_list, center, radius, col, 0.0, 0, 1.0);
}

/// Draws a rotated ellipse outline (`ImDrawList::AddEllipse`).
#[allow(clippy::too_many_arguments)]
pub fn add_ellipse_ex(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: Vec2,
    col: u32,
    rot: f32,
    num_segments: usize,
    thickness: f32,
) {
    if (col & IM_COL32_A_MASK) == 0 || radius.x < 0.5 || radius.y < 0.5 {
        return;
    }
    let segs = if num_segments == 0 {
        ArcFastTable::default_shared().calc_circle_auto_segment_count(radius.x.max(radius.y))
    } else {
        num_segments.max(3)
    };
    let a_max = TAU * ((segs - 1) as f32 / segs as f32);
    path_elliptical_arc_to_ex(draw_list, center, radius, rot, 0.0, a_max, segs - 1);
    draw_list.path_stroke(col, DrawFlags::CLOSED, thickness);
}

/// Draws an unrotated filled ellipse (`ImDrawList::AddEllipseFilled` with defaults).
#[inline]
pub fn add_ellipse_filled(draw_list: &mut DrawList, center: Vec2, radius: Vec2, col: u32) {
    add_ellipse_filled_ex(draw_list, center, radius, col, 0.0, 0);
}

/// Draws a rotated filled ellipse (`ImDrawList::AddEllipseFilled`).
pub fn add_ellipse_filled_ex(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: Vec2,
    col: u32,
    rot: f32,
    num_segments: usize,
) {
    if (col & IM_COL32_A_MASK) == 0 || radius.x < 0.5 || radius.y < 0.5 {
        return;
    }
    let segs = if num_segments == 0 {
        ArcFastTable::default_shared().calc_circle_auto_segment_count(radius.x.max(radius.y))
    } else {
        num_segments.max(3)
    };
    let a_max = TAU * ((segs - 1) as f32 / segs as f32);
    path_elliptical_arc_to_ex(draw_list, center, radius, rot, 0.0, a_max, segs - 1);
    draw_list.path_fill_convex(col);
}

// ---------------------------------------------------------------------------
// Rounded polygon chamfer / fillet helpers
// ---------------------------------------------------------------------------

/// Corner join style used when rounding or chamfering polygon vertices.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChamferStyle {
    /// Keep the original sharp corner vertex unchanged.
    Miter,
    /// Replace each corner with a single straight bevel edge connecting its tangent points.
    Bevel,
    /// Replace each corner with a circular fillet arc (`segments == 0` selects auto count).
    Arc { segments: usize },
}

impl Default for ChamferStyle {
    #[inline]
    fn default() -> Self {
        Self::Arc { segments: 0 }
    }
}

/// Computed geometric description of a single filleted/chamfered polygon corner.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChamferCorner {
    /// Tangent point along the incoming edge `(p_curr -> p_prev)`.
    pub tangent_start: Vec2,
    /// Tangent point along the outgoing edge `(p_curr -> p_next)`.
    pub tangent_end: Vec2,
    /// Center of the inscribed fillet circle.
    pub arc_center: Vec2,
    /// Radius actually achieved after clamping to adjacent edge limits.
    pub effective_radius: f32,
    /// Polar angle of `tangent_start` relative to `arc_center` (radians).
    pub start_angle: f32,
    /// Signed shortest angular sweep from `start_angle` to `tangent_end` (radians).
    pub sweep_angle: f32,
    /// Distance from `p_curr` to each tangent point along the adjacent edges.
    pub tangent_dist: f32,
}

/// Computes raw (unclamped) tangent distance for a fillet circle of `radius` at corner
/// `(p_prev, p_curr, p_next)`. Returns `None` for degenerate, straight, or hairpin corners.
#[inline]
fn raw_chamfer_tangent_dist(p_prev: Vec2, p_curr: Vec2, p_next: Vec2, radius: f32) -> Option<f32> {
    if !radius.is_finite() || radius <= 0.0 {
        return None;
    }
    let d_in = p_prev - p_curr;
    let d_out = p_next - p_curr;
    let len_in = d_in.length();
    let len_out = d_out.length();
    if len_in <= GEOM_EPS || len_out <= GEOM_EPS {
        return None;
    }
    let u_in = d_in / len_in;
    let u_out = d_out / len_out;
    let cos_theta = u_in.dot(u_out).clamp(-1.0, 1.0);
    // Skip straight (180°) and hairpin (0°) corners where a fillet arc is ill-conditioned.
    if cos_theta <= -1.0 + GEOM_EPS || cos_theta >= 1.0 - GEOM_EPS {
        return None;
    }
    let half_angle = 0.5 * cos_theta.acos();
    let tan_half = half_angle.tan();
    if tan_half <= GEOM_EPS || !tan_half.is_finite() {
        return None;
    }
    Some(radius / tan_half)
}

/// Computes the fillet/chamfer geometry for corner `(p_prev, p_curr, p_next)` given
/// desired `radius` and maximum tangent lengths along the incoming and outgoing edges.
///
/// Works identically for convex and concave corners and for both clockwise and
/// counter-clockwise polygon winding.
pub fn compute_chamfer_corner(
    p_prev: Vec2,
    p_curr: Vec2,
    p_next: Vec2,
    radius: f32,
    max_tangent_in: f32,
    max_tangent_out: f32,
) -> Option<ChamferCorner> {
    if !radius.is_finite() || radius <= 0.0 {
        return None;
    }
    let d_in = p_prev - p_curr;
    let d_out = p_next - p_curr;
    let len_in = d_in.length();
    let len_out = d_out.length();
    if len_in <= GEOM_EPS || len_out <= GEOM_EPS {
        return None;
    }
    let u_in = d_in / len_in;
    let u_out = d_out / len_out;
    let cos_theta = u_in.dot(u_out).clamp(-1.0, 1.0);
    if cos_theta <= -1.0 + GEOM_EPS || cos_theta >= 1.0 - GEOM_EPS {
        return None;
    }

    let half_angle = 0.5 * cos_theta.acos();
    let tan_half = half_angle.tan();
    let sin_half = half_angle.sin();
    if tan_half <= GEOM_EPS || sin_half <= GEOM_EPS {
        return None;
    }

    let max_t = max_tangent_in.min(max_tangent_out).min(len_in).min(len_out);
    if max_t <= GEOM_EPS {
        return None;
    }

    let tangent_dist = (radius / tan_half).min(max_t);
    let effective_radius = tangent_dist * tan_half;
    if effective_radius <= GEOM_EPS {
        return None;
    }

    let tangent_start = p_curr + u_in * tangent_dist;
    let tangent_end = p_curr + u_out * tangent_dist;

    let bisector = (u_in + u_out).normalized_or_zero();
    if bisector.length_sqr() <= GEOM_EPS {
        return None;
    }
    let arc_center = p_curr + bisector * (effective_radius / sin_half);

    let start_angle = (tangent_start.y - arc_center.y).atan2(tangent_start.x - arc_center.x);
    let end_angle = (tangent_end.y - arc_center.y).atan2(tangent_end.x - arc_center.x);
    let mut sweep_angle = end_angle - start_angle;
    if sweep_angle > PI {
        sweep_angle -= TAU;
    } else if sweep_angle <= -PI {
        sweep_angle += TAU;
    }

    Some(ChamferCorner {
        tangent_start,
        tangent_end,
        arc_center,
        effective_radius,
        start_angle,
        sweep_angle,
        tangent_dist,
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_chamfer_corner(
    p_prev: Vec2,
    p_curr: Vec2,
    p_next: Vec2,
    radius: f32,
    max_tangent_in: f32,
    max_tangent_out: f32,
    style: ChamferStyle,
    mut emit: impl FnMut(Vec2),
) {
    if matches!(style, ChamferStyle::Miter) {
        emit(p_curr);
        return;
    }

    let Some(corner) =
        compute_chamfer_corner(p_prev, p_curr, p_next, radius, max_tangent_in, max_tangent_out)
    else {
        emit(p_curr);
        return;
    };

    match style {
        ChamferStyle::Miter => emit(p_curr),
        ChamferStyle::Bevel => {
            emit(corner.tangent_start);
            emit(corner.tangent_end);
        }
        ChamferStyle::Arc { segments } => {
            if corner.effective_radius < 0.5 {
                emit(p_curr);
                return;
            }
            let segs = if segments == 0 {
                calc_arc_segment_count_for_span(
                    corner.effective_radius,
                    corner.sweep_angle,
                    ArcFastTable::default_shared().circle_segment_max_error,
                )
            } else {
                segments
            };
            let inv_segs = 1.0 / segs as f32;
            for i in 0..=segs {
                let a = corner.start_angle + (i as f32 * inv_segs) * corner.sweep_angle;
                emit(Vec2::new(
                    corner.arc_center.x + a.cos() * corner.effective_radius,
                    corner.arc_center.y + a.sin() * corner.effective_radius,
                ));
            }
        }
    }
}

/// Appends rounded or chamfered vertices for a single corner into `out`.
#[allow(clippy::too_many_arguments)]
pub fn chamfer_corner_to_buf(
    out: &mut Vec<Vec2>,
    p_prev: Vec2,
    p_curr: Vec2,
    p_next: Vec2,
    radius: f32,
    max_tangent_in: f32,
    max_tangent_out: f32,
    style: ChamferStyle,
) {
    emit_chamfer_corner(
        p_prev,
        p_curr,
        p_next,
        radius,
        max_tangent_in,
        max_tangent_out,
        style,
        |pt| out.push(pt),
    );
}

fn emit_rounded_polygon_uniform(
    points: &[Vec2],
    rounding: f32,
    closed: bool,
    style: ChamferStyle,
    mut emit: impl FnMut(Vec2),
) {
    let n = points.len();
    if n == 0 {
        return;
    }
    if n < 3 || matches!(style, ChamferStyle::Miter) || !rounding.is_finite() || rounding <= 0.0 {
        for &p in points {
            emit(p);
        }
        return;
    }

    for i in 0..n {
        let is_open_end = !closed && (i == 0 || i + 1 == n);
        if is_open_end {
            emit(points[i]);
            continue;
        }
        let p_prev = points[(i + n - 1) % n];
        let p_curr = points[i];
        let p_next = points[(i + 1) % n];
        let max_in = (p_prev - p_curr).length() * 0.5;
        let max_out = (p_next - p_curr).length() * 0.5;
        emit_chamfer_corner(p_prev, p_curr, p_next, rounding, max_in, max_out, style, &mut emit);
    }
}

/// Appends rounded/chamfered polygon vertices using a uniform radius into `out`.
///
/// Each corner's tangent distance is clamped to half of its adjacent edge lengths so
/// neighboring corners can never overlap.
pub fn rounded_polygon_to_buf(
    out: &mut Vec<Vec2>,
    points: &[Vec2],
    rounding: f32,
    closed: bool,
    style: ChamferStyle,
) {
    out.reserve(points.len() * 2);
    emit_rounded_polygon_uniform(points, rounding, closed, style, |pt| out.push(pt));
}

fn emit_rounded_polygon_per_vertex(
    points: &[Vec2],
    radii: &[f32],
    scratch_t: &mut Vec<f32>,
    closed: bool,
    style: ChamferStyle,
    mut emit: impl FnMut(Vec2),
) {
    let n = points.len();
    if n == 0 {
        return;
    }
    if n < 3 || matches!(style, ChamferStyle::Miter) {
        for &p in points {
            emit(p);
        }
        return;
    }

    // Reuse scratch buffer: [0..n] holds raw tangent lengths, [n..2*n] holds per-vertex scales.
    scratch_t.clear();
    scratch_t.resize(n * 2, 0.0);
    let (raw_t, scales) = scratch_t.split_at_mut(n);

    for i in 0..n {
        scales[i] = 1.0;
        if !closed && (i == 0 || i + 1 == n) {
            continue;
        }
        let r = radii.get(i).copied().unwrap_or(0.0);
        if r <= 0.0 || !r.is_finite() {
            continue;
        }
        let p_prev = points[(i + n - 1) % n];
        let p_curr = points[i];
        let p_next = points[(i + 1) % n];
        if let Some(t) = raw_chamfer_tangent_dist(p_prev, p_curr, p_next, r) {
            raw_t[i] = t;
        }
    }

    // Single-pass proportional edge clamping guarantees no adjacent fillets ever overlap.
    let edge_count = if closed { n } else { n - 1 };
    for i in 0..edge_count {
        let j = (i + 1) % n;
        let sum = raw_t[i] + raw_t[j];
        if sum > 0.0 {
            let edge_len = (points[j] - points[i]).length();
            let ratio = edge_len / sum;
            if ratio < 1.0 {
                if ratio < scales[i] {
                    scales[i] = ratio;
                }
                if ratio < scales[j] {
                    scales[j] = ratio;
                }
            }
        }
    }

    for i in 0..n {
        if (!closed && (i == 0 || i + 1 == n)) || raw_t[i] <= GEOM_EPS {
            emit(points[i]);
            continue;
        }
        let r = radii.get(i).copied().unwrap_or(0.0);
        let scaled_t = raw_t[i] * scales[i];
        let p_prev = points[(i + n - 1) % n];
        let p_curr = points[i];
        let p_next = points[(i + 1) % n];
        emit_chamfer_corner(
            p_prev,
            p_curr,
            p_next,
            r,
            scaled_t,
            scaled_t,
            style,
            &mut emit,
        );
    }
}

/// Appends rounded/chamfered polygon vertices with per-vertex radii into `out`.
///
/// Adjacent unequal radii are proportionally scaled down via `scratch_t` when their
/// combined tangent distances exceed the shared edge length (zero heap allocations
/// once `scratch_t` and `out` are warmed up).
pub fn rounded_polygon_per_vertex_to_buf(
    out: &mut Vec<Vec2>,
    points: &[Vec2],
    radii: &[f32],
    scratch_t: &mut Vec<f32>,
    closed: bool,
    style: ChamferStyle,
) {
    out.reserve(points.len() * 2);
    emit_rounded_polygon_per_vertex(points, radii, scratch_t, closed, style, |pt| out.push(pt));
}

/// Appends a rounded polygon path to `draw_list` using automatic circular corner fillets.
#[inline]
pub fn path_rounded_polygon(
    draw_list: &mut DrawList,
    points: &[Vec2],
    rounding: f32,
    flags: DrawFlags,
) {
    path_rounded_polygon_ex(draw_list, points, rounding, flags, ChamferStyle::default());
}

/// Appends a rounded or chamfered polygon path to `draw_list`.
#[inline]
pub fn path_rounded_polygon_ex(
    draw_list: &mut DrawList,
    points: &[Vec2],
    rounding: f32,
    flags: DrawFlags,
    style: ChamferStyle,
) {
    let closed = flags.contains(DrawFlags::CLOSED);
    emit_rounded_polygon_uniform(points, rounding, closed, style, |pt| {
        draw_list.path_line_to(pt);
    });
}

/// Appends a straight-bevel chamfered polygon path to `draw_list`.
///
/// `bevel` specifies the equivalent corner fillet radius (equal to the cut distance
/// from the corner on a 90-degree angle).
#[inline]
pub fn path_chamfered_polygon(
    draw_list: &mut DrawList,
    points: &[Vec2],
    bevel: f32,
    flags: DrawFlags,
) {
    path_rounded_polygon_ex(draw_list, points, bevel, flags, ChamferStyle::Bevel);
}

/// Appends a polygon path with per-vertex rounding/chamfer radii to `draw_list`.
#[inline]
pub fn path_rounded_polygon_per_vertex(
    draw_list: &mut DrawList,
    points: &[Vec2],
    radii: &[f32],
    scratch_t: &mut Vec<f32>,
    flags: DrawFlags,
    style: ChamferStyle,
) {
    let closed = flags.contains(DrawFlags::CLOSED);
    emit_rounded_polygon_per_vertex(points, radii, scratch_t, closed, style, |pt| {
        draw_list.path_line_to(pt);
    });
}

/// Draws a closed 1px rounded polygon outline with uniform fillet rounding.
#[inline]
pub fn add_rounded_polygon(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    rounding: f32,
) {
    add_rounded_polygon_ex(
        draw_list,
        points,
        col,
        rounding,
        DrawFlags::CLOSED,
        1.0,
        ChamferStyle::default(),
    );
}

/// Draws a rounded or chamfered polygon outline with explicit flags, thickness, and join style.
#[allow(clippy::too_many_arguments)]
pub fn add_rounded_polygon_ex(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    rounding: f32,
    flags: DrawFlags,
    thickness: f32,
    style: ChamferStyle,
) {
    if points.len() < 2 || (col & IM_COL32_A_MASK) == 0 {
        return;
    }
    path_rounded_polygon_ex(draw_list, points, rounding, flags, style);
    draw_list.path_stroke(col, flags, thickness);
}

/// Draws a filled convex rounded polygon with uniform circular fillet rounding.
#[inline]
pub fn add_rounded_polygon_filled(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    rounding: f32,
) {
    add_rounded_polygon_filled_ex(draw_list, points, col, rounding, ChamferStyle::default());
}

/// Draws a filled convex rounded or chamfered polygon with explicit join style.
pub fn add_rounded_polygon_filled_ex(
    draw_list: &mut DrawList,
    points: &[Vec2],
    col: u32,
    rounding: f32,
    style: ChamferStyle,
) {
    if points.len() < 3 || (col & IM_COL32_A_MASK) == 0 {
        return;
    }
    path_rounded_polygon_ex(draw_list, points, rounding, DrawFlags::CLOSED, style);
    draw_list.path_fill_convex(col);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::IM_COL32_WHITE;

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

    #[test]
    fn arc_fast_table_unit_circle_and_quadrants() {
        let table = ArcFastTable::default_shared();
        assert_eq!(table.vtx.len(), ARCFAST_TABLE_SIZE);
        for &v in &table.vtx {
            assert!((v.length() - 1.0).abs() < 1e-5);
        }
        // Cardinal quadrants land on exact table entries.
        let q = ARCFAST_TABLE_SIZE / 4;
        assert!((table.vtx[0].x - 1.0).abs() < 1e-6);
        assert!(table.vtx[0].y.abs() < 1e-6);
        assert!(table.vtx[q].x.abs() < 1e-6);
        assert!((table.vtx[q].y - 1.0).abs() < 1e-6);
        assert!((table.vtx[q * 2].x + 1.0).abs() < 1e-6);
        assert!(table.vtx[q * 2].y.abs() < 1e-6);
        assert!(table.vtx[q * 3].x.abs() < 1e-6);
        assert!((table.vtx[q * 3].y + 1.0).abs() < 1e-6);
        assert!(table.arc_fast_radius_cutoff > 0.0);
    }

    #[test]
    fn circle_segment_calc_matches_bounds() {
        let min_segs = calc_circle_auto_segment_count(0.01, DEFAULT_CIRCLE_TESSELLATION_MAX_ERROR);
        assert_eq!(min_segs, CIRCLE_AUTO_SEGMENT_MIN);
        assert_eq!(min_segs % 2, 0);

        let mid_segs = calc_circle_auto_segment_count(20.0, DEFAULT_CIRCLE_TESSELLATION_MAX_ERROR);
        assert!(mid_segs >= CIRCLE_AUTO_SEGMENT_MIN);
        assert!(mid_segs <= CIRCLE_AUTO_SEGMENT_MAX);
        assert_eq!(mid_segs % 2, 0);

        let huge_segs =
            calc_circle_auto_segment_count(1_000_000.0, DEFAULT_CIRCLE_TESSELLATION_MAX_ERROR);
        assert_eq!(huge_segs, CIRCLE_AUTO_SEGMENT_MAX);

        let r = calc_circle_auto_segment_radius(
            ARCFAST_TABLE_SIZE,
            DEFAULT_CIRCLE_TESSELLATION_MAX_ERROR,
        );
        assert!(r > 10.0 && r.is_finite());
    }

    #[test]
    fn arc_fast_to_buf_handles_overstep_negative_wrap_and_tiny_radius() {
        let table = ArcFastTable::default_shared();
        let mut buf = Vec::new();
        let center = Vec2::new(10.0, 20.0);

        // Tiny radius emits just center.
        arc_fast_to_buf(&mut buf, table, center, 0.2, 0, 12, 1);
        assert_eq!(buf, vec![center]);

        // Overstep redistribution: range=12, step=5 -> first step 4, then 5, then extra max 12.
        buf.clear();
        arc_fast_to_buf(&mut buf, table, Vec2::ZERO, 10.0, 0, 12, 5);
        assert_eq!(buf.len(), 4);
        assert!((buf[0] - table.vtx[0] * 10.0).length() < 1e-5);
        assert!((buf[1] - table.vtx[4] * 10.0).length() < 1e-5);
        assert!((buf[2] - table.vtx[9] * 10.0).length() < 1e-5);
        assert!((buf[3] - table.vtx[12] * 10.0).length() < 1e-5);

        // Negative wrap & reverse sweep.
        buf.clear();
        arc_fast_to_buf(&mut buf, table, Vec2::ZERO, 10.0, -1, -13, 6);
        assert_eq!(buf.len(), 3);
        assert!((buf[0] - table.vtx[47] * 10.0).length() < 1e-5);
        assert!((buf[1] - table.vtx[41] * 10.0).length() < 1e-5);
        assert!((buf[2] - table.vtx[35] * 10.0).length() < 1e-5);

        // Equal endpoints emit a single point.
        buf.clear();
        arc_fast_to_buf(&mut buf, table, Vec2::ZERO, 10.0, 12, 12, 4);
        assert_eq!(buf.len(), 1);
        assert!((buf[0] - table.vtx[12] * 10.0).length() < 1e-5);

        // Auto step on large radius stays clamped and produces valid circle points.
        buf.clear();
        arc_fast_to_buf(&mut buf, table, center, 200.0, 0, ARCFAST_SAMPLE_MAX as i32 - 1, 0);
        assert_eq!(buf.len(), ARCFAST_SAMPLE_MAX);
        for &p in &buf {
            assert!(((p - center).length() - 200.0).abs() < 1e-3);
        }
    }

    #[test]
    fn path_arc_to_fast_and_draw_circle_fast_emit_valid_geometry() {
        let mut list = DrawList::new();
        path_arc_to_fast(&mut list, Vec2::new(50.0, 50.0), 20.0, 0, 3);
        list.path_stroke(IM_COL32_WHITE, DrawFlags::NONE, 1.5);
        add_circle_fast(&mut list, Vec2::new(80.0, 50.0), 15.0, IM_COL32_WHITE);
        add_circle_filled_fast(&mut list, Vec2::new(120.0, 50.0), 15.0, IM_COL32_WHITE);
        assert!(!list.vtx_buffer.is_empty());
        assert_indices_valid(&list);

        // Transparent or tiny radius draws emit nothing.
        let vtx_before = list.vtx_buffer.len();
        add_circle_fast(&mut list, Vec2::ZERO, 10.0, 0x00FF_FFFF);
        add_circle_filled_fast(&mut list, Vec2::ZERO, 0.2, IM_COL32_WHITE);
        assert_eq!(list.vtx_buffer.len(), vtx_before);
    }

    #[test]
    fn elliptical_arc_and_rotated_ellipse_match_equation() {
        let mut buf = Vec::new();
        let center = Vec2::new(100.0, 50.0);
        let radius = Vec2::new(40.0, 20.0);
        let rot = PI / 6.0;
        elliptical_arc_to_buf(&mut buf, center, radius, rot, 0.0, TAU, 32);
        assert_eq!(buf.len(), 33);

        let cos_r = rot.cos();
        let sin_r = rot.sin();
        for &p in &buf {
            let d = p - center;
            // Inverse rotate back into axis-aligned ellipse frame.
            let lx = d.x * cos_r + d.y * sin_r;
            let ly = -d.x * sin_r + d.y * cos_r;
            let eq = (lx / radius.x).powi(2) + (ly / radius.y).powi(2);
            assert!((eq - 1.0).abs() < 1e-4, "point off ellipse: eq={eq}");
        }

        let mut list = DrawList::new();
        add_ellipse(&mut list, center, radius, IM_COL32_WHITE);
        add_ellipse_filled_ex(&mut list, center, radius, IM_COL32_WHITE, rot, 24);
        assert_indices_valid(&list);
    }

    #[test]
    fn chamfer_corner_square_and_degenerate_cases() {
        let corner = compute_chamfer_corner(
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 100.0),
            12.0,
            50.0,
            50.0,
        )
        .expect("90-degree corner should produce chamfer");
        assert!((corner.effective_radius - 12.0).abs() < 1e-4);
        assert!((corner.tangent_start - Vec2::new(88.0, 0.0)).length() < 1e-4);
        assert!((corner.tangent_end - Vec2::new(100.0, 12.0)).length() < 1e-4);
        assert!((corner.arc_center - Vec2::new(88.0, 12.0)).length() < 1e-4);
        assert!((corner.sweep_angle - core::f32::consts::FRAC_PI_2).abs() < 1e-4);

        // Straight collinear edge yields None.
        assert!(
            compute_chamfer_corner(
                Vec2::new(0.0, 0.0),
                Vec2::new(50.0, 0.0),
                Vec2::new(100.0, 0.0),
                10.0,
                25.0,
                25.0
            )
            .is_none()
        );
        // Hairpin 0-degree corner yields None.
        assert!(
            compute_chamfer_corner(
                Vec2::new(0.0, 0.0),
                Vec2::new(50.0, 0.0),
                Vec2::new(0.0, 0.0),
                10.0,
                25.0,
                25.0
            )
            .is_none()
        );
        // Radius larger than limit is clamped.
        let clamped = compute_chamfer_corner(
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 100.0),
            80.0,
            25.0,
            25.0,
        )
        .expect("clamped corner");
        assert!((clamped.effective_radius - 25.0).abs() < 1e-4);
    }

    #[test]
    fn rounded_and_beveled_polygon_and_per_vertex_clamping() {
        let square = [
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(0.0, 100.0),
        ];

        let mut out = Vec::new();
        rounded_polygon_to_buf(&mut out, &square, 10.0, true, ChamferStyle::Bevel);
        assert_eq!(out.len(), 8);
        assert!((out[0] - Vec2::new(0.0, 10.0)).length() < 1e-4);
        assert!((out[1] - Vec2::new(10.0, 0.0)).length() < 1e-4);

        // Per-vertex clamping: two oversized adjacent radii sum <= shared edge length (100).
        let mut scratch = Vec::new();
        out.clear();
        rounded_polygon_per_vertex_to_buf(
            &mut out,
            &square,
            &[80.0, 80.0, 0.0, 20.0],
            &mut scratch,
            true,
            ChamferStyle::Bevel,
        );
        // Corner 0 (bevelled): 2 pts, corner 1 (bevelled): 2 pts, corner 2 (sharp): 1 pt, corner 3: 2 pts.
        assert_eq!(out.len(), 7);
        // End of corner 0 on top edge (out[1].x) must not pass start of corner 1 (out[2].x).
        assert!(out[1].x <= out[2].x + 1e-4);

        // Open polyline keeps both endpoints unchanged.
        let open = [
            Vec2::new(0.0, 0.0),
            Vec2::new(50.0, 0.0),
            Vec2::new(50.0, 50.0),
        ];
        out.clear();
        rounded_polygon_to_buf(&mut out, &open, 10.0, false, ChamferStyle::Bevel);
        assert_eq!(out.len(), 4);
        assert_eq!(out[0], open[0]);
        assert_eq!(out[3], open[2]);

        // High-level DrawList helpers emit valid geometry.
        let mut list = DrawList::new();
        add_rounded_polygon(&mut list, &square, IM_COL32_WHITE, 12.0);
        add_rounded_polygon_filled(&mut list, &square, IM_COL32_WHITE, 12.0);
        path_chamfered_polygon(&mut list, &square, 8.0, DrawFlags::CLOSED);
        list.path_stroke(IM_COL32_WHITE, DrawFlags::CLOSED, 1.0);
        path_rounded_polygon_per_vertex(
            &mut list,
            &square,
            &[15.0, 5.0, 0.0, 20.0],
            &mut scratch,
            DrawFlags::CLOSED,
            ChamferStyle::Arc { segments: 4 },
        );
        list.path_fill_convex(IM_COL32_WHITE);
        assert_indices_valid(&list);
    }
}
