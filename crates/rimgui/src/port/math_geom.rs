// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Geometry and bounding-rect helpers ported 1:1 from Dear ImGui (`imgui.cpp` / `imgui_internal.h`).
//!
//! Includes cubic and quadratic Bezier evaluation, closest-point queries (uniform subdivision
//! and De Casteljau adaptive subdivision), line-segment projection, triangle containment /
//! closest-point / barycentric coordinates / area, and `Rect` (`ImRect`) helpers not already
//! defined directly on [`Rect`].

use crate::types::{Rect, Vec2};

const CASTELJAU_MAX_LEVEL: u32 = 10;

// ---------------------------------------------------------------------------
// Bezier curves (`ImBezierCubic*`, `ImBezierQuadratic*`)
// ---------------------------------------------------------------------------

/// Evaluates a cubic Bezier curve at parameter `t` (`ImBezierCubicCalc`).
///
/// Uses the Bernstein basis with endpoints `p1`, `p4` and control points `p2`, `p3`.
/// For `t = 0.0` returns `p1`; for `t = 1.0` returns `p4`.
#[inline]
pub fn bezier_cubic_calc(p1: Vec2, p2: Vec2, p3: Vec2, p4: Vec2, t: f32) -> Vec2 {
    let u = 1.0 - t;
    let w1 = u * u * u;
    let w2 = 3.0 * u * u * t;
    let w3 = 3.0 * u * t * t;
    let w4 = t * t * t;
    Vec2::new(
        w1 * p1.x + w2 * p2.x + w3 * p3.x + w4 * p4.x,
        w1 * p1.y + w2 * p2.y + w3 * p3.y + w4 * p4.y,
    )
}

/// Evaluates a quadratic Bezier curve at parameter `t` (`ImBezierQuadraticCalc`).
///
/// Uses the Bernstein basis with endpoints `p1`, `p3` and control point `p2`.
/// For `t = 0.0` returns `p1`; for `t = 1.0` returns `p3`.
#[inline]
pub fn bezier_quadratic_calc(p1: Vec2, p2: Vec2, p3: Vec2, t: f32) -> Vec2 {
    let u = 1.0 - t;
    let w1 = u * u;
    let w2 = 2.0 * u * t;
    let w3 = t * t;
    Vec2::new(
        w1 * p1.x + w2 * p2.x + w3 * p3.x,
        w1 * p1.y + w2 * p2.y + w3 * p3.y,
    )
}

/// Finds the closest point on a cubic Bezier curve to `p` using uniform subdivision
/// (`ImBezierCubicClosestPoint`).
///
/// # Panics
/// Panics if `num_segments == 0`.
pub fn bezier_cubic_closest_point(
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    p4: Vec2,
    p: Vec2,
    num_segments: usize,
) -> Vec2 {
    assert!(num_segments > 0, "num_segments must be > 0");
    let mut p_last = p1;
    let mut p_closest = p1;
    let mut p_closest_dist2 = (p - p1).length_sqr();
    let t_step = 1.0 / (num_segments as f32);
    for i_step in 1..=num_segments {
        let p_current = bezier_cubic_calc(p1, p2, p3, p4, t_step * (i_step as f32));
        let p_line = line_closest_point(p_last, p_current, p);
        let dist2 = (p - p_line).length_sqr();
        if dist2 < p_closest_dist2 {
            p_closest_dist2 = dist2;
            p_closest = p_line;
        }
        p_last = p_current;
    }
    p_closest
}

#[allow(clippy::too_many_arguments)]
fn bezier_cubic_closest_point_casteljau_step(
    p: Vec2,
    p_closest: &mut Vec2,
    p_last: &mut Vec2,
    p_closest_dist2: &mut f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    x3: f32,
    y3: f32,
    x4: f32,
    y4: f32,
    tess_tol: f32,
    level: u32,
) {
    let dx = x4 - x1;
    let dy = y4 - y1;
    let mut d2 = (x2 - x4) * dy - (y2 - y4) * dx;
    let mut d3 = (x3 - x4) * dy - (y3 - y4) * dx;
    d2 = if d2 >= 0.0 { d2 } else { -d2 };
    d3 = if d3 >= 0.0 { d3 } else { -d3 };
    // Strict `<` matches Dear ImGui so closed loops (`dx == 0, dy == 0`) still subdivide.
    if (d2 + d3) * (d2 + d3) < tess_tol * (dx * dx + dy * dy) || level >= CASTELJAU_MAX_LEVEL {
        let p_current = Vec2::new(x4, y4);
        let p_line = line_closest_point(*p_last, p_current, p);
        let dist2 = (p - p_line).length_sqr();
        if dist2 < *p_closest_dist2 {
            *p_closest_dist2 = dist2;
            *p_closest = p_line;
        }
        *p_last = p_current;
    } else {
        let x12 = (x1 + x2) * 0.5;
        let y12 = (y1 + y2) * 0.5;
        let x23 = (x2 + x3) * 0.5;
        let y23 = (y2 + y3) * 0.5;
        let x34 = (x3 + x4) * 0.5;
        let y34 = (y3 + y4) * 0.5;
        let x123 = (x12 + x23) * 0.5;
        let y123 = (y12 + y23) * 0.5;
        let x234 = (x23 + x34) * 0.5;
        let y234 = (y23 + y34) * 0.5;
        let x1234 = (x123 + x234) * 0.5;
        let y1234 = (y123 + y234) * 0.5;
        bezier_cubic_closest_point_casteljau_step(
            p,
            p_closest,
            p_last,
            p_closest_dist2,
            x1,
            y1,
            x12,
            y12,
            x123,
            y123,
            x1234,
            y1234,
            tess_tol,
            level + 1,
        );
        bezier_cubic_closest_point_casteljau_step(
            p,
            p_closest,
            p_last,
            p_closest_dist2,
            x1234,
            y1234,
            x234,
            y234,
            x34,
            y34,
            x4,
            y4,
            tess_tol,
            level + 1,
        );
    }
}

/// Finds the closest point on a cubic Bezier curve to `p` using adaptive De Casteljau
/// subdivision (`ImBezierCubicClosestPointCasteljau`).
///
/// `tess_tol` is the squared tessellation tolerance matching Dear ImGui's
/// `CurveTessellationTol`. Subdivision stops at flatness or depth 10; at max depth
/// the leaf segment is still tested so degenerate curves never drop segments or return
/// an uninitialized origin point.
///
/// # Panics
/// Panics if `tess_tol <= 0.0` (or NaN).
pub fn bezier_cubic_closest_point_casteljau(
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    p4: Vec2,
    p: Vec2,
    tess_tol: f32,
) -> Vec2 {
    assert!(tess_tol > 0.0, "tess_tol must be > 0.0");
    let mut p_last = p1;
    let mut p_closest = p1;
    let mut p_closest_dist2 = (p - p1).length_sqr();
    bezier_cubic_closest_point_casteljau_step(
        p,
        &mut p_closest,
        &mut p_last,
        &mut p_closest_dist2,
        p1.x,
        p1.y,
        p2.x,
        p2.y,
        p3.x,
        p3.y,
        p4.x,
        p4.y,
        tess_tol,
        0,
    );
    p_closest
}

// ---------------------------------------------------------------------------
// Line & Triangle geometry
// ---------------------------------------------------------------------------

/// Returns the closest point on the finite line segment `[a, b]` to `p` (`ImLineClosestPoint`).
///
/// If the segment is degenerate (`a == b`), returns `a`.
#[inline]
pub fn line_closest_point(a: Vec2, b: Vec2, p: Vec2) -> Vec2 {
    let ap = p - a;
    let ab_dir = b - a;
    let dot = ap.x * ab_dir.x + ap.y * ab_dir.y;
    if dot < 0.0 {
        return a;
    }
    let ab_len_sqr = ab_dir.x * ab_dir.x + ab_dir.y * ab_dir.y;
    if ab_len_sqr == 0.0 {
        return a;
    }
    if dot > ab_len_sqr {
        return b;
    }
    a + ab_dir * (dot / ab_len_sqr)
}

/// Returns `true` if point `p` lies inside triangle `(a, b, c)` (`ImTriangleContainsPoint`).
///
/// Works for both clockwise and counter-clockwise winding orders.
#[inline]
pub fn triangle_contains_point(a: Vec2, b: Vec2, c: Vec2, p: Vec2) -> bool {
    let b1 = ((p.x - b.x) * (a.y - b.y) - (p.y - b.y) * (a.x - b.x)) < 0.0;
    let b2 = ((p.x - c.x) * (b.y - c.y) - (p.y - c.y) * (b.x - c.x)) < 0.0;
    let b3 = ((p.x - a.x) * (c.y - a.y) - (p.y - a.y) * (c.x - a.x)) < 0.0;
    (b1 == b2) && (b2 == b3)
}

/// Returns the closest point on the **perimeter edges** of triangle `(a, b, c)` to `p`
/// (`ImTriangleClosestPoint`).
///
/// Matches Dear ImGui's semantics: even when `p` is inside the triangle, this returns the
/// nearest point on edges `ab`, `bc`, or `ca`.
#[inline]
pub fn triangle_closest_point(a: Vec2, b: Vec2, c: Vec2, p: Vec2) -> Vec2 {
    let proj_ab = line_closest_point(a, b, p);
    let proj_bc = line_closest_point(b, c, p);
    let proj_ca = line_closest_point(c, a, p);
    let dist2_ab = (p - proj_ab).length_sqr();
    let dist2_bc = (p - proj_bc).length_sqr();
    let dist2_ca = (p - proj_ca).length_sqr();
    let m = dist2_ab.min(dist2_bc.min(dist2_ca));
    if m == dist2_ab {
        proj_ab
    } else if m == dist2_bc {
        proj_bc
    } else {
        proj_ca
    }
}

/// Computes barycentric coordinates `(u, v, w)` of `p` with respect to triangle `(a, b, c)`
/// (`ImTriangleBarycentricCoords`).
///
/// Satisfies `p == a * u + b * v + c * w` and `u + v + w == 1.0` for non-degenerate triangles.
/// For degenerate (zero-area) triangles where the denominator is `0.0`, IEEE-754 division
/// yields `±inf` or `NaN`, matching Dear ImGui 1:1. See [`triangle_barycentric_coords_checked`]
/// to reject degenerate triangles.
#[inline]
pub fn triangle_barycentric_coords(a: Vec2, b: Vec2, c: Vec2, p: Vec2) -> (f32, f32, f32) {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let denom = v0.x * v1.y - v1.x * v0.y;
    let v = (v2.x * v1.y - v1.x * v2.y) / denom;
    let w = (v0.x * v2.y - v2.x * v0.y) / denom;
    let u = 1.0 - v - w;
    (u, v, w)
}

/// Checked variant of [`triangle_barycentric_coords`] that returns `None` for degenerate
/// (collinear / zero-area) triangles.
#[inline]
pub fn triangle_barycentric_coords_checked(
    a: Vec2,
    b: Vec2,
    c: Vec2,
    p: Vec2,
) -> Option<(f32, f32, f32)> {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let denom = v0.x * v1.y - v1.x * v0.y;
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    let v = (v2.x * v1.y - v1.x * v2.y) / denom;
    let w = (v0.x * v2.y - v2.x * v0.y) / denom;
    let u = 1.0 - v - w;
    Some((u, v, w))
}

/// Computes the non-negative area of triangle `(a, b, c)` (`ImTriangleArea`).
///
/// Works for both clockwise and counter-clockwise winding orders.
#[inline]
pub fn triangle_area(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    ((a.x * (b.y - c.y)) + (b.x * (c.y - a.y)) + (c.x * (a.y - b.y))).abs() * 0.5
}

// ---------------------------------------------------------------------------
// Additional ImRect helpers (complementing `impl Rect` in `crate::types`)
// ---------------------------------------------------------------------------

/// Translates `r` horizontally by `dx` (`ImRect::TranslateX`).
#[inline]
pub fn rect_translate_x(r: Rect, dx: f32) -> Rect {
    Rect::new(Vec2::new(r.min.x + dx, r.min.y), Vec2::new(r.max.x + dx, r.max.y))
}

/// Translates `r` vertically by `dy` (`ImRect::TranslateY`).
#[inline]
pub fn rect_translate_y(r: Rect, dy: f32) -> Rect {
    Rect::new(Vec2::new(r.min.x, r.min.y + dy), Vec2::new(r.max.x, r.max.y + dy))
}

/// Shrinks `r` inward on all sides by `amount` (inverse of [`Rect::expand`]).
#[inline]
pub fn rect_reduce(r: Rect, amount: f32) -> Rect {
    r.expand(-amount)
}

/// Shrinks `r` inward horizontally by `amount.x` and vertically by `amount.y`
/// (inverse of [`Rect::expand_xy`]).
#[inline]
pub fn rect_reduce_xy(r: Rect, amount: Vec2) -> Rect {
    r.expand_xy(-amount)
}

/// Rounds both corners of `r` to the nearest integer coordinates.
#[inline]
pub fn rect_round(r: Rect) -> Rect {
    Rect::new(r.min.round(), r.max.round())
}

/// Applies `ceil` to both corners of `r`.
#[inline]
pub fn rect_ceil(r: Rect) -> Rect {
    Rect::new(
        Vec2::new(r.min.x.ceil(), r.min.y.ceil()),
        Vec2::new(r.max.x.ceil(), r.max.y.ceil()),
    )
}

/// Returns `true` if all four coordinates of `r` are finite.
#[inline]
pub fn rect_is_finite(r: Rect) -> bool {
    r.min.x.is_finite() && r.min.y.is_finite() && r.max.x.is_finite() && r.max.y.is_finite()
}

/// Closed point containment test (`[min, max]`, including the `max` boundary).
#[inline]
pub fn rect_contains_inclusive(r: Rect, p: Vec2) -> bool {
    p.x >= r.min.x && p.y >= r.min.y && p.x <= r.max.x && p.y <= r.max.y
}

/// Closed overlap test where touching edges count as overlapping.
#[inline]
pub fn rect_overlaps_inclusive(a: Rect, b: Rect) -> bool {
    b.min.y <= a.max.y && b.max.y >= a.min.y && b.min.x <= a.max.x && b.max.x >= a.min.x
}

/// Clamps point `p` into `[r.min, r.max]` without panicking on inverted rects.
#[inline]
pub fn rect_clamp_point(r: Rect, p: Vec2) -> Vec2 {
    p.clamp(r.min, r.max)
}

/// Returns the closest point on or inside `r` to `p` (`ImRect_GetClosestPoint`).
///
/// When `on_edge` is `false` and `p` is inside `r`, returns `p`.
/// When `on_edge` is `true` and `p` is inside `r`, snaps `p` to the nearest edge.
#[inline]
pub fn rect_closest_point(r: Rect, p: Vec2, on_edge: bool) -> Vec2 {
    if !on_edge && rect_contains_inclusive(r, p) {
        return p;
    }
    let clamped = rect_clamp_point(r, p);
    if !on_edge || clamped != p {
        return clamped;
    }
    let dl = p.x - r.min.x;
    let dr = r.max.x - p.x;
    let dt = p.y - r.min.y;
    let db = r.max.y - p.y;
    if dl <= dr && dl <= dt && dl <= db {
        Vec2::new(r.min.x, p.y)
    } else if dr <= dt && dr <= db {
        Vec2::new(r.max.x, p.y)
    } else if dt <= db {
        Vec2::new(p.x, r.min.y)
    } else {
        Vec2::new(p.x, r.max.y)
    }
}

/// Returns the squared Euclidean distance from `p` to `r` (`0.0` when inside `r`).
#[inline]
pub fn rect_distance_sqr(r: Rect, p: Vec2) -> f32 {
    let clamped = rect_clamp_point(r, p);
    (p - clamped).length_sqr()
}

/// Builds a normalized (non-inverted) [`Rect`] from two arbitrary opposite corners.
#[inline]
pub fn rect_from_points(a: Vec2, b: Vec2) -> Rect {
    Rect::new(a.min(b), a.max(b))
}

/// Returns the bounding union of `a` and `b` without mutating either.
#[inline]
pub fn rect_union(a: Rect, b: Rect) -> Rect {
    let mut out = a;
    out.add_rect(b);
    out
}

/// Returns a copy of `r` expanded if necessary to include `p`.
#[inline]
pub fn rect_expand_to_include(r: Rect, p: Vec2) -> Rect {
    let mut out = r;
    out.add_point(p);
    out
}

/// Returns the intersection of `a` and `b`, or `None` if they do not overlap (empty or inverted).
#[inline]
pub fn rect_intersection(a: Rect, b: Rect) -> Option<Rect> {
    let c = a.clip_with(b);
    if c.is_empty() { None } else { Some(c) }
}

/// Extension methods adding Dear ImGui `ImRect` helpers not already present on [`Rect`].
pub trait ImRectExt: Copy {
    fn translate_x(self, dx: f32) -> Rect;
    fn translate_y(self, dy: f32) -> Rect;
    fn reduce(self, amount: f32) -> Rect;
    fn reduce_xy(self, amount: Vec2) -> Rect;
    fn round(self) -> Rect;
    fn ceil(self) -> Rect;
    fn is_finite(self) -> bool;
    fn contains_inclusive(self, p: Vec2) -> bool;
    fn overlaps_inclusive(self, other: Rect) -> bool;
    fn clamp_point(self, p: Vec2) -> Vec2;
    fn closest_point(self, p: Vec2, on_edge: bool) -> Vec2;
    fn distance_sqr(self, p: Vec2) -> f32;
}

impl ImRectExt for Rect {
    #[inline]
    fn translate_x(self, dx: f32) -> Rect {
        rect_translate_x(self, dx)
    }

    #[inline]
    fn translate_y(self, dy: f32) -> Rect {
        rect_translate_y(self, dy)
    }

    #[inline]
    fn reduce(self, amount: f32) -> Rect {
        rect_reduce(self, amount)
    }

    #[inline]
    fn reduce_xy(self, amount: Vec2) -> Rect {
        rect_reduce_xy(self, amount)
    }

    #[inline]
    fn round(self) -> Rect {
        rect_round(self)
    }

    #[inline]
    fn ceil(self) -> Rect {
        rect_ceil(self)
    }

    #[inline]
    fn is_finite(self) -> bool {
        rect_is_finite(self)
    }

    #[inline]
    fn contains_inclusive(self, p: Vec2) -> bool {
        rect_contains_inclusive(self, p)
    }

    #[inline]
    fn overlaps_inclusive(self, other: Rect) -> bool {
        rect_overlaps_inclusive(self, other)
    }

    #[inline]
    fn clamp_point(self, p: Vec2) -> Vec2 {
        rect_clamp_point(self, p)
    }

    #[inline]
    fn closest_point(self, p: Vec2, on_edge: bool) -> Vec2 {
        rect_closest_point(self, p, on_edge)
    }

    #[inline]
    fn distance_sqr(self, p: Vec2) -> f32 {
        rect_distance_sqr(self, p)
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-4;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() <= EPS
    }

    fn approx_vec2(a: Vec2, b: Vec2) -> bool {
        approx_eq(a.x, b.x) && approx_eq(a.y, b.y)
    }

    #[test]
    fn bezier_cubic_endpoints_and_midpoint() {
        let p1 = Vec2::new(0.0, 0.0);
        let p2 = Vec2::new(0.0, 10.0);
        let p3 = Vec2::new(10.0, 10.0);
        let p4 = Vec2::new(10.0, 0.0);

        assert!(approx_vec2(bezier_cubic_calc(p1, p2, p3, p4, 0.0), p1));
        assert!(approx_vec2(bezier_cubic_calc(p1, p2, p3, p4, 1.0), p4));
        assert!(approx_vec2(
            bezier_cubic_calc(p1, p2, p3, p4, 0.5),
            Vec2::new(5.0, 7.5)
        ));
    }

    #[test]
    fn bezier_cubic_linear_case() {
        let p1 = Vec2::new(2.0, 4.0);
        let p2 = Vec2::new(4.0, 8.0);
        let p3 = Vec2::new(6.0, 12.0);
        let p4 = Vec2::new(8.0, 16.0);

        let mid = bezier_cubic_calc(p1, p2, p3, p4, 0.25);
        assert!(approx_vec2(mid, Vec2::new(3.5, 7.0)));
    }

    #[test]
    fn bezier_quadratic_endpoints_and_midpoint() {
        let p1 = Vec2::new(0.0, 0.0);
        let p2 = Vec2::new(5.0, 10.0);
        let p3 = Vec2::new(10.0, 0.0);

        assert!(approx_vec2(bezier_quadratic_calc(p1, p2, p3, 0.0), p1));
        assert!(approx_vec2(bezier_quadratic_calc(p1, p2, p3, 1.0), p3));
        assert!(approx_vec2(
            bezier_quadratic_calc(p1, p2, p3, 0.5),
            Vec2::new(5.0, 5.0)
        ));
    }

    #[test]
    fn bezier_cubic_closest_point_uniform_and_casteljau() {
        let p1 = Vec2::new(0.0, 0.0);
        let p2 = Vec2::new(0.0, 100.0);
        let p3 = Vec2::new(100.0, 100.0);
        let p4 = Vec2::new(100.0, 0.0);

        // Directly above the symmetric peak (50, 75).
        let q = Vec2::new(50.0, 120.0);
        let c_uniform = bezier_cubic_closest_point(p1, p2, p3, p4, q, 64);
        let c_cast = bezier_cubic_closest_point_casteljau(p1, p2, p3, p4, q, 0.5);
        assert!(approx_vec2(c_uniform, Vec2::new(50.0, 75.0)));
        assert!((c_cast - Vec2::new(50.0, 75.0)).length() < 0.25);

        // Closed loop (p1 == p4) must still subdivide and match points on the loop.
        let loop_p1 = Vec2::new(0.0, 0.0);
        let loop_p2 = Vec2::new(0.0, 100.0);
        let loop_p3 = Vec2::new(100.0, 100.0);
        let loop_p4 = Vec2::new(0.0, 0.0);
        let on_loop = bezier_cubic_calc(loop_p1, loop_p2, loop_p3, loop_p4, 0.5);
        let hit = bezier_cubic_closest_point_casteljau(
            loop_p1, loop_p2, loop_p3, loop_p4, on_loop, 0.25,
        );
        assert!((hit - on_loop).length() < 0.5);

        // Degenerate single-point curve returns that point without NaN.
        let pt = Vec2::new(7.0, 9.0);
        let hit_pt = bezier_cubic_closest_point_casteljau(pt, pt, pt, pt, Vec2::ZERO, 0.5);
        assert_eq!(hit_pt, pt);
    }

    #[test]
    fn line_closest_point_interior_endpoints_and_degenerate() {
        let a = Vec2::new(0.0, 0.0);
        let b = Vec2::new(10.0, 0.0);

        assert!(approx_vec2(line_closest_point(a, b, Vec2::new(3.0, 5.0)), Vec2::new(3.0, 0.0)));
        assert_eq!(line_closest_point(a, b, Vec2::new(-5.0, 2.0)), a);
        assert_eq!(line_closest_point(a, b, Vec2::new(15.0, -2.0)), b);
        // Zero-length segment must not produce NaN.
        assert_eq!(line_closest_point(a, a, Vec2::new(3.0, 4.0)), a);
    }

    #[test]
    fn triangle_contains_point_both_windings() {
        let a = Vec2::new(0.0, 0.0);
        let b = Vec2::new(10.0, 0.0);
        let c = Vec2::new(0.0, 10.0);

        let inside = Vec2::new(2.0, 2.0);
        let outside = Vec2::new(8.0, 8.0);

        assert!(triangle_contains_point(a, b, c, inside));
        assert!(triangle_contains_point(a, c, b, inside));
        assert!(!triangle_contains_point(a, b, c, outside));
        assert!(!triangle_contains_point(a, c, b, outside));
    }

    #[test]
    fn triangle_closest_point_edges_and_inside() {
        let a = Vec2::new(0.0, 0.0);
        let b = Vec2::new(10.0, 0.0);
        let c = Vec2::new(0.0, 10.0);

        assert!(approx_vec2(
            triangle_closest_point(a, b, c, Vec2::new(5.0, -3.0)),
            Vec2::new(5.0, 0.0)
        ));
        // Inside point projects to nearest boundary edge (matches Dear ImGui).
        assert!(approx_vec2(
            triangle_closest_point(a, b, c, Vec2::new(4.0, 1.0)),
            Vec2::new(4.0, 0.0)
        ));
        assert!(approx_vec2(
            triangle_closest_point(a, b, c, Vec2::new(10.0, 10.0)),
            Vec2::new(5.0, 5.0)
        ));
    }

    #[test]
    fn triangle_barycentric_and_area() {
        let a = Vec2::new(1.0, 2.0);
        let b = Vec2::new(11.0, 2.0);
        let c = Vec2::new(1.0, 10.0);

        assert!(approx_eq(triangle_area(a, b, c), 40.0));
        assert!(approx_eq(triangle_area(a, c, b), 40.0));

        let p = Vec2::new(3.5, 4.0);
        let (u, v, w) = triangle_barycentric_coords(a, b, c, p);
        assert!(approx_eq(u + v + w, 1.0));
        assert!(approx_vec2(a * u + b * v + c * w, p));

        // Vertices map to unit basis vectors.
        let (ua, va, wa) = triangle_barycentric_coords(a, b, c, a);
        assert!(approx_eq(ua, 1.0) && approx_eq(va, 0.0) && approx_eq(wa, 0.0));

        // Collinear degenerate triangle.
        let d1 = Vec2::new(0.0, 0.0);
        let d2 = Vec2::new(5.0, 5.0);
        let d3 = Vec2::new(10.0, 10.0);
        assert_eq!(triangle_area(d1, d2, d3), 0.0);
        assert_eq!(triangle_barycentric_coords_checked(d1, d2, d3, Vec2::new(2.0, 2.0)), None);
        assert!(triangle_barycentric_coords_checked(a, b, c, p).is_some());
    }

    #[test]
    fn rect_helpers_and_ext_trait() {
        let r = Rect::from_coords(10.0, 20.0, 110.0, 70.0);
        assert_eq!(r.translate_x(5.0), Rect::from_coords(15.0, 20.0, 115.0, 70.0));
        assert_eq!(r.translate_y(-10.0), Rect::from_coords(10.0, 10.0, 110.0, 60.0));
        assert_eq!(r.reduce(5.0), Rect::from_coords(15.0, 25.0, 105.0, 65.0));
        assert_eq!(
            r.reduce_xy(Vec2::new(10.0, 5.0)),
            Rect::from_coords(20.0, 25.0, 100.0, 65.0)
        );

        let frac = Rect::from_coords(1.4, 2.6, 5.2, 6.8);
        assert_eq!(frac.round(), Rect::from_coords(1.0, 3.0, 5.0, 7.0));
        assert_eq!(frac.ceil(), Rect::from_coords(2.0, 3.0, 6.0, 7.0));
        assert!(r.is_finite());
        assert!(!Rect::from_coords(0.0, f32::NAN, 1.0, 1.0).is_finite());
        assert!(!Rect::from_coords(0.0, 0.0, f32::INFINITY, 1.0).is_finite());

        // Inclusive vs half-open boundary checks.
        assert!(r.contains_inclusive(Vec2::new(110.0, 70.0)));
        assert!(!r.contains_inclusive(Vec2::new(110.1, 70.0)));
        let touching = Rect::from_coords(110.0, 20.0, 150.0, 70.0);
        assert!(!r.overlaps(touching));
        assert!(r.overlaps_inclusive(touching));

        // Clamp, closest point, distance_sqr.
        assert_eq!(r.clamp_point(Vec2::new(0.0, 100.0)), Vec2::new(10.0, 70.0));
        let inside = Vec2::new(15.0, 45.0);
        assert_eq!(r.closest_point(inside, false), inside);
        assert_eq!(r.closest_point(inside, true), Vec2::new(10.0, 45.0));
        assert_eq!(r.closest_point(Vec2::new(50.0, 68.0), true), Vec2::new(50.0, 70.0));
        assert_eq!(r.distance_sqr(inside), 0.0);
        assert_eq!(r.distance_sqr(Vec2::new(7.0, 16.0)), 25.0);

        // Inverted rect clamp must not panic.
        let inv = Rect::from_coords(50.0, 50.0, 10.0, 10.0);
        let _ = inv.clamp_point(Vec2::new(30.0, 30.0));

        // Pure builders and set operations.
        assert_eq!(
            rect_from_points(Vec2::new(50.0, 80.0), Vec2::new(10.0, 20.0)),
            Rect::from_coords(10.0, 20.0, 50.0, 80.0)
        );
        assert_eq!(rect_union(r, touching), Rect::from_coords(10.0, 20.0, 150.0, 70.0));
        assert_eq!(
            rect_expand_to_include(r, Vec2::new(0.0, 100.0)),
            Rect::from_coords(0.0, 20.0, 110.0, 100.0)
        );
        assert_eq!(rect_intersection(r, touching), None);
        assert_eq!(
            rect_intersection(r, Rect::from_coords(50.0, 40.0, 200.0, 100.0)),
            Some(Rect::from_coords(50.0, 40.0, 110.0, 70.0))
        );
    }
}
