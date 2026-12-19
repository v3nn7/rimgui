// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Cubic and quadratic Bezier path tessellation and drawing helpers ported 1:1
//! from Dear ImGui's `imgui_draw.cpp`.
//!
//! Because `DrawList`'s internal path buffer is private, the `path_bezier_*`
//! functions accept the starting point `p1` explicitly (the point previously
//! appended with [`DrawList::path_line_to`]) and append all subsequent curve
//! points via [`DrawList::path_line_to`].
//!
//! Adaptive subdivision uses iterative de Casteljau splitting with a fixed
//! stack buffer, so curve tessellation performs zero heap allocations beyond
//! growing the destination path buffer on first use.

use crate::draw::DrawList;
use crate::types::{DrawFlags, IM_COL32_A_MASK, Vec2};

/// Default curve tessellation tolerance matching Dear ImGui's
/// `ImGuiStyle::CurveTessellationTol`.
pub const DEFAULT_CURVE_TESSELLATION_TOL: f32 = 1.25;

/// Maximum recursive subdivision depth matching Dear ImGui's Casteljau guard
/// (`level < 10`).
pub const MAX_BEZIER_SUBDIVISION_DEPTH: usize = 10;

/// Evaluates a cubic Bezier curve at parameter `t` in `[0, 1]`
/// (`ImBezierCubicCalc`).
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

/// Evaluates a quadratic Bezier curve at parameter `t` in `[0, 1]`
/// (`ImBezierQuadraticCalc`).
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

/// Iterative adaptive de Casteljau tessellation for a cubic Bezier curve.
///
/// Emits points strictly after `p1`, ending with `p4`, in exact traversal
/// order. Uses a bounded stack array of length
/// `MAX_BEZIER_SUBDIVISION_DEPTH + 1` (zero heap allocations).
fn tessellate_cubic_casteljau(
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    p4: Vec2,
    tess_tol: f32,
    mut emit: impl FnMut(Vec2),
) {
    assert!(
        tess_tol > 0.0,
        "curve tessellation tolerance must be > 0.0"
    );

    // Proof of bound: when popping a node of level L, at most L right-siblings
    // (at distinct levels 1..=L) remain on the stack. Since pushes only occur
    // when L < MAX_BEZIER_SUBDIVISION_DEPTH, sp + 1 <= MAX_BEZIER_SUBDIVISION_DEPTH.
    let mut stack = [(Vec2::ZERO, Vec2::ZERO, Vec2::ZERO, Vec2::ZERO, 0u8);
        MAX_BEZIER_SUBDIVISION_DEPTH + 1];
    let mut sp: usize = 1;
    stack[0] = (p1, p2, p3, p4, 0);

    while sp > 0 {
        sp -= 1;
        let (a, b, c, d, level) = stack[sp];

        // Fast-path degenerate zero-length segment (all control points identical).
        if a == b && b == c && c == d {
            emit(d);
            continue;
        }

        let dx = d.x - a.x;
        let dy = d.y - a.y;
        let d2 = ((b.x - d.x) * dy - (b.y - d.y) * dx).abs();
        let d3 = ((c.x - d.x) * dy - (c.y - d.y) * dx).abs();
        let d_sum = d2 + d3;

        if !dx.is_finite() || !dy.is_finite() || !d_sum.is_finite() {
            emit(d);
            continue;
        }

        if d_sum * d_sum < tess_tol * (dx * dx + dy * dy) {
            emit(d);
        } else if (level as usize) < MAX_BEZIER_SUBDIVISION_DEPTH {
            let p12 = (a + b) * 0.5;
            let p23 = (b + c) * 0.5;
            let p34 = (c + d) * 0.5;
            let p123 = (p12 + p23) * 0.5;
            let p234 = (p23 + p34) * 0.5;
            let p1234 = (p123 + p234) * 0.5;
            let next_level = level + 1;

            // Push right half first so left half is popped and emitted first.
            stack[sp] = (p1234, p234, p34, d, next_level);
            stack[sp + 1] = (a, p12, p123, p1234, next_level);
            sp += 2;
        } else {
            emit(d);
        }
    }
}

/// Iterative adaptive de Casteljau tessellation for a quadratic Bezier curve.
///
/// Emits points strictly after `p1`, ending with `p3`, in exact traversal
/// order. Uses a bounded stack array of length
/// `MAX_BEZIER_SUBDIVISION_DEPTH + 1` (zero heap allocations).
fn tessellate_quadratic_casteljau(
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    tess_tol: f32,
    mut emit: impl FnMut(Vec2),
) {
    assert!(
        tess_tol > 0.0,
        "curve tessellation tolerance must be > 0.0"
    );

    let mut stack = [(Vec2::ZERO, Vec2::ZERO, Vec2::ZERO, 0u8); MAX_BEZIER_SUBDIVISION_DEPTH + 1];
    let mut sp: usize = 1;
    stack[0] = (p1, p2, p3, 0);

    while sp > 0 {
        sp -= 1;
        let (a, b, c, level) = stack[sp];

        // Fast-path degenerate zero-length segment (all control points identical).
        if a == b && b == c {
            emit(c);
            continue;
        }

        let dx = c.x - a.x;
        let dy = c.y - a.y;
        let det = (b.x - c.x) * dy - (b.y - c.y) * dx;

        if !dx.is_finite() || !dy.is_finite() || !det.is_finite() {
            emit(c);
            continue;
        }

        if det * det * 4.0 < tess_tol * (dx * dx + dy * dy) {
            emit(c);
        } else if (level as usize) < MAX_BEZIER_SUBDIVISION_DEPTH {
            let p12 = (a + b) * 0.5;
            let p23 = (b + c) * 0.5;
            let p123 = (p12 + p23) * 0.5;
            let next_level = level + 1;

            // Push right half first so left half is popped and emitted first.
            stack[sp] = (p123, p23, c, next_level);
            stack[sp + 1] = (a, p12, p123, next_level);
            sp += 2;
        } else {
            emit(c);
        }
    }
}

/// Appends adaptively tessellated cubic Bezier points (excluding `p1`) into
/// `out` (`PathBezierCubicCurveToCasteljau`).
#[inline]
pub fn path_bezier_cubic_curve_to_casteljau(
    out: &mut Vec<Vec2>,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    p4: Vec2,
    tess_tol: f32,
) {
    tessellate_cubic_casteljau(p1, p2, p3, p4, tess_tol, |p| out.push(p));
}

/// Appends adaptively tessellated quadratic Bezier points (excluding `p1`) into
/// `out` (`PathBezierQuadraticCurveToCasteljau`).
#[inline]
pub fn path_bezier_quadratic_curve_to_casteljau(
    out: &mut Vec<Vec2>,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    tess_tol: f32,
) {
    tessellate_quadratic_casteljau(p1, p2, p3, tess_tol, |p| out.push(p));
}

/// Appends a cubic Bezier curve from `p1` to `p4` onto `draw_list`'s current
/// path using [`DEFAULT_CURVE_TESSELLATION_TOL`] when `num_segments == 0`
/// (`ImDrawList::PathBezierCubicCurveTo`).
///
/// The caller is expected to have already pushed `p1` via
/// [`DrawList::path_line_to`].
#[inline]
pub fn path_bezier_cubic_curve_to(
    draw_list: &mut DrawList,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    p4: Vec2,
    num_segments: usize,
) {
    path_bezier_cubic_curve_to_ex(
        draw_list,
        p1,
        p2,
        p3,
        p4,
        num_segments,
        DEFAULT_CURVE_TESSELLATION_TOL,
    );
}

/// Appends a cubic Bezier curve from `p1` to `p4` onto `draw_list`'s current
/// path with an explicit tessellation tolerance for adaptive mode
/// (`num_segments == 0`).
pub fn path_bezier_cubic_curve_to_ex(
    draw_list: &mut DrawList,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    p4: Vec2,
    num_segments: usize,
    tess_tol: f32,
) {
    if num_segments == 0 {
        tessellate_cubic_casteljau(p1, p2, p3, p4, tess_tol, |p| draw_list.path_line_to(p));
    } else {
        let t_step = 1.0 / num_segments as f32;
        for i_step in 1..=num_segments {
            draw_list.path_line_to(bezier_cubic_calc(p1, p2, p3, p4, t_step * i_step as f32));
        }
    }
}

/// Appends a quadratic Bezier curve from `p1` to `p3` onto `draw_list`'s
/// current path using [`DEFAULT_CURVE_TESSELLATION_TOL`] when
/// `num_segments == 0` (`ImDrawList::PathBezierQuadraticCurveTo`).
///
/// The caller is expected to have already pushed `p1` via
/// [`DrawList::path_line_to`].
#[inline]
pub fn path_bezier_quadratic_curve_to(
    draw_list: &mut DrawList,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    num_segments: usize,
) {
    path_bezier_quadratic_curve_to_ex(
        draw_list,
        p1,
        p2,
        p3,
        num_segments,
        DEFAULT_CURVE_TESSELLATION_TOL,
    );
}

/// Appends a quadratic Bezier curve from `p1` to `p3` onto `draw_list`'s
/// current path with an explicit tessellation tolerance for adaptive mode
/// (`num_segments == 0`).
pub fn path_bezier_quadratic_curve_to_ex(
    draw_list: &mut DrawList,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    num_segments: usize,
    tess_tol: f32,
) {
    if num_segments == 0 {
        tessellate_quadratic_casteljau(p1, p2, p3, tess_tol, |p| draw_list.path_line_to(p));
    } else {
        let t_step = 1.0 / num_segments as f32;
        for i_step in 1..=num_segments {
            draw_list.path_line_to(bezier_quadratic_calc(p1, p2, p3, t_step * i_step as f32));
        }
    }
}

/// Draws an auto-tessellated cubic Bezier curve onto `draw_list`
/// (`ImDrawList::AddBezierCubic` with `num_segments = 0`).
#[inline]
pub fn add_bezier_cubic(
    draw_list: &mut DrawList,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    p4: Vec2,
    col: u32,
    thickness: f32,
) {
    add_bezier_cubic_ex(draw_list, p1, p2, p3, p4, col, thickness, 0);
}

/// Draws a cubic Bezier curve onto `draw_list` with an explicit segment count
/// (`0` enables adaptive de Casteljau tessellation)
/// (`ImDrawList::AddBezierCubic`).
#[allow(clippy::too_many_arguments)]
pub fn add_bezier_cubic_ex(
    draw_list: &mut DrawList,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    p4: Vec2,
    col: u32,
    thickness: f32,
    num_segments: usize,
) {
    if (col & IM_COL32_A_MASK) == 0 {
        return;
    }
    draw_list.path_line_to(p1);
    path_bezier_cubic_curve_to(draw_list, p1, p2, p3, p4, num_segments);
    draw_list.path_stroke(col, DrawFlags::NONE, thickness);
}

/// Draws an auto-tessellated quadratic Bezier curve onto `draw_list`
/// (`ImDrawList::AddBezierQuadratic` with `num_segments = 0`).
#[inline]
pub fn add_bezier_quadratic(
    draw_list: &mut DrawList,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    col: u32,
    thickness: f32,
) {
    add_bezier_quadratic_ex(draw_list, p1, p2, p3, col, thickness, 0);
}

/// Draws a quadratic Bezier curve onto `draw_list` with an explicit segment
/// count (`0` enables adaptive de Casteljau tessellation)
/// (`ImDrawList::AddBezierQuadratic`).
pub fn add_bezier_quadratic_ex(
    draw_list: &mut DrawList,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    col: u32,
    thickness: f32,
    num_segments: usize,
) {
    if (col & IM_COL32_A_MASK) == 0 {
        return;
    }
    draw_list.path_line_to(p1);
    path_bezier_quadratic_curve_to(draw_list, p1, p2, p3, num_segments);
    draw_list.path_stroke(col, DrawFlags::NONE, thickness);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{IM_COL32_BLACK_TRANS, IM_COL32_WHITE, im_col32};

    fn assert_vec2_near(a: Vec2, b: Vec2, eps: f32) {
        assert!(
            (a.x - b.x).abs() <= eps && (a.y - b.y).abs() <= eps,
            "expected {a:?} ~= {b:?} (eps={eps})"
        );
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

    #[test]
    fn bezier_cubic_calc_endpoints_and_midpoint() {
        let p1 = Vec2::new(0.0, 0.0);
        let p2 = Vec2::new(10.0, 40.0);
        let p3 = Vec2::new(50.0, 40.0);
        let p4 = Vec2::new(60.0, 0.0);
        assert_vec2_near(bezier_cubic_calc(p1, p2, p3, p4, 0.0), p1, 1e-6);
        assert_vec2_near(bezier_cubic_calc(p1, p2, p3, p4, 1.0), p4, 1e-6);
        // At t=0.5: (p1 + 3*p2 + 3*p3 + p4) / 8 = (30, 30)
        assert_vec2_near(
            bezier_cubic_calc(p1, p2, p3, p4, 0.5),
            Vec2::new(30.0, 30.0),
            1e-5,
        );
    }

    #[test]
    fn bezier_quadratic_calc_endpoints_and_midpoint() {
        let p1 = Vec2::new(0.0, 0.0);
        let p2 = Vec2::new(20.0, 40.0);
        let p3 = Vec2::new(40.0, 0.0);
        assert_vec2_near(bezier_quadratic_calc(p1, p2, p3, 0.0), p1, 1e-6);
        assert_vec2_near(bezier_quadratic_calc(p1, p2, p3, 1.0), p3, 1e-6);
        // At t=0.5: (p1 + 2*p2 + p3) / 4 = (20, 20)
        assert_vec2_near(
            bezier_quadratic_calc(p1, p2, p3, 0.5),
            Vec2::new(20.0, 20.0),
            1e-5,
        );
    }

    #[test]
    fn cubic_casteljau_straight_line_single_segment() {
        let mut pts = Vec::new();
        let p1 = Vec2::new(0.0, 0.0);
        let p2 = Vec2::new(20.0, 10.0);
        let p3 = Vec2::new(40.0, 20.0);
        let p4 = Vec2::new(60.0, 30.0);
        path_bezier_cubic_curve_to_casteljau(&mut pts, p1, p2, p3, p4, DEFAULT_CURVE_TESSELLATION_TOL);
        assert_eq!(pts, vec![p4]);
    }

    #[test]
    fn cubic_casteljau_subdivides_and_matches_bounds() {
        let p1 = Vec2::new(0.0, 0.0);
        let p2 = Vec2::new(0.0, 100.0);
        let p3 = Vec2::new(100.0, -100.0);
        let p4 = Vec2::new(100.0, 0.0);

        let mut coarse = Vec::new();
        path_bezier_cubic_curve_to_casteljau(&mut coarse, p1, p2, p3, p4, 4.0);
        let mut default_pts = Vec::new();
        path_bezier_cubic_curve_to_casteljau(
            &mut default_pts,
            p1,
            p2,
            p3,
            p4,
            DEFAULT_CURVE_TESSELLATION_TOL,
        );
        let mut fine = Vec::new();
        path_bezier_cubic_curve_to_casteljau(&mut fine, p1, p2, p3, p4, 0.2);

        assert!(default_pts.len() > 2);
        assert!(default_pts.len() > coarse.len());
        assert!(fine.len() > default_pts.len());
        assert_eq!(*default_pts.last().unwrap(), p4);
        assert_eq!(*fine.last().unwrap(), p4);

        // Convex hull property: every tessellated point stays within control point bounds.
        for &p in &fine {
            assert!((0.0..=100.0).contains(&p.x), "x out of hull: {}", p.x);
            assert!((-100.0..=100.0).contains(&p.y), "y out of hull: {}", p.y);
        }
    }

    #[test]
    fn cubic_casteljau_coincident_and_closed_loop() {
        let p = Vec2::new(10.0, 20.0);
        let mut pts = Vec::new();
        path_bezier_cubic_curve_to_casteljau(&mut pts, p, p, p, p, DEFAULT_CURVE_TESSELLATION_TOL);
        assert_eq!(pts, vec![p]);

        // Closed loop where p1 == p4 but handles pull outward.
        pts.clear();
        path_bezier_cubic_curve_to_casteljau(
            &mut pts,
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 80.0),
            Vec2::new(80.0, 80.0),
            Vec2::new(0.0, 0.0),
            DEFAULT_CURVE_TESSELLATION_TOL,
        );
        assert!(pts.len() > 2);
        assert_eq!(*pts.last().unwrap(), Vec2::new(0.0, 0.0));
        assert!(pts.iter().any(|pt| pt.y > 40.0));
    }

    #[test]
    fn quadratic_casteljau_straight_line_and_curve() {
        let mut pts = Vec::new();
        let p1 = Vec2::new(0.0, 0.0);
        let p2 = Vec2::new(50.0, 25.0);
        let p3 = Vec2::new(100.0, 50.0);
        path_bezier_quadratic_curve_to_casteljau(&mut pts, p1, p2, p3, DEFAULT_CURVE_TESSELLATION_TOL);
        assert_eq!(pts, vec![p3]);

        // Curved quadratic arc.
        let p2_curved = Vec2::new(50.0, 120.0);
        let mut coarse = Vec::new();
        let mut fine = Vec::new();
        path_bezier_quadratic_curve_to_casteljau(&mut coarse, p1, p2_curved, p3, 4.0);
        path_bezier_quadratic_curve_to_casteljau(&mut fine, p1, p2_curved, p3, 0.25);
        assert!(coarse.len() > 2);
        assert!(fine.len() > coarse.len());
        assert_eq!(*coarse.last().unwrap(), p3);
        assert_eq!(*fine.last().unwrap(), p3);

        // X should increase monotonically along this symmetric arc.
        let mut prev_x = p1.x;
        for &pt in &fine {
            assert!(pt.x > prev_x, "expected monotonic x: {prev_x} -> {}", pt.x);
            prev_x = pt.x;
        }
    }

    #[test]
    fn quadratic_casteljau_coincident_and_closed_loop() {
        let p = Vec2::new(5.0, -3.0);
        let mut pts = Vec::new();
        path_bezier_quadratic_curve_to_casteljau(
            &mut pts,
            p,
            p,
            p,
            DEFAULT_CURVE_TESSELLATION_TOL,
        );
        assert_eq!(pts, vec![p]);

        // Folded loop where p1 == p3.
        pts.clear();
        path_bezier_quadratic_curve_to_casteljau(
            &mut pts,
            Vec2::new(0.0, 0.0),
            Vec2::new(60.0, 60.0),
            Vec2::new(0.0, 0.0),
            DEFAULT_CURVE_TESSELLATION_TOL,
        );
        assert!(pts.len() >= 2);
        assert_eq!(*pts.last().unwrap(), Vec2::new(0.0, 0.0));
        assert!(pts.iter().any(|pt| pt.x >= 29.0 && pt.y >= 29.0));
    }

    #[test]
    fn fixed_num_segments_emits_exact_count_and_matches_calc() {
        let p1 = Vec2::new(0.0, 0.0);
        let p2 = Vec2::new(10.0, 50.0);
        let p3 = Vec2::new(60.0, -30.0);
        let p4 = Vec2::new(90.0, 20.0);

        let mut list_adaptive = DrawList::new();
        let mut list_fixed = DrawList::new();

        for segs in [1usize, 4, 16] {
            list_fixed.clear();
            add_bezier_cubic_ex(&mut list_fixed, p1, p2, p3, p4, IM_COL32_WHITE, 1.0, segs);
            assert_indices_valid(&list_fixed);
            // Anti-aliased thin polyline emits (segs + 1) * 3 vertices.
            assert_eq!(list_fixed.vtx_buffer.len(), (segs + 1) * 3);
            assert_eq!(list_fixed.idx_buffer.len(), segs * 12);
        }

        // Quadratic fixed segments.
        for segs in [1usize, 3, 12] {
            list_adaptive.clear();
            add_bezier_quadratic_ex(&mut list_adaptive, p1, p2, p4, IM_COL32_WHITE, 1.0, segs);
            assert_indices_valid(&list_adaptive);
            assert_eq!(list_adaptive.vtx_buffer.len(), (segs + 1) * 3);
            assert_eq!(list_adaptive.idx_buffer.len(), segs * 12);
        }
    }

    #[test]
    fn add_bezier_transparent_color_is_noop() {
        let mut list = DrawList::new();
        let p1 = Vec2::new(0.0, 0.0);
        let p2 = Vec2::new(20.0, 40.0);
        let p3 = Vec2::new(60.0, -20.0);
        let p4 = Vec2::new(80.0, 10.0);

        add_bezier_cubic(&mut list, p1, p2, p3, p4, IM_COL32_BLACK_TRANS, 2.0);
        add_bezier_quadratic(&mut list, p1, p2, p4, im_col32(255, 0, 0, 0), 2.0);
        assert!(list.vtx_buffer.is_empty());
        assert!(list.idx_buffer.is_empty());
        assert!(list.cmd_buffer.is_empty());
    }

    #[test]
    fn add_bezier_and_chained_paths_emit_valid_geometry() {
        let mut list = DrawList::new();
        let p1 = Vec2::new(10.0, 10.0);
        let p2 = Vec2::new(30.0, 80.0);
        let p3 = Vec2::new(90.0, -40.0);
        let p4 = Vec2::new(120.0, 30.0);
        let p5 = Vec2::new(160.0, 90.0);
        let p6 = Vec2::new(200.0, 10.0);

        add_bezier_cubic(&mut list, p1, p2, p3, p4, IM_COL32_WHITE, 2.5);
        assert!(!list.vtx_buffer.is_empty());
        assert!(!list.idx_buffer.is_empty());
        assert_eq!(list.cmd_buffer[0].elem_count as usize, list.idx_buffer.len());
        assert_indices_valid(&list);

        add_bezier_quadratic(&mut list, p4, p5, p6, IM_COL32_WHITE, 1.0);
        assert_indices_valid(&list);

        // Chained curve segments on a single path.
        list.clear();
        list.path_line_to(p1);
        path_bezier_cubic_curve_to(&mut list, p1, p2, p3, p4, 0);
        path_bezier_quadratic_curve_to(&mut list, p4, p5, p6, 0);
        list.path_stroke(IM_COL32_WHITE, DrawFlags::NONE, 1.5);
        assert!(!list.vtx_buffer.is_empty());
        assert_eq!(list.cmd_buffer[0].elem_count as usize, list.idx_buffer.len());
        assert_indices_valid(&list);
    }

    #[test]
    fn casteljau_reuses_buffer_without_realloc() {
        let mut buf = Vec::new();
        let p1 = Vec2::new(0.0, 0.0);
        let p2 = Vec2::new(0.0, 100.0);
        let p3 = Vec2::new(100.0, -100.0);
        let p4 = Vec2::new(100.0, 0.0);

        path_bezier_cubic_curve_to_casteljau(&mut buf, p1, p2, p3, p4, DEFAULT_CURVE_TESSELLATION_TOL);
        let cap = buf.capacity();
        assert!(cap > 0);
        buf.clear();
        path_bezier_cubic_curve_to_casteljau(&mut buf, p1, p2, p3, p4, DEFAULT_CURVE_TESSELLATION_TOL);
        assert_eq!(buf.capacity(), cap);
    }

    #[test]
    fn non_finite_inputs_terminate_and_emit_endpoint() {
        let p_nan = Vec2::new(f32::NAN, 0.0);
        let p_end = Vec2::new(10.0, 20.0);

        let mut pts = Vec::new();
        path_bezier_cubic_curve_to_casteljau(
            &mut pts,
            Vec2::ZERO,
            p_nan,
            Vec2::new(5.0, 5.0),
            p_end,
            DEFAULT_CURVE_TESSELLATION_TOL,
        );
        assert_eq!(pts, vec![p_end]);

        pts.clear();
        path_bezier_quadratic_curve_to_casteljau(
            &mut pts,
            Vec2::ZERO,
            p_nan,
            p_end,
            DEFAULT_CURVE_TESSELLATION_TOL,
        );
        assert_eq!(pts, vec![p_end]);
    }

    #[test]
    #[should_panic(expected = "curve tessellation tolerance must be > 0.0")]
    fn cubic_zero_tess_tol_panics() {
        let mut pts = Vec::new();
        path_bezier_cubic_curve_to_casteljau(&mut pts, Vec2::ZERO, Vec2::ONE, Vec2::ONE, Vec2::ZERO, 0.0);
    }

    #[test]
    #[should_panic(expected = "curve tessellation tolerance must be > 0.0")]
    fn quadratic_negative_tess_tol_panics() {
        let mut pts = Vec::new();
        path_bezier_quadratic_curve_to_casteljau(&mut pts, Vec2::ZERO, Vec2::ONE, Vec2::ZERO, -1.0);
    }
}
