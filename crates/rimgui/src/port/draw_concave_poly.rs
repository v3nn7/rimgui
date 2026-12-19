// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure safe Rust ear-clipping concave polygon triangulator with hole bridging
//! and anti-aliased `DrawList` emission matching Dear ImGui's
//! `ImDrawList::AddConcavePolyFilled`.
//!
//! # Coordinate & Winding Convention
//!
//! Consistent with [`crate::draw::DrawList::add_convex_poly_filled`] and
//! RimGui's screen-space coordinates (`+X` right, `+Y` down):
//!
//! - [`WindingOrder::Clockwise`] has **positive** [`signed_area`] (`> 0`).
//! - [`WindingOrder::CounterClockwise`] has **negative** [`signed_area`] (`< 0`).
//! - Outer polygon rings are normalized to **clockwise**.
//! - Hole rings are normalized to **counter-clockwise**.
//! - Every emitted triangle has clockwise winding (`cross2(a, b, c) > 0`).
//!
//! Note that the exact same mathematical shoelace formula yields positive
//! values for counter-clockwise polygons in standard Y-up Cartesian coordinates.
//!
//! # Features
//!
//! - `f64`-backed orientation, area, and intersection predicates for stability
//!   on large screen offsets and thin polygons.
//! - Winding inspection & normalization ([`WindingOrder`], [`signed_area`],
//!   [`normalize_winding`], [`normalize_winding_in_place`]).
//! - Convexity, simplicity, and self-intersection diagnostics ([`is_convex`],
//!   [`is_simple_polygon`], [`find_self_intersections`]).
//! - David Eberly's hole-bridging algorithm with right-to-left sorting and
//!   shared-corner angular sector disambiguation ([`bridge_hole`],
//!   [`bridge_holes`]).
//! - Multi-pass ear-clipping triangulator ([`triangulate_ear_clipping`],
//!   [`triangulate_with_holes`]) returning non-inverted clockwise triangles.
//! - Direct [`DrawList`] emission with anti-aliased outer and hole fringes
//!   matching Dear ImGui's `IM_FIXNORMAL2F` miter clamping
//!   ([`add_concave_poly_filled`], [`add_poly_with_holes_filled`]).
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, and zero
//! `Rc<RefCell>`.

use core::cmp::Ordering;
use core::fmt;

use crate::draw::{DrawList, DrawListFlags};
use crate::types::{DrawFlags, IM_COL32_A_MASK, Vec2};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default geometric tolerance for orientation, collinearity, and intersection
/// predicates in `f64` precision.
pub const DEFAULT_GEOM_EPS: f64 = 1e-6;

/// Relative scale factor applied to a polygon's bounding-box squared diagonal
/// when computing an adaptive area epsilon for ear clipping.
const RELATIVE_AREA_EPS: f64 = 1e-12;

/// Distance tolerance below which two vertices are treated as coincident.
const COINCIDENT_EPS: f64 = 1e-9;

/// Maximum inverse squared normal length used by Dear ImGui's `IM_FIXNORMAL2F`
/// (`IM_FIXNORMAL2F_MAX_INVLEN2`).
const FIX_NORMAL_MAX_INV_LEN2: f32 = 100.0;

/// Minimum squared normal length below which `fix_normal_2f` leaves the input
/// unchanged (matches [`crate::draw`]).
const FIX_NORMAL_MIN_LEN2: f32 = 0.000_001;

// ---------------------------------------------------------------------------
// Public data types
// ---------------------------------------------------------------------------

/// Orientation of a closed 2D polygon ring in screen coordinates (`+X` right,
/// `+Y` down).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum WindingOrder {
    /// Clockwise on screen (`signed_area > 0`). Default for outer boundaries
    /// and emitted triangles.
    Clockwise,
    /// Counter-clockwise on screen (`signed_area < 0`). Default for hole
    /// boundaries.
    CounterClockwise,
    /// Zero or near-zero signed area (fewer than 3 vertices, collinear, or
    /// self-canceling polygon).
    Degenerate,
}

impl WindingOrder {
    /// Returns the opposite non-degenerate winding order.
    ///
    /// [`Self::Degenerate`] maps to itself.
    #[inline]
    pub const fn reversed(self) -> Self {
        match self {
            Self::Clockwise => Self::CounterClockwise,
            Self::CounterClockwise => Self::Clockwise,
            Self::Degenerate => Self::Degenerate,
        }
    }

    /// Returns `true` if this winding order is [`Self::Degenerate`].
    #[inline]
    pub const fn is_degenerate(self) -> bool {
        matches!(self, Self::Degenerate)
    }

    /// Returns the numeric sign of this winding order (`+1.0`, `-1.0`, or
    /// `0.0`).
    #[inline]
    pub const fn sign(self) -> f32 {
        match self {
            Self::Clockwise => 1.0,
            Self::CounterClockwise => -1.0,
            Self::Degenerate => 0.0,
        }
    }
}

/// Errors returned by hole-bridging and polygon triangulation routines.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum TriangulationError {
    /// The input contour contains fewer than 3 vertices.
    TooFewVertices,
    /// At least one input vertex contains a `NaN` or infinite coordinate.
    NonFiniteVertex,
    /// The polygon has zero (or near-zero) net area and cannot be
    /// triangulated cleanly.
    DegeneratePolygon,
    /// The polygon boundary intersects itself and is not a simple polygon.
    SelfIntersecting,
    /// No valid mutually visible bridge could be established between a hole
    /// and the outer boundary.
    HoleBridgeFailed,
    /// Ear clipping could not find a valid ear before reducing the ring to a
    /// single triangle (typically caused by self-intersection or extreme
    /// degeneracy).
    EarClippingStalled,
}

impl fmt::Display for TriangulationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewVertices => f.write_str("polygon has fewer than 3 vertices"),
            Self::NonFiniteVertex => f.write_str("polygon contains a non-finite vertex"),
            Self::DegeneratePolygon => f.write_str("polygon is degenerate (zero area)"),
            Self::SelfIntersecting => f.write_str("polygon boundary is self-intersecting"),
            Self::HoleBridgeFailed => f.write_str("failed to bridge hole into outer boundary"),
            Self::EarClippingStalled => {
                f.write_str("ear-clipping stalled before completing triangulation")
            }
        }
    }
}

impl core::error::Error for TriangulationError {}

/// Axis-aligned bounding box of a polygon.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PolygonBounds {
    pub min: Vec2,
    pub max: Vec2,
}

impl PolygonBounds {
    /// Width (`max.x - min.x`).
    #[inline]
    pub fn width(&self) -> f32 {
        (self.max.x - self.min.x).max(0.0)
    }

    /// Height (`max.y - self.min.y`).
    #[inline]
    pub fn height(&self) -> f32 {
        (self.max.y - self.min.y).max(0.0)
    }

    /// Center point of the bounding box.
    #[inline]
    pub fn center(&self) -> Vec2 {
        Vec2::new(
            (self.min.x + self.max.x) * 0.5,
            (self.min.y + self.max.y) * 0.5,
        )
    }

    /// Squared diagonal length in `f64` precision.
    #[inline]
    pub fn diagonal_sq_f64(&self) -> f64 {
        let dx = self.max.x as f64 - self.min.x as f64;
        let dy = self.max.y as f64 - self.min.y as f64;
        dx * dx + dy * dy
    }

    /// Returns `true` if the bounds have zero width or zero height.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min.x >= self.max.x || self.min.y >= self.max.y
    }
}

/// Bridge descriptor connecting a vertex on an outer contour to the rightmost
/// vertex of a hole contour.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct HoleBridge {
    /// Vertex index inside the (CW-normalized) outer contour.
    pub outer_index: usize,
    /// Vertex index inside the (CCW-normalized) hole contour.
    pub hole_index: usize,
    /// `true` if the bridge connects directly via the horizontal ray hitting an
    /// outer vertex, `false` if selected via the reflex-vertex angle test or
    /// fallback visibility scan.
    pub direct_ray_hit: bool,
}

/// Indexed triangle mesh produced by [`triangulate_with_holes`].
///
/// Every triplet `(indices[3*i], indices[3*i+1], indices[3*i+2])` defines a
/// triangle with clockwise winding in screen coordinates (`+Y` down).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriangulationMesh {
    /// Combined vertex buffer (outer ring followed by each hole ring, without
    /// duplicating bridge vertices).
    pub vertices: Vec<Vec2>,
    /// Flat triangle index list (`len % 3 == 0`).
    pub indices: Vec<u32>,
}

impl TriangulationMesh {
    /// Creates an empty mesh.
    #[inline]
    pub const fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    /// Number of triangles stored in [`Self::indices`].
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Returns `true` when there are no triangles.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.len() < 3
    }

    /// Sum of signed areas of all triangles in `f64` precision.
    pub fn total_signed_area_f64(&self) -> f64 {
        let mut sum = 0.0_f64;
        for tri in self.indices.chunks_exact(3) {
            let a = self.vertices[tri[0] as usize];
            let b = self.vertices[tri[1] as usize];
            let c = self.vertices[tri[2] as usize];
            sum += 0.5 * cross2(a, b, c);
        }
        sum
    }

    /// Sum of absolute areas of all triangles.
    #[inline]
    pub fn total_area(&self) -> f32 {
        let mut sum = 0.0_f64;
        for tri in self.indices.chunks_exact(3) {
            let a = self.vertices[tri[0] as usize];
            let b = self.vertices[tri[1] as usize];
            let c = self.vertices[tri[2] as usize];
            sum += 0.5 * cross2(a, b, c).abs();
        }
        sum as f32
    }

    /// Smallest signed triangle area across the mesh, or `0.0` if empty.
    pub fn min_signed_triangle_area(&self) -> f32 {
        let mut min_area = f64::INFINITY;
        for tri in self.indices.chunks_exact(3) {
            let a = self.vertices[tri[0] as usize];
            let b = self.vertices[tri[1] as usize];
            let c = self.vertices[tri[2] as usize];
            let area = 0.5 * cross2(a, b, c);
            if area < min_area {
                min_area = area;
            }
        }
        if min_area.is_finite() {
            min_area as f32
        } else {
            0.0
        }
    }

    /// Returns `true` if any triangle has strictly negative signed area
    /// (inverted relative to CW screen winding).
    pub fn has_inverted_triangle(&self, eps: f64) -> bool {
        for tri in self.indices.chunks_exact(3) {
            let a = self.vertices[tri[0] as usize];
            let b = self.vertices[tri[1] as usize];
            let c = self.vertices[tri[2] as usize];
            if cross2(a, b, c) < -eps {
                return true;
            }
        }
        false
    }

    /// Checks structural invariants: index count is a multiple of 3, all
    /// indices are in bounds, all vertices are finite, and no triangle is
    /// inverted beyond `eps`.
    pub fn validate(&self, eps: f64) -> bool {
        if self.indices.len() % 3 != 0 {
            return false;
        }
        if !self.vertices.iter().all(|v| is_finite_vec2(*v)) {
            return false;
        }
        let vlen = self.vertices.len();
        if self.indices.iter().any(|&idx| (idx as usize) >= vlen) {
            return false;
        }
        !self.has_inverted_triangle(eps)
    }
}

/// Diagnostic metrics gathered during ear-clipping triangulation.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct TriangulationStats {
    /// Number of original input vertices (outer + all holes).
    pub input_vertices: usize,
    /// Number of holes bridged into the outer boundary.
    pub holes_bridged: usize,
    /// Number of collinear / duplicate vertices stripped from the active ring.
    pub simplified_vertices: usize,
    /// Number of triangles emitted.
    pub triangles_emitted: usize,
    /// Number of ear-clipping passes needed (`1` = strict pass succeeded).
    pub passes_used: u32,
    /// Number of degenerate zero-area spikes cured.
    pub spikes_cured: usize,
    /// Total time-independent iteration steps executed.
    pub iterations: usize,
    /// Signed area of the expected polygon (`|outer| - sum(|holes|)`).
    pub expected_area: f32,
    /// Sum of signed areas of the emitted triangles.
    pub triangulated_area: f32,
}

/// Styling options for [`add_concave_poly_filled_ex`] and
/// [`add_poly_with_holes_filled_ex`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ConcavePolyStyle {
    /// Packed RGBA8 fill color (`IM_COL32`).
    pub fill_col: u32,
    /// Packed RGBA8 outline color. Ignored when alpha is `0` or
    /// `stroke_thickness <= 0.0`.
    pub stroke_col: u32,
    /// Outline thickness in pixels.
    pub stroke_thickness: f32,
    /// Override anti-aliased fill fringe emission (`None` follows
    /// [`DrawListFlags::ANTI_ALIASED_FILL`]).
    pub anti_aliased: Option<bool>,
}

impl ConcavePolyStyle {
    /// Creates a solid-fill style with no border stroke.
    #[inline]
    pub const fn fill(fill_col: u32) -> Self {
        Self {
            fill_col,
            stroke_col: 0,
            stroke_thickness: 0.0,
            anti_aliased: None,
        }
    }

    /// Creates a filled-and-stroked polygon style.
    #[inline]
    pub const fn fill_and_stroke(fill_col: u32, stroke_col: u32, stroke_thickness: f32) -> Self {
        Self {
            fill_col,
            stroke_col,
            stroke_thickness,
            anti_aliased: None,
        }
    }
}

impl Default for ConcavePolyStyle {
    fn default() -> Self {
        Self::fill(0)
    }
}

// ---------------------------------------------------------------------------
// Low-level f64 geometry predicates
// ---------------------------------------------------------------------------

/// Returns `true` if both components of `v` are finite.
#[inline]
fn is_finite_vec2(v: Vec2) -> bool {
    v.x.is_finite() && v.y.is_finite()
}

/// Computes the 2D scalar cross product `(b - a) x (c - a)` in `f64`
/// precision.
///
/// Positive when `(a, b, c)` turns clockwise in screen coordinates (`+Y` down).
#[inline]
fn cross2(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    let abx = b.x as f64 - a.x as f64;
    let aby = b.y as f64 - a.y as f64;
    let acx = c.x as f64 - a.x as f64;
    let acy = c.y as f64 - a.y as f64;
    abx * acy - aby * acx
}

/// Computes the squared Euclidean distance between `a` and `b` in `f64`.
#[inline]
fn dist_sq_f64(a: Vec2, b: Vec2) -> f64 {
    let dx = b.x as f64 - a.x as f64;
    let dy = b.y as f64 - a.y as f64;
    dx * dx + dy * dy
}

/// Returns `true` if `a` and `b` are within `eps` distance of each other.
#[inline]
fn points_coincident(a: Vec2, b: Vec2, eps: f64) -> bool {
    dist_sq_f64(a, b) <= eps * eps
}

/// Matches Dear ImGui's `IM_FIXNORMAL2F` used in `DrawList`.
#[inline]
fn fix_normal_2f(nx: f32, ny: f32) -> (f32, f32) {
    let d2 = nx * nx + ny * ny;
    if d2 > FIX_NORMAL_MIN_LEN2 {
        let inv_len2 = (1.0 / d2).min(FIX_NORMAL_MAX_INV_LEN2);
        (nx * inv_len2, ny * inv_len2)
    } else {
        (nx, ny)
    }
}

/// Computes the signed area of a single triangle `(a, b, c)` in screen
/// coordinates (`> 0` for clockwise).
#[inline]
pub fn triangle_signed_area(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (0.5 * cross2(a, b, c)) as f32
}

/// Computes the unsigned area of a single triangle `(a, b, c)`.
#[inline]
pub fn triangle_area(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (0.5 * cross2(a, b, c).abs()) as f32
}

/// Returns `true` if point `p` lies inside or on the boundary of clockwise
/// triangle `(a, b, c)` within tolerance `eps`.
#[inline]
pub fn point_in_triangle_cw(p: Vec2, a: Vec2, b: Vec2, c: Vec2, eps: f64) -> bool {
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    c1 >= -eps && c2 >= -eps && c3 >= -eps
}

/// Orientation-independent point-in-triangle test (inclusive of boundary).
#[inline]
fn point_in_triangle_any(p: Vec2, a: Vec2, b: Vec2, c: Vec2, eps: f64) -> bool {
    let tri = cross2(a, b, c);
    if tri >= 0.0 {
        point_in_triangle_cw(p, a, b, c, eps)
    } else {
        point_in_triangle_cw(p, a, c, b, eps)
    }
}

/// Returns `true` if `p` lies on the closed segment `[a, b]` within `eps`.
fn point_on_segment(p: Vec2, a: Vec2, b: Vec2, eps: f64) -> bool {
    let seg_len_sq = dist_sq_f64(a, b);
    let tol = eps * seg_len_sq.sqrt().max(1.0);
    if cross2(a, b, p).abs() > tol {
        return false;
    }
    let min_x = (a.x as f64).min(b.x as f64) - eps;
    let max_x = (a.x as f64).max(b.x as f64) + eps;
    let min_y = (a.y as f64).min(b.y as f64) - eps;
    let max_y = (a.y as f64).max(b.y as f64) + eps;
    let px = p.x as f64;
    let py = p.y as f64;
    px >= min_x && px <= max_x && py >= min_y && py <= max_y
}

/// Computes segment-segment intersection parameters `(t, u)` in `[0, 1]` for
/// non-parallel segments `[a, b]` and `[c, d]`.
fn segment_intersection_params(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> Option<(f64, f64)> {
    let rx = b.x as f64 - a.x as f64;
    let ry = b.y as f64 - a.y as f64;
    let sx = d.x as f64 - c.x as f64;
    let sy = d.y as f64 - c.y as f64;
    let denom = rx * sy - ry * sx;
    if denom.abs() <= 1e-12 {
        return None;
    }
    let qpx = c.x as f64 - a.x as f64;
    let qpy = c.y as f64 - a.y as f64;
    let t = (qpx * sy - qpy * sx) / denom;
    let u = (qpx * ry - qpy * rx) / denom;
    Some((t, u))
}

/// Returns `true` if closed segments `[a, b]` and `[c, d]` intersect (including
/// proper crossings, endpoint touches, and collinear overlaps).
fn segments_intersect_inclusive(a: Vec2, b: Vec2, c: Vec2, d: Vec2, eps: f64) -> bool {
    let a_min_x = (a.x as f64).min(b.x as f64) - eps;
    let a_max_x = (a.x as f64).max(b.x as f64) + eps;
    let c_min_x = (c.x as f64).min(d.x as f64) - eps;
    let c_max_x = (c.x as f64).max(d.x as f64) + eps;
    if a_max_x < c_min_x || c_max_x < a_min_x {
        return false;
    }
    let a_min_y = (a.y as f64).min(b.y as f64) - eps;
    let a_max_y = (a.y as f64).max(b.y as f64) + eps;
    let c_min_y = (c.y as f64).min(d.y as f64) - eps;
    let c_max_y = (c.y as f64).max(d.y as f64) + eps;
    if a_max_y < c_min_y || c_max_y < a_min_y {
        return false;
    }

    let o1 = cross2(a, b, c);
    let o2 = cross2(a, b, d);
    let o3 = cross2(c, d, a);
    let o4 = cross2(c, d, b);

    let tol_ab = eps * dist_sq_f64(a, b).sqrt().max(1.0);
    let tol_cd = eps * dist_sq_f64(c, d).sqrt().max(1.0);

    if (o1 > tol_ab && o2 < -tol_ab || o1 < -tol_ab && o2 > tol_ab)
        && (o3 > tol_cd && o4 < -tol_cd || o3 < -tol_cd && o4 > tol_cd)
    {
        return true;
    }

    if o1.abs() <= tol_ab && point_on_segment(c, a, b, eps) {
        return true;
    }
    if o2.abs() <= tol_ab && point_on_segment(d, a, b, eps) {
        return true;
    }
    if o3.abs() <= tol_cd && point_on_segment(a, c, d, eps) {
        return true;
    }
    if o4.abs() <= tol_cd && point_on_segment(b, c, d, eps) {
        return true;
    }

    false
}

/// Returns `true` if open segments `(a, b)` and `(c, d)` cross strictly in
/// their interiors (sharing an endpoint does NOT count as a strict crossing).
fn segments_intersect_strict(a: Vec2, b: Vec2, c: Vec2, d: Vec2, eps: f64) -> bool {
    if let Some((t, u)) = segment_intersection_params(a, b, c, d) {
        t > eps && t < 1.0 - eps && u > eps && u < 1.0 - eps
    } else {
        false
    }
}

/// Computes an approximate intersection point of segments `[a, b]` and `[c, d]`
/// for diagnostic reporting.
fn segment_intersection_point(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> Vec2 {
    if let Some((t, _)) = segment_intersection_params(a, b, c, d) {
        let tc = t.clamp(0.0, 1.0);
        Vec2::new(
            (a.x as f64 + tc * (b.x as f64 - a.x as f64)) as f32,
            (a.y as f64 + tc * (b.y as f64 - a.y as f64)) as f32,
        )
    } else {
        // Collinear overlap fallback: return first endpoint inside the other
        // segment, or midpoint of endpoints.
        for &(p, s0, s1) in &[(c, a, b), (d, a, b), (a, c, d), (b, c, d)] {
            if point_on_segment(p, s0, s1, DEFAULT_GEOM_EPS) {
                return p;
            }
        }
        Vec2::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5)
    }
}

/// Returns the `f64` orientation scale tolerance derived from polygon bounds.
fn adaptive_area_eps(points: &[Vec2]) -> f64 {
    if let Some(bounds) = polygon_bounds(points) {
        (bounds.diagonal_sq_f64() * RELATIVE_AREA_EPS).max(1e-12)
    } else {
        1e-12
    }
}

// ---------------------------------------------------------------------------
// Polygon metrics, winding, convexity, and simplicity
// ---------------------------------------------------------------------------

/// Computes the signed area of a closed polygon in `f64` precision.
///
/// Uses the shoelace formula with origin shifting to preserve precision when
/// polygons are translated far from `(0, 0)`.
///
/// In screen coordinates (`+Y` down):
/// - Positive (`> 0`) indicates [`WindingOrder::Clockwise`].
/// - Negative (`< 0`) indicates [`WindingOrder::CounterClockwise`].
pub fn signed_area_f64(points: &[Vec2]) -> f64 {
    let n = points.len();
    if n < 3 {
        return 0.0;
    }
    let ox = points[0].x as f64;
    let oy = points[0].y as f64;
    let mut sum = 0.0_f64;
    for i in 1..(n - 1) {
        let ax = points[i].x as f64 - ox;
        let ay = points[i].y as f64 - oy;
        let bx = points[i + 1].x as f64 - ox;
        let by = points[i + 1].y as f64 - oy;
        sum += ax * by - ay * bx;
    }
    0.5 * sum
}

/// Computes the signed area of a closed polygon using the shoelace formula.
///
/// In screen coordinates (`+Y` down), clockwise polygons return positive area
/// and counter-clockwise polygons return negative area. Returns `0.0` for fewer
/// than 3 vertices.
#[inline]
pub fn signed_area(points: &[Vec2]) -> f32 {
    signed_area_f64(points) as f32
}

/// Determines the [`WindingOrder`] of a closed polygon.
pub fn winding_order(points: &[Vec2]) -> WindingOrder {
    if points.len() < 3 || !points.iter().all(|v| is_finite_vec2(*v)) {
        return WindingOrder::Degenerate;
    }
    let area = signed_area_f64(points);
    let eps = adaptive_area_eps(points);
    if area > eps {
        WindingOrder::Clockwise
    } else if area < -eps {
        WindingOrder::CounterClockwise
    } else {
        WindingOrder::Degenerate
    }
}

/// Returns a copy of `points` wound according to `target`.
///
/// If `target` is [`WindingOrder::Degenerate`] or `points` already matches
/// `target` (or is degenerate), vertices are returned in their original order.
pub fn normalize_winding(points: &[Vec2], target: WindingOrder) -> Vec<Vec2> {
    let mut out = points.to_vec();
    normalize_winding_in_place(&mut out, target);
    out
}

/// Reverses `points` in place if its current non-degenerate winding order
/// differs from `target`.
pub fn normalize_winding_in_place(points: &mut [Vec2], target: WindingOrder) {
    if target.is_degenerate() {
        return;
    }
    let current = winding_order(points);
    if !current.is_degenerate() && current != target {
        points.reverse();
    }
}

/// Computes the axis-aligned bounding box of `points`, returning `None` if empty
/// or if any coordinate is non-finite.
pub fn polygon_bounds(points: &[Vec2]) -> Option<PolygonBounds> {
    let first = *points.first()?;
    if !is_finite_vec2(first) {
        return None;
    }
    let mut min = first;
    let mut max = first;
    for &p in &points[1..] {
        if !is_finite_vec2(p) {
            return None;
        }
        min = min.min(p);
        max = max.max(p);
    }
    Some(PolygonBounds { min, max })
}

/// Computes the total perimeter length of a closed polygon.
pub fn polygon_perimeter(points: &[Vec2]) -> f32 {
    let n = points.len();
    if n < 2 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let j = if i + 1 == n { 0 } else { i + 1 };
        sum += dist_sq_f64(points[i], points[j]).sqrt();
    }
    sum as f32
}

/// Computes the area-weighted centroid of a closed polygon.
///
/// Falls back to the arithmetic mean of vertices when the polygon has zero area,
/// and returns `None` for empty or non-finite input.
pub fn polygon_centroid(points: &[Vec2]) -> Option<Vec2> {
    let n = points.len();
    if n == 0 || !points.iter().all(|v| is_finite_vec2(*v)) {
        return None;
    }
    if n < 3 {
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        for &p in points {
            sx += p.x as f64;
            sy += p.y as f64;
        }
        return Some(Vec2::new((sx / n as f64) as f32, (sy / n as f64) as f32));
    }

    let ox = points[0].x as f64;
    let oy = points[0].y as f64;
    let mut area2 = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    for i in 1..(n - 1) {
        let ax = points[i].x as f64 - ox;
        let ay = points[i].y as f64 - oy;
        let bx = points[i + 1].x as f64 - ox;
        let by = points[i + 1].y as f64 - oy;
        let cross = ax * by - ay * bx;
        area2 += cross;
        cx += (ax + bx) * cross;
        cy += (ay + by) * cross;
    }

    let eps = adaptive_area_eps(points);
    if area2.abs() <= eps * 2.0 {
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        for &p in points {
            sx += p.x as f64;
            sy += p.y as f64;
        }
        return Some(Vec2::new((sx / n as f64) as f32, (sy / n as f64) as f32));
    }

    let factor = 1.0 / (3.0 * area2);
    Some(Vec2::new(
        (ox + cx * factor) as f32,
        (oy + cy * factor) as f32,
    ))
}

/// Tests whether `point` lies inside a closed polygon using the even-odd ray
/// casting rule.
///
/// Works identically for clockwise and counter-clockwise polygons. Returns
/// `false` for fewer than 3 vertices or non-finite inputs.
pub fn point_in_polygon(point: Vec2, polygon: &[Vec2]) -> bool {
    let n = polygon.len();
    if n < 3 || !is_finite_vec2(point) {
        return false;
    }
    let px = point.x as f64;
    let py = point.y as f64;
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = polygon[i];
        let b = polygon[j];
        let ay = a.y as f64;
        let by = b.y as f64;
        if (ay > py) != (by > py) {
            let ax = a.x as f64;
            let bx = b.x as f64;
            let x_int = ax + (py - ay) * (bx - ax) / (by - ay);
            if px < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Returns `true` if `points` forms a non-degenerate convex polygon (either
/// clockwise or counter-clockwise).
///
/// Collinear intermediate vertices along straight edges are allowed; polygons
/// with fewer than 3 vertices, non-finite coordinates, zero area, or both
/// positive and negative turns return `false`.
pub fn is_convex(points: &[Vec2]) -> bool {
    let n = points.len();
    if n < 3 || !points.iter().all(|v| is_finite_vec2(*v)) {
        return false;
    }
    let eps = adaptive_area_eps(points);
    let mut sign = 0.0_f64;

    for i in 0..n {
        let a = points[i];
        let b = points[(i + 1) % n];
        let c = points[(i + 2) % n];
        let cross = cross2(a, b, c);
        if cross.abs() <= eps {
            continue;
        }
        if sign == 0.0 {
            sign = cross;
        } else if (cross > 0.0) != (sign > 0.0) {
            return false;
        }
    }

    sign != 0.0 && signed_area_f64(points).abs() > eps
}

/// Returns all pairs of non-adjacent edges `(i, j)` that intersect, along with
/// an approximate intersection coordinate.
///
/// Consecutive edges sharing a polygon vertex are not reported unless they
/// fold directly back onto each other.
pub fn find_self_intersections(points: &[Vec2]) -> Vec<(usize, usize, Vec2)> {
    let mut hits = Vec::new();
    let n = points.len();
    if n < 4 || !points.iter().all(|v| is_finite_vec2(*v)) {
        return hits;
    }
    let eps = DEFAULT_GEOM_EPS;

    for i in 0..n {
        let i_next = (i + 1) % n;
        let a = points[i];
        let b = points[i_next];

        for j in (i + 1)..n {
            let j_next = (j + 1) % n;
            // Skip adjacent edges sharing a vertex.
            if i == j || i_next == j || j_next == i {
                continue;
            }
            let c = points[j];
            let d = points[j_next];
            if segments_intersect_inclusive(a, b, c, d, eps) {
                let p = segment_intersection_point(a, b, c, d);
                hits.push((i, j, p));
            }
        }
    }

    hits
}

/// Returns `true` if `points` represents a simple (non-self-intersecting),
/// finite, non-degenerate polygon with at least 3 vertices.
///
/// Consecutive duplicate vertices are skipped when validating edges.
pub fn is_simple_polygon(points: &[Vec2]) -> bool {
    if points.len() < 3 || !points.iter().all(|v| is_finite_vec2(*v)) {
        return false;
    }

    // Deduplicate consecutive identical points for edge checking.
    let mut cleaned: Vec<Vec2> = Vec::with_capacity(points.len());
    for &p in points {
        if let Some(&prev) = cleaned.last()
            && points_coincident(prev, p, COINCIDENT_EPS)
        {
            continue;
        }
        cleaned.push(p);
    }
    while cleaned.len() >= 2 && points_coincident(cleaned[0], *cleaned.last().unwrap(), COINCIDENT_EPS)
    {
        cleaned.pop();
    }

    if cleaned.len() < 3 {
        return false;
    }
    let eps = adaptive_area_eps(&cleaned);
    if signed_area_f64(&cleaned).abs() <= eps {
        return false;
    }

    // Also reject zero-degree fold-backs between adjacent edges.
    let n = cleaned.len();
    for i in 0..n {
        let prev = cleaned[(i + n - 1) % n];
        let curr = cleaned[i];
        let next = cleaned[(i + 1) % n];
        let c = cross2(prev, curr, next);
        if c.abs() <= eps {
            let ux = prev.x as f64 - curr.x as f64;
            let uy = prev.y as f64 - curr.y as f64;
            let vx = next.x as f64 - curr.x as f64;
            let vy = next.y as f64 - curr.y as f64;
            // Dot > 0 means the two edges overlap back along the same direction.
            if ux * vx + uy * vy > 0.0 {
                return false;
            }
        }
    }

    find_self_intersections(&cleaned).is_empty()
}

/// Removes consecutive duplicate vertices (including wrap-around) and
/// nearly-collinear pass-through vertices from a closed polygon contour.
///
/// Collinear spikes (`0°` fold-backs) are preserved so callers can inspect or
/// reject them if desired.
pub fn remove_duplicate_and_collinear(points: &[Vec2], eps: f32) -> Vec<Vec2> {
    if points.is_empty() {
        return Vec::new();
    }
    let tol = eps.max(0.0) as f64;

    // Step 1: Remove consecutive duplicates.
    let mut out: Vec<Vec2> = Vec::with_capacity(points.len());
    for &p in points {
        if let Some(&prev) = out.last()
            && points_coincident(prev, p, tol.max(COINCIDENT_EPS))
        {
            continue;
        }
        out.push(p);
    }
    while out.len() >= 2
        && points_coincident(out[0], *out.last().unwrap(), tol.max(COINCIDENT_EPS))
    {
        out.pop();
    }

    // Step 2: Remove straight pass-through collinear vertices.
    if out.len() < 3 || tol <= 0.0 {
        return out;
    }

    let mut changed = true;
    while changed && out.len() >= 3 {
        changed = false;
        let mut i = 0;
        while i < out.len() && out.len() >= 3 {
            let n = out.len();
            let prev = out[(i + n - 1) % n];
            let curr = out[i];
            let next = out[(i + 1) % n];
            let seg_len = dist_sq_f64(prev, next).sqrt().max(1.0);
            if cross2(prev, curr, next).abs() <= tol * seg_len {
                let d1x = prev.x as f64 - curr.x as f64;
                let d1y = prev.y as f64 - curr.y as f64;
                let d2x = next.x as f64 - curr.x as f64;
                let d2y = next.y as f64 - curr.y as f64;
                if d1x * d2x + d1y * d2y < 0.0 {
                    out.remove(i);
                    changed = true;
                    continue;
                }
            }
            i += 1;
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Local cone / visibility helpers shared by bridging & ear clipping
// ---------------------------------------------------------------------------

/// Returns `true` if the segment from `ring_pos` to `target` lies strictly
/// inside the local interior angular cone of vertex `ring_pos` in a CW ring
/// (screen coords, `+Y` down).
#[inline]
fn locally_inside_cw(prev: Vec2, curr: Vec2, next: Vec2, target: Vec2) -> bool {
    let c_prev = cross2(prev, curr, target);
    let c_next = cross2(curr, next, target);
    let turn = cross2(prev, curr, next);
    if turn > 0.0 {
        // Convex corner: target must be to the interior (right) side of both edges.
        c_prev > 0.0 && c_next > 0.0
    } else {
        // Reflex or collinear corner: target must NOT lie in the exterior wedge.
        c_prev > 0.0 || c_next > 0.0
    }
}

/// Inclusive version of [`locally_inside_cw`] used when testing bridge rays
/// that may align with an existing edge or coincident corner.
#[inline]
fn locally_inside_cw_inclusive(prev: Vec2, curr: Vec2, next: Vec2, target: Vec2, eps: f64) -> bool {
    let c_prev = cross2(prev, curr, target);
    let c_next = cross2(curr, next, target);
    let turn = cross2(prev, curr, next);
    if turn > eps {
        c_prev >= -eps && c_next >= -eps
    } else {
        c_prev >= -eps || c_next >= -eps
    }
}

/// Returns `true` if `idx` inside a CW ring is a reflex vertex (interior angle
/// `> 180°`).
#[inline]
fn is_reflex_cw(prev: Vec2, curr: Vec2, next: Vec2, eps: f64) -> bool {
    cross2(prev, curr, next) < -eps
}

/// Returns `true` if segment `(a, b)` properly crosses any edge of `ring`
/// (referencing positions in `verts`), ignoring edges incident to `a` or `b`
/// by position.
fn segment_crosses_ring(verts: &[Vec2], ring: &[u32], a: Vec2, b: Vec2, eps: f64) -> bool {
    let rn = ring.len();
    for i in 0..rn {
        let p0 = verts[ring[i] as usize];
        let p1 = verts[ring[(i + 1) % rn] as usize];
        if points_coincident(p0, a, COINCIDENT_EPS)
            || points_coincident(p1, a, COINCIDENT_EPS)
            || points_coincident(p0, b, COINCIDENT_EPS)
            || points_coincident(p1, b, COINCIDENT_EPS)
        {
            continue;
        }
        if segments_intersect_strict(a, b, p0, p1, eps) {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Hole bridging (David Eberly's algorithm)
// ---------------------------------------------------------------------------

/// Finds the rightmost vertex index of a polygon ring (tie-break: minimum `y`).
fn find_rightmost_vertex(points: &[Vec2]) -> usize {
    let mut best = 0;
    for (i, &p) in points.iter().enumerate().skip(1) {
        let bp = points[best];
        if p.x > bp.x || (p.x == bp.x && p.y < bp.y) {
            best = i;
        }
    }
    best
}

/// Finds a mutually visible vertex in an active CW outer ring for the rightmost
/// vertex `m` of a CCW hole using David Eberly's horizontal ray-cast algorithm.
///
/// Returns `(outer_ring_pos, direct_ray_hit)`.
fn find_bridge_in_ring(
    verts: &[Vec2],
    outer_ring: &[u32],
    hole_ring: &[u32],
    m: Vec2,
) -> Option<(usize, bool)> {
    let n = outer_ring.len();
    if n < 3 {
        return None;
    }

    let eps = DEFAULT_GEOM_EPS;
    let mx = m.x as f64;
    let my = m.y as f64;

    // 1. Cast horizontal ray +X from `m` to find closest intersection `I` on `outer_ring`.
    let mut best_x = f64::INFINITY;
    let mut best_edge = None;
    let mut best_direct_hit = false;

    for i in 0..n {
        let j = if i + 1 == n { 0 } else { i + 1 };
        let a = verts[outer_ring[i] as usize];
        let b = verts[outer_ring[j] as usize];
        let ax = a.x as f64;
        let ay = a.y as f64;
        let bx = b.x as f64;
        let by = b.y as f64;

        // Horizontal edge collinear with the ray.
        if (ay - my).abs() <= eps && (by - my).abs() <= eps {
            let min_ex = ax.min(bx);
            if min_ex >= mx - eps && min_ex < best_x {
                best_x = min_ex;
                let hit_pos = if ax <= bx { i } else { j };
                best_edge = Some((i, j, hit_pos));
                best_direct_hit = true;
            }
            continue;
        }

        // Skip edges completely above or below `my`.
        if (ay > my && by > my) || (ay < my && by < my) {
            continue;
        }

        // For a CW outer polygon, the interior lies to the right of directed
        // edges; the ray exits through edges going downward (`ay < by` in +Y
        // down) or vertical edges at `x >= mx`.
        let t = (my - ay) / (by - ay);
        let x_int = ax + t * (bx - ax);
        if x_int < mx - eps {
            continue;
        }

        // Avoid double-counting vertices where two edges meet at `my`: only
        // accept a vertex intersection if it improves distance, or prefer
        // edges going downward.
        let hit_a = (ay - my).abs() <= eps && (ax - x_int).abs() <= eps;
        let hit_b = (by - my).abs() <= eps && (bx - x_int).abs() <= eps;

        if x_int < best_x - eps {
            best_x = x_int;
            if hit_a {
                best_edge = Some((i, j, i));
                best_direct_hit = true;
            } else if hit_b {
                best_edge = Some((i, j, j));
                best_direct_hit = true;
            } else {
                best_edge = Some((i, j, if ax >= bx { i } else { j }));
                best_direct_hit = false;
            }
        } else if (x_int - best_x).abs() <= eps && (hit_a || hit_b) {
            let v_pos = if hit_a { i } else { j };
            let prev = verts[outer_ring[(v_pos + n - 1) % n] as usize];
            let curr = verts[outer_ring[v_pos] as usize];
            let next = verts[outer_ring[(v_pos + 1) % n] as usize];
            if locally_inside_cw_inclusive(prev, curr, next, m, eps) {
                best_edge = Some((i, j, v_pos));
                best_direct_hit = true;
            }
        }
    }

    let (_, _, p_pos) = best_edge?;

    // 2. If the ray directly struck an outer vertex `P`, verify sector ownership
    //    (crucial when multiple holes share the same corner).
    if best_direct_hit {
        let p_target = verts[outer_ring[p_pos] as usize];
        if let Some(resolved) = pick_coincident_sector(verts, outer_ring, p_target, m, eps)
            && !segment_crosses_ring(verts, outer_ring, verts[outer_ring[resolved] as usize], m, eps)
            && !segment_crosses_ring(verts, hole_ring, verts[outer_ring[resolved] as usize], m, eps)
        {
            return Some((resolved, true));
        }
        if !segment_crosses_ring(verts, outer_ring, p_target, m, eps)
            && !segment_crosses_ring(verts, hole_ring, p_target, m, eps)
        {
            return Some((p_pos, true));
        }
    }

    let p_vert = verts[outer_ring[p_pos] as usize];
    let i_pt = Vec2::new(best_x as f32, m.y);

    // 3. Check all reflex vertices of `outer_ring` inside triangle (M, I, P).
    let mut best_reflex: Option<usize> = None;
    let mut best_angle = f64::INFINITY;
    let mut best_dist_sq = f64::INFINITY;

    for r_pos in 0..n {
        let prev = verts[outer_ring[(r_pos + n - 1) % n] as usize];
        let curr = verts[outer_ring[r_pos] as usize];
        let next = verts[outer_ring[(r_pos + 1) % n] as usize];

        if points_coincident(curr, p_vert, COINCIDENT_EPS) {
            continue;
        }
        if !is_reflex_cw(prev, curr, next, 0.0) {
            continue;
        }
        if !point_in_triangle_any(curr, m, i_pt, p_vert, eps) {
            continue;
        }
        if !locally_inside_cw_inclusive(prev, curr, next, m, eps) {
            continue;
        }

        let dx = curr.x as f64 - mx;
        let dy = (curr.y as f64 - my).abs();
        let angle = dy.atan2(dx.max(0.0));
        let d2 = dist_sq_f64(m, curr);

        let better = if (angle - best_angle).abs() <= 1e-12 {
            d2 < best_dist_sq
        } else {
            angle < best_angle
        };
        if better {
            best_angle = angle;
            best_dist_sq = d2;
            best_reflex = Some(r_pos);
        }
    }

    let chosen_pos = best_reflex.unwrap_or(p_pos);
    let chosen_vert = verts[outer_ring[chosen_pos] as usize];
    let resolved = pick_coincident_sector(verts, outer_ring, chosen_vert, m, eps)
        .unwrap_or(chosen_pos);

    if !segment_crosses_ring(verts, outer_ring, verts[outer_ring[resolved] as usize], m, eps)
        && !segment_crosses_ring(verts, hole_ring, verts[outer_ring[resolved] as usize], m, eps)
    {
        return Some((resolved, false));
    }

    // 4. Fallback scan: pick closest outer ring occurrence that has a clean
    //    local sector and does not cross any outer or hole edge.
    let mut candidates: Vec<(usize, f64)> = (0..n)
        .map(|pos| (pos, dist_sq_f64(verts[outer_ring[pos] as usize], m)))
        .collect();
    candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));

    for (pos, _) in candidates {
        let prev = verts[outer_ring[(pos + n - 1) % n] as usize];
        let curr = verts[outer_ring[pos] as usize];
        let next = verts[outer_ring[(pos + 1) % n] as usize];
        if !locally_inside_cw_inclusive(prev, curr, next, m, eps) {
            continue;
        }
        if segment_crosses_ring(verts, outer_ring, curr, m, eps) {
            continue;
        }
        if segment_crosses_ring(verts, hole_ring, curr, m, eps) {
            continue;
        }
        return Some((pos, false));
    }

    None
}

/// Disambiguates when a vertex position appears multiple times in a bridged
/// outer ring by selecting the copy whose local angular sector contains `target`.
fn pick_coincident_sector(
    verts: &[Vec2],
    ring: &[u32],
    pos_coord: Vec2,
    target: Vec2,
    eps: f64,
) -> Option<usize> {
    let n = ring.len();
    let mut fallback = None;
    for i in 0..n {
        let curr = verts[ring[i] as usize];
        if !points_coincident(curr, pos_coord, COINCIDENT_EPS) {
            continue;
        }
        if fallback.is_none() {
            fallback = Some(i);
        }
        let prev = verts[ring[(i + n - 1) % n] as usize];
        let next = verts[ring[(i + 1) % n] as usize];
        if locally_inside_cw(prev, curr, next, target) {
            return Some(i);
        }
        if locally_inside_cw_inclusive(prev, curr, next, target, eps) {
            fallback = Some(i);
        }
    }
    fallback
}

/// Computes the bridge descriptor connecting `outer` and `hole` without
/// allocating a merged vertex list.
///
/// `outer` is internally treated as clockwise and `hole` as counter-clockwise.
/// Returned indices correspond to those normalized orientations.
pub fn find_hole_bridge(outer: &[Vec2], hole: &[Vec2]) -> Result<HoleBridge, TriangulationError> {
    if outer.len() < 3 || hole.len() < 3 {
        return Err(TriangulationError::TooFewVertices);
    }
    if !outer.iter().all(|v| is_finite_vec2(*v)) || !hole.iter().all(|v| is_finite_vec2(*v)) {
        return Err(TriangulationError::NonFiniteVertex);
    }
    if winding_order(outer).is_degenerate() || winding_order(hole).is_degenerate() {
        return Err(TriangulationError::DegeneratePolygon);
    }

    let outer_cw = normalize_winding(outer, WindingOrder::Clockwise);
    let hole_ccw = normalize_winding(hole, WindingOrder::CounterClockwise);
    let m_idx = find_rightmost_vertex(&hole_ccw);
    let m = hole_ccw[m_idx];

    let mut verts = Vec::with_capacity(outer_cw.len() + hole_ccw.len());
    verts.extend_from_slice(&outer_cw);
    verts.extend_from_slice(&hole_ccw);

    let outer_ring: Vec<u32> = (0..outer_cw.len() as u32).collect();
    let hole_ring: Vec<u32> =
        (outer_cw.len() as u32..(outer_cw.len() + hole_ccw.len()) as u32).collect();

    let (outer_idx, direct_ray_hit) = find_bridge_in_ring(&verts, &outer_ring, &hole_ring, m)
        .ok_or(TriangulationError::HoleBridgeFailed)?;

    Ok(HoleBridge {
        outer_index: outer_idx,
        hole_index: m_idx,
        direct_ray_hit,
    })
}

/// Merges a single `hole` contour into an `outer` contour using a zero-width
/// bridge cut, returning a single clockwise polygon suitable for
/// [`triangulate_ear_clipping`].
///
/// The resulting contour contains `outer.len() + hole.len() + 2` vertices and
/// preserves the exact net area `|area(outer)| - |area(hole)|`.
pub fn bridge_hole(outer: &[Vec2], hole: &[Vec2]) -> Result<Vec<Vec2>, TriangulationError> {
    if outer.len() < 3 || hole.len() < 3 {
        return Err(TriangulationError::TooFewVertices);
    }
    if !outer.iter().all(|v| is_finite_vec2(*v)) || !hole.iter().all(|v| is_finite_vec2(*v)) {
        return Err(TriangulationError::NonFiniteVertex);
    }
    if winding_order(outer).is_degenerate() || winding_order(hole).is_degenerate() {
        return Err(TriangulationError::DegeneratePolygon);
    }

    let outer_cw = normalize_winding(outer, WindingOrder::Clockwise);
    let hole_ccw = normalize_winding(hole, WindingOrder::CounterClockwise);
    let bridge = find_hole_bridge(&outer_cw, &hole_ccw)?;

    let mut merged = Vec::with_capacity(outer_cw.len() + hole_ccw.len() + 2);
    merged.extend_from_slice(&outer_cw[..=bridge.outer_index]);
    merged.extend_from_slice(&hole_ccw[bridge.hole_index..]);
    merged.extend_from_slice(&hole_ccw[..=bridge.hole_index]);
    merged.extend_from_slice(&outer_cw[bridge.outer_index..]);
    Ok(merged)
}

/// Merges multiple `holes` into `outer` (sorted right-to-left by each hole's
/// rightmost vertex) and returns the single combined clockwise vertex ring.
pub fn bridge_holes(outer: &[Vec2], holes: &[&[Vec2]]) -> Result<Vec<Vec2>, TriangulationError> {
    if outer.len() < 3 {
        return Err(TriangulationError::TooFewVertices);
    }
    if !outer.iter().all(|v| is_finite_vec2(*v)) {
        return Err(TriangulationError::NonFiniteVertex);
    }
    if winding_order(outer).is_degenerate() {
        return Err(TriangulationError::DegeneratePolygon);
    }

    let mut verts = normalize_winding(outer, WindingOrder::Clockwise);
    let mut ring: Vec<u32> = (0..verts.len() as u32).collect();

    if holes.is_empty() {
        return Ok(verts);
    }

    let mut hole_rings = prepare_sorted_hole_rings(&mut verts, holes)?;
    for hole_ring in hole_rings.drain(..) {
        splice_hole_ring(&verts, &mut ring, &hole_ring)?;
    }

    Ok(ring.into_iter().map(|idx| verts[idx as usize]).collect())
}

/// Normalizes all non-empty holes to CCW, appends their unique vertices to
/// `verts`, and returns their index rings sorted right-to-left by rightmost
/// vertex `x` (tie-break: min `y`).
fn prepare_sorted_hole_rings(
    verts: &mut Vec<Vec2>,
    holes: &[&[Vec2]],
) -> Result<Vec<Vec<u32>>, TriangulationError> {
    struct PreparedHole {
        ring: Vec<u32>,
        max_x: f32,
        min_y_at_max_x: f32,
    }

    let mut prepared: Vec<PreparedHole> = Vec::with_capacity(holes.len());
    for &hole in holes {
        if hole.is_empty() {
            continue;
        }
        if hole.len() < 3 {
            return Err(TriangulationError::TooFewVertices);
        }
        if !hole.iter().all(|v| is_finite_vec2(*v)) {
            return Err(TriangulationError::NonFiniteVertex);
        }
        if winding_order(hole).is_degenerate() {
            return Err(TriangulationError::DegeneratePolygon);
        }

        let hole_ccw = normalize_winding(hole, WindingOrder::CounterClockwise);
        let m_idx = find_rightmost_vertex(&hole_ccw);
        let m = hole_ccw[m_idx];

        let base = verts.len() as u32;
        verts.extend_from_slice(&hole_ccw);

        // Rotate the hole index ring so the rightmost vertex sits at index 0.
        let hlen = hole_ccw.len();
        let mut ring = Vec::with_capacity(hlen);
        for k in 0..hlen {
            ring.push(base + ((m_idx + k) % hlen) as u32);
        }

        prepared.push(PreparedHole {
            ring,
            max_x: m.x,
            min_y_at_max_x: m.y,
        });
    }

    // Eberly's theorem: bridge holes strictly from right to left.
    prepared.sort_by(|a, b| {
        b.max_x
            .partial_cmp(&a.max_x)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                a.min_y_at_max_x
                    .partial_cmp(&b.min_y_at_max_x)
                    .unwrap_or(Ordering::Equal)
            })
    });

    Ok(prepared.into_iter().map(|h| h.ring).collect())
}

/// Splices a rotated CCW hole ring (whose rightmost vertex is `hole_ring[0]`)
/// into the active CW `outer_ring`.
fn splice_hole_ring(
    verts: &[Vec2],
    outer_ring: &mut Vec<u32>,
    hole_ring: &[u32],
) -> Result<(), TriangulationError> {
    let m = verts[hole_ring[0] as usize];
    let (v_pos, _) = find_bridge_in_ring(verts, outer_ring, hole_ring, m)
        .ok_or(TriangulationError::HoleBridgeFailed)?;
    let v_idx = outer_ring[v_pos];

    let mut merged = Vec::with_capacity(outer_ring.len() + hole_ring.len() + 2);
    merged.extend_from_slice(&outer_ring[..=v_pos]);
    merged.extend_from_slice(hole_ring);
    merged.push(hole_ring[0]);
    merged.push(v_idx);
    merged.extend_from_slice(&outer_ring[(v_pos + 1)..]);
    *outer_ring = merged;
    Ok(())
}

// ---------------------------------------------------------------------------
// Ear-clipping triangulator
// ---------------------------------------------------------------------------

/// Removes consecutive duplicate index entries and zero-area straight
/// pass-throughs from a working index ring without altering the caller's vertex
/// array.
fn simplify_working_ring(verts: &[Vec2], ring: &mut Vec<u32>, area_eps: f64) -> usize {
    let before = ring.len();

    // Remove consecutive coincident vertices.
    let mut i = 0;
    while i < ring.len() && ring.len() > 2 {
        let next = (i + 1) % ring.len();
        if points_coincident(
            verts[ring[i] as usize],
            verts[ring[next] as usize],
            COINCIDENT_EPS,
        ) {
            ring.remove(next);
            continue;
        }
        i += 1;
    }

    // Remove straight 180-degree collinear pass-throughs (preserving spikes).
    let mut changed = true;
    while changed && ring.len() > 3 {
        changed = false;
        let mut k = 0;
        while k < ring.len() && ring.len() > 3 {
            let n = ring.len();
            let prev = verts[ring[(k + n - 1) % n] as usize];
            let curr = verts[ring[k] as usize];
            let next = verts[ring[(k + 1) % n] as usize];
            if cross2(prev, curr, next).abs() <= area_eps {
                let d1x = prev.x as f64 - curr.x as f64;
                let d1y = prev.y as f64 - curr.y as f64;
                let d2x = next.x as f64 - curr.x as f64;
                let d2y = next.y as f64 - curr.y as f64;
                if d1x * d2x + d1y * d2y < 0.0 {
                    ring.remove(k);
                    changed = true;
                    continue;
                }
            }
            k += 1;
        }
    }

    before.saturating_sub(ring.len())
}

/// Checks whether `(prev_pos, curr_pos, next_pos)` in a CW index ring is a
/// valid ear.
fn is_ear(
    verts: &[Vec2],
    ring: &[u32],
    prev_pos: usize,
    curr_pos: usize,
    next_pos: usize,
    area_eps: f64,
    strict_boundary: bool,
) -> bool {
    let a = verts[ring[prev_pos] as usize];
    let b = verts[ring[curr_pos] as usize];
    let c = verts[ring[next_pos] as usize];

    let tri_cross = cross2(a, b, c);
    if tri_cross <= area_eps {
        return false;
    }

    // Ensure the diagonal (a, c) enters the interior cone at both endpoints
    // (critical for bridged polygons that contain duplicate vertex positions).
    let n = ring.len();
    let a_prev = verts[ring[(prev_pos + n - 1) % n] as usize];
    let c_next = verts[ring[(next_pos + 1) % n] as usize];
    if !locally_inside_cw_inclusive(a_prev, a, b, c, 0.0) {
        return false;
    }
    if !locally_inside_cw_inclusive(b, c, c_next, a, 0.0) {
        return false;
    }

    // Precompute AABB for quick rejection of distant vertices.
    let min_x = (a.x as f64).min(b.x as f64).min(c.x as f64);
    let max_x = (a.x as f64).max(b.x as f64).max(c.x as f64);
    let min_y = (a.y as f64).min(b.y as f64).min(c.y as f64);
    let max_y = (a.y as f64).max(b.y as f64).max(c.y as f64);

    let pt_eps = if strict_boundary { 1e-9 } else { -1e-9 };

    for (k, &v_idx) in ring.iter().enumerate() {
        if k == prev_pos || k == curr_pos || k == next_pos {
            continue;
        }
        let p = verts[v_idx as usize];
        let px = p.x as f64;
        let py = p.y as f64;
        if px < min_x - 1e-9 || px > max_x + 1e-9 || py < min_y - 1e-9 || py > max_y + 1e-9 {
            continue;
        }
        // Bridge endpoints share coordinates with outer/hole vertices.
        if points_coincident(p, a, COINCIDENT_EPS)
            || points_coincident(p, b, COINCIDENT_EPS)
            || points_coincident(p, c, COINCIDENT_EPS)
        {
            continue;
        }
        if point_in_triangle_cw(p, a, b, c, pt_eps) {
            return false;
        }
    }

    true
}

/// Removes local zero-area degenerate spikes (`prev == next` or collinear
/// backtrack) from a working ring.
fn cure_degenerate_spikes(verts: &[Vec2], ring: &mut Vec<u32>, area_eps: f64) -> usize {
    let mut cured = 0;
    let mut i = 0;
    while i < ring.len() && ring.len() > 3 {
        let n = ring.len();
        let prev_pos = (i + n - 1) % n;
        let next_pos = (i + 1) % n;
        let a = verts[ring[prev_pos] as usize];
        let b = verts[ring[i] as usize];
        let c = verts[ring[next_pos] as usize];

        let coincident_ac = points_coincident(a, c, COINCIDENT_EPS);
        let collinear_spike = cross2(a, b, c).abs() <= area_eps && {
            let d1x = a.x as f64 - b.x as f64;
            let d1y = a.y as f64 - b.y as f64;
            let d2x = c.x as f64 - b.x as f64;
            let d2y = c.y as f64 - b.y as f64;
            d1x * d2x + d1y * d2y >= 0.0
        };

        if coincident_ac || collinear_spike {
            ring.remove(i);
            cured += 1;
            continue;
        }
        i += 1;
    }
    cured
}

/// Core multi-pass ear clipper operating on a CW index ring referencing `verts`.
fn ear_clip_ring(
    verts: &[Vec2],
    mut ring: Vec<u32>,
    out_indices: &mut Vec<u32>,
    stats: &mut TriangulationStats,
) -> Result<(), TriangulationError> {
    let area_eps = adaptive_area_eps(verts);
    stats.simplified_vertices += simplify_working_ring(verts, &mut ring, area_eps);

    if ring.len() < 3 {
        return Err(TriangulationError::TooFewVertices);
    }

    let expected_tris = ring.len().saturating_sub(2);
    out_indices.reserve(expected_tris * 3);

    let mut pass = 0_u32;
    let mut cursor = 0_usize;

    while ring.len() > 3 {
        let n = ring.len();
        let (eps, strict_boundary) = match pass {
            0 => (area_eps, true),
            1 => (area_eps * 0.01, true),
            _ => (0.0, false),
        };

        let mut clipped = false;
        for step in 0..n {
            stats.iterations += 1;
            let curr_pos = (cursor + step) % n;
            let prev_pos = (curr_pos + n - 1) % n;
            let next_pos = (curr_pos + 1) % n;

            if is_ear(verts, &ring, prev_pos, curr_pos, next_pos, eps, strict_boundary) {
                out_indices.push(ring[prev_pos]);
                out_indices.push(ring[curr_pos]);
                out_indices.push(ring[next_pos]);
                stats.triangles_emitted += 1;

                ring.remove(curr_pos);
                let new_n = ring.len();
                cursor = if curr_pos >= new_n { 0 } else { curr_pos };
                clipped = true;
                break;
            }
        }

        if clipped {
            // Reset to strict pass once progress resumes.
            continue;
        }

        let cured = cure_degenerate_spikes(verts, &mut ring, area_eps);
        if cured > 0 {
            stats.spikes_cured += cured;
            cursor = 0;
            continue;
        }

        if pass < 2 {
            pass += 1;
            stats.passes_used = stats.passes_used.max(pass + 1);
            continue;
        }

        return Err(TriangulationError::EarClippingStalled);
    }

    if stats.passes_used == 0 {
        stats.passes_used = 1;
    }

    if ring.len() == 3 {
        let a = verts[ring[0] as usize];
        let b = verts[ring[1] as usize];
        let c = verts[ring[2] as usize];
        let cross = cross2(a, b, c);
        if cross > 0.0 {
            out_indices.push(ring[0]);
            out_indices.push(ring[1]);
            out_indices.push(ring[2]);
            stats.triangles_emitted += 1;
        } else if cross < -area_eps {
            // Should never happen for a valid CW ring; guard against inversion.
            return Err(TriangulationError::EarClippingStalled);
        }
        // If `cross` is effectively zero, omit the sliver triangle.
    }

    Ok(())
}

/// Triangulates a simple concave (or convex) polygon via ear clipping.
///
/// Returned indices reference `points` directly (`len % 3 == 0`). Regardless of
/// whether `points` is passed clockwise or counter-clockwise, every emitted
/// triangle is wound **clockwise** in screen coordinates (`+Y` down).
///
/// # Errors
///
/// Returns a [`TriangulationError`] if `points` has fewer than 3 vertices,
/// contains non-finite coordinates, is degenerate, or stalls due to
/// self-intersection.
pub fn triangulate_ear_clipping(points: &[Vec2]) -> Result<Vec<u32>, TriangulationError> {
    let (indices, _stats) = triangulate_ear_clipping_with_stats(points)?;
    Ok(indices)
}

/// Same as [`triangulate_ear_clipping`], also returning diagnostic
/// [`TriangulationStats`].
pub fn triangulate_ear_clipping_with_stats(
    points: &[Vec2],
) -> Result<(Vec<u32>, TriangulationStats), TriangulationError> {
    let n = points.len();
    if n < 3 {
        return Err(TriangulationError::TooFewVertices);
    }
    if !points.iter().all(|v| is_finite_vec2(*v)) {
        return Err(TriangulationError::NonFiniteVertex);
    }

    let area = signed_area_f64(points);
    let area_eps = adaptive_area_eps(points);
    if area.abs() <= area_eps {
        return Err(TriangulationError::DegeneratePolygon);
    }

    // Build ring referencing the caller's original slice indices in CW order.
    let ring: Vec<u32> = if area > 0.0 {
        (0..n as u32).collect()
    } else {
        (0..n as u32).rev().collect()
    };

    let mut stats = TriangulationStats {
        input_vertices: n,
        expected_area: area.abs() as f32,
        ..TriangulationStats::default()
    };

    let mut indices = Vec::with_capacity((n - 2) * 3);
    ear_clip_ring(points, ring, &mut indices, &mut stats)?;
    stats.triangulated_area = compute_indexed_area(points, &indices);
    Ok((indices, stats))
}

/// Triangulates an `outer` polygon with zero or more interior `holes` using
/// right-to-left Eberly hole bridging followed by ear clipping.
///
/// The outer boundary is normalized to clockwise and each hole to
/// counter-clockwise. The returned [`TriangulationMesh`] stores each unique
/// vertex only once (bridge vertices are duplicated only inside the temporary
/// index ring) and guarantees clockwise winding on every emitted triangle.
pub fn triangulate_with_holes(
    outer: &[Vec2],
    holes: &[&[Vec2]],
) -> Result<TriangulationMesh, TriangulationError> {
    let (mesh, _stats) = triangulate_with_holes_stats(outer, holes)?;
    Ok(mesh)
}

/// Same as [`triangulate_with_holes`], also returning diagnostic
/// [`TriangulationStats`].
pub fn triangulate_with_holes_stats(
    outer: &[Vec2],
    holes: &[&[Vec2]],
) -> Result<(TriangulationMesh, TriangulationStats), TriangulationError> {
    if outer.len() < 3 {
        return Err(TriangulationError::TooFewVertices);
    }
    if !outer.iter().all(|v| is_finite_vec2(*v)) {
        return Err(TriangulationError::NonFiniteVertex);
    }
    let outer_area = signed_area_f64(outer);
    if outer_area.abs() <= adaptive_area_eps(outer) {
        return Err(TriangulationError::DegeneratePolygon);
    }

    let mut vertices = normalize_winding(outer, WindingOrder::Clockwise);
    let mut ring: Vec<u32> = (0..vertices.len() as u32).collect();

    let mut expected_area = outer_area.abs();
    let mut stats = TriangulationStats {
        input_vertices: vertices.len(),
        ..TriangulationStats::default()
    };

    let hole_rings = prepare_sorted_hole_rings(&mut vertices, holes)?;
    stats.input_vertices = vertices.len();
    stats.holes_bridged = hole_rings.len();

    for hole_ring in &hole_rings {
        let mut h_area = 0.0_f64;
        let ox = vertices[hole_ring[0] as usize].x as f64;
        let oy = vertices[hole_ring[0] as usize].y as f64;
        for k in 1..(hole_ring.len() - 1) {
            let ax = vertices[hole_ring[k] as usize].x as f64 - ox;
            let ay = vertices[hole_ring[k] as usize].y as f64 - oy;
            let bx = vertices[hole_ring[k + 1] as usize].x as f64 - ox;
            let by = vertices[hole_ring[k + 1] as usize].y as f64 - oy;
            h_area += ax * by - ay * bx;
        }
        expected_area -= 0.5 * h_area.abs();
        splice_hole_ring(&vertices, &mut ring, hole_ring)?;
    }

    stats.expected_area = expected_area as f32;

    let mut indices = Vec::with_capacity(ring.len().saturating_sub(2) * 3);
    ear_clip_ring(&vertices, ring, &mut indices, &mut stats)?;
    stats.triangulated_area = compute_indexed_area(&vertices, &indices);

    Ok((TriangulationMesh { vertices, indices }, stats))
}

/// Computes total signed area of indexed triangles in `f64`, returned as `f32`.
fn compute_indexed_area(vertices: &[Vec2], indices: &[u32]) -> f32 {
    let mut sum = 0.0_f64;
    for tri in indices.chunks_exact(3) {
        let a = vertices[tri[0] as usize];
        let b = vertices[tri[1] as usize];
        let c = vertices[tri[2] as usize];
        sum += 0.5 * cross2(a, b, c);
    }
    sum as f32
}

/// Verifies that an indexed triangulation conserves `expected_area` within
/// `rel_tol` and contains no inverted or out-of-bounds triangles.
pub fn verify_triangulation(
    vertices: &[Vec2],
    indices: &[u32],
    expected_area: f32,
    abs_tol: f32,
) -> bool {
    if indices.len() % 3 != 0 || indices.is_empty() {
        return false;
    }
    let vlen = vertices.len();
    let mut sum = 0.0_f64;
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vlen || i1 >= vlen || i2 >= vlen {
            return false;
        }
        let cross = cross2(vertices[i0], vertices[i1], vertices[i2]);
        if cross < -DEFAULT_GEOM_EPS {
            return false;
        }
        sum += 0.5 * cross;
    }
    (sum - expected_area.abs() as f64).abs() <= abs_tol as f64
}

// ---------------------------------------------------------------------------
// DrawList emission helpers
// ---------------------------------------------------------------------------

/// Computes unit edge normals for a closed contour, storing `normal[i]` for
/// edge `points[i] -> points[(i + 1) % n]`.
///
/// For CW outer rings and CCW hole rings in screen coordinates (`+Y` down),
/// `(dy, -dx)` always points outward from the filled region.
fn compute_closed_edge_normals(points: &[Vec2], out: &mut Vec<Vec2>) {
    let n = points.len();
    out.clear();
    out.resize(n, Vec2::ZERO);
    for i in 0..n {
        let j = if i + 1 == n { 0 } else { i + 1 };
        let d = points[j] - points[i];
        let len_sq = d.length_sqr();
        if len_sq > 0.0 {
            let inv = len_sq.sqrt().recip();
            out[i] = Vec2::new(d.y * inv, -d.x * inv);
        }
    }
}

/// Emits a closed contour's AA inner/outer vertex pairs and fringe quads into
/// pre-reserved `DrawList` slots.
///
/// `base_vtx` is the command-relative index of the first vertex for this
/// contour.
fn emit_aa_contour(
    draw_list: &mut DrawList,
    points: &[Vec2],
    normals: &[Vec2],
    base_vtx: u32,
    col: u32,
    aa_size: f32,
) {
    let n = points.len();
    if n < 3 {
        return;
    }
    let uv = draw_list.tex_uv_white_pixel;
    let col_trans = col & !IM_COL32_A_MASK;
    let vtx_inner_idx = base_vtx;
    let vtx_outer_idx = base_vtx + 1;

    let mut i0 = n - 1;
    for i1 in 0..n {
        let avg = (normals[i0] + normals[i1]) * 0.5;
        let (mut dmx, mut dmy) = fix_normal_2f(avg.x, avg.y);
        dmx *= aa_size * 0.5;
        dmy *= aa_size * 0.5;
        let dm = Vec2::new(dmx, dmy);

        draw_list.prim_write_vtx(points[i1] - dm, uv, col);
        draw_list.prim_write_vtx(points[i1] + dm, uv, col_trans);

        let a = (i1 as u32) << 1;
        let b = (i0 as u32) << 1;
        draw_list.prim_write_idx(vtx_inner_idx + a);
        draw_list.prim_write_idx(vtx_inner_idx + b);
        draw_list.prim_write_idx(vtx_outer_idx + b);
        draw_list.prim_write_idx(vtx_outer_idx + b);
        draw_list.prim_write_idx(vtx_outer_idx + a);
        draw_list.prim_write_idx(vtx_inner_idx + a);

        i0 = i1;
    }
}

/// Returns the command-relative base vertex index immediately after calling
/// `draw_list.prim_reserve(idx_count, vtx_count)`.
#[inline]
fn reserved_base_vtx(draw_list: &DrawList, vtx_count: usize) -> u32 {
    let cmd_vtx_offset = draw_list.cmd_buffer.last().map_or(0, |c| c.vtx_offset);
    (draw_list.vtx_buffer.len() - vtx_count) as u32 - cmd_vtx_offset
}

/// Draws a filled concave (or convex) polygon matching Dear ImGui's
/// `ImDrawList::AddConcavePolyFilled`.
///
/// Accepts either clockwise or counter-clockwise input winding; the polygon is
/// normalized to clockwise internally before triangulation and anti-aliased
/// fringe emission. Silently returns when `col` is fully transparent, `points`
/// has fewer than 3 vertices, or triangulation fails.
pub fn add_concave_poly_filled(draw_list: &mut DrawList, points: &[Vec2], col: u32) {
    let style = ConcavePolyStyle::fill(col);
    add_concave_poly_filled_ex(draw_list, points, style);
}

/// Extended variant of [`add_concave_poly_filled`] supporting an optional
/// outline stroke and explicit anti-aliasing override.
pub fn add_concave_poly_filled_ex(
    draw_list: &mut DrawList,
    points: &[Vec2],
    style: ConcavePolyStyle,
) {
    let col = style.fill_col;
    let draw_fill = (col & IM_COL32_A_MASK) != 0 && points.len() >= 3;
    let draw_stroke = (style.stroke_col & IM_COL32_A_MASK) != 0
        && style.stroke_thickness > 0.0
        && points.len() >= 2;

    if !draw_fill && !draw_stroke {
        return;
    }

    if draw_fill {
        let cw = normalize_winding(points, WindingOrder::Clockwise);
        let use_aa = style
            .anti_aliased
            .unwrap_or_else(|| draw_list.flags.contains(DrawListFlags::ANTI_ALIASED_FILL));

        if is_convex(&cw) && use_aa == draw_list.flags.contains(DrawListFlags::ANTI_ALIASED_FILL) {
            draw_list.add_convex_poly_filled(&cw, col);
        } else if let Ok(indices) = triangulate_ear_clipping(&cw) {
            if !indices.is_empty() {
                if use_aa {
                    let n = cw.len();
                    let aa_size = draw_list.fringe_scale;
                    let idx_count = indices.len() + n * 6;
                    let vtx_count = n * 2;
                    let mut normals = Vec::with_capacity(n);
                    compute_closed_edge_normals(&cw, &mut normals);

                    draw_list.prim_reserve(idx_count, vtx_count);
                    let base = reserved_base_vtx(draw_list, vtx_count);
                    for &idx in &indices {
                        draw_list.prim_write_idx(base + (idx << 1));
                    }
                    emit_aa_contour(draw_list, &cw, &normals, base, col, aa_size);
                } else {
                    let uv = draw_list.tex_uv_white_pixel;
                    let idx_count = indices.len();
                    let vtx_count = cw.len();
                    draw_list.prim_reserve(idx_count, vtx_count);
                    let base = reserved_base_vtx(draw_list, vtx_count);
                    for &p in &cw {
                        draw_list.prim_write_vtx(p, uv, col);
                    }
                    for &idx in &indices {
                        draw_list.prim_write_idx(base + idx);
                    }
                }
            }
        }
    }

    if draw_stroke {
        draw_list.add_polyline(
            points,
            style.stroke_col,
            DrawFlags::CLOSED,
            style.stroke_thickness,
        );
    }
}

/// Draws a filled polygon with zero or more interior holes into `draw_list`.
///
/// The outer boundary is normalized to clockwise and each hole to
/// counter-clockwise. Anti-aliased fringes are emitted around both the outer
/// contour and every hole contour when [`DrawListFlags::ANTI_ALIASED_FILL`] is
/// enabled.
pub fn add_poly_with_holes_filled(
    draw_list: &mut DrawList,
    outer: &[Vec2],
    holes: &[&[Vec2]],
    col: u32,
) {
    let style = ConcavePolyStyle::fill(col);
    add_poly_with_holes_filled_ex(draw_list, outer, holes, style);
}

/// Extended variant of [`add_poly_with_holes_filled`] supporting optional
/// outer and hole outline strokes and explicit anti-aliasing override.
pub fn add_poly_with_holes_filled_ex(
    draw_list: &mut DrawList,
    outer: &[Vec2],
    holes: &[&[Vec2]],
    style: ConcavePolyStyle,
) {
    let col = style.fill_col;
    let has_non_empty_hole = holes.iter().any(|h| !h.is_empty());
    if !has_non_empty_hole {
        add_concave_poly_filled_ex(draw_list, outer, style);
        return;
    }

    let draw_fill = (col & IM_COL32_A_MASK) != 0 && outer.len() >= 3;
    let draw_stroke =
        (style.stroke_col & IM_COL32_A_MASK) != 0 && style.stroke_thickness > 0.0;

    if draw_fill {
        if let Ok(mesh) = triangulate_with_holes(outer, holes)
            && !mesh.indices.is_empty()
        {
            let use_aa = style
                .anti_aliased
                .unwrap_or_else(|| draw_list.flags.contains(DrawListFlags::ANTI_ALIASED_FILL));

            if use_aa {
                // Collect normalized contour ranges matching mesh.vertices layout.
                let outer_cw = normalize_winding(outer, WindingOrder::Clockwise);
                let mut contour_ranges: Vec<(usize, usize)> = Vec::with_capacity(1 + holes.len());
                contour_ranges.push((0, outer_cw.len()));
                let mut offset = outer_cw.len();
                for &hole in holes {
                    if hole.len() >= 3 {
                        contour_ranges.push((offset, hole.len()));
                        offset += hole.len();
                    }
                }

                let total_verts = mesh.vertices.len();
                let aa_size = draw_list.fringe_scale;
                let idx_count = mesh.indices.len() + total_verts * 6;
                let vtx_count = total_verts * 2;
                let mut normals = Vec::new();

                draw_list.prim_reserve(idx_count, vtx_count);
                let base = reserved_base_vtx(draw_list, vtx_count);

                // Emit solid interior triangles referencing the inner vertices.
                for &idx in &mesh.indices {
                    draw_list.prim_write_idx(base + (idx << 1));
                }

                // Emit AA fringe strips around the outer ring and every hole ring.
                for (start, len) in contour_ranges {
                    let slice = &mesh.vertices[start..(start + len)];
                    compute_closed_edge_normals(slice, &mut normals);
                    emit_aa_contour(
                        draw_list,
                        slice,
                        &normals,
                        base + ((start as u32) << 1),
                        col,
                        aa_size,
                    );
                }
            } else {
                add_triangulated_mesh_filled(draw_list, &mesh, col);
            }
        }
    }

    if draw_stroke {
        if outer.len() >= 2 {
            draw_list.add_polyline(
                outer,
                style.stroke_col,
                DrawFlags::CLOSED,
                style.stroke_thickness,
            );
        }
        for &hole in holes {
            if hole.len() >= 2 {
                draw_list.add_polyline(
                    hole,
                    style.stroke_col,
                    DrawFlags::CLOSED,
                    style.stroke_thickness,
                );
            }
        }
    }
}

/// Emits a pre-triangulated [`TriangulationMesh`] directly into `draw_list`
/// without anti-aliased fringe expansion.
pub fn add_triangulated_mesh_filled(
    draw_list: &mut DrawList,
    mesh: &TriangulationMesh,
    col: u32,
) {
    if (col & IM_COL32_A_MASK) == 0 || mesh.indices.len() < 3 || mesh.vertices.is_empty() {
        return;
    }
    let uv = draw_list.tex_uv_white_pixel;
    let idx_count = mesh.indices.len();
    let vtx_count = mesh.vertices.len();
    draw_list.prim_reserve(idx_count, vtx_count);
    let base = reserved_base_vtx(draw_list, vtx_count);
    for &p in &mesh.vertices {
        draw_list.prim_write_vtx(p, uv, col);
    }
    for &idx in &mesh.indices {
        draw_list.prim_write_idx(base + idx);
    }
}

/// Emits triangle wireframe edges for debugging/visualizing a triangulation.
pub fn draw_polygon_wireframe(
    draw_list: &mut DrawList,
    vertices: &[Vec2],
    indices: &[u32],
    col: u32,
    thickness: f32,
) {
    if (col & IM_COL32_A_MASK) == 0 || thickness <= 0.0 {
        return;
    }
    for tri in indices.chunks_exact(3) {
        let a = vertices[tri[0] as usize];
        let b = vertices[tri[1] as usize];
        let c = vertices[tri[2] as usize];
        draw_list.add_line(a, b, col, thickness);
        draw_list.add_line(b, c, col, thickness);
        draw_list.add_line(c, a, col, thickness);
    }
}

impl DrawList {
    /// Convenience method forwarding to [`add_concave_poly_filled`]
    /// (`ImDrawList::AddConcavePolyFilled`).
    #[inline]
    pub fn add_concave_poly_filled(&mut self, points: &[Vec2], col: u32) {
        add_concave_poly_filled(self, points, col);
    }

    /// Convenience method forwarding to [`add_poly_with_holes_filled`].
    #[inline]
    pub fn add_poly_with_holes_filled(
        &mut self,
        outer: &[Vec2],
        holes: &[&[Vec2]],
        col: u32,
    ) {
        add_poly_with_holes_filled(self, outer, holes, col);
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{IM_COL32_WHITE, im_col32, im_col32_a};
    use core::f32::consts::TAU;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn rect_cw(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<Vec2> {
        vec![
            Vec2::new(x0, y0),
            Vec2::new(x1, y0),
            Vec2::new(x1, y1),
            Vec2::new(x0, y1),
        ]
    }

    fn rect_ccw(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<Vec2> {
        vec![
            Vec2::new(x0, y0),
            Vec2::new(x0, y1),
            Vec2::new(x1, y1),
            Vec2::new(x1, y0),
        ]
    }

    fn regular_polygon_cw(center: Vec2, radius: f32, sides: usize) -> Vec<Vec2> {
        (0..sides)
            .map(|i| {
                let a = (i as f32 / sides as f32) * TAU;
                Vec2::new(center.x + a.cos() * radius, center.y + a.sin() * radius)
            })
            .collect()
    }

    fn star_polygon_cw(center: Vec2, r_outer: f32, r_inner: f32, points: usize) -> Vec<Vec2> {
        let total = points * 2;
        (0..total)
            .map(|i| {
                let a = (i as f32 / total as f32) * TAU;
                let r = if i % 2 == 0 { r_outer } else { r_inner };
                Vec2::new(center.x + a.cos() * r, center.y + a.sin() * r)
            })
            .collect()
    }

    fn l_shape_cw() -> Vec<Vec2> {
        vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 30.0),
            Vec2::new(30.0, 30.0),
            Vec2::new(30.0, 100.0),
            Vec2::new(0.0, 100.0),
        ]
    }

    fn u_shape_cw() -> Vec<Vec2> {
        vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(30.0, 0.0),
            Vec2::new(30.0, 70.0),
            Vec2::new(70.0, 70.0),
            Vec2::new(70.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(0.0, 100.0),
        ]
    }

    fn c_shape_cw() -> Vec<Vec2> {
        vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 25.0),
            Vec2::new(25.0, 25.0),
            Vec2::new(25.0, 75.0),
            Vec2::new(100.0, 75.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(0.0, 100.0),
        ]
    }

    fn h_shape_cw() -> Vec<Vec2> {
        vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(20.0, 0.0),
            Vec2::new(20.0, 40.0),
            Vec2::new(80.0, 40.0),
            Vec2::new(80.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(80.0, 100.0),
            Vec2::new(80.0, 60.0),
            Vec2::new(20.0, 60.0),
            Vec2::new(20.0, 100.0),
            Vec2::new(0.0, 100.0),
        ]
    }

    fn plus_shape_cw() -> Vec<Vec2> {
        vec![
            Vec2::new(30.0, 0.0),
            Vec2::new(70.0, 0.0),
            Vec2::new(70.0, 30.0),
            Vec2::new(100.0, 30.0),
            Vec2::new(100.0, 70.0),
            Vec2::new(70.0, 70.0),
            Vec2::new(70.0, 100.0),
            Vec2::new(30.0, 100.0),
            Vec2::new(30.0, 70.0),
            Vec2::new(0.0, 70.0),
            Vec2::new(0.0, 30.0),
            Vec2::new(30.0, 30.0),
        ]
    }

    fn comb_polygon_cw(teeth: usize) -> Vec<Vec2> {
        let mut pts = Vec::with_capacity(teeth * 4 + 2);
        let pitch = 20.0_f32;
        let width = teeth as f32 * pitch;
        pts.push(Vec2::new(0.0, 100.0));
        pts.push(Vec2::new(0.0, 0.0));
        for i in 0..teeth {
            let x = i as f32 * pitch;
            pts.push(Vec2::new(x + 8.0, 0.0));
            pts.push(Vec2::new(x + 8.0, 70.0));
            pts.push(Vec2::new(x + pitch, 70.0));
            pts.push(Vec2::new(x + pitch, 0.0));
        }
        pts.push(Vec2::new(width + 8.0, 0.0));
        pts.push(Vec2::new(width + 8.0, 100.0));
        pts
    }

    fn spiral_polygon_cw() -> Vec<Vec2> {
        // Closed clockwise spiral corridor.
        vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(0.0, 100.0),
            Vec2::new(0.0, 20.0),
            Vec2::new(80.0, 20.0),
            Vec2::new(80.0, 80.0),
            Vec2::new(20.0, 80.0),
            Vec2::new(20.0, 40.0),
            Vec2::new(60.0, 40.0),
            Vec2::new(60.0, 60.0),
            Vec2::new(40.0, 60.0),
            Vec2::new(40.0, 50.0),
            Vec2::new(50.0, 50.0),
            Vec2::new(50.0, 52.0),
            Vec2::new(42.0, 52.0),
            Vec2::new(42.0, 58.0),
            Vec2::new(58.0, 58.0),
            Vec2::new(58.0, 42.0),
            Vec2::new(22.0, 42.0),
            Vec2::new(22.0, 78.0),
            Vec2::new(78.0, 78.0),
            Vec2::new(78.0, 22.0),
            Vec2::new(2.0, 22.0),
            Vec2::new(2.0, 98.0),
            Vec2::new(98.0, 98.0),
            Vec2::new(98.0, 2.0),
            Vec2::new(0.0, 2.0),
        ]
    }

    fn assert_valid_triangulation(points: &[Vec2], indices: &[u32], rel_tol: f32) {
        assert_eq!(indices.len() % 3, 0, "index count must be a multiple of 3");
        assert!(!indices.is_empty(), "expected at least one triangle");
        let expected = signed_area(points).abs();
        let mut sum = 0.0_f64;
        for tri in indices.chunks_exact(3) {
            let a = points[tri[0] as usize];
            let b = points[tri[1] as usize];
            let c = points[tri[2] as usize];
            let c2 = cross2(a, b, c);
            assert!(
                c2 >= -DEFAULT_GEOM_EPS,
                "inverted triangle ({}, {}, {}): cross = {c2}",
                tri[0],
                tri[1],
                tri[2]
            );
            sum += 0.5 * c2;
        }
        let tol = (expected * rel_tol).max(1e-3);
        assert!(
            (sum as f32 - expected).abs() <= tol,
            "area not conserved: got {}, expected {} (diff {})",
            sum,
            expected,
            (sum as f32 - expected).abs()
        );
    }

    fn assert_draw_list_valid(list: &DrawList) {
        let mut total_elems = 0_usize;
        for cmd in &list.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= list.idx_buffer.len(), "cmd idx range out of bounds");
            assert_eq!(cmd.elem_count % 3, 0, "cmd elem_count must be multiple of 3");
            total_elems += cmd.elem_count as usize;
            for &idx in &list.idx_buffer[cmd.idx_offset as usize..end] {
                assert!(
                    (cmd.vtx_offset + idx) < list.vtx_buffer.len() as u32,
                    "vertex index out of bounds"
                );
            }
        }
        assert_eq!(total_elems, list.idx_buffer.len());
        for v in &list.vtx_buffer {
            assert!(
                v.pos[0].is_finite() && v.pos[1].is_finite(),
                "non-finite vertex emitted"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Winding & area tests
    // -----------------------------------------------------------------------

    #[test]
    fn winding_order_helpers() {
        assert_eq!(WindingOrder::Clockwise.reversed(), WindingOrder::CounterClockwise);
        assert_eq!(WindingOrder::CounterClockwise.reversed(), WindingOrder::Clockwise);
        assert_eq!(WindingOrder::Degenerate.reversed(), WindingOrder::Degenerate);
        assert!(WindingOrder::Degenerate.is_degenerate());
        assert!(!WindingOrder::Clockwise.is_degenerate());
        assert_eq!(WindingOrder::Clockwise.sign(), 1.0);
        assert_eq!(WindingOrder::CounterClockwise.sign(), -1.0);
        assert_eq!(WindingOrder::Degenerate.sign(), 0.0);
    }

    #[test]
    fn signed_area_and_winding_screen_coords() {
        let cw = rect_cw(0.0, 0.0, 100.0, 50.0);
        let ccw = rect_ccw(0.0, 0.0, 100.0, 50.0);
        assert!(approx_eq(signed_area(&cw), 5000.0, 1e-3));
        assert!(approx_eq(signed_area(&ccw), -5000.0, 1e-3));
        assert_eq!(winding_order(&cw), WindingOrder::Clockwise);
        assert_eq!(winding_order(&ccw), WindingOrder::CounterClockwise);

        // Degenerate inputs.
        assert_eq!(signed_area(&[]), 0.0);
        assert_eq!(signed_area(&[Vec2::ZERO, Vec2::ONE]), 0.0);
        assert_eq!(winding_order(&[]), WindingOrder::Degenerate);
        assert_eq!(
            winding_order(&[Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), Vec2::new(20.0, 0.0)]),
            WindingOrder::Degenerate
        );
    }

    #[test]
    fn signed_area_translation_precision() {
        let offset = Vec2::new(500_000.0, -300_000.0);
        let cw = rect_cw(offset.x, offset.y, offset.x + 12.0, offset.y + 8.0);
        assert!(approx_eq(signed_area(&cw), 96.0, 1e-3));
        assert_eq!(winding_order(&cw), WindingOrder::Clockwise);
    }

    #[test]
    fn normalize_winding_converts_and_preserves() {
        let cw = rect_cw(0.0, 0.0, 10.0, 20.0);
        let ccw = rect_ccw(0.0, 0.0, 10.0, 20.0);

        assert_eq!(normalize_winding(&cw, WindingOrder::Clockwise), cw);
        assert_eq!(winding_order(&normalize_winding(&ccw, WindingOrder::Clockwise)), WindingOrder::Clockwise);
        assert_eq!(winding_order(&normalize_winding(&cw, WindingOrder::CounterClockwise)), WindingOrder::CounterClockwise);
        assert_eq!(normalize_winding(&cw, WindingOrder::Degenerate), cw);
    }

    #[test]
    fn bounds_perimeter_centroid_and_point_in_polygon() {
        let sq = rect_cw(10.0, 20.0, 50.0, 40.0);
        let bounds = polygon_bounds(&sq).unwrap();
        assert_eq!(bounds.min, Vec2::new(10.0, 20.0));
        assert_eq!(bounds.max, Vec2::new(50.0, 40.0));
        assert!(approx_eq(bounds.width(), 40.0, 1e-4));
        assert!(approx_eq(bounds.height(), 20.0, 1e-4));
        assert_eq!(bounds.center(), Vec2::new(30.0, 30.0));
        assert!(!bounds.is_empty());

        assert!(approx_eq(polygon_perimeter(&sq), 120.0, 1e-4));
        let c = polygon_centroid(&sq).unwrap();
        assert!(approx_eq(c.x, 30.0, 1e-3));
        assert!(approx_eq(c.y, 30.0, 1e-3));

        assert!(point_in_polygon(Vec2::new(30.0, 30.0), &sq));
        assert!(!point_in_polygon(Vec2::new(5.0, 30.0), &sq));
        assert!(!point_in_polygon(Vec2::new(30.0, 50.0), &sq));

        // U-shape cutout point must be outside.
        let u = u_shape_cw();
        assert!(point_in_polygon(Vec2::new(15.0, 15.0), &u));
        assert!(point_in_polygon(Vec2::new(50.0, 85.0), &u));
        assert!(!point_in_polygon(Vec2::new(50.0, 30.0), &u));
    }

    #[test]
    fn is_convex_handles_convex_concave_and_collinear() {
        assert!(is_convex(&rect_cw(0.0, 0.0, 10.0, 10.0)));
        assert!(is_convex(&rect_ccw(0.0, 0.0, 10.0, 10.0)));
        assert!(is_convex(&regular_polygon_cw(Vec2::ZERO, 50.0, 7)));

        // Square with an extra midpoint along top edge is still convex.
        let sq_mid = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(5.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(0.0, 10.0),
        ];
        assert!(is_convex(&sq_mid));

        assert!(!is_convex(&l_shape_cw()));
        assert!(!is_convex(&u_shape_cw()));
        assert!(!is_convex(&star_polygon_cw(Vec2::ZERO, 50.0, 20.0, 5)));
        assert!(!is_convex(&[Vec2::ZERO, Vec2::new(1.0, 0.0)]));
        assert!(!is_convex(&[Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(2.0, 0.0)]));
        assert!(!is_convex(&[Vec2::new(f32::NAN, 0.0), Vec2::ONE, Vec2::ZERO]));
    }

    #[test]
    fn is_simple_polygon_detects_self_intersections() {
        assert!(is_simple_polygon(&rect_cw(0.0, 0.0, 10.0, 10.0)));
        assert!(is_simple_polygon(&l_shape_cw()));
        assert!(is_simple_polygon(&star_polygon_cw(Vec2::ZERO, 100.0, 40.0, 5)));
        assert!(is_simple_polygon(&comb_polygon_cw(5)));

        // Bow-tie (hourglass) self-intersection.
        let bowtie = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(0.0, 10.0),
        ];
        assert!(!is_simple_polygon(&bowtie));
        let hits = find_self_intersections(&bowtie);
        assert_eq!(hits.len(), 1);
        assert!(approx_eq(hits[0].2.x, 5.0, 1e-3));
        assert!(approx_eq(hits[0].2.y, 5.0, 1e-3));

        // Zero-degree backtrack spike.
        let spike = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(5.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(0.0, 10.0),
        ];
        assert!(!is_simple_polygon(&spike));

        assert!(!is_simple_polygon(&[]));
        assert!(!is_simple_polygon(&[Vec2::ZERO, Vec2::ONE]));
    }

    #[test]
    fn remove_duplicate_and_collinear_cleans_ring() {
        let dirty = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(5.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 5.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(0.0, 10.0),
            Vec2::new(0.0, 0.0),
        ];
        let clean = remove_duplicate_and_collinear(&dirty, 1e-4);
        assert_eq!(clean.len(), 4);
        assert!(approx_eq(signed_area(&clean), 100.0, 1e-3));
    }

    // -----------------------------------------------------------------------
    // Ear-clipping triangulation tests
    // -----------------------------------------------------------------------

    #[test]
    fn triangulate_basic_convex_polygons() {
        let tri = vec![Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), Vec2::new(5.0, 10.0)];
        let idx = triangulate_ear_clipping(&tri).unwrap();
        assert_eq!(idx.len(), 3);
        assert_valid_triangulation(&tri, &idx, 1e-5);

        let sq_cw = rect_cw(0.0, 0.0, 40.0, 25.0);
        let idx_cw = triangulate_ear_clipping(&sq_cw).unwrap();
        assert_eq!(idx_cw.len(), 6);
        assert_valid_triangulation(&sq_cw, &idx_cw, 1e-5);

        // CCW input must still emit CW (non-inverted) triangles.
        let sq_ccw = rect_ccw(0.0, 0.0, 40.0, 25.0);
        let idx_ccw = triangulate_ear_clipping(&sq_ccw).unwrap();
        assert_eq!(idx_ccw.len(), 6);
        assert_valid_triangulation(&sq_ccw, &idx_ccw, 1e-5);

        for sides in [5, 8, 16, 48] {
            let ngon = regular_polygon_cw(Vec2::new(200.0, 150.0), 80.0, sides);
            let idx = triangulate_ear_clipping(&ngon).unwrap();
            assert_eq!(idx.len(), (sides - 2) * 3);
            assert_valid_triangulation(&ngon, &idx, 1e-4);
        }
    }

    #[test]
    fn triangulate_concave_letter_shapes() {
        for poly in [
            l_shape_cw(),
            u_shape_cw(),
            c_shape_cw(),
            h_shape_cw(),
            plus_shape_cw(),
        ] {
            let idx = triangulate_ear_clipping(&poly).unwrap();
            assert_eq!(idx.len(), (poly.len() - 2) * 3);
            assert_valid_triangulation(&poly, &idx, 1e-4);

            // Verify CCW input produces identical area conservation & CW triangles.
            let mut rev = poly.clone();
            rev.reverse();
            let idx_rev = triangulate_ear_clipping(&rev).unwrap();
            assert_eq!(idx_rev.len(), (rev.len() - 2) * 3);
            assert_valid_triangulation(&rev, &idx_rev, 1e-4);
        }
    }

    #[test]
    fn triangulate_stars_combs_and_spiral() {
        for points in [5, 8, 16] {
            let star = star_polygon_cw(Vec2::new(100.0, 100.0), 90.0, 30.0, points);
            let idx = triangulate_ear_clipping(&star).unwrap();
            assert_eq!(idx.len(), (star.len() - 2) * 3);
            assert_valid_triangulation(&star, &idx, 1e-4);
        }

        let comb = comb_polygon_cw(8);
        let comb_idx = triangulate_ear_clipping(&comb).unwrap();
        assert_eq!(comb_idx.len(), (comb.len() - 2) * 3);
        assert_valid_triangulation(&comb, &comb_idx, 1e-4);

        let spiral = spiral_polygon_cw();
        let (sp_idx, sp_stats) = triangulate_ear_clipping_with_stats(&spiral).unwrap();
        assert_eq!(sp_idx.len(), (spiral.len() - 2) * 3);
        assert_valid_triangulation(&spiral, &sp_idx, 1e-4);
        assert_eq!(sp_stats.triangles_emitted, spiral.len() - 2);
        assert!(approx_eq(sp_stats.expected_area, sp_stats.triangulated_area, 0.5));
    }

    #[test]
    fn triangulate_collinear_and_duplicate_vertices() {
        let poly = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(50.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 50.0),
            Vec2::new(50.0, 50.0),
            Vec2::new(50.0, 100.0),
            Vec2::new(0.0, 100.0),
            Vec2::new(0.0, 50.0),
        ];
        let idx = triangulate_ear_clipping(&poly).unwrap();
        assert_valid_triangulation(&poly, &idx, 1e-4);
    }

    #[test]
    fn triangulate_extreme_scales_and_offsets() {
        let off = Vec2::new(250_000.0, -400_000.0);
        let large_l: Vec<Vec2> = l_shape_cw().into_iter().map(|p| p + off).collect();
        let idx_l = triangulate_ear_clipping(&large_l).unwrap();
        assert_valid_triangulation(&large_l, &idx_l, 1e-4);

        let tiny_star = star_polygon_cw(Vec2::ZERO, 0.05, 0.02, 7);
        let idx_t = triangulate_ear_clipping(&tiny_star).unwrap();
        assert_valid_triangulation(&tiny_star, &idx_t, 1e-3);
    }

    #[test]
    fn triangulate_error_cases() {
        assert_eq!(triangulate_ear_clipping(&[]), Err(TriangulationError::TooFewVertices));
        assert_eq!(
            triangulate_ear_clipping(&[Vec2::ZERO, Vec2::ONE]),
            Err(TriangulationError::TooFewVertices)
        );
        assert_eq!(
            triangulate_ear_clipping(&[Vec2::new(f32::NAN, 0.0), Vec2::ONE, Vec2::ZERO]),
            Err(TriangulationError::NonFiniteVertex)
        );
        assert_eq!(
            triangulate_ear_clipping(&[Vec2::new(f32::INFINITY, 0.0), Vec2::ONE, Vec2::ZERO]),
            Err(TriangulationError::NonFiniteVertex)
        );
        assert_eq!(
            triangulate_ear_clipping(&[Vec2::new(0.0, 0.0), Vec2::new(5.0, 0.0), Vec2::new(10.0, 0.0)]),
            Err(TriangulationError::DegeneratePolygon)
        );
    }

    // -----------------------------------------------------------------------
    // Hole bridging & hole triangulation tests
    // -----------------------------------------------------------------------

    #[test]
    fn bridge_hole_conserves_area_and_vertex_count() {
        let outer = rect_cw(0.0, 0.0, 100.0, 100.0);
        let hole = rect_ccw(30.0, 30.0, 70.0, 70.0);
        let merged = bridge_hole(&outer, &hole).unwrap();
        assert_eq!(merged.len(), outer.len() + hole.len() + 2);
        assert!(approx_eq(signed_area(&merged), 10_000.0 - 1_600.0, 1e-2));

        // Passing CW hole / CCW outer must still normalize properly.
        let outer_ccw = rect_ccw(0.0, 0.0, 100.0, 100.0);
        let hole_cw = rect_cw(30.0, 30.0, 70.0, 70.0);
        let merged2 = bridge_hole(&outer_ccw, &hole_cw).unwrap();
        assert!(approx_eq(signed_area(&merged2), 8_400.0, 1e-2));
    }

    #[test]
    fn bridge_hole_direct_vertex_hit_and_reflex_occluder() {
        // C-shape outer where a hole sits vertically opposite an inner reflex corner.
        let outer = c_shape_cw();
        let hole = rect_ccw(5.0, 35.0, 18.0, 65.0);
        let bridge = find_hole_bridge(&outer, &hole).unwrap();
        assert!(bridge.outer_index < outer.len());
        assert!(bridge.hole_index < hole.len());
        let merged = bridge_hole(&outer, &hole).unwrap();
        let expected = signed_area(&outer).abs() - signed_area(&hole).abs();
        assert!(approx_eq(signed_area(&merged), expected, 1e-2));
        let idx = triangulate_ear_clipping(&merged).unwrap();
        assert_valid_triangulation(&merged, &idx, 1e-4);
    }

    #[test]
    fn bridge_hole_selects_reflex_occluder_inside_mip_triangle() {
        // Slanted right wall (90, 20) -> (110, 80) places I = (100, 50) and
        // P = (110, 80) for rightmost hole vertex M = (40, 50). The bottom
        // reflex spike at R = (80, 55) (index 6) lies strictly inside triangle
        // (M, I, P) and must be chosen as the bridge vertex instead of P.
        let outer = vec![
            Vec2::new(0.0, 0.0),    // 0
            Vec2::new(90.0, 0.0),   // 1
            Vec2::new(90.0, 20.0),  // 2
            Vec2::new(110.0, 80.0), // 3 (P)
            Vec2::new(100.0, 100.0),// 4
            Vec2::new(85.0, 100.0), // 5
            Vec2::new(80.0, 55.0),  // 6 (R: reflex occluder)
            Vec2::new(75.0, 100.0), // 7
            Vec2::new(0.0, 100.0),  // 8
        ];
        // Diamond hole in CCW order; rightmost vertex is M = (40, 50).
        let hole = vec![
            Vec2::new(20.0, 50.0),
            Vec2::new(30.0, 60.0),
            Vec2::new(40.0, 50.0),
            Vec2::new(30.0, 40.0),
        ];
        let bridge = find_hole_bridge(&outer, &hole).unwrap();
        assert_eq!(bridge.outer_index, 6);
        assert_eq!(bridge.hole_index, 2);
        assert!(!bridge.direct_ray_hit);

        let merged = bridge_hole(&outer, &hole).unwrap();
        let expected = signed_area(&outer).abs() - signed_area(&hole).abs();
        assert!(approx_eq(signed_area(&merged), expected, 1e-2));
        let idx = triangulate_ear_clipping(&merged).unwrap();
        assert_valid_triangulation(&merged, &idx, 1e-4);

        // Full mesh path must also succeed with exact area conservation.
        let mesh = triangulate_with_holes(&outer, &[hole.as_slice()]).unwrap();
        assert!(mesh.validate(DEFAULT_GEOM_EPS));
        assert!(approx_eq(mesh.total_area(), expected, 0.25));
    }

    #[test]
    fn triangulate_with_single_hole() {
        let outer = rect_cw(0.0, 0.0, 200.0, 200.0);
        let hole = rect_cw(50.0, 50.0, 150.0, 150.0); // intentionally CW
        let (mesh, stats) = triangulate_with_holes_stats(&outer, &[hole.as_slice()]).unwrap();

        assert!(mesh.validate(DEFAULT_GEOM_EPS));
        assert_eq!(stats.holes_bridged, 1);
        let expected = 40_000.0 - 10_000.0;
        assert!(approx_eq(mesh.total_area(), expected, 1e-1));
        assert!(approx_eq(stats.expected_area, expected, 1e-1));
        assert!(approx_eq(stats.triangulated_area, expected, 1e-1));
        assert!(!mesh.has_inverted_triangle(DEFAULT_GEOM_EPS));
    }

    #[test]
    fn triangulate_with_multiple_holes_grid() {
        let outer = rect_cw(0.0, 0.0, 310.0, 310.0);
        let mut holes_owned = Vec::new();
        let mut hole_area_sum = 0.0_f32;
        for row in 0..3 {
            for col in 0..3 {
                let x0 = 20.0 + col as f32 * 100.0;
                let y0 = 20.0 + row as f32 * 100.0;
                let h = rect_ccw(x0, y0, x0 + 60.0, y0 + 60.0);
                hole_area_sum += signed_area(&h).abs();
                holes_owned.push(h);
            }
        }
        // Reverse order to prove internal right-to-left sorting works.
        holes_owned.reverse();
        let hole_refs: Vec<&[Vec2]> = holes_owned.iter().map(|h| h.as_slice()).collect();

        let (mesh, stats) = triangulate_with_holes_stats(&outer, &hole_refs).unwrap();
        assert!(mesh.validate(DEFAULT_GEOM_EPS));
        assert_eq!(stats.holes_bridged, 9);
        let expected = signed_area(&outer).abs() - hole_area_sum;
        assert!(approx_eq(mesh.total_area(), expected, 1.0));
        assert!(verify_triangulation(&mesh.vertices, &mesh.indices, expected, 1.0));
    }

    #[test]
    fn triangulate_star_with_pentagonal_hole() {
        let outer = star_polygon_cw(Vec2::new(150.0, 150.0), 120.0, 65.0, 6);
        let hole = regular_polygon_cw(Vec2::new(150.0, 150.0), 30.0, 5);
        let mesh = triangulate_with_holes(&outer, &[hole.as_slice()]).unwrap();
        let expected = signed_area(&outer).abs() - signed_area(&hole).abs();
        assert!(mesh.validate(DEFAULT_GEOM_EPS));
        assert!(approx_eq(mesh.total_area(), expected, 0.5));
    }

    #[test]
    fn triangulate_with_empty_holes_matches_outer() {
        let outer = l_shape_cw();
        let mesh = triangulate_with_holes(&outer, &[]).unwrap();
        assert!(mesh.validate(DEFAULT_GEOM_EPS));
        assert!(approx_eq(mesh.total_area(), signed_area(&outer).abs(), 1e-2));

        let mesh_empty_slice = triangulate_with_holes(&outer, &[&[]]).unwrap();
        assert!(mesh_empty_slice.validate(DEFAULT_GEOM_EPS));
        assert!(approx_eq(
            mesh_empty_slice.total_area(),
            signed_area(&outer).abs(),
            1e-2
        ));
    }

    #[test]
    fn bridge_holes_merges_two_side_by_side_holes() {
        let outer = rect_cw(0.0, 0.0, 200.0, 100.0);
        let h1 = rect_ccw(20.0, 20.0, 80.0, 80.0);
        let h2 = rect_ccw(120.0, 20.0, 180.0, 80.0);
        let merged = bridge_holes(&outer, &[h1.as_slice(), h2.as_slice()]).unwrap();
        let expected = 20_000.0 - 3_600.0 - 3_600.0;
        assert!(approx_eq(signed_area(&merged), expected, 1e-1));
        let idx = triangulate_ear_clipping(&merged).unwrap();
        assert_valid_triangulation(&merged, &idx, 1e-4);
    }

    // -----------------------------------------------------------------------
    // DrawList emission tests
    // -----------------------------------------------------------------------

    #[test]
    fn add_concave_poly_filled_non_aa_conserves_area() {
        let mut list = DrawList::new();
        list.flags = DrawListFlags::NONE;
        let star = star_polygon_cw(Vec2::new(100.0, 100.0), 80.0, 32.0, 5);
        add_concave_poly_filled(&mut list, &star, IM_COL32_WHITE);

        assert_draw_list_valid(&list);
        assert_eq!(list.vtx_buffer.len(), star.len());
        assert_eq!(list.idx_buffer.len(), (star.len() - 2) * 3);

        let mut area_sum = 0.0_f64;
        for tri in list.idx_buffer.chunks_exact(3) {
            let a = Vec2::from(list.vtx_buffer[tri[0] as usize].pos);
            let b = Vec2::from(list.vtx_buffer[tri[1] as usize].pos);
            let c = Vec2::from(list.vtx_buffer[tri[2] as usize].pos);
            let c2 = cross2(a, b, c);
            assert!(c2 >= -DEFAULT_GEOM_EPS);
            area_sum += 0.5 * c2;
        }
        assert!(approx_eq(area_sum as f32, signed_area(&star).abs(), 0.25));
    }

    #[test]
    fn add_concave_poly_filled_aa_has_transparent_fringe() {
        let mut list = DrawList::new();
        list.flags = DrawListFlags::ANTI_ALIASED_FILL;
        let l = l_shape_cw();
        let col = im_col32(255, 128, 64, 220);
        add_concave_poly_filled(&mut list, &l, col);

        assert_draw_list_valid(&list);
        assert_eq!(list.vtx_buffer.len(), l.len() * 2);
        assert_eq!(list.idx_buffer.len(), (l.len() - 2) * 3 + l.len() * 6);

        // Even vertices are solid inner, odd vertices are transparent outer fringe.
        for (i, v) in list.vtx_buffer.iter().enumerate() {
            if i % 2 == 0 {
                assert_eq!(im_col32_a(v.col), 220);
            } else {
                assert_eq!(im_col32_a(v.col), 0);
            }
        }
    }

    #[test]
    fn add_concave_poly_filled_ccw_and_convex_fast_path() {
        let mut list = DrawList::new();
        list.flags = DrawListFlags::ANTI_ALIASED_FILL;
        let ccw_sq = rect_ccw(10.0, 10.0, 60.0, 60.0);
        list.add_concave_poly_filled(&ccw_sq, IM_COL32_WHITE);
        assert_draw_list_valid(&list);
        assert_eq!(list.vtx_buffer.len(), 8);
        assert_eq!(list.idx_buffer.len(), 2 * 3 + 4 * 6);

        // Fully transparent or < 3 vertices emit nothing.
        let before_v = list.vtx_buffer.len();
        let before_i = list.idx_buffer.len();
        list.add_concave_poly_filled(&ccw_sq, im_col32(255, 255, 255, 0));
        list.add_concave_poly_filled(&[Vec2::ZERO, Vec2::ONE], IM_COL32_WHITE);
        assert_eq!(list.vtx_buffer.len(), before_v);
        assert_eq!(list.idx_buffer.len(), before_i);
    }

    #[test]
    fn add_poly_with_holes_filled_aa_and_non_aa() {
        let outer = rect_cw(0.0, 0.0, 120.0, 120.0);
        let hole = rect_ccw(30.0, 30.0, 90.0, 90.0);
        let expected_area = 14_400.0 - 3_600.0;

        // Non-AA path: exact vertex count & area.
        let mut list_flat = DrawList::new();
        list_flat.flags = DrawListFlags::NONE;
        list_flat.add_poly_with_holes_filled(&outer, &[hole.as_slice()], IM_COL32_WHITE);
        assert_draw_list_valid(&list_flat);
        assert_eq!(list_flat.vtx_buffer.len(), outer.len() + hole.len());

        let mut area_sum = 0.0_f64;
        for tri in list_flat.idx_buffer.chunks_exact(3) {
            let a = Vec2::from(list_flat.vtx_buffer[tri[0] as usize].pos);
            let b = Vec2::from(list_flat.vtx_buffer[tri[1] as usize].pos);
            let c = Vec2::from(list_flat.vtx_buffer[tri[2] as usize].pos);
            let c2 = cross2(a, b, c);
            assert!(c2 >= -DEFAULT_GEOM_EPS);
            area_sum += 0.5 * c2;
        }
        assert!(approx_eq(area_sum as f32, expected_area, 0.25));

        // AA path: outer + hole fringes both present with CW winding.
        let mut list_aa = DrawList::new();
        list_aa.flags = DrawListFlags::ANTI_ALIASED_FILL;
        add_poly_with_holes_filled(&mut list_aa, &outer, &[hole.as_slice()], IM_COL32_WHITE);
        assert_draw_list_valid(&list_aa);
        assert_eq!(list_aa.vtx_buffer.len(), (outer.len() + hole.len()) * 2);
        for tri in list_aa.idx_buffer.chunks_exact(3) {
            let a = Vec2::from(list_aa.vtx_buffer[tri[0] as usize].pos);
            let b = Vec2::from(list_aa.vtx_buffer[tri[1] as usize].pos);
            let c = Vec2::from(list_aa.vtx_buffer[tri[2] as usize].pos);
            assert!(
                cross2(a, b, c) >= -1e-3,
                "AA triangle inverted: {:?} {:?} {:?}",
                a,
                b,
                c
            );
        }
    }

    #[test]
    fn add_concave_and_holes_ex_with_stroke_and_wireframe() {
        let mut list = DrawList::new();
        let l = l_shape_cw();
        let style = ConcavePolyStyle::fill_and_stroke(
            im_col32(40, 120, 220, 255),
            im_col32(255, 255, 255, 255),
            1.5,
        );
        add_concave_poly_filled_ex(&mut list, &l, style);
        assert_draw_list_valid(&list);

        let outer = rect_cw(150.0, 0.0, 250.0, 100.0);
        let hole = rect_ccw(175.0, 25.0, 225.0, 75.0);
        add_poly_with_holes_filled_ex(&mut list, &outer, &[hole.as_slice()], style);
        assert_draw_list_valid(&list);

        let mesh = triangulate_with_holes(&outer, &[hole.as_slice()]).unwrap();
        let mut wire = DrawList::new();
        draw_polygon_wireframe(&mut wire, &mesh.vertices, &mesh.indices, IM_COL32_WHITE, 1.0);
        assert_draw_list_valid(&wire);
        assert!(!wire.idx_buffer.is_empty());
    }
}
