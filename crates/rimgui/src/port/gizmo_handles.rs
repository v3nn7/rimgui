// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! `ImGuizmo`-style 3D manipulator handle renderer, hit-tester, snapping utilities,
//! and interactive orientation view cube built directly on [`DrawList`].
//!
//! Pure safe Rust (Edition 2024) with zero external dependencies, zero `unsafe`,
//! zero global mutable state, and zero `Rc<RefCell<_>>`. All rendering emits
//! standard triangles, polylines, and vector stroke glyphs into [`DrawList`],
//! so gizmos work immediately without requiring a loaded font atlas or extra
//! renderer pipeline state.

use core::f32::consts::{FRAC_PI_2, PI, TAU};
use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use crate::draw::DrawList;
use crate::types::{
    DrawFlags, IM_COL32_A_MASK, IM_COL32_WHITE, Rect, Vec2, im_col32, im_col32_a, im_col32_b,
    im_col32_g, im_col32_r,
};

const EPS: f32 = 1e-6;
const PARALLEL_EPS: f32 = 1e-4;
const DEFAULT_CONES_SIDES: usize = 12;
const MIN_SCREEN_RADIUS_PX: f32 = 4.0;
const MIN_SCALE_MAG: f32 = 1e-4;
const BACK_HEMISPHERE_HIT_PENALTY: f32 = 4.5;
const PLANE_HIT_DEPTH_BONUS: f32 = 3.0;
const CENTER_HIT_DEPTH_BONUS: f32 = 6.0;

// ---------------------------------------------------------------------------
// Color helpers
// ---------------------------------------------------------------------------

/// Multiplies a packed `IM_COL32` color's alpha channel by `mul` (clamped to `[0, 1]`).
#[inline]
pub fn color_with_alpha_mul(col: u32, mul: f32) -> u32 {
    if !mul.is_finite() {
        return col;
    }
    let a = ((im_col32_a(col) as f32) * mul.clamp(0.0, 1.0)).round() as u8;
    im_col32(im_col32_r(col), im_col32_g(col), im_col32_b(col), a)
}

/// Replaces a packed `IM_COL32` color's alpha byte with `alpha`.
#[inline]
pub const fn color_with_alpha(col: u32, alpha: u8) -> u32 {
    (col & !IM_COL32_A_MASK) | ((alpha as u32) << 24)
}

/// Scales RGB channels of `col` by `factor` (clamped to `0..=255`), preserving alpha.
#[inline]
pub fn color_shade(col: u32, factor: f32) -> u32 {
    let f = if factor.is_finite() {
        factor.max(0.0)
    } else {
        1.0
    };
    let r = ((im_col32_r(col) as f32) * f).round().clamp(0.0, 255.0) as u8;
    let g = ((im_col32_g(col) as f32) * f).round().clamp(0.0, 255.0) as u8;
    let b = ((im_col32_b(col) as f32) * f).round().clamp(0.0, 255.0) as u8;
    im_col32(r, g, b, im_col32_a(col))
}

/// Linearly interpolates two packed `IM_COL32` colors in RGBA8 space.
#[inline]
pub fn color_lerp(a: u32, b: u32, t: f32) -> u32 {
    let k = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let lerp_u8 = |x: u8, y: u8| -> u8 {
        ((x as f32) + ((y as f32) - (x as f32)) * k)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    im_col32(
        lerp_u8(im_col32_r(a), im_col32_r(b)),
        lerp_u8(im_col32_g(a), im_col32_g(b)),
        lerp_u8(im_col32_b(a), im_col32_b(b)),
        lerp_u8(im_col32_a(a), im_col32_a(b)),
    )
}

// ---------------------------------------------------------------------------
// 2D geometry helpers
// ---------------------------------------------------------------------------

/// Twice the signed area of polygon `pts` in screen coordinates (`+X` right, `+Y` down).
/// Positive values indicate clockwise winding, matching [`DrawList::add_convex_poly_filled`].
#[inline]
fn signed_area_2x(pts: &[Vec2]) -> f32 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f32;
    let mut i = n - 1;
    for j in 0..n {
        sum += pts[i].x * pts[j].y - pts[j].x * pts[i].y;
        i = j;
    }
    sum
}

/// Ensures screen-space polygon winding is clockwise (`+Y` down) so anti-aliased
/// fringe normals in [`DrawList::add_convex_poly_filled`] point outward.
#[inline]
fn ensure_cw_screen(pts: &mut [Vec2]) {
    if signed_area_2x(pts) < 0.0 {
        pts.reverse();
    }
}

/// Emits a filled convex polygon with guaranteed clockwise screen-space winding.
#[inline]
fn draw_convex_cw(list: &mut DrawList, pts: &mut [Vec2], col: u32) {
    if pts.len() < 3 || (col & IM_COL32_A_MASK) == 0 {
        return;
    }
    if signed_area_2x(pts).abs() <= EPS {
        return;
    }
    ensure_cw_screen(pts);
    list.add_convex_poly_filled(pts, col);
}

/// Squared Euclidean distance from point `p` to line segment `[a, b]`.
#[inline]
pub fn point_to_segment_dist_sq(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let ap = p - a;
    let len_sq = ab.length_sqr();
    if len_sq <= EPS {
        return ap.length_sqr();
    }
    let t = (ap.dot(ab) / len_sq).clamp(0.0, 1.0);
    let closest = a + ab * t;
    (p - closest).length_sqr()
}

/// Euclidean distance from point `p` to line segment `[a, b]`.
#[inline]
pub fn point_to_segment_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    point_to_segment_dist_sq(p, a, b).sqrt()
}

/// Signed 2D cross product `(b - a) x (c - a)`.
#[inline]
fn cross_2d(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

/// Returns `true` if `p` lies inside or on the boundary of convex quad `q`
/// (accepts either clockwise or counter-clockwise winding).
pub fn point_in_quad(p: Vec2, q: &[Vec2; 4]) -> bool {
    let mut has_pos = false;
    let mut has_neg = false;
    for i in 0..4 {
        let j = (i + 1) & 3;
        let c = cross_2d(q[i], q[j], p);
        if c > EPS {
            has_pos = true;
        } else if c < -EPS {
            has_neg = true;
        }
        if has_pos && has_neg {
            return false;
        }
    }
    has_pos || has_neg || (signed_area_2x(q).abs() > EPS)
}

/// Computes bilinear interpolation inside quad `[q0, q1, q2, q3]` ordered CCW/CW around perimeter.
/// Uses iterative inverse bilinear projection only where needed; returns approximate `(u, v)`
/// in `[0, 1]^2` derived from edge-plane signed distances for view-cube face subdivision.
fn quad_approx_uv(p: Vec2, q: &[Vec2; 4]) -> (f32, f32) {
    let d_left = cross_2d(q[3], q[0], p).abs();
    let d_right = cross_2d(q[1], q[2], p).abs();
    let d_bottom = cross_2d(q[0], q[1], p).abs();
    let d_top = cross_2d(q[2], q[3], p).abs();

    let u_sum = d_left + d_right;
    let v_sum = d_bottom + d_top;
    let u = if u_sum > EPS { d_left / u_sum } else { 0.5 };
    let v = if v_sum > EPS { d_bottom / v_sum } else { 0.5 };
    (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0))
}

/// Returns `true` if `p` lies inside or on the boundary of triangle `[a, b, c]`
/// (accepts either clockwise or counter-clockwise winding).
fn point_in_triangle(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let c0 = cross_2d(a, b, p);
    let c1 = cross_2d(b, c, p);
    let c2 = cross_2d(c, a, p);
    let has_pos = c0 > EPS || c1 > EPS || c2 > EPS;
    let has_neg = c0 < -EPS || c1 < -EPS || c2 < -EPS;
    !(has_pos && has_neg) && (has_pos || has_neg || cross_2d(a, b, c).abs() > EPS)
}

/// Smallest signed angle difference `target - source` wrapped into `[-PI, PI]`.
#[inline]
fn wrap_angle_delta(delta: f32) -> f32 {
    if !delta.is_finite() {
        return 0.0;
    }
    let mut a = delta % TAU;
    if a > PI {
        a -= TAU;
    } else if a < -PI {
        a += TAU;
    }
    a
}

// ---------------------------------------------------------------------------
// Minimal pure-Rust 3D math primitives (zero external dependencies)
// ---------------------------------------------------------------------------

/// 3D floating-point vector used by gizmo frame projection and hit testing.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct GizmoVec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl GizmoVec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const ONE: Self = Self::new(1.0, 1.0, 1.0);
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    pub const fn from_array(v: [f32; 3]) -> Self {
        Self {
            x: v[0],
            y: v[1],
            z: v[2],
        }
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    #[inline]
    pub fn length_sqr(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    pub fn length(self) -> f32 {
        self.length_sqr().sqrt()
    }

    #[inline]
    pub fn distance(self, other: Self) -> f32 {
        (self - other).length()
    }

    #[inline]
    pub fn normalized_or_zero(self) -> Self {
        let len_sq = self.length_sqr();
        if len_sq.is_finite() && len_sq > EPS * EPS {
            let inv = len_sq.sqrt().recip();
            self * inv
        } else {
            Self::ZERO
        }
    }

    #[inline]
    pub fn normalized_or(self, fallback: Self) -> Self {
        let n = self.normalized_or_zero();
        if n.length_sqr() > 0.5 { n } else { fallback }
    }

    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        self + (other - self) * t
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    #[inline]
    pub fn component(self, idx: usize) -> f32 {
        match idx {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }

    /// Builds a right-handed orthonormal basis `(tangent_u, tangent_v)` perpendicular to `axis`.
    pub fn orthonormal_basis(axis: Self) -> (Self, Self) {
        let n = axis.normalized_or(Self::Y);
        let ref_v = if n.x.abs() < 0.9 { Self::X } else { Self::Y };
        let u = ref_v.cross(n).normalized_or(Self::Z);
        let v = n.cross(u).normalized_or(Self::X);
        (u, v)
    }
}

impl From<[f32; 3]> for GizmoVec3 {
    #[inline]
    fn from(v: [f32; 3]) -> Self {
        Self::from_array(v)
    }
}

impl From<GizmoVec3> for [f32; 3] {
    #[inline]
    fn from(v: GizmoVec3) -> Self {
        v.to_array()
    }
}

impl Add for GizmoVec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for GizmoVec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for GizmoVec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for GizmoVec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Mul<f32> for GizmoVec3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Mul<GizmoVec3> for f32 {
    type Output = GizmoVec3;
    #[inline]
    fn mul(self, rhs: GizmoVec3) -> GizmoVec3 {
        rhs * self
    }
}

impl Neg for GizmoVec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// Column-major 4x4 transformation matrix matching OpenGL / `ImGuizmo` memory layout.
///
/// Columns occupy contiguous 4-float slices:
/// - `m[0..4]`  = X basis axis (`right`)
/// - `m[4..8]`  = Y basis axis (`up`)
/// - `m[8..12]` = Z basis axis (`forward` / `-view_dir`)
/// - `m[12..16]` = translation
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GizmoMat4 {
    pub m: [f32; 16],
}

impl Default for GizmoMat4 {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl GizmoMat4 {
    pub const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, 0.0, // col 0
            0.0, 1.0, 0.0, 0.0, // col 1
            0.0, 0.0, 1.0, 0.0, // col 2
            0.0, 0.0, 0.0, 1.0, // col 3
        ],
    };

    #[inline]
    pub const fn from_array(m: [f32; 16]) -> Self {
        Self { m }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 16] {
        self.m
    }

    #[inline]
    pub const fn col(&self, c: usize) -> [f32; 4] {
        let i = c * 4;
        [self.m[i], self.m[i + 1], self.m[i + 2], self.m[i + 3]]
    }

    #[inline]
    pub const fn right(&self) -> GizmoVec3 {
        GizmoVec3::new(self.m[0], self.m[1], self.m[2])
    }

    #[inline]
    pub const fn up(&self) -> GizmoVec3 {
        GizmoVec3::new(self.m[4], self.m[5], self.m[6])
    }

    #[inline]
    pub const fn forward(&self) -> GizmoVec3 {
        GizmoVec3::new(self.m[8], self.m[9], self.m[10])
    }

    #[inline]
    pub const fn translation(&self) -> GizmoVec3 {
        GizmoVec3::new(self.m[12], self.m[13], self.m[14])
    }

    #[inline]
    pub fn from_translation(t: GizmoVec3) -> Self {
        let mut out = Self::IDENTITY;
        out.m[12] = t.x;
        out.m[13] = t.y;
        out.m[14] = t.z;
        out
    }

    #[inline]
    pub fn from_scale(s: GizmoVec3) -> Self {
        Self {
            m: [
                s.x, 0.0, 0.0, 0.0, //
                0.0, s.y, 0.0, 0.0, //
                0.0, 0.0, s.z, 0.0, //
                0.0, 0.0, 0.0, 1.0, //
            ],
        }
    }

    /// Builds a rotation matrix around `axis` by `angle_rad` radians (Rodrigues formula).
    pub fn from_axis_angle(axis: GizmoVec3, angle_rad: f32) -> Self {
        let a = axis.normalized_or(GizmoVec3::Y);
        let (s, c) = angle_rad.sin_cos();
        let omc = 1.0 - c;
        let (x, y, z) = (a.x, a.y, a.z);
        Self {
            m: [
                x * x * omc + c,
                y * x * omc + z * s,
                z * x * omc - y * s,
                0.0,
                x * y * omc - z * s,
                y * y * omc + c,
                z * y * omc + x * s,
                0.0,
                x * z * omc + y * s,
                y * z * omc - x * s,
                z * z * omc + c,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ],
        }
    }

    /// Builds a matrix from translation, rotation axes (assumed orthonormal), and scale.
    pub fn from_basis_translation(
        right: GizmoVec3,
        up: GizmoVec3,
        forward: GizmoVec3,
        translation: GizmoVec3,
    ) -> Self {
        Self {
            m: [
                right.x,
                right.y,
                right.z,
                0.0,
                up.x,
                up.y,
                up.z,
                0.0,
                forward.x,
                forward.y,
                forward.z,
                0.0,
                translation.x,
                translation.y,
                translation.z,
                1.0,
            ],
        }
    }

    /// Standard right-handed look-at view matrix (OpenGL clip convention).
    pub fn look_at_rh(eye: GizmoVec3, target: GizmoVec3, up_hint: GizmoVec3) -> Self {
        let f = (target - eye).normalized_or(GizmoVec3::new(0.0, 0.0, -1.0));
        let up_safe = if f.cross(up_hint).length_sqr() < PARALLEL_EPS {
            if f.y.abs() > 0.9 {
                GizmoVec3::Z
            } else {
                GizmoVec3::Y
            }
        } else {
            up_hint
        };
        let s = f.cross(up_safe).normalized_or(GizmoVec3::X);
        let u = s.cross(f);
        Self {
            m: [
                s.x,
                u.x,
                -f.x,
                0.0,
                s.y,
                u.y,
                -f.y,
                0.0,
                s.z,
                u.z,
                -f.z,
                0.0,
                -s.dot(eye),
                -u.dot(eye),
                f.dot(eye),
                1.0,
            ],
        }
    }

    /// Right-handed perspective projection matrix with NDC depth in `[-1, 1]`.
    pub fn perspective_rh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Self {
        let half = (fov_y_rad.clamp(0.05, PI - 0.05) * 0.5).tan();
        let asp = aspect.max(EPS);
        let nf = (near - far).min(-EPS);
        let f = 1.0 / half;
        Self {
            m: [
                f / asp,
                0.0,
                0.0,
                0.0,
                0.0,
                f,
                0.0,
                0.0,
                0.0,
                0.0,
                (far + near) / nf,
                -1.0,
                0.0,
                0.0,
                (2.0 * far * near) / nf,
                0.0,
            ],
        }
    }

    /// Right-handed orthographic projection matrix with NDC depth in `[-1, 1]`.
    pub fn ortho_rh(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Self {
        let rl = (right - left).max(EPS);
        let tb = (top - bottom).max(EPS);
        let fn_ = (far - near).max(EPS);
        Self {
            m: [
                2.0 / rl,
                0.0,
                0.0,
                0.0,
                0.0,
                2.0 / tb,
                0.0,
                0.0,
                0.0,
                0.0,
                -2.0 / fn_,
                0.0,
                -(right + left) / rl,
                -(top + bottom) / tb,
                -(far + near) / fn_,
                1.0,
            ],
        }
    }

    /// Matrix multiplication `self * rhs`.
    pub fn mul_mat4(&self, rhs: &Self) -> Self {
        let mut out = [0.0_f32; 16];
        for c in 0..4 {
            for r in 0..4 {
                out[c * 4 + r] = self.m[r] * rhs.m[c * 4]
                    + self.m[4 + r] * rhs.m[c * 4 + 1]
                    + self.m[8 + r] * rhs.m[c * 4 + 2]
                    + self.m[12 + r] * rhs.m[c * 4 + 3];
            }
        }
        Self { m: out }
    }

    /// Transforms a 3D point assuming `w = 1` (applies translation and perspective divide if `w != 1`).
    #[inline]
    pub fn transform_point(&self, p: GizmoVec3) -> GizmoVec3 {
        let x = self.m[0] * p.x + self.m[4] * p.y + self.m[8] * p.z + self.m[12];
        let y = self.m[1] * p.x + self.m[5] * p.y + self.m[9] * p.z + self.m[13];
        let z = self.m[2] * p.x + self.m[6] * p.y + self.m[10] * p.z + self.m[14];
        let w = self.m[3] * p.x + self.m[7] * p.y + self.m[11] * p.z + self.m[15];
        if w.abs() > EPS && (w - 1.0).abs() > EPS {
            let inv = w.recip();
            GizmoVec3::new(x * inv, y * inv, z * inv)
        } else {
            GizmoVec3::new(x, y, z)
        }
    }

    /// Transforms a 3D direction vector using the upper-left 3x3 submatrix (`w = 0`).
    #[inline]
    pub fn transform_vector(&self, v: GizmoVec3) -> GizmoVec3 {
        GizmoVec3::new(
            self.m[0] * v.x + self.m[4] * v.y + self.m[8] * v.z,
            self.m[1] * v.x + self.m[5] * v.y + self.m[9] * v.z,
            self.m[2] * v.x + self.m[6] * v.y + self.m[10] * v.z,
        )
    }

    /// Projects a world-space point into `viewport` pixel coordinates (`+Y` down).
    /// Returns `None` if the point lies at or behind the camera clip plane (`w <= 1e-5`)
    /// or evaluates to non-finite coordinates.
    pub fn project_point(&self, world_pos: GizmoVec3, viewport: Rect) -> Option<(Vec2, f32)> {
        let cx =
            self.m[0] * world_pos.x + self.m[4] * world_pos.y + self.m[8] * world_pos.z + self.m[12];
        let cy =
            self.m[1] * world_pos.x + self.m[5] * world_pos.y + self.m[9] * world_pos.z + self.m[13];
        let cz =
            self.m[2] * world_pos.x + self.m[6] * world_pos.y + self.m[10] * world_pos.z + self.m[14];
        let cw =
            self.m[3] * world_pos.x + self.m[7] * world_pos.y + self.m[11] * world_pos.z + self.m[15];

        if !cw.is_finite() || cw <= 1e-5 {
            return None;
        }
        let inv_w = cw.recip();
        let ndc_x = cx * inv_w;
        let ndc_y = cy * inv_w;
        let ndc_z = cz * inv_w;
        if !ndc_x.is_finite() || !ndc_y.is_finite() || !ndc_z.is_finite() {
            return None;
        }

        let vw = viewport.max.x - viewport.min.x;
        let vh = viewport.max.y - viewport.min.y;
        let sx = viewport.min.x + (ndc_x * 0.5 + 0.5) * vw;
        let sy = viewport.min.y + (0.5 - ndc_y * 0.5) * vh;
        Some((Vec2::new(sx, sy), ndc_z))
    }

    /// Returns the transpose of this matrix.
    pub const fn transpose(&self) -> Self {
        let m = &self.m;
        Self {
            m: [
                m[0], m[4], m[8], m[12], //
                m[1], m[5], m[9], m[13], //
                m[2], m[6], m[10], m[14], //
                m[3], m[7], m[11], m[15], //
            ],
        }
    }

    /// Computes the analytical 4x4 matrix inverse, returning `None` if singular.
    pub fn inverse(&self) -> Option<Self> {
        let m = &self.m;
        let mut inv = [0.0_f32; 16];

        inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15]
            + m[9] * m[7] * m[14]
            + m[13] * m[6] * m[11]
            - m[13] * m[7] * m[10];
        inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15]
            - m[8] * m[7] * m[14]
            - m[12] * m[6] * m[11]
            + m[12] * m[7] * m[10];
        inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15]
            + m[8] * m[7] * m[13]
            + m[12] * m[5] * m[11]
            - m[12] * m[7] * m[9];
        inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14]
            - m[8] * m[6] * m[13]
            - m[12] * m[5] * m[10]
            + m[12] * m[6] * m[9];

        inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15]
            - m[9] * m[3] * m[14]
            - m[13] * m[2] * m[11]
            + m[13] * m[3] * m[10];
        inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15]
            + m[8] * m[3] * m[14]
            + m[12] * m[2] * m[11]
            - m[12] * m[3] * m[10];
        inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15]
            - m[8] * m[3] * m[13]
            - m[12] * m[1] * m[11]
            + m[12] * m[3] * m[9];
        inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14]
            + m[8] * m[2] * m[13]
            + m[12] * m[1] * m[10]
            - m[12] * m[2] * m[9];

        inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15]
            + m[5] * m[3] * m[14]
            + m[13] * m[2] * m[7]
            - m[13] * m[3] * m[6];
        inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15]
            - m[4] * m[3] * m[14]
            - m[12] * m[2] * m[7]
            + m[12] * m[3] * m[6];
        inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15]
            + m[4] * m[3] * m[13]
            + m[12] * m[1] * m[7]
            - m[12] * m[3] * m[5];
        inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14]
            - m[4] * m[2] * m[13]
            - m[12] * m[1] * m[6]
            + m[12] * m[2] * m[5];

        inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11]
            - m[5] * m[3] * m[10]
            - m[9] * m[2] * m[7]
            + m[9] * m[3] * m[6];
        inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11]
            + m[4] * m[3] * m[10]
            + m[8] * m[2] * m[7]
            - m[8] * m[3] * m[6];
        inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11]
            - m[4] * m[3] * m[9]
            - m[8] * m[1] * m[7]
            + m[8] * m[3] * m[5];
        inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10]
            + m[4] * m[2] * m[9]
            + m[8] * m[1] * m[6]
            - m[8] * m[2] * m[5];

        let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
        if !det.is_finite() || det.abs() <= 1e-12 {
            return None;
        }
        let inv_det = det.recip();
        for v in &mut inv {
            *v *= inv_det;
        }
        Some(Self { m: inv })
    }
}

// ---------------------------------------------------------------------------
// Core Gizmo enums & state
// ---------------------------------------------------------------------------

/// Active manipulator operation (`ImGuizmo::OPERATION`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GizmoOp {
    #[default]
    Translate,
    Rotate,
    Scale,
    Bounds,
}

impl GizmoOp {
    #[inline]
    pub const fn is_translate(self) -> bool {
        matches!(self, Self::Translate)
    }

    #[inline]
    pub const fn is_rotate(self) -> bool {
        matches!(self, Self::Rotate)
    }

    #[inline]
    pub const fn is_scale(self) -> bool {
        matches!(self, Self::Scale)
    }

    #[inline]
    pub const fn is_bounds(self) -> bool {
        matches!(self, Self::Bounds)
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Translate => "Translate",
            Self::Rotate => "Rotate",
            Self::Scale => "Scale",
            Self::Bounds => "Bounds",
        }
    }
}

/// Coordinate frame orientation for manipulator axes (`ImGuizmo::MODE`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GizmoMode {
    #[default]
    Local,
    World,
}

/// Selected, hovered, or active manipulator handle axis/plane.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GizmoAxis {
    #[default]
    None,
    X,
    Y,
    Z,
    Xy,
    Xz,
    Yz,
    Xyz,
    Screen,
}

impl GizmoAxis {
    #[inline]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    pub const fn is_single_axis(self) -> bool {
        matches!(self, Self::X | Self::Y | Self::Z)
    }

    #[inline]
    pub const fn is_plane(self) -> bool {
        matches!(self, Self::Xy | Self::Xz | Self::Yz)
    }

    #[inline]
    pub const fn is_universal(self) -> bool {
        matches!(self, Self::Xyz)
    }

    #[inline]
    pub const fn is_screen(self) -> bool {
        matches!(self, Self::Screen)
    }

    /// Returns `Some(0|1|2)` for single axes `X`, `Y`, `Z`.
    #[inline]
    pub const fn axis_index(self) -> Option<usize> {
        match self {
            Self::X => Some(0),
            Self::Y => Some(1),
            Self::Z => Some(2),
            _ => None,
        }
    }

    /// Returns the single axis corresponding to index `0..=2`.
    #[inline]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::X,
            1 => Self::Y,
            _ => Self::Z,
        }
    }

    /// Returns the pair of tangent axis indices spanning a planar handle.
    #[inline]
    pub const fn plane_axes(self) -> Option<(usize, usize)> {
        match self {
            Self::Xy => Some((0, 1)),
            Self::Xz => Some((0, 2)),
            Self::Yz => Some((1, 2)),
            _ => None,
        }
    }

    /// Returns `[x, y, z]` participation flags for translation/scale operations.
    #[inline]
    pub const fn mask(self) -> [bool; 3] {
        match self {
            Self::None => [false, false, false],
            Self::X => [true, false, false],
            Self::Y => [false, true, false],
            Self::Z => [false, false, true],
            Self::Xy => [true, true, false],
            Self::Xz => [true, false, true],
            Self::Yz => [false, true, true],
            Self::Xyz | Self::Screen => [true, true, true],
        }
    }

    /// Returns a short display label for debugging/tooltips.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
            Self::Xy => "XY",
            Self::Xz => "XZ",
            Self::Yz => "YZ",
            Self::Xyz => "XYZ",
            Self::Screen => "Screen",
        }
    }
}

/// Interactive face identifier for the orientation view cube.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ViewCubeFace {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

impl ViewCubeFace {
    pub const ALL: [Self; 6] = [
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::PosX => 0,
            Self::NegX => 1,
            Self::PosY => 2,
            Self::NegY => 3,
            Self::PosZ => 4,
            Self::NegZ => 5,
        }
    }

    /// Outward unit normal in world space.
    #[inline]
    pub const fn normal(self) -> GizmoVec3 {
        match self {
            Self::PosX => GizmoVec3::new(1.0, 0.0, 0.0),
            Self::NegX => GizmoVec3::new(-1.0, 0.0, 0.0),
            Self::PosY => GizmoVec3::new(0.0, 1.0, 0.0),
            Self::NegY => GizmoVec3::new(0.0, -1.0, 0.0),
            Self::PosZ => GizmoVec3::new(0.0, 0.0, 1.0),
            Self::NegZ => GizmoVec3::new(0.0, 0.0, -1.0),
        }
    }

    /// Local right axis when facing this face head-on from outside.
    #[inline]
    pub const fn tangent_u(self) -> GizmoVec3 {
        match self {
            Self::PosX => GizmoVec3::new(0.0, 0.0, -1.0),
            Self::NegX => GizmoVec3::new(0.0, 0.0, 1.0),
            Self::PosY => GizmoVec3::new(1.0, 0.0, 0.0),
            Self::NegY => GizmoVec3::new(1.0, 0.0, 0.0),
            Self::PosZ => GizmoVec3::new(1.0, 0.0, 0.0),
            Self::NegZ => GizmoVec3::new(-1.0, 0.0, 0.0),
        }
    }

    /// Local up axis when facing this face head-on from outside.
    #[inline]
    pub const fn tangent_v(self) -> GizmoVec3 {
        match self {
            Self::PosX | Self::NegX | Self::PosZ | Self::NegZ => GizmoVec3::new(0.0, 1.0, 0.0),
            Self::PosY => GizmoVec3::new(0.0, 0.0, -1.0),
            Self::NegY => GizmoVec3::new(0.0, 0.0, 1.0),
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PosX => "+X",
            Self::NegX => "-X",
            Self::PosY => "+Y",
            Self::NegY => "-Y",
            Self::PosZ => "+Z",
            Self::NegZ => "-Z",
        }
    }
}

/// Interactive sub-region on the orientation view cube (6 faces, 12 edges, 8 corners).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ViewCubePart {
    #[default]
    None,
    Face(ViewCubeFace),
    /// Edge midpoint direction with exactly two non-zero components in `{-1, 0, +1}`.
    Edge([i8; 3]),
    /// Corner direction with all three components in `{-1, +1}`.
    Corner([i8; 3]),
}

impl ViewCubePart {
    /// Returns the normalized world-space viewing direction pointing from cube center outward.
    pub fn direction(self) -> Option<GizmoVec3> {
        match self {
            Self::None => None,
            Self::Face(f) => Some(f.normal()),
            Self::Edge(d) | Self::Corner(d) => {
                let v = GizmoVec3::new(d[0] as f32, d[1] as f32, d[2] as f32).normalized_or_zero();
                (v.length_sqr() > 0.5).then_some(v)
            }
        }
    }

    #[inline]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    pub const fn is_face(self) -> bool {
        matches!(self, Self::Face(_))
    }

    #[inline]
    pub const fn is_edge(self) -> bool {
        matches!(self, Self::Edge(_))
    }

    #[inline]
    pub const fn is_corner(self) -> bool {
        matches!(self, Self::Corner(_))
    }
}

/// Result of hit-testing the orientation view cube.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ViewCubeHit {
    pub part: ViewCubePart,
    pub direction: GizmoVec3,
    pub depth: f32,
}

/// Lightweight per-gizmo interaction state passed into [`draw_gizmo`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GizmoState {
    pub hovered_axis: GizmoAxis,
    pub active_axis: GizmoAxis,
    pub rotation_delta_rad: Option<(f32, f32)>,
    pub scale_factors: GizmoVec3,
    pub bounds_min: GizmoVec3,
    pub bounds_max: GizmoVec3,
    pub hovered_bounds_handle: Option<usize>,
    pub active_bounds_handle: Option<usize>,
}

impl Default for GizmoState {
    fn default() -> Self {
        Self {
            hovered_axis: GizmoAxis::None,
            active_axis: GizmoAxis::None,
            rotation_delta_rad: None,
            scale_factors: GizmoVec3::ONE,
            bounds_min: GizmoVec3::splat(-0.5),
            bounds_max: GizmoVec3::splat(0.5),
            hovered_bounds_handle: None,
            active_bounds_handle: None,
        }
    }
}

impl GizmoState {
    #[inline]
    pub const fn new() -> Self {
        Self {
            hovered_axis: GizmoAxis::None,
            active_axis: GizmoAxis::None,
            rotation_delta_rad: None,
            scale_factors: GizmoVec3::ONE,
            bounds_min: GizmoVec3::splat(-0.5),
            bounds_max: GizmoVec3::splat(0.5),
            hovered_bounds_handle: None,
            active_bounds_handle: None,
        }
    }

    #[inline]
    pub const fn is_dragging(&self) -> bool {
        !self.active_axis.is_none() || self.active_bounds_handle.is_some()
    }

    #[inline]
    pub fn begin_drag(&mut self, axis: GizmoAxis) {
        self.active_axis = axis;
        self.rotation_delta_rad = None;
    }

    #[inline]
    pub fn end_drag(&mut self) {
        self.active_axis = GizmoAxis::None;
        self.active_bounds_handle = None;
        self.rotation_delta_rad = None;
        self.scale_factors = GizmoVec3::ONE;
    }
}

// ---------------------------------------------------------------------------
// GizmoStyle
// ---------------------------------------------------------------------------

/// Visual palette, sizing, and hit-testing metrics for 3D gizmos and the view cube.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GizmoStyle {
    pub x_color: u32,
    pub y_color: u32,
    pub z_color: u32,
    pub xy_color: u32,
    pub xz_color: u32,
    pub yz_color: u32,
    pub hover_color: u32,
    pub active_color: u32,
    pub disabled_color: u32,
    pub screen_ring_color: u32,
    pub trackball_color: u32,
    pub center_color: u32,
    pub text_color: u32,
    pub shadow_color: u32,
    pub bounds_color: u32,
    pub snap_tick_color: u32,
    pub delta_arc_fill_color: u32,
    pub delta_arc_stroke_color: u32,

    pub shaft_thickness: f32,
    pub active_thickness: f32,
    pub ring_thickness: f32,
    pub bounds_thickness: f32,
    pub arrow_length_frac: f32,
    pub arrow_radius_frac: f32,
    pub scale_box_frac: f32,
    pub plane_offset_frac: f32,
    pub plane_size_frac: f32,
    pub plane_fill_alpha: f32,
    pub center_radius_px: f32,
    pub screen_ring_radius_frac: f32,
    pub hit_tolerance_px: f32,
    pub ring_segments: usize,
    pub label_offset_px: f32,
    pub label_height_px: f32,
    pub show_axis_labels: bool,
    pub show_shadows: bool,
    pub depth_fade_back_hemisphere: bool,
    pub back_hemisphere_alpha: f32,
    pub inactive_axis_alpha: f32,

    pub view_cube_size: f32,
    pub view_cube_face_colors: [u32; 6],
    pub view_cube_hover_color: u32,
    pub view_cube_edge_color: u32,
    pub view_cube_label_color: u32,
    pub view_cube_bg_color: u32,
}

impl Default for GizmoStyle {
    #[inline]
    fn default() -> Self {
        Self::im_guizmo_default()
    }
}

impl GizmoStyle {
    /// Classic `ImGuizmo` color scheme (coral-red X, lime-green Y, cornflower-blue Z, gold hover).
    pub const fn im_guizmo_default() -> Self {
        Self {
            x_color: im_col32(235, 68, 68, 255),
            y_color: im_col32(102, 212, 74, 255),
            z_color: im_col32(66, 135, 245, 255),
            xy_color: im_col32(66, 135, 245, 220),
            xz_color: im_col32(102, 212, 74, 220),
            yz_color: im_col32(235, 68, 68, 220),
            hover_color: im_col32(255, 204, 48, 255),
            active_color: im_col32(255, 232, 96, 255),
            disabled_color: im_col32(140, 140, 140, 128),
            screen_ring_color: im_col32(225, 225, 230, 180),
            trackball_color: im_col32(180, 185, 200, 56),
            center_color: im_col32(240, 240, 245, 235),
            text_color: IM_COL32_WHITE,
            shadow_color: im_col32(0, 0, 0, 120),
            bounds_color: im_col32(255, 196, 64, 230),
            snap_tick_color: im_col32(255, 255, 255, 160),
            delta_arc_fill_color: im_col32(255, 204, 48, 72),
            delta_arc_stroke_color: im_col32(255, 220, 96, 235),

            shaft_thickness: 2.5,
            active_thickness: 4.0,
            ring_thickness: 2.5,
            bounds_thickness: 1.8,
            arrow_length_frac: 0.24,
            arrow_radius_frac: 0.068,
            scale_box_frac: 0.075,
            plane_offset_frac: 0.28,
            plane_size_frac: 0.20,
            plane_fill_alpha: 0.32,
            center_radius_px: 7.5,
            screen_ring_radius_frac: 1.18,
            hit_tolerance_px: 9.0,
            ring_segments: 64,
            label_offset_px: 12.0,
            label_height_px: 11.0,
            show_axis_labels: true,
            show_shadows: true,
            depth_fade_back_hemisphere: true,
            back_hemisphere_alpha: 0.28,
            inactive_axis_alpha: 0.42,

            view_cube_size: 46.0,
            view_cube_face_colors: [
                im_col32(204, 72, 72, 238),  // +X
                im_col32(132, 54, 54, 238),  // -X
                im_col32(94, 184, 72, 238),  // +Y
                im_col32(60, 118, 52, 238),  // -Y
                im_col32(72, 128, 220, 238), // +Z
                im_col32(48, 86, 148, 238),  // -Z
            ],
            view_cube_hover_color: im_col32(255, 204, 48, 245),
            view_cube_edge_color: im_col32(24, 26, 30, 220),
            view_cube_label_color: im_col32(248, 248, 252, 255),
            view_cube_bg_color: im_col32(20, 22, 26, 110),
        }
    }

    /// High-contrast theme optimized for bright or dense scenes.
    pub const fn high_contrast() -> Self {
        let mut s = Self::im_guizmo_default();
        s.x_color = im_col32(255, 42, 42, 255);
        s.y_color = im_col32(36, 235, 36, 255);
        s.z_color = im_col32(48, 128, 255, 255);
        s.hover_color = im_col32(255, 255, 0, 255);
        s.active_color = IM_COL32_WHITE;
        s.shaft_thickness = 3.2;
        s.active_thickness = 5.0;
        s.ring_thickness = 3.0;
        s.plane_fill_alpha = 0.45;
        s.hit_tolerance_px = 11.0;
        s.shadow_color = im_col32(0, 0, 0, 185);
        s
    }

    /// Muted pastel theme inspired by Blender's viewport gizmo palette.
    pub const fn blender_theme() -> Self {
        let mut s = Self::im_guizmo_default();
        s.x_color = im_col32(246, 54, 82, 255);
        s.y_color = im_col32(112, 164, 28, 255);
        s.z_color = im_col32(47, 132, 227, 255);
        s.xy_color = im_col32(47, 132, 227, 210);
        s.xz_color = im_col32(112, 164, 28, 210);
        s.yz_color = im_col32(246, 54, 82, 210);
        s.hover_color = im_col32(255, 255, 255, 255);
        s.active_color = im_col32(255, 220, 100, 255);
        s.screen_ring_color = im_col32(210, 210, 210, 195);
        s.view_cube_bg_color = im_col32(36, 36, 36, 128);
        s
    }

    /// Returns base RGB color for axis index `0=X, 1=Y, 2=Z`.
    #[inline]
    pub const fn axis_color(&self, idx: usize) -> u32 {
        match idx {
            0 => self.x_color,
            1 => self.y_color,
            _ => self.z_color,
        }
    }

    /// Returns the planar handle color (colored by the perpendicular normal axis).
    #[inline]
    pub const fn plane_color(&self, axis: GizmoAxis) -> u32 {
        match axis {
            GizmoAxis::Xy => self.xy_color,
            GizmoAxis::Xz => self.xz_color,
            GizmoAxis::Yz => self.yz_color,
            _ => self.center_color,
        }
    }

    /// Resolves final stroke/fill color considering hover, active, and inactive dimming.
    #[inline]
    pub fn resolve_color(&self, axis: GizmoAxis, hovered: GizmoAxis, active: GizmoAxis) -> u32 {
        if active == axis {
            return self.active_color;
        }
        let base = match axis {
            GizmoAxis::X => self.x_color,
            GizmoAxis::Y => self.y_color,
            GizmoAxis::Z => self.z_color,
            GizmoAxis::Xy | GizmoAxis::Xz | GizmoAxis::Yz => self.plane_color(axis),
            GizmoAxis::Xyz => self.center_color,
            GizmoAxis::Screen => self.screen_ring_color,
            GizmoAxis::None => self.disabled_color,
        };
        if !active.is_none() {
            return color_with_alpha_mul(base, self.inactive_axis_alpha);
        }
        if hovered == axis {
            self.hover_color
        } else {
            base
        }
    }

    /// Resolves stroke thickness considering whether `axis` is hovered or active.
    #[inline]
    pub fn resolve_thickness(&self, axis: GizmoAxis, hovered: GizmoAxis, active: GizmoAxis, base: f32) -> f32 {
        if active == axis || hovered == axis {
            self.active_thickness.max(base)
        } else {
            base
        }
    }
}

// ---------------------------------------------------------------------------
// GizmoFrame (3D -> 2D projection frame)
// ---------------------------------------------------------------------------

/// Precomputed camera, basis, and screen-scale frame used to draw and hit-test a 3D gizmo.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GizmoFrame {
    pub viewport: Rect,
    pub view_proj: GizmoMat4,
    pub origin: GizmoVec3,
    pub axes: [GizmoVec3; 3],
    pub world_scale: f32,
    pub camera_pos: GizmoVec3,
    pub camera_right: GizmoVec3,
    pub camera_up: GizmoVec3,
    pub camera_forward: GizmoVec3,
}

impl GizmoFrame {
    /// Builds a [`GizmoFrame`] from view, projection, and object matrices such that the
    /// rendered gizmo maintains approximately `desired_screen_radius_px` pixels in radius
    /// regardless of camera distance.
    pub fn from_matrices(
        view: &GizmoMat4,
        proj: &GizmoMat4,
        model: &GizmoMat4,
        mode: GizmoMode,
        viewport: Rect,
        desired_screen_radius_px: f32,
    ) -> Self {
        let view_proj = proj.mul_mat4(view);
        let origin = model.translation();
        let axes = match mode {
            GizmoMode::Local => [
                model.right().normalized_or(GizmoVec3::X),
                model.up().normalized_or(GizmoVec3::Y),
                model.forward().normalized_or(GizmoVec3::Z),
            ],
            GizmoMode::World => [GizmoVec3::X, GizmoVec3::Y, GizmoVec3::Z],
        };

        let inv_view = view.inverse().unwrap_or(GizmoMat4::IDENTITY);
        let camera_pos = inv_view.translation();
        let camera_right = inv_view.right().normalized_or(GizmoVec3::X);
        let camera_up = inv_view.up().normalized_or(GizmoVec3::Y);
        let camera_forward = (-inv_view.forward()).normalized_or(GizmoVec3::new(0.0, 0.0, -1.0));

        // Estimate world units per pixel at the gizmo origin using the camera's right vector.
        let target_px = desired_screen_radius_px.max(MIN_SCREEN_RADIUS_PX);
        let world_scale = if let (Some((p0, _)), Some((p1, _))) = (
            view_proj.project_point(origin, viewport),
            view_proj.project_point(origin + camera_right, viewport),
        ) {
            let px_per_unit = (p1 - p0).length();
            if px_per_unit.is_finite() && px_per_unit > EPS {
                (target_px / px_per_unit).clamp(1e-4, 1e6)
            } else {
                1.0
            }
        } else {
            1.0
        };

        Self {
            viewport,
            view_proj,
            origin,
            axes,
            world_scale,
            camera_pos,
            camera_right,
            camera_up,
            camera_forward,
        }
    }

    /// Constructs a [`GizmoFrame`] directly when the caller already holds `view_proj` and scale.
    pub fn from_view_proj(
        view_proj: GizmoMat4,
        origin: GizmoVec3,
        axes: [GizmoVec3; 3],
        world_scale: f32,
        camera_pos: GizmoVec3,
        viewport: Rect,
    ) -> Self {
        let forward = (origin - camera_pos).normalized_or(GizmoVec3::new(0.0, 0.0, -1.0));
        let up_hint = if forward.y.abs() > 0.92 {
            GizmoVec3::Z
        } else {
            GizmoVec3::Y
        };
        let right = forward.cross(up_hint).normalized_or(GizmoVec3::X);
        let up = right.cross(forward).normalized_or(GizmoVec3::Y);
        Self {
            viewport,
            view_proj,
            origin,
            axes: [
                axes[0].normalized_or(GizmoVec3::X),
                axes[1].normalized_or(GizmoVec3::Y),
                axes[2].normalized_or(GizmoVec3::Z),
            ],
            world_scale: world_scale.max(1e-4),
            camera_pos,
            camera_right: right,
            camera_up: up,
            camera_forward: forward,
        }
    }

    /// Projects a world-space position into viewport pixel coordinates.
    #[inline]
    pub fn project(&self, world_pos: GizmoVec3) -> Option<Vec2> {
        self.view_proj.project_point(world_pos, self.viewport).map(|(p, _)| p)
    }

    /// Projects a world-space position into `(screen_pos, ndc_depth)`.
    #[inline]
    pub fn project_with_depth(&self, world_pos: GizmoVec3) -> Option<(Vec2, f32)> {
        self.view_proj.project_point(world_pos, self.viewport)
    }

    /// Returns world-space vector pointing from the gizmo origin toward the camera.
    #[inline]
    pub fn to_camera_dir(&self) -> GizmoVec3 {
        (self.camera_pos - self.origin).normalized_or(-self.camera_forward)
    }

    /// Returns the world-space point along basis axis `axis_idx` at `frac * world_scale`.
    #[inline]
    pub fn axis_point(&self, axis_idx: usize, frac: f32) -> GizmoVec3 {
        self.origin + self.axes[axis_idx] * (self.world_scale * frac)
    }

    /// Projects a segment along `axis_idx` from `start_frac` to `end_frac`.
    #[inline]
    pub fn axis_screen_segment(&self, axis_idx: usize, start_frac: f32, end_frac: f32) -> Option<(Vec2, Vec2)> {
        let a = self.project(self.axis_point(axis_idx, start_frac))?;
        let b = self.project(self.axis_point(axis_idx, end_frac))?;
        Some((a, b))
    }

    /// Computes camera-facing quadrant signs `(su, sv)` for planar handle `(a, b)`,
    /// matching `ImGuizmo`'s automatic handle flipping.
    #[inline]
    pub fn plane_signs(&self, a: usize, b: usize) -> (f32, f32) {
        let to_cam = self.to_camera_dir();
        let sa = if to_cam.dot(self.axes[a]) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let sb = if to_cam.dot(self.axes[b]) < 0.0 {
            -1.0
        } else {
            1.0
        };
        (sa, sb)
    }

    /// Returns `true` if the plane spanned by `(a, b)` is sufficiently angled toward the camera
    /// to be drawn and picked cleanly.
    #[inline]
    pub fn plane_is_visible(&self, a: usize, b: usize) -> bool {
        let normal = self.axes[a].cross(self.axes[b]).normalized_or_zero();
        normal.dot(self.to_camera_dir()).abs() > 0.14
    }

    /// Computes the 4 projected screen corners of a planar handle quad `(a, b)`.
    pub fn plane_quad_screen(&self, a: usize, b: usize, offset_frac: f32, size_frac: f32) -> Option<[Vec2; 4]> {
        let (sa, sb) = self.plane_signs(a, b);
        let ua = self.axes[a] * (self.world_scale * sa);
        let ub = self.axes[b] * (self.world_scale * sb);
        let p0 = self.origin + ua * offset_frac + ub * offset_frac;
        let p1 = p0 + ua * size_frac;
        let p2 = p1 + ub * size_frac;
        let p3 = p0 + ub * size_frac;
        Some([
            self.project(p0)?,
            self.project(p1)?,
            self.project(p2)?,
            self.project(p3)?,
        ])
    }

    /// Returns the projected screen center and approximate screen radius of the gizmo.
    pub fn screen_center_and_radius(&self) -> Option<(Vec2, f32)> {
        let c = self.project(self.origin)?;
        let r_pt = self.project(self.origin + self.camera_right * self.world_scale)?;
        let r = (r_pt - c).length();
        if r.is_finite() && r > EPS {
            Some((c, r))
        } else {
            None
        }
    }

    /// Returns axis indices sorted back-to-front (farthest from camera first) for painter ordering.
    pub fn depth_sorted_axes(&self) -> [usize; 3] {
        let mut items = [(0_usize, 0.0_f32), (1, 0.0), (2, 0.0)];
        for item in &mut items {
            let depth = self
                .project_with_depth(self.axis_point(item.0, 1.0))
                .map_or(f32::INFINITY, |(_, z)| z);
            item.1 = depth;
        }
        items.sort_by(|a, b| b.1.total_cmp(&a.1));
        [items[0].0, items[1].0, items[2].0]
    }
}

// ---------------------------------------------------------------------------
// Snapping helpers
// ---------------------------------------------------------------------------

/// Snaps `value` to the nearest multiple of `snap`.
///
/// If `snap <= 0.0` or either input is non-finite, `value` is returned unchanged.
/// Negative zero is normalized to `+0.0`.
#[inline]
pub fn snap_value(value: f32, snap: f32) -> f32 {
    if !value.is_finite() || !snap.is_finite() || snap <= 0.0 {
        return value;
    }
    let snapped = (value / snap).round() * snap;
    if snapped == 0.0 { 0.0 } else { snapped }
}

/// Snaps each component of `value` independently using the corresponding component of `snap`.
#[inline]
pub fn snap_vec3(value: GizmoVec3, snap: GizmoVec3) -> GizmoVec3 {
    GizmoVec3::new(
        snap_value(value.x, snap.x),
        snap_value(value.y, snap.y),
        snap_value(value.z, snap.z),
    )
}

/// Snaps an angle given in degrees to the nearest multiple of `snap_deg`.
#[inline]
pub fn snap_angle_deg(angle_deg: f32, snap_deg: f32) -> f32 {
    snap_value(angle_deg, snap_deg)
}

/// Snaps an angle given in radians to the nearest multiple of `snap_rad`.
#[inline]
pub fn snap_angle_rad(angle_rad: f32, snap_rad: f32) -> f32 {
    snap_value(angle_rad, snap_rad)
}

/// Snaps each scale component to `snap` while ensuring its magnitude never collapses below
/// `min_scale` (preserving sign so negative mirrored scales remain valid).
#[inline]
pub fn snap_scale_vec3(scale: GizmoVec3, snap: f32, min_scale: f32) -> GizmoVec3 {
    let floor = if min_scale.is_finite() && min_scale > 0.0 {
        min_scale
    } else {
        MIN_SCALE_MAG
    };
    let fix = |v: f32| -> f32 {
        let s = snap_value(v, snap);
        if s.is_finite() && s.abs() < floor {
            if s.is_sign_negative() { -floor } else { floor }
        } else {
            s
        }
    };
    GizmoVec3::new(fix(scale.x), fix(scale.y), fix(scale.z))
}

// ---------------------------------------------------------------------------
// Minimal pure-vector stroke glyph emitter (zero font atlas dependency)
// ---------------------------------------------------------------------------

/// Normalized `[x0, y0, x1, y1]` stroke segments inside unit box `[0, 1] x [0, 1]`
/// (`+Y` down in 2D glyph space).
fn glyph_segments(ch: char) -> &'static [[f32; 4]] {
    match ch {
        'X' | 'x' => &[
            [0.10, 0.10, 0.90, 0.90],
            [0.90, 0.10, 0.10, 0.90],
        ],
        'Y' | 'y' => &[
            [0.10, 0.10, 0.50, 0.52],
            [0.90, 0.10, 0.50, 0.52],
            [0.50, 0.52, 0.50, 0.92],
        ],
        'Z' | 'z' => &[
            [0.12, 0.12, 0.88, 0.12],
            [0.88, 0.12, 0.12, 0.88],
            [0.12, 0.88, 0.88, 0.88],
        ],
        '+' => &[
            [0.50, 0.22, 0.50, 0.78],
            [0.20, 0.50, 0.80, 0.50],
        ],
        '-' => &[[0.18, 0.50, 0.82, 0.50]],
        '0' => &[
            [0.20, 0.12, 0.80, 0.12],
            [0.80, 0.12, 0.80, 0.88],
            [0.80, 0.88, 0.20, 0.88],
            [0.20, 0.88, 0.20, 0.12],
        ],
        '1' => &[[0.50, 0.12, 0.50, 0.88], [0.30, 0.26, 0.50, 0.12]],
        '2' => &[
            [0.18, 0.22, 0.82, 0.12],
            [0.82, 0.12, 0.82, 0.45],
            [0.82, 0.45, 0.18, 0.88],
            [0.18, 0.88, 0.84, 0.88],
        ],
        '3' => &[
            [0.18, 0.12, 0.82, 0.12],
            [0.82, 0.12, 0.82, 0.88],
            [0.28, 0.50, 0.82, 0.50],
            [0.18, 0.88, 0.82, 0.88],
        ],
        '4' => &[
            [0.18, 0.12, 0.18, 0.52],
            [0.18, 0.52, 0.84, 0.52],
            [0.72, 0.12, 0.72, 0.88],
        ],
        '5' => &[
            [0.82, 0.12, 0.18, 0.12],
            [0.18, 0.12, 0.18, 0.48],
            [0.18, 0.48, 0.82, 0.48],
            [0.82, 0.48, 0.82, 0.88],
            [0.82, 0.88, 0.18, 0.88],
        ],
        '6' => &[
            [0.82, 0.12, 0.20, 0.12],
            [0.20, 0.12, 0.20, 0.88],
            [0.20, 0.88, 0.82, 0.88],
            [0.82, 0.88, 0.82, 0.50],
            [0.82, 0.50, 0.20, 0.50],
        ],
        '7' => &[[0.16, 0.12, 0.84, 0.12], [0.84, 0.12, 0.34, 0.88]],
        '8' => &[
            [0.20, 0.12, 0.80, 0.12],
            [0.80, 0.12, 0.80, 0.88],
            [0.80, 0.88, 0.20, 0.88],
            [0.20, 0.88, 0.20, 0.12],
            [0.20, 0.50, 0.80, 0.50],
        ],
        '9' => &[
            [0.20, 0.12, 0.80, 0.12],
            [0.80, 0.12, 0.80, 0.88],
            [0.20, 0.12, 0.20, 0.50],
            [0.20, 0.50, 0.80, 0.50],
        ],
        '.' => &[[0.48, 0.82, 0.52, 0.88]],
        _ => &[],
    }
}

/// Draws a centered 2D vector label using crisp stroke segments.
fn draw_vector_text_centered(
    list: &mut DrawList,
    center: Vec2,
    text: &str,
    height_px: f32,
    col: u32,
    shadow_col: Option<u32>,
    thickness: f32,
) {
    if text.is_empty() || height_px <= 1.0 || (col & IM_COL32_A_MASK) == 0 {
        return;
    }
    let char_w = height_px * 0.68;
    let gap = height_px * 0.22;
    let count = text.chars().count();
    let total_w = char_w * (count as f32) + gap * ((count.saturating_sub(1)) as f32);
    let mut x = center.x - total_w * 0.5;
    let y = center.y - height_px * 0.5;

    for ch in text.chars() {
        for seg in glyph_segments(ch) {
            let p0 = Vec2::new(x + seg[0] * char_w, y + seg[1] * height_px);
            let p1 = Vec2::new(x + seg[2] * char_w, y + seg[3] * height_px);
            if let Some(sc) = shadow_col
                && (sc & IM_COL32_A_MASK) != 0
            {
                list.add_line(
                    p0 + Vec2::splat(1.0),
                    p1 + Vec2::splat(1.0),
                    sc,
                    thickness + 0.8,
                );
            }
            list.add_line(p0, p1, col, thickness);
        }
        x += char_w + gap;
    }
}

// ---------------------------------------------------------------------------
// 3D solid primitive helpers (cone arrowhead & cube cap)
// ---------------------------------------------------------------------------

/// Emits a painter-sorted shaded 3D cone arrowhead aligned with `axis_dir`.
fn draw_axis_cone(
    list: &mut DrawList,
    frame: &GizmoFrame,
    base_center: GizmoVec3,
    axis_dir: GizmoVec3,
    length: f32,
    radius: f32,
    col: u32,
    shadow_col: Option<u32>,
) {
    let tip = base_center + axis_dir * length;
    let Some(tip_s) = frame.project(tip) else {
        return;
    };
    let (u, v) = GizmoVec3::orthonormal_basis(axis_dir);
    let light_dir = (frame.to_camera_dir() + frame.camera_up * 0.5 + frame.camera_right * 0.3)
        .normalized_or(GizmoVec3::Y);

    let mut ring_pts = [Vec2::ZERO; DEFAULT_CONES_SIDES];
    let mut ring_world = [GizmoVec3::ZERO; DEFAULT_CONES_SIDES];
    let mut ok = true;
    for i in 0..DEFAULT_CONES_SIDES {
        let a = (i as f32 / DEFAULT_CONES_SIDES as f32) * TAU;
        let (s, c) = a.sin_cos();
        let wp = base_center + (u * c + v * s) * radius;
        ring_world[i] = wp;
        if let Some(sp) = frame.project(wp) {
            ring_pts[i] = sp;
        } else {
            ok = false;
            break;
        }
    }
    if !ok {
        return;
    }

    if let Some(sc) = shadow_col
        && (sc & IM_COL32_A_MASK) != 0
    {
        for i in 0..DEFAULT_CONES_SIDES {
            let j = (i + 1) % DEFAULT_CONES_SIDES;
            let mut tri = [
                tip_s + Vec2::splat(1.2),
                ring_pts[i] + Vec2::splat(1.2),
                ring_pts[j] + Vec2::splat(1.2),
            ];
            draw_convex_cw(list, &mut tri, sc);
        }
    }

    // Painter-sort side triangles by centroid depth (farthest first).
    let mut tris = [(0_usize, 0.0_f32); DEFAULT_CONES_SIDES];
    for (i, slot) in tris.iter_mut().enumerate() {
        let j = (i + 1) % DEFAULT_CONES_SIDES;
        let centroid = (tip + ring_world[i] + ring_world[j]) * (1.0 / 3.0);
        let depth = frame
            .project_with_depth(centroid)
            .map_or(f32::INFINITY, |(_, z)| z);
        *slot = (i, depth);
    }
    tris.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Base cap first if camera looks at the bottom of the cone.
    let to_cam = (frame.camera_pos - base_center).normalized_or_zero();
    if to_cam.dot(-axis_dir) > 0.02 {
        let shade = 0.65 + 0.25 * (-axis_dir).dot(light_dir).max(0.0);
        let mut cap = ring_pts;
        draw_convex_cw(list, &mut cap, color_shade(col, shade));
    }

    for (i, _) in tris {
        let j = (i + 1) % DEFAULT_CONES_SIDES;
        let e1 = ring_world[i] - tip;
        let e2 = ring_world[j] - tip;
        let normal = e1.cross(e2).normalized_or_zero();
        let shade = 0.58 + 0.42 * normal.dot(light_dir).abs();
        let mut tri = [tip_s, ring_pts[i], ring_pts[j]];
        draw_convex_cw(list, &mut tri, color_shade(col, shade));
    }
}

/// Emits a shaded 3D cube centered at `center` aligned with `frame.axes`.
fn draw_axis_cube(
    list: &mut DrawList,
    frame: &GizmoFrame,
    center: GizmoVec3,
    half_extent: f32,
    col: u32,
    outline_col: u32,
) {
    let ax = frame.axes[0] * half_extent;
    let ay = frame.axes[1] * half_extent;
    let az = frame.axes[2] * half_extent;

    let corners_w = [
        center - ax - ay - az,
        center + ax - ay - az,
        center + ax + ay - az,
        center - ax + ay - az,
        center - ax - ay + az,
        center + ax - ay + az,
        center + ax + ay + az,
        center - ax + ay + az,
    ];
    let mut corners_s = [Vec2::ZERO; 8];
    for i in 0..8 {
        if let Some(p) = frame.project(corners_w[i]) {
            corners_s[i] = p;
        } else {
            return;
        }
    }

    const FACES: [([usize; 4], usize, f32); 6] = [
        ([0, 3, 2, 1], 2, -1.0),
        ([4, 5, 6, 7], 2, 1.0),
        ([0, 1, 5, 4], 1, -1.0),
        ([2, 3, 7, 6], 1, 1.0),
        ([0, 4, 7, 3], 0, -1.0),
        ([1, 2, 6, 5], 0, 1.0),
    ];

    let light_dir = (frame.to_camera_dir() + frame.camera_up * 0.5 + frame.camera_right * 0.35)
        .normalized_or(GizmoVec3::Y);
    let mut order = [(0_usize, 0.0_f32); 6];
    for (fi, (verts, _, _)) in FACES.iter().enumerate() {
        let c = (corners_w[verts[0]]
            + corners_w[verts[1]]
            + corners_w[verts[2]]
            + corners_w[verts[3]])
            * 0.25;
        let depth = frame.project_with_depth(c).map_or(f32::INFINITY, |(_, z)| z);
        order[fi] = (fi, depth);
    }
    order.sort_by(|a, b| b.1.total_cmp(&a.1));

    for (fi, _) in order {
        let (verts, axis_i, sign) = FACES[fi];
        let n = frame.axes[axis_i] * sign;
        let face_c = (corners_w[verts[0]]
            + corners_w[verts[1]]
            + corners_w[verts[2]]
            + corners_w[verts[3]])
            * 0.25;
        if (frame.camera_pos - face_c).dot(n) < 0.0 {
            continue;
        }
        let shade = 0.62 + 0.38 * n.dot(light_dir).max(0.0);
        let mut quad = [
            corners_s[verts[0]],
            corners_s[verts[1]],
            corners_s[verts[2]],
            corners_s[verts[3]],
        ];
        draw_convex_cw(list, &mut quad, color_shade(col, shade));
        if (outline_col & IM_COL32_A_MASK) != 0 {
            list.add_polyline(&quad, outline_col, DrawFlags::CLOSED, 1.0);
        }
    }
}

// ---------------------------------------------------------------------------
// Gizmo renderers: Translate, Rotate, Scale, Bounds
// ---------------------------------------------------------------------------

/// Renders an `ImGuizmo`-style 3D translation manipulator (3 arrow shafts, shaded cone heads,
/// camera-facing planar drag quads, center free-move handle, and stroke labels).
pub fn draw_translate_gizmo(
    list: &mut DrawList,
    frame: &GizmoFrame,
    style: &GizmoStyle,
    hovered: GizmoAxis,
    active: GizmoAxis,
) {
    let Some(origin_s) = frame.project(frame.origin) else {
        return;
    };

    // 1. Planar translation quads (XY, XZ, YZ).
    const PLANES: [(GizmoAxis, usize, usize); 3] = [
        (GizmoAxis::Xy, 0, 1),
        (GizmoAxis::Xz, 0, 2),
        (GizmoAxis::Yz, 1, 2),
    ];
    for (axis, a, b) in PLANES {
        if !frame.plane_is_visible(a, b) {
            continue;
        }
        if let Some(mut quad) =
            frame.plane_quad_screen(a, b, style.plane_offset_frac, style.plane_size_frac)
        {
            let stroke_col = style.resolve_color(axis, hovered, active);
            let fill_alpha = if hovered == axis || active == axis {
                (style.plane_fill_alpha * 1.9).min(0.85)
            } else {
                style.plane_fill_alpha
            };
            let fill_col = color_with_alpha_mul(stroke_col, fill_alpha);
            let border_pts = quad;
            draw_convex_cw(list, &mut quad, fill_col);
            let border_t = if hovered == axis || active == axis {
                2.0
            } else {
                1.3
            };
            list.add_polyline(&border_pts, stroke_col, DrawFlags::CLOSED, border_t);
        }
    }

    // 2. Axis shafts + arrowheads sorted back-to-front.
    let arrow_base_frac = (1.0 - style.arrow_length_frac).clamp(0.35, 0.96);
    let arrow_len = frame.world_scale * style.arrow_length_frac;
    let arrow_rad = frame.world_scale * style.arrow_radius_frac;
    let axis_order = frame.depth_sorted_axes();

    for idx in axis_order {
        let axis = GizmoAxis::from_index(idx);
        let col = style.resolve_color(axis, hovered, active);
        let thick = style.resolve_thickness(axis, hovered, active, style.shaft_thickness);
        let base_world = frame.axis_point(idx, arrow_base_frac);
        let Some(base_s) = frame.project(base_world) else {
            continue;
        };

        let shadow = style.show_shadows.then_some(style.shadow_color);
        if let Some(sc) = shadow {
            list.add_line(
                origin_s + Vec2::splat(1.2),
                base_s + Vec2::splat(1.2),
                sc,
                thick + 1.0,
            );
        }
        list.add_line(origin_s, base_s, col, thick);

        draw_axis_cone(
            list,
            frame,
            base_world,
            frame.axes[idx],
            arrow_len,
            arrow_rad,
            col,
            shadow,
        );

        if style.show_axis_labels
            && let Some(tip_s) = frame.project(frame.axis_point(idx, 1.0))
        {
            let dir_s = (tip_s - origin_s).normalized_or_zero();
            if dir_s.length_sqr() > 0.5 {
                let label_pos = tip_s + dir_s * style.label_offset_px;
                let lcol = if active == axis || hovered == axis {
                    col
                } else {
                    color_with_alpha_mul(style.text_color, if active.is_none() { 0.95 } else { 0.45 })
                };
                draw_vector_text_centered(
                    list,
                    label_pos,
                    axis.label(),
                    style.label_height_px,
                    lcol,
                    shadow,
                    1.6,
                );
            }
        }
    }

    // 3. Center free-move / screen-plane handle.
    let center_col = style.resolve_color(GizmoAxis::Xyz, hovered, active);
    let r = if hovered == GizmoAxis::Xyz || active == GizmoAxis::Xyz {
        style.center_radius_px * 1.18
    } else {
        style.center_radius_px
    };
    list.add_circle_filled_ex(origin_s, r, color_with_alpha_mul(center_col, 0.25), 20);
    list.add_circle_ex(origin_s, r, center_col, 20, 1.8);
}

/// Renders an `ImGuizmo`-style 3D rotation manipulator (trackball halo, view-aligned outer
/// screen ring, depth-faded X/Y/Z circles, optional active delta arc with snap ticks, and labels).
pub fn draw_rotate_gizmo(
    list: &mut DrawList,
    frame: &GizmoFrame,
    style: &GizmoStyle,
    hovered: GizmoAxis,
    active: GizmoAxis,
    delta_angle_rad: Option<(f32, f32)>,
) {
    let Some((center_s, screen_r)) = frame.screen_center_and_radius() else {
        return;
    };
    let segs = style.ring_segments.clamp(16, 160);

    // 1. Subtle trackball sphere silhouette.
    if (style.trackball_color & IM_COL32_A_MASK) != 0 {
        list.add_circle_filled_ex(center_s, screen_r, style.trackball_color, segs);
    }

    // 2. Active delta angle wedge and snap tick marks.
    if let Some((start_rad, sweep_rad)) = delta_angle_rad
        && !active.is_none()
        && sweep_rad.is_finite()
        && sweep_rad.abs() > 1e-4
    {
        draw_rotation_delta_arc(list, frame, style, active, start_rad, sweep_rad, center_s, screen_r);
    }

    // 3. Outer view-aligned Screen rotation ring.
    let screen_col = style.resolve_color(GizmoAxis::Screen, hovered, active);
    let screen_t = style.resolve_thickness(GizmoAxis::Screen, hovered, active, 1.8);
    let outer_r = screen_r * style.screen_ring_radius_frac;
    if style.show_shadows {
        list.add_circle_ex(
            center_s + Vec2::splat(1.0),
            outer_r,
            color_with_alpha_mul(style.shadow_color, 0.7),
            segs,
            screen_t + 1.0,
        );
    }
    list.add_circle_ex(center_s, outer_r, screen_col, segs, screen_t);

    // 4. Local/World X, Y, Z rotation rings with back-hemisphere depth fading.
    let to_cam = frame.to_camera_dir();
    let shadow = style.show_shadows.then_some(style.shadow_color);
    let axis_order = frame.depth_sorted_axes();

    for idx in axis_order {
        let axis = GizmoAxis::from_index(idx);
        let normal = frame.axes[idx];
        let (u, v) = GizmoVec3::orthonormal_basis(normal);
        let base_col = style.resolve_color(axis, hovered, active);
        let back_col = if style.depth_fade_back_hemisphere && active != axis {
            color_with_alpha_mul(base_col, style.back_hemisphere_alpha)
        } else {
            base_col
        };
        let thick = style.resolve_thickness(axis, hovered, active, style.ring_thickness);

        let mut best_front_dot = -2.0_f32;
        let mut best_front_pt = None;
        let mut prev_s: Option<Vec2> = None;
        let mut prev_front = false;

        for i in 0..=segs {
            let a = (i as f32 / segs as f32) * TAU;
            let (s, c) = a.sin_cos();
            let offset = u * c + v * s;
            let wp = frame.origin + offset * frame.world_scale;
            let front_dot = offset.dot(to_cam);
            let is_front = front_dot >= -0.02 || active == axis;
            let sp = frame.project(wp);

            if is_front && front_dot > best_front_dot && sp.is_some() {
                best_front_dot = front_dot;
                best_front_pt = sp;
            }

            if let (Some(p0), Some(p1)) = (prev_s, sp) {
                let seg_front = is_front && prev_front;
                let c_seg = if seg_front { base_col } else { back_col };
                if seg_front && let Some(sc) = shadow {
                    list.add_line(
                        p0 + Vec2::splat(1.0),
                        p1 + Vec2::splat(1.0),
                        color_with_alpha_mul(sc, 0.5),
                        thick + 0.8,
                    );
                }
                list.add_line(p0, p1, c_seg, thick);
            }
            prev_s = sp;
            prev_front = is_front;
        }

        if style.show_axis_labels
            && let Some(anchor) = best_front_pt
        {
            let dir_s = (anchor - center_s).normalized_or_zero();
            if dir_s.length_sqr() > 0.5 {
                let label_pos = anchor + dir_s * (style.label_offset_px * 0.8);
                let lcol = if active == axis || hovered == axis {
                    base_col
                } else {
                    color_with_alpha_mul(style.text_color, if active.is_none() { 0.9 } else { 0.45 })
                };
                draw_vector_text_centered(
                    list,
                    label_pos,
                    axis.label(),
                    style.label_height_px,
                    lcol,
                    shadow,
                    1.5,
                );
            }
        }
    }

    // Center pivot dot for visual orientation reference.
    list.add_circle_filled_ex(center_s, 3.0, style.center_color, 12);
}

#[allow(clippy::too_many_arguments)]
fn draw_rotation_delta_arc(
    list: &mut DrawList,
    frame: &GizmoFrame,
    style: &GizmoStyle,
    active: GizmoAxis,
    start_rad: f32,
    sweep_rad: f32,
    center_s: Vec2,
    screen_r: f32,
) {
    let clamped_sweep = sweep_rad.clamp(-TAU, TAU);
    let steps = ((clamped_sweep.abs() / (TAU / 48.0)).ceil() as usize).clamp(4, 64);

    if active == GizmoAxis::Screen {
        let r = screen_r * style.screen_ring_radius_frac;
        for i in 0..steps {
            let a0 = start_rad + clamped_sweep * (i as f32 / steps as f32);
            let a1 = start_rad + clamped_sweep * ((i + 1) as f32 / steps as f32);
            let p0 = Vec2::new(center_s.x + a0.cos() * r, center_s.y + a0.sin() * r);
            let p1 = Vec2::new(center_s.x + a1.cos() * r, center_s.y + a1.sin() * r);
            let mut tri = [center_s, p0, p1];
            draw_convex_cw(list, &mut tri, style.delta_arc_fill_color);
            list.add_line(p0, p1, style.delta_arc_stroke_color, 2.2);
        }
        return;
    }

    let Some(idx) = active.axis_index() else {
        return;
    };
    let (u, v) = GizmoVec3::orthonormal_basis(frame.axes[idx]);
    for i in 0..steps {
        let a0 = start_rad + clamped_sweep * (i as f32 / steps as f32);
        let a1 = start_rad + clamped_sweep * ((i + 1) as f32 / steps as f32);
        let w0 = frame.origin + (u * a0.cos() + v * a0.sin()) * frame.world_scale;
        let w1 = frame.origin + (u * a1.cos() + v * a1.sin()) * frame.world_scale;
        if let (Some(p0), Some(p1)) = (frame.project(w0), frame.project(w1)) {
            let mut tri = [center_s, p0, p1];
            draw_convex_cw(list, &mut tri, style.delta_arc_fill_color);
            list.add_line(p0, p1, style.delta_arc_stroke_color, 2.2);
        }
    }

    // Draw radial start and end indicators + degree snap ticks every 15°.
    let tick_count = 24_usize;
    for t in 0..tick_count {
        let a = (t as f32 / tick_count as f32) * TAU;
        let inner = if t % 6 == 0 { 0.86 } else { 0.93 };
        let d = u * a.cos() + v * a.sin();
        let w0 = frame.origin + d * (frame.world_scale * inner);
        let w1 = frame.origin + d * frame.world_scale;
        if let (Some(p0), Some(p1)) = (frame.project(w0), frame.project(w1)) {
            list.add_line(p0, p1, style.snap_tick_color, if t % 6 == 0 { 1.8 } else { 1.0 });
        }
    }

    let deg = clamped_sweep.to_degrees().round() as i32;
    let label = format!("{deg}");
    draw_vector_text_centered(
        list,
        center_s + Vec2::new(0.0, -screen_r * 0.42),
        &label,
        style.label_height_px + 2.0,
        style.delta_arc_stroke_color,
        Some(style.shadow_color),
        1.7,
    );
}

/// Renders an `ImGuizmo`-style 3D scale manipulator (shafts with shaded cube tips,
/// planar dual-axis scale triangles, uniform center cube handle, and axis labels).
pub fn draw_scale_gizmo(
    list: &mut DrawList,
    frame: &GizmoFrame,
    style: &GizmoStyle,
    hovered: GizmoAxis,
    active: GizmoAxis,
    scale_factors: GizmoVec3,
) {
    let Some(origin_s) = frame.project(frame.origin) else {
        return;
    };

    // 1. Planar dual-axis scale handles (XY, XZ, YZ).
    const PLANES: [(GizmoAxis, usize, usize); 3] = [
        (GizmoAxis::Xy, 0, 1),
        (GizmoAxis::Xz, 0, 2),
        (GizmoAxis::Yz, 1, 2),
    ];
    for (axis, a, b) in PLANES {
        if !frame.plane_is_visible(a, b) {
            continue;
        }
        let (sa, sb) = frame.plane_signs(a, b);
        let ua = frame.axes[a] * (frame.world_scale * sa);
        let ub = frame.axes[b] * (frame.world_scale * sb);
        let off = style.plane_offset_frac;
        let sz = style.plane_size_frac * 0.9;
        let p0 = frame.origin + ua * off + ub * off;
        let p1 = p0 + ua * sz;
        let p2 = p0 + ub * sz;
        if let (Some(s0), Some(s1), Some(s2)) =
            (frame.project(p0), frame.project(p1), frame.project(p2))
        {
            let stroke_col = style.resolve_color(axis, hovered, active);
            let fill_alpha = if hovered == axis || active == axis {
                (style.plane_fill_alpha * 1.9).min(0.85)
            } else {
                style.plane_fill_alpha
            };
            let mut tri = [s0, s1, s2];
            draw_convex_cw(list, &mut tri, color_with_alpha_mul(stroke_col, fill_alpha));
            list.add_polyline(
                &[s0, s1, s2],
                stroke_col,
                DrawFlags::CLOSED,
                if hovered == axis || active == axis { 2.0 } else { 1.3 },
            );
        }
    }

    // 2. Axis shafts + shaded cube tips sorted back-to-front.
    let cube_half = frame.world_scale * style.scale_box_frac;
    let shadow = style.show_shadows.then_some(style.shadow_color);
    let axis_order = frame.depth_sorted_axes();

    for idx in axis_order {
        let axis = GizmoAxis::from_index(idx);
        let col = style.resolve_color(axis, hovered, active);
        let thick = style.resolve_thickness(axis, hovered, active, style.shaft_thickness);
        let raw_f = scale_factors.component(idx);
        let f = if raw_f.is_finite() {
            raw_f.clamp(0.25, 2.5)
        } else {
            1.0
        };
        let tip_world = frame.axis_point(idx, f);
        let Some(tip_s) = frame.project(tip_world) else {
            continue;
        };

        if let Some(sc) = shadow {
            list.add_line(
                origin_s + Vec2::splat(1.2),
                tip_s + Vec2::splat(1.2),
                sc,
                thick + 1.0,
            );
        }
        list.add_line(origin_s, tip_s, col, thick);

        let box_scale = if hovered == axis || active == axis {
            1.22
        } else {
            1.0
        };
        draw_axis_cube(
            list,
            frame,
            tip_world,
            cube_half * box_scale,
            col,
            shadow.unwrap_or(0),
        );

        if style.show_axis_labels {
            let dir_s = (tip_s - origin_s).normalized_or_zero();
            if dir_s.length_sqr() > 0.5 {
                let label_pos = tip_s + dir_s * (style.label_offset_px + cube_half * 14.0);
                let lcol = if active == axis || hovered == axis {
                    col
                } else {
                    color_with_alpha_mul(style.text_color, if active.is_none() { 0.95 } else { 0.45 })
                };
                draw_vector_text_centered(
                    list,
                    label_pos,
                    axis.label(),
                    style.label_height_px,
                    lcol,
                    shadow,
                    1.6,
                );
            }
        }
    }

    // 3. Uniform XYZ center cube handle.
    let center_col = style.resolve_color(GizmoAxis::Xyz, hovered, active);
    let center_half = cube_half
        * if hovered == GizmoAxis::Xyz || active == GizmoAxis::Xyz {
            1.25
        } else {
            1.05
        };
    draw_axis_cube(
        list,
        frame,
        frame.origin,
        center_half,
        center_col,
        shadow.unwrap_or(0),
    );
}

/// Computes the 8 world-space corner points of a box `[bmin, bmax]` in the frame's local basis.
fn bounds_corners_world(frame: &GizmoFrame, bmin: GizmoVec3, bmax: GizmoVec3) -> [GizmoVec3; 8] {
    let mut out = [GizmoVec3::ZERO; 8];
    for (i, slot) in out.iter_mut().enumerate() {
        let lx = if (i & 1) == 0 { bmin.x } else { bmax.x };
        let ly = if (i & 2) == 0 { bmin.y } else { bmax.y };
        let lz = if (i & 4) == 0 { bmin.z } else { bmax.z };
        *slot = frame.origin + frame.axes[0] * lx + frame.axes[1] * ly + frame.axes[2] * lz;
    }
    out
}

/// Renders an oriented wireframe bounding box with 8 corner and 6 face-center sizing handles.
pub fn draw_bounds_gizmo(
    list: &mut DrawList,
    frame: &GizmoFrame,
    style: &GizmoStyle,
    local_min: GizmoVec3,
    local_max: GizmoVec3,
    hovered_handle: Option<usize>,
    active_handle: Option<usize>,
) {
    let bmin = GizmoVec3::new(
        local_min.x.min(local_max.x),
        local_min.y.min(local_max.y),
        local_min.z.min(local_max.z),
    );
    let bmax = GizmoVec3::new(
        local_min.x.max(local_max.x),
        local_min.y.max(local_max.y),
        local_min.z.max(local_max.z),
    );
    let corners = bounds_corners_world(frame, bmin, bmax);
    let mut proj = [None; 8];
    for i in 0..8 {
        proj[i] = frame.project(corners[i]);
    }

    const EDGES: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7), // X edges
        (0, 2), (1, 3), (4, 6), (5, 7), // Y edges
        (0, 4), (1, 5), (2, 6), (3, 7), // Z edges
    ];
    for (a, b) in EDGES {
        if let (Some(pa), Some(pb)) = (proj[a], proj[b]) {
            if style.show_shadows {
                list.add_line(
                    pa + Vec2::splat(1.0),
                    pb + Vec2::splat(1.0),
                    color_with_alpha_mul(style.shadow_color, 0.7),
                    style.bounds_thickness + 1.0,
                );
            }
            list.add_line(pa, pb, style.bounds_color, style.bounds_thickness);
        }
    }

    // 8 corner handles (indices 0..8).
    for (i, sp) in proj.iter().enumerate() {
        let Some(p) = *sp else {
            continue;
        };
        let is_active = active_handle == Some(i);
        let is_hover = hovered_handle == Some(i);
        let col = if is_active {
            style.active_color
        } else if is_hover {
            style.hover_color
        } else {
            style.bounds_color
        };
        let r = if is_active || is_hover { 6.0 } else { 4.2 };
        list.add_circle_filled_ex(p, r, col, 12);
        list.add_circle_ex(p, r, style.shadow_color, 12, 1.0);
    }

    // 6 face-center handles (indices 8..14).
    let mid = (bmin + bmax) * 0.5;
    let face_centers = [
        GizmoVec3::new(bmax.x, mid.y, mid.z),
        GizmoVec3::new(bmin.x, mid.y, mid.z),
        GizmoVec3::new(mid.x, bmax.y, mid.z),
        GizmoVec3::new(mid.x, bmin.y, mid.z),
        GizmoVec3::new(mid.x, mid.y, bmax.z),
        GizmoVec3::new(mid.x, mid.y, bmin.z),
    ];
    for (fi, local) in face_centers.iter().enumerate() {
        let handle_idx = 8 + fi;
        let wp =
            frame.origin + frame.axes[0] * local.x + frame.axes[1] * local.y + frame.axes[2] * local.z;
        let Some(p) = frame.project(wp) else {
            continue;
        };
        let is_active = active_handle == Some(handle_idx);
        let is_hover = hovered_handle == Some(handle_idx);
        let col = if is_active {
            style.active_color
        } else if is_hover {
            style.hover_color
        } else {
            style.axis_color(fi / 2)
        };
        let half = if is_active || is_hover { 5.2 } else { 3.8 };
        list.add_rect_filled(p - Vec2::splat(half), p + Vec2::splat(half), col);
        list.add_rect(p - Vec2::splat(half), p + Vec2::splat(half), style.shadow_color);
    }
}

/// Convenience dispatcher that renders whichever [`GizmoOp`] is active using `state`.
pub fn draw_gizmo(
    list: &mut DrawList,
    op: GizmoOp,
    frame: &GizmoFrame,
    style: &GizmoStyle,
    state: &GizmoState,
) {
    match op {
        GizmoOp::Translate => {
            draw_translate_gizmo(list, frame, style, state.hovered_axis, state.active_axis);
        }
        GizmoOp::Rotate => {
            draw_rotate_gizmo(
                list,
                frame,
                style,
                state.hovered_axis,
                state.active_axis,
                state.rotation_delta_rad,
            );
        }
        GizmoOp::Scale => {
            draw_scale_gizmo(
                list,
                frame,
                style,
                state.hovered_axis,
                state.active_axis,
                state.scale_factors,
            );
        }
        GizmoOp::Bounds => {
            draw_bounds_gizmo(
                list,
                frame,
                style,
                state.bounds_min,
                state.bounds_max,
                state.hovered_bounds_handle,
                state.active_bounds_handle,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Hit-testing
// ---------------------------------------------------------------------------

/// Hit-tests a manipulator for `op` at `mouse_pos` in viewport screen coordinates.
pub fn hit_test_gizmo_axis(
    mouse_pos: Vec2,
    op: GizmoOp,
    frame: &GizmoFrame,
    style: &GizmoStyle,
) -> GizmoAxis {
    match op {
        GizmoOp::Translate => hit_test_translate_axis(mouse_pos, frame, style),
        GizmoOp::Rotate => hit_test_rotate_axis(mouse_pos, frame, style),
        GizmoOp::Scale => hit_test_scale_axis(mouse_pos, frame, style, GizmoVec3::ONE),
        GizmoOp::Bounds => {
            if hit_test_bounds_handle(
                mouse_pos,
                frame,
                style,
                GizmoVec3::splat(-0.5),
                GizmoVec3::splat(0.5),
            )
            .is_some()
            {
                GizmoAxis::Xyz
            } else {
                GizmoAxis::None
            }
        }
    }
}

/// Hit-tests translation handles with priority: center `Xyz` -> planar quads -> axis shafts.
pub fn hit_test_translate_axis(
    mouse_pos: Vec2,
    frame: &GizmoFrame,
    style: &GizmoStyle,
) -> GizmoAxis {
    let Some(origin_s) = frame.project(frame.origin) else {
        return GizmoAxis::None;
    };
    let tol = style.hit_tolerance_px.max(2.0);
    let mut best_axis = GizmoAxis::None;
    let mut best_score = f32::INFINITY;

    // 1. Center handle gets a strong priority bonus.
    let center_d = (mouse_pos - origin_s).length();
    if center_d <= style.center_radius_px + tol * 0.45 {
        best_axis = GizmoAxis::Xyz;
        best_score = center_d - CENTER_HIT_DEPTH_BONUS;
    }

    // 2. Planar handles (XY, XZ, YZ).
    const PLANES: [(GizmoAxis, usize, usize); 3] = [
        (GizmoAxis::Xy, 0, 1),
        (GizmoAxis::Xz, 0, 2),
        (GizmoAxis::Yz, 1, 2),
    ];
    for (axis, a, b) in PLANES {
        if !frame.plane_is_visible(a, b) {
            continue;
        }
        if let Some(quad) =
            frame.plane_quad_screen(a, b, style.plane_offset_frac, style.plane_size_frac)
            && point_in_quad(mouse_pos, &quad)
        {
            let centroid = (quad[0] + quad[1] + quad[2] + quad[3]) * 0.25;
            let score = (mouse_pos - centroid).length() * 0.1 - PLANE_HIT_DEPTH_BONUS;
            if score < best_score {
                best_score = score;
                best_axis = axis;
            }
        }
    }

    // 3. Axis shafts and arrowhead tips.
    for idx in 0..3 {
        let Some((p0, p1)) = frame.axis_screen_segment(idx, 0.0, 1.0) else {
            continue;
        };
        let d = point_to_segment_dist(mouse_pos, p0, p1);
        if d <= tol && d < best_score {
            best_score = d;
            best_axis = GizmoAxis::from_index(idx);
        }
    }

    best_axis
}

/// Hit-tests rotation rings (`X`, `Y`, `Z` with front-hemisphere preference, plus outer `Screen`).
pub fn hit_test_rotate_axis(
    mouse_pos: Vec2,
    frame: &GizmoFrame,
    style: &GizmoStyle,
) -> GizmoAxis {
    let Some((center_s, screen_r)) = frame.screen_center_and_radius() else {
        return GizmoAxis::None;
    };
    let tol = style.hit_tolerance_px.max(2.0);
    let segs = style.ring_segments.clamp(16, 160);
    let to_cam = frame.to_camera_dir();

    let mut best_axis = GizmoAxis::None;
    let mut best_score = f32::INFINITY;

    // 1. X, Y, Z rings.
    for idx in 0..3 {
        let (u, v) = GizmoVec3::orthonormal_basis(frame.axes[idx]);
        let mut prev_s: Option<Vec2> = None;
        let mut prev_dot = 0.0_f32;
        for i in 0..=segs {
            let a = (i as f32 / segs as f32) * TAU;
            let offset = u * a.cos() + v * a.sin();
            let wp = frame.origin + offset * frame.world_scale;
            let sp = frame.project(wp);
            let fdot = offset.dot(to_cam);
            if let (Some(p0), Some(p1)) = (prev_s, sp) {
                let d = point_to_segment_dist(mouse_pos, p0, p1);
                if d <= tol {
                    let mid_dot = (prev_dot + fdot) * 0.5;
                    let penalty = if style.depth_fade_back_hemisphere && mid_dot < -0.02 {
                        BACK_HEMISPHERE_HIT_PENALTY
                    } else {
                        0.0
                    };
                    let score = d + penalty;
                    if score < best_score {
                        best_score = score;
                        best_axis = GizmoAxis::from_index(idx);
                    }
                }
            }
            prev_s = sp;
            prev_dot = fdot;
        }
    }

    // 2. Outer Screen ring.
    let outer_r = screen_r * style.screen_ring_radius_frac;
    let ring_d = ((mouse_pos - center_s).length() - outer_r).abs();
    if ring_d <= tol && ring_d < best_score {
        best_axis = GizmoAxis::Screen;
    }

    best_axis
}

/// Hit-tests scale handles (center uniform cube -> planar triangles -> shafts & tip cubes).
pub fn hit_test_scale_axis(
    mouse_pos: Vec2,
    frame: &GizmoFrame,
    style: &GizmoStyle,
    scale_factors: GizmoVec3,
) -> GizmoAxis {
    let Some(origin_s) = frame.project(frame.origin) else {
        return GizmoAxis::None;
    };
    let tol = style.hit_tolerance_px.max(2.0);
    let mut best_axis = GizmoAxis::None;
    let mut best_score = f32::INFINITY;

    let center_d = (mouse_pos - origin_s).length();
    if center_d <= style.center_radius_px + tol * 0.5 {
        best_axis = GizmoAxis::Xyz;
        best_score = center_d - CENTER_HIT_DEPTH_BONUS;
    }

    const PLANES: [(GizmoAxis, usize, usize); 3] = [
        (GizmoAxis::Xy, 0, 1),
        (GizmoAxis::Xz, 0, 2),
        (GizmoAxis::Yz, 1, 2),
    ];
    for (axis, a, b) in PLANES {
        if !frame.plane_is_visible(a, b) {
            continue;
        }
        let (sa, sb) = frame.plane_signs(a, b);
        let ua = frame.axes[a] * (frame.world_scale * sa);
        let ub = frame.axes[b] * (frame.world_scale * sb);
        let off = style.plane_offset_frac;
        let sz = style.plane_size_frac * 0.9;
        let p0 = frame.origin + ua * off + ub * off;
        let p1 = p0 + ua * sz;
        let p2 = p0 + ub * sz;
        if let (Some(s0), Some(s1), Some(s2)) =
            (frame.project(p0), frame.project(p1), frame.project(p2))
        {
            if point_in_triangle(mouse_pos, s0, s1, s2) {
                let c = (s0 + s1 + s2) * (1.0 / 3.0);
                let score = (mouse_pos - c).length() * 0.1 - PLANE_HIT_DEPTH_BONUS;
                if score < best_score {
                    best_score = score;
                    best_axis = axis;
                }
            }
        }
    }

    for idx in 0..3 {
        let raw_f = scale_factors.component(idx);
        let f = if raw_f.is_finite() {
            raw_f.clamp(0.25, 2.5)
        } else {
            1.0
        };
        let Some((p0, p1)) = frame.axis_screen_segment(idx, 0.0, f) else {
            continue;
        };
        let d_shaft = point_to_segment_dist(mouse_pos, p0, p1);
        let d_tip = (mouse_pos - p1).length();
        let d = d_shaft.min((d_tip - style.scale_box_frac * 35.0).max(0.0));
        if d <= tol && d < best_score {
            best_score = d;
            best_axis = GizmoAxis::from_index(idx);
        }
    }

    best_axis
}

/// Hit-tests the 8 corner (`0..8`) and 6 face-center (`8..14`) handles of a bounds gizmo.
pub fn hit_test_bounds_handle(
    mouse_pos: Vec2,
    frame: &GizmoFrame,
    style: &GizmoStyle,
    local_min: GizmoVec3,
    local_max: GizmoVec3,
) -> Option<usize> {
    let bmin = GizmoVec3::new(
        local_min.x.min(local_max.x),
        local_min.y.min(local_max.y),
        local_min.z.min(local_max.z),
    );
    let bmax = GizmoVec3::new(
        local_min.x.max(local_max.x),
        local_min.y.max(local_max.y),
        local_min.z.max(local_max.z),
    );
    let tol = style.hit_tolerance_px.max(4.0);
    let mut best: Option<(usize, f32)> = None;

    let corners = bounds_corners_world(frame, bmin, bmax);
    for (i, wp) in corners.iter().enumerate() {
        if let Some(p) = frame.project(*wp) {
            let d = (mouse_pos - p).length();
            if d <= tol && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
    }

    let mid = (bmin + bmax) * 0.5;
    let face_centers = [
        GizmoVec3::new(bmax.x, mid.y, mid.z),
        GizmoVec3::new(bmin.x, mid.y, mid.z),
        GizmoVec3::new(mid.x, bmax.y, mid.z),
        GizmoVec3::new(mid.x, bmin.y, mid.z),
        GizmoVec3::new(mid.x, mid.y, bmax.z),
        GizmoVec3::new(mid.x, mid.y, bmin.z),
    ];
    for (fi, local) in face_centers.iter().enumerate() {
        let wp =
            frame.origin + frame.axes[0] * local.x + frame.axes[1] * local.y + frame.axes[2] * local.z;
        if let Some(p) = frame.project(wp) {
            let d = (mouse_pos - p).length();
            if d <= tol && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((8 + fi, d));
            }
        }
    }

    best.map(|(idx, _)| idx)
}

// ---------------------------------------------------------------------------
// Interactive Orientation View Cube (ImGuizmo ViewManipulate-style)
// ---------------------------------------------------------------------------

struct ProjectedCubeFace {
    face: ViewCubeFace,
    quad: [Vec2; 4],
    depth: f32,
    normal_cam: GizmoVec3,
}

/// Projects all front-facing view cube faces sorted back-to-front (farthest first).
fn project_view_cube_faces(
    center: Vec2,
    view_mat: &GizmoMat4,
    half_size: f32,
) -> ([Option<ProjectedCubeFace>; 6], usize) {
    let mut out: [Option<ProjectedCubeFace>; 6] = [None, None, None, None, None, None];
    let mut count = 0_usize;

    for face in ViewCubeFace::ALL {
        let n_cam = view_mat.transform_vector(face.normal()).normalized_or_zero();
        // In right-handed OpenGL view space, camera looks down -Z, so faces pointing toward +Z are visible.
        if n_cam.z <= 0.01 {
            continue;
        }
        let n = face.normal();
        let u = face.tangent_u();
        let v = face.tangent_v();
        let corners_w = [
            (n - u - v) * half_size,
            (n + u - v) * half_size,
            (n + u + v) * half_size,
            (n - u + v) * half_size,
        ];
        let mut quad = [Vec2::ZERO; 4];
        let mut depth = 0.0_f32;
        for i in 0..4 {
            let vc = view_mat.transform_vector(corners_w[i]);
            // Subtle foreshortening for pleasant 3D readability without extreme perspective distortion.
            let persp = 1.0 / (1.0 - (vc.z / (half_size * 7.5)).clamp(-0.35, 0.35));
            quad[i] = Vec2::new(center.x + vc.x * persp, center.y - vc.y * persp);
            depth += vc.z;
        }
        out[count] = Some(ProjectedCubeFace {
            face,
            quad,
            depth: depth * 0.25,
            normal_cam: n_cam,
        });
        count += 1;
    }

    // Insertion sort ascending by view-space Z (back-to-front painter's order).
    for i in 1..count {
        let mut j = i;
        while j > 0 {
            let a = out[j - 1].as_ref().map_or(0.0, |f| f.depth);
            let b = out[j].as_ref().map_or(0.0, |f| f.depth);
            if a > b {
                out.swap(j - 1, j);
                j -= 1;
            } else {
                break;
            }
        }
    }

    (out, count)
}

/// Projects a point on a face plane using the same subtle perspective transform as cube corners.
#[inline]
fn project_view_cube_point(center: Vec2, view_mat: &GizmoMat4, half_size: f32, p: GizmoVec3) -> Vec2 {
    let vc = view_mat.transform_vector(p);
    let persp = 1.0 / (1.0 - (vc.z / (half_size * 7.5)).clamp(-0.35, 0.35));
    Vec2::new(center.x + vc.x * persp, center.y - vc.y * persp)
}

/// Classifies a `(u, v)` hit in `[0, 1]^2` on `face` into face center, edge, or corner part.
fn classify_face_uv(face: ViewCubeFace, u: f32, v: f32) -> ViewCubePart {
    const EDGE_BAND: f32 = 0.22;
    let du = if u < EDGE_BAND {
        -1.0_f32
    } else if u > 1.0 - EDGE_BAND {
        1.0
    } else {
        0.0
    };
    let dv = if v < EDGE_BAND {
        -1.0_f32
    } else if v > 1.0 - EDGE_BAND {
        1.0
    } else {
        0.0
    };

    if du == 0.0 && dv == 0.0 {
        return ViewCubePart::Face(face);
    }

    let combined = face.normal() + face.tangent_u() * du + face.tangent_v() * dv;
    let to_i8 = |x: f32| -> i8 {
        if x > 0.5 {
            1
        } else if x < -0.5 {
            -1
        } else {
            0
        }
    };
    let arr = [to_i8(combined.x), to_i8(combined.y), to_i8(combined.z)];
    let non_zero = arr.iter().filter(|&&c| c != 0).count();
    match non_zero {
        1 => ViewCubePart::Face(face),
        2 => ViewCubePart::Edge(arr),
        _ => ViewCubePart::Corner(arr),
    }
}

/// Renders an interactive 3D orientation view cube centered at `center` using the rotation
/// extracted from `view_mat`.
///
/// Front-facing cube faces are depth-sorted, shaded, outlined, and labeled with
/// plane-projected vector glyphs (`+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z`). An RGB axis triad
/// is drawn from the cube center for quick orientation reading.
pub fn draw_view_cube(
    list: &mut DrawList,
    center: Vec2,
    view_mat: &GizmoMat4,
    style: &GizmoStyle,
    hovered: ViewCubePart,
) {
    let size = style.view_cube_size.max(16.0);
    let half = size * 0.5;
    let halo_r = size * 0.96;

    // 1. Background halo circle.
    if (style.view_cube_bg_color & IM_COL32_A_MASK) != 0 {
        list.add_circle_filled_ex(center, halo_r, style.view_cube_bg_color, 36);
        list.add_circle_ex(
            center,
            halo_r,
            color_with_alpha_mul(style.view_cube_edge_color, 0.5),
            36,
            1.2,
        );
    }

    // 2. Depth-sorted visible faces.
    let (faces, count) = project_view_cube_faces(center, view_mat, half);
    for slot in faces.iter().take(count) {
        let Some(pf) = slot else {
            continue;
        };
        let shade = 0.68 + 0.32 * pf.normal_cam.z.clamp(0.0, 1.0);
        let is_face_hover = hovered == ViewCubePart::Face(pf.face);
        let base_col = if is_face_hover {
            style.view_cube_hover_color
        } else {
            color_shade(style.view_cube_face_colors[pf.face.index()], shade)
        };
        let mut draw_quad = pf.quad;
        draw_convex_cw(list, &mut draw_quad, base_col);

        // Highlight hovered edge/corner strip inside this face.
        if matches!(hovered, ViewCubePart::Edge(_) | ViewCubePart::Corner(_))
            && let Some(dir) = hovered.direction()
            && dir.dot(pf.face.normal()) > 0.3
        {
            let h_pos = dir * (half * (1.0 / dir.dot(pf.face.normal()).max(0.35)));
            let p_hl = project_view_cube_point(center, view_mat, half, h_pos);
            list.add_circle_filled_ex(
                p_hl,
                (size * 0.14).max(3.5),
                style.view_cube_hover_color,
                14,
            );
        }

        // Crisp face border.
        list.add_polyline(&pf.quad, style.view_cube_edge_color, DrawFlags::CLOSED, 1.4);

        // Plane-projected vector glyph label (fades slightly at grazing angles).
        let label_alpha = ((pf.normal_cam.z - 0.12) / 0.45).clamp(0.0, 1.0);
        if label_alpha > 0.05 {
            draw_face_label_3d(
                list,
                center,
                view_mat,
                half,
                pf.face,
                color_with_alpha_mul(style.view_cube_label_color, label_alpha),
            );
        }
    }

    // 3. Corner XYZ axis triad whiskers emerging from the negative corner.
    let triad_origin = GizmoVec3::splat(-half * 1.02);
    let triad_len = half * 0.72;
    let p0 = project_view_cube_point(center, view_mat, half, triad_origin);
    let mut axes = [(0_usize, 0.0_f32); 3];
    for (i, slot) in axes.iter_mut().enumerate() {
        let d = match i {
            0 => GizmoVec3::X,
            1 => GizmoVec3::Y,
            _ => GizmoVec3::Z,
        };
        let z = view_mat.transform_vector(d).z;
        *slot = (i, z);
    }
    axes.sort_by(|a, b| a.1.total_cmp(&b.1));
    for (i, _) in axes {
        let d = match i {
            0 => GizmoVec3::X,
            1 => GizmoVec3::Y,
            _ => GizmoVec3::Z,
        };
        let p1 = project_view_cube_point(center, view_mat, half, triad_origin + d * triad_len);
        list.add_line(p0, p1, style.axis_color(i), 2.2);
    }
}

/// Draws a face label (`+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z`) directly in the cube face's 3D plane.
fn draw_face_label_3d(
    list: &mut DrawList,
    center: Vec2,
    view_mat: &GizmoMat4,
    half: f32,
    face: ViewCubeFace,
    col: u32,
) {
    let n = face.normal();
    let u = face.tangent_u();
    let v = face.tangent_v();
    let text = face.label();
    let glyph_h = half * 0.76;
    let glyph_w = glyph_h * 0.56;
    let gap = glyph_h * 0.14;
    let count = text.chars().count();
    let total_w = glyph_w * (count as f32) + gap * ((count.saturating_sub(1)) as f32);
    let mut x = -total_w * 0.5;
    let y_top = glyph_h * 0.5;

    for ch in text.chars() {
        for seg in glyph_segments(ch) {
            let u0 = x + seg[0] * glyph_w;
            let v0 = y_top - seg[1] * glyph_h;
            let u1 = x + seg[2] * glyph_w;
            let v1 = y_top - seg[3] * glyph_h;
            let wp0 = n * half + u * u0 + v * v0;
            let wp1 = n * half + u * u1 + v * v1;
            let sp0 = project_view_cube_point(center, view_mat, half, wp0);
            let sp1 = project_view_cube_point(center, view_mat, half, wp1);
            list.add_line(sp0, sp1, col, 1.8);
        }
        x += glyph_w + gap;
    }
}

/// Hit-tests the interactive orientation view cube at `mouse_pos`.
///
/// Subdivides front-facing hit faces into face center, edge strip, and corner sub-regions so
/// callers can smoothly snap cameras to any of the 26 canonical viewpoints.
pub fn hit_test_view_cube(
    mouse_pos: Vec2,
    center: Vec2,
    view_mat: &GizmoMat4,
    style: &GizmoStyle,
) -> Option<ViewCubeHit> {
    let half = style.view_cube_size.max(16.0) * 0.5;
    let (faces, count) = project_view_cube_faces(center, view_mat, half);

    // Traverse nearest-first (reverse of painter's order).
    for i in (0..count).rev() {
        let Some(pf) = &faces[i] else {
            continue;
        };
        if point_in_quad(mouse_pos, &pf.quad) {
            let (u, v) = quad_approx_uv(mouse_pos, &pf.quad);
            let part = classify_face_uv(pf.face, u, v);
            let direction = part.direction().unwrap_or_else(|| pf.face.normal());
            return Some(ViewCubeHit {
                part,
                direction,
                depth: pf.depth,
            });
        }
    }
    None
}

/// Builds a right-handed look-at view matrix orbiting `target` from `direction * distance`.
/// Handles vertical `±Y` viewing directions cleanly without gimbal collapse.
pub fn view_cube_snap_view_matrix(
    direction: GizmoVec3,
    target: GizmoVec3,
    distance: f32,
) -> GizmoMat4 {
    let dir = direction.normalized_or(GizmoVec3::Z);
    let dist = if distance.is_finite() && distance > EPS {
        distance
    } else {
        1.0
    };
    let eye = target + dir * dist;
    let up = if dir.y.abs() > 0.96 {
        if dir.y > 0.0 {
            -GizmoVec3::Z
        } else {
            GizmoVec3::Z
        }
    } else {
        GizmoVec3::Y
    };
    GizmoMat4::look_at_rh(eye, target, up)
}

/// Computes the signed rotation angle around `axis` for a pointer ray-plane hit delta.
pub fn compute_rotation_delta_rad(
    start_dir: GizmoVec3,
    current_dir: GizmoVec3,
    axis: GizmoVec3,
) -> f32 {
    let n = axis.normalized_or(GizmoVec3::Y);
    let a = (start_dir - n * start_dir.dot(n)).normalized_or_zero();
    let b = (current_dir - n * current_dir.dot(n)).normalized_or_zero();
    if a.length_sqr() <= EPS || b.length_sqr() <= EPS {
        return 0.0;
    }
    let sin_v = n.dot(a.cross(b));
    let cos_v = a.dot(b);
    wrap_angle_delta(sin_v.atan2(cos_v))
}

/// Converts a drag angle around a screen-facing axis from degrees to radians safely.
#[inline]
pub fn deg_to_rad_finite(deg: f32) -> f32 {
    if deg.is_finite() {
        deg.to_radians()
    } else {
        0.0
    }
}

/// Returns the default quarter-turn snap increment in radians (`90°`).
#[inline]
pub const fn quarter_turn_rad() -> f32 {
    FRAC_PI_2
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_viewport() -> Rect {
        Rect::from_coords(0.0, 0.0, 1280.0, 720.0)
    }

    fn test_camera_frame() -> GizmoFrame {
        let view = GizmoMat4::look_at_rh(
            GizmoVec3::new(3.0, 3.0, 5.0),
            GizmoVec3::ZERO,
            GizmoVec3::Y,
        );
        let proj = GizmoMat4::perspective_rh(60.0_f32.to_radians(), 1280.0 / 720.0, 0.1, 100.0);
        let model = GizmoMat4::IDENTITY;
        GizmoFrame::from_matrices(&view, &proj, &model, GizmoMode::World, test_viewport(), 90.0)
    }

    fn assert_draw_list_valid(list: &DrawList) {
        assert!(!list.vtx_buffer.is_empty(), "expected non-empty vertex buffer");
        assert!(!list.idx_buffer.is_empty(), "expected non-empty index buffer");
        assert_eq!(list.idx_buffer.len() % 3, 0, "indices must form triangles");
        for v in &list.vtx_buffer {
            assert!(v.pos[0].is_finite() && v.pos[1].is_finite(), "non-finite vertex pos");
        }
        for cmd in &list.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= list.idx_buffer.len(), "command index range out of bounds");
            for &idx in &list.idx_buffer[cmd.idx_offset as usize..end] {
                assert!(
                    (cmd.vtx_offset + idx) < list.vtx_buffer.len() as u32,
                    "vertex index out of bounds"
                );
            }
        }
    }

    // --- Math & color helpers ---

    #[test]
    fn vec3_basic_operations_and_basis() {
        let a = GizmoVec3::new(1.0, 2.0, 3.0);
        let b = GizmoVec3::new(4.0, -1.0, 2.0);
        assert_eq!(a + b, GizmoVec3::new(5.0, 1.0, 5.0));
        assert_eq!(a - b, GizmoVec3::new(-3.0, 3.0, 1.0));
        assert_eq!(-a, GizmoVec3::new(-1.0, -2.0, -3.0));
        assert!((a.dot(b) - 8.0).abs() < 1e-5);
        assert_eq!(GizmoVec3::X.cross(GizmoVec3::Y), GizmoVec3::Z);
        assert_eq!(GizmoVec3::ZERO.normalized_or_zero(), GizmoVec3::ZERO);

        for axis in [
            GizmoVec3::X,
            GizmoVec3::Y,
            GizmoVec3::Z,
            GizmoVec3::new(1.0, 1.0, 1.0),
        ] {
            let n = axis.normalized_or(GizmoVec3::Y);
            let (u, v) = GizmoVec3::orthonormal_basis(n);
            assert!(u.dot(n).abs() < 1e-5);
            assert!(v.dot(n).abs() < 1e-5);
            assert!(u.dot(v).abs() < 1e-5);
            assert!((u.length() - 1.0).abs() < 1e-5);
            assert!((v.length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn mat4_inverse_and_projection_roundtrip() {
        let rot = GizmoMat4::from_axis_angle(GizmoVec3::new(1.0, 2.0, 3.0), 0.7);
        let tr = GizmoMat4::from_translation(GizmoVec3::new(2.0, -5.0, 4.0));
        let m = tr.mul_mat4(&rot);
        let inv = m.inverse().expect("transform must be invertible");
        let id = m.mul_mat4(&inv);
        for i in 0..16 {
            assert!(
                (id.m[i] - GizmoMat4::IDENTITY.m[i]).abs() < 1e-4,
                "mismatch at {i}: {}",
                id.m[i]
            );
        }
        assert!(GizmoMat4::from_array([0.0; 16]).inverse().is_none());

        let frame = test_camera_frame();
        let (center, _) = frame.project_with_depth(GizmoVec3::ZERO).unwrap();
        assert!((center.x - 640.0).abs() < 1.0);
        assert!((center.y - 360.0).abs() < 1.0);
        assert!(frame.project(GizmoVec3::new(30.0, 30.0, 50.0)).is_none());
    }

    #[test]
    fn color_helpers_behave_cleanly() {
        let c = im_col32(100, 150, 200, 255);
        let faded = color_with_alpha_mul(c, 0.5);
        assert_eq!(im_col32_r(faded), 100);
        assert_eq!(im_col32_a(faded), 128);
        assert_eq!(color_with_alpha_mul(c, f32::NAN), c);

        let dark = color_shade(c, 0.5);
        assert_eq!(im_col32_r(dark), 50);
        assert_eq!(im_col32_g(dark), 75);
        assert_eq!(im_col32_b(dark), 100);

        let mid = color_lerp(im_col32(0, 0, 0, 0), im_col32(200, 100, 50, 200), 0.5);
        assert_eq!(im_col32_r(mid), 100);
        assert_eq!(im_col32_g(mid), 50);
        assert_eq!(im_col32_b(mid), 25);
        assert_eq!(im_col32_a(mid), 100);
    }

    #[test]
    fn winding_and_2d_geometry_helpers() {
        let mut ccw = [
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 10.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(10.0, 0.0),
        ];
        assert!(signed_area_2x(&ccw) < 0.0);
        ensure_cw_screen(&mut ccw);
        assert!(signed_area_2x(&ccw) > 0.0);

        assert!((point_to_segment_dist(Vec2::new(5.0, 3.0), Vec2::ZERO, Vec2::new(10.0, 0.0)) - 3.0).abs() < 1e-5);
        assert!((point_to_segment_dist(Vec2::new(-4.0, 3.0), Vec2::ZERO, Vec2::new(10.0, 0.0)) - 5.0).abs() < 1e-5);
        assert!(point_in_quad(Vec2::new(5.0, 5.0), &ccw));
        assert!(!point_in_quad(Vec2::new(12.0, 5.0), &ccw));
    }

    // --- Enums & snapping ---

    #[test]
    fn enum_metadata_and_axis_masks() {
        assert!(GizmoOp::Translate.is_translate());
        assert!(GizmoOp::Rotate.is_rotate());
        assert!(GizmoOp::Scale.is_scale());
        assert!(GizmoOp::Bounds.is_bounds());

        assert_eq!(GizmoAxis::X.mask(), [true, false, false]);
        assert_eq!(GizmoAxis::Y.mask(), [false, true, false]);
        assert_eq!(GizmoAxis::Z.mask(), [false, false, true]);
        assert_eq!(GizmoAxis::Xy.mask(), [true, true, false]);
        assert_eq!(GizmoAxis::Xz.mask(), [true, false, true]);
        assert_eq!(GizmoAxis::Yz.mask(), [false, true, true]);
        assert_eq!(GizmoAxis::Xyz.mask(), [true, true, true]);
        assert_eq!(GizmoAxis::None.mask(), [false, false, false]);
        assert_eq!(GizmoAxis::Xy.plane_axes(), Some((0, 1)));
        assert_eq!(GizmoAxis::X.axis_index(), Some(0));
        assert_eq!(GizmoAxis::from_index(2), GizmoAxis::Z);
    }

    #[test]
    fn snap_value_and_vectors_handle_edge_cases() {
        assert_eq!(snap_value(1.24, 0.5), 1.0);
        assert_eq!(snap_value(1.26, 0.5), 1.5);
        assert_eq!(snap_value(-1.26, 0.5), -1.5);
        assert_eq!(snap_value(-0.01, 1.0), 0.0);
        assert!(!snap_value(-0.01, 1.0).is_sign_negative());
        assert_eq!(snap_value(1.37, 0.0), 1.37);
        assert_eq!(snap_value(1.37, -1.0), 1.37);
        assert!(snap_value(f32::NAN, 1.0).is_nan());
        assert_eq!(snap_value(f32::INFINITY, 1.0), f32::INFINITY);

        let v = snap_vec3(
            GizmoVec3::new(0.26, 1.8, -0.76),
            GizmoVec3::new(0.5, 0.0, 0.5),
        );
        assert_eq!(v, GizmoVec3::new(0.5, 1.8, -1.0));

        assert!((snap_angle_deg(22.0, 15.0) - 15.0).abs() < 1e-5);
        assert!((snap_angle_deg(23.0, 15.0) - 30.0).abs() < 1e-5);
        assert!((snap_angle_rad(0.7, FRAC_PI_2 * 0.5) - FRAC_PI_2 * 0.5).abs() < 1e-5);

        let sc = snap_scale_vec3(GizmoVec3::new(0.01, -0.01, 1.24), 0.5, 0.1);
        assert_eq!(sc, GizmoVec3::new(0.1, 0.1, 1.0));
        let sc_neg = snap_scale_vec3(GizmoVec3::new(-0.01, 0.0, 1.0), 0.0, 0.2);
        assert_eq!(sc_neg.x, -0.2);
        assert_eq!(sc_neg.y, 0.2);
    }

    #[test]
    fn rotation_delta_handles_wraparound_and_degenerate_inputs() {
        let d = compute_rotation_delta_rad(GizmoVec3::X, GizmoVec3::Z, GizmoVec3::Y);
        assert!((d + FRAC_PI_2).abs() < 1e-4);
        let d_pos = compute_rotation_delta_rad(GizmoVec3::Z, GizmoVec3::X, GizmoVec3::Y);
        assert!((d_pos - FRAC_PI_2).abs() < 1e-4);
        assert_eq!(compute_rotation_delta_rad(GizmoVec3::Y, GizmoVec3::X, GizmoVec3::Y), 0.0);
        assert_eq!(deg_to_rad_finite(f32::NAN), 0.0);
        assert!((quarter_turn_rad() - FRAC_PI_2).abs() < 1e-6);
    }

    // --- Style & State ---

    #[test]
    fn style_presets_and_color_resolution() {
        let d = GizmoStyle::default();
        let hc = GizmoStyle::high_contrast();
        let bl = GizmoStyle::blender_theme();
        assert_ne!(d.x_color, hc.x_color);
        assert_ne!(d.x_color, bl.x_color);

        assert_eq!(d.resolve_color(GizmoAxis::X, GizmoAxis::None, GizmoAxis::None), d.x_color);
        assert_eq!(d.resolve_color(GizmoAxis::X, GizmoAxis::X, GizmoAxis::None), d.hover_color);
        assert_eq!(d.resolve_color(GizmoAxis::X, GizmoAxis::Y, GizmoAxis::X), d.active_color);
        let dimmed = d.resolve_color(GizmoAxis::Y, GizmoAxis::None, GizmoAxis::X);
        assert!(im_col32_a(dimmed) < im_col32_a(d.y_color));

        let mut state = GizmoState::new();
        assert!(!state.is_dragging());
        state.begin_drag(GizmoAxis::Y);
        assert!(state.is_dragging());
        state.end_drag();
        assert!(!state.is_dragging());
    }

    // --- Rendering tests ---

    #[test]
    fn draw_translate_gizmo_emits_valid_geometry() {
        let mut list = DrawList::new();
        let frame = test_camera_frame();
        let style = GizmoStyle::default();

        draw_translate_gizmo(&mut list, &frame, &style, GizmoAxis::X, GizmoAxis::None);
        assert_draw_list_valid(&list);

        list.clear();
        draw_translate_gizmo(&mut list, &frame, &style, GizmoAxis::Xy, GizmoAxis::Xy);
        assert_draw_list_valid(&list);
    }

    #[test]
    fn draw_rotate_gizmo_emits_valid_geometry_with_delta_arc() {
        let mut list = DrawList::new();
        let frame = test_camera_frame();
        let style = GizmoStyle::default();

        draw_rotate_gizmo(
            &mut list,
            &frame,
            &style,
            GizmoAxis::Y,
            GizmoAxis::Y,
            Some((0.0, 1.1)),
        );
        assert_draw_list_valid(&list);

        list.clear();
        draw_rotate_gizmo(
            &mut list,
            &frame,
            &style,
            GizmoAxis::Screen,
            GizmoAxis::Screen,
            Some((0.2, -0.9)),
        );
        assert_draw_list_valid(&list);
    }

    #[test]
    fn draw_scale_and_bounds_gizmos_emit_valid_geometry() {
        let mut list = DrawList::new();
        let frame = test_camera_frame();
        let style = GizmoStyle::default();

        draw_scale_gizmo(
            &mut list,
            &frame,
            &style,
            GizmoAxis::Z,
            GizmoAxis::None,
            GizmoVec3::new(1.0, 1.5, 0.7),
        );
        assert_draw_list_valid(&list);

        list.clear();
        draw_bounds_gizmo(
            &mut list,
            &frame,
            &style,
            GizmoVec3::splat(-0.5),
            GizmoVec3::splat(0.5),
            Some(0),
            Some(9),
        );
        assert_draw_list_valid(&list);
    }

    #[test]
    fn draw_gizmo_dispatches_all_ops() {
        let frame = test_camera_frame();
        let style = GizmoStyle::default();
        let state = GizmoState::default();
        for op in [
            GizmoOp::Translate,
            GizmoOp::Rotate,
            GizmoOp::Scale,
            GizmoOp::Bounds,
        ] {
            let mut list = DrawList::new();
            draw_gizmo(&mut list, op, &frame, &style, &state);
            assert_draw_list_valid(&list);
        }
    }

    #[test]
    fn local_vs_world_mode_rotates_gizmo_axes() {
        let view = GizmoMat4::look_at_rh(
            GizmoVec3::new(0.0, 2.0, 6.0),
            GizmoVec3::ZERO,
            GizmoVec3::Y,
        );
        let proj = GizmoMat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let model = GizmoMat4::from_axis_angle(GizmoVec3::Y, FRAC_PI_2);
        let local_f =
            GizmoFrame::from_matrices(&view, &proj, &model, GizmoMode::Local, test_viewport(), 80.0);
        let world_f =
            GizmoFrame::from_matrices(&view, &proj, &model, GizmoMode::World, test_viewport(), 80.0);
        assert!(local_f.axes[0].dot(world_f.axes[0]).abs() < 1e-4);
        assert!((local_f.axes[0].dot(world_f.axes[2]).abs() - 1.0).abs() < 1e-4);
    }

    // --- Hit-testing tests ---

    #[test]
    fn hit_test_translate_detects_center_axes_planes_and_miss() {
        let frame = test_camera_frame();
        let style = GizmoStyle::default();

        let center = frame.project(frame.origin).unwrap();
        assert_eq!(
            hit_test_gizmo_axis(center, GizmoOp::Translate, &frame, &style),
            GizmoAxis::Xyz
        );

        for (idx, expected) in [(0, GizmoAxis::X), (1, GizmoAxis::Y), (2, GizmoAxis::Z)] {
            let p = frame.project(frame.axis_point(idx, 0.85)).unwrap();
            assert_eq!(
                hit_test_gizmo_axis(p, GizmoOp::Translate, &frame, &style),
                expected
            );
        }

        for (axis, a, b) in [
            (GizmoAxis::Xy, 0, 1),
            (GizmoAxis::Xz, 0, 2),
            (GizmoAxis::Yz, 1, 2),
        ] {
            if frame.plane_is_visible(a, b) {
                let q = frame
                    .plane_quad_screen(a, b, style.plane_offset_frac, style.plane_size_frac)
                    .unwrap();
                let c = (q[0] + q[1] + q[2] + q[3]) * 0.25;
                assert_eq!(
                    hit_test_gizmo_axis(c, GizmoOp::Translate, &frame, &style),
                    axis
                );
            }
        }

        assert_eq!(
            hit_test_gizmo_axis(Vec2::new(10.0, 10.0), GizmoOp::Translate, &frame, &style),
            GizmoAxis::None
        );
    }

    #[test]
    fn hit_test_rotate_detects_axis_rings_and_screen_ring() {
        let frame = test_camera_frame();
        let style = GizmoStyle::default();
        let (center_s, screen_r) = frame.screen_center_and_radius().unwrap();

        // Point directly on outer Screen ring.
        let screen_pt = Vec2::new(
            center_s.x + screen_r * style.screen_ring_radius_frac,
            center_s.y,
        );
        assert_eq!(
            hit_test_gizmo_axis(screen_pt, GizmoOp::Rotate, &frame, &style),
            GizmoAxis::Screen
        );

        // Front-most point on each axis ring should resolve to its ring (or closest front ring).
        let to_cam = frame.to_camera_dir();
        for (idx, expected) in [(0, GizmoAxis::X), (1, GizmoAxis::Y), (2, GizmoAxis::Z)] {
            let (u, v) = GizmoVec3::orthonormal_basis(frame.axes[idx]);
            let mut best_p = None;
            let mut best_dot = -2.0_f32;
            for s in 0..48 {
                let a = (s as f32 / 48.0) * TAU;
                let off = u * a.cos() + v * a.sin();
                let d = off.dot(to_cam);
                if d > best_dot {
                    best_dot = d;
                    best_p = frame.project(frame.origin + off * frame.world_scale);
                }
            }
            let hit = hit_test_gizmo_axis(best_p.unwrap(), GizmoOp::Rotate, &frame, &style);
            assert!(
                hit == expected || hit.is_single_axis(),
                "expected ring hit for {expected:?}, got {hit:?}"
            );
        }

        // Far outside returns None.
        assert_eq!(
            hit_test_gizmo_axis(Vec2::new(5.0, 5.0), GizmoOp::Rotate, &frame, &style),
            GizmoAxis::None
        );
    }

    #[test]
    fn hit_test_scale_and_bounds_detect_handles() {
        let frame = test_camera_frame();
        let style = GizmoStyle::default();
        let center = frame.project(frame.origin).unwrap();
        assert_eq!(
            hit_test_gizmo_axis(center, GizmoOp::Scale, &frame, &style),
            GizmoAxis::Xyz
        );
        let tip_x = frame.project(frame.axis_point(0, 1.0)).unwrap();
        assert_eq!(
            hit_test_gizmo_axis(tip_x, GizmoOp::Scale, &frame, &style),
            GizmoAxis::X
        );

        let bmin = GizmoVec3::splat(-0.5);
        let bmax = GizmoVec3::splat(0.5);
        let c0 = frame.project(bounds_corners_world(&frame, bmin, bmax)[0]).unwrap();
        assert_eq!(hit_test_bounds_handle(c0, &frame, &style, bmin, bmax), Some(0));
        assert_eq!(
            hit_test_bounds_handle(Vec2::new(2.0, 2.0), &frame, &style, bmin, bmax),
            None
        );
    }

    // --- View cube tests ---

    #[test]
    fn view_cube_draws_and_hits_front_face_and_edges() {
        let mut list = DrawList::new();
        let style = GizmoStyle::default();
        let center = Vec2::new(1180.0, 100.0);
        let view = GizmoMat4::look_at_rh(
            GizmoVec3::new(0.0, 0.0, 5.0),
            GizmoVec3::ZERO,
            GizmoVec3::Y,
        );

        draw_view_cube(&mut list, center, &view, &style, ViewCubePart::Face(ViewCubeFace::PosZ));
        assert_draw_list_valid(&list);

        // Dead center when looking along -Z hits +Z face.
        let hit = hit_test_view_cube(center, center, &view, &style).expect("must hit +Z face");
        assert_eq!(hit.part, ViewCubePart::Face(ViewCubeFace::PosZ));
        assert!((hit.direction.z - 1.0).abs() < 1e-4);

        // Top-right corner of the +Z face hits (+1, +1, +1) corner.
        let half = style.view_cube_size * 0.5;
        let corner_pt = Vec2::new(center.x + half * 0.9, center.y - half * 0.9);
        let c_hit = hit_test_view_cube(corner_pt, center, &view, &style).expect("must hit corner");
        assert!(c_hit.part.is_corner() || c_hit.part.is_edge());
        assert!(c_hit.direction.length() > 0.99);

        // Outside returns None.
        assert!(hit_test_view_cube(Vec2::new(20.0, 20.0), center, &view, &style).is_none());
    }

    #[test]
    fn view_cube_snap_view_matrix_handles_all_faces_including_poles() {
        for face in ViewCubeFace::ALL {
            let vm = view_cube_snap_view_matrix(face.normal(), GizmoVec3::ZERO, 10.0);
            let inv = vm.inverse().expect("snap view matrix must be invertible");
            let eye = inv.translation();
            let expected = face.normal() * 10.0;
            assert!(
                (eye - expected).length() < 1e-3,
                "face {face:?}: eye {eye:?} != {expected:?}"
            );
        }
    }

    #[test]
    fn degenerate_behind_camera_frame_does_not_panic() {
        let view = GizmoMat4::look_at_rh(
            GizmoVec3::new(0.0, 0.0, 5.0),
            GizmoVec3::new(0.0, 0.0, 10.0),
            GizmoVec3::Y,
        );
        let proj = GizmoMat4::perspective_rh(60.0_f32.to_radians(), 1.0, 0.1, 100.0);
        let frame = GizmoFrame::from_matrices(
            &view,
            &proj,
            &GizmoMat4::IDENTITY,
            GizmoMode::World,
            test_viewport(),
            80.0,
        );
        let style = GizmoStyle::default();
        let mut list = DrawList::new();
        for op in [
            GizmoOp::Translate,
            GizmoOp::Rotate,
            GizmoOp::Scale,
            GizmoOp::Bounds,
        ] {
            draw_gizmo(&mut list, op, &frame, &style, &GizmoState::default());
            assert_eq!(
                hit_test_gizmo_axis(Vec2::new(640.0, 360.0), op, &frame, &style),
                GizmoAxis::None
            );
        }
    }
}
