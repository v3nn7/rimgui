// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure-Rust 3D viewport gizmo math and `DrawList` overlay renderers.
//!
//! Provides column-major 4×4 matrix math targeting right-handed view space
//! (`-Z` forward, `+Y` up) and `[0, 1]` NDC depth (matching `wgpu`), plus
//! clipped 2D wireframe overlays for grids, RGB axis gizmos, and 3D AABB
//! selection boxes.

use core::ops::{Add, Mul, Neg, Sub};

use crate::draw::DrawList;
use crate::types::{IM_COL32_A_MASK, Rect, Vec2, im_col32};

// ---------------------------------------------------------------------------
// Vec3
// ---------------------------------------------------------------------------

/// 3D single-precision Euclidean vector.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const ONE: Self = Self {
        x: 1.0,
        y: 1.0,
        z: 1.0,
    };
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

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

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn add(self, other: Self) -> Self {
        Self {
            x: self.x + other.x,
            y: self.y + other.y,
            z: self.z + other.z,
        }
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn sub(self, other: Self) -> Self {
        Self {
            x: self.x - other.x,
            y: self.y - other.y,
            z: self.z - other.z,
        }
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn mul(self, scalar: f32) -> Self {
        Self {
            x: self.x * scalar,
            y: self.y * scalar,
            z: self.z * scalar,
        }
    }

    #[inline]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[inline]
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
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

    /// Returns a unit vector in the same direction, or [`Self::ZERO`] if length ≤ `1e-8`.
    #[inline]
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 1.0e-8 {
            self.mul(1.0 / len)
        } else {
            Self::ZERO
        }
    }
}

impl From<[f32; 3]> for Vec3 {
    #[inline]
    fn from(v: [f32; 3]) -> Self {
        Self::new(v[0], v[1], v[2])
    }
}

impl From<Vec3> for [f32; 3] {
    #[inline]
    fn from(v: Vec3) -> Self {
        v.to_array()
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Vec3::add(self, rhs)
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Vec3::sub(self, rhs)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Vec3::mul(self, rhs)
    }
}

impl Mul<Vec3> for f32 {
    type Output = Vec3;
    #[inline]
    fn mul(self, rhs: Vec3) -> Vec3 {
        Vec3::mul(rhs, self)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }
}

// ---------------------------------------------------------------------------
// Mat4 (column-major)
// ---------------------------------------------------------------------------

/// Column-major 4×4 single-precision transformation matrix (`m[col * 4 + row]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Mat4(pub [f32; 16]);

impl Default for Mat4 {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

impl Mat4 {
    /// Returns the 4×4 identity matrix.
    #[inline]
    pub const fn identity() -> Self {
        Self([
            1.0, 0.0, 0.0, 0.0, // col 0
            0.0, 1.0, 0.0, 0.0, // col 1
            0.0, 0.0, 1.0, 0.0, // col 2
            0.0, 0.0, 0.0, 1.0, // col 3
        ])
    }

    /// Right-handed perspective projection matrix mapping `z ∈ [-near, -far]` to NDC `[0, 1]`.
    pub fn perspective_rh(fov_y_radians: f32, aspect: f32, near: f32, far: f32) -> Self {
        let f = 1.0 / (fov_y_radians * 0.5).tan();
        let inv_nf = 1.0 / (near - far);
        Self([
            f / aspect,
            0.0,
            0.0,
            0.0,
            0.0,
            f,
            0.0,
            0.0,
            0.0,
            0.0,
            far * inv_nf,
            -1.0,
            0.0,
            0.0,
            near * far * inv_nf,
            0.0,
        ])
    }

    /// Right-handed view matrix looking from `eye` toward `center` with world `up`.
    pub fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Self {
        let f = center.sub(eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Self([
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
        ])
    }

    /// Translation matrix moving points by `translation`.
    #[inline]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self([
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            translation.x,
            translation.y,
            translation.z,
            1.0,
        ])
    }

    /// Euler XYZ rotation matrix (`Rz(rz) * Ry(ry) * Rx(rx)`) in radians.
    pub fn from_rotation_xyz(rx: f32, ry: f32, rz: f32) -> Self {
        let (sx, cx) = rx.sin_cos();
        let (sy, cy) = ry.sin_cos();
        let (sz, cz) = rz.sin_cos();

        let rot_x = Self([
            1.0, 0.0, 0.0, 0.0, // col 0
            0.0, cx, sx, 0.0, // col 1
            0.0, -sx, cx, 0.0, // col 2
            0.0, 0.0, 0.0, 1.0, // col 3
        ]);
        let rot_y = Self([
            cy, 0.0, -sy, 0.0, // col 0
            0.0, 1.0, 0.0, 0.0, // col 1
            sy, 0.0, cy, 0.0, // col 2
            0.0, 0.0, 0.0, 1.0, // col 3
        ]);
        let rot_z = Self([
            cz, sz, 0.0, 0.0, // col 0
            -sz, cz, 0.0, 0.0, // col 1
            0.0, 0.0, 1.0, 0.0, // col 2
            0.0, 0.0, 0.0, 1.0, // col 3
        ]);

        rot_z.mul(rot_y).mul(rot_x)
    }

    /// Non-uniform scaling matrix.
    #[inline]
    pub const fn from_scale(scale: Vec3) -> Self {
        Self([
            scale.x, 0.0, 0.0, 0.0, // col 0
            0.0, scale.y, 0.0, 0.0, // col 1
            0.0, 0.0, scale.z, 0.0, // col 2
            0.0, 0.0, 0.0, 1.0, // col 3
        ])
    }

    /// Column-major matrix multiplication (`self * rhs`).
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        let a = &self.0;
        let b = &rhs.0;
        let mut out = [0.0f32; 16];
        for c in 0..4 {
            let bc = c * 4;
            for r in 0..4 {
                out[bc + r] = a[r] * b[bc]
                    + a[4 + r] * b[bc + 1]
                    + a[8 + r] * b[bc + 2]
                    + a[12 + r] * b[bc + 3];
            }
        }
        Self(out)
    }

    /// Transforms a 3D point `(p.x, p.y, p.z, 1.0)` with perspective divide when `|w| > 1e-6`.
    #[inline]
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        let [x, y, z, w] = self.mul_point_clip(p);
        if w.abs() > 1.0e-6 {
            let inv_w = 1.0 / w;
            Vec3::new(x * inv_w, y * inv_w, z * inv_w)
        } else {
            Vec3::new(x, y, z)
        }
    }

    #[inline]
    fn mul_point_clip(&self, p: Vec3) -> [f32; 4] {
        let m = &self.0;
        [
            m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
            m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15],
        ]
    }
}

impl Mul for Mat4 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Mat4::mul(self, rhs)
    }
}

// ---------------------------------------------------------------------------
// Projection & clipping helpers
// ---------------------------------------------------------------------------

const NEAR_W_EPS: f32 = 1.0e-4;

#[inline]
fn clip_to_screen(clip: [f32; 4], rect: Rect) -> Option<Vec2> {
    let cw = clip[3];
    if cw <= NEAR_W_EPS {
        return None;
    }
    let inv_w = 1.0 / cw;
    let ndc_x = clip[0] * inv_w;
    let ndc_y = clip[1] * inv_w;
    let sx = rect.min.x + (ndc_x * 0.5 + 0.5) * rect.width();
    let sy = rect.min.y + (0.5 - ndc_y * 0.5) * rect.height();
    if sx.is_finite() && sy.is_finite() {
        Some(Vec2::new(sx, sy))
    } else {
        None
    }
}

#[inline]
fn lerp_clip(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ]
}

fn clip_plane_min(ca: &mut [f32; 4], cb: &mut [f32; 4], da: f32, db: f32) -> bool {
    if da < 0.0 && db < 0.0 {
        return false;
    }
    if da < 0.0 {
        let denom = da - db;
        if denom.abs() <= 1.0e-12 {
            return false;
        }
        *ca = lerp_clip(*ca, *cb, da / denom);
    } else if db < 0.0 {
        let denom = da - db;
        if denom.abs() <= 1.0e-12 {
            return false;
        }
        *cb = lerp_clip(*ca, *cb, da / denom);
    }
    true
}

/// Clips a 3D line segment against the camera near plane (`z >= 0`, `w >= eps`)
/// and projects both endpoints into `rect` screen coordinates.
fn project_segment(view_proj: &Mat4, a: Vec3, b: Vec3, rect: Rect) -> Option<(Vec2, Vec2)> {
    let mut ca = view_proj.mul_point_clip(a);
    let mut cb = view_proj.mul_point_clip(b);

    // Clip against near plane (cz >= 0 for [0, 1] depth).
    let za = ca[2];
    let zb = cb[2];
    if !clip_plane_min(&mut ca, &mut cb, za, zb) {
        return None;
    }

    // Clip against w >= NEAR_W_EPS to prevent behind-camera projection flips.
    let wa = ca[3] - NEAR_W_EPS;
    let wb = cb[3] - NEAR_W_EPS;
    if !clip_plane_min(&mut ca, &mut cb, wa, wb) {
        return None;
    }

    let p0 = clip_to_screen(ca, rect)?;
    let p1 = clip_to_screen(cb, rect)?;
    Some((p0, p1))
}

/// Projects a 3D world-space point into 2D screen coordinates within `rect`.
///
/// Assumes a `[0, 1]` NDC depth range and top-left screen origin (`+Y` down).
/// Returns `None` if the point lies behind the camera, outside `[near, far]`,
/// or if `rect` is empty.
pub fn project_to_viewport(view_proj: &Mat4, world_pos: Vec3, rect: Rect) -> Option<Vec2> {
    if rect.is_empty() {
        return None;
    }
    let clip = view_proj.mul_point_clip(world_pos);
    let cw = clip[3];
    if cw <= NEAR_W_EPS {
        return None;
    }
    let ndc_z = clip[2] / cw;
    if !(0.0..=1.0).contains(&ndc_z) {
        return None;
    }
    clip_to_screen(clip, rect)
}

// ---------------------------------------------------------------------------
// DrawList 3D overlay renderers
// ---------------------------------------------------------------------------

/// Draws an XZ-plane reference grid clipped to `rect`.
///
/// Lines along `X = 0` and `Z = 0` are stroked slightly thicker so the world
/// origin reads clearly.
pub fn draw_grid_overlay(
    dl: &mut DrawList,
    view_proj: &Mat4,
    rect: Rect,
    half_extent: f32,
    step: f32,
    col: u32,
) {
    if rect.is_empty()
        || (col & IM_COL32_A_MASK) == 0
        || half_extent <= 0.0
        || step <= 0.0
        || !half_extent.is_finite()
        || !step.is_finite()
    {
        return;
    }

    let half_steps = (half_extent / step).floor().min(200.0) as i32;
    dl.push_clip_rect(rect.min, rect.max, true);

    for i in -half_steps..=half_steps {
        let coord = i as f32 * step;
        let thickness = if i == 0 { 1.5 } else { 1.0 };

        // Line parallel to Z axis.
        if let Some((p0, p1)) = project_segment(
            view_proj,
            Vec3::new(coord, 0.0, -half_extent),
            Vec3::new(coord, 0.0, half_extent),
            rect,
        ) {
            dl.add_line(p0, p1, col, thickness);
        }

        // Line parallel to X axis.
        if let Some((p0, p1)) = project_segment(
            view_proj,
            Vec3::new(-half_extent, 0.0, coord),
            Vec3::new(half_extent, 0.0, coord),
            rect,
        ) {
            dl.add_line(p0, p1, col, thickness);
        }
    }

    dl.pop_clip_rect();
}

/// Draws an RGB world/local axis triad (`+X` red, `+Y` green, `+Z` blue) with arrowheads.
pub fn draw_axis_gizmo(
    dl: &mut DrawList,
    view_proj: &Mat4,
    origin: Vec3,
    len: f32,
    rect: Rect,
) {
    if rect.is_empty() || len <= 0.0 || !len.is_finite() {
        return;
    }

    let axes = [
        (Vec3::new(len, 0.0, 0.0), im_col32(235, 75, 75, 255)),
        (Vec3::new(0.0, len, 0.0), im_col32(75, 215, 95, 255)),
        (Vec3::new(0.0, 0.0, len), im_col32(75, 135, 240, 255)),
    ];

    dl.push_clip_rect(rect.min, rect.max, true);

    for (dir_3d, col) in axes {
        if let Some((p0, p1)) = project_segment(view_proj, origin, origin.add(dir_3d), rect) {
            dl.add_line(p0, p1, col, 2.2);

            let seg = p1 - p0;
            let seg_len = seg.length();
            if seg_len > 6.0 {
                let dir = seg * (1.0 / seg_len);
                let perp = Vec2::new(-dir.y, dir.x);
                let head_len = (seg_len * 0.22).clamp(6.0, 12.0);
                let head_half_w = head_len * 0.45;
                let base = p1 - dir * head_len;
                // Clockwise in screen space (+Y down).
                dl.add_triangle_filled(
                    p1,
                    base + perp * head_half_w,
                    base - perp * head_half_w,
                    col,
                );
            }
        }
    }

    if let Some(pivot) = project_to_viewport(view_proj, origin, rect) {
        dl.add_circle_filled(pivot, 3.0, im_col32(245, 245, 245, 255));
    }

    dl.pop_clip_rect();
}

/// Draws a wireframe 3D axis-aligned bounding box centered at `center` with `half_extents`.
pub fn draw_selection_box_3d(
    dl: &mut DrawList,
    view_proj: &Mat4,
    center: Vec3,
    half_extents: Vec3,
    rect: Rect,
    col: u32,
) {
    if rect.is_empty() || (col & IM_COL32_A_MASK) == 0 {
        return;
    }

    let min = center.sub(half_extents);
    let max = center.add(half_extents);
    let corners = [
        Vec3::new(min.x, min.y, min.z), // 0
        Vec3::new(max.x, min.y, min.z), // 1
        Vec3::new(max.x, max.y, min.z), // 2
        Vec3::new(min.x, max.y, min.z), // 3
        Vec3::new(min.x, min.y, max.z), // 4
        Vec3::new(max.x, min.y, max.z), // 5
        Vec3::new(max.x, max.y, max.z), // 6
        Vec3::new(min.x, max.y, max.z), // 7
    ];
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];

    dl.push_clip_rect(rect.min, rect.max, true);

    for (i, j) in EDGES {
        if let Some((p0, p1)) = project_segment(view_proj, corners[i], corners[j], rect) {
            dl.add_line(p0, p1, col, 1.5);
        }
    }

    dl.pop_clip_rect();
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::FRAC_PI_2;

    fn assert_near(a: f32, b: f32, eps: f32) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} to be within {eps} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    fn assert_vec3_near(a: Vec3, b: Vec3, eps: f32) {
        assert_near(a.x, b.x, eps);
        assert_near(a.y, b.y, eps);
        assert_near(a.z, b.z, eps);
    }

    fn assert_indices_valid(dl: &DrawList) {
        for cmd in &dl.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= dl.idx_buffer.len(), "cmd idx range out of bounds");
            for &idx in &dl.idx_buffer[cmd.idx_offset as usize..end] {
                assert!(
                    (cmd.vtx_offset + idx) < dl.vtx_buffer.len() as u32,
                    "vertex index out of bounds"
                );
            }
        }
    }

    #[test]
    fn vec3_arithmetic_and_products() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(4.0, -1.0, 2.0);
        assert_eq!(a.add(b), Vec3::new(5.0, 1.0, 5.0));
        assert_eq!(a.sub(b), Vec3::new(-3.0, 3.0, 1.0));
        assert_eq!(a.mul(2.0), Vec3::new(2.0, 4.0, 6.0));
        assert_near(a.dot(b), 8.0, 1.0e-6);
        assert_eq!(Vec3::X.cross(Vec3::Y), Vec3::Z);
        assert_eq!(Vec3::Y.cross(Vec3::Z), Vec3::X);
        assert_eq!(Vec3::Z.cross(Vec3::X), Vec3::Y);

        let v = Vec3::new(3.0, 4.0, 0.0);
        assert_near(v.length(), 5.0, 1.0e-6);
        assert_vec3_near(v.normalize(), Vec3::new(0.6, 0.8, 0.0), 1.0e-6);
        assert_eq!(Vec3::ZERO.normalize(), Vec3::ZERO);
    }

    #[test]
    fn mat4_multiplication_and_transforms() {
        let id = Mat4::identity();
        assert_eq!(id.mul(id), id);

        let p = Vec3::new(1.0, 2.0, 3.0);
        assert_vec3_near(id.transform_point(p), p, 1.0e-6);

        let t = Mat4::from_translation(Vec3::new(10.0, 20.0, 30.0));
        let s = Mat4::from_scale(Vec3::new(2.0, 3.0, 4.0));
        let ts = t.mul(s);
        assert_vec3_near(ts.transform_point(p), Vec3::new(12.0, 26.0, 42.0), 1.0e-5);

        let rx = Mat4::from_rotation_xyz(FRAC_PI_2, 0.0, 0.0);
        assert_vec3_near(rx.transform_point(Vec3::Y), Vec3::Z, 1.0e-5);

        let ry = Mat4::from_rotation_xyz(0.0, FRAC_PI_2, 0.0);
        assert_vec3_near(ry.transform_point(Vec3::Z), Vec3::X, 1.0e-5);

        let rz = Mat4::from_rotation_xyz(0.0, 0.0, FRAC_PI_2);
        assert_vec3_near(rz.transform_point(Vec3::X), Vec3::Y, 1.0e-5);

        // Associativity: (t * rz) * s == t * (rz * s)
        let lhs = t.mul(rz).mul(s);
        let rhs = t.mul(rz.mul(s));
        for (&a, &b) in lhs.0.iter().zip(rhs.0.iter()) {
            assert_near(a, b, 1.0e-5);
        }
    }

    #[test]
    fn mat4_look_at_rh_maps_eye_target_and_axes() {
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let target = Vec3::ZERO;
        let view = Mat4::look_at_rh(eye, target, Vec3::Y);

        assert_vec3_near(view.transform_point(eye), Vec3::ZERO, 1.0e-5);
        assert_vec3_near(
            view.transform_point(target),
            Vec3::new(0.0, 0.0, -5.0),
            1.0e-5,
        );
        assert_vec3_near(view.transform_point(eye.add(Vec3::X)), Vec3::X, 1.0e-5);
        assert_vec3_near(view.transform_point(eye.add(Vec3::Y)), Vec3::Y, 1.0e-5);

        // Angled camera checks forward depth matches distance.
        let eye2 = Vec3::new(3.0, 4.0, 5.0);
        let target2 = Vec3::new(1.0, 0.0, -1.0);
        let dist = target2.sub(eye2).length();
        let view2 = Mat4::look_at_rh(eye2, target2, Vec3::Y);
        assert_vec3_near(view2.transform_point(eye2), Vec3::ZERO, 1.0e-4);
        assert_vec3_near(
            view2.transform_point(target2),
            Vec3::new(0.0, 0.0, -dist),
            1.0e-4,
        );
    }

    #[test]
    fn project_to_viewport_accuracy_and_clipping() {
        let rect = Rect::from_coords(100.0, 50.0, 900.0, 650.0);
        let aspect = rect.width() / rect.height();
        let proj = Mat4::perspective_rh(FRAC_PI_2, aspect, 0.1, 100.0);
        let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let vp = proj.mul(view);

        // Center point maps to rect center.
        let center_px = project_to_viewport(&vp, Vec3::ZERO, rect).expect("origin visible");
        assert_near(center_px.x, 500.0, 1.0e-3);
        assert_near(center_px.y, 350.0, 1.0e-3);

        // Top-right corner of frustum at z = 0 (distance 5, tan(45 deg) = 1.0).
        let top_right =
            project_to_viewport(&vp, Vec3::new(5.0 * aspect, 5.0, 0.0), rect).expect("corner");
        assert_near(top_right.x, rect.max.x, 1.0e-3);
        assert_near(top_right.y, rect.min.y, 1.0e-3);

        // Right moves +X on screen, up moves -Y on screen.
        let right_px = project_to_viewport(&vp, Vec3::X, rect).expect("right visible");
        assert!(right_px.x > center_px.x);
        assert_near(right_px.y, center_px.y, 1.0e-3);

        let up_px = project_to_viewport(&vp, Vec3::Y, rect).expect("up visible");
        assert_near(up_px.x, center_px.x, 1.0e-3);
        assert!(up_px.y < center_px.y);

        // Behind camera, past far plane, and empty rect return None.
        assert!(project_to_viewport(&vp, Vec3::new(0.0, 0.0, 10.0), rect).is_none());
        assert!(project_to_viewport(&vp, Vec3::new(0.0, 0.0, -120.0), rect).is_none());
        assert!(project_to_viewport(&vp, Vec3::ZERO, Rect::ZERO).is_none());
    }

    #[test]
    fn draw_overlays_emit_valid_geometry() {
        let rect = Rect::from_coords(0.0, 0.0, 800.0, 600.0);
        let proj = Mat4::perspective_rh(FRAC_PI_2, 800.0 / 600.0, 0.1, 100.0);
        let view = Mat4::look_at_rh(Vec3::new(4.0, 3.0, 5.0), Vec3::ZERO, Vec3::Y);
        let vp = proj.mul(view);

        let mut dl = DrawList::new();
        dl.reset_for_new_frame();

        draw_grid_overlay(&mut dl, &vp, rect, 4.0, 1.0, im_col32(120, 120, 120, 180));
        let after_grid = dl.vtx_buffer.len();
        assert!(after_grid > 0);
        assert_indices_valid(&dl);

        draw_axis_gizmo(&mut dl, &vp, Vec3::ZERO, 1.5, rect);
        let after_axis = dl.vtx_buffer.len();
        assert!(after_axis > after_grid);
        assert_indices_valid(&dl);

        draw_selection_box_3d(
            &mut dl,
            &vp,
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::splat(0.5),
            rect,
            im_col32(255, 200, 50, 255),
        );
        assert!(dl.vtx_buffer.len() > after_axis);
        assert_indices_valid(&dl);

        // Degenerate inputs emit nothing.
        let mut empty_dl = DrawList::new();
        empty_dl.reset_for_new_frame();
        draw_grid_overlay(&mut empty_dl, &vp, rect, 0.0, 1.0, im_col32(255, 255, 255, 255));
        draw_grid_overlay(&mut empty_dl, &vp, rect, 4.0, 1.0, 0);
        draw_axis_gizmo(&mut empty_dl, &vp, Vec3::ZERO, 0.0, rect);
        draw_selection_box_3d(&mut empty_dl, &vp, Vec3::ZERO, Vec3::ONE, Rect::ZERO, 0xFFFF_FFFF);
        assert_eq!(empty_dl.vtx_buffer.len(), 0);
    }
}
