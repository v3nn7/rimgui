// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! `ImGuizmo`-style 3D transform math, decomposition, and ray intersection queries.
//!
//! All matrices use **column-major** storage matching OpenGL / GLM / `ImGuizmo`:
//! element `(row, col)` is stored at `m[col * 4 + row]`.
//!
//! | Column 0 (X) | Column 1 (Y) | Column 2 (Z) | Column 3 (T) |
//! |--------------|--------------|--------------|--------------|
//! | `m[0]`       | `m[4]`       | `m[8]`       | `m[12]`      |
//! | `m[1]`       | `m[5]`       | `m[9]`       | `m[13]`      |
//! | `m[2]`       | `m[6]`       | `m[10]`      | `m[14]`      |
//! | `m[3]`       | `m[7]`       | `m[11]`      | `m[15]`      |
//!
//! # Contents
//! - [`Vec3`] — 3D vector math with orthonormal basis helpers and operator overloads.
//! - [`EulerOrder`] & [`Quat`] — unit quaternions with Hamilton multiplication, norm,
//!   conjugate, inverse, shortest-arc `slerp`, `nlerp`, axis-angle, unit-vector alignment,
//!   all 6 intrinsic Euler orders (`from_euler` / `to_euler`), and matrix conversion.
//! - [`Mat4x4`], [`Trs`], [`TrsWithShear`] — full 4×4 matrix algebra (`inverse`,
//!   `transpose`, `det`), TRS decomposition/recomposition (including negative-scale
//!   reflections and shear extraction), `ImGuizmo` degree-based component helpers, camera
//!   matrices (`look_at_rh`, `look_at_lh`, `perspective_rh`, `perspective_lh`,
//!   `perspective_gl`, `orthographic_rh`, `orthographic_lh`), and gizmo screen scaling.
//! - [`Plane`], [`Sphere`], [`Aabb`], [`FrustumPlanes`], [`Ray`] — geometric primitives
//!   and intersection queries: [`ray_plane_intersect`], [`ray_sphere_intersect`],
//!   [`ray_aabb_intersect`], [`unproject_screen_to_ray`], [`project_world_to_screen`],
//!   [`closest_points_on_rays`], [`closest_points_on_positive_rays`], and
//!   [`closest_points_on_segments`].

use core::f32::consts::{PI, TAU};
use core::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign,
};

use crate::types::{Vec2, Vec4};

// ---------------------------------------------------------------------------
// Constants & scalar helpers
// ---------------------------------------------------------------------------

/// General floating-point tolerance for geometric comparisons.
pub const EPSILON: f32 = 1e-6;

/// Tolerance for singular matrix / zero-scale rejection during decomposition.
pub const DECOMPOSE_EPSILON: f32 = 1e-7;

/// Tolerance near `|sin(theta)| = 1` for Euler gimbal-lock detection.
pub const GIMBAL_EPSILON: f32 = 0.999_999;

/// Tolerance below which a ray and plane or two rays are treated as parallel.
pub const PARALLEL_EPSILON: f32 = 1e-7;

/// Returns `true` if `|a - b| <= eps`.
#[inline]
pub fn approx_eq_f32(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

/// Converts degrees to radians.
#[inline]
pub fn deg_to_rad(degrees: f32) -> f32 {
    degrees * (PI / 180.0)
}

/// Converts radians to degrees.
#[inline]
pub fn rad_to_deg(radians: f32) -> f32 {
    radians * (180.0 / PI)
}

/// Wraps an angle in radians into `(-PI, PI]`.
#[inline]
pub fn wrap_angle_rad(angle: f32) -> f32 {
    let mut a = (angle + PI) % TAU;
    if a < 0.0 {
        a += TAU;
    }
    a - PI
}

/// Snaps a scalar `value` to the nearest multiple of `snap` when `snap > 0.0`.
///
/// Mirrors `ImGuizmo`'s snap behavior: if `snap <= 0.0` or non-finite, `value` is
/// returned unchanged.
#[inline]
pub fn snap_scalar(value: f32, snap: f32) -> f32 {
    if !snap.is_finite() || snap <= 0.0 {
        return value;
    }
    let modulo = value % snap;
    if modulo.abs() > snap * 0.5 {
        value - modulo + snap * modulo.signum()
    } else {
        value - modulo
    }
}

/// Snaps each component of `value` to its corresponding grid increment in `snap`.
#[inline]
pub fn snap_vec3(value: Vec3, snap: Vec3) -> Vec3 {
    Vec3::new(
        snap_scalar(value.x, snap.x),
        snap_scalar(value.y, snap.y),
        snap_scalar(value.z, snap.z),
    )
}

// ---------------------------------------------------------------------------
// Vec3
// ---------------------------------------------------------------------------

/// A 3-component single-precision vector.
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
    pub const NEG_X: Self = Self {
        x: -1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const NEG_Y: Self = Self {
        x: 0.0,
        y: -1.0,
        z: 0.0,
    };
    pub const NEG_Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: -1.0,
    };

    /// Creates a new `Vec3`.
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Creates a `Vec3` with all components set to `v`.
    #[inline]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }

    /// Converts this vector to `[x, y, z]`.
    #[inline]
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    /// Extends this vector to a [`Vec4`] with the supplied `w` component.
    #[inline]
    pub const fn extend(self, w: f32) -> Vec4 {
        Vec4::new(self.x, self.y, self.z, w)
    }

    /// Drops `z` to return a [`Vec2`].
    #[inline]
    pub const fn xy(self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }

    /// Returns `true` if all components are finite (not NaN or infinite).
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Returns the squared Euclidean length.
    #[inline]
    pub fn length_sqr(self) -> f32 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    /// Returns the Euclidean length.
    #[inline]
    pub fn length(self) -> f32 {
        self.length_sqr().sqrt()
    }

    /// Returns the dot product with `other`.
    #[inline]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Returns the right-handed cross product `self × other`.
    #[inline]
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    /// Returns the squared Euclidean distance to `other`.
    #[inline]
    pub fn distance_sqr(self, other: Self) -> f32 {
        (self - other).length_sqr()
    }

    /// Returns the Euclidean distance to `other`.
    #[inline]
    pub fn distance(self, other: Self) -> f32 {
        self.distance_sqr(other).sqrt()
    }

    /// Returns a unit vector in the direction of `self`, or `None` if zero/non-finite.
    #[inline]
    pub fn normalized(self) -> Option<Self> {
        let len_sq = self.length_sqr();
        if !len_sq.is_finite() || len_sq <= DECOMPOSE_EPSILON * DECOMPOSE_EPSILON {
            None
        } else {
            let inv = len_sq.sqrt().recip();
            Some(self * inv)
        }
    }

    /// Returns a unit vector in the direction of `self`, or [`Self::ZERO`] if degenerate.
    #[inline]
    pub fn normalized_or_zero(self) -> Self {
        self.normalized().unwrap_or(Self::ZERO)
    }

    /// Linearly interpolates between `self` and `other` by `t`.
    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        self + (other - self) * t
    }

    /// Component-wise minimum.
    #[inline]
    pub fn min(self, other: Self) -> Self {
        Self {
            x: self.x.min(other.x),
            y: self.y.min(other.y),
            z: self.z.min(other.z),
        }
    }

    /// Component-wise maximum.
    #[inline]
    pub fn max(self, other: Self) -> Self {
        Self {
            x: self.x.max(other.x),
            y: self.y.max(other.y),
            z: self.z.max(other.z),
        }
    }

    /// Component-wise clamp between `min` and `max`.
    #[inline]
    pub fn clamp(self, min: Self, max: Self) -> Self {
        self.max(min).min(max)
    }

    /// Component-wise absolute value.
    #[inline]
    pub fn abs(self) -> Self {
        Self {
            x: self.x.abs(),
            y: self.y.abs(),
            z: self.z.abs(),
        }
    }

    /// Returns the smallest component.
    #[inline]
    pub fn min_element(self) -> f32 {
        self.x.min(self.y).min(self.z)
    }

    /// Returns the largest component.
    #[inline]
    pub fn max_element(self) -> f32 {
        self.x.max(self.y).max(self.z)
    }

    /// Projects `self` onto `onto`. Returns [`Self::ZERO`] if `onto` is zero.
    #[inline]
    pub fn project_onto(self, onto: Self) -> Self {
        let denom = onto.length_sqr();
        if denom <= DECOMPOSE_EPSILON * DECOMPOSE_EPSILON {
            Self::ZERO
        } else {
            onto * (self.dot(onto) / denom)
        }
    }

    /// Returns the component of `self` perpendicular to `from`.
    #[inline]
    pub fn reject_from(self, from: Self) -> Self {
        self - self.project_onto(from)
    }

    /// Reflects `self` across the plane with unit `normal`.
    #[inline]
    pub fn reflect(self, normal: Self) -> Self {
        self - normal * (2.0 * self.dot(normal))
    }

    /// Returns the angle in radians `[0, PI]` between `self` and `other`.
    ///
    /// Returns `0.0` if either vector is zero-length.
    #[inline]
    pub fn angle_between(self, other: Self) -> f32 {
        let denom = (self.length_sqr() * other.length_sqr()).sqrt();
        if denom <= DECOMPOSE_EPSILON {
            return 0.0;
        }
        (self.dot(other) / denom).clamp(-1.0, 1.0).acos()
    }

    /// Returns an arbitrary unit vector perpendicular to `self`.
    ///
    /// Returns [`Self::X`] if `self` is zero.
    pub fn any_perpendicular(self) -> Self {
        let n = match self.normalized() {
            Some(v) => v,
            None => return Self::X,
        };
        let reference = if n.x.abs() < 0.9 { Self::X } else { Self::Y };
        n.cross(reference).normalized_or_zero()
    }

    /// Builds a right-handed orthonormal basis `(tangent, bitangent)` perpendicular
    /// to the direction of `self`.
    pub fn orthonormal_basis(self) -> (Self, Self) {
        let n = self.normalized().unwrap_or(Self::Z);
        let t = n.any_perpendicular();
        let b = n.cross(t).normalized_or_zero();
        (t, b)
    }

    /// Returns `true` if each component differs by at most `eps`.
    #[inline]
    pub fn approx_eq(self, other: Self, eps: f32) -> bool {
        approx_eq_f32(self.x, other.x, eps)
            && approx_eq_f32(self.y, other.y, eps)
            && approx_eq_f32(self.z, other.z, eps)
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

impl Index<usize> for Vec3 {
    type Output = f32;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        match index {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            _ => panic!("Vec3 index {index} out of bounds"),
        }
    }
}

impl IndexMut<usize> for Vec3 {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        match index {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            _ => panic!("Vec3 index {index} out of bounds"),
        }
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Mul<Vec3> for f32 {
    type Output = Vec3;
    #[inline]
    fn mul(self, rhs: Vec3) -> Vec3 {
        Vec3::new(self * rhs.x, self * rhs.y, self * rhs.z)
    }
}

impl Mul<Vec3> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }
}

impl MulAssign<f32> for Vec3 {
    #[inline]
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
    }
}

impl Div<f32> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

impl Div<Vec3> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self::new(self.x / rhs.x, self.y / rhs.y, self.z / rhs.z)
    }
}

impl DivAssign<f32> for Vec3 {
    #[inline]
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
        self.z /= rhs;
    }
}

// ---------------------------------------------------------------------------
// EulerOrder & Quat
// ---------------------------------------------------------------------------

/// Intrinsic Euler rotation order.
///
/// The Euler vector `angles` always stores `(x_rad, y_rad, z_rad)` corresponding to
/// rotations around the X, Y, and Z axes respectively, regardless of application order.
///
/// For example, [`EulerOrder::XYZ`] composes `Rx(x) * Ry(y) * Rz(z)`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum EulerOrder {
    /// `Rx(x) * Ry(y) * Rz(z)` (intrinsic X-Y-Z).
    #[default]
    XYZ,
    /// `Ry(y) * Rx(x) * Rz(z)` (intrinsic Y-X-Z, common camera yaw-pitch-roll).
    YXZ,
    /// `Rz(z) * Rx(x) * Ry(y)` (intrinsic Z-X-Y).
    ZXY,
    /// `Rz(z) * Ry(y) * Rx(x)` (intrinsic Z-Y-X, aerospace yaw-pitch-roll).
    ZYX,
    /// `Ry(y) * Rz(z) * Rx(x)` (intrinsic Y-Z-X).
    YZX,
    /// `Rx(x) * Rz(z) * Ry(y)` (intrinsic X-Z-Y).
    XZY,
}

/// A quaternion `(x, y, z, w)` representing a 3D rotation when unit-length.
///
/// Follows the right-handed convention `q = sin(θ/2) * axis + cos(θ/2)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    /// Identity rotation `(0, 0, 0, 1)`.
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    /// Creates a quaternion from raw `(x, y, z, w)` components.
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Converts this quaternion to `[x, y, z, w]`.
    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    /// Returns the vector part `(x, y, z)`.
    #[inline]
    pub const fn xyz(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }

    /// Returns `true` if all components are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
    }

    /// Hamilton product `self * rhs`.
    ///
    /// Applying `(a * b).rotate_vec3(v)` is equivalent to `a.rotate_vec3(b.rotate_vec3(v))`.
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        }
    }

    /// Returns the 4D dot product with `other`.
    #[inline]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z + self.w * other.w
    }

    /// Returns the squared Euclidean norm `x² + y² + z² + w²`.
    #[inline]
    pub fn norm_sqr(self) -> f32 {
        self.dot(self)
    }

    /// Returns the Euclidean norm `sqrt(x² + y² + z² + w²)`.
    #[inline]
    pub fn norm(self) -> f32 {
        self.norm_sqr().sqrt()
    }

    /// Returns the conjugate `(-x, -y, -z, w)`.
    ///
    /// For unit quaternions this equals the multiplicative inverse.
    #[inline]
    pub fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    /// Returns a normalized unit quaternion, or `None` if zero/non-finite.
    #[inline]
    pub fn normalized(self) -> Option<Self> {
        let n_sq = self.norm_sqr();
        if !n_sq.is_finite() || n_sq <= DECOMPOSE_EPSILON * DECOMPOSE_EPSILON {
            None
        } else {
            let inv = n_sq.sqrt().recip();
            Some(Self {
                x: self.x * inv,
                y: self.y * inv,
                z: self.z * inv,
                w: self.w * inv,
            })
        }
    }

    /// Returns a normalized unit quaternion, or [`Self::IDENTITY`] if degenerate.
    #[inline]
    pub fn normalized_or_identity(self) -> Self {
        self.normalized().unwrap_or(Self::IDENTITY)
    }

    /// Returns the multiplicative inverse `conjugate / norm_sqr`, or `None` if zero.
    #[inline]
    pub fn inverse(self) -> Option<Self> {
        let n_sq = self.norm_sqr();
        if !n_sq.is_finite() || n_sq <= DECOMPOSE_EPSILON * DECOMPOSE_EPSILON {
            None
        } else {
            let inv = n_sq.recip();
            Some(Self {
                x: -self.x * inv,
                y: -self.y * inv,
                z: -self.z * inv,
                w: self.w * inv,
            })
        }
    }

    /// Computes the natural logarithm of a unit quaternion as a pure quaternion `(v, 0)`
    /// where `v = axis * (angle / 2)`.
    pub fn log(self) -> Self {
        let q = self.normalized_or_identity();
        let vec_len = q.xyz().length();
        if vec_len <= DECOMPOSE_EPSILON {
            Self::new(0.0, 0.0, 0.0, 0.0)
        } else {
            let half_angle = vec_len.atan2(q.w);
            let scale = half_angle / vec_len;
            Self::new(q.x * scale, q.y * scale, q.z * scale, 0.0)
        }
    }

    /// Computes the exponential of a pure quaternion `(v, 0)` into a unit quaternion.
    pub fn exp(self) -> Self {
        let v = self.xyz();
        let half_angle = v.length();
        if half_angle <= DECOMPOSE_EPSILON {
            Self::IDENTITY
        } else {
            let (s, c) = half_angle.sin_cos();
            let scale = s / half_angle;
            Self::new(v.x * scale, v.y * scale, v.z * scale, c).normalized_or_identity()
        }
    }

    /// Computes the intermediate control quaternion used by [`Self::squad`].
    pub fn squad_intermediate(q_prev: Self, q_curr: Self, q_next: Self) -> Self {
        let c = q_curr.normalized_or_identity();
        let c_inv = c.conjugate();
        let mut p = q_prev.normalized_or_identity();
        let mut n = q_next.normalized_or_identity();
        if c.dot(p) < 0.0 {
            p = -p;
        }
        if c.dot(n) < 0.0 {
            n = -n;
        }
        let log_sum = (c_inv.mul(p)).log() + (c_inv.mul(n)).log();
        c.mul((log_sum * -0.25).exp()).normalized_or_identity()
    }

    /// Spherical quadrangle interpolation (smooth cubic curve through quaternions).
    ///
    /// At `t = 0.0` returns `q0`; at `t = 1.0` returns `q1`.
    pub fn squad(q0: Self, s0: Self, s1: Self, q1: Self, t: f32) -> Self {
        let slerp_outer = q0.slerp(q1, t);
        let slerp_inner = s0.slerp(s1, t);
        slerp_outer.slerp(slerp_inner, 2.0 * t * (1.0 - t))
    }

    /// Decomposes this rotation into `(swing, twist)` such that `self == swing * twist`,
    /// where `twist` rotates purely around `twist_axis` and `swing` rotates around an
    /// axis perpendicular to `twist_axis`.
    pub fn swing_twist(self, twist_axis: Vec3) -> (Self, Self) {
        let q = self.normalized_or_identity();
        let axis = match twist_axis.normalized() {
            Some(a) => a,
            None => return (q, Self::IDENTITY),
        };
        let proj = axis * q.xyz().dot(axis);
        let twist_raw = Self::new(proj.x, proj.y, proj.z, q.w);
        let twist = if twist_raw.norm_sqr() <= DECOMPOSE_EPSILON * DECOMPOSE_EPSILON {
            Self::IDENTITY
        } else {
            twist_raw.normalized_or_identity()
        };
        let swing = q.mul(twist.conjugate()).normalized_or_identity();
        (swing, twist)
    }

    /// Returns a canonicalized copy with `w >= 0.0` (same rotation, unique double-cover).
    #[inline]
    pub fn canonical(self) -> Self {
        if self.w < 0.0 {
            -self
        } else {
            self
        }
    }

    /// Constructs a unit quaternion from a rotation axis and angle in radians.
    ///
    /// Returns [`Self::IDENTITY`] if `axis` is zero-length.
    #[inline]
    pub fn from_axis_angle(axis: Vec3, angle_rad: f32) -> Self {
        let unit_axis = match axis.normalized() {
            Some(a) => a,
            None => return Self::IDENTITY,
        };
        let (s, c) = (angle_rad * 0.5).sin_cos();
        Self {
            x: unit_axis.x * s,
            y: unit_axis.y * s,
            z: unit_axis.z * s,
            w: c,
        }
        .normalized_or_identity()
    }

    /// Converts this quaternion into `(unit_axis, angle_rad)` with `angle_rad` in `[0, PI]`.
    pub fn to_axis_angle(self) -> (Vec3, f32) {
        let q = self.normalized_or_identity().canonical();
        let angle = 2.0 * q.w.clamp(-1.0, 1.0).acos();
        let sin_half = (1.0 - q.w * q.w).max(0.0).sqrt();
        if sin_half <= EPSILON {
            (Vec3::X, 0.0)
        } else {
            let inv = sin_half.recip();
            (Vec3::new(q.x * inv, q.y * inv, q.z * inv), angle)
        }
    }

    /// Constructs a rotation around the X axis by `angle_rad`.
    #[inline]
    pub fn from_rotation_x(angle_rad: f32) -> Self {
        let (s, c) = (angle_rad * 0.5).sin_cos();
        Self::new(s, 0.0, 0.0, c)
    }

    /// Constructs a rotation around the Y axis by `angle_rad`.
    #[inline]
    pub fn from_rotation_y(angle_rad: f32) -> Self {
        let (s, c) = (angle_rad * 0.5).sin_cos();
        Self::new(0.0, s, 0.0, c)
    }

    /// Constructs a rotation around the Z axis by `angle_rad`.
    #[inline]
    pub fn from_rotation_z(angle_rad: f32) -> Self {
        let (s, c) = (angle_rad * 0.5).sin_cos();
        Self::new(0.0, 0.0, s, c)
    }

    /// Computes the shortest-arc quaternion that rotates direction `from` onto `to`.
    ///
    /// Handles parallel and anti-parallel vectors safely.
    pub fn from_unit_vectors(from: Vec3, to: Vec3) -> Self {
        let f = match from.normalized() {
            Some(v) => v,
            None => return Self::IDENTITY,
        };
        let t = match to.normalized() {
            Some(v) => v,
            None => return Self::IDENTITY,
        };
        let d = f.dot(t);
        if d >= 1.0 - EPSILON {
            return Self::IDENTITY;
        }
        if d <= -1.0 + EPSILON {
            let axis = f.any_perpendicular();
            return Self::new(axis.x, axis.y, axis.z, 0.0);
        }
        let cross = f.cross(t);
        Self::new(cross.x, cross.y, cross.z, 1.0 + d).normalized_or_identity()
    }

    /// Constructs a quaternion from intrinsic Euler angles `(x, y, z)` in radians.
    pub fn from_euler(angles_rad: Vec3, order: EulerOrder) -> Self {
        let qx = Self::from_rotation_x(angles_rad.x);
        let qy = Self::from_rotation_y(angles_rad.y);
        let qz = Self::from_rotation_z(angles_rad.z);
        match order {
            EulerOrder::XYZ => qx.mul(qy).mul(qz),
            EulerOrder::YXZ => qy.mul(qx).mul(qz),
            EulerOrder::ZXY => qz.mul(qx).mul(qy),
            EulerOrder::ZYX => qz.mul(qy).mul(qx),
            EulerOrder::YZX => qy.mul(qz).mul(qx),
            EulerOrder::XZY => qx.mul(qz).mul(qy),
        }
        .normalized_or_identity()
    }

    /// Extracts intrinsic Euler angles `(x, y, z)` in radians for the given `order`.
    ///
    /// Handles gimbal lock deterministically by setting the trailing axis to `0.0`.
    pub fn to_euler(self, order: EulerOrder) -> Vec3 {
        let mat = self.to_mat4();
        let m00 = mat.m[0];
        let m10 = mat.m[1];
        let m20 = mat.m[2];
        let m01 = mat.m[4];
        let m11 = mat.m[5];
        let m21 = mat.m[6];
        let m02 = mat.m[8];
        let m12 = mat.m[9];
        let m22 = mat.m[10];

        match order {
            EulerOrder::XYZ => {
                let y = m02.clamp(-1.0, 1.0).asin();
                if m02.abs() < GIMBAL_EPSILON {
                    Vec3::new((-m12).atan2(m22), y, (-m01).atan2(m00))
                } else {
                    Vec3::new(m21.atan2(m11), y, 0.0)
                }
            }
            EulerOrder::YXZ => {
                let x = (-m12).clamp(-1.0, 1.0).asin();
                if m12.abs() < GIMBAL_EPSILON {
                    Vec3::new(x, m02.atan2(m22), m10.atan2(m11))
                } else {
                    Vec3::new(x, (-m20).atan2(m00), 0.0)
                }
            }
            EulerOrder::ZXY => {
                let x = m21.clamp(-1.0, 1.0).asin();
                if m21.abs() < GIMBAL_EPSILON {
                    Vec3::new(x, (-m20).atan2(m22), (-m01).atan2(m11))
                } else {
                    Vec3::new(x, 0.0, m10.atan2(m00))
                }
            }
            EulerOrder::ZYX => {
                let y = (-m20).clamp(-1.0, 1.0).asin();
                if m20.abs() < GIMBAL_EPSILON {
                    Vec3::new(m21.atan2(m22), y, m10.atan2(m00))
                } else {
                    Vec3::new(0.0, y, (-m01).atan2(m11))
                }
            }
            EulerOrder::YZX => {
                let z = m10.clamp(-1.0, 1.0).asin();
                if m10.abs() < GIMBAL_EPSILON {
                    Vec3::new((-m12).atan2(m11), (-m20).atan2(m00), z)
                } else {
                    Vec3::new(0.0, m02.atan2(m22), z)
                }
            }
            EulerOrder::XZY => {
                let z = (-m01).clamp(-1.0, 1.0).asin();
                if m01.abs() < GIMBAL_EPSILON {
                    Vec3::new(m21.atan2(m11), m02.atan2(m00), z)
                } else {
                    Vec3::new((-m12).atan2(m22), 0.0, z)
                }
            }
        }
    }

    /// Converts this quaternion to a column-major 4×4 rotation matrix.
    pub fn to_mat4(self) -> Mat4x4 {
        let q = self.normalized_or_identity();
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;

        let xx = q.x * x2;
        let xy = q.x * y2;
        let xz = q.x * z2;
        let yy = q.y * y2;
        let yz = q.y * z2;
        let zz = q.z * z2;
        let wx = q.w * x2;
        let wy = q.w * y2;
        let wz = q.w * z2;

        Mat4x4 {
            m: [
                // Column 0
                1.0 - (yy + zz),
                xy + wz,
                xz - wy,
                0.0,
                // Column 1
                xy - wz,
                1.0 - (xx + zz),
                yz + wx,
                0.0,
                // Column 2
                xz + wy,
                yz - wx,
                1.0 - (xx + yy),
                0.0,
                // Column 3
                0.0,
                0.0,
                0.0,
                1.0,
            ],
        }
    }

    /// Extracts a unit quaternion from the upper-left 3×3 orthonormal basis of `mat`
    /// using Shepperd's numerically stable method.
    pub fn from_mat4(mat: &Mat4x4) -> Self {
        let m00 = mat.m[0];
        let m10 = mat.m[1];
        let m20 = mat.m[2];
        let m01 = mat.m[4];
        let m11 = mat.m[5];
        let m21 = mat.m[6];
        let m02 = mat.m[8];
        let m12 = mat.m[9];
        let m22 = mat.m[10];

        let trace = m00 + m11 + m22;
        let q = if trace > 0.0 {
            let s = (trace + 1.0).max(0.0).sqrt() * 2.0;
            let inv_s = s.recip();
            Self::new((m21 - m12) * inv_s, (m02 - m20) * inv_s, (m10 - m01) * inv_s, 0.25 * s)
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).max(0.0).sqrt() * 2.0;
            let inv_s = s.recip();
            Self::new(0.25 * s, (m01 + m10) * inv_s, (m02 + m20) * inv_s, (m21 - m12) * inv_s)
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).max(0.0).sqrt() * 2.0;
            let inv_s = s.recip();
            Self::new((m01 + m10) * inv_s, 0.25 * s, (m12 + m21) * inv_s, (m02 - m20) * inv_s)
        } else {
            let s = (1.0 + m22 - m00 - m11).max(0.0).sqrt() * 2.0;
            let inv_s = s.recip();
            Self::new((m02 + m20) * inv_s, (m12 + m21) * inv_s, 0.25 * s, (m10 - m01) * inv_s)
        };
        q.normalized_or_identity()
    }

    /// Rotates a 3D vector by this quaternion (assumed unit-length).
    #[inline]
    pub fn rotate_vec3(self, v: Vec3) -> Vec3 {
        let qv = self.xyz();
        let t = qv.cross(v) * 2.0;
        v + t * self.w + qv.cross(t)
    }

    /// Component-wise linear interpolation (unnormalized).
    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            x: self.x + (other.x - self.x) * t,
            y: self.y + (other.y - self.y) * t,
            z: self.z + (other.z - self.z) * t,
            w: self.w + (other.w - self.w) * t,
        }
    }

    /// Shortest-arc normalized linear interpolation (faster approximation of [`Self::slerp`]).
    #[inline]
    pub fn nlerp(self, mut other: Self, t: f32) -> Self {
        let a = self.normalized_or_identity();
        other = other.normalized_or_identity();
        if a.dot(other) < 0.0 {
            other = -other;
        }
        a.lerp(other, t).normalized_or_identity()
    }

    /// Shortest-arc spherical linear interpolation between `self` and `other`.
    ///
    /// Automatically chooses the hemisphere with `dot >= 0.0` so interpolation always
    /// traverses the shortest geodesic arc, and falls back to [`Self::nlerp`] when the
    /// angle is very small.
    pub fn slerp(self, mut other: Self, t: f32) -> Self {
        let a = self.normalized_or_identity();
        other = other.normalized_or_identity();
        let mut dot = a.dot(other);
        if dot < 0.0 {
            other = -other;
            dot = -dot;
        }
        dot = dot.min(1.0);
        if dot > 0.9995 {
            return a.lerp(other, t).normalized_or_identity();
        }
        let theta = dot.acos();
        let sin_theta = theta.sin();
        if sin_theta.abs() <= DECOMPOSE_EPSILON {
            return a.lerp(other, t).normalized_or_identity();
        }
        let inv_sin = sin_theta.recip();
        let w_a = ((1.0 - t) * theta).sin() * inv_sin;
        let w_b = (t * theta).sin() * inv_sin;
        (a * w_a + other * w_b).normalized_or_identity()
    }

    /// Returns the shortest angular distance in radians `[0, PI]` between two rotations.
    #[inline]
    pub fn angle_between(self, other: Self) -> f32 {
        let a = self.normalized_or_identity();
        let b = other.normalized_or_identity();
        let d = a.dot(b).abs().min(1.0);
        2.0 * d.acos()
    }

    /// Returns `true` if `self` and `other` represent the same rotation within `eps`
    /// (accounting for quaternion double-cover `q == -q`).
    #[inline]
    pub fn approx_eq_rotation(self, other: Self, eps: f32) -> bool {
        let a = self.normalized_or_identity();
        let b = other.normalized_or_identity();
        let pos = approx_eq_f32(a.x, b.x, eps)
            && approx_eq_f32(a.y, b.y, eps)
            && approx_eq_f32(a.z, b.z, eps)
            && approx_eq_f32(a.w, b.w, eps);
        let neg = approx_eq_f32(a.x, -b.x, eps)
            && approx_eq_f32(a.y, -b.y, eps)
            && approx_eq_f32(a.z, -b.z, eps)
            && approx_eq_f32(a.w, -b.w, eps);
        pos || neg
    }
}

impl Mul for Quat {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Quat::mul(self, rhs)
    }
}

impl Mul<Vec3> for Quat {
    type Output = Vec3;
    #[inline]
    fn mul(self, rhs: Vec3) -> Vec3 {
        self.rotate_vec3(rhs)
    }
}

impl Mul<f32> for Quat {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs, self.w * rhs)
    }
}

impl Add for Quat {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.x + rhs.x,
            self.y + rhs.y,
            self.z + rhs.z,
            self.w + rhs.w,
        )
    }
}

impl Sub for Quat {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.x - rhs.x,
            self.y - rhs.y,
            self.z - rhs.z,
            self.w - rhs.w,
        )
    }
}

impl Neg for Quat {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, -self.w)
    }
}

// ---------------------------------------------------------------------------
// Trs, TrsWithShear & Mat4x4
// ---------------------------------------------------------------------------

/// Decomposed Translation / Rotation / Scale components.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Trs {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Trs {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl Trs {
    /// Recomposes these components into a column-major [`Mat4x4`].
    #[inline]
    pub fn to_mat4(self) -> Mat4x4 {
        Mat4x4::recompose_trs(self.translation, self.rotation, self.scale)
    }
}

/// Decomposed affine transform including Gram-Schmidt shear/skew factors.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TrsWithShear {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    /// Shear coefficients `[xy, xz, yz]` extracted via Gram-Schmidt orthogonalization.
    pub shear: Vec3,
}

/// Column-major 4×4 matrix matching OpenGL / GLM / `ImGuizmo` layout.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Mat4x4 {
    /// Raw column-major elements (`m[col * 4 + row]`).
    pub m: [f32; 16],
}

impl Default for Mat4x4 {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4x4 {
    /// The 4×4 identity matrix.
    pub const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, 0.0, // col 0
            0.0, 1.0, 0.0, 0.0, // col 1
            0.0, 0.0, 1.0, 0.0, // col 2
            0.0, 0.0, 0.0, 1.0, // col 3
        ],
    };

    /// The 4×4 zero matrix.
    pub const ZERO: Self = Self { m: [0.0; 16] };

    /// Wraps a raw column-major `[f32; 16]` array.
    #[inline]
    pub const fn from_array(m: [f32; 16]) -> Self {
        Self { m }
    }

    /// Constructs a matrix from four column vectors.
    #[inline]
    pub const fn from_cols(c0: Vec4, c1: Vec4, c2: Vec4, c3: Vec4) -> Self {
        Self {
            m: [
                c0.x, c0.y, c0.z, c0.w, // col 0
                c1.x, c1.y, c1.z, c1.w, // col 1
                c2.x, c2.y, c2.z, c2.w, // col 2
                c3.x, c3.y, c3.z, c3.w, // col 3
            ],
        }
    }

    /// Constructs a matrix from four row vectors.
    #[inline]
    pub const fn from_rows(r0: Vec4, r1: Vec4, r2: Vec4, r3: Vec4) -> Self {
        Self {
            m: [
                r0.x, r1.x, r2.x, r3.x, // col 0
                r0.y, r1.y, r2.y, r3.y, // col 1
                r0.z, r1.z, r2.z, r3.z, // col 2
                r0.w, r1.w, r2.w, r3.w, // col 3
            ],
        }
    }

    /// Constructs a matrix from a 2D array of columns `cols[col][row]`.
    #[inline]
    pub const fn from_cols_array_2d(cols: [[f32; 4]; 4]) -> Self {
        Self {
            m: [
                cols[0][0], cols[0][1], cols[0][2], cols[0][3], cols[1][0], cols[1][1], cols[1][2],
                cols[1][3], cols[2][0], cols[2][1], cols[2][2], cols[2][3], cols[3][0], cols[3][1],
                cols[3][2], cols[3][3],
            ],
        }
    }

    /// Exports this matrix as a 2D array of columns `cols[col][row]`.
    #[inline]
    pub const fn to_cols_array_2d(&self) -> [[f32; 4]; 4] {
        [
            [self.m[0], self.m[1], self.m[2], self.m[3]],
            [self.m[4], self.m[5], self.m[6], self.m[7]],
            [self.m[8], self.m[9], self.m[10], self.m[11]],
            [self.m[12], self.m[13], self.m[14], self.m[15]],
        ]
    }

    /// Reads the entry at `(row, col)`.
    #[inline]
    pub const fn get(&self, row: usize, col: usize) -> f32 {
        self.m[col * 4 + row]
    }

    /// Writes the entry at `(row, col)`.
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: f32) {
        self.m[col * 4 + row] = value;
    }

    /// Returns column `col` as a [`Vec4`].
    #[inline]
    pub const fn col(&self, col: usize) -> Vec4 {
        let base = col * 4;
        Vec4::new(
            self.m[base],
            self.m[base + 1],
            self.m[base + 2],
            self.m[base + 3],
        )
    }

    /// Returns row `row` as a [`Vec4`].
    #[inline]
    pub const fn row(&self, row: usize) -> Vec4 {
        Vec4::new(
            self.m[row],
            self.m[4 + row],
            self.m[8 + row],
            self.m[12 + row],
        )
    }

    /// Returns the X basis vector (upper 3 components of column 0).
    #[inline]
    pub const fn right(&self) -> Vec3 {
        Vec3::new(self.m[0], self.m[1], self.m[2])
    }

    /// Returns the Y basis vector (upper 3 components of column 1).
    #[inline]
    pub const fn up(&self) -> Vec3 {
        Vec3::new(self.m[4], self.m[5], self.m[6])
    }

    /// Returns the Z basis vector (upper 3 components of column 2).
    #[inline]
    pub const fn forward(&self) -> Vec3 {
        Vec3::new(self.m[8], self.m[9], self.m[10])
    }

    /// Returns the translation vector (upper 3 components of column 3).
    #[inline]
    pub const fn translation(&self) -> Vec3 {
        Vec3::new(self.m[12], self.m[13], self.m[14])
    }

    /// Returns `true` if all 16 entries are finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.m.iter().all(|v| v.is_finite())
    }

    /// Returns `true` if every entry differs from `other` by at most `eps`.
    #[inline]
    pub fn approx_eq(&self, other: &Self, eps: f32) -> bool {
        self.m
            .iter()
            .zip(other.m.iter())
            .all(|(&a, &b)| approx_eq_f32(a, b, eps))
    }

    /// Creates a pure translation matrix.
    #[inline]
    pub const fn from_translation(t: Vec3) -> Self {
        Self {
            m: [
                1.0, 0.0, 0.0, 0.0, // col 0
                0.0, 1.0, 0.0, 0.0, // col 1
                0.0, 0.0, 1.0, 0.0, // col 2
                t.x, t.y, t.z, 1.0, // col 3
            ],
        }
    }

    /// Creates a pure non-uniform scale matrix.
    #[inline]
    pub const fn from_scale(s: Vec3) -> Self {
        Self {
            m: [
                s.x, 0.0, 0.0, 0.0, // col 0
                0.0, s.y, 0.0, 0.0, // col 1
                0.0, 0.0, s.z, 0.0, // col 2
                0.0, 0.0, 0.0, 1.0, // col 3
            ],
        }
    }

    /// Creates a rotation matrix from a quaternion.
    #[inline]
    pub fn from_quat(q: Quat) -> Self {
        q.to_mat4()
    }

    /// Creates a rotation matrix from an axis and angle in radians.
    #[inline]
    pub fn from_axis_angle(axis: Vec3, angle_rad: f32) -> Self {
        Quat::from_axis_angle(axis, angle_rad).to_mat4()
    }

    /// Creates a rotation matrix around the X axis by `angle_rad`.
    #[inline]
    pub fn from_rotation_x(angle_rad: f32) -> Self {
        let (s, c) = angle_rad.sin_cos();
        Self {
            m: [
                1.0, 0.0, 0.0, 0.0, // col 0
                0.0, c, s, 0.0, // col 1
                0.0, -s, c, 0.0, // col 2
                0.0, 0.0, 0.0, 1.0, // col 3
            ],
        }
    }

    /// Creates a rotation matrix around the Y axis by `angle_rad`.
    #[inline]
    pub fn from_rotation_y(angle_rad: f32) -> Self {
        let (s, c) = angle_rad.sin_cos();
        Self {
            m: [
                c, 0.0, -s, 0.0, // col 0
                0.0, 1.0, 0.0, 0.0, // col 1
                s, 0.0, c, 0.0, // col 2
                0.0, 0.0, 0.0, 1.0, // col 3
            ],
        }
    }

    /// Creates a rotation matrix around the Z axis by `angle_rad`.
    #[inline]
    pub fn from_rotation_z(angle_rad: f32) -> Self {
        let (s, c) = angle_rad.sin_cos();
        Self {
            m: [
                c, s, 0.0, 0.0, // col 0
                -s, c, 0.0, 0.0, // col 1
                0.0, 0.0, 1.0, 0.0, // col 2
                0.0, 0.0, 0.0, 1.0, // col 3
            ],
        }
    }

    /// Recomposes translation, quaternion rotation, and scale into `T * R * S`.
    pub fn recompose_trs(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        let mut mat = rotation.to_mat4();
        mat.m[0] *= scale.x;
        mat.m[1] *= scale.x;
        mat.m[2] *= scale.x;
        mat.m[4] *= scale.y;
        mat.m[5] *= scale.y;
        mat.m[6] *= scale.y;
        mat.m[8] *= scale.z;
        mat.m[9] *= scale.z;
        mat.m[10] *= scale.z;
        mat.m[12] = translation.x;
        mat.m[13] = translation.y;
        mat.m[14] = translation.z;
        mat.m[15] = 1.0;
        mat
    }

    /// `ImGuizmo`-compatible `RecomposeMatrixFromComponents`: takes translation, Euler
    /// rotation in **degrees** (`EulerOrder::XYZ`), and scale.
    pub fn recompose_matrix_from_components(
        translation: Vec3,
        rotation_deg: Vec3,
        scale: Vec3,
    ) -> Self {
        let rot = Quat::from_euler(
            Vec3::new(
                deg_to_rad(rotation_deg.x),
                deg_to_rad(rotation_deg.y),
                deg_to_rad(rotation_deg.z),
            ),
            EulerOrder::XYZ,
        );
        Self::recompose_trs(translation, rot, scale)
    }

    /// Decomposes this affine matrix into `(translation, rotation, scale)`.
    ///
    /// Negative-determinant matrices (reflections) are handled cleanly by negating
    /// `scale.x` and column 0 so that the extracted rotation is always a proper SO(3)
    /// quaternion (`det = +1`) and `recompose_trs` reproduces the original matrix.
    ///
    /// Returns `None` if the matrix contains non-finite values or any axis scale is
    /// smaller than [`DECOMPOSE_EPSILON`].
    pub fn decompose_trs(&self) -> Option<Trs> {
        if !self.is_finite() {
            return None;
        }
        let translation = self.translation();
        let mut c0 = self.right();
        let mut c1 = self.up();
        let mut c2 = self.forward();

        let mut sx = c0.length();
        let sy = c1.length();
        let sz = c2.length();

        if sx <= DECOMPOSE_EPSILON || sy <= DECOMPOSE_EPSILON || sz <= DECOMPOSE_EPSILON {
            return None;
        }

        c0 *= sx.recip();
        c1 *= sy.recip();
        c2 *= sz.recip();

        let det3 = c0.dot(c1.cross(c2));
        if det3 < 0.0 {
            sx = -sx;
            c0 = -c0;
        }

        let rot_mat = Self {
            m: [
                c0.x, c0.y, c0.z, 0.0, // col 0
                c1.x, c1.y, c1.z, 0.0, // col 1
                c2.x, c2.y, c2.z, 0.0, // col 2
                0.0, 0.0, 0.0, 1.0, // col 3
            ],
        };
        let rotation = Quat::from_mat4(&rot_mat);
        Some(Trs {
            translation,
            rotation,
            scale: Vec3::new(sx, sy, sz),
        })
    }

    /// Decomposes an affine matrix including shear/skew factors via Gram-Schmidt
    /// orthogonalization (following *Graphics Gems II*, "Decomposing a Matrix Into
    /// Simple Transformations").
    ///
    /// Returns `None` if the matrix is non-finite or singular.
    pub fn decompose_with_shear(&self) -> Option<TrsWithShear> {
        if !self.is_finite() {
            return None;
        }
        let translation = self.translation();
        let mut r0 = self.right();
        let mut r1 = self.up();
        let mut r2 = self.forward();

        let sx = r0.length();
        if sx <= DECOMPOSE_EPSILON {
            return None;
        }
        r0 *= sx.recip();

        let mut shear_xy = r0.dot(r1);
        r1 = r1 - r0 * shear_xy;
        let sy = r1.length();
        if sy <= DECOMPOSE_EPSILON {
            return None;
        }
        r1 *= sy.recip();
        shear_xy /= sy;

        let mut shear_xz = r0.dot(r2);
        r2 = r2 - r0 * shear_xz;
        let mut shear_yz = r1.dot(r2);
        r2 = r2 - r1 * shear_yz;

        let sz = r2.length();
        if sz <= DECOMPOSE_EPSILON {
            return None;
        }
        r2 *= sz.recip();
        shear_xz /= sz;
        shear_yz /= sz;

        let mut scale = Vec3::new(sx, sy, sz);
        let shear = Vec3::new(shear_xy, shear_xz, shear_yz);

        let det3 = r0.dot(r1.cross(r2));
        if det3 < 0.0 {
            scale = -scale;
            r0 = -r0;
            r1 = -r1;
            r2 = -r2;
        }

        let rot_mat = Self {
            m: [
                r0.x, r0.y, r0.z, 0.0, // col 0
                r1.x, r1.y, r1.z, 0.0, // col 1
                r2.x, r2.y, r2.z, 0.0, // col 2
                0.0, 0.0, 0.0, 1.0, // col 3
            ],
        };
        let rotation = Quat::from_mat4(&rot_mat);
        Some(TrsWithShear {
            translation,
            rotation,
            scale,
            shear,
        })
    }

    /// Recomposes a [`TrsWithShear`] back into the exact affine matrix produced before
    /// [`Self::decompose_with_shear`].
    pub fn recompose_with_shear(d: &TrsWithShear) -> Self {
        let rot = d.rotation.to_mat4();
        let r0 = rot.right();
        let r1 = rot.up();
        let r2 = rot.forward();

        let c0 = r0 * d.scale.x;
        let c1 = (r1 + r0 * d.shear.x) * d.scale.y;
        let c2 = (r2 + r0 * d.shear.y + r1 * d.shear.z) * d.scale.z;
        Self::from_basis(c0, c1, c2, d.translation)
    }

    /// Constructs an affine matrix directly from 3D basis columns and translation.
    #[inline]
    pub const fn from_basis(right: Vec3, up: Vec3, forward: Vec3, translation: Vec3) -> Self {
        Self {
            m: [
                right.x, right.y, right.z, 0.0, // col 0
                up.x, up.y, up.z, 0.0, // col 1
                forward.x, forward.y, forward.z, 0.0, // col 2
                translation.x, translation.y, translation.z, 1.0, // col 3
            ],
        }
    }

    /// Recomposes translation, intrinsic Euler angles in **radians** for `order`, and scale.
    pub fn recompose_euler(
        translation: Vec3,
        angles_rad: Vec3,
        order: EulerOrder,
        scale: Vec3,
    ) -> Self {
        Self::recompose_trs(translation, Quat::from_euler(angles_rad, order), scale)
    }

    /// Decomposes into `(translation, angles_rad, scale)` for the requested `order`.
    pub fn decompose_euler(&self, order: EulerOrder) -> Option<(Vec3, Vec3, Vec3)> {
        let trs = self.decompose_trs()?;
        Some((trs.translation, trs.rotation.to_euler(order), trs.scale))
    }

    /// Returns `true` if row 3 equals `(0, 0, 0, 1)` within `eps`.
    #[inline]
    pub fn is_affine(&self, eps: f32) -> bool {
        approx_eq_f32(self.m[3], 0.0, eps)
            && approx_eq_f32(self.m[7], 0.0, eps)
            && approx_eq_f32(self.m[11], 0.0, eps)
            && approx_eq_f32(self.m[15], 1.0, eps)
    }

    /// Returns `true` if the upper-left 3×3 block is orthonormal within `eps`.
    #[inline]
    pub fn is_orthogonal(&self, eps: f32) -> bool {
        let x = self.right();
        let y = self.up();
        let z = self.forward();
        approx_eq_f32(x.length_sqr(), 1.0, eps)
            && approx_eq_f32(y.length_sqr(), 1.0, eps)
            && approx_eq_f32(z.length_sqr(), 1.0, eps)
            && approx_eq_f32(x.dot(y), 0.0, eps)
            && approx_eq_f32(x.dot(z), 0.0, eps)
            && approx_eq_f32(y.dot(z), 0.0, eps)
    }

    /// Fast specialized inverse for affine matrices (`row 3 == [0, 0, 0, 1]`).
    ///
    /// Computes the cofactor inverse of the upper-left 3×3 block and back-transforms the
    /// translation vector. Falls back to `None` if singular or non-affine.
    pub fn inverse_affine(&self) -> Option<Self> {
        if !self.is_finite() || !self.is_affine(1e-4) {
            return None;
        }
        let a00 = self.m[0];
        let a10 = self.m[1];
        let a20 = self.m[2];
        let a01 = self.m[4];
        let a11 = self.m[5];
        let a21 = self.m[6];
        let a02 = self.m[8];
        let a12 = self.m[9];
        let a22 = self.m[10];

        let b00 = a11 * a22 - a12 * a21;
        let b10 = a12 * a20 - a10 * a22;
        let b20 = a10 * a21 - a11 * a20;

        let det = a00 * b00 + a01 * b10 + a02 * b20;
        if !det.is_finite() || det.abs() <= 1e-12 {
            return None;
        }
        let inv_det = det.recip();

        let i00 = b00 * inv_det;
        let i01 = (a02 * a21 - a01 * a22) * inv_det;
        let i02 = (a01 * a12 - a02 * a11) * inv_det;
        let i10 = b10 * inv_det;
        let i11 = (a00 * a22 - a02 * a20) * inv_det;
        let i12 = (a02 * a10 - a00 * a12) * inv_det;
        let i20 = b20 * inv_det;
        let i21 = (a01 * a20 - a00 * a21) * inv_det;
        let i22 = (a00 * a11 - a01 * a10) * inv_det;

        let tx = self.m[12];
        let ty = self.m[13];
        let tz = self.m[14];

        Some(Self {
            m: [
                i00, i10, i20, 0.0, // col 0
                i01, i11, i21, 0.0, // col 1
                i02, i12, i22, 0.0, // col 2
                -(i00 * tx + i01 * ty + i02 * tz),
                -(i10 * tx + i11 * ty + i12 * tz),
                -(i20 * tx + i21 * ty + i22 * tz),
                1.0, // col 3
            ],
        })
    }

    /// Computes the normal transformation matrix `(M⁻¹)ᵀ` for transforming surface
    /// normals correctly under non-uniform scaling.
    pub fn normal_matrix(&self) -> Option<Self> {
        let mut inv_t = self.inverse_affine()?.transpose();
        // Zero out the translation row that came from transposing column 3.
        inv_t.m[3] = 0.0;
        inv_t.m[7] = 0.0;
        inv_t.m[11] = 0.0;
        inv_t.m[12] = 0.0;
        inv_t.m[13] = 0.0;
        inv_t.m[14] = 0.0;
        inv_t.m[15] = 1.0;
        Some(inv_t)
    }

    /// Smoothly blends two decomposable TRS matrices using linear interpolation for
    /// translation/scale and shortest-arc [`Quat::slerp`] for rotation.
    pub fn lerp_trs(a: &Self, b: &Self, t: f32) -> Option<Self> {
        let ta = a.decompose_trs()?;
        let tb = b.decompose_trs()?;
        Some(Self::recompose_trs(
            ta.translation.lerp(tb.translation, t),
            ta.rotation.slerp(tb.rotation, t),
            ta.scale.lerp(tb.scale, t),
        ))
    }

    /// `ImGuizmo`-compatible `DecomposeMatrixToComponents`: returns
    /// `(translation, rotation_deg, scale)` using `EulerOrder::XYZ`.
    pub fn decompose_matrix_to_components(&self) -> Option<(Vec3, Vec3, Vec3)> {
        let trs = self.decompose_trs()?;
        let rad = trs.rotation.to_euler(EulerOrder::XYZ);
        let deg = Vec3::new(rad_to_deg(rad.x), rad_to_deg(rad.y), rad_to_deg(rad.z));
        Some((trs.translation, deg, trs.scale))
    }

    /// Returns the matrix product `self * rhs`.
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = [0.0f32; 16];
        for col in 0..4 {
            let b0 = rhs.m[col * 4];
            let b1 = rhs.m[col * 4 + 1];
            let b2 = rhs.m[col * 4 + 2];
            let b3 = rhs.m[col * 4 + 3];
            for row in 0..4 {
                out[col * 4 + row] = self.m[row] * b0
                    + self.m[4 + row] * b1
                    + self.m[8 + row] * b2
                    + self.m[12 + row] * b3;
            }
        }
        Self { m: out }
    }

    /// Returns the transpose of this matrix.
    #[inline]
    pub const fn transpose(&self) -> Self {
        Self {
            m: [
                self.m[0], self.m[4], self.m[8], self.m[12], // col 0
                self.m[1], self.m[5], self.m[9], self.m[13], // col 1
                self.m[2], self.m[6], self.m[10], self.m[14], // col 2
                self.m[3], self.m[7], self.m[11], self.m[15], // col 3
            ],
        }
    }

    /// Returns the determinant of this 4×4 matrix via Laplace 2×2 sub-determinant expansion.
    pub fn det(&self) -> f32 {
        let m = &self.m;
        let s0 = m[0] * m[5] - m[4] * m[1];
        let s1 = m[0] * m[6] - m[4] * m[2];
        let s2 = m[0] * m[7] - m[4] * m[3];
        let s3 = m[1] * m[6] - m[5] * m[2];
        let s4 = m[1] * m[7] - m[5] * m[3];
        let s5 = m[2] * m[7] - m[6] * m[3];

        let c5 = m[10] * m[15] - m[14] * m[11];
        let c4 = m[9] * m[15] - m[13] * m[11];
        let c3 = m[9] * m[14] - m[13] * m[10];
        let c2 = m[8] * m[15] - m[12] * m[11];
        let c1 = m[8] * m[14] - m[12] * m[10];
        let c0 = m[8] * m[13] - m[12] * m[9];

        s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
    }

    /// Computes the exact 4×4 matrix inverse, returning `None` if singular or non-finite.
    pub fn inverse(&self) -> Option<Self> {
        let m = &self.m;
        let s0 = m[0] * m[5] - m[4] * m[1];
        let s1 = m[0] * m[6] - m[4] * m[2];
        let s2 = m[0] * m[7] - m[4] * m[3];
        let s3 = m[1] * m[6] - m[5] * m[2];
        let s4 = m[1] * m[7] - m[5] * m[3];
        let s5 = m[2] * m[7] - m[6] * m[3];

        let c5 = m[10] * m[15] - m[14] * m[11];
        let c4 = m[9] * m[15] - m[13] * m[11];
        let c3 = m[9] * m[14] - m[13] * m[10];
        let c2 = m[8] * m[15] - m[12] * m[11];
        let c1 = m[8] * m[14] - m[12] * m[10];
        let c0 = m[8] * m[13] - m[12] * m[9];

        let det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
        if !det.is_finite() || det.abs() <= 1e-12 {
            return None;
        }
        let inv_det = det.recip();

        let out = Self {
            m: [
                // Column 0
                (m[5] * c5 - m[6] * c4 + m[7] * c3) * inv_det,
                (-m[1] * c5 + m[2] * c4 - m[3] * c3) * inv_det,
                (m[13] * s5 - m[14] * s4 + m[15] * s3) * inv_det,
                (-m[9] * s5 + m[10] * s4 - m[11] * s3) * inv_det,
                // Column 1
                (-m[4] * c5 + m[6] * c2 - m[7] * c1) * inv_det,
                (m[0] * c5 - m[2] * c2 + m[3] * c1) * inv_det,
                (-m[12] * s5 + m[14] * s2 - m[15] * s1) * inv_det,
                (m[8] * s5 - m[10] * s2 + m[11] * s1) * inv_det,
                // Column 2
                (m[4] * c4 - m[5] * c2 + m[7] * c0) * inv_det,
                (-m[0] * c4 + m[1] * c2 - m[3] * c0) * inv_det,
                (m[12] * s4 - m[13] * s2 + m[15] * s0) * inv_det,
                (-m[8] * s4 + m[9] * s2 - m[11] * s0) * inv_det,
                // Column 3
                (-m[4] * c3 + m[5] * c1 - m[6] * c0) * inv_det,
                (m[0] * c3 - m[1] * c1 + m[2] * c0) * inv_det,
                (-m[12] * s3 + m[13] * s1 - m[14] * s0) * inv_det,
                (m[8] * s3 - m[9] * s1 + m[10] * s0) * inv_det,
            ],
        };
        if out.is_finite() { Some(out) } else { None }
    }

    /// Re-orthonormalizes the upper-left 3×3 basis columns while preserving scale and
    /// translation (useful for preventing numerical drift in gizmo manipulation).
    pub fn orthonormalize(&self) -> Option<Self> {
        let mut x = self.right();
        let mut y = self.up();
        let z = self.forward();

        let sx = x.length();
        let sy = y.length();
        let sz = z.length();
        if sx <= DECOMPOSE_EPSILON || sy <= DECOMPOSE_EPSILON || sz <= DECOMPOSE_EPSILON {
            return None;
        }
        x = x.normalized()?;
        y = (y - x * x.dot(y)).normalized()?;
        let z_ortho = x.cross(y).normalized()?;
        let handed = if z.dot(z_ortho) < 0.0 { -1.0 } else { 1.0 };
        let z_final = z_ortho * (sz * handed);
        let x_final = x * sx;
        let y_final = y * sy;
        let t = self.translation();
        Some(Self {
            m: [
                x_final.x, x_final.y, x_final.z, 0.0, // col 0
                y_final.x, y_final.y, y_final.z, 0.0, // col 1
                z_final.x, z_final.y, z_final.z, 0.0, // col 2
                t.x, t.y, t.z, 1.0, // col 3
            ],
        })
    }

    /// Transforms a 4D vector `self * v`.
    #[inline]
    pub fn transform_vec4(&self, v: Vec4) -> Vec4 {
        Vec4::new(
            self.m[0] * v.x + self.m[4] * v.y + self.m[8] * v.z + self.m[12] * v.w,
            self.m[1] * v.x + self.m[5] * v.y + self.m[9] * v.z + self.m[13] * v.w,
            self.m[2] * v.x + self.m[6] * v.y + self.m[10] * v.z + self.m[14] * v.w,
            self.m[3] * v.x + self.m[7] * v.y + self.m[11] * v.z + self.m[15] * v.w,
        )
    }

    /// Transforms a 3D point assuming `w = 1.0` (ignores perspective divide).
    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * p.x + self.m[4] * p.y + self.m[8] * p.z + self.m[12],
            self.m[1] * p.x + self.m[5] * p.y + self.m[9] * p.z + self.m[13],
            self.m[2] * p.x + self.m[6] * p.y + self.m[10] * p.z + self.m[14],
        )
    }

    /// Transforms a 3D direction vector assuming `w = 0.0` (ignores translation).
    #[inline]
    pub fn transform_vector(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * v.x + self.m[4] * v.y + self.m[8] * v.z,
            self.m[1] * v.x + self.m[5] * v.y + self.m[9] * v.z,
            self.m[2] * v.x + self.m[6] * v.y + self.m[10] * v.z,
        )
    }

    /// Transforms a 3D point with homogeneous perspective divide (`xyz / w`).
    ///
    /// Returns `None` if `|w| <= DECOMPOSE_EPSILON` or the result is non-finite.
    #[inline]
    pub fn transform_projective(&self, p: Vec3) -> Option<Vec3> {
        let v = self.transform_vec4(p.extend(1.0));
        if !v.w.is_finite() || v.w.abs() <= DECOMPOSE_EPSILON {
            return None;
        }
        let inv_w = v.w.recip();
        let res = Vec3::new(v.x * inv_w, v.y * inv_w, v.z * inv_w);
        if res.is_finite() { Some(res) } else { None }
    }

    /// Right-handed look-at view matrix (camera looks down `-Z`).
    pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = (target - eye).normalized().unwrap_or(Vec3::NEG_Z);
        let s = f.cross(up).normalized().unwrap_or(Vec3::X);
        let u = s.cross(f);
        Self {
            m: [
                s.x, u.x, -f.x, 0.0, // col 0
                s.y, u.y, -f.y, 0.0, // col 1
                s.z, u.z, -f.z, 0.0, // col 2
                -s.dot(eye),
                -u.dot(eye),
                f.dot(eye),
                1.0, // col 3
            ],
        }
    }

    /// Left-handed look-at view matrix (camera looks down `+Z`).
    pub fn look_at_lh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = (target - eye).normalized().unwrap_or(Vec3::Z);
        let s = up.cross(f).normalized().unwrap_or(Vec3::X);
        let u = f.cross(s);
        Self {
            m: [
                s.x, u.x, f.x, 0.0, // col 0
                s.y, u.y, f.y, 0.0, // col 1
                s.z, u.z, f.z, 0.0, // col 2
                -s.dot(eye),
                -u.dot(eye),
                -f.dot(eye),
                1.0, // col 3
            ],
        }
    }

    /// Right-handed OpenGL perspective projection mapping Z to NDC `[-1, 1]`.
    pub fn perspective_gl(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Self {
        let f = (fov_y_rad * 0.5).tan().recip();
        let nf = z_near - z_far;
        Self {
            m: [
                f / aspect, 0.0, 0.0, 0.0, // col 0
                0.0, f, 0.0, 0.0, // col 1
                0.0, 0.0, (z_far + z_near) / nf, -1.0, // col 2
                0.0, 0.0, (2.0 * z_far * z_near) / nf, 0.0, // col 3
            ],
        }
    }

    /// Right-handed perspective projection mapping Z to NDC `[0, 1]` (Vulkan/WGPU/DX).
    pub fn perspective_rh(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Self {
        let f = (fov_y_rad * 0.5).tan().recip();
        let nf = z_near - z_far;
        Self {
            m: [
                f / aspect, 0.0, 0.0, 0.0, // col 0
                0.0, f, 0.0, 0.0, // col 1
                0.0, 0.0, z_far / nf, -1.0, // col 2
                0.0, 0.0, (z_far * z_near) / nf, 0.0, // col 3
            ],
        }
    }

    /// Left-handed perspective projection mapping Z to NDC `[0, 1]`.
    pub fn perspective_lh(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Self {
        let f = (fov_y_rad * 0.5).tan().recip();
        let fn_ = z_far - z_near;
        Self {
            m: [
                f / aspect, 0.0, 0.0, 0.0, // col 0
                0.0, f, 0.0, 0.0, // col 1
                0.0, 0.0, z_far / fn_, 1.0, // col 2
                0.0, 0.0, -(z_far * z_near) / fn_, 0.0, // col 3
            ],
        }
    }

    /// Right-handed OpenGL orthographic projection mapping Z to NDC `[-1, 1]`.
    pub fn orthographic_rh(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        z_near: f32,
        z_far: f32,
    ) -> Self {
        let rl = right - left;
        let tb = top - bottom;
        let fn_ = z_far - z_near;
        Self {
            m: [
                2.0 / rl, 0.0, 0.0, 0.0, // col 0
                0.0, 2.0 / tb, 0.0, 0.0, // col 1
                0.0, 0.0, -2.0 / fn_, 0.0, // col 2
                -(right + left) / rl,
                -(top + bottom) / tb,
                -(z_far + z_near) / fn_,
                1.0, // col 3
            ],
        }
    }

    /// Left-handed orthographic projection mapping Z to NDC `[0, 1]`.
    pub fn orthographic_lh(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        z_near: f32,
        z_far: f32,
    ) -> Self {
        let rl = right - left;
        let tb = top - bottom;
        let fn_ = z_far - z_near;
        Self {
            m: [
                2.0 / rl, 0.0, 0.0, 0.0, // col 0
                0.0, 2.0 / tb, 0.0, 0.0, // col 1
                0.0, 0.0, 1.0 / fn_, 0.0, // col 2
                -(right + left) / rl,
                -(top + bottom) / tb,
                -z_near / fn_,
                1.0, // col 3
            ],
        }
    }

    /// Computes the world-space delta transform `D` such that `D * prev = next`.
    ///
    /// Returns `None` if `prev` is singular.
    #[inline]
    pub fn delta_matrix(prev: &Self, next: &Self) -> Option<Self> {
        let prev_inv = prev.inverse()?;
        Some(next.mul(&prev_inv))
    }

    /// Computes the world-space scale factor that keeps a gizmo centered at
    /// `world_origin` at a constant screen-space fraction (`gizmo_clip_size`).
    pub fn compute_gizmo_screen_scale(
        world_origin: Vec3,
        view_proj: &Self,
        gizmo_clip_size: f32,
    ) -> f32 {
        let clip = view_proj.transform_vec4(world_origin.extend(1.0));
        if !clip.w.is_finite() || clip.w.abs() <= DECOMPOSE_EPSILON {
            return gizmo_clip_size;
        }
        clip.w.abs() * gizmo_clip_size
    }
}

impl Mul for Mat4x4 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Mat4x4::mul(&self, &rhs)
    }
}

impl Mul<&Mat4x4> for &Mat4x4 {
    type Output = Mat4x4;
    #[inline]
    fn mul(self, rhs: &Mat4x4) -> Mat4x4 {
        Mat4x4::mul(self, rhs)
    }
}

impl Mul<Vec4> for Mat4x4 {
    type Output = Vec4;
    #[inline]
    fn mul(self, rhs: Vec4) -> Vec4 {
        self.transform_vec4(rhs)
    }
}

impl Index<usize> for Mat4x4 {
    type Output = f32;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.m[index]
    }
}

impl IndexMut<usize> for Mat4x4 {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.m[index]
    }
}

// ---------------------------------------------------------------------------
// Geometric primitives
// ---------------------------------------------------------------------------

/// An infinite plane represented in Hessian normal form: `normal · p + d = 0`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Plane {
    pub normal: Vec3,
    pub d: f32,
}

impl Plane {
    /// Creates a plane passing through `origin` with the given `normal` (normalized).
    #[inline]
    pub fn from_point_normal(origin: Vec3, normal: Vec3) -> Option<Self> {
        let n = normal.normalized()?;
        Some(Self {
            normal: n,
            d: -n.dot(origin),
        })
    }

    /// Creates a counter-clockwise plane from three non-collinear points.
    #[inline]
    pub fn from_points(a: Vec3, b: Vec3, c: Vec3) -> Option<Self> {
        let n = (b - a).cross(c - a).normalized()?;
        Some(Self {
            normal: n,
            d: -n.dot(a),
        })
    }

    /// Returns a copy with unit-length normal (scaling `d` accordingly).
    #[inline]
    pub fn normalized(self) -> Option<Self> {
        let len = self.normal.length();
        if !len.is_finite() || len <= DECOMPOSE_EPSILON {
            return None;
        }
        let inv = len.recip();
        Some(Self {
            normal: self.normal * inv,
            d: self.d * inv,
        })
    }

    /// Returns the signed perpendicular distance from `point` to this plane.
    #[inline]
    pub fn signed_distance(self, point: Vec3) -> f32 {
        self.normal.dot(point) + self.d
    }

    /// Returns the orthogonal projection of `point` onto this plane.
    #[inline]
    pub fn closest_point(self, point: Vec3) -> Vec3 {
        point - self.normal * self.signed_distance(point)
    }
}

/// Six inward-facing clip planes extracted from a view-projection matrix (Gribb-Hartmann).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FrustumPlanes {
    /// Order: `[left, right, bottom, top, near, far]`.
    pub planes: [Plane; 6],
}

impl FrustumPlanes {
    /// Extracts normalized frustum planes for OpenGL `[-1, 1]` NDC depth convention.
    pub fn from_view_proj_gl(vp: &Mat4x4) -> Option<Self> {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        let make = |a: Vec4, b: Vec4| -> Option<Plane> {
            let n = Vec3::new(a.x + b.x, a.y + b.y, a.z + b.z);
            Plane {
                normal: n,
                d: a.w + b.w,
            }
            .normalized()
        };
        let make_sub = |a: Vec4, b: Vec4| -> Option<Plane> {
            let n = Vec3::new(a.x - b.x, a.y - b.y, a.z - b.z);
            Plane {
                normal: n,
                d: a.w - b.w,
            }
            .normalized()
        };

        Some(Self {
            planes: [
                make(r3, r0)?,     // left
                make_sub(r3, r0)?, // right
                make(r3, r1)?,     // bottom
                make_sub(r3, r1)?, // top
                make(r3, r2)?,     // near
                make_sub(r3, r2)?, // far
            ],
        })
    }

    /// Returns `true` if `point` lies on or inside all six frustum planes.
    #[inline]
    pub fn contains_point(&self, point: Vec3) -> bool {
        self.planes.iter().all(|p| p.signed_distance(point) >= -EPSILON)
    }

    /// Returns `true` if `sphere` intersects or lies inside the frustum.
    #[inline]
    pub fn intersects_sphere(&self, sphere: Sphere) -> bool {
        self.planes
            .iter()
            .all(|p| p.signed_distance(sphere.center) >= -sphere.radius)
    }

    /// Returns `true` if `aabb` intersects or lies inside the frustum.
    pub fn intersects_aabb(&self, aabb: Aabb) -> bool {
        for p in &self.planes {
            let positive_vertex = Vec3::new(
                if p.normal.x >= 0.0 { aabb.max.x } else { aabb.min.x },
                if p.normal.y >= 0.0 { aabb.max.y } else { aabb.min.y },
                if p.normal.z >= 0.0 { aabb.max.z } else { aabb.min.z },
            );
            if p.signed_distance(positive_vertex) < 0.0 {
                return false;
            }
        }
        true
    }
}

/// A 3D bounding sphere.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Sphere {
    pub center: Vec3,
    pub radius: f32,
}

impl Sphere {
    /// Creates a sphere centered at `center` with `radius`.
    #[inline]
    pub const fn new(center: Vec3, radius: f32) -> Self {
        Self { center, radius }
    }

    /// Returns `true` if `point` lies inside or on the surface of this sphere.
    #[inline]
    pub fn contains_point(self, point: Vec3) -> bool {
        self.center.distance_sqr(point) <= self.radius * self.radius
    }

    /// Returns `true` if this sphere overlaps `other`.
    #[inline]
    pub fn intersects_sphere(self, other: Self) -> bool {
        let r = self.radius + other.radius;
        self.center.distance_sqr(other.center) <= r * r
    }
}

/// An axis-aligned bounding box (AABB) defined by minimum and maximum corners.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    /// Creates an AABB from explicit `min` and `max` corners.
    #[inline]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// Creates an AABB from a center and non-negative half-extents.
    #[inline]
    pub fn from_center_half_extents(center: Vec3, half_extents: Vec3) -> Self {
        let he = half_extents.abs();
        Self {
            min: center - he,
            max: center + he,
        }
    }

    /// Computes the tightest AABB enclosing a slice of points.
    pub fn from_points(points: &[Vec3]) -> Option<Self> {
        let first = *points.first()?;
        let mut min = first;
        let mut max = first;
        for &p in &points[1..] {
            min = min.min(p);
            max = max.max(p);
        }
        Some(Self { min, max })
    }

    /// Returns the center of the box.
    #[inline]
    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// Returns the full extents `max - min`.
    #[inline]
    pub fn size(self) -> Vec3 {
        self.max - self.min
    }

    /// Returns the half-extents `(max - min) * 0.5`.
    #[inline]
    pub fn half_extents(self) -> Vec3 {
        self.size() * 0.5
    }

    /// Returns `true` if `point` lies inside or on the boundary.
    #[inline]
    pub fn contains_point(self, point: Vec3) -> bool {
        point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
            && point.z >= self.min.z
            && point.z <= self.max.z
    }

    /// Returns `true` if this AABB overlaps `other`.
    #[inline]
    pub fn intersects_aabb(self, other: Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    /// Returns a new AABB expanded to enclose `point`.
    #[inline]
    pub fn expand_point(self, point: Vec3) -> Self {
        Self {
            min: self.min.min(point),
            max: self.max.max(point),
        }
    }

    /// Transforms this AABB by an affine matrix using Arvo's fast extents method.
    pub fn transform_affine(self, mat: &Mat4x4) -> Self {
        let center = self.center();
        let he = self.half_extents();
        let new_center = mat.transform_point(center);
        let new_he = Vec3::new(
            mat.m[0].abs() * he.x + mat.m[4].abs() * he.y + mat.m[8].abs() * he.z,
            mat.m[1].abs() * he.x + mat.m[5].abs() * he.y + mat.m[9].abs() * he.z,
            mat.m[2].abs() * he.x + mat.m[6].abs() * he.y + mat.m[10].abs() * he.z,
        );
        Self {
            min: new_center - new_he,
            max: new_center + new_he,
        }
    }
}

// ---------------------------------------------------------------------------
// Ray & intersection queries
// ---------------------------------------------------------------------------

/// A 3D ray defined by an `origin` point and a `direction` vector.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl Ray {
    /// Creates a ray from `origin` and `direction` (direction is preserved as given).
    #[inline]
    pub const fn new(origin: Vec3, direction: Vec3) -> Self {
        Self { origin, direction }
    }

    /// Creates a ray with normalized direction, or `None` if `direction` is zero.
    #[inline]
    pub fn new_normalized(origin: Vec3, direction: Vec3) -> Option<Self> {
        Some(Self {
            origin,
            direction: direction.normalized()?,
        })
    }

    /// Evaluates the point `origin + direction * t`.
    #[inline]
    pub fn at(self, t: f32) -> Vec3 {
        self.origin + self.direction * t
    }

    /// Returns a copy with unit-length direction, or `None` if zero.
    #[inline]
    pub fn normalized(self) -> Option<Self> {
        Some(Self {
            origin: self.origin,
            direction: self.direction.normalized()?,
        })
    }

    /// Returns the parameter `t >= 0` of the closest point on this ray to `point`.
    #[inline]
    pub fn closest_param_to_point(self, point: Vec3) -> f32 {
        let denom = self.direction.length_sqr();
        if denom <= DECOMPOSE_EPSILON * DECOMPOSE_EPSILON {
            return 0.0;
        }
        ((point - self.origin).dot(self.direction) / denom).max(0.0)
    }

    /// Returns the closest point on this ray (`t >= 0`) to `point`.
    #[inline]
    pub fn closest_point_to_point(self, point: Vec3) -> Vec3 {
        self.at(self.closest_param_to_point(point))
    }

    /// Returns the Euclidean distance from `point` to this ray (`t >= 0`).
    #[inline]
    pub fn distance_to_point(self, point: Vec3) -> f32 {
        self.closest_point_to_point(point).distance(point)
    }

    /// Transforms this ray by an affine matrix (`origin` as point, `direction` as vector).
    #[inline]
    pub fn transform(self, mat: &Mat4x4) -> Self {
        Self {
            origin: mat.transform_point(self.origin),
            direction: mat.transform_vector(self.direction),
        }
    }
}

/// Detailed result of a ray-triangle intersection (Möller–Trumbore).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayTriangleHit {
    pub t: f32,
    pub point: Vec3,
    /// Barycentric coordinates `(u, v)` corresponding to vertices `v1` and `v2`
    /// (`w = 1 - u - v` corresponds to `v0`).
    pub u: f32,
    pub v: f32,
    pub front_facing: bool,
}

/// Intersects a ray with triangle `(v0, v1, v2)` using the Möller–Trumbore algorithm.
///
/// When `cull_backface` is `true`, back-facing triangles are rejected.
pub fn ray_triangle_intersect(
    ray: Ray,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    cull_backface: bool,
) -> Option<RayTriangleHit> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = ray.direction.cross(e2);
    let det = e1.dot(pvec);

    if cull_backface {
        if det <= PARALLEL_EPSILON {
            return None;
        }
    } else if det.abs() <= PARALLEL_EPSILON {
        return None;
    }

    let inv_det = det.recip();
    let tvec = ray.origin - v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }

    let qvec = tvec.cross(e1);
    let v = ray.direction.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }

    let t = e2.dot(qvec) * inv_det;
    if t < 0.0 || !t.is_finite() {
        return None;
    }

    Some(RayTriangleHit {
        t,
        point: ray.at(t),
        u,
        v,
        front_facing: det > 0.0,
    })
}

/// Intersects a ray with a circular disk defined by `(center, normal, radius)`.
///
/// Returns `Some(t)` if the forward ray hits within `radius` of `center`.
pub fn ray_disk_intersect(ray: Ray, center: Vec3, normal: Vec3, radius: f32) -> Option<f32> {
    if radius < 0.0 || !radius.is_finite() {
        return None;
    }
    let t = ray_plane_intersect(ray, center, normal)?;
    let hit = ray.at(t);
    if hit.distance_sqr(center) <= radius * radius {
        Some(t)
    } else {
        None
    }
}

/// Intersects a ray with an annulus (ring) defined by `(center, normal, inner_radius, outer_radius)`.
///
/// Ideal for picking 3D rotation gizmo rings.
pub fn ray_ring_intersect(
    ray: Ray,
    center: Vec3,
    normal: Vec3,
    inner_radius: f32,
    outer_radius: f32,
) -> Option<f32> {
    if inner_radius < 0.0 || outer_radius < inner_radius || !outer_radius.is_finite() {
        return None;
    }
    let t = ray_plane_intersect(ray, center, normal)?;
    let d_sq = ray.at(t).distance_sqr(center);
    if d_sq >= inner_radius * inner_radius && d_sq <= outer_radius * outer_radius {
        Some(t)
    } else {
        None
    }
}

/// Detailed result of a ray-plane intersection.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayPlaneHit {
    pub t: f32,
    pub point: Vec3,
    /// `true` if the ray struck the front face (`direction · normal < 0`).
    pub front_facing: bool,
}

/// Intersects a ray with an infinite plane `(plane_origin, plane_normal)`, returning
/// the signed parameter `t` (may be negative if the intersection is behind the origin).
///
/// Returns `None` if the ray is parallel to the plane or `plane_normal` is zero.
pub fn ray_plane_intersect_signed(ray: Ray, plane_origin: Vec3, plane_normal: Vec3) -> Option<f32> {
    if !ray.origin.is_finite() || !ray.direction.is_finite() {
        return None;
    }
    let denom = ray.direction.dot(plane_normal);
    if !denom.is_finite() || denom.abs() <= PARALLEL_EPSILON {
        return None;
    }
    let t = (plane_origin - ray.origin).dot(plane_normal) / denom;
    if t.is_finite() { Some(t) } else { None }
}

/// Intersects a ray with an infinite plane `(plane_origin, plane_normal)`.
///
/// Returns `Some(t)` for the forward hit (`t >= 0.0`), or `None` if parallel or behind.
#[inline]
pub fn ray_plane_intersect(ray: Ray, plane_origin: Vec3, plane_normal: Vec3) -> Option<f32> {
    let t = ray_plane_intersect_signed(ray, plane_origin, plane_normal)?;
    if t >= 0.0 { Some(t) } else { None }
}

/// Detailed forward ray-plane intersection returning hit parameter, point, and facing.
pub fn ray_plane_intersect_hit(
    ray: Ray,
    plane_origin: Vec3,
    plane_normal: Vec3,
) -> Option<RayPlaneHit> {
    let t = ray_plane_intersect(ray, plane_origin, plane_normal)?;
    Some(RayPlaneHit {
        t,
        point: ray.at(t),
        front_facing: ray.direction.dot(plane_normal) < 0.0,
    })
}

/// Detailed result of a ray-sphere intersection.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RaySphereHit {
    pub t_enter: f32,
    pub t_exit: f32,
    /// Nearest non-negative hit distance (`t_enter` if `>= 0`, else `t_exit`).
    pub t: f32,
    pub point: Vec3,
    pub normal: Vec3,
    /// `true` if `ray.origin` lies inside the sphere (`t_enter < 0`).
    pub inside: bool,
}

/// Intersects a ray with a sphere `(center, radius)`.
///
/// Returns `Some((t_enter, t_exit))` with `t_enter <= t_exit` and `t_exit >= 0.0`.
/// Works for both unit and non-unit ray directions.
pub fn ray_sphere_intersect(ray: Ray, center: Vec3, radius: f32) -> Option<(f32, f32)> {
    if radius < 0.0 || !radius.is_finite() {
        return None;
    }
    let a = ray.direction.length_sqr();
    if !a.is_finite() || a <= DECOMPOSE_EPSILON * DECOMPOSE_EPSILON {
        return None;
    }
    let oc = ray.origin - center;
    let half_b = oc.dot(ray.direction);
    let c = oc.dot(oc) - radius * radius;
    let disc = half_b * half_b - a * c;
    if disc < 0.0 || !disc.is_finite() {
        return None;
    }
    let sqrt_disc = disc.sqrt();
    let inv_a = a.recip();
    let t0 = (-half_b - sqrt_disc) * inv_a;
    let t1 = (-half_b + sqrt_disc) * inv_a;
    if t1 < 0.0 {
        return None;
    }
    Some((t0, t1))
}

/// Detailed ray-sphere intersection returning hit point and outward normal.
pub fn ray_sphere_intersect_hit(ray: Ray, center: Vec3, radius: f32) -> Option<RaySphereHit> {
    let (t_enter, t_exit) = ray_sphere_intersect(ray, center, radius)?;
    let inside = t_enter < 0.0;
    let t = if inside { t_exit } else { t_enter };
    let point = ray.at(t);
    let normal = (point - center).normalized().unwrap_or(Vec3::Y);
    Some(RaySphereHit {
        t_enter,
        t_exit,
        t,
        point,
        normal,
        inside,
    })
}

/// Detailed result of a ray-AABB intersection.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayAabbHit {
    pub t_min: f32,
    pub t_max: f32,
    /// Nearest non-negative hit distance (`t_min` if `>= 0`, else `t_max`).
    pub t: f32,
    pub point: Vec3,
    pub normal: Vec3,
    /// `true` if `ray.origin` lies inside the box (`t_min < 0`).
    pub inside: bool,
}

/// Branch-safe slab intersection between a ray and an axis-aligned bounding box.
///
/// Returns `Some((t_min, t_max))` with `t_min <= t_max` and `t_max >= 0.0`.
/// Handles zero-component ray directions cleanly without producing `NaN`.
pub fn ray_aabb_intersect(ray: Ray, min: Vec3, max: Vec3) -> Option<(f32, f32)> {
    if min.x > max.x || min.y > max.y || min.z > max.z {
        return None;
    }
    let mut t_min = f32::NEG_INFINITY;
    let mut t_max = f32::INFINITY;

    let origins = [ray.origin.x, ray.origin.y, ray.origin.z];
    let dirs = [ray.direction.x, ray.direction.y, ray.direction.z];
    let mins = [min.x, min.y, min.z];
    let maxs = [max.x, max.y, max.z];

    for i in 0..3 {
        if dirs[i].abs() <= 1e-8 {
            if origins[i] < mins[i] || origins[i] > maxs[i] {
                return None;
            }
        } else {
            let inv_d = dirs[i].recip();
            let mut t1 = (mins[i] - origins[i]) * inv_d;
            let mut t2 = (maxs[i] - origins[i]) * inv_d;
            if t1 > t2 {
                core::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return None;
            }
        }
    }

    if t_max < 0.0 {
        return None;
    }
    Some((t_min, t_max))
}

/// Detailed ray-AABB intersection returning hit point and struck face normal.
pub fn ray_aabb_intersect_hit(ray: Ray, min: Vec3, max: Vec3) -> Option<RayAabbHit> {
    if min.x > max.x || min.y > max.y || min.z > max.z {
        return None;
    }
    let mut t_min = f32::NEG_INFINITY;
    let mut t_max = f32::INFINITY;
    let mut enter_axis = 0usize;
    let mut enter_sign = -1.0f32;
    let mut exit_axis = 0usize;
    let mut exit_sign = 1.0f32;

    let origins = [ray.origin.x, ray.origin.y, ray.origin.z];
    let dirs = [ray.direction.x, ray.direction.y, ray.direction.z];
    let mins = [min.x, min.y, min.z];
    let maxs = [max.x, max.y, max.z];

    for i in 0..3 {
        if dirs[i].abs() <= 1e-8 {
            if origins[i] < mins[i] || origins[i] > maxs[i] {
                return None;
            }
        } else {
            let inv_d = dirs[i].recip();
            let mut t1 = (mins[i] - origins[i]) * inv_d;
            let mut t2 = (maxs[i] - origins[i]) * inv_d;
            let mut s1 = -1.0f32;
            let mut s2 = 1.0f32;
            if t1 > t2 {
                core::mem::swap(&mut t1, &mut t2);
                core::mem::swap(&mut s1, &mut s2);
            }
            if t1 > t_min {
                t_min = t1;
                enter_axis = i;
                enter_sign = s1;
            }
            if t2 < t_max {
                t_max = t2;
                exit_axis = i;
                exit_sign = s2;
            }
            if t_min > t_max {
                return None;
            }
        }
    }

    if t_max < 0.0 {
        return None;
    }
    let inside = t_min < 0.0;
    let t = if inside { t_max } else { t_min };
    let mut normal = Vec3::ZERO;
    if inside {
        normal[exit_axis] = exit_sign;
    } else {
        normal[enter_axis] = enter_sign;
    }
    Some(RayAabbHit {
        t_min,
        t_max,
        t,
        point: ray.at(t),
        normal,
        inside,
    })
}

// ---------------------------------------------------------------------------
// Screen projection / unprojection
// ---------------------------------------------------------------------------

/// Unprojects a screen-space pixel coordinate `(screen_pos)` into a world-space [`Ray`]
/// using the OpenGL NDC depth convention `z ∈ [-1, 1]`.
///
/// Screen coordinates follow the ImGui / UI convention: `(viewport_pos.x, viewport_pos.y)`
/// is the **top-left** corner and `+Y` points **downward**.
///
/// Returns `None` if the viewport size is degenerate or unprojection yields a zero ray.
pub fn unproject_screen_to_ray(
    screen_pos: Vec2,
    viewport_pos: Vec2,
    viewport_size: Vec2,
    view_proj_inv: &Mat4x4,
) -> Option<Ray> {
    unproject_screen_to_ray_with_ndc_z(
        screen_pos,
        viewport_pos,
        viewport_size,
        view_proj_inv,
        -1.0,
        1.0,
    )
}

/// Unprojects a screen-space pixel coordinate into a world-space [`Ray`] using the
/// Vulkan / DirectX / WGPU NDC depth convention `z ∈ [0, 1]`.
pub fn unproject_screen_to_ray_zero_to_one(
    screen_pos: Vec2,
    viewport_pos: Vec2,
    viewport_size: Vec2,
    view_proj_inv: &Mat4x4,
) -> Option<Ray> {
    unproject_screen_to_ray_with_ndc_z(
        screen_pos,
        viewport_pos,
        viewport_size,
        view_proj_inv,
        0.0,
        1.0,
    )
}

fn unproject_screen_to_ray_with_ndc_z(
    screen_pos: Vec2,
    viewport_pos: Vec2,
    viewport_size: Vec2,
    view_proj_inv: &Mat4x4,
    ndc_near: f32,
    ndc_far: f32,
) -> Option<Ray> {
    if !viewport_size.x.is_finite()
        || !viewport_size.y.is_finite()
        || viewport_size.x <= DECOMPOSE_EPSILON
        || viewport_size.y <= DECOMPOSE_EPSILON
    {
        return None;
    }
    let ndc_x = ((screen_pos.x - viewport_pos.x) / viewport_size.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((screen_pos.y - viewport_pos.y) / viewport_size.y) * 2.0;

    let near = view_proj_inv.transform_projective(Vec3::new(ndc_x, ndc_y, ndc_near))?;
    let far = view_proj_inv.transform_projective(Vec3::new(ndc_x, ndc_y, ndc_far))?;
    let direction = (far - near).normalized()?;
    Some(Ray {
        origin: near,
        direction,
    })
}

/// Projects a world-space point into screen-space pixel coordinates (top-left origin,
/// `+Y` down). Returns `(screen_pos, ndc_z)`, or `None` if behind/on the eye plane (`w == 0`).
pub fn project_world_to_screen(
    world_pos: Vec3,
    viewport_pos: Vec2,
    viewport_size: Vec2,
    view_proj: &Mat4x4,
) -> Option<(Vec2, f32)> {
    let ndc = view_proj.transform_projective(world_pos)?;
    let sx = viewport_pos.x + (ndc.x * 0.5 + 0.5) * viewport_size.x;
    let sy = viewport_pos.y + (0.5 - ndc.y * 0.5) * viewport_size.y;
    Some((Vec2::new(sx, sy), ndc.z))
}

// ---------------------------------------------------------------------------
// Closest points between rays / lines / segments
// ---------------------------------------------------------------------------

/// Result of querying the closest points between two rays, lines, or segments.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ClosestRaysResult {
    /// Parameter along ray/line A.
    pub t_a: f32,
    /// Parameter along ray/line B.
    pub t_b: f32,
    /// Closest point on ray/line A (`ray_a.at(t_a)`).
    pub point_a: Vec3,
    /// Closest point on ray/line B (`ray_b.at(t_b)`).
    pub point_b: Vec3,
    /// Euclidean distance between `point_a` and `point_b`.
    pub distance: f32,
    /// `true` if the two rays/lines are parallel or at least one is degenerate.
    pub is_parallel: bool,
}

/// Computes the closest points between the infinite lines defined by `ray_a` and `ray_b`.
///
/// The returned parameters `t_a` and `t_b` are unconstrained (may be negative). For
/// clamped half-rays (`t >= 0`), use [`closest_points_on_positive_rays`].
pub fn closest_points_on_rays(ray_a: Ray, ray_b: Ray) -> ClosestRaysResult {
    let p1 = ray_a.origin;
    let d1 = ray_a.direction;
    let p2 = ray_b.origin;
    let d2 = ray_b.direction;

    let r = p1 - p2;
    let a = d1.length_sqr();
    let e = d2.length_sqr();
    let f = d2.dot(r);

    let eps2 = PARALLEL_EPSILON * PARALLEL_EPSILON;
    let (s, t, is_parallel) = if a <= eps2 && e <= eps2 {
        (0.0, 0.0, true)
    } else if a <= eps2 {
        (0.0, f / e, true)
    } else {
        let c = d1.dot(r);
        if e <= eps2 {
            (-c / a, 0.0, true)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            if denom <= PARALLEL_EPSILON * a * e {
                (0.0, f / e, true)
            } else {
                let s = (b * f - c * e) / denom;
                let t = (a * f - b * c) / denom;
                (s, t, false)
            }
        }
    };

    let point_a = ray_a.at(s);
    let point_b = ray_b.at(t);
    ClosestRaysResult {
        t_a: s,
        t_b: t,
        point_a,
        point_b,
        distance: point_a.distance(point_b),
        is_parallel,
    }
}

/// Computes the closest points between two half-rays constrained to `t_a >= 0, t_b >= 0`.
pub fn closest_points_on_positive_rays(ray_a: Ray, ray_b: Ray) -> ClosestRaysResult {
    let mut res = closest_points_on_rays(ray_a, ray_b);
    let a = ray_a.direction.length_sqr();
    let e = ray_b.direction.length_sqr();
    let eps2 = PARALLEL_EPSILON * PARALLEL_EPSILON;

    if res.t_a >= 0.0 && res.t_b >= 0.0 {
        return res;
    }

    let r = ray_a.origin - ray_b.origin;
    let b = ray_a.direction.dot(ray_b.direction);
    let c = ray_a.direction.dot(r);
    let f = ray_b.direction.dot(r);

    let (mut s, mut t) = (res.t_a, res.t_b);
    if s < 0.0 {
        s = 0.0;
        t = if e > eps2 { (f / e).max(0.0) } else { 0.0 };
    }
    if t < 0.0 {
        t = 0.0;
        s = if a > eps2 { (-c / a).max(0.0) } else { 0.0 };
    }
    // Check origin-to-ray candidate in case clamping `t` changed the optimal `s`.
    if a > eps2 && e > eps2 {
        let s_alt = (-c / a).max(0.0);
        let t_alt = ((b * s_alt + f) / e).max(0.0);
        let d_cur = ray_a.at(s).distance_sqr(ray_b.at(t));
        let d_alt = ray_a.at(s_alt).distance_sqr(ray_b.at(t_alt));
        if d_alt < d_cur {
            s = s_alt;
            t = t_alt;
        }
    }

    res.t_a = s;
    res.t_b = t;
    res.point_a = ray_a.at(s);
    res.point_b = ray_b.at(t);
    res.distance = res.point_a.distance(res.point_b);
    res
}

/// Computes the closest points between line segments `[a0, a1]` and `[b0, b1]`.
///
/// Follows Christer Ericson's *Real-Time Collision Detection* §5.1.9.
pub fn closest_points_on_segments(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> ClosestRaysResult {
    let d1 = a1 - a0;
    let d2 = b1 - b0;
    let r = a0 - b0;
    let a = d1.length_sqr();
    let e = d2.length_sqr();
    let f = d2.dot(r);
    let eps2 = PARALLEL_EPSILON * PARALLEL_EPSILON;

    let (mut s, mut t, mut is_parallel) = (0.0f32, 0.0f32, false);

    if a <= eps2 && e <= eps2 {
        is_parallel = true;
    } else if a <= eps2 {
        t = (f / e).clamp(0.0, 1.0);
        is_parallel = true;
    } else {
        let c = d1.dot(r);
        if e <= eps2 {
            s = (-c / a).clamp(0.0, 1.0);
            is_parallel = true;
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            if denom > PARALLEL_EPSILON * a * e {
                s = ((b * f - c * e) / denom).clamp(0.0, 1.0);
            } else {
                s = 0.0;
                is_parallel = true;
            }
            let tnom = b * s + f;
            if tnom < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if tnom > e {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            } else {
                t = tnom / e;
            }
        }
    }

    let point_a = a0 + d1 * s;
    let point_b = b0 + d2 * t;
    ClosestRaysResult {
        t_a: s,
        t_b: t,
        point_a,
        point_b,
        distance: point_a.distance(point_b),
        is_parallel,
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-4;
    const STRICT_EPS: f32 = 1e-5;

    fn all_euler_orders() -> [EulerOrder; 6] {
        [
            EulerOrder::XYZ,
            EulerOrder::YXZ,
            EulerOrder::ZXY,
            EulerOrder::ZYX,
            EulerOrder::YZX,
            EulerOrder::XZY,
        ]
    }

    // -- Scalar helpers ------------------------------------------------------

    #[test]
    fn deg_rad_roundtrip() {
        for deg in [-720.0f32, -180.0, -90.0, -45.0, 0.0, 30.0, 90.0, 180.0, 540.0] {
            let back = rad_to_deg(deg_to_rad(deg));
            assert!(approx_eq_f32(back, deg, 1e-3), "{deg} -> {back}");
        }
    }

    #[test]
    fn wrap_angle_range() {
        for k in -10..=10 {
            let a = (k as f32) * 0.73;
            let w = wrap_angle_rad(a);
            assert!(w > -PI - STRICT_EPS && w <= PI + STRICT_EPS);
            assert!(approx_eq_f32(w.sin(), a.sin(), STRICT_EPS));
            assert!(approx_eq_f32(w.cos(), a.cos(), STRICT_EPS));
        }
    }

    #[test]
    fn snap_helpers() {
        assert_eq!(snap_scalar(1.37, 0.0), 1.37);
        assert_eq!(snap_scalar(1.37, -1.0), 1.37);
        assert!(approx_eq_f32(snap_scalar(1.37, 0.5), 1.5, STRICT_EPS));
        assert!(approx_eq_f32(snap_scalar(1.12, 0.5), 1.0, STRICT_EPS));
        assert!(approx_eq_f32(snap_scalar(-1.37, 0.5), -1.5, STRICT_EPS));
        assert!(approx_eq_f32(snap_scalar(-1.12, 0.5), -1.0, STRICT_EPS));
        let v = snap_vec3(Vec3::new(1.3, -2.7, 4.9), Vec3::new(0.5, 1.0, 2.0));
        assert!(v.approx_eq(Vec3::new(1.5, -3.0, 4.0), STRICT_EPS));
    }

    // -- Vec3 ----------------------------------------------------------------

    #[test]
    fn vec3_basic_ops_and_basis() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(-4.0, 5.0, -6.0);
        assert!((a + b).approx_eq(Vec3::new(-3.0, 7.0, -3.0), STRICT_EPS));
        assert!((a - b).approx_eq(Vec3::new(5.0, -3.0, 9.0), STRICT_EPS));
        assert!((a * 2.0).approx_eq(Vec3::new(2.0, 4.0, 6.0), STRICT_EPS));
        assert!((2.0 * a).approx_eq(Vec3::new(2.0, 4.0, 6.0), STRICT_EPS));
        assert!((a / 2.0).approx_eq(Vec3::new(0.5, 1.0, 1.5), STRICT_EPS));
        assert!(approx_eq_f32(a.dot(b), -4.0 + 10.0 - 18.0, STRICT_EPS));
        assert!(Vec3::X.cross(Vec3::Y).approx_eq(Vec3::Z, STRICT_EPS));
        assert!(Vec3::Y.cross(Vec3::X).approx_eq(Vec3::NEG_Z, STRICT_EPS));
        assert_eq!(Vec3::ZERO.normalized(), None);
        assert_eq!(Vec3::ZERO.normalized_or_zero(), Vec3::ZERO);

        let dir = Vec3::new(3.0, -2.0, 7.0);
        let n = dir.normalized().unwrap();
        let (t, bt) = dir.orthonormal_basis();
        assert!(approx_eq_f32(t.length(), 1.0, STRICT_EPS));
        assert!(approx_eq_f32(bt.length(), 1.0, STRICT_EPS));
        assert!(approx_eq_f32(n.dot(t), 0.0, STRICT_EPS));
        assert!(approx_eq_f32(n.dot(bt), 0.0, STRICT_EPS));
        assert!(approx_eq_f32(t.dot(bt), 0.0, STRICT_EPS));
        assert!(n.cross(t).approx_eq(bt, STRICT_EPS));
    }

    #[test]
    fn vec3_projection_reflection_angle() {
        let v = Vec3::new(3.0, 4.0, 0.0);
        let p = v.project_onto(Vec3::X);
        let r = v.reject_from(Vec3::X);
        assert!(p.approx_eq(Vec3::new(3.0, 0.0, 0.0), STRICT_EPS));
        assert!(r.approx_eq(Vec3::new(0.0, 4.0, 0.0), STRICT_EPS));
        assert!((p + r).approx_eq(v, STRICT_EPS));

        let refl = Vec3::new(1.0, -1.0, 0.0).reflect(Vec3::Y);
        assert!(refl.approx_eq(Vec3::new(1.0, 1.0, 0.0), STRICT_EPS));
        assert!(approx_eq_f32(Vec3::X.angle_between(Vec3::Y), PI * 0.5, STRICT_EPS));
        assert!(approx_eq_f32(Vec3::X.angle_between(Vec3::NEG_X), PI, STRICT_EPS));
        assert_eq!(Vec3::ZERO.angle_between(Vec3::X), 0.0);
    }

    // -- Quat ----------------------------------------------------------------

    #[test]
    fn quat_mul_conjugate_inverse_norm() {
        let q = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0), 1.15);
        assert!(approx_eq_f32(q.norm(), 1.0, STRICT_EPS));
        let inv = q.inverse().unwrap();
        assert!(inv.approx_eq_rotation(q.conjugate(), STRICT_EPS));
        assert!((q * inv).approx_eq_rotation(Quat::IDENTITY, STRICT_EPS));

        let scaled = q * 3.5;
        assert!(approx_eq_f32(scaled.norm(), 3.5, STRICT_EPS));
        let scaled_inv = scaled.inverse().unwrap();
        let prod = scaled * scaled_inv;
        assert!(approx_eq_f32(prod.w, 1.0, STRICT_EPS));
        assert!(prod.xyz().approx_eq(Vec3::ZERO, STRICT_EPS));

        assert_eq!(Quat::new(0.0, 0.0, 0.0, 0.0).inverse(), None);
        assert_eq!(Quat::new(0.0, 0.0, 0.0, 0.0).normalized(), None);
    }

    #[test]
    fn quat_axis_rotations_and_composition() {
        let rz = Quat::from_rotation_z(PI * 0.5);
        let rx = Quat::from_rotation_x(PI * 0.5);
        let ry = Quat::from_rotation_y(PI * 0.5);

        assert!(rz.rotate_vec3(Vec3::X).approx_eq(Vec3::Y, STRICT_EPS));
        assert!(rx.rotate_vec3(Vec3::Y).approx_eq(Vec3::Z, STRICT_EPS));
        assert!(ry.rotate_vec3(Vec3::Z).approx_eq(Vec3::X, STRICT_EPS));

        let v = Vec3::new(1.3, -2.1, 0.7);
        let combined = rz * rx * ry;
        let sequential = rz.rotate_vec3(rx.rotate_vec3(ry.rotate_vec3(v)));
        assert!(combined.rotate_vec3(v).approx_eq(sequential, EPS));
        assert!(combined.to_mat4().transform_vector(v).approx_eq(sequential, EPS));
        assert!(combined.to_mat4().approx_eq(&(rz.to_mat4() * rx.to_mat4() * ry.to_mat4()), EPS));
    }

    #[test]
    fn quat_axis_angle_and_unit_vectors_roundtrip() {
        let axis = Vec3::new(-2.0, 5.0, 1.0).normalized().unwrap();
        for angle_deg in [0.0f32, 15.0, 60.0, 120.0, 179.0] {
            let angle = deg_to_rad(angle_deg);
            let q = Quat::from_axis_angle(axis, angle);
            let (out_axis, out_angle) = q.to_axis_angle();
            assert!(approx_eq_f32(out_angle, angle, EPS));
            if angle_deg > 1.0 {
                assert!(out_axis.approx_eq(axis, EPS));
            }
        }

        // Parallel & anti-parallel unit vectors
        let q_same = Quat::from_unit_vectors(Vec3::Y, Vec3::Y);
        assert!(q_same.approx_eq_rotation(Quat::IDENTITY, STRICT_EPS));
        let q_opp = Quat::from_unit_vectors(Vec3::X, Vec3::NEG_X);
        assert!(q_opp.rotate_vec3(Vec3::X).approx_eq(Vec3::NEG_X, EPS));
        let q_arb = Quat::from_unit_vectors(Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.0, -1.0, 2.0));
        let from_n = Vec3::new(1.0, 1.0, 0.0).normalized().unwrap();
        let to_n = Vec3::new(0.0, -1.0, 2.0).normalized().unwrap();
        assert!(q_arb.rotate_vec3(from_n).approx_eq(to_n, EPS));
    }

    #[test]
    fn quat_euler_roundtrip_all_orders() {
        let samples = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.3, -0.4, 0.5),
            Vec3::new(-1.1, 0.7, -0.9),
            Vec3::new(2.2, -0.35, 1.7),
            Vec3::new(0.8, 1.5707963, -0.6),   // gimbal lock +Y
            Vec3::new(-0.8, -1.5707963, 0.6),  // gimbal lock -Y
            Vec3::new(1.5707963, 0.4, -0.5),   // gimbal lock +X
            Vec3::new(-1.5707963, -0.4, 0.5),  // gimbal lock -X
            Vec3::new(0.4, -0.5, 1.5707963),   // gimbal lock +Z
            Vec3::new(-0.4, 0.5, -1.5707963),  // gimbal lock -Z
        ];

        for order in all_euler_orders() {
            for &angles in &samples {
                let q = Quat::from_euler(angles, order);
                let extracted = q.to_euler(order);
                let q_back = Quat::from_euler(extracted, order);
                assert!(
                    q.approx_eq_rotation(q_back, 1e-3),
                    "order={order:?} angles={angles:?} extracted={extracted:?} q={q:?} q_back={q_back:?}"
                );
            }
        }
    }

    #[test]
    fn quat_mat4_roundtrip_shepperd_branches() {
        let cases = [
            Quat::IDENTITY,
            Quat::from_rotation_x(PI),       // x-dominant branch
            Quat::from_rotation_y(PI),       // y-dominant branch
            Quat::from_rotation_z(PI),       // z-dominant branch
            Quat::from_axis_angle(Vec3::new(1.0, -1.0, 0.2), 0.75),
            Quat::from_axis_angle(Vec3::new(0.9, 0.2, 0.1), 2.9),
            Quat::from_axis_angle(Vec3::new(0.1, 0.95, 0.1), 2.95),
            Quat::from_axis_angle(Vec3::new(0.05, 0.1, 0.98), 3.0),
        ];
        for q in cases {
            let m = q.to_mat4();
            let q2 = Quat::from_mat4(&m);
            assert!(
                q.approx_eq_rotation(q2, EPS),
                "q={q:?} q2={q2:?} m={m:?}"
            );
            assert!(m.approx_eq(&q2.to_mat4(), EPS));
        }
    }

    #[test]
    fn quat_slerp_and_nlerp_geodesic() {
        let a = Quat::from_rotation_y(0.0);
        let b = Quat::from_rotation_y(PI * 0.5);
        assert!(a.slerp(b, 0.0).approx_eq_rotation(a, STRICT_EPS));
        assert!(a.slerp(b, 1.0).approx_eq_rotation(b, STRICT_EPS));
        let mid = a.slerp(b, 0.5);
        assert!(mid.approx_eq_rotation(Quat::from_rotation_y(PI * 0.25), EPS));
        assert!(approx_eq_f32(a.angle_between(mid), PI * 0.25, EPS));
        assert!(approx_eq_f32(mid.angle_between(b), PI * 0.25, EPS));

        // Double-cover shortest-arc test: -b represents the same rotation as b.
        let neg_b = -b;
        let mid_neg = a.slerp(neg_b, 0.5);
        assert!(mid_neg.approx_eq_rotation(mid, EPS));

        // Small-angle nlerp fallback path.
        let c = Quat::from_rotation_y(0.001);
        let small = a.slerp(c, 0.5);
        assert!(small.approx_eq_rotation(Quat::from_rotation_y(0.0005), STRICT_EPS));

        // nlerp matches endpoints and midpoint for symmetric rotation.
        assert!(a.nlerp(b, 0.0).approx_eq_rotation(a, STRICT_EPS));
        assert!(a.nlerp(b, 1.0).approx_eq_rotation(b, STRICT_EPS));
        assert!(a.nlerp(neg_b, 0.5).approx_eq_rotation(mid, EPS));
    }

    // -- Mat4x4 --------------------------------------------------------------

    #[test]
    fn mat4_det_transpose_inverse_roundtrip() {
        assert!(approx_eq_f32(Mat4x4::IDENTITY.det(), 1.0, STRICT_EPS));
        assert!(Mat4x4::IDENTITY.inverse().unwrap().approx_eq(&Mat4x4::IDENTITY, STRICT_EPS));
        assert_eq!(Mat4x4::ZERO.inverse(), None);

        let trs = Mat4x4::recompose_trs(
            Vec3::new(12.5, -7.25, 3.0),
            Quat::from_euler(Vec3::new(0.4, -0.7, 1.1), EulerOrder::YXZ),
            Vec3::new(2.0, 3.0, 0.5),
        );
        assert!(approx_eq_f32(trs.det(), 2.0 * 3.0 * 0.5, 1e-3));
        assert!(trs.transpose().transpose().approx_eq(&trs, STRICT_EPS));
        let inv = trs.inverse().unwrap();
        assert!((trs * inv).approx_eq(&Mat4x4::IDENTITY, EPS));
        assert!((inv * trs).approx_eq(&Mat4x4::IDENTITY, EPS));

        let proj = Mat4x4::perspective_gl(deg_to_rad(60.0), 16.0 / 9.0, 0.1, 500.0);
        let proj_inv = proj.inverse().unwrap();
        assert!((proj * proj_inv).approx_eq(&Mat4x4::IDENTITY, 1e-3));
    }

    #[test]
    fn mat4_decompose_recompose_trs_roundtrip() {
        let cases = [
            (Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
            (
                Vec3::new(10.0, -5.0, 22.0),
                Quat::from_euler(Vec3::new(0.3, 0.8, -0.4), EulerOrder::XYZ),
                Vec3::new(1.5, 2.5, 0.75),
            ),
            // Negative X scale (reflection)
            (
                Vec3::new(-3.0, 4.0, 1.0),
                Quat::from_axis_angle(Vec3::new(0.2, 1.0, -0.3), 1.4),
                Vec3::new(-2.0, 3.0, 4.0),
            ),
            // Negative all-axis scale (odd parity reflection)
            (
                Vec3::new(0.0, 2.0, -8.0),
                Quat::from_rotation_y(0.9),
                Vec3::new(-1.0, -2.0, -3.0),
            ),
        ];

        for (t, r, s) in cases {
            let mat = Mat4x4::recompose_trs(t, r, s);
            let dec = mat.decompose_trs().unwrap();
            let recomposed = Mat4x4::recompose_trs(dec.translation, dec.rotation, dec.scale);
            assert!(
                mat.approx_eq(&recomposed, 1e-3),
                "orig={mat:?}\nrecomposed={recomposed:?}\ndec={dec:?}"
            );
            assert!(dec.translation.approx_eq(t, EPS));
        }

        // Zero scale rejected.
        let singular = Mat4x4::recompose_trs(Vec3::ONE, Quat::IDENTITY, Vec3::new(1.0, 0.0, 1.0));
        assert_eq!(singular.decompose_trs(), None);

        // Degree-based ImGuizmo component roundtrip.
        let t = Vec3::new(4.0, -2.0, 9.0);
        let r_deg = Vec3::new(25.0, -40.0, 15.0);
        let s = Vec3::new(1.2, 0.8, 2.0);
        let m = Mat4x4::recompose_matrix_from_components(t, r_deg, s);
        let (t2, r2_deg, s2) = m.decompose_matrix_to_components().unwrap();
        assert!(t2.approx_eq(t, 1e-3));
        assert!(r2_deg.approx_eq(r_deg, 1e-2));
        assert!(s2.approx_eq(s, 1e-3));
    }

    #[test]
    fn mat4_decompose_with_shear_and_orthonormalize() {
        let mut mat = Mat4x4::recompose_trs(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::from_rotation_y(0.6),
            Vec3::new(2.0, 3.0, 4.0),
        );
        // Inject XY shear.
        mat.m[4] += mat.m[0] * 0.5;
        mat.m[5] += mat.m[1] * 0.5;
        mat.m[6] += mat.m[2] * 0.5;
        let d = mat.decompose_with_shear().unwrap();
        assert!(d.translation.approx_eq(Vec3::new(1.0, 2.0, 3.0), EPS));
        assert!(d.shear.x.abs() > 0.1);

        let ortho = mat.orthonormalize().unwrap();
        let x = ortho.right().normalized().unwrap();
        let y = ortho.up().normalized().unwrap();
        let z = ortho.forward().normalized().unwrap();
        assert!(approx_eq_f32(x.dot(y), 0.0, STRICT_EPS));
        assert!(approx_eq_f32(x.dot(z), 0.0, STRICT_EPS));
        assert!(approx_eq_f32(y.dot(z), 0.0, STRICT_EPS));
    }

    #[test]
    fn mat4_delta_matrix_and_gizmo_scale() {
        let a = Mat4x4::recompose_trs(Vec3::new(1.0, 0.0, 0.0), Quat::from_rotation_y(0.2), Vec3::ONE);
        let b = Mat4x4::recompose_trs(Vec3::new(3.0, 2.0, -1.0), Quat::from_rotation_y(0.9), Vec3::splat(1.5));
        let delta = Mat4x4::delta_matrix(&a, &b).unwrap();
        assert!((delta * a).approx_eq(&b, EPS));

        let view = Mat4x4::look_at_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4x4::perspective_gl(deg_to_rad(60.0), 1.0, 0.1, 100.0);
        let vp = proj * view;
        let s_near = Mat4x4::compute_gizmo_screen_scale(Vec3::new(0.0, 0.0, 5.0), &vp, 0.1);
        let s_far = Mat4x4::compute_gizmo_screen_scale(Vec3::new(0.0, 0.0, -5.0), &vp, 0.1);
        assert!(s_far > s_near);
    }

    #[test]
    fn mat4_camera_matrices_and_frustum() {
        let eye = Vec3::new(0.0, 2.0, 10.0);
        let view_rh = Mat4x4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let proj_gl = Mat4x4::perspective_gl(deg_to_rad(60.0), 16.0 / 9.0, 0.5, 100.0);
        let vp = proj_gl * view_rh;
        let frustum = FrustumPlanes::from_view_proj_gl(&vp).unwrap();
        assert!(frustum.contains_point(Vec3::ZERO));
        assert!(!frustum.contains_point(Vec3::new(0.0, 0.0, 50.0)));
        assert!(!frustum.contains_point(Vec3::new(0.0, 0.0, -200.0)));
        assert!(frustum.intersects_sphere(Sphere::new(Vec3::ZERO, 1.0)));
        assert!(!frustum.intersects_sphere(Sphere::new(Vec3::new(100.0, 0.0, 0.0), 1.0)));
        let box_in = Aabb::from_center_half_extents(Vec3::ZERO, Vec3::ONE);
        let box_out = Aabb::from_center_half_extents(Vec3::new(0.0, 100.0, 0.0), Vec3::ONE);
        assert!(frustum.intersects_aabb(box_in));
        assert!(!frustum.intersects_aabb(box_out));

        let view_lh = Mat4x4::look_at_lh(Vec3::new(0.0, 0.0, -10.0), Vec3::ZERO, Vec3::Y);
        let proj_lh = Mat4x4::perspective_lh(deg_to_rad(60.0), 1.0, 1.0, 100.0);
        let ndc_lh = (proj_lh * view_lh).transform_projective(Vec3::ZERO).unwrap();
        assert!(ndc_lh.z >= 0.0 && ndc_lh.z <= 1.0);

        let proj_rh = Mat4x4::perspective_rh(deg_to_rad(60.0), 1.0, 1.0, 100.0);
        let ndc_rh = (proj_rh * view_rh).transform_projective(Vec3::ZERO).unwrap();
        assert!(ndc_rh.z >= 0.0 && ndc_rh.z <= 1.0);

        let ortho_rh = Mat4x4::orthographic_rh(-10.0, 10.0, -5.0, 5.0, 0.1, 50.0);
        let ortho_lh = Mat4x4::orthographic_lh(-10.0, 10.0, -5.0, 5.0, 0.1, 50.0);
        assert!(ortho_rh.transform_projective(Vec3::new(10.0, 5.0, -0.1)).unwrap().approx_eq(Vec3::new(1.0, 1.0, -1.0), EPS));
        assert!(ortho_lh.transform_projective(Vec3::new(10.0, 5.0, 0.1)).unwrap().approx_eq(Vec3::new(1.0, 1.0, 0.0), EPS));
    }

    // -- Ray intersections ---------------------------------------------------

    #[test]
    fn ray_plane_intersection_cases() {
        let ray = Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y);
        let t = ray_plane_intersect(ray, Vec3::ZERO, Vec3::Y).unwrap();
        assert!(approx_eq_f32(t, 5.0, STRICT_EPS));
        let hit = ray_plane_intersect_hit(ray, Vec3::ZERO, Vec3::Y).unwrap();
        assert!(hit.point.approx_eq(Vec3::ZERO, STRICT_EPS));
        assert!(hit.front_facing);

        // Parallel ray
        let par = Ray::new(Vec3::new(0.0, 2.0, 0.0), Vec3::X);
        assert_eq!(ray_plane_intersect(par, Vec3::ZERO, Vec3::Y), None);

        // Plane behind origin
        let behind = Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::Y);
        assert_eq!(ray_plane_intersect(behind, Vec3::ZERO, Vec3::Y), None);
        assert!(approx_eq_f32(ray_plane_intersect_signed(behind, Vec3::ZERO, Vec3::Y).unwrap(), -5.0, STRICT_EPS));
    }

    #[test]
    fn ray_sphere_intersection_cases() {
        let ray = Ray::new(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);
        let (t0, t1) = ray_sphere_intersect(ray, Vec3::ZERO, 1.0).unwrap();
        assert!(approx_eq_f32(t0, 4.0, STRICT_EPS));
        assert!(approx_eq_f32(t1, 6.0, STRICT_EPS));

        let hit = ray_sphere_intersect_hit(ray, Vec3::ZERO, 1.0).unwrap();
        assert!(!hit.inside);
        assert!(hit.point.approx_eq(Vec3::new(0.0, 0.0, -1.0), STRICT_EPS));
        assert!(hit.normal.approx_eq(Vec3::NEG_Z, STRICT_EPS));

        // Inside sphere
        let inside_ray = Ray::new(Vec3::ZERO, Vec3::X);
        let inside_hit = ray_sphere_intersect_hit(inside_ray, Vec3::ZERO, 2.0).unwrap();
        assert!(inside_hit.inside);
        assert!(approx_eq_f32(inside_hit.t, 2.0, STRICT_EPS));

        // Tangent
        let tangent = Ray::new(Vec3::new(0.0, 1.0, -5.0), Vec3::Z);
        let (tt0, tt1) = ray_sphere_intersect(tangent, Vec3::ZERO, 1.0).unwrap();
        assert!(approx_eq_f32(tt0, 5.0, STRICT_EPS));
        assert!(approx_eq_f32(tt1, 5.0, STRICT_EPS));

        // Miss and behind
        assert_eq!(ray_sphere_intersect(Ray::new(Vec3::new(0.0, 3.0, -5.0), Vec3::Z), Vec3::ZERO, 1.0), None);
        assert_eq!(ray_sphere_intersect(Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::Z), Vec3::ZERO, 1.0), None);

        // Non-unit direction
        let scaled = Ray::new(Vec3::new(0.0, 0.0, -5.0), Vec3::new(0.0, 0.0, 2.0));
        let (st0, st1) = ray_sphere_intersect(scaled, Vec3::ZERO, 1.0).unwrap();
        assert!(approx_eq_f32(st0, 2.0, STRICT_EPS));
        assert!(approx_eq_f32(st1, 3.0, STRICT_EPS));
    }

    #[test]
    fn ray_aabb_intersection_cases() {
        let bmin = Vec3::new(-1.0, -2.0, -3.0);
        let bmax = Vec3::new(1.0, 2.0, 3.0);

        let ray = Ray::new(Vec3::new(0.0, 0.0, -10.0), Vec3::Z);
        let (t0, t1) = ray_aabb_intersect(ray, bmin, bmax).unwrap();
        assert!(approx_eq_f32(t0, 7.0, STRICT_EPS));
        assert!(approx_eq_f32(t1, 13.0, STRICT_EPS));
        let hit = ray_aabb_intersect_hit(ray, bmin, bmax).unwrap();
        assert!(!hit.inside);
        assert!(hit.normal.approx_eq(Vec3::NEG_Z, STRICT_EPS));

        // Ray parallel to slab but outside
        assert_eq!(ray_aabb_intersect(Ray::new(Vec3::new(2.0, 0.0, -10.0), Vec3::Z), bmin, bmax), None);

        // Ray originating inside
        let inside = ray_aabb_intersect_hit(Ray::new(Vec3::ZERO, Vec3::Y), bmin, bmax).unwrap();
        assert!(inside.inside);
        assert!(approx_eq_f32(inside.t, 2.0, STRICT_EPS));
        assert!(inside.normal.approx_eq(Vec3::Y, STRICT_EPS));

        // Box behind ray
        assert_eq!(ray_aabb_intersect(Ray::new(Vec3::new(0.0, 0.0, 10.0), Vec3::Z), bmin, bmax), None);

        // Inverted box rejected
        assert_eq!(ray_aabb_intersect(ray, bmax, bmin), None);
    }

    #[test]
    fn aabb_transform_and_bounds() {
        let b = Aabb::from_points(&[
            Vec3::new(-1.0, 0.0, 2.0),
            Vec3::new(3.0, -2.0, 5.0),
        ])
        .unwrap();
        assert!(b.min.approx_eq(Vec3::new(-1.0, -2.0, 2.0), STRICT_EPS));
        assert!(b.max.approx_eq(Vec3::new(3.0, 0.0, 5.0), STRICT_EPS));
        assert!(b.contains_point(b.center()));
        let t = Mat4x4::from_translation(Vec3::new(10.0, 20.0, 30.0));
        let tb = b.transform_affine(&t);
        assert!(tb.center().approx_eq(b.center() + Vec3::new(10.0, 20.0, 30.0), STRICT_EPS));
    }

    // -- Project / Unproject roundtrip ---------------------------------------

    #[test]
    fn unproject_project_roundtrip_perspective_gl() {
        let eye = Vec3::new(4.0, 3.0, 8.0);
        let view = Mat4x4::look_at_rh(eye, Vec3::new(0.0, 1.0, 0.0), Vec3::Y);
        let proj = Mat4x4::perspective_gl(deg_to_rad(55.0), 1280.0 / 720.0, 0.1, 200.0);
        let vp = proj * view;
        let vp_inv = vp.inverse().unwrap();
        let vp_pos = Vec2::new(100.0, 50.0);
        let vp_size = Vec2::new(1280.0, 720.0);

        let targets = [
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(-2.5, 0.3, -1.7),
            Vec3::new(3.1, 2.2, 0.4),
        ];

        for target in targets {
            let (screen, _ndc_z) = project_world_to_screen(target, vp_pos, vp_size, &vp).unwrap();
            let ray = unproject_screen_to_ray(screen, vp_pos, vp_size, &vp_inv).unwrap();
            assert!(
                ray.distance_to_point(target) < 1e-2,
                "target={target:?} screen={screen:?} ray={ray:?} dist={}",
                ray.distance_to_point(target)
            );
            assert!(ray.origin.distance(eye) < 0.2);
        }

        // Degenerate viewport rejected.
        assert_eq!(unproject_screen_to_ray(Vec2::ZERO, Vec2::ZERO, Vec2::ZERO, &vp_inv), None);
    }

    #[test]
    fn unproject_zero_to_one_depth_roundtrip() {
        let eye = Vec3::new(0.0, 2.0, 10.0);
        let view = Mat4x4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let proj = Mat4x4::perspective_rh(deg_to_rad(60.0), 1.0, 0.5, 100.0);
        let vp = proj * view;
        let vp_inv = vp.inverse().unwrap();
        let target = Vec3::new(1.5, -0.5, 0.0);
        let (screen, ndc_z) = project_world_to_screen(target, Vec2::ZERO, Vec2::new(800.0, 800.0), &vp).unwrap();
        assert!(ndc_z >= 0.0 && ndc_z <= 1.0);
        let ray = unproject_screen_to_ray_zero_to_one(screen, Vec2::ZERO, Vec2::new(800.0, 800.0), &vp_inv).unwrap();
        assert!(ray.distance_to_point(target) < 1e-2);
    }

    // -- Closest points on rays / segments -----------------------------------

    #[test]
    fn closest_points_on_skew_parallel_and_positive_rays() {
        let ra = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::X);
        let rb = Ray::new(Vec3::new(2.0, 3.0, 5.0), Vec3::Y);
        let res = closest_points_on_rays(ra, rb);
        assert!(!res.is_parallel);
        assert!(approx_eq_f32(res.t_a, 2.0, STRICT_EPS));
        assert!(approx_eq_f32(res.t_b, -3.0, STRICT_EPS));
        assert!(res.point_a.approx_eq(Vec3::new(2.0, 0.0, 0.0), STRICT_EPS));
        assert!(res.point_b.approx_eq(Vec3::new(2.0, 0.0, 5.0), STRICT_EPS));
        assert!(approx_eq_f32(res.distance, 5.0, STRICT_EPS));

        // Positive rays clamp t_b to 0.0 while keeping t_a = 2.0.
        let pos = closest_points_on_positive_rays(ra, rb);
        assert!(approx_eq_f32(pos.t_a, 2.0, STRICT_EPS));
        assert!(approx_eq_f32(pos.t_b, 0.0, STRICT_EPS));
        assert!(pos.point_a.approx_eq(Vec3::new(2.0, 0.0, 0.0), STRICT_EPS));
        assert!(pos.point_b.approx_eq(Vec3::new(2.0, 3.0, 5.0), STRICT_EPS));

        // Parallel lines
        let rp1 = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::Z);
        let rp2 = Ray::new(Vec3::new(3.0, 4.0, 10.0), Vec3::Z);
        let par = closest_points_on_rays(rp1, rp2);
        assert!(par.is_parallel);
        assert!(approx_eq_f32(par.distance, 5.0, STRICT_EPS));

        // Segment closest points
        let seg = closest_points_on_segments(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, -2.0),
            Vec3::new(2.0, 1.0, 2.0),
        );
        assert!(!seg.is_parallel);
        assert!(seg.point_a.approx_eq(Vec3::new(2.0, 0.0, 0.0), STRICT_EPS));
        assert!(seg.point_b.approx_eq(Vec3::new(2.0, 1.0, 0.0), STRICT_EPS));
        assert!(approx_eq_f32(seg.distance, 1.0, STRICT_EPS));
    }

    #[test]
    fn plane_from_points_and_projection() {
        let p = Plane::from_points(Vec3::ZERO, Vec3::X, Vec3::Y).unwrap();
        assert!(p.normal.approx_eq(Vec3::Z, STRICT_EPS));
        assert!(approx_eq_f32(p.signed_distance(Vec3::new(5.0, -2.0, 7.0)), 7.0, STRICT_EPS));
        assert!(p.closest_point(Vec3::new(5.0, -2.0, 7.0)).approx_eq(Vec3::new(5.0, -2.0, 0.0), STRICT_EPS));
        assert_eq!(Plane::from_points(Vec3::ZERO, Vec3::X, Vec3::new(2.0, 0.0, 0.0)), None);
    }

    // -- Additional quaternion & matrix tests --------------------------------

    #[test]
    fn quat_exp_log_and_squad_roundtrip() {
        let axes = [
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::new(1.0, -2.0, 3.0).normalized().unwrap(),
        ];
        for axis in axes {
            for deg in [0.0f32, 10.0, 45.0, 90.0, 160.0] {
                let q = Quat::from_axis_angle(axis, deg_to_rad(deg));
                let l = q.log();
                assert!(approx_eq_f32(l.w, 0.0, STRICT_EPS));
                let back = l.exp();
                assert!(q.approx_eq_rotation(back, EPS));
            }
        }

        let q0 = Quat::from_rotation_y(0.0);
        let q1 = Quat::from_rotation_y(0.5);
        let q2 = Quat::from_rotation_y(1.0);
        let q3 = Quat::from_rotation_y(1.5);
        let s1 = Quat::squad_intermediate(q0, q1, q2);
        let s2 = Quat::squad_intermediate(q1, q2, q3);
        assert!(Quat::squad(q1, s1, s2, q2, 0.0).approx_eq_rotation(q1, EPS));
        assert!(Quat::squad(q1, s1, s2, q2, 1.0).approx_eq_rotation(q2, EPS));
        let mid = Quat::squad(q1, s1, s2, q2, 0.5);
        assert!(approx_eq_f32(mid.norm(), 1.0, STRICT_EPS));
        assert!(mid.approx_eq_rotation(Quat::from_rotation_y(0.75), 1e-2));
    }

    #[test]
    fn quat_swing_twist_decomposition() {
        let q = Quat::from_euler(Vec3::new(0.4, 0.9, -0.3), EulerOrder::YXZ);
        for axis in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(1.0, 1.0, 0.0)] {
            let unit = axis.normalized().unwrap();
            let (swing, twist) = q.swing_twist(axis);
            assert!((swing * twist).approx_eq_rotation(q, EPS));
            let (t_axis, t_angle) = twist.to_axis_angle();
            if t_angle > 1e-3 {
                assert!(approx_eq_f32(t_axis.dot(unit).abs(), 1.0, EPS));
            }
            let (s_axis, s_angle) = swing.to_axis_angle();
            if s_angle > 1e-3 {
                assert!(approx_eq_f32(s_axis.dot(unit), 0.0, EPS));
            }
        }
    }

    #[test]
    fn mat4_recompose_with_shear_exact_roundtrip() {
        for sign in [1.0f32, -1.0f32] {
            let input = TrsWithShear {
                translation: Vec3::new(3.0, -7.0, 12.0),
                rotation: Quat::from_euler(Vec3::new(0.35, -0.6, 0.8), EulerOrder::ZXY),
                scale: Vec3::new(2.0 * sign, 3.0, 1.5),
                shear: Vec3::new(0.4, -0.25, 0.6),
            };
            let mat = Mat4x4::recompose_with_shear(&input);
            let out = mat.decompose_with_shear().unwrap();
            let rebuilt = Mat4x4::recompose_with_shear(&out);
            assert!(
                mat.approx_eq(&rebuilt, 1e-3),
                "sign={sign} orig={mat:?}\nrebuilt={rebuilt:?}\nout={out:?}"
            );
            assert!(out.translation.approx_eq(input.translation, EPS));
        }
    }

    #[test]
    fn mat4_inverse_affine_and_normal_matrix() {
        let m = Mat4x4::recompose_trs(
            Vec3::new(-5.0, 8.0, 2.0),
            Quat::from_axis_angle(Vec3::new(1.0, 2.0, -1.0), 0.85),
            Vec3::new(3.0, 0.5, 2.0),
        );
        let inv_gen = m.inverse().unwrap();
        let inv_aff = m.inverse_affine().unwrap();
        assert!(inv_gen.approx_eq(&inv_aff, EPS));
        assert!((m * inv_aff).approx_eq(&Mat4x4::IDENTITY, EPS));
        assert!(m.is_affine(STRICT_EPS));
        assert!(!m.is_orthogonal(1e-2));

        let rigid = Mat4x4::recompose_trs(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::from_rotation_x(0.7),
            Vec3::ONE,
        );
        assert!(rigid.is_orthogonal(STRICT_EPS));

        // Normal matrix preserves orthogonality between tangent and normal.
        let normal_mat = m.normal_matrix().unwrap();
        let tangent = Vec3::new(1.0, 1.0, 0.0).normalized().unwrap();
        let normal = Vec3::new(-1.0, 1.0, 0.0).normalized().unwrap();
        assert!(approx_eq_f32(tangent.dot(normal), 0.0, STRICT_EPS));
        let t_ws = m.transform_vector(tangent);
        let n_ws = normal_mat.transform_vector(normal).normalized().unwrap();
        assert!(approx_eq_f32(t_ws.dot(n_ws), 0.0, EPS));

        // Perspective matrix is rejected by inverse_affine.
        let proj = Mat4x4::perspective_gl(deg_to_rad(60.0), 1.5, 0.1, 100.0);
        assert!(!proj.is_affine(1e-3));
        assert_eq!(proj.inverse_affine(), None);
    }

    #[test]
    fn mat4_lerp_trs_and_euler_helpers() {
        let a = Mat4x4::recompose_euler(
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, 0.0),
            EulerOrder::YXZ,
            Vec3::ONE,
        );
        let b = Mat4x4::recompose_euler(
            Vec3::new(10.0, 20.0, 30.0),
            Vec3::new(0.0, PI * 0.5, 0.0),
            EulerOrder::YXZ,
            Vec3::splat(3.0),
        );
        let mid = Mat4x4::lerp_trs(&a, &b, 0.5).unwrap();
        let (t, r, s) = mid.decompose_euler(EulerOrder::YXZ).unwrap();
        assert!(t.approx_eq(Vec3::new(5.0, 10.0, 15.0), EPS));
        assert!(approx_eq_f32(r.y, PI * 0.25, EPS));
        assert!(s.approx_eq(Vec3::splat(2.0), EPS));
    }

    #[test]
    fn ray_triangle_disk_and_ring_intersections() {
        let v0 = Vec3::new(-1.0, -1.0, 0.0);
        let v1 = Vec3::new(1.0, -1.0, 0.0);
        let v2 = Vec3::new(0.0, 1.0, 0.0);

        let front_ray = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z);
        let hit = ray_triangle_intersect(front_ray, v0, v1, v2, true).unwrap();
        assert!(hit.front_facing);
        assert!(approx_eq_f32(hit.t, 5.0, STRICT_EPS));
        assert!(hit.point.approx_eq(Vec3::ZERO, STRICT_EPS));
        assert!(hit.u >= 0.0 && hit.v >= 0.0 && hit.u + hit.v <= 1.0);

        let back_ray = Ray::new(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);
        assert!(ray_triangle_intersect(back_ray, v0, v1, v2, true).is_none());
        let back_hit = ray_triangle_intersect(back_ray, v0, v1, v2, false).unwrap();
        assert!(!back_hit.front_facing);
        assert!(approx_eq_f32(back_hit.t, 5.0, STRICT_EPS));

        // Miss outside triangle
        assert!(ray_triangle_intersect(
            Ray::new(Vec3::new(2.0, 2.0, 5.0), Vec3::NEG_Z),
            v0, v1, v2, false
        )
        .is_none());

        // Disk & ring (rotation gizmo handle picking)
        let center = Vec3::ZERO;
        assert!(approx_eq_f32(
            ray_disk_intersect(Ray::new(Vec3::new(0.5, 0.0, 4.0), Vec3::NEG_Z), center, Vec3::Z, 1.0).unwrap(),
            4.0,
            STRICT_EPS
        ));
        assert!(ray_disk_intersect(Ray::new(Vec3::new(1.5, 0.0, 4.0), Vec3::NEG_Z), center, Vec3::Z, 1.0).is_none());

        assert!(ray_ring_intersect(Ray::new(Vec3::new(0.9, 0.0, 4.0), Vec3::NEG_Z), center, Vec3::Z, 0.8, 1.0).is_some());
        assert!(ray_ring_intersect(Ray::new(Vec3::new(0.2, 0.0, 4.0), Vec3::NEG_Z), center, Vec3::Z, 0.8, 1.0).is_none());
        assert!(ray_ring_intersect(Ray::new(Vec3::new(1.2, 0.0, 4.0), Vec3::NEG_Z), center, Vec3::Z, 0.8, 1.0).is_none());

        // Ray affine transform preserves hit distance in local vs world space.
        let xform = Mat4x4::recompose_trs(Vec3::new(5.0, 0.0, 0.0), Quat::from_rotation_y(0.5), Vec3::ONE);
        let xform_inv = xform.inverse().unwrap();
        let world_ray = front_ray.transform(&xform);
        assert!(world_ray.transform(&xform_inv).origin.approx_eq(front_ray.origin, EPS));
        assert!(world_ray.transform(&xform_inv).direction.approx_eq(front_ray.direction, EPS));
    }

    #[test]
    fn ray_aabb_all_six_face_normals() {
        let bmin = Vec3::splat(-1.0);
        let bmax = Vec3::splat(1.0);
        let cases = [
            (Ray::new(Vec3::new(-5.0, 0.0, 0.0), Vec3::X), Vec3::NEG_X),
            (Ray::new(Vec3::new(5.0, 0.0, 0.0), Vec3::NEG_X), Vec3::X),
            (Ray::new(Vec3::new(0.0, -5.0, 0.0), Vec3::Y), Vec3::NEG_Y),
            (Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y), Vec3::Y),
            (Ray::new(Vec3::new(0.0, 0.0, -5.0), Vec3::Z), Vec3::NEG_Z),
            (Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z), Vec3::Z),
        ];
        for (ray, expected_normal) in cases {
            let hit = ray_aabb_intersect_hit(ray, bmin, bmax).unwrap();
            assert!(!hit.inside);
            assert!(approx_eq_f32(hit.t, 4.0, STRICT_EPS));
            assert!(hit.normal.approx_eq(expected_normal, STRICT_EPS));
        }
    }

    #[test]
    fn ray_sphere_and_plane_degenerate_guards() {
        let r = Ray::new(Vec3::ZERO, Vec3::Z);
        assert_eq!(ray_sphere_intersect(r, Vec3::ZERO, -1.0), None);
        assert_eq!(ray_sphere_intersect(Ray::new(Vec3::ZERO, Vec3::ZERO), Vec3::ZERO, 1.0), None);
        assert_eq!(ray_plane_intersect(r, Vec3::ZERO, Vec3::ZERO), None);
        assert_eq!(ray_disk_intersect(r, Vec3::ZERO, Vec3::Z, -0.5), None);
        assert_eq!(ray_ring_intersect(r, Vec3::ZERO, Vec3::Z, 2.0, 1.0), None);
    }

    #[test]
    fn closest_points_on_rays_degenerate_and_intersecting() {
        // Intersecting rays at (1, 1, 0)
        let r1 = Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::X);
        let r2 = Ray::new(Vec3::new(1.0, 0.0, 0.0), Vec3::Y);
        let inter = closest_points_on_rays(r1, r2);
        assert!(!inter.is_parallel);
        assert!(approx_eq_f32(inter.distance, 0.0, STRICT_EPS));
        assert!(inter.point_a.approx_eq(Vec3::new(1.0, 1.0, 0.0), STRICT_EPS));
        assert!(inter.point_b.approx_eq(Vec3::new(1.0, 1.0, 0.0), STRICT_EPS));

        // Coincident rays
        let coin = closest_points_on_rays(r1, r1);
        assert!(coin.is_parallel);
        assert!(approx_eq_f32(coin.distance, 0.0, STRICT_EPS));

        // Degenerate zero-direction rays
        let deg1 = Ray::new(Vec3::new(1.0, 2.0, 3.0), Vec3::ZERO);
        let deg2 = Ray::new(Vec3::new(4.0, 6.0, 3.0), Vec3::ZERO);
        let d_res = closest_points_on_rays(deg1, deg2);
        assert!(d_res.is_parallel);
        assert!(approx_eq_f32(d_res.distance, 5.0, STRICT_EPS));

        // Segments clamped at both endpoints
        let seg_far = closest_points_on_segments(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
        );
        assert!(approx_eq_f32(seg_far.distance, 2.0, STRICT_EPS));
        assert!(seg_far.point_a.approx_eq(Vec3::new(1.0, 0.0, 0.0), STRICT_EPS));
        assert!(seg_far.point_b.approx_eq(Vec3::new(3.0, 0.0, 0.0), STRICT_EPS));
    }

    #[test]
    fn ortho_unproject_roundtrip() {
        let view = Mat4x4::look_at_rh(Vec3::new(0.0, 0.0, 20.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4x4::orthographic_rh(-10.0, 10.0, -5.0, 5.0, 0.1, 100.0);
        let vp = proj * view;
        let vp_inv = vp.inverse().unwrap();
        let vp_size = Vec2::new(1000.0, 500.0);

        for target in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(-6.0, 3.0, 2.0),
            Vec3::new(8.5, -2.5, -10.0),
        ] {
            let (screen, _z) = project_world_to_screen(target, Vec2::ZERO, vp_size, &vp).unwrap();
            let ray = unproject_screen_to_ray(screen, Vec2::ZERO, vp_size, &vp_inv).unwrap();
            // Orthographic rays must all point straight down -Z.
            assert!(ray.direction.approx_eq(Vec3::NEG_Z, EPS));
            assert!(ray.distance_to_point(target) < 1e-2);
        }
    }

    // -- Deterministic pseudo-random stress tests ----------------------------

    struct XorShift32(u32);

    impl XorShift32 {
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            x
        }

        fn next_f32(&mut self, min: f32, max: f32) -> f32 {
            let unit = (self.next_u32() as f32) / (u32::MAX as f32);
            min + (max - min) * unit
        }

        fn next_vec3(&mut self, min: f32, max: f32) -> Vec3 {
            Vec3::new(
                self.next_f32(min, max),
                self.next_f32(min, max),
                self.next_f32(min, max),
            )
        }

        fn next_unit_quat(&mut self) -> Quat {
            let axis = self.next_vec3(-1.0, 1.0).normalized().unwrap_or(Vec3::Y);
            let angle = self.next_f32(-PI, PI);
            Quat::from_axis_angle(axis, angle)
        }
    }

    #[test]
    fn stress_random_trs_inverse_and_euler_roundtrips() {
        let mut rng = XorShift32(0xC0FF_EE42);
        for i in 0..120 {
            let t = rng.next_vec3(-50.0, 50.0);
            let q = rng.next_unit_quat();
            let mut s = rng.next_vec3(0.25, 4.0);
            if i % 3 == 0 {
                s.x = -s.x;
            }
            if i % 5 == 0 {
                s.y = -s.y;
                s.z = -s.z;
            }

            // Quat <-> Mat4 roundtrip
            let qm = q.to_mat4();
            let q_back = Quat::from_mat4(&qm);
            assert!(q.approx_eq_rotation(q_back, 1e-3), "iter {i}");

            // TRS decompose <-> recompose roundtrip
            let m = Mat4x4::recompose_trs(t, q, s);
            let dec = m.decompose_trs().unwrap();
            let rebuilt = dec.to_mat4();
            assert!(m.approx_eq(&rebuilt, 1e-2), "iter {i}: {m:?} vs {rebuilt:?}");

            // Matrix inverse roundtrip (both general and affine fast path)
            let inv = m.inverse().unwrap();
            let inv_aff = m.inverse_affine().unwrap();
            assert!(inv.approx_eq(&inv_aff, 1e-2), "iter {i}");
            assert!((m * inv).approx_eq(&Mat4x4::IDENTITY, 1e-2), "iter {i}");
            assert!((inv * m).approx_eq(&Mat4x4::IDENTITY, 1e-2), "iter {i}");

            // Euler roundtrip for one rotating order per iteration
            let order = all_euler_orders()[i % 6];
            let euler = q.to_euler(order);
            let q_eul = Quat::from_euler(euler, order);
            assert!(q.approx_eq_rotation(q_eul, 1e-3), "iter {i} order={order:?}");
        }
    }

    #[test]
    fn stress_random_slerp_constant_speed() {
        let mut rng = XorShift32(0x1337_BEEF);
        for _ in 0..40 {
            let a = rng.next_unit_quat();
            let b = rng.next_unit_quat();
            let total = a.angle_between(b);
            let steps = 8usize;
            for k in 0..steps {
                let t0 = (k as f32) / (steps as f32);
                let t1 = ((k + 1) as f32) / (steps as f32);
                let q0 = a.slerp(b, t0);
                let q1 = a.slerp(b, t1);
                assert!(approx_eq_f32(q0.norm(), 1.0, 1e-4));
                let step_angle = q0.angle_between(q1);
                let expected = total / (steps as f32);
                assert!(
                    approx_eq_f32(step_angle, expected, 1e-2),
                    "total={total} step={step_angle} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn stress_random_project_unproject_rays() {
        let mut rng = XorShift32(0xFACE_B00C);
        let eye = Vec3::new(6.0, 5.0, 12.0);
        let view = Mat4x4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let proj = Mat4x4::perspective_gl(deg_to_rad(50.0), 16.0 / 9.0, 0.2, 200.0);
        let vp = proj * view;
        let vp_inv = vp.inverse().unwrap();
        let vp_pos = Vec2::new(32.0, 64.0);
        let vp_size = Vec2::new(1280.0, 720.0);

        for _ in 0..50 {
            let target = rng.next_vec3(-4.0, 4.0);
            let (screen, ndc_z) = project_world_to_screen(target, vp_pos, vp_size, &vp).unwrap();
            assert!(ndc_z >= -1.0 && ndc_z <= 1.0);
            let ray = unproject_screen_to_ray(screen, vp_pos, vp_size, &vp_inv).unwrap();
            assert!(approx_eq_f32(ray.direction.length(), 1.0, 1e-4));
            assert!(ray.distance_to_point(target) < 2e-2);
        }
    }
}
