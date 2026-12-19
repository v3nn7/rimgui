// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 Hue Wheel geometry (`ImGuiColorEditFlags_PickerHueWheel`).
//!
//! Covers the outer 6-arc linear-gradient hue ring, the inner rotated
//! equilateral saturation/value (SV) triangle, exact barycentric conversion,
//! closest-point clamping, hit-testing, cursor positions, and zero-allocation
//! [`DrawList`] rendering matching `imgui_widgets.cpp`.

use core::f32::consts::TAU;

use crate::draw::DrawList;
use crate::types::{
    DrawFlags, IM_COL32_A_MASK, IM_COL32_B_SHIFT, IM_COL32_G_SHIFT, IM_COL32_R_SHIFT, Rect, Vec2,
    im_col32,
};
use crate::widgets::hsv_to_rgb;

/// Default hue ring thickness as a fraction of picker square size (`sv_picker_size * 0.08f`).
pub const WHEEL_THICKNESS_RATIO: f32 = 0.08;

/// Default radial padding in pixels around the hue ring for hit-testing (`r_inner - 1 .. r_outer + 1`).
pub const DEFAULT_RING_HIT_PAD: f32 = 1.0;

/// Default edge padding in pixels around the SV triangle for hit-testing.
pub const DEFAULT_TRIANGLE_HIT_PAD: f32 = 0.0;

/// Default cursor radius as a fraction of wheel ring thickness (`wheel_thickness * 0.55f`).
pub const CURSOR_RADIUS_RATIO: f32 = 0.55;

/// Active/dragging cursor radius as a fraction of wheel ring thickness (`wheel_thickness * 0.65f`).
pub const CURSOR_ACTIVE_RADIUS_RATIO: f32 = 0.65;

/// `sin(60°) = √3 / 2`, matching Dear ImGui's `0.866025f` equilateral triangle constant.
const SQRT_3_OVER_2: f32 = 0.866_025_4;

/// Barycentric epsilon for inclusive edge/vertex containment under float rotation.
const BARYCENTRIC_EPS: f32 = 1e-6;

/// Degenerate area threshold for triangle math guards.
const DEGENERATE_EPS: f32 = 1e-12;

/// Small value threshold below which saturation is undefined (black corner).
const VALUE_EPS: f32 = 1e-6;

// ---------------------------------------------------------------------------
// Core geometry & color-wheel math helpers
// ---------------------------------------------------------------------------

/// Rotates a 2D vector by an angle given its precomputed `(cos, sin)` pair (`ImRotate`).
#[inline]
pub fn rotate_vec2(v: Vec2, cos_a: f32, sin_a: f32) -> Vec2 {
    Vec2::new(v.x * cos_a - v.y * sin_a, v.x * sin_a + v.y * cos_a)
}

/// Computes barycentric coordinates `(u, v, w)` of `p` with respect to triangle `(a, b, c)`
/// (`ImTriangleBarycentricCoords`).
///
/// The weights satisfy `p = u * a + v * b + w * c` and `u + v + w = 1`.
/// Returns `(1.0, 0.0, 0.0)` for degenerate (zero-area) triangles.
#[inline]
pub fn triangle_barycentric_coords(a: Vec2, b: Vec2, c: Vec2, p: Vec2) -> (f32, f32, f32) {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let denom = v0.x * v1.y - v1.x * v0.y;
    if denom.abs() <= DEGENERATE_EPS {
        return (1.0, 0.0, 0.0);
    }
    let inv_denom = 1.0 / denom;
    let v = (v2.x * v1.y - v1.x * v2.y) * inv_denom;
    let w = (v0.x * v2.y - v2.x * v0.y) * inv_denom;
    let u = 1.0 - v - w;
    (u, v, w)
}

/// Returns `true` if `p` lies inside or on the boundary of triangle `(a, b, c)`
/// (`ImTriangleContainsPoint`).
///
/// Winding-independent (accepts both CW and CCW triangles) and returns `false`
/// for degenerate zero-area triangles.
#[inline]
pub fn triangle_contains_point(a: Vec2, b: Vec2, c: Vec2, p: Vec2) -> bool {
    let v0 = b - a;
    let v1 = c - a;
    let denom = v0.x * v1.y - v1.x * v0.y;
    if denom.abs() <= DEGENERATE_EPS {
        return false;
    }
    let (u, v, w) = triangle_barycentric_coords(a, b, c, p);
    u >= -BARYCENTRIC_EPS && v >= -BARYCENTRIC_EPS && w >= -BARYCENTRIC_EPS
}

/// Returns the closest point on or inside triangle `(a, b, c)` to `p`
/// (`ImTriangleClosestPoint`, Christer Ericson §5.1.5).
pub fn triangle_closest_point(a: Vec2, b: Vec2, c: Vec2, p: Vec2) -> Vec2 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        return if denom > 0.0 {
            a + ab * (d1 / denom)
        } else {
            a
        };
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        return if denom > 0.0 {
            a + ac * (d2 / denom)
        } else {
            a
        };
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let d43 = d4 - d3;
        let denom = d43 + (d5 - d6);
        return if denom > 0.0 {
            b + (c - b) * (d43 / denom)
        } else {
            b
        };
    }

    let denom = va + vb + vc;
    if denom.abs() <= DEGENERATE_EPS {
        return a;
    }
    let inv_denom = 1.0 / denom;
    let v = vb * inv_denom;
    let w = vc * inv_denom;
    a + ab * v + ac * w
}

/// Converts HSV saturation/value `(s, v)` in `[0, 1]` to exact barycentric weights
/// `(u_hue, v_white, w_black)` for a `(PureHue, White, Black)` triangle.
///
/// Linear vertex interpolation with these weights matches `hsv_to_rgb` exactly:
/// `RGB = (s * v) * PureHue + ((1 - s) * v) * White + (1 - v) * Black`.
#[inline]
pub fn sv_to_barycentric(s: f32, v: f32) -> (f32, f32, f32) {
    let s = s.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let u_hue = s * v;
    let v_white = (1.0 - s) * v;
    let w_black = 1.0 - v;
    (u_hue, v_white, w_black)
}

/// Converts barycentric weights `(u_hue, v_white, w_black)` on a
/// `(PureHue, White, Black)` triangle to clamped `(saturation, value)` in `[0, 1]`.
///
/// Negative components are clamped to `0` and the weights are renormalized before
/// computing `v = u_hue + v_white` and `s = u_hue / v` (with `s = 0` when `v <= 1e-6`).
#[inline]
pub fn barycentric_to_sv(u_hue: f32, v_white: f32, w_black: f32) -> (f32, f32) {
    let u = u_hue.max(0.0);
    let v = v_white.max(0.0);
    let w = w_black.max(0.0);
    let sum = u + v + w;
    if sum <= DEGENERATE_EPS {
        return (0.0, 0.0);
    }
    let inv = 1.0 / sum;
    let u = u * inv;
    let v = v * inv;
    let val = (u + v).clamp(0.0, 1.0);
    let sat = if val > VALUE_EPS {
        (u / val).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (sat, val)
}

/// Applies a linear RGB gradient over `draw_list.vtx_buffer[vert_start_idx..vert_end_idx]`
/// while preserving each vertex's existing alpha channel
/// (`ImGui::ShadeVertsLinearColorGradientKeepAlpha`).
pub fn shade_verts_linear_color_gradient_keep_alpha(
    draw_list: &mut DrawList,
    vert_start_idx: usize,
    vert_end_idx: usize,
    gradient_p0: Vec2,
    gradient_p1: Vec2,
    col0: u32,
    col1: u32,
) {
    let gradient_extent = gradient_p1 - gradient_p0;
    let len_sq = gradient_extent.length_sqr();
    if len_sq <= 0.0 {
        return;
    }
    let inv_len_sq = 1.0 / len_sq;

    let col0_r = (col0 >> IM_COL32_R_SHIFT) & 0xFF;
    let col0_g = (col0 >> IM_COL32_G_SHIFT) & 0xFF;
    let col0_b = (col0 >> IM_COL32_B_SHIFT) & 0xFF;
    let delta_r = ((col1 >> IM_COL32_R_SHIFT) & 0xFF) as i32 - col0_r as i32;
    let delta_g = ((col1 >> IM_COL32_G_SHIFT) & 0xFF) as i32 - col0_g as i32;
    let delta_b = ((col1 >> IM_COL32_B_SHIFT) & 0xFF) as i32 - col0_b as i32;

    let end = vert_end_idx.min(draw_list.vtx_buffer.len());
    let start = vert_start_idx.min(end);
    for vert in &mut draw_list.vtx_buffer[start..end] {
        let d = (vert.pos[0] - gradient_p0.x) * gradient_extent.x
            + (vert.pos[1] - gradient_p0.y) * gradient_extent.y;
        let t = (d * inv_len_sq).clamp(0.0, 1.0);
        let r = (col0_r as i32 + (delta_r as f32 * t) as i32).clamp(0, 255) as u32;
        let g = (col0_g as i32 + (delta_g as f32 * t) as i32).clamp(0, 255) as u32;
        let b = (col0_b as i32 + (delta_b as f32 * t) as i32).clamp(0, 255) as u32;
        vert.col = (r << IM_COL32_R_SHIFT)
            | (g << IM_COL32_G_SHIFT)
            | (b << IM_COL32_B_SHIFT)
            | (vert.col & IM_COL32_A_MASK);
    }
}

#[inline]
fn f32_to_u8_sat(f: f32) -> u8 {
    (f.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn hsv_to_col32(h: f32, s: f32, v: f32, alpha: u8) -> u32 {
    let (r, g, b) = hsv_to_rgb(h, s, v);
    im_col32(f32_to_u8_sat(r), f32_to_u8_sat(g), f32_to_u8_sat(b), alpha)
}

// ---------------------------------------------------------------------------
// SvTriangle
// ---------------------------------------------------------------------------

/// Inner rotated equilateral SV triangle vertices matching Dear ImGui's
/// `triangle_pa` (hue), `triangle_pb` (white), and `triangle_pc` (black).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvTriangle {
    /// Pure hue vertex (`S = 1, V = 1`), Dear ImGui `triangle_pa`.
    pub hue: Vec2,
    /// White vertex (`S = 0, V = 1`), Dear ImGui `triangle_pb`.
    pub white: Vec2,
    /// Black vertex (`V = 0`), Dear ImGui `triangle_pc`.
    pub black: Vec2,
}

impl SvTriangle {
    /// Computes barycentric coordinates `(u_hue, v_white, w_black)` of `p`.
    #[inline]
    pub fn barycentric_coords(&self, p: Vec2) -> (f32, f32, f32) {
        triangle_barycentric_coords(self.hue, self.white, self.black, p)
    }

    /// Returns `true` if `p` lies inside or on the boundary of this triangle.
    #[inline]
    pub fn contains_point(&self, p: Vec2) -> bool {
        triangle_contains_point(self.hue, self.white, self.black, p)
    }

    /// Returns `true` if `p` lies inside the triangle or within `pad` pixels of its boundary.
    ///
    /// Non-positive `pad` falls back to exact [`Self::contains_point`].
    #[inline]
    pub fn contains_point_ex(&self, p: Vec2, pad: f32) -> bool {
        if self.contains_point(p) {
            return true;
        }
        if pad > 0.0 {
            let closest = self.closest_point(p);
            (closest - p).length_sqr() <= pad * pad
        } else {
            false
        }
    }

    /// Clamps `p` to the closest point on or inside this triangle.
    #[inline]
    pub fn closest_point(&self, p: Vec2) -> Vec2 {
        triangle_closest_point(self.hue, self.white, self.black, p)
    }

    /// Maps saturation and value `(s, v)` in `[0, 1]` to a screen-space cursor position.
    #[inline]
    pub fn sv_to_pos(&self, s: f32, v: f32) -> Vec2 {
        let (u, w_white, w_black) = sv_to_barycentric(s, v);
        self.hue * u + self.white * w_white + self.black * w_black
    }

    /// Projects `p` onto the triangle and converts its barycentric coordinates to `(s, v)`.
    #[inline]
    pub fn pos_to_sv(&self, p: Vec2) -> (f32, f32) {
        let clamped = self.closest_point(p);
        let (u, v_white, w_black) = self.barycentric_coords(clamped);
        barycentric_to_sv(u, v_white, w_black)
    }

    /// Same as [`Self::pos_to_sv`], but preserves `prev_s` when `v <= 1e-6` (black corner).
    #[inline]
    pub fn pos_to_sv_preserving_sat(&self, p: Vec2, prev_s: f32) -> (f32, f32) {
        let (s, v) = self.pos_to_sv(p);
        if v <= VALUE_EPS {
            (prev_s.clamp(0.0, 1.0), v)
        } else {
            (s, v)
        }
    }

    /// Returns the unsigned area of the triangle in square pixels.
    #[inline]
    pub fn area(&self) -> f32 {
        let v0 = self.white - self.hue;
        let v1 = self.black - self.hue;
        0.5 * (v0.x * v1.y - v1.x * v0.y).abs()
    }

    /// Returns `true` when `(hue, black, white)` is wound clockwise in screen space (+Y down).
    #[inline]
    pub fn is_clockwise(&self) -> bool {
        let v0 = self.black - self.hue;
        let v1 = self.white - self.hue;
        (v0.x * v1.y - v1.x * v0.y) > 0.0
    }
}

// ---------------------------------------------------------------------------
// ColorWheelHit & ColorWheelGeometry
// ---------------------------------------------------------------------------

/// Result of hit-testing a pointer position against a hue wheel.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ColorWheelHit {
    None,
    HueRing,
    SvTriangle,
}

/// Geometry, hit-testing, cursor math, and rendering for Dear ImGui's Hue Wheel picker.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColorWheelGeometry {
    pub center: Vec2,
    pub outer_radius: f32,
    pub inner_radius: f32,
    pub thickness: f32,
    pub triangle_radius: f32,
}

impl ColorWheelGeometry {
    /// Builds default Dear ImGui hue wheel geometry inside the square
    /// `[picker_pos, picker_pos + (picker_size, picker_size)]`.
    #[inline]
    pub fn new(picker_pos: Vec2, picker_size: f32) -> Self {
        let size = picker_size.max(0.0);
        let outer_radius = size * 0.5;
        let center = Vec2::new(picker_pos.x + outer_radius, picker_pos.y + outer_radius);
        Self::from_center_radius(center, outer_radius)
    }

    /// Builds default Dear ImGui hue wheel geometry centered at `center` with `outer_radius`.
    #[inline]
    pub fn from_center_radius(center: Vec2, outer_radius: f32) -> Self {
        let outer = outer_radius.max(0.0);
        let thickness = outer * 2.0 * WHEEL_THICKNESS_RATIO;
        let inner = (outer - thickness).max(0.0);
        Self {
            center,
            outer_radius: outer,
            inner_radius: inner,
            thickness,
            triangle_radius: inner,
        }
    }

    /// Builds hue wheel geometry with explicit ring thickness and inner triangle radius.
    #[inline]
    pub fn new_ex(
        center: Vec2,
        outer_radius: f32,
        thickness: f32,
        triangle_radius: f32,
    ) -> Self {
        let outer = outer_radius.max(0.0);
        let thick = thickness.clamp(0.0, outer);
        let inner = outer - thick;
        let tri_r = triangle_radius.clamp(0.0, inner);
        Self {
            center,
            outer_radius: outer,
            inner_radius: inner,
            thickness: thick,
            triangle_radius: tri_r,
        }
    }

    /// Returns the axis-aligned bounding square containing the outer hue ring.
    #[inline]
    pub fn bounds(&self) -> Rect {
        let half = Vec2::splat(self.outer_radius);
        Rect::new(self.center - half, self.center + half)
    }

    /// Returns the centerline radius of the hue ring (`(inner_radius + outer_radius) * 0.5`).
    #[inline]
    pub fn mid_radius(&self) -> f32 {
        (self.inner_radius + self.outer_radius) * 0.5
    }

    /// Converts hue in `[0, 1]` to radians in `[0, TAU]`.
    #[inline]
    pub fn hue_to_angle(hue: f32) -> f32 {
        hue * TAU
    }

    /// Converts an angle in radians to normalized hue in `[0.0, 1.0)`.
    #[inline]
    pub fn angle_to_hue(angle_rad: f32) -> f32 {
        let mut h = angle_rad / TAU;
        h = h.rem_euclid(1.0);
        // Guard against floating-point edge where tiny negative values wrap to 1.0.
        if h >= 1.0 || h < 0.0 || !h.is_finite() {
            0.0
        } else {
            h
        }
    }

    /// Computes the normalized hue in `[0.0, 1.0)` for `pos` relative to the wheel center.
    #[inline]
    pub fn pos_to_hue(&self, pos: Vec2) -> f32 {
        let off = pos - self.center;
        Self::angle_to_hue(off.y.atan2(off.x))
    }

    /// Computes the rotated inner equilateral SV triangle for the given `hue`.
    #[inline]
    pub fn sv_triangle(&self, hue: f32) -> SvTriangle {
        let angle = Self::hue_to_angle(hue);
        let (sin_a, cos_a) = angle.sin_cos();
        let r = self.triangle_radius;
        let pa = rotate_vec2(Vec2::new(r, 0.0), cos_a, sin_a);
        let pb = rotate_vec2(Vec2::new(r * -0.5, r * -SQRT_3_OVER_2), cos_a, sin_a);
        let pc = rotate_vec2(Vec2::new(r * -0.5, r * SQRT_3_OVER_2), cos_a, sin_a);
        SvTriangle {
            hue: self.center + pa,
            white: self.center + pb,
            black: self.center + pc,
        }
    }

    /// Computes the hue cursor center position on the ring midline.
    #[inline]
    pub fn hue_cursor_pos(&self, hue: f32) -> Vec2 {
        let (sin_a, cos_a) = Self::hue_to_angle(hue).sin_cos();
        self.center + Vec2::new(cos_a, sin_a) * self.mid_radius()
    }

    /// Computes the radial `(inner, outer)` endpoints across the hue ring for `hue`.
    #[inline]
    pub fn hue_cursor_segment(&self, hue: f32) -> (Vec2, Vec2) {
        let (sin_a, cos_a) = Self::hue_to_angle(hue).sin_cos();
        let dir = Vec2::new(cos_a, sin_a);
        (
            self.center + dir * self.inner_radius,
            self.center + dir * self.outer_radius,
        )
    }

    /// Returns the Dear ImGui hue cursor circle radius.
    #[inline]
    pub fn hue_cursor_radius(&self, active: bool) -> f32 {
        let ratio = if active {
            CURSOR_ACTIVE_RADIUS_RATIO
        } else {
            CURSOR_RADIUS_RATIO
        };
        self.thickness * ratio
    }

    /// Computes the SV cursor position inside the rotated triangle for `(hue, s, v)`.
    #[inline]
    pub fn sv_cursor_pos(&self, hue: f32, s: f32, v: f32) -> Vec2 {
        self.sv_triangle(hue).sv_to_pos(s, v)
    }

    /// Returns the Dear ImGui SV cursor circle radius.
    #[inline]
    pub fn sv_cursor_radius(&self, active: bool) -> f32 {
        let ratio = if active {
            CURSOR_ACTIVE_RADIUS_RATIO
        } else {
            CURSOR_RADIUS_RATIO
        };
        self.thickness * ratio
    }

    /// Returns `true` if `pos` falls inside the hue ring with default 1px radial padding.
    #[inline]
    pub fn is_in_hue_ring(&self, pos: Vec2) -> bool {
        self.is_in_hue_ring_ex(pos, DEFAULT_RING_HIT_PAD)
    }

    /// Returns `true` if `pos` falls inside `[inner_radius - pad, outer_radius + pad]`.
    #[inline]
    pub fn is_in_hue_ring_ex(&self, pos: Vec2, pad: f32) -> bool {
        let r_sq = (pos - self.center).length_sqr();
        let r_min = (self.inner_radius - pad).max(0.0);
        let r_max = (self.outer_radius + pad).max(0.0);
        r_sq >= r_min * r_min && r_sq <= r_max * r_max
    }

    /// Hit-tests `pos` against the hue ring (with 1px padding) and rotated SV triangle.
    ///
    /// Checks the hue ring first so points on the shared triangle vertices at
    /// `inner_radius` prioritize grabbing the ring, matching Dear ImGui.
    #[inline]
    pub fn hit_test(&self, pos: Vec2, hue: f32) -> ColorWheelHit {
        self.hit_test_ex(pos, hue, DEFAULT_RING_HIT_PAD, DEFAULT_TRIANGLE_HIT_PAD)
    }

    /// Hit-tests `pos` with explicit radial ring padding and triangle edge padding.
    #[inline]
    pub fn hit_test_ex(
        &self,
        pos: Vec2,
        hue: f32,
        ring_pad: f32,
        triangle_pad: f32,
    ) -> ColorWheelHit {
        if self.outer_radius <= 0.0 {
            return ColorWheelHit::None;
        }
        if self.is_in_hue_ring_ex(pos, ring_pad) {
            return ColorWheelHit::HueRing;
        }
        if self.sv_triangle(hue).contains_point_ex(pos, triangle_pad) {
            return ColorWheelHit::SvTriangle;
        }
        ColorWheelHit::None
    }

    // -----------------------------------------------------------------------
    // Rendering (zero heap allocations after DrawList warmup)
    // -----------------------------------------------------------------------

    /// Renders the full hue wheel (outer hue ring, inner SV triangle, and both cursors)
    /// using Dear ImGui default styling.
    pub fn render(&self, draw_list: &mut DrawList, hue: f32, s: f32, v: f32, alpha: u8) {
        let border_col = im_col32(128, 128, 128, alpha);
        self.render_ex(
            draw_list,
            hue,
            s,
            v,
            alpha,
            ColorWheelHit::None,
            border_col,
        );
    }

    /// Renders the full hue wheel with explicit active-cursor highlight and triangle border color.
    #[allow(clippy::too_many_arguments)]
    pub fn render_ex(
        &self,
        draw_list: &mut DrawList,
        hue: f32,
        s: f32,
        v: f32,
        alpha: u8,
        active_hit: ColorWheelHit,
        border_col: u32,
    ) {
        if alpha == 0 || self.outer_radius < 0.5 {
            return;
        }
        self.render_hue_ring(draw_list, alpha);
        self.render_sv_triangle_ex(draw_list, hue, alpha, border_col);
        self.render_cursors(draw_list, hue, s, v, alpha, active_hit);
    }

    /// Renders the 6-segment linear-gradient outer hue ring using automatic tessellation.
    pub fn render_hue_ring(&self, draw_list: &mut DrawList, alpha: u8) {
        let segments_per_arc = ((self.outer_radius / 12.0) as usize).max(4);
        self.render_hue_ring_ex(draw_list, alpha, segments_per_arc);
    }

    /// Renders the 6-segment linear-gradient outer hue ring with explicit arc segment count.
    pub fn render_hue_ring_ex(
        &self,
        draw_list: &mut DrawList,
        alpha: u8,
        segments_per_arc: usize,
    ) {
        if alpha == 0 || self.outer_radius < 0.5 || self.thickness <= 0.0 {
            return;
        }

        let col_white = im_col32(255, 255, 255, alpha);
        let col_hues = [
            im_col32(255, 0, 0, alpha),
            im_col32(255, 255, 0, alpha),
            im_col32(0, 255, 0, alpha),
            im_col32(0, 255, 255, alpha),
            im_col32(0, 0, 255, alpha),
            im_col32(255, 0, 255, alpha),
            im_col32(255, 0, 0, alpha),
        ];

        // Half a pixel arc overlap hides seams between adjacent stroked arcs.
        let aeps = 0.5 / self.outer_radius;
        let mid_r = self.mid_radius();
        let segs = segments_per_arc.max(1);

        for n in 0..6 {
            let a0 = (n as f32 / 6.0) * TAU - aeps;
            let a1 = ((n + 1) as f32 / 6.0) * TAU + aeps;
            let vert_start_idx = draw_list.vtx_buffer.len();
            draw_list.path_clear();
            draw_list.path_arc_to(self.center, mid_r, a0, a1, segs);
            draw_list.path_stroke(col_white, DrawFlags::NONE, self.thickness);
            let vert_end_idx = draw_list.vtx_buffer.len();

            let (sin0, cos0) = a0.sin_cos();
            let (sin1, cos1) = a1.sin_cos();
            let gradient_p0 = Vec2::new(
                self.center.x + cos0 * self.inner_radius,
                self.center.y + sin0 * self.inner_radius,
            );
            let gradient_p1 = Vec2::new(
                self.center.x + cos1 * self.inner_radius,
                self.center.y + sin1 * self.inner_radius,
            );
            shade_verts_linear_color_gradient_keep_alpha(
                draw_list,
                vert_start_idx,
                vert_end_idx,
                gradient_p0,
                gradient_p1,
                col_hues[n],
                col_hues[n + 1],
            );
        }
    }

    /// Renders the rotated SV triangle with Dear ImGui's default mid-grey outline.
    pub fn render_sv_triangle(&self, draw_list: &mut DrawList, hue: f32, alpha: u8) {
        self.render_sv_triangle_ex(draw_list, hue, alpha, im_col32(128, 128, 128, alpha));
    }

    /// Renders the rotated SV triangle using exact barycentric vertex colors and `border_col`.
    ///
    /// Pass `border_col = 0` to omit the outline.
    pub fn render_sv_triangle_ex(
        &self,
        draw_list: &mut DrawList,
        hue: f32,
        alpha: u8,
        border_col: u32,
    ) {
        if alpha == 0 || self.triangle_radius < 0.5 {
            return;
        }

        let tri = self.sv_triangle(hue);
        let col_hue = hsv_to_col32(hue, 1.0, 1.0, alpha);
        let col_white = im_col32(255, 255, 255, alpha);
        let col_black = im_col32(0, 0, 0, alpha);

        // Emit vertices in clockwise order (hue -> black -> white) in screen space (+Y down).
        let vtx_offset = draw_list.cmd_buffer.last().map_or(0, |c| c.vtx_offset);
        let base_idx = draw_list.vtx_buffer.len() as u32 - vtx_offset;
        let uv = draw_list.tex_uv_white_pixel;
        draw_list.prim_reserve(3, 3);
        draw_list.prim_write_idx(base_idx);
        draw_list.prim_write_idx(base_idx + 1);
        draw_list.prim_write_idx(base_idx + 2);
        draw_list.prim_write_vtx(tri.hue, uv, col_hue);
        draw_list.prim_write_vtx(tri.black, uv, col_black);
        draw_list.prim_write_vtx(tri.white, uv, col_white);

        if (border_col & IM_COL32_A_MASK) != 0 {
            draw_list.add_triangle(tri.hue, tri.black, tri.white, border_col, 1.0);
        }
    }

    /// Renders both the hue ring cursor and the SV triangle cursor circles.
    pub fn render_cursors(
        &self,
        draw_list: &mut DrawList,
        hue: f32,
        s: f32,
        v: f32,
        alpha: u8,
        active_hit: ColorWheelHit,
    ) {
        if alpha == 0 || self.thickness <= 0.0 {
            return;
        }

        let col_white = im_col32(255, 255, 255, alpha);
        let col_midgrey = im_col32(128, 128, 128, alpha);

        // Hue ring selection cursor
        let hue_pos = self.hue_cursor_pos(hue);
        let hue_rad = self.hue_cursor_radius(active_hit == ColorWheelHit::HueRing);
        let hue_col = hsv_to_col32(hue, 1.0, 1.0, alpha);
        draw_list.add_circle_filled_ex(hue_pos, hue_rad, hue_col, 12);
        draw_list.add_circle_ex(hue_pos, hue_rad + 1.0, col_midgrey, 12, 1.0);
        draw_list.add_circle_ex(hue_pos, hue_rad, col_white, 12, 1.0);

        // SV triangle selection cursor
        let sv_pos = self.sv_cursor_pos(hue, s, v);
        let sv_rad = self.sv_cursor_radius(active_hit == ColorWheelHit::SvTriangle);
        let sv_col = hsv_to_col32(hue, s, v, alpha);
        draw_list.add_circle_filled_ex(sv_pos, sv_rad, sv_col, 12);
        draw_list.add_circle_ex(sv_pos, sv_rad + 1.0, col_midgrey, 12, 1.0);
        draw_list.add_circle_ex(sv_pos, sv_rad, col_white, 12, 1.0);
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::im_col32_a;

    fn approx_eq(a: f32, b: f32, eps: f32) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} ≈ {b} (diff {}, eps {eps})",
            (a - b).abs()
        );
    }

    fn approx_vec2(a: Vec2, b: Vec2, eps: f32) {
        approx_eq(a.x, b.x, eps);
        approx_eq(a.y, b.y, eps);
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
    fn default_geometry_matches_imgui_ratios() {
        let g = ColorWheelGeometry::new(Vec2::new(10.0, 20.0), 200.0);
        approx_vec2(g.center, Vec2::new(110.0, 120.0), 1e-5);
        approx_eq(g.outer_radius, 100.0, 1e-5);
        approx_eq(g.thickness, 16.0, 1e-5);
        approx_eq(g.inner_radius, 84.0, 1e-5);
        approx_eq(g.triangle_radius, 84.0, 1e-5);
        approx_eq(g.mid_radius(), 92.0, 1e-5);
        assert_eq!(g.bounds(), Rect::from_coords(10.0, 20.0, 210.0, 220.0));
    }

    #[test]
    fn sv_triangle_is_equilateral_and_clockwise() {
        let g = ColorWheelGeometry::from_center_radius(Vec2::new(150.0, 150.0), 100.0);
        for step in 0..12 {
            let hue = step as f32 / 12.0;
            let tri = g.sv_triangle(hue);
            assert!(tri.is_clockwise());
            let d_hw = (tri.hue - tri.white).length();
            let d_wb = (tri.white - tri.black).length();
            let d_bh = (tri.black - tri.hue).length();
            approx_eq(d_hw, d_wb, 1e-3);
            approx_eq(d_wb, d_bh, 1e-3);
            approx_eq((tri.hue - g.center).length(), g.triangle_radius, 1e-3);
            approx_eq((tri.white - g.center).length(), g.triangle_radius, 1e-3);
            approx_eq((tri.black - g.center).length(), g.triangle_radius, 1e-3);
        }
    }

    #[test]
    fn barycentric_and_sv_round_trip() {
        let g = ColorWheelGeometry::from_center_radius(Vec2::new(50.0, 60.0), 120.0);
        let tri = g.sv_triangle(0.37);

        // Vertices map exactly.
        approx_vec2(tri.sv_to_pos(1.0, 1.0), tri.hue, 1e-4);
        approx_vec2(tri.sv_to_pos(0.0, 1.0), tri.white, 1e-4);
        approx_vec2(tri.sv_to_pos(0.0, 0.0), tri.black, 1e-4);
        approx_vec2(tri.sv_to_pos(1.0, 0.0), tri.black, 1e-4);

        let samples = [
            (0.0, 1.0),
            (1.0, 1.0),
            (0.5, 1.0),
            (1.0, 0.5),
            (0.0, 0.5),
            (0.25, 0.75),
            (0.8, 0.3),
            (0.5, 0.666_666_7),
        ];
        for (s, v) in samples {
            let p = tri.sv_to_pos(s, v);
            assert!(tri.contains_point(p), "point for ({s}, {v}) not inside");
            let (s2, v2) = tri.pos_to_sv(p);
            approx_eq(s2, s, 1e-4);
            approx_eq(v2, v, 1e-4);
        }

        // Exact vertex RGB equivalence check.
        let (hr, hg, hb) = hsv_to_rgb(0.37, 1.0, 1.0);
        let (s, v) = (0.63_f32, 0.41_f32);
        let (r, gg, b) = hsv_to_rgb(0.37, s, v);
        let (u, w_white, _w_black) = sv_to_barycentric(s, v);
        approx_eq(u * hr + w_white, r, 1e-5);
        approx_eq(u * hg + w_white, gg, 1e-5);
        approx_eq(u * hb + w_white, b, 1e-5);
    }

    #[test]
    fn triangle_closest_point_clamps_outside_regions() {
        let a = Vec2::new(100.0, 0.0);
        let b = Vec2::new(-50.0, -86.602_54);
        let c = Vec2::new(-50.0, 86.602_54);

        // Vertex regions
        approx_vec2(triangle_closest_point(a, b, c, Vec2::new(200.0, 0.0)), a, 1e-4);
        approx_vec2(triangle_closest_point(a, b, c, Vec2::new(-120.0, -150.0)), b, 1e-4);
        approx_vec2(triangle_closest_point(a, b, c, Vec2::new(-120.0, 150.0)), c, 1e-4);

        // Edge region BC (vertical line x = -50)
        approx_vec2(
            triangle_closest_point(a, b, c, Vec2::new(-100.0, 10.0)),
            Vec2::new(-50.0, 10.0),
            1e-4,
        );

        // Interior point returns itself
        let interior = Vec2::new(0.0, 5.0);
        approx_vec2(triangle_closest_point(a, b, c, interior), interior, 1e-4);
    }

    #[test]
    fn barycentric_sv_edge_cases_and_sat_preservation() {
        assert_eq!(barycentric_to_sv(0.0, 0.0, 0.0), (0.0, 0.0));
        assert_eq!(barycentric_to_sv(0.0, 0.0, 1.0), (0.0, 0.0));
        let (s, v) = barycentric_to_sv(-0.2, 0.5, 0.5);
        approx_eq(s, 0.0, 1e-5);
        approx_eq(v, 0.5, 1e-5);

        let g = ColorWheelGeometry::from_center_radius(Vec2::ZERO, 100.0);
        let tri = g.sv_triangle(0.0);
        let (ps, pv) = tri.pos_to_sv_preserving_sat(tri.black * 2.0, 0.77);
        approx_eq(ps, 0.77, 1e-5);
        approx_eq(pv, 0.0, 1e-5);
    }

    #[test]
    fn hue_angle_and_cursor_round_trip() {
        let g = ColorWheelGeometry::from_center_radius(Vec2::new(20.0, 30.0), 80.0);
        for i in 0..12 {
            let h = i as f32 / 12.0;
            let pos = g.hue_cursor_pos(h);
            approx_eq((pos - g.center).length(), g.mid_radius(), 1e-4);
            let h2 = g.pos_to_hue(pos);
            let diff = (h2 - h).abs().min((h2 - h + 1.0).abs()).min((h2 - h - 1.0).abs());
            assert!(diff < 1e-4, "hue mismatch: {h} vs {h2}");

            let (p_in, p_out) = g.hue_cursor_segment(h);
            approx_eq((p_in - g.center).length(), g.inner_radius, 1e-4);
            approx_eq((p_out - g.center).length(), g.outer_radius, 1e-4);
        }
        // Negative angle wraps into [0, 1).
        approx_eq(ColorWheelGeometry::angle_to_hue(-TAU * 0.25), 0.75, 1e-5);
        // Exact center produces a finite hue in [0, 1).
        let center_h = g.pos_to_hue(g.center);
        assert!((0.0..1.0).contains(&center_h));
    }

    #[test]
    fn hit_testing_prioritizes_ring_then_triangle() {
        let g = ColorWheelGeometry::from_center_radius(Vec2::new(100.0, 100.0), 100.0);
        let hue = 0.0;
        let tri = g.sv_triangle(hue);

        // Midpoint of hue ring
        assert_eq!(g.hit_test(g.hue_cursor_pos(hue), hue), ColorWheelHit::HueRing);
        // Right on the shared hue vertex prioritizes the hue ring (matches Dear ImGui)
        assert_eq!(g.hit_test(tri.hue, hue), ColorWheelHit::HueRing);
        // Center lies strictly inside the SV triangle
        assert_eq!(g.hit_test(g.center, hue), ColorWheelHit::SvTriangle);
        // Outside outer radius
        assert_eq!(g.hit_test(Vec2::new(250.0, 100.0), hue), ColorWheelHit::None);
        // Inside inner hole but outside the triangle (e.g. near +45° where triangle chord is closer)
        let gap = g.center
            + Vec2::new(
                core::f32::consts::FRAC_1_SQRT_2,
                core::f32::consts::FRAC_1_SQRT_2,
            ) * (g.inner_radius * 0.75);
        assert_eq!(g.hit_test(gap, hue), ColorWheelHit::None);
        // Zero-radius wheel hits nothing
        let empty = ColorWheelGeometry::new(Vec2::ZERO, 0.0);
        assert_eq!(empty.hit_test(Vec2::ZERO, 0.0), ColorWheelHit::None);
    }

    #[test]
    fn render_emits_valid_geometry_and_preserves_alpha() {
        let mut list = DrawList::new();
        let g = ColorWheelGeometry::new(Vec2::new(16.0, 16.0), 180.0);
        g.render(&mut list, 0.25, 0.7, 0.9, 200);
        assert!(!list.vtx_buffer.is_empty());
        assert!(!list.idx_buffer.is_empty());
        assert_indices_valid(&list);

        // Fully transparent renders nothing.
        let mut empty = DrawList::new();
        g.render(&mut empty, 0.25, 0.7, 0.9, 0);
        assert!(empty.vtx_buffer.is_empty());
        assert!(empty.idx_buffer.is_empty());

        // Check SV triangle vertex gradient colors preserve alpha 200.
        let mut tri_list = DrawList::new();
        g.render_sv_triangle_ex(&mut tri_list, 0.0, 200, 0);
        assert_eq!(tri_list.vtx_buffer.len(), 3);
        assert_eq!(tri_list.idx_buffer.len(), 3);
        assert_eq!(im_col32_a(tri_list.vtx_buffer[0].col), 200);
        assert_eq!(tri_list.vtx_buffer[0].col, im_col32(255, 0, 0, 200));
        assert_eq!(tri_list.vtx_buffer[1].col, im_col32(0, 0, 0, 200));
        assert_eq!(tri_list.vtx_buffer[2].col, im_col32(255, 255, 255, 200));
        assert_indices_valid(&tri_list);
    }

    #[test]
    fn shade_gradient_keeps_alpha() {
        let mut list = DrawList::new();
        list.add_rect_filled(Vec2::new(0.0, 0.0), Vec2::new(100.0, 10.0), im_col32(255, 255, 255, 123));
        shade_verts_linear_color_gradient_keep_alpha(
            &mut list,
            0,
            4,
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            im_col32(0, 0, 0, 255),
            im_col32(255, 100, 200, 255),
        );
        assert_eq!(list.vtx_buffer[0].col, im_col32(0, 0, 0, 123));
        assert_eq!(list.vtx_buffer[1].col, im_col32(255, 100, 200, 123));
        assert_eq!(list.vtx_buffer[2].col, im_col32(255, 100, 200, 123));
        assert_eq!(list.vtx_buffer[3].col, im_col32(0, 0, 0, 123));
    }

    #[test]
    fn degenerate_triangle_guards() {
        let a = Vec2::new(1.0, 1.0);
        let b = Vec2::new(2.0, 2.0);
        let c = Vec2::new(3.0, 3.0);
        assert!(!triangle_contains_point(a, b, c, Vec2::new(2.0, 2.0)));
        assert_eq!(triangle_barycentric_coords(a, b, c, Vec2::new(2.0, 2.0)), (1.0, 0.0, 0.0));
        let cp = triangle_closest_point(a, b, c, Vec2::new(0.0, 0.0));
        assert!(cp.x.is_finite() && cp.y.is_finite());
    }
}
