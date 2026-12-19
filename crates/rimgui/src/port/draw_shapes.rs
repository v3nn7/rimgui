// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use crate::draw::DrawList;
use crate::types::{DrawFlags, IM_COL32_A_MASK, IM_COL32_WHITE, Vec2};

/// Maximum automatic segment count matching `DrawList` in `crate::draw`
/// (`IM_DRAWLIST_CIRCLE_AUTO_SEGMENT_MAX`).
const MAX_AUTO_SEGMENTS: usize = 512;

/// Matches Dear ImGui's `FixRectCornerFlags`.
#[inline]
fn fix_rect_corner_flags(flags: DrawFlags) -> DrawFlags {
    if (flags & DrawFlags::ROUND_CORNERS_MASK).is_empty() {
        flags | DrawFlags::ROUND_CORNERS_ALL
    } else {
        flags
    }
}

/// Mirrors `calc_circle_auto_segment_count` in `crate::draw` (max error ~1.6px).
#[inline]
fn calc_ellipse_auto_segment_count(radius: f32) -> usize {
    const MAX_ERROR: f32 = 1.60;
    if radius <= 0.0 || radius.is_nan() {
        return 3;
    }
    let arg = (1.0 - MAX_ERROR / radius).clamp(-1.0, 1.0);
    let n = ((core::f32::consts::PI / arg.acos()).ceil() as usize).clamp(3, MAX_AUTO_SEGMENTS);
    (n + 3) & !3
}

/// Private helper that appends rotated elliptical arc points to `list`'s path
/// buffer without colliding with `path_elliptical_arc_to` in `port::draw_arc`.
fn push_elliptical_arc(
    list: &mut DrawList,
    center: Vec2,
    radius: Vec2,
    rot: f32,
    a_min: f32,
    a_max: f32,
    num_segments: usize,
) {
    let segs = if num_segments == 0 {
        calc_ellipse_auto_segment_count(radius.x.max(radius.y))
    } else {
        num_segments
    };

    let cos_rot = rot.cos();
    let sin_rot = rot.sin();
    for i in 0..=segs {
        let a = a_min + (i as f32 / segs as f32) * (a_max - a_min);
        let px = a.cos() * radius.x;
        let py = a.sin() * radius.y;
        list.path_line_to(Vec2::new(
            center.x + px * cos_rot - py * sin_rot,
            center.y + px * sin_rot + py * cos_rot,
        ));
    }
}

/// Remaps vertex UVs in `[vert_start_idx, vert_end_idx)` linearly from screen
/// bounds `[a, b]` to UV bounds `[uv_a, uv_b]`, matching Dear ImGui's
/// `ImGui::ShadeVertsLinearUV`.
///
/// When `clamp` is `true`, resulting UVs are clamped to `[min(uv_a, uv_b),
/// max(uv_a, uv_b)]` so anti-aliased fringe vertices do not bleed outside the
/// sampled sub-rectangle.
#[allow(clippy::too_many_arguments)]
pub fn shade_verts_linear_uv(
    draw_list: &mut DrawList,
    vert_start_idx: usize,
    vert_end_idx: usize,
    a: Vec2,
    b: Vec2,
    uv_a: Vec2,
    uv_b: Vec2,
    clamp: bool,
) {
    let end = vert_end_idx.min(draw_list.vtx_buffer.len());
    if vert_start_idx >= end {
        return;
    }

    let size = b - a;
    let uv_size = uv_b - uv_a;
    let scale = Vec2::new(
        if size.x != 0.0 {
            uv_size.x / size.x
        } else {
            0.0
        },
        if size.y != 0.0 {
            uv_size.y / size.y
        } else {
            0.0
        },
    );

    let verts = &mut draw_list.vtx_buffer[vert_start_idx..end];
    if clamp {
        let min_uv = uv_a.min(uv_b);
        let max_uv = uv_a.max(uv_b);
        for v in verts {
            let pos = Vec2::new(v.pos[0], v.pos[1]);
            let uv = (uv_a + (pos - a) * scale).clamp(min_uv, max_uv);
            v.uv = [uv.x, uv.y];
        }
    } else {
        for v in verts {
            let pos = Vec2::new(v.pos[0], v.pos[1]);
            let uv = uv_a + (pos - a) * scale;
            v.uv = [uv.x, uv.y];
        }
    }
}

impl DrawList {
    // -----------------------------------------------------------------------
    // Regular polygons (ImDrawList::AddNgon / AddNgonFilled)
    // -----------------------------------------------------------------------

    /// Draws a 1px regular N-gon outline (`ImDrawList::AddNgon` with default
    /// `thickness = 1.0`).
    #[inline]
    pub fn add_ngon(&mut self, center: Vec2, radius: f32, col: u32, num_segments: usize) {
        self.add_ngon_ex(center, radius, col, num_segments, 1.0);
    }

    /// Draws a regular N-gon outline (`ImDrawList::AddNgon`).
    ///
    /// Matches Dear ImGui's convention of insetting the path radius by `0.5`
    /// pixels so the stroke matches [`Self::add_circle_ex`].
    pub fn add_ngon_ex(
        &mut self,
        center: Vec2,
        radius: f32,
        col: u32,
        num_segments: usize,
        thickness: f32,
    ) {
        if (col & IM_COL32_A_MASK) == 0 || num_segments <= 2 || radius < 0.5 || radius.is_nan() {
            return;
        }

        // Subtract 1 from segment count because the polyline is closed.
        let a_max = core::f32::consts::TAU * ((num_segments - 1) as f32 / num_segments as f32);
        self.path_clear();
        self.path_arc_to(center, radius - 0.5, 0.0, a_max, num_segments - 1);
        self.path_stroke(col, DrawFlags::CLOSED, thickness);
    }

    /// Draws a filled regular N-gon (`ImDrawList::AddNgonFilled`).
    pub fn add_ngon_filled(&mut self, center: Vec2, radius: f32, col: u32, num_segments: usize) {
        if (col & IM_COL32_A_MASK) == 0 || num_segments <= 2 || radius < 0.5 || radius.is_nan() {
            return;
        }

        let a_max = core::f32::consts::TAU * ((num_segments - 1) as f32 / num_segments as f32);
        self.path_clear();
        self.path_arc_to(center, radius, 0.0, a_max, num_segments - 1);
        self.path_fill_convex(col);
    }

    // -----------------------------------------------------------------------
    // Ellipses (ImDrawList::AddEllipse / AddEllipseFilled)
    // -----------------------------------------------------------------------

    /// Draws an unrotated 1px ellipse outline with automatic tessellation
    /// (`ImDrawList::AddEllipse` with defaults).
    #[inline]
    pub fn add_ellipse(&mut self, center: Vec2, radius: Vec2, col: u32) {
        self.add_ellipse_ex(center, radius, col, 0.0, 0, 1.0);
    }

    /// Draws a rotated ellipse outline (`ImDrawList::AddEllipse`).
    ///
    /// When `num_segments == 0`, the segment count is chosen automatically from
    /// `radius.x.max(radius.y)`. `rot` is specified in radians clockwise on
    /// screen (+Y down).
    pub fn add_ellipse_ex(
        &mut self,
        center: Vec2,
        radius: Vec2,
        col: u32,
        rot: f32,
        num_segments: usize,
        thickness: f32,
    ) {
        if (col & IM_COL32_A_MASK) == 0 || !(radius.x >= 0.5 && radius.y >= 0.5) {
            return;
        }

        let segs = if num_segments == 0 {
            calc_ellipse_auto_segment_count(radius.x.max(radius.y))
        } else {
            num_segments.clamp(3, MAX_AUTO_SEGMENTS)
        };

        let a_max = core::f32::consts::TAU * ((segs - 1) as f32 / segs as f32);
        self.path_clear();
        push_elliptical_arc(self, center, radius, rot, 0.0, a_max, segs - 1);
        self.path_stroke(col, DrawFlags::CLOSED, thickness);
    }

    /// Draws an unrotated filled ellipse with automatic tessellation
    /// (`ImDrawList::AddEllipseFilled` with defaults).
    #[inline]
    pub fn add_ellipse_filled(&mut self, center: Vec2, radius: Vec2, col: u32) {
        self.add_ellipse_filled_ex(center, radius, col, 0.0, 0);
    }

    /// Draws a rotated filled ellipse (`ImDrawList::AddEllipseFilled`).
    ///
    /// When `num_segments == 0`, the segment count is chosen automatically from
    /// `radius.x.max(radius.y)`. `rot` is specified in radians clockwise on
    /// screen (+Y down).
    pub fn add_ellipse_filled_ex(
        &mut self,
        center: Vec2,
        radius: Vec2,
        col: u32,
        rot: f32,
        num_segments: usize,
    ) {
        if (col & IM_COL32_A_MASK) == 0 || !(radius.x >= 0.5 && radius.y >= 0.5) {
            return;
        }

        let segs = if num_segments == 0 {
            calc_ellipse_auto_segment_count(radius.x.max(radius.y))
        } else {
            num_segments.clamp(3, MAX_AUTO_SEGMENTS)
        };

        let a_max = core::f32::consts::TAU * ((segs - 1) as f32 / segs as f32);
        self.path_clear();
        push_elliptical_arc(self, center, radius, rot, 0.0, a_max, segs - 1);
        self.path_fill_convex(col);
    }

    // -----------------------------------------------------------------------
    // Images (ImDrawList::AddImage / AddImageRounded)
    // -----------------------------------------------------------------------

    /// Draws a textured quad covering `[p_min, p_max]` with default UVs
    /// `(0, 0)..(1, 1)` and opaque white tint (`ImDrawList::AddImage` with
    /// defaults).
    #[inline]
    pub fn add_image(&mut self, user_texture_id: u64, p_min: Vec2, p_max: Vec2) {
        self.add_image_ex(
            user_texture_id,
            p_min,
            p_max,
            Vec2::ZERO,
            Vec2::ONE,
            IM_COL32_WHITE,
        );
    }

    /// Draws a textured quad covering `[p_min, p_max]` with custom UV bounds
    /// and tint color (`ImDrawList::AddImage`).
    pub fn add_image_ex(
        &mut self,
        user_texture_id: u64,
        p_min: Vec2,
        p_max: Vec2,
        uv_min: Vec2,
        uv_max: Vec2,
        col: u32,
    ) {
        if (col & IM_COL32_A_MASK) == 0 {
            return;
        }

        let push_tex = user_texture_id != self.current_texture_id();
        if push_tex {
            self.push_texture_id(user_texture_id);
        }

        self.prim_reserve(6, 4);
        self.prim_rect_uv(p_min, p_max, uv_min, uv_max, col);

        if push_tex {
            self.pop_texture_id();
        }
    }

    /// Draws a rounded textured quad with all corners rounded
    /// (`ImDrawList::AddImageRounded` with default `flags = DrawFlags::NONE`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn add_image_rounded(
        &mut self,
        user_texture_id: u64,
        p_min: Vec2,
        p_max: Vec2,
        uv_min: Vec2,
        uv_max: Vec2,
        col: u32,
        rounding: f32,
    ) {
        self.add_image_rounded_ex(
            user_texture_id,
            p_min,
            p_max,
            uv_min,
            uv_max,
            col,
            rounding,
            DrawFlags::NONE,
        );
    }

    /// Draws a rounded textured quad with configurable corner rounding flags
    /// (`ImDrawList::AddImageRounded`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_image_rounded_ex(
        &mut self,
        user_texture_id: u64,
        p_min: Vec2,
        p_max: Vec2,
        uv_min: Vec2,
        uv_max: Vec2,
        col: u32,
        rounding: f32,
        flags: DrawFlags,
    ) {
        if (col & IM_COL32_A_MASK) == 0 {
            return;
        }

        let flags = fix_rect_corner_flags(flags);
        if rounding < 0.5 || flags.contains(DrawFlags::ROUND_CORNERS_NONE) {
            self.add_image_ex(user_texture_id, p_min, p_max, uv_min, uv_max, col);
            return;
        }

        let push_tex = user_texture_id != self.current_texture_id();
        if push_tex {
            self.push_texture_id(user_texture_id);
        }

        let vert_start_idx = self.vtx_buffer.len();
        self.path_clear();
        self.path_rect(p_min, p_max, rounding, flags);
        self.path_fill_convex(col);
        let vert_end_idx = self.vtx_buffer.len();
        shade_verts_linear_uv(
            self,
            vert_start_idx,
            vert_end_idx,
            p_min,
            p_max,
            uv_min,
            uv_max,
            true,
        );

        if push_tex {
            self.pop_texture_id();
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::DrawListFlags;
    use crate::types::{IM_COL32_BLACK_TRANS, im_col32};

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

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn add_ngon_and_filled_emit_expected_geometry_and_guard_edges() {
        let mut list = DrawList::new();

        // Degenerate / transparent inputs emit nothing.
        list.add_ngon(Vec2::ZERO, 20.0, IM_COL32_BLACK_TRANS, 6);
        list.add_ngon(Vec2::ZERO, 20.0, IM_COL32_WHITE, 2);
        list.add_ngon(Vec2::ZERO, 0.25, IM_COL32_WHITE, 6);
        list.add_ngon_filled(Vec2::ZERO, 20.0, IM_COL32_BLACK_TRANS, 6);
        list.add_ngon_filled(Vec2::ZERO, 20.0, IM_COL32_WHITE, 2);
        list.add_ngon_filled(Vec2::ZERO, 0.25, IM_COL32_WHITE, 6);
        assert!(list.vtx_buffer.is_empty());
        assert!(list.idx_buffer.is_empty());

        // Non-AA hexagon fill: exactly 6 vertices, 4 triangles (12 indices).
        list.flags = DrawListFlags::NONE;
        let center = Vec2::new(100.0, 50.0);
        let radius = 20.0;
        list.add_ngon_filled(center, radius, IM_COL32_WHITE, 6);
        assert_eq!(list.vtx_buffer.len(), 6);
        assert_eq!(list.idx_buffer.len(), 12);
        assert_indices_valid(&list);
        for v in &list.vtx_buffer {
            let dx = v.pos[0] - center.x;
            let dy = v.pos[1] - center.y;
            let dist = (dx * dx + dy * dy).sqrt();
            assert!(approx_eq(dist, radius, 1e-4));
        }

        // Non-AA pentagon stroke: 5 closed segments => 20 vertices, 30 indices.
        list.clear();
        list.add_ngon_ex(center, 15.0, IM_COL32_WHITE, 5, 2.0);
        assert_eq!(list.vtx_buffer.len(), 20);
        assert_eq!(list.idx_buffer.len(), 30);
        assert_indices_valid(&list);

        // AA filled octagon: 16 vertices, (8-2)*3 + 8*6 = 66 indices.
        list.clear();
        list.flags = DrawListFlags::ANTI_ALIASED_LINES | DrawListFlags::ANTI_ALIASED_FILL;
        list.add_ngon_filled(center, radius, IM_COL32_WHITE, 8);
        assert_eq!(list.vtx_buffer.len(), 16);
        assert_eq!(list.idx_buffer.len(), 66);
        assert_indices_valid(&list);
    }

    #[test]
    fn add_ngon_sub_pixel_inset_does_not_emit_negative_radius() {
        let mut list = DrawList::new();
        // radius = 0.75 => radius - 0.5 = 0.25 < 0.5 -> path_arc_to collapses to 1 point -> no draw.
        list.add_ngon(Vec2::new(10.0, 10.0), 0.75, IM_COL32_WHITE, 6);
        assert!(list.vtx_buffer.is_empty());
        assert!(list.idx_buffer.is_empty());
    }

    #[test]
    fn add_ellipse_and_filled_respect_axes_rotation_and_auto_segments() {
        let mut list = DrawList::new();

        // Degenerate / transparent inputs emit nothing.
        list.add_ellipse(Vec2::ZERO, Vec2::new(0.4, 10.0), IM_COL32_WHITE);
        list.add_ellipse(Vec2::ZERO, Vec2::new(10.0, 0.4), IM_COL32_WHITE);
        list.add_ellipse(Vec2::ZERO, Vec2::new(f32::NAN, 10.0), IM_COL32_WHITE);
        list.add_ellipse(Vec2::ZERO, Vec2::new(10.0, 5.0), IM_COL32_BLACK_TRANS);
        list.add_ellipse_filled(Vec2::ZERO, Vec2::new(0.0, 5.0), IM_COL32_WHITE);
        assert!(list.vtx_buffer.is_empty());
        assert!(list.idx_buffer.is_empty());

        // Non-AA filled axis-aligned ellipse with 4 segments => diamond points.
        list.flags = DrawListFlags::NONE;
        let center = Vec2::new(50.0, 40.0);
        let radius = Vec2::new(30.0, 10.0);
        list.add_ellipse_filled_ex(center, radius, IM_COL32_WHITE, 0.0, 4);
        assert_eq!(list.vtx_buffer.len(), 4);
        assert_eq!(list.idx_buffer.len(), 6);
        assert_indices_valid(&list);
        assert!(approx_eq(list.vtx_buffer[0].pos[0], 80.0, 1e-4));
        assert!(approx_eq(list.vtx_buffer[0].pos[1], 40.0, 1e-4));
        assert!(approx_eq(list.vtx_buffer[1].pos[0], 50.0, 1e-4));
        assert!(approx_eq(list.vtx_buffer[1].pos[1], 50.0, 1e-4));

        // Rotate by +90 deg (PI/2): major X axis points along +Y.
        list.clear();
        list.add_ellipse_filled_ex(
            center,
            radius,
            IM_COL32_WHITE,
            core::f32::consts::FRAC_PI_2,
            4,
        );
        assert_eq!(list.vtx_buffer.len(), 4);
        assert!(approx_eq(list.vtx_buffer[0].pos[0], 50.0, 1e-3));
        assert!(approx_eq(list.vtx_buffer[0].pos[1], 70.0, 1e-3));
        assert!(approx_eq(list.vtx_buffer[1].pos[0], 40.0, 1e-3));
        assert!(approx_eq(list.vtx_buffer[1].pos[1], 40.0, 1e-3));

        // Auto segment count matches circle formula on max(rx, ry) and stays clamped.
        list.clear();
        list.flags = DrawListFlags::ANTI_ALIASED_LINES | DrawListFlags::ANTI_ALIASED_FILL;
        list.add_ellipse(center, Vec2::new(40.0, 15.0), IM_COL32_WHITE);
        let expected = calc_ellipse_auto_segment_count(40.0);
        assert_eq!(list.vtx_buffer.len(), expected * 3);
        assert_indices_valid(&list);

        // Segment count clamped to [3, 512].
        list.clear();
        list.flags = DrawListFlags::NONE;
        list.add_ellipse_filled_ex(center, radius, IM_COL32_WHITE, 0.0, 1);
        assert_eq!(list.vtx_buffer.len(), 3);
        list.clear();
        list.add_ellipse_filled_ex(center, radius, IM_COL32_WHITE, 0.0, 9999);
        assert_eq!(list.vtx_buffer.len(), 512);
        assert_indices_valid(&list);
    }

    #[test]
    fn add_image_pushes_restores_and_batches_texture_ids() {
        let mut list = DrawList::new();
        list.reset_for_new_frame();

        // Transparent image emits nothing and does not switch texture.
        list.add_image_ex(
            42,
            Vec2::ZERO,
            Vec2::new(10.0, 10.0),
            Vec2::ZERO,
            Vec2::ONE,
            IM_COL32_BLACK_TRANS,
        );
        assert!(list.vtx_buffer.is_empty());
        assert_eq!(list.current_texture_id(), 0);

        // Consecutive images with same texture coalesce into one draw command.
        list.add_image(42, Vec2::new(0.0, 0.0), Vec2::new(32.0, 32.0));
        list.add_image_ex(
            42,
            Vec2::new(40.0, 0.0),
            Vec2::new(72.0, 32.0),
            Vec2::new(0.25, 0.5),
            Vec2::new(0.75, 1.0),
            im_col32(255, 128, 64, 255),
        );
        assert_eq!(list.vtx_buffer.len(), 8);
        assert_eq!(list.idx_buffer.len(), 12);
        assert_eq!(list.current_texture_id(), 0);
        assert_indices_valid(&list);

        let non_empty: Vec<_> = list
            .cmd_buffer
            .iter()
            .filter(|c| c.elem_count > 0)
            .collect();
        assert_eq!(non_empty.len(), 1);
        assert_eq!(non_empty[0].texture_id, 42);
        assert_eq!(non_empty[0].elem_count, 12);

        // Verify UVs on first (default 0..1) and second (custom) quads.
        assert_eq!(list.vtx_buffer[0].uv, [0.0, 0.0]);
        assert_eq!(list.vtx_buffer[2].uv, [1.0, 1.0]);
        assert_eq!(list.vtx_buffer[4].uv, [0.25, 0.5]);
        assert_eq!(list.vtx_buffer[5].uv, [0.75, 0.5]);
        assert_eq!(list.vtx_buffer[6].uv, [0.75, 1.0]);
        assert_eq!(list.vtx_buffer[7].uv, [0.25, 1.0]);
    }

    #[test]
    fn add_image_rounded_clamps_uvs_and_falls_back_when_unrounded() {
        let mut list = DrawList::new();
        list.reset_for_new_frame();

        let p_min = Vec2::new(10.0, 20.0);
        let p_max = Vec2::new(110.0, 70.0);
        let uv_min = Vec2::new(0.1, 0.2);
        let uv_max = Vec2::new(0.9, 0.8);

        // Zero rounding or ROUND_CORNERS_NONE falls back to plain 4-vertex quad.
        list.add_image_rounded(7, p_min, p_max, uv_min, uv_max, IM_COL32_WHITE, 0.0);
        assert_eq!(list.vtx_buffer.len(), 4);
        assert_eq!(list.idx_buffer.len(), 6);

        list.clear();
        list.add_image_rounded_ex(
            7,
            p_min,
            p_max,
            uv_min,
            uv_max,
            IM_COL32_WHITE,
            8.0,
            DrawFlags::ROUND_CORNERS_NONE,
        );
        assert_eq!(list.vtx_buffer.len(), 4);
        assert_eq!(list.idx_buffer.len(), 6);

        // Rounded image emits > 4 vertices and keeps every UV clamped inside [uv_min, uv_max].
        list.clear();
        list.add_image_rounded(7, p_min, p_max, uv_min, uv_max, IM_COL32_WHITE, 10.0);
        assert!(list.vtx_buffer.len() > 4);
        assert_eq!(list.current_texture_id(), 0);
        assert_indices_valid(&list);
        for v in &list.vtx_buffer {
            assert!(v.uv[0] >= uv_min.x - 1e-6 && v.uv[0] <= uv_max.x + 1e-6);
            assert!(v.uv[1] >= uv_min.y - 1e-6 && v.uv[1] <= uv_max.y + 1e-6);
        }

        // Flipped UV bounds clamp properly to sorted min/max range.
        list.clear();
        let inv_uv_a = Vec2::new(0.9, 0.8);
        let inv_uv_b = Vec2::new(0.1, 0.2);
        list.add_image_rounded_ex(
            9,
            p_min,
            p_max,
            inv_uv_a,
            inv_uv_b,
            IM_COL32_WHITE,
            6.0,
            DrawFlags::ROUND_CORNERS_TOP,
        );
        assert_indices_valid(&list);
        for v in &list.vtx_buffer {
            assert!(v.uv[0] >= 0.1 - 1e-6 && v.uv[0] <= 0.9 + 1e-6);
            assert!(v.uv[1] >= 0.2 - 1e-6 && v.uv[1] <= 0.8 + 1e-6);
        }
    }

    #[test]
    fn shade_verts_linear_uv_handles_zero_size_and_unclamped_mode() {
        let mut list = DrawList::new();
        list.prim_reserve(6, 4);
        list.prim_rect(Vec2::new(0.0, 0.0), Vec2::new(100.0, 100.0), IM_COL32_WHITE);

        // Unclamped extrapolation over a smaller sub-rect [25, 75].
        shade_verts_linear_uv(
            &mut list,
            0,
            4,
            Vec2::new(25.0, 25.0),
            Vec2::new(75.0, 75.0),
            Vec2::ZERO,
            Vec2::ONE,
            false,
        );
        assert!(approx_eq(list.vtx_buffer[0].uv[0], -0.5, 1e-5));
        assert!(approx_eq(list.vtx_buffer[2].uv[0], 1.5, 1e-5));

        // Zero-size box produces finite uv_a with no NaNs.
        shade_verts_linear_uv(
            &mut list,
            0,
            4,
            Vec2::new(50.0, 50.0),
            Vec2::new(50.0, 50.0),
            Vec2::new(0.2, 0.4),
            Vec2::new(0.8, 0.9),
            true,
        );
        for v in &list.vtx_buffer {
            assert!(v.uv[0].is_finite() && v.uv[1].is_finite());
            assert!(approx_eq(v.uv[0], 0.2, 1e-6));
            assert!(approx_eq(v.uv[1], 0.4, 1e-6));
        }
    }
}
