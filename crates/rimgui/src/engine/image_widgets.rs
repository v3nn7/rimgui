// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui-style image display and interactive image button widgets.
//!
//! Provides low-level textured quad emission (`draw_image_quad`), optional
//! rounded UV-mapped image corners with zero heap allocations, and higher-level
//! `Context`-integrated [`image`], [`image_ex`], [`image_button`], and
//! [`image_button_ex`] widgets.

use crate::context::Context;
use crate::draw::DrawList;
use crate::types::{
    ButtonFlags, Col, DrawFlags, IM_COL32_A_MASK, IM_COL32_BLACK_TRANS, IM_COL32_WHITE, Id, Rect,
    Vec2,
};
use crate::widgets::button_behavior;

const ROUNDED_ARC_SEGS: usize = 4;
const ROUNDED_POINT_COUNT: usize = 4 * (ROUNDED_ARC_SEGS + 1);

/// Parameters describing how a textured image quad is drawn.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ImageDrawParams {
    pub tex_id: u64,
    pub uv0: Vec2,
    pub uv1: Vec2,
    pub tint_col: u32,
    pub border_col: u32,
    pub rounding: f32,
}

impl Default for ImageDrawParams {
    #[inline]
    fn default() -> Self {
        Self {
            tex_id: 0,
            uv0: Vec2::ZERO,
            uv1: Vec2::ONE,
            tint_col: IM_COL32_WHITE,
            border_col: IM_COL32_BLACK_TRANS,
            rounding: 0.0,
        }
    }
}

impl ImageDrawParams {
    /// Creates default image drawing parameters for `tex_id` covering UV `[0, 1]^2`.
    #[inline]
    pub const fn new(tex_id: u64) -> Self {
        Self {
            tex_id,
            uv0: Vec2::ZERO,
            uv1: Vec2::ONE,
            tint_col: IM_COL32_WHITE,
            border_col: IM_COL32_BLACK_TRANS,
            rounding: 0.0,
        }
    }

    #[inline]
    pub const fn with_uv(mut self, uv0: Vec2, uv1: Vec2) -> Self {
        self.uv0 = uv0;
        self.uv1 = uv1;
        self
    }

    #[inline]
    pub const fn with_tint(mut self, tint_col: u32) -> Self {
        self.tint_col = tint_col;
        self
    }

    #[inline]
    pub const fn with_border(mut self, border_col: u32) -> Self {
        self.border_col = border_col;
        self
    }

    #[inline]
    pub const fn with_rounding(mut self, rounding: f32) -> Self {
        self.rounding = rounding;
        self
    }
}

/// Generates clockwise rounded-rectangle perimeter points on the stack (zero alloc).
fn rounded_rect_points(bb: Rect, radius: f32) -> [Vec2; ROUNDED_POINT_COUNT] {
    let mut pts = [Vec2::ZERO; ROUNDED_POINT_COUNT];
    let mut out = 0_usize;

    let corners = [
        (
            Vec2::new(bb.min.x + radius, bb.min.y + radius),
            core::f32::consts::PI,
            core::f32::consts::PI + core::f32::consts::FRAC_PI_2,
        ),
        (
            Vec2::new(bb.max.x - radius, bb.min.y + radius),
            -core::f32::consts::FRAC_PI_2,
            0.0,
        ),
        (
            Vec2::new(bb.max.x - radius, bb.max.y - radius),
            0.0,
            core::f32::consts::FRAC_PI_2,
        ),
        (
            Vec2::new(bb.min.x + radius, bb.max.y - radius),
            core::f32::consts::FRAC_PI_2,
            core::f32::consts::PI,
        ),
    ];

    for (center, a_min, a_max) in corners {
        for i in 0..=ROUNDED_ARC_SEGS {
            let t = i as f32 / ROUNDED_ARC_SEGS as f32;
            let angle = a_min + (a_max - a_min) * t;
            pts[out] = Vec2::new(
                center.x + angle.cos() * radius,
                center.y + angle.sin() * radius,
            );
            out += 1;
        }
    }

    pts
}

/// Low-level textured image emitter supporting UV sub-rectangles, tinting,
/// optional rounded corners, and an optional 1px border outline.
#[allow(clippy::too_many_arguments)]
pub fn draw_image_quad(
    dl: &mut DrawList,
    tex_id: u64,
    bb: Rect,
    uv0: Vec2,
    uv1: Vec2,
    tint_col: u32,
    border_col: u32,
    rounding: f32,
) {
    if bb.is_empty() {
        return;
    }

    let max_r = bb.width().min(bb.height()) * 0.5;
    let clamped_r = rounding.clamp(0.0, max_r);

    if (tint_col & IM_COL32_A_MASK) != 0 {
        dl.push_texture_id(tex_id);
        if clamped_r < 0.5 {
            dl.prim_reserve(6, 4);
            dl.prim_rect_uv(bb.min, bb.max, uv0, uv1, tint_col);
        } else {
            let pts = rounded_rect_points(bb, clamped_r);
            let base_vtx = dl.vtx_buffer.len() as u32;
            let idx_count = (ROUNDED_POINT_COUNT - 2) * 3;
            dl.prim_reserve(idx_count, ROUNDED_POINT_COUNT);

            let inv_w = 1.0 / bb.width();
            let inv_h = 1.0 / bb.height();
            let uv_span = uv1 - uv0;
            for p in pts {
                let tx = (p.x - bb.min.x) * inv_w;
                let ty = (p.y - bb.min.y) * inv_h;
                let uv = Vec2::new(uv0.x + uv_span.x * tx, uv0.y + uv_span.y * ty);
                dl.prim_write_vtx(p, uv, tint_col);
            }
            for i in 2..ROUNDED_POINT_COUNT as u32 {
                dl.prim_write_idx(base_vtx);
                dl.prim_write_idx(base_vtx + i - 1);
                dl.prim_write_idx(base_vtx + i);
            }
        }
        dl.pop_texture_id();
    }

    if (border_col & IM_COL32_A_MASK) != 0 {
        dl.add_rect_ex(
            bb.min,
            bb.max,
            border_col,
            clamped_r,
            DrawFlags::ROUND_CORNERS_ALL,
            1.0,
        );
    }
}

/// Draws a textured quad using [`ImageDrawParams`].
#[inline]
pub fn draw_image_with_params(dl: &mut DrawList, bb: Rect, params: ImageDrawParams) {
    draw_image_quad(
        dl,
        params.tex_id,
        bb,
        params.uv0,
        params.uv1,
        params.tint_col,
        params.border_col,
        params.rounding,
    );
}

/// Displays a texture with default full UVs `[0, 1]^2`, white tint, and no border
/// (`ImGui::Image`).
#[inline]
pub fn image(ctx: &mut Context, tex_id: u64, size: Vec2) {
    image_ex(
        ctx,
        tex_id,
        size,
        Vec2::ZERO,
        Vec2::ONE,
        IM_COL32_WHITE,
        IM_COL32_BLACK_TRANS,
    );
}

/// Displays a texture with explicit UV coordinates, tint color, and optional
/// border (`ImGui::Image` extended form).
///
/// When `border_col` has non-zero alpha, the item bounding box expands by
/// `(2.0, 2.0)` and the texture is inset by `(1.0, 1.0)` so the 1px border
/// frames the image without covering edge texels.
pub fn image_ex(
    ctx: &mut Context,
    tex_id: u64,
    size: Vec2,
    uv0: Vec2,
    uv1: Vec2,
    tint_col: u32,
    border_col: u32,
) {
    let win = ctx.current_window();
    if win.skip_items {
        return;
    }

    let pos = win.dc.cursor_pos;
    let clamped_size = Vec2::new(size.x.max(0.0), size.y.max(0.0));
    let has_border = (border_col & IM_COL32_A_MASK) != 0;
    let bb = if has_border {
        Rect::from_pos_size(pos, clamped_size + Vec2::new(2.0, 2.0))
    } else {
        Rect::from_pos_size(pos, clamped_size)
    };

    ctx.item_size(bb.size(), -1.0);
    if !ctx.item_add(bb, Id::INVALID) {
        return;
    }

    let dl_idx = ctx.current_window().draw_list_idx;
    if has_border {
        let img_bb = Rect::new(bb.min + Vec2::ONE, bb.max - Vec2::ONE);
        draw_image_quad(
            &mut ctx.draw_lists[dl_idx],
            tex_id,
            img_bb,
            uv0,
            uv1,
            tint_col,
            IM_COL32_BLACK_TRANS,
            0.0,
        );
        ctx.draw_lists[dl_idx].add_rect_ex(
            bb.min,
            bb.max,
            border_col,
            0.0,
            DrawFlags::ROUND_CORNERS_ALL,
            1.0,
        );
    } else {
        draw_image_quad(
            &mut ctx.draw_lists[dl_idx],
            tex_id,
            bb,
            uv0,
            uv1,
            tint_col,
            IM_COL32_BLACK_TRANS,
            0.0,
        );
    }
}

/// Renders a clickable image button with default UVs, transparent inner
/// background, and white tint (`ImGui::ImageButton`).
#[inline]
pub fn image_button(ctx: &mut Context, str_id: &str, tex_id: u64, size: Vec2) -> bool {
    image_button_ex(
        ctx,
        str_id,
        tex_id,
        size,
        Vec2::ZERO,
        Vec2::ONE,
        IM_COL32_BLACK_TRANS,
        IM_COL32_WHITE,
    )
}

/// Renders a clickable image button with explicit UV coordinates, inner
/// background color, and image tint (`ImGui::ImageButton` extended form).
///
/// Uses `style.frame_padding` around the image rect, `style.frame_rounding`
/// and `style.frame_border_size` for the interactive frame, and `Col::Button*`
/// colors driven by [`button_behavior`].
#[allow(clippy::too_many_arguments)]
pub fn image_button_ex(
    ctx: &mut Context,
    str_id: &str,
    tex_id: u64,
    size: Vec2,
    uv0: Vec2,
    uv1: Vec2,
    bg_col: u32,
    tint_col: u32,
) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }

    let id = win.get_id_str(str_id);
    let padding = ctx.style.frame_padding;
    let clamped_size = Vec2::new(size.x.max(0.0), size.y.max(0.0));
    let pos = win.dc.cursor_pos;
    let bb = Rect::from_pos_size(pos, clamped_size + padding * 2.0);

    ctx.item_size(bb.size(), padding.y);
    if !ctx.item_add(bb, id) {
        return false;
    }

    let (pressed, hovered, held) = button_behavior(ctx, bb, id, ButtonFlags::NONE);

    let frame_col = ctx.get_color_u32(if held && hovered {
        Col::ButtonActive
    } else if hovered {
        Col::ButtonHovered
    } else {
        Col::Button
    });
    let rounding = ctx.style.frame_rounding;
    let border_size = ctx.style.frame_border_size;
    let border_col = ctx.get_color_u32(Col::Border);
    let img_bb = Rect::new(bb.min + padding, bb.max - padding);

    let dl_idx = ctx.current_window().draw_list_idx;
    let dl = &mut ctx.draw_lists[dl_idx];

    dl.add_rect_filled_ex(
        bb.min,
        bb.max,
        frame_col,
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    if border_size > 0.0 {
        dl.add_rect_ex(
            bb.min,
            bb.max,
            border_col,
            rounding,
            DrawFlags::ROUND_CORNERS_ALL,
            border_size,
        );
    }

    if (bg_col & IM_COL32_A_MASK) != 0 {
        dl.add_rect_filled_ex(
            img_bb.min,
            img_bb.max,
            bg_col,
            0.0,
            DrawFlags::ROUND_CORNERS_NONE,
        );
    }

    draw_image_quad(
        dl,
        tex_id,
        img_bb,
        uv0,
        uv1,
        tint_col,
        IM_COL32_BLACK_TRANS,
        0.0,
    );

    pressed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::DrawCmd;
    use crate::types::{Cond, MouseButton, im_col32};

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

    fn assert_draw_cmds_valid(cmds: &[DrawCmd], vtx_len: usize, idx_len: usize) {
        for cmd in cmds {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= idx_len, "merged cmd idx range out of bounds");
            assert!((cmd.vtx_offset as usize) < vtx_len || cmd.elem_count == 0);
        }
    }

    #[test]
    fn image_draw_params_defaults_and_builders() {
        let def = ImageDrawParams::default();
        assert_eq!(def.tex_id, 0);
        assert_eq!(def.uv0, Vec2::ZERO);
        assert_eq!(def.uv1, Vec2::ONE);
        assert_eq!(def.tint_col, IM_COL32_WHITE);
        assert_eq!(def.border_col, IM_COL32_BLACK_TRANS);
        assert_eq!(def.rounding, 0.0);

        let tint = im_col32(255, 128, 64, 255);
        let border = im_col32(10, 20, 30, 255);
        let p = ImageDrawParams::new(99)
            .with_uv(Vec2::new(0.25, 0.5), Vec2::new(0.75, 1.0))
            .with_tint(tint)
            .with_border(border)
            .with_rounding(6.0);
        assert_eq!(p.tex_id, 99);
        assert_eq!(p.uv0, Vec2::new(0.25, 0.5));
        assert_eq!(p.uv1, Vec2::new(0.75, 1.0));
        assert_eq!(p.tint_col, tint);
        assert_eq!(p.border_col, border);
        assert_eq!(p.rounding, 6.0);
    }

    #[test]
    fn draw_image_quad_emits_textured_quad_and_restores_texture() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();

        let bb = Rect::from_coords(10.0, 20.0, 110.0, 70.0);
        let uv0 = Vec2::new(0.1, 0.2);
        let uv1 = Vec2::new(0.9, 0.8);
        let tint = im_col32(200, 180, 160, 255);

        draw_image_quad(&mut dl, 42, bb, uv0, uv1, tint, IM_COL32_BLACK_TRANS, 0.0);

        assert_eq!(dl.current_texture_id(), 0);
        assert_eq!(dl.vtx_buffer.len(), 4);
        assert_eq!(dl.idx_buffer.len(), 6);
        assert_eq!(dl.cmd_buffer[0].texture_id, 42);
        assert_eq!(dl.cmd_buffer[0].elem_count, 6);

        assert_eq!(dl.vtx_buffer[0].pos, [10.0, 20.0]);
        assert_eq!(dl.vtx_buffer[0].uv, [0.1, 0.2]);
        assert_eq!(dl.vtx_buffer[0].col, tint);

        assert_eq!(dl.vtx_buffer[1].pos, [110.0, 20.0]);
        assert_eq!(dl.vtx_buffer[1].uv, [0.9, 0.2]);

        assert_eq!(dl.vtx_buffer[2].pos, [110.0, 70.0]);
        assert_eq!(dl.vtx_buffer[2].uv, [0.9, 0.8]);

        assert_eq!(dl.vtx_buffer[3].pos, [10.0, 70.0]);
        assert_eq!(dl.vtx_buffer[3].uv, [0.1, 0.8]);

        assert_indices_valid(&dl);
    }

    #[test]
    fn draw_image_quad_with_border_splits_back_to_white_pixel() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();

        let bb = Rect::from_coords(0.0, 0.0, 64.0, 64.0);
        let params = ImageDrawParams::new(77).with_border(im_col32(255, 0, 0, 255));
        draw_image_with_params(&mut dl, bb, params);

        assert_eq!(dl.current_texture_id(), 0);
        let non_empty: Vec<&DrawCmd> = dl
            .cmd_buffer
            .iter()
            .filter(|c| c.elem_count > 0)
            .collect();
        assert_eq!(non_empty.len(), 2);
        assert_eq!(non_empty[0].texture_id, 77);
        assert_eq!(non_empty[1].texture_id, 0);
        assert_indices_valid(&dl);
    }

    #[test]
    fn draw_image_quad_rounded_interpolates_uvs_and_valid_indices() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();

        let bb = Rect::from_coords(10.0, 20.0, 110.0, 70.0);
        let uv0 = Vec2::new(0.0, 1.0);
        let uv1 = Vec2::new(1.0, 0.0);
        draw_image_quad(&mut dl, 55, bb, uv0, uv1, IM_COL32_WHITE, IM_COL32_BLACK_TRANS, 8.0);

        assert_eq!(dl.current_texture_id(), 0);
        assert_eq!(dl.vtx_buffer.len(), ROUNDED_POINT_COUNT);
        assert_eq!(dl.idx_buffer.len(), (ROUNDED_POINT_COUNT - 2) * 3);
        assert_eq!(dl.cmd_buffer[0].texture_id, 55);

        for v in &dl.vtx_buffer {
            assert!((bb.min.x - 1e-4..=bb.max.x + 1e-4).contains(&v.pos[0]));
            assert!((bb.min.y - 1e-4..=bb.max.y + 1e-4).contains(&v.pos[1]));
            assert!((-1e-4..=1.0 + 1e-4).contains(&v.uv[0]));
            assert!((-1e-4..=1.0 + 1e-4).contains(&v.uv[1]));
        }
        // First vertex is top-left arc start (x == min.x, y == min.y + 8) -> flipped V near 0.84.
        let expected_v = 1.0 - (8.0 / 50.0);
        assert!((dl.vtx_buffer[0].uv[0] - 0.0).abs() < 1e-4);
        assert!((dl.vtx_buffer[0].uv[1] - expected_v).abs() < 1e-4);

        assert_indices_valid(&dl);
    }

    #[test]
    fn draw_image_quad_empty_rect_or_zero_alpha_skips_geometry() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();

        draw_image_quad(
            &mut dl,
            12,
            Rect::from_coords(10.0, 10.0, 10.0, 50.0),
            Vec2::ZERO,
            Vec2::ONE,
            IM_COL32_WHITE,
            im_col32(255, 255, 255, 255),
            0.0,
        );
        assert!(dl.vtx_buffer.is_empty());
        assert!(dl.idx_buffer.is_empty());

        draw_image_quad(
            &mut dl,
            12,
            Rect::from_coords(0.0, 0.0, 40.0, 40.0),
            Vec2::ZERO,
            Vec2::ONE,
            IM_COL32_BLACK_TRANS,
            IM_COL32_BLACK_TRANS,
            0.0,
        );
        assert!(dl.vtx_buffer.is_empty());

        // Zero-alpha tint with opaque border emits only the border on white-pixel texture.
        draw_image_quad(
            &mut dl,
            12,
            Rect::from_coords(0.0, 0.0, 40.0, 40.0),
            Vec2::ZERO,
            Vec2::ONE,
            IM_COL32_BLACK_TRANS,
            im_col32(0, 255, 0, 255),
            0.0,
        );
        assert!(!dl.vtx_buffer.is_empty());
        assert!(dl.cmd_buffer.iter().all(|c| c.elem_count == 0 || c.texture_id == 0));
        assert_indices_valid(&dl);
    }

    #[test]
    fn image_ex_advances_cursor_and_frames_border() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 300.0), Cond::ALWAYS);
        ctx.begin("Images");

        image(&mut ctx, 101, Vec2::new(64.0, 32.0));
        let r1 = ctx.last_item_data.rect;
        assert_eq!(r1.size(), Vec2::new(64.0, 32.0));

        let cursor_after_plain = ctx.current_window().dc.cursor_pos;
        assert!(cursor_after_plain.y >= r1.max.y);

        image_ex(
            &mut ctx,
            202,
            Vec2::new(48.0, 48.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(0.5, 0.5),
            IM_COL32_WHITE,
            im_col32(255, 255, 0, 255),
        );
        let r2 = ctx.last_item_data.rect;
        assert_eq!(r2.size(), Vec2::new(50.0, 50.0));

        ctx.end();
        let dd = ctx.render();
        assert!(dd.commands.iter().any(|c| c.texture_id == 101 && c.elem_count == 6));
        assert!(dd.commands.iter().any(|c| c.texture_id == 202 && c.elem_count == 6));
        assert_draw_cmds_valid(dd.commands, dd.vertices.len(), dd.indices.len());
    }

    #[test]
    fn image_button_click_and_release_fires_pressed_once() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        // Frame 1: establish window and image button rect.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.begin("BtnWin");
        assert!(!image_button(&mut ctx, "play_icon", 303, Vec2::new(40.0, 40.0)));
        let center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        // Frame 2: mouse down on button -> active/held, not yet pressed.
        ctx.add_mouse_pos_event(center.x, center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("BtnWin");
        assert!(!image_button(&mut ctx, "play_icon", 303, Vec2::new(40.0, 40.0)));
        assert!(ctx.is_item_active());
        ctx.end();
        ctx.render();

        // Frame 3: mouse up on button -> pressed fires once.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("BtnWin");
        assert!(image_button(&mut ctx, "play_icon", 303, Vec2::new(40.0, 40.0)));
        assert!(!ctx.is_item_active());
        ctx.end();
        ctx.render();
    }

    #[test]
    fn image_button_release_outside_cancels_click() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.begin("BtnWin");
        assert!(!image_button(&mut ctx, "cancel_icon", 404, Vec2::new(40.0, 40.0)));
        let center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        ctx.add_mouse_pos_event(center.x, center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("BtnWin");
        assert!(!image_button(&mut ctx, "cancel_icon", 404, Vec2::new(40.0, 40.0)));
        assert!(ctx.is_item_active());
        ctx.end();
        ctx.render();

        // Release well outside the button rect.
        ctx.add_mouse_pos_event(700.0, 500.0);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("BtnWin");
        assert!(!image_button(&mut ctx, "cancel_icon", 404, Vec2::new(40.0, 40.0)));
        ctx.end();
        ctx.render();
    }

    #[test]
    fn image_button_ex_emits_bg_and_texture_and_respects_padding() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.style.frame_padding = Vec2::new(6.0, 4.0);
        ctx.style.frame_border_size = 1.0;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(240.0, 240.0), Cond::ALWAYS);
        ctx.begin("BtnEx");
        let pressed = image_button_ex(
            &mut ctx,
            "thumb",
            505,
            Vec2::new(32.0, 24.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 1.0),
            im_col32(30, 30, 40, 255),
            im_col32(255, 255, 255, 220),
        );
        assert!(!pressed);
        assert_eq!(ctx.last_item_data.rect.size(), Vec2::new(44.0, 32.0));
        ctx.end();

        let dd = ctx.render();
        assert!(dd.commands.iter().any(|c| c.texture_id == 0 && c.elem_count > 0));
        assert!(dd.commands.iter().any(|c| c.texture_id == 505 && c.elem_count == 6));
        assert_draw_cmds_valid(dd.commands, dd.vertices.len(), dd.indices.len());
    }

    #[test]
    fn image_and_button_skip_when_window_collapsed() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        ctx.new_frame();
        ctx.set_next_window_collapsed(true, Cond::ALWAYS);
        ctx.begin("Collapsed");
        image(&mut ctx, 606, Vec2::new(64.0, 64.0));
        assert!(!image_button(&mut ctx, "hidden", 606, Vec2::new(64.0, 64.0)));
        ctx.end();

        let dd = ctx.render();
        assert!(!dd.commands.iter().any(|c| c.texture_id == 606));
    }
}
