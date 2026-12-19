// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Typed, zero-allocation game-engine drag-and-drop helpers built on top of
//! [`DragDropContext`].
//!
//! Fixed-width IDs (`u32` entity/material IDs and `u64` texture IDs) fit
//! completely inside [`DragDropPayload`]'s inline stack buffer (zero heap
//! allocations). UTF-8 asset paths stay inline up to
//! [`crate::port::drag_drop::LOCAL_PAYLOAD_BUF_SIZE`] bytes and reuse the
//! payload's retained overflow buffer beyond that.

use crate::context::Context;
use crate::port::drag_drop::{
    DragDropContext, DragDropFlags, DragDropPayload, accept_drag_drop_payload,
    begin_drag_drop_source_ex, begin_drag_drop_target, end_drag_drop_source, end_drag_drop_target,
    set_drag_drop_payload,
};
use crate::types::{
    Col, DrawFlags, Id, Rect, Vec2, WindowFlags, im_col32, im_col32_b, im_col32_g, im_col32_r,
};
use crate::widgets::{begin_tooltip, end_tooltip};

/// Payload type tag for dragging a scene entity identifier (`u32`, little-endian).
pub const PAYLOAD_ENTITY_ID: &str = "RIMGUI_ENTITY_ID";

/// Payload type tag for dragging a UTF-8 asset path string.
pub const PAYLOAD_ASSET_PATH: &str = "RIMGUI_ASSET_PATH";

/// Payload type tag for dragging a material identifier (`u32`, little-endian).
pub const PAYLOAD_MATERIAL_ID: &str = "RIMGUI_MATERIAL_ID";

/// Payload type tag for dragging a texture identifier (`u64`, little-endian).
pub const PAYLOAD_TEXTURE_ID: &str = "RIMGUI_TEXTURE_ID";

const ACCENT_ENTITY: u32 = im_col32(82, 168, 255, 255);
const ACCENT_ASSET: u32 = im_col32(98, 209, 134, 255);
const ACCENT_MATERIAL: u32 = im_col32(235, 164, 72, 255);
const ACCENT_TEXTURE: u32 = im_col32(186, 128, 255, 255);

/// Begins and submits an entity ID drag source for the last rendered item.
///
/// Encodes `entity_id` as 4 little-endian bytes (inline, zero heap
/// allocations), draws a styled preview tooltip when the tooltip window is
/// open, and closes the drag source scope cleanly. Returns `true` while this
/// item is actively being dragged.
pub fn begin_entity_drag_source(
    dd: &mut DragDropContext,
    ctx: &mut Context,
    entity_id: u32,
    label: &str,
) -> bool {
    begin_typed_source(
        dd,
        ctx,
        PAYLOAD_ENTITY_ID,
        &entity_id.to_le_bytes(),
        label,
        ACCENT_ENTITY,
    )
}

/// Accepts a dropped entity ID (`u32`) on the last rendered item.
///
/// Returns `Some(entity_id)` on the delivery frame, or `None` otherwise.
pub fn accept_entity_drop(dd: &mut DragDropContext, ctx: &mut Context) -> Option<u32> {
    if !begin_drag_drop_target(dd, ctx) {
        return None;
    }
    let result = accept_drag_drop_payload(dd, ctx, Some(PAYLOAD_ENTITY_ID))
        .and_then(DragDropPayload::read_u32_le);
    end_drag_drop_target(dd);
    result
}

/// Begins and submits an asset path drag source for the last rendered item.
///
/// Encodes `asset_path` as raw UTF-8 bytes without allocating when the path
/// fits in [`crate::port::drag_drop::LOCAL_PAYLOAD_BUF_SIZE`] (and reuses the
/// payload buffer otherwise). Returns `true` while this item is actively being
/// dragged.
pub fn begin_asset_drag_source(
    dd: &mut DragDropContext,
    ctx: &mut Context,
    asset_path: &str,
    label: &str,
) -> bool {
    begin_typed_source(
        dd,
        ctx,
        PAYLOAD_ASSET_PATH,
        asset_path.as_bytes(),
        label,
        ACCENT_ASSET,
    )
}

/// Accepts a dropped UTF-8 asset path on the last rendered item without
/// allocating a `String`.
///
/// Returns `Some(path)` on the delivery frame, borrowing directly from `dd`.
pub fn accept_asset_drop<'a>(dd: &'a mut DragDropContext, ctx: &mut Context) -> Option<&'a str> {
    if !begin_drag_drop_target(dd, ctx) {
        return None;
    }
    let accepted = accept_drag_drop_payload(dd, ctx, Some(PAYLOAD_ASSET_PATH)).is_some();
    end_drag_drop_target(dd);
    if accepted { dd.payload.as_str() } else { None }
}

/// Begins and submits a material ID drag source for the last rendered item.
///
/// Encodes `material_id` as 4 little-endian bytes (inline, zero heap
/// allocations). Returns `true` while this item is actively being dragged.
pub fn begin_material_drag_source(
    dd: &mut DragDropContext,
    ctx: &mut Context,
    material_id: u32,
    label: &str,
) -> bool {
    begin_typed_source(
        dd,
        ctx,
        PAYLOAD_MATERIAL_ID,
        &material_id.to_le_bytes(),
        label,
        ACCENT_MATERIAL,
    )
}

/// Accepts a dropped material ID (`u32`) on the last rendered item.
///
/// Returns `Some(material_id)` on the delivery frame, or `None` otherwise.
pub fn accept_material_drop(dd: &mut DragDropContext, ctx: &mut Context) -> Option<u32> {
    if !begin_drag_drop_target(dd, ctx) {
        return None;
    }
    let result = accept_drag_drop_payload(dd, ctx, Some(PAYLOAD_MATERIAL_ID))
        .and_then(DragDropPayload::read_u32_le);
    end_drag_drop_target(dd);
    result
}

/// Begins and submits a texture ID drag source for the last rendered item.
///
/// Encodes `texture_id` as 8 little-endian bytes (inline, zero heap
/// allocations). Returns `true` while this item is actively being dragged.
pub fn begin_texture_drag_source(
    dd: &mut DragDropContext,
    ctx: &mut Context,
    texture_id: u64,
    label: &str,
) -> bool {
    begin_typed_source(
        dd,
        ctx,
        PAYLOAD_TEXTURE_ID,
        &texture_id.to_le_bytes(),
        label,
        ACCENT_TEXTURE,
    )
}

/// Accepts a dropped texture ID (`u64`) on the last rendered item.
///
/// Returns `Some(texture_id)` on the delivery frame, or `None` otherwise.
pub fn accept_texture_drop(dd: &mut DragDropContext, ctx: &mut Context) -> Option<u64> {
    if !begin_drag_drop_target(dd, ctx) {
        return None;
    }
    let result = accept_drag_drop_payload(dd, ctx, Some(PAYLOAD_TEXTURE_ID))
        .and_then(DragDropPayload::read_u64_le);
    end_drag_drop_target(dd);
    result
}

/// Draws a styled drag preview pill with a colored left accent bar and label.
///
/// When called inside an open tooltip window (such as inside a
/// `begin_drag_drop_source` scope), it renders directly into that tooltip.
/// When called outside a tooltip window during a frame, it opens and closes a
/// tooltip window automatically.
pub fn draw_drag_preview_tooltip(ctx: &mut Context, label: &str, accent_col: u32) {
    let already_tooltip =
        ctx.current_window_idx.is_valid() && ctx.current_window().flags.contains(WindowFlags::TOOLTIP);

    if !already_tooltip {
        if !ctx.within_frame_scope {
            return;
        }
        let _ = begin_tooltip(ctx);
    }

    draw_preview_contents(ctx, label, accent_col);

    if !already_tooltip {
        end_tooltip(ctx);
    }
}

fn begin_typed_source(
    dd: &mut DragDropContext,
    ctx: &mut Context,
    type_str: &str,
    data: &[u8],
    label: &str,
    accent_col: u32,
) -> bool {
    if !begin_drag_drop_source_ex(dd, ctx, DragDropFlags::NONE) {
        return false;
    }
    let _ = set_drag_drop_payload(dd, ctx, type_str, data);
    if ctx.current_window_idx.is_valid() && ctx.current_window().flags.contains(WindowFlags::TOOLTIP)
    {
        draw_drag_preview_tooltip(ctx, label, accent_col);
    }
    end_drag_drop_source(dd, ctx);
    true
}

fn draw_preview_contents(ctx: &mut Context, label: &str, accent_col: u32) {
    let win = ctx.current_window();
    if win.skip_items {
        return;
    }
    let pos = win.dc.cursor_pos;
    let dl_idx = win.draw_list_idx;

    let text_size = ctx.fonts.calc_text_size(label);
    let bar_w = 3.0;
    let pad = Vec2::new(4.0, 2.0);
    let gap = 6.0;
    let total_size = Vec2::new(
        bar_w + gap + text_size.x + pad.x,
        text_size.y.max(14.0) + pad.y * 2.0,
    );
    let bb = Rect::from_pos_size(pos, total_size);

    ctx.item_size(total_size, 0.0);
    if !ctx.item_add(bb, Id::INVALID) {
        return;
    }

    let text_col = ctx.get_color_u32(Col::Text);
    let bg_tint = im_col32(
        im_col32_r(accent_col),
        im_col32_g(accent_col),
        im_col32_b(accent_col),
        36,
    );
    let bar_max = Vec2::new(bb.min.x + bar_w, bb.max.y);
    let text_pos = Vec2::new(
        bb.min.x + bar_w + gap,
        bb.min.y + (total_size.y - text_size.y) * 0.5,
    );

    let dl = &mut ctx.draw_lists[dl_idx];
    dl.add_rect_filled_ex(bb.min, bb.max, bg_tint, 3.0, DrawFlags::NONE);
    dl.add_rect_filled_ex(bb.min, bar_max, accent_col, 2.0, DrawFlags::NONE);
    dl.add_text_with_atlas(&ctx.fonts, text_pos, text_col, label);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::port::drag_drop::{
        MAX_PAYLOAD_TYPE_LEN, drag_drop_new_frame, get_drag_drop_payload, is_drag_drop_active,
    };
    use crate::types::{Cond, MouseButton};

    fn setup_window(ctx: &mut Context) {
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), Cond::ALWAYS);
        ctx.begin("DragDropEditorTest");
    }

    fn total_vertices(ctx: &Context) -> usize {
        ctx.draw_lists.iter().map(|dl| dl.vtx_buffer.len()).sum()
    }

    fn prime_drag_source(
        ctx: &mut Context,
        dd: &mut DragDropContext,
        src_id: Id,
        src_bb: Rect,
    ) {
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        ctx.add_mouse_pos_event(src_bb.center().x, src_bb.center().y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        drag_drop_new_frame(dd, ctx);
        setup_window(ctx);
        ctx.item_add(src_bb, src_id);
        ctx.set_active_id(src_id, ctx.current_window_idx);
        ctx.active_id_mouse_button = Some(MouseButton::Left);
    }

    #[test]
    fn payload_constants_match_and_fit_inline_tag_limit() {
        assert_eq!(PAYLOAD_ENTITY_ID, "RIMGUI_ENTITY_ID");
        assert_eq!(PAYLOAD_ASSET_PATH, "RIMGUI_ASSET_PATH");
        assert_eq!(PAYLOAD_MATERIAL_ID, "RIMGUI_MATERIAL_ID");
        assert_eq!(PAYLOAD_TEXTURE_ID, "RIMGUI_TEXTURE_ID");

        for tag in [
            PAYLOAD_ENTITY_ID,
            PAYLOAD_ASSET_PATH,
            PAYLOAD_MATERIAL_ID,
            PAYLOAD_TEXTURE_ID,
        ] {
            assert!(!tag.is_empty());
            assert!(tag.len() <= MAX_PAYLOAD_TYPE_LEN);
        }
    }

    #[test]
    fn entity_drag_drop_roundtrip() {
        let mut ctx = Context::new();
        let mut dd = DragDropContext::new();
        let src_id = Id(1001);
        let src_bb = Rect::from_pos_size(Vec2::new(20.0, 40.0), Vec2::new(90.0, 28.0));
        let dst_id = Id(2002);
        let dst_bb = Rect::from_pos_size(Vec2::new(180.0, 40.0), Vec2::new(120.0, 60.0));

        // Frame 1: activate source widget.
        prime_drag_source(&mut ctx, &mut dd, src_id, src_bb);
        assert!(!begin_entity_drag_source(&mut dd, &mut ctx, 42, "Hero Cube"));
        ctx.end();
        ctx.end_frame();

        // Frame 2: drag onto target; payload is active and inline (zero alloc).
        ctx.add_mouse_pos_event(220.0, 60.0);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        let stack_depth = ctx.current_window_stack.len();
        ctx.item_add(src_bb, src_id);
        assert!(begin_entity_drag_source(&mut dd, &mut ctx, 42, "Hero Cube"));
        assert_eq!(ctx.current_window_stack.len(), stack_depth);
        assert!(is_drag_drop_active(&dd));
        let payload = get_drag_drop_payload(&dd).expect("active entity payload expected");
        assert!(payload.is_data_type(PAYLOAD_ENTITY_ID));
        assert!(payload.is_inline());
        assert_eq!(payload.heap_capacity(), 0);
        assert_eq!(payload.read_u32_le(), Some(42));

        // First hover frame arbitrates the target and returns None.
        ctx.item_add(dst_bb, dst_id);
        assert!(accept_asset_drop(&mut dd, &mut ctx).is_none());
        assert!(accept_entity_drop(&mut dd, &mut ctx).is_none());
        assert!(!dd.within_target);
        ctx.end();
        ctx.end_frame();

        // Frame 3: release mouse over target -> entity ID delivered.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(dst_bb, dst_id);
        assert!(accept_asset_drop(&mut dd, &mut ctx).is_none());
        assert!(accept_material_drop(&mut dd, &mut ctx).is_none());
        assert!(accept_texture_drop(&mut dd, &mut ctx).is_none());
        assert_eq!(accept_entity_drop(&mut dd, &mut ctx), Some(42));
        assert!(!dd.within_target);
        ctx.end();
        ctx.end_frame();

        // Frame 4: drag state clears automatically.
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        assert!(!is_drag_drop_active(&dd));
    }

    #[test]
    fn asset_drag_drop_roundtrip_inline_and_long_path() {
        let mut ctx = Context::new();
        let mut dd = DragDropContext::new();
        let src_id = Id(3003);
        let src_bb = Rect::from_pos_size(Vec2::new(20.0, 40.0), Vec2::new(90.0, 28.0));
        let dst_id = Id(4004);
        let dst_bb = Rect::from_pos_size(Vec2::new(180.0, 40.0), Vec2::new(120.0, 60.0));

        for (path, expect_inline) in [
            ("hero.png", true),
            ("assets/materials/stone_albedo.mat", false),
        ] {
            prime_drag_source(&mut ctx, &mut dd, src_id, src_bb);
            assert!(!begin_asset_drag_source(&mut dd, &mut ctx, path, "Asset"));
            ctx.end();
            ctx.end_frame();

            // Frame 2: drag onto target.
            ctx.add_mouse_pos_event(220.0, 60.0);
            ctx.new_frame();
            drag_drop_new_frame(&mut dd, &ctx);
            setup_window(&mut ctx);
            ctx.item_add(src_bb, src_id);
            assert!(begin_asset_drag_source(&mut dd, &mut ctx, path, "Asset"));
            let payload = get_drag_drop_payload(&dd).expect("active asset payload expected");
            assert!(payload.is_data_type(PAYLOAD_ASSET_PATH));
            assert_eq!(payload.is_inline(), expect_inline);
            assert_eq!(payload.as_str(), Some(path));

            ctx.item_add(dst_bb, dst_id);
            assert!(accept_asset_drop(&mut dd, &mut ctx).is_none());
            ctx.end();
            ctx.end_frame();

            // Frame 3: release delivers exact path string.
            ctx.add_mouse_button_event(MouseButton::Left, false);
            ctx.new_frame();
            drag_drop_new_frame(&mut dd, &ctx);
            setup_window(&mut ctx);
            ctx.item_add(dst_bb, dst_id);
            assert!(accept_entity_drop(&mut dd, &mut ctx).is_none());
            assert_eq!(accept_asset_drop(&mut dd, &mut ctx), Some(path));
            assert!(!dd.within_target);
            ctx.end();
            ctx.end_frame();

            // Frame 4: reset for next iteration.
            ctx.new_frame();
            drag_drop_new_frame(&mut dd, &ctx);
            assert!(!is_drag_drop_active(&dd));
            ctx.end_frame();
        }
    }

    #[test]
    fn material_and_texture_drag_drop_roundtrip() {
        let mut ctx = Context::new();
        let mut dd = DragDropContext::new();
        let src_id = Id(5005);
        let src_bb = Rect::from_pos_size(Vec2::new(20.0, 40.0), Vec2::new(90.0, 28.0));
        let dst_id = Id(6006);
        let dst_bb = Rect::from_pos_size(Vec2::new(180.0, 40.0), Vec2::new(120.0, 60.0));

        // Material ID (u32) roundtrip.
        prime_drag_source(&mut ctx, &mut dd, src_id, src_bb);
        assert!(!begin_material_drag_source(&mut dd, &mut ctx, 77, "Gold"));
        ctx.end();
        ctx.end_frame();

        ctx.add_mouse_pos_event(220.0, 60.0);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(src_bb, src_id);
        assert!(begin_material_drag_source(&mut dd, &mut ctx, 77, "Gold"));
        let mat_payload = get_drag_drop_payload(&dd).unwrap();
        assert!(mat_payload.is_inline());
        assert_eq!(mat_payload.heap_capacity(), 0);
        ctx.item_add(dst_bb, dst_id);
        assert!(accept_material_drop(&mut dd, &mut ctx).is_none());
        ctx.end();
        ctx.end_frame();

        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(dst_bb, dst_id);
        assert_eq!(accept_material_drop(&mut dd, &mut ctx), Some(77));
        ctx.end();
        ctx.end_frame();

        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        ctx.end_frame();

        // Texture ID (u64) roundtrip.
        let tex_id: u64 = 0xDEAD_BEEF_CAFE_BABE;
        prime_drag_source(&mut ctx, &mut dd, src_id, src_bb);
        assert!(!begin_texture_drag_source(&mut dd, &mut ctx, tex_id, "Albedo"));
        ctx.end();
        ctx.end_frame();

        ctx.add_mouse_pos_event(220.0, 60.0);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(src_bb, src_id);
        assert!(begin_texture_drag_source(&mut dd, &mut ctx, tex_id, "Albedo"));
        let tex_payload = get_drag_drop_payload(&dd).unwrap();
        assert!(tex_payload.is_inline());
        assert_eq!(tex_payload.heap_capacity(), 0);
        ctx.item_add(dst_bb, dst_id);
        assert!(accept_texture_drop(&mut dd, &mut ctx).is_none());
        ctx.end();
        ctx.end_frame();

        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(dst_bb, dst_id);
        assert_eq!(accept_texture_drop(&mut dd, &mut ctx), Some(tex_id));
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn standalone_preview_tooltip_is_balanced_and_emits_vertices() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);

        // Safe no-op outside a frame scope.
        draw_drag_preview_tooltip(&mut ctx, "Ignored", ACCENT_ENTITY);

        ctx.new_frame();
        setup_window(&mut ctx);
        let stack_depth = ctx.current_window_stack.len();
        let vtx_before = total_vertices(&ctx);
        draw_drag_preview_tooltip(&mut ctx, "Sword.mesh", ACCENT_ASSET);
        assert_eq!(ctx.current_window_stack.len(), stack_depth);
        assert!(total_vertices(&ctx) > vtx_before);
        ctx.end();
        ctx.end_frame();
    }
}
