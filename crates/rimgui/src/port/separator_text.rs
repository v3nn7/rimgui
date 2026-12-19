// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use crate::context::Context;
use crate::types::{Col, Id, Rect, StyleVar, Vec2, find_rendered_text_end};

/// Computed geometry for a single [`separator_text`] / [`separator_text_ex`] widget.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SeparatorTextLayout {
    /// Full bounding box spanning from the cursor position to `work_rect.max.x`.
    pub bb: Rect,
    /// Minimum item size submitted to [`Context::item_size`] for auto-fit layout.
    pub min_size: Vec2,
    /// Baseline offset submitted to [`Context::item_size`].
    pub text_baseline_y: f32,
    /// Top-left draw position of the label (and optional `extra_w` slot).
    pub label_pos: Vec2,
    /// Top Y coordinate of the horizontal separator bar(s).
    pub line_y: f32,
    /// Effective clamped bar thickness (`>= 0.0`).
    pub thickness: f32,
    /// Horizontal `[x1, x2]` span of the left bar (or the full bar when empty).
    pub left_line: Option<(f32, f32)>,
    /// Horizontal `[x1, x2]` span of the right bar (only present when content exists).
    pub right_line: Option<(f32, f32)>,
    /// True when the label (plus `extra_w`) exceeds the available width and must be clipped.
    pub clip_text: bool,
}

/// Computes the exact layout geometry for a titled horizontal separator matching
/// Dear ImGui 1.89+'s `SeparatorTextEx` math.
///
/// Pure and allocation-free.
#[allow(clippy::too_many_arguments)]
pub fn calc_separator_text_layout(
    pos: Vec2,
    work_rect_max_x: f32,
    label_size: Vec2,
    has_label: bool,
    extra_w: f32,
    align: Vec2,
    padding: Vec2,
    border_size: f32,
    item_spacing_x: f32,
) -> SeparatorTextLayout {
    let extra_w = extra_w.max(0.0);
    let pad_x = padding.x.max(0.0);
    let pad_y = padding.y.max(0.0);
    let thickness = border_size.max(0.0);
    let align_x = align.x.clamp(0.0, 1.0);
    let align_y = align.y.clamp(0.0, 1.0);
    let gap_x = item_spacing_x.max(0.0);

    let content_w = if has_label { label_size.x } else { 0.0 } + extra_w;
    let has_content = content_w > 0.0;

    // Empty separators reserve zero minimum width so auto-fit windows do not expand
    // solely because of `separator_text_padding.x`.
    let min_size = Vec2::new(
        if has_content {
            content_w + pad_x * 2.0
        } else {
            0.0
        },
        (label_size.y + pad_y * 2.0).max(thickness),
    );

    let x_min = pos.x;
    let x_max = work_rect_max_x.max(x_min);
    let bb = Rect::from_coords(x_min, pos.y, x_max, pos.y + min_size.y);
    let avail_w = bb.width();

    // Vertical text placement matching Dear ImGui's `IM_TRUNC((h - label_h) * align_y + 0.99999f)`.
    let text_slack_y = (bb.height() - label_size.y).max(0.0);
    let text_baseline_y = (text_slack_y * align_y + 0.99999).trunc().min(text_slack_y);
    let label_pos_y = bb.min.y + text_baseline_y;

    // Center the horizontal bar(s) on the text (or on `bb` when there is no content),
    // clamping strictly inside `[bb.min.y, bb.max.y]`.
    let max_line_y = (bb.max.y - thickness).max(bb.min.y);
    let raw_line_center_y = if has_content {
        label_pos_y + label_size.y * 0.5
    } else {
        bb.min.y + bb.height() * 0.5
    };
    let line_y = (raw_line_center_y - thickness * 0.5)
        .floor()
        .clamp(bb.min.y, max_line_y);

    // Shrink horizontal padding symmetrically in narrow containers before clipping kicks in.
    let eff_pad_x = ((avail_w - content_w) * 0.5).clamp(0.0, pad_x);
    let inner_w = (avail_w - eff_pad_x * 2.0).max(0.0);
    let label_pos_x = (x_min + eff_pad_x + (inner_w - content_w).max(0.0) * align_x).floor();
    let label_pos = Vec2::new(label_pos_x, label_pos_y);

    let clip_text = has_content && content_w > avail_w;

    let (left_line, right_line) = if thickness <= 0.0 || avail_w <= 0.0 {
        (None, None)
    } else if !has_content {
        (Some((x_min, x_max)), None)
    } else {
        let sep1_x2 = (label_pos_x - gap_x).min(x_max);
        let left = if sep1_x2 > x_min {
            Some((x_min, sep1_x2))
        } else {
            None
        };

        let sep2_x1 = (label_pos_x + content_w + gap_x).max(x_min);
        let right = if x_max > sep2_x1 {
            Some((sep2_x1, x_max))
        } else {
            None
        };

        (left, right)
    };

    SeparatorTextLayout {
        bb,
        min_size,
        text_baseline_y,
        label_pos,
        line_y,
        thickness,
        left_line,
        right_line,
        clip_text,
    }
}

/// Renders a titled horizontal divider matching Dear ImGui 1.89+'s `ImGui::SeparatorText`.
///
/// Honors [`StyleVar::SeparatorTextAlign`], [`StyleVar::SeparatorTextPadding`],
/// [`StyleVar::SeparatorTextBorderSize`], [`Col::Separator`], and [`Col::Text`].
/// Any `##` or `###` suffix in `label` is stripped via [`find_rendered_text_end`].
/// An empty (or hidden-only) label draws a single continuous horizontal bar.
#[inline]
pub fn separator_text(ctx: &mut Context, label: &str) {
    let visible = find_rendered_text_end(label);
    separator_text_ex(ctx, Id::INVALID, visible, 0.0);
}

/// Lower-level titled separator matching Dear ImGui's `ImGui::SeparatorTextEx`.
///
/// `label` must already be the visible text slice (unlike [`separator_text`],
/// `##` / `###` suffixes are not stripped). `extra_w` reserves additional
/// horizontal space immediately after the label (for example, to host an icon).
/// Passing a valid `id` registers it in `ctx.last_item_data`.
pub fn separator_text_ex(ctx: &mut Context, id: Id, label: &str, extra_w: f32) {
    let (pos, work_rect_max_x) = {
        let win = ctx.current_window();
        if win.skip_items {
            return;
        }
        (win.dc.cursor_pos, win.work_rect.max.x)
    };

    let label_size = ctx.fonts.calc_text_size(label);
    let has_label = !label.is_empty();
    let layout = calc_separator_text_layout(
        pos,
        work_rect_max_x,
        label_size,
        has_label,
        extra_w,
        ctx.style.separator_text_align,
        ctx.style.separator_text_padding,
        ctx.style.separator_text_border_size,
        ctx.style.item_spacing.x,
    );

    ctx.item_size(layout.min_size, layout.text_baseline_y);
    if !ctx.item_add(layout.bb, id) {
        return;
    }

    let sep_col = ctx.get_color_u32(Col::Separator);
    let text_col = ctx.get_color_u32(Col::Text);
    let dl_idx = ctx.current_window().draw_list_idx;

    if layout.thickness > 0.0 {
        let y1 = layout.line_y;
        let y2 = y1 + layout.thickness;
        if let Some((x1, x2)) = layout.left_line {
            ctx.draw_lists[dl_idx].add_rect_filled(Vec2::new(x1, y1), Vec2::new(x2, y2), sep_col);
        }
        if let Some((x1, x2)) = layout.right_line {
            ctx.draw_lists[dl_idx].add_rect_filled(Vec2::new(x1, y1), Vec2::new(x2, y2), sep_col);
        }
    }

    if has_label {
        if layout.clip_text {
            ctx.draw_lists[dl_idx].push_clip_rect(layout.bb.min, layout.bb.max, true);
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                layout.label_pos,
                text_col,
                label,
            );
            ctx.draw_lists[dl_idx].pop_clip_rect();
        } else {
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                layout.label_pos,
                text_col,
                label,
            );
        }
    }
}

/// Convenience wrapper rendering [`separator_text`] with temporary overrides for
/// [`StyleVar::SeparatorTextAlign`], [`StyleVar::SeparatorTextPadding`], and
/// [`StyleVar::SeparatorTextBorderSize`].
pub fn separator_text_with_style(
    ctx: &mut Context,
    label: &str,
    align: Vec2,
    padding: Vec2,
    border_size: f32,
) {
    ctx.push_style_var_vec2(StyleVar::SeparatorTextAlign, align);
    ctx.push_style_var_vec2(StyleVar::SeparatorTextPadding, padding);
    ctx.push_style_var_float(StyleVar::SeparatorTextBorderSize, border_size);
    separator_text(ctx, label);
    ctx.pop_style_var(3);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::FontGlyph;
    use crate::types::Cond;

    fn begin_test_window(ctx: &mut Context, pos: Vec2, size: Vec2) {
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.new_frame();
        ctx.set_next_window_pos(pos, Cond::ALWAYS);
        ctx.set_next_window_size(size, Cond::ALWAYS);
        let open = ctx.begin("Test");
        assert!(open);
    }

    #[test]
    fn layout_left_center_right_alignment() {
        let pos = Vec2::new(10.0, 20.0);
        let max_x = 310.0; // width = 300
        let label_sz = Vec2::new(60.0, 13.0);
        let pad = Vec2::new(20.0, 3.0);

        let left = calc_separator_text_layout(
            pos,
            max_x,
            label_sz,
            true,
            0.0,
            Vec2::new(0.0, 0.5),
            pad,
            3.0,
            8.0,
        );
        assert_eq!(left.min_size, Vec2::new(100.0, 19.0));
        assert_eq!(left.label_pos, Vec2::new(30.0, 23.0));
        assert_eq!(left.line_y, 28.0);
        assert_eq!(left.left_line, Some((10.0, 22.0)));
        assert_eq!(left.right_line, Some((98.0, 310.0)));
        assert!(!left.clip_text);

        let center = calc_separator_text_layout(
            pos,
            max_x,
            label_sz,
            true,
            0.0,
            Vec2::new(0.5, 0.5),
            pad,
            3.0,
            8.0,
        );
        assert_eq!(center.label_pos, Vec2::new(130.0, 23.0));
        assert_eq!(center.left_line, Some((10.0, 122.0)));
        assert_eq!(center.right_line, Some((198.0, 310.0)));
        // Symmetric bar lengths on both sides.
        let (lx1, lx2) = center.left_line.unwrap();
        let (rx1, rx2) = center.right_line.unwrap();
        assert_eq!(lx2 - lx1, rx2 - rx1);

        let right = calc_separator_text_layout(
            pos,
            max_x,
            label_sz,
            true,
            0.0,
            Vec2::new(1.0, 0.5),
            pad,
            3.0,
            8.0,
        );
        assert_eq!(right.label_pos, Vec2::new(230.0, 23.0));
        assert_eq!(right.left_line, Some((10.0, 222.0)));
        assert_eq!(right.right_line, Some((298.0, 310.0)));
    }

    #[test]
    fn layout_zero_padding_flushes_to_edge() {
        let left = calc_separator_text_layout(
            Vec2::new(0.0, 0.0),
            200.0,
            Vec2::new(50.0, 13.0),
            true,
            0.0,
            Vec2::new(0.0, 0.5),
            Vec2::ZERO,
            2.0,
            8.0,
        );
        assert_eq!(left.label_pos.x, 0.0);
        assert_eq!(left.left_line, None);
        assert_eq!(left.right_line, Some((58.0, 200.0)));

        let right = calc_separator_text_layout(
            Vec2::new(0.0, 0.0),
            200.0,
            Vec2::new(50.0, 13.0),
            true,
            0.0,
            Vec2::new(1.0, 0.5),
            Vec2::ZERO,
            2.0,
            8.0,
        );
        assert_eq!(right.label_pos.x, 150.0);
        assert_eq!(right.left_line, Some((0.0, 142.0)));
        assert_eq!(right.right_line, None);
    }

    #[test]
    fn layout_empty_label_draws_single_continuous_line() {
        let layout = calc_separator_text_layout(
            Vec2::new(12.0, 30.0),
            212.0,
            Vec2::new(0.0, 13.0),
            false,
            0.0,
            Vec2::new(0.0, 0.5),
            Vec2::new(20.0, 3.0),
            3.0,
            8.0,
        );
        assert_eq!(layout.min_size.x, 0.0);
        assert_eq!(layout.left_line, Some((12.0, 212.0)));
        assert_eq!(layout.right_line, None);
        assert!(!layout.clip_text);
    }

    #[test]
    fn layout_extra_width_splits_line_without_label() {
        let layout = calc_separator_text_layout(
            Vec2::new(0.0, 0.0),
            200.0,
            Vec2::new(0.0, 13.0),
            false,
            24.0,
            Vec2::new(0.0, 0.5),
            Vec2::new(20.0, 3.0),
            3.0,
            8.0,
        );
        assert_eq!(layout.min_size.x, 64.0);
        assert_eq!(layout.left_line, Some((0.0, 12.0)));
        assert_eq!(layout.right_line, Some((52.0, 200.0)));
    }

    #[test]
    fn layout_narrow_container_shrinks_padding_and_clips() {
        // Fits content (60) inside width (70) with shrunk symmetric padding (5 each).
        let tight = calc_separator_text_layout(
            Vec2::new(0.0, 0.0),
            70.0,
            Vec2::new(60.0, 13.0),
            true,
            0.0,
            Vec2::new(0.0, 0.5),
            Vec2::new(20.0, 3.0),
            3.0,
            8.0,
        );
        assert_eq!(tight.label_pos.x, 5.0);
        assert_eq!(tight.left_line, None);
        assert_eq!(tight.right_line, None);
        assert!(!tight.clip_text);

        // Narrower than content -> pad shrinks to 0 and clipping activates.
        let clipped = calc_separator_text_layout(
            Vec2::new(0.0, 0.0),
            40.0,
            Vec2::new(60.0, 13.0),
            true,
            0.0,
            Vec2::new(0.5, 0.5),
            Vec2::new(20.0, 3.0),
            3.0,
            8.0,
        );
        assert_eq!(clipped.label_pos.x, 0.0);
        assert!(clipped.clip_text);
        assert_eq!(clipped.left_line, None);
        assert_eq!(clipped.right_line, None);
    }

    #[test]
    fn layout_vertical_alignment_and_thick_border() {
        let top = calc_separator_text_layout(
            Vec2::new(0.0, 10.0),
            200.0,
            Vec2::new(40.0, 13.0),
            true,
            0.0,
            Vec2::new(0.0, 0.0),
            Vec2::new(20.0, 3.0),
            3.0,
            8.0,
        );
        assert_eq!(top.text_baseline_y, 0.0);
        assert_eq!(top.label_pos.y, 10.0);
        assert!(top.line_y >= top.bb.min.y && top.line_y + top.thickness <= top.bb.max.y);

        let bottom = calc_separator_text_layout(
            Vec2::new(0.0, 10.0),
            200.0,
            Vec2::new(40.0, 13.0),
            true,
            0.0,
            Vec2::new(0.0, 1.0),
            Vec2::new(20.0, 3.0),
            3.0,
            8.0,
        );
        assert_eq!(bottom.text_baseline_y, 6.0);
        assert_eq!(bottom.label_pos.y, 16.0);
        assert!(bottom.line_y >= bottom.bb.min.y && bottom.line_y + bottom.thickness <= bottom.bb.max.y);

        // Border thicker than label + 2 * padding expands `min_size.y` and keeps bar inside `bb`.
        let thick = calc_separator_text_layout(
            Vec2::new(0.0, 0.0),
            200.0,
            Vec2::new(40.0, 13.0),
            true,
            0.0,
            Vec2::new(0.0, 0.5),
            Vec2::new(20.0, 3.0),
            24.0,
            8.0,
        );
        assert_eq!(thick.min_size.y, 24.0);
        assert_eq!(thick.line_y, 0.0);
        assert_eq!(thick.bb.height(), 24.0);
    }

    #[test]
    fn layout_zero_border_size_and_degenerate_work_rect() {
        let no_line = calc_separator_text_layout(
            Vec2::new(0.0, 0.0),
            200.0,
            Vec2::new(40.0, 13.0),
            true,
            0.0,
            Vec2::new(0.0, 0.5),
            Vec2::new(20.0, 3.0),
            0.0,
            8.0,
        );
        assert_eq!(no_line.left_line, None);
        assert_eq!(no_line.right_line, None);

        let degenerate = calc_separator_text_layout(
            Vec2::new(100.0, 20.0),
            50.0,
            Vec2::new(40.0, 13.0),
            true,
            0.0,
            Vec2::new(0.0, 0.5),
            Vec2::new(20.0, 3.0),
            3.0,
            8.0,
        );
        assert_eq!(degenerate.bb.width(), 0.0);
        assert_eq!(degenerate.left_line, None);
        assert_eq!(degenerate.right_line, None);
        assert!(degenerate.clip_text);
    }

    #[test]
    fn separator_text_emits_two_bars_and_advances_cursor() {
        let mut ctx = Context::new();
        begin_test_window(&mut ctx, Vec2::new(10.0, 10.0), Vec2::new(300.0, 200.0));

        let dl_idx = ctx.current_window().draw_list_idx;
        let cursor_before = ctx.current_window().dc.cursor_pos;
        let work_max_x = ctx.current_window().work_rect.max.x;
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        let idx_before = ctx.draw_lists[dl_idx].idx_buffer.len();

        separator_text(&mut ctx, "Section");

        let vtx_added = ctx.draw_lists[dl_idx].vtx_buffer.len() - vtx_before;
        let idx_added = ctx.draw_lists[dl_idx].idx_buffer.len() - idx_before;
        // Default font atlas has no glyphs, so only the 2 horizontal bar quads are emitted.
        assert_eq!(vtx_added, 8);
        assert_eq!(idx_added, 12);

        let verts = &ctx.draw_lists[dl_idx].vtx_buffer[vtx_before..];
        assert_eq!(verts[0].pos[0], cursor_before.x);
        assert_eq!(verts[6].pos[0], work_max_x);
        assert_eq!(verts[2].pos[1] - verts[0].pos[1], ctx.style.separator_text_border_size);

        let expected_h = ctx.fonts.font_size + ctx.style.separator_text_padding.y * 2.0;
        assert_eq!(
            ctx.current_window().dc.cursor_pos.y,
            (cursor_before.y + expected_h + ctx.style.item_spacing.y).floor()
        );
        assert_eq!(ctx.last_item_data.rect.min, cursor_before);
        assert_eq!(ctx.last_item_data.rect.max.x, work_max_x);

        ctx.end();
        let data = ctx.render();
        assert!(data.valid);
    }

    #[test]
    fn separator_text_strips_double_hash_and_hidden_only() {
        let mut ctx = Context::new();
        begin_test_window(&mut ctx, Vec2::new(10.0, 10.0), Vec2::new(300.0, 200.0));

        let dl_idx = ctx.current_window().draw_list_idx;

        // Hidden-only label emits a single continuous horizontal bar.
        let vtx0 = ctx.draw_lists[dl_idx].vtx_buffer.len();
        separator_text(&mut ctx, "##hidden_only");
        assert_eq!(ctx.draw_lists[dl_idx].vtx_buffer.len() - vtx0, 4);

        // "Title##suffix" renders identically to "Title".
        let vtx1 = ctx.draw_lists[dl_idx].vtx_buffer.len();
        separator_text(&mut ctx, "Title##suffix");
        let bar_a_right = ctx.draw_lists[dl_idx].vtx_buffer[vtx1 + 1].pos[0];
        let bar_b_left = ctx.draw_lists[dl_idx].vtx_buffer[vtx1 + 4].pos[0];

        let vtx2 = ctx.draw_lists[dl_idx].vtx_buffer.len();
        separator_text(&mut ctx, "Title");
        assert_eq!(ctx.draw_lists[dl_idx].vtx_buffer[vtx2 + 1].pos[0], bar_a_right);
        assert_eq!(ctx.draw_lists[dl_idx].vtx_buffer[vtx2 + 4].pos[0], bar_b_left);

        ctx.end();
        let _ = ctx.render();
    }

    #[test]
    fn separator_text_with_style_restores_style_stack() {
        let mut ctx = Context::new();
        begin_test_window(&mut ctx, Vec2::new(10.0, 10.0), Vec2::new(300.0, 200.0));

        let prev_align = ctx.style.separator_text_align;
        let prev_pad = ctx.style.separator_text_padding;
        let prev_border = ctx.style.separator_text_border_size;
        let prev_stack_len = ctx.style_var_stack.len();

        let dl_idx = ctx.current_window().draw_list_idx;
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        separator_text_with_style(
            &mut ctx,
            "Custom",
            Vec2::new(0.5, 0.5),
            Vec2::new(10.0, 4.0),
            5.0,
        );
        let verts = &ctx.draw_lists[dl_idx].vtx_buffer[vtx_before..];
        assert_eq!(verts.len(), 8);
        assert_eq!(verts[2].pos[1] - verts[0].pos[1], 5.0);

        assert_eq!(ctx.style.separator_text_align, prev_align);
        assert_eq!(ctx.style.separator_text_padding, prev_pad);
        assert_eq!(ctx.style.separator_text_border_size, prev_border);
        assert_eq!(ctx.style_var_stack.len(), prev_stack_len);

        ctx.end();
        let _ = ctx.render();
    }

    #[test]
    fn separator_text_ex_sets_id_and_renders_glyphs() {
        let mut ctx = Context::new();
        ctx.fonts.tex_id = 1;
        ctx.fonts.glyphs.insert(
            'A',
            FontGlyph {
                codepoint: 'A',
                advance_x: 8.0,
                x0: 0.0,
                y0: 0.0,
                x1: 7.0,
                y1: 11.0,
                u0: 0.0,
                v0: 0.0,
                u1: 0.5,
                v1: 0.5,
            },
        );

        begin_test_window(&mut ctx, Vec2::new(10.0, 10.0), Vec2::new(300.0, 200.0));
        let dl_idx = ctx.current_window().draw_list_idx;
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        let custom_id = Id(0x1234);

        separator_text_ex(&mut ctx, custom_id, "AA", 0.0);

        assert_eq!(ctx.last_item_data.id, custom_id);
        // 2 separator bars (8 verts) + 2 glyph quads for "AA" (8 verts).
        assert_eq!(ctx.draw_lists[dl_idx].vtx_buffer.len() - vtx_before, 16);

        ctx.end();
        let _ = ctx.render();
    }

    #[test]
    fn separator_text_respects_skip_items_and_reuses_buffers() {
        let mut ctx = Context::new();

        // Warmup frame.
        begin_test_window(&mut ctx, Vec2::new(10.0, 10.0), Vec2::new(300.0, 200.0));
        let widx = ctx.current_window_idx.as_usize();
        let dl_idx = ctx.current_window().draw_list_idx;
        separator_text(&mut ctx, "Warmup");
        ctx.end();
        let _ = ctx.render();

        let vtx_cap = ctx.draw_lists[dl_idx].vtx_buffer.capacity();
        let idx_cap = ctx.draw_lists[dl_idx].idx_buffer.capacity();

        // Second frame performs no extra buffer reallocations.
        begin_test_window(&mut ctx, Vec2::new(10.0, 10.0), Vec2::new(300.0, 200.0));
        separator_text(&mut ctx, "Warmup");
        ctx.end();
        let _ = ctx.render();
        assert_eq!(ctx.draw_lists[dl_idx].vtx_buffer.capacity(), vtx_cap);
        assert_eq!(ctx.draw_lists[dl_idx].idx_buffer.capacity(), idx_cap);

        // Collapsed window sets `skip_items = true`; separator must emit nothing.
        ctx.windows[widx].collapsed = true;
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 200.0), Cond::ALWAYS);
        assert!(!ctx.begin("Test"));
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        separator_text(&mut ctx, "Hidden");
        assert_eq!(ctx.draw_lists[dl_idx].vtx_buffer.len(), vtx_before);
        ctx.end();
        let _ = ctx.render();
    }
}
