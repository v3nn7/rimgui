// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use core::fmt::Write as _;

use crate::context::Context;
use crate::types::{Col, Cond, StackFmt, Vec2, WindowFlags, im_col32};
use crate::widgets::{checkbox, collapsing_header_ex, separator, text, text_colored, text_disabled};

/// Interactive configuration state for [`show_metrics_window`].
#[derive(Copy, Clone, Debug, Default)]
pub struct MetricsWindowState {
    pub show_window_rects: bool,
    pub show_clip_rects: bool,
    pub show_table_bounds: bool,
    pub show_mouse_crosshair: bool,
}

/// Dear ImGui-equivalent Metrics/Debugger window with live wireframe overlays
/// drawn on `foreground_draw_list`. Zero heap allocations per frame.
pub fn show_metrics_window(
    ctx: &mut Context,
    open: &mut bool,
    state: &mut MetricsWindowState,
) {
    if !*open {
        return;
    }

    ctx.set_next_window_pos(Vec2::new(620.0, 220.0), Cond::FIRST_USE_EVER);
    ctx.set_next_window_size(Vec2::new(320.0, 420.0), Cond::FIRST_USE_EVER);

    let expanded = ctx.begin_ex("RimGui Metrics/Debugger", Some(open), WindowFlags::NONE);
    if !expanded {
        ctx.end();
        emit_overlays(ctx, state);
        return;
    }

    let mut buf = StackFmt::<128>::new();
    let fps = if ctx.io.delta_time > 0.0 {
        1.0 / ctx.io.delta_time
    } else {
        0.0
    };
    let _ = write!(&mut buf, "Frame: {} ({:.1} FPS)", ctx.frame_count, fps);
    text(ctx, buf.as_str());

    let (vtx_len, idx_len, cmd_len) = {
        let mut v = 0usize;
        let mut i = 0usize;
        let mut c = 0usize;
        for dl in &ctx.draw_lists {
            v += dl.vtx_buffer.len();
            i += dl.idx_buffer.len();
            c += dl.cmd_buffer.len();
        }
        (v, i, c)
    };
    buf.clear();
    let _ = write!(&mut buf, "Draw: {vtx_len} vtx, {idx_len} idx, {cmd_len} cmds");
    text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "Windows: {} | Tables: {}",
        ctx.windows.len(),
        ctx.tables.len()
    );
    text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "HoveredID: 0x{:08X} | ActiveID: 0x{:08X}",
        ctx.hovered_id.raw(),
        ctx.active_id.raw()
    );
    text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "Capture: mouse={} kb={} text={}",
        u8::from(ctx.io.want_capture_mouse),
        u8::from(ctx.io.want_capture_keyboard),
        u8::from(ctx.io.want_text_input)
    );
    text_disabled(ctx, buf.as_str());

    separator(ctx);
    checkbox(ctx, "Show Window Rects", &mut state.show_window_rects);
    checkbox(ctx, "Show Clip Rects", &mut state.show_clip_rects);
    checkbox(ctx, "Show Table Bounds", &mut state.show_table_bounds);
    checkbox(ctx, "Show Mouse Crosshair", &mut state.show_mouse_crosshair);

    if collapsing_header_ex(ctx, "Windows (Z-order)", true) {
        let count = ctx.windows_focus_order.len();
        for z in 0..count {
            let widx = ctx.windows_focus_order[z];
            let (pos, size, active, collapsed, is_nav) = {
                let w = &ctx.windows[widx.as_usize()];
                (
                    w.pos,
                    w.size,
                    w.active,
                    w.collapsed,
                    ctx.nav_window_idx == widx,
                )
            };
            buf.clear();
            let _ = write!(&mut buf, "[{z}] ");
            let win_name = &ctx.windows[widx.as_usize()].name;
            let mut end = win_name.len().min(24);
            while end > 0 && !win_name.is_char_boundary(end) {
                end -= 1;
            }
            let _ = write!(&mut buf, "{}", &win_name[..end]);
            let _ = write!(
                &mut buf,
                " ({:.0},{:.0}) {:.0}x{:.0}{}",
                pos.x,
                pos.y,
                size.x,
                size.y,
                if collapsed { " [C]" } else { "" }
            );
            if is_nav {
                let col = ctx.get_color_u32(Col::CheckMark);
                text_colored(ctx, col, buf.as_str());
            } else if active {
                text(ctx, buf.as_str());
            } else {
                text_disabled(ctx, buf.as_str());
            }
        }
    }

    if collapsing_header_ex(ctx, "Tables", false) {
        let tcount = ctx.tables.len();
        for ti in 0..tcount {
            let (id, cols, rows, rect) = {
                let t = &ctx.tables[ti];
                (t.id, t.columns_count, t.current_row + 1, t.outer_rect)
            };
            buf.clear();
            let _ = write!(
                &mut buf,
                "0x{:08X}: {}c x {}r ({:.0}x{:.0})",
                id.raw(),
                cols,
                rows.max(0),
                rect.width(),
                rect.height()
            );
            text(ctx, buf.as_str());
        }
    }

    ctx.end();
    emit_overlays(ctx, state);
}

fn emit_overlays(ctx: &mut Context, state: &MetricsWindowState) {
    let win_col = im_col32(0, 255, 80, 210);
    let clip_col = im_col32(255, 0, 255, 210);
    let tbl_col = im_col32(0, 220, 255, 210);
    let mouse_col = im_col32(255, 230, 0, 230);

    if state.show_window_rects || state.show_clip_rects {
        let count = ctx.windows_focus_order.len();
        for i in 0..count {
            let widx = ctx.windows_focus_order[i];
            let (active, hidden, outer, inner_clip) = {
                let w = &ctx.windows[widx.as_usize()];
                (w.active, w.hidden, w.outer_rect_clipped, w.inner_clip_rect)
            };
            if !active || hidden {
                continue;
            }
            if state.show_window_rects {
                ctx.foreground_draw_list
                    .add_rect(outer.min, outer.max, win_col);
            }
            if state.show_clip_rects && !inner_clip.is_empty() {
                ctx.foreground_draw_list
                    .add_rect(inner_clip.min, inner_clip.max, clip_col);
            }
        }
    }

    if state.show_table_bounds {
        let tcount = ctx.tables.len();
        for ti in 0..tcount {
            let (last_frame, rect) = {
                let t = &ctx.tables[ti];
                (t.last_frame_active, t.outer_rect)
            };
            if last_frame == ctx.frame_count && !rect.is_empty() {
                ctx.foreground_draw_list
                    .add_rect(rect.min, rect.max, tbl_col);
            }
        }
    }

    if state.show_mouse_crosshair && ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) {
        let p = ctx.io.mouse_pos;
        ctx.foreground_draw_list.add_line(
            Vec2::new(p.x - 10.0, p.y),
            Vec2::new(p.x + 10.0, p.y),
            mouse_col,
            1.0,
        );
        ctx.foreground_draw_list.add_line(
            Vec2::new(p.x, p.y - 10.0),
            Vec2::new(p.x, p.y + 10.0),
            mouse_col,
            1.0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo::{DemoWindowState, show_demo_window};

    #[test]
    fn metrics_window_and_overlays_emit_valid_foreground_geometry() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        ctx.add_mouse_pos_event(250.0, 180.0);
        let mut demo_open = true;
        let mut demo_state = DemoWindowState::new();
        let mut metrics_open = true;
        let mut metrics_state = MetricsWindowState {
            show_window_rects: true,
            show_clip_rects: true,
            show_table_bounds: true,
            show_mouse_crosshair: true,
        };

        ctx.new_frame();
        show_demo_window(&mut ctx, &mut demo_open, &mut demo_state);
        show_metrics_window(&mut ctx, &mut metrics_open, &mut metrics_state);
        let dd = ctx.render();
        assert!(dd.valid);
        assert!(!ctx.foreground_draw_list.vtx_buffer.is_empty());
        assert!(!ctx.foreground_draw_list.idx_buffer.is_empty());
    }
}
