// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use crate::context::Context;
use crate::types::{
    ButtonFlags, Col, Cond, DrawFlags, Id, LayoutType, Rect, Vec2, WindowFlags,
    find_rendered_text_end,
};
use crate::widgets::{button_behavior, selectable_ex};

// ---------------------------------------------------------------------------
// TabBar state stored in Context::tab_bars
// ---------------------------------------------------------------------------

/// Persistent state for a Dear ImGui-equivalent tab bar (`ImGuiTabBar`).
#[derive(Clone, Debug)]
pub struct TabBar {
    pub id: Id,
    pub selected_tab_id: Id,
    pub next_selected_tab_id: Id,
    pub bar_rect: Rect,
    pub curr_tab_x: f32,
    pub tab_height: f32,
    pub last_frame_active: i32,
    pub backup_cursor_pos: Vec2,
    pub backup_clip_rect: Rect,
}

impl TabBar {
    pub fn new(id: Id) -> Self {
        Self {
            id,
            selected_tab_id: Id::INVALID,
            next_selected_tab_id: Id::INVALID,
            bar_rect: Rect::ZERO,
            curr_tab_x: 0.0,
            tab_height: 0.0,
            last_frame_active: -1,
            backup_cursor_pos: Vec2::ZERO,
            backup_clip_rect: Rect::ZERO,
        }
    }
}

/// Saved window layout state while emitting items inside `begin_menu_bar`.
#[derive(Copy, Clone, Debug, Default)]
pub struct MenuBarBackup {
    pub cursor_pos: Vec2,
    pub cursor_max_pos: Vec2,
    pub work_rect: Rect,
    pub clip_rect: Rect,
    pub layout_type: LayoutType,
    pub item_spacing_x: f32,
}

// ---------------------------------------------------------------------------
// TabBar API (BeginTabBar / EndTabBar / BeginTabItem / EndTabItem)
// ---------------------------------------------------------------------------

/// Begins a tab bar strip (`ImGui::BeginTabBar`).
pub fn begin_tab_bar(ctx: &mut Context, str_id: &str) -> bool {
    let (id, pos, clip_rect, dl_idx) = {
        let win = ctx.current_window();
        if win.skip_items {
            return false;
        }
        (
            win.get_id_str(str_id),
            win.dc.cursor_pos,
            win.clip_rect,
            win.draw_list_idx,
        )
    };
    let avail_w = ctx.get_content_region_avail().x.max(1.0);
    let tab_h = ctx.get_frame_height();
    let frame_count = ctx.frame_count;

    let tb_idx = if let Some(&idx) = ctx.tab_bars_by_id.get(&id) {
        idx
    } else {
        let idx = ctx.tab_bars.len();
        ctx.tab_bars.push(TabBar::new(id));
        ctx.tab_bars_by_id.insert(id, idx);
        idx
    };

    let tb = &mut ctx.tab_bars[tb_idx];
    if tb.next_selected_tab_id.is_valid() {
        tb.selected_tab_id = tb.next_selected_tab_id;
        tb.next_selected_tab_id = Id::INVALID;
    }
    tb.bar_rect = Rect::from_pos_size(pos, Vec2::new(avail_w, tab_h));
    tb.curr_tab_x = pos.x;
    tb.tab_height = tab_h;
    tb.last_frame_active = frame_count;
    tb.backup_cursor_pos = pos;
    tb.backup_clip_rect = clip_rect;

    // Draw baseline separator beneath the tab strip.
    let border_col = ctx.get_color_u32(Col::TabSelected);
    ctx.draw_lists[dl_idx].add_line(
        Vec2::new(pos.x, pos.y + tab_h),
        Vec2::new(pos.x + avail_w, pos.y + tab_h),
        border_col,
        2.0,
    );

    ctx.current_tab_bar_stack.push(tb_idx);
    true
}

/// Ends the current tab bar and positions the layout cursor below it (`ImGui::EndTabBar`).
pub fn end_tab_bar(ctx: &mut Context) {
    let tb_idx = ctx
        .current_tab_bar_stack
        .pop()
        .expect("end_tab_bar() called without matching begin_tab_bar()");
    let tb_rect = ctx.tab_bars[tb_idx].bar_rect;
    let spacing_y = ctx.style.item_spacing.y;
    let win = ctx.current_window_mut();
    win.dc.cursor_pos = Vec2::new(tb_rect.min.x, tb_rect.max.y + spacing_y + 1.0);
    win.dc.cursor_max_pos.x = win.dc.cursor_max_pos.x.max(tb_rect.max.x);
    win.dc.cursor_max_pos.y = win.dc.cursor_max_pos.y.max(win.dc.cursor_pos.y);
}

/// Renders a single tab item inside a tab bar (`ImGui::BeginTabItem`).
///
/// Returns `true` if this tab is currently selected; pair with [`end_tab_item`].
pub fn begin_tab_item(ctx: &mut Context, label: &str) -> bool {
    let Some(&tb_idx) = ctx.current_tab_bar_stack.last() else {
        return false;
    };
    let win = ctx.current_window();
    let id = win.get_id_str(label);
    let visible = find_rendered_text_end(label);
    let label_sz = ctx.fonts.calc_text_size(visible);
    let fp = ctx.style.frame_padding;
    let tab_w = (label_sz.x + fp.x * 2.5).max(40.0);

    let (x, y, h, selected) = {
        let tb = &mut ctx.tab_bars[tb_idx];
        if !tb.selected_tab_id.is_valid() {
            tb.selected_tab_id = id;
        }
        let x = tb.curr_tab_x;
        let y = tb.bar_rect.min.y;
        let h = tb.tab_height;
        tb.curr_tab_x += tab_w + 2.0;
        (x, y, h, tb.selected_tab_id == id)
    };

    let bb = Rect::from_pos_size(Vec2::new(x, y), Vec2::new(tab_w, h));
    let (pressed, hovered, _held) = button_behavior(ctx, bb, id, ButtonFlags::PRESSED_ON_CLICK);
    if pressed {
        // Defer switch to next frame so at most one tab body renders per frame (1:1 Dear ImGui).
        ctx.tab_bars[tb_idx].next_selected_tab_id = id;
    }

    let bg_col = ctx.get_color_u32(if selected {
        Col::TabSelected
    } else if hovered {
        Col::TabHovered
    } else {
        Col::Tab
    });
    let text_col = ctx.get_color_u32(Col::Text);
    let rounding = ctx.style.tab_rounding;
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        bb.min,
        bb.max,
        bg_col,
        rounding,
        DrawFlags::ROUND_CORNERS_TOP,
    );
    if selected {
        let overline_col = ctx.get_color_u32(Col::TabSelectedOverline);
        let inset = (rounding * 0.5).floor();
        ctx.draw_lists[dl_idx].add_rect_filled(
            Vec2::new(bb.min.x + inset, bb.min.y),
            Vec2::new(bb.max.x - inset, bb.min.y + 2.0),
            overline_col,
        );
    }

    let text_pos = Vec2::new(
        bb.min.x + (bb.width() - label_sz.x) * 0.5,
        bb.min.y + fp.y,
    )
    .floor();
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, text_pos, text_col, visible);

    if selected {
        let bar_rect = ctx.tab_bars[tb_idx].bar_rect;
        let spacing_y = ctx.style.item_spacing.y;
        let win = ctx.current_window_mut();
        win.dc.cursor_pos = Vec2::new(bar_rect.min.x, bar_rect.max.y + spacing_y + 1.0);
        true
    } else {
        false
    }
}

/// Closes a selected tab item scope (`ImGui::EndTabItem`).
#[inline]
pub fn end_tab_item(ctx: &mut Context) {
    if let Some(&tb_idx) = ctx.current_tab_bar_stack.last() {
        let max_y = ctx.current_window().dc.cursor_max_pos.y;
        let tb = &mut ctx.tab_bars[tb_idx];
        tb.bar_rect.max.y = tb.bar_rect.max.y.max(max_y);
    }
}

// ---------------------------------------------------------------------------
// MenuBar API (BeginMenuBar / EndMenuBar / BeginMenu / EndMenu / MenuItem)
// ---------------------------------------------------------------------------

/// Begins a menu bar inside a window created with [`WindowFlags::MENU_BAR`]
/// (`ImGui::BeginMenuBar`).
pub fn begin_menu_bar(ctx: &mut Context) -> bool {
    let (has_flag, skipped, menu_rect, backup, dl_idx) = {
        let win = ctx.current_window();
        (
            win.flags.contains(WindowFlags::MENU_BAR),
            win.skip_items,
            win.menu_bar_rect(),
            MenuBarBackup {
                cursor_pos: win.dc.cursor_pos,
                cursor_max_pos: win.dc.cursor_max_pos,
                work_rect: win.work_rect,
                clip_rect: win.clip_rect,
                layout_type: win.dc.layout_type,
                item_spacing_x: ctx.style.item_spacing.x,
            },
            win.draw_list_idx,
        )
    };
    if !has_flag || skipped || menu_rect.is_empty() {
        return false;
    }

    let bg_col = ctx.get_color_u32(Col::MenuBarBg);
    ctx.draw_lists[dl_idx].add_rect_filled(menu_rect.min, menu_rect.max, bg_col);
    ctx.draw_lists[dl_idx].push_clip_rect(menu_rect.min, menu_rect.max, false);

    let fp = ctx.style.frame_padding;
    let win = ctx.current_window_mut();
    win.work_rect = menu_rect;
    win.clip_rect = menu_rect;
    win.dc.layout_type = LayoutType::Horizontal;
    win.dc.cursor_pos = Vec2::new(menu_rect.min.x + fp.x, menu_rect.min.y);
    win.dc.cursor_max_pos = win.dc.cursor_pos;
    ctx.menu_bar_stack.push(backup);
    true
}

/// Ends the current window menu bar (`ImGui::EndMenuBar`).
pub fn end_menu_bar(ctx: &mut Context) {
    let backup = ctx
        .menu_bar_stack
        .pop()
        .expect("end_menu_bar() called without matching begin_menu_bar()");
    let dl_idx = ctx.current_window().draw_list_idx;
    ctx.draw_lists[dl_idx].pop_clip_rect();

    let win = ctx.current_window_mut();
    win.dc.cursor_pos = backup.cursor_pos;
    win.dc.cursor_max_pos = backup.cursor_max_pos;
    win.work_rect = backup.work_rect;
    win.clip_rect = backup.clip_rect;
    win.dc.layout_type = backup.layout_type;
}

/// Begins a dropdown menu button inside a menu bar (`ImGui::BeginMenu`).
pub fn begin_menu(ctx: &mut Context, label: &str) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let visible = find_rendered_text_end(label);
    let label_sz = ctx.fonts.calc_text_size(visible);
    let fp = ctx.style.frame_padding;
    let pos = win.dc.cursor_pos;
    let h = ctx.get_frame_height();
    let size = Vec2::new(label_sz.x + fp.x * 2.0, h);
    let bb = Rect::from_pos_size(pos, size);
    ctx.item_size(size, fp.y);
    if !ctx.item_add(bb, id) {
        return false;
    }

    let (pressed, hovered, _held) = button_behavior(ctx, bb, id, ButtonFlags::PRESSED_ON_CLICK);
    let open = ctx.is_popup_open_id(id);
    if pressed {
        if open {
            ctx.close_current_popup();
        } else {
            ctx.open_popup_id(id);
        }
    }

    let dl_idx = ctx.current_window().draw_list_idx;
    if hovered || open {
        let bg = ctx.get_color_u32(if open {
            Col::HeaderActive
        } else {
            Col::HeaderHovered
        });
        ctx.draw_lists[dl_idx].add_rect_filled(bb.min, bb.max, bg);
    }
    let text_col = ctx.get_color_u32(Col::Text);
    ctx.draw_lists[dl_idx].add_text_with_atlas(
        &ctx.fonts,
        Vec2::new(bb.min.x + fp.x, bb.min.y + fp.y),
        text_col,
        visible,
    );

    if !ctx.is_popup_open_id(id) {
        return false;
    }
    ctx.set_next_window_pos(bb.bl(), Cond::ALWAYS);
    ctx.begin_popup_ex_id(id, label, WindowFlags::NONE)
}

#[inline]
pub fn end_menu(ctx: &mut Context) {
    ctx.end_popup();
}

/// Renders a clickable menu item row inside a menu or popup (`ImGui::MenuItem`).
pub fn menu_item(ctx: &mut Context, label: &str, selected: bool) -> bool {
    let pressed = selectable_ex(ctx, label, selected, Vec2::new(140.0, 0.0));
    if pressed {
        ctx.close_current_popup();
    }
    pressed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MouseButton;
    use crate::widgets::text;

    #[test]
    fn tab_bar_selects_first_tab_and_switches_on_click() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        // Frame 1: Tab A is auto-selected; capture Tab B hit position.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), Cond::ALWAYS);
        ctx.begin("TabWin");
        assert!(begin_tab_bar(&mut ctx, "MainTabs"));
        let a_open = begin_tab_item(&mut ctx, "Alpha");
        if a_open {
            text(&mut ctx, "Alpha body");
            end_tab_item(&mut ctx);
        }
        let b_open = begin_tab_item(&mut ctx, "Beta");
        let tb_idx = *ctx.current_tab_bar_stack.last().unwrap();
        let tab_b_click = Vec2::new(
            ctx.tab_bars[tb_idx].curr_tab_x - 16.0,
            ctx.tab_bars[tb_idx].bar_rect.center().y,
        );
        if b_open {
            end_tab_item(&mut ctx);
        }
        end_tab_bar(&mut ctx);
        ctx.end();
        ctx.render();
        assert!(a_open);
        assert!(!b_open);

        // Frame 2: click Beta tab (queues switch via next_selected_tab_id).
        ctx.add_mouse_pos_event(tab_b_click.x, tab_b_click.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("TabWin");
        begin_tab_bar(&mut ctx, "MainTabs");
        let a2 = begin_tab_item(&mut ctx, "Alpha");
        if a2 {
            end_tab_item(&mut ctx);
        }
        let b2 = begin_tab_item(&mut ctx, "Beta");
        if b2 {
            end_tab_item(&mut ctx);
        }
        end_tab_bar(&mut ctx);
        ctx.end();
        ctx.render();
        assert!(a2 && !b2);

        // Frame 3: Beta is now exclusively selected!
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("TabWin");
        begin_tab_bar(&mut ctx, "MainTabs");
        let a3 = begin_tab_item(&mut ctx, "Alpha");
        if a3 {
            end_tab_item(&mut ctx);
        }
        let b3 = begin_tab_item(&mut ctx, "Beta");
        if b3 {
            text(&mut ctx, "Beta body");
            end_tab_item(&mut ctx);
        }
        end_tab_bar(&mut ctx);
        ctx.end();
        ctx.render();
        assert!(!a3);
        assert!(b3);
    }

    #[test]
    fn menu_bar_and_dropdown_emit_valid_geometry() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), Cond::ALWAYS);
        ctx.begin_ex("MenuWin", None, WindowFlags::MENU_BAR);
        assert!(begin_menu_bar(&mut ctx));
        let _ = begin_menu(&mut ctx, "File");
        let _ = begin_menu(&mut ctx, "Edit");
        end_menu_bar(&mut ctx);
        text(&mut ctx, "Window body");
        ctx.end();
        let dd = ctx.render();
        assert!(dd.valid);
    }
}
