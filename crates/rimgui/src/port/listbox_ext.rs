// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Extended list box helpers matching Dear ImGui's `ListBox` convenience API,
//! keyboard navigation (`UpArrow`, `DownArrow`, `Home`, `End`), and
//! scroll-selected-item-into-view math.

use crate::context::Context;
use crate::types::{FocusedFlags, ItemStatusFlags, Key, Rect, Vec2};
use crate::widgets::{begin_list_box, end_list_box, selectable};

/// Default visible row count used when `height_in_items < 0` in Dear ImGui's `ListBox`.
pub const LIST_BOX_DEFAULT_ITEMS_VISIBLE: usize = 7;

/// Keyboard navigation action detected inside a focused list box.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ListBoxNavAction {
    #[default]
    None = 0,
    MoveUp,
    MoveDown,
    JumpHome,
    JumpEnd,
}

/// Computes the framed height of a list box from item count and font/style metrics.
///
/// Mirrors Dear ImGui's `ImGui::ListBox` sizing formula:
/// `trunc((font_size + item_spacing_y) * (rows + 0.25) + frame_padding_y * 2.0)`.
/// When `height_in_items < 0`, Dear ImGui defaults to `items_count.min(7)`.
#[inline]
pub fn calc_list_box_height_from_items(
    font_size: f32,
    item_spacing_y: f32,
    frame_padding_y: f32,
    items_count: usize,
    height_in_items: i32,
) -> f32 {
    let rows = if height_in_items < 0 {
        items_count.min(LIST_BOX_DEFAULT_ITEMS_VISIBLE)
    } else {
        height_in_items as usize
    };
    let line_h_with_spacing = (font_size + item_spacing_y).max(0.0);
    let height_in_items_f = rows as f32 + 0.25;
    (line_h_with_spacing * height_in_items_f + frame_padding_y * 2.0)
        .trunc()
        .max(1.0)
}

/// Computes total vertical content height for `items_count` uniform-height rows
/// laid out with vertical spacing `item_spacing_y`.
#[inline]
pub fn calc_list_box_content_height(
    item_height: f32,
    item_spacing_y: f32,
    items_count: usize,
) -> f32 {
    if items_count == 0 {
        return 0.0;
    }
    let item_h = item_height.max(0.0);
    let spacing = item_spacing_y.max(0.0);
    let n = items_count as f32;
    item_h * n + spacing * (n - 1.0)
}

/// Pure scroll-into-view calculation for an item rect given in screen coordinates.
///
/// Adjusts `current_scroll_y` by the smallest delta needed to keep
/// `[item_top, item_bottom]` inside the padded viewport
/// `[viewport_top + padding_y, viewport_bottom - padding_y]`, clamped to
/// `[0.0, max_scroll_y]`.
///
/// If the item is taller than the padded viewport, its top edge is aligned with
/// the top edge of the padded viewport.
#[inline]
pub fn calc_scroll_to_keep_item_visible(
    item_top: f32,
    item_bottom: f32,
    viewport_top: f32,
    viewport_bottom: f32,
    current_scroll_y: f32,
    max_scroll_y: f32,
    padding_y: f32,
) -> f32 {
    let vp_h = (viewport_bottom - viewport_top).max(0.0);
    let eff_pad = padding_y.max(0.0).min(vp_h * 0.5);
    let safe_top = viewport_top + eff_pad;
    let safe_bottom = viewport_bottom - eff_pad;
    let vis_h = (safe_bottom - safe_top).max(0.0);
    let item_h = (item_bottom - item_top).max(0.0);

    let mut target = current_scroll_y;
    if item_h >= vis_h {
        target += item_top - safe_top;
    } else if item_bottom > safe_bottom {
        target += item_bottom - safe_bottom;
    } else if item_top < safe_top {
        target += item_top - safe_top;
    }
    target.clamp(0.0, max_scroll_y.max(0.0))
}

/// Pure scroll-into-view calculation for a uniform-height item at `index`.
///
/// Coordinates are derived from `index * (item_height + item_spacing_y)`
/// relative to the scrollable content origin (with `padding_y` matching
/// `Window::window_padding.y`).
#[inline]
pub fn calc_scroll_to_keep_index_visible(
    index: usize,
    item_height: f32,
    item_spacing_y: f32,
    inner_height: f32,
    padding_y: f32,
    current_scroll_y: f32,
    items_count: usize,
) -> f32 {
    if items_count == 0 {
        return 0.0;
    }
    let idx = index.min(items_count - 1);
    let item_h = item_height.max(0.0);
    let spacing = item_spacing_y.max(0.0);
    let inner_h = inner_height.max(0.0);
    let pad = padding_y.max(0.0);
    let content_h = calc_list_box_content_height(item_h, spacing, items_count);
    let max_scroll_y = (content_h + pad * 2.0 - inner_h).max(0.0);

    let local_top = idx as f32 * (item_h + spacing);
    let local_bottom = local_top + item_h;
    let screen_top = pad - current_scroll_y + local_top;
    let screen_bottom = pad - current_scroll_y + local_bottom;

    calc_scroll_to_keep_item_visible(
        screen_top,
        screen_bottom,
        0.0,
        inner_h,
        current_scroll_y,
        max_scroll_y,
        pad,
    )
}

/// Updates the current window's vertical scroll so that `item_rect` (in screen
/// coordinates) is visible within the window's inner viewport.
///
/// Uses the current frame's accumulated layout height (`cursor_max_pos.y -
/// cursor_start_pos.y`) so scrolling works immediately even on the first frame.
pub fn scroll_selected_item_into_view(ctx: &mut Context, item_rect: Rect) {
    let win = ctx.current_window_mut();
    let content_h = (win.dc.cursor_max_pos.y - win.dc.cursor_start_pos.y).max(0.0);
    let inner_h = win.inner_rect.height().max(0.0);
    let pad_y = win.window_padding.y;
    let max_scroll_y = (content_h + pad_y * 2.0 - inner_h).max(0.0);
    let new_scroll_y = calc_scroll_to_keep_item_visible(
        item_rect.min.y,
        item_rect.max.y,
        win.inner_rect.min.y,
        win.inner_rect.max.y,
        win.scroll.y,
        max_scroll_y,
        pad_y,
    );
    win.scroll.y = new_scroll_y;
    win.scroll_max.y = max_scroll_y;
    win.scroll_target.y = f32::MAX;
}

/// Computes the next selected index for Up/Down/Home/End key flags.
///
/// Priority matches standard list box navigation: `Home`, `End`, `Up`, `Down`.
/// Simultaneous `Up` and `Down` cancel out. Returns `Some(next)` only when
/// the selection index actually changes.
#[inline]
pub fn list_box_nav_step(
    current: usize,
    len: usize,
    up: bool,
    down: bool,
    home: bool,
    end: bool,
) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let last = len - 1;
    let target = if home {
        0
    } else if end {
        last
    } else if up && !down {
        if current >= len {
            last
        } else {
            current.saturating_sub(1)
        }
    } else if down && !up {
        if current >= len {
            0
        } else {
            current.saturating_add(1).min(last)
        }
    } else {
        return None;
    };

    if target != current {
        Some(target)
    } else {
        None
    }
}

/// Applies a [`ListBoxNavAction`] to `current` within `0..len`.
///
/// Returns `Some(next)` only when the selected index changes.
#[inline]
pub fn list_box_apply_nav_action(
    current: usize,
    len: usize,
    action: ListBoxNavAction,
) -> Option<usize> {
    match action {
        ListBoxNavAction::None => None,
        ListBoxNavAction::MoveUp => list_box_nav_step(current, len, true, false, false, false),
        ListBoxNavAction::MoveDown => list_box_nav_step(current, len, false, true, false, false),
        ListBoxNavAction::JumpHome => list_box_nav_step(current, len, false, false, true, false),
        ListBoxNavAction::JumpEnd => list_box_nav_step(current, len, false, false, false, true),
    }
}

/// Polls Up/Down/Home/End keyboard events from `ctx.io` for list box navigation.
///
/// `UpArrow` and `DownArrow` use key repeat; `Home` and `End` do not.
/// Returns [`ListBoxNavAction::None`] when disabled or when text input owns keyboard focus.
pub fn list_box_poll_nav_action(ctx: &Context) -> ListBoxNavAction {
    if ctx.is_disabled() || ctx.io.want_text_input {
        return ListBoxNavAction::None;
    }
    if ctx.io.is_key_pressed(Key::Home, false) {
        return ListBoxNavAction::JumpHome;
    }
    if ctx.io.is_key_pressed(Key::End, false) {
        return ListBoxNavAction::JumpEnd;
    }
    let up = ctx.io.is_key_pressed(Key::UpArrow, true);
    let down = ctx.io.is_key_pressed(Key::DownArrow, true);
    if up && !down {
        ListBoxNavAction::MoveUp
    } else if down && !up {
        ListBoxNavAction::MoveDown
    } else {
        ListBoxNavAction::None
    }
}

/// Applies keyboard Up/Down/Home/End navigation to `current_item` when the
/// current window is focused.
///
/// Sets `ctx.io.want_capture_keyboard` whenever a navigation key is handled.
/// Returns `true` if `current_item` changed.
pub fn list_box_apply_keyboard_nav(
    ctx: &mut Context,
    current_item: &mut usize,
    items_count: usize,
) -> bool {
    if !ctx.is_window_focused(FocusedFlags::NONE) {
        return false;
    }
    let action = list_box_poll_nav_action(ctx);
    if action == ListBoxNavAction::None {
        return false;
    }
    ctx.io.want_capture_keyboard = true;
    if let Some(next) = list_box_apply_nav_action(*current_item, items_count, action) {
        *current_item = next;
        true
    } else {
        false
    }
}

/// Slice-backed list box using Dear ImGui's default visible height (`min(items.len(), 7)`).
///
/// Returns `true` when the selected index changed via mouse click or keyboard
/// navigation (`UpArrow`, `DownArrow`, `Home`, `End`).
#[inline]
pub fn list_box_slice(
    ctx: &mut Context,
    label: &str,
    current_item: &mut usize,
    items: &[&str],
) -> bool {
    list_box_slice_ex(ctx, label, current_item, items, -1)
}

/// Slice-backed list box with explicit visible row count (`height_in_items < 0`
/// defaults to `items.len().min(7)`), mirroring Dear ImGui's `ImGui::ListBox`.
///
/// Returns `true` when the selected index changed via mouse click or keyboard
/// navigation (`UpArrow`, `DownArrow`, `Home`, `End`).
pub fn list_box_slice_ex(
    ctx: &mut Context,
    label: &str,
    current_item: &mut usize,
    items: &[&str],
    height_in_items: i32,
) -> bool {
    let h = calc_list_box_height_from_items(
        ctx.fonts.font_size,
        ctx.style.item_spacing.y,
        ctx.style.frame_padding.y,
        items.len(),
        height_in_items,
    );
    list_box_slice_with_size(ctx, label, current_item, items, Vec2::new(0.0, h))
}

/// Slice-backed list box with an explicit widget `size` (`Vec2::ZERO` falls back
/// to [`begin_list_box`] defaults).
///
/// Handles mouse clicks, keyboard `UpArrow`/`DownArrow`/`Home`/`End` selection
/// when focused, and automatically scrolls the selected item into view whenever
/// selection changes, a navigation key is pressed, or the list box first appears.
pub fn list_box_slice_with_size(
    ctx: &mut Context,
    label: &str,
    current_item: &mut usize,
    items: &[&str],
    size: Vec2,
) -> bool {
    if !begin_list_box(ctx, label, size) {
        return false;
    }

    let child_idx = ctx.current_window_idx;
    let appearing = ctx.current_window().appearing;
    let mut value_changed = false;
    let mut nav_pressed = false;

    if ctx.is_window_focused(FocusedFlags::NONE) {
        let action = list_box_poll_nav_action(ctx);
        if action != ListBoxNavAction::None {
            nav_pressed = true;
            ctx.io.want_capture_keyboard = true;
            if let Some(next) = list_box_apply_nav_action(*current_item, items.len(), action) {
                *current_item = next;
                value_changed = true;
            }
        }
    }

    let mut selected_rect: Option<Rect> = None;
    for (i, item) in items.iter().enumerate() {
        let is_selected = i == *current_item;
        ctx.push_id_int(i as i32);
        let pressed = selectable(ctx, item, is_selected);
        let item_rect = ctx.last_item_data.rect;
        ctx.pop_id();

        if pressed {
            if *current_item != i {
                *current_item = i;
                value_changed = true;
            }
            ctx.focus_window(child_idx, false);
            selected_rect = Some(item_rect);
        } else if is_selected && selected_rect.is_none() {
            selected_rect = Some(item_rect);
        }
    }

    let should_scroll = value_changed || nav_pressed || (appearing && *current_item < items.len());
    if should_scroll
        && let Some(rect) = selected_rect
    {
        scroll_selected_item_into_view(ctx, rect);
    }

    end_list_box(ctx);

    if value_changed {
        ctx.last_item_data
            .status_flags
            .insert(ItemStatusFlags::TOGGLED_SELECTION);
    }

    value_changed
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Cond, MouseButton};

    #[test]
    fn calc_height_matches_imgui_formula() {
        // Default (-1) caps at 7 items.
        assert_eq!(calc_list_box_height_from_items(13.0, 4.0, 3.0, 20, -1), 129.0);
        assert_eq!(calc_list_box_height_from_items(13.0, 4.0, 3.0, 3, -1), 61.0);
        // Empty list with default (-1): 0.25 * 17 + 6 = 10.25 -> 10.0.
        assert_eq!(calc_list_box_height_from_items(13.0, 4.0, 3.0, 0, -1), 10.0);
        // Explicit height_in_items overrides count.
        assert_eq!(calc_list_box_height_from_items(13.0, 4.0, 3.0, 20, 4), 78.0);
    }

    #[test]
    fn nav_step_up_down_home_end_and_edge_cases() {
        // Empty list never moves.
        assert_eq!(list_box_nav_step(0, 0, true, false, false, false), None);
        assert_eq!(list_box_nav_step(0, 0, false, true, false, false), None);
        assert_eq!(list_box_nav_step(0, 0, false, false, true, false), None);
        assert_eq!(list_box_nav_step(0, 0, false, false, false, true), None);

        // Single-item list stays at 0.
        assert_eq!(list_box_nav_step(0, 1, true, false, false, false), None);
        assert_eq!(list_box_nav_step(0, 1, false, true, false, false), None);
        assert_eq!(list_box_nav_step(0, 1, false, false, true, false), None);
        assert_eq!(list_box_nav_step(0, 1, false, false, false, true), None);

        // Normal movement & clamping.
        assert_eq!(list_box_nav_step(0, 5, true, false, false, false), None);
        assert_eq!(list_box_nav_step(0, 5, false, true, false, false), Some(1));
        assert_eq!(list_box_nav_step(2, 5, true, false, false, false), Some(1));
        assert_eq!(list_box_nav_step(2, 5, false, true, false, false), Some(3));
        assert_eq!(list_box_nav_step(4, 5, false, true, false, false), None);

        // Home / End.
        assert_eq!(list_box_nav_step(3, 5, false, false, true, false), Some(0));
        assert_eq!(list_box_nav_step(0, 5, false, false, true, false), None);
        assert_eq!(list_box_nav_step(1, 5, false, false, false, true), Some(4));
        assert_eq!(list_box_nav_step(4, 5, false, false, false, true), None);

        // Simultaneous Up + Down cancel out.
        assert_eq!(list_box_nav_step(2, 5, true, true, false, false), None);

        // Out-of-range starting index snaps cleanly into bounds.
        assert_eq!(list_box_nav_step(99, 5, false, true, false, false), Some(0));
        assert_eq!(list_box_nav_step(99, 5, true, false, false, false), Some(4));
    }

    #[test]
    fn scroll_into_view_math_handles_all_cases() {
        // Viewport [0, 100], padding 8 -> safe zone [8, 92], max_scroll 200.
        // Fully visible item: no scroll change.
        assert_eq!(
            calc_scroll_to_keep_item_visible(20.0, 33.0, 0.0, 100.0, 50.0, 200.0, 8.0),
            50.0
        );
        // Item below safe bottom: scroll down by (105 - 92) = 13.
        assert_eq!(
            calc_scroll_to_keep_item_visible(92.0, 105.0, 0.0, 100.0, 50.0, 200.0, 8.0),
            63.0
        );
        // Item above safe top: scroll up by (2 - 8) = -6.
        assert_eq!(
            calc_scroll_to_keep_item_visible(2.0, 15.0, 0.0, 100.0, 50.0, 200.0, 8.0),
            44.0
        );
        // Clamped to 0 and max_scroll.
        assert_eq!(
            calc_scroll_to_keep_item_visible(-40.0, -27.0, 0.0, 100.0, 10.0, 200.0, 8.0),
            0.0
        );
        assert_eq!(
            calc_scroll_to_keep_item_visible(300.0, 313.0, 0.0, 100.0, 100.0, 200.0, 8.0),
            200.0
        );
        // Oversized item taller than safe viewport aligns its top with safe_top.
        assert_eq!(
            calc_scroll_to_keep_item_visible(30.0, 150.0, 0.0, 100.0, 20.0, 200.0, 8.0),
            42.0
        );
        // Tiny viewport where 2 * padding > height does not invert safe bounds.
        let s = calc_scroll_to_keep_item_visible(12.0, 25.0, 0.0, 10.0, 0.0, 50.0, 8.0);
        assert_eq!(s, 7.0);
    }

    #[test]
    fn scroll_index_into_view_tracks_uniform_rows() {
        // 20 items, h=13, spacing=4 (stride=17), inner_h=80, pad=8.
        // Content = 20*13 + 19*4 = 336. max_scroll = 336 + 16 - 80 = 272.
        assert_eq!(calc_list_box_content_height(13.0, 4.0, 0), 0.0);
        assert_eq!(calc_list_box_content_height(13.0, 4.0, 20), 336.0);

        // Item 0 at scroll 0 is already visible.
        assert_eq!(
            calc_scroll_to_keep_index_visible(0, 13.0, 4.0, 80.0, 8.0, 0.0, 20),
            0.0
        );
        // Last item scrolls to max_scroll = 272.
        assert_eq!(
            calc_scroll_to_keep_index_visible(19, 13.0, 4.0, 80.0, 8.0, 0.0, 20),
            272.0
        );
        // Jumping back to item 0 scrolls back to 0.
        assert_eq!(
            calc_scroll_to_keep_index_visible(0, 13.0, 4.0, 80.0, 8.0, 272.0, 20),
            0.0
        );
        // Empty list returns 0.
        assert_eq!(
            calc_scroll_to_keep_index_visible(5, 13.0, 4.0, 80.0, 8.0, 40.0, 0),
            0.0
        );
    }

    #[test]
    fn list_box_slice_keyboard_nav_and_auto_scroll() {
        let items: Vec<&str> = vec![
            "Item 0", "Item 1", "Item 2", "Item 3", "Item 4",
            "Item 5", "Item 6", "Item 7", "Item 8", "Item 9",
            "Item 10", "Item 11", "Item 12", "Item 13", "Item 14",
        ];
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let mut selected = 0usize;

        // Frame 1: create window and list box.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 260.0), Cond::ALWAYS);
        ctx.begin("Host");
        assert!(!list_box_slice_ex(&mut ctx, "Items", &mut selected, &items, 3));
        let lb_center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        // Frame 2: hover list box center so it becomes hovered.
        ctx.add_mouse_pos_event(lb_center.x, lb_center.y);
        ctx.new_frame();
        ctx.begin("Host");
        assert!(!list_box_slice_ex(&mut ctx, "Items", &mut selected, &items, 3));
        ctx.end();
        ctx.render();

        // Frame 3: press mouse button inside list box (over Item 1) to focus it.
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("Host");
        assert!(!list_box_slice_ex(&mut ctx, "Items", &mut selected, &items, 3));
        ctx.end();
        ctx.render();

        // Frame 4: release mouse button to complete click on Item 1.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("Host");
        assert!(list_box_slice_ex(&mut ctx, "Items", &mut selected, &items, 3));
        ctx.end();
        ctx.render();
        assert_eq!(selected, 1);

        // Frame 5: DownArrow moves from Item 1 to Item 2.
        ctx.add_key_event(Key::DownArrow, true);
        ctx.new_frame();
        ctx.begin("Host");
        assert!(list_box_slice_ex(&mut ctx, "Items", &mut selected, &items, 3));
        ctx.end();
        ctx.render();
        assert_eq!(selected, 2);

        // Frame 6: release DownArrow and press End -> selects last item and scrolls down.
        ctx.add_key_event(Key::DownArrow, false);
        ctx.add_key_event(Key::End, true);
        ctx.new_frame();
        ctx.begin("Host");
        assert!(list_box_slice_ex(&mut ctx, "Items", &mut selected, &items, 3));
        ctx.end();
        ctx.render();
        assert_eq!(selected, items.len() - 1);
        let scroll_at_end = ctx
            .windows
            .iter()
            .find(|w| w.name == "Items")
            .expect("list box window exists")
            .scroll
            .y;
        assert!(scroll_at_end > 0.0, "expected list box to scroll to End item");

        // Frame 7: UpArrow moves to second-to-last item.
        ctx.add_key_event(Key::End, false);
        ctx.add_key_event(Key::UpArrow, true);
        ctx.new_frame();
        ctx.begin("Host");
        assert!(list_box_slice_ex(&mut ctx, "Items", &mut selected, &items, 3));
        ctx.end();
        ctx.render();
        assert_eq!(selected, items.len() - 2);

        // Frame 8: Home jumps back to item 0 and scrolls back to top.
        ctx.add_key_event(Key::UpArrow, false);
        ctx.add_key_event(Key::Home, true);
        ctx.new_frame();
        ctx.begin("Host");
        assert!(list_box_slice_ex(&mut ctx, "Items", &mut selected, &items, 3));
        ctx.end();
        ctx.render();
        assert_eq!(selected, 0);
        let scroll_at_home = ctx
            .windows
            .iter()
            .find(|w| w.name == "Items")
            .expect("list box window exists")
            .scroll
            .y;
        assert_eq!(scroll_at_home, 0.0);
    }

    #[test]
    fn list_box_slice_supports_duplicate_labels_and_empty_slice() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let dup_items = ["Same", "Same", "Same"];
        let empty: [&str; 0] = [];
        let mut sel = 0usize;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 240.0), Cond::ALWAYS);
        ctx.begin("Host");
        assert!(!list_box_slice(&mut ctx, "Dups", &mut sel, &dup_items));
        assert!(!list_box_slice(&mut ctx, "Empty", &mut sel, &empty));
        ctx.end();
        let dd = ctx.render();
        assert!(dd.valid);
    }
}
