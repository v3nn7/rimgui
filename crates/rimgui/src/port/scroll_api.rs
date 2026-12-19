// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 scrolling query and target API.
//!
//! Matches `GetScrollX`/`GetScrollY`, `GetScrollMaxX`/`GetScrollMaxY`,
//! `SetScrollX`/`SetScrollY`, `SetScrollHereX`/`SetScrollHereY`,
//! `SetScrollFromPosX`/`SetScrollFromPosY`, and
//! `CalcNextScrollFromScrollTargetAndClamp`.
//!
//! Note: As in Dear ImGui, setters write to [`Window::scroll_target`] and
//! [`Window::scroll_target_center_ratio`] rather than mutating
//! [`Window::scroll`] mid-frame. Call [`apply_scroll_target`] at window begin
//! (after chrome/size computation) to resolve and clamp the pending target.

use crate::context::Context;
use crate::internal::Window;
use crate::types::{LayoutType, Vec2};

/// Sentinel value stored in [`Window::scroll_target`] components when no
/// scroll target is pending on that axis (matches Dear ImGui's `FLT_MAX`).
pub const SCROLL_TARGET_NONE: f32 = f32::MAX;

/// Default center ratio used by `set_scroll_here_*` and `set_scroll_from_pos_*`
/// (matches Dear ImGui's default parameter `0.5f`).
pub const DEFAULT_SCROLL_CENTER_RATIO: f32 = 0.5;

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

// ---------------------------------------------------------------------------
// Queries (ImGui::GetScrollX/Y, GetScrollMaxX/Y)
// ---------------------------------------------------------------------------

/// Returns the horizontal scrolling amount of the current window
/// (`[0 ..= get_scroll_max_x(ctx)]`) (`ImGui::GetScrollX`).
///
/// Returns `0.0` if called outside of an active window.
#[inline]
pub fn get_scroll_x(ctx: &Context) -> f32 {
    if !ctx.current_window_idx.is_valid() {
        return 0.0;
    }
    ctx.current_window().scroll.x
}

/// Returns the vertical scrolling amount of the current window
/// (`[0 ..= get_scroll_max_y(ctx)]`) (`ImGui::GetScrollY`).
///
/// Returns `0.0` if called outside of an active window.
#[inline]
pub fn get_scroll_y(ctx: &Context) -> f32 {
    if !ctx.current_window_idx.is_valid() {
        return 0.0;
    }
    ctx.current_window().scroll.y
}

/// Returns the maximum horizontal scrolling amount of the current window
/// (`content_size.x + window_padding.x * 2.0 - inner_width`, clamped `>= 0.0`)
/// (`ImGui::GetScrollMaxX`).
///
/// Returns `0.0` if called outside of an active window.
#[inline]
pub fn get_scroll_max_x(ctx: &Context) -> f32 {
    if !ctx.current_window_idx.is_valid() {
        return 0.0;
    }
    ctx.current_window().scroll_max.x
}

/// Returns the maximum vertical scrolling amount of the current window
/// (`content_size.y + window_padding.y * 2.0 - inner_height`, clamped `>= 0.0`)
/// (`ImGui::GetScrollMaxY`).
///
/// Returns `0.0` if called outside of an active window.
#[inline]
pub fn get_scroll_max_y(ctx: &Context) -> f32 {
    if !ctx.current_window_idx.is_valid() {
        return 0.0;
    }
    ctx.current_window().scroll_max.y
}

// ---------------------------------------------------------------------------
// Direct scroll setters (ImGui::SetScrollX/Y)
// ---------------------------------------------------------------------------

/// Sets the horizontal scroll target for the current window
/// (`ImGui::SetScrollX`).
///
/// No-op if called outside an active window or if `scroll_x` is `NaN`.
#[inline]
pub fn set_scroll_x(ctx: &mut Context, scroll_x: f32) {
    if !ctx.current_window_idx.is_valid() {
        return;
    }
    set_scroll_x_window(ctx.current_window_mut(), scroll_x);
}

/// Sets the vertical scroll target for the current window
/// (`ImGui::SetScrollY`).
///
/// No-op if called outside an active window or if `scroll_y` is `NaN`.
#[inline]
pub fn set_scroll_y(ctx: &mut Context, scroll_y: f32) {
    if !ctx.current_window_idx.is_valid() {
        return;
    }
    set_scroll_y_window(ctx.current_window_mut(), scroll_y);
}

/// Sets the horizontal scroll target for an explicit [`Window`]
/// (`ImGui::SetScrollX(ImGuiWindow*, float)`).
#[inline]
pub fn set_scroll_x_window(win: &mut Window, scroll_x: f32) {
    if scroll_x.is_nan() {
        return;
    }
    win.scroll_target.x = scroll_x;
    win.scroll_target_center_ratio.x = 0.0;
}

/// Sets the vertical scroll target for an explicit [`Window`]
/// (`ImGui::SetScrollY(ImGuiWindow*, float)`).
#[inline]
pub fn set_scroll_y_window(win: &mut Window, scroll_y: f32) {
    if scroll_y.is_nan() {
        return;
    }
    win.scroll_target.y = scroll_y;
    win.scroll_target_center_ratio.y = 0.0;
}

// ---------------------------------------------------------------------------
// Cursor-relative setters (ImGui::SetScrollHereX/Y)
// ---------------------------------------------------------------------------

/// Adjusts horizontal scrolling to center the current/previous item
/// (`center_x_ratio = 0.5`) (`ImGui::SetScrollHereX`).
#[inline]
pub fn set_scroll_here_x(ctx: &mut Context) {
    set_scroll_here_x_ex(ctx, DEFAULT_SCROLL_CENTER_RATIO);
}

/// Adjusts horizontal scrolling to make the current/previous item visible
/// (`ImGui::SetScrollHereX`).
///
/// `center_x_ratio`: `0.0` aligns to the left edge, `0.5` centers horizontally,
/// `1.0` aligns to the right edge.
///
/// When called immediately after `set_cursor_pos` / `set_cursor_screen_pos`
/// (`dc.is_set_pos == true`), targets `dc.cursor_pos.x`; otherwise targets the
/// previous item's X span padded by `max(window_padding.x, item_spacing.x)`.
pub fn set_scroll_here_x_ex(ctx: &mut Context, center_x_ratio: f32) {
    if !ctx.current_window_idx.is_valid() || center_x_ratio.is_nan() {
        return;
    }
    let item_spacing_x = ctx.style.item_spacing.x;
    let last_item_rect = ctx.last_item_data.rect;
    let win = ctx.current_window_mut();
    let spacing_x = win.window_padding.x.max(item_spacing_x);
    let (min_x, max_x) = if win.dc.is_set_pos {
        (win.dc.cursor_pos.x, win.dc.cursor_pos.x)
    } else if win.dc.layout_type == LayoutType::Vertical {
        let max_x = win.dc.cursor_pos_prev_line.x;
        let min_x = max_x - win.dc.prev_line_size.x.max(0.0);
        (min_x, max_x)
    } else {
        // Horizontal layout does not update `dc.prev_line_size.x` in `Context::item_size`.
        let max_x = win.dc.cursor_pos_prev_line.x;
        let min_x = if (last_item_rect.max.x - max_x).abs() < 0.001 && last_item_rect.max.x >= last_item_rect.min.x {
            last_item_rect.min.x
        } else {
            max_x
        };
        (min_x, max_x)
    };
    let target_pos_x = lerp(min_x - spacing_x, max_x + spacing_x, center_x_ratio);
    let local_x = target_pos_x - win.pos.x;
    set_scroll_from_pos_x_window(win, local_x, center_x_ratio);
}

/// Adjusts vertical scrolling to center the current/previous item
/// (`center_y_ratio = 0.5`) (`ImGui::SetScrollHereY`).
#[inline]
pub fn set_scroll_here_y(ctx: &mut Context) {
    set_scroll_here_y_ex(ctx, DEFAULT_SCROLL_CENTER_RATIO);
}

/// Adjusts vertical scrolling to make the current/previous item visible
/// (`ImGui::SetScrollHereY`).
///
/// `center_y_ratio`: `0.0` aligns to the top edge, `0.5` centers vertically,
/// `1.0` aligns to the bottom edge.
///
/// When called immediately after `set_cursor_pos` / `set_cursor_screen_pos`
/// (`dc.is_set_pos == true`), targets `dc.cursor_pos.y`; otherwise targets the
/// previous line's Y span `[cursor_pos_prev_line.y, cursor_pos_prev_line.y + prev_line_size.y]`
/// padded by `max(window_padding.y, item_spacing.y)`.
pub fn set_scroll_here_y_ex(ctx: &mut Context, center_y_ratio: f32) {
    if !ctx.current_window_idx.is_valid() || center_y_ratio.is_nan() {
        return;
    }
    let item_spacing_y = ctx.style.item_spacing.y;
    let win = ctx.current_window_mut();
    let spacing_y = win.window_padding.y.max(item_spacing_y);
    let (min_y, max_y) = if win.dc.is_set_pos {
        (win.dc.cursor_pos.y, win.dc.cursor_pos.y)
    } else {
        let min_y = win.dc.cursor_pos_prev_line.y;
        let max_y = min_y + win.dc.prev_line_size.y.max(0.0);
        (min_y, max_y)
    };
    let target_pos_y = lerp(min_y - spacing_y, max_y + spacing_y, center_y_ratio);
    let local_y = target_pos_y - win.pos.y;
    set_scroll_from_pos_y_window(win, local_y, center_y_ratio);
}

// ---------------------------------------------------------------------------
// Position-relative setters (ImGui::SetScrollFromPosX/Y)
// ---------------------------------------------------------------------------

/// Adjusts horizontal scrolling to center the given window-local X position
/// (`center_x_ratio = 0.5`) (`ImGui::SetScrollFromPosX`).
#[inline]
pub fn set_scroll_from_pos_x(ctx: &mut Context, local_x: f32) {
    set_scroll_from_pos_x_ex(ctx, local_x, DEFAULT_SCROLL_CENTER_RATIO);
}

/// Adjusts horizontal scrolling to make the given window-local X position
/// (`screen_x - window.pos.x`) visible (`ImGui::SetScrollFromPosX`).
///
/// `center_x_ratio`: `0.0` aligns to left edge of inner viewport, `0.5` centers,
/// `1.0` aligns to right edge of inner viewport.
#[inline]
pub fn set_scroll_from_pos_x_ex(ctx: &mut Context, local_x: f32, center_x_ratio: f32) {
    if !ctx.current_window_idx.is_valid() {
        return;
    }
    set_scroll_from_pos_x_window(ctx.current_window_mut(), local_x, center_x_ratio);
}

/// Adjusts vertical scrolling to center the given window-local Y position
/// (`center_y_ratio = 0.5`) (`ImGui::SetScrollFromPosY`).
#[inline]
pub fn set_scroll_from_pos_y(ctx: &mut Context, local_y: f32) {
    set_scroll_from_pos_y_ex(ctx, local_y, DEFAULT_SCROLL_CENTER_RATIO);
}

/// Adjusts vertical scrolling to make the given window-local Y position
/// (`screen_y - window.pos.y`) visible (`ImGui::SetScrollFromPosY`).
///
/// `center_y_ratio`: `0.0` aligns to top edge of inner viewport, `0.5` centers,
/// `1.0` aligns to bottom edge of inner viewport.
#[inline]
pub fn set_scroll_from_pos_y_ex(ctx: &mut Context, local_y: f32, center_y_ratio: f32) {
    if !ctx.current_window_idx.is_valid() {
        return;
    }
    set_scroll_from_pos_y_window(ctx.current_window_mut(), local_y, center_y_ratio);
}

/// Sets a horizontal scroll target from a window-local X coordinate
/// (`screen_x - win.pos.x`) on an explicit [`Window`]
/// (`ImGui::SetScrollFromPosX(ImGuiWindow*, float, float)`).
#[inline]
pub fn set_scroll_from_pos_x_window(win: &mut Window, local_x: f32, center_x_ratio: f32) {
    if local_x.is_nan() || center_x_ratio.is_nan() {
        return;
    }
    win.scroll_target.x = (local_x - win.deco_outer_size_x1 + win.scroll.x).trunc();
    win.scroll_target_center_ratio.x = center_x_ratio;
}

/// Sets a vertical scroll target from a window-local Y coordinate
/// (`screen_y - win.pos.y`) on an explicit [`Window`]
/// (`ImGui::SetScrollFromPosY(ImGuiWindow*, float, float)`).
#[inline]
pub fn set_scroll_from_pos_y_window(win: &mut Window, local_y: f32, center_y_ratio: f32) {
    if local_y.is_nan() || center_y_ratio.is_nan() {
        return;
    }
    win.scroll_target.y = (local_y - win.deco_outer_size_y1 + win.scroll.y).trunc();
    win.scroll_target_center_ratio.y = center_y_ratio;
}

// ---------------------------------------------------------------------------
// Target resolution & clamping (CalcNextScrollFromScrollTargetAndClamp)
// ---------------------------------------------------------------------------

/// Returns `true` if either axis has a pending scroll target (`< SCROLL_TARGET_NONE`).
#[inline]
pub fn has_pending_scroll_target(win: &Window) -> bool {
    win.scroll_target.x < SCROLL_TARGET_NONE || win.scroll_target.y < SCROLL_TARGET_NONE
}

/// Clears any pending scroll target and resets center ratios to `0.5`.
#[inline]
pub fn clear_scroll_target(win: &mut Window) {
    win.scroll_target = Vec2::new(SCROLL_TARGET_NONE, SCROLL_TARGET_NONE);
    win.scroll_target_center_ratio =
        Vec2::new(DEFAULT_SCROLL_CENTER_RATIO, DEFAULT_SCROLL_CENTER_RATIO);
}

/// Resolves `win.scroll_target` (if set on either axis) against `win.size_full`
/// minus outer decorations and clamps to `[0, win.scroll_max]`, truncating
/// toward zero (`ImGui::CalcNextScrollFromScrollTargetAndClamp`).
pub fn calc_next_scroll_from_scroll_target_and_clamp(win: &Window) -> Vec2 {
    let mut scroll = win.scroll;
    let deco_total_w = win.deco_outer_size_x1 + win.deco_outer_size_x2;
    let deco_total_h = win.deco_outer_size_y1 + win.deco_outer_size_y2;

    if win.scroll_target.x < SCROLL_TARGET_NONE {
        let inner_w = (win.size_full.x - deco_total_w).max(0.0);
        scroll.x = win.scroll_target.x - win.scroll_target_center_ratio.x * inner_w;
    }
    if win.scroll_target.y < SCROLL_TARGET_NONE {
        let inner_h = (win.size_full.y - deco_total_h).max(0.0);
        scroll.y = win.scroll_target.y - win.scroll_target_center_ratio.y * inner_h;
    }

    scroll.x = scroll.x.clamp(0.0, win.scroll_max.x.max(0.0)).trunc();
    scroll.y = scroll.y.clamp(0.0, win.scroll_max.y.max(0.0)).trunc();
    scroll
}

/// Applies any pending scroll target to `win.scroll`, clears the target, and
/// returns the resolved clamped scroll offset.
#[inline]
pub fn apply_scroll_target(win: &mut Window) -> Vec2 {
    let next = calc_next_scroll_from_scroll_target_and_clamp(win);
    win.scroll = next;
    clear_scroll_target(win);
    next
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Cond, Id, Rect, WindowFlags};

    fn make_scrollable_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        // Warm up two frames so content_size / scrollbar_sizes / scroll_max stabilize.
        for _ in 0..2 {
            ctx.new_frame();
            ctx.set_next_window_pos(Vec2::new(10.0, 20.0), Cond::ALWAYS);
            ctx.set_next_window_size(Vec2::new(200.0, 120.0), Cond::ALWAYS);
            ctx.begin_ex(
                "ScrollApiWin",
                None,
                WindowFlags::NO_RESIZE | WindowFlags::HORIZONTAL_SCROLLBAR,
            );
            ctx.dummy(Vec2::new(500.0, 400.0));
            ctx.end();
            ctx.end_frame();
        }
        ctx
    }

    #[test]
    fn queries_outside_window_return_zero() {
        let ctx = Context::new();
        assert_eq!(get_scroll_x(&ctx), 0.0);
        assert_eq!(get_scroll_y(&ctx), 0.0);
        assert_eq!(get_scroll_max_x(&ctx), 0.0);
        assert_eq!(get_scroll_max_y(&ctx), 0.0);
    }

    #[test]
    fn setters_outside_window_are_noops() {
        let mut ctx = Context::new();
        set_scroll_x(&mut ctx, 50.0);
        set_scroll_y(&mut ctx, 75.0);
        set_scroll_here_x(&mut ctx);
        set_scroll_here_y(&mut ctx);
        set_scroll_from_pos_x(&mut ctx, 100.0);
        set_scroll_from_pos_y(&mut ctx, 100.0);
    }

    #[test]
    fn get_scroll_and_scroll_max_match_window_state() {
        let mut ctx = make_scrollable_ctx();
        ctx.new_frame();
        ctx.begin_ex(
            "ScrollApiWin",
            None,
            WindowFlags::NO_RESIZE | WindowFlags::HORIZONTAL_SCROLLBAR,
        );
        let max_x = get_scroll_max_x(&ctx);
        let max_y = get_scroll_max_y(&ctx);
        assert!(max_x > 0.0);
        assert!(max_y > 0.0);
        assert_eq!(get_scroll_x(&ctx), 0.0);
        assert_eq!(get_scroll_y(&ctx), 0.0);

        set_scroll_x(&mut ctx, 42.7);
        set_scroll_y(&mut ctx, 88.9);
        assert_eq!(ctx.current_window().scroll_target, Vec2::new(42.7, 88.9));
        assert_eq!(
            ctx.current_window().scroll_target_center_ratio,
            Vec2::ZERO
        );
        assert!(has_pending_scroll_target(ctx.current_window()));

        let applied = apply_scroll_target(ctx.current_window_mut());
        assert_eq!(applied, Vec2::new(42.0, 88.0));
        assert_eq!(get_scroll_x(&ctx), 42.0);
        assert_eq!(get_scroll_y(&ctx), 88.0);
        assert!(!has_pending_scroll_target(ctx.current_window()));

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn apply_scroll_target_clamps_to_bounds() {
        let mut ctx = make_scrollable_ctx();
        ctx.new_frame();
        ctx.begin_ex(
            "ScrollApiWin",
            None,
            WindowFlags::NO_RESIZE | WindowFlags::HORIZONTAL_SCROLLBAR,
        );
        let max_x = get_scroll_max_x(&ctx);
        let max_y = get_scroll_max_y(&ctx);

        set_scroll_x(&mut ctx, -50.0);
        set_scroll_y(&mut ctx, max_y + 500.0);
        assert_eq!(
            apply_scroll_target(ctx.current_window_mut()),
            Vec2::new(0.0, max_y.trunc())
        );

        set_scroll_x(&mut ctx, max_x + 999.0);
        set_scroll_y(&mut ctx, -12.5);
        assert_eq!(
            apply_scroll_target(ctx.current_window_mut()),
            Vec2::new(max_x.trunc(), 0.0)
        );

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn nan_inputs_are_ignored() {
        let mut ctx = make_scrollable_ctx();
        ctx.new_frame();
        ctx.begin_ex(
            "ScrollApiWin",
            None,
            WindowFlags::NO_RESIZE | WindowFlags::HORIZONTAL_SCROLLBAR,
        );
        set_scroll_x(&mut ctx, f32::NAN);
        set_scroll_y(&mut ctx, f32::NAN);
        set_scroll_from_pos_x_ex(&mut ctx, f32::NAN, 0.5);
        set_scroll_from_pos_y_ex(&mut ctx, 10.0, f32::NAN);
        set_scroll_here_x_ex(&mut ctx, f32::NAN);
        set_scroll_here_y_ex(&mut ctx, f32::NAN);
        assert!(!has_pending_scroll_target(ctx.current_window()));
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn set_scroll_from_pos_aligns_top_center_bottom() {
        let mut win = Window::new(crate::types::WindowIdx(0), Id(1), "T", 0);
        win.pos = Vec2::ZERO;
        win.size_full = Vec2::new(200.0, 120.0);
        win.deco_outer_size_x1 = 0.0;
        win.deco_outer_size_y1 = 20.0;
        win.deco_outer_size_x2 = 0.0;
        win.deco_outer_size_y2 = 0.0;
        win.window_padding = Vec2::new(8.0, 8.0);
        win.scroll = Vec2::new(0.0, 50.0);
        win.scroll_max = Vec2::new(366.0, 316.0);

        // Item at content_y = 200 -> screen_y = 28 - 50 + 200 = 178 -> local_y = 178.
        set_scroll_from_pos_y_window(&mut win, 178.0, 0.5);
        assert_eq!(win.scroll_target.y, 208.0);
        assert_eq!(calc_next_scroll_from_scroll_target_and_clamp(&win).y, 158.0);

        // Top alignment: item top with padding -> screen_y = 170 -> target = 200 -> scroll = 200.
        set_scroll_from_pos_y_window(&mut win, 170.0, 0.0);
        assert_eq!(calc_next_scroll_from_scroll_target_and_clamp(&win).y, 200.0);

        // Bottom alignment: item bottom with padding -> screen_y = 206 -> target = 236 -> scroll = 136.
        set_scroll_from_pos_y_window(&mut win, 206.0, 1.0);
        assert_eq!(calc_next_scroll_from_scroll_target_and_clamp(&win).y, 136.0);

        // Horizontal bounds check: first and last padded content pixels.
        win.scroll = Vec2::new(40.0, 0.0);
        set_scroll_from_pos_x_window(&mut win, -40.0, 0.0);
        assert_eq!(calc_next_scroll_from_scroll_target_and_clamp(&win).x, 0.0);

        // Content end (500) + padding (8) at inner_w (200) -> scroll = 516 - 200 = 316.
        set_scroll_from_pos_x_window(&mut win, 516.0 - 40.0, 1.0);
        assert_eq!(calc_next_scroll_from_scroll_target_and_clamp(&win).x, 316.0);
    }

    #[test]
    fn set_scroll_here_uses_previous_item_and_cursor_override() {
        let mut ctx = make_scrollable_ctx();
        ctx.new_frame();
        ctx.begin_ex(
            "ScrollApiWin",
            None,
            WindowFlags::NO_RESIZE | WindowFlags::HORIZONTAL_SCROLLBAR,
        );
        // Place cursor at a known content position and submit an item.
        ctx.set_cursor_pos(Vec2::new(150.0, 220.0));
        ctx.dummy(Vec2::new(80.0, 20.0));

        set_scroll_here_x_ex(&mut ctx, 0.5);
        set_scroll_here_y_ex(&mut ctx, 0.5);
        let win = ctx.current_window();
        let target = win.scroll_target;
        let padding = win.window_padding;
        let expected_x = (padding.x + 150.0 + 40.0).trunc();
        let expected_y = (padding.y + 220.0 + 10.0).trunc();
        assert_eq!(target, Vec2::new(expected_x, expected_y));

        // When called right after set_cursor_pos (dc.is_set_pos == true), targets cursor_pos.
        ctx.set_cursor_pos(Vec2::new(10.0, 300.0));
        set_scroll_here_y_ex(&mut ctx, 0.0);
        let win = ctx.current_window();
        let spacing_y = win.window_padding.y.max(ctx.style.item_spacing.y);
        assert_eq!(
            win.scroll_target.y,
            (padding.y + 300.0 - spacing_y).trunc()
        );

        // Horizontal layout item fallback via last_item_data.rect.
        let win_pos = {
            let win = ctx.current_window_mut();
            win.dc.layout_type = LayoutType::Horizontal;
            win.dc.is_set_pos = false;
            win.dc.cursor_pos_prev_line.x = win.pos.x + 260.0;
            win.dc.prev_line_size.x = 999.0; // Stale vertical width must be ignored.
            win.pos
        };
        ctx.last_item_data.rect = Rect::from_pos_size(
            Vec2::new(win_pos.x + 200.0, win_pos.y + 40.0),
            Vec2::new(60.0, 20.0),
        );
        set_scroll_here_x(&mut ctx);
        assert_eq!(ctx.current_window().scroll_target.x, 230.0);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn axis_independent_scroll_target_preserves_other_axis() {
        let mut win = Window::new(crate::types::WindowIdx(0), Id(2), "Axis", 0);
        win.size_full = Vec2::new(100.0, 100.0);
        win.scroll = Vec2::new(15.0, 25.0);
        win.scroll_max = Vec2::new(200.0, 200.0);

        set_scroll_y_window(&mut win, 80.0);
        let next = apply_scroll_target(&mut win);
        assert_eq!(next, Vec2::new(15.0, 80.0));
        assert!(!has_pending_scroll_target(&win));
        assert_eq!(
            win.scroll_target_center_ratio,
            Vec2::new(DEFAULT_SCROLL_CENTER_RATIO, DEFAULT_SCROLL_CENTER_RATIO)
        );
    }
}
