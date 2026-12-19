// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 port of focus scope stack management, default item focus,
//! and keyboard focus offset requests (`PushFocusScope`, `PopFocusScope`,
//! `FocusScopeStack`, `SetItemDefaultFocus`, `SetKeyboardFocusHere`).

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::internal::ActiveIdSource;
use crate::types::{Id, ItemFlags, ItemStatusFlags, Rect, WindowFlags, WindowIdx};

define_flags! {
    /// Behavior flags controlling keyboard focus requests made via
    /// [`set_keyboard_focus_here_ex`].
    pub struct FocusRequestFlags(u32) {
        const NONE = 0;
        /// Prefer restoring a previously focused child item within the scope.
        const RESTORE_FOCUSED_CHILD = 1 << 0;
        /// Only count and target items submitted inside the exact focus scope
        /// that was active when the request was issued.
        const WITHIN_SCOPE = 1 << 1;
        /// Activate the focused item with [`ActiveIdSource::Keyboard`] (matches
        /// Dear ImGui's behavior for text/drag/slider inputs).
        const ACTIVATE_ITEM = 1 << 2;
        /// Allow a pending forward offset request to survive one frame boundary
        /// (e.g. when called near the end of a window/frame).
        const ALLOW_WRAP = 1 << 3;
        /// Allow targeting items marked with [`ItemFlags::NO_TAB_STOP`].
        const IGNORE_NO_TAB_STOP = 1 << 4;
        /// Default flags matching Dear ImGui's `SetKeyboardFocusHere()`.
        const DEFAULT = Self::ACTIVATE_ITEM.0 | Self::ALLOW_WRAP.0;
    }
}

/// Entry on the focus scope stack (`ImGuiFocusScopeData`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct FocusScopeData {
    pub id: Id,
    pub window_id: Id,
    pub window_idx: WindowIdx,
}

/// Result captured when [`set_item_default_focus`] selects a default item for
/// an appearing window (mirrors Dear ImGui's `NavInitResult`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct NavInitResult {
    pub id: Id,
    pub window_idx: WindowIdx,
    pub window_id: Id,
    pub focus_scope_id: Id,
    pub rect_rel: Rect,
}

/// Pending request created by [`set_keyboard_focus_here`] /
/// [`set_keyboard_focus_here_ex`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct KeyboardFocusRequest {
    pub active: bool,
    pub window_idx: WindowIdx,
    pub window_id: Id,
    pub scope_id: Id,
    pub remaining_offset: i32,
    pub flags: FocusRequestFlags,
    pub request_frame: i32,
}

/// Standalone, zero-allocation-after-warmup state for focus scopes and
/// keyboard/default focus requests.
///
/// Follows RimGui's architecture with pure safe Rust, arena indices
/// ([`WindowIdx`]), and reusable flat `Vec` storage.
#[derive(Clone, Debug)]
pub struct FocusScopeState {
    stack: Vec<FocusScopeData>,
    current_scope_id: Id,
    focused_id: Id,
    focused_window_idx: WindowIdx,
    focused_scope_id: Id,
    nav_init_request: bool,
    nav_init_result: NavInitResult,
    keyboard_focus_request: KeyboardFocusRequest,
}

impl Default for FocusScopeState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl FocusScopeState {
    /// Creates a new [`FocusScopeState`] with pre-reserved stack capacity.
    pub fn new() -> Self {
        Self {
            stack: Vec::with_capacity(8),
            current_scope_id: Id::INVALID,
            focused_id: Id::INVALID,
            focused_window_idx: WindowIdx::INVALID,
            focused_scope_id: Id::INVALID,
            nav_init_request: true,
            nav_init_result: NavInitResult::default(),
            keyboard_focus_request: KeyboardFocusRequest::default(),
        }
    }

    /// Resets per-frame focus scope state at the start of a new frame.
    ///
    /// Preserves the backing allocation of the focus scope stack. A pending
    /// [`set_keyboard_focus_here`] request with [`FocusRequestFlags::ALLOW_WRAP`]
    /// is allowed to carry over across exactly one frame boundary.
    pub fn new_frame(&mut self, frame_count: i32) {
        self.stack.clear();
        self.current_scope_id = Id::INVALID;
        self.nav_init_request = true;
        self.nav_init_result = NavInitResult::default();

        if self.keyboard_focus_request.active {
            let keep = self
                .keyboard_focus_request
                .flags
                .contains(FocusRequestFlags::ALLOW_WRAP)
                && frame_count <= self.keyboard_focus_request.request_frame.saturating_add(1);
            if !keep {
                self.keyboard_focus_request = KeyboardFocusRequest::default();
            }
        }
    }

    /// Validates that all pushed focus scopes were popped before frame end.
    pub fn end_frame(&mut self) {
        assert!(
            self.stack.is_empty(),
            "Missing pop_focus_scope() call for one or more push_focus_scope() calls"
        );
    }

    /// Cancels any pending [`set_keyboard_focus_here`] request.
    #[inline]
    pub fn clear_keyboard_focus_request(&mut self) {
        self.keyboard_focus_request = KeyboardFocusRequest::default();
    }

    /// Returns `true` if a forward keyboard focus request is currently pending.
    #[inline]
    pub fn has_pending_keyboard_focus_request(&self) -> bool {
        self.keyboard_focus_request.active
    }

    /// Returns the pending keyboard focus request, if any.
    #[inline]
    pub fn pending_keyboard_focus_request(&self) -> Option<&KeyboardFocusRequest> {
        self.keyboard_focus_request
            .active
            .then_some(&self.keyboard_focus_request)
    }

    /// Returns the default focus result recorded this frame, if any.
    #[inline]
    pub fn nav_init_result(&self) -> Option<NavInitResult> {
        self.nav_init_result
            .id
            .is_valid()
            .then_some(self.nav_init_result)
    }

    /// Returns the last item [`Id`] focused through focus scope helpers.
    #[inline]
    pub fn focused_id(&self) -> Id {
        self.focused_id
    }

    /// Returns the [`WindowIdx`] owning [`Self::focused_id`].
    #[inline]
    pub fn focused_window_idx(&self) -> WindowIdx {
        self.focused_window_idx
    }

    /// Returns the focus scope [`Id`] that was active when [`Self::focused_id`]
    /// received focus.
    #[inline]
    pub fn focused_scope_id(&self) -> Id {
        self.focused_scope_id
    }

    /// Returns `true` if `id` is currently present anywhere on the stack.
    #[inline]
    pub fn is_scope_active(&self, id: Id) -> bool {
        id.is_valid() && self.stack.iter().any(|entry| entry.id == id)
    }
}

/// Pushes a focus scope onto the stack (`ImGui::PushFocusScope`).
///
/// Associates `id` with the current window in `ctx` (or [`Id::INVALID`] /
/// [`WindowIdx::INVALID`] if called outside a window).
pub fn push_focus_scope(ctx: &Context, state: &mut FocusScopeState, id: Id) {
    let window_idx = ctx.current_window_idx;
    let window_id = if window_idx.is_valid() && window_idx.as_usize() < ctx.windows.len() {
        ctx.windows[window_idx.as_usize()].id
    } else {
        Id::INVALID
    };
    state.stack.push(FocusScopeData {
        id,
        window_id,
        window_idx,
    });
    state.current_scope_id = id;
}

/// Pops the top focus scope from the stack (`ImGui::PopFocusScope`).
///
/// # Panics
///
/// Panics if the focus scope stack is empty, matching Dear ImGui's
/// `IM_ASSERT(g.FocusScopeStack.Size > 0)`.
pub fn pop_focus_scope(state: &mut FocusScopeState) -> FocusScopeData {
    let popped = state
        .stack
        .pop()
        .expect("pop_focus_scope() called on empty focus scope stack");
    state.current_scope_id = state.stack.last().map_or(Id::INVALID, |entry| entry.id);
    popped
}

/// Returns a read-only slice of the active focus scope stack
/// (`ImGuiContext::FocusScopeStack`).
#[inline]
pub fn focus_scope_stack(state: &FocusScopeState) -> &[FocusScopeData] {
    &state.stack
}

/// Returns the currently active focus scope [`Id`]
/// (`ImGui::GetCurrentFocusScope`), or [`Id::INVALID`] if the stack is empty.
#[inline]
pub fn get_current_focus_scope(state: &FocusScopeState) -> Id {
    state.current_scope_id
}

/// Returns the innermost focus scope [`Id`] pushed for `window_idx`, or
/// [`Id::INVALID`] if none is active on the stack.
#[inline]
pub fn get_focus_scope_for_window(state: &FocusScopeState, window_idx: WindowIdx) -> Id {
    if !window_idx.is_valid() {
        return Id::INVALID;
    }
    state
        .stack
        .iter()
        .rev()
        .find(|entry| entry.window_idx == window_idx)
        .map_or(Id::INVALID, |entry| entry.id)
}

/// Moves navigation focus to `id` inside `window_idx` (`ImGui::SetFocusID`).
///
/// Passing [`Id::INVALID`] clears the focused item ID. Respects
/// [`WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS`] when focusing the window.
pub fn set_focus_id(
    ctx: &mut Context,
    state: &mut FocusScopeState,
    id: Id,
    window_idx: WindowIdx,
) {
    if !id.is_valid() {
        ctx.nav_id = Id::INVALID;
        state.focused_id = Id::INVALID;
        state.focused_window_idx = WindowIdx::INVALID;
        state.focused_scope_id = Id::INVALID;
        return;
    }
    if !window_idx.is_valid() || window_idx.as_usize() >= ctx.windows.len() {
        return;
    }
    let no_bring = ctx.windows[window_idx.as_usize()]
        .flags
        .contains(WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS);
    ctx.focus_window(window_idx, !no_bring);
    ctx.nav_id = id;
    state.focused_id = id;
    state.focused_window_idx = window_idx;
    state.focused_scope_id = state.current_scope_id;
}

/// Marks the last submitted item as the default focused item of a newly
/// appearing window (`ImGui::SetItemDefaultFocus`).
///
/// Scrolls the item into view when it lies outside the window's inner clip
/// rectangle. Returns `true` if default focus was applied.
#[inline]
pub fn set_item_default_focus(ctx: &mut Context, state: &mut FocusScopeState) -> bool {
    set_item_default_focus_ex(ctx, state, true)
}

/// Extended variant of [`set_item_default_focus`] allowing callers to opt out
/// of updating the window's scroll target when the item is clipped.
pub fn set_item_default_focus_ex(
    ctx: &mut Context,
    state: &mut FocusScopeState,
    scroll_into_view: bool,
) -> bool {
    let window_idx = ctx.current_window_idx;
    if !window_idx.is_valid() || window_idx.as_usize() >= ctx.windows.len() {
        return false;
    }
    let last = ctx.last_item_data;
    if !last.id.is_valid()
        || last
            .in_flags
            .intersects(ItemFlags::NO_NAV | ItemFlags::NO_NAV_DEFAULT_FOCUS)
    {
        return false;
    }
    // Matches Dear ImGui's guard: allow the initial request OR subsequent
    // overrides within the same appearing frame (e.g. combo/listbox loops).
    if !state.nav_init_request && !state.nav_init_result.id.is_valid() {
        return false;
    }

    let (appearing, no_nav_focus, win_id, root_idx, win_pos, work_min_y, scroll_y, clip) = {
        let win = &ctx.windows[window_idx.as_usize()];
        (
            win.appearing,
            win.flags.contains(WindowFlags::NO_NAV_FOCUS),
            win.id,
            win.root_window_idx,
            win.pos,
            win.work_rect.min.y,
            win.scroll.y,
            win.inner_clip_rect,
        )
    };
    if !appearing || no_nav_focus {
        return false;
    }
    if ctx.nav_window_idx != root_idx && ctx.nav_window_idx != window_idx {
        return false;
    }

    let rect_rel = Rect::new(last.nav_rect.min - win_pos, last.nav_rect.max - win_pos);
    state.nav_init_request = false;
    state.nav_init_result = NavInitResult {
        id: last.id,
        window_idx,
        window_id: win_id,
        focus_scope_id: state.current_scope_id,
        rect_rel,
    };

    ctx.nav_id = last.id;
    state.focused_id = last.id;
    state.focused_window_idx = window_idx;
    state.focused_scope_id = state.current_scope_id;

    if scroll_into_view && clip.height() > 0.0 {
        if last.nav_rect.min.y < clip.min.y {
            let target_y = (last.nav_rect.min.y - work_min_y + scroll_y).max(0.0);
            let win = &mut ctx.windows[window_idx.as_usize()];
            win.scroll_target.y = target_y;
            win.scroll_target_center_ratio.y = 0.0;
        } else if last.nav_rect.max.y > clip.max.y {
            let target_y =
                (last.nav_rect.max.y - work_min_y + scroll_y - clip.height()).max(0.0);
            let win = &mut ctx.windows[window_idx.as_usize()];
            win.scroll_target.y = target_y;
            win.scroll_target_center_ratio.y = 1.0;
        }
    }

    true
}

/// Moves keyboard focus to the next widget (or previous widget when
/// `offset == -1`) (`ImGui::SetKeyboardFocusHere`).
///
/// - `offset == -1`: focus the previously submitted item immediately.
/// - `offset == 0`: focus the very next eligible item.
/// - `offset > 0`: skip `offset` eligible items and focus the following one.
///
/// Returns `true` if focus was applied immediately (`offset == -1`) or if the
/// forward request was queued (`offset >= 0`).
///
/// # Panics
///
/// Panics if `offset < -1`, matching Dear ImGui's `IM_ASSERT(offset >= -1)`.
#[inline]
pub fn set_keyboard_focus_here(
    ctx: &mut Context,
    state: &mut FocusScopeState,
    offset: i32,
) -> bool {
    set_keyboard_focus_here_ex(ctx, state, offset, FocusRequestFlags::DEFAULT)
}

/// Extended variant of [`set_keyboard_focus_here`] accepting explicit
/// [`FocusRequestFlags`].
///
/// # Panics
///
/// Panics if `offset < -1`.
pub fn set_keyboard_focus_here_ex(
    ctx: &mut Context,
    state: &mut FocusScopeState,
    offset: i32,
    flags: FocusRequestFlags,
) -> bool {
    assert!(
        offset >= -1,
        "set_keyboard_focus_here() offset must be >= -1"
    );

    let window_idx = ctx.current_window_idx;
    if !window_idx.is_valid() || window_idx.as_usize() >= ctx.windows.len() {
        return false;
    }
    let (skip_items, no_nav_focus, win_id) = {
        let win = &ctx.windows[window_idx.as_usize()];
        (
            win.skip_items,
            win.flags.contains(WindowFlags::NO_NAV_FOCUS),
            win.id,
        )
    };
    if skip_items || no_nav_focus {
        return false;
    }

    // Explicit keyboard focus overrides any default-focus initialization for
    // this frame (matches Dear ImGui).
    state.nav_init_request = false;

    if offset == -1 {
        state.keyboard_focus_request = KeyboardFocusRequest::default();
        if ctx.is_disabled() {
            return false;
        }
        let last = ctx.last_item_data;
        if !last.id.is_valid() || last.in_flags.contains(ItemFlags::NO_NAV) {
            return false;
        }
        if !flags.contains(FocusRequestFlags::IGNORE_NO_TAB_STOP)
            && last.in_flags.contains(ItemFlags::NO_TAB_STOP)
        {
            return false;
        }
        apply_keyboard_focus(ctx, state, last.id, window_idx, flags);
        return true;
    }

    state.keyboard_focus_request = KeyboardFocusRequest {
        active: true,
        window_idx,
        window_id: win_id,
        scope_id: state.current_scope_id,
        remaining_offset: offset,
        flags,
        request_frame: ctx.frame_count,
    };
    true
}

/// Steps any pending [`set_keyboard_focus_here`] request as an item is added.
///
/// Call after `ctx.item_add(bb, id)` with the item's effective [`ItemFlags`].
/// Returns `true` if this item received keyboard focus.
pub fn notify_item_added(
    ctx: &mut Context,
    state: &mut FocusScopeState,
    id: Id,
    item_flags: ItemFlags,
) -> bool {
    if !state.keyboard_focus_request.active || !id.is_valid() || ctx.is_disabled() {
        return false;
    }
    let window_idx = ctx.current_window_idx;
    if !window_idx.is_valid() || window_idx != state.keyboard_focus_request.window_idx {
        return false;
    }
    if item_flags.contains(ItemFlags::NO_NAV) {
        return false;
    }
    let req_flags = state.keyboard_focus_request.flags;
    if !req_flags.contains(FocusRequestFlags::IGNORE_NO_TAB_STOP)
        && item_flags.contains(ItemFlags::NO_TAB_STOP)
    {
        return false;
    }
    if req_flags.contains(FocusRequestFlags::WITHIN_SCOPE)
        && state.current_scope_id != state.keyboard_focus_request.scope_id
    {
        return false;
    }

    if state.keyboard_focus_request.remaining_offset > 0 {
        state.keyboard_focus_request.remaining_offset -= 1;
        return false;
    }

    state.keyboard_focus_request = KeyboardFocusRequest::default();
    apply_keyboard_focus(ctx, state, id, window_idx, req_flags);
    true
}

fn apply_keyboard_focus(
    ctx: &mut Context,
    state: &mut FocusScopeState,
    id: Id,
    window_idx: WindowIdx,
    flags: FocusRequestFlags,
) {
    set_focus_id(ctx, state, id, window_idx);
    if ctx.last_item_data.id == id {
        ctx.last_item_data
            .status_flags
            .insert(ItemStatusFlags::FOCUSED_BY_TABBING);
    }
    if flags.contains(FocusRequestFlags::ACTIVATE_ITEM) {
        ctx.set_active_id(id, window_idx);
        ctx.active_id_source = ActiveIdSource::Keyboard;
        ctx.nav_cursor_visible = false;
    } else {
        ctx.nav_cursor_visible = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Cond, Vec2};

    fn begin_test_window(ctx: &mut Context, name: &str, flags: WindowFlags) {
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 200.0), Cond::ALWAYS);
        assert!(ctx.begin_ex(name, None, flags));
    }

    fn add_test_item(
        ctx: &mut Context,
        state: &mut FocusScopeState,
        id: Id,
        rect: Rect,
        flags: ItemFlags,
    ) -> bool {
        ctx.next_item_data.item_flags = flags;
        let _ = ctx.item_add(rect, id);
        notify_item_added(ctx, state, id, flags)
    }

    #[test]
    fn focus_scope_push_pop_stack_and_window_lookup() {
        let mut ctx = Context::new();
        let mut state = FocusScopeState::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        assert_eq!(get_current_focus_scope(&state), Id::INVALID);
        assert!(focus_scope_stack(&state).is_empty());

        // Outside any window pushes INVALID window metadata.
        push_focus_scope(&ctx, &mut state, Id(1));
        assert_eq!(focus_scope_stack(&state).len(), 1);
        assert_eq!(focus_scope_stack(&state)[0].window_idx, WindowIdx::INVALID);
        assert_eq!(focus_scope_stack(&state)[0].window_id, Id::INVALID);
        assert_eq!(get_current_focus_scope(&state), Id(1));
        pop_focus_scope(&mut state);

        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        begin_test_window(&mut ctx, "ScopeWinA", WindowFlags::NONE);
        let win_a_idx = ctx.current_window_idx;
        let win_a_id = ctx.windows[win_a_idx.as_usize()].id;

        push_focus_scope(&ctx, &mut state, Id(10));
        push_focus_scope(&ctx, &mut state, Id(20));
        assert_eq!(focus_scope_stack(&state).len(), 2);
        assert_eq!(get_current_focus_scope(&state), Id(20));
        assert_eq!(get_focus_scope_for_window(&state, win_a_idx), Id(20));
        assert!(state.is_scope_active(Id(10)));
        assert!(state.is_scope_active(Id(20)));
        assert!(!state.is_scope_active(Id(30)));
        assert_eq!(focus_scope_stack(&state)[0].window_id, win_a_id);
        ctx.end();

        begin_test_window(&mut ctx, "ScopeWinB", WindowFlags::NONE);
        let win_b_idx = ctx.current_window_idx;
        push_focus_scope(&ctx, &mut state, Id(30));
        assert_eq!(get_focus_scope_for_window(&state, win_a_idx), Id(20));
        assert_eq!(get_focus_scope_for_window(&state, win_b_idx), Id(30));
        assert_eq!(
            get_focus_scope_for_window(&state, WindowIdx::INVALID),
            Id::INVALID
        );

        let p30 = pop_focus_scope(&mut state);
        assert_eq!(p30.id, Id(30));
        assert_eq!(p30.window_idx, win_b_idx);
        assert_eq!(get_current_focus_scope(&state), Id(20));
        ctx.end();

        assert_eq!(pop_focus_scope(&mut state).id, Id(20));
        assert_eq!(pop_focus_scope(&mut state).id, Id(10));
        assert_eq!(get_current_focus_scope(&state), Id::INVALID);
        assert!(focus_scope_stack(&state).is_empty());

        state.end_frame();
        ctx.end_frame();
    }

    #[test]
    #[should_panic(expected = "pop_focus_scope() called on empty focus scope stack")]
    fn pop_focus_scope_empty_panics() {
        let mut state = FocusScopeState::new();
        let _ = pop_focus_scope(&mut state);
    }

    #[test]
    #[should_panic(expected = "Missing pop_focus_scope()")]
    fn end_frame_with_unpopped_scope_panics() {
        let ctx = Context::new();
        let mut state = FocusScopeState::new();
        push_focus_scope(&ctx, &mut state, Id(42));
        state.end_frame();
    }

    #[test]
    fn set_item_default_focus_appearing_override_and_guards() {
        let mut ctx = Context::new();
        let mut state = FocusScopeState::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        // Frame 1: appearing window accepts default focus and records rect_rel.
        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        begin_test_window(&mut ctx, "DefaultWin", WindowFlags::NONE);
        let win_idx = ctx.current_window_idx;

        // NO_NAV_DEFAULT_FOCUS must be rejected.
        let r1 = Rect::from_pos_size(Vec2::new(10.0, 30.0), Vec2::new(80.0, 20.0));
        add_test_item(&mut ctx, &mut state, Id(1), r1, ItemFlags::NO_NAV_DEFAULT_FOCUS);
        assert!(!set_item_default_focus(&mut ctx, &mut state));

        // First eligible item sets default focus.
        let r2 = Rect::from_pos_size(Vec2::new(10.0, 60.0), Vec2::new(80.0, 20.0));
        add_test_item(&mut ctx, &mut state, Id(2), r2, ItemFlags::NONE);
        assert!(set_item_default_focus(&mut ctx, &mut state));
        assert!(ctx.is_item_focused());
        assert_eq!(ctx.nav_id, Id(2));
        assert_eq!(state.focused_id(), Id(2));
        assert_eq!(state.focused_window_idx(), win_idx);

        // Second call in the same appearing frame overrides (combo/listbox pattern),
        // and scrolls into view when below inner_clip_rect.
        let r3 = Rect::from_pos_size(Vec2::new(10.0, 400.0), Vec2::new(80.0, 20.0));
        add_test_item(&mut ctx, &mut state, Id(3), r3, ItemFlags::NONE);
        assert!(set_item_default_focus(&mut ctx, &mut state));
        assert_eq!(ctx.nav_id, Id(3));
        let res = state.nav_init_result().expect("nav_init_result recorded");
        assert_eq!(res.id, Id(3));
        assert_eq!(res.window_idx, win_idx);
        assert_eq!(res.rect_rel, r3);
        assert!(ctx.windows[win_idx.as_usize()].scroll_target.y > 0.0);
        assert_eq!(
            ctx.windows[win_idx.as_usize()].scroll_target_center_ratio.y,
            1.0
        );

        // NO_NAV item must be rejected.
        let r4 = Rect::from_pos_size(Vec2::new(10.0, 430.0), Vec2::new(80.0, 20.0));
        add_test_item(&mut ctx, &mut state, Id(4), r4, ItemFlags::NO_NAV);
        assert!(!set_item_default_focus(&mut ctx, &mut state));

        ctx.end();
        state.end_frame();
        ctx.end_frame();

        // Frame 2: window is no longer appearing -> returns false.
        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        begin_test_window(&mut ctx, "DefaultWin", WindowFlags::NONE);
        add_test_item(&mut ctx, &mut state, Id(5), r2, ItemFlags::NONE);
        assert!(!set_item_default_focus(&mut ctx, &mut state));
        ctx.end();
        state.end_frame();
        ctx.end_frame();
    }

    #[test]
    fn set_item_default_focus_respects_no_nav_focus_window() {
        let mut ctx = Context::new();
        let mut state = FocusScopeState::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        begin_test_window(&mut ctx, "NoNavWin", WindowFlags::NO_NAV_FOCUS);
        let r = Rect::from_pos_size(Vec2::new(10.0, 30.0), Vec2::new(80.0, 20.0));
        add_test_item(&mut ctx, &mut state, Id(11), r, ItemFlags::NONE);
        assert!(!set_item_default_focus(&mut ctx, &mut state));
        ctx.end();
        state.end_frame();
        ctx.end_frame();
    }

    #[test]
    fn set_keyboard_focus_here_negative_zero_and_positive_offsets() {
        let mut ctx = Context::new();
        let mut state = FocusScopeState::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        begin_test_window(&mut ctx, "KbWin", WindowFlags::NONE);
        let r = Rect::from_pos_size(Vec2::new(10.0, 30.0), Vec2::new(80.0, 20.0));

        // offset == -1 targets previous item immediately and activates with Keyboard source.
        add_test_item(&mut ctx, &mut state, Id(100), r, ItemFlags::NONE);
        assert!(set_keyboard_focus_here(&mut ctx, &mut state, -1));
        assert_eq!(ctx.nav_id, Id(100));
        assert_eq!(ctx.active_id, Id(100));
        assert_eq!(ctx.active_id_source, ActiveIdSource::Keyboard);
        assert!(!ctx.nav_cursor_visible);
        assert!(
            ctx.last_item_data
                .status_flags
                .contains(ItemStatusFlags::FOCUSED_BY_TABBING)
        );

        // offset == -1 rejects NO_TAB_STOP unless IGNORE_NO_TAB_STOP is set.
        add_test_item(&mut ctx, &mut state, Id(101), r, ItemFlags::NO_TAB_STOP);
        assert!(!set_keyboard_focus_here(&mut ctx, &mut state, -1));
        assert!(set_keyboard_focus_here_ex(
            &mut ctx,
            &mut state,
            -1,
            FocusRequestFlags::IGNORE_NO_TAB_STOP,
        ));
        assert_eq!(ctx.nav_id, Id(101));
        assert!(ctx.nav_cursor_visible);

        // offset == 0 skips INVALID, NO_TAB_STOP, NO_NAV, and disabled items.
        assert!(set_keyboard_focus_here(&mut ctx, &mut state, 0));
        assert!(state.has_pending_keyboard_focus_request());
        assert!(!add_test_item(
            &mut ctx,
            &mut state,
            Id::INVALID,
            r,
            ItemFlags::NONE
        ));
        assert!(!add_test_item(
            &mut ctx,
            &mut state,
            Id(102),
            r,
            ItemFlags::NO_TAB_STOP
        ));
        assert!(!add_test_item(
            &mut ctx,
            &mut state,
            Id(103),
            r,
            ItemFlags::NO_NAV
        ));
        ctx.begin_disabled(true);
        assert!(!add_test_item(
            &mut ctx,
            &mut state,
            Id(104),
            r,
            ItemFlags::NONE
        ));
        ctx.end_disabled();
        assert!(add_test_item(
            &mut ctx,
            &mut state,
            Id(105),
            r,
            ItemFlags::NONE
        ));
        assert_eq!(ctx.nav_id, Id(105));
        assert_eq!(ctx.active_id, Id(105));
        assert!(!state.has_pending_keyboard_focus_request());

        // offset == 2 skips two eligible items and focuses the third.
        assert!(set_keyboard_focus_here(&mut ctx, &mut state, 2));
        assert!(!add_test_item(
            &mut ctx,
            &mut state,
            Id(201),
            r,
            ItemFlags::NONE
        ));
        assert!(!add_test_item(
            &mut ctx,
            &mut state,
            Id(202),
            r,
            ItemFlags::NONE
        ));
        assert!(add_test_item(
            &mut ctx,
            &mut state,
            Id(203),
            r,
            ItemFlags::NONE
        ));
        assert_eq!(ctx.nav_id, Id(203));
        assert_eq!(ctx.active_id, Id(203));

        ctx.end();
        state.end_frame();
        ctx.end_frame();
    }

    #[test]
    #[should_panic(expected = "offset must be >= -1")]
    fn set_keyboard_focus_here_below_minus_one_panics() {
        let mut ctx = Context::new();
        let mut state = FocusScopeState::new();
        let _ = set_keyboard_focus_here(&mut ctx, &mut state, -2);
    }

    #[test]
    fn keyboard_focus_wrap_scope_filter_and_window_isolation() {
        let mut ctx = Context::new();
        let mut state = FocusScopeState::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let r = Rect::from_pos_size(Vec2::new(10.0, 30.0), Vec2::new(80.0, 20.0));

        // Frame 1: queue a request with ALLOW_WRAP | WITHIN_SCOPE.
        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        begin_test_window(&mut ctx, "WinA", WindowFlags::NONE);
        push_focus_scope(&ctx, &mut state, Id(77));
        assert!(set_keyboard_focus_here_ex(
            &mut ctx,
            &mut state,
            0,
            FocusRequestFlags::ALLOW_WRAP | FocusRequestFlags::WITHIN_SCOPE,
        ));
        pop_focus_scope(&mut state);
        ctx.end();

        // Different window must not consume WinA's request.
        begin_test_window(&mut ctx, "WinB", WindowFlags::NONE);
        push_focus_scope(&ctx, &mut state, Id(77));
        assert!(!add_test_item(
            &mut ctx,
            &mut state,
            Id(999),
            r,
            ItemFlags::NONE
        ));
        pop_focus_scope(&mut state);
        ctx.end();
        state.end_frame();
        ctx.end_frame();

        // Frame 2: request survives 1 frame boundary and ignores mismatched scope.
        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        assert!(state.has_pending_keyboard_focus_request());
        begin_test_window(&mut ctx, "WinA", WindowFlags::NONE);
        push_focus_scope(&ctx, &mut state, Id(88));
        assert!(!add_test_item(
            &mut ctx,
            &mut state,
            Id(300),
            r,
            ItemFlags::NONE
        ));
        pop_focus_scope(&mut state);

        push_focus_scope(&ctx, &mut state, Id(77));
        assert!(add_test_item(
            &mut ctx,
            &mut state,
            Id(301),
            r,
            ItemFlags::NONE
        ));
        assert_eq!(ctx.nav_id, Id(301));
        assert_eq!(state.focused_scope_id(), Id(77));
        assert!(ctx.nav_cursor_visible);
        pop_focus_scope(&mut state);
        ctx.end();
        state.end_frame();
        ctx.end_frame();

        // Request without ALLOW_WRAP expires on the next frame.
        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        begin_test_window(&mut ctx, "WinA", WindowFlags::NONE);
        assert!(set_keyboard_focus_here_ex(
            &mut ctx,
            &mut state,
            0,
            FocusRequestFlags::NONE,
        ));
        ctx.end();
        state.end_frame();
        ctx.end_frame();

        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        assert!(!state.has_pending_keyboard_focus_request());
        ctx.end_frame();
    }

    #[test]
    fn set_focus_id_clears_and_respects_no_bring_to_front() {
        let mut ctx = Context::new();
        let mut state = FocusScopeState::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        begin_test_window(&mut ctx, "BackWin", WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS);
        let back_idx = ctx.current_window_idx;
        ctx.end();

        begin_test_window(&mut ctx, "FrontWin", WindowFlags::NONE);
        let front_idx = ctx.current_window_idx;
        ctx.end();

        assert_eq!(ctx.windows_focus_order.last().copied(), Some(front_idx));
        set_focus_id(&mut ctx, &mut state, Id(555), back_idx);
        assert_eq!(ctx.nav_id, Id(555));
        assert_eq!(ctx.nav_window_idx, back_idx);
        assert_eq!(ctx.windows_focus_order.last().copied(), Some(front_idx));

        set_focus_id(&mut ctx, &mut state, Id::INVALID, back_idx);
        assert_eq!(ctx.nav_id, Id::INVALID);
        assert_eq!(state.focused_id(), Id::INVALID);
        assert_eq!(state.focused_window_idx(), WindowIdx::INVALID);
        ctx.end_frame();
    }

    #[test]
    fn focus_scope_stack_reuses_capacity_across_frames() {
        let mut ctx = Context::new();
        let mut state = FocusScopeState::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        // Warmup frame
        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        begin_test_window(&mut ctx, "CapWin", WindowFlags::NONE);
        for i in 1..=12 {
            push_focus_scope(&ctx, &mut state, Id(i));
        }
        for _ in 1..=12 {
            let _ = pop_focus_scope(&mut state);
        }
        ctx.end();
        state.end_frame();
        ctx.end_frame();

        let cap = state.stack.capacity();
        assert!(cap >= 12);

        // Second frame must not reallocate.
        ctx.new_frame();
        state.new_frame(ctx.frame_count);
        begin_test_window(&mut ctx, "CapWin", WindowFlags::NONE);
        for i in 1..=12 {
            push_focus_scope(&ctx, &mut state, Id(i));
        }
        for _ in 1..=12 {
            let _ = pop_focus_scope(&mut state);
        }
        ctx.end();
        state.end_frame();
        ctx.end_frame();

        assert_eq!(state.stack.capacity(), cap);
    }
}
