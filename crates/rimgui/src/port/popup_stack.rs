// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 port of `PopupFlags`, `PopupData`, `PopupStackState`,
//! modal dimming transitions, nested menu hierarchy tracking, and
//! `find_best_window_pos_for_popup_ex` (`imgui.cpp` / `imgui_internal.h`).
//!
//! Pure safe Rust (Edition 2024), zero external crates, zero global mutable
//! state, zero `Rc<RefCell<_>>`, and zero heap allocations per frame after
//! warmup.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::internal::Io;
use crate::types::{
    Col, Color, Direction, HoveredFlags, Id, MouseButton, Rect, Style, Vec2, Vec4, WindowFlags,
    WindowIdx,
};

/// Default ramp speed for modal background dimming (`g.DimBgRatio += dt * 6.0f`
/// in Dear ImGui `imgui.cpp`, transitioning `0.0 -> 1.0` in ~167 ms).
pub const DEFAULT_MODAL_DIM_ANIM_SPEED: f32 = 6.0;

/// Default maximum nesting guard used when walking window parent chains to
/// protect against malformed cycles in arena indices.
const MAX_PARENT_CHAIN_DEPTH: usize = 128;

// ---------------------------------------------------------------------------
// PopupFlags (ImGuiPopupFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Popup opening and query flags matching Dear ImGui's `ImGuiPopupFlags_`.
    ///
    /// Bit layout mirrors `imgui.h` 1:1: the low 5 bits (`0x1F`) encode the
    /// [`MouseButton`] index (defaulting to [`MouseButton::Right`] = `1`).
    pub struct PopupFlags(u32) {
        /// No flags set (implies left mouse button when passed to button queries).
        const NONE = 0;
        /// Open on left mouse button (`ImGuiPopupFlags_MouseButtonLeft`).
        const MOUSE_BUTTON_LEFT = 0;
        /// Open on right mouse button (`ImGuiPopupFlags_MouseButtonRight`).
        const MOUSE_BUTTON_RIGHT = 1;
        /// Open on middle mouse button (`ImGuiPopupFlags_MouseButtonMiddle`).
        const MOUSE_BUTTON_MIDDLE = 2;
        /// Bitmask covering the mouse button index field (`ImGuiPopupFlags_MouseButtonMask_`).
        const MOUSE_BUTTON_MASK = 0x1F;
        /// Default mouse button index (`ImGuiPopupFlags_MouseButtonDefault_`).
        const MOUSE_BUTTON_DEFAULT = 1;
        /// Do not reopen or reset a popup if it is already open at the current level
        /// (`ImGuiPopupFlags_NoReopen`).
        const NO_REOPEN = 1 << 5;
        /// Do not open if another popup is already open at the current level
        /// (`ImGuiPopupFlags_NoOpenOverExistingPopup`).
        const NO_OPEN_OVER_EXISTING_POPUP = 1 << 7;
        /// Do not open when clicking over an hovered item
        /// (`ImGuiPopupFlags_NoOpenOverItems`).
        const NO_OPEN_OVER_ITEMS = 1 << 8;
        /// Match any popup ID (`ImGuiPopupFlags_AnyPopupId`).
        const ANY_POPUP_ID = 1 << 10;
        /// Match popups at any nesting level (`ImGuiPopupFlags_AnyPopupLevel`).
        const ANY_POPUP_LEVEL = 1 << 11;
        /// Match any open popup at any level (`ImGuiPopupFlags_AnyPopup`).
        const ANY_POPUP = Self::ANY_POPUP_ID.0 | Self::ANY_POPUP_LEVEL.0;
    }
}

impl PopupFlags {
    /// Extracts the encoded [`MouseButton`] index from `MOUSE_BUTTON_MASK`.
    ///
    /// Out-of-range values fall back to [`MouseButton::Right`], matching
    /// Dear ImGui's default popup button.
    #[inline]
    pub const fn mouse_button(self) -> MouseButton {
        match self.0 & Self::MOUSE_BUTTON_MASK.0 {
            0 => MouseButton::Left,
            1 => MouseButton::Right,
            2 => MouseButton::Middle,
            3 => MouseButton::Button3,
            4 => MouseButton::Button4,
            _ => MouseButton::Right,
        }
    }

    /// Returns a copy of `self` with its mouse button field replaced by `button`.
    #[inline]
    pub const fn with_mouse_button(self, button: MouseButton) -> Self {
        Self((self.0 & !Self::MOUSE_BUTTON_MASK.0) | (button as u32 & Self::MOUSE_BUTTON_MASK.0))
    }

    /// Returns `true` if [`Self::NO_REOPEN`] is set.
    #[inline]
    pub const fn no_reopen(self) -> bool {
        self.contains(Self::NO_REOPEN)
    }

    /// Returns `true` if [`Self::NO_OPEN_OVER_EXISTING_POPUP`] is set.
    #[inline]
    pub const fn no_open_over_existing_popup(self) -> bool {
        self.contains(Self::NO_OPEN_OVER_EXISTING_POPUP)
    }

    /// Returns `true` if [`Self::NO_OPEN_OVER_ITEMS`] is set.
    #[inline]
    pub const fn no_open_over_items(self) -> bool {
        self.contains(Self::NO_OPEN_OVER_ITEMS)
    }

    /// Returns `true` if [`Self::ANY_POPUP_ID`] is set.
    #[inline]
    pub const fn any_popup_id(self) -> bool {
        self.contains(Self::ANY_POPUP_ID)
    }

    /// Returns `true` if [`Self::ANY_POPUP_LEVEL`] is set.
    #[inline]
    pub const fn any_popup_level(self) -> bool {
        self.contains(Self::ANY_POPUP_LEVEL)
    }
}

// ---------------------------------------------------------------------------
// PopupPositionPolicy (ImGuiPopupPositionPolicy)
// ---------------------------------------------------------------------------

/// Positioning strategy used by [`find_best_window_pos_for_popup_ex`], matching
/// Dear ImGui's `ImGuiPopupPositionPolicy`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PopupPositionPolicy {
    /// Context menus, regular popups, and cascading child menus.
    #[default]
    Default = 0,
    /// Drop-down list positioned below or above the combo preview frame.
    ComboBox = 1,
    /// Floating tooltip that avoids overlapping `r_avoid` when non-empty.
    Tooltip = 2,
}

// ---------------------------------------------------------------------------
// PopupData (ImGuiPopupData)
// ---------------------------------------------------------------------------

/// Persistent entry on the open or begin popup stack (`ImGuiPopupData`).
///
/// Uses RimGui's [`WindowIdx`] arena handles instead of raw pointers.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PopupData {
    /// Popup window ID assigned on `open_popup_ex`.
    pub popup_id: Id,
    /// Arena index of the popup window once begun (`WindowIdx::INVALID` before first begin).
    pub window_idx: WindowIdx,
    /// Nav/focus window to restore when this popup closes (`RestoreNavWindowAfter`).
    pub backup_nav_window_idx: WindowIdx,
    /// Parent navigation layer (`0` = main layer, `1` = menu layer).
    pub parent_nav_layer: i32,
    /// Frame number when this popup was opened (`OpenFrameCount`).
    pub open_frame_count: i32,
    /// Parent ID stack top when `open_popup_ex` was called (`OpenParentId`).
    pub open_parent_id: Id,
    /// Preferred anchor position computed on open (`OpenPopupPos`).
    pub open_popup_pos: Vec2,
    /// Mouse position captured on open (`OpenMousePos`).
    pub open_mouse_pos: Vec2,
    /// Whether this popup is a modal dialog (`WindowFlags::MODAL`).
    pub is_modal: bool,
    /// Whether this popup is a cascading child menu (`WindowFlags::CHILD_MENU`).
    pub is_child_menu: bool,
}

impl Default for PopupData {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl PopupData {
    /// Constructs an empty/invalid [`PopupData`] slot.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            popup_id: Id::INVALID,
            window_idx: WindowIdx::INVALID,
            backup_nav_window_idx: WindowIdx::INVALID,
            parent_nav_layer: 0,
            open_frame_count: -1,
            open_parent_id: Id::INVALID,
            open_popup_pos: Vec2::ZERO,
            open_mouse_pos: Vec2::ZERO,
            is_modal: false,
            is_child_menu: false,
        }
    }

    /// Creates a new popup entry capturing context frame, parent ID, and anchor positions.
    #[inline]
    pub const fn new(
        popup_id: Id,
        backup_nav_window_idx: WindowIdx,
        parent_nav_layer: i32,
        open_frame_count: i32,
        open_parent_id: Id,
        open_popup_pos: Vec2,
        open_mouse_pos: Vec2,
    ) -> Self {
        Self {
            popup_id,
            window_idx: WindowIdx::INVALID,
            backup_nav_window_idx,
            parent_nav_layer,
            open_frame_count,
            open_parent_id,
            open_popup_pos,
            open_mouse_pos,
            is_modal: false,
            is_child_menu: false,
        }
    }

    /// Returns `true` if this entry carries a valid popup ID.
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.popup_id.is_valid()
    }
}

// ---------------------------------------------------------------------------
// PopupStackState (OpenPopupStack / BeginPopupStack / modal dimming)
// ---------------------------------------------------------------------------

/// Standalone state machine mirroring Dear ImGui's `OpenPopupStack`,
/// `BeginPopupStack`, nested menu tracking, and animated modal dimming factor.
#[derive(Clone, Debug)]
pub struct PopupStackState {
    open_popup_stack: Vec<PopupData>,
    begin_popup_stack: Vec<PopupData>,
    next_nav_restore_window_idx: WindowIdx,
    modal_dim_ratio: f32,
    modal_dim_anim_speed: f32,
}

impl Default for PopupStackState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PopupStackState {
    /// Creates a new [`PopupStackState`] with pre-reserved stack storage.
    pub fn new() -> Self {
        Self {
            open_popup_stack: Vec::with_capacity(8),
            begin_popup_stack: Vec::with_capacity(8),
            next_nav_restore_window_idx: WindowIdx::INVALID,
            modal_dim_ratio: 0.0,
            modal_dim_anim_speed: DEFAULT_MODAL_DIM_ANIM_SPEED,
        }
    }

    /// Resets per-frame `begin_popup_stack` and advances modal background dimming.
    ///
    /// Preserves backing `Vec` capacities so steady-state frames perform zero
    /// heap allocations.
    pub fn new_frame(&mut self, delta_time: f32) {
        self.begin_popup_stack.clear();
        self.next_nav_restore_window_idx = WindowIdx::INVALID;
        self.update_modal_dimming(delta_time);
    }

    /// Clears both popup stacks and resets modal dimming to `0.0`.
    pub fn clear(&mut self) {
        self.open_popup_stack.clear();
        self.begin_popup_stack.clear();
        self.next_nav_restore_window_idx = WindowIdx::INVALID;
        self.modal_dim_ratio = 0.0;
    }

    /// Returns the slice of currently open popups (`g.OpenPopupStack`).
    #[inline]
    pub fn open_popup_stack(&self) -> &[PopupData] {
        &self.open_popup_stack
    }

    /// Returns the slice of popups currently inside `begin`/`end` this frame
    /// (`g.BeginPopupStack`).
    #[inline]
    pub fn begin_popup_stack(&self) -> &[PopupData] {
        &self.begin_popup_stack
    }

    /// Number of currently open popups.
    #[inline]
    pub fn open_popup_count(&self) -> usize {
        self.open_popup_stack.len()
    }

    /// Number of currently active `begin_popup` scopes (current nesting depth).
    #[inline]
    pub fn begin_popup_count(&self) -> usize {
        self.begin_popup_stack.len()
    }

    /// Returns the current nesting level (`begin_popup_stack.len()`).
    #[inline]
    pub fn current_popup_level(&self) -> usize {
        self.begin_popup_stack.len()
    }

    /// Returns the pending nav focus restore window captured by the latest
    /// [`Self::close_popup_to_level`] call, if any.
    #[inline]
    pub fn take_nav_restore_window(&mut self) -> WindowIdx {
        let idx = self.next_nav_restore_window_idx;
        self.next_nav_restore_window_idx = WindowIdx::INVALID;
        idx
    }

    /// Sets the animation speed (ratio units per second) for modal dimming.
    ///
    /// Pass a large value (e.g. `f32::MAX`) to snap instantly between `0.0` and `1.0`.
    #[inline]
    pub fn set_modal_dim_anim_speed(&mut self, speed: f32) {
        self.modal_dim_anim_speed = speed.max(0.0);
    }

    /// Returns the current modal dimming animation speed.
    #[inline]
    pub fn modal_dim_anim_speed(&self) -> f32 {
        self.modal_dim_anim_speed
    }

    /// Returns the current animated modal dimming factor in `0.0..=1.0` (`g.DimBgRatio`).
    #[inline]
    pub fn modal_dim_ratio(&self) -> f32 {
        self.modal_dim_ratio
    }

    /// Advances the modal dimming factor toward `1.0` when any modal is open,
    /// or toward `0.0` otherwise, matching Dear ImGui's `DimBgRatio` transition.
    pub fn update_modal_dimming(&mut self, delta_time: f32) {
        let dt = delta_time.max(0.0);
        let step = dt * self.modal_dim_anim_speed;
        if self.has_open_modal() {
            self.modal_dim_ratio = (self.modal_dim_ratio + step).min(1.0);
        } else {
            self.modal_dim_ratio = (self.modal_dim_ratio - step).max(0.0);
        }
    }

    /// Snaps the modal dimming factor immediately to `1.0` (modal open) or `0.0`.
    #[inline]
    pub fn snap_modal_dimming(&mut self) {
        self.modal_dim_ratio = if self.has_open_modal() { 1.0 } else { 0.0 };
    }

    /// Computes the dimmed backdrop RGBA float color by multiplying `base.w`
    /// by the current [`Self::modal_dim_ratio`].
    #[inline]
    pub fn modal_dim_color(&self, base: Vec4) -> Vec4 {
        Vec4::new(base.x, base.y, base.z, base.w * self.modal_dim_ratio)
    }

    /// Computes the packed RGBA8 modal backdrop color from `style` (`Col::ModalWindowDimBg`),
    /// modulated by `style.alpha * self.modal_dim_ratio`.
    #[inline]
    pub fn modal_dim_color_u32(&self, style: &Style) -> u32 {
        let mut c = style.color(Col::ModalWindowDimBg);
        c.w *= style.alpha * self.modal_dim_ratio;
        Color::from_vec4(c).to_u32()
    }

    /// Returns `true` if at least one modal popup is currently open.
    #[inline]
    pub fn has_open_modal(&self) -> bool {
        self.open_popup_stack.iter().any(|p| p.is_modal)
    }

    /// Returns the index in `open_popup_stack` of the topmost open modal popup.
    #[inline]
    pub fn topmost_modal_index(&self) -> Option<usize> {
        self.open_popup_stack.iter().rposition(|p| p.is_modal)
    }

    /// Returns the topmost open modal popup entry (`ImGui::GetTopMostPopupModal`).
    #[inline]
    pub fn topmost_popup_modal(&self) -> Option<&PopupData> {
        self.topmost_modal_index()
            .and_then(|i| self.open_popup_stack.get(i))
    }

    /// Returns the index of `id` inside `open_popup_stack`, if present.
    #[inline]
    pub fn find_popup_index(&self, id: Id) -> Option<usize> {
        if !id.is_valid() {
            return None;
        }
        self.open_popup_stack.iter().position(|p| p.popup_id == id)
    }

    /// Returns the parent popup entry immediately below `level`, if any.
    #[inline]
    pub fn popup_nesting_parent(&self, level: usize) -> Option<&PopupData> {
        if level == 0 {
            None
        } else {
            self.open_popup_stack.get(level - 1)
        }
    }

    /// Counts how many entries in `open_popup_stack` are cascading child menus.
    #[inline]
    pub fn nested_menu_depth(&self) -> usize {
        self.open_popup_stack
            .iter()
            .filter(|p| p.is_child_menu)
            .count()
    }

    /// Returns `true` if `id` is currently active in `begin_popup_stack`.
    #[inline]
    pub fn is_popup_id_in_begin_stack(&self, id: Id) -> bool {
        id.is_valid() && self.begin_popup_stack.iter().any(|p| p.popup_id == id)
    }

    /// Mirrors open/begin popup IDs into RimGui's core [`Context`] stacks.
    pub fn sync_to_context(&self, ctx: &mut Context) {
        ctx.open_popup_stack.clear();
        for p in &self.open_popup_stack {
            ctx.open_popup_stack.push(p.popup_id);
        }
        ctx.begin_popup_stack.clear();
        for p in &self.begin_popup_stack {
            ctx.begin_popup_stack.push(p.popup_id);
        }
    }

    /// Opens a popup by ID (`ImGui::OpenPopupEx`).
    ///
    /// Matches Dear ImGui's level-aware stack semantics:
    /// - If [`PopupFlags::NO_OPEN_OVER_EXISTING_POPUP`] is set and any popup is
    ///   already open at or above the current `begin_popup_stack` depth, returns
    ///   without modifying the stack.
    /// - If `id` is already open at the current level and [`PopupFlags::NO_REOPEN`]
    ///   is set, returns without resetting or closing it.
    /// - When replacing an existing popup at the current level, preserves its
    ///   `backup_nav_window_idx` so closing the replacement still restores focus
    ///   to the original underlying window.
    #[inline]
    pub fn open_popup_ex(&mut self, ctx: &Context, id: Id, popup_flags: PopupFlags) {
        self.open_popup_ex_with_window_flags(ctx, id, popup_flags, WindowFlags::POPUP);
    }

    /// Opens a popup by ID while also recording modal / child-menu window flags.
    pub fn open_popup_ex_with_window_flags(
        &mut self,
        ctx: &Context,
        id: Id,
        popup_flags: PopupFlags,
        window_flags: WindowFlags,
    ) {
        if !id.is_valid() {
            return;
        }

        if popup_flags.no_open_over_existing_popup()
            && self.is_popup_open(Id::INVALID, PopupFlags::ANY_POPUP_ID)
        {
            return;
        }

        let current_stack_size = self.begin_popup_stack.len();
        let parent_id = ctx
            .windows
            .get(ctx.current_window_idx.as_usize())
            .and_then(|w| w.id_stack.last().copied())
            .unwrap_or(Id::INVALID);

        let open_mouse_pos = if ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) {
            ctx.io.mouse_pos
        } else {
            Vec2::ZERO
        };
        let open_popup_pos = if ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) {
            ctx.io.mouse_pos
        } else {
            ctx.last_item_data.rect.bl()
        };

        let mut backup_nav_window_idx = ctx.nav_window_idx;
        if let Some(existing) = self.open_popup_stack.get(current_stack_size) {
            if existing.popup_id == id && popup_flags.no_reopen() {
                return;
            }
            // Inherit the nav restore target from the popup being replaced.
            backup_nav_window_idx = existing.backup_nav_window_idx;
            self.close_popup_to_level(current_stack_size, false);
        }

        let mut entry = PopupData::new(
            id,
            backup_nav_window_idx,
            0,
            ctx.frame_count,
            parent_id,
            open_popup_pos,
            open_mouse_pos,
        );
        entry.is_modal = window_flags.contains(WindowFlags::MODAL);
        entry.is_child_menu = window_flags.contains(WindowFlags::CHILD_MENU);
        self.open_popup_stack.push(entry);
    }

    /// String-ID convenience wrapper around [`Self::open_popup_ex`].
    #[inline]
    pub fn open_popup_str(&mut self, ctx: &Context, str_id: &str, popup_flags: PopupFlags) {
        let id = ctx.get_id_str(str_id);
        self.open_popup_ex(ctx, id, popup_flags);
    }

    /// Opens a popup when the last submitted item is clicked (released) with the
    /// mouse button encoded in `popup_flags` (`ImGui::OpenPopupOnItemClick`).
    ///
    /// Returns `true` if the popup was triggered on this frame.
    pub fn open_popup_on_item_click(
        &mut self,
        ctx: &Context,
        str_id: Option<&str>,
        popup_flags: PopupFlags,
    ) -> bool {
        let mouse_button = popup_flags.mouse_button();
        if !ctx.io.mouse_released[mouse_button.index()] {
            return false;
        }
        if !ctx.is_item_hovered(HoveredFlags::ALLOW_WHEN_BLOCKED_BY_POPUP) {
            return false;
        }
        if popup_flags.no_open_over_existing_popup()
            && self.is_popup_open(Id::INVALID, PopupFlags::ANY_POPUP_ID)
        {
            return false;
        }

        let id = match str_id {
            Some(s) => ctx.get_id_str(s),
            None => ctx.last_item_data.id,
        };
        if !id.is_valid() {
            return false;
        }

        self.open_popup_ex(ctx, id, popup_flags);
        true
    }

    /// Queries whether a popup is open (`ImGui::IsPopupOpen`).
    ///
    /// - `ANY_POPUP_ID | ANY_POPUP_LEVEL`: `true` if any popup is open at all.
    /// - `ANY_POPUP_ID`: `true` if any popup is open above the current begin depth.
    /// - `ANY_POPUP_LEVEL`: `true` if `id` is open at any level in the stack.
    /// - default: `true` if `id` is open exactly at the current begin depth.
    #[inline]
    pub fn is_popup_open(&self, id: Id, flags: PopupFlags) -> bool {
        if flags.any_popup_id() {
            if flags.any_popup_level() {
                !self.open_popup_stack.is_empty()
            } else {
                self.open_popup_stack.len() > self.begin_popup_stack.len()
            }
        } else if flags.any_popup_level() {
            id.is_valid() && self.open_popup_stack.iter().any(|p| p.popup_id == id)
        } else {
            let level = self.begin_popup_stack.len();
            id.is_valid()
                && self
                    .open_popup_stack
                    .get(level)
                    .is_some_and(|p| p.popup_id == id)
        }
    }

    /// String-ID convenience wrapper around [`Self::is_popup_open`].
    #[inline]
    pub fn is_popup_open_str(&self, ctx: &Context, str_id: &str, flags: PopupFlags) -> bool {
        let id = if flags.any_popup_id() {
            Id::INVALID
        } else {
            ctx.get_id_str(str_id)
        };
        self.is_popup_open(id, flags)
    }

    /// Records entry into a begun popup window at the current stack depth,
    /// linking `window_idx` and window flags back to `open_popup_stack`.
    ///
    /// Returns `false` if `id` is not open at the current nesting level.
    pub fn begin_popup_push(
        &mut self,
        id: Id,
        window_idx: WindowIdx,
        window_flags: WindowFlags,
    ) -> bool {
        let level = self.begin_popup_stack.len();
        let Some(open_entry) = self.open_popup_stack.get_mut(level) else {
            return false;
        };
        if open_entry.popup_id != id {
            return false;
        }
        open_entry.window_idx = window_idx;
        if window_flags.contains(WindowFlags::MODAL) {
            open_entry.is_modal = true;
        }
        if window_flags.contains(WindowFlags::CHILD_MENU) {
            open_entry.is_child_menu = true;
        }
        self.begin_popup_stack.push(*open_entry);
        true
    }

    /// Pops the innermost begun popup scope (`ImGui::EndPopup`).
    #[inline]
    pub fn end_popup_pop(&mut self) -> Option<PopupData> {
        self.begin_popup_stack.pop()
    }

    /// Closes the innermost popup currently being begun (`ImGui::CloseCurrentPopup`).
    ///
    /// If called outside any `begin_popup_push` scope, pops the topmost open popup.
    pub fn close_current_popup(&mut self) {
        if let Some(level) = self.begin_popup_stack.len().checked_sub(1) {
            self.close_popup_to_level(level, true);
        } else if !self.open_popup_stack.is_empty() {
            let level = self.open_popup_stack.len() - 1;
            self.close_popup_to_level(level, true);
        }
    }

    /// Closes all open popups from index `remaining` upward (`ImGui::ClosePopupToLevel`).
    ///
    /// When `restore_focus_to_window_under_popup` is `true`, the saved
    /// `backup_nav_window_idx` of the popup at `remaining` is queued for retrieval
    /// via [`Self::take_nav_restore_window`] (or applied directly by
    /// [`Self::close_popup_to_level_with_ctx`]).
    ///
    /// Returns the number of popups closed.
    pub fn close_popup_to_level(
        &mut self,
        remaining: usize,
        restore_focus_to_window_under_popup: bool,
    ) -> usize {
        if remaining >= self.open_popup_stack.len() {
            return 0;
        }

        let closed = self.open_popup_stack.len() - remaining;
        if restore_focus_to_window_under_popup {
            let restore_idx = self.open_popup_stack[remaining].backup_nav_window_idx;
            if restore_idx.is_valid() {
                self.next_nav_restore_window_idx = restore_idx;
            }
        }
        self.open_popup_stack.truncate(remaining);
        closed
    }

    /// Variant of [`Self::close_popup_to_level`] that immediately focuses the
    /// restored nav window in `ctx` (without reordering windows).
    pub fn close_popup_to_level_with_ctx(
        &mut self,
        ctx: &mut Context,
        remaining: usize,
        restore_focus_to_window_under_popup: bool,
    ) -> usize {
        let closed = self.close_popup_to_level(remaining, restore_focus_to_window_under_popup);
        if restore_focus_to_window_under_popup {
            let restore_idx = self.take_nav_restore_window();
            if restore_idx.is_valid() && restore_idx.as_usize() < ctx.windows.len() {
                ctx.focus_window(restore_idx, false);
            }
        }
        closed
    }

    /// Closes popups that are not ancestors of `ref_window_idx`
    /// (`ImGui::ClosePopupsOverWindow`).
    ///
    /// Preserves:
    /// - Any popup that contains `ref_window_idx` (including child windows and
    ///   nested child menus).
    /// - Any modal popup and popups below it (clicking outside a modal never
    ///   dismisses the modal).
    /// - Any popup opened on the current frame that has not yet been begun.
    ///
    /// Returns the number of popups closed.
    pub fn close_popups_over_window(
        &mut self,
        ctx: &Context,
        ref_window_idx: WindowIdx,
        restore_focus_to_window_under_popup: bool,
    ) -> usize {
        if self.open_popup_stack.is_empty() {
            return 0;
        }

        let mut popup_count_to_keep = 0usize;

        if ref_window_idx.is_valid() {
            // Walk from top down so nested menus/popups keep their deepest match
            // and every ancestor popup beneath it.
            for i in (0..self.open_popup_stack.len()).rev() {
                let popup = &self.open_popup_stack[i];
                if !popup.window_idx.is_valid() {
                    continue;
                }
                if is_window_descendant_or_self(ctx, ref_window_idx, popup.window_idx) {
                    popup_count_to_keep = i + 1;
                    break;
                }
            }
        }

        // Never close past the topmost open modal window.
        if let Some(modal_idx) = self.topmost_modal_index_with_ctx(ctx)
            && popup_count_to_keep <= modal_idx
        {
            popup_count_to_keep = modal_idx + 1;
        }

        // Preserve unbegun popups created on the current frame so they can be
        // rendered on their opening frame.
        while popup_count_to_keep < self.open_popup_stack.len() {
            let p = &self.open_popup_stack[popup_count_to_keep];
            if !p.window_idx.is_valid() && p.open_frame_count == ctx.frame_count {
                popup_count_to_keep += 1;
            } else {
                break;
            }
        }

        self.close_popup_to_level(popup_count_to_keep, restore_focus_to_window_under_popup)
    }

    /// Closes every open non-modal popup above the topmost modal
    /// (`ImGui::ClosePopupsExceptModals`).
    ///
    /// If no modal is open, closes all popups. Returns the number closed.
    pub fn close_popups_except_modals(&mut self) -> usize {
        let modal_count = self.topmost_modal_index().map_or(0, |idx| idx + 1);
        self.close_popup_to_level(modal_count, true)
    }

    /// Variant of [`Self::close_popups_except_modals`] that also inspects
    /// live window flags in `ctx` and restores focus to the underlying window.
    pub fn close_popups_except_modals_with_ctx(&mut self, ctx: &mut Context) -> usize {
        let modal_count = self.topmost_modal_index_with_ctx(ctx).map_or(0, |idx| idx + 1);
        self.close_popup_to_level_with_ctx(ctx, modal_count, true)
    }

    /// Returns `true` if `window_idx` is inside `potential_parent_idx`'s parent
    /// chain or matches an ancestor entry in `begin_popup_stack`
    /// (`ImGui::IsWindowWithinBeginStackOf`).
    pub fn is_window_within_begin_stack_of(
        &self,
        ctx: &Context,
        window_idx: WindowIdx,
        potential_parent_idx: WindowIdx,
    ) -> bool {
        if !window_idx.is_valid() || !potential_parent_idx.is_valid() {
            return false;
        }
        if is_window_descendant_or_self(ctx, window_idx, potential_parent_idx) {
            return true;
        }
        // Check if `window_idx` sits in a popup opened while `potential_parent_idx`
        // was already on the begin stack.
        let mut parent_pos = None;
        let mut win_pos = None;
        for (i, entry) in self.begin_popup_stack.iter().enumerate() {
            if entry.window_idx == potential_parent_idx {
                parent_pos = Some(i);
            }
            if entry.window_idx.is_valid()
                && is_window_descendant_or_self(ctx, window_idx, entry.window_idx)
            {
                win_pos = Some(i);
            }
        }
        match (parent_pos, win_pos) {
            (Some(p), Some(w)) => w >= p,
            _ => false,
        }
    }

    /// Returns `true` if `popup_id` is open at any depth and `window_idx` belongs
    /// to a modal or popup stacked above it.
    pub fn is_window_blocked_by_popup(&self, ctx: &Context, window_idx: WindowIdx) -> bool {
        let Some(modal_idx) = self.topmost_modal_index_with_ctx(ctx) else {
            return false;
        };
        if !window_idx.is_valid() {
            return true;
        }
        // Allowed if `window_idx` is inside the topmost modal or any popup above it.
        for i in modal_idx..self.open_popup_stack.len() {
            let p_idx = self.open_popup_stack[i].window_idx;
            if p_idx.is_valid() && is_window_descendant_or_self(ctx, window_idx, p_idx) {
                return false;
            }
        }
        true
    }

    fn topmost_modal_index_with_ctx(&self, ctx: &Context) -> Option<usize> {
        for i in (0..self.open_popup_stack.len()).rev() {
            let p = &self.open_popup_stack[i];
            if p.is_modal {
                return Some(i);
            }
            if let Some(win) = ctx.windows.get(p.window_idx.as_usize())
                && win.flags.contains(WindowFlags::MODAL)
            {
                return Some(i);
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Hierarchy helpers
// ---------------------------------------------------------------------------

/// Returns `true` if `window_idx` is equal to `ancestor_idx` or descends from
/// it through `parent_window_idx` links (bounded against cycles).
pub fn is_window_descendant_or_self(
    ctx: &Context,
    window_idx: WindowIdx,
    ancestor_idx: WindowIdx,
) -> bool {
    if !window_idx.is_valid() || !ancestor_idx.is_valid() {
        return false;
    }
    let mut cur = window_idx;
    for _ in 0..MAX_PARENT_CHAIN_DEPTH {
        if cur == ancestor_idx {
            return true;
        }
        let Some(win) = ctx.windows.get(cur.as_usize()) else {
            return false;
        };
        if !win.parent_window_idx.is_valid() || win.parent_window_idx == cur {
            return false;
        }
        cur = win.parent_window_idx;
    }
    false
}

/// Returns the root popup/floating window index for `window_idx` by walking
/// `parent_window_idx` links while `WindowFlags::CHILD_WINDOW` is set.
pub fn find_popup_root_window(ctx: &Context, window_idx: WindowIdx) -> WindowIdx {
    let mut cur = window_idx;
    for _ in 0..MAX_PARENT_CHAIN_DEPTH {
        let Some(win) = ctx.windows.get(cur.as_usize()) else {
            return WindowIdx::INVALID;
        };
        if !win.flags.contains(WindowFlags::CHILD_WINDOW)
            || !win.parent_window_idx.is_valid()
            || win.parent_window_idx == cur
        {
            return cur;
        }
        cur = win.parent_window_idx;
    }
    cur
}

// ---------------------------------------------------------------------------
// Popup placement (FindBestWindowPosForPopupEx / FindBestWindowPosForPopup)
// ---------------------------------------------------------------------------

/// Clamps `pos` to `[min, max]`, preferring `min` whenever `max < min`
/// (matching Dear ImGui's `ImClamp` behavior for oversized popups).
#[inline]
fn clamp_pos_min_safe(pos: Vec2, min: Vec2, max: Vec2) -> Vec2 {
    let hi = max.max(min);
    pos.clamp(min, hi)
}

/// Computes the candidate top-left position for a popup placed on side `dir`
/// relative to `r_avoid`, clamped along the perpendicular axis into `r_outer`.
#[inline]
fn candidate_pos_for_dir(
    dir: Direction,
    size: Vec2,
    base_pos_clamped: Vec2,
    r_outer: Rect,
    r_avoid: Rect,
) -> (Vec2, Rect) {
    match dir {
        Direction::Left => (
            Vec2::new(r_avoid.min.x - size.x, base_pos_clamped.y),
            Rect::from_coords(r_outer.min.x, r_outer.min.y, r_avoid.min.x, r_outer.max.y),
        ),
        Direction::Right => (
            Vec2::new(r_avoid.max.x, base_pos_clamped.y),
            Rect::from_coords(r_avoid.max.x, r_outer.min.y, r_outer.max.x, r_outer.max.y),
        ),
        Direction::Up => (
            Vec2::new(base_pos_clamped.x, r_avoid.min.y - size.y),
            Rect::from_coords(r_outer.min.x, r_outer.min.y, r_outer.max.x, r_avoid.min.y),
        ),
        Direction::Down | Direction::None => (
            Vec2::new(base_pos_clamped.x, r_avoid.max.y),
            Rect::from_coords(r_outer.min.x, r_avoid.max.y, r_outer.max.x, r_outer.max.y),
        ),
    }
}

/// Computes the visible clipped area of `rect` inside `bounds` (0 if disjoint).
#[inline]
fn visible_area_in_rect(rect: Rect, bounds: Rect) -> f32 {
    let clipped = rect.clip_with(bounds);
    if clipped.is_empty() {
        0.0
    } else {
        clipped.area()
    }
}

/// Ports Dear ImGui's `ImGui::FindBestWindowPosForPopupEx`.
///
/// Selects the best top-left position for a popup of size `size` anchored near
/// `ref_pos`, constrained to `r_outer` and avoiding `r_avoid`, while honoring
/// `last_dir` hysteresis (updated in place to the winning [`Direction`]).
///
/// Behavior by [`PopupPositionPolicy`]:
/// - [`PopupPositionPolicy::Default`]:
///   - When `r_avoid` is empty (point anchor such as a context menu), tries
///     flipping horizontally/vertically around `ref_pos` before clamping to `r_outer`.
///   - When `r_avoid` is non-empty (e.g. a cascading child menu), tries
///     `last_dir`, then `[Right, Left, Down, Up]`, selecting the first side
///     whose available space fits `size` completely.
/// - [`PopupPositionPolicy::ComboBox`]: tries `last_dir` (if vertical), then
///   `[Down, Up]`, picking whichever vertical side has more room if neither fits.
/// - [`PopupPositionPolicy::Tooltip`]: clamps near `ref_pos`; if `r_avoid` is
///   non-empty and overlaps, flips across `[Right, Down, Left, Up]`.
pub fn find_best_window_pos_for_popup_ex(
    ref_pos: Vec2,
    size: Vec2,
    last_dir: &mut Direction,
    r_outer: Rect,
    r_avoid: Rect,
    policy: PopupPositionPolicy,
) -> Vec2 {
    let base_pos_clamped = clamp_pos_min_safe(ref_pos, r_outer.min, r_outer.max - size);

    match policy {
        PopupPositionPolicy::ComboBox => {
            let order = [Direction::Down, Direction::Up];
            let initial = match *last_dir {
                Direction::Down | Direction::Up => Some(*last_dir),
                _ => None,
            };
            if let Some(dir) = initial {
                let (pos, avail) =
                    candidate_pos_for_dir(dir, size, base_pos_clamped, r_outer, r_avoid);
                if avail.width() >= size.x && avail.height() >= size.y {
                    return clamp_pos_min_safe(pos, r_outer.min, r_outer.max - size);
                }
            }
            for dir in order {
                if initial == Some(dir) {
                    continue;
                }
                let (pos, avail) =
                    candidate_pos_for_dir(dir, size, base_pos_clamped, r_outer, r_avoid);
                if avail.width() >= size.x && avail.height() >= size.y {
                    *last_dir = dir;
                    return clamp_pos_min_safe(pos, r_outer.min, r_outer.max - size);
                }
            }
            // Neither side fits completely: pick the side with more vertical space.
            let space_down = (r_outer.max.y - r_avoid.max.y).max(0.0);
            let space_up = (r_avoid.min.y - r_outer.min.y).max(0.0);
            let best_dir = if space_up > space_down {
                Direction::Up
            } else {
                Direction::Down
            };
            *last_dir = best_dir;
            let (pos, _) =
                candidate_pos_for_dir(best_dir, size, base_pos_clamped, r_outer, r_avoid);
            clamp_pos_min_safe(pos, r_outer.min, r_outer.max - size)
        }
        PopupPositionPolicy::Tooltip => {
            let base_rect = Rect::from_pos_size(base_pos_clamped, size);
            if r_avoid.is_empty() || !base_rect.overlaps(r_avoid) {
                return base_pos_clamped;
            }
            let order = [
                Direction::Right,
                Direction::Down,
                Direction::Left,
                Direction::Up,
            ];
            let try_last = (*last_dir != Direction::None).then_some(*last_dir);
            if let Some(dir) = try_last {
                let (pos, avail) =
                    candidate_pos_for_dir(dir, size, base_pos_clamped, r_outer, r_avoid);
                if avail.width() >= size.x && avail.height() >= size.y {
                    return clamp_pos_min_safe(pos, r_outer.min, r_outer.max - size);
                }
            }
            for dir in order {
                if try_last == Some(dir) {
                    continue;
                }
                let (pos, avail) =
                    candidate_pos_for_dir(dir, size, base_pos_clamped, r_outer, r_avoid);
                if avail.width() >= size.x && avail.height() >= size.y {
                    *last_dir = dir;
                    return clamp_pos_min_safe(pos, r_outer.min, r_outer.max - size);
                }
            }
            base_pos_clamped
        }
        PopupPositionPolicy::Default => {
            if r_avoid.is_empty() {
                // Point-anchored popup (e.g. right-click context menu): flip on
                // right/bottom edge overflow, then clamp inside r_outer.
                let mut pos = ref_pos;
                let mut dir_x = Direction::Right;
                if pos.x + size.x > r_outer.max.x && pos.x - size.x >= r_outer.min.x {
                    pos.x -= size.x;
                    dir_x = Direction::Left;
                }
                if pos.y + size.y > r_outer.max.y && pos.y - size.y >= r_outer.min.y {
                    pos.y -= size.y;
                }
                *last_dir = dir_x;
                return clamp_pos_min_safe(pos, r_outer.min, r_outer.max - size);
            }

            // Rect-avoiding popup (e.g. child submenu): try preferred order.
            let order = [
                Direction::Right,
                Direction::Left,
                Direction::Down,
                Direction::Up,
            ];
            let try_last = (*last_dir != Direction::None).then_some(*last_dir);
            if let Some(dir) = try_last {
                let (pos, avail) =
                    candidate_pos_for_dir(dir, size, base_pos_clamped, r_outer, r_avoid);
                if avail.width() >= size.x && avail.height() >= size.y {
                    return clamp_pos_min_safe(pos, r_outer.min, r_outer.max - size);
                }
            }
            let mut best_pos = base_pos_clamped;
            let mut best_dir = Direction::Right;
            let mut best_area = -1.0f32;
            for dir in order {
                if try_last == Some(dir) {
                    continue;
                }
                let (pos, avail) =
                    candidate_pos_for_dir(dir, size, base_pos_clamped, r_outer, r_avoid);
                if avail.width() >= size.x && avail.height() >= size.y {
                    *last_dir = dir;
                    return clamp_pos_min_safe(pos, r_outer.min, r_outer.max - size);
                }
                let area = visible_area_in_rect(Rect::from_pos_size(pos, size), avail);
                if area > best_area {
                    best_area = area;
                    best_pos = pos;
                    best_dir = dir;
                }
            }
            *last_dir = best_dir;
            clamp_pos_min_safe(best_pos, r_outer.min, r_outer.max - size)
        }
    }
}

/// Computes the outer safe screen rectangle used for popup clamping, matching
/// Dear ImGui's `display_safe_area_padding` / `display_window_padding` inset.
#[inline]
pub fn popup_outer_rect(io: &Io, style: &Style) -> Rect {
    let pad = style.display_safe_area_padding.max(Vec2::ZERO);
    let max = io.display_size.max(pad * 2.0);
    Rect::new(pad, max - pad)
}

/// High-level wrapper matching `ImGui::FindBestWindowPosForPopup`.
///
/// Derives `r_outer` from `ctx.io` / `ctx.style` and `r_avoid` from the popup's
/// parent window when `window_flags` contains [`WindowFlags::CHILD_MENU`].
pub fn find_best_window_pos_for_popup(
    ctx: &Context,
    ref_pos: Vec2,
    size: Vec2,
    window_flags: WindowFlags,
    parent_window_idx: WindowIdx,
    last_dir: &mut Direction,
) -> Vec2 {
    let r_outer = popup_outer_rect(&ctx.io, &ctx.style);
    let (policy, r_avoid) = if window_flags.contains(WindowFlags::TOOLTIP) {
        (PopupPositionPolicy::Tooltip, Rect::ZERO)
    } else if window_flags.contains(WindowFlags::CHILD_MENU) {
        let avoid = ctx
            .windows
            .get(parent_window_idx.as_usize())
            .map_or(Rect::ZERO, |w| w.rect());
        (PopupPositionPolicy::Default, avoid)
    } else {
        (PopupPositionPolicy::Default, Rect::ZERO)
    };

    find_best_window_pos_for_popup_ex(ref_pos, size, last_dir, r_outer, r_avoid, policy)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_context(display_w: f32, display_h: f32) -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(display_w, display_h);
        ctx.io.mouse_pos = Vec2::new(100.0, 120.0);
        ctx
    }

    fn begin_named_window(ctx: &mut Context, name: &str, flags: WindowFlags) -> WindowIdx {
        let _ = ctx.begin_ex(name, None, flags);
        ctx.current_window_idx
    }

    #[test]
    fn popup_flags_bit_positions_and_mouse_button_roundtrip() {
        assert_eq!(PopupFlags::NONE.bits(), 0);
        assert_eq!(PopupFlags::MOUSE_BUTTON_LEFT.bits(), 0);
        assert_eq!(PopupFlags::MOUSE_BUTTON_RIGHT.bits(), 1);
        assert_eq!(PopupFlags::MOUSE_BUTTON_MIDDLE.bits(), 2);
        assert_eq!(PopupFlags::MOUSE_BUTTON_MASK.bits(), 0x1F);
        assert_eq!(PopupFlags::NO_REOPEN.bits(), 1 << 5);
        assert_eq!(PopupFlags::NO_OPEN_OVER_EXISTING_POPUP.bits(), 1 << 7);
        assert_eq!(PopupFlags::NO_OPEN_OVER_ITEMS.bits(), 1 << 8);
        assert_eq!(PopupFlags::ANY_POPUP_ID.bits(), 1 << 10);
        assert_eq!(PopupFlags::ANY_POPUP_LEVEL.bits(), 1 << 11);

        let flags = (PopupFlags::NO_REOPEN | PopupFlags::NO_OPEN_OVER_ITEMS)
            .with_mouse_button(MouseButton::Middle);
        assert_eq!(flags.mouse_button(), MouseButton::Middle);
        assert!(flags.no_reopen());
        assert!(flags.no_open_over_items());
        assert!(!flags.no_open_over_existing_popup());
    }

    #[test]
    fn open_popup_ex_respects_no_reopen_and_no_open_over_existing() {
        let mut ctx = test_context(800.0, 600.0);
        let mut state = PopupStackState::new();
        ctx.new_frame();
        let _win = begin_named_window(&mut ctx, "Main", WindowFlags::NONE);

        let id_a = Id(101);
        let id_b = Id(202);
        state.open_popup_ex(&ctx, id_a, PopupFlags::NONE);
        assert_eq!(state.open_popup_count(), 1);
        assert!(state.is_popup_open(id_a, PopupFlags::NONE));
        assert!(state.is_popup_open(Id::INVALID, PopupFlags::ANY_POPUP_ID));

        // NO_OPEN_OVER_EXISTING_POPUP prevents replacing id_a at level 0.
        state.open_popup_ex(&ctx, id_b, PopupFlags::NO_OPEN_OVER_EXISTING_POPUP);
        assert!(state.is_popup_open(id_a, PopupFlags::NONE));
        assert!(!state.is_popup_open(id_b, PopupFlags::ANY_POPUP_LEVEL));

        // NO_REOPEN preserves original open_mouse_pos on id_a.
        ctx.io.mouse_pos = Vec2::new(400.0, 300.0);
        state.open_popup_ex(&ctx, id_a, PopupFlags::NO_REOPEN);
        assert_eq!(state.open_popup_stack()[0].open_mouse_pos, Vec2::new(100.0, 120.0));

        // Reopening without NO_REOPEN updates position.
        state.open_popup_ex(&ctx, id_a, PopupFlags::NONE);
        assert_eq!(state.open_popup_stack()[0].open_mouse_pos, Vec2::new(400.0, 300.0));

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn open_popup_on_item_click_triggers_on_matching_release_only() {
        let mut ctx = test_context(800.0, 600.0);
        let mut state = PopupStackState::new();
        ctx.new_frame();
        let _ = begin_named_window(&mut ctx, "Items", WindowFlags::NONE);
        let item_id = Id(42);
        ctx.last_item_data.id = item_id;
        ctx.hovered_id = item_id;

        // No release yet -> does not open.
        assert!(!state.open_popup_on_item_click(&ctx, None, PopupFlags::MOUSE_BUTTON_RIGHT));
        assert_eq!(state.open_popup_count(), 0);

        // Wrong button released -> does not open.
        ctx.io.mouse_released[MouseButton::Left.index()] = true;
        assert!(!state.open_popup_on_item_click(&ctx, None, PopupFlags::MOUSE_BUTTON_RIGHT));

        // Matching button released -> opens last item popup.
        ctx.io.mouse_released[MouseButton::Right.index()] = true;
        assert!(state.open_popup_on_item_click(&ctx, None, PopupFlags::MOUSE_BUTTON_RIGHT));
        assert!(state.is_popup_open(item_id, PopupFlags::NONE));

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn nested_menu_hierarchy_and_close_popups_over_window() {
        let mut ctx = test_context(1024.0, 768.0);
        let mut state = PopupStackState::new();
        ctx.new_frame();

        let root_win = begin_named_window(&mut ctx, "Editor", WindowFlags::NONE);
        ctx.end();
        let menu_a = begin_named_window(&mut ctx, "##MenuA", WindowFlags::POPUP);
        ctx.end();
        let menu_b = begin_named_window(&mut ctx, "##MenuB", WindowFlags::POPUP | WindowFlags::CHILD_MENU);
        ctx.windows[menu_b.as_usize()].parent_window_idx = menu_a;
        ctx.end();
        let menu_c = begin_named_window(&mut ctx, "##MenuC", WindowFlags::POPUP | WindowFlags::CHILD_MENU);
        ctx.windows[menu_c.as_usize()].parent_window_idx = menu_b;
        ctx.end();

        let id_a = Id(1);
        let id_b = Id(2);
        let id_c = Id(3);

        state.open_popup_ex_with_window_flags(&ctx, id_a, PopupFlags::NONE, WindowFlags::POPUP);
        assert!(state.begin_popup_push(id_a, menu_a, WindowFlags::POPUP));
        state.open_popup_ex_with_window_flags(
            &ctx,
            id_b,
            PopupFlags::NONE,
            WindowFlags::POPUP | WindowFlags::CHILD_MENU,
        );
        assert!(state.begin_popup_push(
            id_b,
            menu_b,
            WindowFlags::POPUP | WindowFlags::CHILD_MENU,
        ));
        state.open_popup_ex_with_window_flags(
            &ctx,
            id_c,
            PopupFlags::NONE,
            WindowFlags::POPUP | WindowFlags::CHILD_MENU,
        );
        assert!(state.begin_popup_push(
            id_c,
            menu_c,
            WindowFlags::POPUP | WindowFlags::CHILD_MENU,
        ));

        assert_eq!(state.open_popup_count(), 3);
        assert_eq!(state.nested_menu_depth(), 2);
        assert!(state.is_window_within_begin_stack_of(&ctx, menu_c, menu_a));
        assert!(!state.is_window_within_begin_stack_of(&ctx, root_win, menu_a));

        // Clicking on MenuA keeps MenuA and closes MenuB + MenuC.
        let closed = state.close_popups_over_window(&ctx, menu_a, true);
        assert_eq!(closed, 2);
        assert_eq!(state.open_popup_count(), 1);
        assert!(state.is_popup_open(id_a, PopupFlags::ANY_POPUP_LEVEL));
        assert!(!state.is_popup_open(id_b, PopupFlags::ANY_POPUP_LEVEL));

        // Clicking unrelated Editor window closes MenuA too.
        let closed_all = state.close_popups_over_window(&ctx, root_win, true);
        assert_eq!(closed_all, 1);
        assert_eq!(state.open_popup_count(), 0);

        state.end_popup_pop();
        state.end_popup_pop();
        state.end_popup_pop();
        ctx.end_frame();
    }

    #[test]
    fn close_popups_except_modals_and_modal_dimming_factor() {
        let mut ctx = test_context(800.0, 600.0);
        let mut state = PopupStackState::new();
        ctx.new_frame();

        let bg_win = begin_named_window(&mut ctx, "Bg", WindowFlags::NONE);
        ctx.nav_window_idx = bg_win;
        ctx.end();
        let modal_win = begin_named_window(&mut ctx, "Confirm", WindowFlags::POPUP | WindowFlags::MODAL);
        ctx.end();
        let ctx_win = begin_named_window(&mut ctx, "##ModalCtx", WindowFlags::POPUP);
        ctx.windows[ctx_win.as_usize()].parent_window_idx = modal_win;
        ctx.end();

        let modal_id = Id(10);
        let sub_id = Id(20);
        state.open_popup_ex_with_window_flags(
            &ctx,
            modal_id,
            PopupFlags::NONE,
            WindowFlags::POPUP | WindowFlags::MODAL,
        );
        assert!(state.begin_popup_push(modal_id, modal_win, WindowFlags::POPUP | WindowFlags::MODAL));
        state.open_popup_ex(&ctx, sub_id, PopupFlags::NONE);
        assert!(state.begin_popup_push(sub_id, ctx_win, WindowFlags::POPUP));

        // Dimming ramps smoothly toward 1.0 over frames.
        assert_eq!(state.modal_dim_ratio(), 0.0);
        state.update_modal_dimming(0.1);
        assert!((state.modal_dim_ratio() - 0.6).abs() < 1e-4);
        state.update_modal_dimming(0.2);
        assert_eq!(state.modal_dim_ratio(), 1.0);
        assert!(state.is_window_blocked_by_popup(&ctx, bg_win));
        assert!(!state.is_window_blocked_by_popup(&ctx, modal_win));
        assert!(!state.is_window_blocked_by_popup(&ctx, ctx_win));

        // Clicking behind the modal closes sub_id but never closes modal_id.
        let closed = state.close_popups_over_window(&ctx, bg_win, true);
        assert_eq!(closed, 1);
        assert_eq!(state.open_popup_count(), 1);
        assert_eq!(state.topmost_popup_modal().map(|p| p.popup_id), Some(modal_id));
        state.end_popup_pop(); // pop closed sub_id scope

        // Closing the modal restores nav focus to bg_win and ramps dimming back down.
        state.open_popup_ex(&ctx, Id(30), PopupFlags::NONE);
        assert_eq!(state.close_popups_except_modals(), 1);
        state.end_popup_pop(); // pop modal_id scope
        assert_eq!(state.close_popup_to_level_with_ctx(&mut ctx, 0, true), 1);
        assert_eq!(ctx.nav_window_idx, bg_win);
        state.update_modal_dimming(0.5);
        assert_eq!(state.modal_dim_ratio(), 0.0);

        let dim_col = state.modal_dim_color(Vec4::new(0.8, 0.8, 0.8, 0.35));
        assert_eq!(dim_col.w, 0.0);
        ctx.end_frame();
    }

    #[test]
    fn find_best_window_pos_for_popup_ex_flips_and_clamps() {
        let outer = Rect::from_coords(0.0, 0.0, 800.0, 600.0);
        let size = Vec2::new(200.0, 150.0);

        // 1. Point-anchored context menu inside bounds -> stays at ref_pos.
        let mut dir = Direction::None;
        let p = find_best_window_pos_for_popup_ex(
            Vec2::new(100.0, 100.0),
            size,
            &mut dir,
            outer,
            Rect::ZERO,
            PopupPositionPolicy::Default,
        );
        assert_eq!(p, Vec2::new(100.0, 100.0));
        assert_eq!(dir, Direction::Right);

        // 2. Bottom-right corner -> flips left and up.
        let p = find_best_window_pos_for_popup_ex(
            Vec2::new(780.0, 580.0),
            size,
            &mut dir,
            outer,
            Rect::ZERO,
            PopupPositionPolicy::Default,
        );
        assert_eq!(p, Vec2::new(580.0, 430.0));
        assert_eq!(dir, Direction::Left);

        // 3. Cascading child menu near right edge -> flips to left of parent menu rect.
        let parent_menu = Rect::from_coords(640.0, 100.0, 790.0, 260.0);
        let mut menu_dir = Direction::Right;
        let p = find_best_window_pos_for_popup_ex(
            Vec2::new(790.0, 120.0),
            size,
            &mut menu_dir,
            outer,
            parent_menu,
            PopupPositionPolicy::Default,
        );
        assert_eq!(p, Vec2::new(440.0, 120.0));
        assert_eq!(menu_dir, Direction::Left);

        // 4. ComboBox near bottom edge -> flips above anchor rect.
        let combo_rect = Rect::from_coords(100.0, 540.0, 300.0, 564.0);
        let mut combo_dir = Direction::Down;
        let p = find_best_window_pos_for_popup_ex(
            combo_rect.bl(),
            size,
            &mut combo_dir,
            outer,
            combo_rect,
            PopupPositionPolicy::ComboBox,
        );
        assert_eq!(p, Vec2::new(100.0, 390.0));
        assert_eq!(combo_dir, Direction::Up);

        // 5. Oversized popup -> clamped safely to outer.min without inverting bounds.
        let huge = Vec2::new(1200.0, 900.0);
        let p = find_best_window_pos_for_popup_ex(
            Vec2::new(400.0, 300.0),
            huge,
            &mut dir,
            outer,
            Rect::ZERO,
            PopupPositionPolicy::Default,
        );
        assert_eq!(p, outer.min);
    }

    #[test]
    fn stack_reuses_capacity_across_frames() {
        let mut ctx = test_context(800.0, 600.0);
        let mut state = PopupStackState::new();

        // Warmup frame
        ctx.new_frame();
        state.new_frame(ctx.io.delta_time);
        for i in 1..=10u32 {
            let id = Id(i);
            state.open_popup_ex(&ctx, id, PopupFlags::NONE);
            let _ = state.begin_popup_push(id, WindowIdx::INVALID, WindowFlags::POPUP);
        }
        state.clear();
        ctx.end_frame();

        let open_cap = state.open_popup_stack.capacity();
        let begin_cap = state.begin_popup_stack.capacity();
        assert!(open_cap >= 10);
        assert!(begin_cap >= 10);

        // Second frame must not reallocate either stack.
        ctx.new_frame();
        state.new_frame(ctx.io.delta_time);
        for i in 1..=10u32 {
            let id = Id(i);
            state.open_popup_ex(&ctx, id, PopupFlags::NONE);
            let _ = state.begin_popup_push(id, WindowIdx::INVALID, WindowFlags::POPUP);
        }
        assert_eq!(state.open_popup_stack.capacity(), open_cap);
        assert_eq!(state.begin_popup_stack.capacity(), begin_cap);
        ctx.end_frame();
    }
}
