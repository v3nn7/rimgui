// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 port of window focus, hierarchy root links, and Z-order
//! algorithms operating on a flat arena indexed by [`WindowIdx`].
//!
//! Ported from `imgui.cpp`:
//! - `FocusWindow` -> [`WindowFocusState::focus_window`]
//! - `BringWindowToFocusFront` -> [`WindowFocusState::bring_window_to_focus_front`]
//! - `BringWindowToDisplayFront` -> [`WindowFocusState::bring_window_to_display_front`]
//! - `BringWindowToDisplayBack` -> [`WindowFocusState::bring_window_to_display_back`]
//! - `BringWindowToDisplayBehind` -> [`WindowFocusState::bring_window_to_display_behind`]
//! - `FindBottomMostVisibleWindowWithinBeginStack` ->
//!   [`WindowFocusState::find_bottom_most_visible_window_within_begin_stack`]
//! - `UpdateWindowParentAndRootLinks` ->
//!   [`WindowFocusState::update_window_parent_and_root_links`]
//! - `NavRestoreLastChildNavWindow` ->
//!   [`WindowFocusState::nav_restore_last_child_nav_window`]
//! - `CalcWindowExpectedRect` -> [`WindowFocusState::calc_window_expected_rect`]
//!   and [`calc_window_expected_rect`]
//! - `IsWindowAbove` -> [`WindowFocusState::is_window_above`]
//! - Supporting helpers: `FindWindowDisplayIndex`, `IsWindowChildOf`,
//!   `IsWindowWithinBeginStackOf`, `GetTopMostPopupModal`,
//!   `ClosePopupsOverWindow`, `IsWindowFocused`, `CalcWindowAutoFitSize`, and
//!   `AddWindowToSortBuffer`.
//!
//! Pure safe Rust (Edition 2024): zero external dependencies, zero `unsafe`,
//! zero global mutable state, zero `Rc<RefCell<_>>`.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::internal::Window;
use crate::types::{FocusedFlags, Id, Rect, Style, Vec2, WindowFlags, WindowIdx};

// ---------------------------------------------------------------------------
// Flags (ImGuiFocusRequestFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Request flags matching Dear ImGui's `ImGuiFocusRequestFlags_`.
    pub struct FocusWindowFlags(u32) {
        const NONE = 0;
        /// If the target window has a previously focused active child window,
        /// restore focus to that child via `NavRestoreLastChildNavWindow`.
        const RESTORE_FOCUSED_CHILD = 1 << 0;
        /// Abort focusing if a modal popup is open and the target window is
        /// not within that modal's `Begin()` stack.
        const UNLESS_BELOW_MODAL = 1 << 1;
    }
}

// ---------------------------------------------------------------------------
// WindowFocusEntry (subset of ImGuiWindow relevant to focus & Z-order)
// ---------------------------------------------------------------------------

/// Flat-arena entry storing the `ImGuiWindow` fields inspected and mutated by
/// Dear ImGui's focus, hierarchy-link, expected-rect, and Z-order algorithms.
///
/// Entries live in [`WindowFocusState::windows`] at their stable [`WindowIdx`]
/// slot. Reordering display or focus Z-order never invalidates a [`WindowIdx`].
#[derive(Clone, Debug)]
pub struct WindowFocusEntry {
    pub idx: WindowIdx,
    pub id: Id,
    pub popup_id: Id,
    pub flags: WindowFlags,
    /// Mirrors Dear ImGui's internal `ImGuiWindowFlags_NavFlattened` flag, kept
    /// separate so it does not collide with [`WindowFlags`].
    pub nav_flattened: bool,

    // Geometry & auto-fit state (for CalcWindowExpectedRect)
    pub pos: Vec2,
    pub size: Vec2,
    pub size_full: Vec2,
    pub content_size: Vec2,
    pub content_size_ideal: Vec2,
    pub content_size_explicit: Vec2,
    pub window_padding: Vec2,
    pub deco_outer_size_x1: f32,
    pub deco_outer_size_y1: f32,
    pub deco_outer_size_x2: f32,
    pub deco_outer_size_y2: f32,
    pub scrollbar_sizes: Vec2,
    pub auto_fit_frames_x: i8,
    pub auto_fit_frames_y: i8,
    pub auto_fit_only_grows: bool,

    // Lifecycle & ordering state
    pub collapsed: bool,
    pub active: bool,
    pub was_active: bool,
    pub hidden: bool,
    pub is_fallback_window: bool,
    pub begin_count: i32,
    pub begin_order_within_parent: i32,
    pub begin_order_within_context: i32,
    /// Index inside [`WindowFocusState::windows_focus_order`], or `-1` if absent.
    pub focus_order: i16,

    // Hierarchy links (updated by update_window_parent_and_root_links)
    pub parent_window_idx: WindowIdx,
    pub parent_window_in_begin_stack_idx: WindowIdx,
    pub root_window_idx: WindowIdx,
    pub root_window_popup_tree_idx: WindowIdx,
    pub root_window_for_title_bar_highlight_idx: WindowIdx,
    pub root_window_for_nav_idx: WindowIdx,
    pub nav_last_child_nav_window_idx: WindowIdx,
    pub nav_last_ids: [Id; 2],

    /// Child windows begun inside this window this frame (`DC.ChildWindows`).
    pub child_windows: Vec<WindowIdx>,
}

impl WindowFocusEntry {
    /// Creates a new entry with self-referencing root links and default flags.
    pub fn new(idx: WindowIdx, id: Id, flags: WindowFlags) -> Self {
        Self {
            idx,
            id,
            popup_id: Id::INVALID,
            flags,
            nav_flattened: false,
            pos: Vec2::ZERO,
            size: Vec2::ZERO,
            size_full: Vec2::ZERO,
            content_size: Vec2::ZERO,
            content_size_ideal: Vec2::ZERO,
            content_size_explicit: Vec2::ZERO,
            window_padding: Vec2::new(8.0, 8.0),
            deco_outer_size_x1: 0.0,
            deco_outer_size_y1: 0.0,
            deco_outer_size_x2: 0.0,
            deco_outer_size_y2: 0.0,
            scrollbar_sizes: Vec2::ZERO,
            auto_fit_frames_x: 0,
            auto_fit_frames_y: 0,
            auto_fit_only_grows: false,
            collapsed: false,
            active: true,
            was_active: true,
            hidden: false,
            is_fallback_window: false,
            begin_count: 1,
            begin_order_within_parent: -1,
            begin_order_within_context: 0,
            focus_order: -1,
            parent_window_idx: WindowIdx::INVALID,
            parent_window_in_begin_stack_idx: WindowIdx::INVALID,
            root_window_idx: idx,
            root_window_popup_tree_idx: idx,
            root_window_for_title_bar_highlight_idx: idx,
            root_window_for_nav_idx: idx,
            nav_last_child_nav_window_idx: WindowIdx::INVALID,
            nav_last_ids: [Id::INVALID; 2],
            child_windows: Vec::new(),
        }
    }

    /// Snapshots focus-, hierarchy-, and geometry-relevant fields from a
    /// [`crate::internal::Window`].
    pub fn from_window(win: &Window) -> Self {
        let mut entry = Self::new(win.idx, win.id, win.flags);
        entry.pos = win.pos;
        entry.size = win.size;
        entry.size_full = win.size_full;
        entry.content_size = win.content_size;
        entry.content_size_ideal = win.content_size_ideal;
        entry.content_size_explicit = win.content_size_explicit;
        entry.window_padding = win.window_padding;
        entry.deco_outer_size_x1 = win.deco_outer_size_x1;
        entry.deco_outer_size_y1 = win.deco_outer_size_y1;
        entry.deco_outer_size_x2 = win.deco_outer_size_x2;
        entry.deco_outer_size_y2 = win.deco_outer_size_y2;
        entry.scrollbar_sizes = win.scrollbar_sizes;
        entry.auto_fit_frames_x = win.auto_fit_frames_x;
        entry.auto_fit_frames_y = win.auto_fit_frames_y;
        entry.auto_fit_only_grows = win.auto_fit_only_grows;
        entry.collapsed = win.collapsed;
        entry.active = win.active;
        entry.was_active = win.was_active;
        entry.hidden = win.hidden;
        entry.begin_count = win.begin_count;
        entry.begin_order_within_parent = win.begin_order_within_parent;
        entry.begin_order_within_context = win.begin_order_within_context;
        entry.parent_window_idx = win.parent_window_idx;
        entry.root_window_idx = win.root_window_idx;
        entry.root_window_popup_tree_idx = win.root_window_idx;
        entry.root_window_for_title_bar_highlight_idx = win.root_window_for_title_bar_highlight_idx;
        entry.root_window_for_nav_idx = win.idx;
        entry.child_windows.clone_from(&win.dc.child_windows);
        entry
    }

    /// Current outer rectangle (`pos .. pos + size`).
    #[inline]
    pub fn rect(&self) -> Rect {
        Rect::from_pos_size(self.pos, self.size)
    }

    /// True if `CHILD_WINDOW` is set.
    #[inline]
    pub const fn is_child(&self) -> bool {
        self.flags.contains(WindowFlags::CHILD_WINDOW)
    }

    /// True if `POPUP` is set.
    #[inline]
    pub const fn is_popup(&self) -> bool {
        self.flags.contains(WindowFlags::POPUP)
    }

    /// True if `MODAL` is set.
    #[inline]
    pub const fn is_modal(&self) -> bool {
        self.flags.contains(WindowFlags::MODAL)
    }

    /// True if `TOOLTIP` is set.
    #[inline]
    pub const fn is_tooltip(&self) -> bool {
        self.flags.contains(WindowFlags::TOOLTIP)
    }

    /// True if `CHILD_MENU` is set.
    #[inline]
    pub const fn is_child_menu(&self) -> bool {
        self.flags.contains(WindowFlags::CHILD_MENU)
    }
}

// ---------------------------------------------------------------------------
// Standalone expected-rect math (CalcWindowAutoFitSize / CalcWindowExpectedRect)
// ---------------------------------------------------------------------------

/// Computes the auto-fit outer window size for a given `size_contents`,
/// matching Dear ImGui's `CalcWindowAutoFitSize`.
///
/// Handles tooltips (unclamped), popups/menus (relaxed minimum size of 4x4),
/// display safe-area clamping, and scrollbar size compensation when contents
/// exceed the clamped fit.
pub fn calc_window_auto_fit_size(
    win: &WindowFocusEntry,
    size_contents: Vec2,
    style: &Style,
    display_size: Vec2,
) -> Vec2 {
    let deco_w = win.deco_outer_size_x1 + win.deco_outer_size_x2 - win.scrollbar_sizes.x;
    let deco_h = win.deco_outer_size_y1 + win.deco_outer_size_y2 - win.scrollbar_sizes.y;
    let size_pad = win.window_padding * 2.0;
    let size_desired = size_contents + size_pad + Vec2::new(deco_w, deco_h);

    if win.is_tooltip() {
        return size_desired;
    }

    let is_popup_or_menu = win.is_popup() || win.is_child_menu();
    let size_min = if is_popup_or_menu {
        style.window_min_size.min(Vec2::splat(4.0))
    } else {
        style.window_min_size
    };
    let size_max = (display_size - style.display_safe_area_padding * 2.0).max(size_min);
    let mut size_auto_fit = size_desired.clamp(size_min, size_max);

    let no_scrollbar = win.flags.contains(WindowFlags::NO_SCROLLBAR);
    let will_have_scrollbar_x = (size_auto_fit.x - size_pad.x - deco_w < size_contents.x
        && !no_scrollbar
        && win.flags.contains(WindowFlags::HORIZONTAL_SCROLLBAR))
        || win.flags.contains(WindowFlags::ALWAYS_HORIZONTAL_SCROLLBAR);
    let will_have_scrollbar_y = (size_auto_fit.y - size_pad.y - deco_h < size_contents.y
        && !no_scrollbar)
        || win.flags.contains(WindowFlags::ALWAYS_VERTICAL_SCROLLBAR);

    if will_have_scrollbar_x {
        size_auto_fit.y += style.scrollbar_size;
    }
    if will_have_scrollbar_y {
        size_auto_fit.x += style.scrollbar_size;
    }
    size_auto_fit
}

/// Computes the expected uncollapsed outer rectangle of `win`, matching Dear
/// ImGui's `CalcWindowExpectedRect`.
///
/// Starts from `win.size_full` (ignoring `collapsed` state so callers get the
/// full expanded footprint). On any axis where `auto_fit_frames_* > 0` or
/// [`WindowFlags::ALWAYS_AUTO_RESIZE`] is set, replaces the size with the
/// auto-fitted dimension computed from `content_size_explicit` (if non-zero)
/// or `content_size_ideal`. When `win.auto_fit_only_grows` is true, the
/// auto-fit result never shrinks below `win.size_full`.
pub fn calc_window_expected_rect(
    win: &WindowFocusEntry,
    style: &Style,
    display_size: Vec2,
) -> Rect {
    let mut size_expected = win.size_full;
    let always_auto_resize = win.flags.contains(WindowFlags::ALWAYS_AUTO_RESIZE);
    let auto_fit_x = win.auto_fit_frames_x > 0 || always_auto_resize;
    let auto_fit_y = win.auto_fit_frames_y > 0 || always_auto_resize;

    if auto_fit_x || auto_fit_y {
        let size_contents = Vec2::new(
            if win.content_size_explicit.x != 0.0 {
                win.content_size_explicit.x
            } else {
                win.content_size_ideal.x
            },
            if win.content_size_explicit.y != 0.0 {
                win.content_size_explicit.y
            } else {
                win.content_size_ideal.y
            },
        );
        let size_auto_fit = calc_window_auto_fit_size(win, size_contents, style, display_size);
        if auto_fit_x {
            size_expected.x = if win.auto_fit_only_grows {
                size_expected.x.max(size_auto_fit.x)
            } else {
                size_auto_fit.x
            };
        }
        if auto_fit_y {
            size_expected.y = if win.auto_fit_only_grows {
                size_expected.y.max(size_auto_fit.y)
            } else {
                size_auto_fit.y
            };
        }
    }

    Rect::from_pos_size(win.pos, size_expected)
}

// ---------------------------------------------------------------------------
// WindowFocusState (ImGuiContext window focus & Z-order subsystem)
// ---------------------------------------------------------------------------

/// Flat-arena manager for window focus history, display Z-order, popup/modal
/// focus gating, and hierarchy root pointers.
#[derive(Clone, Debug, Default)]
pub struct WindowFocusState {
    /// Stable flat arena of windows indexed by [`WindowIdx`].
    pub windows: Vec<WindowFocusEntry>,
    /// Display Z-order (`ImGuiContext::Windows`): index 0 is bottommost, last
    /// element is frontmost/topmost rendered.
    pub windows_display_order: Vec<WindowIdx>,
    /// Focus MRU order (`ImGuiContext::WindowsFocusOrder`): index 0 is oldest
    /// focus, last element is most recently focused. Mirrors each entry's
    /// [`WindowFocusEntry::focus_order`] field.
    pub windows_focus_order: Vec<WindowIdx>,
    /// Currently open popup window stack (`ImGuiContext::OpenPopupStack`,
    /// storing resolved popup [`WindowIdx`] entries from bottom to top).
    pub open_popup_stack: Vec<WindowIdx>,

    /// Currently focused/navigated window (`ImGuiContext::NavWindow`).
    pub nav_window_idx: WindowIdx,
    /// Active focus scope id (`ImGuiContext::NavFocusScopeId`).
    pub nav_focus_scope_id: Id,
    /// Active nav item id (`ImGuiContext::NavId`).
    pub nav_id: Id,
    /// Whether `nav_id` was submitted this frame (`ImGuiContext::NavIdIsAlive`).
    pub nav_id_is_alive: bool,
    /// Active nav layer (`0` = Main, `1` = Menu).
    pub nav_layer: u8,
    /// Suppresses cursor movement warp on next nav update.
    pub nav_mouse_pos_dirty: bool,
    /// Set whenever `focus_window` switches `nav_window_idx`.
    pub nav_window_changed: bool,

    /// Currently active widget id (`ImGuiContext::ActiveId`).
    pub active_id: Id,
    /// Window owning `active_id` (`ImGuiContext::ActiveIdWindow`).
    pub active_id_window_idx: WindowIdx,
    /// Mirrors `ImGuiContext::ActiveIdNoClearOnFocusLoss`.
    pub active_id_no_clear_on_focus_loss: bool,
}

impl WindowFocusState {
    /// Creates an empty [`WindowFocusState`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a new window entry in the arena, appends it to the front of
    /// both display and focus orders, updates its `focus_order` index, and
    /// returns its assigned [`WindowIdx`].
    pub fn add_window(&mut self, id: Id, flags: WindowFlags) -> WindowIdx {
        let idx = WindowIdx(self.windows.len());
        let mut entry = WindowFocusEntry::new(idx, id, flags);
        let focus_pos = self.windows_focus_order.len();
        entry.focus_order = focus_pos.min(i16::MAX as usize) as i16;
        entry.begin_order_within_context = idx.as_usize() as i32;
        self.windows.push(entry);
        self.windows_display_order.push(idx);
        self.windows_focus_order.push(idx);
        idx
    }

    /// Returns a shared reference to the entry at `idx` if valid and in bounds.
    #[inline]
    pub fn get(&self, idx: WindowIdx) -> Option<&WindowFocusEntry> {
        if idx.is_valid() {
            self.windows.get(idx.as_usize())
        } else {
            None
        }
    }

    /// Returns a mutable reference to the entry at `idx` if valid and in bounds.
    #[inline]
    pub fn get_mut(&mut self, idx: WindowIdx) -> Option<&mut WindowFocusEntry> {
        if idx.is_valid() {
            self.windows.get_mut(idx.as_usize())
        } else {
            None
        }
    }

    /// Returns the index of `window_idx` inside `windows_display_order`,
    /// matching Dear ImGui's `FindWindowDisplayIndex`.
    #[inline]
    pub fn find_window_display_index(&self, window_idx: WindowIdx) -> Option<usize> {
        if !window_idx.is_valid() {
            return None;
        }
        self.windows_display_order
            .iter()
            .position(|&w| w == window_idx)
    }

    /// Returns the index of `window_idx` inside `windows_focus_order`, using
    /// the cached `focus_order` slot as an O(1) fast path and falling back to
    /// a linear scan if the cache is stale or unset.
    fn find_window_focus_index(&self, window_idx: WindowIdx) -> Option<usize> {
        let entry = self.get(window_idx)?;
        if entry.focus_order >= 0 {
            let cached = entry.focus_order as usize;
            if self.windows_focus_order.get(cached).copied() == Some(window_idx) {
                return Some(cached);
            }
        }
        self.windows_focus_order
            .iter()
            .position(|&w| w == window_idx)
    }

    /// Updates `entry.focus_order` for entries in `windows_focus_order[start..]`.
    fn reindex_focus_order_from(&mut self, start: usize) {
        let len = self.windows_focus_order.len();
        for pos in start..len {
            let widx = self.windows_focus_order[pos];
            if let Some(entry) = self.get_mut(widx) {
                entry.focus_order = pos.min(i16::MAX as usize) as i16;
            }
        }
    }

    /// Clears `active_id` and its owning window pointer.
    #[inline]
    fn clear_active_id(&mut self) {
        self.active_id = Id::INVALID;
        self.active_id_window_idx = WindowIdx::INVALID;
    }

    // -----------------------------------------------------------------------
    // Hierarchy links (UpdateWindowParentAndRootLinks)
    // -----------------------------------------------------------------------

    /// Recomputes `parent_window_idx`, `root_window_idx`,
    /// `root_window_popup_tree_idx`, `root_window_for_title_bar_highlight_idx`,
    /// and `root_window_for_nav_idx` for `window_idx`, matching Dear ImGui's
    /// `UpdateWindowParentAndRootLinks`.
    ///
    /// Rules:
    /// - All four root pointers default to `window_idx`.
    /// - `root_window_idx` inherits from `parent.root_window_idx` for
    ///   non-tooltip `CHILD_WINDOW` entries.
    /// - `root_window_popup_tree_idx` inherits from
    ///   `parent.root_window_popup_tree_idx` for non-tooltip, non-modal
    ///   `CHILD_WINDOW | POPUP` entries.
    /// - `root_window_for_title_bar_highlight_idx` inherits from
    ///   `parent.root_window_for_title_bar_highlight_idx` for non-modal
    ///   `CHILD_WINDOW | POPUP` entries.
    /// - `root_window_for_nav_idx` walks upward through `parent_window_idx`
    ///   while the current node has `nav_flattened == true` (bounded by arena
    ///   length to prevent infinite loops on malformed graphs).
    pub fn update_window_parent_and_root_links(
        &mut self,
        window_idx: WindowIdx,
        flags: WindowFlags,
        parent_window_idx: WindowIdx,
    ) {
        if self.get(window_idx).is_none() {
            return;
        }

        // Guard against self-parenting and out-of-bounds parent indices.
        let valid_parent = if parent_window_idx != window_idx && self.get(parent_window_idx).is_some()
        {
            parent_window_idx
        } else {
            WindowIdx::INVALID
        };

        let (mut root_window, mut root_popup_tree, mut root_title_highlight) =
            (window_idx, window_idx, window_idx);

        if let Some(parent) = self.get(valid_parent) {
            let is_child = flags.contains(WindowFlags::CHILD_WINDOW);
            let is_popup = flags.contains(WindowFlags::POPUP);
            let is_tooltip = flags.contains(WindowFlags::TOOLTIP);
            let is_modal = flags.contains(WindowFlags::MODAL);

            if is_child && !is_tooltip {
                root_window = parent.root_window_idx;
            }
            if !is_modal && !is_tooltip && (is_child || is_popup) {
                root_popup_tree = parent.root_window_popup_tree_idx;
            }
            if !is_modal && (is_child || is_popup) {
                root_title_highlight = parent.root_window_for_title_bar_highlight_idx;
            }
        }

        if let Some(win) = self.get_mut(window_idx) {
            win.parent_window_idx = valid_parent;
            win.root_window_idx = root_window;
            win.root_window_popup_tree_idx = root_popup_tree;
            win.root_window_for_title_bar_highlight_idx = root_title_highlight;
            win.root_window_for_nav_idx = window_idx;
        }

        // Walk nav-flattened ancestors (bounded to avoid cycles).
        let mut nav_root = window_idx;
        let max_steps = self.windows.len();
        for _ in 0..max_steps {
            let Some(cur) = self.get(nav_root) else {
                break;
            };
            if !cur.nav_flattened {
                break;
            }
            let next_parent = cur.parent_window_idx;
            if !next_parent.is_valid() || next_parent == nav_root || self.get(next_parent).is_none()
            {
                break;
            }
            nav_root = next_parent;
        }

        if let Some(win) = self.get_mut(window_idx) {
            win.root_window_for_nav_idx = nav_root;
        }
    }

    // -----------------------------------------------------------------------
    // Hierarchy & popup queries
    // -----------------------------------------------------------------------

    /// Returns `true` if `window_idx` is `potential_parent_idx` or descends
    /// from it via `parent_window_idx` (and optionally via popup hierarchy
    /// when `popup_hierarchy` is true), matching Dear ImGui's `IsWindowChildOf`.
    pub fn is_window_child_of(
        &self,
        window_idx: WindowIdx,
        potential_parent_idx: WindowIdx,
        popup_hierarchy: bool,
    ) -> bool {
        if self.get(window_idx).is_none() || self.get(potential_parent_idx).is_none() {
            return false;
        }
        let mut cur_idx = window_idx;
        let max_steps = self.windows.len();
        for _ in 0..=max_steps {
            if cur_idx == potential_parent_idx {
                return true;
            }
            let Some(cur) = self.get(cur_idx) else {
                return false;
            };
            let next = if popup_hierarchy {
                cur.parent_window_idx
            } else if cur.is_child() {
                cur.parent_window_idx
            } else {
                WindowIdx::INVALID
            };
            if !next.is_valid() || next == cur_idx {
                return false;
            }
            cur_idx = next;
        }
        false
    }

    /// Returns `true` if `window_idx` is `potential_parent_idx` or was begun
    /// inside its `Begin()` stack (`parent_window_in_begin_stack_idx` chain),
    /// matching Dear ImGui's `IsWindowWithinBeginStackOf`.
    pub fn is_window_within_begin_stack_of(
        &self,
        window_idx: WindowIdx,
        potential_parent_idx: WindowIdx,
    ) -> bool {
        if !window_idx.is_valid() || !potential_parent_idx.is_valid() {
            return false;
        }
        let win = match self.get(window_idx) {
            Some(w) => w,
            None => return false,
        };
        let parent = match self.get(potential_parent_idx) {
            Some(w) => w,
            None => return false,
        };
        if win.root_window_idx == parent.root_window_idx {
            // Fast path when sharing the same root window.
            let mut cur_idx = window_idx;
            let max_steps = self.windows.len();
            for _ in 0..=max_steps {
                if cur_idx == potential_parent_idx {
                    return true;
                }
                let Some(cur) = self.get(cur_idx) else {
                    break;
                };
                let next = cur.parent_window_in_begin_stack_idx;
                if !next.is_valid() || next == cur_idx {
                    break;
                }
                cur_idx = next;
            }
            // Also accept direct parent/root match matching imgui.cpp behavior
            // when parent_window_in_begin_stack_idx was left unset on a child.
            if self.is_window_child_of(window_idx, potential_parent_idx, false) {
                return true;
            }
            return false;
        }

        let mut cur_idx = window_idx;
        let max_steps = self.windows.len();
        for _ in 0..=max_steps {
            if cur_idx == potential_parent_idx {
                return true;
            }
            let Some(cur) = self.get(cur_idx) else {
                return false;
            };
            let next = cur.parent_window_in_begin_stack_idx;
            if !next.is_valid() || next == cur_idx {
                return false;
            }
            cur_idx = next;
        }
        false
    }

    /// Returns the topmost open modal popup window, or [`WindowIdx::INVALID`]
    /// if no modal is currently open (`ImGui::GetTopMostPopupModal`).
    pub fn get_top_most_popup_modal(&self) -> WindowIdx {
        for &popup_idx in self.open_popup_stack.iter().rev() {
            if let Some(win) = self.get(popup_idx)
                && win.is_modal()
            {
                return popup_idx;
            }
        }
        WindowIdx::INVALID
    }

    /// Closes open popups positioned above `ref_window_idx` in the popup stack,
    /// matching Dear ImGui's `ClosePopupsOverWindow` (simplified to the popup
    /// window index stack owned by [`WindowFocusState`]).
    ///
    /// When `ref_window_idx` is invalid, closes all open non-modal popups up
    /// to any modal boundary (or stops at index 0 if none is modal). Returns
    /// the number of popups closed.
    pub fn close_popups_over_window(
        &mut self,
        ref_window_idx: WindowIdx,
        restore_focus_to_window_under_popup: bool,
    ) -> usize {
        if self.open_popup_stack.is_empty() {
            return 0;
        }

        let mut popup_count_to_keep = 0;
        // Preserve any open modal (and entries below it) as a floor so closing
        // popups over a background window never dismisses an active modal.
        for (n, &popup_idx) in self.open_popup_stack.iter().enumerate() {
            if let Some(popup_win) = self.get(popup_idx)
                && popup_win.is_modal()
            {
                popup_count_to_keep = n + 1;
            }
        }
        if let Some(ref_win) = self.get(ref_window_idx) {
            let ref_popup_root = ref_win.root_window_popup_tree_idx;
            let ref_root = ref_win.root_window_idx;
            for n in popup_count_to_keep..self.open_popup_stack.len() {
                let popup_idx = self.open_popup_stack[n];
                if !popup_idx.is_valid() {
                    continue;
                }
                if popup_idx == ref_window_idx
                    || popup_idx == ref_root
                    || popup_idx == ref_popup_root
                    || self.is_window_child_of(ref_window_idx, popup_idx, true)
                {
                    popup_count_to_keep = n + 1;
                } else {
                    break;
                }
            }
        }

        let closed = self.open_popup_stack.len().saturating_sub(popup_count_to_keep);
        if closed > 0 {
            let first_closed = self.open_popup_stack[popup_count_to_keep];
            self.open_popup_stack.truncate(popup_count_to_keep);
            if restore_focus_to_window_under_popup {
                let target = self
                    .get(first_closed)
                    .map(|w| w.parent_window_idx)
                    .unwrap_or(WindowIdx::INVALID);
                if target.is_valid() {
                    self.focus_window(target, FocusWindowFlags::RESTORE_FOCUSED_CHILD);
                }
            }
        }
        closed
    }

    // -----------------------------------------------------------------------
    // Z-order manipulation
    // -----------------------------------------------------------------------

    /// Moves `window_idx` to the back (most recently focused) slot of
    /// [`Self::windows_focus_order`] and incrementally updates `focus_order`
    /// indices, matching Dear ImGui's `BringWindowToFocusFront`.
    pub fn bring_window_to_focus_front(&mut self, window_idx: WindowIdx) {
        let Some(cur_order) = self.find_window_focus_index(window_idx) else {
            return;
        };
        let len = self.windows_focus_order.len();
        if cur_order + 1 >= len {
            // Already at focus front; ensure cached index is exact.
            if let Some(entry) = self.get_mut(window_idx) {
                entry.focus_order = cur_order.min(i16::MAX as usize) as i16;
            }
            return;
        }
        self.windows_focus_order[cur_order..].rotate_left(1);
        self.reindex_focus_order_from(cur_order);
    }

    /// Moves `window_idx` to the back (topmost rendered) slot of
    /// [`Self::windows_display_order`], matching Dear ImGui's
    /// `BringWindowToDisplayFront`.
    ///
    /// Matches Dear ImGui's early-out when the current frontmost window is
    /// `window_idx` itself or has `root_window_idx == window_idx`.
    pub fn bring_window_to_display_front(&mut self, window_idx: WindowIdx) {
        if self.get(window_idx).is_none() || self.windows_display_order.len() <= 1 {
            return;
        }
        if let Some(&current_front) = self.windows_display_order.last() {
            if current_front == window_idx {
                return;
            }
            if let Some(front_win) = self.get(current_front)
                && front_win.root_window_idx == window_idx
            {
                return;
            }
        }
        if let Some(pos) = self.find_window_display_index(window_idx)
            && pos + 1 < self.windows_display_order.len()
        {
            self.windows_display_order[pos..].rotate_left(1);
        }
    }

    /// Moves `window_idx` to index `0` (bottommost rendered) of
    /// [`Self::windows_display_order`], matching Dear ImGui's
    /// `BringWindowToDisplayBack`.
    pub fn bring_window_to_display_back(&mut self, window_idx: WindowIdx) {
        if self.get(window_idx).is_none() || self.windows_display_order.len() <= 1 {
            return;
        }
        if self.windows_display_order.first().copied() == Some(window_idx) {
            return;
        }
        if let Some(pos) = self.find_window_display_index(window_idx)
            && pos > 0
        {
            self.windows_display_order[..=pos].rotate_right(1);
        }
    }

    /// Moves `window_idx`'s root window immediately behind
    /// `behind_window_idx`'s root window in [`Self::windows_display_order`],
    /// matching Dear ImGui's `BringWindowToDisplayBehind`.
    ///
    /// Both arguments are canonicalized through `root_window_idx` so child
    /// windows never break parent-child layering.
    pub fn bring_window_to_display_behind(
        &mut self,
        window_idx: WindowIdx,
        behind_window_idx: WindowIdx,
    ) {
        let Some(win_root) = self.get(window_idx).map(|w| w.root_window_idx) else {
            return;
        };
        let Some(beh_root) = self.get(behind_window_idx).map(|w| w.root_window_idx) else {
            return;
        };
        if win_root == beh_root {
            return;
        }
        let Some(pos_wnd) = self.find_window_display_index(win_root) else {
            return;
        };
        let Some(pos_beh) = self.find_window_display_index(beh_root) else {
            return;
        };
        if pos_wnd < pos_beh {
            // Already behind `beh_root`; slide up to `pos_beh - 1`.
            if pos_wnd + 1 < pos_beh {
                self.windows_display_order[pos_wnd..pos_beh].rotate_left(1);
            }
        } else {
            // In front of `beh_root`; slide down to `pos_beh` (pushing `beh_root` to `pos_beh + 1`).
            self.windows_display_order[pos_beh..=pos_wnd].rotate_right(1);
        }
    }

    /// Recursively flattens `root_idx` and its active `child_windows` into
    /// `out`, matching Dear ImGui's `AddWindowToSortBuffer`.
    pub fn add_window_to_sort_buffer(&self, out: &mut Vec<WindowIdx>, window_idx: WindowIdx) {
        let Some(win) = self.get(window_idx) else {
            return;
        };
        out.push(window_idx);
        if win.active {
            for &child_idx in &win.child_windows {
                if let Some(child) = self.get(child_idx)
                    && child.active
                {
                    self.add_window_to_sort_buffer(out, child_idx);
                }
            }
        }
    }

    /// Rebuilds `windows_display_order` so every child window immediately
    /// follows its parent in sorted display order, reusing `scratch` to avoid
    /// steady-state heap allocations.
    pub fn sort_windows_by_display_order(&mut self, scratch: &mut Vec<WindowIdx>) {
        scratch.clear();
        scratch.reserve(self.windows_display_order.len());
        for &widx in &self.windows_display_order {
            if let Some(win) = self.get(widx)
                && !win.is_child()
            {
                self.add_window_to_sort_buffer(scratch, widx);
            }
        }
        core::mem::swap(&mut self.windows_display_order, scratch);
        scratch.clear();
    }

    // -----------------------------------------------------------------------
    // Z-order & visibility queries
    // -----------------------------------------------------------------------

    /// Returns `true` if `potential_above_idx` is rendered above
    /// `potential_below_idx`, matching Dear ImGui's `IsWindowAbove`.
    ///
    /// When both windows share the same `root_window_idx`, compares
    /// `begin_order_within_parent`. Otherwise scans
    /// [`Self::windows_display_order`] from topmost (back) to bottommost
    /// (front).
    pub fn is_window_above(
        &self,
        potential_above_idx: WindowIdx,
        potential_below_idx: WindowIdx,
    ) -> bool {
        let Some(above) = self.get(potential_above_idx) else {
            return false;
        };
        let Some(below) = self.get(potential_below_idx) else {
            return false;
        };
        if potential_above_idx == potential_below_idx {
            return false;
        }
        if above.root_window_idx == below.root_window_idx {
            return above.begin_order_within_parent > below.begin_order_within_parent;
        }
        for &candidate_idx in self.windows_display_order.iter().rev() {
            if candidate_idx == potential_above_idx {
                return true;
            }
            if candidate_idx == potential_below_idx {
                return false;
            }
        }
        false
    }

    /// Finds the bottom-most visible non-child window within `window_idx`'s
    /// `Begin()` stack, matching Dear ImGui's
    /// `FindBottomMostVisibleWindowWithinBeginStack`.
    ///
    /// Walks [`Self::windows_display_order`] from topmost to bottommost,
    /// recording each non-hidden, non-child window that satisfies
    /// [`Self::is_window_within_begin_stack_of`] with `window_idx`, and stops
    /// once `window_idx` itself is visited.
    pub fn find_bottom_most_visible_window_within_begin_stack(
        &self,
        window_idx: WindowIdx,
    ) -> WindowIdx {
        if self.get(window_idx).is_none() {
            return window_idx;
        }
        let mut bottom_most = window_idx;
        for &candidate_idx in self.windows_display_order.iter().rev() {
            let Some(candidate) = self.get(candidate_idx) else {
                continue;
            };
            if candidate.is_child() {
                continue;
            }
            if !self.is_window_within_begin_stack_of(candidate_idx, window_idx) {
                continue;
            }
            if !candidate.hidden {
                bottom_most = candidate_idx;
            }
            if candidate_idx == window_idx {
                break;
            }
        }
        bottom_most
    }

    // -----------------------------------------------------------------------
    // Nav restoration & focus switching
    // -----------------------------------------------------------------------

    /// Returns the last focused child window of `window_idx` if it is still
    /// active (`was_active == true`), otherwise returns `window_idx`, matching
    /// Dear ImGui's `NavRestoreLastChildNavWindow`.
    #[inline]
    pub fn nav_restore_last_child_nav_window(&self, window_idx: WindowIdx) -> WindowIdx {
        let Some(win) = self.get(window_idx) else {
            return window_idx;
        };
        let child_idx = win.nav_last_child_nav_window_idx;
        if let Some(child) = self.get(child_idx)
            && child.was_active
        {
            return child_idx;
        }
        window_idx
    }

    /// Focuses `window_idx` (or clears focus when [`WindowIdx::INVALID`]),
    /// matching Dear ImGui's `FocusWindow(ImGuiWindow*, ImGuiFocusRequestFlags)`.
    ///
    /// Exact sequence:
    /// 1. If [`FocusWindowFlags::UNLESS_BELOW_MODAL`] is set and a modal is
    ///    open, abort unless `window_idx` is within that modal's `Begin()` stack.
    /// 2. If [`FocusWindowFlags::RESTORE_FOCUSED_CHILD`] is set and
    ///    `window_idx` is valid, resolve it via
    ///    [`Self::nav_restore_last_child_nav_window`].
    /// 3. Update `nav_window_idx` when changed: clear `active_id` if owned by
    ///    another window (unless `active_id_no_clear_on_focus_loss`), reset
    ///    `nav_id`/`nav_focus_scope_id`/`nav_layer`, and record the newly
    ///    focused window on `root_window.nav_last_child_nav_window_idx`.
    /// 4. Close popups stacked above the target window via
    ///    [`Self::close_popups_over_window`].
    /// 5. If `window_idx` is valid:
    ///    - Promote its root window (and then `window_idx` itself if it is a
    ///      child) to the focus front via [`Self::bring_window_to_focus_front`].
    ///    - Unless [`WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS`] is set on
    ///      either `window_idx` or its root window, promote its root window to
    ///      the display front via [`Self::bring_window_to_display_front`].
    ///
    /// Returns the actual focused window index (may differ from the input if
    /// restored to a child, or remain unchanged if blocked by a modal).
    pub fn focus_window(&mut self, mut window_idx: WindowIdx, flags: FocusWindowFlags) -> WindowIdx {
        // 1. Modal guard (ImGuiFocusRequestFlags_UnlessBelowModal).
        if flags.contains(FocusWindowFlags::UNLESS_BELOW_MODAL) {
            let modal_idx = self.get_top_most_popup_modal();
            if modal_idx.is_valid()
                && (!window_idx.is_valid()
                    || !self.is_window_within_begin_stack_of(window_idx, modal_idx))
            {
                return self.nav_window_idx;
            }
        }

        // Normalize invalid or out-of-bounds indices to INVALID.
        if self.get(window_idx).is_none() {
            window_idx = WindowIdx::INVALID;
        }

        // 2. Restore last focused child window if requested.
        if window_idx.is_valid() && flags.contains(FocusWindowFlags::RESTORE_FOCUSED_CHILD) {
            window_idx = self.nav_restore_last_child_nav_window(window_idx);
        }

        // 3. Apply focus change to nav state and clear stale ActiveId.
        if self.nav_window_idx != window_idx {
            self.nav_window_idx = window_idx;
            self.nav_window_changed = true;

            if let Some(win) = self.get(window_idx) {
                let win_id = win.id;
                let root_idx = win.root_window_idx;
                let nav_last_id = win.nav_last_ids[0];
                self.nav_focus_scope_id = win_id;
                self.nav_id = nav_last_id;
                self.nav_id_is_alive = false;
                self.nav_layer = 0;
                self.nav_mouse_pos_dirty = true;

                // Remember last focused child on the root window.
                if let Some(root) = self.get_mut(root_idx) {
                    root.nav_last_child_nav_window_idx = window_idx;
                }
            } else {
                self.nav_focus_scope_id = Id::INVALID;
                self.nav_id = Id::INVALID;
                self.nav_id_is_alive = false;
            }

            if self.active_id.is_valid()
                && self.active_id_window_idx != window_idx
                && !self.active_id_no_clear_on_focus_loss
            {
                self.clear_active_id();
            }
        }

        // 4. Close popups stacked above the target window.
        self.close_popups_over_window(window_idx, false);

        // 5. Update focus MRU order and display Z-order.
        if let Some(win) = self.get(window_idx) {
            let root_idx = win.root_window_idx;
            let no_bring_self = win.flags.contains(WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS);
            let no_bring_root = self
                .get(root_idx)
                .is_some_and(|r| r.flags.contains(WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS));

            if root_idx.is_valid() && root_idx != window_idx {
                self.bring_window_to_focus_front(root_idx);
            }
            self.bring_window_to_focus_front(window_idx);

            if !no_bring_self && !no_bring_root {
                self.bring_window_to_display_front(root_idx);
            }
        }

        window_idx
    }

    /// Evaluates Dear ImGui's `IsWindowFocused(flags)` query against
    /// `window_idx`.
    pub fn is_window_focused(&self, window_idx: WindowIdx, flags: FocusedFlags) -> bool {
        if flags.contains(FocusedFlags::ANY_WINDOW) {
            return self.nav_window_idx.is_valid();
        }
        let Some(ref_win) = self.get(window_idx) else {
            return false;
        };
        let Some(nav_win) = self.get(self.nav_window_idx) else {
            return false;
        };

        let check_popup = !flags.contains(FocusedFlags::NO_POPUP_HIERARCHY);
        let check_root = flags.contains(FocusedFlags::ROOT_WINDOW);
        let check_child = flags.contains(FocusedFlags::CHILD_WINDOWS);

        let cur = if check_root {
            if check_popup {
                ref_win.root_window_popup_tree_idx
            } else {
                ref_win.root_window_idx
            }
        } else {
            window_idx
        };

        if check_child {
            self.is_window_child_of(nav_win.idx, cur, check_popup)
        } else {
            nav_win.idx == cur
        }
    }

    /// Convenience wrapper around [`calc_window_expected_rect`] indexing into
    /// `self.windows`. Returns [`Rect::ZERO`] if `window_idx` is invalid.
    #[inline]
    pub fn calc_window_expected_rect(
        &self,
        window_idx: WindowIdx,
        style: &Style,
        display_size: Vec2,
    ) -> Rect {
        match self.get(window_idx) {
            Some(win) => calc_window_expected_rect(win, style, display_size),
            None => Rect::ZERO,
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u32) -> Id {
        Id(n)
    }

    fn setup_three_roots() -> (WindowFocusState, WindowIdx, WindowIdx, WindowIdx) {
        let mut s = WindowFocusState::new();
        let a = s.add_window(id(1), WindowFlags::NONE);
        let b = s.add_window(id(2), WindowFlags::NONE);
        let c = s.add_window(id(3), WindowFlags::NONE);
        (s, a, b, c)
    }

    #[test]
    fn add_window_initializes_orders_and_focus_order_cache() {
        let (s, a, b, c) = setup_three_roots();
        assert_eq!(s.windows_display_order, vec![a, b, c]);
        assert_eq!(s.windows_focus_order, vec![a, b, c]);
        assert_eq!(s.get(a).unwrap().focus_order, 0);
        assert_eq!(s.get(b).unwrap().focus_order, 1);
        assert_eq!(s.get(c).unwrap().focus_order, 2);
    }

    #[test]
    fn bring_window_to_focus_front_updates_order_and_indices() {
        let (mut s, a, b, c) = setup_three_roots();
        s.bring_window_to_focus_front(a);
        assert_eq!(s.windows_focus_order, vec![b, c, a]);
        assert_eq!(s.get(b).unwrap().focus_order, 0);
        assert_eq!(s.get(c).unwrap().focus_order, 1);
        assert_eq!(s.get(a).unwrap().focus_order, 2);

        // Bringing already-front window is a no-op.
        s.bring_window_to_focus_front(a);
        assert_eq!(s.windows_focus_order, vec![b, c, a]);
        assert_eq!(s.get(a).unwrap().focus_order, 2);

        // Bringing invalid window is a no-op.
        s.bring_window_to_focus_front(WindowIdx::INVALID);
        assert_eq!(s.windows_focus_order, vec![b, c, a]);
    }

    #[test]
    fn bring_window_to_display_front_and_back() {
        let (mut s, a, b, c) = setup_three_roots();
        s.bring_window_to_display_front(a);
        assert_eq!(s.windows_display_order, vec![b, c, a]);

        s.bring_window_to_display_back(a);
        assert_eq!(s.windows_display_order, vec![a, b, c]);

        s.bring_window_to_display_back(c);
        assert_eq!(s.windows_display_order, vec![c, a, b]);

        // Already at back -> no-op.
        s.bring_window_to_display_back(c);
        assert_eq!(s.windows_display_order, vec![c, a, b]);
    }

    #[test]
    fn bring_window_to_display_front_early_outs_when_child_is_front() {
        let mut s = WindowFocusState::new();
        let a = s.add_window(id(1), WindowFlags::NONE);
        let b = s.add_window(id(2), WindowFlags::NONE);
        let a_child = s.add_window(id(3), WindowFlags::CHILD_WINDOW);
        s.update_window_parent_and_root_links(a_child, WindowFlags::CHILD_WINDOW, a);

        // Display order is [a, b, a_child]. Frontmost window belongs to root `a`.
        s.bring_window_to_display_front(a);
        assert_eq!(s.windows_display_order, vec![a, b, a_child]);
    }

    #[test]
    fn bring_window_to_display_behind_both_directions_and_root_canonicalization() {
        let mut s = WindowFocusState::new();
        let a = s.add_window(id(1), WindowFlags::NONE);
        let b = s.add_window(id(2), WindowFlags::NONE);
        let c = s.add_window(id(3), WindowFlags::NONE);
        let d = s.add_window(id(4), WindowFlags::NONE);

        // Slide forward: move `a` (0) behind `d` (3) -> [b, c, a, d].
        s.bring_window_to_display_behind(a, d);
        assert_eq!(s.windows_display_order, vec![b, c, a, d]);

        // Already immediately behind `d` -> no-op.
        s.bring_window_to_display_behind(a, d);
        assert_eq!(s.windows_display_order, vec![b, c, a, d]);

        // Slide backward: move `d` (3) behind `b` (0) -> [d, b, c, a].
        s.bring_window_to_display_behind(d, b);
        assert_eq!(s.windows_display_order, vec![d, b, c, a]);

        // Child canonicalizes to its root window.
        let b_child = s.add_window(id(5), WindowFlags::CHILD_WINDOW);
        s.update_window_parent_and_root_links(b_child, WindowFlags::CHILD_WINDOW, b);
        // [d, b, c, a, b_child]; move `a` behind `b_child` (root `b`).
        s.bring_window_to_display_behind(a, b_child);
        assert_eq!(s.windows_display_order, vec![d, a, b, c, b_child]);

        // Same root -> no-op.
        s.bring_window_to_display_behind(b_child, b);
        assert_eq!(s.windows_display_order, vec![d, a, b, c, b_child]);
    }

    #[test]
    fn update_window_parent_and_root_links_handles_child_popup_modal_tooltip_and_flattened() {
        let mut s = WindowFocusState::new();
        let root = s.add_window(id(1), WindowFlags::NONE);
        let child = s.add_window(id(2), WindowFlags::CHILD_WINDOW);
        let flat = s.add_window(id(3), WindowFlags::CHILD_WINDOW);
        let flat_child = s.add_window(id(4), WindowFlags::CHILD_WINDOW);
        let popup = s.add_window(id(5), WindowFlags::POPUP);
        let modal = s.add_window(id(6), WindowFlags::POPUP | WindowFlags::MODAL);
        let tooltip = s.add_window(id(7), WindowFlags::TOOLTIP | WindowFlags::POPUP);

        s.update_window_parent_and_root_links(child, WindowFlags::CHILD_WINDOW, root);
        s.get_mut(flat).unwrap().nav_flattened = true;
        s.update_window_parent_and_root_links(flat, WindowFlags::CHILD_WINDOW, child);
        s.get_mut(flat_child).unwrap().nav_flattened = true;
        s.update_window_parent_and_root_links(flat_child, WindowFlags::CHILD_WINDOW, flat);
        s.update_window_parent_and_root_links(popup, WindowFlags::POPUP, child);
        s.update_window_parent_and_root_links(
            modal,
            WindowFlags::POPUP | WindowFlags::MODAL,
            child,
        );
        s.update_window_parent_and_root_links(
            tooltip,
            WindowFlags::TOOLTIP | WindowFlags::POPUP,
            root,
        );

        let c = s.get(child).unwrap();
        assert_eq!(c.root_window_idx, root);
        assert_eq!(c.root_window_popup_tree_idx, root);
        assert_eq!(c.root_window_for_title_bar_highlight_idx, root);
        assert_eq!(c.root_window_for_nav_idx, child);

        // Two-level nav-flattened chain terminates at `child`.
        assert_eq!(s.get(flat).unwrap().root_window_for_nav_idx, child);
        assert_eq!(s.get(flat_child).unwrap().root_window_for_nav_idx, child);

        // Popup keeps own RootWindow, inherits popup-tree and title-bar highlight.
        let p = s.get(popup).unwrap();
        assert_eq!(p.root_window_idx, popup);
        assert_eq!(p.root_window_popup_tree_idx, root);
        assert_eq!(p.root_window_for_title_bar_highlight_idx, root);

        // Modal breaks all root inheritance chains.
        let m = s.get(modal).unwrap();
        assert_eq!(m.root_window_idx, modal);
        assert_eq!(m.root_window_popup_tree_idx, modal);
        assert_eq!(m.root_window_for_title_bar_highlight_idx, modal);

        // Tooltip keeps own RootWindow and popup-tree root.
        let t = s.get(tooltip).unwrap();
        assert_eq!(t.root_window_idx, tooltip);
        assert_eq!(t.root_window_popup_tree_idx, tooltip);
        assert_eq!(t.root_window_for_title_bar_highlight_idx, root);
    }

    #[test]
    fn focus_window_switches_focus_clears_active_id_and_updates_orders() {
        let (mut s, a, b, c) = setup_three_roots();
        s.get_mut(a).unwrap().nav_last_ids[0] = id(101);
        s.active_id = id(999);
        s.active_id_window_idx = c;

        let focused = s.focus_window(a, FocusWindowFlags::NONE);
        assert_eq!(focused, a);
        assert_eq!(s.nav_window_idx, a);
        assert_eq!(s.nav_id, id(101));
        assert_eq!(s.nav_focus_scope_id, id(1));
        assert!(s.nav_window_changed);
        assert!(s.nav_mouse_pos_dirty);
        assert_eq!(s.active_id, Id::INVALID);
        assert_eq!(s.active_id_window_idx, WindowIdx::INVALID);
        assert_eq!(s.windows_display_order, vec![b, c, a]);
        assert_eq!(s.windows_focus_order, vec![b, c, a]);
    }

    #[test]
    fn focus_window_respects_no_bring_to_front_on_focus() {
        let mut s = WindowFocusState::new();
        let bg = s.add_window(id(1), WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS);
        let top = s.add_window(id(2), WindowFlags::NONE);

        s.focus_window(bg, FocusWindowFlags::NONE);
        assert_eq!(s.nav_window_idx, bg);
        // Display Z-order stays untouched while focus MRU still updates.
        assert_eq!(s.windows_display_order, vec![bg, top]);
        assert_eq!(s.windows_focus_order, vec![top, bg]);
    }

    #[test]
    fn focus_window_restores_last_active_child_and_falls_back_when_inactive() {
        let mut s = WindowFocusState::new();
        let root = s.add_window(id(1), WindowFlags::NONE);
        let child = s.add_window(id(2), WindowFlags::CHILD_WINDOW);
        let other = s.add_window(id(3), WindowFlags::NONE);
        s.update_window_parent_and_root_links(child, WindowFlags::CHILD_WINDOW, root);

        // Focusing child records it on root.
        assert_eq!(s.focus_window(child, FocusWindowFlags::NONE), child);
        assert_eq!(s.get(root).unwrap().nav_last_child_nav_window_idx, child);
        assert_eq!(s.windows_focus_order.last().copied(), Some(child));

        // Focus moves elsewhere, then returns with RESTORE_FOCUSED_CHILD.
        s.focus_window(other, FocusWindowFlags::NONE);
        assert_eq!(
            s.focus_window(root, FocusWindowFlags::RESTORE_FOCUSED_CHILD),
            child
        );
        assert_eq!(s.nav_window_idx, child);

        // Once child is no longer active, restore falls back to root.
        s.get_mut(child).unwrap().was_active = false;
        assert_eq!(s.nav_restore_last_child_nav_window(root), root);
        assert_eq!(
            s.focus_window(root, FocusWindowFlags::RESTORE_FOCUSED_CHILD),
            root
        );
    }

    #[test]
    fn focus_window_unless_below_modal_blocks_and_allows_correctly() {
        let mut s = WindowFocusState::new();
        let main = s.add_window(id(1), WindowFlags::NONE);
        let modal = s.add_window(id(2), WindowFlags::POPUP | WindowFlags::MODAL);
        let modal_popup = s.add_window(id(3), WindowFlags::POPUP);
        s.get_mut(modal_popup)
            .unwrap()
            .parent_window_in_begin_stack_idx = modal;
        s.open_popup_stack.push(modal);
        s.focus_window(modal, FocusWindowFlags::NONE);

        // Attempting to focus `main` or clearing focus fails under modal.
        assert_eq!(
            s.focus_window(main, FocusWindowFlags::UNLESS_BELOW_MODAL),
            modal
        );
        assert_eq!(
            s.focus_window(WindowIdx::INVALID, FocusWindowFlags::UNLESS_BELOW_MODAL),
            modal
        );
        assert_eq!(s.nav_window_idx, modal);

        // Focusing a window inside the modal's begin stack succeeds.
        assert_eq!(
            s.focus_window(modal_popup, FocusWindowFlags::UNLESS_BELOW_MODAL),
            modal_popup
        );
        assert_eq!(s.nav_window_idx, modal_popup);
    }

    #[test]
    fn focus_window_closes_non_ancestor_popups() {
        let mut s = WindowFocusState::new();
        let main = s.add_window(id(1), WindowFlags::NONE);
        let p1 = s.add_window(id(2), WindowFlags::POPUP);
        let p2 = s.add_window(id(3), WindowFlags::POPUP);
        s.update_window_parent_and_root_links(p1, WindowFlags::POPUP, main);
        s.update_window_parent_and_root_links(p2, WindowFlags::POPUP, p1);
        s.open_popup_stack = vec![p1, p2];

        // Focusing `p1` closes `p2` while keeping `p1`.
        s.focus_window(p1, FocusWindowFlags::NONE);
        assert_eq!(s.open_popup_stack, vec![p1]);

        // Focusing `main` closes `p1`.
        s.focus_window(main, FocusWindowFlags::NONE);
        assert!(s.open_popup_stack.is_empty());

        // Modal acts as a floor even when preceded by another popup.
        let modal = s.add_window(id(4), WindowFlags::POPUP | WindowFlags::MODAL);
        s.open_popup_stack = vec![p1, modal, p2];
        assert_eq!(s.close_popups_over_window(main, false), 1);
        assert_eq!(s.open_popup_stack, vec![p1, modal]);
    }

    #[test]
    fn find_bottom_most_visible_window_within_begin_stack_skips_hidden_and_children() {
        let mut s = WindowFocusState::new();
        let a = s.add_window(id(1), WindowFlags::NONE);
        let a_child = s.add_window(id(2), WindowFlags::CHILD_WINDOW);
        let p1 = s.add_window(id(3), WindowFlags::POPUP);
        let p2 = s.add_window(id(4), WindowFlags::POPUP);
        let unrelated = s.add_window(id(5), WindowFlags::NONE);

        s.update_window_parent_and_root_links(a_child, WindowFlags::CHILD_WINDOW, a);
        s.get_mut(a_child).unwrap().parent_window_in_begin_stack_idx = a;
        s.get_mut(p1).unwrap().parent_window_in_begin_stack_idx = a;
        s.get_mut(p2).unwrap().parent_window_in_begin_stack_idx = p1;

        // Visible root `a` returns itself.
        assert_eq!(s.find_bottom_most_visible_window_within_begin_stack(a), a);

        // Hide `a` -> skips `a_child` (child window) and `unrelated`, returns `p1`.
        s.get_mut(a).unwrap().hidden = true;
        assert_eq!(s.find_bottom_most_visible_window_within_begin_stack(a), p1);

        // Hide `p1` too -> returns `p2`.
        s.get_mut(p1).unwrap().hidden = true;
        assert_eq!(s.find_bottom_most_visible_window_within_begin_stack(a), p2);

        // Unrelated window is never picked.
        assert_ne!(
            s.find_bottom_most_visible_window_within_begin_stack(a),
            unrelated
        );
    }

    #[test]
    fn is_window_above_handles_same_root_and_distinct_roots() {
        let mut s = WindowFocusState::new();
        let a = s.add_window(id(1), WindowFlags::NONE);
        let a_c1 = s.add_window(id(2), WindowFlags::CHILD_WINDOW);
        let a_c2 = s.add_window(id(3), WindowFlags::CHILD_WINDOW);
        let b = s.add_window(id(4), WindowFlags::NONE);

        s.update_window_parent_and_root_links(a_c1, WindowFlags::CHILD_WINDOW, a);
        s.update_window_parent_and_root_links(a_c2, WindowFlags::CHILD_WINDOW, a);
        s.get_mut(a_c1).unwrap().begin_order_within_parent = 0;
        s.get_mut(a_c2).unwrap().begin_order_within_parent = 1;

        // Same root compares `begin_order_within_parent` even if display order differs.
        s.windows_display_order = vec![a, a_c2, a_c1, b];
        assert!(s.is_window_above(a_c2, a_c1));
        assert!(!s.is_window_above(a_c1, a_c2));
        assert!(s.is_window_above(a_c1, a));
        assert!(!s.is_window_above(a, a));

        // Distinct roots scan display order from topmost to bottommost.
        assert!(s.is_window_above(b, a));
        assert!(!s.is_window_above(a, b));
        assert!(s.is_window_above(b, a_c2));
    }

    #[test]
    fn sort_windows_by_display_order_groups_children_after_parent() {
        let mut s = WindowFocusState::new();
        let a = s.add_window(id(1), WindowFlags::NONE);
        let b = s.add_window(id(2), WindowFlags::NONE);
        let a_c1 = s.add_window(id(3), WindowFlags::CHILD_WINDOW);
        let a_c2 = s.add_window(id(4), WindowFlags::CHILD_WINDOW);
        s.get_mut(a).unwrap().child_windows = vec![a_c1, a_c2];

        let mut scratch = Vec::new();
        s.sort_windows_by_display_order(&mut scratch);
        assert_eq!(s.windows_display_order, vec![a, a_c1, a_c2, b]);
        assert!(scratch.is_empty());
    }

    #[test]
    fn calc_window_expected_rect_autofit_tooltip_clamp_and_scrollbar() {
        let style = Style::dark();
        let display_size = Vec2::new(800.0, 600.0);

        // Fixed window ignores collapsed size and returns pos + size_full.
        let mut fixed = WindowFocusEntry::new(WindowIdx(0), id(1), WindowFlags::NONE);
        fixed.pos = Vec2::new(40.0, 50.0);
        fixed.size = Vec2::new(200.0, 20.0);
        fixed.size_full = Vec2::new(200.0, 120.0);
        fixed.collapsed = true;
        assert_eq!(
            calc_window_expected_rect(&fixed, &style, display_size),
            Rect::from_pos_size(Vec2::new(40.0, 50.0), Vec2::new(200.0, 120.0))
        );

        // Always-auto-resize grows from content_size_ideal + padding + decorations.
        let mut auto_win = WindowFocusEntry::new(WindowIdx(1), id(2), WindowFlags::ALWAYS_AUTO_RESIZE);
        auto_win.pos = Vec2::new(10.0, 20.0);
        auto_win.window_padding = Vec2::new(8.0, 8.0);
        auto_win.deco_outer_size_y1 = 20.0;
        auto_win.content_size_ideal = Vec2::new(100.0, 50.0);
        assert_eq!(
            calc_window_expected_rect(&auto_win, &style, display_size),
            Rect::from_pos_size(Vec2::new(10.0, 20.0), Vec2::new(116.0, 86.0))
        );

        // Explicit content size overrides ideal size; auto_fit_only_grows clamps minimum.
        auto_win.content_size_explicit = Vec2::new(40.0, 200.0);
        auto_win.size_full = Vec2::new(150.0, 100.0);
        auto_win.auto_fit_only_grows = true;
        assert_eq!(
            calc_window_expected_rect(&auto_win, &style, display_size),
            Rect::from_pos_size(Vec2::new(10.0, 20.0), Vec2::new(150.0, 236.0))
        );

        // Oversized window clamps to display - 2*safe_area and adds vertical scrollbar width.
        let mut big = WindowFocusEntry::new(WindowIdx(2), id(3), WindowFlags::ALWAYS_AUTO_RESIZE);
        big.content_size_ideal = Vec2::new(300.0, 900.0);
        big.window_padding = Vec2::new(8.0, 8.0);
        let expected_h = (display_size.y - style.display_safe_area_padding.y * 2.0)
            .max(style.window_min_size.y);
        assert_eq!(
            calc_window_expected_rect(&big, &style, display_size).size(),
            Vec2::new(316.0 + style.scrollbar_size, expected_h)
        );

        // Tooltip is never clamped to display size.
        let mut tip = WindowFocusEntry::new(WindowIdx(3), id(4), WindowFlags::TOOLTIP);
        tip.auto_fit_frames_x = 1;
        tip.auto_fit_frames_y = 1;
        tip.window_padding = Vec2::new(4.0, 4.0);
        tip.content_size_ideal = Vec2::new(1200.0, 700.0);
        assert_eq!(
            calc_window_expected_rect(&tip, &style, display_size).size(),
            Vec2::new(1208.0, 708.0)
        );
    }

    #[test]
    fn is_window_focused_handles_root_child_and_popup_hierarchy() {
        let mut s = WindowFocusState::new();
        let root = s.add_window(id(1), WindowFlags::NONE);
        let child = s.add_window(id(2), WindowFlags::CHILD_WINDOW);
        let popup = s.add_window(id(3), WindowFlags::POPUP);
        s.update_window_parent_and_root_links(child, WindowFlags::CHILD_WINDOW, root);
        s.update_window_parent_and_root_links(popup, WindowFlags::POPUP, child);

        s.focus_window(popup, FocusWindowFlags::NONE);
        assert!(s.is_window_focused(popup, FocusedFlags::NONE));
        assert!(!s.is_window_focused(root, FocusedFlags::NONE));
        assert!(s.is_window_focused(root, FocusedFlags::ANY_WINDOW));
        assert!(s.is_window_focused(root, FocusedFlags::CHILD_WINDOWS));
        assert!(!s.is_window_focused(
            root,
            FocusedFlags::CHILD_WINDOWS | FocusedFlags::NO_POPUP_HIERARCHY
        ));
        assert!(s.is_window_focused(child, FocusedFlags::ROOT_AND_CHILD_WINDOWS));

        s.focus_window(root, FocusWindowFlags::NONE);
        assert!(s.is_window_focused(child, FocusedFlags::ROOT_WINDOW));
    }

    #[test]
    fn from_window_preserves_geometry_and_hierarchy_fields() {
        let mut win = Window::new(WindowIdx(4), id(77), "Panel", 0);
        win.pos = Vec2::new(12.0, 34.0);
        win.size_full = Vec2::new(320.0, 240.0);
        win.parent_window_idx = WindowIdx(1);
        win.root_window_idx = WindowIdx(0);
        win.auto_fit_frames_x = 2;
        win.auto_fit_only_grows = true;

        let entry = WindowFocusEntry::from_window(&win);
        assert_eq!(entry.idx, WindowIdx(4));
        assert_eq!(entry.id, id(77));
        assert_eq!(entry.pos, Vec2::new(12.0, 34.0));
        assert_eq!(entry.size_full, Vec2::new(320.0, 240.0));
        assert_eq!(entry.parent_window_idx, WindowIdx(1));
        assert_eq!(entry.root_window_idx, WindowIdx(0));
        assert_eq!(entry.auto_fit_frames_x, 2);
        assert!(entry.auto_fit_only_grows);
    }
}
