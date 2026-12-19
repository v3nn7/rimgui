// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! DockSpace, DockSpaceOverViewport, dock node lookup/assignment helpers, and
//! tab-host merging state machine modeled 1:1 after Dear ImGui's docking branch.
//!
//! All state lives in an explicit [`DockContext`] value with flat arenas
//! indexed by [`DockNodeIdx`] and [`WindowIdx`]: zero global statics, zero
//! `Rc<RefCell<_>>`, zero raw pointers, and zero heap allocations per frame
//! after warmup.

use core::fmt::Write as _;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};
use std::collections::HashMap;

use crate::context::Context;
use crate::define_flags;
use crate::types::{
    ButtonFlags, Col, Cond, Direction, DrawFlags, Id, MouseButton, MouseCursor, Rect, StackFmt,
    StyleVar, Vec2, WindowFlags, WindowIdx, find_rendered_text_end, hash_data, hash_str,
};
use crate::widgets::button_behavior;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default thickness of interactive splitters between sibling dock nodes (px).
pub const DOCK_SPLITTER_THICKNESS: f32 = 4.0;

/// Minimum allowed split ratio when dragging or calling [`dock_builder_split_node`].
pub const DOCK_MIN_SPLIT_RATIO: f32 = 0.05;

/// Maximum allowed split ratio when dragging or calling [`dock_builder_split_node`].
pub const DOCK_MAX_SPLIT_RATIO: f32 = 0.95;

// ---------------------------------------------------------------------------
// DockNodeIdx
// ---------------------------------------------------------------------------

/// Strongly-typed index into [`DockContext::nodes`].
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DockNodeIdx(pub usize);

impl DockNodeIdx {
    pub const INVALID: Self = Self(usize::MAX);

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != usize::MAX
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0
    }
}

impl Default for DockNodeIdx {
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

// ---------------------------------------------------------------------------
// Flags & enums (matching Dear ImGui ImGuiDockNodeFlags* / ImGuiDockNodeState*)
// ---------------------------------------------------------------------------

define_flags! {
    /// Dock node flags matching Dear ImGui's `ImGuiDockNodeFlags_` and
    /// `ImGuiDockNodeFlagsPrivate_`.
    pub struct DockNodeFlags(u32) {
        const NONE = 0;

        // Public flags (ImGuiDockNodeFlags_)
        const KEEP_ALIVE_ONLY = 1 << 0;
        const NO_DOCKING_OVER_CENTRAL_NODE = 1 << 2;
        const PASSTHRU_CENTRAL_NODE = 1 << 3;
        const NO_DOCKING_SPLIT = 1 << 4;
        const NO_RESIZE = 1 << 5;
        const AUTO_HIDE_TAB_BAR = 1 << 6;
        const NO_UNDOCKING = 1 << 7;

        // Internal / private flags (ImGuiDockNodeFlagsPrivate_)
        const DOCK_SPACE = 1 << 10;
        const CENTRAL_NODE = 1 << 11;
        const NO_TAB_BAR = 1 << 12;
        const HIDDEN_TAB_BAR = 1 << 13;
        const NO_WINDOW_MENU_BUTTON = 1 << 14;
        const NO_CLOSE_BUTTON = 1 << 15;
        const NO_RESIZE_X = 1 << 16;
        const NO_RESIZE_Y = 1 << 17;
        const DOCKED_WINDOWS_IN_FOCUS_ROUTE = 1 << 18;
        const NO_DOCKING_SPLIT_OTHER = 1 << 19;
        const NO_DOCKING_OVER_ME = 1 << 20;
        const NO_DOCKING_OVER_OTHER = 1 << 21;
        const NO_DOCKING_OVER_EMPTY = 1 << 22;

        // Composite masks (matching ImGuiDockNodeFlags_*Mask_)
        const NO_DOCKING = Self::NO_DOCKING_OVER_ME.0
            | Self::NO_DOCKING_OVER_OTHER.0
            | Self::NO_DOCKING_OVER_EMPTY.0
            | Self::NO_DOCKING_SPLIT.0
            | Self::NO_DOCKING_SPLIT_OTHER.0;

        const SHARED_FLAGS_INHERIT_MASK = !(Self::NO_RESIZE_X.0 | Self::NO_RESIZE_Y.0);

        const NO_RESIZE_FLAGS_MASK = Self::NO_RESIZE.0
            | Self::NO_RESIZE_X.0
            | Self::NO_RESIZE_Y.0;

        const LOCAL_FLAGS_TRANSFER_MASK = Self::NO_DOCKING_SPLIT.0
            | Self::NO_RESIZE_FLAGS_MASK.0
            | Self::AUTO_HIDE_TAB_BAR.0
            | Self::CENTRAL_NODE.0
            | Self::NO_TAB_BAR.0
            | Self::HIDDEN_TAB_BAR.0
            | Self::NO_WINDOW_MENU_BUTTON.0
            | Self::NO_CLOSE_BUTTON.0;

        const SAVED_FLAGS_MASK = Self::NO_RESIZE_FLAGS_MASK.0
            | Self::DOCK_SPACE.0
            | Self::CENTRAL_NODE.0
            | Self::NO_TAB_BAR.0
            | Self::HIDDEN_TAB_BAR.0
            | Self::NO_WINDOW_MENU_BUTTON.0
            | Self::NO_CLOSE_BUTTON.0
            | Self::AUTO_HIDE_TAB_BAR.0;
    }
}

impl DockNodeFlags {
    /// Returns `true` when this node represents a `dock_space()` root.
    #[inline]
    pub const fn is_dock_space(self) -> bool {
        self.contains(Self::DOCK_SPACE)
    }

    /// Returns `true` when this node is marked as a central node.
    #[inline]
    pub const fn is_central_node(self) -> bool {
        self.contains(Self::CENTRAL_NODE)
    }

    /// Returns `true` when central node passthru is active.
    #[inline]
    pub const fn is_passthru(self) -> bool {
        self.contains(Self::PASSTHRU_CENTRAL_NODE)
    }

    /// Returns `true` when splitting this node is disallowed.
    #[inline]
    pub const fn is_split_disabled(self) -> bool {
        self.intersects(Self::NO_DOCKING_SPLIT)
            || self.intersects(Self::NO_DOCKING_SPLIT_OTHER)
    }

    /// Returns `true` when neither `NO_TAB_BAR` nor `HIDDEN_TAB_BAR` suppresses
    /// the node's tab bar.
    #[inline]
    pub const fn has_visible_tab_bar(self) -> bool {
        !self.intersects(Self::NO_TAB_BAR) && !self.intersects(Self::HIDDEN_TAB_BAR)
    }
}

/// Host visibility state matching Dear ImGui's `ImGuiDockNodeState_`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DockNodeState {
    #[default]
    Unknown = 0,
    HostWindowHiddenBecauseSingleWindow = 1,
    HostWindowHiddenBecauseWindowsAreResizing = 2,
    HostWindowVisible = 3,
}

/// Split axis matching Dear ImGui's `ImGuiAxis`.
#[repr(i8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DockAxis {
    #[default]
    None = -1,
    X = 0,
    Y = 1,
}

/// Window compatibility / override class matching Dear ImGui's `ImGuiWindowClass`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct WindowClass {
    pub class_id: Id,
    pub parent_viewport_id: Id,
    pub viewport_flags_override_set: u32,
    pub viewport_flags_override_clear: u32,
    pub tab_item_flags_override_set: u32,
    pub dock_node_flags_override_set: DockNodeFlags,
    pub docking_always_tab_bar: bool,
    pub docking_allow_unclassed: bool,
}

impl WindowClass {
    /// Constructs a new `WindowClass` keyed by `class_id` allowing unclassed
    /// windows by default (matching Dear ImGui's `ImGuiWindowClass` constructor).
    #[inline]
    pub const fn new(class_id: Id) -> Self {
        Self {
            class_id,
            parent_viewport_id: Id::INVALID,
            viewport_flags_override_set: 0,
            viewport_flags_override_clear: 0,
            tab_item_flags_override_set: 0,
            dock_node_flags_override_set: DockNodeFlags::NONE,
            docking_always_tab_bar: false,
            docking_allow_unclassed: true,
        }
    }

    /// Tests whether a window with `other` class can be docked into a node
    /// owned by `self` (1:1 Dear ImGui `DockNodeIsDropAllowed` class check).
    #[inline]
    pub fn can_dock(&self, other: Option<&WindowClass>) -> bool {
        match other {
            None => self.docking_allow_unclassed || !self.class_id.is_valid(),
            Some(wc) => {
                if !self.class_id.is_valid() {
                    return wc.docking_allow_unclassed || !wc.class_id.is_valid();
                }
                self.class_id == wc.class_id
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tab-Host Merging State Machine
// ---------------------------------------------------------------------------

/// High-level phase of a dock node's tab-host merging state machine.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TabHostPhase {
    /// Node is empty or a split container without a merged tab bar.
    #[default]
    Standalone = 0,
    /// Single docked window with tab bar hidden (`AUTO_HIDE_TAB_BAR` or
    /// `HIDDEN_TAB_BAR`), matching `HostWindowHiddenBecauseSingleWindow`.
    HiddenSingleWindow = 1,
    /// Temporarily hidden while sibling/host resize drag is active.
    HiddenResizing = 2,
    /// Tab host is merged and owns an active tab bar strip covering its windows.
    MergedTabHost = 3,
}

/// Output transition flags from a single tick of [`DockTabHostState::update`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TabHostTransition {
    pub prev_phase: TabHostPhase,
    pub next_phase: TabHostPhase,
    pub phase_changed: bool,
    pub tab_selection_changed: bool,
    pub want_close_tab_id: Id,
}

/// Per-node tab-host merging state machine tracking tab ordering, selection
/// deferral, close requests, and host-window visibility transitions.
///
/// Mirrors Dear ImGui's `DockNodeUpdateTabBar` and `DockNodeUpdateHasCloseButton`
/// logic without raw pointers or per-frame heap allocations after warmup.
#[derive(Clone, Debug, Default)]
pub struct DockTabHostState {
    pub phase: TabHostPhase,
    pub host_window_idx: WindowIdx,
    pub tab_bar_id: Id,
    pub selected_tab_id: Id,
    pub next_selected_tab_id: Id,
    pub want_close_tab_id: Id,
    pub tab_order: Vec<Id>,
    pub want_visible_tab_bar: bool,
    pub merge_count: u32,
    pub last_merge_frame: i32,
    pub tab_bar_rect: Rect,
}

impl DockTabHostState {
    pub fn new(node_id: Id) -> Self {
        let tab_bar_id = hash_data(&node_id.raw().to_le_bytes(), 0x5441_4248);
        Self {
            phase: TabHostPhase::Standalone,
            host_window_idx: WindowIdx::INVALID,
            tab_bar_id,
            selected_tab_id: Id::INVALID,
            next_selected_tab_id: Id::INVALID,
            want_close_tab_id: Id::INVALID,
            tab_order: Vec::new(),
            want_visible_tab_bar: false,
            merge_count: 0,
            last_merge_frame: -1,
            tab_bar_rect: Rect::ZERO,
        }
    }

    /// Queues a tab switch to take effect on the next frame (1:1 Dear ImGui
    /// deferred tab selection so at most one body submits per frame).
    #[inline]
    pub fn request_select_tab(&mut self, tab_id: Id) {
        if tab_id.is_valid() {
            self.next_selected_tab_id = tab_id;
        }
    }

    /// Immediately synchronizes `tab_order` with the current docked window IDs
    /// while preserving existing user order and removing closed/undocked IDs.
    /// Zero heap allocations once `tab_order` has reached steady-state capacity.
    pub fn sync_tabs(&mut self, active_ids: &[Id]) {
        // Remove tabs that are no longer docked in this node.
        self.tab_order.retain(|id| active_ids.contains(id));

        // Append newly docked windows at the end of the tab strip.
        for &id in active_ids {
            if id.is_valid() && !self.tab_order.contains(&id) {
                self.tab_order.push(id);
            }
        }

        // Apply deferred selection if valid and still present.
        if self.next_selected_tab_id.is_valid() {
            if self.tab_order.contains(&self.next_selected_tab_id) {
                self.selected_tab_id = self.next_selected_tab_id;
            }
            self.next_selected_tab_id = Id::INVALID;
        }

        // Ensure a valid selected tab whenever at least one tab exists.
        if !self.selected_tab_id.is_valid() || !self.tab_order.contains(&self.selected_tab_id) {
            self.selected_tab_id = self.tab_order.first().copied().unwrap_or(Id::INVALID);
        }
    }

    /// Advances the tab-host merging state machine for one frame.
    ///
    /// Rules mirror Dear ImGui `DockNodeUpdateTabBar` / `DockNodeUpdateHasCloseButton`:
    /// - Empty leaf node or split node -> [`TabHostPhase::Standalone`].
    /// - Active resize drag suppressing host -> [`TabHostPhase::HiddenResizing`].
    /// - `NO_TAB_BAR` or `HIDDEN_TAB_BAR` with `<= 1` window -> [`TabHostPhase::HiddenSingleWindow`].
    /// - `AUTO_HIDE_TAB_BAR` with `<= 1` window (and `!always_tab_bar`) -> [`TabHostPhase::HiddenSingleWindow`].
    /// - Multiple windows or visible single-window tab bar -> [`TabHostPhase::MergedTabHost`].
    pub fn update(
        &mut self,
        active_window_ids: &[Id],
        merged_flags: DockNodeFlags,
        is_split: bool,
        is_resizing: bool,
        always_tab_bar: bool,
        frame_count: i32,
    ) -> TabHostTransition {
        let prev_phase = self.phase;
        let prev_selected = self.selected_tab_id;
        let want_close = self.want_close_tab_id;
        self.want_close_tab_id = Id::INVALID;

        self.sync_tabs(active_window_ids);
        let win_count = self.tab_order.len();

        let next_phase = if is_split || win_count == 0 {
            self.want_visible_tab_bar = false;
            TabHostPhase::Standalone
        } else if is_resizing {
            self.want_visible_tab_bar = false;
            TabHostPhase::HiddenResizing
        } else if merged_flags.contains(DockNodeFlags::NO_TAB_BAR)
            || (win_count == 1
                && !always_tab_bar
                && (merged_flags.contains(DockNodeFlags::AUTO_HIDE_TAB_BAR)
                    || merged_flags.contains(DockNodeFlags::HIDDEN_TAB_BAR)))
        {
            self.want_visible_tab_bar = false;
            TabHostPhase::HiddenSingleWindow
        } else {
            self.want_visible_tab_bar = true;
            TabHostPhase::MergedTabHost
        };

        if next_phase == TabHostPhase::MergedTabHost && prev_phase != TabHostPhase::MergedTabHost {
            self.merge_count = self.merge_count.saturating_add(1);
            self.last_merge_frame = frame_count;
        }
        self.phase = next_phase;

        TabHostTransition {
            prev_phase,
            next_phase,
            phase_changed: prev_phase != next_phase,
            tab_selection_changed: prev_selected != self.selected_tab_id,
            want_close_tab_id: want_close,
        }
    }

    /// Reorders `tab_id` to `target_index` inside the tab strip (clamped).
    pub fn move_tab(&mut self, tab_id: Id, target_index: usize) -> bool {
        let Some(from) = self.tab_order.iter().position(|&id| id == tab_id) else {
            return false;
        };
        if self.tab_order.len() <= 1 {
            return false;
        }
        let to = target_index.min(self.tab_order.len() - 1);
        if from == to {
            return false;
        }
        let item = self.tab_order.remove(from);
        self.tab_order.insert(to, item);
        true
    }
}

// ---------------------------------------------------------------------------
// DockNode (ImGuiDockNode)
// ---------------------------------------------------------------------------

/// A single node in a binary dock split tree matching Dear ImGui's `ImGuiDockNode`.
#[derive(Clone, Debug)]
pub struct DockNode {
    pub id: Id,
    pub idx: DockNodeIdx,
    pub shared_flags: DockNodeFlags,
    pub local_flags: DockNodeFlags,
    pub local_flags_in_windows: DockNodeFlags,
    pub merged_flags: DockNodeFlags,
    pub state: DockNodeState,

    pub parent_node_idx: DockNodeIdx,
    pub child_node_idx: [DockNodeIdx; 2],
    pub central_node_idx: DockNodeIdx,

    pub windows: Vec<WindowIdx>,
    pub host_window_idx: WindowIdx,
    pub visible_window_idx: WindowIdx,
    pub tab_bar_id: Id,
    pub selected_tab_id: Id,
    pub want_close_tab_id: Id,
    pub tab_host: DockTabHostState,

    pub pos: Vec2,
    pub size: Vec2,
    pub size_ref: Vec2,
    pub split_axis: DockAxis,
    pub split_ratio: f32,

    pub last_frame_alive: i32,
    pub last_frame_active: i32,
    pub last_frame_focused: i32,
    pub last_focused_node_id: Id,

    pub authority_for_pos: u8,
    pub authority_for_size: u8,
    pub authority_for_viewport: u8,

    pub is_visible: bool,
    pub is_focused: bool,
    pub is_bg_drawn_this_frame: bool,
    pub only_node_with_windows: bool,
    pub has_close_button: bool,
    pub has_window_menu_button: bool,
    pub want_close_all: bool,
    pub want_lock_size_once: bool,
    pub want_mouse_move: bool,
    pub want_hidden_tab_bar_update: bool,
    pub want_hidden_tab_bar_toggle: bool,

    pub window_class: Option<WindowClass>,
}

impl DockNode {
    pub fn new(idx: DockNodeIdx, id: Id) -> Self {
        let tab_host = DockTabHostState::new(id);
        let tab_bar_id = tab_host.tab_bar_id;
        Self {
            id,
            idx,
            shared_flags: DockNodeFlags::NONE,
            local_flags: DockNodeFlags::NONE,
            local_flags_in_windows: DockNodeFlags::NONE,
            merged_flags: DockNodeFlags::NONE,
            state: DockNodeState::Unknown,
            parent_node_idx: DockNodeIdx::INVALID,
            child_node_idx: [DockNodeIdx::INVALID, DockNodeIdx::INVALID],
            central_node_idx: DockNodeIdx::INVALID,
            windows: Vec::new(),
            host_window_idx: WindowIdx::INVALID,
            visible_window_idx: WindowIdx::INVALID,
            tab_bar_id,
            selected_tab_id: Id::INVALID,
            want_close_tab_id: Id::INVALID,
            tab_host,
            pos: Vec2::ZERO,
            size: Vec2::ZERO,
            size_ref: Vec2::ZERO,
            split_axis: DockAxis::None,
            split_ratio: 0.5,
            last_frame_alive: -1,
            last_frame_active: -1,
            last_frame_focused: -1,
            last_focused_node_id: Id::INVALID,
            authority_for_pos: 0,
            authority_for_size: 0,
            authority_for_viewport: 0,
            is_visible: true,
            is_focused: false,
            is_bg_drawn_this_frame: false,
            only_node_with_windows: false,
            has_close_button: true,
            has_window_menu_button: true,
            want_close_all: false,
            want_lock_size_once: false,
            want_mouse_move: false,
            want_hidden_tab_bar_update: false,
            want_hidden_tab_bar_toggle: false,
            window_class: None,
        }
    }

    #[inline]
    pub fn rect(&self) -> Rect {
        Rect::from_pos_size(self.pos, self.size)
    }

    #[inline]
    pub fn is_root_node(&self) -> bool {
        !self.parent_node_idx.is_valid()
    }

    #[inline]
    pub fn is_dock_space(&self) -> bool {
        self.merged_flags.contains(DockNodeFlags::DOCK_SPACE)
            || self.local_flags.contains(DockNodeFlags::DOCK_SPACE)
    }

    #[inline]
    pub fn is_floating_node(&self) -> bool {
        !self.is_dock_space() && self.is_root_node()
    }

    #[inline]
    pub fn is_central_node(&self) -> bool {
        self.merged_flags.contains(DockNodeFlags::CENTRAL_NODE)
            || self.local_flags.contains(DockNodeFlags::CENTRAL_NODE)
    }

    #[inline]
    pub fn is_hidden_tab_bar(&self) -> bool {
        self.merged_flags.contains(DockNodeFlags::HIDDEN_TAB_BAR)
    }

    #[inline]
    pub fn is_no_tab_bar(&self) -> bool {
        self.merged_flags.contains(DockNodeFlags::NO_TAB_BAR)
    }

    #[inline]
    pub fn is_split_node(&self) -> bool {
        self.child_node_idx[0].is_valid()
    }

    #[inline]
    pub fn is_leaf_node(&self) -> bool {
        !self.is_split_node()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.windows.is_empty() && !self.is_split_node()
    }

    #[inline]
    pub fn has_visible_tab_bar(&self) -> bool {
        self.tab_host.want_visible_tab_bar && self.merged_flags.has_visible_tab_bar()
    }

    /// Recomputes `merged_flags` from `shared_flags`, `local_flags`, and
    /// `local_flags_in_windows` (matching Dear ImGui `DockNodeUpdateFlagsAndCollapse`).
    #[inline]
    pub fn update_merged_flags(&mut self) {
        self.merged_flags = self.shared_flags | self.local_flags | self.local_flags_in_windows;
        self.has_close_button = !self.merged_flags.contains(DockNodeFlags::NO_CLOSE_BUTTON);
        self.has_window_menu_button =
            !self.merged_flags.contains(DockNodeFlags::NO_WINDOW_MENU_BUTTON);
    }

    /// Sets node position and size, updating `size_ref` when empty or forced.
    #[inline]
    pub fn set_pos_size(&mut self, pos: Vec2, size: Vec2) {
        self.pos = pos.floor();
        self.size = size.max(Vec2::ZERO).floor();
        if self.size_ref == Vec2::ZERO && self.size.x > 0.0 && self.size.y > 0.0 {
            self.size_ref = self.size;
        }
    }

    /// Returns the usable inner content rect below the merged tab bar (if visible).
    #[inline]
    pub fn work_rect(&self, tab_bar_height: f32) -> Rect {
        let mut r = self.rect();
        if self.has_visible_tab_bar() && tab_bar_height > 0.0 {
            r.min.y = (r.min.y + tab_bar_height).min(r.max.y);
        }
        r
    }

    /// Computes the two child rects and the splitter rect for a split node.
    /// Returns `None` if this node is a leaf node.
    pub fn calc_split_rects(&self, splitter_thickness: f32) -> Option<(Rect, Rect, Rect)> {
        if !self.is_split_node() || self.split_axis == DockAxis::None {
            return None;
        }
        let r = self.rect();
        let thick = splitter_thickness.max(0.0);
        let ratio = self
            .split_ratio
            .clamp(DOCK_MIN_SPLIT_RATIO, DOCK_MAX_SPLIT_RATIO);

        match self.split_axis {
            DockAxis::X => {
                let avail = (r.width() - thick).max(0.0);
                let w0 = (avail * ratio).floor();
                let x_split = r.min.x + w0;
                let r0 = Rect::from_coords(r.min.x, r.min.y, x_split, r.max.y);
                let splitter = Rect::from_coords(x_split, r.min.y, x_split + thick, r.max.y);
                let r1 = Rect::from_coords(x_split + thick, r.min.y, r.max.x, r.max.y);
                Some((r0, r1, splitter))
            }
            DockAxis::Y => {
                let avail = (r.height() - thick).max(0.0);
                let h0 = (avail * ratio).floor();
                let y_split = r.min.y + h0;
                let r0 = Rect::from_coords(r.min.x, r.min.y, r.max.x, y_split);
                let splitter = Rect::from_coords(r.min.x, y_split, r.max.x, y_split + thick);
                let r1 = Rect::from_coords(r.min.x, y_split + thick, r.max.x, r.max.y);
                Some((r0, r1, splitter))
            }
            DockAxis::None => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Dock requests (matching ImGuiDockRequest)
// ---------------------------------------------------------------------------

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DockRequestType {
    #[default]
    None = 0,
    Undock = 1,
    Dock = 2,
    Split = 3,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct DockRequest {
    pub request_type: DockRequestType,
    pub window_idx: WindowIdx,
    pub window_id: Id,
    pub dock_target_node_id: Id,
    pub split_dir: Direction,
    pub split_ratio: f32,
}

// ---------------------------------------------------------------------------
// DockContext (ImGuiDockContext)
// ---------------------------------------------------------------------------

/// Owned docking state container (safe Rust equivalent of `ImGuiDockContext`).
///
/// Reuses all internal scratch buffers across frames so steady-state updates
/// perform zero heap allocations.
#[derive(Clone, Debug)]
pub struct DockContext {
    pub nodes: Vec<DockNode>,
    pub nodes_by_id: HashMap<Id, DockNodeIdx>,
    pub window_to_node: HashMap<WindowIdx, DockNodeIdx>,
    pub window_id_to_node: HashMap<Id, DockNodeIdx>,
    pub requests: Vec<DockRequest>,
    pub dock_space_nodes: Vec<DockNodeIdx>,

    // Pending `set_next_window_*` docking overrides (consumed on next bind).
    pub next_window_dock_id: Id,
    pub next_window_dock_cond: Cond,
    pub next_window_class: Option<WindowClass>,

    pub splitter_thickness: f32,
    pub last_frame_updated: i32,

    // Reusable scratch buffers (zero heap allocation after warmup).
    scratch_stack: Vec<DockNodeIdx>,
    scratch_window_ids: Vec<Id>,
    scratch_window_labels: Vec<WindowIdx>,
}

impl Default for DockContext {
    fn default() -> Self {
        Self::new()
    }
}

impl DockContext {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            nodes_by_id: HashMap::new(),
            window_to_node: HashMap::new(),
            window_id_to_node: HashMap::new(),
            requests: Vec::new(),
            dock_space_nodes: Vec::new(),
            next_window_dock_id: Id::INVALID,
            next_window_dock_cond: Cond::NONE,
            next_window_class: None,
            splitter_thickness: DOCK_SPLITTER_THICKNESS,
            last_frame_updated: -1,
            scratch_stack: Vec::new(),
            scratch_window_ids: Vec::new(),
            scratch_window_labels: Vec::new(),
        }
    }

    /// Clears all nodes, mappings, and pending requests while preserving capacity.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.nodes_by_id.clear();
        self.window_to_node.clear();
        self.window_id_to_node.clear();
        self.requests.clear();
        self.dock_space_nodes.clear();
        self.next_window_dock_id = Id::INVALID;
        self.next_window_dock_cond = Cond::NONE;
        self.next_window_class = None;
        self.scratch_stack.clear();
        self.scratch_window_ids.clear();
        self.scratch_window_labels.clear();
    }

    /// Queues a dock request to be processed before layout finishes.
    #[inline]
    pub fn queue_request(&mut self, req: DockRequest) {
        self.requests.push(req);
    }

    /// Drains and executes all queued dock/undock/split requests.
    pub fn process_requests(&mut self) {
        let mut i = 0;
        while i < self.requests.len() {
            let req = self.requests[i];
            i += 1;
            match req.request_type {
                DockRequestType::None => {}
                DockRequestType::Undock => {
                    if req.window_idx.is_valid() {
                        dock_builder_undock_window(self, req.window_idx);
                    }
                }
                DockRequestType::Dock => {
                    if req.dock_target_node_id.is_valid() && req.window_idx.is_valid() {
                        dock_context_assign_window(
                            self,
                            req.window_idx,
                            req.window_id,
                            req.dock_target_node_id,
                        );
                    }
                }
                DockRequestType::Split => {
                    if req.dock_target_node_id.is_valid() && req.split_dir != Direction::None {
                        let ratio = if req.split_ratio > 0.0 {
                            req.split_ratio
                        } else {
                            0.5
                        };
                        if let Some((dir_id, _)) = dock_builder_split_node(
                            self,
                            req.dock_target_node_id,
                            req.split_dir,
                            ratio,
                        ) && req.window_idx.is_valid()
                        {
                            dock_context_assign_window(self, req.window_idx, req.window_id, dir_id);
                        }
                    }
                }
            }
        }
        self.requests.clear();
    }

    /// Looks up a node index by ID.
    #[inline]
    pub fn find_node_idx(&self, node_id: Id) -> DockNodeIdx {
        self.nodes_by_id
            .get(&node_id)
            .copied()
            .unwrap_or(DockNodeIdx::INVALID)
    }

    /// Returns a shared reference to a node by index if valid and in range.
    #[inline]
    pub fn node(&self, idx: DockNodeIdx) -> Option<&DockNode> {
        if idx.is_valid() {
            self.nodes.get(idx.as_usize())
        } else {
            None
        }
    }

    /// Returns a mutable reference to a node by index if valid and in range.
    #[inline]
    pub fn node_mut(&mut self, idx: DockNodeIdx) -> Option<&mut DockNode> {
        if idx.is_valid() {
            self.nodes.get_mut(idx.as_usize())
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Next-window docking setters
// ---------------------------------------------------------------------------

/// Specifies the target dock node for the next window bound via
/// [`apply_next_window_dock_id`] (`ImGui::SetNextWindowDockID`).
#[inline]
pub fn set_next_window_dock_id(dock: &mut DockContext, dock_id: Id, cond: Cond) {
    dock.next_window_dock_id = dock_id;
    dock.next_window_dock_cond = if cond.is_empty() { Cond::ALWAYS } else { cond };
}

/// Specifies a [`WindowClass`] override for the next docked window
/// (`ImGui::SetNextWindowClass`).
#[inline]
pub fn set_next_window_class(dock: &mut DockContext, window_class: Option<WindowClass>) {
    dock.next_window_class = window_class;
}

/// Consumes any pending `next_window_dock_id` and assigns `(window_idx, window_id)`
/// when the condition allows it. Returns the assigned node ID if changed.
pub fn apply_next_window_dock_id(
    dock: &mut DockContext,
    window_idx: WindowIdx,
    window_id: Id,
    window_appearing: bool,
) -> Option<Id> {
    let target_id = dock.next_window_dock_id;
    let cond = dock.next_window_dock_cond;
    dock.next_window_dock_id = Id::INVALID;
    dock.next_window_dock_cond = Cond::NONE;
    let pending_class = dock.next_window_class.take();

    if !target_id.is_valid() {
        return None;
    }

    let already_docked = dock.window_to_node.contains_key(&window_idx);
    let should_apply = cond.contains(Cond::ALWAYS)
        || (cond.contains(Cond::ONCE) && !already_docked)
        || (cond.contains(Cond::FIRST_USE_EVER) && !already_docked)
        || (cond.contains(Cond::APPEARING) && window_appearing);

    if !should_apply {
        return None;
    }

    if let Some(target_idx) = dock.nodes_by_id.get(&target_id).copied()
        && let Some(node_wc) = dock.nodes[target_idx.as_usize()].window_class
        && !node_wc.can_dock(pending_class.as_ref())
    {
        return None;
    }

    if dock_context_assign_window(dock, window_idx, window_id, target_id) {
        Some(target_id)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Dock node lookup & assignment helpers (ImGui::DockBuilder* / DockContext*)
// ---------------------------------------------------------------------------

/// Looks up a [`DockNode`] by its [`Id`] (`ImGui::DockBuilderGetNode`).
#[inline]
pub fn dock_builder_get_node(dock: &DockContext, node_id: Id) -> Option<&DockNode> {
    let idx = dock.find_node_idx(node_id);
    dock.node(idx)
}

/// Looks up a mutable [`DockNode`] by its [`Id`].
#[inline]
pub fn dock_builder_get_node_mut(dock: &mut DockContext, node_id: Id) -> Option<&mut DockNode> {
    let idx = dock.find_node_idx(node_id);
    dock.node_mut(idx)
}

/// Returns the [`DockNodeIdx`] for `node_id`, or [`DockNodeIdx::INVALID`].
#[inline]
pub fn dock_builder_get_node_idx(dock: &DockContext, node_id: Id) -> DockNodeIdx {
    dock.find_node_idx(node_id)
}

/// Returns the central node inside a dockspace node (`ImGui::DockBuilderGetCentralNode`).
pub fn dock_builder_get_central_node(dock: &DockContext, node_id: Id) -> Option<&DockNode> {
    let idx = dock_builder_get_central_node_idx(dock, node_id);
    dock.node(idx)
}

/// Returns the [`DockNodeIdx`] of the central node for `node_id`.
pub fn dock_builder_get_central_node_idx(dock: &DockContext, node_id: Id) -> DockNodeIdx {
    let root_idx = dock.find_node_idx(node_id);
    if !root_idx.is_valid() {
        return DockNodeIdx::INVALID;
    }
    let root = &dock.nodes[root_idx.as_usize()];
    if root.central_node_idx.is_valid() {
        return root.central_node_idx;
    }
    if root.is_central_node() {
        return root_idx;
    }
    DockNodeIdx::INVALID
}

/// Creates or fetches a dock node by `node_id` (`ImGui::DockBuilderAddNode`).
///
/// When `node_id` already exists, its `local_flags` are updated with `flags`
/// (preserving `DOCK_SPACE` if already set).
pub fn dock_builder_add_node(
    dock: &mut DockContext,
    node_id: Id,
    flags: DockNodeFlags,
) -> DockNodeIdx {
    assert!(node_id.is_valid(), "dock_builder_add_node requires a valid Id");
    if let Some(&existing) = dock.nodes_by_id.get(&node_id) {
        let node = &mut dock.nodes[existing.as_usize()];
        let keep_ds = node.local_flags & DockNodeFlags::DOCK_SPACE;
        node.local_flags = flags | keep_ds;
        node.update_merged_flags();
        return existing;
    }

    let idx = DockNodeIdx(dock.nodes.len());
    let mut node = DockNode::new(idx, node_id);
    node.local_flags = flags;
    if flags.contains(DockNodeFlags::DOCK_SPACE) {
        node.local_flags.insert(DockNodeFlags::CENTRAL_NODE);
        node.central_node_idx = idx;
        dock.dock_space_nodes.push(idx);
    }
    node.update_merged_flags();
    dock.nodes.push(node);
    dock.nodes_by_id.insert(node_id, idx);
    idx
}

/// Removes a node's docked window bindings without deleting the node itself
/// (`ImGui::DockBuilderRemoveNodeDockedWindows`).
pub fn dock_builder_remove_node_docked_windows(dock: &mut DockContext, node_id: Id) {
    let root_idx = dock.find_node_idx(node_id);
    if !root_idx.is_valid() {
        return;
    }
    dock.scratch_stack.clear();
    dock.scratch_stack.push(root_idx);
    while let Some(idx) = dock.scratch_stack.pop() {
        let node = &mut dock.nodes[idx.as_usize()];
        for &widx in &node.windows {
            dock.window_to_node.remove(&widx);
        }
        for &wid in &node.tab_host.tab_order {
            dock.window_id_to_node.remove(&wid);
        }
        node.windows.clear();
        node.tab_host.tab_order.clear();
        node.tab_host.selected_tab_id = Id::INVALID;
        node.tab_host.next_selected_tab_id = Id::INVALID;
        node.selected_tab_id = Id::INVALID;
        node.visible_window_idx = WindowIdx::INVALID;
        let c0 = node.child_node_idx[0];
        let c1 = node.child_node_idx[1];
        if c0.is_valid() {
            dock.scratch_stack.push(c0);
        }
        if c1.is_valid() {
            dock.scratch_stack.push(c1);
        }
    }
}

/// Detaches and removes all descendant child nodes under `node_id`
/// (`ImGui::DockBuilderRemoveNodeChildNodes`).
pub fn dock_builder_remove_node_child_nodes(dock: &mut DockContext, node_id: Id) {
    let root_idx = dock.find_node_idx(node_id);
    if !root_idx.is_valid() {
        return;
    }
    let c0 = dock.nodes[root_idx.as_usize()].child_node_idx[0];
    let c1 = dock.nodes[root_idx.as_usize()].child_node_idx[1];
    dock.nodes[root_idx.as_usize()].child_node_idx = [DockNodeIdx::INVALID, DockNodeIdx::INVALID];
    dock.nodes[root_idx.as_usize()].split_axis = DockAxis::None;
    dock.nodes[root_idx.as_usize()].central_node_idx =
        if dock.nodes[root_idx.as_usize()].is_dock_space() {
            dock.nodes[root_idx.as_usize()].local_flags.insert(DockNodeFlags::CENTRAL_NODE);
            root_idx
        } else {
            DockNodeIdx::INVALID
        };
    dock.nodes[root_idx.as_usize()].update_merged_flags();

    dock.scratch_stack.clear();
    if c0.is_valid() {
        dock.scratch_stack.push(c0);
    }
    if c1.is_valid() {
        dock.scratch_stack.push(c1);
    }
    while let Some(idx) = dock.scratch_stack.pop() {
        let (nid, sub0, sub1) = {
            let node = &mut dock.nodes[idx.as_usize()];
            for &widx in &node.windows {
                dock.window_to_node.remove(&widx);
            }
            for &wid in &node.tab_host.tab_order {
                dock.window_id_to_node.remove(&wid);
            }
            node.windows.clear();
            node.tab_host.tab_order.clear();
            node.parent_node_idx = DockNodeIdx::INVALID;
            let s0 = node.child_node_idx[0];
            let s1 = node.child_node_idx[1];
            node.child_node_idx = [DockNodeIdx::INVALID, DockNodeIdx::INVALID];
            node.is_visible = false;
            (node.id, s0, s1)
        };
        dock.nodes_by_id.remove(&nid);
        if sub0.is_valid() {
            dock.scratch_stack.push(sub0);
        }
        if sub1.is_valid() {
            dock.scratch_stack.push(sub1);
        }
    }
}

/// Removes a dock node and all of its children (`ImGui::DockBuilderRemoveNode`).
///
/// Arena slots remain stable so existing [`DockNodeIdx`] handles never shift;
/// removed nodes are unlinked from `nodes_by_id` and `dock_space_nodes`.
pub fn dock_builder_remove_node(dock: &mut DockContext, node_id: Id) {
    let idx = dock.find_node_idx(node_id);
    if !idx.is_valid() {
        return;
    }
    dock_builder_remove_node_child_nodes(dock, node_id);
    dock_builder_remove_node_docked_windows(dock, node_id);

    let parent_idx = dock.nodes[idx.as_usize()].parent_node_idx;
    if parent_idx.is_valid() {
        let parent = &mut dock.nodes[parent_idx.as_usize()];
        for slot in &mut parent.child_node_idx {
            if *slot == idx {
                *slot = DockNodeIdx::INVALID;
            }
        }
        if parent.central_node_idx == idx {
            parent.central_node_idx = DockNodeIdx::INVALID;
        }
    }
    let node = &mut dock.nodes[idx.as_usize()];
    node.parent_node_idx = DockNodeIdx::INVALID;
    node.is_visible = false;
    dock.nodes_by_id.remove(&node_id);
    dock.dock_space_nodes.retain(|&ds| ds != idx);
}

/// Sets a node's position (`ImGui::DockBuilderSetNodePos`).
#[inline]
pub fn dock_builder_set_node_pos(dock: &mut DockContext, node_id: Id, pos: Vec2) {
    if let Some(node) = dock_builder_get_node_mut(dock, node_id) {
        node.pos = pos.floor();
    }
}

/// Sets a node's size (`ImGui::DockBuilderSetNodeSize`).
#[inline]
pub fn dock_builder_set_node_size(dock: &mut DockContext, node_id: Id, size: Vec2) {
    if let Some(node) = dock_builder_get_node_mut(dock, node_id) {
        let clamped = size.max(Vec2::ZERO).floor();
        node.size = clamped;
        node.size_ref = clamped;
    }
}

/// Generates deterministic child node IDs from a parent node ID and slot (`0` or `1`).
#[inline]
fn derive_split_child_id(parent_id: Id, slot: u8) -> Id {
    let mut bytes = [0u8; 5];
    let raw = parent_id.raw().to_le_bytes();
    bytes[0] = raw[0];
    bytes[1] = raw[1];
    bytes[2] = raw[2];
    bytes[3] = raw[3];
    bytes[4] = slot;
    hash_data(&bytes, 0xD0C5_5917)
}

/// Splits `node_id` along `split_dir` (`ImGui::DockBuilderSplitNode`).
///
/// Returns `Some((node_at_dir_id, node_at_opposite_dir_id))` on success, or
/// `None` if `node_id` is missing, already split, or `split_dir == Direction::None`.
/// Existing docked windows in `node_id` are moved into `node_at_opposite_dir_id`,
/// matching Dear ImGui semantics.
pub fn dock_builder_split_node(
    dock: &mut DockContext,
    node_id: Id,
    split_dir: Direction,
    size_ratio_for_node_at_dir: f32,
) -> Option<(Id, Id)> {
    if split_dir == Direction::None {
        return None;
    }
    let parent_idx = dock.find_node_idx(node_id);
    if !parent_idx.is_valid() {
        return None;
    }
    if dock.nodes[parent_idx.as_usize()].is_split_node() {
        return None;
    }

    let ratio = size_ratio_for_node_at_dir.clamp(DOCK_MIN_SPLIT_RATIO, DOCK_MAX_SPLIT_RATIO);
    let (axis, dir_is_first) = match split_dir {
        Direction::Left => (DockAxis::X, true),
        Direction::Right => (DockAxis::X, false),
        Direction::Up => (DockAxis::Y, true),
        Direction::Down => (DockAxis::Y, false),
        Direction::None => return None,
    };

    let child_id_0 = derive_split_child_id(node_id, 0);
    let child_id_1 = derive_split_child_id(node_id, 1);

    let (parent_pos, parent_size, parent_shared, parent_class, was_central, old_windows, old_tabs, old_selected) = {
        let p = &mut dock.nodes[parent_idx.as_usize()];
        let wc = p.is_central_node();
        let old_wins = core::mem::take(&mut p.windows);
        let old_tabs = core::mem::take(&mut p.tab_host.tab_order);
        let old_sel = p.tab_host.selected_tab_id;
        p.tab_host.selected_tab_id = Id::INVALID;
        p.selected_tab_id = Id::INVALID;
        p.visible_window_idx = WindowIdx::INVALID;
        p.local_flags.remove(DockNodeFlags::CENTRAL_NODE);
        p.split_axis = axis;
        p.split_ratio = if dir_is_first { ratio } else { 1.0 - ratio };
        p.update_merged_flags();
        (
            p.pos,
            p.size,
            p.shared_flags & DockNodeFlags::SHARED_FLAGS_INHERIT_MASK,
            p.window_class,
            wc,
            old_wins,
            old_tabs,
            old_sel,
        )
    };

    let c0_idx = DockNodeIdx(dock.nodes.len());
    let mut c0 = DockNode::new(c0_idx, child_id_0);
    c0.parent_node_idx = parent_idx;
    c0.shared_flags = parent_shared;
    c0.window_class = parent_class;
    c0.update_merged_flags();

    let c1_idx = DockNodeIdx(dock.nodes.len() + 1);
    let mut c1 = DockNode::new(c1_idx, child_id_1);
    c1.parent_node_idx = parent_idx;
    c1.shared_flags = parent_shared;
    c1.window_class = parent_class;
    c1.update_merged_flags();

    dock.nodes.push(c0);
    dock.nodes.push(c1);
    dock.nodes_by_id.insert(child_id_0, c0_idx);
    dock.nodes_by_id.insert(child_id_1, c1_idx);

    let (dir_idx, opp_idx) = if dir_is_first {
        (c0_idx, c1_idx)
    } else {
        (c1_idx, c0_idx)
    };

    // Parent points to both children and updates central node to the opposite side.
    {
        let p = &mut dock.nodes[parent_idx.as_usize()];
        p.child_node_idx = [c0_idx, c1_idx];
        if was_central {
            p.central_node_idx = opp_idx;
        }
    }

    // Propagate central node flag to opposite child if parent was central.
    if was_central {
        let opp = &mut dock.nodes[opp_idx.as_usize()];
        opp.local_flags.insert(DockNodeFlags::CENTRAL_NODE);
        opp.update_merged_flags();

        // Update owning dockspace root's central_node_idx cache.
        let mut cursor = parent_idx;
        while cursor.is_valid() {
            let p_next = dock.nodes[cursor.as_usize()].parent_node_idx;
            if dock.nodes[cursor.as_usize()].is_dock_space() {
                dock.nodes[cursor.as_usize()].central_node_idx = opp_idx;
                break;
            }
            cursor = p_next;
        }
    }

    // Move previously docked windows to the opposite child node (Dear ImGui rule).
    {
        let opp = &mut dock.nodes[opp_idx.as_usize()];
        opp.windows = old_windows;
        opp.tab_host.tab_order = old_tabs;
        opp.tab_host.selected_tab_id = old_selected;
        opp.selected_tab_id = old_selected;
        for &widx in &opp.windows {
            dock.window_to_node.insert(widx, opp_idx);
        }
        for &wid in &opp.tab_host.tab_order {
            dock.window_id_to_node.insert(wid, opp_idx);
        }
    }

    // Compute initial child rects from parent rect.
    if let Some((r0, r1, _)) = dock.nodes[parent_idx.as_usize()].calc_split_rects(dock.splitter_thickness) {
        dock.nodes[c0_idx.as_usize()].set_pos_size(r0.min, r0.size());
        dock.nodes[c1_idx.as_usize()].set_pos_size(r1.min, r1.size());
    } else {
        dock.nodes[c0_idx.as_usize()].set_pos_size(parent_pos, parent_size);
        dock.nodes[c1_idx.as_usize()].set_pos_size(parent_pos, parent_size);
    }

    let dir_id = dock.nodes[dir_idx.as_usize()].id;
    let opp_id = dock.nodes[opp_idx.as_usize()].id;
    Some((dir_id, opp_id))
}

/// Recomputes all descendant node positions and sizes top-down from `node_id`
/// (`ImGui::DockBuilderFinish` layout pass). Zero heap allocation after warmup.
pub fn dock_builder_finish(dock: &mut DockContext, node_id: Id) {
    let root_idx = dock.find_node_idx(node_id);
    if !root_idx.is_valid() {
        return;
    }
    let thick = dock.splitter_thickness;
    dock.scratch_stack.clear();
    dock.scratch_stack.push(root_idx);
    while let Some(idx) = dock.scratch_stack.pop() {
        let (c0, c1, rects) = {
            let n = &dock.nodes[idx.as_usize()];
            (n.child_node_idx[0], n.child_node_idx[1], n.calc_split_rects(thick))
        };
        if let Some((r0, r1, _)) = rects {
            if c0.is_valid() {
                dock.nodes[c0.as_usize()].set_pos_size(r0.min, r0.size());
                dock.scratch_stack.push(c0);
            }
            if c1.is_valid() {
                dock.nodes[c1.as_usize()].set_pos_size(r1.min, r1.size());
                dock.scratch_stack.push(c1);
            }
        }
    }
}

/// Assigns a window (by index + ID) to a target dock node, undocking it from
/// any previous node first.
pub fn dock_context_assign_window(
    dock: &mut DockContext,
    window_idx: WindowIdx,
    window_id: Id,
    node_id: Id,
) -> bool {
    let target_idx = dock.find_node_idx(node_id);
    if !target_idx.is_valid() || !window_idx.is_valid() {
        return false;
    }

    // Reject docking directly into a split container node; route to central or first leaf.
    let resolved_idx = resolve_leaf_node_idx(dock, target_idx);
    if !resolved_idx.is_valid() {
        return false;
    }

    // If already docked in the exact same node, ensure tab entry is present.
    if let Some(&prev_idx) = dock.window_to_node.get(&window_idx) {
        if prev_idx == resolved_idx {
            let n = &mut dock.nodes[resolved_idx.as_usize()];
            if !n.windows.contains(&window_idx) {
                n.windows.push(window_idx);
            }
            if window_id.is_valid() && !n.tab_host.tab_order.contains(&window_id) {
                n.tab_host.tab_order.push(window_id);
                dock.window_id_to_node.insert(window_id, resolved_idx);
            }
            return true;
        }
        let _ = dock_builder_undock_window(dock, window_idx);
    }

    let node = &mut dock.nodes[resolved_idx.as_usize()];
    node.windows.push(window_idx);
    if window_id.is_valid() {
        if !node.tab_host.tab_order.contains(&window_id) {
            node.tab_host.tab_order.push(window_id);
        }
        if !node.tab_host.selected_tab_id.is_valid() {
            node.tab_host.selected_tab_id = window_id;
            node.selected_tab_id = window_id;
        }
        dock.window_id_to_node.insert(window_id, resolved_idx);
    }
    if !node.visible_window_idx.is_valid() {
        node.visible_window_idx = window_idx;
    }
    dock.window_to_node.insert(window_idx, resolved_idx);
    true
}

/// Docks a window by name into `node_id` (`ImGui::DockBuilderDockWindow`).
///
/// Looks up the window in `ctx`. If the window already exists in `ctx.windows`,
/// both `window_to_node` and `window_id_to_node` are updated immediately.
pub fn dock_builder_dock_window(
    ctx: &Context,
    dock: &mut DockContext,
    window_name: &str,
    node_id: Id,
) -> bool {
    let window_id = hash_str(window_name.as_bytes(), 0);
    if let Some(widx) = ctx.find_window_by_name(window_name) {
        dock_context_assign_window(dock, widx, window_id, node_id)
    } else {
        // Record pre-creation assignment by ID so it binds when the window appears.
        let target_idx = dock.find_node_idx(node_id);
        if !target_idx.is_valid() {
            return false;
        }
        let resolved_idx = resolve_leaf_node_idx(dock, target_idx);
        if !resolved_idx.is_valid() {
            return false;
        }
        dock.window_id_to_node.insert(window_id, resolved_idx);
        let node = &mut dock.nodes[resolved_idx.as_usize()];
        if !node.tab_host.tab_order.contains(&window_id) {
            node.tab_host.tab_order.push(window_id);
        }
        if !node.tab_host.selected_tab_id.is_valid() {
            node.tab_host.selected_tab_id = window_id;
            node.selected_tab_id = window_id;
        }
        true
    }
}

/// Docks a window by explicit [`WindowIdx`] and [`Id`] into `node_id`.
#[inline]
pub fn dock_builder_dock_window_by_idx(
    _ctx: &Context,
    dock: &mut DockContext,
    window_idx: WindowIdx,
    window_id: Id,
    node_id: Id,
) -> bool {
    dock_context_assign_window(dock, window_idx, window_id, node_id)
}

/// Undocks `window_idx` from its current node unless `NO_UNDOCKING` is set.
/// Returns the node index it was removed from.
pub fn dock_builder_undock_window(
    dock: &mut DockContext,
    window_idx: WindowIdx,
) -> Option<DockNodeIdx> {
    let &node_idx = dock.window_to_node.get(&window_idx)?;
    if !node_idx.is_valid() {
        dock.window_to_node.remove(&window_idx);
        return None;
    }
    if dock.nodes[node_idx.as_usize()]
        .merged_flags
        .contains(DockNodeFlags::NO_UNDOCKING)
    {
        return None;
    }
    dock.window_to_node.remove(&window_idx);
    let node = &mut dock.nodes[node_idx.as_usize()];
    node.windows.retain(|&w| w != window_idx);
    if node.visible_window_idx == window_idx {
        node.visible_window_idx = node.windows.first().copied().unwrap_or(WindowIdx::INVALID);
    }
    // Remove any stale window_id mappings that pointed to this node for an absent window.
    let node_ref_empty = node.windows.is_empty();
    if node_ref_empty {
        for &wid in &node.tab_host.tab_order {
            dock.window_id_to_node.remove(&wid);
        }
        node.tab_host.tab_order.clear();
        node.tab_host.selected_tab_id = Id::INVALID;
        node.tab_host.next_selected_tab_id = Id::INVALID;
        node.selected_tab_id = Id::INVALID;
    }
    Some(node_idx)
}

/// Undocks all windows hosted by `node_idx`.
pub fn dock_context_process_undock_node(dock: &mut DockContext, node_idx: DockNodeIdx) {
    if !node_idx.is_valid() {
        return;
    }
    let id = dock.nodes[node_idx.as_usize()].id;
    dock_builder_remove_node_docked_windows(dock, id);
}

/// Returns the [`DockNode`] currently hosting `window_idx`, if any.
#[inline]
pub fn find_node_for_window(dock: &DockContext, window_idx: WindowIdx) -> Option<&DockNode> {
    let &idx = dock.window_to_node.get(&window_idx)?;
    dock.node(idx)
}

/// Returns the [`DockNode`] currently hosting `window_id`, if any.
#[inline]
pub fn find_node_for_window_id(dock: &DockContext, window_id: Id) -> Option<&DockNode> {
    let &idx = dock.window_id_to_node.get(&window_id)?;
    dock.node(idx)
}

/// Returns `true` if `window_idx` is docked into any valid node.
#[inline]
pub fn is_window_docked(dock: &DockContext, window_idx: WindowIdx) -> bool {
    dock.window_to_node
        .get(&window_idx)
        .is_some_and(|idx| idx.is_valid())
}

/// Returns the ID of the dock node hosting `window_idx`, or [`Id::INVALID`].
#[inline]
pub fn get_window_dock_id(dock: &DockContext, window_idx: WindowIdx) -> Id {
    find_node_for_window(dock, window_idx).map_or(Id::INVALID, |n| n.id)
}

/// Resolves a split node to its central descendant (or first leaf).
fn resolve_leaf_node_idx(dock: &DockContext, start_idx: DockNodeIdx) -> DockNodeIdx {
    let mut idx = start_idx;
    let mut guard = 0usize;
    while idx.is_valid() && dock.nodes[idx.as_usize()].is_split_node() && guard < 128 {
        let central = dock.nodes[idx.as_usize()].central_node_idx;
        if central.is_valid() && !dock.nodes[central.as_usize()].is_split_node() {
            return central;
        }
        let next = dock.nodes[idx.as_usize()].child_node_idx[0];
        if !next.is_valid() {
            break;
        }
        idx = next;
        guard += 1;
    }
    idx
}

// ---------------------------------------------------------------------------
// Tab-host merging & splitter interaction
// ---------------------------------------------------------------------------

/// Runs the tab-host merging state machine across all nodes in the tree rooted
/// at `root_idx`, updating `state`, `tab_host`, `selected_tab_id`, and
/// `visible_window_idx`. Zero heap allocations after warmup.
pub fn dock_context_merge_tab_hosts(
    ctx: &mut Context,
    dock: &mut DockContext,
    root_idx: DockNodeIdx,
) {
    if !root_idx.is_valid() {
        return;
    }
    let frame_count = ctx.frame_count;
    let any_resizing = ctx.active_id.is_valid() && dock.nodes.iter().any(|n| {
        n.is_split_node() && ctx.active_id == splitter_item_id(n.id)
    });

    dock.scratch_stack.clear();
    dock.scratch_stack.push(root_idx);
    while let Some(idx) = dock.scratch_stack.pop() {
        let (is_split, c0, c1, merged_flags, always_tab_bar, host_win) = {
            let n = &mut dock.nodes[idx.as_usize()];
            n.update_merged_flags();
            let always = n
                .window_class
                .is_some_and(|wc| wc.docking_always_tab_bar);
            (
                n.is_split_node(),
                n.child_node_idx[0],
                n.child_node_idx[1],
                n.merged_flags,
                always,
                n.host_window_idx,
            )
        };

        // Gather active window IDs in reusable scratch buffer.
        dock.scratch_window_ids.clear();
        for &widx in &dock.nodes[idx.as_usize()].windows {
            if let Some(win) = ctx.windows.get(widx.as_usize()) {
                dock.scratch_window_ids.push(win.id);
            }
        }

        let transition = dock.nodes[idx.as_usize()].tab_host.update(
            &dock.scratch_window_ids,
            merged_flags,
            is_split,
            any_resizing,
            always_tab_bar,
            frame_count,
        );

        let node = &mut dock.nodes[idx.as_usize()];
        node.tab_host.host_window_idx = host_win;
        node.selected_tab_id = node.tab_host.selected_tab_id;
        node.want_close_tab_id = transition.want_close_tab_id;
        node.state = match node.tab_host.phase {
            TabHostPhase::Standalone => DockNodeState::Unknown,
            TabHostPhase::HiddenSingleWindow => DockNodeState::HostWindowHiddenBecauseSingleWindow,
            TabHostPhase::HiddenResizing => DockNodeState::HostWindowHiddenBecauseWindowsAreResizing,
            TabHostPhase::MergedTabHost => DockNodeState::HostWindowVisible,
        };

        // Resolve visible_window_idx matching selected_tab_id.
        let mut visible = WindowIdx::INVALID;
        for &widx in &node.windows {
            if let Some(win) = ctx.windows.get(widx.as_usize())
                && win.id == node.selected_tab_id
            {
                visible = widx;
                break;
            }
        }
        if !visible.is_valid() {
            visible = node.windows.first().copied().unwrap_or(WindowIdx::INVALID);
        }
        node.visible_window_idx = visible;

        if c0.is_valid() {
            dock.scratch_stack.push(c0);
        }
        if c1.is_valid() {
            dock.scratch_stack.push(c1);
        }
    }
    dock.last_frame_updated = frame_count;
}

/// Applies a leaf node's work rectangle to its visible docked window and marks
/// non-selected tab windows as hidden (matching Dear ImGui's docked host layout).
pub fn dock_node_apply_rect_to_windows(ctx: &mut Context, node: &DockNode, tab_bar_height: f32) {
    if node.is_split_node() {
        return;
    }
    let work = node.work_rect(tab_bar_height);
    for &widx in &node.windows {
        if let Some(win) = ctx.windows.get_mut(widx.as_usize()) {
            let is_selected = !node.visible_window_idx.is_valid() || widx == node.visible_window_idx;
            win.pos = work.min;
            win.size_full = work.size();
            win.size = work.size();
            win.hidden = !is_selected;
        }
    }
}

/// Deterministic item ID for a split node's draggable divider bar.
#[inline]
pub fn splitter_item_id(node_id: Id) -> Id {
    hash_data(&node_id.raw().to_le_bytes(), 0x5350_4C54)
}

/// Hit-tests all split dividers under `root_idx` against `mouse_pos`.
pub fn dock_node_hit_test_splitter(
    dock: &DockContext,
    root_idx: DockNodeIdx,
    mouse_pos: Vec2,
) -> Option<(DockNodeIdx, Rect)> {
    if !root_idx.is_valid() {
        return None;
    }
    let thick = dock.splitter_thickness;
    // Manual iterative DFS using a small stack slice fallback so `&self` stays immutable.
    let mut stack = [DockNodeIdx::INVALID; 64];
    let mut sp = 0usize;
    stack[sp] = root_idx;
    sp += 1;

    while sp > 0 {
        sp -= 1;
        let idx = stack[sp];
        let node = &dock.nodes[idx.as_usize()];
        if node.merged_flags.intersects(DockNodeFlags::NO_RESIZE_FLAGS_MASK) {
            continue;
        }
        if let Some((_, _, splitter_rect)) = node.calc_split_rects(thick) {
            if splitter_rect.contains(mouse_pos) {
                return Some((idx, splitter_rect));
            }
            for &child in &node.child_node_idx {
                if child.is_valid() && sp < stack.len() {
                    stack[sp] = child;
                    sp += 1;
                }
            }
        }
    }
    None
}

/// Renders and updates all interactive split dividers and merged tab bars
/// under `root_idx` inside the current host window's draw list.
pub fn dock_node_update_splitter_drag(
    ctx: &mut Context,
    dock: &mut DockContext,
    root_idx: DockNodeIdx,
) {
    if !root_idx.is_valid() {
        return;
    }
    let thick = dock.splitter_thickness;
    let dl_idx = ctx.current_window().draw_list_idx;
    let host_idx = ctx.current_window_idx;
    let tab_h = ctx.get_frame_height();
    let fp = ctx.style.frame_padding;
    let rounding = ctx.style.tab_rounding;

    dock.scratch_stack.clear();
    dock.scratch_stack.push(root_idx);
    while let Some(idx) = dock.scratch_stack.pop() {
        let (node_id, axis, split_rects, merged_flags, is_split, c0, c1) = {
            let n = &dock.nodes[idx.as_usize()];
            (
                n.id,
                n.split_axis,
                n.calc_split_rects(thick),
                n.merged_flags,
                n.is_split_node(),
                n.child_node_idx[0],
                n.child_node_idx[1],
            )
        };

        if is_split {
            if let Some((_, _, splitter_rect)) = split_rects {
                let no_resize = merged_flags.intersects(DockNodeFlags::NO_RESIZE_FLAGS_MASK);
                let split_id = splitter_item_id(node_id);
                let hovered = !no_resize
                    && ctx.hovered_window_idx == host_idx
                    && splitter_rect.contains(ctx.io.mouse_pos);
                let mut held = ctx.active_id == split_id;

                if hovered && !ctx.active_id.is_valid() {
                    ctx.mouse_cursor = match axis {
                        DockAxis::X => MouseCursor::ResizeEW,
                        DockAxis::Y => MouseCursor::ResizeNS,
                        DockAxis::None => MouseCursor::Arrow,
                    };
                    if ctx.io.mouse_clicked[MouseButton::Left.index()] {
                        ctx.set_active_id(split_id, host_idx);
                        held = true;
                    }
                }

                if held {
                    ctx.keep_alive_id(split_id);
                    if ctx.io.mouse_down[MouseButton::Left.index()] {
                        let parent_rect = dock.nodes[idx.as_usize()].rect();
                        let new_ratio = match axis {
                            DockAxis::X => {
                                let avail = (parent_rect.width() - thick).max(1.0);
                                (ctx.io.mouse_pos.x - parent_rect.min.x) / avail
                            }
                            DockAxis::Y => {
                                let avail = (parent_rect.height() - thick).max(1.0);
                                (ctx.io.mouse_pos.y - parent_rect.min.y) / avail
                            }
                            DockAxis::None => 0.5,
                        };
                        dock.nodes[idx.as_usize()].split_ratio =
                            new_ratio.clamp(DOCK_MIN_SPLIT_RATIO, DOCK_MAX_SPLIT_RATIO);
                        ctx.mouse_cursor = match axis {
                            DockAxis::X => MouseCursor::ResizeEW,
                            DockAxis::Y => MouseCursor::ResizeNS,
                            DockAxis::None => MouseCursor::Arrow,
                        };
                    } else {
                        ctx.clear_active_id();
                        held = false;
                    }
                }

                let sep_col = ctx.get_color_u32(if held {
                    Col::SeparatorActive
                } else if hovered {
                    Col::SeparatorHovered
                } else {
                    Col::Separator
                });
                ctx.draw_lists[dl_idx].add_rect_filled(
                    splitter_rect.min,
                    splitter_rect.max,
                    sep_col,
                );
            }

            if c0.is_valid() {
                dock.scratch_stack.push(c0);
            }
            if c1.is_valid() {
                dock.scratch_stack.push(c1);
            }
        } else {
            // Leaf node: draw merged tab bar strip if visible and sync child rects.
            let node_rect = dock.nodes[idx.as_usize()].rect();
            let has_tab_bar = dock.nodes[idx.as_usize()].has_visible_tab_bar();
            let passthru = merged_flags.is_passthru()
                && dock.nodes[idx.as_usize()].is_central_node()
                && dock.nodes[idx.as_usize()].windows.is_empty();

            if !passthru && !node_rect.is_empty() {
                let bg_col = ctx.get_color_u32(Col::WindowBg);
                ctx.draw_lists[dl_idx].add_rect_filled(node_rect.min, node_rect.max, bg_col);
                let border_col = ctx.get_color_u32(Col::Border);
                ctx.draw_lists[dl_idx].add_rect_ex(
                    node_rect.min,
                    node_rect.max,
                    border_col,
                    0.0,
                    DrawFlags::ROUND_CORNERS_NONE,
                    1.0,
                );
            }

            if has_tab_bar && !node_rect.is_empty() {
                let bar_rect = Rect::from_pos_size(node_rect.min, Vec2::new(node_rect.width(), tab_h));
                dock.nodes[idx.as_usize()].tab_host.tab_bar_rect = bar_rect;
                let line_col = ctx.get_color_u32(Col::TabSelected);
                ctx.draw_lists[dl_idx].add_line(
                    Vec2::new(bar_rect.min.x, bar_rect.max.y),
                    Vec2::new(bar_rect.max.x, bar_rect.max.y),
                    line_col,
                    2.0,
                );

                // Collect window indices into reusable buffer to satisfy borrows.
                dock.scratch_window_labels.clear();
                dock.scratch_window_labels
                    .extend_from_slice(&dock.nodes[idx.as_usize()].windows);

                let mut curr_x = bar_rect.min.x;
                let selected_id = dock.nodes[idx.as_usize()].tab_host.selected_tab_id;
                let text_col = ctx.get_color_u32(Col::Text);
                let overline_col = ctx.get_color_u32(Col::TabSelectedOverline);

                for &widx in &dock.scratch_window_labels {
                    let Some(win) = ctx.windows.get(widx.as_usize()) else {
                        continue;
                    };
                    let tab_id = win.id;
                    let visible_name = find_rendered_text_end(&win.name);
                    let label_sz = ctx.fonts.calc_text_size(visible_name);
                    let tab_w = (label_sz.x + fp.x * 2.5).max(40.0);
                    let bb = Rect::from_pos_size(
                        Vec2::new(curr_x, bar_rect.min.y),
                        Vec2::new(tab_w, tab_h),
                    );
                    curr_x += tab_w + 2.0;

                    if bb.min.x >= bar_rect.max.x {
                        break;
                    }

                    let (pressed, hovered, _) =
                        button_behavior(ctx, bb, tab_id, ButtonFlags::PRESSED_ON_CLICK);
                    if pressed {
                        dock.nodes[idx.as_usize()]
                            .tab_host
                            .request_select_tab(tab_id);
                    }

                    let is_selected = tab_id == selected_id;
                    let bg = ctx.get_color_u32(if is_selected {
                        Col::TabSelected
                    } else if hovered {
                        Col::TabHovered
                    } else {
                        Col::Tab
                    });
                    ctx.draw_lists[dl_idx].add_rect_filled_ex(
                        bb.min,
                        bb.max,
                        bg,
                        rounding,
                        DrawFlags::ROUND_CORNERS_TOP,
                    );
                    if is_selected {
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
                    let label_slice = ctx.windows[widx.as_usize()].name.as_str();
                    let visible_slice = find_rendered_text_end(label_slice);
                    ctx.draw_lists[dl_idx].add_text_with_atlas(
                        &ctx.fonts,
                        text_pos,
                        text_col,
                        visible_slice,
                    );
                }
            }

            dock_node_apply_rect_to_windows(ctx, &dock.nodes[idx.as_usize()], tab_h);
        }
    }
}

// ---------------------------------------------------------------------------
// Public entry points: dock_space / dock_space_over_viewport
// ---------------------------------------------------------------------------

/// Creates a dock space covering the remaining content region of the current
/// window with default flags (`ImGui::DockSpace`).
#[inline]
pub fn dock_space(ctx: &mut Context, dock: &mut DockContext, id: Id) -> Id {
    dock_space_ex(ctx, dock, id, Vec2::ZERO, DockNodeFlags::NONE, None)
}

/// Creates or updates a dock space node inside the current window
/// (`ImGui::DockSpace`).
///
/// - When `flags` contains [`DockNodeFlags::KEEP_ALIVE_ONLY`], the node is kept
///   alive without emitting geometry, advancing the cursor, or modifying bounds.
/// - Components of `size_arg` `<= 0.0` expand to fill `get_content_region_avail()`.
/// - Returns `id` (or [`Id::INVALID`] if `id` itself is invalid).
pub fn dock_space_ex(
    ctx: &mut Context,
    dock: &mut DockContext,
    id: Id,
    size_arg: Vec2,
    flags: DockNodeFlags,
    window_class: Option<&WindowClass>,
) -> Id {
    if !id.is_valid() {
        return Id::INVALID;
    }

    let host_idx = ctx.current_window_idx;
    let frame_count = ctx.frame_count;

    // Ensure root dockspace node exists.
    let keep_alive_only = flags.contains(DockNodeFlags::KEEP_ALIVE_ONLY);
    if keep_alive_only {
        let existing = dock.find_node_idx(id);
        let node_idx = if existing.is_valid() {
            existing
        } else {
            dock_builder_add_node(dock, id, flags | DockNodeFlags::DOCK_SPACE)
        };
        dock.nodes[node_idx.as_usize()].last_frame_alive = frame_count;
        return id;
    }

    let node_idx = dock_builder_add_node(dock, id, flags | DockNodeFlags::DOCK_SPACE);
    {
        let node = &mut dock.nodes[node_idx.as_usize()];
        if node.is_split_node() {
            node.local_flags.remove(DockNodeFlags::CENTRAL_NODE);
        } else if node.is_dock_space() {
            node.local_flags.insert(DockNodeFlags::CENTRAL_NODE);
            node.central_node_idx = node_idx;
        }
        node.last_frame_alive = frame_count;
        node.host_window_idx = host_idx;
        node.window_class = window_class.copied();
        node.shared_flags =
            (flags & DockNodeFlags::SHARED_FLAGS_INHERIT_MASK) & !DockNodeFlags::KEEP_ALIVE_ONLY;
        node.update_merged_flags();
    }

    // Drain any queued dock/undock/split requests before sizing & merging.
    if !dock.requests.is_empty() {
        dock.process_requests();
    }

    let avail = ctx.get_content_region_avail();
    let size = Vec2::new(
        if size_arg.x <= 0.0 {
            avail.x.max(1.0)
        } else {
            size_arg.x
        },
        if size_arg.y <= 0.0 {
            avail.y.max(1.0)
        } else {
            size_arg.y
        },
    );
    let pos = ctx.current_window().dc.cursor_pos;
    let bb = Rect::from_pos_size(pos, size);

    ctx.item_size(size, 0.0);
    let _visible = ctx.item_add(bb, id);

    // Update root node bounds & propagate split layout down the tree.
    {
        let node = &mut dock.nodes[node_idx.as_usize()];
        node.last_frame_active = frame_count;
        node.set_pos_size(bb.min, bb.size());
        node.is_visible = true;
    }
    dock_builder_finish(dock, id);

    // Run tab-host merging state machine across the dockspace tree.
    dock_context_merge_tab_hosts(ctx, dock, node_idx);

    // Draw splitters / merged tab bars and handle interactive divider dragging.
    dock_node_update_splitter_drag(ctx, dock, node_idx);

    // Re-apply computed layout once more if a splitter drag changed a ratio.
    dock_builder_finish(dock, id);

    id
}

/// Creates a borderless dock space covering the full main display viewport
/// (`ImGui::DockSpaceOverViewport`).
#[inline]
pub fn dock_space_over_viewport(ctx: &mut Context, dock: &mut DockContext) -> Id {
    let vp = Rect::from_pos_size(Vec2::ZERO, ctx.io.display_size);
    dock_space_over_viewport_ex(ctx, dock, Id::INVALID, vp, DockNodeFlags::NONE, None)
}

/// Creates a borderless dock space covering `viewport_rect`
/// (`ImGui::DockSpaceOverViewport`).
///
/// Formats the host window name into a fixed-capacity [`StackFmt`] buffer so
/// steady-state calls perform zero heap allocations.
pub fn dock_space_over_viewport_ex(
    ctx: &mut Context,
    dock: &mut DockContext,
    dockspace_id: Id,
    viewport_rect: Rect,
    flags: DockNodeFlags,
    window_class: Option<&WindowClass>,
) -> Id {
    let effective_rect = if viewport_rect.is_empty() {
        Rect::from_pos_size(Vec2::ZERO, ctx.io.display_size)
    } else {
        viewport_rect
    };

    let mut label = StackFmt::<48>::new();
    let _ = write!(&mut label, "DockSpaceViewport_{:08X}", dockspace_id.raw());

    let effective_id = if dockspace_id.is_valid() {
        dockspace_id
    } else {
        hash_str(label.as_str().as_bytes(), 0)
    };

    let mut host_flags = WindowFlags::NO_TITLE_BAR
        | WindowFlags::NO_COLLAPSE
        | WindowFlags::NO_RESIZE
        | WindowFlags::NO_MOVE
        | WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS
        | WindowFlags::NO_NAV_FOCUS
        | WindowFlags::NO_SCROLLBAR
        | WindowFlags::NO_SCROLL_WITH_MOUSE
        | WindowFlags::NO_SAVED_SETTINGS;

    if flags.contains(DockNodeFlags::PASSTHRU_CENTRAL_NODE) {
        host_flags.insert(WindowFlags::NO_BACKGROUND);
    }

    ctx.set_next_window_pos(effective_rect.min, Cond::ALWAYS);
    ctx.set_next_window_size(effective_rect.size(), Cond::ALWAYS);
    ctx.push_style_var_float(StyleVar::WindowRounding, 0.0);
    ctx.push_style_var_float(StyleVar::WindowBorderSize, 0.0);
    ctx.push_style_var_vec2(StyleVar::WindowPadding, Vec2::ZERO);

    let open = ctx.begin_ex(label.as_str(), None, host_flags);
    ctx.pop_style_var(3);

    if open {
        dock_space_ex(ctx, dock, effective_id, Vec2::ZERO, flags, window_class);
    }
    ctx.end();

    effective_id
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        ctx
    }

    #[test]
    fn dock_space_creates_root_node_and_fills_window() {
        let mut ctx = make_ctx();
        let mut dock = DockContext::new();
        let ds_id = hash_str(b"MainDockSpace", 0);

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 20.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(600.0, 400.0), Cond::ALWAYS);
        assert!(ctx.begin_ex("DockHost", None, WindowFlags::NO_TITLE_BAR));
        let returned = dock_space(&mut ctx, &mut dock, ds_id);
        assert_eq!(returned, ds_id);
        ctx.end();
        ctx.end_frame();

        let node = dock_builder_get_node(&dock, ds_id).expect("dockspace node exists");
        assert!(node.is_dock_space());
        assert!(node.is_root_node());
        assert!(node.is_central_node());
        assert!(node.size.x > 500.0 && node.size.y > 300.0);
        assert_eq!(node.last_frame_alive, ctx.frame_count);
        assert_eq!(node.last_frame_active, ctx.frame_count);
    }

    #[test]
    fn dock_space_keep_alive_only_preserves_node_without_layout() {
        let mut ctx = make_ctx();
        let mut dock = DockContext::new();
        let ds_id = Id(0xABCD_1234);

        ctx.new_frame();
        ctx.begin("Host");
        let ret = dock_space_ex(
            &mut ctx,
            &mut dock,
            ds_id,
            Vec2::new(300.0, 200.0),
            DockNodeFlags::KEEP_ALIVE_ONLY,
            None,
        );
        ctx.end();
        ctx.end_frame();

        assert_eq!(ret, ds_id);
        let node = dock_builder_get_node(&dock, ds_id).unwrap();
        assert_eq!(node.last_frame_alive, ctx.frame_count);
        assert_eq!(node.last_frame_active, -1);
        assert_eq!(node.size, Vec2::ZERO);
    }

    #[test]
    fn dock_space_over_viewport_covers_display_and_sets_passthru() {
        let mut ctx = make_ctx();
        let mut dock = DockContext::new();

        ctx.new_frame();
        let ds_id = dock_space_over_viewport_ex(
            &mut ctx,
            &mut dock,
            Id::INVALID,
            Rect::ZERO,
            DockNodeFlags::PASSTHRU_CENTRAL_NODE,
            None,
        );
        ctx.render();

        assert!(ds_id.is_valid());
        let node = dock_builder_get_node(&dock, ds_id).expect("viewport dockspace created");
        assert_eq!(node.pos, Vec2::ZERO);
        assert_eq!(node.size, Vec2::new(1280.0, 720.0));
        assert!(node.merged_flags.is_passthru());

        let host_win = &ctx.windows[node.host_window_idx.as_usize()];
        assert!(host_win.flags.contains(WindowFlags::NO_BACKGROUND));
        assert!(host_win.flags.contains(WindowFlags::NO_TITLE_BAR));
    }

    #[test]
    fn split_node_moves_existing_windows_to_opposite_child_and_computes_rects() {
        let mut ctx = make_ctx();
        let mut dock = DockContext::new();
        let root_id = Id(100);
        let root_idx = dock_builder_add_node(&mut dock, root_id, DockNodeFlags::DOCK_SPACE);
        dock_builder_set_node_pos(&mut dock, root_id, Vec2::ZERO);
        dock_builder_set_node_size(&mut dock, root_id, Vec2::new(1000.0, 600.0));

        // Create a dummy window in ctx so we have a real WindowIdx.
        ctx.new_frame();
        ctx.begin("CenterWin");
        ctx.end();
        ctx.end_frame();
        let center_widx = ctx.find_window_by_name("CenterWin").unwrap();
        assert!(dock_builder_dock_window(&ctx, &mut dock, "CenterWin", root_id));

        let (left_id, right_id) =
            dock_builder_split_node(&mut dock, root_id, Direction::Left, 0.25)
                .expect("split succeeded");

        dock_builder_finish(&mut dock, root_id);

        // Existing window must have migrated to the opposite (right) node.
        assert_eq!(get_window_dock_id(&dock, center_widx), right_id);
        assert!(is_window_docked(&dock, center_widx));

        let left = dock_builder_get_node(&dock, left_id).unwrap();
        let right = dock_builder_get_node(&dock, right_id).unwrap();
        assert!(left.rect().width() > 200.0 && left.rect().width() < 260.0);
        assert!(right.rect().width() > 700.0);
        assert_eq!(
            dock_builder_get_central_node_idx(&dock, root_id),
            dock_builder_get_node_idx(&dock, right_id)
        );
        assert!(dock.nodes[root_idx.as_usize()].is_split_node());

        // Splitting an already-split node returns None.
        assert!(dock_builder_split_node(&mut dock, root_id, Direction::Down, 0.5).is_none());
    }

    #[test]
    fn tab_host_state_machine_transitions_and_deferred_selection() {
        let mut th = DockTabHostState::new(Id(7));
        let a = Id(1);
        let b = Id(2);

        // Empty -> Standalone
        let t0 = th.update(&[], DockNodeFlags::NONE, false, false, false, 1);
        assert_eq!(t0.next_phase, TabHostPhase::Standalone);
        assert!(!th.want_visible_tab_bar);

        // Single window with AUTO_HIDE_TAB_BAR -> HiddenSingleWindow
        let t1 = th.update(
            &[a],
            DockNodeFlags::AUTO_HIDE_TAB_BAR,
            false,
            false,
            false,
            2,
        );
        assert_eq!(t1.next_phase, TabHostPhase::HiddenSingleWindow);
        assert!(!th.want_visible_tab_bar);

        // Two windows -> MergedTabHost (auto-hide no longer hides tab bar)
        let t2 = th.update(
            &[a, b],
            DockNodeFlags::AUTO_HIDE_TAB_BAR,
            false,
            false,
            false,
            3,
        );
        assert!(t2.phase_changed);
        assert_eq!(t2.next_phase, TabHostPhase::MergedTabHost);
        assert!(th.want_visible_tab_bar);
        assert_eq!(th.merge_count, 1);
        assert_eq!(th.selected_tab_id, a);

        // Request switch to b -> applied on next update tick.
        th.request_select_tab(b);
        assert_eq!(th.selected_tab_id, a);
        let t3 = th.update(
            &[a, b],
            DockNodeFlags::AUTO_HIDE_TAB_BAR,
            false,
            false,
            false,
            4,
        );
        assert!(t3.tab_selection_changed);
        assert_eq!(th.selected_tab_id, b);

        // Resizing temporarily hides host.
        let t4 = th.update(
            &[a, b],
            DockNodeFlags::AUTO_HIDE_TAB_BAR,
            false,
            true,
            false,
            5,
        );
        assert_eq!(t4.next_phase, TabHostPhase::HiddenResizing);

        // Reorder tabs cleanly.
        assert!(th.move_tab(b, 0));
        assert_eq!(th.tab_order, vec![b, a]);

        // Removing b returns single window to HiddenSingleWindow.
        let t5 = th.update(
            &[a],
            DockNodeFlags::AUTO_HIDE_TAB_BAR,
            false,
            false,
            false,
            6,
        );
        assert_eq!(t5.next_phase, TabHostPhase::HiddenSingleWindow);
        assert_eq!(th.selected_tab_id, a);
    }

    #[test]
    fn no_undocking_flag_blocks_undock_and_class_filter_works() {
        let mut ctx = make_ctx();
        let mut dock = DockContext::new();
        let ds_id = Id(55);
        dock_builder_add_node(&mut dock, ds_id, DockNodeFlags::NO_UNDOCKING);

        ctx.new_frame();
        ctx.begin("LockedWin");
        ctx.end();
        ctx.end_frame();
        let widx = ctx.find_window_by_name("LockedWin").unwrap();

        assert!(dock_builder_dock_window(&ctx, &mut dock, "LockedWin", ds_id));
        assert!(dock_builder_undock_window(&mut dock, widx).is_none());
        assert!(is_window_docked(&dock, widx));

        // WindowClass matching rules.
        let cls_a = WindowClass::new(Id(10));
        let cls_b = WindowClass::new(Id(20));
        assert!(cls_a.can_dock(Some(&cls_a)));
        assert!(!cls_a.can_dock(Some(&cls_b)));
        assert!(cls_a.can_dock(None));
    }

    #[test]
    fn next_window_dock_id_respects_cond_flags() {
        let mut dock = DockContext::new();
        let n1 = Id(1001);
        let n2 = Id(1002);
        dock_builder_add_node(&mut dock, n1, DockNodeFlags::NONE);
        dock_builder_add_node(&mut dock, n2, DockNodeFlags::NONE);

        set_next_window_dock_id(&mut dock, n1, Cond::FIRST_USE_EVER);
        assert_eq!(
            apply_next_window_dock_id(&mut dock, WindowIdx(0), Id(10), true),
            Some(n1)
        );

        // FIRST_USE_EVER does not move an already-docked window.
        set_next_window_dock_id(&mut dock, n2, Cond::FIRST_USE_EVER);
        assert_eq!(
            apply_next_window_dock_id(&mut dock, WindowIdx(0), Id(10), false),
            None
        );
        assert_eq!(get_window_dock_id(&dock, WindowIdx(0)), n1);

        // ALWAYS moves the window to n2.
        set_next_window_dock_id(&mut dock, n2, Cond::ALWAYS);
        assert_eq!(
            apply_next_window_dock_id(&mut dock, WindowIdx(0), Id(10), false),
            Some(n2)
        );
        assert_eq!(get_window_dock_id(&dock, WindowIdx(0)), n2);
    }

    #[test]
    fn splitter_hit_test_and_drag_request_processing() {
        let mut dock = DockContext::new();
        let root_id = Id(200);
        let root_idx = dock_builder_add_node(&mut dock, root_id, DockNodeFlags::DOCK_SPACE);
        dock_builder_set_node_pos(&mut dock, root_id, Vec2::ZERO);
        dock_builder_set_node_size(&mut dock, root_id, Vec2::new(400.0, 200.0));

        dock.queue_request(DockRequest {
            request_type: DockRequestType::Split,
            window_idx: WindowIdx(3),
            window_id: Id(30),
            dock_target_node_id: root_id,
            split_dir: Direction::Left,
            split_ratio: 0.5,
        });
        dock.process_requests();

        assert!(dock.requests.is_empty());
        assert!(dock.nodes[root_idx.as_usize()].is_split_node());
        assert!(is_window_docked(&dock, WindowIdx(3)));

        let (_, _, splitter) = dock.nodes[root_idx.as_usize()]
            .calc_split_rects(dock.splitter_thickness)
            .unwrap();
        let hit = dock_node_hit_test_splitter(&dock, root_idx, splitter.center());
        assert_eq!(hit.map(|(i, _)| i), Some(root_idx));
        assert!(dock_node_hit_test_splitter(&dock, root_idx, Vec2::new(10.0, 10.0)).is_none());
    }

    #[test]
    fn remove_node_cleans_children_and_bindings() {
        let mut dock = DockContext::new();
        let root_id = Id(300);
        dock_builder_add_node(&mut dock, root_id, DockNodeFlags::DOCK_SPACE);
        dock_builder_set_node_size(&mut dock, root_id, Vec2::new(500.0, 400.0));
        let (a, b) = dock_builder_split_node(&mut dock, root_id, Direction::Right, 0.4).unwrap();
        dock_context_assign_window(&mut dock, WindowIdx(1), Id(11), a);
        dock_context_assign_window(&mut dock, WindowIdx(2), Id(22), b);

        dock_builder_remove_node(&mut dock, root_id);
        assert!(dock_builder_get_node(&dock, root_id).is_none());
        assert!(dock_builder_get_node(&dock, a).is_none());
        assert!(dock_builder_get_node(&dock, b).is_none());
        assert!(!is_window_docked(&dock, WindowIdx(1)));
        assert!(!is_window_docked(&dock, WindowIdx(2)));
        assert!(dock.dock_space_nodes.is_empty());
    }
}
