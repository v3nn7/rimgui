// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui docking node tree, flags, split-rect computation, and arena.
//!
//! Pure safe Rust 1:1 port of Dear ImGui's `ImGuiDockNode`,
//! `ImGuiDockNodeFlags_`, `ImGuiDockNodeState`, split-axis/ratio layout math,
//! and tree operations. All nodes live inside a flat [`DockNodeTree`] arena
//! indexed by [`DockNodeIdx`] with slot reuse (no raw pointers, no
//! `Rc<RefCell<_>>`, and zero steady-state heap allocations in layout/query
//! hot loops after warmup).

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};
use std::collections::HashMap;

use crate::define_flags;
use crate::types::{Direction, Id, Rect, Vec2, WindowIdx, hash_data};

// ---------------------------------------------------------------------------
// DockNodeIdx - stable arena handle (mirrors WindowIdx)
// ---------------------------------------------------------------------------

/// Stable index handle into a [`DockNodeTree`] arena.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DockNodeIdx(pub usize);

impl DockNodeIdx {
    /// Sentinel value representing "no dock node" (mirrors `NULL` in Dear ImGui).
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
// DockNodeFlags (ImGuiDockNodeFlags_ & ImGuiDockNodeFlagsPrivate_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Docking node flags matching Dear ImGui's `ImGuiDockNodeFlags_` and
    /// `ImGuiDockNodeFlagsPrivate_`.
    pub struct DockNodeFlags(u32) {
        const NONE = 0;

        /// Don't display the dockspace node but keep it alive.
        const KEEP_ALIVE_ONLY = 1 << 0;
        /// Disable docking inside the central node (node can still be split).
        const NO_DOCKING_OVER_CENTRAL_NODE = 1 << 2;
        /// Enable passthrough dockspace (transparent background on central node).
        const PASSTHRU_CENTRAL_NODE = 1 << 3;
        /// Disable splitting this node into two child nodes.
        const NO_DOCKING_SPLIT = 1 << 4;
        /// Disable resizing of this node using the splitter/separator.
        const NO_RESIZE = 1 << 5;
        /// Tab bar will automatically hide when only one window is docked.
        const AUTO_HIDE_TAB_BAR = 1 << 6;
        /// Disable undocking this node or its windows.
        const NO_UNDOCKING = 1 << 7;

        // Private / internal flags (ImGuiDockNodeFlagsPrivate_)
        /// Node is a root dockspace created via `DockSpace()`.
        const DOCK_SPACE = 1 << 10;
        /// Central node inside a dockspace (stays alive when empty).
        const CENTRAL_NODE = 1 << 11;
        /// Disable tab bar completely (no tab bar area reserved).
        const NO_TAB_BAR = 1 << 12;
        /// Tab bar is hidden (can be toggled open with triangle button).
        const HIDDEN_TAB_BAR = 1 << 13;
        /// Disable window list menu button in the tab bar.
        const NO_WINDOW_MENU_BUTTON = 1 << 14;
        /// Disable close button in the tab bar.
        const NO_CLOSE_BUTTON = 1 << 15;
        /// Disable resizing along the X axis.
        const NO_RESIZE_X = 1 << 16;
        /// Disable resizing along the Y axis.
        const NO_RESIZE_Y = 1 << 17;
        /// Docked windows are included in parent focus routing.
        const DOCKED_WINDOWS_IN_FOCUS_ROUTE = 1 << 18;
        /// Disable splitting other nodes when docking into this node.
        const NO_DOCKING_SPLIT_OTHER = 1 << 19;
        /// Disable other windows from docking over this node.
        const NO_DOCKING_OVER_ME = 1 << 20;
        /// Disable this node/window from docking over other nodes.
        const NO_DOCKING_OVER_OTHER = 1 << 21;
        /// Disable docking over empty dock nodes.
        const NO_DOCKING_OVER_EMPTY = 1 << 22;

        // Combined masks matching Dear ImGui internals
        const NO_RESIZE_FLAGS_MASK = Self::NO_RESIZE.0
            | Self::NO_RESIZE_X.0
            | Self::NO_RESIZE_Y.0;

        const NO_DOCKING = Self::NO_DOCKING_OVER_ME.0
            | Self::NO_DOCKING_OVER_OTHER.0
            | Self::NO_DOCKING_OVER_EMPTY.0
            | Self::NO_DOCKING_SPLIT.0
            | Self::NO_DOCKING_SPLIT_OTHER.0;

        const SHARED_FLAGS_INHERIT_MASK = u32::MAX;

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
            | Self::NO_CLOSE_BUTTON.0;
    }
}

// ---------------------------------------------------------------------------
// Enums matching Dear ImGui internals
// ---------------------------------------------------------------------------

/// Visibility state of a dock node's host window (`ImGuiDockNodeState`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DockNodeState {
    #[default]
    Unknown = 0,
    HostWindowHiddenBecauseSingleWindow = 1,
    HostWindowHiddenBecauseWindowsAreResizing = 2,
    HostWindowVisible = 3,
}

/// Authority controlling node/window geometry (`ImGuiDataAuthority_`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DockDataAuthority {
    #[default]
    Auto = 0,
    DockNode = 1,
    Window = 2,
}

/// Split axis matching Dear ImGui's `ImGuiAxis`.
#[repr(i8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DockAxis {
    #[default]
    None = -1,
    /// Horizontal split: child 0 on the left, child 1 on the right.
    X = 0,
    /// Vertical split: child 0 on the top, child 1 on the bottom.
    Y = 1,
}

impl DockAxis {
    /// Converts a split [`Direction`] into `(axis, child_slot)` where
    /// `child_slot` is `0` for `Left`/`Up` and `1` for `Right`/`Down`.
    /// Returns `None` for [`Direction::None`].
    #[inline]
    pub const fn from_direction(dir: Direction) -> Option<(Self, usize)> {
        match dir {
            Direction::Left => Some((Self::X, 0)),
            Direction::Right => Some((Self::X, 1)),
            Direction::Up => Some((Self::Y, 0)),
            Direction::Down => Some((Self::Y, 1)),
            Direction::None => None,
        }
    }

    /// Returns the perpendicular axis (`X <-> Y`), or `None` for `None`.
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Self::X => Self::Y,
            Self::Y => Self::X,
            Self::None => Self::None,
        }
    }

    /// Extracts the vector component along this axis (`0.0` for `None`).
    #[inline]
    pub const fn get_vec2(self, v: Vec2) -> f32 {
        match self {
            Self::X => v.x,
            Self::Y => v.y,
            Self::None => 0.0,
        }
    }

    /// Writes the vector component along this axis (no-op for `None`).
    #[inline]
    pub fn set_vec2(self, v: &mut Vec2, val: f32) {
        match self {
            Self::X => v.x = val,
            Self::Y => v.y = val,
            Self::None => {}
        }
    }

    /// Returns the extent of `rect` along this axis (`0.0` for `None`).
    #[inline]
    pub fn rect_size(self, rect: Rect) -> f32 {
        match self {
            Self::X => rect.width(),
            Self::Y => rect.height(),
            Self::None => 0.0,
        }
    }

    /// Converts this axis to a `usize` index (`0` for X, `1` for Y).
    #[inline]
    pub const fn as_index(self) -> Option<usize> {
        match self {
            Self::X => Some(0),
            Self::Y => Some(1),
            Self::None => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Split axis / ratio rect computation
// ---------------------------------------------------------------------------

/// Default splitter thickness in pixels matching Dear ImGui's typical
/// `DockingSeparatorSize`.
pub const DEFAULT_SPLITTER_SIZE: f32 = 2.0;

/// Result of computing a two-way split inside a parent rectangle.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SplitLayout {
    /// Rectangles assigned to child 0 (left/top) and child 1 (right/bottom).
    pub child_rects: [Rect; 2],
    /// Rectangle occupied by the splitter separator bar between the children.
    pub splitter_rect: Rect,
}

/// Sanitizes a split ratio into `[0.0, 1.0]`, mapping non-finite values to `0.5`.
#[inline]
pub fn sanitize_split_ratio(ratio: f32) -> f32 {
    if ratio.is_finite() {
        ratio.clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// Computes a split ratio from two child extents along the split axis.
/// Returns `0.5` if the total is zero or non-finite.
#[inline]
pub fn calc_split_ratio(size_0: f32, size_1: f32) -> f32 {
    let s0 = if size_0.is_finite() {
        size_0.max(0.0)
    } else {
        0.0
    };
    let s1 = if size_1.is_finite() {
        size_1.max(0.0)
    } else {
        0.0
    };
    let total = s0 + s1;
    if total > 0.0 && total.is_finite() {
        (s0 / total).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// Computes child rectangles and splitter rectangle for a split node without
/// minimum-size constraints.
#[inline]
pub fn compute_split_rects(
    parent_rect: Rect,
    axis: DockAxis,
    ratio: f32,
    splitter_size: f32,
) -> SplitLayout {
    compute_split_rects_ex(
        parent_rect,
        axis,
        ratio,
        splitter_size,
        Vec2::ZERO,
        Vec2::ZERO,
    )
}

/// Computes child rectangles and splitter rectangle for a split node with
/// minimum-size constraints (`ImGui::DockNodeTreeUpdatePosSize` behavior).
pub fn compute_split_rects_ex(
    parent_rect: Rect,
    axis: DockAxis,
    ratio: f32,
    splitter_size: f32,
    min_size_0: Vec2,
    min_size_1: Vec2,
) -> SplitLayout {
    compute_split_rects_with_fixed(
        parent_rect,
        axis,
        None,
        0.0,
        ratio,
        splitter_size,
        min_size_0,
        min_size_1,
    )
}

/// Computes child rectangles and splitter rectangle, optionally keeping one
/// child (`fixed_child = Some(0)` or `Some(1)`) at `fixed_size` along `axis`
/// while the other child absorbs remaining space (matching Dear ImGui's
/// central-node preservation behavior).
#[allow(clippy::too_many_arguments)]
pub fn compute_split_rects_with_fixed(
    parent_rect: Rect,
    axis: DockAxis,
    fixed_child: Option<usize>,
    fixed_size: f32,
    ratio: f32,
    splitter_size: f32,
    min_size_0: Vec2,
    min_size_1: Vec2,
) -> SplitLayout {
    if axis == DockAxis::None {
        return SplitLayout {
            child_rects: [parent_rect, Rect::ZERO],
            splitter_rect: Rect::ZERO,
        };
    }

    let splitter = if splitter_size.is_finite() {
        splitter_size.max(0.0)
    } else {
        0.0
    };
    let parent_extent = axis.rect_size(parent_rect).max(0.0);
    let actual_splitter = splitter.min(parent_extent);
    let avail = (parent_extent - actual_splitter).max(0.0);

    let min0 = axis.get_vec2(min_size_0).max(0.0);
    let min1 = axis.get_vec2(min_size_1).max(0.0);
    let safe_ratio = sanitize_split_ratio(ratio);

    let desired_0 = match fixed_child {
        Some(0) if fixed_size.is_finite() => fixed_size.max(0.0),
        Some(1) if fixed_size.is_finite() => (avail - fixed_size.max(0.0)).max(0.0),
        _ => avail * safe_ratio,
    };

    let size_0 = if min0 + min1 <= avail {
        desired_0.floor().clamp(min0, avail - min1)
    } else if min0 + min1 > 0.0 {
        (avail * (min0 / (min0 + min1))).floor().clamp(0.0, avail)
    } else {
        desired_0.floor().clamp(0.0, avail)
    };
    let size_1 = (avail - size_0).max(0.0);

    match axis {
        DockAxis::X => {
            let x0 = parent_rect.min.x;
            let x1 = x0 + size_0;
            let x2 = x1 + actual_splitter;
            let x3 = x2 + size_1;
            let y0 = parent_rect.min.y;
            let y1 = parent_rect.max.y;
            SplitLayout {
                child_rects: [
                    Rect::from_coords(x0, y0, x1, y1),
                    Rect::from_coords(x2, y0, x3, y1),
                ],
                splitter_rect: Rect::from_coords(x1, y0, x2, y1),
            }
        }
        DockAxis::Y => {
            let x0 = parent_rect.min.x;
            let x1 = parent_rect.max.x;
            let y0 = parent_rect.min.y;
            let y1 = y0 + size_0;
            let y2 = y1 + actual_splitter;
            let y3 = y2 + size_1;
            SplitLayout {
                child_rects: [
                    Rect::from_coords(x0, y0, x1, y1),
                    Rect::from_coords(x0, y2, x1, y3),
                ],
                splitter_rect: Rect::from_coords(x0, y1, x1, y2),
            }
        }
        DockAxis::None => unreachable!(),
    }
}

/// Converts a splitter center position in screen/parent space back into a
/// normalized split ratio in `[0.0, 1.0]` (used while dragging a splitter).
pub fn compute_split_ratio_from_pos(
    parent_rect: Rect,
    axis: DockAxis,
    splitter_center_pos: f32,
    splitter_size: f32,
) -> f32 {
    if axis == DockAxis::None || !splitter_center_pos.is_finite() {
        return 0.5;
    }
    let splitter = if splitter_size.is_finite() {
        splitter_size.max(0.0)
    } else {
        0.0
    };
    let parent_extent = axis.rect_size(parent_rect).max(0.0);
    let actual_splitter = splitter.min(parent_extent);
    let avail = parent_extent - actual_splitter;
    if avail <= 0.0 {
        return 0.5;
    }
    let origin = axis.get_vec2(parent_rect.min);
    let size_0 = splitter_center_pos - actual_splitter * 0.5 - origin;
    (size_0 / avail).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// DockNode (ImGuiDockNode)
// ---------------------------------------------------------------------------

/// A single node in a docking tree (`ImGuiDockNode`).
///
/// A node is either a **split node** (has two valid children in `child_nodes`
/// and `split_axis != DockAxis::None`) or a **leaf node** (holds docked windows
/// in `windows`).
#[derive(Clone, Debug)]
pub struct DockNode {
    pub id: Id,
    /// Flags shared across the entire dockspace hierarchy.
    pub shared_flags: DockNodeFlags,
    /// Flags specific to this node.
    pub local_flags: DockNodeFlags,
    /// Flags requested by windows currently docked inside this node.
    pub local_flags_in_windows: DockNodeFlags,
    /// Effective flags: `shared_flags | local_flags | local_flags_in_windows`.
    pub merged_flags: DockNodeFlags,

    pub state: DockNodeState,
    pub parent_node: DockNodeIdx,
    pub child_nodes: [DockNodeIdx; 2],

    /// Windows docked inside this leaf node, in tab order.
    pub windows: Vec<WindowIdx>,
    pub host_window: WindowIdx,
    pub visible_window: WindowIdx,

    /// Central node index (only meaningful on the root node of a dockspace).
    pub central_node: DockNodeIdx,
    /// Sole node containing windows, if `count_node_with_windows == 1` (root only).
    pub only_node_with_windows: DockNodeIdx,
    /// Number of nodes containing at least one docked window (root only).
    pub count_node_with_windows: i32,

    pub last_frame_alive: i32,
    pub last_frame_active: i32,
    pub last_frame_focused: i32,

    /// Current screen-space position of this node.
    pub pos: Vec2,
    /// Current screen-space size of this node.
    pub size: Vec2,
    /// Reference size used to preserve split ratios and sidebar widths on resize.
    pub size_ref: Vec2,
    /// Preferred split ratio for child 0 when child `size_ref`s are uninitialized.
    pub split_ratio: f32,
    /// Axis along which this node splits its two children (`None` for leaf nodes).
    pub split_axis: DockAxis,

    /// Tab bar geometry computed during layout (leaf nodes only).
    pub tab_bar_rect: Rect,
    /// Content geometry excluding tab bar (leaf nodes only).
    pub content_rect: Rect,
    /// Splitter bar geometry computed during layout (split nodes only).
    pub splitter_rect: Rect,

    pub authority_for_pos: DockDataAuthority,
    pub authority_for_size: DockDataAuthority,
    pub authority_for_viewport: DockDataAuthority,

    pub tab_bar_id: Id,
    pub selected_tab_id: Id,
    pub want_close_tab_id: Id,
    pub last_focused_node_id: Id,
    pub last_bg_color: u32,

    pub is_visible: bool,
    pub is_focused: bool,
    pub is_bg_drawn_this_frame: bool,
    pub has_close_button: bool,
    pub has_window_menu_button: bool,
    pub has_central_node_child: bool,
    pub want_close_all: bool,
    pub want_lock_size_once: bool,
    pub want_mouse_move: bool,
    pub want_hidden_tab_bar_update: bool,
    pub want_hidden_tab_bar_toggle: bool,
}

impl Default for DockNode {
    fn default() -> Self {
        Self::new(Id::INVALID)
    }
}

impl DockNode {
    /// Creates an empty, unlinked dock node with the given [`Id`].
    pub fn new(id: Id) -> Self {
        Self {
            id,
            shared_flags: DockNodeFlags::NONE,
            local_flags: DockNodeFlags::NONE,
            local_flags_in_windows: DockNodeFlags::NONE,
            merged_flags: DockNodeFlags::NONE,
            state: DockNodeState::Unknown,
            parent_node: DockNodeIdx::INVALID,
            child_nodes: [DockNodeIdx::INVALID, DockNodeIdx::INVALID],
            windows: Vec::new(),
            host_window: WindowIdx::INVALID,
            visible_window: WindowIdx::INVALID,
            central_node: DockNodeIdx::INVALID,
            only_node_with_windows: DockNodeIdx::INVALID,
            count_node_with_windows: 0,
            last_frame_alive: -1,
            last_frame_active: -1,
            last_frame_focused: -1,
            pos: Vec2::ZERO,
            size: Vec2::ZERO,
            size_ref: Vec2::ZERO,
            split_ratio: 0.5,
            split_axis: DockAxis::None,
            tab_bar_rect: Rect::ZERO,
            content_rect: Rect::ZERO,
            splitter_rect: Rect::ZERO,
            authority_for_pos: DockDataAuthority::Auto,
            authority_for_size: DockDataAuthority::Auto,
            authority_for_viewport: DockDataAuthority::Auto,
            tab_bar_id: Id::INVALID,
            selected_tab_id: Id::INVALID,
            want_close_tab_id: Id::INVALID,
            last_focused_node_id: Id::INVALID,
            last_bg_color: 0,
            is_visible: true,
            is_focused: false,
            is_bg_drawn_this_frame: false,
            has_close_button: true,
            has_window_menu_button: true,
            has_central_node_child: false,
            want_close_all: false,
            want_lock_size_once: false,
            want_mouse_move: false,
            want_hidden_tab_bar_update: false,
            want_hidden_tab_bar_toggle: false,
        }
    }

    /// Resets this node in place for arena slot reuse while preserving
    /// `self.windows` heap capacity.
    fn reset_in_place(&mut self, id: Id) {
        let mut windows = core::mem::take(&mut self.windows);
        windows.clear();
        *self = Self::new(id);
        self.windows = windows;
    }

    #[inline]
    pub const fn is_root_node(&self) -> bool {
        !self.parent_node.is_valid()
    }

    #[inline]
    pub const fn is_dock_space(&self) -> bool {
        self.merged_flags.contains(DockNodeFlags::DOCK_SPACE)
    }

    #[inline]
    pub const fn is_floating_node(&self) -> bool {
        !self.parent_node.is_valid() && !self.is_dock_space()
    }

    #[inline]
    pub const fn is_central_node(&self) -> bool {
        self.merged_flags.contains(DockNodeFlags::CENTRAL_NODE)
    }

    #[inline]
    pub const fn is_hidden_tab_bar(&self) -> bool {
        self.merged_flags.contains(DockNodeFlags::HIDDEN_TAB_BAR)
    }

    #[inline]
    pub const fn is_no_tab_bar(&self) -> bool {
        self.merged_flags.contains(DockNodeFlags::NO_TAB_BAR)
    }

    #[inline]
    pub const fn is_split_node(&self) -> bool {
        self.child_nodes[0].is_valid()
    }

    #[inline]
    pub const fn is_leaf_node(&self) -> bool {
        !self.child_nodes[0].is_valid()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    #[inline]
    pub const fn is_no_resize(&self) -> bool {
        self.merged_flags
            .intersects(DockNodeFlags::NO_RESIZE_FLAGS_MASK)
    }

    #[inline]
    pub const fn is_no_resize_axis(&self, axis: DockAxis) -> bool {
        if self.merged_flags.contains(DockNodeFlags::NO_RESIZE) {
            return true;
        }
        match axis {
            DockAxis::X => self.merged_flags.contains(DockNodeFlags::NO_RESIZE_X),
            DockAxis::Y => self.merged_flags.contains(DockNodeFlags::NO_RESIZE_Y),
            DockAxis::None => false,
        }
    }

    /// Returns the bounding rectangle of this node (`Rect::from_pos_size(pos, size)`).
    #[inline]
    pub fn rect(&self) -> Rect {
        Rect::from_pos_size(self.pos, self.size)
    }

    /// Sets `pos` and `size` from `rect` (clamping negative extents to `0.0`).
    #[inline]
    pub fn set_rect(&mut self, rect: Rect) {
        self.pos = rect.min;
        self.size = rect.size().max(Vec2::ZERO);
    }

    /// Recomputes `merged_flags` from `shared_flags`, `local_flags`, and
    /// `local_flags_in_windows`, updating tab-bar button visibility flags.
    #[inline]
    pub fn update_merged_flags(&mut self) {
        self.merged_flags = self.shared_flags | self.local_flags | self.local_flags_in_windows;
        self.has_close_button = !self.merged_flags.contains(DockNodeFlags::NO_CLOSE_BUTTON);
        self.has_window_menu_button = !self
            .merged_flags
            .contains(DockNodeFlags::NO_WINDOW_MENU_BUTTON);
    }

    /// Updates `local_flags` and immediately refreshes `merged_flags`.
    #[inline]
    pub fn set_local_flags(&mut self, flags: DockNodeFlags) {
        self.local_flags = flags;
        self.update_merged_flags();
    }

    /// Updates `shared_flags` and immediately refreshes `merged_flags`.
    #[inline]
    pub fn set_shared_flags(&mut self, flags: DockNodeFlags) {
        self.shared_flags = flags;
        self.update_merged_flags();
    }

    /// Returns `true` if this leaf node displays a visible tab bar area.
    #[inline]
    pub const fn shows_tab_bar(&self) -> bool {
        !self.is_no_tab_bar() && !self.is_hidden_tab_bar()
    }
}

// ---------------------------------------------------------------------------
// DockNodeTreeError - arena/tree invariant check diagnostics
// ---------------------------------------------------------------------------

/// Error returned by [`DockNodeTree::validate`] when a tree invariant is violated.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DockNodeTreeError {
    IdMapMismatch(Id),
    DeadParentLink(DockNodeIdx),
    DeadChildLink(DockNodeIdx),
    HalfSplitNode(DockNodeIdx),
    SplitAxisMismatch(DockNodeIdx),
    ParentChildMismatch {
        parent: DockNodeIdx,
        child: DockNodeIdx,
    },
    CycleDetected(DockNodeIdx),
    WindowMapMismatch(WindowIdx),
}

// ---------------------------------------------------------------------------
// DockNodeTree - flat arena indexed by DockNodeIdx
// ---------------------------------------------------------------------------

/// Flat arena storing all [`DockNode`]s indexed by [`DockNodeIdx`].
///
/// Freed slots are recycled via an internal free list so steady-state updates,
/// splits, merges, and traversals perform zero heap allocations after warmup.
#[derive(Clone, Debug, Default)]
pub struct DockNodeTree {
    nodes: Vec<DockNode>,
    alive: Vec<bool>,
    free_list: Vec<usize>,
    alive_count: usize,
    nodes_by_id: HashMap<Id, DockNodeIdx>,
    window_to_node: HashMap<WindowIdx, DockNodeIdx>,

    // Reusable scratch buffers for zero-allocation traversals & layout passes
    scratch_stack: Vec<DockNodeIdx>,
    scratch_order: Vec<DockNodeIdx>,
    scratch_min_sizes: Vec<Vec2>,
}

impl DockNodeTree {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a tree with pre-allocated slot capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(capacity),
            alive: Vec::with_capacity(capacity),
            free_list: Vec::new(),
            alive_count: 0,
            nodes_by_id: HashMap::with_capacity(capacity),
            window_to_node: HashMap::with_capacity(capacity),
            scratch_stack: Vec::with_capacity(capacity),
            scratch_order: Vec::with_capacity(capacity),
            scratch_min_sizes: Vec::with_capacity(capacity),
        }
    }

    /// Removes all nodes while keeping arena and scratch buffer capacities.
    pub fn clear(&mut self) {
        for (idx, alive) in self.alive.iter_mut().enumerate() {
            if *alive {
                *alive = false;
                self.nodes[idx].windows.clear();
            }
        }
        self.free_list.clear();
        for idx in (0..self.nodes.len()).rev() {
            self.free_list.push(idx);
        }
        self.alive_count = 0;
        self.nodes_by_id.clear();
        self.window_to_node.clear();
        self.scratch_stack.clear();
        self.scratch_order.clear();
        self.scratch_min_sizes.clear();
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.alive_count
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.alive_count == 0
    }

    #[inline]
    pub fn capacity_slots(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn contains(&self, idx: DockNodeIdx) -> bool {
        idx.is_valid() && self.alive.get(idx.0).copied().unwrap_or(false)
    }

    #[inline]
    pub fn get(&self, idx: DockNodeIdx) -> Option<&DockNode> {
        if self.contains(idx) {
            Some(&self.nodes[idx.0])
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self, idx: DockNodeIdx) -> Option<&mut DockNode> {
        if self.contains(idx) {
            Some(&mut self.nodes[idx.0])
        } else {
            None
        }
    }

    #[inline]
    pub fn get_by_id(&self, id: Id) -> Option<DockNodeIdx> {
        if !id.is_valid() {
            return None;
        }
        self.nodes_by_id.get(&id).copied()
    }

    #[inline]
    pub fn get_node_by_id(&self, id: Id) -> Option<&DockNode> {
        self.get_by_id(id).and_then(|idx| self.get(idx))
    }

    #[inline]
    pub fn get_node_by_id_mut(&mut self, id: Id) -> Option<&mut DockNode> {
        self.get_by_id(id).and_then(|idx| self.get_mut(idx))
    }

    /// Safely borrows two distinct alive nodes mutably at the same time.
    pub fn get_pair_mut(
        &mut self,
        a: DockNodeIdx,
        b: DockNodeIdx,
    ) -> Option<(&mut DockNode, &mut DockNode)> {
        if a == b || !self.contains(a) || !self.contains(b) {
            return None;
        }
        if a.0 < b.0 {
            let (left, right) = self.nodes.split_at_mut(b.0);
            Some((&mut left[a.0], &mut right[0]))
        } else {
            let (left, right) = self.nodes.split_at_mut(a.0);
            Some((&mut right[0], &mut left[b.0]))
        }
    }

    /// Iterates over all alive `(DockNodeIdx, &DockNode)` entries in slot order.
    pub fn iter(&self) -> impl Iterator<Item = (DockNodeIdx, &DockNode)> {
        self.nodes
            .iter()
            .enumerate()
            .zip(self.alive.iter())
            .filter_map(|((i, node), &is_alive)| {
                if is_alive {
                    Some((DockNodeIdx(i), node))
                } else {
                    None
                }
            })
    }

    /// Generates a collision-free node [`Id`] derived from `base_id` and `salt`
    /// using CRC32 (`hash_data`), matching `ImGui::DockContextGenNodeID`.
    pub fn generate_node_id(&self, base_id: Id, salt: u32) -> Id {
        let mut s = salt;
        loop {
            let mut bytes = [0u8; 8];
            bytes[..4].copy_from_slice(&base_id.raw().to_le_bytes());
            bytes[4..].copy_from_slice(&s.to_le_bytes());
            let candidate = hash_data(&bytes, 0xD0C5_0001);
            if candidate.is_valid() && !self.nodes_by_id.contains_key(&candidate) {
                return candidate;
            }
            s = s.wrapping_add(1);
        }
    }

    fn alloc_slot(&mut self, id: Id) -> DockNodeIdx {
        let slot = if let Some(reused) = self.free_list.pop() {
            self.nodes[reused].reset_in_place(id);
            self.alive[reused] = true;
            reused
        } else {
            let new_slot = self.nodes.len();
            self.nodes.push(DockNode::new(id));
            self.alive.push(true);
            new_slot
        };
        self.alive_count += 1;
        let idx = DockNodeIdx(slot);
        self.nodes_by_id.insert(id, idx);
        idx
    }

    fn free_slot(&mut self, idx: DockNodeIdx) {
        if !self.contains(idx) {
            return;
        }
        let id = self.nodes[idx.0].id;
        let mut windows = core::mem::take(&mut self.nodes[idx.0].windows);
        for &win in &windows {
            if self.window_to_node.get(&win).copied() == Some(idx) {
                self.window_to_node.remove(&win);
            }
        }
        windows.clear();
        self.nodes[idx.0] = DockNode::new(Id::INVALID);
        self.nodes[idx.0].windows = windows;
        self.alive[idx.0] = false;
        self.alive_count -= 1;
        self.nodes_by_id.remove(&id);
        self.free_list.push(idx.0);
    }

    /// Adds a dock node with `id`, or returns the existing node if `id` is
    /// already registered (`ImGui::DockBuilderAddNode`). If `id` is
    /// [`Id::INVALID`], a unique ID is generated.
    pub fn add_node(&mut self, id: Id) -> DockNodeIdx {
        self.add_node_ex(id, DockNodeFlags::NONE)
    }

    /// Adds a dock node with `id` and initial `local_flags`
    /// (`ImGui::DockBuilderAddNode` with flags).
    pub fn add_node_ex(&mut self, id: Id, flags: DockNodeFlags) -> DockNodeIdx {
        if id.is_valid()
            && let Some(&existing) = self.nodes_by_id.get(&id)
        {
            return existing;
        }
        let final_id = if id.is_valid() {
            id
        } else {
            self.generate_node_id(Id(0x0001_0000), self.nodes.len() as u32)
        };
        let idx = self.alloc_slot(final_id);
        if !flags.is_empty() {
            let node = &mut self.nodes[idx.0];
            node.local_flags = flags;
            if flags.contains(DockNodeFlags::DOCK_SPACE) {
                let local_only = DockNodeFlags::DOCK_SPACE
                    | DockNodeFlags::CENTRAL_NODE
                    | DockNodeFlags::NO_TAB_BAR
                    | DockNodeFlags::HIDDEN_TAB_BAR
                    | DockNodeFlags::NO_WINDOW_MENU_BUTTON
                    | DockNodeFlags::NO_CLOSE_BUTTON;
                node.shared_flags = flags & !local_only;
            }
            node.update_merged_flags();
        }
        idx
    }

    /// Removes a single node from the arena and clears its link from its parent
    /// (if any). Use [`Self::remove_node_recursive`] to delete an entire subtree.
    pub fn remove_node(&mut self, idx: DockNodeIdx) -> bool {
        if !self.contains(idx) {
            return false;
        }
        let parent = self.nodes[idx.0].parent_node;
        if self.contains(parent) {
            for slot in &mut self.nodes[parent.0].child_nodes {
                if *slot == idx {
                    *slot = DockNodeIdx::INVALID;
                }
            }
        }
        self.free_slot(idx);
        true
    }

    /// Recursively removes `idx` and all of its descendants iteratively
    /// (zero heap allocations after warmup). Returns the number of nodes removed.
    pub fn remove_node_recursive(&mut self, idx: DockNodeIdx) -> usize {
        if !self.contains(idx) {
            return 0;
        }
        let parent = self.nodes[idx.0].parent_node;
        if self.contains(parent) {
            for slot in &mut self.nodes[parent.0].child_nodes {
                if *slot == idx {
                    *slot = DockNodeIdx::INVALID;
                }
            }
        }

        self.scratch_stack.clear();
        self.scratch_stack.push(idx);
        let mut removed = 0;
        while let Some(cur) = self.scratch_stack.pop() {
            if !self.contains(cur) {
                continue;
            }
            let c0 = self.nodes[cur.0].child_nodes[0];
            let c1 = self.nodes[cur.0].child_nodes[1];
            if c0.is_valid() {
                self.scratch_stack.push(c0);
            }
            if c1.is_valid() {
                self.scratch_stack.push(c1);
            }
            self.free_slot(cur);
            removed += 1;
        }
        removed
    }

    /// Returns the root node of the hierarchy containing `idx` (cycle-safe).
    pub fn root_node(&self, idx: DockNodeIdx) -> DockNodeIdx {
        if !self.contains(idx) {
            return DockNodeIdx::INVALID;
        }
        let mut cur = idx;
        let max_steps = self.nodes.len();
        for _ in 0..max_steps {
            let parent = self.nodes[cur.0].parent_node;
            if !self.contains(parent) {
                return cur;
            }
            cur = parent;
        }
        DockNodeIdx::INVALID
    }

    /// Returns the distance from `idx` up to its root node (root has depth `0`).
    pub fn depth(&self, idx: DockNodeIdx) -> Option<usize> {
        if !self.contains(idx) {
            return None;
        }
        let mut cur = idx;
        let max_steps = self.nodes.len();
        for d in 0..max_steps {
            let parent = self.nodes[cur.0].parent_node;
            if !self.contains(parent) {
                return Some(d);
            }
            cur = parent;
        }
        None
    }

    /// Returns `true` if `ancestor` is strictly above `descendant` in the tree.
    pub fn is_ancestor(&self, ancestor: DockNodeIdx, descendant: DockNodeIdx) -> bool {
        if !self.contains(ancestor) || !self.contains(descendant) || ancestor == descendant {
            return false;
        }
        let mut cur = self.nodes[descendant.0].parent_node;
        let max_steps = self.nodes.len();
        for _ in 0..max_steps {
            if !self.contains(cur) {
                return false;
            }
            if cur == ancestor {
                return true;
            }
            cur = self.nodes[cur.0].parent_node;
        }
        false
    }

    /// Splits a leaf node into two child nodes along `split_dir`
    /// (`ImGui::DockBuilderSplitNode`).
    ///
    /// Returns `Some((node_at_dir, node_at_opposite_dir))` on success, or
    /// `None` if `split_dir == Direction::None` or `node_idx` is invalid or
    /// already split.
    pub fn split_node(
        &mut self,
        node_idx: DockNodeIdx,
        split_dir: Direction,
        size_ratio_for_node_at_dir: f32,
    ) -> Option<(DockNodeIdx, DockNodeIdx)> {
        self.split_node_ex(
            node_idx,
            split_dir,
            size_ratio_for_node_at_dir,
            DEFAULT_SPLITTER_SIZE,
        )
    }

    /// Splits a leaf node with an explicit `splitter_size`.
    ///
    /// Mirrors Dear ImGui's behavior: existing docked windows, tab selection,
    /// `CENTRAL_NODE`, and transferable local flags move to
    /// `node_at_opposite_dir`, while `node_at_dir` starts empty.
    pub fn split_node_ex(
        &mut self,
        node_idx: DockNodeIdx,
        split_dir: Direction,
        size_ratio_for_node_at_dir: f32,
        splitter_size: f32,
    ) -> Option<(DockNodeIdx, DockNodeIdx)> {
        let (axis, dir_slot) = DockAxis::from_direction(split_dir)?;
        if !self.contains(node_idx) || self.nodes[node_idx.0].is_split_node() {
            return None;
        }
        let opp_slot = 1 - dir_slot;
        let ratio_at_dir = sanitize_split_ratio(size_ratio_for_node_at_dir);
        let ratio_0 = if dir_slot == 0 {
            ratio_at_dir
        } else {
            1.0 - ratio_at_dir
        };

        let parent_id = self.nodes[node_idx.0].id;
        let child_0_id = self.generate_node_id(parent_id, (axis as u32) * 16 + 1);
        let child_1_id = self.generate_node_id(parent_id, (axis as u32) * 16 + 2);
        let child_0 = self.alloc_slot(child_0_id);
        let child_1 = self.alloc_slot(child_1_id);
        let children = [child_0, child_1];
        let node_at_dir = children[dir_slot];
        let node_at_opp = children[opp_slot];

        // Extract state to transfer from parent to opposite child.
        let (
            parent_rect,
            parent_size_ref,
            parent_shared_flags,
            transfer_flags,
            in_win_flags,
            moved_windows,
            moved_visible_win,
            moved_selected_tab,
            moved_tab_bar_id,
            was_central,
        ) = {
            let p = &mut self.nodes[node_idx.0];
            let transfer = p.local_flags & DockNodeFlags::LOCAL_FLAGS_TRANSFER_MASK;
            let was_central = p.local_flags.contains(DockNodeFlags::CENTRAL_NODE)
                || p.merged_flags.contains(DockNodeFlags::CENTRAL_NODE);
            p.local_flags.remove(DockNodeFlags::CENTRAL_NODE);
            p.local_flags.remove(DockNodeFlags::NO_TAB_BAR);
            p.local_flags.remove(DockNodeFlags::HIDDEN_TAB_BAR);
            p.local_flags.remove(DockNodeFlags::NO_WINDOW_MENU_BUTTON);
            p.local_flags.remove(DockNodeFlags::NO_CLOSE_BUTTON);
            let in_win = p.local_flags_in_windows;
            p.local_flags_in_windows = DockNodeFlags::NONE;
            let windows = core::mem::take(&mut p.windows);
            let visible_win = core::mem::replace(&mut p.visible_window, WindowIdx::INVALID);
            let sel_tab = core::mem::replace(&mut p.selected_tab_id, Id::INVALID);
            let tab_bar_id = core::mem::replace(&mut p.tab_bar_id, Id::INVALID);
            let rect = p.rect();
            let size_ref = p.size_ref;
            let shared = p.shared_flags;
            p.split_axis = axis;
            p.split_ratio = ratio_0;
            p.child_nodes = children;
            p.has_central_node_child = was_central;
            p.tab_bar_rect = Rect::ZERO;
            p.content_rect = Rect::ZERO;
            p.update_merged_flags();
            (
                rect,
                size_ref,
                shared,
                transfer,
                in_win,
                windows,
                visible_win,
                sel_tab,
                tab_bar_id,
                was_central,
            )
        };

        let layout = compute_split_rects(parent_rect, axis, ratio_0, splitter_size);
        self.nodes[node_idx.0].splitter_rect = layout.splitter_rect;

        // Compute initial child size_refs when parent already had a valid size_ref.
        let mut child_size_refs = [Vec2::ZERO, Vec2::ZERO];
        if parent_size_ref.x > 0.0 || parent_size_ref.y > 0.0 {
            let ref_layout = compute_split_rects(
                Rect::from_pos_size(Vec2::ZERO, parent_size_ref),
                axis,
                ratio_0,
                splitter_size,
            );
            child_size_refs[0] = ref_layout.child_rects[0].size();
            child_size_refs[1] = ref_layout.child_rects[1].size();
        }

        // Initialize both children.
        for (slot, &child_idx) in children.iter().enumerate() {
            let c = &mut self.nodes[child_idx.0];
            c.parent_node = node_idx;
            c.shared_flags = parent_shared_flags;
            c.set_rect(layout.child_rects[slot]);
            c.size_ref = child_size_refs[slot];
            c.update_merged_flags();
        }

        // Transfer existing content & flags to opposite child.
        {
            let opp = &mut self.nodes[node_at_opp.0];
            opp.local_flags |= transfer_flags;
            if was_central {
                opp.local_flags.insert(DockNodeFlags::CENTRAL_NODE);
                opp.has_central_node_child = true;
            }
            opp.local_flags_in_windows = in_win_flags;
            opp.visible_window = moved_visible_win;
            opp.selected_tab_id = moved_selected_tab;
            opp.tab_bar_id = moved_tab_bar_id;
            for &win in &moved_windows {
                self.window_to_node.insert(win, node_at_opp);
            }
            opp.windows = moved_windows;
            opp.update_merged_flags();
        }

        if was_central {
            let root = self.root_node(node_idx);
            if self.contains(root) {
                self.nodes[root.0].central_node = node_at_opp;
            }
        }

        Some((node_at_dir, node_at_opp))
    }

    /// Collapses a split node by promoting `surviving_child_slot` (`0` or `1`)
    /// into `parent_idx` and freeing both old child nodes
    /// (`ImGui::DockNodeTreeMerge`).
    ///
    /// Returns `false` if `parent_idx` is not a split node or
    /// `surviving_child_slot > 1`.
    pub fn merge_child_into_parent(
        &mut self,
        parent_idx: DockNodeIdx,
        surviving_child_slot: usize,
    ) -> bool {
        if surviving_child_slot > 1
            || !self.contains(parent_idx)
            || !self.nodes[parent_idx.0].is_split_node()
        {
            return false;
        }
        let child_0 = self.nodes[parent_idx.0].child_nodes[0];
        let child_1 = self.nodes[parent_idx.0].child_nodes[1];
        let survivor = if surviving_child_slot == 0 {
            child_0
        } else {
            child_1
        };
        let discarded = if surviving_child_slot == 0 {
            child_1
        } else {
            child_0
        };
        if !self.contains(survivor) {
            return false;
        }

        // Pull state out of the surviving child.
        let (
            surv_axis,
            surv_ratio,
            surv_children,
            surv_local_flags,
            surv_in_win_flags,
            surv_windows,
            surv_vis_win,
            surv_sel_tab,
            surv_tab_bar_id,
            surv_has_central,
            surv_splitter_rect,
        ) = {
            let s = &mut self.nodes[survivor.0];
            (
                s.split_axis,
                s.split_ratio,
                s.child_nodes,
                s.local_flags,
                s.local_flags_in_windows,
                core::mem::take(&mut s.windows),
                s.visible_window,
                s.selected_tab_id,
                s.tab_bar_id,
                s.has_central_node_child,
                s.splitter_rect,
            )
        };

        // Re-parent grandchildren to parent_idx.
        for &gc in &surv_children {
            if self.contains(gc) {
                self.nodes[gc.0].parent_node = parent_idx;
            }
        }

        // Update window lookup map before overwriting parent.
        for &win in &surv_windows {
            self.window_to_node.insert(win, parent_idx);
        }

        let is_central = surv_local_flags.contains(DockNodeFlags::CENTRAL_NODE);
        {
            let p = &mut self.nodes[parent_idx.0];
            p.split_axis = surv_axis;
            p.split_ratio = surv_ratio;
            p.child_nodes = surv_children;
            p.local_flags |= surv_local_flags & DockNodeFlags::LOCAL_FLAGS_TRANSFER_MASK;
            p.local_flags_in_windows = surv_in_win_flags;
            p.windows = surv_windows;
            p.visible_window = surv_vis_win;
            p.selected_tab_id = surv_sel_tab;
            p.tab_bar_id = surv_tab_bar_id;
            p.has_central_node_child = surv_has_central;
            p.splitter_rect = surv_splitter_rect;
            p.update_merged_flags();
        }

        if is_central {
            let root = self.root_node(parent_idx);
            if self.contains(root) {
                self.nodes[root.0].central_node = parent_idx;
            }
        }

        // Clear survivor's child links before freeing so validate/recursive stays clean.
        self.nodes[survivor.0].child_nodes = [DockNodeIdx::INVALID, DockNodeIdx::INVALID];
        self.free_slot(survivor);
        if self.contains(discarded) {
            self.remove_node_recursive(discarded);
        }
        true
    }

    /// Collapses split nodes in `root_idx`'s subtree where one child is an
    /// empty leaf without `CENTRAL_NODE` or `KEEP_ALIVE_ONLY`. Returns the
    /// number of merges performed.
    pub fn collapse_empty_leaves(&mut self, root_idx: DockNodeIdx) -> usize {
        if !self.contains(root_idx) {
            return 0;
        }
        let mut merges = 0usize;
        loop {
            let mut merged_one = false;
            self.fill_preorder(root_idx);
            for i in (0..self.scratch_order.len()).rev() {
                let idx = self.scratch_order[i];
                if !self.contains(idx) || !self.nodes[idx.0].is_split_node() {
                    continue;
                }
                let c0 = self.nodes[idx.0].child_nodes[0];
                let c1 = self.nodes[idx.0].child_nodes[1];
                let c0_removable = self.is_collapsible_empty_leaf(c0);
                let c1_removable = self.is_collapsible_empty_leaf(c1);
                let survivor_slot = if c0_removable && !c1_removable {
                    Some(1)
                } else if c1_removable {
                    Some(0)
                } else {
                    None
                };
                if let Some(slot) = survivor_slot
                    && self.merge_child_into_parent(idx, slot)
                {
                    merges += 1;
                    merged_one = true;
                    break;
                }
            }
            if !merged_one {
                break;
            }
        }
        merges
    }

    #[inline]
    fn is_collapsible_empty_leaf(&self, idx: DockNodeIdx) -> bool {
        if let Some(n) = self.get(idx) {
            n.is_leaf_node()
                && n.windows.is_empty()
                && !n.is_central_node()
                && !n.merged_flags.contains(DockNodeFlags::KEEP_ALIVE_ONLY)
        } else {
            false
        }
    }

    /// Updates a split node's ratio and adjusts its children's `size_ref` along
    /// the split axis so subsequent layout passes reflect the new split.
    pub fn set_split_ratio(
        &mut self,
        split_idx: DockNodeIdx,
        ratio: f32,
        splitter_size: f32,
    ) -> bool {
        if !self.contains(split_idx) || !self.nodes[split_idx.0].is_split_node() {
            return false;
        }
        let safe_ratio = sanitize_split_ratio(ratio);
        let axis = self.nodes[split_idx.0].split_axis;
        let c0 = self.nodes[split_idx.0].child_nodes[0];
        let c1 = self.nodes[split_idx.0].child_nodes[1];
        let parent_rect = self.nodes[split_idx.0].rect();
        self.nodes[split_idx.0].split_ratio = safe_ratio;

        if axis.rect_size(parent_rect) > 0.0 {
            let layout = compute_split_rects(parent_rect, axis, safe_ratio, splitter_size);
            self.nodes[split_idx.0].splitter_rect = layout.splitter_rect;
            if let Some(n0) = self.get_mut(c0) {
                axis.set_vec2(&mut n0.size_ref, axis.rect_size(layout.child_rects[0]));
            }
            if let Some(n1) = self.get_mut(c1) {
                axis.set_vec2(&mut n1.size_ref, axis.rect_size(layout.child_rects[1]));
            }
        } else if let Some((n0, n1)) = self.get_pair_mut(c0, c1) {
            let total_ref = axis.get_vec2(n0.size_ref) + axis.get_vec2(n1.size_ref);
            if total_ref > 0.0 {
                axis.set_vec2(&mut n0.size_ref, total_ref * safe_ratio);
                axis.set_vec2(&mut n1.size_ref, total_ref * (1.0 - safe_ratio));
            }
        }
        true
    }

    /// Computes positions, sizes, splitter rects, tab bar rects, content rects,
    /// merged flags, and root summary fields for the entire subtree rooted at
    /// `root_idx`.
    ///
    /// Performs zero heap allocations after warmup.
    pub fn update_layout(&mut self, root_idx: DockNodeIdx, root_rect: Rect, splitter_size: f32) {
        self.update_layout_ex(root_idx, root_rect, splitter_size, 0.0, Vec2::ZERO);
    }

    /// Extended layout pass with explicit `tab_bar_height` and
    /// `default_min_size` per leaf node.
    pub fn update_layout_ex(
        &mut self,
        root_idx: DockNodeIdx,
        root_rect: Rect,
        splitter_size: f32,
        tab_bar_height: f32,
        default_min_size: Vec2,
    ) {
        if !self.contains(root_idx) {
            return;
        }
        let splitter = if splitter_size.is_finite() {
            splitter_size.max(0.0)
        } else {
            0.0
        };
        let tab_h = if tab_bar_height.is_finite() {
            tab_bar_height.max(0.0)
        } else {
            0.0
        };
        let leaf_min = default_min_size.max(Vec2::ZERO);

        // Pass 1: pre-order traversal, propagate shared_flags, refresh merged_flags.
        self.fill_preorder(root_idx);
        let root_shared_flags =
            self.nodes[root_idx.0].shared_flags & DockNodeFlags::SHARED_FLAGS_INHERIT_MASK;
        let mut count_with_windows = 0i32;
        let mut only_with_windows = DockNodeIdx::INVALID;
        let mut central_node = DockNodeIdx::INVALID;

        for i in 0..self.scratch_order.len() {
            let idx = self.scratch_order[i];
            let node = &mut self.nodes[idx.0];
            if idx != root_idx {
                node.shared_flags = root_shared_flags;
            }
            node.update_merged_flags();
            if node.is_leaf_node() && !node.windows.is_empty() {
                count_with_windows += 1;
                only_with_windows = idx;
            }
            if node.is_central_node() {
                central_node = idx;
            }
        }
        if count_with_windows != 1 {
            only_with_windows = DockNodeIdx::INVALID;
        }

        // Pass 2: reverse pre-order (post-order) for min_size & has_central_node_child.
        if self.scratch_min_sizes.len() < self.nodes.len() {
            self.scratch_min_sizes.resize(self.nodes.len(), Vec2::ZERO);
        }
        for i in (0..self.scratch_order.len()).rev() {
            let idx = self.scratch_order[i];
            if self.nodes[idx.0].is_split_node() {
                let axis = self.nodes[idx.0].split_axis;
                let c0 = self.nodes[idx.0].child_nodes[0];
                let c1 = self.nodes[idx.0].child_nodes[1];
                let m0 = if self.contains(c0) {
                    self.scratch_min_sizes[c0.0]
                } else {
                    Vec2::ZERO
                };
                let m1 = if self.contains(c1) {
                    self.scratch_min_sizes[c1.0]
                } else {
                    Vec2::ZERO
                };
                let has_central = (self.contains(c0) && self.nodes[c0.0].has_central_node_child)
                    || (self.contains(c1) && self.nodes[c1.0].has_central_node_child);
                self.nodes[idx.0].has_central_node_child = has_central;
                self.scratch_min_sizes[idx.0] = match axis {
                    DockAxis::X => Vec2::new(m0.x + splitter + m1.x, m0.y.max(m1.y)),
                    DockAxis::Y => Vec2::new(m0.x.max(m1.x), m0.y + splitter + m1.y),
                    DockAxis::None => m0.max(m1),
                };
            } else {
                let node = &mut self.nodes[idx.0];
                node.has_central_node_child = node.is_central_node();
                let min_h = if node.shows_tab_bar() {
                    leaf_min.y.max(tab_h)
                } else {
                    leaf_min.y
                };
                self.scratch_min_sizes[idx.0] = Vec2::new(leaf_min.x, min_h);
            }
        }

        // Pass 3: top-down rect distribution.
        self.nodes[root_idx.0].set_rect(root_rect);
        for i in 0..self.scratch_order.len() {
            let idx = self.scratch_order[i];
            let node_rect = self.nodes[idx.0].rect();
            if self.nodes[idx.0].is_split_node() {
                let axis = self.nodes[idx.0].split_axis;
                let fallback_ratio = self.nodes[idx.0].split_ratio;
                let c0 = self.nodes[idx.0].child_nodes[0];
                let c1 = self.nodes[idx.0].child_nodes[1];
                let c0_valid = self.contains(c0);
                let c1_valid = self.contains(c1);

                let m0 = if c0_valid {
                    self.scratch_min_sizes[c0.0]
                } else {
                    Vec2::ZERO
                };
                let m1 = if c1_valid {
                    self.scratch_min_sizes[c1.0]
                } else {
                    Vec2::ZERO
                };
                let ref0 = if c0_valid {
                    axis.get_vec2(self.nodes[c0.0].size_ref)
                } else {
                    0.0
                };
                let ref1 = if c1_valid {
                    axis.get_vec2(self.nodes[c1.0].size_ref)
                } else {
                    0.0
                };
                let c0_central = c0_valid && self.nodes[c0.0].has_central_node_child;
                let c1_central = c1_valid && self.nodes[c1.0].has_central_node_child;

                let (fixed_child, fixed_size, ratio) = if ref0 > 0.0 || ref1 > 0.0 {
                    if c0_central && !c1_central && ref1 > 0.0 {
                        (Some(1), ref1, calc_split_ratio(ref0, ref1))
                    } else if c1_central && !c0_central && ref0 > 0.0 {
                        (Some(0), ref0, calc_split_ratio(ref0, ref1))
                    } else {
                        (None, 0.0, calc_split_ratio(ref0, ref1))
                    }
                } else {
                    (None, 0.0, sanitize_split_ratio(fallback_ratio))
                };

                let layout = compute_split_rects_with_fixed(
                    node_rect,
                    axis,
                    fixed_child,
                    fixed_size,
                    ratio,
                    splitter,
                    m0,
                    m1,
                );
                let parent = &mut self.nodes[idx.0];
                parent.splitter_rect = layout.splitter_rect;
                parent.tab_bar_rect = Rect::ZERO;
                parent.content_rect = Rect::ZERO;

                if c0_valid {
                    let n0 = &mut self.nodes[c0.0];
                    n0.set_rect(layout.child_rects[0]);
                    if n0.size_ref == Vec2::ZERO {
                        n0.size_ref = n0.size;
                    }
                }
                if c1_valid {
                    let n1 = &mut self.nodes[c1.0];
                    n1.set_rect(layout.child_rects[1]);
                    if n1.size_ref == Vec2::ZERO {
                        n1.size_ref = n1.size;
                    }
                }
            } else {
                let node = &mut self.nodes[idx.0];
                node.splitter_rect = Rect::ZERO;
                if node.shows_tab_bar() && tab_h > 0.0 {
                    let clamped_h = tab_h.min(node.size.y.max(0.0));
                    node.tab_bar_rect = Rect::from_coords(
                        node_rect.min.x,
                        node_rect.min.y,
                        node_rect.max.x,
                        node_rect.min.y + clamped_h,
                    );
                    node.content_rect = Rect::from_coords(
                        node_rect.min.x,
                        node_rect.min.y + clamped_h,
                        node_rect.max.x,
                        node_rect.max.y,
                    );
                } else {
                    node.tab_bar_rect = Rect::ZERO;
                    node.content_rect = node_rect;
                }
                if node.size_ref == Vec2::ZERO {
                    node.size_ref = node.size;
                }
            }
        }

        let root = &mut self.nodes[root_idx.0];
        root.count_node_with_windows = count_with_windows;
        root.only_node_with_windows = only_with_windows;
        root.central_node = central_node;
    }

    /// Docks `window_idx` into `node_idx`. If `window_idx` was previously docked
    /// in another node, it is detached from that node first.
    pub fn dock_window(&mut self, node_idx: DockNodeIdx, window_idx: WindowIdx) -> bool {
        if !self.contains(node_idx) || !window_idx.is_valid() {
            return false;
        }
        if let Some(&prev) = self.window_to_node.get(&window_idx) {
            if prev == node_idx {
                return true;
            }
            self.undock_window(window_idx);
        }
        let node = &mut self.nodes[node_idx.0];
        if !node.windows.contains(&window_idx) {
            node.windows.push(window_idx);
        }
        if !node.visible_window.is_valid() {
            node.visible_window = window_idx;
        }
        self.window_to_node.insert(window_idx, node_idx);
        true
    }

    /// Undocks `window_idx` from whichever node currently owns it, returning
    /// that node's index.
    pub fn undock_window(&mut self, window_idx: WindowIdx) -> Option<DockNodeIdx> {
        let node_idx = self.window_to_node.remove(&window_idx)?;
        if let Some(node) = self.get_mut(node_idx) {
            node.windows.retain(|&w| w != window_idx);
            if node.visible_window == window_idx {
                node.visible_window = node.windows.first().copied().unwrap_or(WindowIdx::INVALID);
            }
        }
        Some(node_idx)
    }

    /// Returns the node index currently containing `window_idx`, if any.
    #[inline]
    pub fn find_window_node(&self, window_idx: WindowIdx) -> Option<DockNodeIdx> {
        self.window_to_node.get(&window_idx).copied()
    }

    /// Finds the central node in `root_idx`'s subtree, if one exists.
    pub fn find_central_node(&mut self, root_idx: DockNodeIdx) -> Option<DockNodeIdx> {
        if !self.contains(root_idx) {
            return None;
        }
        self.fill_preorder(root_idx);
        self.scratch_order
            .iter()
            .copied()
            .find(|&idx| self.nodes[idx.0].is_central_node())
    }

    /// Returns the leaf node under `point` within `root_idx`'s subtree.
    pub fn hit_test_leaf(&mut self, root_idx: DockNodeIdx, point: Vec2) -> Option<DockNodeIdx> {
        if !self.contains(root_idx) {
            return None;
        }
        let mut cur = root_idx;
        let max_steps = self.nodes.len();
        for _ in 0..max_steps {
            let node = &self.nodes[cur.0];
            if !node.rect().contains(point) {
                return None;
            }
            if node.is_leaf_node() {
                return Some(cur);
            }
            let c0 = node.child_nodes[0];
            let c1 = node.child_nodes[1];
            if self.contains(c0) && self.nodes[c0.0].rect().contains(point) {
                cur = c0;
            } else if self.contains(c1) && self.nodes[c1.0].rect().contains(point) {
                cur = c1;
            } else {
                return None;
            }
        }
        None
    }

    /// Returns the resizable split node whose splitter bar (expanded by
    /// `hit_padding` perpendicular to the splitter line) contains `point`.
    pub fn hit_test_splitter(
        &mut self,
        root_idx: DockNodeIdx,
        point: Vec2,
        hit_padding: f32,
    ) -> Option<DockNodeIdx> {
        if !self.contains(root_idx) {
            return None;
        }
        let pad = if hit_padding.is_finite() {
            hit_padding.max(0.0)
        } else {
            0.0
        };
        self.fill_preorder(root_idx);
        for &idx in &self.scratch_order {
            let node = &self.nodes[idx.0];
            if !node.is_split_node() || node.is_no_resize_axis(node.split_axis) {
                continue;
            }
            let expand = match node.split_axis {
                DockAxis::X => Vec2::new(pad, 0.0),
                DockAxis::Y => Vec2::new(0.0, pad),
                DockAxis::None => continue,
            };
            if node.splitter_rect.expand_xy(expand).contains(point) {
                return Some(idx);
            }
        }
        None
    }

    /// Writes a pre-order traversal of `root_idx` into `out` (reusing buffers).
    pub fn collect_preorder(&mut self, root_idx: DockNodeIdx, out: &mut Vec<DockNodeIdx>) {
        out.clear();
        if !self.contains(root_idx) {
            return;
        }
        self.fill_preorder(root_idx);
        out.extend_from_slice(&self.scratch_order);
    }

    /// Writes a post-order traversal of `root_idx` into `out` (reusing buffers).
    pub fn collect_postorder(&mut self, root_idx: DockNodeIdx, out: &mut Vec<DockNodeIdx>) {
        out.clear();
        if !self.contains(root_idx) {
            return;
        }
        self.fill_preorder(root_idx);
        for &idx in self.scratch_order.iter().rev() {
            out.push(idx);
        }
    }

    fn fill_preorder(&mut self, root_idx: DockNodeIdx) {
        self.scratch_order.clear();
        self.scratch_stack.clear();
        if !self.contains(root_idx) {
            return;
        }
        self.scratch_stack.push(root_idx);
        let max_nodes = self.nodes.len();
        while let Some(cur) = self.scratch_stack.pop() {
            if self.scratch_order.len() >= max_nodes || !self.contains(cur) {
                continue;
            }
            self.scratch_order.push(cur);
            let c0 = self.nodes[cur.0].child_nodes[0];
            let c1 = self.nodes[cur.0].child_nodes[1];
            if c1.is_valid() {
                self.scratch_stack.push(c1);
            }
            if c0.is_valid() {
                self.scratch_stack.push(c0);
            }
        }
    }

    /// Verifies structural invariants across all alive nodes in the arena.
    pub fn validate(&self) -> Result<(), DockNodeTreeError> {
        for (&id, &idx) in &self.nodes_by_id {
            if !self.contains(idx) || self.nodes[idx.0].id != id {
                return Err(DockNodeTreeError::IdMapMismatch(id));
            }
        }

        for (&win, &idx) in &self.window_to_node {
            if !self.contains(idx) || !self.nodes[idx.0].windows.contains(&win) {
                return Err(DockNodeTreeError::WindowMapMismatch(win));
            }
        }

        for (i, &is_alive) in self.alive.iter().enumerate() {
            if !is_alive {
                continue;
            }
            let idx = DockNodeIdx(i);
            let node = &self.nodes[i];
            if self.nodes_by_id.get(&node.id).copied() != Some(idx) {
                return Err(DockNodeTreeError::IdMapMismatch(node.id));
            }
            if node.parent_node.is_valid() {
                if !self.contains(node.parent_node) {
                    return Err(DockNodeTreeError::DeadParentLink(idx));
                }
                let p_children = self.nodes[node.parent_node.0].child_nodes;
                if p_children[0] != idx && p_children[1] != idx {
                    return Err(DockNodeTreeError::ParentChildMismatch {
                        parent: node.parent_node,
                        child: idx,
                    });
                }
            }

            let c0_valid = node.child_nodes[0].is_valid();
            let c1_valid = node.child_nodes[1].is_valid();
            if c0_valid != c1_valid {
                return Err(DockNodeTreeError::HalfSplitNode(idx));
            }
            if c0_valid {
                if node.split_axis == DockAxis::None {
                    return Err(DockNodeTreeError::SplitAxisMismatch(idx));
                }
                for &c in &node.child_nodes {
                    if !self.contains(c) {
                        return Err(DockNodeTreeError::DeadChildLink(idx));
                    }
                    if self.nodes[c.0].parent_node != idx {
                        return Err(DockNodeTreeError::ParentChildMismatch {
                            parent: idx,
                            child: c,
                        });
                    }
                }
            } else if node.split_axis != DockAxis::None {
                return Err(DockNodeTreeError::SplitAxisMismatch(idx));
            }

            for &win in &node.windows {
                if self.window_to_node.get(&win).copied() != Some(idx) {
                    return Err(DockNodeTreeError::WindowMapMismatch(win));
                }
            }

            // Cycle detection walking upward.
            let mut cur = node.parent_node;
            for _ in 0..self.nodes.len() {
                if !cur.is_valid() {
                    break;
                }
                if cur == idx {
                    return Err(DockNodeTreeError::CycleDetected(idx));
                }
                cur = self.nodes[cur.0].parent_node;
            }
            if cur.is_valid() {
                return Err(DockNodeTreeError::CycleDetected(idx));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dock_node_idx_sentinel_and_default() {
        assert!(!DockNodeIdx::INVALID.is_valid());
        assert_eq!(DockNodeIdx::default(), DockNodeIdx::INVALID);
        assert!(DockNodeIdx(0).is_valid());
        assert_eq!(DockNodeIdx(7).as_usize(), 7);
    }

    #[test]
    fn dock_node_flags_masks_and_merged_flags() {
        let mut node = DockNode::new(Id(1));
        node.set_shared_flags(DockNodeFlags::NO_RESIZE_X | DockNodeFlags::AUTO_HIDE_TAB_BAR);
        node.set_local_flags(DockNodeFlags::CENTRAL_NODE | DockNodeFlags::NO_CLOSE_BUTTON);

        assert!(node.is_central_node());
        assert!(node.is_no_resize());
        assert!(node.is_no_resize_axis(DockAxis::X));
        assert!(!node.is_no_resize_axis(DockAxis::Y));
        assert!(!node.has_close_button);
        assert!(node.has_window_menu_button);
        assert!(node.shows_tab_bar());

        node.local_flags.insert(DockNodeFlags::HIDDEN_TAB_BAR);
        node.update_merged_flags();
        assert!(!node.shows_tab_bar());
        assert!(node.is_hidden_tab_bar());
        assert!(
            DockNodeFlags::NO_DOCKING.contains(DockNodeFlags::NO_DOCKING_OVER_ME)
                && DockNodeFlags::NO_DOCKING.contains(DockNodeFlags::NO_DOCKING_SPLIT)
        );
    }

    #[test]
    fn split_rects_horizontal_and_vertical() {
        let parent = Rect::from_coords(10.0, 20.0, 412.0, 220.0); // 402 x 200
        let h = compute_split_rects(parent, DockAxis::X, 0.25, 2.0);
        // avail = 400; 25% = 100, splitter = 2, rest = 300
        assert_eq!(h.child_rects[0], Rect::from_coords(10.0, 20.0, 110.0, 220.0));
        assert_eq!(h.splitter_rect, Rect::from_coords(110.0, 20.0, 112.0, 220.0));
        assert_eq!(h.child_rects[1], Rect::from_coords(112.0, 20.0, 412.0, 220.0));

        let v_parent = Rect::from_coords(0.0, 0.0, 100.0, 204.0);
        let v = compute_split_rects(v_parent, DockAxis::Y, 0.5, 4.0);
        assert_eq!(v.child_rects[0], Rect::from_coords(0.0, 0.0, 100.0, 100.0));
        assert_eq!(v.splitter_rect, Rect::from_coords(0.0, 100.0, 100.0, 104.0));
        assert_eq!(v.child_rects[1], Rect::from_coords(0.0, 104.0, 100.0, 204.0));
    }

    #[test]
    fn split_rects_min_sizes_and_edge_cases() {
        let parent = Rect::from_coords(0.0, 0.0, 102.0, 50.0);
        // avail = 100, ratio = 0.05 -> clamped up to min0 = 30
        let clamped = compute_split_rects_ex(
            parent,
            DockAxis::X,
            0.05,
            2.0,
            Vec2::new(30.0, 0.0),
            Vec2::new(40.0, 0.0),
        );
        assert_eq!(clamped.child_rects[0].width(), 30.0);
        assert_eq!(clamped.child_rects[1].width(), 70.0);

        // NaN ratio falls back to 0.5
        let nan = compute_split_rects(parent, DockAxis::X, f32::NAN, 2.0);
        assert_eq!(nan.child_rects[0].width(), 50.0);
        assert_eq!(nan.child_rects[1].width(), 50.0);

        // Oversized min sums distribute proportionally without overflowing avail
        let tight = compute_split_rects_ex(
            Rect::from_coords(0.0, 0.0, 50.0, 50.0),
            DockAxis::X,
            0.5,
            0.0,
            Vec2::new(40.0, 0.0),
            Vec2::new(60.0, 0.0),
        );
        assert_eq!(tight.child_rects[0].width(), 20.0);
        assert_eq!(tight.child_rects[1].width(), 30.0);

        // Round-trip splitter position -> ratio
        let ratio = compute_split_ratio_from_pos(parent, DockAxis::X, 31.0, 2.0);
        assert!((ratio - 0.3).abs() < 1e-5);
    }

    #[test]
    fn tree_split_transfers_windows_and_central_node() {
        let mut tree = DockNodeTree::new();
        let root = tree.add_node_ex(
            Id(100),
            DockNodeFlags::DOCK_SPACE | DockNodeFlags::CENTRAL_NODE,
        );
        let w1 = WindowIdx(1);
        let w2 = WindowIdx(2);
        assert!(tree.dock_window(root, w1));
        assert!(tree.dock_window(root, w2));

        let (left, center) = tree.split_node(root, Direction::Left, 0.25).unwrap();
        assert_eq!(tree.len(), 3);
        assert!(tree.get(root).unwrap().is_dock_space());
        assert!(!tree.get(left).unwrap().is_dock_space());
        assert!(!tree.get(center).unwrap().is_dock_space());
        assert!(tree.get(left).unwrap().is_empty());
        assert!(tree.get(center).unwrap().is_central_node());
        assert_eq!(tree.find_window_node(w1), Some(center));
        assert_eq!(tree.find_window_node(w2), Some(center));
        assert_eq!(tree.get(root).unwrap().central_node, center);
        assert!(tree.is_ancestor(root, left));
        assert_eq!(tree.root_node(center), root);
        assert_eq!(tree.depth(left), Some(1));
        assert_eq!(tree.validate(), Ok(()));

        // Update layout: root was zero-sized during split, so split_ratio (0.25) applies.
        tree.update_layout_ex(
            root,
            Rect::from_coords(0.0, 0.0, 802.0, 600.0),
            2.0,
            24.0,
            Vec2::new(32.0, 32.0),
        );
        assert_eq!(tree.get(left).unwrap().size.x, 200.0);
        assert_eq!(tree.get(center).unwrap().size.x, 600.0);
        assert_eq!(tree.get(center).unwrap().tab_bar_rect.height(), 24.0);
        assert_eq!(tree.get(center).unwrap().content_rect.height(), 576.0);
        assert_eq!(tree.get(root).unwrap().count_node_with_windows, 1);
        assert_eq!(tree.get(root).unwrap().only_node_with_windows, center);

        // Resizing root preserves non-central sidebar width (200px) and grows central node.
        tree.update_layout_ex(
            root,
            Rect::from_coords(0.0, 0.0, 1202.0, 600.0),
            2.0,
            24.0,
            Vec2::new(32.0, 32.0),
        );
        assert_eq!(tree.get(left).unwrap().size.x, 200.0);
        assert_eq!(tree.get(center).unwrap().size.x, 1000.0);

        // Hit-testing leaf & splitter
        assert_eq!(tree.hit_test_leaf(root, Vec2::new(50.0, 50.0)), Some(left));
        assert_eq!(tree.hit_test_leaf(root, Vec2::new(500.0, 50.0)), Some(center));
        assert_eq!(
            tree.hit_test_splitter(root, Vec2::new(201.0, 300.0), 4.0),
            Some(root)
        );
    }

    #[test]
    fn tree_merge_collapse_and_slot_reuse() {
        let mut tree = DockNodeTree::new();
        let root = tree.add_node_ex(Id(200), DockNodeFlags::CENTRAL_NODE);
        let (left, right) = tree.split_node(root, Direction::Left, 0.3).unwrap();
        let (top_left, bot_left) = tree.split_node(left, Direction::Up, 0.5).unwrap();
        assert_eq!(tree.len(), 5);
        assert!(tree.dock_window(top_left, WindowIdx(10)));
        assert_eq!(tree.validate(), Ok(()));

        // bot_left is empty -> collapses into left; left still has w10; right is central so stays.
        let merges = tree.collapse_empty_leaves(root);
        assert_eq!(merges, 1);
        assert_eq!(tree.len(), 3);
        assert!(!tree.contains(top_left));
        assert!(!tree.contains(bot_left));
        assert_eq!(tree.find_window_node(WindowIdx(10)), Some(left));
        assert!(tree.contains(right));
        assert_eq!(tree.validate(), Ok(()));

        // Slot reuse keeps total slot count bounded.
        let slots_before = tree.capacity_slots();
        let removed = tree.remove_node_recursive(root);
        assert_eq!(removed, 3);
        assert!(tree.is_empty());
        let new_root = tree.add_node(Id(300));
        let _ = tree.split_node(new_root, Direction::Right, 0.4).unwrap();
        assert_eq!(tree.capacity_slots(), slots_before);
        assert_eq!(tree.validate(), Ok(()));
    }

    #[test]
    fn traversals_and_pair_mut() {
        let mut tree = DockNodeTree::new();
        let root = tree.add_node(Id(10));
        let (l, r) = tree.split_node(root, Direction::Left, 0.5).unwrap();

        let mut pre = Vec::new();
        let mut post = Vec::new();
        tree.collect_preorder(root, &mut pre);
        tree.collect_postorder(root, &mut post);
        assert_eq!(pre, vec![root, l, r]);
        assert_eq!(post, vec![r, l, root]);

        assert!(tree.get_pair_mut(l, l).is_none());
        let (nl, nr) = tree.get_pair_mut(l, r).unwrap();
        nl.last_frame_active = 5;
        nr.last_frame_active = 6;
        assert_eq!(tree.get(l).unwrap().last_frame_active, 5);
        assert_eq!(tree.get(r).unwrap().last_frame_active, 6);
    }
}
