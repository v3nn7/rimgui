// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Extended Dear ImGui-compatible tab bar (`ImGuiTabBar` / `ImGuiTabItem`).
//!
//! Ports [`TabBarFlags`], [`TabItemFlags`], closeable tab buttons with
//! `UNSAVED_DOCUMENT` dot/X swap, section ordering (`LEADING` / normal /
//! `TRAILING`), fitting policies (`MIXED` / `SHRINK` / `SCROLL`),
//! anti-oscillation drag-to-reorder swap logic, and overflow scroll / tab-list
//! popup button layout and animation math.
//!
//! Pure safe Rust with zero external crates, zero global mutable state, zero
//! `Rc<RefCell<_>>`, zero raw pointers, and zero per-frame heap allocations
//! after warmup.

use core::fmt::Write as _;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::draw::DrawList;
use crate::types::{
    ButtonFlags, Col, Color, Cond, Direction, DrawFlags, Id, MouseButton, Rect, StackFmt, Vec2,
    WindowFlags, find_rendered_text_end, hash_str,
};
use crate::widgets::{button_behavior, selectable_ex};

// ---------------------------------------------------------------------------
// Flags (matching Dear ImGui ImGuiTabBarFlags_ and ImGuiTabItemFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Tab bar behavior and layout flags matching Dear ImGui's `ImGuiTabBarFlags_`.
    pub struct TabBarFlags(u32) {
        const NONE = 0;
        /// Allow manually dragging tabs to re-order them + new tabs are appended at the end of list.
        const REORDERABLE = 1 << 0;
        /// Automatically select new tabs when they appear.
        const AUTO_SELECT_NEW_TABS = 1 << 1;
        /// Disable buttons to open the tab list popup.
        const TAB_LIST_POPUP_BUTTON = 1 << 2;
        /// Disable behavior of closing tabs (that are submitted with `open = Some(...)`) with middle mouse button.
        const NO_CLOSE_WITH_MIDDLE_MOUSE_BUTTON = 1 << 3;
        /// Disable scrolling buttons (apply when fitting policy is `FITTING_POLICY_SCROLL`).
        const NO_TAB_LIST_SCROLLING_BUTTONS = 1 << 4;
        /// Disable tooltips when hovering a tab.
        const NO_TOOLTIP = 1 << 5;
        /// Draw selected overline markers over selected tab.
        const DRAW_SELECTED_OVERLINE = 1 << 6;
        /// Shrink down tabs when they don't fit, until width is style-minimum, then enable scrolling.
        const FITTING_POLICY_MIXED = 1 << 7;
        /// Shrink down tabs when they don't fit.
        const FITTING_POLICY_SHRINK = 1 << 8;
        /// Add scroll buttons when tabs don't fit.
        const FITTING_POLICY_SCROLL = 1 << 9;
        const FITTING_POLICY_MASK = Self::FITTING_POLICY_MIXED.0
            | Self::FITTING_POLICY_SHRINK.0
            | Self::FITTING_POLICY_SCROLL.0;
        const FITTING_POLICY_DEFAULT = Self::FITTING_POLICY_MIXED.0;

        // Private / internal flags (ImGuiTabBarFlagsPrivate_)
        const DOCK_NODE = 1 << 20;
        const IS_FOCUSED = 1 << 21;
        const SAVE_SETTINGS = 1 << 22;
    }
}

impl TabBarFlags {
    /// Returns the effective fitting policy bit, defaulting to [`Self::FITTING_POLICY_DEFAULT`].
    #[inline]
    pub const fn fitting_policy(self) -> Self {
        let masked = self.0 & Self::FITTING_POLICY_MASK.0;
        if masked == 0 {
            Self::FITTING_POLICY_DEFAULT
        } else {
            Self(masked)
        }
    }
}

define_flags! {
    /// Tab item flags matching Dear ImGui's `ImGuiTabItemFlags_`.
    pub struct TabItemFlags(u32) {
        const NONE = 0;
        /// Display a dot next to the title. When `open` is provided, hovering replaces the dot with a close button.
        const UNSAVED_DOCUMENT = 1 << 0;
        /// Trigger flag to programmatically make the tab selected when calling `begin_tab_item_ext`.
        const SET_SELECTED = 1 << 1;
        /// Disable behavior of closing tabs with middle mouse button.
        const NO_CLOSE_WITH_MIDDLE_MOUSE_BUTTON = 1 << 2;
        /// Don't call `push_id` / `pop_id` on `begin_tab_item_ext` / `end_tab_item_ext`.
        const NO_PUSH_ID = 1 << 3;
        /// Disable tooltip for the given tab.
        const NO_TOOLTIP = 1 << 4;
        /// Disable reordering this tab or having another tab cross over this tab.
        const NO_REORDER = 1 << 5;
        /// Enforce the tab position to the left of the tab bar (after the tab list popup button).
        const LEADING = 1 << 6;
        /// Enforce the tab position to the right of the tab bar (before the scrolling buttons).
        const TRAILING = 1 << 7;
        /// Tab is selected when trying to close or when another tab is closed.
        const NO_ASSUMED_CLOSURE = 1 << 8;

        // Private / internal flags (ImGuiTabItemFlagsPrivate_)
        const SECTION_MASK = Self::LEADING.0 | Self::TRAILING.0;
        const NO_CLOSE_BUTTON = 1 << 20;
        const BUTTON = 1 << 21;
        const UNSORTED = 1 << 22;
    }
}

/// Horizontal spacing between adjacent tabs (matches Dear ImGui `TAB_BAR_TAB_SPACING`).
pub const TAB_BAR_TAB_SPACING: f32 = 2.0;

/// Minimum width of a shrunken tab before overflow scrolling kicks in.
pub const TAB_MIN_WIDTH_DEFAULT: f32 = 40.0;

/// Extra scroll margin applied by [`tab_bar_scroll_to_tab`] to reveal neighbors.
pub const TAB_SCROLL_MARGIN_RATIO: f32 = 0.2;

/// Default tab bar scroll animation speed multiplier (in px/s normalized by bar width).
pub const TAB_SCROLL_SPEED_FACTOR: f32 = 2.0;

/// Returns the Dear ImGui section index for a tab item:
/// `0` for `LEADING`, `1` for normal, `2` for `TRAILING`.
#[inline]
pub const fn calc_tab_section_index(flags: TabItemFlags) -> usize {
    if flags.contains(TabItemFlags::LEADING) {
        0
    } else if flags.contains(TabItemFlags::TRAILING) {
        2
    } else {
        1
    }
}

// ---------------------------------------------------------------------------
// TabItem & TabBarExt state
// ---------------------------------------------------------------------------

/// Persistent per-tab state matching Dear ImGui's `ImGuiTabItem`.
#[derive(Clone, Debug)]
pub struct TabItem {
    pub id: Id,
    pub flags: TabItemFlags,
    pub last_frame_visible: i32,
    pub last_frame_selected: i32,
    /// Horizontal offset relative to the start of the tab strip (before scrolling).
    pub offset: f32,
    /// Current rendered width (after fitting policy).
    pub width: f32,
    /// Desired full width needed for label + close/unsaved button.
    pub content_width: f32,
    /// Optional explicit width request (`< 0.0` for auto).
    pub requested_width: f32,
    /// Byte offset inside [`TabBarExt::tabs_names`].
    pub name_offset: usize,
    /// Byte length inside [`TabBarExt::tabs_names`].
    pub name_len: usize,
    /// Submission order within the current frame.
    pub begin_order: i16,
    /// Index in section layout pass.
    pub index_during_layout: i16,
    /// Whether closing was requested this frame via close button or middle-click.
    pub want_close: bool,
    /// Whether the tab label was explicitly pushed with an ID scope.
    pub pushed_id: bool,
}

impl TabItem {
    #[inline]
    pub const fn new(id: Id) -> Self {
        Self {
            id,
            flags: TabItemFlags::NONE,
            last_frame_visible: -1,
            last_frame_selected: -1,
            offset: 0.0,
            width: 0.0,
            content_width: 0.0,
            requested_width: -1.0,
            name_offset: 0,
            name_len: 0,
            begin_order: -1,
            index_during_layout: -1,
            want_close: false,
            pushed_id: false,
        }
    }

    #[inline]
    pub const fn is_closeable(&self) -> bool {
        !self.flags.contains(TabItemFlags::NO_CLOSE_BUTTON)
            && !self.flags.contains(TabItemFlags::BUTTON)
    }

    #[inline]
    pub const fn section_index(&self) -> usize {
        calc_tab_section_index(self.flags)
    }
}

/// Persistent extended tab bar state matching Dear ImGui's `ImGuiTabBar`.
///
/// Reuses all internal buffers (`tabs`, `tabs_names`, `temp_widths`,
/// `order_scratch`) across frames for zero heap allocations after warmup.
#[derive(Clone, Debug)]
pub struct TabBarExt {
    pub id: Id,
    pub flags: TabBarFlags,
    pub tabs: Vec<TabItem>,
    /// Flat UTF-8 arena storing tab labels (no per-tab `String` allocations).
    pub tabs_names: Vec<u8>,
    dead_name_bytes: usize,

    pub tabs_active_count: i32,
    pub last_tab_item_idx: i16,
    pub selected_tab_id: Id,
    pub next_selected_tab_id: Id,
    pub visible_tab_id: Id,
    pub visible_tab_was_submitted: bool,
    pub tabs_added_new: bool,
    pub reorder_request_tab_id: Id,
    pub reorder_request_offset: i16,
    pub begin_count: i16,
    pub last_frame_visible: i32,
    pub last_frame_selected: i32,
    pub want_layout: bool,
    pub tab_list_popup_open_request: bool,

    pub bar_rect: Rect,
    pub bar_rect_prev: Rect,
    pub scrolling_rect_min_x: f32,
    pub scrolling_rect_max_x: f32,
    pub separator_min_x: f32,
    pub separator_max_x: f32,

    pub scrolling_anim: f32,
    pub scrolling_target: f32,
    pub scrolling_target_dist_to_visibility: f32,
    pub scrolling_speed: f32,
    pub scrolling_rect_prev_width: f32,

    pub curr_tabs_contents_width: f32,
    pub prev_tabs_contents_width: f32,
    pub width_all_tabs: f32,
    pub width_all_tabs_ideal: f32,
    pub tab_height: f32,
    pub tab_min_width: f32,
    pub tab_max_width: f32,

    pub item_spacing_y: f32,
    pub frame_padding: Vec2,
    pub backup_cursor_pos: Vec2,
    pub backup_clip_rect: Rect,

    /// Tracked button rect from the latest layout pass.
    pub overflow_layout: TabBarOverflowLayout,

    /// Reusable scratch buffer for ideal widths prior to fitting-policy layout.
    ideal_widths: Vec<f32>,
    /// Reusable scratch buffer for fitting-policy widths.
    temp_widths: Vec<f32>,
    /// Reusable scratch buffer for tab-order iteration without borrowing conflicts.
    order_scratch: Vec<usize>,
    /// Tab currently being drag-reordered (if any).
    pub dragging_tab_id: Id,
    pub dragging_tab_start_mouse_x: f32,
    /// Deferred tab close request triggered by `set_tab_item_closed`.
    pub pending_close_id: Id,
}

impl TabBarExt {
    /// Creates a new extended tab bar state keyed by `id`.
    pub fn new(id: Id) -> Self {
        Self {
            id,
            flags: TabBarFlags::NONE,
            tabs: Vec::new(),
            tabs_names: Vec::new(),
            dead_name_bytes: 0,
            tabs_active_count: 0,
            last_tab_item_idx: -1,
            selected_tab_id: Id::INVALID,
            next_selected_tab_id: Id::INVALID,
            visible_tab_id: Id::INVALID,
            visible_tab_was_submitted: false,
            tabs_added_new: false,
            reorder_request_tab_id: Id::INVALID,
            reorder_request_offset: 0,
            begin_count: 0,
            last_frame_visible: -1,
            last_frame_selected: -1,
            want_layout: true,
            tab_list_popup_open_request: false,
            bar_rect: Rect::ZERO,
            bar_rect_prev: Rect::ZERO,
            scrolling_rect_min_x: 0.0,
            scrolling_rect_max_x: 0.0,
            separator_min_x: 0.0,
            separator_max_x: 0.0,
            scrolling_anim: 0.0,
            scrolling_target: 0.0,
            scrolling_target_dist_to_visibility: 0.0,
            scrolling_speed: 0.0,
            scrolling_rect_prev_width: 0.0,
            curr_tabs_contents_width: 0.0,
            prev_tabs_contents_width: 0.0,
            width_all_tabs: 0.0,
            width_all_tabs_ideal: 0.0,
            tab_height: 0.0,
            tab_min_width: TAB_MIN_WIDTH_DEFAULT,
            tab_max_width: 0.0,
            item_spacing_y: 0.0,
            frame_padding: Vec2::ZERO,
            backup_cursor_pos: Vec2::ZERO,
            backup_clip_rect: Rect::ZERO,
            overflow_layout: TabBarOverflowLayout::default(),
            ideal_widths: Vec::new(),
            temp_widths: Vec::new(),
            order_scratch: Vec::new(),
            dragging_tab_id: Id::INVALID,
            dragging_tab_start_mouse_x: 0.0,
            pending_close_id: Id::INVALID,
        }
    }

    /// Clears all tabs and resets scroll/selection while retaining allocated capacity.
    pub fn reset(&mut self) {
        self.tabs.clear();
        self.tabs_names.clear();
        self.dead_name_bytes = 0;
        self.tabs_active_count = 0;
        self.last_tab_item_idx = -1;
        self.selected_tab_id = Id::INVALID;
        self.next_selected_tab_id = Id::INVALID;
        self.visible_tab_id = Id::INVALID;
        self.reorder_request_tab_id = Id::INVALID;
        self.reorder_request_offset = 0;
        self.scrolling_anim = 0.0;
        self.scrolling_target = 0.0;
        self.scrolling_speed = 0.0;
        self.dragging_tab_id = Id::INVALID;
        self.pending_close_id = Id::INVALID;
        self.want_layout = true;
    }

    fn store_tab_name(&mut self, tab_idx: usize, label: &str) {
        let bytes = label.as_bytes();
        let old_off = self.tabs[tab_idx].name_offset;
        let old_len = self.tabs[tab_idx].name_len;

        // Fast path: identical label, zero writes.
        if old_len == bytes.len()
            && old_off + old_len <= self.tabs_names.len()
            && &self.tabs_names[old_off..old_off + old_len] == bytes
        {
            return;
        }
        // In-place overwrite if new label fits in existing slot.
        if bytes.len() <= old_len && old_off + old_len <= self.tabs_names.len() {
            self.tabs_names[old_off..old_off + bytes.len()].copy_from_slice(bytes);
            self.dead_name_bytes += old_len - bytes.len();
            self.tabs[tab_idx].name_len = bytes.len();
            return;
        }

        // Otherwise append to the flat arena and compact lazily when fragmented.
        self.dead_name_bytes += old_len;
        let new_off = self.tabs_names.len();
        self.tabs_names.extend_from_slice(bytes);
        self.tabs[tab_idx].name_offset = new_off;
        self.tabs[tab_idx].name_len = bytes.len();

        let live_bytes = self.tabs_names.len().saturating_sub(self.dead_name_bytes);
        if self.dead_name_bytes > 256 && self.dead_name_bytes > live_bytes {
            self.compact_tab_names();
        }
    }

    fn compact_tab_names(&mut self) {
        // Stable in-place compaction: order indices by name_offset ascending, shift down.
        self.order_scratch.clear();
        for i in 0..self.tabs.len() {
            self.order_scratch.push(i);
        }
        self.order_scratch
            .sort_unstable_by_key(|&i| self.tabs[i].name_offset);

        let mut write = 0usize;
        for k in 0..self.order_scratch.len() {
            let idx = self.order_scratch[k];
            let off = self.tabs[idx].name_offset;
            let len = self.tabs[idx].name_len;
            if len == 0 {
                self.tabs[idx].name_offset = write;
                continue;
            }
            if off != write {
                self.tabs_names.copy_within(off..off + len, write);
                self.tabs[idx].name_offset = write;
            }
            write += len;
        }
        self.tabs_names.truncate(write);
        self.dead_name_bytes = 0;
    }

    /// Returns the stored label slice for tab `tab`.
    #[inline]
    pub fn tab_name(&self, tab: &TabItem) -> &str {
        tab_bar_get_tab_name(self, tab)
    }
}

/// Returns the stored UTF-8 label slice for `tab` inside `tb`.
#[inline]
pub fn tab_bar_get_tab_name<'a>(tb: &'a TabBarExt, tab: &TabItem) -> &'a str {
    let end = (tab.name_offset + tab.name_len).min(tb.tabs_names.len());
    let start = tab.name_offset.min(end);
    core::str::from_utf8(&tb.tabs_names[start..end]).unwrap_or("")
}

/// Finds a tab index by its [`Id`].
#[inline]
pub fn tab_bar_find_tab_by_id(tb: &TabBarExt, tab_id: Id) -> Option<usize> {
    if !tab_id.is_valid() {
        return None;
    }
    tb.tabs.iter().position(|t| t.id == tab_id)
}

/// Finds a tab index by its current display order position.
#[inline]
pub fn tab_bar_find_tab_by_order(tb: &TabBarExt, order: usize) -> Option<usize> {
    if order < tb.tabs.len() {
        Some(order)
    } else {
        None
    }
}

/// Removes a tab by [`Id`] from `tb`, picking an adjacent tab if it was selected.
pub fn tab_bar_remove_tab(tb: &mut TabBarExt, tab_id: Id) {
    if let Some(idx) = tab_bar_find_tab_by_id(tb, tab_id) {
        tab_bar_close_tab(tb, idx);
    }
}

/// Closes and removes tab at `tab_idx`, updating selection using Dear ImGui's
/// neighbor fallback rule (prefer next tab right, else previous tab left).
pub fn tab_bar_close_tab(tb: &mut TabBarExt, tab_idx: usize) {
    if tab_idx >= tb.tabs.len() {
        return;
    }
    let removed = tb.tabs.remove(tab_idx);
    tb.dead_name_bytes += removed.name_len;

    if tb.selected_tab_id == removed.id {
        tb.selected_tab_id = if tab_idx < tb.tabs.len() {
            tb.tabs[tab_idx].id
        } else if tab_idx > 0 {
            tb.tabs[tab_idx - 1].id
        } else {
            Id::INVALID
        };
    }
    if tb.next_selected_tab_id == removed.id {
        tb.next_selected_tab_id = Id::INVALID;
    }
    if tb.visible_tab_id == removed.id {
        tb.visible_tab_id = tb.selected_tab_id;
    }
    if tb.dragging_tab_id == removed.id {
        tb.dragging_tab_id = Id::INVALID;
    }
    tb.want_layout = true;
}

/// Requests closing a tab by label on its next frame (`ImGui::SetTabItemClosed`).
pub fn set_tab_item_closed(tb: &mut TabBarExt, tab_label: &str) {
    let target_id = hash_str(tab_label.as_bytes(), tb.id.raw());
    if let Some(idx) = tab_bar_find_tab_by_id(tb, target_id) {
        tb.tabs[idx].want_close = true;
    } else {
        tb.pending_close_id = target_id;
    }
}

// ---------------------------------------------------------------------------
// Pure layout, width, overflow scroll, and reorder math
// ---------------------------------------------------------------------------

/// Computed geometry for tab-bar overflow scrolling arrows and tab-list popup button.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct TabBarOverflowLayout {
    /// Dropdown `v` button on the left edge when [`TabBarFlags::TAB_LIST_POPUP_BUTTON`] is enabled.
    pub list_button_rect: Option<Rect>,
    /// Left scroll `<` button on the right edge when overflowing and scroll buttons are enabled.
    pub scroll_left_rect: Option<Rect>,
    /// Right scroll `>` button on the right edge when overflowing and scroll buttons are enabled.
    pub scroll_right_rect: Option<Rect>,
    /// Visible horizontal start coordinate of the scrollable tab strip.
    pub scrolling_rect_min_x: f32,
    /// Visible horizontal end coordinate of the scrollable tab strip.
    pub scrolling_rect_max_x: f32,
    /// Visible horizontal width of the scrollable tab strip.
    pub scrolling_rect_width: f32,
    /// Maximum positive horizontal scroll offset (`0.0` when all tabs fit).
    pub scrolling_max: f32,
    /// True when `total_tabs_width > scrolling_rect_width` (with float tolerance).
    pub is_overflowing: bool,
    /// True when the `<` button can scroll left.
    pub can_scroll_left: bool,
    /// True when the `>` button can scroll right.
    pub can_scroll_right: bool,
}

/// Calculates the ideal base width of a tab item matching Dear ImGui's `TabBarCalcTabBaseWidth`.
///
/// Includes extra width for the close/unsaved button slot when `has_close_or_unsaved` is true.
#[inline]
pub fn tab_bar_calc_tab_base_width(
    label_width: f32,
    has_close_or_unsaved: bool,
    frame_padding_x: f32,
    item_inner_spacing_x: f32,
    close_button_width: f32,
) -> f32 {
    let mut w = label_width + frame_padding_x * 2.0;
    if has_close_or_unsaved {
        w += item_inner_spacing_x + close_button_width;
    }
    w.max(1.0).floor()
}

/// Computes the inner square bounding box for a tab's close `X` or unsaved dot button
/// matching Dear ImGui's `TabItemLabelAndCloseButton`.
#[inline]
pub fn calc_tab_close_button_rect(tab_bb: Rect, frame_padding: Vec2, font_size: f32) -> Rect {
    let size = (font_size.max(6.0)).min((tab_bb.height() - 2.0).max(1.0));
    let min_x = (tab_bb.max.x - frame_padding.x - size).max(tab_bb.min.x);
    let min_y = (tab_bb.min.y + (tab_bb.height() - size) * 0.5).floor();
    Rect::from_pos_size(Vec2::new(min_x, min_y), Vec2::new(size, size))
}

/// Computes tab-bar overflow buttons and scrollable strip bounds.
///
/// Handles all edge cases including very narrow bars, zero tabs, disabled
/// list/scroll buttons, and float epsilon tolerance on overflow detection.
pub fn calc_tab_bar_overflow_layout(
    bar_rect: Rect,
    flags: TabBarFlags,
    total_tabs_width: f32,
    tab_height: f32,
    scrolling_offset: f32,
) -> TabBarOverflowLayout {
    const EPSILON: f32 = 0.5;
    let bar_w = bar_rect.width().max(0.0);
    let btn_sz = (tab_height.max(1.0)).min(bar_w.max(1.0)).floor();
    let y0 = bar_rect.min.y;
    let y1 = bar_rect.max.y;

    let mut min_x = bar_rect.min.x;
    let mut max_x = bar_rect.max.x;

    let show_list_btn = flags.contains(TabBarFlags::TAB_LIST_POPUP_BUTTON) && bar_w >= btn_sz;
    let list_button_rect = if show_list_btn {
        let r = Rect::from_coords(min_x, y0, min_x + btn_sz, y1);
        min_x += btn_sz + 1.0;
        Some(r)
    } else {
        None
    };

    let avail_without_scroll = (max_x - min_x).max(0.0);
    let wants_scroll_btns = !flags.contains(TabBarFlags::NO_TAB_LIST_SCROLLING_BUTTONS);
    let is_overflowing = total_tabs_width > avail_without_scroll + EPSILON;

    let (scroll_left_rect, scroll_right_rect) =
        if is_overflowing && wants_scroll_btns && (max_x - min_x) >= btn_sz * 2.0 + 2.0 {
            let right = Rect::from_coords(max_x - btn_sz, y0, max_x, y1);
            let left = Rect::from_coords(max_x - btn_sz * 2.0 - 1.0, y0, max_x - btn_sz - 1.0, y1);
            max_x = (left.min.x - 1.0).max(min_x);
            (Some(left), Some(right))
        } else {
            (None, None)
        };

    let scrolling_rect_width = (max_x - min_x).max(0.0);
    let scrolling_max = (total_tabs_width - scrolling_rect_width).max(0.0);
    let clamped_scroll = scrolling_offset.clamp(0.0, scrolling_max);

    TabBarOverflowLayout {
        list_button_rect,
        scroll_left_rect,
        scroll_right_rect,
        scrolling_rect_min_x: min_x,
        scrolling_rect_max_x: max_x,
        scrolling_rect_width,
        scrolling_max,
        is_overflowing: total_tabs_width > scrolling_rect_width + EPSILON,
        can_scroll_left: clamped_scroll > EPSILON,
        can_scroll_right: clamped_scroll < scrolling_max - EPSILON,
    }
}

/// Clamps a tab bar scroll offset into `[0.0, max(0.0, total_width - view_width)]`.
#[inline]
pub fn tab_bar_scroll_clamp(view_width: f32, total_width: f32, offset: f32) -> f32 {
    let max_scroll = (total_width - view_width.max(0.0)).max(0.0);
    offset.clamp(0.0, max_scroll)
}

/// Computes the target scroll offset needed to bring tab `[tab_offset, tab_offset + tab_width]`
/// fully inside the visible strip width `view_width` (`ImGui::TabBarScrollToTab`).
pub fn tab_bar_scroll_to_tab(
    tab_offset: f32,
    tab_width: f32,
    view_width: f32,
    total_width: f32,
    current_target: f32,
    extra_margin: f32,
) -> f32 {
    if view_width <= 0.0 || total_width <= view_width {
        return 0.0;
    }
    let margin = extra_margin.max(0.0);
    let tab_min = tab_offset;
    let tab_max = tab_offset + tab_width.max(0.0);
    let mut target = current_target;

    // Tab extends past left edge.
    if tab_min < target + margin {
        target = tab_min - margin;
    }
    // Tab extends past right edge (if tab itself is wider than view, align left edge).
    if tab_max > target + view_width - margin {
        if tab_width + margin * 2.0 >= view_width {
            target = tab_min;
        } else {
            target = tab_max - view_width + margin;
        }
    }

    tab_bar_scroll_clamp(view_width, total_width, target)
}

/// Linearly advances `current` toward `target` at `speed` units/second (Dear ImGui `ImLinearSweep`).
#[inline]
pub fn tab_bar_step_scroll_anim(current: f32, target: f32, speed: f32, dt: f32) -> f32 {
    if speed <= 0.0 || dt <= 0.0 {
        return target;
    }
    let step = speed * dt;
    if current < target {
        (current + step).min(target)
    } else if current > target {
        (current - step).max(target)
    } else {
        target
    }
}

/// Computes the new target scroll offset when clicking a `<` (`dir < 0`) or `>` (`dir > 0`)
/// overflow scroll button.
///
/// Steps to reveal the next partially-hidden tab in `dir`, falling back to
/// `0.65 * view_width` when no discrete tab edge matches.
pub fn tab_bar_calc_scroll_step(
    tabs: &[TabItem],
    view_width: f32,
    total_width: f32,
    current_target: f32,
    dir: i8,
) -> f32 {
    if dir == 0 || view_width <= 0.0 || total_width <= view_width {
        return tab_bar_scroll_clamp(view_width, total_width, current_target);
    }

    let target = if dir < 0 {
        // Find the rightmost tab whose start is strictly left of current_target.
        let mut best: Option<f32> = None;
        for t in tabs {
            if t.offset < current_target - 1.0 {
                best = Some(t.offset);
            } else {
                break;
            }
        }
        best.unwrap_or(current_target - view_width * 0.65)
    } else {
        // Find the leftmost tab whose end extends strictly past the visible right edge.
        let view_end = current_target + view_width;
        let mut best: Option<f32> = None;
        for t in tabs {
            let tab_end = t.offset + t.width;
            if tab_end > view_end + 1.0 {
                best = Some(tab_end - view_width);
                break;
            }
        }
        best.unwrap_or(current_target + view_width * 0.65)
    };

    tab_bar_scroll_clamp(view_width, total_width, target)
}

/// Computes fitted tab widths into `out_widths` (reusing allocation) according to `flags`.
///
/// Returns the total width including `spacing` between adjacent tabs.
///
/// Policies (matching Dear ImGui `TabBarLayout`):
/// - [`TabBarFlags::FITTING_POLICY_SCROLL`]: preserve ideal widths up to `tab_max_width`; overflow scrolls.
/// - [`TabBarFlags::FITTING_POLICY_SHRINK`]: iteratively shrink widest tabs down toward `tab_min_width`
///   until total fits `avail_width` (leaving shorter tabs untouched when possible).
/// - [`TabBarFlags::FITTING_POLICY_MIXED`]: same as `SHRINK` down to `tab_min_width`, then overflows to scroll.
pub fn calc_tab_bar_fitting_widths(
    content_widths: &[f32],
    avail_width: f32,
    tab_min_width: f32,
    tab_max_width: f32,
    spacing: f32,
    flags: TabBarFlags,
    out_widths: &mut Vec<f32>,
) -> f32 {
    out_widths.clear();
    let count = content_widths.len();
    if count == 0 {
        return 0.0;
    }

    let min_w = tab_min_width.max(1.0);
    let max_cap = if tab_max_width > 0.0 {
        tab_max_width.max(min_w)
    } else {
        f32::MAX
    };

    let mut total_ideal = 0.0;
    for &cw in content_widths {
        let clamped = cw.max(1.0).min(max_cap).floor();
        out_widths.push(clamped);
        total_ideal += clamped;
    }
    let total_spacing = spacing * (count.saturating_sub(1) as f32);
    let avail_tabs = (avail_width - total_spacing).max(0.0);

    let policy = flags.fitting_policy();
    let allow_shrink = policy == TabBarFlags::FITTING_POLICY_SHRINK
        || policy == TabBarFlags::FITTING_POLICY_MIXED;

    if allow_shrink && total_ideal > avail_tabs {
        // Equal-share water-filling shrink (1:1 Dear ImGui style):
        // shorter tabs keep their full content width while wider tabs absorb the deficit.
        let mut remaining_count = count;
        let mut threshold = avail_tabs / (count as f32);

        // Iteratively lock tabs whose ideal width is already <= current fair share.
        for _ in 0..count {
            let mut locked_any = false;
            let mut next_budget = 0.0;
            let mut next_count = 0usize;
            for &w in out_widths.iter() {
                if w <= threshold {
                    next_budget += w;
                } else {
                    next_count += 1;
                }
            }
            let avail_for_wide = (avail_tabs - next_budget).max(0.0);
            if next_count > 0 && next_count != remaining_count {
                remaining_count = next_count;
                threshold = avail_for_wide / (remaining_count as f32);
                locked_any = true;
            }
            if !locked_any {
                break;
            }
        }

        let target_wide = threshold.max(min_w).floor();
        for w in out_widths.iter_mut() {
            if *w > target_wide {
                *w = target_wide;
            }
        }

        // For strict FITTING_POLICY_SHRINK, if min_w still overflows, scale uniformly down to >= 1px.
        if policy == TabBarFlags::FITTING_POLICY_SHRINK {
            let cur_sum: f32 = out_widths.iter().copied().sum();
            if cur_sum > avail_tabs && cur_sum > 0.0 && avail_tabs > 0.0 {
                let scale = avail_tabs / cur_sum;
                for w in out_widths.iter_mut() {
                    *w = (*w * scale).floor().max(1.0);
                }
            }
        }
    }

    let sum_widths: f32 = out_widths.iter().copied().sum();
    sum_widths + total_spacing
}

/// Stably partitions `tabs` into `[LEADING..., normal..., TRAILING...]` order
/// matching Dear ImGui's `TabBarLayout` section grouping.
pub fn tab_bar_process_sections(tabs: &mut [TabItem]) {
    tabs.sort_by_key(|t| t.section_index());
}

/// Computes a drag-to-reorder swap delta (`-1`, `0`, or `+1`) for tab `src_idx`.
///
/// Uses Dear ImGui's anti-oscillation threshold based on `min(src.width, dst.width) * 0.5`
/// so swapping unequal-width tabs never ping-pongs on the next frame.
/// Respects [`TabItemFlags::NO_REORDER`] and section boundaries (`LEADING`/`TRAILING`).
pub fn tab_bar_calc_reorder_target(
    tabs: &[TabItem],
    src_idx: usize,
    mouse_x: f32,
    strip_origin_x: f32,
    scroll_offset: f32,
) -> i16 {
    if src_idx >= tabs.len() {
        return 0;
    }
    let src = &tabs[src_idx];
    if src.flags.contains(TabItemFlags::NO_REORDER) || src.flags.contains(TabItemFlags::BUTTON) {
        return 0;
    }
    let src_sec = src.section_index();
    let local_mouse_x = mouse_x - strip_origin_x + scroll_offset;

    // Check swap left.
    if src_idx > 0 {
        let dst = &tabs[src_idx - 1];
        if dst.section_index() == src_sec
            && !dst.flags.contains(TabItemFlags::NO_REORDER)
            && !dst.flags.contains(TabItemFlags::BUTTON)
        {
            let min_w = src.width.min(dst.width);
            let threshold = dst.offset + min_w * 0.5;
            if local_mouse_x < threshold {
                return -1;
            }
        }
    }

    // Check swap right.
    if src_idx + 1 < tabs.len() {
        let dst = &tabs[src_idx + 1];
        if dst.section_index() == src_sec
            && !dst.flags.contains(TabItemFlags::NO_REORDER)
            && !dst.flags.contains(TabItemFlags::BUTTON)
        {
            let min_w = src.width.min(dst.width);
            let dst_max_x = dst.offset + dst.width;
            let threshold = dst_max_x - min_w * 0.5;
            if local_mouse_x > threshold {
                return 1;
            }
        }
    }

    0
}

/// Queues a manual reorder request matching `ImGui::TabBarQueueReorder`.
pub fn tab_bar_queue_reorder(tb: &mut TabBarExt, tab_id: Id, offset: i16) {
    if offset == 0 || !tb.flags.contains(TabBarFlags::REORDERABLE) {
        return;
    }
    tb.reorder_request_tab_id = tab_id;
    tb.reorder_request_offset = offset;
}

/// Evaluates pointer position for a dragged tab and queues a reorder swap if crossed
/// (`ImGui::TabBarQueueReorderFromMousePos`).
pub fn tab_bar_queue_reorder_from_mouse_pos(tb: &mut TabBarExt, tab_idx: usize, mouse_pos: Vec2) {
    if !tb.flags.contains(TabBarFlags::REORDERABLE) || tab_idx >= tb.tabs.len() {
        return;
    }
    let dir = tab_bar_calc_reorder_target(
        &tb.tabs,
        tab_idx,
        mouse_pos.x,
        tb.scrolling_rect_min_x,
        tb.scrolling_anim,
    );
    if dir != 0 {
        tb.reorder_request_tab_id = tb.tabs[tab_idx].id;
        tb.reorder_request_offset = dir;
    }
}

/// Applies any queued reorder request within section boundaries (`ImGui::TabBarProcessReorder`).
///
/// Returns `true` if a swap occurred.
pub fn tab_bar_process_reorder(tb: &mut TabBarExt) -> bool {
    let tab_id = tb.reorder_request_tab_id;
    let offset = tb.reorder_request_offset;
    tb.reorder_request_tab_id = Id::INVALID;
    tb.reorder_request_offset = 0;

    if !tab_id.is_valid() || offset == 0 {
        return false;
    }
    let Some(src_idx) = tab_bar_find_tab_by_id(tb, tab_id) else {
        return false;
    };
    let src_sec = tb.tabs[src_idx].section_index();
    if tb.tabs[src_idx].flags.contains(TabItemFlags::NO_REORDER)
        || tb.tabs[src_idx].flags.contains(TabItemFlags::BUTTON)
    {
        return false;
    }

    let target_i = (src_idx as isize) + (offset as isize);
    if target_i < 0 || (target_i as usize) >= tb.tabs.len() {
        return false;
    }
    let dst_idx = target_i as usize;

    // Ensure every crossed tab belongs to the same section and allows reordering.
    let (lo, hi) = if src_idx < dst_idx {
        (src_idx + 1, dst_idx)
    } else {
        (dst_idx, src_idx - 1)
    };
    for tab in &tb.tabs[lo..=hi] {
        if tab.section_index() != src_sec
            || tab.flags.contains(TabItemFlags::NO_REORDER)
            || tab.flags.contains(TabItemFlags::BUTTON)
        {
            return false;
        }
    }

    let item = tb.tabs.remove(src_idx);
    tb.tabs.insert(dst_idx, item);
    tb.want_layout = true;
    true
}

/// Recomputes tab offsets, fitted widths, overflow buttons, and clamped scroll bounds.
///
/// Reuses `tb`'s internal scratch buffers for zero heap allocations after warmup.
pub fn tab_bar_layout(tb: &mut TabBarExt, _font_size: f32) {
    let mut ideal_scratch = core::mem::take(&mut tb.ideal_widths);
    tab_bar_layout_with_scratch(tb, &mut ideal_scratch);
    tb.ideal_widths = ideal_scratch;
}

/// Zero-allocation version of [`tab_bar_layout`] operating with caller-provided scratch buffer.
///
/// After warmup, repeated calls perform zero heap allocations.
pub fn tab_bar_layout_with_scratch(
    tb: &mut TabBarExt,
    ideal_scratch: &mut Vec<f32>,
) {
    tab_bar_process_reorder(tb);
    tab_bar_process_sections(&mut tb.tabs);

    let count = tb.tabs.len();
    tb.tabs_active_count = count as i32;
    let total_spacing = TAB_BAR_TAB_SPACING * (count.saturating_sub(1) as f32);

    ideal_scratch.clear();
    let mut ideal_sum = 0.0;
    for t in &tb.tabs {
        let w = if t.requested_width > 0.0 {
            t.requested_width
        } else {
            t.content_width.max(1.0)
        };
        ideal_scratch.push(w);
        ideal_sum += w;
    }
    tb.width_all_tabs_ideal = ideal_sum + total_spacing;

    let initial_overflow = calc_tab_bar_overflow_layout(
        tb.bar_rect,
        tb.flags,
        tb.width_all_tabs_ideal,
        tb.tab_height,
        tb.scrolling_target,
    );

    let total_fitted = calc_tab_bar_fitting_widths(
        ideal_scratch,
        initial_overflow.scrolling_rect_width,
        tb.tab_min_width,
        tb.tab_max_width,
        TAB_BAR_TAB_SPACING,
        tb.flags,
        &mut tb.temp_widths,
    );

    let mut x = 0.0f32;
    for (i, t) in tb.tabs.iter_mut().enumerate() {
        let w = tb.temp_widths.get(i).copied().unwrap_or(t.content_width.max(1.0));
        t.offset = x;
        t.width = w;
        t.index_during_layout = i as i16;
        x += w + TAB_BAR_TAB_SPACING;
    }

    tb.width_all_tabs = total_fitted;
    tb.curr_tabs_contents_width = total_fitted;

    let overflow = calc_tab_bar_overflow_layout(
        tb.bar_rect,
        tb.flags,
        tb.width_all_tabs,
        tb.tab_height,
        tb.scrolling_anim,
    );
    tb.scrolling_rect_min_x = overflow.scrolling_rect_min_x;
    tb.scrolling_rect_max_x = overflow.scrolling_rect_max_x;
    tb.separator_min_x = tb.bar_rect.min.x;
    tb.separator_max_x = tb.bar_rect.max.x;
    tb.scrolling_target =
        tab_bar_scroll_clamp(overflow.scrolling_rect_width, tb.width_all_tabs, tb.scrolling_target);
    tb.scrolling_anim =
        tab_bar_scroll_clamp(overflow.scrolling_rect_width, tb.width_all_tabs, tb.scrolling_anim);
    tb.scrolling_rect_prev_width = overflow.scrolling_rect_width;
    tb.overflow_layout = overflow;
    tb.want_layout = false;
}

// ---------------------------------------------------------------------------
// Low-level drawing helpers (close X, unsaved dot, arrow buttons)
// ---------------------------------------------------------------------------

/// Renders a tab's close `X` or `UNSAVED_DOCUMENT` dot matching Dear ImGui's
/// `TabItemLabelAndCloseButton` / `ImGui::CloseButton`.
#[allow(clippy::too_many_arguments)]
pub fn render_tab_close_or_unsaved_button(
    dl: &mut DrawList,
    bb: Rect,
    glyph_col: u32,
    hovered: bool,
    held: bool,
    hover_bg_col: u32,
    active_bg_col: u32,
    show_unsaved_dot: bool,
    show_close_x: bool,
) {
    let center = bb.center().floor();
    let radius = (bb.width().min(bb.height()) * 0.5 - 1.0).max(2.0);

    if show_close_x && (hovered || held) {
        let bg = if held { active_bg_col } else { hover_bg_col };
        dl.add_circle_filled(center, radius, bg);
    }

    if show_unsaved_dot {
        let dot_r = (radius * 0.5).max(2.0);
        dl.add_circle_filled(center, dot_r, glyph_col);
    } else if show_close_x {
        let cross_extent = (radius * 0.5).max(2.0).floor();
        let p0 = Vec2::new(center.x - cross_extent, center.y - cross_extent);
        let p1 = Vec2::new(center.x + cross_extent, center.y + cross_extent);
        let p2 = Vec2::new(center.x - cross_extent, center.y + cross_extent);
        let p3 = Vec2::new(center.x + cross_extent, center.y - cross_extent);
        dl.add_line(p0, p1, glyph_col, 1.5);
        dl.add_line(p2, p3, glyph_col, 1.5);
    }
}

/// Renders a directional arrow button (`<`, `>`, or `v`) for tab bar overflow scrolling
/// or the tab list dropdown popup.
pub fn render_tab_arrow_button(
    dl: &mut DrawList,
    bb: Rect,
    dir: Direction,
    bg_col: u32,
    arrow_col: u32,
    rounding: f32,
) {
    if (Color::from_u32(bg_col).a()) > 0 {
        dl.add_rect_filled_ex(bb.min, bb.max, bg_col, rounding, DrawFlags::ROUND_CORNERS_TOP);
    }

    let c = bb.center();
    let r = (bb.width().min(bb.height()) * 0.25).max(2.5);
    let (a, b, d) = match dir {
        Direction::Left => (
            Vec2::new(c.x - r * 0.65, c.y),
            Vec2::new(c.x + r * 0.65, c.y - r),
            Vec2::new(c.x + r * 0.65, c.y + r),
        ),
        Direction::Right => (
            Vec2::new(c.x + r * 0.65, c.y),
            Vec2::new(c.x - r * 0.65, c.y + r),
            Vec2::new(c.x - r * 0.65, c.y - r),
        ),
        Direction::Up => (
            Vec2::new(c.x, c.y - r * 0.65),
            Vec2::new(c.x + r, c.y + r * 0.65),
            Vec2::new(c.x - r, c.y + r * 0.65),
        ),
        Direction::Down | Direction::None => (
            Vec2::new(c.x, c.y + r * 0.65),
            Vec2::new(c.x - r, c.y - r * 0.65),
            Vec2::new(c.x + r, c.y - r * 0.65),
        ),
    };
    dl.add_triangle_filled(a, b, d, arrow_col);
}

// ---------------------------------------------------------------------------
// Immediate-mode extended TabBar API (_ext / _ex pairs)
// ---------------------------------------------------------------------------

/// Begins an extended tab bar with flags (`ImGui::BeginTabBar`).
///
/// Pair every `true` return with [`end_tab_bar_ext`].
pub fn begin_tab_bar_ext(
    ctx: &mut Context,
    tb: &mut TabBarExt,
    str_id: &str,
    mut flags: TabBarFlags,
) -> bool {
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
    if (flags & TabBarFlags::FITTING_POLICY_MASK).is_empty() {
        flags.insert(TabBarFlags::FITTING_POLICY_DEFAULT);
    }

    let avail_w = ctx.get_content_region_avail().x.max(1.0);
    let tab_h = ctx.get_frame_height();
    let frame_count = ctx.frame_count;
    let dt = ctx.io.delta_time;

    // Reset state if caller reused struct for a different ID.
    if tb.id != id {
        *tb = TabBarExt::new(id);
    }

    // Prune tabs not seen in the previous frame (matches Dear ImGui).
    if tb.last_frame_visible >= 0 && frame_count > tb.last_frame_visible + 1 {
        tb.scrolling_anim = 0.0;
        tb.scrolling_target = 0.0;
    }

    tb.flags = flags;
    tb.bar_rect_prev = tb.bar_rect;
    tb.bar_rect = Rect::from_pos_size(pos, Vec2::new(avail_w, tab_h));
    tb.tab_height = tab_h;
    tb.frame_padding = ctx.style.frame_padding;
    tb.item_spacing_y = ctx.style.item_spacing.y;
    tb.backup_cursor_pos = pos;
    tb.backup_clip_rect = clip_rect;
    tb.last_frame_visible = frame_count;
    tb.visible_tab_was_submitted = false;
    tb.tabs_added_new = false;
    tb.begin_count = 0;

    // Commit deferred selection switch before rendering any tab body this frame.
    if tb.next_selected_tab_id.is_valid() {
        tb.selected_tab_id = tb.next_selected_tab_id;
        tb.next_selected_tab_id = Id::INVALID;
        tb.last_frame_selected = frame_count;
    }
    tb.visible_tab_id = tb.selected_tab_id;

    // Layout tabs from previous frame's measured widths (zero heap alloc after warmup).
    tab_bar_layout(tb, ctx.fonts.font_size);

    // Advance smooth scroll animation.
    let view_w = tb.overflow_layout.scrolling_rect_width.max(1.0);
    tb.scrolling_speed = view_w * TAB_SCROLL_SPEED_FACTOR;
    tb.scrolling_anim =
        tab_bar_step_scroll_anim(tb.scrolling_anim, tb.scrolling_target, tb.scrolling_speed, dt);
    tb.scrolling_anim = tab_bar_scroll_clamp(view_w, tb.width_all_tabs, tb.scrolling_anim);

    // Handle tab-list popup button (left edge).
    let list_popup_id = hash_str(b"##TabListPopup", tb.id.raw());
    if let Some(list_bb) = tb.overflow_layout.list_button_rect {
        let list_id = hash_str(b"##TabListBtn", tb.id.raw());
        let (pressed, hovered, held) =
            button_behavior(ctx, list_bb, list_id, ButtonFlags::PRESSED_ON_CLICK);
        if pressed {
            ctx.open_popup_id(list_popup_id);
        }
        let bg_col = if held {
            ctx.get_color_u32(Col::ButtonActive)
        } else if hovered {
            ctx.get_color_u32(Col::ButtonHovered)
        } else {
            ctx.get_color_u32(Col::Tab)
        };
        let arrow_col = ctx.get_color_u32(Col::Text);
        let rounding = ctx.style.tab_rounding;
        render_tab_arrow_button(
            &mut ctx.draw_lists[dl_idx],
            list_bb,
            Direction::Down,
            bg_col,
            arrow_col,
            rounding,
        );
    }

    // Handle overflow scroll buttons (< and > on right edge).
    let rounding = ctx.style.tab_rounding;
    if let Some(left_bb) = tb.overflow_layout.scroll_left_rect {
        let enabled = tb.overflow_layout.can_scroll_left;
        let left_id = hash_str(b"##TabScrollLeft", tb.id.raw());
        let (pressed, hovered, held) = if enabled {
            button_behavior(ctx, left_bb, left_id, ButtonFlags::PRESSED_ON_CLICK)
        } else {
            (false, false, false)
        };
        if pressed {
            tb.scrolling_target = tab_bar_calc_scroll_step(
                &tb.tabs,
                tb.overflow_layout.scrolling_rect_width,
                tb.width_all_tabs,
                tb.scrolling_target,
                -1,
            );
        }
        let bg_col = if held && enabled {
            ctx.get_color_u32(Col::ButtonActive)
        } else if hovered && enabled {
            ctx.get_color_u32(Col::ButtonHovered)
        } else {
            ctx.get_color_u32(Col::Tab)
        };
        let arrow_col = ctx.get_color_u32(if enabled { Col::Text } else { Col::TextDisabled });
        render_tab_arrow_button(
            &mut ctx.draw_lists[dl_idx],
            left_bb,
            Direction::Left,
            bg_col,
            arrow_col,
            rounding,
        );
    }
    if let Some(right_bb) = tb.overflow_layout.scroll_right_rect {
        let enabled = tb.overflow_layout.can_scroll_right;
        let right_id = hash_str(b"##TabScrollRight", tb.id.raw());
        let (pressed, hovered, held) = if enabled {
            button_behavior(ctx, right_bb, right_id, ButtonFlags::PRESSED_ON_CLICK)
        } else {
            (false, false, false)
        };
        if pressed {
            tb.scrolling_target = tab_bar_calc_scroll_step(
                &tb.tabs,
                tb.overflow_layout.scrolling_rect_width,
                tb.width_all_tabs,
                tb.scrolling_target,
                1,
            );
        }
        let bg_col = if held && enabled {
            ctx.get_color_u32(Col::ButtonActive)
        } else if hovered && enabled {
            ctx.get_color_u32(Col::ButtonHovered)
        } else {
            ctx.get_color_u32(Col::Tab)
        };
        let arrow_col = ctx.get_color_u32(if enabled { Col::Text } else { Col::TextDisabled });
        render_tab_arrow_button(
            &mut ctx.draw_lists[dl_idx],
            right_bb,
            Direction::Right,
            bg_col,
            arrow_col,
            rounding,
        );
    }

    // Horizontal mouse-wheel scrolling over the tab strip when overflowing.
    if tb.overflow_layout.is_overflowing && tb.bar_rect.contains(ctx.io.mouse_pos) {
        let wheel = if ctx.io.mouse_wheel_h.abs() > 0.0 {
            ctx.io.mouse_wheel_h
        } else {
            ctx.io.mouse_wheel
        };
        if wheel != 0.0 {
            let step = wheel * (tb.tab_height * 2.0);
            tb.scrolling_target = tab_bar_scroll_clamp(
                tb.overflow_layout.scrolling_rect_width,
                tb.width_all_tabs,
                tb.scrolling_target - step,
            );
        }
    }

    // Draw baseline separator beneath the tab strip.
    let border_col = ctx.get_color_u32(Col::TabSelected);
    ctx.draw_lists[dl_idx].add_line(
        Vec2::new(pos.x, pos.y + tab_h),
        Vec2::new(pos.x + avail_w, pos.y + tab_h),
        border_col,
        2.0,
    );

    // Emit tab-list dropdown popup if open.
    if ctx.is_popup_open_id(list_popup_id) {
        let popup_pos = Vec2::new(tb.bar_rect.min.x, tb.bar_rect.max.y);
        ctx.set_next_window_pos(popup_pos, Cond::ALWAYS);
        if ctx.begin_popup_ex_id(list_popup_id, "##TabListPopup", WindowFlags::NONE) {
            let mut label_buf: StackFmt<128> = StackFmt::new();
            let mut chosen: Option<(Id, f32, f32)> = None;
            for i in 0..tb.tabs.len() {
                let (tid, t_off, t_w, name_off, name_len) = {
                    let t = &tb.tabs[i];
                    (t.id, t.offset, t.width, t.name_offset, t.name_len)
                };
                let selected = tid == tb.selected_tab_id;
                label_buf.clear();
                let end = (name_off + name_len).min(tb.tabs_names.len());
                let start = name_off.min(end);
                if let Ok(s) = core::str::from_utf8(&tb.tabs_names[start..end]) {
                    let _ = write!(label_buf, "{}", find_rendered_text_end(s));
                }
                if selectable_ex(ctx, label_buf.as_str(), selected, Vec2::new(160.0, 0.0)) {
                    chosen = Some((tid, t_off, t_w));
                    ctx.close_current_popup();
                }
            }
            if let Some((tid, t_off, t_w)) = chosen {
                tb.next_selected_tab_id = tid;
                let margin = tb.overflow_layout.scrolling_rect_width * TAB_SCROLL_MARGIN_RATIO;
                tb.scrolling_target = tab_bar_scroll_to_tab(
                    t_off,
                    t_w,
                    tb.overflow_layout.scrolling_rect_width,
                    tb.width_all_tabs,
                    tb.scrolling_target,
                    margin,
                );
            }
            ctx.end_popup();
        }
    }

    // Push clip rect for scrollable tab items.
    let strip_clip = Rect::from_coords(
        tb.scrolling_rect_min_x,
        tb.bar_rect.min.y,
        tb.scrolling_rect_max_x,
        tb.bar_rect.max.y,
    );
    ctx.draw_lists[dl_idx].push_clip_rect(strip_clip.min, strip_clip.max, true);
    true
}

/// Ends an extended tab bar scope (`ImGui::EndTabBar`).
pub fn end_tab_bar_ext(ctx: &mut Context, tb: &mut TabBarExt) {
    let dl_idx = ctx.current_window().draw_list_idx;
    ctx.draw_lists[dl_idx].pop_clip_rect();

    // Remove tabs that were closed this frame or never submitted during the frame.
    let frame_count = ctx.frame_count;
    let mut i = 0;
    while i < tb.tabs.len() {
        let should_remove = tb.tabs[i].want_close || tb.tabs[i].last_frame_visible < frame_count;
        if should_remove {
            tab_bar_close_tab(tb, i);
        } else {
            i += 1;
        }
    }

    // Clear drag tracking when primary mouse button is released.
    if tb.dragging_tab_id.is_valid() && !ctx.io.mouse_down[MouseButton::Left.index()] {
        tb.dragging_tab_id = Id::INVALID;
    }

    // If no selected tab remains and tabs exist, auto-select the first tab.
    if !tb.selected_tab_id.is_valid()
        && !tb.next_selected_tab_id.is_valid()
        && let Some(first) = tb.tabs.first()
    {
        tb.selected_tab_id = first.id;
    }

    // Advance layout cursor beneath the tab bar.
    let bar_rect = tb.bar_rect;
    let spacing_y = tb.item_spacing_y;
    let win = ctx.current_window_mut();
    win.dc.cursor_pos = Vec2::new(bar_rect.min.x, bar_rect.max.y + spacing_y + 1.0);
    win.dc.cursor_max_pos.x = win.dc.cursor_max_pos.x.max(bar_rect.max.x);
    win.dc.cursor_max_pos.y = win.dc.cursor_max_pos.y.max(win.dc.cursor_pos.y);
}

/// Renders an extended tab item supporting close buttons, unsaved document dot,
/// drag-to-reorder, sections (`LEADING` / `TRAILING`), and overflow clipping
/// (`ImGui::BeginTabItem`).
///
/// Returns `true` when this tab is currently selected; pair with [`end_tab_item_ext`].
pub fn begin_tab_item_ext(
    ctx: &mut Context,
    tb: &mut TabBarExt,
    label: &str,
    mut open: Option<&mut bool>,
    mut flags: TabItemFlags,
) -> bool {
    if let Some(ref is_open) = open
        && !**is_open
    {
        return false;
    }

    let id = hash_str(label.as_bytes(), tb.id.raw());
    if open.is_none() {
        flags.insert(TabItemFlags::NO_CLOSE_BUTTON);
    }

    let frame_count = ctx.frame_count;
    let tab_idx = if let Some(idx) = tab_bar_find_tab_by_id(tb, id) {
        idx
    } else {
        let idx = tb.tabs.len();
        let mut item = TabItem::new(id);
        item.flags = flags;
        tb.tabs.push(item);
        tb.tabs_added_new = true;
        if tb.flags.contains(TabBarFlags::AUTO_SELECT_NEW_TABS) && idx > 0 {
            tb.next_selected_tab_id = id;
        }
        idx
    };

    tb.store_tab_name(tab_idx, label);

    let visible = find_rendered_text_end(label);
    let label_sz = ctx.fonts.calc_text_size(visible);
    let fp = ctx.style.frame_padding;
    let inner_spacing_x = ctx.style.item_inner_spacing.x;
    let font_size = ctx.fonts.font_size;
    let has_close_slot =
        open.is_some() || flags.contains(TabItemFlags::UNSAVED_DOCUMENT);
    let content_w = tab_bar_calc_tab_base_width(
        label_sz.x,
        has_close_slot,
        fp.x,
        inner_spacing_x,
        font_size,
    );

    let order = tb.begin_count;
    tb.begin_count += 1;

    // Update persistent tab metadata.
    let (tab_offset, tab_width) = {
        let t = &mut tb.tabs[tab_idx];
        t.flags = flags;
        t.last_frame_visible = frame_count;
        t.content_width = content_w;
        t.begin_order = order;
        t.want_close = false;
        if tb.pending_close_id == id {
            t.want_close = true;
            tb.pending_close_id = Id::INVALID;
        }
        if t.width <= 0.0 {
            // Brand new tab before its first layout pass: place it at end of strip.
            t.width = content_w;
            t.offset = tb.curr_tabs_contents_width;
            tb.curr_tabs_contents_width += content_w + TAB_BAR_TAB_SPACING;
        }
        (t.offset, t.width)
    };

    // Handle programmatic selection request.
    if flags.contains(TabItemFlags::SET_SELECTED) {
        tb.selected_tab_id = id;
        tb.next_selected_tab_id = Id::INVALID;
        let margin = tb.overflow_layout.scrolling_rect_width * TAB_SCROLL_MARGIN_RATIO;
        tb.scrolling_target = tab_bar_scroll_to_tab(
            tab_offset,
            tab_width,
            tb.overflow_layout.scrolling_rect_width,
            tb.width_all_tabs,
            tb.scrolling_target,
            margin,
        );
    }
    // Auto-select first tab if nothing is selected yet.
    if !tb.selected_tab_id.is_valid() {
        tb.selected_tab_id = id;
    }

    let selected = tb.selected_tab_id == id;
    let strip_x = tb.scrolling_rect_min_x - tb.scrolling_anim;
    let bb = Rect::from_pos_size(
        Vec2::new(strip_x + tab_offset, tb.bar_rect.min.y),
        Vec2::new(tab_width, tb.tab_height),
    );
    let strip_clip = Rect::from_coords(
        tb.scrolling_rect_min_x,
        tb.bar_rect.min.y,
        tb.scrolling_rect_max_x,
        tb.bar_rect.max.y,
    );
    let is_visible = bb.overlaps(strip_clip);

    let mut close_clicked = false;

    if is_visible {
        // Reserve close button rect first so it receives priority on click.
        let close_bb = calc_tab_close_button_rect(bb, fp, font_size);
        let close_id = hash_str(b"##close", id.raw());
        let has_close_btn = open.is_some() && !flags.contains(TabItemFlags::NO_CLOSE_BUTTON);
        let mut close_hovered = false;
        let mut close_held = false;

        if has_close_btn {
            let (cp, ch, cheld) =
                button_behavior(ctx, close_bb, close_id, ButtonFlags::PRESSED_ON_CLICK_RELEASE);
            close_clicked = cp;
            close_hovered = ch;
            close_held = cheld;
        }

        // Main tab button interaction (select + drag start).
        let (pressed, tab_hov, tab_held) =
            button_behavior(ctx, bb, id, ButtonFlags::PRESSED_ON_CLICK);
        let hovered = tab_hov || close_hovered;
        let held = tab_held;

        if pressed && !close_hovered {
            tb.next_selected_tab_id = id;
            let margin = tb.overflow_layout.scrolling_rect_width * TAB_SCROLL_MARGIN_RATIO;
            tb.scrolling_target = tab_bar_scroll_to_tab(
                tab_offset,
                tab_width,
                tb.overflow_layout.scrolling_rect_width,
                tb.width_all_tabs,
                tb.scrolling_target,
                margin,
            );
            if tb.flags.contains(TabBarFlags::REORDERABLE)
                && !flags.contains(TabItemFlags::NO_REORDER)
            {
                tb.dragging_tab_id = id;
                tb.dragging_tab_start_mouse_x = ctx.io.mouse_pos.x;
            }
        }

        // Drag-to-reorder swap evaluation while held.
        if held
            && tb.dragging_tab_id == id
            && tb.flags.contains(TabBarFlags::REORDERABLE)
            && !flags.contains(TabItemFlags::NO_REORDER)
            && ctx.io.is_mouse_dragging(MouseButton::Left, -1.0)
        {
            tab_bar_queue_reorder_from_mouse_pos(tb, tab_idx, ctx.io.mouse_pos);
        }

        // Middle-click to close.
        let allow_mid_close = has_close_btn
            && !tb.flags.contains(TabBarFlags::NO_CLOSE_WITH_MIDDLE_MOUSE_BUTTON)
            && !flags.contains(TabItemFlags::NO_CLOSE_WITH_MIDDLE_MOUSE_BUTTON);
        if allow_mid_close
            && hovered
            && ctx.io.mouse_clicked[MouseButton::Middle.index()]
        {
            close_clicked = true;
        }

        // Draw tab background & optional overline.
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

        // Draw label (shifted left slightly when a close/unsaved slot is visible).
        let text_avail_w = if has_close_slot {
            (bb.width() - fp.x * 2.0 - inner_spacing_x - font_size).max(0.0)
        } else {
            (bb.width() - fp.x * 2.0).max(0.0)
        };
        let text_x = bb.min.x + fp.x + ((text_avail_w - label_sz.x).max(0.0) * 0.5);
        let text_pos = Vec2::new(text_x, bb.min.y + fp.y).floor();
        let label_clip = Rect::from_coords(
            bb.min.x,
            bb.min.y,
            if has_close_slot {
                (close_bb.min.x - 1.0).max(bb.min.x)
            } else {
                bb.max.x
            },
            bb.max.y,
        );
        ctx.draw_lists[dl_idx].push_clip_rect(label_clip.min, label_clip.max, true);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, text_pos, text_col, visible);
        ctx.draw_lists[dl_idx].pop_clip_rect();

        // Draw unsaved dot or close X button matching Dear ImGui semantics.
        let is_unsaved = flags.contains(TabItemFlags::UNSAVED_DOCUMENT);
        let show_close_x = has_close_btn && (hovered || selected || !is_unsaved);
        let show_unsaved_dot = is_unsaved && !(has_close_btn && hovered);
        if show_close_x || show_unsaved_dot {
            let hover_bg = ctx.get_color_u32(Col::ButtonHovered);
            let active_bg = ctx.get_color_u32(Col::ButtonActive);
            render_tab_close_or_unsaved_button(
                &mut ctx.draw_lists[dl_idx],
                close_bb,
                text_col,
                close_hovered,
                close_held,
                hover_bg,
                active_bg,
                show_unsaved_dot,
                show_close_x && !show_unsaved_dot,
            );
        }
    }

    if close_clicked || tb.tabs[tab_idx].want_close {
        tb.tabs[tab_idx].want_close = true;
        if let Some(is_open) = open.as_mut() {
            **is_open = false;
        }
    }

    tb.last_tab_item_idx = tab_idx as i16;

    if selected && !tb.tabs[tab_idx].want_close {
        tb.visible_tab_was_submitted = true;
        tb.tabs[tab_idx].last_frame_selected = frame_count;
        if !flags.contains(TabItemFlags::NO_PUSH_ID) {
            ctx.push_id_str(label);
            tb.tabs[tab_idx].pushed_id = true;
        } else {
            tb.tabs[tab_idx].pushed_id = false;
        }
        let bar_rect = tb.bar_rect;
        let spacing_y = tb.item_spacing_y;
        let win = ctx.current_window_mut();
        win.dc.cursor_pos = Vec2::new(bar_rect.min.x, bar_rect.max.y + spacing_y + 1.0);
        true
    } else {
        false
    }
}

/// Closes a selected extended tab item scope (`ImGui::EndTabItem`).
pub fn end_tab_item_ext(ctx: &mut Context, tb: &mut TabBarExt) {
    if tb.last_tab_item_idx >= 0 {
        let idx = tb.last_tab_item_idx as usize;
        if let Some(tab) = tb.tabs.get_mut(idx)
            && tab.pushed_id
        {
            tab.pushed_id = false;
            ctx.pop_id();
        }
    }
    let max_y = ctx.current_window().dc.cursor_max_pos.y;
    tb.bar_rect.max.y = tb.bar_rect.max.y.max(max_y);
}

/// Emits a non-selectable button-like item inside a tab bar (such as a trailing `+`
/// add-tab button), matching `ImGui::TabItemButton`.
pub fn tab_item_button_ext(
    ctx: &mut Context,
    tb: &mut TabBarExt,
    label: &str,
    flags: TabItemFlags,
) -> bool {
    let id = hash_str(label.as_bytes(), tb.id.raw());
    let btn_flags = flags | TabItemFlags::BUTTON | TabItemFlags::NO_CLOSE_BUTTON | TabItemFlags::NO_REORDER;
    let frame_count = ctx.frame_count;

    let tab_idx = if let Some(idx) = tab_bar_find_tab_by_id(tb, id) {
        idx
    } else {
        let idx = tb.tabs.len();
        let mut item = TabItem::new(id);
        item.flags = btn_flags;
        tb.tabs.push(item);
        idx
    };
    tb.store_tab_name(tab_idx, label);

    let visible = find_rendered_text_end(label);
    let label_sz = ctx.fonts.calc_text_size(visible);
    let fp = ctx.style.frame_padding;
    let content_w = (label_sz.x + fp.x * 2.0).max(tb.tab_height);

    let (tab_offset, tab_width) = {
        let t = &mut tb.tabs[tab_idx];
        t.flags = btn_flags;
        t.last_frame_visible = frame_count;
        t.content_width = content_w;
        t.want_close = false;
        if t.width <= 0.0 {
            t.width = content_w;
            t.offset = tb.curr_tabs_contents_width;
            tb.curr_tabs_contents_width += content_w + TAB_BAR_TAB_SPACING;
        }
        (t.offset, t.width)
    };

    let strip_x = tb.scrolling_rect_min_x - tb.scrolling_anim;
    let bb = Rect::from_pos_size(
        Vec2::new(strip_x + tab_offset, tb.bar_rect.min.y),
        Vec2::new(tab_width, tb.tab_height),
    );
    let (pressed, hovered, held) = button_behavior(ctx, bb, id, ButtonFlags::PRESSED_ON_CLICK_RELEASE);

    let bg_col = ctx.get_color_u32(if held && hovered {
        Col::ButtonActive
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
    let text_pos = Vec2::new(
        bb.min.x + (bb.width() - label_sz.x) * 0.5,
        bb.min.y + fp.y,
    )
    .floor();
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, text_pos, text_col, visible);

    pressed
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tab(id: u32, offset: f32, width: f32, flags: TabItemFlags) -> TabItem {
        let mut t = TabItem::new(Id(id));
        t.offset = offset;
        t.width = width;
        t.content_width = width;
        t.flags = flags;
        t
    }

    #[test]
    fn flags_bits_and_default_fitting_policy() {
        assert_eq!(TabBarFlags::NONE.fitting_policy(), TabBarFlags::FITTING_POLICY_MIXED);
        assert_eq!(
            TabBarFlags::FITTING_POLICY_SHRINK.fitting_policy(),
            TabBarFlags::FITTING_POLICY_SHRINK
        );
        assert_eq!(
            (TabBarFlags::REORDERABLE | TabBarFlags::FITTING_POLICY_SCROLL).fitting_policy(),
            TabBarFlags::FITTING_POLICY_SCROLL
        );
        assert!(TabBarFlags::FITTING_POLICY_MASK.contains(TabBarFlags::FITTING_POLICY_MIXED));
        assert!(TabBarFlags::FITTING_POLICY_MASK.contains(TabBarFlags::FITTING_POLICY_SHRINK));
        assert!(TabBarFlags::FITTING_POLICY_MASK.contains(TabBarFlags::FITTING_POLICY_SCROLL));

        assert_eq!(calc_tab_section_index(TabItemFlags::LEADING), 0);
        assert_eq!(calc_tab_section_index(TabItemFlags::NONE), 1);
        assert_eq!(calc_tab_section_index(TabItemFlags::TRAILING), 2);
    }

    #[test]
    fn tab_base_and_close_button_geometry() {
        let w_plain = tab_bar_calc_tab_base_width(60.0, false, 4.0, 4.0, 13.0);
        let w_close = tab_bar_calc_tab_base_width(60.0, true, 4.0, 4.0, 13.0);
        assert_eq!(w_plain, 68.0);
        assert_eq!(w_close, 85.0);

        let tab_bb = Rect::from_pos_size(Vec2::new(10.0, 20.0), Vec2::new(100.0, 20.0));
        let close_bb = calc_tab_close_button_rect(tab_bb, Vec2::new(4.0, 3.0), 13.0);
        assert_eq!(close_bb.width(), 13.0);
        assert_eq!(close_bb.height(), 13.0);
        assert_eq!(close_bb.max.x, tab_bb.max.x - 4.0);
        assert!(tab_bb.contains_rect(close_bb));
    }

    #[test]
    fn overflow_layout_reserves_list_and_scroll_buttons() {
        let bar = Rect::from_pos_size(Vec2::new(0.0, 0.0), Vec2::new(200.0, 20.0));

        // Fits without scroll buttons.
        let fit = calc_tab_bar_overflow_layout(
            bar,
            TabBarFlags::TAB_LIST_POPUP_BUTTON,
            120.0,
            20.0,
            0.0,
        );
        assert!(fit.list_button_rect.is_some());
        assert!(fit.scroll_left_rect.is_none());
        assert!(fit.scroll_right_rect.is_none());
        assert!(!fit.is_overflowing);
        assert_eq!(fit.scrolling_max, 0.0);
        assert_eq!(fit.scrolling_rect_min_x, 21.0);
        assert_eq!(fit.scrolling_rect_max_x, 200.0);

        // Overflows with scroll buttons on right.
        let ovf = calc_tab_bar_overflow_layout(
            bar,
            TabBarFlags::TAB_LIST_POPUP_BUTTON,
            300.0,
            20.0,
            0.0,
        );
        assert!(ovf.is_overflowing);
        assert!(ovf.list_button_rect.is_some());
        assert!(ovf.scroll_left_rect.is_some());
        assert!(ovf.scroll_right_rect.is_some());
        assert!(!ovf.can_scroll_left);
        assert!(ovf.can_scroll_right);
        assert!(ovf.scrolling_max > 0.0);

        // At max scroll, right button disables and left button enables.
        let ovf_end = calc_tab_bar_overflow_layout(
            bar,
            TabBarFlags::TAB_LIST_POPUP_BUTTON,
            300.0,
            20.0,
            ovf.scrolling_max,
        );
        assert!(ovf_end.can_scroll_left);
        assert!(!ovf_end.can_scroll_right);

        // Disabled scroll buttons never allocate rects.
        let no_btns = calc_tab_bar_overflow_layout(
            bar,
            TabBarFlags::NO_TAB_LIST_SCROLLING_BUTTONS,
            300.0,
            20.0,
            10.0,
        );
        assert!(no_btns.list_button_rect.is_none());
        assert!(no_btns.scroll_left_rect.is_none());
        assert!(no_btns.scroll_right_rect.is_none());
        assert!(no_btns.is_overflowing);
    }

    #[test]
    fn fitting_policies_scroll_shrink_and_mixed() {
        let mut out = Vec::new();
        let ideal = [120.0, 40.0, 120.0];

        // SCROLL preserves ideal widths.
        let tot_scroll = calc_tab_bar_fitting_widths(
            &ideal,
            180.0,
            40.0,
            0.0,
            2.0,
            TabBarFlags::FITTING_POLICY_SCROLL,
            &mut out,
        );
        assert_eq!(out, vec![120.0, 40.0, 120.0]);
        assert_eq!(tot_scroll, 284.0);

        // MIXED shrinks wide tabs while keeping short tab untouched.
        let _ = calc_tab_bar_fitting_widths(
            &ideal,
            204.0, // avail_tabs = 200 -> 40 stays 40, two 120s share 160 => 80 each
            40.0,
            0.0,
            2.0,
            TabBarFlags::FITTING_POLICY_MIXED,
            &mut out,
        );
        assert_eq!(out, vec![80.0, 40.0, 80.0]);

        // MIXED stops shrinking at tab_min_width.
        let _ = calc_tab_bar_fitting_widths(
            &ideal,
            60.0,
            40.0,
            0.0,
            2.0,
            TabBarFlags::FITTING_POLICY_MIXED,
            &mut out,
        );
        assert_eq!(out, vec![40.0, 40.0, 40.0]);

        // SHRINK scales below min_width to force fit when requested.
        let tot_shrink = calc_tab_bar_fitting_widths(
            &ideal,
            64.0, // avail_tabs = 60
            40.0,
            0.0,
            2.0,
            TabBarFlags::FITTING_POLICY_SHRINK,
            &mut out,
        );
        assert!(tot_shrink <= 64.0);
        assert!(out.iter().all(|w| (1.0..40.0).contains(w)));
    }

    #[test]
    fn scroll_to_tab_animation_and_discrete_steps() {
        let tabs = [
            make_tab(1, 0.0, 80.0, TabItemFlags::NONE),
            make_tab(2, 82.0, 80.0, TabItemFlags::NONE),
            make_tab(3, 164.0, 80.0, TabItemFlags::NONE),
            make_tab(4, 246.0, 80.0, TabItemFlags::NONE),
        ];
        let total_w = 326.0;
        let view_w = 180.0;

        // Tab 4 is off the right edge -> scroll forward to reveal it with margin.
        let t_right = tab_bar_scroll_to_tab(246.0, 80.0, view_w, total_w, 0.0, 10.0);
        assert_eq!(t_right, 326.0 - view_w);

        // Tab 1 is off the left edge -> scroll back to 0.
        let t_left = tab_bar_scroll_to_tab(0.0, 80.0, view_w, total_w, t_right, 10.0);
        assert_eq!(t_left, 0.0);

        // Scroll step right/left hits tab boundaries.
        let step_r = tab_bar_calc_scroll_step(&tabs, view_w, total_w, 0.0, 1);
        assert_eq!(step_r, 64.0); // 244 - 180
        let step_l = tab_bar_calc_scroll_step(&tabs, view_w, total_w, step_r, -1);
        assert_eq!(step_l, 0.0);

        // Animation linear sweep clamps cleanly to target.
        assert_eq!(tab_bar_step_scroll_anim(0.0, 100.0, 200.0, 0.25), 50.0);
        assert_eq!(tab_bar_step_scroll_anim(80.0, 100.0, 200.0, 0.5), 100.0);
        assert_eq!(tab_bar_step_scroll_anim(100.0, 20.0, 200.0, 0.25), 50.0);
    }

    #[test]
    fn reorder_swap_unequal_widths_no_oscillation_and_sections() {
        // Unequal widths: A(40) at 0..40, B(120) at 42..162.
        let mut tabs = vec![
            make_tab(10, 0.0, 40.0, TabItemFlags::NONE),
            make_tab(20, 42.0, 120.0, TabItemFlags::NONE),
        ];

        // Mouse at x=100 is not yet past B's right-side swap threshold (162 - 20 = 142).
        assert_eq!(tab_bar_calc_reorder_target(&tabs, 0, 100.0, 0.0, 0.0), 0);
        // Mouse at x=145 triggers swap right.
        assert_eq!(tab_bar_calc_reorder_target(&tabs, 0, 145.0, 0.0, 0.0), 1);

        // Simulate swap -> B(120) at 0..120, A(40) at 122..162.
        tabs.swap(0, 1);
        tabs[0].offset = 0.0;
        tabs[1].offset = 122.0;
        // Same mouse position (145) must NOT swap back left (threshold = 0 + 20 = 20).
        assert_eq!(tab_bar_calc_reorder_target(&tabs, 1, 145.0, 0.0, 0.0), 0);

        // Section boundaries block swaps between LEADING, normal, and TRAILING.
        let mut tb = TabBarExt::new(Id(99));
        tb.flags = TabBarFlags::REORDERABLE;
        tb.tabs = vec![
            make_tab(1, 0.0, 50.0, TabItemFlags::LEADING),
            make_tab(2, 52.0, 50.0, TabItemFlags::NONE),
            make_tab(3, 104.0, 50.0, TabItemFlags::NONE),
            make_tab(4, 156.0, 50.0, TabItemFlags::TRAILING),
        ];
        // Normal tab cannot cross into LEADING.
        tab_bar_queue_reorder(&mut tb, Id(2), -1);
        assert!(!tab_bar_process_reorder(&mut tb));
        // Normal tab cannot cross into TRAILING.
        tab_bar_queue_reorder(&mut tb, Id(3), 1);
        assert!(!tab_bar_process_reorder(&mut tb));
        // Normal tabs swap cleanly with each other.
        tab_bar_queue_reorder(&mut tb, Id(2), 1);
        assert!(tab_bar_process_reorder(&mut tb));
        assert_eq!(tb.tabs[1].id, Id(3));
        assert_eq!(tb.tabs[2].id, Id(2));
    }

    #[test]
    fn close_tab_selects_neighbor_and_context_roundtrip() {
        let mut tb = TabBarExt::new(Id(1));
        tb.tabs = vec![
            make_tab(10, 0.0, 60.0, TabItemFlags::NONE),
            make_tab(20, 62.0, 60.0, TabItemFlags::NONE),
            make_tab(30, 124.0, 60.0, TabItemFlags::NONE),
        ];
        tb.selected_tab_id = Id(20);
        tab_bar_remove_tab(&mut tb, Id(20));
        assert_eq!(tb.selected_tab_id, Id(30));
        tab_bar_remove_tab(&mut tb, Id(30));
        assert_eq!(tb.selected_tab_id, Id(10));
        tab_bar_remove_tab(&mut tb, Id(10));
        assert_eq!(tb.selected_tab_id, Id::INVALID);

        // Full Context frame test with closeable tab and unsaved dot.
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let mut tb2 = TabBarExt::new(Id::INVALID);
        let mut open_a = true;
        let mut open_b = true;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(260.0, 180.0), Cond::ALWAYS);
        ctx.begin("ExtTabWin");
        assert!(begin_tab_bar_ext(
            &mut ctx,
            &mut tb2,
            "ExtTabs",
            TabBarFlags::REORDERABLE
                | TabBarFlags::TAB_LIST_POPUP_BUTTON
                | TabBarFlags::DRAW_SELECTED_OVERLINE
        ));
        let a_sel = begin_tab_item_ext(
            &mut ctx,
            &mut tb2,
            "DocA",
            Some(&mut open_a),
            TabItemFlags::UNSAVED_DOCUMENT,
        );
        if a_sel {
            end_tab_item_ext(&mut ctx, &mut tb2);
        }
        let b_sel = begin_tab_item_ext(
            &mut ctx,
            &mut tb2,
            "DocB",
            Some(&mut open_b),
            TabItemFlags::NONE,
        );
        if b_sel {
            end_tab_item_ext(&mut ctx, &mut tb2);
        }
        let _ = tab_item_button_ext(&mut ctx, &mut tb2, "+", TabItemFlags::TRAILING);
        end_tab_bar_ext(&mut ctx, &mut tb2);
        ctx.end();
        let dd = ctx.render();
        assert!(dd.valid);
        assert!(a_sel);
        assert!(!b_sel);
        assert_eq!(tb2.tabs.len(), 3);
    }
}
