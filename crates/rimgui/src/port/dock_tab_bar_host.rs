// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui Docking tab-bar host manager (`ImGuiDockNode` tab bar,
//! `ImGuiTabBar`, and `ImGuiTabItem` docking integration).
//!
//! Pure safe Rust 1:1 port providing:
//! - [`DockTabHostFlags`] and [`DockTabFlags`] matching Dear ImGui docking/tab
//!   bar flags with pinned-section support.
//! - [`DockTabEntry`]: per-tab docking metadata, width/offset layout,
//!   close/unsaved/pinned state, and section ordering (`Pinned` / `Normal` /
//!   `Trailing`).
//! - [`UndockThresholdState`] and [`UndockThresholdConfig`]: drag-to-undock
//!   pull-out state machine with vertical/horizontal escape thresholds,
//!   hysteresis, optional dwell time, axis locking, cancellation, and floating
//!   preview rectangle calculation.
//! - Anti-oscillation tab reorder drag math ([`calc_tab_reorder_target`],
//!   [`calc_drag_clamped_x`], [`calc_insertion_marker_x`]) that keeps pinned
//!   tabs isolated from normal/trailing tabs and respects `NO_REORDER` blockers.
//! - Overflow list menu ([`OverflowMenuState`], [`TabOverflowItem`]) with
//!   case-insensitive filtering, pinned-first grouping, clipped-only mode,
//!   keyboard highlight navigation, and popup geometry/hit-testing.
//! - Close actions ([`DockTabCloseAction`], [`DockTabCloseResult`]):
//!   close-tab (with Dear ImGui neighbor fallback), close-others, close-all,
//!   close-to-left, close-to-right, close-unpinned, and close-clean.
//! - [`DockTabHost`]: unified tab-bar host manager with fitting policies
//!   (`MIXED` / `SHRINK` / `SCROLL`), scrolling animation, order persistence,
//!   hit-testing, and direct [`DrawList`] rendering.
//!
//! Zero external dependencies, zero `unsafe`, zero global mutable state, and
//! zero `Rc<RefCell<_>>`.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::draw::DrawList;
use crate::types::{
    DrawFlags, Id, Rect, Vec2, WindowIdx, find_rendered_text_end, hash_data, hash_str, im_col32,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default horizontal spacing between adjacent tabs (px).
pub const DOCK_TAB_SPACING: f32 = 2.0;

/// Default tab bar height (px).
pub const DOCK_TAB_HEIGHT_DEFAULT: f32 = 24.0;

/// Default minimum width of a shrunken tab before scrolling kicks in (px).
pub const DOCK_TAB_MIN_WIDTH_DEFAULT: f32 = 40.0;

/// Default maximum ideal width of a single tab (px).
pub const DOCK_TAB_MAX_WIDTH_DEFAULT: f32 = 260.0;

/// Default vertical distance past the tab bar edge to trigger undocking (px).
pub const DOCK_UNDOCK_VERTICAL_THRESHOLD: f32 = 18.0;

/// Default horizontal distance past the tab bar edge to trigger undocking (px).
pub const DOCK_UNDOCK_HORIZONTAL_THRESHOLD: f32 = 28.0;

/// Default minimum pointer movement before a click becomes a drag (px).
pub const DOCK_MIN_DRAG_DISTANCE: f32 = 6.0;

/// Default hysteresis band preventing rapid reorder/undock flicker (px).
pub const DOCK_UNDOCK_HYSTERESIS: f32 = 6.0;

/// Default scroll margin ratio used when scrolling a tab into view.
pub const DOCK_TAB_SCROLL_MARGIN_RATIO: f32 = 0.2;

/// Default scroll animation speed multiplier (normalized by bar width per sec).
pub const DOCK_TAB_SCROLL_SPEED_FACTOR: f32 = 2.0;

/// Extra horizontal width allocated for a tab's close/unsaved button slot (px).
pub const DOCK_CLOSE_BUTTON_WIDTH_DEFAULT: f32 = 16.0;

/// Extra horizontal width allocated for a tab's pin indicator badge (px).
pub const DOCK_PIN_INDICATOR_WIDTH_DEFAULT: f32 = 12.0;

/// Float tolerance used for overflow and boundary comparisons.
const FLOAT_EPS: f32 = 0.5;

/// Hash seed used to derive deterministic tab-bar IDs from dock node IDs.
const TAB_BAR_ID_SEED: u32 = 0x5441_4248;

/// Hash seed used to derive deterministic tab IDs from titles inside a host.
const TAB_ID_SEED: u32 = 0xD0C7_AB1D;

// ---------------------------------------------------------------------------
// Flags
// ---------------------------------------------------------------------------

define_flags! {
    /// Behavior and layout flags for [`DockTabHost`].
    ///
    /// Combines Dear ImGui's `ImGuiTabBarFlags_` and docking tab-bar flags from
    /// `ImGuiDockNodeFlags_`.
    pub struct DockTabHostFlags(u32) {
        const NONE = 0;
        /// Hide the tab-bar close button for all tabs (mirrors `ImGuiDockNodeFlags_NoCloseButton`).
        const NO_CLOSE_BUTTON = 1 << 0;
        /// Hide the overflow window list menu button (`ImGuiDockNodeFlags_NoWindowMenuButton`).
        const NO_WINDOW_MENU_BUTTON = 1 << 1;
        /// Automatically hide the tab bar when only one window is docked.
        const AUTO_HIDE_TAB_BAR = 1 << 2;
        /// Disable the tab bar completely (no strip space reserved).
        const NO_TAB_BAR = 1 << 3;
        /// Temporarily hide the tab bar (toggleable via hidden-bar button).
        const HIDDEN_TAB_BAR = 1 << 4;
        /// Disable dragging tabs out of this host to undock them.
        const NO_UNDOCKING = 1 << 5;
        /// Disable drag-to-reorder across all tabs in this host.
        const NO_REORDER = 1 << 6;
        /// Keep pinned tabs grouped in their own leading section.
        const PINNED_SECTION_ENABLED = 1 << 7;
        /// Disable closing tabs via middle mouse button click.
        const NO_CLOSE_WITH_MIDDLE_MOUSE_BUTTON = 1 << 8;
        /// Draw an accent overline along the top edge of the selected tab.
        const DRAW_SELECTED_OVERLINE = 1 << 9;
        /// Suppress tab tooltips across this host.
        const NO_TOOLTIP = 1 << 10;
        /// Shrink tabs down to `tab_min_width`, then enable overflow scrolling.
        const FITTING_POLICY_MIXED = 1 << 11;
        /// Shrink tabs to fit without overflowing into scrolling when possible.
        const FITTING_POLICY_SHRINK = 1 << 12;
        /// Preserve ideal tab widths and scroll horizontally on overflow.
        const FITTING_POLICY_SCROLL = 1 << 13;
        /// Allow bulk/explicit close actions to close pinned tabs without unpinning.
        const ALLOW_CLOSE_PINNED = 1 << 14;
        /// Persist tab order in dock settings serialization.
        const SAVE_SETTINGS = 1 << 15;

        const FITTING_POLICY_MASK = Self::FITTING_POLICY_MIXED.0
            | Self::FITTING_POLICY_SHRINK.0
            | Self::FITTING_POLICY_SCROLL.0;

        const DEFAULT_DOCK = Self::PINNED_SECTION_ENABLED.0
            | Self::DRAW_SELECTED_OVERLINE.0
            | Self::FITTING_POLICY_MIXED.0
            | Self::SAVE_SETTINGS.0;
    }
}

impl DockTabHostFlags {
    /// Returns the active fitting policy bit, defaulting to
    /// [`Self::FITTING_POLICY_MIXED`].
    #[inline]
    pub const fn fitting_policy(self) -> Self {
        let masked = self.0 & Self::FITTING_POLICY_MASK.0;
        if masked == 0 {
            Self::FITTING_POLICY_MIXED
        } else {
            Self(masked)
        }
    }
}

define_flags! {
    /// Per-tab item flags for [`DockTabEntry`].
    ///
    /// Mirrors Dear ImGui's `ImGuiTabItemFlags_` plus docking pin/undock bits.
    pub struct DockTabFlags(u32) {
        const NONE = 0;
        /// Show unsaved-document dot (swaps to close X on hover when closeable).
        const UNSAVED_DOCUMENT = 1 << 0;
        /// Pin this tab to the leading pinned section.
        const PINNED = 1 << 1;
        /// Disable the close button on this specific tab.
        const NO_CLOSE_BUTTON = 1 << 2;
        /// Disable middle-click close on this specific tab.
        const NO_CLOSE_WITH_MIDDLE_MOUSE_BUTTON = 1 << 3;
        /// Disable reordering this tab or dragging other tabs across it.
        const NO_REORDER = 1 << 4;
        /// Disable undocking this tab out of its host node.
        const NO_UNDOCKING = 1 << 5;
        /// Suppress hover tooltip for this tab.
        const NO_TOOLTIP = 1 << 6;
        /// Select this tab when attempting to close it or another tab (unsaved guard).
        const NO_ASSUMED_CLOSURE = 1 << 7;
        /// Programmatically request selecting this tab on the next update.
        const SET_SELECTED = 1 << 8;
        /// Force this tab into the leading section (alias of pinned placement).
        const LEADING = 1 << 9;
        /// Force this tab into the trailing section.
        const TRAILING = 1 << 10;

        const SECTION_MASK = Self::PINNED.0 | Self::LEADING.0 | Self::TRAILING.0;
    }
}

// ---------------------------------------------------------------------------
// Section ordering
// ---------------------------------------------------------------------------

/// Tab strip ordering section matching Dear ImGui's 3-bucket layout.
///
/// Tabs are strictly sorted by section (`Pinned` -> `Normal` -> `Trailing`) so
/// pinned tabs can never be dragged past unpinned tabs.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DockTabSection {
    /// Leading/pinned tabs locked to the left of the strip.
    Pinned = 0,
    /// Regular reorderable document/tool tabs.
    #[default]
    Normal = 1,
    /// Trailing action/utility tabs locked to the right of the strip.
    Trailing = 2,
}

impl DockTabSection {
    /// Returns the numeric bucket index (`0`, `1`, `2`).
    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }
}

/// Computes the effective [`DockTabSection`] for a tab's flags.
#[inline]
pub const fn calc_tab_section(flags: DockTabFlags, pinned_enabled: bool) -> DockTabSection {
    if flags.contains(DockTabFlags::LEADING)
        || (pinned_enabled && flags.contains(DockTabFlags::PINNED))
    {
        DockTabSection::Pinned
    } else if flags.contains(DockTabFlags::TRAILING) {
        DockTabSection::Trailing
    } else {
        DockTabSection::Normal
    }
}

// ---------------------------------------------------------------------------
// DockTabEntry
// ---------------------------------------------------------------------------

/// Persistent per-tab entry managed by [`DockTabHost`].
///
/// Combines Dear ImGui's `ImGuiTabItem` layout/selection fields with docking
/// metadata (owning [`WindowIdx`], dock node [`Id`], pin/unsaved/close flags,
/// tooltip text, and optional icon glyph).
#[derive(Clone, Debug)]
pub struct DockTabEntry {
    /// Stable identifier for this tab (typically hashed from window title/ID).
    pub tab_id: Id,
    /// Index of the docked window represented by this tab.
    pub window_idx: WindowIdx,
    /// ID of the dock node hosting this tab.
    pub dock_node_id: Id,
    /// Full tab label (may contain Dear ImGui `##` / `###` ID suffixes).
    pub title: String,
    /// Per-tab behavior and section flags.
    pub flags: DockTabFlags,
    /// Horizontal offset relative to the start of the scrollable tab strip (px).
    pub offset: f32,
    /// Current rendered width after fitting policy (px).
    pub width: f32,
    /// Desired full width to display title, icon, and close/unsaved slot (px).
    pub content_width: f32,
    /// Optional explicit width override (`< 0.0` means automatic).
    pub requested_width: f32,
    /// Last frame this tab was visible/submitted.
    pub last_frame_visible: i32,
    /// Last frame this tab was selected.
    pub last_frame_selected: i32,
    /// Cached CRC hash of `title`.
    pub name_hash: Id,
    /// Persisted display ordering key (lower appears further left).
    pub display_order: i32,
    /// Submission order within the current frame.
    pub begin_order: i32,
    /// True if the tab has a pending close request.
    pub want_close: bool,
    /// Whether this tab exposes an open/close lifecycle (`p_open != NULL`).
    pub can_close: bool,
    /// Whether this tab represents an active/focused docked window.
    pub is_active: bool,
    /// Optional hover tooltip override (empty uses visible title).
    pub tooltip: String,
    /// Optional leading glyph/icon character.
    pub icon_glyph: Option<char>,
}

impl DockTabEntry {
    /// Creates a new tab entry with sensible defaults and derived `tab_id`.
    pub fn new(title: impl Into<String>, window_idx: WindowIdx, dock_node_id: Id) -> Self {
        let title_str = title.into();
        let name_hash = hash_str(title_str.as_bytes(), dock_node_id.raw());
        let tab_id = if name_hash.is_valid() {
            name_hash
        } else {
            hash_data(title_str.as_bytes(), TAB_ID_SEED)
        };
        Self {
            tab_id,
            window_idx,
            dock_node_id,
            title: title_str,
            flags: DockTabFlags::NONE,
            offset: 0.0,
            width: DOCK_TAB_MIN_WIDTH_DEFAULT,
            content_width: DOCK_TAB_MIN_WIDTH_DEFAULT,
            requested_width: -1.0,
            last_frame_visible: -1,
            last_frame_selected: -1,
            name_hash,
            display_order: 0,
            begin_order: 0,
            want_close: false,
            can_close: true,
            is_active: false,
            tooltip: String::new(),
            icon_glyph: None,
        }
    }

    /// Creates a tab entry with an explicit `tab_id` (useful when syncing with
    /// an external `DockContext` window ID).
    pub fn with_id(
        tab_id: Id,
        title: impl Into<String>,
        window_idx: WindowIdx,
        dock_node_id: Id,
    ) -> Self {
        let mut entry = Self::new(title, window_idx, dock_node_id);
        entry.tab_id = tab_id;
        entry
    }

    /// Builder helper to set initial flags.
    #[inline]
    pub fn with_flags(mut self, flags: DockTabFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Builder helper to mark the tab as pinned.
    #[inline]
    pub fn with_pinned(mut self, pinned: bool) -> Self {
        self.flags.set(DockTabFlags::PINNED, pinned);
        self
    }

    /// Builder helper to mark the tab as having unsaved changes.
    #[inline]
    pub fn with_unsaved(mut self, unsaved: bool) -> Self {
        self.flags.set(DockTabFlags::UNSAVED_DOCUMENT, unsaved);
        self
    }

    /// Builder helper to configure whether the tab can be closed.
    #[inline]
    pub fn with_can_close(mut self, can_close: bool) -> Self {
        self.can_close = can_close;
        self
    }

    /// Builder helper to set an explicit preferred width.
    #[inline]
    pub fn with_requested_width(mut self, width: f32) -> Self {
        self.requested_width = width;
        self
    }

    /// Builder helper to set a tooltip string.
    #[inline]
    pub fn with_tooltip(mut self, tooltip: impl Into<String>) -> Self {
        self.tooltip = tooltip.into();
        self
    }

    /// Builder helper to attach a leading icon glyph.
    #[inline]
    pub fn with_icon(mut self, glyph: char) -> Self {
        self.icon_glyph = Some(glyph);
        self
    }

    /// Returns the visible prefix of `title` before any `##` / `###` suffix.
    #[inline]
    pub fn display_label(&self) -> &str {
        find_rendered_text_end(&self.title)
    }

    /// Returns the effective tooltip text (falls back to [`Self::display_label`]).
    #[inline]
    pub fn effective_tooltip(&self) -> &str {
        if self.tooltip.is_empty() {
            self.display_label()
        } else {
            &self.tooltip
        }
    }

    /// Returns this tab's ordering section under `host_flags`.
    #[inline]
    pub const fn section(&self, host_flags: DockTabHostFlags) -> DockTabSection {
        calc_tab_section(
            self.flags,
            host_flags.contains(DockTabHostFlags::PINNED_SECTION_ENABLED),
        )
    }

    /// Returns `true` if this tab is pinned.
    #[inline]
    pub const fn is_pinned(&self) -> bool {
        self.flags.contains(DockTabFlags::PINNED)
    }

    /// Returns `true` if this tab has unsaved document state.
    #[inline]
    pub const fn is_unsaved(&self) -> bool {
        self.flags.contains(DockTabFlags::UNSAVED_DOCUMENT)
    }

    /// Returns `true` if this tab displays a close button under `host_flags`.
    #[inline]
    pub const fn is_closeable(&self, host_flags: DockTabHostFlags) -> bool {
        self.can_close
            && !self.flags.contains(DockTabFlags::NO_CLOSE_BUTTON)
            && !host_flags.contains(DockTabHostFlags::NO_CLOSE_BUTTON)
            && (!self.is_pinned() || host_flags.contains(DockTabHostFlags::ALLOW_CLOSE_PINNED))
    }

    /// Returns `true` if middle-click may close this tab under `host_flags`.
    #[inline]
    pub const fn is_middle_click_closeable(&self, host_flags: DockTabHostFlags) -> bool {
        self.is_closeable(host_flags)
            && !self
                .flags
                .contains(DockTabFlags::NO_CLOSE_WITH_MIDDLE_MOUSE_BUTTON)
            && !host_flags.contains(DockTabHostFlags::NO_CLOSE_WITH_MIDDLE_MOUSE_BUTTON)
    }

    /// Returns `true` if this tab can participate in drag-to-reorder.
    #[inline]
    pub const fn is_reorderable(&self, host_flags: DockTabHostFlags) -> bool {
        !self.flags.contains(DockTabFlags::NO_REORDER)
            && !host_flags.contains(DockTabHostFlags::NO_REORDER)
    }

    /// Returns `true` if this tab may be dragged out of its host to undock.
    #[inline]
    pub const fn is_undockable(&self, host_flags: DockTabHostFlags) -> bool {
        !self.flags.contains(DockTabFlags::NO_UNDOCKING)
            && !host_flags.contains(DockTabHostFlags::NO_UNDOCKING)
            && !self.is_pinned()
    }

    /// Returns `true` if hovering this tab should display a tooltip.
    #[inline]
    pub const fn shows_tooltip(&self, host_flags: DockTabHostFlags) -> bool {
        !self.flags.contains(DockTabFlags::NO_TOOLTIP)
            && !host_flags.contains(DockTabHostFlags::NO_TOOLTIP)
    }

    /// Returns the screen-space tab rectangle given strip origin and scroll.
    #[inline]
    pub fn calc_rect(&self, strip_origin: Vec2, tab_height: f32, scroll_offset: f32) -> Rect {
        let min_x = strip_origin.x + self.offset - scroll_offset;
        Rect::from_pos_size(
            Vec2::new(min_x, strip_origin.y),
            Vec2::new(self.width.max(0.0), tab_height.max(1.0)),
        )
    }

    /// Computes the close button / unsaved dot slot inside `tab_rect`.
    #[inline]
    pub fn calc_close_button_rect(
        &self,
        tab_rect: Rect,
        frame_padding: Vec2,
        font_size: f32,
    ) -> Rect {
        let size = font_size.max(6.0).min((tab_rect.height() - 2.0).max(1.0));
        let min_x = (tab_rect.max.x - frame_padding.x - size).max(tab_rect.min.x);
        let min_y = (tab_rect.min.y + (tab_rect.height() - size) * 0.5).floor();
        Rect::from_pos_size(Vec2::new(min_x, min_y), Vec2::new(size, size))
    }

    /// Computes the ideal base width of this tab before fitting policy shrinking.
    pub fn calc_desired_width(
        &self,
        label_width: f32,
        style: &DockTabHostStyle,
        host_flags: DockTabHostFlags,
    ) -> f32 {
        if self.requested_width > 0.0 {
            return self.requested_width.max(style.tab_min_width.max(1.0));
        }
        let mut w = label_width.max(0.0) + style.frame_padding.x * 2.0;
        if self.icon_glyph.is_some() {
            w += style.icon_width + style.inner_spacing.x;
        }
        if self.is_pinned() {
            w += style.pinned_extra_width;
        }
        let has_slot = self.is_closeable(host_flags) || self.is_unsaved();
        if has_slot {
            w += style.inner_spacing.x + style.close_button_width;
        }
        w.clamp(style.tab_min_width.max(1.0), style.tab_max_width.max(1.0))
            .floor()
    }
}

// ---------------------------------------------------------------------------
// Close actions & results
// ---------------------------------------------------------------------------

/// Bulk or single close action triggered from tab X button, middle click,
/// or a tab context menu.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DockTabCloseAction {
    #[default]
    None,
    /// Close the single specified tab.
    CloseTab(Id),
    /// Close every tab except the specified tab.
    CloseOthers(Id),
    /// Close every closeable tab in the host.
    CloseAll,
    /// Close all tabs positioned to the right of the specified tab.
    CloseToRight(Id),
    /// Close all tabs positioned to the left of the specified tab.
    CloseToLeft(Id),
    /// Close all unpinned tabs.
    CloseUnpinned,
    /// Close all tabs that do not have `UNSAVED_DOCUMENT` set.
    CloseClean,
}

/// Summary returned after executing a [`DockTabCloseAction`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DockTabCloseResult {
    /// Tab IDs that were removed from the host.
    pub closed_ids: Vec<Id>,
    /// Tab IDs that were skipped because they are pinned, non-closeable, or
    /// guarded by `NO_ASSUMED_CLOSURE`.
    pub skipped_ids: Vec<Id>,
    /// Tab IDs that had `NO_ASSUMED_CLOSURE` (e.g. unsaved prompt requested).
    pub confirmation_needed_ids: Vec<Id>,
    /// Tab ID selected after the action finished (`Id::INVALID` if empty).
    pub new_selected_id: Id,
}

impl DockTabCloseResult {
    /// Returns `true` if at least one tab was closed.
    #[inline]
    pub fn any_closed(&self) -> bool {
        !self.closed_ids.is_empty()
    }

    /// Returns `true` if any tab deferred closure for user confirmation.
    #[inline]
    pub fn needs_confirmation(&self) -> bool {
        !self.confirmation_needed_ids.is_empty()
    }
}

/// Computes Dear ImGui's neighbor selection fallback after removing a tab at
/// `removed_idx` from a slice whose new length is `remaining_len`.
///
/// Prefers the tab immediately to the right (same index after removal), else
/// the tab immediately to the left, else `None` when empty.
#[inline]
pub fn calc_neighbor_selection_index(removed_idx: usize, remaining_len: usize) -> Option<usize> {
    if remaining_len == 0 {
        None
    } else if removed_idx < remaining_len {
        Some(removed_idx)
    } else {
        Some(removed_idx - 1)
    }
}

// ---------------------------------------------------------------------------
// Undock threshold state machine
// ---------------------------------------------------------------------------

/// Current phase of a tab drag operation.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum UndockPhase {
    /// No tab is being dragged.
    #[default]
    Idle = 0,
    /// Pointer pressed on a tab, waiting to exceed `min_drag_distance`.
    Armed = 1,
    /// Pointer is dragging horizontally inside the tab bar to reorder.
    Reordering = 2,
    /// Pointer pulled past the undock threshold; tab is ready to detach.
    Undocking = 3,
    /// Drag was cancelled (e.g. Escape pressed or tab removed).
    Cancelled = 4,
}

/// Axis lock computed when a drag exits the dead zone.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DragAxisLock {
    #[default]
    None = 0,
    Horizontal = 1,
    Vertical = 2,
}

/// Tuning parameters for drag-to-undock threshold detection.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct UndockThresholdConfig {
    /// Distance above/below the tab bar rect before undock triggers (px).
    pub vertical_pull_out: f32,
    /// Distance left/right past the tab bar rect before undock triggers (px).
    pub horizontal_escape: f32,
    /// Minimum pointer travel from press point before dragging starts (px).
    pub min_drag_distance: f32,
    /// Extra inward margin before an undocking tab snaps back to reorder (px).
    pub hysteresis: f32,
    /// Optional dwell duration outside the threshold before undock fires (sec).
    pub hold_time_secs: f32,
    /// Allow pulling a tab upward above the strip to undock.
    pub allow_top_pull_out: bool,
    /// Allow pulling a tab downward below the strip to undock.
    pub allow_bottom_pull_out: bool,
    /// Allow escaping horizontally far beyond the strip ends to undock.
    pub allow_horizontal_escape: bool,
}

impl Default for UndockThresholdConfig {
    fn default() -> Self {
        Self {
            vertical_pull_out: DOCK_UNDOCK_VERTICAL_THRESHOLD,
            horizontal_escape: DOCK_UNDOCK_HORIZONTAL_THRESHOLD,
            min_drag_distance: DOCK_MIN_DRAG_DISTANCE,
            hysteresis: DOCK_UNDOCK_HYSTERESIS,
            hold_time_secs: 0.0,
            allow_top_pull_out: true,
            allow_bottom_pull_out: true,
            allow_horizontal_escape: true,
        }
    }
}

/// Transition event emitted by [`UndockThresholdState::update_drag`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum UndockEvent {
    #[default]
    None,
    /// Pointer exceeded `min_drag_distance` and entered reorder mode.
    ReorderStarted { tab_id: Id },
    /// Pointer crossed the undock threshold (and dwell time, if configured).
    UndockTriggered {
        tab_id: Id,
        drag_pos: Vec2,
        grab_offset: Vec2,
    },
    /// Pointer returned inside the hysteresis band of the source tab bar.
    RedockCandidate { tab_id: Id, drag_pos: Vec2 },
    /// Drag ended cleanly (either reordering or detached).
    DragEnded { tab_id: Id, undocked: bool },
    /// Drag aborted via cancellation.
    DragCancelled { tab_id: Id },
}

/// Tracks tab press/drag/pull-out state for drag-to-reorder and drag-to-undock.
///
/// Mirrors Dear ImGui's docking tear-off behavior:
/// 1. Short clicks stay in [`UndockPhase::Armed`] until moving beyond
///    `min_drag_distance`.
/// 2. Moving inside the expanded bar rect stays in [`UndockPhase::Reordering`].
/// 3. Pulling past `vertical_pull_out` or `horizontal_escape` (and waiting
///    `hold_time_secs`) transitions into [`UndockPhase::Undocking`].
/// 4. Returning inside `threshold - hysteresis` emits
///    [`UndockEvent::RedockCandidate`] so the tab never flickers at the edge.
#[derive(Clone, Debug)]
pub struct UndockThresholdState {
    pub config: UndockThresholdConfig,
    pub phase: UndockPhase,
    pub axis_lock: DragAxisLock,
    pub active_tab_id: Id,
    pub source_bar_rect: Rect,
    pub source_tab_rect: Rect,
    pub press_pos: Vec2,
    pub current_pos: Vec2,
    /// Offset from `source_tab_rect.min` to `press_pos` for smooth preview positioning.
    pub grab_offset: Vec2,
    /// Signed distance past the active undock threshold (`<= 0.0` when inside).
    pub outside_distance: f32,
    /// Accumulated time spent outside the undock threshold (sec).
    pub outside_elapsed: f32,
    /// Normalized progress toward triggering undock (`0.0..=1.0`).
    pub undock_progress: f32,
    /// Direction of the most recent reorder swap (`-1`, `0`, or `+1`).
    pub last_swap_dir: i8,
    /// Pointer X coordinate at which the most recent reorder swap occurred.
    pub last_swap_x: f32,
    /// Whether the currently dragged tab is permitted to undock.
    pub allow_undock: bool,
    /// Whether the currently dragged tab is permitted to reorder.
    pub allow_reorder: bool,
}

impl Default for UndockThresholdState {
    fn default() -> Self {
        Self::new()
    }
}

impl UndockThresholdState {
    /// Creates an idle undock threshold tracker with default config.
    pub fn new() -> Self {
        Self::with_config(UndockThresholdConfig::default())
    }

    /// Creates an idle tracker using `config`.
    pub fn with_config(config: UndockThresholdConfig) -> Self {
        Self {
            config,
            phase: UndockPhase::Idle,
            axis_lock: DragAxisLock::None,
            active_tab_id: Id::INVALID,
            source_bar_rect: Rect::ZERO,
            source_tab_rect: Rect::ZERO,
            press_pos: Vec2::ZERO,
            current_pos: Vec2::ZERO,
            grab_offset: Vec2::ZERO,
            outside_distance: 0.0,
            outside_elapsed: 0.0,
            undock_progress: 0.0,
            last_swap_dir: 0,
            last_swap_x: 0.0,
            allow_undock: true,
            allow_reorder: true,
        }
    }

    /// Arms a new drag gesture on `tab_id`.
    pub fn begin_drag(
        &mut self,
        tab_id: Id,
        press_pos: Vec2,
        source_bar_rect: Rect,
        source_tab_rect: Rect,
        allow_reorder: bool,
        allow_undock: bool,
    ) {
        self.phase = UndockPhase::Armed;
        self.axis_lock = DragAxisLock::None;
        self.active_tab_id = tab_id;
        self.source_bar_rect = source_bar_rect;
        self.source_tab_rect = source_tab_rect;
        self.press_pos = press_pos;
        self.current_pos = press_pos;
        self.grab_offset = press_pos - source_tab_rect.min;
        self.outside_distance = 0.0;
        self.outside_elapsed = 0.0;
        self.undock_progress = 0.0;
        self.last_swap_dir = 0;
        self.last_swap_x = press_pos.x;
        self.allow_reorder = allow_reorder;
        self.allow_undock = allow_undock;
    }

    /// Computes how far `pos` lies outside the configured undock boundaries.
    ///
    /// Returns a positive distance when outside, or `0.0` when inside.
    pub fn compute_outside_distance(&self, pos: Vec2, margin_delta: f32) -> f32 {
        let bar = self.source_bar_rect;
        let v_thresh = (self.config.vertical_pull_out + margin_delta).max(0.0);
        let h_thresh = (self.config.horizontal_escape + margin_delta).max(0.0);

        let mut max_out: f32 = 0.0;
        if self.config.allow_top_pull_out {
            let over_top = (bar.min.y - v_thresh) - pos.y;
            if over_top > max_out {
                max_out = over_top;
            }
        }
        if self.config.allow_bottom_pull_out {
            let over_bottom = pos.y - (bar.max.y + v_thresh);
            if over_bottom > max_out {
                max_out = over_bottom;
            }
        }
        if self.config.allow_horizontal_escape {
            let over_left = (bar.min.x - h_thresh) - pos.x;
            let over_right = pos.x - (bar.max.x + h_thresh);
            if over_left > max_out {
                max_out = over_left;
            }
            if over_right > max_out {
                max_out = over_right;
            }
        }
        max_out
    }

    /// Advances the drag state machine for a new pointer position and frame `dt`.
    pub fn update_drag(&mut self, pointer_pos: Vec2, dt: f32) -> UndockEvent {
        if !self.active_tab_id.is_valid()
            || matches!(self.phase, UndockPhase::Idle | UndockPhase::Cancelled)
        {
            return UndockEvent::None;
        }

        self.current_pos = pointer_pos;
        let delta = pointer_pos - self.press_pos;
        let dist = delta.length();
        let safe_dt = dt.max(0.0);

        if self.phase == UndockPhase::Armed {
            if dist < self.config.min_drag_distance.max(0.0) {
                self.undock_progress = 0.0;
                return UndockEvent::None;
            }
            self.axis_lock = if delta.x.abs() >= delta.y.abs() {
                DragAxisLock::Horizontal
            } else {
                DragAxisLock::Vertical
            };
            self.phase = UndockPhase::Reordering;
            // Check immediately whether a fast fling already cleared the undock threshold.
            let out_now = self.compute_outside_distance(pointer_pos, 0.0);
            self.outside_distance = out_now;
            if self.allow_undock && out_now > 0.0 && self.config.hold_time_secs <= 0.0 {
                self.phase = UndockPhase::Undocking;
                self.undock_progress = 1.0;
                self.outside_elapsed = safe_dt;
                return UndockEvent::UndockTriggered {
                    tab_id: self.active_tab_id,
                    drag_pos: pointer_pos,
                    grab_offset: self.grab_offset,
                };
            }
            return UndockEvent::ReorderStarted {
                tab_id: self.active_tab_id,
            };
        }

        if self.phase == UndockPhase::Reordering {
            if !self.allow_undock {
                self.outside_distance = 0.0;
                self.outside_elapsed = 0.0;
                self.undock_progress = 0.0;
                return UndockEvent::None;
            }

            let out_dist = self.compute_outside_distance(pointer_pos, 0.0);
            self.outside_distance = out_dist;

            if out_dist > 0.0 {
                self.outside_elapsed += safe_dt;
                let hold_ok = self.outside_elapsed >= self.config.hold_time_secs.max(0.0);
                if hold_ok {
                    self.phase = UndockPhase::Undocking;
                    self.undock_progress = 1.0;
                    return UndockEvent::UndockTriggered {
                        tab_id: self.active_tab_id,
                        drag_pos: pointer_pos,
                        grab_offset: self.grab_offset,
                    };
                }
                let denom = self.config.hold_time_secs.max(1e-4);
                self.undock_progress = (self.outside_elapsed / denom).clamp(0.0, 1.0);
            } else {
                self.outside_elapsed = 0.0;
                // Show continuous approach progress based on vertical travel toward edge.
                let v_limit = self.config.vertical_pull_out.max(1.0);
                let top_dist = (self.source_bar_rect.min.y - pointer_pos.y).max(0.0);
                let bot_dist = (pointer_pos.y - self.source_bar_rect.max.y).max(0.0);
                let approaching = if self.config.allow_top_pull_out && top_dist >= bot_dist {
                    top_dist
                } else if self.config.allow_bottom_pull_out {
                    bot_dist
                } else {
                    0.0
                };
                self.undock_progress = (approaching / v_limit).clamp(0.0, 0.99);
            }
            return UndockEvent::None;
        }

        if self.phase == UndockPhase::Undocking {
            let hyst = self.config.hysteresis.max(0.0);
            let out_hyst = self.compute_outside_distance(pointer_pos, -hyst);
            self.outside_distance = self.compute_outside_distance(pointer_pos, 0.0);
            if out_hyst <= 0.0 {
                self.phase = UndockPhase::Reordering;
                self.outside_elapsed = 0.0;
                self.undock_progress = 0.0;
                return UndockEvent::RedockCandidate {
                    tab_id: self.active_tab_id,
                    drag_pos: pointer_pos,
                };
            }
            self.outside_elapsed += safe_dt;
            self.undock_progress = 1.0;
        }

        UndockEvent::None
    }

    /// Completes the active drag gesture and resets to [`UndockPhase::Idle`].
    pub fn end_drag(&mut self) -> UndockEvent {
        if !self.active_tab_id.is_valid() {
            self.reset();
            return UndockEvent::None;
        }
        let tab_id = self.active_tab_id;
        let undocked = self.phase == UndockPhase::Undocking;
        self.reset();
        UndockEvent::DragEnded { tab_id, undocked }
    }

    /// Aborts the active drag gesture and marks [`UndockPhase::Cancelled`].
    pub fn cancel(&mut self) -> UndockEvent {
        if !self.active_tab_id.is_valid() {
            return UndockEvent::None;
        }
        let tab_id = self.active_tab_id;
        self.reset();
        self.phase = UndockPhase::Cancelled;
        UndockEvent::DragCancelled { tab_id }
    }

    /// Clears all state back to [`UndockPhase::Idle`].
    pub fn reset(&mut self) {
        self.phase = UndockPhase::Idle;
        self.axis_lock = DragAxisLock::None;
        self.active_tab_id = Id::INVALID;
        self.source_bar_rect = Rect::ZERO;
        self.source_tab_rect = Rect::ZERO;
        self.press_pos = Vec2::ZERO;
        self.current_pos = Vec2::ZERO;
        self.grab_offset = Vec2::ZERO;
        self.outside_distance = 0.0;
        self.outside_elapsed = 0.0;
        self.undock_progress = 0.0;
        self.last_swap_dir = 0;
        self.last_swap_x = 0.0;
        self.allow_undock = true;
        self.allow_reorder = true;
    }

    #[inline]
    pub const fn is_dragging(&self) -> bool {
        matches!(
            self.phase,
            UndockPhase::Armed | UndockPhase::Reordering | UndockPhase::Undocking
        )
    }

    #[inline]
    pub const fn is_reordering(&self) -> bool {
        matches!(self.phase, UndockPhase::Reordering)
    }

    #[inline]
    pub const fn is_undocking(&self) -> bool {
        matches!(self.phase, UndockPhase::Undocking)
    }

    #[inline]
    pub const fn tab_id(&self) -> Id {
        self.active_tab_id
    }

    /// Computes a floating window ghost rectangle anchored to the pointer via
    /// `grab_offset` when dragging a tab out to undock.
    pub fn compute_floating_preview_rect(&self, default_size: Vec2) -> Rect {
        let size = Vec2::new(default_size.x.max(40.0), default_size.y.max(40.0));
        let top_left = Vec2::new(
            self.current_pos.x - self.grab_offset.x.clamp(0.0, size.x),
            self.current_pos.y - self.grab_offset.y.clamp(0.0, size.y),
        );
        Rect::from_pos_size(top_left, size)
    }
}

// ---------------------------------------------------------------------------
// Tab reorder drag math (1:1 Dear ImGui anti-oscillation swap logic)
// ---------------------------------------------------------------------------

/// Result of evaluating a drag-to-reorder swap step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TabReorderSwap {
    /// Original index of the dragged tab.
    pub from_idx: usize,
    /// New index after swapping.
    pub to_idx: usize,
    /// Direction of movement (`-1` = left, `+1` = right).
    pub dir: i8,
    /// Horizontal offset shift applied to the dragged tab anchor.
    pub delta_offset: f32,
}

/// Evaluates whether a dragged tab at `drag_idx` should swap with its left or
/// right neighbor based on `pointer_strip_x` (pointer X in strip-local space,
/// accounting for scroll offset).
///
/// Mirrors Dear ImGui's `TabBarProcessReorder` anti-oscillation rule:
/// - Tabs cannot swap across section boundaries (`Pinned` / `Normal` / `Trailing`).
/// - Tabs with `NO_REORDER` block movement.
/// - Unequal-width tabs use neighbor midpoint crossings plus directional
///   hysteresis (`last_swap_dir` / `last_swap_x`) so holding the mouse still
///   after a swap never ping-pongs the tab back and forth.
pub fn calc_tab_reorder_target(
    tabs: &[DockTabEntry],
    drag_idx: usize,
    pointer_strip_x: f32,
    spacing: f32,
    host_flags: DockTabHostFlags,
    last_swap_dir: i8,
    last_swap_x: f32,
) -> Option<TabReorderSwap> {
    if tabs.len() <= 1 || drag_idx >= tabs.len() || host_flags.contains(DockTabHostFlags::NO_REORDER)
    {
        return None;
    }
    let dragged = &tabs[drag_idx];
    if !dragged.is_reorderable(host_flags) {
        return None;
    }
    let section = dragged.section(host_flags);
    let drag_center = dragged.offset + dragged.width * 0.5;
    let hyst = 2.0_f32;

    // Try moving right.
    if drag_idx + 1 < tabs.len() {
        let right = &tabs[drag_idx + 1];
        if right.section(host_flags) == section && right.is_reorderable(host_flags) {
            let right_mid = right.offset + right.width * 0.5;
            // Anti-oscillation: if we just swapped left, require clearing hysteresis rightward.
            let moving_allowed = if last_swap_dir < 0 {
                pointer_strip_x > last_swap_x + hyst
            } else {
                true
            };
            let trigger_x = if dragged.width < right.width {
                // Crossing the neighbor's far half avoids ping-pong when swapping narrow -> wide.
                dragged.offset + right.width + spacing - dragged.width * 0.25
            } else {
                right_mid
            };
            if moving_allowed && pointer_strip_x > trigger_x.max(drag_center + 1.0) {
                return Some(TabReorderSwap {
                    from_idx: drag_idx,
                    to_idx: drag_idx + 1,
                    dir: 1,
                    delta_offset: right.width + spacing,
                });
            }
        }
    }

    // Try moving left.
    if drag_idx > 0 {
        let left = &tabs[drag_idx - 1];
        if left.section(host_flags) == section && left.is_reorderable(host_flags) {
            let left_mid = left.offset + left.width * 0.5;
            let moving_allowed = if last_swap_dir > 0 {
                pointer_strip_x < last_swap_x - hyst
            } else {
                true
            };
            let trigger_x = if dragged.width < left.width {
                left.offset + dragged.width * 0.25
            } else {
                left_mid
            };
            if moving_allowed && pointer_strip_x < trigger_x.min(drag_center - 1.0) {
                return Some(TabReorderSwap {
                    from_idx: drag_idx,
                    to_idx: drag_idx - 1,
                    dir: -1,
                    delta_offset: -(left.width + spacing),
                });
            }
        }
    }

    None
}

/// Returns the `(min_x, max_x)` horizontal span allowed for a tab belonging to
/// `section`, preventing dragged tabs from visually escaping into another section.
pub fn calc_section_bounds(
    tabs: &[DockTabEntry],
    section: DockTabSection,
    host_flags: DockTabHostFlags,
) -> Option<(f32, f32)> {
    let mut min_x = f32::MAX;
    let mut max_x = f32::MIN;
    let mut found = false;
    for tab in tabs {
        if tab.section(host_flags) == section {
            min_x = min_x.min(tab.offset);
            max_x = max_x.max(tab.offset + tab.width);
            found = true;
        }
    }
    if found { Some((min_x, max_x)) } else { None }
}

/// Clamps the dragged tab's left X position inside its section bounds.
#[inline]
pub fn calc_drag_clamped_x(
    tabs: &[DockTabEntry],
    drag_idx: usize,
    desired_left_x: f32,
    host_flags: DockTabHostFlags,
) -> f32 {
    if drag_idx >= tabs.len() {
        return desired_left_x;
    }
    let dragged = &tabs[drag_idx];
    let Some((sec_min, sec_max)) = calc_section_bounds(tabs, dragged.section(host_flags), host_flags)
    else {
        return desired_left_x;
    };
    let max_left = (sec_max - dragged.width).max(sec_min);
    desired_left_x.clamp(sec_min, max_left)
}

/// Computes the screen-space X coordinate of the vertical insertion caret
/// displayed while dragging a tab near `pointer_screen_x`.
pub fn calc_insertion_marker_x(
    tabs: &[DockTabEntry],
    strip_origin_x: f32,
    scroll_offset: f32,
    pointer_screen_x: f32,
    section: DockTabSection,
    host_flags: DockTabHostFlags,
) -> Option<f32> {
    let mut last_in_section: Option<&DockTabEntry> = None;
    for tab in tabs {
        if tab.section(host_flags) != section {
            continue;
        }
        let min_x = strip_origin_x + tab.offset - scroll_offset;
        let mid_x = min_x + tab.width * 0.5;
        if pointer_screen_x < mid_x {
            return Some(min_x);
        }
        last_in_section = Some(tab);
    }
    last_in_section.map(|t| strip_origin_x + t.offset + t.width - scroll_offset)
}

// ---------------------------------------------------------------------------
// Overflow list menu
// ---------------------------------------------------------------------------

/// Entry displayed inside the tab-bar overflow dropdown list menu.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TabOverflowItem {
    pub tab_id: Id,
    pub title: String,
    pub is_selected: bool,
    pub is_pinned: bool,
    pub is_unsaved: bool,
    pub is_clipped: bool,
    pub tab_index: usize,
}

/// Configuration for the overflow list popup menu.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OverflowMenuConfig {
    /// Height of a single selectable row inside the popup (px).
    pub item_height: f32,
    /// Minimum popup width (px).
    pub min_width: f32,
    /// Maximum popup width (px).
    pub max_width: f32,
    /// Inner padding around the menu list (px).
    pub padding: Vec2,
    /// Maximum visible items before menu scrolling kicks in.
    pub max_visible_items: usize,
}

impl Default for OverflowMenuConfig {
    fn default() -> Self {
        Self {
            item_height: 22.0,
            min_width: 160.0,
            max_width: 320.0,
            padding: Vec2::new(6.0, 4.0),
            max_visible_items: 12,
        }
    }
}

/// State machine for the tab-bar overflow window list popup menu.
#[derive(Clone, Debug)]
pub struct OverflowMenuState {
    pub is_open: bool,
    pub search_filter: String,
    pub highlighted_index: usize,
    pub scroll_offset: usize,
    pub anchor_rect: Rect,
    pub show_hidden_only: bool,
    pub group_pinned_first: bool,
    pub config: OverflowMenuConfig,
    pub items: Vec<TabOverflowItem>,
}

impl Default for OverflowMenuState {
    fn default() -> Self {
        Self::new()
    }
}

impl OverflowMenuState {
    pub fn new() -> Self {
        Self {
            is_open: false,
            search_filter: String::new(),
            highlighted_index: 0,
            scroll_offset: 0,
            anchor_rect: Rect::ZERO,
            show_hidden_only: false,
            group_pinned_first: true,
            config: OverflowMenuConfig::default(),
            items: Vec::new(),
        }
    }

    /// Opens the overflow menu anchored to `anchor_rect`.
    pub fn open(&mut self, anchor_rect: Rect) {
        self.is_open = true;
        self.anchor_rect = anchor_rect;
        self.highlighted_index = 0;
        self.scroll_offset = 0;
    }

    /// Closes the overflow menu and clears transient filter text.
    pub fn close(&mut self) {
        self.is_open = false;
        self.search_filter.clear();
        self.highlighted_index = 0;
        self.scroll_offset = 0;
    }

    /// Toggles menu visibility.
    pub fn toggle(&mut self, anchor_rect: Rect) {
        if self.is_open {
            self.close();
        } else {
            self.open(anchor_rect);
        }
    }

    /// Updates the case-insensitive search filter and clamps highlight.
    pub fn set_filter(&mut self, filter: impl Into<String>) {
        self.search_filter = filter.into();
        self.highlighted_index = 0;
        self.scroll_offset = 0;
    }

    /// Rebuilds the cached popup items from `tabs` and current clip bounds.
    pub fn rebuild_items(
        &mut self,
        tabs: &[DockTabEntry],
        selected_tab_id: Id,
        scrolling_rect: Rect,
        scroll_offset: f32,
        strip_origin_x: f32,
    ) {
        self.items.clear();
        let needle = self.search_filter.to_ascii_lowercase();

        for (idx, tab) in tabs.iter().enumerate() {
            let tab_min_x = strip_origin_x + tab.offset - scroll_offset;
            let tab_max_x = tab_min_x + tab.width;
            let is_clipped = scrolling_rect.width() > 0.0
                && (tab_min_x < scrolling_rect.min.x - FLOAT_EPS
                    || tab_max_x > scrolling_rect.max.x + FLOAT_EPS);

            if self.show_hidden_only && !is_clipped {
                continue;
            }
            let label = tab.display_label();
            if !needle.is_empty() && !label.to_ascii_lowercase().contains(&needle) {
                continue;
            }
            self.items.push(TabOverflowItem {
                tab_id: tab.tab_id,
                title: label.to_owned(),
                is_selected: tab.tab_id == selected_tab_id,
                is_pinned: tab.is_pinned(),
                is_unsaved: tab.is_unsaved(),
                is_clipped,
                tab_index: idx,
            });
        }

        if self.group_pinned_first {
            self.items
                .sort_by_key(|item| (!item.is_pinned, item.tab_index));
        }

        if self.items.is_empty() {
            self.highlighted_index = 0;
            self.scroll_offset = 0;
        } else {
            self.highlighted_index = self.highlighted_index.min(self.items.len() - 1);
            self.ensure_highlighted_visible();
        }
    }

    /// Returns the number of currently visible (filtered) items.
    #[inline]
    pub fn filtered_count(&self) -> usize {
        self.items.len()
    }

    /// Moves keyboard highlight by `delta` rows with wrap-around.
    pub fn move_highlight(&mut self, delta: isize) {
        let count = self.items.len();
        if count == 0 {
            self.highlighted_index = 0;
            return;
        }
        let next = (self.highlighted_index as isize + delta).rem_euclid(count as isize) as usize;
        self.highlighted_index = next;
        self.ensure_highlighted_visible();
    }

    fn ensure_highlighted_visible(&mut self) {
        let max_vis = self.config.max_visible_items.max(1);
        if self.highlighted_index < self.scroll_offset {
            self.scroll_offset = self.highlighted_index;
        } else if self.highlighted_index >= self.scroll_offset + max_vis {
            self.scroll_offset = self.highlighted_index + 1 - max_vis;
        }
        let max_scroll = self.items.len().saturating_sub(max_vis);
        self.scroll_offset = self.scroll_offset.min(max_scroll);
    }

    /// Returns the currently highlighted tab ID, if any.
    #[inline]
    pub fn highlighted_tab_id(&self) -> Option<Id> {
        self.items.get(self.highlighted_index).map(|i| i.tab_id)
    }

    /// Computes the popup rectangle beneath `anchor_rect`.
    pub fn calc_menu_rect(&self, approx_char_width: f32) -> Rect {
        let vis_count = self.items.len().min(self.config.max_visible_items.max(1));
        let longest_chars = self
            .items
            .iter()
            .map(|i| i.title.chars().count())
            .max()
            .unwrap_or(10) as f32;
        let width = (longest_chars * approx_char_width.max(4.0) + self.config.padding.x * 2.0 + 28.0)
            .clamp(self.config.min_width, self.config.max_width);
        let height = (vis_count as f32) * self.config.item_height + self.config.padding.y * 2.0;
        let origin = Vec2::new(self.anchor_rect.min.x, self.anchor_rect.max.y + 1.0);
        Rect::from_pos_size(origin, Vec2::new(width, height.max(self.config.item_height)))
    }

    /// Hit-tests `point` against visible menu rows and returns the item's `tab_id`.
    pub fn hit_test_item(&self, point: Vec2, approx_char_width: f32) -> Option<Id> {
        if !self.is_open || self.items.is_empty() {
            return None;
        }
        let rect = self.calc_menu_rect(approx_char_width);
        if !rect.contains(point) {
            return None;
        }
        let local_y = point.y - (rect.min.y + self.config.padding.y);
        if local_y < 0.0 {
            return None;
        }
        let row = (local_y / self.config.item_height.max(1.0)) as usize;
        let max_vis = self.config.max_visible_items.max(1);
        if row >= max_vis {
            return None;
        }
        self.items.get(self.scroll_offset + row).map(|i| i.tab_id)
    }
}

// ---------------------------------------------------------------------------
// Style, colors, and computed layout
// ---------------------------------------------------------------------------

/// Layout metrics controlling [`DockTabHost`] sizing and scrolling.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DockTabHostStyle {
    pub tab_height: f32,
    pub tab_spacing: f32,
    pub tab_min_width: f32,
    pub tab_max_width: f32,
    pub frame_padding: Vec2,
    pub inner_spacing: Vec2,
    pub close_button_width: f32,
    pub pinned_extra_width: f32,
    pub icon_width: f32,
    pub font_size: f32,
    pub scroll_margin_ratio: f32,
    pub scroll_speed_factor: f32,
    pub overline_thickness: f32,
    pub pinned_separator_width: f32,
    pub pinned_separator_margin: f32,
}

impl Default for DockTabHostStyle {
    fn default() -> Self {
        Self {
            tab_height: DOCK_TAB_HEIGHT_DEFAULT,
            tab_spacing: DOCK_TAB_SPACING,
            tab_min_width: DOCK_TAB_MIN_WIDTH_DEFAULT,
            tab_max_width: DOCK_TAB_MAX_WIDTH_DEFAULT,
            frame_padding: Vec2::new(8.0, 4.0),
            inner_spacing: Vec2::new(4.0, 4.0),
            close_button_width: DOCK_CLOSE_BUTTON_WIDTH_DEFAULT,
            pinned_extra_width: DOCK_PIN_INDICATOR_WIDTH_DEFAULT,
            icon_width: 14.0,
            font_size: 13.0,
            scroll_margin_ratio: DOCK_TAB_SCROLL_MARGIN_RATIO,
            scroll_speed_factor: DOCK_TAB_SCROLL_SPEED_FACTOR,
            overline_thickness: 2.0,
            pinned_separator_width: 1.0,
            pinned_separator_margin: 3.0,
        }
    }
}

/// Packed RGBA8 color palette for [`DockTabHost::draw`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DockTabHostColors {
    pub bar_bg: u32,
    pub bar_border: u32,
    pub tab_bg: u32,
    pub tab_hovered: u32,
    pub tab_selected: u32,
    pub tab_selected_overline: u32,
    pub tab_pinned_bg: u32,
    pub pinned_separator: u32,
    pub close_x: u32,
    pub unsaved_dot: u32,
    pub button_bg: u32,
    pub button_arrow: u32,
    pub button_disabled_arrow: u32,
    pub reorder_marker: u32,
    pub undock_progress: u32,
}

impl Default for DockTabHostColors {
    fn default() -> Self {
        Self {
            bar_bg: im_col32(28, 30, 36, 255),
            bar_border: im_col32(60, 118, 198, 255),
            tab_bg: im_col32(42, 46, 56, 255),
            tab_hovered: im_col32(64, 108, 168, 255),
            tab_selected: im_col32(58, 92, 146, 255),
            tab_selected_overline: im_col32(92, 162, 255, 255),
            tab_pinned_bg: im_col32(50, 56, 68, 255),
            pinned_separator: im_col32(110, 120, 140, 200),
            close_x: im_col32(215, 220, 230, 255),
            unsaved_dot: im_col32(240, 200, 90, 255),
            button_bg: im_col32(46, 50, 62, 255),
            button_arrow: im_col32(220, 224, 232, 255),
            button_disabled_arrow: im_col32(110, 116, 128, 180),
            reorder_marker: im_col32(112, 180, 255, 255),
            undock_progress: im_col32(255, 168, 72, 220),
        }
    }
}

/// Complete geometry snapshot produced by [`DockTabHost::compute_layout`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DockTabHostLayout {
    pub bar_rect: Rect,
    pub list_button_rect: Option<Rect>,
    pub scroll_left_rect: Option<Rect>,
    pub scroll_right_rect: Option<Rect>,
    pub close_all_button_rect: Option<Rect>,
    pub scrolling_rect: Rect,
    pub tab_rects: Vec<Rect>,
    pub close_button_rects: Vec<Option<Rect>>,
    pub total_tabs_width: f32,
    pub scrolling_max: f32,
    pub is_overflowing: bool,
    pub can_scroll_left: bool,
    pub can_scroll_right: bool,
    pub is_hidden: bool,
    pub auto_hidden: bool,
    /// X coordinate separating the pinned section from normal tabs (if any).
    pub pinned_separator_x: Option<f32>,
}

/// Computes fitted tab widths into `out_widths` without reallocating after warmup.
///
/// Returns the total width including `spacing` between adjacent tabs.
pub fn calc_fitting_widths_into(
    content_widths: &[f32],
    avail_width: f32,
    min_width: f32,
    max_width: f32,
    spacing: f32,
    flags: DockTabHostFlags,
    out_widths: &mut Vec<f32>,
) -> f32 {
    out_widths.clear();
    let count = content_widths.len();
    if count == 0 {
        return 0.0;
    }
    let min_w = min_width.max(1.0);
    let max_w = max_width.max(min_w);
    let gap_total = spacing.max(0.0) * (count.saturating_sub(1) as f32);
    let policy = flags.fitting_policy();

    out_widths.reserve(count);
    let mut sum = 0.0_f32;
    for &cw in content_widths {
        let clamped = cw.clamp(min_w, max_w);
        out_widths.push(clamped);
        sum += clamped;
    }

    if policy == DockTabHostFlags::FITTING_POLICY_SCROLL || avail_width <= 0.0 {
        return sum + gap_total;
    }

    let target_sum = (avail_width - gap_total).max(0.0);
    if sum <= target_sum + FLOAT_EPS {
        return sum + gap_total;
    }

    // For SHRINK policy, allow shrinking below min_w proportionally if needed.
    let floor_w = if policy == DockTabHostFlags::FITTING_POLICY_SHRINK {
        let even = (target_sum / count as f32).max(1.0);
        even.min(min_w)
    } else {
        min_w
    };

    // Iteratively shave width off the widest tabs until total fits or all hit floor_w.
    let mut excess = sum - target_sum;
    for _ in 0..count {
        if excess <= FLOAT_EPS {
            break;
        }
        let mut max_val = floor_w;
        for &w in out_widths.iter() {
            if w > max_val {
                max_val = w;
            }
        }
        if max_val <= floor_w + FLOAT_EPS {
            break;
        }
        let mut second_max = floor_w;
        let mut widest_count = 0usize;
        for &w in out_widths.iter() {
            if (w - max_val).abs() <= FLOAT_EPS {
                widest_count += 1;
            } else if w > second_max {
                second_max = w;
            }
        }
        if widest_count == 0 {
            break;
        }
        let band = max_val - second_max;
        let take_each = (excess / widest_count as f32).min(band);
        if take_each <= 0.0 {
            break;
        }
        for w in out_widths.iter_mut() {
            if (max_val - *w).abs() <= FLOAT_EPS {
                *w = (*w - take_each).max(floor_w);
            }
        }
        excess -= take_each * widest_count as f32;
    }

    let final_sum: f32 = out_widths.iter().sum();
    final_sum + gap_total
}

/// Linearly sweeps `current` toward `target` at `speed` units/second.
#[inline]
pub fn linear_sweep(current: f32, target: f32, speed: f32, dt: f32) -> f32 {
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

/// Clamps horizontal scroll offset into `[0.0, max(0.0, total_width - view_width)]`.
#[inline]
pub fn clamp_scroll_offset(view_width: f32, total_width: f32, offset: f32) -> f32 {
    let max_scroll = (total_width - view_width.max(0.0)).max(0.0);
    offset.clamp(0.0, max_scroll)
}

// ---------------------------------------------------------------------------
// DockTabHost
// ---------------------------------------------------------------------------

/// Complete Dear ImGui Docking tab-bar host manager.
///
/// Manages docked window tabs, pinned sections, deferred selection, close
/// actions (`CloseTab` / `CloseOthers` / `CloseAll` / left / right / unpinned /
/// clean), fitting & scrolling layout, anti-oscillation drag reordering,
/// drag-to-undock threshold detection, overflow list menu, and `DrawList`
/// rendering.
#[derive(Clone, Debug)]
pub struct DockTabHost {
    pub id: Id,
    pub node_id: Id,
    pub host_window_idx: WindowIdx,
    pub flags: DockTabHostFlags,
    pub style: DockTabHostStyle,
    pub tabs: Vec<DockTabEntry>,
    pub selected_tab_id: Id,
    pub next_selected_tab_id: Id,
    pub visible_tab_id: Id,
    pub hovered_tab_id: Id,
    pub want_close_tab_id: Id,
    pub pending_close_id: Id,
    pub context_menu_tab_id: Id,
    pub scrolling_offset: f32,
    pub scrolling_target: f32,
    pub bar_rect: Rect,
    pub want_layout: bool,
    pub is_focused: bool,
    pub last_frame_active: i32,
    pub hidden_tab_bar_toggle: bool,
    pub drag: UndockThresholdState,
    pub reorder_grab_offset_x: f32,
    pub overflow_menu: OverflowMenuState,
    pub last_layout: DockTabHostLayout,
    pub close_confirm_pending: Vec<Id>,
    width_scratch: Vec<f32>,
    content_scratch: Vec<f32>,
}

impl DockTabHost {
    /// Creates a new tab-bar host bound to `node_id`.
    pub fn new(node_id: Id) -> Self {
        let id = hash_data(&node_id.raw().to_le_bytes(), TAB_BAR_ID_SEED);
        Self {
            id,
            node_id,
            host_window_idx: WindowIdx::INVALID,
            flags: DockTabHostFlags::DEFAULT_DOCK,
            style: DockTabHostStyle::default(),
            tabs: Vec::new(),
            selected_tab_id: Id::INVALID,
            next_selected_tab_id: Id::INVALID,
            visible_tab_id: Id::INVALID,
            hovered_tab_id: Id::INVALID,
            want_close_tab_id: Id::INVALID,
            pending_close_id: Id::INVALID,
            context_menu_tab_id: Id::INVALID,
            scrolling_offset: 0.0,
            scrolling_target: 0.0,
            bar_rect: Rect::ZERO,
            want_layout: true,
            is_focused: false,
            last_frame_active: -1,
            hidden_tab_bar_toggle: false,
            drag: UndockThresholdState::new(),
            reorder_grab_offset_x: 0.0,
            overflow_menu: OverflowMenuState::new(),
            last_layout: DockTabHostLayout::default(),
            close_confirm_pending: Vec::new(),
            width_scratch: Vec::new(),
            content_scratch: Vec::new(),
        }
    }

    /// Builder helper to override host flags.
    #[inline]
    pub fn with_flags(mut self, flags: DockTabHostFlags) -> Self {
        self.flags = flags;
        self.want_layout = true;
        self
    }

    /// Builder helper to override host style metrics.
    #[inline]
    pub fn with_style(mut self, style: DockTabHostStyle) -> Self {
        self.style = style;
        self.want_layout = true;
        self
    }

    /// Builder helper to override undock threshold configuration.
    #[inline]
    pub fn with_undock_config(mut self, config: UndockThresholdConfig) -> Self {
        self.drag.config = config;
        self
    }

    /// Replaces host flags and invalidates layout if needed.
    #[inline]
    pub fn set_flags(&mut self, flags: DockTabHostFlags) {
        if self.flags != flags {
            self.flags = flags;
            self.enforce_section_order();
            self.want_layout = true;
        }
    }

    /// Replaces style metrics and marks layout dirty.
    #[inline]
    pub fn set_style(&mut self, style: DockTabHostStyle) {
        self.style = style;
        self.want_layout = true;
    }

    /// Replaces undock threshold configuration.
    #[inline]
    pub fn set_undock_config(&mut self, config: UndockThresholdConfig) {
        self.drag.config = config;
    }

    // -----------------------------------------------------------------------
    // Tab collection queries & mutations
    // -----------------------------------------------------------------------

    #[inline]
    pub fn tab_count(&self) -> usize {
        self.tabs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tabs.is_empty()
    }

    #[inline]
    pub fn tab_index(&self, tab_id: Id) -> Option<usize> {
        self.tabs.iter().position(|t| t.tab_id == tab_id)
    }

    #[inline]
    pub fn find_tab(&self, tab_id: Id) -> Option<&DockTabEntry> {
        self.tabs.iter().find(|t| t.tab_id == tab_id)
    }

    #[inline]
    pub fn find_tab_mut(&mut self, tab_id: Id) -> Option<&mut DockTabEntry> {
        self.tabs.iter_mut().find(|t| t.tab_id == tab_id)
    }

    #[inline]
    pub fn selected_tab(&self) -> Option<&DockTabEntry> {
        self.find_tab(self.selected_tab_id)
    }

    /// Adds a new tab entry (if its `tab_id` is not already present) and
    /// enforces section ordering. Returns the inserted/existing tab's index.
    pub fn add_tab(&mut self, mut entry: DockTabEntry) -> usize {
        if let Some(existing) = self.tab_index(entry.tab_id) {
            return existing;
        }
        entry.dock_node_id = self.node_id;
        entry.display_order = self.tabs.len() as i32;
        if entry.flags.contains(DockTabFlags::SET_SELECTED) {
            entry.flags.remove(DockTabFlags::SET_SELECTED);
            self.next_selected_tab_id = entry.tab_id;
        }
        let tab_id = entry.tab_id;
        self.tabs.push(entry);
        self.enforce_section_order();
        if !self.selected_tab_id.is_valid() {
            self.selected_tab_id = tab_id;
            self.visible_tab_id = tab_id;
        }
        self.want_layout = true;
        self.tab_index(tab_id).unwrap_or(0)
    }

    /// Updates an existing tab matching `entry.tab_id`, or appends it if absent.
    pub fn upsert_tab(&mut self, entry: DockTabEntry) -> usize {
        if let Some(idx) = self.tab_index(entry.tab_id) {
            let tab_id = entry.tab_id;
            let select_req = entry.flags.contains(DockTabFlags::SET_SELECTED);
            let mut updated = entry;
            updated.dock_node_id = self.node_id;
            updated.flags.remove(DockTabFlags::SET_SELECTED);
            self.tabs[idx] = updated;
            if select_req {
                self.next_selected_tab_id = tab_id;
            }
            self.enforce_section_order();
            self.want_layout = true;
            return self.tab_index(tab_id).unwrap_or(idx);
        }
        self.add_tab(entry)
    }

    /// Removes the tab with `tab_id` immediately without confirmation guards.
    ///
    /// Updates selection using Dear ImGui's neighbor fallback rule.
    pub fn remove_tab(&mut self, tab_id: Id) -> Option<DockTabEntry> {
        let idx = self.tab_index(tab_id)?;
        let removed = self.tabs.remove(idx);

        if self.selected_tab_id == tab_id {
            self.selected_tab_id = calc_neighbor_selection_index(idx, self.tabs.len())
                .map(|ni| self.tabs[ni].tab_id)
                .unwrap_or(Id::INVALID);
        }
        if self.next_selected_tab_id == tab_id {
            self.next_selected_tab_id = Id::INVALID;
        }
        if self.visible_tab_id == tab_id {
            self.visible_tab_id = self.selected_tab_id;
        }
        if self.hovered_tab_id == tab_id {
            self.hovered_tab_id = Id::INVALID;
        }
        if self.context_menu_tab_id == tab_id {
            self.context_menu_tab_id = Id::INVALID;
        }
        if self.drag.active_tab_id == tab_id {
            self.drag.cancel();
        }
        self.close_confirm_pending.retain(|&id| id != tab_id);
        self.reindex_display_order();
        self.want_layout = true;
        Some(removed)
    }

    /// Synchronizes tabs against an active docked window ID list, preserving
    /// existing user order, pinned state, and dropping stale entries.
    pub fn sync_windows(&mut self, active: &[(Id, &str, WindowIdx)]) {
        self.tabs.retain(|t| active.iter().any(|&(id, _, _)| id == t.tab_id));
        for &(id, title, win_idx) in active {
            if !id.is_valid() {
                continue;
            }
            if let Some(existing) = self.tabs.iter_mut().find(|t| t.tab_id == id) {
                existing.window_idx = win_idx;
                if existing.title != title {
                    existing.title.clear();
                    existing.title.push_str(title);
                    existing.name_hash = hash_str(title.as_bytes(), self.node_id.raw());
                }
            } else {
                let mut entry = DockTabEntry::with_id(id, title, win_idx, self.node_id);
                entry.display_order = self.tabs.len() as i32;
                self.tabs.push(entry);
            }
        }
        self.enforce_section_order();
        self.apply_deferred_selection();
        if !self.selected_tab_id.is_valid() || self.tab_index(self.selected_tab_id).is_none() {
            self.selected_tab_id = self.tabs.first().map(|t| t.tab_id).unwrap_or(Id::INVALID);
            self.visible_tab_id = self.selected_tab_id;
        }
        self.want_layout = true;
    }

    // -----------------------------------------------------------------------
    // Selection
    // -----------------------------------------------------------------------

    /// Defers selection of `tab_id` until [`Self::apply_deferred_selection`]
    /// (mirrors Dear ImGui so at most one tab body submits per frame).
    #[inline]
    pub fn request_select_tab(&mut self, tab_id: Id) {
        if tab_id.is_valid() && self.tab_index(tab_id).is_some() {
            self.next_selected_tab_id = tab_id;
        }
    }

    /// Applies any queued deferred selection and returns `true` if changed.
    pub fn apply_deferred_selection(&mut self) -> bool {
        if !self.next_selected_tab_id.is_valid() {
            return false;
        }
        let target = self.next_selected_tab_id;
        self.next_selected_tab_id = Id::INVALID;
        if self.tab_index(target).is_some() && self.selected_tab_id != target {
            self.selected_tab_id = target;
            self.visible_tab_id = target;
            return true;
        }
        false
    }

    /// Immediately switches selection to `tab_id` if present.
    pub fn select_tab_immediate(&mut self, tab_id: Id) -> bool {
        if self.tab_index(tab_id).is_none() {
            return false;
        }
        let changed = self.selected_tab_id != tab_id;
        self.selected_tab_id = tab_id;
        self.visible_tab_id = tab_id;
        self.next_selected_tab_id = Id::INVALID;
        if let Some(idx) = self.tab_index(tab_id) {
            self.tabs[idx].last_frame_selected = self.last_frame_active;
        }
        if changed {
            self.scroll_to_selected();
        }
        changed
    }

    /// Selects the tab at `index` (returns `false` if out of bounds).
    pub fn select_tab_by_index(&mut self, index: usize) -> bool {
        let Some(tab_id) = self.tabs.get(index).map(|t| t.tab_id) else {
            return false;
        };
        self.select_tab_immediate(tab_id)
    }

    /// Advances selection to the next tab (wraps around when `wrap` is true).
    pub fn select_next_tab(&mut self, wrap: bool) -> bool {
        let len = self.tabs.len();
        if len == 0 {
            return false;
        }
        let cur = self.tab_index(self.selected_tab_id).unwrap_or(0);
        let next = if cur + 1 < len {
            cur + 1
        } else if wrap {
            0
        } else {
            cur
        };
        self.select_tab_by_index(next)
    }

    /// Moves selection to the previous tab (wraps around when `wrap` is true).
    pub fn select_prev_tab(&mut self, wrap: bool) -> bool {
        let len = self.tabs.len();
        if len == 0 {
            return false;
        }
        let cur = self.tab_index(self.selected_tab_id).unwrap_or(0);
        let prev = if cur > 0 {
            cur - 1
        } else if wrap {
            len - 1
        } else {
            0
        };
        self.select_tab_by_index(prev)
    }

    /// Selects the first tab in the strip.
    #[inline]
    pub fn select_first_tab(&mut self) -> bool {
        self.select_tab_by_index(0)
    }

    /// Selects the last tab in the strip.
    #[inline]
    pub fn select_last_tab(&mut self) -> bool {
        if self.tabs.is_empty() {
            return false;
        }
        self.select_tab_by_index(self.tabs.len() - 1)
    }

    // -----------------------------------------------------------------------
    // Pinning & section ordering
    // -----------------------------------------------------------------------

    /// Returns the number of tabs currently marked `PINNED`.
    pub fn pinned_count(&self) -> usize {
        self.tabs.iter().filter(|t| t.is_pinned()).count()
    }

    /// Returns the number of unpinned tabs.
    #[inline]
    pub fn unpinned_count(&self) -> usize {
        self.tabs.len() - self.pinned_count()
    }

    /// Pins or unpins `tab_id` and stably re-sorts sections so pinned tabs
    /// stay grouped at the left edge.
    pub fn set_tab_pinned(&mut self, tab_id: Id, pinned: bool) -> bool {
        let Some(idx) = self.tab_index(tab_id) else {
            return false;
        };
        let was_pinned = self.tabs[idx].is_pinned();
        if was_pinned == pinned {
            return false;
        }
        self.tabs[idx].flags.set(DockTabFlags::PINNED, pinned);
        self.enforce_section_order();
        self.want_layout = true;
        true
    }

    /// Toggles pinned state of `tab_id`, returning the new pinned state.
    pub fn toggle_tab_pinned(&mut self, tab_id: Id) -> Option<bool> {
        let idx = self.tab_index(tab_id)?;
        let next = !self.tabs[idx].is_pinned();
        self.set_tab_pinned(tab_id, next);
        Some(next)
    }

    /// Updates `UNSAVED_DOCUMENT` flag for `tab_id`.
    pub fn set_tab_unsaved(&mut self, tab_id: Id, unsaved: bool) -> bool {
        let Some(tab) = self.find_tab_mut(tab_id) else {
            return false;
        };
        tab.flags.set(DockTabFlags::UNSAVED_DOCUMENT, unsaved);
        self.want_layout = true;
        true
    }

    /// Updates the display title for `tab_id`.
    pub fn set_tab_title(&mut self, tab_id: Id, title: impl Into<String>) -> bool {
        let node_id = self.node_id;
        let Some(tab) = self.find_tab_mut(tab_id) else {
            return false;
        };
        let new_title = title.into();
        tab.name_hash = hash_str(new_title.as_bytes(), node_id.raw());
        tab.title = new_title;
        self.want_layout = true;
        true
    }

    /// Updates tooltip text for `tab_id`.
    pub fn set_tab_tooltip(&mut self, tab_id: Id, tooltip: impl Into<String>) -> bool {
        let Some(tab) = self.find_tab_mut(tab_id) else {
            return false;
        };
        tab.tooltip = tooltip.into();
        true
    }

    /// Replaces flags on `tab_id` and enforces section ordering.
    pub fn set_tab_flags(&mut self, tab_id: Id, flags: DockTabFlags) -> bool {
        let Some(tab) = self.find_tab_mut(tab_id) else {
            return false;
        };
        tab.flags = flags;
        self.enforce_section_order();
        self.want_layout = true;
        true
    }

    /// Stably buckets tabs into `Pinned -> Normal -> Trailing` order.
    pub fn enforce_section_order(&mut self) {
        let flags = self.flags;
        self.tabs.sort_by_key(|t| t.section(flags));
        self.reindex_display_order();
    }

    fn reindex_display_order(&mut self) {
        for (i, tab) in self.tabs.iter_mut().enumerate() {
            tab.display_order = i as i32;
        }
    }

    /// Returns `true` if `tab_id` can legally be moved to `target_index`
    /// without crossing section boundaries or `NO_REORDER` blockers.
    pub fn can_move_tab_to(&self, tab_id: Id, target_index: usize) -> bool {
        if self.flags.contains(DockTabHostFlags::NO_REORDER) || self.tabs.len() <= 1 {
            return false;
        }
        let Some(from) = self.tab_index(tab_id) else {
            return false;
        };
        if target_index >= self.tabs.len() || from == target_index {
            return false;
        }
        if !self.tabs[from].is_reorderable(self.flags) {
            return false;
        }
        let sec = self.tabs[from].section(self.flags);
        if self.tabs[target_index].section(self.flags) != sec {
            return false;
        }
        let (lo, hi) = if from < target_index {
            (from + 1, target_index)
        } else {
            (target_index, from - 1)
        };
        for idx in lo..=hi {
            if !self.tabs[idx].is_reorderable(self.flags) {
                return false;
            }
        }
        true
    }

    /// Moves `tab_id` to `target_index` within its section if legal.
    pub fn move_tab(&mut self, tab_id: Id, target_index: usize) -> bool {
        if !self.can_move_tab_to(tab_id, target_index) {
            return false;
        }
        let Some(from) = self.tab_index(tab_id) else {
            return false;
        };
        let item = self.tabs.remove(from);
        self.tabs.insert(target_index, item);
        self.reindex_display_order();
        self.want_layout = true;
        true
    }

    /// Swaps two adjacent or same-section tabs directly.
    pub fn swap_tabs(&mut self, a_idx: usize, b_idx: usize) -> bool {
        if a_idx == b_idx || a_idx >= self.tabs.len() || b_idx >= self.tabs.len() {
            return false;
        }
        if self.tabs[a_idx].section(self.flags) != self.tabs[b_idx].section(self.flags) {
            return false;
        }
        if !self.tabs[a_idx].is_reorderable(self.flags)
            || !self.tabs[b_idx].is_reorderable(self.flags)
        {
            return false;
        }
        self.tabs.swap(a_idx, b_idx);
        self.reindex_display_order();
        self.want_layout = true;
        true
    }

    /// Sorts tabs alphabetically by visible label within each section.
    pub fn sort_tabs_by_title(&mut self, ascending: bool) {
        let flags = self.flags;
        self.tabs.sort_by(|a, b| {
            let sec_ord = a.section(flags).cmp(&b.section(flags));
            if sec_ord != core::cmp::Ordering::Equal {
                return sec_ord;
            }
            let ord = a
                .display_label()
                .to_ascii_lowercase()
                .cmp(&b.display_label().to_ascii_lowercase());
            if ascending { ord } else { ord.reverse() }
        });
        self.reindex_display_order();
        self.want_layout = true;
    }

    /// Sorts tabs by their `display_order` key within each section.
    pub fn sort_tabs_by_display_order(&mut self) {
        let flags = self.flags;
        self.tabs
            .sort_by_key(|t| (t.section(flags), t.display_order));
        self.reindex_display_order();
        self.want_layout = true;
    }

    // -----------------------------------------------------------------------
    // Close actions
    // -----------------------------------------------------------------------

    /// Marks `tab_id` for closure (mirrors `ImGui::SetTabItemClosed`).
    pub fn request_close_tab(&mut self, tab_id: Id) {
        if let Some(idx) = self.tab_index(tab_id) {
            self.tabs[idx].want_close = true;
            self.want_close_tab_id = tab_id;
        } else {
            self.pending_close_id = tab_id;
        }
    }

    /// Requests closing a tab by title (mirrors `ImGui::SetTabItemClosed(label)`).
    pub fn request_close_by_title(&mut self, title: &str) -> bool {
        let visible = find_rendered_text_end(title);
        if let Some(pos) = self
            .tabs
            .iter()
            .position(|t| t.title == title || t.display_label() == visible)
        {
            let id = self.tabs[pos].tab_id;
            self.request_close_tab(id);
            true
        } else {
            false
        }
    }

    /// Takes and clears the pending single-tab close request.
    #[inline]
    pub fn take_pending_close(&mut self) -> Option<Id> {
        let id = self.want_close_tab_id;
        self.want_close_tab_id = Id::INVALID;
        if id.is_valid() { Some(id) } else { None }
    }

    /// Executes a close action while respecting `can_close`, pinned status,
    /// `NO_CLOSE_BUTTON`, and `NO_ASSUMED_CLOSURE` guards.
    pub fn execute_close_action(&mut self, action: DockTabCloseAction) -> DockTabCloseResult {
        match action {
            DockTabCloseAction::None => DockTabCloseResult {
                new_selected_id: self.selected_tab_id,
                ..DockTabCloseResult::default()
            },
            DockTabCloseAction::CloseTab(id) => self.close_tab(id),
            DockTabCloseAction::CloseOthers(keep_id) => self.close_others(keep_id),
            DockTabCloseAction::CloseAll => self.close_all(),
            DockTabCloseAction::CloseToRight(pivot_id) => self.close_to_right(pivot_id),
            DockTabCloseAction::CloseToLeft(pivot_id) => self.close_to_left(pivot_id),
            DockTabCloseAction::CloseUnpinned => self.close_unpinned(),
            DockTabCloseAction::CloseClean => self.close_clean(),
        }
    }

    fn close_matching<F>(&mut self, mut should_attempt: F) -> DockTabCloseResult
    where
        F: FnMut(usize, &DockTabEntry) -> bool,
    {
        let mut result = DockTabCloseResult::default();
        let mut to_remove: Vec<Id> = Vec::new();
        let mut select_guard_id = Id::INVALID;

        for (idx, tab) in self.tabs.iter().enumerate() {
            if !should_attempt(idx, tab) {
                continue;
            }
            if !tab.is_closeable(self.flags) {
                result.skipped_ids.push(tab.tab_id);
                continue;
            }
            if tab.flags.contains(DockTabFlags::NO_ASSUMED_CLOSURE) {
                result.skipped_ids.push(tab.tab_id);
                result.confirmation_needed_ids.push(tab.tab_id);
                if !self.close_confirm_pending.contains(&tab.tab_id) {
                    self.close_confirm_pending.push(tab.tab_id);
                }
                if !select_guard_id.is_valid() {
                    select_guard_id = tab.tab_id;
                }
                continue;
            }
            to_remove.push(tab.tab_id);
        }

        for id in to_remove {
            if self.remove_tab(id).is_some() {
                result.closed_ids.push(id);
            }
        }

        // Dear ImGui behavior: tabs with NO_ASSUMED_CLOSURE become selected on close attempt.
        if select_guard_id.is_valid() && self.tab_index(select_guard_id).is_some() {
            self.select_tab_immediate(select_guard_id);
        }
        result.new_selected_id = self.selected_tab_id;
        result
    }

    /// Closes a single tab by ID, honoring closeability and `NO_ASSUMED_CLOSURE`.
    pub fn close_tab(&mut self, tab_id: Id) -> DockTabCloseResult {
        self.close_matching(|_, t| t.tab_id == tab_id)
    }

    /// Closes every closeable tab except `keep_id`.
    pub fn close_others(&mut self, keep_id: Id) -> DockTabCloseResult {
        self.close_matching(|_, t| t.tab_id != keep_id)
    }

    /// Closes every closeable tab in the host (skips pinned unless
    /// [`DockTabHostFlags::ALLOW_CLOSE_PINNED`] is set).
    pub fn close_all(&mut self) -> DockTabCloseResult {
        self.close_matching(|_, _| true)
    }

    /// Closes all closeable tabs positioned to the right of `pivot_id`.
    pub fn close_to_right(&mut self, pivot_id: Id) -> DockTabCloseResult {
        let Some(pivot) = self.tab_index(pivot_id) else {
            return DockTabCloseResult {
                new_selected_id: self.selected_tab_id,
                ..DockTabCloseResult::default()
            };
        };
        self.close_matching(|idx, _| idx > pivot)
    }

    /// Closes all closeable tabs positioned to the left of `pivot_id`.
    pub fn close_to_left(&mut self, pivot_id: Id) -> DockTabCloseResult {
        let Some(pivot) = self.tab_index(pivot_id) else {
            return DockTabCloseResult {
                new_selected_id: self.selected_tab_id,
                ..DockTabCloseResult::default()
            };
        };
        self.close_matching(|idx, _| idx < pivot)
    }

    /// Closes all closeable unpinned tabs.
    pub fn close_unpinned(&mut self) -> DockTabCloseResult {
        self.close_matching(|_, t| !t.is_pinned())
    }

    /// Closes all closeable tabs that do not carry `UNSAVED_DOCUMENT`.
    pub fn close_clean(&mut self) -> DockTabCloseResult {
        self.close_matching(|_, t| !t.is_unsaved())
    }

    /// Handles a middle-mouse click on `tab_id`.
    pub fn handle_middle_click(&mut self, tab_id: Id) -> DockTabCloseResult {
        let Some(tab) = self.find_tab(tab_id) else {
            return DockTabCloseResult {
                new_selected_id: self.selected_tab_id,
                ..DockTabCloseResult::default()
            };
        };
        if !tab.is_middle_click_closeable(self.flags) {
            return DockTabCloseResult {
                skipped_ids: vec![tab_id],
                new_selected_id: self.selected_tab_id,
                ..DockTabCloseResult::default()
            };
        }
        self.close_tab(tab_id)
    }

    /// Handles a primary click on `tab_id` (optionally hitting its close X).
    pub fn handle_tab_click(&mut self, tab_id: Id, clicked_close_btn: bool) -> DockTabCloseResult {
        if clicked_close_btn {
            return self.close_tab(tab_id);
        }
        self.select_tab_immediate(tab_id);
        DockTabCloseResult {
            new_selected_id: self.selected_tab_id,
            ..DockTabCloseResult::default()
        }
    }

    // -----------------------------------------------------------------------
    // Tab bar visibility & chrome queries
    // -----------------------------------------------------------------------

    /// Returns `true` when the tab bar strip should be visible this frame.
    pub fn should_show_tab_bar(&self) -> bool {
        if self.tabs.is_empty() || self.flags.contains(DockTabHostFlags::NO_TAB_BAR) {
            return false;
        }
        if self.flags.contains(DockTabHostFlags::HIDDEN_TAB_BAR) && !self.hidden_tab_bar_toggle {
            return false;
        }
        if self.flags.contains(DockTabHostFlags::AUTO_HIDE_TAB_BAR) && self.tabs.len() <= 1 {
            return false;
        }
        true
    }

    /// Toggles temporary display of a `HIDDEN_TAB_BAR` strip.
    #[inline]
    pub fn toggle_hidden_tab_bar(&mut self) {
        self.hidden_tab_bar_toggle = !self.hidden_tab_bar_toggle;
        self.want_layout = true;
    }

    /// Returns `true` if the tab bar displays the overflow window list button.
    #[inline]
    pub const fn has_window_menu_button(&self) -> bool {
        !self.flags.contains(DockTabHostFlags::NO_WINDOW_MENU_BUTTON)
    }

    /// Returns `true` if the tab bar exposes close buttons.
    #[inline]
    pub const fn has_close_button_on_bar(&self) -> bool {
        !self.flags.contains(DockTabHostFlags::NO_CLOSE_BUTTON)
    }

    // -----------------------------------------------------------------------
    // Layout, fitting, and scrolling
    // -----------------------------------------------------------------------

    /// Computes full tab-bar geometry, fitting widths, overflow scroll arrows,
    /// pinned separator coordinate, and per-tab bounding boxes.
    pub fn compute_layout(&mut self, bar_rect: Rect, approx_char_width: f32) -> &DockTabHostLayout {
        self.bar_rect = bar_rect;
        let is_hidden = self.tabs.is_empty()
            || self.flags.contains(DockTabHostFlags::NO_TAB_BAR)
            || (self.flags.contains(DockTabHostFlags::HIDDEN_TAB_BAR)
                && !self.hidden_tab_bar_toggle);
        let auto_hidden =
            self.flags.contains(DockTabHostFlags::AUTO_HIDE_TAB_BAR) && self.tabs.len() <= 1;

        self.last_layout.bar_rect = bar_rect;
        self.last_layout.is_hidden = is_hidden;
        self.last_layout.auto_hidden = auto_hidden;
        self.last_layout.tab_rects.clear();
        self.last_layout.close_button_rects.clear();
        self.last_layout.list_button_rect = None;
        self.last_layout.scroll_left_rect = None;
        self.last_layout.scroll_right_rect = None;
        self.last_layout.close_all_button_rect = None;
        self.last_layout.pinned_separator_x = None;

        if is_hidden || auto_hidden {
            self.last_layout.scrolling_rect = Rect::from_pos_size(bar_rect.min, Vec2::ZERO);
            self.last_layout.total_tabs_width = 0.0;
            self.last_layout.scrolling_max = 0.0;
            self.last_layout.is_overflowing = false;
            self.last_layout.can_scroll_left = false;
            self.last_layout.can_scroll_right = false;
            self.scrolling_offset = 0.0;
            self.scrolling_target = 0.0;
            self.want_layout = false;
            return &self.last_layout;
        }

        let bar_w = bar_rect.width().max(0.0);
        let bar_h = bar_rect.height().max(self.style.tab_height).max(1.0);
        let btn_sz = bar_h.min(bar_w.max(1.0)).floor();
        let y0 = bar_rect.min.y;
        let y1 = y0 + bar_h;

        let mut min_x = bar_rect.min.x;
        let mut max_x = bar_rect.max.x;

        // Window list / overflow dropdown button on the right (docking style) or left.
        let list_btn = if self.has_window_menu_button() && (max_x - min_x) >= btn_sz {
            let r = Rect::from_coords(min_x, y0, min_x + btn_sz, y1);
            min_x += btn_sz + 1.0;
            Some(r)
        } else {
            None
        };

        // Measure ideal content widths for all tabs (reusing scratch Vec).
        self.content_scratch.clear();
        self.content_scratch.reserve(self.tabs.len());
        let char_w = approx_char_width.max(1.0);
        let mut pinned_count = 0usize;
        for tab in &self.tabs {
            if tab.section(self.flags) == DockTabSection::Pinned {
                pinned_count += 1;
            }
            let label_w = tab.display_label().chars().count() as f32 * char_w;
            let ideal = tab.calc_desired_width(label_w, &self.style, self.flags);
            self.content_scratch.push(ideal);
        }

        let sep_extra = if pinned_count > 0 && pinned_count < self.tabs.len() {
            self.style.pinned_separator_width + self.style.pinned_separator_margin * 2.0
        } else {
            0.0
        };

        let avail_no_scroll = (max_x - min_x - sep_extra).max(0.0);
        let raw_total = calc_fitting_widths_into(
            &self.content_scratch,
            avail_no_scroll,
            self.style.tab_min_width,
            self.style.tab_max_width,
            self.style.tab_spacing,
            self.flags,
            &mut self.width_scratch,
        ) + sep_extra;

        let is_overflowing = raw_total > (max_x - min_x).max(0.0) + FLOAT_EPS;

        // Reserve < > scroll buttons when overflowing and bar is wide enough.
        let (scroll_left_rect, scroll_right_rect) =
            if is_overflowing && (max_x - min_x) >= btn_sz * 2.0 + 2.0 {
                let right = Rect::from_coords(max_x - btn_sz, y0, max_x, y1);
                let left =
                    Rect::from_coords(max_x - btn_sz * 2.0 - 1.0, y0, max_x - btn_sz - 1.0, y1);
                max_x = (left.min.x - 1.0).max(min_x);
                (Some(left), Some(right))
            } else {
                (None, None)
            };

        let scrolling_rect = Rect::from_coords(min_x, y0, max_x, y1);
        let final_avail = (scrolling_rect.width() - sep_extra).max(0.0);

        let total_tabs_width = calc_fitting_widths_into(
            &self.content_scratch,
            final_avail,
            self.style.tab_min_width,
            self.style.tab_max_width,
            self.style.tab_spacing,
            self.flags,
            &mut self.width_scratch,
        ) + sep_extra;

        let scrolling_max = (total_tabs_width - scrolling_rect.width()).max(0.0);
        self.scrolling_offset = clamp_scroll_offset(
            scrolling_rect.width(),
            total_tabs_width,
            self.scrolling_offset,
        );
        self.scrolling_target = clamp_scroll_offset(
            scrolling_rect.width(),
            total_tabs_width,
            self.scrolling_target,
        );

        // Assign offsets and build screen-space rects.
        let mut cursor_x = 0.0_f32;
        let mut pinned_sep_x: Option<f32> = None;
        for (i, tab) in self.tabs.iter_mut().enumerate() {
            if pinned_count > 0 && i == pinned_count {
                let sep_local_x = cursor_x + self.style.pinned_separator_margin;
                pinned_sep_x = Some(scrolling_rect.min.x + sep_local_x - self.scrolling_offset);
                cursor_x += sep_extra;
            }
            tab.content_width = self.content_scratch[i];
            tab.width = self.width_scratch[i];
            tab.offset = cursor_x;
            cursor_x += tab.width + self.style.tab_spacing;

            let rect = tab.calc_rect(scrolling_rect.min, bar_h, self.scrolling_offset);
            let close_rect = if tab.is_closeable(self.flags) || tab.is_unsaved() {
                Some(tab.calc_close_button_rect(
                    rect,
                    self.style.frame_padding,
                    self.style.font_size,
                ))
            } else {
                None
            };
            self.last_layout.tab_rects.push(rect);
            self.last_layout.close_button_rects.push(close_rect);
        }

        self.last_layout.list_button_rect = list_btn;
        self.last_layout.scroll_left_rect = scroll_left_rect;
        self.last_layout.scroll_right_rect = scroll_right_rect;
        self.last_layout.scrolling_rect = scrolling_rect;
        self.last_layout.total_tabs_width = total_tabs_width;
        self.last_layout.scrolling_max = scrolling_max;
        self.last_layout.is_overflowing = total_tabs_width > scrolling_rect.width() + FLOAT_EPS;
        self.last_layout.can_scroll_left = self.scrolling_offset > FLOAT_EPS;
        self.last_layout.can_scroll_right = self.scrolling_offset < scrolling_max - FLOAT_EPS;
        self.last_layout.pinned_separator_x = pinned_sep_x;
        self.want_layout = false;

        &self.last_layout
    }

    /// Maximum legal horizontal scroll offset from the last layout.
    #[inline]
    pub fn max_scroll(&self) -> f32 {
        self.last_layout.scrolling_max
    }

    /// Sets horizontal scroll offset immediately (clamped to valid range).
    #[inline]
    pub fn set_scroll_offset(&mut self, offset: f32) {
        let clamped = clamp_scroll_offset(
            self.last_layout.scrolling_rect.width(),
            self.last_layout.total_tabs_width,
            offset,
        );
        self.scrolling_offset = clamped;
        self.scrolling_target = clamped;
    }

    /// Adjusts `scrolling_target` so `tab_id` sits cleanly inside the strip.
    pub fn scroll_to_tab(&mut self, tab_id: Id) -> bool {
        let Some(tab) = self.find_tab(tab_id) else {
            return false;
        };
        let view_w = self.last_layout.scrolling_rect.width();
        let total_w = self.last_layout.total_tabs_width;
        if view_w <= 0.0 || total_w <= view_w {
            self.scrolling_target = 0.0;
            return false;
        }
        let margin = (view_w * self.style.scroll_margin_ratio).max(0.0);
        let tab_min = tab.offset;
        let tab_max = tab.offset + tab.width;
        let mut target = self.scrolling_target;
        if tab_min < target + margin {
            target = tab_min - margin;
        }
        if tab_max > target + view_w - margin {
            if tab.width + margin * 2.0 >= view_w {
                target = tab_min;
            } else {
                target = tab_max - view_w + margin;
            }
        }
        let clamped = clamp_scroll_offset(view_w, total_w, target);
        let changed = (clamped - self.scrolling_target).abs() > FLOAT_EPS;
        self.scrolling_target = clamped;
        changed
    }

    /// Scrolls the strip so the currently selected tab is visible.
    #[inline]
    pub fn scroll_to_selected(&mut self) -> bool {
        self.scroll_to_tab(self.selected_tab_id)
    }

    /// Steps scroll target left (`dir < 0`) or right (`dir > 0`) by one tab.
    pub fn scroll_step(&mut self, dir: i8) -> f32 {
        let view_w = self.last_layout.scrolling_rect.width();
        let total_w = self.last_layout.total_tabs_width;
        if dir == 0 || view_w <= 0.0 || total_w <= view_w {
            self.scrolling_target = 0.0;
            return 0.0;
        }
        let next = if dir < 0 {
            let mut best: Option<f32> = None;
            for t in &self.tabs {
                if t.offset < self.scrolling_target - 1.0 {
                    best = Some(t.offset);
                } else {
                    break;
                }
            }
            best.unwrap_or(self.scrolling_target - view_w * 0.65)
        } else {
            let view_end = self.scrolling_target + view_w;
            let mut best: Option<f32> = None;
            for t in &self.tabs {
                let end = t.offset + t.width;
                if end > view_end + 1.0 {
                    best = Some(end - view_w);
                    break;
                }
            }
            best.unwrap_or(self.scrolling_target + view_w * 0.65)
        };
        self.scrolling_target = clamp_scroll_offset(view_w, total_w, next);
        self.scrolling_target
    }

    /// Advances smooth horizontal scroll animation toward `scrolling_target`.
    pub fn step_scroll_anim(&mut self, dt: f32) -> f32 {
        let view_w = self.last_layout.scrolling_rect.width().max(1.0);
        let speed = view_w * self.style.scroll_speed_factor.max(0.1);
        self.scrolling_offset = linear_sweep(self.scrolling_offset, self.scrolling_target, speed, dt);
        self.scrolling_offset
    }

    // -----------------------------------------------------------------------
    // Drag-to-reorder & drag-to-undock integration
    // -----------------------------------------------------------------------

    /// Begins a pointer press/drag gesture on `tab_id`.
    pub fn begin_tab_drag(&mut self, tab_id: Id, press_pos: Vec2) -> bool {
        let Some(idx) = self.tab_index(tab_id) else {
            return false;
        };
        let tab = &self.tabs[idx];
        let allow_reorder = tab.is_reorderable(self.flags);
        let allow_undock = tab.is_undockable(self.flags);
        let tab_rect = self
            .last_layout
            .tab_rects
            .get(idx)
            .copied()
            .unwrap_or_else(|| {
                tab.calc_rect(
                    self.last_layout.scrolling_rect.min,
                    self.style.tab_height,
                    self.scrolling_offset,
                )
            });
        self.reorder_grab_offset_x = press_pos.x - tab_rect.min.x;
        self.drag.begin_drag(
            tab_id,
            press_pos,
            self.bar_rect,
            tab_rect,
            allow_reorder,
            allow_undock,
        );
        self.select_tab_immediate(tab_id);
        true
    }

    /// Updates an active drag gesture, performing reorder swaps while inside
    /// the bar and emitting [`UndockEvent`] transitions on pull-out/redock.
    pub fn update_tab_drag(&mut self, pointer_pos: Vec2, dt: f32) -> UndockEvent {
        let event = self.drag.update_drag(pointer_pos, dt);
        if self.drag.is_reordering() && self.drag.allow_reorder {
            self.reorder_active_drag(pointer_pos.x);
        }
        event
    }

    /// Performs one anti-oscillation reorder evaluation for the dragged tab.
    pub fn reorder_active_drag(&mut self, pointer_screen_x: f32) -> Option<TabReorderSwap> {
        let drag_id = self.drag.active_tab_id;
        let drag_idx = self.tab_index(drag_id)?;
        let pointer_strip_x =
            pointer_screen_x - self.last_layout.scrolling_rect.min.x + self.scrolling_offset;

        let swap = calc_tab_reorder_target(
            &self.tabs,
            drag_idx,
            pointer_strip_x,
            self.style.tab_spacing,
            self.flags,
            self.drag.last_swap_dir,
            self.drag.last_swap_x,
        )?;

        self.tabs.swap(swap.from_idx, swap.to_idx);
        // Keep offsets synchronized immediately so consecutive drag frames are exact.
        let (lo, hi) = if swap.from_idx < swap.to_idx {
            (swap.from_idx, swap.to_idx)
        } else {
            (swap.to_idx, swap.from_idx)
        };
        let start_x = self.tabs[lo].offset.min(self.tabs[hi].offset);
        self.tabs[lo].offset = start_x;
        self.tabs[hi].offset = start_x + self.tabs[lo].width + self.style.tab_spacing;
        if lo < self.last_layout.tab_rects.len() && hi < self.last_layout.tab_rects.len() {
            let h = self.last_layout.scrolling_rect.height().max(self.style.tab_height);
            self.last_layout.tab_rects[lo] =
                self.tabs[lo].calc_rect(self.last_layout.scrolling_rect.min, h, self.scrolling_offset);
            self.last_layout.tab_rects[hi] =
                self.tabs[hi].calc_rect(self.last_layout.scrolling_rect.min, h, self.scrolling_offset);
        }

        self.drag.last_swap_dir = swap.dir;
        self.drag.last_swap_x = pointer_strip_x;
        self.reindex_display_order();
        self.want_layout = true;
        Some(swap)
    }

    /// Ends the active tab drag gesture.
    #[inline]
    pub fn end_tab_drag(&mut self) -> UndockEvent {
        self.drag.end_drag()
    }

    /// Cancels the active tab drag gesture.
    #[inline]
    pub fn cancel_tab_drag(&mut self) -> UndockEvent {
        self.drag.cancel()
    }

    // -----------------------------------------------------------------------
    // Overflow menu helpers
    // -----------------------------------------------------------------------

    /// Opens the overflow window list menu anchored to the list button (or bar).
    pub fn open_overflow_menu(&mut self) {
        let anchor = self.last_layout.list_button_rect.unwrap_or(self.bar_rect);
        self.overflow_menu.open(anchor);
        self.refresh_overflow_menu();
    }

    /// Closes the overflow menu.
    #[inline]
    pub fn close_overflow_menu(&mut self) {
        self.overflow_menu.close();
    }

    /// Toggles the overflow menu open/closed.
    pub fn toggle_overflow_menu(&mut self) {
        if self.overflow_menu.is_open {
            self.close_overflow_menu();
        } else {
            self.open_overflow_menu();
        }
    }

    /// Rebuilds the cached overflow menu items from the host's current state.
    pub fn refresh_overflow_menu(&mut self) {
        self.overflow_menu.rebuild_items(
            &self.tabs,
            self.selected_tab_id,
            self.last_layout.scrolling_rect,
            self.scrolling_offset,
            self.last_layout.scrolling_rect.min.x,
        );
    }

    /// Picks a tab from the overflow menu, selects it, scrolls it into view,
    /// and closes the popup.
    pub fn pick_overflow_tab(&mut self, tab_id: Id) -> bool {
        if self.tab_index(tab_id).is_none() {
            return false;
        }
        self.select_tab_immediate(tab_id);
        self.scroll_to_tab(tab_id);
        self.overflow_menu.close();
        true
    }

    /// Counts how many tabs are partially or fully clipped outside `scrolling_rect`.
    pub fn overflow_tab_count(&self) -> usize {
        let sr = self.last_layout.scrolling_rect;
        if sr.width() <= 0.0 {
            return 0;
        }
        self.tabs
            .iter()
            .filter(|tab| {
                let min_x = sr.min.x + tab.offset - self.scrolling_offset;
                let max_x = min_x + tab.width;
                min_x < sr.min.x - FLOAT_EPS || max_x > sr.max.x + FLOAT_EPS
            })
            .count()
    }

    // -----------------------------------------------------------------------
    // Hit testing
    // -----------------------------------------------------------------------

    /// Returns the tab ID located at screen coordinate `point` (if any).
    pub fn hit_test_tab(&self, point: Vec2) -> Option<Id> {
        if !self.last_layout.scrolling_rect.contains(point) {
            return None;
        }
        for (idx, rect) in self.last_layout.tab_rects.iter().enumerate() {
            if rect.contains(point) {
                return self.tabs.get(idx).map(|t| t.tab_id);
            }
        }
        None
    }

    /// Returns the tab ID whose close button contains `point` (if any).
    pub fn hit_test_close_button(&self, point: Vec2) -> Option<Id> {
        if !self.last_layout.scrolling_rect.contains(point) {
            return None;
        }
        for (idx, maybe_rect) in self.last_layout.close_button_rects.iter().enumerate() {
            if let Some(r) = maybe_rect
                && r.contains(point)
            {
                let tab = self.tabs.get(idx)?;
                if tab.is_closeable(self.flags) {
                    return Some(tab.tab_id);
                }
            }
        }
        None
    }

    // -----------------------------------------------------------------------
    // Order persistence
    // -----------------------------------------------------------------------

    /// Exports tab IDs in their current display order for layout serialization.
    pub fn export_tab_order(&self) -> Vec<Id> {
        self.tabs.iter().map(|t| t.tab_id).collect()
    }

    /// Reorders tabs to match `saved_order` while keeping unknown tabs in place
    /// and preserving section boundaries (`Pinned` -> `Normal` -> `Trailing`).
    pub fn import_tab_order(&mut self, saved_order: &[Id]) {
        let fallback = saved_order.len() as i32;
        for (idx, tab) in self.tabs.iter_mut().enumerate() {
            tab.display_order = saved_order
                .iter()
                .position(|&id| id == tab.tab_id)
                .map(|p| p as i32)
                .unwrap_or(fallback + idx as i32);
        }
        self.sort_tabs_by_display_order();
    }

    /// Resets transient interaction state (hover, drag, popup, pending close).
    pub fn reset_interaction_state(&mut self) {
        self.hovered_tab_id = Id::INVALID;
        self.context_menu_tab_id = Id::INVALID;
        self.want_close_tab_id = Id::INVALID;
        self.drag.reset();
        self.overflow_menu.close();
        self.close_confirm_pending.clear();
    }

    // -----------------------------------------------------------------------
    // DrawList rendering (geometry-only, backend-agnostic)
    // -----------------------------------------------------------------------

    /// Emits complete tab-bar chrome (background, tabs, pinned separator,
    /// selected overline, unsaved dots, close X glyphs, list/scroll arrows,
    /// drag insertion caret, and undock progress bar) into `dl`.
    pub fn draw(&self, dl: &mut DrawList, colors: &DockTabHostColors) {
        let layout = &self.last_layout;
        if layout.is_hidden || layout.auto_hidden || layout.bar_rect.is_empty() {
            return;
        }

        // Background strip + bottom baseline border.
        dl.add_rect_filled(layout.bar_rect.min, layout.bar_rect.max, colors.bar_bg);
        dl.add_line(
            Vec2::new(layout.bar_rect.min.x, layout.bar_rect.max.y),
            Vec2::new(layout.bar_rect.max.x, layout.bar_rect.max.y),
            colors.bar_border,
            1.5,
        );

        // Overflow list dropdown button (down triangle).
        if let Some(btn) = layout.list_button_rect {
            dl.add_rect_filled(btn.min, btn.max, colors.button_bg);
            draw_arrow_triangle(dl, btn.center(), btn.height() * 0.22, 0, colors.button_arrow);
        }

        // Clipped tab strip region.
        let sr = layout.scrolling_rect;
        if sr.width() > 0.0 && sr.height() > 0.0 {
            dl.push_clip_rect(sr.min, sr.max, true);
            for (idx, tab) in self.tabs.iter().enumerate() {
                let Some(&tab_rect) = layout.tab_rects.get(idx) else {
                    continue;
                };
                if tab_rect.max.x < sr.min.x || tab_rect.min.x > sr.max.x {
                    continue;
                }
                let is_selected = tab.tab_id == self.selected_tab_id;
                let is_hovered = tab.tab_id == self.hovered_tab_id;
                let bg = if is_selected {
                    colors.tab_selected
                } else if is_hovered {
                    colors.tab_hovered
                } else if tab.is_pinned() {
                    colors.tab_pinned_bg
                } else {
                    colors.tab_bg
                };

                dl.add_rect_filled_ex(
                    tab_rect.min,
                    tab_rect.max,
                    bg,
                    3.0,
                    DrawFlags::ROUND_CORNERS_TOP,
                );

                // Selected accent overline.
                if is_selected && self.flags.contains(DockTabHostFlags::DRAW_SELECTED_OVERLINE) {
                    let t = self.style.overline_thickness.max(1.0);
                    dl.add_rect_filled(
                        tab_rect.min,
                        Vec2::new(tab_rect.max.x, tab_rect.min.y + t),
                        colors.tab_selected_overline,
                    );
                }

                // Close X or unsaved dot inside right slot.
                if let Some(Some(slot)) = layout.close_button_rects.get(idx) {
                    let center = slot.center();
                    if tab.is_unsaved() && (!is_hovered || !tab.is_closeable(self.flags)) {
                        let r = (slot.width().min(slot.height()) * 0.25).max(2.0);
                        dl.add_circle_filled(center, r, colors.unsaved_dot);
                    } else if tab.is_closeable(self.flags) {
                        let d = (slot.width().min(slot.height()) * 0.24).max(2.0);
                        dl.add_line(
                            Vec2::new(center.x - d, center.y - d),
                            Vec2::new(center.x + d, center.y + d),
                            colors.close_x,
                            1.5,
                        );
                        dl.add_line(
                            Vec2::new(center.x - d, center.y + d),
                            Vec2::new(center.x + d, center.y - d),
                            colors.close_x,
                            1.5,
                        );
                    }
                }
            }

            // Pinned section separator line.
            if let Some(sep_x) = layout.pinned_separator_x {
                dl.add_line(
                    Vec2::new(sep_x, sr.min.y + 3.0),
                    Vec2::new(sep_x, sr.max.y - 3.0),
                    colors.pinned_separator,
                    self.style.pinned_separator_width.max(1.0),
                );
            }

            // Active drag reorder caret / undock progress indicator.
            if self.drag.is_reordering()
                && let Some(idx) = self.tab_index(self.drag.active_tab_id)
                && let Some(&drag_rect) = layout.tab_rects.get(idx)
            {
                let marker_x = drag_rect.min.x;
                dl.add_line(
                    Vec2::new(marker_x, sr.min.y + 1.0),
                    Vec2::new(marker_x, sr.max.y - 1.0),
                    colors.reorder_marker,
                    2.0,
                );
                if self.drag.undock_progress > 0.05 && self.drag.allow_undock {
                    let bar_w = drag_rect.width() * self.drag.undock_progress.clamp(0.0, 1.0);
                    dl.add_rect_filled(
                        Vec2::new(drag_rect.min.x, drag_rect.max.y - 2.0),
                        Vec2::new(drag_rect.min.x + bar_w, drag_rect.max.y),
                        colors.undock_progress,
                    );
                }
            }

            dl.pop_clip_rect();
        }

        // Scroll left/right buttons.
        if let Some(left) = layout.scroll_left_rect {
            let col = if layout.can_scroll_left {
                colors.button_arrow
            } else {
                colors.button_disabled_arrow
            };
            dl.add_rect_filled(left.min, left.max, colors.button_bg);
            draw_arrow_triangle(dl, left.center(), left.height() * 0.22, -1, col);
        }
        if let Some(right) = layout.scroll_right_rect {
            let col = if layout.can_scroll_right {
                colors.button_arrow
            } else {
                colors.button_disabled_arrow
            };
            dl.add_rect_filled(right.min, right.max, colors.button_bg);
            draw_arrow_triangle(dl, right.center(), right.height() * 0.22, 1, col);
        }
    }
}

/// Emits a small filled triangle arrow (`dir`: `0` = down, `-1` = left, `1` = right).
fn draw_arrow_triangle(dl: &mut DrawList, center: Vec2, r: f32, dir: i8, col: u32) {
    let pts = if dir < 0 {
        [
            Vec2::new(center.x - r, center.y),
            Vec2::new(center.x + r * 0.65, center.y - r),
            Vec2::new(center.x + r * 0.65, center.y + r),
        ]
    } else if dir > 0 {
        [
            Vec2::new(center.x + r, center.y),
            Vec2::new(center.x - r * 0.65, center.y + r),
            Vec2::new(center.x - r * 0.65, center.y - r),
        ]
    } else {
        [
            Vec2::new(center.x - r, center.y - r * 0.55),
            Vec2::new(center.x + r, center.y - r * 0.55),
            Vec2::new(center.x, center.y + r * 0.75),
        ]
    };
    dl.add_convex_poly_filled(&pts, col);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn node_id() -> Id {
        Id(0x1001)
    }

    fn make_tab(id_num: u32, title: &str) -> DockTabEntry {
        DockTabEntry::with_id(Id(id_num), title, WindowIdx(id_num as usize), node_id())
    }

    fn make_host_with_tabs(titles: &[&str]) -> DockTabHost {
        let mut host = DockTabHost::new(node_id());
        for (i, t) in titles.iter().enumerate() {
            host.add_tab(make_tab((i + 1) as u32, t));
        }
        host
    }

    fn bar_rect() -> Rect {
        Rect::from_pos_size(Vec2::new(0.0, 0.0), Vec2::new(600.0, 24.0))
    }

    // --- Tab entry & flags ---

    #[test]
    fn tab_entry_display_label_strips_hash_suffix() {
        let t = make_tab(1, "Inspector##panel_01");
        assert_eq!(t.display_label(), "Inspector");
        assert_eq!(t.effective_tooltip(), "Inspector");

        let t2 = t.with_tooltip("Entity Inspector");
        assert_eq!(t2.effective_tooltip(), "Entity Inspector");
    }

    #[test]
    fn tab_entry_desired_width_respects_icon_pin_and_close() {
        let style = DockTabHostStyle::default();
        let flags = DockTabHostFlags::DEFAULT_DOCK;
        let plain = make_tab(1, "A").with_can_close(false);
        let with_close = make_tab(2, "A").with_can_close(true);
        let with_icon = make_tab(3, "A").with_icon('*');
        let pinned = make_tab(4, "A").with_pinned(true).with_can_close(false);

        let w_plain = plain.calc_desired_width(20.0, &style, flags);
        let w_close = with_close.calc_desired_width(20.0, &style, flags);
        let w_icon = with_icon.calc_desired_width(20.0, &style, flags);
        let w_pinned = pinned.calc_desired_width(20.0, &style, flags);

        assert!(w_close > w_plain);
        assert!(w_icon > w_close);
        assert!(w_pinned > w_plain);
    }

    #[test]
    fn tab_entry_requested_width_overrides_auto() {
        let style = DockTabHostStyle::default();
        let t = make_tab(1, "Very Long Tab Title").with_requested_width(120.0);
        assert_eq!(
            t.calc_desired_width(300.0, &style, DockTabHostFlags::DEFAULT_DOCK),
            120.0
        );
    }

    #[test]
    fn tab_flags_section_calculation() {
        assert_eq!(calc_tab_section(DockTabFlags::NONE, true), DockTabSection::Normal);
        assert_eq!(calc_tab_section(DockTabFlags::PINNED, true), DockTabSection::Pinned);
        assert_eq!(calc_tab_section(DockTabFlags::PINNED, false), DockTabSection::Normal);
        assert_eq!(calc_tab_section(DockTabFlags::LEADING, false), DockTabSection::Pinned);
        assert_eq!(calc_tab_section(DockTabFlags::TRAILING, true), DockTabSection::Trailing);
    }

    // --- Collection & selection ---

    #[test]
    fn add_upsert_remove_and_neighbor_fallback() {
        let mut host = make_host_with_tabs(&["One", "Two", "Three"]);
        assert_eq!(host.tab_count(), 3);
        assert_eq!(host.selected_tab_id, Id(1));

        // Duplicate add returns existing index without duplicating.
        assert_eq!(host.add_tab(make_tab(2, "Two Again")), 1);
        assert_eq!(host.tab_count(), 3);

        // Upsert updates title in place.
        host.upsert_tab(make_tab(2, "Two Updated"));
        assert_eq!(host.find_tab(Id(2)).unwrap().display_label(), "Two Updated");

        // Closing selected middle tab falls back to right neighbor (Three).
        host.select_tab_immediate(Id(2));
        host.remove_tab(Id(2));
        assert_eq!(host.selected_tab_id, Id(3));

        // Closing selected last tab falls back to left neighbor (One).
        host.remove_tab(Id(3));
        assert_eq!(host.selected_tab_id, Id(1));

        // Closing final tab clears selection.
        host.remove_tab(Id(1));
        assert!(host.is_empty());
        assert!(!host.selected_tab_id.is_valid());
    }

    #[test]
    fn deferred_selection_and_wrap_navigation() {
        let mut host = make_host_with_tabs(&["A", "B", "C"]);
        host.request_select_tab(Id(3));
        assert_eq!(host.selected_tab_id, Id(1));
        assert!(host.apply_deferred_selection());
        assert_eq!(host.selected_tab_id, Id(3));
        assert!(!host.apply_deferred_selection());

        // Wrap forward from C -> A.
        assert!(host.select_next_tab(true));
        assert_eq!(host.selected_tab_id, Id(1));

        // Non-wrap backward stays at A.
        assert!(!host.select_prev_tab(false));
        assert_eq!(host.selected_tab_id, Id(1));

        // Wrap backward from A -> C.
        assert!(host.select_prev_tab(true));
        assert_eq!(host.selected_tab_id, Id(3));

        host.select_first_tab();
        assert_eq!(host.selected_tab_id, Id(1));
        host.select_last_tab();
        assert_eq!(host.selected_tab_id, Id(3));
    }

    #[test]
    fn sync_windows_preserves_order_and_pin_state() {
        let mut host = make_host_with_tabs(&["Scene", "Game", "Console"]);
        host.set_tab_pinned(Id(3), true);
        assert_eq!(host.export_tab_order(), vec![Id(3), Id(1), Id(2)]);

        // Drop Game (2), rename Scene (1), add Inspector (4).
        let active = [
            (Id(1), "Scene*", WindowIdx(10)),
            (Id(3), "Console", WindowIdx(30)),
            (Id(4), "Inspector", WindowIdx(40)),
        ];
        host.sync_windows(&active);

        assert_eq!(host.export_tab_order(), vec![Id(3), Id(1), Id(4)]);
        assert!(host.find_tab(Id(3)).unwrap().is_pinned());
        assert_eq!(host.find_tab(Id(1)).unwrap().display_label(), "Scene*");
        assert_eq!(host.find_tab(Id(1)).unwrap().window_idx, WindowIdx(10));
    }

    // --- Pinned tabs & section lock ---

    #[test]
    fn pinned_tabs_stay_grouped_and_cannot_cross_sections() {
        let mut host = make_host_with_tabs(&["A", "B", "C", "D"]);
        assert!(host.set_tab_pinned(Id(3), true));
        assert!(host.set_tab_pinned(Id(4), true));
        assert_eq!(host.pinned_count(), 2);
        assert_eq!(host.unpinned_count(), 2);
        assert_eq!(host.export_tab_order(), vec![Id(3), Id(4), Id(1), Id(2)]);

        // Reorder within pinned succeeds.
        assert!(host.move_tab(Id(4), 0));
        assert_eq!(host.export_tab_order(), vec![Id(4), Id(3), Id(1), Id(2)]);

        // Moving pinned tab into normal section is blocked.
        assert!(!host.can_move_tab_to(Id(4), 2));
        assert!(!host.move_tab(Id(4), 2));

        // Moving normal tab into pinned section is blocked.
        assert!(!host.can_move_tab_to(Id(1), 0));
        assert!(!host.move_tab(Id(1), 0));

        // Toggle back to normal.
        assert_eq!(host.toggle_tab_pinned(Id(4)), Some(false));
        assert_eq!(host.pinned_count(), 1);
        assert_eq!(host.export_tab_order()[0], Id(3));
    }

    #[test]
    fn no_reorder_blocker_prevents_crossing() {
        let mut host = make_host_with_tabs(&["A", "B", "C"]);
        host.set_tab_flags(Id(2), DockTabFlags::NO_REORDER);
        assert!(!host.can_move_tab_to(Id(1), 2));
        assert!(!host.move_tab(Id(1), 2));
        assert!(!host.swap_tabs(0, 1));
    }

    // --- Close actions ---

    #[test]
    fn close_others_and_close_all_respect_pinned_tabs() {
        let mut host = make_host_with_tabs(&["Pin", "Doc1", "Doc2", "Doc3"]);
        host.set_tab_pinned(Id(1), true);

        let res = host.close_others(Id(3));
        assert_eq!(res.closed_ids, vec![Id(2), Id(4)]);
        assert_eq!(res.skipped_ids, vec![Id(1)]);
        assert_eq!(host.export_tab_order(), vec![Id(1), Id(3)]);

        let all = host.close_all();
        assert_eq!(all.closed_ids, vec![Id(3)]);
        assert_eq!(all.skipped_ids, vec![Id(1)]);
        assert_eq!(host.export_tab_order(), vec![Id(1)]);

        // With ALLOW_CLOSE_PINNED, pinned tabs may also close.
        host.set_flags(host.flags | DockTabHostFlags::ALLOW_CLOSE_PINNED);
        let forced = host.close_all();
        assert_eq!(forced.closed_ids, vec![Id(1)]);
        assert!(host.is_empty());
    }

    #[test]
    fn close_to_left_right_unpinned_and_clean() {
        let mut host = make_host_with_tabs(&["A", "B", "C", "D", "E"]);
        let r = host.close_to_right(Id(3));
        assert_eq!(r.closed_ids, vec![Id(4), Id(5)]);
        assert_eq!(host.export_tab_order(), vec![Id(1), Id(2), Id(3)]);

        let l = host.close_to_left(Id(2));
        assert_eq!(l.closed_ids, vec![Id(1)]);
        assert_eq!(host.export_tab_order(), vec![Id(2), Id(3)]);

        host.add_tab(make_tab(6, "Dirty"));
        host.set_tab_unsaved(Id(6), true);
        let clean = host.close_clean();
        assert_eq!(clean.closed_ids, vec![Id(2), Id(3)]);
        assert_eq!(host.export_tab_order(), vec![Id(6)]);

        host.add_tab(make_tab(7, "Pinned"));
        host.set_tab_pinned(Id(7), true);
        let unpinned = host.close_unpinned();
        assert_eq!(unpinned.closed_ids, vec![Id(6)]);
        assert_eq!(host.export_tab_order(), vec![Id(7)]);
    }

    #[test]
    fn close_guard_no_assumed_closure_selects_unsaved_tab() {
        let mut host = make_host_with_tabs(&["Clean", "Unsaved"]);
        host.set_tab_flags(
            Id(2),
            DockTabFlags::UNSAVED_DOCUMENT | DockTabFlags::NO_ASSUMED_CLOSURE,
        );
        host.select_tab_immediate(Id(1));

        let res = host.execute_close_action(DockTabCloseAction::CloseAll);
        assert_eq!(res.closed_ids, vec![Id(1)]);
        assert_eq!(res.confirmation_needed_ids, vec![Id(2)]);
        assert!(res.needs_confirmation());
        assert_eq!(host.selected_tab_id, Id(2));
    }

    #[test]
    fn middle_click_close_respects_flags() {
        let mut host = make_host_with_tabs(&["A", "B", "C"]);
        host.set_tab_flags(Id(2), DockTabFlags::NO_CLOSE_WITH_MIDDLE_MOUSE_BUTTON);

        let skip = host.handle_middle_click(Id(2));
        assert!(!skip.any_closed());
        assert_eq!(skip.skipped_ids, vec![Id(2)]);

        let ok = host.handle_middle_click(Id(3));
        assert_eq!(ok.closed_ids, vec![Id(3)]);

        host.set_flags(host.flags | DockTabHostFlags::NO_CLOSE_WITH_MIDDLE_MOUSE_BUTTON);
        let blocked = host.handle_middle_click(Id(1));
        assert!(!blocked.any_closed());
    }

    // --- Fitting & overflow layout ---

    #[test]
    fn fitting_policy_mixed_shrink_and_scroll() {
        let widths = [120.0, 120.0, 120.0, 120.0];
        let mut out = Vec::new();

        // Scroll preserves full widths.
        let total_scroll = calc_fitting_widths_into(
            &widths,
            240.0,
            40.0,
            200.0,
            2.0,
            DockTabHostFlags::FITTING_POLICY_SCROLL,
            &mut out,
        );
        assert_eq!(out, vec![120.0, 120.0, 120.0, 120.0]);
        assert!((total_scroll - 486.0).abs() < 0.01);

        // Mixed shrinks down to min_width (40) then overflows.
        let total_mixed = calc_fitting_widths_into(
            &widths,
            120.0,
            40.0,
            200.0,
            2.0,
            DockTabHostFlags::FITTING_POLICY_MIXED,
            &mut out,
        );
        assert!(out.iter().all(|&w| (w - 40.0).abs() < 0.01));
        assert!(total_mixed > 120.0);

        // Shrink squeezes below min_width to fit avail_width.
        let total_shrink = calc_fitting_widths_into(
            &widths,
            120.0,
            40.0,
            200.0,
            2.0,
            DockTabHostFlags::FITTING_POLICY_SHRINK,
            &mut out,
        );
        assert!(total_shrink <= 121.0);
        assert!(out.iter().all(|&w| w < 40.0));
    }

    #[test]
    fn layout_overflow_buttons_and_scroll_animation() {
        let mut host = make_host_with_tabs(&[
            "ExplorerWindow",
            "SceneHierarchy",
            "PropertyEditor",
            "AssetBrowser",
            "ShaderGraph",
            "ProfilerView",
        ]);
        host.set_flags(DockTabHostFlags::FITTING_POLICY_SCROLL);
        let narrow = Rect::from_pos_size(Vec2::ZERO, Vec2::new(260.0, 24.0));
        host.compute_layout(narrow, 7.0);

        assert!(host.last_layout.is_overflowing);
        assert!(host.last_layout.list_button_rect.is_some());
        assert!(host.last_layout.scroll_left_rect.is_some());
        assert!(host.last_layout.scroll_right_rect.is_some());
        assert!(!host.last_layout.can_scroll_left);
        assert!(host.last_layout.can_scroll_right);
        assert!(host.overflow_tab_count() >= 2);

        let target = host.scroll_step(1);
        assert!(target > 0.0);
        let mid = host.step_scroll_anim(0.1);
        assert!(mid > 0.0 && mid <= target);
        host.step_scroll_anim(5.0);
        assert!((host.scrolling_offset - target).abs() < 0.01);
    }

    #[test]
    fn layout_emits_pinned_separator_when_mixed() {
        let mut host = make_host_with_tabs(&["Pin", "Doc1", "Doc2"]);
        host.set_tab_pinned(Id(1), true);
        let layout = host.compute_layout(bar_rect(), 7.0);
        assert!(layout.pinned_separator_x.is_some());

        // When every tab is pinned, no separator is emitted.
        host.set_tab_pinned(Id(2), true);
        host.set_tab_pinned(Id(3), true);
        let layout_all_pin = host.compute_layout(bar_rect(), 7.0);
        assert!(layout_all_pin.pinned_separator_x.is_none());
    }

    #[test]
    fn visibility_flags_auto_hide_and_hidden_toggle() {
        let mut host = make_host_with_tabs(&["Only"]);
        host.set_flags(DockTabHostFlags::AUTO_HIDE_TAB_BAR);
        assert!(!host.should_show_tab_bar());
        host.compute_layout(bar_rect(), 7.0);
        assert!(host.last_layout.auto_hidden);

        host.add_tab(make_tab(2, "Second"));
        assert!(host.should_show_tab_bar());

        host.set_flags(DockTabHostFlags::HIDDEN_TAB_BAR);
        assert!(!host.should_show_tab_bar());
        host.toggle_hidden_tab_bar();
        assert!(host.should_show_tab_bar());

        host.set_flags(DockTabHostFlags::NO_TAB_BAR);
        assert!(!host.should_show_tab_bar());
    }

    // --- Drag-to-reorder anti-oscillation math ---

    #[test]
    fn reorder_math_swaps_and_prevents_oscillation() {
        let mut tabs = vec![make_tab(1, "Short"), make_tab(2, "MuchWiderTab")];
        tabs[0].offset = 0.0;
        tabs[0].width = 50.0;
        tabs[1].offset = 52.0;
        tabs[1].width = 140.0;
        let flags = DockTabHostFlags::DEFAULT_DOCK;

        // Pointer only slightly past left edge of wide tab should not swap yet.
        assert!(calc_tab_reorder_target(&tabs, 0, 80.0, 2.0, flags, 0, 0.0).is_none());

        // Pointer past anti-oscillation threshold swaps right.
        let swap = calc_tab_reorder_target(&tabs, 0, 140.0, 2.0, flags, 0, 0.0).unwrap();
        assert_eq!(swap.from_idx, 0);
        assert_eq!(swap.to_idx, 1);
        assert_eq!(swap.dir, 1);

        // Immediately after swapping right (last_swap_dir=+1, last_swap_x=140),
        // keeping pointer still does NOT swap back left.
        tabs.swap(0, 1);
        tabs[0].offset = 0.0;
        tabs[1].offset = 142.0;
        assert!(calc_tab_reorder_target(&tabs, 1, 140.0, 2.0, flags, 1, 140.0).is_none());
    }

    #[test]
    fn reorder_clamped_x_and_insertion_marker() {
        let mut host = make_host_with_tabs(&["Pin", "A", "B"]);
        host.set_tab_pinned(Id(1), true);
        host.compute_layout(bar_rect(), 7.0);

        let clamped = calc_drag_clamped_x(&host.tabs, 1, 0.0, host.flags);
        assert!(clamped >= host.tabs[1].offset);

        let marker = calc_insertion_marker_x(
            &host.tabs,
            host.last_layout.scrolling_rect.min.x,
            0.0,
            host.last_layout.tab_rects[2].max.x + 50.0,
            DockTabSection::Normal,
            host.flags,
        );
        assert!(marker.is_some());
        assert!((marker.unwrap() - host.last_layout.tab_rects[2].max.x).abs() < 0.01);
    }

    #[test]
    fn host_drag_reorder_updates_tab_order() {
        let mut host = make_host_with_tabs(&["Alpha", "Beta", "Gamma"]);
        host.compute_layout(bar_rect(), 7.0);
        let r0 = host.last_layout.tab_rects[0];
        let r1 = host.last_layout.tab_rects[1];

        assert!(host.begin_tab_drag(Id(1), r0.center()));
        let ev1 = host.update_tab_drag(Vec2::new(r0.center().x + 12.0, r0.center().y), 0.016);
        assert_eq!(ev1, UndockEvent::ReorderStarted { tab_id: Id(1) });

        host.update_tab_drag(Vec2::new(r1.max.x + 10.0, r0.center().y), 0.016);
        assert_eq!(host.export_tab_order()[1], Id(1));
        assert_eq!(host.export_tab_order()[0], Id(2));
    }

    // --- Undock threshold state machine ---

    #[test]
    fn undock_threshold_short_click_does_not_drag() {
        let mut st = UndockThresholdState::new();
        let tab_r = Rect::from_pos_size(Vec2::new(20.0, 0.0), Vec2::new(80.0, 24.0));
        st.begin_drag(Id(7), Vec2::new(40.0, 12.0), bar_rect(), tab_r, true, true);

        let ev = st.update_drag(Vec2::new(42.0, 13.0), 0.016);
        assert_eq!(ev, UndockEvent::None);
        assert_eq!(st.phase, UndockPhase::Armed);

        let end = st.end_drag();
        assert_eq!(
            end,
            UndockEvent::DragEnded {
                tab_id: Id(7),
                undocked: false
            }
        );
    }

    #[test]
    fn undock_threshold_pull_out_and_hysteresis_redock() {
        let mut st = UndockThresholdState::new();
        let tab_r = Rect::from_pos_size(Vec2::new(20.0, 0.0), Vec2::new(80.0, 24.0));
        st.begin_drag(Id(9), Vec2::new(50.0, 12.0), bar_rect(), tab_r, true, true);

        // Exceed drag distance inside strip -> Reordering.
        assert_eq!(
            st.update_drag(Vec2::new(65.0, 12.0), 0.016),
            UndockEvent::ReorderStarted { tab_id: Id(9) }
        );
        assert!(st.is_reordering());

        // Pull below bottom threshold (24 + 18 = 42) -> Undocking.
        let ev_out = st.update_drag(Vec2::new(65.0, 50.0), 0.016);
        assert!(matches!(ev_out, UndockEvent::UndockTriggered { tab_id, .. } if tab_id == Id(9)));
        assert!(st.is_undocking());
        assert_eq!(st.undock_progress, 1.0);

        // Moving to y=39 is still outside (threshold - hysteresis = 42 - 6 = 36).
        assert_eq!(
            st.update_drag(Vec2::new(65.0, 39.0), 0.016),
            UndockEvent::None
        );
        assert!(st.is_undocking());

        // Moving back inside y=34 triggers RedockCandidate.
        let ev_in = st.update_drag(Vec2::new(65.0, 34.0), 0.016);
        assert!(matches!(ev_in, UndockEvent::RedockCandidate { tab_id, .. } if tab_id == Id(9)));
        assert!(st.is_reordering());

        // Floating preview tracks pointer minus grab offset.
        let preview = st.compute_floating_preview_rect(Vec2::new(300.0, 200.0));
        assert!((preview.min.x - (65.0 - 30.0)).abs() < 0.01);
        assert!((preview.width() - 300.0).abs() < 0.01);
    }

    #[test]
    fn undock_threshold_dwell_time_and_cancel() {
        let cfg = UndockThresholdConfig {
            hold_time_secs: 0.25,
            ..UndockThresholdConfig::default()
        };
        let mut st = UndockThresholdState::with_config(cfg);
        let tab_r = Rect::from_pos_size(Vec2::new(0.0, 0.0), Vec2::new(80.0, 24.0));
        st.begin_drag(Id(5), Vec2::new(40.0, 12.0), bar_rect(), tab_r, true, true);

        st.update_drag(Vec2::new(50.0, 12.0), 0.016);
        // Outside, but only 0.1s elapsed.
        assert_eq!(st.update_drag(Vec2::new(50.0, -30.0), 0.1), UndockEvent::None);
        assert!(st.is_reordering());
        assert!(st.undock_progress > 0.3 && st.undock_progress < 0.6);

        // Next 0.2s crosses hold_time_secs.
        let ev = st.update_drag(Vec2::new(50.0, -30.0), 0.2);
        assert!(matches!(ev, UndockEvent::UndockTriggered { .. }));

        let cancel = st.cancel();
        assert_eq!(cancel, UndockEvent::DragCancelled { tab_id: Id(5) });
        assert_eq!(st.phase, UndockPhase::Cancelled);
    }

    #[test]
    fn pinned_tab_cannot_undock() {
        let mut host = make_host_with_tabs(&["Pinned"]);
        host.set_tab_pinned(Id(1), true);
        host.compute_layout(bar_rect(), 7.0);
        let c = host.last_layout.tab_rects[0].center();
        host.begin_tab_drag(Id(1), c);
        host.update_tab_drag(Vec2::new(c.x + 20.0, c.y), 0.016);
        let ev = host.update_tab_drag(Vec2::new(c.x + 20.0, c.y + 100.0), 0.5);
        assert_eq!(ev, UndockEvent::None);
        assert!(!host.drag.is_undocking());
    }

    // --- Overflow menu ---

    #[test]
    fn overflow_menu_filtering_grouping_navigation_and_pick() {
        let mut host = make_host_with_tabs(&["Inspector", "Console", "Scene", "ShaderGraph"]);
        host.set_tab_pinned(Id(3), true);
        host.compute_layout(bar_rect(), 7.0);

        host.open_overflow_menu();
        assert!(host.overflow_menu.is_open);
        assert_eq!(host.overflow_menu.filtered_count(), 4);
        // Pinned tab (Scene = Id 3) grouped first.
        assert_eq!(host.overflow_menu.items[0].tab_id, Id(3));

        // Keyboard highlight wraps.
        host.overflow_menu.move_highlight(-1);
        assert_eq!(host.overflow_menu.highlighted_index, 3);
        host.overflow_menu.move_highlight(1);
        assert_eq!(host.overflow_menu.highlighted_index, 0);

        // Case-insensitive search filter.
        host.overflow_menu.set_filter("con");
        host.refresh_overflow_menu();
        assert_eq!(host.overflow_menu.filtered_count(), 1);
        assert_eq!(host.overflow_menu.highlighted_tab_id(), Some(Id(2)));

        // Hit-test first row inside menu popup.
        let menu_rect = host.overflow_menu.calc_menu_rect(7.0);
        let hit = host
            .overflow_menu
            .hit_test_item(Vec2::new(menu_rect.min.x + 20.0, menu_rect.min.y + 10.0), 7.0);
        assert_eq!(hit, Some(Id(2)));

        // Picking closes menu and selects tab.
        assert!(host.pick_overflow_tab(Id(2)));
        assert!(!host.overflow_menu.is_open);
        assert_eq!(host.selected_tab_id, Id(2));
    }

    // --- Order persistence, hit-test, and DrawList ---

    #[test]
    fn export_and_import_tab_order_roundtrip() {
        let mut host = make_host_with_tabs(&["A", "B", "C", "D"]);
        host.import_tab_order(&[Id(4), Id(2), Id(99), Id(1)]);
        assert_eq!(host.export_tab_order(), vec![Id(4), Id(2), Id(1), Id(3)]);

        host.sort_tabs_by_title(true);
        assert_eq!(host.export_tab_order(), vec![Id(1), Id(2), Id(3), Id(4)]);
        host.sort_tabs_by_title(false);
        assert_eq!(host.export_tab_order(), vec![Id(4), Id(3), Id(2), Id(1)]);
    }

    #[test]
    fn hit_test_and_draw_emit_valid_geometry() {
        let mut host = make_host_with_tabs(&["Pin", "Editor", "Output"]);
        host.set_tab_pinned(Id(1), true);
        host.set_tab_unsaved(Id(2), true);
        host.compute_layout(bar_rect(), 7.0);

        let editor_center = host.last_layout.tab_rects[1].center();
        assert_eq!(host.hit_test_tab(editor_center), Some(Id(2)));

        let close_rect = host.last_layout.close_button_rects[1].unwrap();
        assert_eq!(host.hit_test_close_button(close_rect.center()), Some(Id(2)));

        let mut dl = DrawList::new();
        host.draw(&mut dl, &DockTabHostColors::default());
        assert!(!dl.vtx_buffer.is_empty());
        assert!(!dl.idx_buffer.is_empty());
        for cmd in &dl.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= dl.idx_buffer.len());
            for &idx in &dl.idx_buffer[cmd.idx_offset as usize..end] {
                assert!((cmd.vtx_offset + idx) < dl.vtx_buffer.len() as u32);
            }
        }
    }
}
