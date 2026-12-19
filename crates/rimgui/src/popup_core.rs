// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Popup, modal, submenu, and tooltip stack coordinator.
//!
//! Provides a pure-Rust, zero-dependency state machine managing:
//! - Nested popup and submenu open/close lifecycle
//! - Click-outside dismissal rules (respecting modals and anchor rects)
//! - Escape key handling to close the topmost dismissible popup/modal
//! - Modal backdrop dim-rect tracking and fade alpha
//! - Tooltip hover delay timer

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::types::{Id, Rect, Vec2};

// ---------------------------------------------------------------------------
// PopupFlags
// ---------------------------------------------------------------------------

/// Bitflags controlling popup, modal, submenu, and tooltip behavior.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PopupFlags(pub u32);

impl PopupFlags {
    pub const NONE: Self = Self(0);
    /// Modal popup: dims background by default and blocks click-outside dismissal.
    pub const MODAL: Self = Self(1 << 0);
    /// Nested submenu owned by a parent popup entry.
    pub const SUBMENU: Self = Self(1 << 1);
    /// Non-blocking tooltip layer (ignored by Escape and click-outside dismissal).
    pub const TOOLTIP: Self = Self(1 << 2);
    /// Do not open if another popup is already open at the same level.
    pub const NO_OPEN_OVER_EXISTING_POPUP: Self = Self(1 << 3);
    /// Prevent the Escape key from closing this popup.
    pub const NO_CLOSE_ON_ESCAPE: Self = Self(1 << 4);
    /// Explicitly allow click-outside dismissal even when `MODAL` is set.
    pub const CLOSE_ON_CLICK_OUTSIDE: Self = Self(1 << 5);
    /// Prevent click-outside dismissal for non-modal popups.
    pub const NO_CLOSE_ON_CLICK_OUTSIDE: Self = Self(1 << 6);
    /// Hint that the popup should be auto-positioned relative to its anchor.
    pub const AUTO_POSITION: Self = Self(1 << 7);
    /// Suppress background dimming for a modal popup.
    pub const NO_DIM: Self = Self(1 << 8);

    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    #[inline]
    pub const fn is_modal(self) -> bool {
        self.contains(Self::MODAL)
    }

    #[inline]
    pub const fn is_submenu(self) -> bool {
        self.contains(Self::SUBMENU)
    }

    #[inline]
    pub const fn is_tooltip(self) -> bool {
        self.contains(Self::TOOLTIP)
    }

    #[inline]
    pub const fn dims_background(self) -> bool {
        self.is_modal() && !self.contains(Self::NO_DIM)
    }

    #[inline]
    pub const fn closes_on_escape(self) -> bool {
        !self.is_tooltip() && !self.contains(Self::NO_CLOSE_ON_ESCAPE)
    }

    #[inline]
    pub const fn closes_on_click_outside(self) -> bool {
        if self.is_tooltip() {
            false
        } else if self.is_modal() {
            self.contains(Self::CLOSE_ON_CLICK_OUTSIDE)
        } else {
            !self.contains(Self::NO_CLOSE_ON_CLICK_OUTSIDE)
        }
    }
}

impl BitOr for PopupFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for PopupFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for PopupFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for PopupFlags {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitXor for PopupFlags {
    type Output = Self;
    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for PopupFlags {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Not for PopupFlags {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self(!self.0)
    }
}

// ---------------------------------------------------------------------------
// PopupKind & PopupEntry
// ---------------------------------------------------------------------------

/// High-level classification of a [`PopupEntry`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PopupKind {
    Popup,
    Submenu,
    Modal,
    Tooltip,
}

/// Single entry on the [`PopupStack`].
#[derive(Clone, Debug, PartialEq)]
pub struct PopupEntry {
    /// Unique identifier for this popup window/layer.
    pub id: Id,
    /// Parent popup identifier (`Id::INVALID` for root popups/modals).
    pub parent_id: Id,
    /// Behavioral flags.
    pub flags: PopupFlags,
    /// Screen-space bounding rectangle of the popup content.
    pub bounds: Rect,
    /// Screen-space rectangle of the anchor item that opened this popup/submenu.
    pub anchor_rect: Rect,
    /// Frame index on which this entry was opened.
    pub open_frame: u64,
    /// Current per-entry dim alpha (used by modals).
    pub dim_alpha: f32,
}

impl PopupEntry {
    /// Create a new popup entry with zeroed bounds and anchor rects.
    pub fn new(id: Id, parent_id: Id, flags: PopupFlags, open_frame: u64) -> Self {
        Self {
            id,
            parent_id,
            flags,
            bounds: Rect::ZERO,
            anchor_rect: Rect::ZERO,
            open_frame,
            dim_alpha: 0.0,
        }
    }

    #[inline]
    pub const fn kind(&self) -> PopupKind {
        if self.flags.is_modal() {
            PopupKind::Modal
        } else if self.flags.is_tooltip() {
            PopupKind::Tooltip
        } else if self.flags.is_submenu() {
            PopupKind::Submenu
        } else {
            PopupKind::Popup
        }
    }

    #[inline]
    pub const fn is_modal(&self) -> bool {
        self.flags.is_modal()
    }

    #[inline]
    pub const fn is_submenu(&self) -> bool {
        self.flags.is_submenu()
    }

    #[inline]
    pub const fn is_tooltip(&self) -> bool {
        self.flags.is_tooltip()
    }

    #[inline]
    pub fn contains_point(&self, point: Vec2) -> bool {
        self.bounds.contains(point)
    }

    #[inline]
    pub fn contains_anchor(&self, point: Vec2) -> bool {
        self.anchor_rect.contains(point)
    }
}

// ---------------------------------------------------------------------------
// ModalDimState
// ---------------------------------------------------------------------------

/// Tracks the active modal backdrop dim rectangle and faded opacity.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ModalDimState {
    pub active: bool,
    pub modal_id: Id,
    pub dim_rect: Rect,
    pub alpha: f32,
}

// ---------------------------------------------------------------------------
// TooltipState
// ---------------------------------------------------------------------------

/// Tracks hover delay timing for tooltips.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TooltipState {
    pub target_id: Id,
    pub hover_time: f32,
    pub delay_seconds: f32,
    pub active: bool,
    pub anchor_pos: Vec2,
}

impl Default for TooltipState {
    fn default() -> Self {
        Self::new(0.5)
    }
}

impl TooltipState {
    /// Create a tooltip timer with the given hover delay in seconds.
    pub fn new(delay_seconds: f32) -> Self {
        Self {
            target_id: Id::INVALID,
            hover_time: 0.0,
            delay_seconds: delay_seconds.max(0.0),
            active: false,
            anchor_pos: Vec2::ZERO,
        }
    }

    /// Update the required hover delay in seconds.
    pub fn set_delay(&mut self, delay_seconds: f32) {
        self.delay_seconds = delay_seconds.max(0.0);
        if self.target_id.is_valid() {
            self.active = self.hover_time >= self.delay_seconds;
        }
    }

    /// Advance the tooltip timer given the currently hovered item id and delta time.
    ///
    /// Returns `true` when the tooltip should be displayed.
    pub fn update(&mut self, hovered_id: Option<Id>, anchor_pos: Vec2, dt: f32) -> bool {
        let dt = dt.max(0.0);
        match hovered_id {
            Some(id) if id.is_valid() => {
                if id == self.target_id {
                    self.hover_time += dt;
                    self.anchor_pos = anchor_pos;
                    self.active = self.hover_time >= self.delay_seconds;
                } else {
                    self.target_id = id;
                    self.hover_time = 0.0;
                    self.anchor_pos = anchor_pos;
                    self.active = self.delay_seconds <= 0.0;
                }
            }
            _ => {
                self.hide();
            }
        }
        self.active
    }

    /// Immediately show a tooltip for `target_id` at `anchor_pos`.
    pub fn force_show(&mut self, target_id: Id, anchor_pos: Vec2) {
        if !target_id.is_valid() {
            self.hide();
            return;
        }
        self.target_id = target_id;
        self.hover_time = self.delay_seconds;
        self.anchor_pos = anchor_pos;
        self.active = true;
    }

    /// Reset and hide any pending or visible tooltip.
    pub fn hide(&mut self) {
        self.target_id = Id::INVALID;
        self.hover_time = 0.0;
        self.active = false;
    }

    #[inline]
    pub const fn is_visible(&self) -> bool {
        self.active && self.target_id.is_valid()
    }

    #[inline]
    pub fn is_visible_for(&self, id: Id) -> bool {
        self.is_visible() && self.target_id == id
    }
}

// ---------------------------------------------------------------------------
// PopupStack
// ---------------------------------------------------------------------------

/// Coordinates the stack of open popups, nested submenus, modals, dim rects,
/// and the tooltip hover delay timer.
#[derive(Clone, Debug)]
pub struct PopupStack {
    entries: Vec<PopupEntry>,
    current_frame: u64,
    viewport_rect: Rect,
    dim_target_alpha: f32,
    dim_fade_speed: f32,
    dim_state: ModalDimState,
    tooltip: TooltipState,
}

impl Default for PopupStack {
    fn default() -> Self {
        Self::new(Rect::from_coords(0.0, 0.0, 1280.0, 720.0))
    }
}

impl PopupStack {
    /// Create a new empty popup stack bound to `viewport_rect` for modal dimming.
    pub fn new(viewport_rect: Rect) -> Self {
        Self {
            entries: Vec::new(),
            current_frame: 0,
            viewport_rect,
            dim_target_alpha: 0.45,
            dim_fade_speed: 6.0,
            dim_state: ModalDimState::default(),
            tooltip: TooltipState::default(),
        }
    }

    /// Update the viewport rectangle used for modal dim-rect tracking.
    pub fn set_viewport_rect(&mut self, rect: Rect) {
        self.viewport_rect = rect;
        if self.dim_state.active {
            self.dim_state.dim_rect = rect;
        }
    }

    #[inline]
    pub const fn viewport_rect(&self) -> Rect {
        self.viewport_rect
    }

    /// Configure the modal backdrop dim opacity target (`0.0..=1.0`) and fade speed
    /// (alpha units per second; `<= 0.0` snaps immediately).
    pub fn set_dim_params(&mut self, target_alpha: f32, fade_speed: f32) {
        self.dim_target_alpha = target_alpha.clamp(0.0, 1.0);
        self.dim_fade_speed = fade_speed.max(0.0);
    }

    /// Advance the frame counter and animate the modal dim alpha.
    pub fn begin_frame(&mut self, dt: f32) {
        self.current_frame = self.current_frame.saturating_add(1);
        self.update_dim_state(dt.max(0.0));
    }

    /// Open a root popup (or modal if `PopupFlags::MODAL` is set).
    ///
    /// Returns `true` if the popup was pushed onto the stack, or `false` if it
    /// was invalid, already open, or blocked by `NO_OPEN_OVER_EXISTING_POPUP`.
    pub fn open(&mut self, id: Id, flags: PopupFlags) -> bool {
        self.open_child(id, Id::INVALID, flags, Rect::ZERO)
    }

    /// Open a modal popup.
    pub fn open_modal(&mut self, id: Id, flags: PopupFlags) -> bool {
        self.open(id, flags | PopupFlags::MODAL)
    }

    /// Open a nested submenu under `parent_id`.
    pub fn open_submenu(&mut self, id: Id, parent_id: Id, anchor_rect: Rect) -> bool {
        self.open_child(id, parent_id, PopupFlags::SUBMENU, anchor_rect)
    }

    /// Open a popup or submenu attached to `parent_id`.
    ///
    /// If `parent_id` is currently open on the stack, any existing children
    /// above `parent_id` are closed before pushing the new entry (matching
    /// standard nested submenu switching).
    pub fn open_child(
        &mut self,
        id: Id,
        parent_id: Id,
        mut flags: PopupFlags,
        anchor_rect: Rect,
    ) -> bool {
        if !id.is_valid() || self.is_open(id) {
            return false;
        }

        if parent_id.is_valid() {
            let Some(parent_idx) = self.entries.iter().position(|e| e.id == parent_id) else {
                return false;
            };
            if flags.contains(PopupFlags::NO_OPEN_OVER_EXISTING_POPUP)
                && self.entries.len() > parent_idx + 1
            {
                return false;
            }
            if !flags.is_modal() && !flags.is_tooltip() {
                flags.insert(PopupFlags::SUBMENU);
            }
            self.entries.truncate(parent_idx + 1);
        } else if flags.contains(PopupFlags::NO_OPEN_OVER_EXISTING_POPUP) && !self.entries.is_empty()
        {
            return false;
        }

        let mut entry = PopupEntry::new(id, parent_id, flags, self.current_frame);
        entry.anchor_rect = anchor_rect;
        self.entries.push(entry);
        self.sync_dim_target();
        true
    }

    /// Set the screen-space content bounds for an open popup.
    pub fn set_bounds(&mut self, id: Id, bounds: Rect) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) {
            entry.bounds = bounds;
            true
        } else {
            false
        }
    }

    /// Set the anchor rectangle for an open popup/submenu.
    pub fn set_anchor_rect(&mut self, id: Id, anchor_rect: Rect) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) {
            entry.anchor_rect = anchor_rect;
            true
        } else {
            false
        }
    }

    /// Close `id` and all nested popups stacked above it.
    ///
    /// Returns the number of entries closed.
    pub fn close(&mut self, id: Id) -> usize {
        let Some(idx) = self.entries.iter().position(|e| e.id == id) else {
            return 0;
        };
        let closed = self.entries.len() - idx;
        self.entries.truncate(idx);
        self.sync_dim_target();
        closed
    }

    /// Close all nested popups stacked above `parent_id`, leaving `parent_id` open.
    ///
    /// Returns the number of entries closed.
    pub fn close_children(&mut self, parent_id: Id) -> usize {
        let Some(idx) = self.entries.iter().position(|e| e.id == parent_id) else {
            return 0;
        };
        let closed = self.entries.len() - (idx + 1);
        self.entries.truncate(idx + 1);
        self.sync_dim_target();
        closed
    }

    /// Close and return the topmost popup entry.
    pub fn close_top(&mut self) -> Option<PopupEntry> {
        let popped = self.entries.pop();
        if popped.is_some() {
            self.sync_dim_target();
        }
        popped
    }

    /// Close all open popups and return how many were closed.
    pub fn close_all(&mut self) -> usize {
        let closed = self.entries.len();
        self.entries.clear();
        self.sync_dim_target();
        closed
    }

    /// Handle an Escape key press.
    ///
    /// Finds the topmost non-tooltip entry. If it allows Escape dismissal,
    /// closes it (and any tooltip stacked above it) and returns `Some(id)`.
    /// If the topmost non-tooltip entry sets `NO_CLOSE_ON_ESCAPE`, Escape is
    /// absorbed and `None` is returned without closing lower popups.
    pub fn handle_escape(&mut self) -> Option<Id> {
        let target_idx = self.entries.iter().rposition(|e| !e.is_tooltip())?;
        if !self.entries[target_idx].flags.closes_on_escape() {
            return None;
        }
        let closed_id = self.entries[target_idx].id;
        self.entries.truncate(target_idx);
        self.sync_dim_target();
        Some(closed_id)
    }

    /// Handle a mouse click at `pos`, applying click-outside dismissal rules.
    ///
    /// Walks from top of stack downward:
    /// - Tooltips are ignored.
    /// - Clicking inside an entry keeps that entry (and its ancestors) open.
    /// - Clicking inside a submenu's `anchor_rect` keeps that submenu open.
    /// - Modals (without `CLOSE_ON_CLICK_OUTSIDE`) and popups with
    ///   `NO_CLOSE_ON_CLICK_OUTSIDE` block dismissal for themselves and anything
    ///   beneath them.
    ///
    /// Returns the number of entries closed.
    pub fn handle_click(&mut self, pos: Vec2) -> usize {
        if self.entries.is_empty() {
            return 0;
        }

        let mut close_from: Option<usize> = None;

        for idx in (0..self.entries.len()).rev() {
            let entry = &self.entries[idx];
            if entry.is_tooltip() {
                continue;
            }
            if entry.contains_point(pos) {
                break;
            }
            if entry.is_submenu() && entry.contains_anchor(pos) {
                break;
            }
            if !entry.flags.closes_on_click_outside() {
                break;
            }
            close_from = Some(idx);
        }

        match close_from {
            Some(idx) => {
                let closed = self.entries.len() - idx;
                self.entries.truncate(idx);
                self.sync_dim_target();
                closed
            }
            None => 0,
        }
    }

    /// Returns `true` if an open modal blocks interaction at `pos`.
    pub fn is_point_blocked_by_modal(&self, pos: Vec2) -> bool {
        let Some(modal_idx) = self.entries.iter().rposition(|e| e.is_modal()) else {
            return false;
        };
        !self.entries[modal_idx..].iter().any(|e| !e.is_tooltip() && e.contains_point(pos))
    }

    #[inline]
    pub fn is_open(&self, id: Id) -> bool {
        self.entries.iter().any(|e| e.id == id)
    }

    #[inline]
    pub fn is_any_open(&self) -> bool {
        !self.entries.is_empty()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn top(&self) -> Option<&PopupEntry> {
        self.entries.last()
    }

    #[inline]
    pub fn top_modal(&self) -> Option<&PopupEntry> {
        self.entries.iter().rev().find(|e| e.is_modal())
    }

    #[inline]
    pub fn has_modal(&self) -> bool {
        self.entries.iter().any(|e| e.is_modal())
    }

    #[inline]
    pub fn get(&self, id: Id) -> Option<&PopupEntry> {
        self.entries.iter().find(|e| e.id == id)
    }

    #[inline]
    pub fn entries(&self) -> &[PopupEntry] {
        &self.entries
    }

    #[inline]
    pub fn dim_state(&self) -> &ModalDimState {
        &self.dim_state
    }

    /// Returns the dim rectangle when a dimming modal is currently open.
    #[inline]
    pub fn dim_rect(&self) -> Option<Rect> {
        if self.dim_state.active {
            Some(self.dim_state.dim_rect)
        } else {
            None
        }
    }

    #[inline]
    pub fn tooltip_state(&self) -> &TooltipState {
        &self.tooltip
    }

    #[inline]
    pub fn tooltip_state_mut(&mut self) -> &mut TooltipState {
        &mut self.tooltip
    }

    /// Advance the tooltip delay timer and return whether the tooltip is visible.
    pub fn update_tooltip(&mut self, hovered_id: Option<Id>, anchor_pos: Vec2, dt: f32) -> bool {
        self.tooltip.update(hovered_id, anchor_pos, dt)
    }

    #[inline]
    pub const fn current_frame(&self) -> u64 {
        self.current_frame
    }

    fn sync_dim_target(&mut self) {
        if let Some(modal) = self.entries.iter().rev().find(|e| e.flags.dims_background()) {
            self.dim_state.active = true;
            self.dim_state.modal_id = modal.id;
            self.dim_state.dim_rect = self.viewport_rect;
        } else {
            self.dim_state.active = false;
            self.dim_state.modal_id = Id::INVALID;
            self.dim_state.dim_rect = Rect::ZERO;
        }
    }

    fn update_dim_state(&mut self, dt: f32) {
        self.sync_dim_target();
        let target = if self.dim_state.active {
            self.dim_target_alpha
        } else {
            0.0
        };
        if self.dim_fade_speed <= 0.0 {
            self.dim_state.alpha = target;
        } else {
            let delta = target - self.dim_state.alpha;
            let step = self.dim_fade_speed * dt;
            if delta.abs() <= step {
                self.dim_state.alpha = target;
            } else {
                self.dim_state.alpha += delta.signum() * step;
            }
        }

        let active_modal_id = self.dim_state.modal_id;
        let current_alpha = self.dim_state.alpha;
        for entry in &mut self.entries {
            if entry.flags.dims_background() && entry.id == active_modal_id {
                entry.dim_alpha = current_alpha;
            } else {
                entry.dim_alpha = 0.0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u32) -> Id {
        Id(n)
    }

    fn rect(x1: f32, y1: f32, x2: f32, y2: f32) -> Rect {
        Rect::from_coords(x1, y1, x2, y2)
    }

    #[test]
    fn flags_bitwise_and_predicates() {
        let mut f = PopupFlags::NONE;
        assert!(f.is_empty());
        assert!(f.closes_on_escape());
        assert!(f.closes_on_click_outside());
        assert!(!f.is_modal());
        assert!(!f.dims_background());

        f |= PopupFlags::MODAL;
        assert!(f.is_modal());
        assert!(f.dims_background());
        assert!(f.closes_on_escape());
        assert!(!f.closes_on_click_outside());

        f.insert(PopupFlags::CLOSE_ON_CLICK_OUTSIDE | PopupFlags::NO_DIM);
        assert!(f.closes_on_click_outside());
        assert!(!f.dims_background());

        f.remove(PopupFlags::NO_DIM);
        assert!(f.dims_background());

        let tip = PopupFlags::TOOLTIP;
        assert!(tip.is_tooltip());
        assert!(!tip.closes_on_escape());
        assert!(!tip.closes_on_click_outside());

        let pinned = PopupFlags::NO_CLOSE_ON_ESCAPE | PopupFlags::NO_CLOSE_ON_CLICK_OUTSIDE;
        assert!(!pinned.closes_on_escape());
        assert!(!pinned.closes_on_click_outside());
    }

    #[test]
    fn nested_submenu_open_switch_and_close() {
        let mut stack = PopupStack::default();
        assert!(stack.open(id(1), PopupFlags::NONE));
        assert!(stack.open_submenu(id(2), id(1), rect(10.0, 20.0, 110.0, 40.0)));
        assert!(stack.open_submenu(id(3), id(2), rect(110.0, 20.0, 210.0, 40.0)));
        assert_eq!(stack.len(), 3);
        assert_eq!(stack.get(id(2)).unwrap().kind(), PopupKind::Submenu);
        assert_eq!(stack.get(id(3)).unwrap().parent_id, id(2));

        // Duplicate open or invalid parent fails.
        assert!(!stack.open_submenu(id(3), id(2), Rect::ZERO));
        assert!(!stack.open_submenu(id(4), id(99), Rect::ZERO));
        assert!(!stack.open(Id::INVALID, PopupFlags::NONE));

        // Opening sibling submenu under id(1) closes id(2) and its child id(3).
        assert!(stack.open_submenu(id(4), id(1), rect(10.0, 40.0, 110.0, 60.0)));
        assert_eq!(stack.len(), 2);
        assert!(stack.is_open(id(1)));
        assert!(!stack.is_open(id(2)));
        assert!(!stack.is_open(id(3)));
        assert!(stack.is_open(id(4)));

        // Closing children of id(1) leaves id(1) open.
        assert_eq!(stack.close_children(id(1)), 1);
        assert_eq!(stack.len(), 1);
        assert!(stack.is_open(id(1)));

        // Re-open child and close root: cascades.
        assert!(stack.open_submenu(id(5), id(1), Rect::ZERO));
        assert_eq!(stack.close(id(1)), 2);
        assert!(stack.is_empty());
    }

    #[test]
    fn no_open_over_existing_popup() {
        let mut stack = PopupStack::default();
        assert!(stack.open(id(1), PopupFlags::NONE));
        assert!(!stack.open(id(2), PopupFlags::NO_OPEN_OVER_EXISTING_POPUP));
        assert_eq!(stack.len(), 1);

        assert!(stack.open_child(id(2), id(1), PopupFlags::SUBMENU, Rect::ZERO));
        assert!(!stack.open_child(
            id(3),
            id(1),
            PopupFlags::SUBMENU | PopupFlags::NO_OPEN_OVER_EXISTING_POPUP,
            Rect::ZERO,
        ));
        assert!(stack.is_open(id(2)));
        assert!(!stack.is_open(id(3)));
    }

    #[test]
    fn click_outside_dismissal_rules() {
        let mut stack = PopupStack::default();
        assert!(stack.open(id(1), PopupFlags::NONE));
        stack.set_bounds(id(1), rect(0.0, 0.0, 100.0, 100.0));
        assert!(stack.open_submenu(id(2), id(1), rect(0.0, 40.0, 100.0, 60.0)));
        stack.set_bounds(id(2), rect(100.0, 40.0, 200.0, 120.0));

        // Clicking inside submenu closes nothing.
        assert_eq!(stack.handle_click(Vec2::new(150.0, 80.0)), 0);
        assert_eq!(stack.len(), 2);

        // Clicking on submenu's anchor rect inside parent keeps submenu open.
        assert_eq!(stack.handle_click(Vec2::new(50.0, 50.0)), 0);
        assert_eq!(stack.len(), 2);

        // Clicking inside parent outside submenu & anchor closes submenu only.
        assert_eq!(stack.handle_click(Vec2::new(50.0, 10.0)), 1);
        assert_eq!(stack.len(), 1);
        assert!(stack.is_open(id(1)));

        // Clicking completely outside closes parent too.
        assert_eq!(stack.handle_click(Vec2::new(300.0, 300.0)), 1);
        assert!(stack.is_empty());
    }

    #[test]
    fn click_outside_respects_modal_and_pinned() {
        let mut stack = PopupStack::default();
        assert!(stack.open_modal(id(1), PopupFlags::NONE));
        stack.set_bounds(id(1), rect(100.0, 100.0, 300.0, 250.0));

        // Modal blocks click-outside dismissal by default.
        assert_eq!(stack.handle_click(Vec2::new(10.0, 10.0)), 0);
        assert!(stack.is_open(id(1)));
        assert!(stack.is_point_blocked_by_modal(Vec2::new(10.0, 10.0)));
        assert!(!stack.is_point_blocked_by_modal(Vec2::new(150.0, 150.0)));

        // Child popup opened inside modal can still be dismissed on outside click
        // without dismissing the modal itself.
        assert!(stack.open_child(id(2), id(1), PopupFlags::NONE, Rect::ZERO));
        stack.set_bounds(id(2), rect(150.0, 150.0, 250.0, 220.0));
        assert_eq!(stack.handle_click(Vec2::new(10.0, 10.0)), 1);
        assert!(stack.is_open(id(1)));
        assert!(!stack.is_open(id(2)));

        // Modal with CLOSE_ON_CLICK_OUTSIDE dismisses on outside click.
        assert!(stack.open_modal(id(3), PopupFlags::CLOSE_ON_CLICK_OUTSIDE));
        stack.set_bounds(id(3), rect(200.0, 200.0, 400.0, 300.0));
        assert_eq!(stack.handle_click(Vec2::new(10.0, 10.0)), 1);
        assert!(!stack.is_open(id(3)));
        assert!(stack.is_open(id(1)));
    }

    #[test]
    fn escape_key_closes_top_dismissible() {
        let mut stack = PopupStack::default();
        assert_eq!(stack.handle_escape(), None);

        assert!(stack.open_modal(id(1), PopupFlags::NONE));
        assert!(stack.open_submenu(id(2), id(1), Rect::ZERO));
        assert!(stack.open_child(id(3), id(2), PopupFlags::TOOLTIP, Rect::ZERO));

        // Escape skips the tooltip and closes id(2) (and any tooltip above it).
        assert_eq!(stack.handle_escape(), Some(id(2)));
        assert_eq!(stack.len(), 1);
        assert!(stack.is_open(id(1)));

        // If top popup has NO_CLOSE_ON_ESCAPE, Escape is absorbed.
        assert!(stack.open_modal(id(4), PopupFlags::NO_CLOSE_ON_ESCAPE));
        assert_eq!(stack.handle_escape(), None);
        assert!(stack.is_open(id(4)));
        assert!(stack.is_open(id(1)));

        // Closing id(4) explicitly lets Escape close id(1).
        assert_eq!(stack.close(id(4)), 1);
        assert_eq!(stack.handle_escape(), Some(id(1)));
        assert!(stack.is_empty());
    }

    #[test]
    fn modal_dim_rect_tracking_and_fade() {
        let vp = rect(0.0, 0.0, 1920.0, 1080.0);
        let mut stack = PopupStack::new(vp);
        stack.set_dim_params(0.5, 2.0); // 2.0 alpha per second -> full in 0.25s

        assert!(!stack.dim_state().active);
        assert_eq!(stack.dim_rect(), None);

        assert!(stack.open_modal(id(1), PopupFlags::NONE));
        assert!(stack.dim_state().active);
        assert_eq!(stack.dim_state().modal_id, id(1));
        assert_eq!(stack.dim_rect(), Some(vp));

        stack.begin_frame(0.1);
        assert!((stack.dim_state().alpha - 0.2).abs() < 1e-5);
        assert!((stack.get(id(1)).unwrap().dim_alpha - 0.2).abs() < 1e-5);

        // Nested dimming modal becomes the tracked modal id.
        assert!(stack.open_modal(id(2), PopupFlags::NONE));
        let new_vp = rect(0.0, 0.0, 1280.0, 720.0);
        stack.set_viewport_rect(new_vp);
        assert_eq!(stack.dim_state().modal_id, id(2));
        assert_eq!(stack.dim_rect(), Some(new_vp));

        stack.begin_frame(0.25);
        assert!((stack.dim_state().alpha - 0.5).abs() < 1e-5);
        assert!((stack.get(id(2)).unwrap().dim_alpha - 0.5).abs() < 1e-5);
        assert_eq!(stack.get(id(1)).unwrap().dim_alpha, 0.0);

        // NO_DIM modal does not hijack the dim rect from id(2).
        assert!(stack.open_modal(id(3), PopupFlags::NO_DIM));
        stack.begin_frame(0.1);
        assert_eq!(stack.dim_state().modal_id, id(2));

        // Closing all modals fades alpha back to 0.
        stack.close_all();
        assert!(!stack.dim_state().active);
        assert_eq!(stack.dim_rect(), None);
        stack.begin_frame(1.0);
        assert_eq!(stack.dim_state().alpha, 0.0);
    }

    #[test]
    fn tooltip_delay_timer_transitions() {
        let mut stack = PopupStack::default();
        stack.tooltip_state_mut().set_delay(0.5);

        // Hovering starts timer at 0, not yet visible.
        assert!(!stack.update_tooltip(Some(id(10)), Vec2::new(10.0, 20.0), 0.1));
        assert!(!stack.tooltip_state().is_visible());

        // Accumulate past delay.
        assert!(!stack.update_tooltip(Some(id(10)), Vec2::new(12.0, 20.0), 0.3));
        assert!(stack.update_tooltip(Some(id(10)), Vec2::new(14.0, 20.0), 0.25));
        assert!(stack.tooltip_state().is_visible_for(id(10)));
        assert_eq!(stack.tooltip_state().anchor_pos, Vec2::new(14.0, 20.0));

        // Switching target resets the timer.
        assert!(!stack.update_tooltip(Some(id(11)), Vec2::new(50.0, 60.0), 0.2));
        assert!(!stack.tooltip_state().is_visible());
        assert_eq!(stack.tooltip_state().hover_time, 0.0);

        // Hovering nothing hides tooltip immediately.
        stack.tooltip_state_mut().force_show(id(11), Vec2::new(50.0, 60.0));
        assert!(stack.tooltip_state().is_visible_for(id(11)));
        assert!(!stack.update_tooltip(None, Vec2::ZERO, 0.1));
        assert!(!stack.tooltip_state().is_visible());
    }
}
