// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1.91+ multi-selection primitives, storage, and request logic.
//!
//! Pure safe Rust port of `ImGuiMultiSelectFlags`, `ImGuiSelectionRequestType`,
//! `ImGuiSelectionRequest`, `ImGuiMultiSelectIO`, and `ImGuiSelectionBasicStorage`
//! (backed by a sorted `Vec<Id>` for `O(log n)` membership checks and zero heap
//! allocations per frame after warmup).

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::types::{Id, Key};

// ---------------------------------------------------------------------------
// SelectionUserData (ImGuiSelectionUserData)
// ---------------------------------------------------------------------------

/// User-defined item identifier carried by [`SelectionRequest`] entries,
/// matching Dear ImGui's `ImGuiSelectionUserData`.
///
/// Most applications store a 0-based item index in this field and translate it
/// to a stable [`Id`] via [`SelectionBasicStorage::apply_requests_with`].
pub type SelectionUserData = i64;

/// Sentinel value matching Dear ImGui's `ImGuiSelectionUserData_Invalid`.
pub const SELECTION_USER_DATA_INVALID: SelectionUserData = -1;

// ---------------------------------------------------------------------------
// MultiSelectFlags (ImGuiMultiSelectFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Multi-select behavior flags matching Dear ImGui 1.91's `ImGuiMultiSelectFlags_`.
    pub struct MultiSelectFlags(u32) {
        const NONE = 0;
        /// Disable selecting more than one item.
        const SINGLE_SELECT = 1 << 0;
        /// Disable Ctrl+A shortcut to select all items.
        const NO_SELECT_ALL = 1 << 1;
        /// Disable Shift+Click / Shift+Navigation range selection.
        const NO_RANGE_SELECT = 1 << 2;
        /// Disable selecting items automatically when navigating with keyboard/gamepad.
        const NO_AUTO_SELECT = 1 << 3;
        /// Disable clearing selection automatically on background click / plain click reselection.
        const NO_AUTO_CLEAR = 1 << 4;
        /// Disable clearing other selected items when clicking an already-selected item without modifiers.
        const NO_AUTO_CLEAR_ON_RESELECT = 1 << 5;
        /// Enable 1D box-selection (vertical or horizontal marquee).
        const BOX_SELECT_1D = 1 << 6;
        /// Enable 2D box-selection (marquee rectangle).
        const BOX_SELECT_2D = 1 << 7;
        /// Disable automatic scrolling while dragging a box selection.
        const BOX_SELECT_NO_SCROLL = 1 << 8;
        /// Clear selection when pressing Escape.
        const CLEAR_ON_ESCAPE = 1 << 9;
        /// Clear selection when clicking empty background space inside the multi-select scope.
        const CLEAR_ON_CLICK_VOID = 1 << 10;
        /// Scope multi-select keyboard shortcuts to the current window.
        const SCOPE_WINDOW = 1 << 11;
        /// Scope multi-select keyboard shortcuts to the bounding rectangle.
        const SCOPE_RECT = 1 << 12;
        /// Apply item selection on mouse press instead of default behavior.
        const SELECT_ON_CLICK = 1 << 13;
        /// Apply item selection on mouse release.
        const SELECT_ON_CLICK_RELEASE = 1 << 14;
        /// Wrap horizontal navigation at row edges.
        const NAV_WRAP_X = 1 << 16;
    }
}

// ---------------------------------------------------------------------------
// SelectionRequestType & SelectionRequest
// ---------------------------------------------------------------------------

/// Operation type for a [`SelectionRequest`], matching Dear ImGui's
/// `ImGuiSelectionRequestType`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SelectionRequestType {
    /// Empty / no-op request.
    #[default]
    None = 0,
    /// Select or deselect every item in the container (`0..items_count`).
    SetAll = 1,
    /// Select or deselect the inclusive range `[range_first_item, range_last_item]`.
    SetRange = 2,
}

/// Normalizes two range endpoints into `(first, last, direction)` with
/// `first <= last`.
///
/// `direction` is `1` when `a < b` (forward), `-1` when `a > b` (backward),
/// or `0` when `a == b` (single item).
#[inline]
pub const fn normalize_range(
    a: SelectionUserData,
    b: SelectionUserData,
) -> (SelectionUserData, SelectionUserData, i8) {
    if a < b {
        (a, b, 1)
    } else if a > b {
        (b, a, -1)
    } else {
        (a, b, 0)
    }
}

/// A single selection mutation emitted by multi-select input handling,
/// matching Dear ImGui 1.91's `ImGuiSelectionRequest`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SelectionRequest {
    /// Type of operation to perform.
    pub request_type: SelectionRequestType,
    /// Target selection state (`true` to select, `false` to deselect).
    pub selected: bool,
    /// Direction in which the user extended the range (`+1`, `-1`, or `0`).
    ///
    /// Used when `preserve_order` is enabled on [`SelectionBasicStorage`] so
    /// backward ranges preserve anchor-to-target insertion order.
    pub range_direction: i8,
    /// First item in the range (inclusive) for [`SelectionRequestType::SetRange`].
    pub range_first_item: SelectionUserData,
    /// Last item in the range (inclusive) for [`SelectionRequestType::SetRange`].
    pub range_last_item: SelectionUserData,
}

impl Default for SelectionRequest {
    #[inline]
    fn default() -> Self {
        Self {
            request_type: SelectionRequestType::None,
            selected: false,
            range_direction: 0,
            range_first_item: SELECTION_USER_DATA_INVALID,
            range_last_item: SELECTION_USER_DATA_INVALID,
        }
    }
}

impl SelectionRequest {
    /// Creates a [`SelectionRequestType::SetAll`] request.
    #[inline]
    pub const fn set_all(selected: bool) -> Self {
        Self {
            request_type: SelectionRequestType::SetAll,
            selected,
            range_direction: 0,
            range_first_item: SELECTION_USER_DATA_INVALID,
            range_last_item: SELECTION_USER_DATA_INVALID,
        }
    }

    /// Creates a [`SelectionRequestType::SetRange`] request, normalizing
    /// endpoint order and computing `range_direction`.
    #[inline]
    pub const fn set_range(
        first: SelectionUserData,
        last: SelectionUserData,
        selected: bool,
    ) -> Self {
        let (lo, hi, dir) = normalize_range(first, last);
        Self::set_range_ex(lo, hi, selected, dir)
    }

    /// Creates a [`SelectionRequestType::SetRange`] request with an explicit
    /// `range_direction` (`+1`, `-1`, or `0`), matching C++ `_ex` conventions.
    #[inline]
    pub const fn set_range_ex(
        first: SelectionUserData,
        last: SelectionUserData,
        selected: bool,
        range_direction: i8,
    ) -> Self {
        Self {
            request_type: SelectionRequestType::SetRange,
            selected,
            range_direction,
            range_first_item: first,
            range_last_item: last,
        }
    }

    /// Creates a single-item [`SelectionRequestType::SetRange`] request.
    #[inline]
    pub const fn set_single(item: SelectionUserData, selected: bool) -> Self {
        Self::set_range_ex(item, item, selected, 0)
    }

    /// Returns `(min_item, max_item)` with `min_item <= max_item`.
    #[inline]
    pub const fn normalized_range(&self) -> (SelectionUserData, SelectionUserData) {
        if self.range_first_item <= self.range_last_item {
            (self.range_first_item, self.range_last_item)
        } else {
            (self.range_last_item, self.range_first_item)
        }
    }

    /// Returns `true` if this request represents a valid actionable operation.
    #[inline]
    pub const fn is_valid(&self) -> bool {
        match self.request_type {
            SelectionRequestType::None => false,
            SelectionRequestType::SetAll => true,
            SelectionRequestType::SetRange => {
                self.range_first_item != SELECTION_USER_DATA_INVALID
                    && self.range_last_item != SELECTION_USER_DATA_INVALID
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MultiSelectIo (ImGuiMultiSelectIO)
// ---------------------------------------------------------------------------

/// Per-frame request batch and navigation metadata, matching Dear ImGui 1.91's
/// `ImGuiMultiSelectIO`.
#[derive(Clone, Debug)]
pub struct MultiSelectIo {
    /// Pending selection requests generated for the current frame.
    pub requests: Vec<SelectionRequest>,
    /// Current range selection anchor item (`SELECTION_USER_DATA_INVALID` if unset).
    pub range_src_item: SelectionUserData,
    /// Item currently focused by navigation (`SELECTION_USER_DATA_INVALID` if unset).
    pub nav_id_item: SelectionUserData,
    /// Whether the navigation-focused item should be selected.
    pub nav_id_selected: bool,
    /// Whether the range source anchor should be reset on the next begin call.
    pub range_src_reset: bool,
    /// Total number of items in the container, or `-1` if unknown.
    pub items_count: i32,
}

impl Default for MultiSelectIo {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MultiSelectIo {
    /// Creates an empty [`MultiSelectIo`] with default sentinels.
    #[inline]
    pub const fn new() -> Self {
        Self {
            requests: Vec::new(),
            range_src_item: SELECTION_USER_DATA_INVALID,
            nav_id_item: SELECTION_USER_DATA_INVALID,
            nav_id_selected: false,
            range_src_reset: false,
            items_count: -1,
        }
    }

    /// Clears queued requests for a new frame while retaining buffer capacity.
    #[inline]
    pub fn clear_for_frame(&mut self) {
        self.requests.clear();
        self.range_src_reset = false;
    }

    /// Appends a request to the current frame batch.
    #[inline]
    pub fn push_request(&mut self, request: SelectionRequest) {
        self.requests.push(request);
    }

    /// Returns `true` if there are no queued requests.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }
}

// ---------------------------------------------------------------------------
// SelectionBasicStorage (ImGuiSelectionBasicStorage)
// ---------------------------------------------------------------------------

/// Basic selection storage matching Dear ImGui 1.91's
/// `ImGuiSelectionBasicStorage`.
///
/// Stores selected [`Id`] values in a strictly sorted `Vec<Id>` for `O(log n)`
/// lookup without hashing or external crates. When `preserve_order` is enabled,
/// a parallel monotonic insertion-order vector tracks the exact order in which
/// items were selected.
#[derive(Clone, Debug, Default)]
pub struct SelectionBasicStorage {
    /// Selected item IDs, strictly sorted in ascending order (no duplicates).
    ids: Vec<Id>,
    /// Optional parallel insertion ranks (`order.len() == ids.len()` when `preserve_order`).
    order: Vec<u64>,
    /// When `true`, tracks the order in which items were selected.
    preserve_order: bool,
    /// Monotonically increasing counter assigned to newly selected items.
    next_order: u64,
}

impl SelectionBasicStorage {
    /// Creates an empty selection storage with `preserve_order = false`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            ids: Vec::new(),
            order: Vec::new(),
            preserve_order: false,
            next_order: 0,
        }
    }

    /// Creates an empty selection storage with explicit insertion-order tracking.
    #[inline]
    pub const fn with_preserve_order(preserve_order: bool) -> Self {
        Self {
            ids: Vec::new(),
            order: Vec::new(),
            preserve_order,
            next_order: 0,
        }
    }

    /// Returns whether insertion order is tracked.
    #[inline]
    pub const fn preserve_order(&self) -> bool {
        self.preserve_order
    }

    /// Enables or disables insertion-order tracking.
    ///
    /// When switching from `false` to `true` on a non-empty storage, existing
    /// entries are assigned sequential ranks in ascending [`Id`] order.
    pub fn set_preserve_order(&mut self, preserve_order: bool) {
        if self.preserve_order == preserve_order {
            return;
        }
        self.preserve_order = preserve_order;
        self.order.clear();
        if preserve_order {
            let count = self.ids.len();
            self.order.reserve(count);
            for i in 0..count {
                self.order.push(i as u64 + 1);
            }
            self.next_order = count as u64;
        } else {
            self.next_order = 0;
        }
    }

    /// Returns the number of currently selected items (matches `Size`).
    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Alias for [`Self::len`] matching Dear ImGui's `Size` field.
    #[inline]
    pub fn size(&self) -> usize {
        self.ids.len()
    }

    /// Returns `true` if no items are selected.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Returns the sorted slice of selected [`Id`] values.
    #[inline]
    pub fn as_slice(&self) -> &[Id] {
        &self.ids
    }

    /// Returns an iterator over selected [`Id`] values in ascending order.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, Id> {
        self.ids.iter()
    }

    /// Clears all selected items while retaining allocated buffer capacity
    /// (matches `ImGuiSelectionBasicStorage::Clear`).
    #[inline]
    pub fn clear(&mut self) {
        self.ids.clear();
        self.order.clear();
        self.next_order = 0;
    }

    /// Swaps contents with another storage (matches `ImGuiSelectionBasicStorage::Swap`).
    #[inline]
    pub fn swap(&mut self, other: &mut Self) {
        core::mem::swap(&mut self.ids, &mut other.ids);
        core::mem::swap(&mut self.order, &mut other.order);
        core::mem::swap(&mut self.preserve_order, &mut other.preserve_order);
        core::mem::swap(&mut self.next_order, &mut other.next_order);
    }

    /// Returns `true` if `id` is currently selected (`O(log n)` binary search).
    #[inline]
    pub fn contains(&self, id: Id) -> bool {
        self.ids.binary_search(&id).is_ok()
    }

    /// Returns the storage [`Id`] corresponding to a 0-based index using the
    /// default identity mapping (`Id(idx as u32)`), returning `None` if `idx`
    /// cannot fit in `u32`.
    ///
    /// Matches Dear ImGui's `GetStorageIdFromIndex` when no custom adapter is set.
    #[inline]
    pub fn get_storage_id_from_index(idx: usize) -> Option<Id> {
        u32::try_from(idx).ok().map(Id)
    }

    /// Sets the selection state for `id`, maintaining sorted order without
    /// duplicates. Returns `true` if the stored state changed.
    ///
    /// Matches Dear ImGui's `ImGuiSelectionBasicStorage::SetItemSelected`.
    pub fn set_item_selected(&mut self, id: Id, selected: bool) -> bool {
        match self.ids.binary_search(&id) {
            Ok(pos) => {
                if selected {
                    false
                } else {
                    self.ids.remove(pos);
                    if self.preserve_order {
                        self.order.remove(pos);
                    }
                    true
                }
            }
            Err(pos) => {
                if selected {
                    self.ids.insert(pos, id);
                    if self.preserve_order {
                        self.next_order += 1;
                        self.order.insert(pos, self.next_order);
                    }
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Toggles the selection state of `id` and returns its new state.
    pub fn toggle_item_selected(&mut self, id: Id) -> bool {
        match self.ids.binary_search(&id) {
            Ok(pos) => {
                self.ids.remove(pos);
                if self.preserve_order {
                    self.order.remove(pos);
                }
                false
            }
            Err(pos) => {
                self.ids.insert(pos, id);
                if self.preserve_order {
                    self.next_order += 1;
                    self.order.insert(pos, self.next_order);
                }
                true
            }
        }
    }

    /// Applies `selected` to every [`Id`] in `ids`, returning the number of
    /// items whose state changed.
    pub fn select_range_ids(&mut self, ids: &[Id], selected: bool) -> usize {
        let mut changed = 0usize;
        for &id in ids {
            if self.set_item_selected(id, selected) {
                changed += 1;
            }
        }
        changed
    }

    /// Iterates through selected [`Id`] values using a caller-owned cursor
    /// (`None` to start from index 0).
    ///
    /// Matches Dear ImGui's `ImGuiSelectionBasicStorage::GetNextSelectedItem`
    /// without raw pointers.
    #[inline]
    pub fn get_next_selected_item(&self, cursor: &mut Option<usize>) -> Option<Id> {
        let idx = cursor.unwrap_or(0);
        if let Some(&id) = self.ids.get(idx) {
            *cursor = Some(idx + 1);
            Some(id)
        } else {
            *cursor = None;
            None
        }
    }

    /// Returns the insertion rank of `id` when `preserve_order` is enabled,
    /// or `None` if `id` is not selected or ordering is disabled.
    #[inline]
    pub fn selection_order_of(&self, id: Id) -> Option<u64> {
        if !self.preserve_order {
            return None;
        }
        self.ids.binary_search(&id).ok().map(|pos| self.order[pos])
    }

    /// Writes selected [`Id`] values into `out` in insertion order (when
    /// `preserve_order` is enabled) or ascending [`Id`] order otherwise.
    ///
    /// Zero heap allocations once `out` has sufficient capacity.
    pub fn ordered_ids_into(&self, out: &mut Vec<Id>) {
        out.clear();
        out.extend_from_slice(&self.ids);
        if self.preserve_order {
            out.sort_unstable_by_key(|&id| self.selection_order_of(id).unwrap_or(u64::MAX));
        }
    }

    /// Allocates and returns selected [`Id`] values in insertion order (or
    /// ascending [`Id`] order when `preserve_order` is `false`).
    pub fn ids_in_order(&self) -> Vec<Id> {
        let mut out = Vec::with_capacity(self.ids.len());
        self.ordered_ids_into(&mut out);
        out
    }

    /// Applies all requests in `ms_io` using the default identity index-to-ID
    /// mapping (`Id(idx as u32)`). Returns the number of item states changed.
    ///
    /// Matches Dear ImGui's `ImGuiSelectionBasicStorage::ApplyRequests` with
    /// no `AdapterIndexToStorageId` callback.
    pub fn apply_requests(&mut self, ms_io: &MultiSelectIo) -> usize {
        self.apply_requests_with(ms_io, |idx| Id(idx as u32))
    }

    /// Applies all requests in `ms_io`, translating each 0-based index into a
    /// storage [`Id`] via `index_to_id` (matching `AdapterIndexToStorageId`).
    /// Returns the number of item states changed.
    pub fn apply_requests_with<F>(&mut self, ms_io: &MultiSelectIo, mut index_to_id: F) -> usize
    where
        F: FnMut(usize) -> Id,
    {
        let mut changed = 0usize;
        for req in &ms_io.requests {
            changed += self.apply_request_inner(req, ms_io.items_count, &mut index_to_id);
        }
        changed
    }

    /// Applies a single [`SelectionRequest`] using `index_to_id`.
    /// Returns the number of item states changed.
    pub fn apply_request_with<F>(
        &mut self,
        request: &SelectionRequest,
        items_count: i32,
        mut index_to_id: F,
    ) -> usize
    where
        F: FnMut(usize) -> Id,
    {
        self.apply_request_inner(request, items_count, &mut index_to_id)
    }

    /// Applies a slice of requests against a concrete slice of item IDs.
    /// Out-of-bounds indices are safely clamped.
    pub fn apply_requests_slice(&mut self, requests: &[SelectionRequest], ids: &[Id]) -> usize {
        let items_count = i32::try_from(ids.len()).unwrap_or(i32::MAX);
        let mut index_to_id = |idx: usize| ids[idx];
        let mut changed = 0usize;
        for req in requests {
            changed += self.apply_request_inner(req, items_count, &mut index_to_id);
        }
        changed
    }

    /// Selects or deselects an inclusive index range `[first, last]`, clamped
    /// to `0..items_count`. Returns the number of item states changed.
    pub fn set_range_by_index<F>(
        &mut self,
        first: usize,
        last: usize,
        selected: bool,
        items_count: usize,
        mut index_to_id: F,
    ) -> usize
    where
        F: FnMut(usize) -> Id,
    {
        if items_count == 0 {
            return 0;
        }
        let (lo, hi) = if first <= last {
            (first, last)
        } else {
            (last, first)
        };
        if lo >= items_count {
            return 0;
        }
        let clamped_hi = hi.min(items_count - 1);
        let direction = if first > last { -1 } else { 1 };
        self.apply_clamped_index_range(lo, clamped_hi, selected, direction, &mut index_to_id)
    }

    fn apply_request_inner<F>(
        &mut self,
        req: &SelectionRequest,
        items_count: i32,
        index_to_id: &mut F,
    ) -> usize
    where
        F: FnMut(usize) -> Id,
    {
        match req.request_type {
            SelectionRequestType::None => 0,
            SelectionRequestType::SetAll => {
                if !req.selected {
                    let changed = self.ids.len();
                    self.clear();
                    return changed;
                }
                if items_count <= 0 {
                    // Unknown (-1) or empty (0) container: safe no-op.
                    return 0;
                }
                let hi = (items_count as usize) - 1;
                self.apply_clamped_index_range(0, hi, true, 1, index_to_id)
            }
            SelectionRequestType::SetRange => {
                if req.range_first_item == SELECTION_USER_DATA_INVALID
                    || req.range_last_item == SELECTION_USER_DATA_INVALID
                    || items_count == 0
                {
                    return 0;
                }
                let (mut lo, mut hi) = req.normalized_range();
                if hi < 0 {
                    return 0;
                }
                if lo < 0 {
                    lo = 0;
                }
                if items_count > 0 {
                    let max_idx = (items_count as SelectionUserData) - 1;
                    if lo > max_idx {
                        return 0;
                    }
                    if hi > max_idx {
                        hi = max_idx;
                    }
                }
                let Ok(start) = usize::try_from(lo) else {
                    return 0;
                };
                let end = usize::try_from(hi).unwrap_or(usize::MAX);
                self.apply_clamped_index_range(
                    start,
                    end,
                    req.selected,
                    req.range_direction,
                    index_to_id,
                )
            }
        }
    }

    fn apply_clamped_index_range<F>(
        &mut self,
        start: usize,
        end: usize,
        selected: bool,
        range_direction: i8,
        index_to_id: &mut F,
    ) -> usize
    where
        F: FnMut(usize) -> Id,
    {
        let mut changed = 0usize;
        if range_direction < 0 {
            let mut idx = end;
            loop {
                let id = index_to_id(idx);
                if self.set_item_selected(id, selected) {
                    changed += 1;
                }
                if idx == start {
                    break;
                }
                idx -= 1;
            }
        } else {
            let mut idx = start;
            loop {
                let id = index_to_id(idx);
                if self.set_item_selected(id, selected) {
                    changed += 1;
                }
                if idx == end {
                    break;
                }
                idx += 1;
            }
        }
        changed
    }
}

// ---------------------------------------------------------------------------
// MultiSelectState (range / toggle / clear request generation)
// ---------------------------------------------------------------------------

/// Self-contained Dear ImGui 1.91+ multi-select state machine that translates
/// click, keyboard shortcut, navigation, and clear events into a reusable
/// [`MultiSelectIo`] batch of [`SelectionRequest`] values.
#[derive(Clone, Debug)]
pub struct MultiSelectState {
    /// Active behavior flags for the current multi-select scope.
    pub flags: MultiSelectFlags,
    /// Per-frame output requests and anchor metadata.
    pub io: MultiSelectIo,
    /// Current selection size supplied to [`Self::begin_ex`], or `-1` if unknown.
    pub selection_size: i32,
    /// Total items count supplied to [`Self::begin_ex`], or `-1` if unknown.
    pub items_count: i32,
    /// Persistent range-selection anchor item across frames.
    pub range_src_item: SelectionUserData,
    /// Last item clicked inside the scope.
    pub last_click_item: SelectionUserData,
}

impl Default for MultiSelectState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MultiSelectState {
    /// Creates a new idle multi-select state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            flags: MultiSelectFlags::NONE,
            io: MultiSelectIo::new(),
            selection_size: -1,
            items_count: -1,
            range_src_item: SELECTION_USER_DATA_INVALID,
            last_click_item: SELECTION_USER_DATA_INVALID,
        }
    }

    /// Starts a multi-select frame with default unknown counts (`-1`, `-1`).
    ///
    /// Matches Dear ImGui's `BeginMultiSelect(flags)` default-argument overload.
    #[inline]
    pub fn begin(&mut self, flags: MultiSelectFlags) {
        self.begin_ex(flags, -1, -1);
    }

    /// Starts a multi-select frame with explicit `selection_size` and
    /// `items_count` hints, matching C++ `_ex` conventions.
    ///
    /// Reuses the internal request buffer capacity (zero heap allocation after warmup).
    pub fn begin_ex(&mut self, flags: MultiSelectFlags, selection_size: i32, items_count: i32) {
        self.flags = flags;
        self.selection_size = selection_size;
        self.items_count = items_count;
        self.io.clear_for_frame();
        self.io.items_count = items_count;
        self.io.range_src_item = self.range_src_item;
        self.io.nav_id_item = SELECTION_USER_DATA_INVALID;
        self.io.nav_id_selected = false;
    }

    /// Finalizes the multi-select frame and returns the accumulated requests.
    #[inline]
    pub fn end(&mut self) -> &MultiSelectIo {
        self.io.range_src_item = self.range_src_item;
        &self.io
    }

    /// Resets the range selection anchor to [`SELECTION_USER_DATA_INVALID`].
    #[inline]
    pub fn reset_range_anchor(&mut self) {
        self.range_src_item = SELECTION_USER_DATA_INVALID;
        self.io.range_src_item = SELECTION_USER_DATA_INVALID;
        self.io.range_src_reset = true;
    }

    /// Returns `true` if either 1D or 2D box selection is enabled.
    #[inline]
    pub const fn is_box_select_enabled(&self) -> bool {
        self.flags.intersects(MultiSelectFlags::BOX_SELECT_1D)
            || self.flags.intersects(MultiSelectFlags::BOX_SELECT_2D)
    }

    /// Emits a select-all or clear-all request, respecting `NO_SELECT_ALL` and
    /// `SINGLE_SELECT` when `selected == true`.
    pub fn handle_select_all(&mut self, selected: bool) -> bool {
        if selected
            && (self.flags.contains(MultiSelectFlags::NO_SELECT_ALL)
                || self.flags.contains(MultiSelectFlags::SINGLE_SELECT))
        {
            return false;
        }
        self.io.push_request(SelectionRequest::set_all(selected));
        if !selected {
            self.reset_range_anchor();
        }
        true
    }

    /// Explicitly clears all selected items and resets the range anchor.
    #[inline]
    pub fn handle_clear(&mut self) {
        self.io.push_request(SelectionRequest::set_all(false));
        self.reset_range_anchor();
    }

    /// Handles pressing Escape, clearing selection if `CLEAR_ON_ESCAPE` is set
    /// and the selection is not known to be empty.
    pub fn handle_escape(&mut self) -> bool {
        if !self.flags.contains(MultiSelectFlags::CLEAR_ON_ESCAPE) || self.selection_size == 0 {
            return false;
        }
        self.handle_clear();
        true
    }

    /// Handles clicking empty background space inside the scope, clearing
    /// selection when `CLEAR_ON_CLICK_VOID` is set and `NO_AUTO_CLEAR` is absent.
    pub fn handle_click_void(&mut self) -> bool {
        if !self.flags.contains(MultiSelectFlags::CLEAR_ON_CLICK_VOID)
            || self.flags.contains(MultiSelectFlags::NO_AUTO_CLEAR)
            || self.selection_size == 0
        {
            return false;
        }
        self.handle_clear();
        true
    }

    /// Handles a keyboard shortcut (`Ctrl+A` / `Escape`) matching
    /// [`MultiSelectFlags`]. Returns `true` if the shortcut produced a request.
    pub fn handle_key_shortcut(&mut self, key: Key, ctrl: bool, shift: bool) -> bool {
        match key {
            Key::A if ctrl && !shift => self.handle_select_all(true),
            Key::Escape if !ctrl && !shift => self.handle_escape(),
            _ => false,
        }
    }

    /// Extends selection from the current `range_src_item` anchor to `item`.
    ///
    /// If `range_src_item` is unset, `item` becomes the anchor and a single-item
    /// request is emitted. When `replace` is `true`, a `SetAll(false)` request
    /// precedes the range request.
    pub fn handle_range_select(&mut self, item: SelectionUserData, replace: bool) {
        if item == SELECTION_USER_DATA_INVALID {
            return;
        }
        if self.flags.contains(MultiSelectFlags::SINGLE_SELECT)
            || self.flags.contains(MultiSelectFlags::NO_RANGE_SELECT)
            || self.range_src_item == SELECTION_USER_DATA_INVALID
        {
            if replace && !self.flags.contains(MultiSelectFlags::NO_AUTO_CLEAR) {
                self.io.push_request(SelectionRequest::set_all(false));
            }
            self.io.push_request(SelectionRequest::set_single(item, true));
            self.range_src_item = item;
            self.io.range_src_item = item;
            return;
        }
        if replace {
            self.io.push_request(SelectionRequest::set_all(false));
        }
        self.io
            .push_request(SelectionRequest::set_range(self.range_src_item, item, true));
    }

    /// Processes a mouse click on `item`, matching Dear ImGui 1.91's
    /// single-select, Ctrl-toggle, Shift-range, and auto-clear semantics.
    pub fn handle_item_click(
        &mut self,
        item: SelectionUserData,
        was_selected: bool,
        ctrl: bool,
        shift: bool,
    ) {
        if item == SELECTION_USER_DATA_INVALID {
            return;
        }
        self.last_click_item = item;

        let single_select = self.flags.contains(MultiSelectFlags::SINGLE_SELECT);
        let no_range = self.flags.contains(MultiSelectFlags::NO_RANGE_SELECT);
        let no_auto_clear = self.flags.contains(MultiSelectFlags::NO_AUTO_CLEAR);
        let no_auto_clear_reselect = self
            .flags
            .contains(MultiSelectFlags::NO_AUTO_CLEAR_ON_RESELECT);

        if single_select {
            if ctrl && was_selected {
                if !no_auto_clear {
                    self.handle_clear();
                }
                return;
            }
            if was_selected && no_auto_clear_reselect {
                self.range_src_item = item;
                self.io.range_src_item = item;
                return;
            }
            self.io.push_request(SelectionRequest::set_all(false));
            self.io.push_request(SelectionRequest::set_single(item, true));
            self.range_src_item = item;
            self.io.range_src_item = item;
            return;
        }

        // Shift+Click range selection (preserves anchor for repeated Shift+Clicks).
        if shift && !no_range && self.range_src_item != SELECTION_USER_DATA_INVALID {
            self.handle_range_select(item, !ctrl);
            return;
        }

        // Ctrl+Click toggles the clicked item without clearing others.
        if ctrl {
            self.io
                .push_request(SelectionRequest::set_single(item, !was_selected));
            self.range_src_item = item;
            self.io.range_src_item = item;
            return;
        }

        // Plain click without modifiers.
        if was_selected {
            if no_auto_clear_reselect {
                // Keep existing multi-selection (e.g., to initiate drag-and-drop).
            } else if no_auto_clear {
                self.io.push_request(SelectionRequest::set_single(item, false));
            } else {
                self.io.push_request(SelectionRequest::set_all(false));
                self.io.push_request(SelectionRequest::set_single(item, true));
            }
        } else {
            if !no_auto_clear {
                self.io.push_request(SelectionRequest::set_all(false));
            }
            self.io.push_request(SelectionRequest::set_single(item, true));
        }

        self.range_src_item = item;
        self.io.range_src_item = item;
    }

    /// Processes keyboard/gamepad navigation landing on `item`, respecting
    /// `NO_AUTO_SELECT`, `SINGLE_SELECT`, `NO_RANGE_SELECT`, and `NO_AUTO_CLEAR`.
    pub fn handle_nav_select(&mut self, item: SelectionUserData, was_selected: bool, shift: bool) {
        if item == SELECTION_USER_DATA_INVALID {
            return;
        }
        self.io.nav_id_item = item;

        if self.flags.contains(MultiSelectFlags::NO_AUTO_SELECT) {
            self.io.nav_id_selected = was_selected;
            return;
        }

        let single_select = self.flags.contains(MultiSelectFlags::SINGLE_SELECT);
        let no_range = self.flags.contains(MultiSelectFlags::NO_RANGE_SELECT);
        let no_auto_clear = self.flags.contains(MultiSelectFlags::NO_AUTO_CLEAR);

        if shift
            && !single_select
            && !no_range
            && self.range_src_item != SELECTION_USER_DATA_INVALID
        {
            self.handle_range_select(item, true);
        } else {
            if !no_auto_clear {
                self.io.push_request(SelectionRequest::set_all(false));
            }
            self.io.push_request(SelectionRequest::set_single(item, true));
            self.range_src_item = item;
            self.io.range_src_item = item;
        }
        self.io.nav_id_selected = true;
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_match_dear_imgui_1_91_bits() {
        assert_eq!(MultiSelectFlags::NONE.bits(), 0);
        assert_eq!(MultiSelectFlags::SINGLE_SELECT.bits(), 1 << 0);
        assert_eq!(MultiSelectFlags::NO_SELECT_ALL.bits(), 1 << 1);
        assert_eq!(MultiSelectFlags::NO_RANGE_SELECT.bits(), 1 << 2);
        assert_eq!(MultiSelectFlags::NO_AUTO_SELECT.bits(), 1 << 3);
        assert_eq!(MultiSelectFlags::NO_AUTO_CLEAR.bits(), 1 << 4);
        assert_eq!(MultiSelectFlags::NO_AUTO_CLEAR_ON_RESELECT.bits(), 1 << 5);
        assert_eq!(MultiSelectFlags::BOX_SELECT_1D.bits(), 1 << 6);
        assert_eq!(MultiSelectFlags::BOX_SELECT_2D.bits(), 1 << 7);
        assert_eq!(MultiSelectFlags::BOX_SELECT_NO_SCROLL.bits(), 1 << 8);
        assert_eq!(MultiSelectFlags::CLEAR_ON_ESCAPE.bits(), 1 << 9);
        assert_eq!(MultiSelectFlags::CLEAR_ON_CLICK_VOID.bits(), 1 << 10);
        assert_eq!(MultiSelectFlags::SCOPE_WINDOW.bits(), 1 << 11);
        assert_eq!(MultiSelectFlags::SCOPE_RECT.bits(), 1 << 12);
        assert_eq!(MultiSelectFlags::SELECT_ON_CLICK.bits(), 1 << 13);
        assert_eq!(MultiSelectFlags::SELECT_ON_CLICK_RELEASE.bits(), 1 << 14);
        assert_eq!(MultiSelectFlags::NAV_WRAP_X.bits(), 1 << 16);

        let combined = MultiSelectFlags::BOX_SELECT_2D | MultiSelectFlags::CLEAR_ON_ESCAPE;
        assert!(combined.contains(MultiSelectFlags::BOX_SELECT_2D));
        assert!(combined.contains(MultiSelectFlags::CLEAR_ON_ESCAPE));
        assert!(!combined.contains(MultiSelectFlags::SINGLE_SELECT));
    }

    #[test]
    fn request_normalization_and_validity() {
        assert!(!SelectionRequest::default().is_valid());
        assert!(SelectionRequest::set_all(true).is_valid());
        assert!(!SelectionRequest::set_single(SELECTION_USER_DATA_INVALID, true).is_valid());

        let fwd = SelectionRequest::set_range(2, 7, true);
        assert_eq!(fwd.range_first_item, 2);
        assert_eq!(fwd.range_last_item, 7);
        assert_eq!(fwd.range_direction, 1);
        assert_eq!(fwd.normalized_range(), (2, 7));

        let bwd = SelectionRequest::set_range(7, 2, true);
        assert_eq!(bwd.range_first_item, 2);
        assert_eq!(bwd.range_last_item, 7);
        assert_eq!(bwd.range_direction, -1);
        assert_eq!(bwd.normalized_range(), (2, 7));

        let single = SelectionRequest::set_range(4, 4, false);
        assert_eq!(single.range_direction, 0);
        assert!(!single.selected);
    }

    #[test]
    fn basic_storage_stays_sorted_and_deduplicated() {
        let mut s = SelectionBasicStorage::new();
        assert!(s.is_empty());
        assert!(s.set_item_selected(Id(30), true));
        assert!(s.set_item_selected(Id(10), true));
        assert!(s.set_item_selected(Id(20), true));
        assert!(!s.set_item_selected(Id(20), true)); // duplicate
        assert_eq!(s.len(), 3);
        assert_eq!(s.as_slice(), &[Id(10), Id(20), Id(30)]);
        assert!(s.contains(Id(10)));
        assert!(!s.contains(Id(99)));

        assert!(!s.set_item_selected(Id(99), false)); // absent
        assert!(s.set_item_selected(Id(20), false));
        assert_eq!(s.as_slice(), &[Id(10), Id(30)]);

        assert!(s.toggle_item_selected(Id(25)));
        assert!(!s.toggle_item_selected(Id(10)));
        assert_eq!(s.as_slice(), &[Id(25), Id(30)]);
    }

    #[test]
    fn basic_storage_preserve_order_and_backward_range() {
        let mut s = SelectionBasicStorage::with_preserve_order(true);
        assert!(s.set_item_selected(Id(50), true));
        assert!(s.set_item_selected(Id(10), true));
        assert!(s.set_item_selected(Id(30), true));
        assert_eq!(s.as_slice(), &[Id(10), Id(30), Id(50)]);
        assert_eq!(s.ids_in_order(), vec![Id(50), Id(10), Id(30)]);

        s.clear();
        let req = SelectionRequest::set_range(5, 2, true);
        assert_eq!(req.range_direction, -1);
        let changed = s.apply_request_with(&req, 10, |idx| Id(100 + idx as u32));
        assert_eq!(changed, 4);
        assert_eq!(s.as_slice(), &[Id(102), Id(103), Id(104), Id(105)]);
        assert_eq!(s.ids_in_order(), vec![Id(105), Id(104), Id(103), Id(102)]);

        // Re-selecting an already-selected item preserves its original rank.
        assert!(!s.set_item_selected(Id(105), true));
        assert_eq!(s.ids_in_order(), vec![Id(105), Id(104), Id(103), Id(102)]);
    }

    #[test]
    fn basic_storage_toggle_preserve_order_mid_session() {
        let mut s = SelectionBasicStorage::new();
        s.set_item_selected(Id(3), true);
        s.set_item_selected(Id(1), true);
        s.set_preserve_order(true);
        assert_eq!(s.ids_in_order(), vec![Id(1), Id(3)]);
        s.set_item_selected(Id(2), true);
        assert_eq!(s.ids_in_order(), vec![Id(1), Id(3), Id(2)]);
        s.set_preserve_order(false);
        assert!(s.set_item_selected(Id(0), true));
        assert_eq!(s.as_slice(), &[Id(0), Id(1), Id(2), Id(3)]);
    }

    #[test]
    fn basic_storage_set_all_and_clamping_edge_cases() {
        let mut s = SelectionBasicStorage::new();
        let mut io = MultiSelectIo::new();

        // Unknown items_count (-1) with SetAll(true) is a safe no-op.
        io.items_count = -1;
        io.push_request(SelectionRequest::set_all(true));
        assert_eq!(s.apply_requests(&io), 0);
        assert!(s.is_empty());

        // Known items_count selects 0..items_count (including Id(0)).
        io.clear_for_frame();
        io.items_count = 4;
        io.push_request(SelectionRequest::set_all(true));
        assert_eq!(s.apply_requests(&io), 4);
        assert_eq!(s.as_slice(), &[Id(0), Id(1), Id(2), Id(3)]);

        // Out-of-bounds and negative range clamping.
        let mut ids_buf = Vec::new();
        let req_neg = SelectionRequest::set_range_ex(-5, 1, false, 1);
        assert_eq!(s.apply_request_with(&req_neg, 4, |i| Id(i as u32)), 2);
        s.ordered_ids_into(&mut ids_buf);
        assert_eq!(ids_buf, vec![Id(2), Id(3)]);

        let req_over = SelectionRequest::set_range_ex(3, 999, false, 1);
        assert_eq!(s.apply_request_with(&req_over, 4, |i| Id(i as u32)), 1);
        assert_eq!(s.as_slice(), &[Id(2)]);

        // Empty container range request is a safe no-op.
        assert_eq!(
            s.apply_request_with(&SelectionRequest::set_range(0, 2, true), 0, |i| Id(i as u32)),
            0
        );
        assert_eq!(s.set_range_by_index(1, 3, true, 0, |i| Id(i as u32)), 0);

        // SetAll(false) clears all entries.
        io.clear_for_frame();
        io.push_request(SelectionRequest::set_all(false));
        assert_eq!(s.apply_requests(&io), 1);
        assert!(s.is_empty());
    }

    #[test]
    fn basic_storage_cursor_swap_and_slice_apply() {
        let item_ids = [Id(11), Id(22), Id(33), Id(44), Id(55)];
        let mut a = SelectionBasicStorage::new();
        let reqs = [SelectionRequest::set_range(1, 3, true)];
        assert_eq!(a.apply_requests_slice(&reqs, &item_ids), 3);

        let mut cursor = None;
        let mut collected = Vec::new();
        while let Some(id) = a.get_next_selected_item(&mut cursor) {
            collected.push(id);
        }
        assert_eq!(collected, vec![Id(22), Id(33), Id(44)]);
        assert_eq!(cursor, None);

        let mut b = SelectionBasicStorage::new();
        b.set_item_selected(Id(99), true);
        a.swap(&mut b);
        assert_eq!(a.as_slice(), &[Id(99)]);
        assert_eq!(b.as_slice(), &[Id(22), Id(33), Id(44)]);
    }

    #[test]
    fn state_machine_click_range_toggle_clear_workflow() {
        let item_ids: Vec<Id> = (0..6).map(|i| Id(100 + i)).collect();
        let mut storage = SelectionBasicStorage::new();
        let mut state = MultiSelectState::new();
        let flags = MultiSelectFlags::CLEAR_ON_ESCAPE | MultiSelectFlags::CLEAR_ON_CLICK_VOID;

        // Frame 1: Plain click item 1.
        state.begin_ex(flags, storage.len() as i32, item_ids.len() as i32);
        state.handle_item_click(1, storage.contains(item_ids[1]), false, false);
        storage.apply_requests_with(state.end(), |i| item_ids[i]);
        assert_eq!(storage.as_slice(), &[Id(101)]);

        // Frame 2: Shift+Click item 4 -> range [1..=4].
        state.begin_ex(flags, storage.len() as i32, item_ids.len() as i32);
        state.handle_item_click(4, storage.contains(item_ids[4]), false, true);
        storage.apply_requests_with(state.end(), |i| item_ids[i]);
        assert_eq!(storage.as_slice(), &[Id(101), Id(102), Id(103), Id(104)]);
        assert_eq!(state.range_src_item, 1);

        // Frame 3: Ctrl+Click item 2 toggles it off.
        state.begin_ex(flags, storage.len() as i32, item_ids.len() as i32);
        state.handle_item_click(2, storage.contains(item_ids[2]), true, false);
        storage.apply_requests_with(state.end(), |i| item_ids[i]);
        assert_eq!(storage.as_slice(), &[Id(101), Id(103), Id(104)]);
        assert_eq!(state.range_src_item, 2);

        // Frame 4: Ctrl+A selects all.
        state.begin_ex(flags, storage.len() as i32, item_ids.len() as i32);
        assert!(state.handle_key_shortcut(Key::A, true, false));
        storage.apply_requests_with(state.end(), |i| item_ids[i]);
        assert_eq!(storage.len(), 6);

        // Frame 5: Escape clears selection and resets anchor.
        state.begin_ex(flags, storage.len() as i32, item_ids.len() as i32);
        assert!(state.handle_key_shortcut(Key::Escape, false, false));
        storage.apply_requests_with(state.end(), |i| item_ids[i]);
        assert!(storage.is_empty());
        assert_eq!(state.range_src_item, SELECTION_USER_DATA_INVALID);
    }

    #[test]
    fn state_machine_respects_single_select_and_no_flags() {
        let mut state = MultiSelectState::new();
        let flags = MultiSelectFlags::SINGLE_SELECT | MultiSelectFlags::NO_SELECT_ALL;

        state.begin_ex(flags, 0, 5);
        assert!(!state.handle_select_all(true));
        state.handle_item_click(2, false, false, false);
        state.handle_item_click(4, false, true, true); // Shift+Ctrl ignored in single-select
        assert_eq!(
            state.end().requests,
            vec![
                SelectionRequest::set_all(false),
                SelectionRequest::set_single(2, true),
                SelectionRequest::set_all(false),
                SelectionRequest::set_single(4, true),
            ]
        );

        // Ctrl+click selected item in single-select clears it.
        state.begin_ex(flags, 1, 5);
        state.handle_item_click(4, true, true, false);
        assert_eq!(state.end().requests, vec![SelectionRequest::set_all(false)]);

        // NO_AUTO_CLEAR_ON_RESELECT keeps existing selection on plain click.
        let keep_flags = MultiSelectFlags::NO_AUTO_CLEAR_ON_RESELECT;
        state.begin_ex(keep_flags, 3, 5);
        state.handle_item_click(2, true, false, false);
        assert!(state.end().is_empty());

        // NO_AUTO_CLEAR prevents click-void clearing and toggles reselected item.
        let no_clear_flags = MultiSelectFlags::NO_AUTO_CLEAR | MultiSelectFlags::CLEAR_ON_CLICK_VOID;
        state.begin_ex(no_clear_flags, 2, 5);
        assert!(!state.handle_click_void());
        state.handle_item_click(2, true, false, false);
        assert_eq!(
            state.end().requests,
            vec![SelectionRequest::set_single(2, false)]
        );
    }

    #[test]
    fn state_machine_nav_select_and_clear_on_void() {
        let mut state = MultiSelectState::new();
        let flags = MultiSelectFlags::CLEAR_ON_CLICK_VOID | MultiSelectFlags::BOX_SELECT_2D;

        state.begin_ex(flags, 0, 10);
        assert!(state.is_box_select_enabled());
        state.handle_nav_select(2, false, false);
        state.handle_nav_select(5, false, true);
        assert_eq!(
            state.end().requests,
            vec![
                SelectionRequest::set_all(false),
                SelectionRequest::set_single(2, true),
                SelectionRequest::set_all(false),
                SelectionRequest::set_range(2, 5, true),
            ]
        );
        assert!(state.io.nav_id_selected);
        assert_eq!(state.io.nav_id_item, 5);

        // NO_AUTO_SELECT leaves selection untouched on nav movement.
        state.begin_ex(MultiSelectFlags::NO_AUTO_SELECT, 2, 10);
        state.handle_nav_select(6, false, false);
        assert!(state.end().is_empty());
        assert!(!state.io.nav_id_selected);

        // Click void clears when selection is non-empty.
        state.begin_ex(flags, 2, 10);
        assert!(state.handle_click_void());
        assert_eq!(state.end().requests, vec![SelectionRequest::set_all(false)]);
    }

    #[test]
    fn state_machine_ctrl_shift_range_keeps_existing_selection() {
        let mut state = MultiSelectState::new();
        state.begin_ex(MultiSelectFlags::NONE, 1, 10);
        state.handle_item_click(3, false, false, false);
        state.io.clear_for_frame();
        state.handle_item_click(6, false, true, true);
        assert_eq!(
            state.end().requests,
            vec![SelectionRequest::set_range(3, 6, true)]
        );
        assert_eq!(state.range_src_item, 3);
    }
}
