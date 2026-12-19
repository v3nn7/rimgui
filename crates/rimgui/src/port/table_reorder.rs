// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Table column `display_order` drag-to-reorder math, drop indicator line
//! positioning, and order-array permutation helpers.
//!
//! Modeled 1:1 after Dear ImGui's `imgui_tables.cpp` column reordering logic
//! (`DisplayOrder`, `DisplayOrderToIndex`, `HeldHeaderColumn`, `ReorderColumn`,
//! `ReorderColumnDir`, `TableFixDisplayOrder`, and reorder drop-line rendering).
//!
//! All hot-path functions operate on caller-owned slices or reusable buffers
//! with zero heap allocations after warmup.

use crate::draw::DrawList;
use crate::tables::{TableColumn, TableColumnFlags, TableFlags};
use crate::types::{Rect, Vec2};

/// Default horizontal drag distance (in pixels) required before a header hold
/// transitions into an active reorder drag.
pub const DEFAULT_REORDER_DRAG_THRESHOLD: f32 = 4.0;

/// Default thickness (in pixels) of the vertical column reorder drop indicator.
pub const DEFAULT_DROP_INDICATOR_THICKNESS: f32 = 2.0;

/// Default size (in pixels) of the top/bottom caret triangles drawn by
/// [`draw_drop_indicator_ex`].
pub const DEFAULT_DROP_INDICATOR_CAP_SIZE: f32 = 4.0;

/// Direction of a column reorder operation, matching Dear ImGui's
/// `ImGuiTable::ReorderColumnDir` (`-1`, `0`, `+1`).
#[repr(i32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReorderDirection {
    /// No pending reorder direction (`0`).
    #[default]
    None = 0,
    /// Moving toward lower display order / left (`-1`).
    Left = -1,
    /// Moving toward higher display order / right (`+1`).
    Right = 1,
}

impl ReorderDirection {
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    #[inline]
    pub const fn from_i32(dir: i32) -> Self {
        if dir < 0 {
            Self::Left
        } else if dir > 0 {
            Self::Right
        } else {
            Self::None
        }
    }

    #[inline]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }
}

/// Resolved target for a reorder drag operation.
///
/// Distinguishes between:
/// - `target_order`: the dragged column's resulting `display_order` (`0..n`).
/// - `insert_before_order`: the insertion gap index (`0..=n`) used to place
///   the vertical drop indicator line.
///
/// When moving left (`dir == Left`), `insert_before_order == target_order`.
/// When moving right (`dir == Right`), `insert_before_order == target_order + 1`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ReorderTarget {
    pub target_order: usize,
    pub insert_before_order: usize,
    pub dir: ReorderDirection,
}

/// Screen-space geometry for the vertical column reorder drop indicator line.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ReorderDropIndicator {
    pub x: f32,
    pub y1: f32,
    pub y2: f32,
    pub target_order: usize,
    pub insert_before_order: usize,
    pub dir: ReorderDirection,
}

/// Snapshot of the horizontal layout and reorder flags for a single column.
///
/// Decoupled from `TableColumn` internals so reordering math can be exercised
/// directly against `TableColumn` slices or standalone test fixtures.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ColumnReorderInfo {
    pub flags: TableColumnFlags,
    pub min_x: f32,
    pub max_x: f32,
    pub is_enabled: bool,
    pub is_visible: bool,
}

impl ColumnReorderInfo {
    #[inline]
    pub const fn from_table_column(col: &TableColumn) -> Self {
        Self {
            flags: col.flags,
            min_x: col.min_x,
            max_x: col.max_x,
            is_enabled: col.is_enabled,
            is_visible: col.is_visible,
        }
    }

    #[inline]
    pub fn width(self) -> f32 {
        (self.max_x - self.min_x).max(0.0)
    }

    #[inline]
    pub fn center_x(self) -> f32 {
        (self.min_x + self.max_x) * 0.5
    }

    #[inline]
    pub const fn is_reorderable(self) -> bool {
        self.is_enabled && !self.flags.contains(TableColumnFlags::NO_REORDER)
    }
}

/// Copies reorder metadata from `columns` into `out`, reusing capacity.
pub fn collect_reorder_info(columns: &[TableColumn], out: &mut Vec<ColumnReorderInfo>) {
    out.clear();
    out.reserve(columns.len());
    for col in columns {
        out.push(ColumnReorderInfo::from_table_column(col));
    }
}

// ---------------------------------------------------------------------------
// Bidirectional column index <-> display_order mapping
// ---------------------------------------------------------------------------

/// Bidirectional permutation mapping between logical column index and visual
/// `display_order` (matching Dear ImGui's `column.DisplayOrder` and
/// `table->DisplayOrderToIndex[]`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ColumnOrderMap {
    index_to_order: Vec<i16>,
    order_to_index: Vec<i16>,
}

impl ColumnOrderMap {
    /// Creates an identity order map for `count` columns.
    pub fn new(count: usize) -> Self {
        let mut map = Self {
            index_to_order: Vec::with_capacity(count),
            order_to_index: Vec::with_capacity(count),
        };
        map.reset_identity(count);
        map
    }

    /// Alias for [`Self::new`] matching mathematical permutation terminology.
    #[inline]
    pub fn identity(count: usize) -> Self {
        Self::new(count)
    }

    /// Resets the mapping to identity `0..count`, reusing existing buffers.
    pub fn reset_identity(&mut self, count: usize) {
        let clamped = count.min(i16::MAX as usize);
        self.index_to_order.clear();
        self.order_to_index.clear();
        for i in 0..clamped {
            let v = i as i16;
            self.index_to_order.push(v);
            self.order_to_index.push(v);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.index_to_order.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index_to_order.is_empty()
    }

    /// Returns the display order for logical column index `col_idx`.
    #[inline]
    pub fn display_order_of(&self, col_idx: usize) -> Option<i16> {
        self.index_to_order.get(col_idx).copied()
    }

    /// Returns the logical column index positioned at `display_order`.
    #[inline]
    pub fn column_at_order(&self, display_order: usize) -> Option<usize> {
        let col = *self.order_to_index.get(display_order)?;
        if col >= 0 {
            Some(col as usize)
        } else {
            None
        }
    }

    #[inline]
    pub fn index_to_order(&self) -> &[i16] {
        &self.index_to_order
    }

    #[inline]
    pub fn order_to_index(&self) -> &[i16] {
        &self.order_to_index
    }

    /// Loads `display_orders` (indexed by column index) and validates/repairs
    /// any duplicate or out-of-range entries using Dear ImGui's
    /// `TableFixDisplayOrder` rules.
    ///
    /// Returns `true` if `display_orders` was already a valid bijection, or
    /// `false` if repair was required.
    pub fn set_from_display_orders(&mut self, display_orders: &[i16]) -> bool {
        let n = display_orders.len().min(i16::MAX as usize);
        self.index_to_order.clear();
        self.index_to_order.extend_from_slice(&display_orders[..n]);
        self.order_to_index.clear();
        self.order_to_index.resize(n, -1);
        validate_and_fix_display_order(&mut self.index_to_order, &mut self.order_to_index)
    }

    /// Loads an `order_to_index` permutation (indexed by display order) and
    /// rebuilds `index_to_order`.
    ///
    /// Returns `true` if `order_to_index` was already a valid bijection, or
    /// `false` if repair was required.
    pub fn set_from_order_to_index(&mut self, order_to_index: &[i16]) -> bool {
        let n = order_to_index.len().min(i16::MAX as usize);
        self.order_to_index.clear();
        self.order_to_index.extend_from_slice(&order_to_index[..n]);
        self.index_to_order.clear();
        self.index_to_order.resize(n, -1);

        let mut all_valid = true;
        for order in 0..n {
            let col = self.order_to_index[order];
            if col >= 0 && (col as usize) < n && self.index_to_order[col as usize] == -1 {
                self.index_to_order[col as usize] = order as i16;
            } else {
                all_valid = false;
                self.order_to_index[order] = -1;
            }
        }
        if !all_valid {
            let mut next_free_col = 0usize;
            for order in 0..n {
                if self.order_to_index[order] != -1 {
                    continue;
                }
                while next_free_col < n && self.index_to_order[next_free_col] != -1 {
                    next_free_col += 1;
                }
                if next_free_col < n {
                    self.order_to_index[order] = next_free_col as i16;
                    self.index_to_order[next_free_col] = order as i16;
                    next_free_col += 1;
                }
            }
        }
        all_valid
    }

    /// Moves logical column `src_col` to `dst_order`, shifting intermediate
    /// columns by one slot. Returns `true` if the order changed.
    pub fn move_column(&mut self, src_col: usize, dst_order: usize) -> bool {
        let Some(src_order) = self.display_order_of(src_col) else {
            return false;
        };
        if src_order < 0 {
            return false;
        }
        self.move_order(src_order as usize, dst_order)
    }

    /// Moves the column currently at `src_order` to `dst_order`, shifting
    /// intermediate columns by one slot. Returns `true` if the order changed.
    #[inline]
    pub fn move_order(&mut self, src_order: usize, dst_order: usize) -> bool {
        reorder_display_order(
            &mut self.index_to_order,
            &mut self.order_to_index,
            src_order,
            dst_order,
        )
    }

    /// Swaps the columns currently at `order_a` and `order_b`.
    #[inline]
    pub fn swap_orders(&mut self, order_a: usize, order_b: usize) -> bool {
        swap_display_orders(
            &mut self.index_to_order,
            &mut self.order_to_index,
            order_a,
            order_b,
        )
    }

    /// Swaps the display orders of logical columns `col_a` and `col_b`.
    pub fn swap_columns(&mut self, col_a: usize, col_b: usize) -> bool {
        let (Some(oa), Some(ob)) = (self.display_order_of(col_a), self.display_order_of(col_b))
        else {
            return false;
        };
        if oa < 0 || ob < 0 {
            return false;
        }
        self.swap_orders(oa as usize, ob as usize)
    }

    /// Steps logical column `col_idx` one slot left or right in display order.
    pub fn step_column(&mut self, col_idx: usize, dir: ReorderDirection) -> bool {
        let Some(src_order) = self.display_order_of(col_idx) else {
            return false;
        };
        if src_order < 0 {
            return false;
        }
        let src = src_order as usize;
        match dir {
            ReorderDirection::None => false,
            ReorderDirection::Left => {
                if src == 0 {
                    false
                } else {
                    self.move_order(src, src - 1)
                }
            }
            ReorderDirection::Right => {
                if src + 1 >= self.len() {
                    false
                } else {
                    self.move_order(src, src + 1)
                }
            }
        }
    }

    /// Verifies that `index_to_order` and `order_to_index` are exact inverses
    /// and form a valid bijection over `0..self.len()`.
    pub fn is_consistent(&self) -> bool {
        let n = self.len();
        if self.order_to_index.len() != n {
            return false;
        }
        for col in 0..n {
            let order = self.index_to_order[col];
            if order < 0 || (order as usize) >= n {
                return false;
            }
            if self.order_to_index[order as usize] != col as i16 {
                return false;
            }
        }
        true
    }

    /// Copies elements from `items` (indexed by column index) into `out`
    /// ordered by visual `display_order`, reusing `out`'s allocation.
    pub fn gather_by_display_order<T: Copy>(&self, items: &[T], out: &mut Vec<T>) {
        out.clear();
        let n = self.len().min(items.len());
        out.reserve(n);
        for &col in &self.order_to_index[..n] {
            if col >= 0 && (col as usize) < items.len() {
                out.push(items[col as usize]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Standalone slice permutation helpers (zero heap allocation)
// ---------------------------------------------------------------------------

/// Checks whether `order_to_index` is a valid permutation of `0..n` without
/// allocating.
pub fn is_valid_permutation(order_to_index: &[i16]) -> bool {
    let n = order_to_index.len();
    if n > i16::MAX as usize {
        return false;
    }
    for i in 0..n {
        let v = order_to_index[i];
        if v < 0 || (v as usize) >= n {
            return false;
        }
        // O(n^2) duplicate check avoids heap allocation; table column counts are small.
        for &other in &order_to_index[(i + 1)..n] {
            if other == v {
                return false;
            }
        }
    }
    true
}

/// Validates and repairs `index_to_order` in place and populates
/// `order_to_index` (matching Dear ImGui's `TableFixDisplayOrder`).
///
/// Valid, non-duplicate entries keep their requested display orders. Any
/// missing, negative, out-of-range, or duplicate slots are filled in ascending
/// column index order into the remaining unused display-order positions.
///
/// Returns `true` if `index_to_order` was already a valid bijection (no repair
/// needed), or `false` if slices differ in length or repair was performed.
pub fn validate_and_fix_display_order(
    index_to_order: &mut [i16],
    order_to_index: &mut [i16],
) -> bool {
    let n = index_to_order.len();
    if order_to_index.len() != n || n > i16::MAX as usize {
        return false;
    }
    order_to_index.fill(-1);

    let mut all_valid = true;
    for (col, slot) in index_to_order.iter_mut().enumerate() {
        let order = *slot;
        if order >= 0 && (order as usize) < n && order_to_index[order as usize] == -1 {
            order_to_index[order as usize] = col as i16;
        } else {
            all_valid = false;
            *slot = -1;
        }
    }

    if !all_valid {
        let mut next_free_order = 0usize;
        for (col, slot) in index_to_order.iter_mut().enumerate() {
            if *slot != -1 {
                continue;
            }
            while next_free_order < n && order_to_index[next_free_order] != -1 {
                next_free_order += 1;
            }
            if next_free_order < n {
                *slot = next_free_order as i16;
                order_to_index[next_free_order] = col as i16;
                next_free_order += 1;
            }
        }
    }

    all_valid
}

/// Rebuilds `order_to_index` from a valid `index_to_order` permutation.
///
/// Returns `false` if slice lengths mismatch or `index_to_order` is not a
/// valid bijection (leaving `order_to_index` partially written with `-1` for
/// unassigned slots).
pub fn rebuild_order_to_index(index_to_order: &[i16], order_to_index: &mut [i16]) -> bool {
    invert_permutation(index_to_order, order_to_index)
}

/// Rebuilds `index_to_order` from a valid `order_to_index` permutation.
#[inline]
pub fn rebuild_index_to_order(order_to_index: &[i16], index_to_order: &mut [i16]) -> bool {
    invert_permutation(order_to_index, index_to_order)
}

/// Computes the inverse permutation `out[perm[i]] = i` without allocating.
///
/// Returns `true` if `perm` is a valid bijection matching `out.len()`.
pub fn invert_permutation(perm: &[i16], out: &mut [i16]) -> bool {
    let n = perm.len();
    if out.len() != n || n > i16::MAX as usize {
        return false;
    }
    out.fill(-1);
    for (i, &v) in perm.iter().enumerate() {
        if v < 0 || (v as usize) >= n || out[v as usize] != -1 {
            return false;
        }
        out[v as usize] = i as i16;
    }
    true
}

/// Composes two permutations `out[i] = a[b[i]]` without allocating.
///
/// Returns `false` if slice lengths mismatch or any index in `b` is out of
/// bounds for `a`.
pub fn compose_permutations(a: &[i16], b: &[i16], out: &mut [i16]) -> bool {
    let n = b.len();
    if a.len() != n || out.len() != n || n > i16::MAX as usize {
        return false;
    }
    for i in 0..n {
        let bi = b[i];
        if bi < 0 || (bi as usize) >= n {
            return false;
        }
        out[i] = a[bi as usize];
    }
    true
}

/// Moves the column currently at `src_order` to `dst_order`, shifting all
/// columns between them by one slot (matching Dear ImGui's
/// `TableUpdateColumnsWeightFromWidth` / reorder commit loop).
///
/// Both `index_to_order` and `order_to_index` are updated in place with zero
/// allocations. Returns `true` if a reorder actually occurred.
pub fn reorder_display_order(
    index_to_order: &mut [i16],
    order_to_index: &mut [i16],
    src_order: usize,
    dst_order: usize,
) -> bool {
    let n = index_to_order.len();
    if order_to_index.len() != n || src_order >= n || dst_order >= n || src_order == dst_order {
        return false;
    }
    let src_col = order_to_index[src_order];
    if src_col < 0 || (src_col as usize) >= n {
        return false;
    }

    if src_order < dst_order {
        for &col in &order_to_index[(src_order + 1)..=dst_order] {
            if col >= 0 && (col as usize) < n {
                index_to_order[col as usize] -= 1;
            }
        }
    } else {
        for &col in &order_to_index[dst_order..src_order] {
            if col >= 0 && (col as usize) < n {
                index_to_order[col as usize] += 1;
            }
        }
    }
    index_to_order[src_col as usize] = dst_order as i16;

    // Update order_to_index directly via slice rotation (O(distance), zero alloc).
    move_order_element(order_to_index, src_order, dst_order)
}

/// Swaps the columns currently occupying `order_a` and `order_b` in place.
///
/// Returns `true` if the mapping changed.
pub fn swap_display_orders(
    index_to_order: &mut [i16],
    order_to_index: &mut [i16],
    order_a: usize,
    order_b: usize,
) -> bool {
    let n = index_to_order.len();
    if order_to_index.len() != n || order_a >= n || order_b >= n || order_a == order_b {
        return false;
    }
    let col_a = order_to_index[order_a];
    let col_b = order_to_index[order_b];
    if col_a < 0 || (col_a as usize) >= n || col_b < 0 || (col_b as usize) >= n {
        return false;
    }
    order_to_index.swap(order_a, order_b);
    index_to_order[col_a as usize] = order_b as i16;
    index_to_order[col_b as usize] = order_a as i16;
    true
}

/// Moves the element at `src_order` to `dst_order` inside `slice`, shifting
/// intervening elements by one slot without allocating.
pub fn move_order_element<T>(slice: &mut [T], src_order: usize, dst_order: usize) -> bool {
    let n = slice.len();
    if src_order >= n || dst_order >= n || src_order == dst_order {
        return false;
    }
    if src_order < dst_order {
        slice[src_order..=dst_order].rotate_left(1);
    } else {
        slice[dst_order..=src_order].rotate_right(1);
    }
    true
}

// ---------------------------------------------------------------------------
// Reorder constraints & target calculation
// ---------------------------------------------------------------------------

/// Returns `true` if `order` falls within the frozen leading columns.
#[inline]
pub const fn is_frozen_order(order: usize, freeze_cols_count: usize) -> bool {
    order < freeze_cols_count
}

/// Returns `true` if a table/column pair permits dragging to reorder.
#[inline]
pub const fn can_reorder_column(
    table_flags: TableFlags,
    col_flags: TableColumnFlags,
    is_enabled: bool,
) -> bool {
    table_flags.contains(TableFlags::REORDERABLE)
        && is_enabled
        && !col_flags.contains(TableColumnFlags::NO_REORDER)
}

/// Checks whether moving the column at `src_order` to `dst_order` satisfies:
/// - `TableFlags::REORDERABLE`
/// - source column enabled and not `TableColumnFlags::NO_REORDER`
/// - frozen column boundary is not crossed (when `freeze_cols_count > 0`)
/// - no enabled intervening column carries `TableColumnFlags::NO_REORDER`
pub fn can_reorder_range(
    table_flags: TableFlags,
    columns: &[ColumnReorderInfo],
    order_to_index: &[i16],
    src_order: usize,
    dst_order: usize,
    freeze_cols_count: usize,
) -> bool {
    let n = columns.len();
    if order_to_index.len() != n || src_order >= n || dst_order >= n {
        return false;
    }
    if !table_flags.contains(TableFlags::REORDERABLE) {
        return false;
    }
    let src_col = order_to_index[src_order];
    if src_col < 0 || (src_col as usize) >= n {
        return false;
    }
    if !columns[src_col as usize].is_reorderable() {
        return false;
    }
    if is_frozen_order(src_order, freeze_cols_count)
        != is_frozen_order(dst_order, freeze_cols_count)
    {
        return false;
    }
    if src_order == dst_order {
        return true;
    }

    let (lo, hi) = if src_order < dst_order {
        (src_order + 1, dst_order)
    } else {
        (dst_order, src_order - 1)
    };
    for &col_raw in &order_to_index[lo..=hi] {
        if col_raw < 0 || (col_raw as usize) >= n {
            return false;
        }
        let col = columns[col_raw as usize];
        if col.is_enabled && col.flags.contains(TableColumnFlags::NO_REORDER) {
            return false;
        }
    }
    true
}

/// Finds the nearest enabled column strictly to the left of `order`.
pub fn find_prev_enabled_order(
    columns: &[ColumnReorderInfo],
    order_to_index: &[i16],
    order: usize,
) -> Option<usize> {
    let n = columns.len().min(order_to_index.len());
    let mut cur = order.min(n);
    while cur > 0 {
        cur -= 1;
        let col_raw = order_to_index[cur];
        if col_raw >= 0 && (col_raw as usize) < n && columns[col_raw as usize].is_enabled {
            return Some(cur);
        }
    }
    None
}

/// Finds the nearest enabled column strictly to the right of `order`.
pub fn find_next_enabled_order(
    columns: &[ColumnReorderInfo],
    order_to_index: &[i16],
    order: usize,
) -> Option<usize> {
    let n = columns.len().min(order_to_index.len());
    let mut cur = order.saturating_add(1);
    while cur < n {
        let col_raw = order_to_index[cur];
        if col_raw >= 0 && (col_raw as usize) < n && columns[col_raw as usize].is_enabled {
            return Some(cur);
        }
        cur += 1;
    }
    None
}

/// Computes the target display order when dragging the column at `src_order`
/// to horizontal cursor position `mouse_x`.
///
/// Respects `TableFlags::REORDERABLE`, `TableColumnFlags::NO_REORDER`, disabled
/// columns, and the frozen column boundary (`freeze_cols_count`).
#[inline]
pub fn compute_reorder_target_order(
    table_flags: TableFlags,
    columns: &[ColumnReorderInfo],
    order_to_index: &[i16],
    src_order: usize,
    mouse_x: f32,
    freeze_cols_count: usize,
) -> Option<ReorderTarget> {
    compute_reorder_target_order_ex(
        table_flags,
        columns,
        order_to_index,
        src_order,
        mouse_x,
        freeze_cols_count,
        true,
    )
}

/// Extended variant of [`compute_reorder_target_order`] with optional frozen
/// boundary enforcement.
///
/// Returns `None` if reordering is disallowed or if `mouse_x` resolves back to
/// `src_order` (no-op drop).
pub fn compute_reorder_target_order_ex(
    table_flags: TableFlags,
    columns: &[ColumnReorderInfo],
    order_to_index: &[i16],
    src_order: usize,
    mouse_x: f32,
    freeze_cols_count: usize,
    respect_freeze_boundary: bool,
) -> Option<ReorderTarget> {
    let n = columns.len();
    if order_to_index.len() != n || src_order >= n || !table_flags.contains(TableFlags::REORDERABLE)
    {
        return None;
    }
    let src_col = order_to_index[src_order];
    if src_col < 0 || (src_col as usize) >= n || !columns[src_col as usize].is_reorderable() {
        return None;
    }

    let eff_freeze = if respect_freeze_boundary {
        freeze_cols_count
    } else {
        0
    };
    let src_frozen = is_frozen_order(src_order, eff_freeze);

    // Search outward left from src_order for the furthest reachable enabled
    // column whose midpoint the cursor has crossed.
    let mut best_left: Option<usize> = None;
    let mut order = src_order;
    while order > 0 {
        order -= 1;
        if respect_freeze_boundary && is_frozen_order(order, eff_freeze) != src_frozen {
            break;
        }
        let col_raw = order_to_index[order];
        if col_raw < 0 || (col_raw as usize) >= n {
            break;
        }
        let col = columns[col_raw as usize];
        if !col.is_enabled {
            continue;
        }
        if col.flags.contains(TableColumnFlags::NO_REORDER) {
            break;
        }
        if mouse_x < col.center_x() {
            best_left = Some(order);
        } else {
            break;
        }
    }
    if let Some(target_order) = best_left {
        return Some(ReorderTarget {
            target_order,
            insert_before_order: target_order,
            dir: ReorderDirection::Left,
        });
    }

    // Search outward right from src_order for the furthest reachable enabled
    // column whose midpoint the cursor has crossed.
    let mut best_right: Option<usize> = None;
    let mut order = src_order + 1;
    while order < n {
        if respect_freeze_boundary && is_frozen_order(order, eff_freeze) != src_frozen {
            break;
        }
        let col_raw = order_to_index[order];
        if col_raw < 0 || (col_raw as usize) >= n {
            break;
        }
        let col = columns[col_raw as usize];
        if !col.is_enabled {
            order += 1;
            continue;
        }
        if col.flags.contains(TableColumnFlags::NO_REORDER) {
            break;
        }
        if mouse_x > col.center_x() {
            best_right = Some(order);
            order += 1;
        } else {
            break;
        }
    }
    if let Some(target_order) = best_right {
        return Some(ReorderTarget {
            target_order,
            insert_before_order: target_order + 1,
            dir: ReorderDirection::Right,
        });
    }

    None
}

/// Computes a single adjacent reorder step when dragging `src_order` across its
/// immediate enabled left or right neighbor's horizontal midpoint.
///
/// Mirrors Dear ImGui's live swap trigger (`ReorderColumn` / `ReorderColumnDir`)
/// used inside `TableHeader` / `TableUpdateLayout`.
pub fn compute_adjacent_reorder_step(
    table_flags: TableFlags,
    columns: &[ColumnReorderInfo],
    order_to_index: &[i16],
    src_order: usize,
    mouse_x: f32,
    freeze_cols_count: usize,
) -> Option<ReorderTarget> {
    let n = columns.len();
    if order_to_index.len() != n || src_order >= n || !table_flags.contains(TableFlags::REORDERABLE)
    {
        return None;
    }
    let src_col = order_to_index[src_order];
    if src_col < 0 || (src_col as usize) >= n || !columns[src_col as usize].is_reorderable() {
        return None;
    }

    if let Some(prev_order) = find_prev_enabled_order(columns, order_to_index, src_order) {
        let prev_col = order_to_index[prev_order] as usize;
        if can_reorder_range(
            table_flags,
            columns,
            order_to_index,
            src_order,
            prev_order,
            freeze_cols_count,
        ) && mouse_x < columns[prev_col].center_x()
        {
            return Some(ReorderTarget {
                target_order: prev_order,
                insert_before_order: prev_order,
                dir: ReorderDirection::Left,
            });
        }
    }

    if let Some(next_order) = find_next_enabled_order(columns, order_to_index, src_order) {
        let next_col = order_to_index[next_order] as usize;
        if can_reorder_range(
            table_flags,
            columns,
            order_to_index,
            src_order,
            next_order,
            freeze_cols_count,
        ) && mouse_x > columns[next_col].center_x()
        {
            return Some(ReorderTarget {
                target_order: next_order,
                insert_before_order: next_order + 1,
                dir: ReorderDirection::Right,
            });
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Drop indicator line positioning & rendering
// ---------------------------------------------------------------------------

/// Computes the pixel-aligned X coordinate for a reorder drop indicator line at
/// insertion gap `insert_before_order` (`0..=columns.len()`).
///
/// When enabled columns exist on both sides of the gap, returns the floored
/// midpoint between the preceding column's `max_x` and the following column's
/// `min_x` (identical to the shared border when columns are contiguous).
pub fn compute_drop_indicator_x(
    columns: &[ColumnReorderInfo],
    order_to_index: &[i16],
    insert_before_order: usize,
) -> Option<f32> {
    let n = columns.len();
    if order_to_index.len() != n || n == 0 {
        return None;
    }
    let gap = insert_before_order.min(n);

    let prev = find_prev_enabled_order(columns, order_to_index, gap);
    let next = {
        let mut cur = gap;
        let mut found = None;
        while cur < n {
            let col_raw = order_to_index[cur];
            if col_raw >= 0 && (col_raw as usize) < n && columns[col_raw as usize].is_enabled {
                found = Some(cur);
                break;
            }
            cur += 1;
        }
        found
    };

    match (prev, next) {
        (Some(p), Some(nx)) => {
            let prev_max = columns[order_to_index[p] as usize].max_x;
            let next_min = columns[order_to_index[nx] as usize].min_x;
            Some(((prev_max + next_min) * 0.5).floor())
        }
        (None, Some(nx)) => Some(columns[order_to_index[nx] as usize].min_x.floor()),
        (Some(p), None) => Some(columns[order_to_index[p] as usize].max_x.floor()),
        (None, None) => None,
    }
}

/// Computes the vertical drop indicator line geometry for `target`, clamped
/// optionally to `clip_rect` using [`DEFAULT_DROP_INDICATOR_THICKNESS`].
#[inline]
pub fn compute_drop_indicator(
    columns: &[ColumnReorderInfo],
    order_to_index: &[i16],
    target: ReorderTarget,
    y1: f32,
    y2: f32,
    clip_rect: Option<Rect>,
) -> Option<ReorderDropIndicator> {
    compute_drop_indicator_ex(
        columns,
        order_to_index,
        target,
        y1,
        y2,
        clip_rect,
        DEFAULT_DROP_INDICATOR_THICKNESS,
    )
}

/// Extended variant of [`compute_drop_indicator`] that insets horizontal
/// clamping by `thickness * 0.5` so the indicator remains fully visible on the
/// outer left/right edges of `clip_rect`.
pub fn compute_drop_indicator_ex(
    columns: &[ColumnReorderInfo],
    order_to_index: &[i16],
    target: ReorderTarget,
    y1: f32,
    y2: f32,
    clip_rect: Option<Rect>,
    thickness: f32,
) -> Option<ReorderDropIndicator> {
    let mut x = compute_drop_indicator_x(columns, order_to_index, target.insert_before_order)?;
    let (mut top, mut bot) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };

    if let Some(clip) = clip_rect {
        let half = (thickness * 0.5).max(0.0);
        let min_x = clip.min.x + half;
        let max_x = clip.max.x - half;
        if min_x <= max_x {
            x = x.clamp(min_x, max_x);
        } else {
            x = clip.center().x;
        }
        top = top.max(clip.min.y);
        bot = bot.min(clip.max.y);
        if top > bot {
            return None;
        }
    }

    Some(ReorderDropIndicator {
        x,
        y1: top,
        y2: bot,
        target_order: target.target_order,
        insert_before_order: target.insert_before_order,
        dir: target.dir,
    })
}

/// Computes the screen-space preview rect for a dragged column header ghost,
/// optionally clamped horizontally inside `clamp_rect`.
pub fn compute_drag_ghost_rect(
    source_col: &ColumnReorderInfo,
    mouse_x: f32,
    grab_offset_x: f32,
    y1: f32,
    y2: f32,
    clamp_rect: Option<Rect>,
) -> Rect {
    let w = source_col.width();
    let mut min_x = mouse_x - grab_offset_x;
    if let Some(bounds) = clamp_rect {
        let max_min_x = (bounds.max.x - w).max(bounds.min.x);
        min_x = min_x.clamp(bounds.min.x, max_min_x);
    }
    let max_x = min_x + w;
    let (top, bot) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };
    Rect::from_coords(min_x.floor(), top, max_x.floor(), bot)
}

/// Renders the vertical reorder drop indicator line into `draw_list`.
#[inline]
pub fn draw_drop_indicator(
    draw_list: &mut DrawList,
    indicator: &ReorderDropIndicator,
    color: u32,
    thickness: f32,
) {
    draw_drop_indicator_ex(draw_list, indicator, color, thickness, 0.0);
}

/// Renders the vertical reorder drop indicator line with optional top/bottom
/// triangular end caps of half-width `cap_size`.
pub fn draw_drop_indicator_ex(
    draw_list: &mut DrawList,
    indicator: &ReorderDropIndicator,
    color: u32,
    thickness: f32,
    cap_size: f32,
) {
    let t = thickness.max(1.0);
    draw_list.add_line(
        Vec2::new(indicator.x, indicator.y1),
        Vec2::new(indicator.x, indicator.y2),
        color,
        t,
    );
    if cap_size > 0.0 {
        let c = cap_size;
        let x = indicator.x;
        // Top downward-pointing caret
        draw_list.add_triangle_filled(
            Vec2::new(x - c, indicator.y1),
            Vec2::new(x + c, indicator.y1),
            Vec2::new(x, indicator.y1 + c),
            color,
        );
        // Bottom upward-pointing caret
        draw_list.add_triangle_filled(
            Vec2::new(x - c, indicator.y2),
            Vec2::new(x, indicator.y2 - c),
            Vec2::new(x + c, indicator.y2),
            color,
        );
    }
}

// ---------------------------------------------------------------------------
// Interactive drag-to-reorder state machine
// ---------------------------------------------------------------------------

/// Per-frame output produced by [`TableReorderState::update`] and
/// [`TableReorderState::update_and_apply`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ReorderDragUpdate {
    /// True while a header column is held (before or after crossing threshold).
    pub active: bool,
    /// True once pointer travel exceeds `drag_threshold`.
    pub dragging: bool,
    /// Current target reorder slot, if pointer hovers a valid non-no-op target.
    pub target: Option<ReorderTarget>,
    /// Drop indicator geometry corresponding to `target`.
    pub drop_indicator: Option<ReorderDropIndicator>,
    /// `Some((src_col, dst_order))` on the release frame when a reorder should
    /// be (or was) committed.
    pub committed_move: Option<(usize, usize)>,
}

/// Persistent drag-to-reorder interaction state for a single table.
///
/// Tracks `held_column` (`HeldHeaderColumn`), `reorder_column`
/// (`ReorderColumn`), and `reorder_column_dir` (`ReorderColumnDir`) with
/// hysteresis threshold handling.
#[derive(Clone, Debug, PartialEq)]
pub struct TableReorderState {
    pub held_column: Option<usize>,
    pub reorder_column: Option<usize>,
    pub reorder_column_dir: ReorderDirection,
    pub drag_start_x: f32,
    pub grab_offset_x: f32,
    pub drag_threshold: f32,
    pub is_dragging: bool,
    pub last_target: Option<ReorderTarget>,
    pub freeze_cols_count: usize,
}

impl Default for TableReorderState {
    fn default() -> Self {
        Self::new()
    }
}

impl TableReorderState {
    #[inline]
    pub const fn new() -> Self {
        Self {
            held_column: None,
            reorder_column: None,
            reorder_column_dir: ReorderDirection::None,
            drag_start_x: 0.0,
            grab_offset_x: 0.0,
            drag_threshold: DEFAULT_REORDER_DRAG_THRESHOLD,
            is_dragging: false,
            last_target: None,
            freeze_cols_count: 0,
        }
    }

    /// Clears any active hold or drag state without modifying `drag_threshold`
    /// or `freeze_cols_count`.
    #[inline]
    pub fn reset(&mut self) {
        self.held_column = None;
        self.reorder_column = None;
        self.reorder_column_dir = ReorderDirection::None;
        self.drag_start_x = 0.0;
        self.grab_offset_x = 0.0;
        self.is_dragging = false;
        self.last_target = None;
    }

    #[inline]
    pub const fn is_active(&self) -> bool {
        self.held_column.is_some()
    }

    #[inline]
    pub const fn is_dragging(&self) -> bool {
        self.is_dragging
    }

    /// Starts holding column header `col_idx` at pointer coordinate `mouse_x`.
    #[inline]
    pub fn begin_hold(&mut self, col_idx: usize, mouse_x: f32, col_min_x: f32) {
        self.held_column = Some(col_idx);
        self.reorder_column = None;
        self.reorder_column_dir = ReorderDirection::None;
        self.drag_start_x = mouse_x;
        self.grab_offset_x = mouse_x - col_min_x;
        self.is_dragging = false;
        self.last_target = None;
    }

    /// Cancels an in-progress hold/drag (e.g. Escape key pressed) without
    /// committing any reorder.
    #[inline]
    pub fn cancel(&mut self) {
        self.reset();
    }

    /// Advances the drag-to-reorder state machine for the current frame without
    /// mutating `order_map`.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        table_flags: TableFlags,
        columns: &[ColumnReorderInfo],
        order_map: &ColumnOrderMap,
        mouse_x: f32,
        mouse_down: bool,
        y1: f32,
        y2: f32,
        clip_rect: Option<Rect>,
    ) -> ReorderDragUpdate {
        let Some(src_col) = self.held_column else {
            return ReorderDragUpdate::default();
        };

        if !table_flags.contains(TableFlags::REORDERABLE) || src_col >= columns.len() {
            self.reset();
            return ReorderDragUpdate::default();
        }
        let Some(src_order_i16) = order_map.display_order_of(src_col) else {
            self.reset();
            return ReorderDragUpdate::default();
        };
        if src_order_i16 < 0 || !columns[src_col].is_reorderable() {
            self.reset();
            return ReorderDragUpdate::default();
        }
        let src_order = src_order_i16 as usize;

        if !self.is_dragging && (mouse_x - self.drag_start_x).abs() >= self.drag_threshold.max(0.0)
        {
            self.is_dragging = true;
        }

        let target = if self.is_dragging {
            compute_reorder_target_order(
                table_flags,
                columns,
                order_map.order_to_index(),
                src_order,
                mouse_x,
                self.freeze_cols_count,
            )
        } else {
            None
        };

        self.last_target = target;
        if let Some(t) = target {
            self.reorder_column = Some(src_col);
            self.reorder_column_dir = t.dir;
        } else {
            self.reorder_column = None;
            self.reorder_column_dir = ReorderDirection::None;
        }

        if !mouse_down {
            let committed_move = target.map(|t| (src_col, t.target_order));
            self.reset();
            return ReorderDragUpdate {
                active: false,
                dragging: false,
                target,
                drop_indicator: None,
                committed_move,
            };
        }

        let drop_indicator = target.and_then(|t| {
            compute_drop_indicator(columns, order_map.order_to_index(), t, y1, y2, clip_rect)
        });

        ReorderDragUpdate {
            active: true,
            dragging: self.is_dragging,
            target,
            drop_indicator,
            committed_move: None,
        }
    }

    /// Convenience wrapper around [`Self::update`] that automatically applies
    /// `committed_move` to `order_map` on pointer release.
    #[allow(clippy::too_many_arguments)]
    pub fn update_and_apply(
        &mut self,
        table_flags: TableFlags,
        columns: &[ColumnReorderInfo],
        order_map: &mut ColumnOrderMap,
        mouse_x: f32,
        mouse_down: bool,
        y1: f32,
        y2: f32,
        clip_rect: Option<Rect>,
    ) -> ReorderDragUpdate {
        let mut out = self.update(
            table_flags,
            columns,
            order_map,
            mouse_x,
            mouse_down,
            y1,
            y2,
            clip_rect,
        );
        if let Some((src_col, dst_order)) = out.committed_move
            && !order_map.move_column(src_col, dst_order)
        {
            out.committed_move = None;
        }
        out
    }

    /// Live-swap reorder mode matching Dear ImGui's immediate neighbor swapping:
    /// as soon as the cursor crosses an adjacent reorderable neighbor's center,
    /// `order_map` is updated immediately and `Some((src_col, new_order))` is
    /// returned.
    pub fn update_live_swap(
        &mut self,
        table_flags: TableFlags,
        columns: &[ColumnReorderInfo],
        order_map: &mut ColumnOrderMap,
        mouse_x: f32,
        mouse_down: bool,
    ) -> Option<(usize, usize)> {
        let src_col = self.held_column?;
        if !mouse_down
            || !table_flags.contains(TableFlags::REORDERABLE)
            || src_col >= columns.len()
        {
            self.reset();
            return None;
        }
        let src_order_i16 = order_map.display_order_of(src_col)?;
        if src_order_i16 < 0 || !columns[src_col].is_reorderable() {
            self.reset();
            return None;
        }
        if !self.is_dragging && (mouse_x - self.drag_start_x).abs() >= self.drag_threshold.max(0.0)
        {
            self.is_dragging = true;
        }
        if !self.is_dragging {
            return None;
        }

        let step = compute_adjacent_reorder_step(
            table_flags,
            columns,
            order_map.order_to_index(),
            src_order_i16 as usize,
            mouse_x,
            self.freeze_cols_count,
        )?;
        self.reorder_column = Some(src_col);
        self.reorder_column_dir = step.dir;
        self.last_target = Some(step);
        if order_map.move_column(src_col, step.target_order) {
            Some((src_col, step.target_order))
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cols(widths: &[f32]) -> Vec<ColumnReorderInfo> {
        let mut x = 0.0_f32;
        widths
            .iter()
            .map(|&w| {
                let info = ColumnReorderInfo {
                    flags: TableColumnFlags::IS_ENABLED | TableColumnFlags::IS_VISIBLE,
                    min_x: x,
                    max_x: x + w,
                    is_enabled: true,
                    is_visible: true,
                };
                x += w;
                info
            })
            .collect()
    }

    #[test]
    fn identity_and_consistency() {
        let map = ColumnOrderMap::identity(4);
        assert_eq!(map.len(), 4);
        assert!(!map.is_empty());
        assert_eq!(map.index_to_order(), &[0, 1, 2, 3]);
        assert_eq!(map.order_to_index(), &[0, 1, 2, 3]);
        assert!(map.is_consistent());
        assert!(is_valid_permutation(map.order_to_index()));
    }

    #[test]
    fn fix_display_order_repairs_duplicates_and_out_of_range() {
        let mut map = ColumnOrderMap::new(0);
        // Duplicate 0, valid 2 -> col 2 repaired to slot 1.
        assert!(!map.set_from_display_orders(&[2, 0, 0]));
        assert_eq!(map.index_to_order(), &[2, 0, 1]);
        assert_eq!(map.order_to_index(), &[1, 2, 0]);
        assert!(map.is_consistent());

        // Out-of-range and negative entries preserved slots kept.
        assert!(!map.set_from_display_orders(&[99, -3, 1]));
        assert_eq!(map.index_to_order(), &[0, 2, 1]);
        assert_eq!(map.order_to_index(), &[0, 2, 1]);
        assert!(map.is_consistent());

        // Valid permutation returns true untouched.
        assert!(map.set_from_display_orders(&[2, 0, 1]));
        assert_eq!(map.order_to_index(), &[1, 2, 0]);
        assert!(map.is_consistent());
    }

    #[test]
    fn set_from_order_to_index_and_repair() {
        let mut map = ColumnOrderMap::new(0);
        assert!(map.set_from_order_to_index(&[3, 1, 0, 2]));
        assert_eq!(map.index_to_order(), &[2, 1, 3, 0]);
        assert!(map.is_consistent());

        assert!(!map.set_from_order_to_index(&[1, 1, -5, 10]));
        assert!(map.is_consistent());
        assert!(is_valid_permutation(map.order_to_index()));
    }

    #[test]
    fn reorder_right_and_left_permutations() {
        // Start: [A=0, B=1, C=2, D=3]
        let mut map = ColumnOrderMap::identity(4);

        // Move B (order 1) right to order 3 -> [A, C, D, B]
        assert!(map.move_order(1, 3));
        assert_eq!(map.order_to_index(), &[0, 2, 3, 1]);
        assert_eq!(map.index_to_order(), &[0, 3, 1, 2]);
        assert!(map.is_consistent());

        // Move B (now order 3) left to order 0 -> [B, A, C, D]
        assert!(map.move_column(1, 0));
        assert_eq!(map.order_to_index(), &[1, 0, 2, 3]);
        assert_eq!(map.index_to_order(), &[1, 0, 2, 3]);
        assert!(map.is_consistent());

        // No-op moves return false.
        assert!(!map.move_order(2, 2));
        assert!(!map.move_order(0, 9));
        assert!(!map.move_column(9, 0));
    }

    #[test]
    fn swap_and_step_helpers() {
        let mut map = ColumnOrderMap::identity(3);
        assert!(map.swap_columns(0, 2));
        assert_eq!(map.order_to_index(), &[2, 1, 0]);
        assert!(map.is_consistent());

        assert!(!map.step_column(2, ReorderDirection::Left));
        assert!(map.step_column(2, ReorderDirection::Right));
        assert_eq!(map.order_to_index(), &[1, 2, 0]);
        assert!(map.is_consistent());
        assert!(!map.step_column(0, ReorderDirection::Right));
    }

    #[test]
    fn compose_and_invert_permutations() {
        let p = [2_i16, 0, 3, 1];
        let mut inv = [0_i16; 4];
        let mut id = [0_i16; 4];
        assert!(invert_permutation(&p, &mut inv));
        assert_eq!(inv, [1, 3, 0, 2]);
        assert!(compose_permutations(&p, &inv, &mut id));
        assert_eq!(id, [0, 1, 2, 3]);

        // Duplicate invalidates inversion.
        assert!(!invert_permutation(&[0, 0, 1, 2], &mut inv));
    }

    #[test]
    fn gather_by_display_order_reuses_buffer() {
        let mut map = ColumnOrderMap::identity(4);
        map.move_order(0, 2); // [1, 2, 0, 3]
        let names = ["A", "B", "C", "D"];
        let mut out = Vec::with_capacity(8);
        map.gather_by_display_order(&names, &mut out);
        assert_eq!(out, vec!["B", "C", "A", "D"]);
        assert_eq!(out.capacity(), 8);
    }

    #[test]
    fn compute_target_order_crosses_midpoints() {
        // Columns at [0,100), [100,200), [200,300), [300,400); centers at 50, 150, 250, 350.
        let cols = make_cols(&[100.0, 100.0, 100.0, 100.0]);
        let map = ColumnOrderMap::identity(4);
        let flags = TableFlags::REORDERABLE;

        // Dragging col 1 (B):
        // Left of A's center (50) -> target 0, gap 0, Left.
        let t_left = compute_reorder_target_order(flags, &cols, map.order_to_index(), 1, 40.0, 0);
        assert_eq!(
            t_left,
            Some(ReorderTarget {
                target_order: 0,
                insert_before_order: 0,
                dir: ReorderDirection::Left,
            })
        );

        // Between A.center (50) and C.center (250) -> None (no-op).
        assert_eq!(
            compute_reorder_target_order(flags, &cols, map.order_to_index(), 1, 120.0, 0),
            None
        );

        // Right of C.center (250), left of D.center (350) -> target 2, gap 3, Right.
        let t_mid = compute_reorder_target_order(flags, &cols, map.order_to_index(), 1, 260.0, 0);
        assert_eq!(
            t_mid,
            Some(ReorderTarget {
                target_order: 2,
                insert_before_order: 3,
                dir: ReorderDirection::Right,
            })
        );

        // Right of D.center (350) -> target 3, gap 4, Right.
        let t_end = compute_reorder_target_order(flags, &cols, map.order_to_index(), 1, 380.0, 0);
        assert_eq!(
            t_end,
            Some(ReorderTarget {
                target_order: 3,
                insert_before_order: 4,
                dir: ReorderDirection::Right,
            })
        );

        // Without REORDERABLE flag -> None.
        assert_eq!(
            compute_reorder_target_order(
                TableFlags::NONE,
                &cols,
                map.order_to_index(),
                1,
                380.0,
                0
            ),
            None
        );
    }

    #[test]
    fn no_reorder_and_freeze_boundary_respected() {
        let mut cols = make_cols(&[100.0, 100.0, 100.0, 100.0]);
        cols[0].flags.insert(TableColumnFlags::NO_REORDER);
        let map = ColumnOrderMap::identity(4);
        let flags = TableFlags::REORDERABLE;

        // Dragging col 1 left cannot pass NO_REORDER col 0.
        assert_eq!(
            compute_reorder_target_order(flags, &cols, map.order_to_index(), 1, 10.0, 0),
            None
        );
        // Col 0 itself cannot be dragged right.
        assert_eq!(
            compute_reorder_target_order(flags, &cols, map.order_to_index(), 0, 350.0, 0),
            None
        );

        // Frozen boundary at freeze_cols_count = 2 blocks col 2 from moving into 0..2.
        cols[0].flags.remove(TableColumnFlags::NO_REORDER);
        assert_eq!(
            compute_reorder_target_order(flags, &cols, map.order_to_index(), 2, 10.0, 2),
            None
        );
        // Col 2 can still move right to col 3 (both unfrozen).
        assert_eq!(
            compute_reorder_target_order(flags, &cols, map.order_to_index(), 2, 380.0, 2),
            Some(ReorderTarget {
                target_order: 3,
                insert_before_order: 4,
                dir: ReorderDirection::Right,
            })
        );
        // Col 0 can swap with col 1 inside the frozen region.
        assert_eq!(
            compute_reorder_target_order(flags, &cols, map.order_to_index(), 0, 180.0, 2),
            Some(ReorderTarget {
                target_order: 1,
                insert_before_order: 2,
                dir: ReorderDirection::Right,
            })
        );
    }

    #[test]
    fn disabled_columns_skipped_in_target_and_indicator() {
        let mut cols = make_cols(&[100.0, 0.0, 100.0]);
        cols[1].is_enabled = false;
        cols[1].is_visible = false;
        cols[2].min_x = 100.0;
        cols[2].max_x = 200.0;
        let map = ColumnOrderMap::identity(3);

        // Dragging col 0 past col 2's center (150) skips disabled col 1.
        let target =
            compute_reorder_target_order(TableFlags::REORDERABLE, &cols, map.order_to_index(), 0, 180.0, 0)
                .unwrap();
        assert_eq!(target.target_order, 2);
        assert_eq!(target.insert_before_order, 3);

        // Drop indicator at gap 1 sits at boundary between col 0 (max 100) and col 2 (min 100).
        let x_mid = compute_drop_indicator_x(&cols, map.order_to_index(), 1);
        assert_eq!(x_mid, Some(100.0));
        // Drop indicator at gap 3 sits at col 2's right edge (200).
        let x_end = compute_drop_indicator_x(&cols, map.order_to_index(), 3);
        assert_eq!(x_end, Some(200.0));
    }

    #[test]
    fn drop_indicator_clamps_to_clip_rect_with_thickness() {
        let cols = make_cols(&[100.0, 100.0]);
        let map = ColumnOrderMap::identity(2);
        let target = ReorderTarget {
            target_order: 0,
            insert_before_order: 0,
            dir: ReorderDirection::Left,
        };
        let clip = Rect::from_coords(0.0, 10.0, 200.0, 90.0);
        let ind = compute_drop_indicator_ex(
            &cols,
            map.order_to_index(),
            target,
            0.0,
            120.0,
            Some(clip),
            4.0,
        )
        .unwrap();
        assert_eq!(ind.x, 2.0); // inset by thickness * 0.5
        assert_eq!(ind.y1, 10.0);
        assert_eq!(ind.y2, 90.0);

        // Completely outside clip rect returns None.
        let miss = compute_drop_indicator_ex(
            &cols,
            map.order_to_index(),
            target,
            100.0,
            150.0,
            Some(clip),
            2.0,
        );
        assert_eq!(miss, None);
    }

    #[test]
    fn drag_ghost_rect_clamps_within_table() {
        let cols = make_cols(&[80.0, 100.0]);
        let bounds = Rect::from_coords(0.0, 0.0, 180.0, 30.0);
        let ghost_left = compute_drag_ghost_rect(&cols[1], -50.0, 20.0, 0.0, 24.0, Some(bounds));
        assert_eq!(ghost_left, Rect::from_coords(0.0, 0.0, 100.0, 24.0));

        let ghost_right = compute_drag_ghost_rect(&cols[1], 300.0, 20.0, 0.0, 24.0, Some(bounds));
        assert_eq!(ghost_right, Rect::from_coords(80.0, 0.0, 180.0, 24.0));
    }

    #[test]
    fn draw_drop_indicator_emits_geometry() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let ind = ReorderDropIndicator {
            x: 100.0,
            y1: 20.0,
            y2: 120.0,
            target_order: 1,
            insert_before_order: 1,
            dir: ReorderDirection::Left,
        };
        draw_drop_indicator_ex(&mut dl, &ind, 0xFFFF_FF00, 2.0, 4.0);
        assert!(!dl.vtx_buffer.is_empty());
        assert!(!dl.idx_buffer.is_empty());
    }

    #[test]
    fn state_machine_hold_drag_release_commits() {
        let cols = make_cols(&[100.0, 100.0, 100.0]);
        let mut map = ColumnOrderMap::identity(3);
        let mut state = TableReorderState::new();
        let flags = TableFlags::REORDERABLE;

        // Press header 0 at x=50.
        state.begin_hold(0, 50.0, 0.0);
        assert!(state.is_active());
        assert!(!state.is_dragging());

        // Small jitter below threshold stays non-dragging.
        let u1 = state.update_and_apply(flags, &cols, &mut map, 52.0, true, 0.0, 100.0, None);
        assert!(u1.active);
        assert!(!u1.dragging);
        assert_eq!(u1.drop_indicator, None);

        // Drag past col 2's center (250) -> shows drop indicator at x=300.
        let u2 = state.update_and_apply(flags, &cols, &mut map, 270.0, true, 0.0, 100.0, None);
        assert!(u2.active);
        assert!(u2.dragging);
        assert_eq!(u2.target.unwrap().target_order, 2);
        assert_eq!(u2.drop_indicator.unwrap().x, 300.0);
        assert_eq!(u2.committed_move, None);

        // Release commits col 0 -> order 2: [1, 2, 0].
        let u3 = state.update_and_apply(flags, &cols, &mut map, 270.0, false, 0.0, 100.0, None);
        assert!(!u3.active);
        assert_eq!(u3.committed_move, Some((0, 2)));
        assert_eq!(map.order_to_index(), &[1, 2, 0]);
        assert!(map.is_consistent());
        assert!(!state.is_active());
    }

    #[test]
    fn state_machine_live_swap_mode() {
        let cols = make_cols(&[100.0, 100.0, 100.0]);
        let mut map = ColumnOrderMap::identity(3);
        let mut state = TableReorderState::new();
        let flags = TableFlags::REORDERABLE;

        state.begin_hold(0, 50.0, 0.0);
        assert_eq!(state.update_live_swap(flags, &cols, &mut map, 160.0, true), Some((0, 1)));
        assert_eq!(map.order_to_index(), &[1, 0, 2]);
        assert!(map.is_consistent());
    }
}
