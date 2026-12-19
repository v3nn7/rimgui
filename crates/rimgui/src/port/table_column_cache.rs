// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui `ImGuiTableInstanceData` and table column cache port.
//!
//! Provides a pure, zero-external-dependency, allocation-light column cache
//! modeled 1:1 after Dear ImGui's `imgui_internal.h` / `imgui_tables.cpp`:
//!
//! - [`ColumnBitmask256`]: fixed-width 256-bit mask (`[u64; 4]`) replacing
//!   Dear ImGui's `ImBitArray` / `ImU64` column masks with `const fn` bitwise
//!   operations and hardware-accelerated `trailing_zeros` / `leading_zeros`
//!   iteration.
//! - [`DisplayOrderMap`]: validated bijective mapping between declaration index
//!   and visual display order (`DisplayOrderToIndex` / `IndexToDisplayOrder`),
//!   including Dear ImGui's `TableFixDisplayOrder` repair pass and slice
//!   remapping helpers.
//! - Pinning & reordering validation ([`PinSide`], [`ReorderConstraintConfig`],
//!   [`validate_reorder`], [`clamp_reorder_target`], [`legal_reorder_span`],
//!   [`can_pin_column`], [`apply_pin_column`], [`repair_pin_order`]).
//! - [`TableInstanceData`] & [`TableInstanceCache`]: 1:1 port of
//!   `ImGuiTableInstanceData` for per-instance outer/header/frozen heights and
//!   two-frame hover tracking (`HoveredRowLast` / `HoveredRowNext`).
//! - [`TableColumnCache`]: combined hot-path cache holding synchronized
//!   by-index and by-display-order bitmasks, boundary indices (`LeftMost*` /
//!   `RightMost*`), sorted rank order, horizontal clip visibility updates, and
//!   zero-allocation iterators.
//!
//! ## Safety and Column Bounds
//!
//! This module contains zero `unsafe` code, zero global mutable state, and
//! zero `Rc<RefCell<_>>`. [`ColumnBitmask256`] tracks column indices
//! `0..MAX_TABLE_COLUMNS` (`256`). Queries for indices `>= 256` safely return
//! `false` / no-op without panicking.

use core::fmt;
use core::iter::FusedIterator;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::tables::{SortDirection, TableColumn, TableColumnFlags, TableFlags};
use crate::types::Id;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Maximum number of columns represented inside a [`ColumnBitmask256`].
pub const MAX_TABLE_COLUMNS: usize = 256;

/// Number of `u64` words backing [`ColumnBitmask256`].
const BITMASK_WORDS: usize = 4;

/// Number of bits per backing word in [`ColumnBitmask256`].
const WORD_BITS: usize = 64;

/// Sentinel value representing an invalid or absent column index.
pub const INVALID_COLUMN_INDEX: i16 = -1;

/// Sentinel value representing an invalid or absent display order slot.
pub const INVALID_ORDER_INDEX: i16 = -1;

/// Sentinel value representing no hovered row (`ImGuiTableInstanceData::HoveredRow*`).
pub const DEFAULT_HOVERED_ROW: i32 = -1;

/// Sentinel value representing no hovered column.
pub const DEFAULT_HOVERED_COLUMN: i16 = -1;

/// Default epsilon for detecting outer height changes on [`TableInstanceData`].
pub const DEFAULT_HEIGHT_CHANGE_EPSILON: f32 = 0.01;

// ---------------------------------------------------------------------------
// Numeric helper
// ---------------------------------------------------------------------------

#[inline]
fn sanitize_non_negative(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

// ---------------------------------------------------------------------------
// Errors & Pinning Side
// ---------------------------------------------------------------------------

/// Structural consistency errors reported by [`DisplayOrderMap`],
/// [`validate_pin_layout`], and [`TableColumnCache::validate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColumnCacheError {
    /// Length of an input slice did not match the expected column count.
    LengthMismatch { expected: usize, actual: usize },
    /// A column count exceeds `i16::MAX` and cannot be represented in `i16` tables.
    TooManyColumns { count: usize, max: usize },
    /// A display order or column index fell outside `0..columns_count`.
    IndexOutOfRange {
        slot: usize,
        value: i16,
        columns_count: usize,
    },
    /// Two different slots mapped to the same target index/order.
    DuplicateMapping {
        value: i16,
        first_slot: usize,
        second_slot: usize,
    },
    /// `order_to_index` and `index_to_order` disagree at `slot`.
    InverseMismatch {
        order: usize,
        index: usize,
        roundtrip_order: i16,
    },
    /// A column was marked pinned to both left and right simultaneously.
    ConflictingPinSides { column_index: usize },
    /// Left-pinned and right-pinned counts exceed `columns_count`.
    PinOverflow {
        left_count: usize,
        right_count: usize,
        columns_count: usize,
    },
    /// A pinned column sits outside its contiguous edge zone.
    PinOrderViolation {
        column_index: usize,
        display_order: usize,
        side: PinSide,
    },
    /// `freeze_cols_count` exceeds `columns_count`.
    FreezeCountOutOfRange {
        freeze_cols_count: usize,
        columns_count: usize,
    },
    /// Cached `*_by_order` mask does not match `*_by_index` mapped through `display_order`.
    MaskSyncMismatch {
        mask_name: &'static str,
        column_index: usize,
        display_order: usize,
    },
    /// A column is marked visible while not enabled (`visible ⊆ enabled` invariant).
    VisibleWithoutEnabled { column_index: usize },
    /// Cached boundary index (`left_most_*` / `right_most_*`) disagrees with mask state.
    BoundaryMismatch {
        field: &'static str,
        expected: i16,
        actual: i16,
    },
    /// Cached flat slice (`enabled_columns_in_order`, etc.) disagrees with masks.
    CachedListMismatch { list_name: &'static str },
    /// Cached `sorted_columns_by_rank` disagrees with `sorted_mask_by_index`.
    SortedRankMismatch { column_index: usize },
}

impl fmt::Display for ColumnCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { expected, actual } => {
                write!(f, "length mismatch: expected {expected}, got {actual}")
            }
            Self::TooManyColumns { count, max } => {
                write!(f, "column count {count} exceeds maximum {max}")
            }
            Self::IndexOutOfRange {
                slot,
                value,
                columns_count,
            } => write!(
                f,
                "slot {slot} maps to out-of-range value {value} (columns={columns_count})"
            ),
            Self::DuplicateMapping {
                value,
                first_slot,
                second_slot,
            } => write!(
                f,
                "duplicate mapping to {value} at slots {first_slot} and {second_slot}"
            ),
            Self::InverseMismatch {
                order,
                index,
                roundtrip_order,
            } => write!(
                f,
                "inverse mismatch: order {order} -> index {index} -> order {roundtrip_order}"
            ),
            Self::ConflictingPinSides { column_index } => {
                write!(f, "column {column_index} is pinned to both left and right")
            }
            Self::PinOverflow {
                left_count,
                right_count,
                columns_count,
            } => write!(
                f,
                "pinned counts ({left_count} left + {right_count} right) exceed {columns_count}"
            ),
            Self::PinOrderViolation {
                column_index,
                display_order,
                side,
            } => write!(
                f,
                "column {column_index} at order {display_order} violates {side:?} pin zone"
            ),
            Self::FreezeCountOutOfRange {
                freeze_cols_count,
                columns_count,
            } => write!(
                f,
                "freeze_cols_count {freeze_cols_count} exceeds columns_count {columns_count}"
            ),
            Self::MaskSyncMismatch {
                mask_name,
                column_index,
                display_order,
            } => write!(
                f,
                "mask '{mask_name}' desynced at column {column_index} / order {display_order}"
            ),
            Self::VisibleWithoutEnabled { column_index } => {
                write!(f, "column {column_index} is visible while disabled")
            }
            Self::BoundaryMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "boundary '{field}' mismatch: expected {expected}, got {actual}"
            ),
            Self::CachedListMismatch { list_name } => {
                write!(f, "cached list '{list_name}' does not match masks")
            }
            Self::SortedRankMismatch { column_index } => {
                write!(f, "sorted rank list mismatch for column {column_index}")
            }
        }
    }
}

/// Edge to which a column may be pinned.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PinSide {
    /// Column floats in the middle unpinned zone.
    #[default]
    None = 0,
    /// Column is pinned to the leading (left) edge of display order.
    Left = 1,
    /// Column is pinned to the trailing (right) edge of display order.
    Right = 2,
}

impl PinSide {
    /// Returns `true` if the column is pinned to either edge.
    #[inline]
    pub const fn is_pinned(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Reason a reorder or pin request was rejected by validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReorderValidationError {
    /// The table does not have `TableFlags::REORDERABLE` enabled.
    TableNotReorderable,
    /// Source declaration index is outside `0..columns_count`.
    SourceOutOfRange {
        column_index: usize,
        columns_count: usize,
    },
    /// Target display order is outside `0..columns_count`.
    TargetOutOfRange {
        target_order: usize,
        columns_count: usize,
    },
    /// Source column already occupies `target_order`.
    NoOpSameOrder { order: usize },
    /// Source column carries `NO_REORDER`.
    ColumnNoReorder { column_index: usize },
    /// Moving to `target_order` would cross a `NO_REORDER` barrier column.
    CrossesNoReorderBarrier {
        barrier_column_index: usize,
        barrier_order: usize,
    },
    /// Moving to `target_order` would cross the frozen column boundary.
    CrossesFreezeBoundary {
        from_order: usize,
        to_order: usize,
        freeze_cols_count: usize,
    },
    /// Moving to `target_order` would leave or enter a pinned edge zone.
    CrossesPinBoundary {
        column_index: usize,
        from_side: PinSide,
        to_side: PinSide,
    },
    /// Target slot belongs to a disabled/hidden column while strict checking is enabled.
    TargetDisabledOrHidden {
        target_order: usize,
        column_index: usize,
    },
    /// The column cannot be pinned because it violates an immutability or zone limit.
    CannotPinColumn {
        column_index: usize,
        side: PinSide,
    },
}

impl fmt::Display for ReorderValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TableNotReorderable => write!(f, "table is not reorderable"),
            Self::SourceOutOfRange {
                column_index,
                columns_count,
            } => write!(
                f,
                "source column {column_index} out of range (columns={columns_count})"
            ),
            Self::TargetOutOfRange {
                target_order,
                columns_count,
            } => write!(
                f,
                "target order {target_order} out of range (columns={columns_count})"
            ),
            Self::NoOpSameOrder { order } => {
                write!(f, "column is already at display order {order}")
            }
            Self::ColumnNoReorder { column_index } => {
                write!(f, "column {column_index} has NO_REORDER set")
            }
            Self::CrossesNoReorderBarrier {
                barrier_column_index,
                barrier_order,
            } => write!(
                f,
                "move crosses NO_REORDER barrier column {barrier_column_index} at order {barrier_order}"
            ),
            Self::CrossesFreezeBoundary {
                from_order,
                to_order,
                freeze_cols_count,
            } => write!(
                f,
                "move from order {from_order} to {to_order} crosses freeze boundary ({freeze_cols_count})"
            ),
            Self::CrossesPinBoundary {
                column_index,
                from_side,
                to_side,
            } => write!(
                f,
                "move for column {column_index} crosses pin zone ({from_side:?} -> {to_side:?})"
            ),
            Self::TargetDisabledOrHidden {
                target_order,
                column_index,
            } => write!(
                f,
                "target order {target_order} (column {column_index}) is disabled or hidden"
            ),
            Self::CannotPinColumn { column_index, side } => {
                write!(f, "column {column_index} cannot be pinned to {side:?}")
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ColumnBitmask256
// ---------------------------------------------------------------------------

/// Fixed-width 256-bit column bitset backed by `[u64; 4]`.
///
/// Mirrors Dear ImGui's `ImBitArray<N>` and `ImU64` column masks without heap
/// allocation. Bit `i` lives in word `i / 64` at bit offset `i % 64`.
///
/// All index-taking methods gracefully ignore or return `false` for indices
/// `>= MAX_TABLE_COLUMNS` (`256`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ColumnBitmask256 {
    words: [u64; BITMASK_WORDS],
}

impl ColumnBitmask256 {
    /// Bitmask with all 256 bits cleared.
    pub const EMPTY: Self = Self { words: [0; 4] };

    /// Bitmask with all 256 bits set.
    pub const ALL: Self = Self {
        words: [u64::MAX; 4],
    };

    /// Creates an empty bitmask (all bits cleared).
    #[inline]
    pub const fn new() -> Self {
        Self::EMPTY
    }

    /// Creates an empty bitmask (alias for [`Self::new`]).
    #[inline]
    pub const fn empty() -> Self {
        Self::EMPTY
    }

    /// Wraps raw `[u64; 4]` words directly (little-endian word order).
    #[inline]
    pub const fn from_words(words: [u64; BITMASK_WORDS]) -> Self {
        Self { words }
    }

    /// Returns the underlying `[u64; 4]` words.
    #[inline]
    pub const fn to_words(self) -> [u64; BITMASK_WORDS] {
        self.words
    }

    /// Creates a bitmask from the low 64 bits (fast path for tables with `<= 64` columns).
    #[inline]
    pub const fn from_u64_low(bits: u64) -> Self {
        Self {
            words: [bits, 0, 0, 0],
        }
    }

    /// Extracts the low 64 bits (columns `0..64`).
    #[inline]
    pub const fn to_u64_low(self) -> u64 {
        self.words[0]
    }

    /// Returns a bitmask with bits `0..count.min(256)` set and all higher bits cleared.
    #[inline]
    pub const fn all_set_up_to(count: usize) -> Self {
        if count == 0 {
            return Self::EMPTY;
        }
        if count >= MAX_TABLE_COLUMNS {
            return Self::ALL;
        }
        let mut words = [0u64; BITMASK_WORDS];
        let mut w = 0usize;
        while w < BITMASK_WORDS {
            let base = w * WORD_BITS;
            if count >= base + WORD_BITS {
                words[w] = u64::MAX;
            } else if count > base {
                let rem = count - base;
                words[w] = (1u64 << rem) - 1;
            }
            w += 1;
        }
        Self { words }
    }

    /// Builds a bitmask with every index in `indices` set (out-of-range indices are ignored).
    #[inline]
    pub fn from_indices(indices: &[usize]) -> Self {
        let mut mask = Self::EMPTY;
        for &idx in indices {
            mask.set(idx);
        }
        mask
    }

    /// Returns the fixed bit capacity (`256`).
    #[inline]
    pub const fn len(&self) -> usize {
        MAX_TABLE_COLUMNS
    }

    /// Returns `true` when every bit is cleared.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        (self.words[0] | self.words[1] | self.words[2] | self.words[3]) == 0
    }

    /// Returns `true` when at least one bit is set.
    #[inline]
    pub const fn any(&self) -> bool {
        !self.is_empty()
    }

    /// Counts the number of set bits (`0..=256`).
    #[inline]
    pub const fn count_ones(&self) -> usize {
        (self.words[0].count_ones()
            + self.words[1].count_ones()
            + self.words[2].count_ones()
            + self.words[3].count_ones()) as usize
    }

    /// Counts the number of cleared bits (`0..=256`).
    #[inline]
    pub const fn count_zeros(&self) -> usize {
        MAX_TABLE_COLUMNS - self.count_ones()
    }

    /// Counts set bits within `0..count.min(256)`.
    #[inline]
    pub const fn count_ones_up_to(&self, count: usize) -> usize {
        self.masked_to(count).count_ones()
    }

    /// Tests whether bit `idx` is set. Returns `false` if `idx >= 256`.
    #[inline]
    pub const fn get(&self, idx: usize) -> bool {
        if idx >= MAX_TABLE_COLUMNS {
            return false;
        }
        let w = idx / WORD_BITS;
        let b = idx % WORD_BITS;
        ((self.words[w] >> b) & 1) != 0
    }

    /// Alias for [`Self::get`], matching Dear ImGui's `TestBit`.
    #[inline]
    pub const fn test(&self, idx: usize) -> bool {
        self.get(idx)
    }

    /// Sets bit `idx`. No-op if `idx >= 256`.
    #[inline]
    pub fn set(&mut self, idx: usize) {
        if idx < MAX_TABLE_COLUMNS {
            self.words[idx / WORD_BITS] |= 1u64 << (idx % WORD_BITS);
        }
    }

    /// Clears bit `idx`. No-op if `idx >= 256`.
    #[inline]
    pub fn clear(&mut self, idx: usize) {
        if idx < MAX_TABLE_COLUMNS {
            self.words[idx / WORD_BITS] &= !(1u64 << (idx % WORD_BITS));
        }
    }

    /// Sets or clears bit `idx` according to `value`. No-op if `idx >= 256`.
    #[inline]
    pub fn set_value(&mut self, idx: usize, value: bool) {
        if value {
            self.set(idx);
        } else {
            self.clear(idx);
        }
    }

    /// Flips bit `idx`. No-op if `idx >= 256`.
    #[inline]
    pub fn toggle(&mut self, idx: usize) {
        if idx < MAX_TABLE_COLUMNS {
            self.words[idx / WORD_BITS] ^= 1u64 << (idx % WORD_BITS);
        }
    }

    /// Clears all 256 bits.
    #[inline]
    pub fn clear_all(&mut self) {
        self.words = [0; BITMASK_WORDS];
    }

    /// Sets every bit in the half-open range `start..end` (clamped to `0..=256`).
    #[inline]
    pub fn fill_range(&mut self, start: usize, end: usize) {
        let clamped_end = if end > MAX_TABLE_COLUMNS {
            MAX_TABLE_COLUMNS
        } else {
            end
        };
        if start >= clamped_end {
            return;
        }
        let range_mask = Self::all_set_up_to(clamped_end).and_not(Self::all_set_up_to(start));
        *self = self.or(range_mask);
    }

    /// Clears every bit in the half-open range `start..end` (clamped to `0..=256`).
    #[inline]
    pub fn clear_range(&mut self, start: usize, end: usize) {
        let clamped_end = if end > MAX_TABLE_COLUMNS {
            MAX_TABLE_COLUMNS
        } else {
            end
        };
        if start >= clamped_end {
            return;
        }
        let range_mask = Self::all_set_up_to(clamped_end).and_not(Self::all_set_up_to(start));
        *self = self.and_not(range_mask);
    }

    /// Swaps the values of bits `a` and `b`. No-op if either index is `>= 256`.
    #[inline]
    pub fn swap_bits(&mut self, a: usize, b: usize) {
        if a >= MAX_TABLE_COLUMNS || b >= MAX_TABLE_COLUMNS || a == b {
            return;
        }
        let va = self.get(a);
        let vb = self.get(b);
        if va != vb {
            self.set_value(a, vb);
            self.set_value(b, va);
        }
    }

    /// Returns the index of the lowest set bit, if any.
    #[inline]
    pub const fn first_set(&self) -> Option<usize> {
        let mut w = 0usize;
        while w < BITMASK_WORDS {
            let word = self.words[w];
            if word != 0 {
                return Some(w * WORD_BITS + word.trailing_zeros() as usize);
            }
            w += 1;
        }
        None
    }

    /// Returns the index of the highest set bit, if any.
    #[inline]
    pub const fn last_set(&self) -> Option<usize> {
        let mut w = BITMASK_WORDS;
        while w > 0 {
            w -= 1;
            let word = self.words[w];
            if word != 0 {
                return Some(w * WORD_BITS + (63 - word.leading_zeros() as usize));
            }
        }
        None
    }

    /// Returns the lowest set bit strictly greater than `idx`, if any.
    #[inline]
    pub const fn next_set_after(&self, idx: usize) -> Option<usize> {
        let start = idx.saturating_add(1);
        if start >= MAX_TABLE_COLUMNS {
            return None;
        }
        let mut w = start / WORD_BITS;
        let bit = start % WORD_BITS;
        let first_word = self.words[w] & (u64::MAX << bit);
        if first_word != 0 {
            return Some(w * WORD_BITS + first_word.trailing_zeros() as usize);
        }
        w += 1;
        while w < BITMASK_WORDS {
            let word = self.words[w];
            if word != 0 {
                return Some(w * WORD_BITS + word.trailing_zeros() as usize);
            }
            w += 1;
        }
        None
    }

    /// Returns the highest set bit strictly less than `idx`, if any.
    #[inline]
    pub const fn prev_set_before(&self, idx: usize) -> Option<usize> {
        if idx == 0 {
            return None;
        }
        let last = if idx > MAX_TABLE_COLUMNS {
            MAX_TABLE_COLUMNS - 1
        } else {
            idx - 1
        };
        let mut w = last / WORD_BITS;
        let bit = last % WORD_BITS;
        let mask = if bit == 63 {
            u64::MAX
        } else {
            (1u64 << (bit + 1)) - 1
        };
        let first_word = self.words[w] & mask;
        if first_word != 0 {
            return Some(w * WORD_BITS + (63 - first_word.leading_zeros() as usize));
        }
        while w > 0 {
            w -= 1;
            let word = self.words[w];
            if word != 0 {
                return Some(w * WORD_BITS + (63 - word.leading_zeros() as usize));
            }
        }
        None
    }

    /// Bitwise AND (`self & other`).
    #[inline]
    pub const fn and(self, other: Self) -> Self {
        Self {
            words: [
                self.words[0] & other.words[0],
                self.words[1] & other.words[1],
                self.words[2] & other.words[2],
                self.words[3] & other.words[3],
            ],
        }
    }

    /// Bitwise OR (`self | other`).
    #[inline]
    pub const fn or(self, other: Self) -> Self {
        Self {
            words: [
                self.words[0] | other.words[0],
                self.words[1] | other.words[1],
                self.words[2] | other.words[2],
                self.words[3] | other.words[3],
            ],
        }
    }

    /// Bitwise XOR (`self ^ other`).
    #[inline]
    pub const fn xor(self, other: Self) -> Self {
        Self {
            words: [
                self.words[0] ^ other.words[0],
                self.words[1] ^ other.words[1],
                self.words[2] ^ other.words[2],
                self.words[3] ^ other.words[3],
            ],
        }
    }

    /// Bitwise difference (`self & !other`).
    #[inline]
    pub const fn and_not(self, other: Self) -> Self {
        Self {
            words: [
                self.words[0] & !other.words[0],
                self.words[1] & !other.words[1],
                self.words[2] & !other.words[2],
                self.words[3] & !other.words[3],
            ],
        }
    }

    /// Bitwise complement (`!self`).
    #[inline]
    pub const fn not(self) -> Self {
        Self {
            words: [
                !self.words[0],
                !self.words[1],
                !self.words[2],
                !self.words[3],
            ],
        }
    }

    /// Returns `self` with all bits at or above `count` cleared.
    #[inline]
    pub const fn masked_to(self, count: usize) -> Self {
        self.and(Self::all_set_up_to(count))
    }

    /// Returns `true` if every bit set in `self` is also set in `other`.
    #[inline]
    pub const fn is_subset_of(&self, other: &Self) -> bool {
        self.and_not(*other).is_empty()
    }

    /// Returns `true` if `self` and `other` share no set bits.
    #[inline]
    pub const fn is_disjoint(&self, other: &Self) -> bool {
        self.and(*other).is_empty()
    }

    /// Returns `true` if `self` and `other` share at least one set bit.
    #[inline]
    pub const fn intersects(&self, other: &Self) -> bool {
        !self.is_disjoint(other)
    }

    /// Iterates set bit indices in ascending order (also supports `.rev()`).
    #[inline]
    pub const fn iter_ones(&self) -> ColumnBitIter {
        ColumnBitIter { words: self.words }
    }

    /// Iterates set bit indices in descending order.
    #[inline]
    pub fn iter_ones_rev(&self) -> core::iter::Rev<ColumnBitIter> {
        self.iter_ones().rev()
    }

    /// Iterates cleared bit indices in `0..count.min(256)` in ascending order.
    #[inline]
    pub const fn iter_zeros_up_to(&self, count: usize) -> ColumnZeroBitIter {
        let inverted = self.not().masked_to(count);
        ColumnZeroBitIter {
            inner: inverted.iter_ones(),
        }
    }

    /// Replaces `out` with all set bit indices in ascending order, reusing capacity.
    pub fn write_indices(&self, out: &mut Vec<usize>) {
        out.clear();
        for idx in self.iter_ones() {
            out.push(idx);
        }
    }

    /// Returns a human-readable compact bit range debug string, e.g. `"{0,2,5}"`.
    pub fn format_indices(&self) -> String {
        let mut s = String::from("{");
        let mut first = true;
        for idx in self.iter_ones() {
            if !first {
                s.push(',');
            }
            first = false;
            let _ = core::fmt::Write::write_fmt(&mut s, format_args!("{idx}"));
        }
        s.push('}');
        s
    }
}

impl BitAnd for ColumnBitmask256 {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        self.and(rhs)
    }
}

impl BitAndAssign for ColumnBitmask256 {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        *self = self.and(rhs);
    }
}

impl BitOr for ColumnBitmask256 {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.or(rhs)
    }
}

impl BitOrAssign for ColumnBitmask256 {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        *self = self.or(rhs);
    }
}

impl BitXor for ColumnBitmask256 {
    type Output = Self;
    #[inline]
    fn bitxor(self, rhs: Self) -> Self::Output {
        self.xor(rhs)
    }
}

impl BitXorAssign for ColumnBitmask256 {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        *self = self.xor(rhs);
    }
}

impl Not for ColumnBitmask256 {
    type Output = Self;
    #[inline]
    fn not(self) -> Self::Output {
        ColumnBitmask256::not(self)
    }
}

/// Zero-allocation double-ended iterator over set bit indices of a
/// [`ColumnBitmask256`].
///
/// Consumes bits from the low end with `trailing_zeros()` on `next()` and from
/// the high end with `leading_zeros()` on `next_back()`, guaranteeing no overlap
/// or double-yielding.
#[derive(Copy, Clone, Debug)]
pub struct ColumnBitIter {
    words: [u64; BITMASK_WORDS],
}

impl Iterator for ColumnBitIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        for w in 0..BITMASK_WORDS {
            let word = self.words[w];
            if word != 0 {
                let tz = word.trailing_zeros() as usize;
                self.words[w] = word & (word - 1);
                return Some(w * WORD_BITS + tz);
            }
        }
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let count = self.len();
        (count, Some(count))
    }
}

impl DoubleEndedIterator for ColumnBitIter {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        for w in (0..BITMASK_WORDS).rev() {
            let word = self.words[w];
            if word != 0 {
                let bit = 63 - word.leading_zeros() as usize;
                self.words[w] = word & !(1u64 << bit);
                return Some(w * WORD_BITS + bit);
            }
        }
        None
    }
}

impl ExactSizeIterator for ColumnBitIter {
    #[inline]
    fn len(&self) -> usize {
        (self.words[0].count_ones()
            + self.words[1].count_ones()
            + self.words[2].count_ones()
            + self.words[3].count_ones()) as usize
    }
}

impl FusedIterator for ColumnBitIter {}

/// Zero-allocation double-ended iterator over cleared bit indices in `0..count`.
#[derive(Copy, Clone, Debug)]
pub struct ColumnZeroBitIter {
    inner: ColumnBitIter,
}

impl Iterator for ColumnZeroBitIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl DoubleEndedIterator for ColumnZeroBitIter {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back()
    }
}

impl ExactSizeIterator for ColumnZeroBitIter {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl FusedIterator for ColumnZeroBitIter {}

// ---------------------------------------------------------------------------
// ColumnMeta (lightweight snapshot for cache population)
// ---------------------------------------------------------------------------

/// Lightweight per-column metadata snapshot consumed by [`TableColumnCache::rebuild`].
///
/// Decouples the cache from mutable `Table` ownership so callers can rebuild
/// from live [`TableColumn`] slices, saved settings, or standalone tests.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColumnMeta {
    pub user_id: Id,
    pub flags: TableColumnFlags,
    /// Requested visual display order (`-1` means default to declaration index).
    pub display_order: i16,
    /// Active sort priority rank (`-1` if not sorted, `0` = primary key).
    pub sort_order: i16,
    pub sort_direction: SortDirection,
    pub is_enabled: bool,
    pub is_visible: bool,
    pub is_skip_items: bool,
    pub is_hovered: bool,
    pub pin_side: PinSide,
    pub min_x: f32,
    pub max_x: f32,
    pub width_given: f32,
}

impl Default for ColumnMeta {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ColumnMeta {
    /// Creates an enabled, visible, unpinned column metadata entry with default order.
    #[inline]
    pub const fn new() -> Self {
        Self {
            user_id: Id::INVALID,
            flags: TableColumnFlags::NONE,
            display_order: INVALID_ORDER_INDEX,
            sort_order: -1,
            sort_direction: SortDirection::None,
            is_enabled: true,
            is_visible: true,
            is_skip_items: false,
            is_hovered: false,
            pin_side: PinSide::None,
            min_x: 0.0,
            max_x: 0.0,
            width_given: 0.0,
        }
    }

    /// Creates a metadata entry initialized with `flags`.
    #[inline]
    pub const fn with_flags(flags: TableColumnFlags) -> Self {
        let mut meta = Self::new();
        meta.flags = flags;
        if flags.contains(TableColumnFlags::DISABLED) {
            meta.is_enabled = false;
            meta.is_visible = false;
        }
        meta
    }

    /// Builds a metadata snapshot from a live [`TableColumn`] and explicit display order.
    #[inline]
    pub const fn from_table_column(col: &TableColumn, display_order: i16) -> Self {
        Self {
            user_id: col.user_id,
            flags: col.flags,
            display_order,
            sort_order: col.sort_order,
            sort_direction: col.sort_direction,
            is_enabled: col.is_enabled,
            is_visible: col.is_visible,
            is_skip_items: !col.is_visible,
            is_hovered: col.is_hovered,
            pin_side: PinSide::None,
            min_x: col.min_x,
            max_x: col.max_x,
            width_given: col.width_given,
        }
    }

    /// Returns `true` when the column is actively sorted.
    #[inline]
    pub const fn is_sorted(&self) -> bool {
        self.sort_order >= 0 && !matches!(self.sort_direction, SortDirection::None)
    }

    /// Returns `true` when the column has `TableColumnFlags::DISABLED`.
    #[inline]
    pub const fn is_disabled_flag(&self) -> bool {
        self.flags.contains(TableColumnFlags::DISABLED)
    }

    /// Returns `true` when the column allows reordering.
    #[inline]
    pub const fn is_reorderable(&self) -> bool {
        !self.flags.contains(TableColumnFlags::NO_REORDER)
    }

    /// Returns `true` when the column allows hiding.
    #[inline]
    pub const fn is_hideable(&self) -> bool {
        !self.flags.contains(TableColumnFlags::NO_HIDE)
            && !self.flags.contains(TableColumnFlags::DISABLED)
    }

    /// Returns `true` when the column allows resizing.
    #[inline]
    pub const fn is_resizable(&self) -> bool {
        !self.flags.contains(TableColumnFlags::NO_RESIZE)
    }

    /// Returns `true` when the column requests stretch sizing.
    #[inline]
    pub const fn is_stretch(&self) -> bool {
        self.flags.contains(TableColumnFlags::WIDTH_STRETCH)
    }

    /// Returns the column's clamped screen-space width (`max_x - min_x`).
    #[inline]
    pub fn width(&self) -> f32 {
        sanitize_non_negative(self.max_x - self.min_x)
    }
}

// ---------------------------------------------------------------------------
// DisplayOrderMap (1:1 ImGuiTable::DisplayOrderToIndex & inverse)
// ---------------------------------------------------------------------------

/// Bidirectional validated mapping between declared column index and visual
/// display order (`DisplayOrderToIndex` and `IndexToDisplayOrder`).
///
/// Invariant when `is_valid()` is `true`:
/// - `order_to_index.len() == columns_count`
/// - `index_to_order.len() == columns_count`
/// - For every `o` in `0..columns_count`, `index_to_order[order_to_index[o]] == o`
/// - For every `i` in `0..columns_count`, `order_to_index[index_to_order[i]] == i`
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DisplayOrderMap {
    columns_count: usize,
    order_to_index: Vec<i16>,
    index_to_order: Vec<i16>,
    is_identity: bool,
    is_valid: bool,
}

impl DisplayOrderMap {
    /// Creates an empty map for a zero-column table.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            columns_count: 0,
            order_to_index: Vec::new(),
            index_to_order: Vec::new(),
            is_identity: true,
            is_valid: true,
        }
    }

    /// Creates an identity map (`0 -> 0, 1 -> 1, ..., n-1 -> n-1`).
    pub fn identity(columns_count: usize) -> Self {
        let mut map = Self::empty();
        map.rebuild_identity(columns_count);
        map
    }

    /// Resets and populates this map as identity while reusing backing buffers.
    pub fn rebuild_identity(&mut self, columns_count: usize) {
        let capped = columns_count.min(i16::MAX as usize);
        self.columns_count = capped;
        self.order_to_index.clear();
        self.index_to_order.clear();
        self.order_to_index.reserve(capped);
        self.index_to_order.reserve(capped);
        for i in 0..capped {
            let v = i as i16;
            self.order_to_index.push(v);
            self.index_to_order.push(v);
        }
        self.is_identity = true;
        self.is_valid = true;
    }

    /// Alias for [`Self::rebuild_identity`] preserving current `columns_count`.
    #[inline]
    pub fn reset_to_identity(&mut self) {
        self.rebuild_identity(self.columns_count);
    }

    /// Builds a valid map from raw per-column `display_order` values, repairing
    /// negatives, duplicates, and out-of-range values using Dear ImGui's
    /// `TableFixDisplayOrder` algorithm.
    pub fn from_display_orders(raw_orders: &[i16]) -> Self {
        let mut map = Self::empty();
        map.apply_permutation_repair(raw_orders);
        map
    }

    /// Strictly constructs a map from `index -> display_order` values without repairing.
    pub fn try_from_display_orders(orders: &[i16]) -> Result<Self, ColumnCacheError> {
        let n = orders.len();
        if n > i16::MAX as usize {
            return Err(ColumnCacheError::TooManyColumns {
                count: n,
                max: i16::MAX as usize,
            });
        }
        let mut order_to_index = vec![INVALID_COLUMN_INDEX; n];
        let mut index_to_order = vec![INVALID_ORDER_INDEX; n];
        let mut is_identity = true;

        for (col_idx, &ord) in orders.iter().enumerate() {
            if ord < 0 || ord as usize >= n {
                return Err(ColumnCacheError::IndexOutOfRange {
                    slot: col_idx,
                    value: ord,
                    columns_count: n,
                });
            }
            let ord_u = ord as usize;
            if order_to_index[ord_u] != INVALID_COLUMN_INDEX {
                return Err(ColumnCacheError::DuplicateMapping {
                    value: ord,
                    first_slot: order_to_index[ord_u] as usize,
                    second_slot: col_idx,
                });
            }
            order_to_index[ord_u] = col_idx as i16;
            index_to_order[col_idx] = ord;
            if ord_u != col_idx {
                is_identity = false;
            }
        }

        Ok(Self {
            columns_count: n,
            order_to_index,
            index_to_order,
            is_identity,
            is_valid: true,
        })
    }

    /// Strictly constructs a map from `display_order -> column_index` values.
    pub fn from_order_to_index(mapping: &[i16]) -> Result<Self, ColumnCacheError> {
        let n = mapping.len();
        if n > i16::MAX as usize {
            return Err(ColumnCacheError::TooManyColumns {
                count: n,
                max: i16::MAX as usize,
            });
        }
        let mut index_to_order = vec![INVALID_ORDER_INDEX; n];
        let mut order_to_index = vec![INVALID_COLUMN_INDEX; n];
        let mut is_identity = true;

        for (ord, &col) in mapping.iter().enumerate() {
            if col < 0 || col as usize >= n {
                return Err(ColumnCacheError::IndexOutOfRange {
                    slot: ord,
                    value: col,
                    columns_count: n,
                });
            }
            let col_u = col as usize;
            if index_to_order[col_u] != INVALID_ORDER_INDEX {
                return Err(ColumnCacheError::DuplicateMapping {
                    value: col,
                    first_slot: index_to_order[col_u] as usize,
                    second_slot: ord,
                });
            }
            order_to_index[ord] = col;
            index_to_order[col_u] = ord as i16;
            if col_u != ord {
                is_identity = false;
            }
        }

        Ok(Self {
            columns_count: n,
            order_to_index,
            index_to_order,
            is_identity,
            is_valid: true,
        })
    }

    /// Repairs arbitrary raw per-column `display_order` values into a valid
    /// bijection (matching Dear ImGui's `TableFixDisplayOrder`).
    ///
    /// Pass 1 claims each valid, unused slot `0 <= raw < n`.
    /// Pass 2 assigns remaining free slots to unassigned columns in declaration
    /// order so relative order of valid columns is preserved.
    ///
    /// Returns `true` if any repair was needed.
    pub fn apply_permutation_repair(&mut self, raw_orders: &[i16]) -> bool {
        let n = raw_orders.len().min(i16::MAX as usize);
        let mut repaired = n != raw_orders.len();

        self.columns_count = n;
        self.order_to_index.clear();
        self.order_to_index.resize(n, INVALID_COLUMN_INDEX);
        self.index_to_order.clear();
        self.index_to_order.resize(n, INVALID_ORDER_INDEX);

        // Pass 1: preserve valid unique slots.
        for (col_idx, &raw) in raw_orders.iter().take(n).enumerate() {
            if raw >= 0 && (raw as usize) < n {
                let ord = raw as usize;
                if self.order_to_index[ord] == INVALID_COLUMN_INDEX {
                    self.order_to_index[ord] = col_idx as i16;
                    self.index_to_order[col_idx] = raw;
                    continue;
                }
            }
            repaired = true;
        }

        // Pass 2: fill unassigned columns into remaining open display slots.
        if repaired {
            let mut next_free_order = 0usize;
            for col_idx in 0..n {
                if self.index_to_order[col_idx] == INVALID_ORDER_INDEX {
                    while next_free_order < n
                        && self.order_to_index[next_free_order] != INVALID_COLUMN_INDEX
                    {
                        next_free_order += 1;
                    }
                    if next_free_order < n {
                        self.order_to_index[next_free_order] = col_idx as i16;
                        self.index_to_order[col_idx] = next_free_order as i16;
                        next_free_order += 1;
                    }
                }
            }
        }

        self.recompute_identity_flag();
        self.is_valid = true;
        repaired
    }

    /// Number of columns tracked by this map.
    #[inline]
    pub const fn columns_count(&self) -> usize {
        self.columns_count
    }

    /// Returns `true` when `columns_count == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.columns_count == 0
    }

    /// Returns `true` when every column maps to itself (`order == index`).
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.is_identity
    }

    /// Returns `true` if the last mutation maintained a verified bijection.
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.is_valid
    }

    /// Maps a visual `display_order` to its declared column index.
    #[inline]
    pub fn to_column_index(&self, display_order: usize) -> Option<usize> {
        let &col = self.order_to_index.get(display_order)?;
        if col >= 0 && (col as usize) < self.columns_count {
            Some(col as usize)
        } else {
            None
        }
    }

    /// Maps a declared `column_index` to its visual display order.
    #[inline]
    pub fn to_display_order(&self, column_index: usize) -> Option<usize> {
        let &ord = self.index_to_order.get(column_index)?;
        if ord >= 0 && (ord as usize) < self.columns_count {
            Some(ord as usize)
        } else {
            None
        }
    }

    /// Returns the column index visually immediately to the right of `column_index`.
    #[inline]
    pub fn next_in_display_order(&self, column_index: usize) -> Option<usize> {
        let ord = self.to_display_order(column_index)?;
        self.to_column_index(ord.checked_add(1)?)
    }

    /// Returns the column index visually immediately to the left of `column_index`.
    #[inline]
    pub fn prev_in_display_order(&self, column_index: usize) -> Option<usize> {
        let ord = self.to_display_order(column_index)?;
        self.to_column_index(ord.checked_sub(1)?)
    }

    /// Returns the column index at display order `0`, if non-empty.
    #[inline]
    pub fn first_column_index(&self) -> Option<usize> {
        self.to_column_index(0)
    }

    /// Returns the column index at display order `columns_count - 1`, if non-empty.
    #[inline]
    pub fn last_column_index(&self) -> Option<usize> {
        self.to_column_index(self.columns_count.checked_sub(1)?)
    }

    /// Raw slice mapping `display_order -> column_index`.
    #[inline]
    pub fn order_to_index_slice(&self) -> &[i16] {
        &self.order_to_index
    }

    /// Raw slice mapping `column_index -> display_order`.
    #[inline]
    pub fn index_to_order_slice(&self) -> &[i16] {
        &self.index_to_order
    }

    /// Swaps the columns currently occupying display orders `order_a` and `order_b`.
    /// Returns `true` if a swap occurred.
    pub fn swap_by_order(&mut self, order_a: usize, order_b: usize) -> bool {
        if order_a >= self.columns_count || order_b >= self.columns_count || order_a == order_b {
            return false;
        }
        let col_a = self.order_to_index[order_a];
        let col_b = self.order_to_index[order_b];
        self.order_to_index[order_a] = col_b;
        self.order_to_index[order_b] = col_a;
        if col_a >= 0 {
            self.index_to_order[col_a as usize] = order_b as i16;
        }
        if col_b >= 0 {
            self.index_to_order[col_b as usize] = order_a as i16;
        }
        self.recompute_identity_flag();
        true
    }

    /// Swaps the visual positions of declared columns `col_a` and `col_b`.
    /// Returns `true` if a swap occurred.
    pub fn swap_by_index(&mut self, col_a: usize, col_b: usize) -> bool {
        if col_a >= self.columns_count || col_b >= self.columns_count || col_a == col_b {
            return false;
        }
        let ord_a = self.index_to_order[col_a] as usize;
        let ord_b = self.index_to_order[col_b] as usize;
        self.swap_by_order(ord_a, ord_b)
    }

    /// Moves the column currently at `from_order` to `to_order`, shifting all
    /// intermediate columns stably by one slot (Dear ImGui's `ReorderColumn`).
    /// Returns `true` if the order changed.
    pub fn move_order(&mut self, from_order: usize, to_order: usize) -> bool {
        if from_order >= self.columns_count
            || to_order >= self.columns_count
            || from_order == to_order
        {
            return false;
        }
        let moved_col = self.order_to_index[from_order];
        if from_order < to_order {
            for ord in from_order..to_order {
                let shifted = self.order_to_index[ord + 1];
                self.order_to_index[ord] = shifted;
                if shifted >= 0 {
                    self.index_to_order[shifted as usize] = ord as i16;
                }
            }
        } else {
            for ord in (to_order + 1..=from_order).rev() {
                let shifted = self.order_to_index[ord - 1];
                self.order_to_index[ord] = shifted;
                if shifted >= 0 {
                    self.index_to_order[shifted as usize] = ord as i16;
                }
            }
        }
        self.order_to_index[to_order] = moved_col;
        if moved_col >= 0 {
            self.index_to_order[moved_col as usize] = to_order as i16;
        }
        self.recompute_identity_flag();
        true
    }

    /// Moves declared column `column_index` to visual position `target_order`.
    /// Returns `true` if the order changed.
    #[inline]
    pub fn move_column_to_order(&mut self, column_index: usize, target_order: usize) -> bool {
        let Some(from_order) = self.to_display_order(column_index) else {
            return false;
        };
        self.move_order(from_order, target_order)
    }

    /// Recomputes `is_identity` after modifying internal mapping slices.
    pub fn recompute_identity_flag(&mut self) {
        let mut identity = true;
        for (ord, &col) in self.order_to_index.iter().enumerate() {
            if col as usize != ord {
                identity = false;
                break;
            }
        }
        self.is_identity = identity;
    }

    /// Verifies that both arrays form a valid bijection over `0..columns_count`.
    pub fn validate(&self) -> Result<(), ColumnCacheError> {
        let n = self.columns_count;
        if self.order_to_index.len() != n {
            return Err(ColumnCacheError::LengthMismatch {
                expected: n,
                actual: self.order_to_index.len(),
            });
        }
        if self.index_to_order.len() != n {
            return Err(ColumnCacheError::LengthMismatch {
                expected: n,
                actual: self.index_to_order.len(),
            });
        }
        let mut seen_indices = vec![false; n];
        for (ord, &col) in self.order_to_index.iter().enumerate() {
            if col < 0 || col as usize >= n {
                return Err(ColumnCacheError::IndexOutOfRange {
                    slot: ord,
                    value: col,
                    columns_count: n,
                });
            }
            let col_u = col as usize;
            if seen_indices[col_u] {
                return Err(ColumnCacheError::DuplicateMapping {
                    value: col,
                    first_slot: self.index_to_order[col_u].max(0) as usize,
                    second_slot: ord,
                });
            }
            seen_indices[col_u] = true;
            let roundtrip = self.index_to_order[col_u];
            if roundtrip as usize != ord {
                return Err(ColumnCacheError::InverseMismatch {
                    order: ord,
                    index: col_u,
                    roundtrip_order: roundtrip,
                });
            }
        }
        Ok(())
    }

    /// Iterates declared column indices in visual display order (`0..columns_count`).
    #[inline]
    pub fn iter_display_order(&self) -> DisplayOrderIter<'_> {
        DisplayOrderIter {
            slice: &self.order_to_index,
        }
    }

    /// Iterates declared column indices for display order range `start_order..end_order`.
    #[inline]
    pub fn iter_display_order_range(
        &self,
        start_order: usize,
        end_order: usize,
    ) -> DisplayOrderIter<'_> {
        let start = start_order.min(self.order_to_index.len());
        let end = end_order.min(self.order_to_index.len()).max(start);
        DisplayOrderIter {
            slice: &self.order_to_index[start..end],
        }
    }

    /// Iterates declared column indices in visual order filtered by `mask_by_index`.
    #[inline]
    pub fn iter_display_order_masked(&self, mask_by_index: &ColumnBitmask256) -> MaskedDisplayOrderIter<'_> {
        MaskedDisplayOrderIter {
            order_to_index: &self.order_to_index,
            mask_by_index: *mask_by_index,
            front: 0,
            back: self.order_to_index.len(),
        }
    }

    /// Remaps a declaration-ordered slice into display order, reusing `dst`.
    pub fn remap_slice<T: Copy>(&self, src_decl_order: &[T], dst_display_order: &mut Vec<T>) {
        dst_display_order.clear();
        let n = self.columns_count.min(src_decl_order.len());
        dst_display_order.reserve(n);
        for &col in &self.order_to_index {
            if col >= 0 && (col as usize) < src_decl_order.len() {
                dst_display_order.push(src_decl_order[col as usize]);
            }
        }
    }

    /// Remaps a display-ordered slice back into declaration order, reusing `dst`.
    pub fn unmap_slice<T: Copy + Default>(
        &self,
        src_display_order: &[T],
        dst_decl_order: &mut Vec<T>,
    ) {
        let n = self.columns_count;
        dst_decl_order.clear();
        dst_decl_order.resize(n, T::default());
        for (ord, &val) in src_display_order.iter().take(n).enumerate() {
            let col = self.order_to_index[ord];
            if col >= 0 && (col as usize) < n {
                dst_decl_order[col as usize] = val;
            }
        }
    }

    /// Compares two maps strictly by their `order_to_index` permutation.
    #[inline]
    pub fn eq_mapping(&self, other: &Self) -> bool {
        self.columns_count == other.columns_count && self.order_to_index == other.order_to_index
    }

    /// Remaps a `by_index` bitmask into its equivalent `by_order` bitmask.
    pub fn remap_mask_to_order(&self, mask_by_index: &ColumnBitmask256) -> ColumnBitmask256 {
        if self.is_identity {
            return mask_by_index.masked_to(self.columns_count);
        }
        let mut out = ColumnBitmask256::EMPTY;
        for col in mask_by_index.iter_ones() {
            if let Some(ord) = self.to_display_order(col) {
                out.set(ord);
            }
        }
        out
    }

    /// Remaps a `by_order` bitmask back into its equivalent `by_index` bitmask.
    pub fn remap_mask_to_index(&self, mask_by_order: &ColumnBitmask256) -> ColumnBitmask256 {
        if self.is_identity {
            return mask_by_order.masked_to(self.columns_count);
        }
        let mut out = ColumnBitmask256::EMPTY;
        for ord in mask_by_order.iter_ones() {
            if let Some(col) = self.to_column_index(ord) {
                out.set(col);
            }
        }
        out
    }
}

/// Zero-allocation double-ended iterator over column indices in display order.
#[derive(Copy, Clone, Debug)]
pub struct DisplayOrderIter<'a> {
    slice: &'a [i16],
}

impl Iterator for DisplayOrderIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let (&first, rest) = self.slice.split_first()?;
        self.slice = rest;
        if first >= 0 {
            Some(first as usize)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.slice.len();
        (len, Some(len))
    }
}

impl DoubleEndedIterator for DisplayOrderIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        let (&last, rest) = self.slice.split_last()?;
        self.slice = rest;
        if last >= 0 {
            Some(last as usize)
        } else {
            None
        }
    }
}

impl ExactSizeIterator for DisplayOrderIter<'_> {}
impl FusedIterator for DisplayOrderIter<'_> {}

/// Iterator yielding column indices in display order filtered by a `by_index` bitmask.
#[derive(Copy, Clone, Debug)]
pub struct MaskedDisplayOrderIter<'a> {
    order_to_index: &'a [i16],
    mask_by_index: ColumnBitmask256,
    front: usize,
    back: usize,
}

impl Iterator for MaskedDisplayOrderIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.front < self.back {
            let col = self.order_to_index[self.front];
            self.front += 1;
            if col >= 0 && self.mask_by_index.get(col as usize) {
                return Some(col as usize);
            }
        }
        None
    }
}

impl DoubleEndedIterator for MaskedDisplayOrderIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        while self.front < self.back {
            self.back -= 1;
            let col = self.order_to_index[self.back];
            if col >= 0 && self.mask_by_index.get(col as usize) {
                return Some(col as usize);
            }
        }
        None
    }
}

impl FusedIterator for MaskedDisplayOrderIter<'_> {}

/// Fast bit-scan iterator over a `by_order` bitmask, yielding declared column
/// indices directly via [`DisplayOrderMap`].
#[derive(Copy, Clone, Debug)]
pub struct MaskedOrderIndexIter<'a> {
    bits: ColumnBitIter,
    order_to_index: &'a [i16],
}

impl Iterator for MaskedOrderIndexIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while let Some(ord) = self.bits.next() {
            if let Some(&col) = self.order_to_index.get(ord) {
                if col >= 0 {
                    return Some(col as usize);
                }
            }
        }
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.bits.len()))
    }
}

impl DoubleEndedIterator for MaskedOrderIndexIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        while let Some(ord) = self.bits.next_back() {
            if let Some(&col) = self.order_to_index.get(ord) {
                if col >= 0 {
                    return Some(col as usize);
                }
            }
        }
        None
    }
}

impl FusedIterator for MaskedOrderIndexIter<'_> {}

// ---------------------------------------------------------------------------
// Pinning & Reordering Validation
// ---------------------------------------------------------------------------

/// Partition of display-order slots into left-pinned, unpinned, and right-pinned zones.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PinPartition {
    /// Number of left-pinned columns (`0..left_end`).
    pub left_end: usize,
    /// First display order belonging to the right-pinned zone (`right_start..columns_count`).
    pub right_start: usize,
    /// Total columns covered by this partition.
    pub columns_count: usize,
}

impl PinPartition {
    /// Classifies a display-order slot into its [`PinSide`] zone.
    #[inline]
    pub const fn side_of_order(&self, display_order: usize) -> PinSide {
        if display_order < self.left_end {
            PinSide::Left
        } else if display_order >= self.right_start {
            PinSide::Right
        } else {
            PinSide::None
        }
    }

    /// Number of unpinned middle columns.
    #[inline]
    pub const fn unpinned_count(&self) -> usize {
        self.right_start.saturating_sub(self.left_end)
    }

    /// Number of right-pinned columns.
    #[inline]
    pub const fn right_count(&self) -> usize {
        self.columns_count.saturating_sub(self.right_start)
    }

    /// Inclusive `(min_order, max_order)` bounds for `side`, or `None` if that zone is empty.
    #[inline]
    pub const fn zone_bounds(&self, side: PinSide) -> Option<(usize, usize)> {
        match side {
            PinSide::Left => {
                if self.left_end == 0 {
                    None
                } else {
                    Some((0, self.left_end - 1))
                }
            }
            PinSide::None => {
                if self.left_end >= self.right_start {
                    None
                } else {
                    Some((self.left_end, self.right_start - 1))
                }
            }
            PinSide::Right => {
                if self.right_start >= self.columns_count {
                    None
                } else {
                    Some((self.right_start, self.columns_count - 1))
                }
            }
        }
    }
}

/// Computes the display-order [`PinPartition`] from left and right pin bitmasks.
pub fn compute_pin_partition(
    columns_count: usize,
    pinned_left: &ColumnBitmask256,
    pinned_right: &ColumnBitmask256,
) -> Result<PinPartition, ColumnCacheError> {
    let overlap = pinned_left.and(*pinned_right).masked_to(columns_count);
    if let Some(col) = overlap.first_set() {
        return Err(ColumnCacheError::ConflictingPinSides { column_index: col });
    }
    let left_count = pinned_left.count_ones_up_to(columns_count);
    let right_count = pinned_right.count_ones_up_to(columns_count);
    if left_count + right_count > columns_count {
        return Err(ColumnCacheError::PinOverflow {
            left_count,
            right_count,
            columns_count,
        });
    }
    Ok(PinPartition {
        left_end: left_count,
        right_start: columns_count - right_count,
        columns_count,
    })
}

/// Validates that all pinned columns occupy contiguous edge zones in `map`
/// and that `freeze_cols_count` is within bounds.
pub fn validate_pin_layout(
    map: &DisplayOrderMap,
    pinned_left: &ColumnBitmask256,
    pinned_right: &ColumnBitmask256,
    freeze_cols_count: usize,
) -> Result<PinPartition, ColumnCacheError> {
    let n = map.columns_count();
    if freeze_cols_count > n {
        return Err(ColumnCacheError::FreezeCountOutOfRange {
            freeze_cols_count,
            columns_count: n,
        });
    }
    let partition = compute_pin_partition(n, pinned_left, pinned_right)?;
    for col in pinned_left.masked_to(n).iter_ones() {
        if let Some(ord) = map.to_display_order(col) {
            if ord >= partition.left_end {
                return Err(ColumnCacheError::PinOrderViolation {
                    column_index: col,
                    display_order: ord,
                    side: PinSide::Left,
                });
            }
        }
    }
    for col in pinned_right.masked_to(n).iter_ones() {
        if let Some(ord) = map.to_display_order(col) {
            if ord < partition.right_start {
                return Err(ColumnCacheError::PinOrderViolation {
                    column_index: col,
                    display_order: ord,
                    side: PinSide::Right,
                });
            }
        }
    }
    Ok(partition)
}

/// Stably repacks `map` so all left-pinned columns sit at `0..left_end`,
/// unpinned columns occupy the middle, and right-pinned columns sit at
/// `right_start..n`, preserving relative order within each zone.
///
/// Returns `true` if any column changed position.
pub fn repair_pin_order(
    map: &mut DisplayOrderMap,
    pinned_left: &ColumnBitmask256,
    pinned_right: &ColumnBitmask256,
) -> bool {
    let n = map.columns_count();
    if n <= 1 {
        return false;
    }
    let mut new_order = Vec::with_capacity(n);
    for col in map.iter_display_order() {
        if pinned_left.get(col) && !pinned_right.get(col) {
            new_order.push(col as i16);
        }
    }
    for col in map.iter_display_order() {
        if !pinned_left.get(col) && !pinned_right.get(col) {
            new_order.push(col as i16);
        }
    }
    for col in map.iter_display_order() {
        if pinned_right.get(col) && !pinned_left.get(col) {
            new_order.push(col as i16);
        }
    }
    let changed = new_order.as_slice() != map.order_to_index_slice();
    if changed {
        if let Ok(rebuilt) = DisplayOrderMap::from_order_to_index(&new_order) {
            *map = rebuilt;
        }
    }
    changed
}

/// Constraint configuration controlling column reordering and pinning rules.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ReorderConstraintConfig {
    pub table_reorderable: bool,
    pub freeze_cols_count: usize,
    pub allow_reorder_within_frozen: bool,
    pub allow_reorder_within_pinned_right: bool,
    pub allow_cross_freeze_boundary: bool,
    pub respect_no_reorder_flag: bool,
    pub require_enabled_target: bool,
    pub no_reorder_mask: ColumnBitmask256,
    pub pinned_left_mask: ColumnBitmask256,
    pub pinned_right_mask: ColumnBitmask256,
    pub enabled_mask: ColumnBitmask256,
}

impl Default for ReorderConstraintConfig {
    fn default() -> Self {
        Self {
            table_reorderable: true,
            freeze_cols_count: 0,
            allow_reorder_within_frozen: true,
            allow_reorder_within_pinned_right: true,
            allow_cross_freeze_boundary: false,
            respect_no_reorder_flag: true,
            require_enabled_target: false,
            no_reorder_mask: ColumnBitmask256::EMPTY,
            pinned_left_mask: ColumnBitmask256::EMPTY,
            pinned_right_mask: ColumnBitmask256::EMPTY,
            enabled_mask: ColumnBitmask256::ALL,
        }
    }
}

impl ReorderConstraintConfig {
    /// Returns the [`PinSide`] of `column_index` according to the pin masks.
    #[inline]
    pub const fn pin_side_of(&self, column_index: usize) -> PinSide {
        if self.pinned_left_mask.get(column_index) {
            PinSide::Left
        } else if self.pinned_right_mask.get(column_index) {
            PinSide::Right
        } else {
            PinSide::None
        }
    }

    /// Returns `true` if `display_order` sits inside the frozen leading zone.
    #[inline]
    pub const fn is_frozen_order(&self, display_order: usize) -> bool {
        display_order < self.freeze_cols_count
    }
}

/// Output produced by [`validate_reorder`] when a move is permitted.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ValidatedReorder {
    pub column_index: usize,
    pub from_order: usize,
    pub to_order: usize,
    /// Direction of travel: `-1` (left) or `+1` (right).
    pub direction: i32,
}

/// Validates moving `column_index` to visual position `target_order` under `config`.
pub fn validate_reorder(
    map: &DisplayOrderMap,
    config: &ReorderConstraintConfig,
    column_index: usize,
    target_order: usize,
) -> Result<ValidatedReorder, ReorderValidationError> {
    let n = map.columns_count();
    if !config.table_reorderable {
        return Err(ReorderValidationError::TableNotReorderable);
    }
    if column_index >= n {
        return Err(ReorderValidationError::SourceOutOfRange {
            column_index,
            columns_count: n,
        });
    }
    if target_order >= n {
        return Err(ReorderValidationError::TargetOutOfRange {
            target_order,
            columns_count: n,
        });
    }
    let from_order = map
        .to_display_order(column_index)
        .ok_or(ReorderValidationError::SourceOutOfRange {
            column_index,
            columns_count: n,
        })?;
    if from_order == target_order {
        return Err(ReorderValidationError::NoOpSameOrder { order: from_order });
    }
    if config.respect_no_reorder_flag && config.no_reorder_mask.get(column_index) {
        return Err(ReorderValidationError::ColumnNoReorder { column_index });
    }

    // Freeze boundary enforcement.
    let from_frozen = config.is_frozen_order(from_order);
    let to_frozen = config.is_frozen_order(target_order);
    if !config.allow_cross_freeze_boundary && from_frozen != to_frozen {
        return Err(ReorderValidationError::CrossesFreezeBoundary {
            from_order,
            to_order: target_order,
            freeze_cols_count: config.freeze_cols_count,
        });
    }
    if from_frozen && to_frozen && !config.allow_reorder_within_frozen {
        return Err(ReorderValidationError::CrossesFreezeBoundary {
            from_order,
            to_order: target_order,
            freeze_cols_count: config.freeze_cols_count,
        });
    }

    // Pin zone enforcement.
    let partition = compute_pin_partition(n, &config.pinned_left_mask, &config.pinned_right_mask)
        .unwrap_or(PinPartition {
            left_end: 0,
            right_start: n,
            columns_count: n,
        });
    let from_side = partition.side_of_order(from_order);
    let to_side = partition.side_of_order(target_order);
    if from_side != to_side {
        return Err(ReorderValidationError::CrossesPinBoundary {
            column_index,
            from_side,
            to_side,
        });
    }
    if from_side == PinSide::Right && !config.allow_reorder_within_pinned_right {
        return Err(ReorderValidationError::ColumnNoReorder { column_index });
    }

    // Target enabled requirement.
    if config.require_enabled_target {
        if let Some(target_col) = map.to_column_index(target_order) {
            if !config.enabled_mask.get(target_col) {
                return Err(ReorderValidationError::TargetDisabledOrHidden {
                    target_order,
                    column_index: target_col,
                });
            }
        }
    }

    // NO_REORDER barrier check along the traversed range.
    if config.respect_no_reorder_flag {
        if target_order > from_order {
            for ord in (from_order + 1)..=target_order {
                if let Some(col) = map.to_column_index(ord) {
                    if config.no_reorder_mask.get(col) {
                        return Err(ReorderValidationError::CrossesNoReorderBarrier {
                            barrier_column_index: col,
                            barrier_order: ord,
                        });
                    }
                }
            }
        } else {
            for ord in target_order..from_order {
                if let Some(col) = map.to_column_index(ord) {
                    if config.no_reorder_mask.get(col) {
                        return Err(ReorderValidationError::CrossesNoReorderBarrier {
                            barrier_column_index: col,
                            barrier_order: ord,
                        });
                    }
                }
            }
        }
    }

    Ok(ValidatedReorder {
        column_index,
        from_order,
        to_order: target_order,
        direction: if target_order > from_order { 1 } else { -1 },
    })
}

/// Computes the inclusive `(min_order, max_order)` legal drag range for `column_index`.
pub fn legal_reorder_span(
    map: &DisplayOrderMap,
    config: &ReorderConstraintConfig,
    column_index: usize,
) -> Option<(usize, usize)> {
    let n = map.columns_count();
    let from_order = map.to_display_order(column_index)?;
    if !config.table_reorderable
        || (config.respect_no_reorder_flag && config.no_reorder_mask.get(column_index))
    {
        return Some((from_order, from_order));
    }

    let mut min_ord = 0usize;
    let mut max_ord = n.saturating_sub(1);

    // Restrict by pin zone.
    if let Ok(partition) =
        compute_pin_partition(n, &config.pinned_left_mask, &config.pinned_right_mask)
    {
        let side = partition.side_of_order(from_order);
        if side == PinSide::Right && !config.allow_reorder_within_pinned_right {
            return Some((from_order, from_order));
        }
        if let Some((zmin, zmax)) = partition.zone_bounds(side) {
            min_ord = min_ord.max(zmin);
            max_ord = max_ord.min(zmax);
        }
    }

    // Restrict by freeze boundary.
    if !config.allow_cross_freeze_boundary && config.freeze_cols_count > 0 {
        let freeze = config.freeze_cols_count.min(n);
        if from_order < freeze {
            if !config.allow_reorder_within_frozen {
                return Some((from_order, from_order));
            }
            max_ord = max_ord.min(freeze - 1);
        } else {
            min_ord = min_ord.max(freeze);
        }
    }

    // Restrict by NO_REORDER barriers.
    if config.respect_no_reorder_flag {
        for ord in (min_ord..from_order).rev() {
            if let Some(col) = map.to_column_index(ord) {
                if config.no_reorder_mask.get(col) {
                    min_ord = ord + 1;
                    break;
                }
            }
        }
        for ord in (from_order + 1)..=max_ord {
            if let Some(col) = map.to_column_index(ord) {
                if config.no_reorder_mask.get(col) {
                    max_ord = ord - 1;
                    break;
                }
            }
        }
    }

    Some((min_ord.min(from_order), max_ord.max(from_order)))
}

/// Clamps `desired_order` into the nearest legal display order for `column_index`.
pub fn clamp_reorder_target(
    map: &DisplayOrderMap,
    config: &ReorderConstraintConfig,
    column_index: usize,
    desired_order: usize,
) -> Option<usize> {
    let (min_ord, max_ord) = legal_reorder_span(map, config, column_index)?;
    Some(desired_order.clamp(min_ord, max_ord))
}

/// Returns `true` if `column_index` may step one slot left (`dir < 0`) or right (`dir > 0`).
pub fn can_move_column_dir(
    map: &DisplayOrderMap,
    config: &ReorderConstraintConfig,
    column_index: usize,
    dir: i32,
) -> bool {
    if dir == 0 {
        return false;
    }
    let Some(from_order) = map.to_display_order(column_index) else {
        return false;
    };
    let target = if dir < 0 {
        let Some(prev) = from_order.checked_sub(1) else {
            return false;
        };
        prev
    } else {
        let Some(next) = from_order.checked_add(1) else {
            return false;
        };
        next
    };
    validate_reorder(map, config, column_index, target).is_ok()
}

/// Validates whether `column_index` can be pinned to `side`.
pub fn can_pin_column(
    map: &DisplayOrderMap,
    config: &ReorderConstraintConfig,
    column_index: usize,
    side: PinSide,
) -> Result<(), ReorderValidationError> {
    let n = map.columns_count();
    if column_index >= n {
        return Err(ReorderValidationError::SourceOutOfRange {
            column_index,
            columns_count: n,
        });
    }
    if config.respect_no_reorder_flag
        && config.no_reorder_mask.get(column_index)
        && config.pin_side_of(column_index) != side
    {
        return Err(ReorderValidationError::CannotPinColumn { column_index, side });
    }
    Ok(())
}

/// Pins `column_index` to `side`, repacking `map` stably and updating `config`'s
/// pin masks. Returns the column's new display order on success.
pub fn apply_pin_column(
    map: &mut DisplayOrderMap,
    config: &mut ReorderConstraintConfig,
    column_index: usize,
    side: PinSide,
) -> Result<usize, ReorderValidationError> {
    can_pin_column(map, config, column_index, side)?;
    match side {
        PinSide::Left => {
            config.pinned_left_mask.set(column_index);
            config.pinned_right_mask.clear(column_index);
        }
        PinSide::Right => {
            config.pinned_left_mask.clear(column_index);
            config.pinned_right_mask.set(column_index);
        }
        PinSide::None => {
            config.pinned_left_mask.clear(column_index);
            config.pinned_right_mask.clear(column_index);
        }
    }
    repair_pin_order(map, &config.pinned_left_mask, &config.pinned_right_mask);
    map.to_display_order(column_index)
        .ok_or(ReorderValidationError::SourceOutOfRange {
            column_index,
            columns_count: map.columns_count(),
        })
}

/// Convenience helper that unpins `column_index` back into the middle zone.
pub fn unpin_column(
    map: &mut DisplayOrderMap,
    config: &mut ReorderConstraintConfig,
    column_index: usize,
) -> Option<usize> {
    apply_pin_column(map, config, column_index, PinSide::None).ok()
}

// ---------------------------------------------------------------------------
// TableInstanceData (1:1 ImGuiTableInstanceData)
// ---------------------------------------------------------------------------

/// Per-instance persistent state for a table, matching Dear ImGui's
/// `ImGuiTableInstanceData` 1:1 plus frame-coherency cache metrics.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TableInstanceData {
    /// Table instance identifier (`ImGuiTableInstanceData::TableInstanceID`).
    pub table_instance_id: Id,
    /// Outer height from the previous frame (`LastOuterHeight`).
    pub last_outer_height: f32,
    /// Height of the top headers row from the previous frame (`LastTopHeadersRowHeight`).
    pub last_top_headers_row_height: f32,
    /// Combined height of frozen rows + top headers from the previous frame (`LastFrozenHeight`).
    pub last_frozen_height: f32,
    /// Hovered row index from the previous frame (`HoveredRowLast`, `-1` if none).
    pub hovered_row_last: i32,
    /// Hovered row index accumulated during the current frame (`HoveredRowNext`, `-1` if none).
    pub hovered_row_next: i32,

    // Cache / frame-coherency extensions
    pub last_frame_active: i32,
    pub last_outer_width: f32,
    pub last_scroll_x: f32,
    pub last_scroll_y: f32,
    pub columns_count_last: usize,
    pub enabled_count_last: usize,
    pub visible_count_last: usize,
    pub freeze_cols_last: usize,
    pub freeze_rows_last: usize,
    pub hovered_col_last: i16,
    pub hovered_col_next: i16,
    pub row_count_last: i32,
    pub total_content_height: f32,
    pub is_first_frame: bool,
    pub is_layout_dirty: bool,
    pub is_sort_specs_dirty: bool,
}

impl Default for TableInstanceData {
    #[inline]
    fn default() -> Self {
        Self::new(Id::INVALID)
    }
}

impl TableInstanceData {
    /// Creates fresh instance data for `table_instance_id`.
    #[inline]
    pub const fn new(table_instance_id: Id) -> Self {
        Self {
            table_instance_id,
            last_outer_height: 0.0,
            last_top_headers_row_height: 0.0,
            last_frozen_height: 0.0,
            hovered_row_last: DEFAULT_HOVERED_ROW,
            hovered_row_next: DEFAULT_HOVERED_ROW,
            last_frame_active: -1,
            last_outer_width: 0.0,
            last_scroll_x: 0.0,
            last_scroll_y: 0.0,
            columns_count_last: 0,
            enabled_count_last: 0,
            visible_count_last: 0,
            freeze_cols_last: 0,
            freeze_rows_last: 0,
            hovered_col_last: DEFAULT_HOVERED_COLUMN,
            hovered_col_next: DEFAULT_HOVERED_COLUMN,
            row_count_last: 0,
            total_content_height: 0.0,
            is_first_frame: true,
            is_layout_dirty: true,
            is_sort_specs_dirty: false,
        }
    }

    /// Rotates two-frame hover state and updates active-frame tracking at the
    /// start of `BeginTable`.
    #[inline]
    pub fn begin_frame(&mut self, current_frame: i32) {
        if self.last_frame_active < 0 {
            self.is_first_frame = true;
            self.hovered_row_last = DEFAULT_HOVERED_ROW;
            self.hovered_col_last = DEFAULT_HOVERED_COLUMN;
        } else {
            self.is_first_frame = false;
            self.hovered_row_last = self.hovered_row_next;
            self.hovered_col_last = self.hovered_col_next;
        }
        self.hovered_row_next = DEFAULT_HOVERED_ROW;
        self.hovered_col_next = DEFAULT_HOVERED_COLUMN;
        self.last_frame_active = current_frame;
    }

    /// Stores sanitized layout metrics at the end of `EndTable`.
    #[inline]
    pub fn end_frame(
        &mut self,
        outer_width: f32,
        outer_height: f32,
        top_headers_row_height: f32,
        frozen_height: f32,
    ) {
        self.last_outer_width = sanitize_non_negative(outer_width);
        self.last_outer_height = sanitize_non_negative(outer_height);
        self.last_top_headers_row_height = sanitize_non_negative(top_headers_row_height);
        self.last_frozen_height = sanitize_non_negative(frozen_height);
        self.is_layout_dirty = false;
    }

    /// Records the hovered row index for the current frame.
    #[inline]
    pub fn set_hovered_row(&mut self, row: i32) {
        self.hovered_row_next = row;
    }

    /// Records the hovered column index for the current frame.
    #[inline]
    pub fn set_hovered_column(&mut self, col: i16) {
        self.hovered_col_next = col;
    }

    /// Returns `true` if `row` was hovered on the previous frame.
    #[inline]
    pub const fn is_row_hovered(&self, row: i32) -> bool {
        row >= 0 && self.hovered_row_last == row
    }

    /// Returns `true` if `col` was hovered on the previous frame.
    #[inline]
    pub const fn is_column_hovered(&self, col: i16) -> bool {
        col >= 0 && self.hovered_col_last == col
    }

    /// Clears both last-frame and next-frame hover indices.
    #[inline]
    pub fn clear_hover(&mut self) {
        self.hovered_row_last = DEFAULT_HOVERED_ROW;
        self.hovered_row_next = DEFAULT_HOVERED_ROW;
        self.hovered_col_last = DEFAULT_HOVERED_COLUMN;
        self.hovered_col_next = DEFAULT_HOVERED_COLUMN;
    }

    /// Updates scroll offsets and returns `(dx, dy)` delta from the previous frame.
    #[inline]
    pub fn update_scroll(&mut self, scroll_x: f32, scroll_y: f32) -> (f32, f32) {
        let sx = if scroll_x.is_finite() { scroll_x } else { 0.0 };
        let sy = if scroll_y.is_finite() { scroll_y } else { 0.0 };
        let dx = sx - self.last_scroll_x;
        let dy = sy - self.last_scroll_y;
        self.last_scroll_x = sx;
        self.last_scroll_y = sy;
        (dx, dy)
    }

    /// Computes non-negative scrollable body height (`last_outer_height - last_frozen_height`).
    #[inline]
    pub fn body_height(&self) -> f32 {
        sanitize_non_negative(self.last_outer_height - self.last_frozen_height)
    }

    /// Returns `true` when `new_height` differs from `last_outer_height` by more than `epsilon`.
    #[inline]
    pub fn has_height_changed(&self, new_height: f32, epsilon: f32) -> bool {
        if !new_height.is_finite() {
            return false;
        }
        (self.last_outer_height - new_height).abs() > epsilon.max(0.0)
    }

    /// Synchronizes cached column count / freeze metadata from a [`TableColumnCache`].
    #[inline]
    pub fn sync_from_cache(&mut self, cache: &TableColumnCache, freeze_rows: usize) {
        self.columns_count_last = cache.columns_count();
        self.enabled_count_last = cache.enabled_count();
        self.visible_count_last = cache.visible_count();
        self.freeze_cols_last = cache.freeze_cols_count();
        self.freeze_rows_last = freeze_rows;
    }

    /// Marks cached geometry/layout as stale.
    #[inline]
    pub fn mark_layout_dirty(&mut self) {
        self.is_layout_dirty = true;
    }

    /// Clears the dirty flag once layout is rebuilt.
    #[inline]
    pub fn clear_layout_dirty(&mut self) {
        self.is_layout_dirty = false;
    }

    /// Resets height, scroll, and hover metrics while retaining `table_instance_id`.
    pub fn reset_metrics(&mut self) {
        let id = self.table_instance_id;
        *self = Self::new(id);
    }

    /// Returns `true` if this instance has not been active for more than `max_idle_frames`.
    #[inline]
    pub const fn is_stale(&self, current_frame: i32, max_idle_frames: i32) -> bool {
        if self.last_frame_active < 0 {
            return false;
        }
        current_frame.saturating_sub(self.last_frame_active) > max_idle_frames
    }
}

/// Multi-instance pool storing [`TableInstanceData`] entries keyed by `Id`,
/// mirroring Dear ImGui's `Table->InstanceDataExtra` for nested/reused tables.
#[derive(Clone, Debug, Default)]
pub struct TableInstanceCache {
    instances: Vec<TableInstanceData>,
}

impl TableInstanceCache {
    /// Creates an empty instance cache.
    #[inline]
    pub const fn new() -> Self {
        Self {
            instances: Vec::new(),
        }
    }

    /// Number of stored table instances.
    #[inline]
    pub fn len(&self) -> usize {
        self.instances.len()
    }

    /// Returns `true` when no instances are cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// Clears all cached instances.
    #[inline]
    pub fn clear(&mut self) {
        self.instances.clear();
    }

    /// Looks up an instance immutably by `instance_id`.
    #[inline]
    pub fn get(&self, instance_id: Id) -> Option<&TableInstanceData> {
        self.instances
            .iter()
            .find(|entry| entry.table_instance_id == instance_id)
    }

    /// Looks up an instance mutably by `instance_id`.
    #[inline]
    pub fn get_mut(&mut self, instance_id: Id) -> Option<&mut TableInstanceData> {
        self.instances
            .iter_mut()
            .find(|entry| entry.table_instance_id == instance_id)
    }

    /// Returns an existing instance or inserts a new default entry for `instance_id`.
    pub fn get_or_create(&mut self, instance_id: Id) -> &mut TableInstanceData {
        if let Some(pos) = self
            .instances
            .iter()
            .position(|entry| entry.table_instance_id == instance_id)
        {
            return &mut self.instances[pos];
        }
        self.instances.push(TableInstanceData::new(instance_id));
        let idx = self.instances.len() - 1;
        &mut self.instances[idx]
    }

    /// Removes and returns the instance for `instance_id`, if present.
    pub fn remove(&mut self, instance_id: Id) -> Option<TableInstanceData> {
        let pos = self
            .instances
            .iter()
            .position(|entry| entry.table_instance_id == instance_id)?;
        Some(self.instances.swap_remove(pos))
    }

    /// Drops instances inactive for more than `max_idle_frames` and returns the
    /// number of pruned entries.
    pub fn prune_stale(&mut self, current_frame: i32, max_idle_frames: i32) -> usize {
        let before = self.instances.len();
        self.instances
            .retain(|entry| !entry.is_stale(current_frame, max_idle_frames));
        before - self.instances.len()
    }

    /// Iterates all stored instances.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, TableInstanceData> {
        self.instances.iter()
    }
}

// ---------------------------------------------------------------------------
// ColumnCacheDiff
// ---------------------------------------------------------------------------

/// Bitmask delta comparing two [`TableColumnCache`] snapshots.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ColumnCacheDiff {
    pub enabled_changed: ColumnBitmask256,
    pub visible_changed: ColumnBitmask256,
    pub frozen_changed: ColumnBitmask256,
    pub sorted_changed: ColumnBitmask256,
    pub order_changed: bool,
}

impl ColumnCacheDiff {
    /// Returns `true` when no masks or display order changed.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.enabled_changed.is_empty()
            && self.visible_changed.is_empty()
            && self.frozen_changed.is_empty()
            && self.sorted_changed.is_empty()
            && !self.order_changed
    }
}

// ---------------------------------------------------------------------------
// TableColumnCache
// ---------------------------------------------------------------------------

/// Synchronized hot-path column cache storing bitmasks, display-order mappings,
/// boundary indices, sorted rank lists, and reusable flat iteration buffers.
///
/// Mirrors Dear ImGui's cached `ImGuiTable` state:
/// `DisplayOrderToIndex`, `EnabledMaskByIndex`, `EnabledMaskByDisplayOrder`,
/// `VisibleMaskByIndex`, `RequestOutputMaskByIndex`, `LeftMostEnabledColumn`,
/// `RightMostEnabledColumn`, `LeftMostStretchedColumn`, `RightMostStretchedColumn`,
/// and `FreezeColumnsCount`.
#[derive(Clone, Debug, Default)]
pub struct TableColumnCache {
    columns_count: usize,
    table_flags: TableFlags,
    freeze_cols_count: usize,
    display_order: DisplayOrderMap,

    // By declaration index bitmasks
    enabled_mask_by_index: ColumnBitmask256,
    visible_mask_by_index: ColumnBitmask256,
    frozen_mask_by_index: ColumnBitmask256,
    pinned_left_mask_by_index: ColumnBitmask256,
    pinned_right_mask_by_index: ColumnBitmask256,
    sorted_mask_by_index: ColumnBitmask256,
    no_reorder_mask_by_index: ColumnBitmask256,
    no_hide_mask_by_index: ColumnBitmask256,
    no_resize_mask_by_index: ColumnBitmask256,
    stretch_mask_by_index: ColumnBitmask256,
    skip_items_mask_by_index: ColumnBitmask256,
    hovered_mask_by_index: ColumnBitmask256,
    request_output_mask_by_index: ColumnBitmask256,

    // By display order bitmasks (fast cache-friendly iteration)
    enabled_mask_by_order: ColumnBitmask256,
    visible_mask_by_order: ColumnBitmask256,
    frozen_mask_by_order: ColumnBitmask256,
    sorted_mask_by_order: ColumnBitmask256,

    // Cached boundary indices
    left_most_enabled_order: i16,
    right_most_enabled_order: i16,
    left_most_visible_order: i16,
    right_most_visible_order: i16,
    left_most_enabled_index: i16,
    right_most_enabled_index: i16,
    left_most_visible_index: i16,
    right_most_visible_index: i16,
    left_most_stretched_index: i16,
    right_most_stretched_index: i16,
    last_frozen_enabled_order: i16,
    last_frozen_visible_order: i16,
    first_unfrozen_enabled_order: i16,
    first_unfrozen_visible_order: i16,

    // Reusable flat lists
    sorted_columns_by_rank: Vec<usize>,
    enabled_columns_in_order: Vec<usize>,
    visible_columns_in_order: Vec<usize>,
    frozen_columns_in_order: Vec<usize>,
    unfrozen_visible_columns_in_order: Vec<usize>,

    // Reusable scratch buffer for rebuilding
    raw_order_scratch: Vec<i16>,
    sort_pair_scratch: Vec<(i16, usize)>,

    generation: u64,
    is_dirty: bool,
}

impl TableColumnCache {
    /// Creates an empty column cache.
    pub fn new() -> Self {
        Self {
            left_most_enabled_order: INVALID_ORDER_INDEX,
            right_most_enabled_order: INVALID_ORDER_INDEX,
            left_most_visible_order: INVALID_ORDER_INDEX,
            right_most_visible_order: INVALID_ORDER_INDEX,
            left_most_enabled_index: INVALID_COLUMN_INDEX,
            right_most_enabled_index: INVALID_COLUMN_INDEX,
            left_most_visible_index: INVALID_COLUMN_INDEX,
            right_most_visible_index: INVALID_COLUMN_INDEX,
            left_most_stretched_index: INVALID_COLUMN_INDEX,
            right_most_stretched_index: INVALID_COLUMN_INDEX,
            last_frozen_enabled_order: INVALID_ORDER_INDEX,
            last_frozen_visible_order: INVALID_ORDER_INDEX,
            first_unfrozen_enabled_order: INVALID_ORDER_INDEX,
            first_unfrozen_visible_order: INVALID_ORDER_INDEX,
            is_dirty: true,
            ..Self::default()
        }
    }

    /// Rebuilds the entire cache from `columns`, `table_flags`, and `freeze_cols_request`,
    /// reusing all internal buffers with zero steady-state allocations.
    pub fn rebuild(
        &mut self,
        columns: &[ColumnMeta],
        table_flags: TableFlags,
        freeze_cols_request: usize,
    ) {
        let n = columns.len().min(MAX_TABLE_COLUMNS);
        self.columns_count = n;
        self.table_flags = table_flags;

        // Clear all bitmasks.
        self.enabled_mask_by_index.clear_all();
        self.visible_mask_by_index.clear_all();
        self.frozen_mask_by_index.clear_all();
        self.pinned_left_mask_by_index.clear_all();
        self.pinned_right_mask_by_index.clear_all();
        self.sorted_mask_by_index.clear_all();
        self.no_reorder_mask_by_index.clear_all();
        self.no_hide_mask_by_index.clear_all();
        self.no_resize_mask_by_index.clear_all();
        self.stretch_mask_by_index.clear_all();
        self.skip_items_mask_by_index.clear_all();
        self.hovered_mask_by_index.clear_all();
        self.request_output_mask_by_index.clear_all();

        self.raw_order_scratch.clear();
        self.sort_pair_scratch.clear();

        for (i, col) in columns.iter().take(n).enumerate() {
            let requested_order = if col.display_order >= 0 && (col.display_order as usize) < n {
                col.display_order
            } else {
                i as i16
            };
            self.raw_order_scratch.push(requested_order);

            let enabled = col.is_enabled && !col.is_disabled_flag();
            let visible = enabled && col.is_visible;

            if enabled {
                self.enabled_mask_by_index.set(i);
            }
            if visible {
                self.visible_mask_by_index.set(i);
            }
            if visible && !col.is_skip_items {
                self.request_output_mask_by_index.set(i);
            }
            if col.is_skip_items || !visible {
                self.skip_items_mask_by_index.set(i);
            }
            if col.is_hovered {
                self.hovered_mask_by_index.set(i);
            }
            if !col.is_reorderable() {
                self.no_reorder_mask_by_index.set(i);
            }
            if !col.is_hideable() {
                self.no_hide_mask_by_index.set(i);
            }
            if !col.is_resizable() {
                self.no_resize_mask_by_index.set(i);
            }
            if col.is_stretch() {
                self.stretch_mask_by_index.set(i);
            }
            match col.pin_side {
                PinSide::Left => self.pinned_left_mask_by_index.set(i),
                PinSide::Right => self.pinned_right_mask_by_index.set(i),
                PinSide::None => {}
            }
            if col.is_sorted() {
                self.sorted_mask_by_index.set(i);
                self.sort_pair_scratch.push((col.sort_order, i));
            }
        }

        // Repair raw display orders into a valid bijection, then enforce pin zones.
        self.display_order
            .apply_permutation_repair(&self.raw_order_scratch);
        repair_pin_order(
            &mut self.display_order,
            &self.pinned_left_mask_by_index,
            &self.pinned_right_mask_by_index,
        );

        // Sort active sort keys by (sort_order, column_index).
        self.sort_pair_scratch.sort_unstable();
        self.sorted_columns_by_rank.clear();
        for &(_rank, col_idx) in &self.sort_pair_scratch {
            self.sorted_columns_by_rank.push(col_idx);
        }

        self.freeze_cols_count = freeze_cols_request.min(n);
        self.rebuild_masks_from_order();
        self.generation = self.generation.wrapping_add(1);
        self.is_dirty = false;
    }

    /// Re-synchronizes `*_by_order` bitmasks, frozen masks, boundary indices,
    /// and flat display-order lists after a display-order or freeze-count change.
    pub fn rebuild_masks_from_order(&mut self) {
        let n = self.columns_count;

        // Enforce visible ⊆ enabled invariant.
        self.visible_mask_by_index &= self.enabled_mask_by_index;

        // Frozen columns occupy leading display orders `0..freeze_cols_count`.
        self.freeze_cols_count = self.freeze_cols_count.min(n);
        self.frozen_mask_by_order = ColumnBitmask256::all_set_up_to(self.freeze_cols_count);
        self.frozen_mask_by_index = self.display_order.remap_mask_to_index(&self.frozen_mask_by_order);

        self.enabled_mask_by_order = self
            .display_order
            .remap_mask_to_order(&self.enabled_mask_by_index);
        self.visible_mask_by_order = self
            .display_order
            .remap_mask_to_order(&self.visible_mask_by_index);
        self.sorted_mask_by_order = self
            .display_order
            .remap_mask_to_order(&self.sorted_mask_by_index);

        // Rebuild flat display-order lists.
        self.enabled_columns_in_order.clear();
        for ord in self.enabled_mask_by_order.iter_ones() {
            if let Some(col) = self.display_order.to_column_index(ord) {
                self.enabled_columns_in_order.push(col);
            }
        }
        self.visible_columns_in_order.clear();
        for ord in self.visible_mask_by_order.iter_ones() {
            if let Some(col) = self.display_order.to_column_index(ord) {
                self.visible_columns_in_order.push(col);
            }
        }
        self.frozen_columns_in_order.clear();
        for ord in self.frozen_mask_by_order.iter_ones() {
            if let Some(col) = self.display_order.to_column_index(ord) {
                self.frozen_columns_in_order.push(col);
            }
        }
        self.unfrozen_visible_columns_in_order.clear();
        let unfrozen_vis = self.visible_mask_by_order.and_not(self.frozen_mask_by_order);
        for ord in unfrozen_vis.iter_ones() {
            if let Some(col) = self.display_order.to_column_index(ord) {
                self.unfrozen_visible_columns_in_order.push(col);
            }
        }

        // Update cached boundary indices.
        self.left_most_enabled_order = self
            .enabled_mask_by_order
            .first_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);
        self.right_most_enabled_order = self
            .enabled_mask_by_order
            .last_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);
        self.left_most_visible_order = self
            .visible_mask_by_order
            .first_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);
        self.right_most_visible_order = self
            .visible_mask_by_order
            .last_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);

        self.left_most_enabled_index = if self.left_most_enabled_order >= 0 {
            self.display_order
                .to_column_index(self.left_most_enabled_order as usize)
                .map_or(INVALID_COLUMN_INDEX, |c| c as i16)
        } else {
            INVALID_COLUMN_INDEX
        };
        self.right_most_enabled_index = if self.right_most_enabled_order >= 0 {
            self.display_order
                .to_column_index(self.right_most_enabled_order as usize)
                .map_or(INVALID_COLUMN_INDEX, |c| c as i16)
        } else {
            INVALID_COLUMN_INDEX
        };
        self.left_most_visible_index = if self.left_most_visible_order >= 0 {
            self.display_order
                .to_column_index(self.left_most_visible_order as usize)
                .map_or(INVALID_COLUMN_INDEX, |c| c as i16)
        } else {
            INVALID_COLUMN_INDEX
        };
        self.right_most_visible_index = if self.right_most_visible_order >= 0 {
            self.display_order
                .to_column_index(self.right_most_visible_order as usize)
                .map_or(INVALID_COLUMN_INDEX, |c| c as i16)
        } else {
            INVALID_COLUMN_INDEX
        };

        let enabled_stretched = self
            .enabled_mask_by_order
            .and(self.display_order.remap_mask_to_order(&self.stretch_mask_by_index));
        self.left_most_stretched_index = enabled_stretched
            .first_set()
            .and_then(|o| self.display_order.to_column_index(o))
            .map_or(INVALID_COLUMN_INDEX, |c| c as i16);
        self.right_most_stretched_index = enabled_stretched
            .last_set()
            .and_then(|o| self.display_order.to_column_index(o))
            .map_or(INVALID_COLUMN_INDEX, |c| c as i16);

        let frozen_enabled = self.enabled_mask_by_order.and(self.frozen_mask_by_order);
        let frozen_visible = self.visible_mask_by_order.and(self.frozen_mask_by_order);
        let unfrozen_enabled = self.enabled_mask_by_order.and_not(self.frozen_mask_by_order);

        self.last_frozen_enabled_order = frozen_enabled
            .last_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);
        self.last_frozen_visible_order = frozen_visible
            .last_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);
        self.first_unfrozen_enabled_order = unfrozen_enabled
            .first_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);
        self.first_unfrozen_visible_order = unfrozen_vis
            .first_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);
    }

    /// Updates `freeze_cols_count` and re-synchronizes frozen masks and boundaries.
    pub fn sync_frozen_columns(&mut self, freeze_cols_request: usize) {
        let clamped = freeze_cols_request.min(self.columns_count);
        if clamped != self.freeze_cols_count {
            self.freeze_cols_count = clamped;
            self.rebuild_masks_from_order();
            self.generation = self.generation.wrapping_add(1);
        }
    }

    /// Updates horizontal clip visibility from column `[min_x, max_x]` bounds
    /// while keeping all enabled frozen columns visible.
    ///
    /// Returns `true` if `visible_mask_by_index` changed.
    pub fn update_clip_visibility(
        &mut self,
        columns: &[ColumnMeta],
        clip_min_x: f32,
        clip_max_x: f32,
    ) -> bool {
        let n = self.columns_count.min(columns.len());
        let valid_clip = clip_min_x.is_finite() && clip_max_x.is_finite() && clip_max_x > clip_min_x;
        let prev = self.visible_mask_by_index;
        let mut next = ColumnBitmask256::EMPTY;

        for (i, col) in columns.iter().take(n).enumerate() {
            if !self.enabled_mask_by_index.get(i) {
                continue;
            }
            if self.frozen_mask_by_index.get(i) {
                next.set(i);
                continue;
            }
            if valid_clip && col.min_x.is_finite() && col.max_x.is_finite() {
                let overlaps = if col.max_x > col.min_x {
                    col.max_x > clip_min_x && col.min_x < clip_max_x
                } else {
                    col.min_x >= clip_min_x && col.min_x <= clip_max_x
                };
                if overlaps {
                    next.set(i);
                }
            }
        }

        if next != prev {
            self.visible_mask_by_index = next;
            self.rebuild_masks_from_order();
            self.generation = self.generation.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Marks the cache dirty so callers know a full rebuild is due.
    #[inline]
    pub fn mark_dirty(&mut self) {
        self.is_dirty = true;
    }

    /// Returns `true` if [`Self::mark_dirty`] was called since the last rebuild.
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.is_dirty
    }

    /// Monotonically incremented generation counter updated on every structural change.
    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns a reference to the backing [`DisplayOrderMap`].
    #[inline]
    pub const fn display_order(&self) -> &DisplayOrderMap {
        &self.display_order
    }

    /// Returns the `TableFlags` snapshot stored during the last rebuild.
    #[inline]
    pub const fn table_flags(&self) -> TableFlags {
        self.table_flags
    }

    /// Returns the number of leading frozen columns.
    #[inline]
    pub const fn freeze_cols_count(&self) -> usize {
        self.freeze_cols_count
    }

    // --- Fast O(1) counts ---

    #[inline]
    pub const fn columns_count(&self) -> usize {
        self.columns_count
    }

    #[inline]
    pub const fn enabled_count(&self) -> usize {
        self.enabled_mask_by_index.count_ones()
    }

    #[inline]
    pub const fn visible_count(&self) -> usize {
        self.visible_mask_by_index.count_ones()
    }

    #[inline]
    pub const fn hidden_count(&self) -> usize {
        self.columns_count.saturating_sub(self.enabled_count())
    }

    #[inline]
    pub const fn frozen_count(&self) -> usize {
        self.frozen_mask_by_order.count_ones()
    }

    #[inline]
    pub const fn frozen_enabled_count(&self) -> usize {
        self.frozen_mask_by_order
            .and(self.enabled_mask_by_order)
            .count_ones()
    }

    #[inline]
    pub const fn frozen_visible_count(&self) -> usize {
        self.frozen_mask_by_order
            .and(self.visible_mask_by_order)
            .count_ones()
    }

    #[inline]
    pub const fn unfrozen_visible_count(&self) -> usize {
        self.visible_mask_by_order
            .and_not(self.frozen_mask_by_order)
            .count_ones()
    }

    #[inline]
    pub const fn sorted_count(&self) -> usize {
        self.sorted_mask_by_index.count_ones()
    }

    #[inline]
    pub const fn pinned_left_count(&self) -> usize {
        self.pinned_left_mask_by_index.count_ones()
    }

    #[inline]
    pub const fn pinned_right_count(&self) -> usize {
        self.pinned_right_mask_by_index.count_ones()
    }

    // --- Raw mask accessors ---

    #[inline]
    pub const fn enabled_mask_by_index(&self) -> ColumnBitmask256 {
        self.enabled_mask_by_index
    }

    #[inline]
    pub const fn visible_mask_by_index(&self) -> ColumnBitmask256 {
        self.visible_mask_by_index
    }

    #[inline]
    pub const fn frozen_mask_by_index(&self) -> ColumnBitmask256 {
        self.frozen_mask_by_index
    }

    #[inline]
    pub const fn enabled_mask_by_order(&self) -> ColumnBitmask256 {
        self.enabled_mask_by_order
    }

    #[inline]
    pub const fn visible_mask_by_order(&self) -> ColumnBitmask256 {
        self.visible_mask_by_order
    }

    #[inline]
    pub const fn frozen_mask_by_order(&self) -> ColumnBitmask256 {
        self.frozen_mask_by_order
    }

    #[inline]
    pub const fn sorted_mask_by_index(&self) -> ColumnBitmask256 {
        self.sorted_mask_by_index
    }

    #[inline]
    pub const fn request_output_mask_by_index(&self) -> ColumnBitmask256 {
        self.request_output_mask_by_index
    }

    // --- O(1) boolean queries ---

    #[inline]
    pub const fn is_enabled(&self, col: usize) -> bool {
        self.enabled_mask_by_index.get(col)
    }

    #[inline]
    pub const fn is_visible(&self, col: usize) -> bool {
        self.visible_mask_by_index.get(col)
    }

    #[inline]
    pub const fn is_frozen(&self, col: usize) -> bool {
        self.frozen_mask_by_index.get(col)
    }

    #[inline]
    pub const fn is_sorted(&self, col: usize) -> bool {
        self.sorted_mask_by_index.get(col)
    }

    #[inline]
    pub const fn is_hovered(&self, col: usize) -> bool {
        self.hovered_mask_by_index.get(col)
    }

    #[inline]
    pub const fn is_stretch(&self, col: usize) -> bool {
        self.stretch_mask_by_index.get(col)
    }

    #[inline]
    pub const fn is_reorderable(&self, col: usize) -> bool {
        col < self.columns_count
            && self.table_flags.contains(TableFlags::REORDERABLE)
            && !self.no_reorder_mask_by_index.get(col)
    }

    #[inline]
    pub const fn is_hideable(&self, col: usize) -> bool {
        col < self.columns_count
            && self.table_flags.contains(TableFlags::HIDEABLE)
            && !self.no_hide_mask_by_index.get(col)
    }

    #[inline]
    pub const fn is_resizable(&self, col: usize) -> bool {
        col < self.columns_count
            && self.table_flags.contains(TableFlags::RESIZABLE)
            && !self.no_resize_mask_by_index.get(col)
    }

    #[inline]
    pub const fn is_request_output(&self, col: usize) -> bool {
        self.request_output_mask_by_index.get(col)
    }

    #[inline]
    pub const fn is_left_most_enabled(&self, col: usize) -> bool {
        self.left_most_enabled_index >= 0 && self.left_most_enabled_index as usize == col
    }

    #[inline]
    pub const fn is_right_most_enabled(&self, col: usize) -> bool {
        self.right_most_enabled_index >= 0 && self.right_most_enabled_index as usize == col
    }

    #[inline]
    pub const fn is_left_most_visible(&self, col: usize) -> bool {
        self.left_most_visible_index >= 0 && self.left_most_visible_index as usize == col
    }

    #[inline]
    pub const fn is_right_most_visible(&self, col: usize) -> bool {
        self.right_most_visible_index >= 0 && self.right_most_visible_index as usize == col
    }

    // --- Boundary accessors ---

    #[inline]
    pub const fn left_most_enabled_column(&self) -> Option<usize> {
        if self.left_most_enabled_index >= 0 {
            Some(self.left_most_enabled_index as usize)
        } else {
            None
        }
    }

    #[inline]
    pub const fn right_most_enabled_column(&self) -> Option<usize> {
        if self.right_most_enabled_index >= 0 {
            Some(self.right_most_enabled_index as usize)
        } else {
            None
        }
    }

    #[inline]
    pub const fn left_most_visible_column(&self) -> Option<usize> {
        if self.left_most_visible_index >= 0 {
            Some(self.left_most_visible_index as usize)
        } else {
            None
        }
    }

    #[inline]
    pub const fn right_most_visible_column(&self) -> Option<usize> {
        if self.right_most_visible_index >= 0 {
            Some(self.right_most_visible_index as usize)
        } else {
            None
        }
    }

    #[inline]
    pub const fn left_most_stretched_column(&self) -> Option<usize> {
        if self.left_most_stretched_index >= 0 {
            Some(self.left_most_stretched_index as usize)
        } else {
            None
        }
    }

    #[inline]
    pub const fn right_most_stretched_column(&self) -> Option<usize> {
        if self.right_most_stretched_index >= 0 {
            Some(self.right_most_stretched_index as usize)
        } else {
            None
        }
    }

    #[inline]
    pub const fn last_frozen_enabled_order(&self) -> Option<usize> {
        if self.last_frozen_enabled_order >= 0 {
            Some(self.last_frozen_enabled_order as usize)
        } else {
            None
        }
    }

    #[inline]
    pub const fn first_unfrozen_visible_order(&self) -> Option<usize> {
        if self.first_unfrozen_visible_order >= 0 {
            Some(self.first_unfrozen_visible_order as usize)
        } else {
            None
        }
    }

    // --- Single-column mutations with immediate mask sync ---

    /// Updates a column's enabled flag (also clearing visibility when disabled).
    /// Returns `true` if state changed.
    pub fn set_column_enabled(&mut self, col: usize, enabled: bool) -> bool {
        if col >= self.columns_count {
            return false;
        }
        if self.enabled_mask_by_index.get(col) == enabled {
            return false;
        }
        self.enabled_mask_by_index.set_value(col, enabled);
        if !enabled {
            self.visible_mask_by_index.clear(col);
            self.request_output_mask_by_index.clear(col);
            self.skip_items_mask_by_index.set(col);
        }
        self.rebuild_masks_from_order();
        self.generation = self.generation.wrapping_add(1);
        true
    }

    /// Updates a column's visible flag (clamped to `false` if column is disabled).
    /// Returns `true` if state changed.
    pub fn set_column_visible(&mut self, col: usize, visible: bool) -> bool {
        if col >= self.columns_count {
            return false;
        }
        let eff = visible && self.enabled_mask_by_index.get(col);
        if self.visible_mask_by_index.get(col) == eff {
            return false;
        }
        self.visible_mask_by_index.set_value(col, eff);
        self.request_output_mask_by_index
            .set_value(col, eff && !self.skip_items_mask_by_index.get(col));
        self.rebuild_masks_from_order();
        self.generation = self.generation.wrapping_add(1);
        true
    }

    /// Updates a column's hovered flag. Returns `true` if state changed.
    pub fn set_column_hovered(&mut self, col: usize, hovered: bool) -> bool {
        if col >= self.columns_count || self.hovered_mask_by_index.get(col) == hovered {
            return false;
        }
        self.hovered_mask_by_index.set_value(col, hovered);
        true
    }

    /// Updates a column's `skip_items` flag and keeps `request_output` synced.
    pub fn set_column_skip_items(&mut self, col: usize, skip: bool) -> bool {
        if col >= self.columns_count || self.skip_items_mask_by_index.get(col) == skip {
            return false;
        }
        self.skip_items_mask_by_index.set_value(col, skip);
        self.request_output_mask_by_index
            .set_value(col, !skip && self.visible_mask_by_index.get(col));
        true
    }

    /// Builds a [`ReorderConstraintConfig`] reflecting this cache's current state.
    pub fn reorder_constraints(&self) -> ReorderConstraintConfig {
        ReorderConstraintConfig {
            table_reorderable: self.table_flags.contains(TableFlags::REORDERABLE),
            freeze_cols_count: self.freeze_cols_count,
            allow_reorder_within_frozen: true,
            allow_reorder_within_pinned_right: true,
            allow_cross_freeze_boundary: false,
            respect_no_reorder_flag: true,
            require_enabled_target: false,
            no_reorder_mask: self.no_reorder_mask_by_index,
            pinned_left_mask: self.pinned_left_mask_by_index,
            pinned_right_mask: self.pinned_right_mask_by_index,
            enabled_mask: self.enabled_mask_by_index,
        }
    }

    /// Validates and applies a column reorder directly onto this cache.
    pub fn apply_validated_reorder(
        &mut self,
        column_index: usize,
        target_order: usize,
    ) -> Result<ValidatedReorder, ReorderValidationError> {
        let cfg = self.reorder_constraints();
        let validated = validate_reorder(&self.display_order, &cfg, column_index, target_order)?;
        self.display_order
            .move_order(validated.from_order, validated.to_order);
        self.rebuild_masks_from_order();
        self.generation = self.generation.wrapping_add(1);
        Ok(validated)
    }

    /// Swaps two display-order slots unconditionally and refreshes order masks.
    pub fn apply_display_order_swap(&mut self, order_a: usize, order_b: usize) -> bool {
        if self.display_order.swap_by_order(order_a, order_b) {
            self.rebuild_masks_from_order();
            self.generation = self.generation.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Pins `column_index` to `side`, repacks display order, and syncs masks.
    pub fn apply_pin(
        &mut self,
        column_index: usize,
        side: PinSide,
    ) -> Result<usize, ReorderValidationError> {
        let mut cfg = self.reorder_constraints();
        let new_order = apply_pin_column(&mut self.display_order, &mut cfg, column_index, side)?;
        self.pinned_left_mask_by_index = cfg.pinned_left_mask;
        self.pinned_right_mask_by_index = cfg.pinned_right_mask;
        self.rebuild_masks_from_order();
        self.generation = self.generation.wrapping_add(1);
        Ok(new_order)
    }

    /// Unpins `column_index` back into the unpinned zone and syncs masks.
    pub fn apply_unpin(&mut self, column_index: usize) -> Option<usize> {
        self.apply_pin(column_index, PinSide::None).ok()
    }

    // --- Fast zero-allocation iterators ---

    #[inline]
    pub const fn iter_enabled_by_index(&self) -> ColumnBitIter {
        self.enabled_mask_by_index.iter_ones()
    }

    #[inline]
    pub const fn iter_visible_by_index(&self) -> ColumnBitIter {
        self.visible_mask_by_index.iter_ones()
    }

    #[inline]
    pub const fn iter_hidden_by_index(&self) -> ColumnZeroBitIter {
        self.enabled_mask_by_index
            .iter_zeros_up_to(self.columns_count)
    }

    #[inline]
    pub const fn iter_frozen_by_index(&self) -> ColumnBitIter {
        self.frozen_mask_by_index.iter_ones()
    }

    #[inline]
    pub const fn iter_sorted_by_index(&self) -> ColumnBitIter {
        self.sorted_mask_by_index.iter_ones()
    }

    /// Iterates enabled column indices in display order via hardware bit-scanning.
    #[inline]
    pub fn iter_enabled_in_display_order(&self) -> MaskedOrderIndexIter<'_> {
        MaskedOrderIndexIter {
            bits: self.enabled_mask_by_order.iter_ones(),
            order_to_index: self.display_order.order_to_index_slice(),
        }
    }

    /// Iterates visible column indices in display order via hardware bit-scanning.
    #[inline]
    pub fn iter_visible_in_display_order(&self) -> MaskedOrderIndexIter<'_> {
        MaskedOrderIndexIter {
            bits: self.visible_mask_by_order.iter_ones(),
            order_to_index: self.display_order.order_to_index_slice(),
        }
    }

    /// Iterates frozen column indices in display order via hardware bit-scanning.
    #[inline]
    pub fn iter_frozen_in_display_order(&self) -> MaskedOrderIndexIter<'_> {
        MaskedOrderIndexIter {
            bits: self.frozen_mask_by_order.iter_ones(),
            order_to_index: self.display_order.order_to_index_slice(),
        }
    }

    /// Iterates unfrozen visible column indices in display order.
    #[inline]
    pub fn iter_unfrozen_visible_in_display_order(&self) -> MaskedOrderIndexIter<'_> {
        let mask = self.visible_mask_by_order.and_not(self.frozen_mask_by_order);
        MaskedOrderIndexIter {
            bits: mask.iter_ones(),
            order_to_index: self.display_order.order_to_index_slice(),
        }
    }

    /// Iterates sorted column indices ordered by `(sort_order, column_index)`.
    #[inline]
    pub fn iter_sorted_by_rank(&self) -> core::iter::Copied<core::slice::Iter<'_, usize>> {
        self.sorted_columns_by_rank.iter().copied()
    }

    /// Precomputed slice of enabled column indices in display order.
    #[inline]
    pub fn enabled_in_display_order(&self) -> &[usize] {
        &self.enabled_columns_in_order
    }

    /// Precomputed slice of visible column indices in display order.
    #[inline]
    pub fn visible_in_display_order(&self) -> &[usize] {
        &self.visible_columns_in_order
    }

    /// Precomputed slice of frozen column indices in display order.
    #[inline]
    pub fn frozen_in_display_order(&self) -> &[usize] {
        &self.frozen_columns_in_order
    }

    /// Precomputed slice of unfrozen visible column indices in display order.
    #[inline]
    pub fn unfrozen_visible_in_display_order(&self) -> &[usize] {
        &self.unfrozen_visible_columns_in_order
    }

    /// Precomputed slice of sorted column indices ordered by `(sort_order, column_index)`.
    #[inline]
    pub fn sorted_by_rank(&self) -> &[usize] {
        &self.sorted_columns_by_rank
    }

    // --- Display-order navigation ---

    /// Returns the next enabled column visually to the right of `col`.
    #[inline]
    pub fn next_enabled_column(&self, col: usize) -> Option<usize> {
        let ord = self.display_order.to_display_order(col)?;
        let next_ord = self.enabled_mask_by_order.next_set_after(ord)?;
        self.display_order.to_column_index(next_ord)
    }

    /// Returns the previous enabled column visually to the left of `col`.
    #[inline]
    pub fn prev_enabled_column(&self, col: usize) -> Option<usize> {
        let ord = self.display_order.to_display_order(col)?;
        let prev_ord = self.enabled_mask_by_order.prev_set_before(ord)?;
        self.display_order.to_column_index(prev_ord)
    }

    /// Returns the next visible column visually to the right of `col`.
    #[inline]
    pub fn next_visible_column(&self, col: usize) -> Option<usize> {
        let ord = self.display_order.to_display_order(col)?;
        let next_ord = self.visible_mask_by_order.next_set_after(ord)?;
        self.display_order.to_column_index(next_ord)
    }

    /// Returns the previous visible column visually to the left of `col`.
    #[inline]
    pub fn prev_visible_column(&self, col: usize) -> Option<usize> {
        let ord = self.display_order.to_display_order(col)?;
        let prev_ord = self.visible_mask_by_order.prev_set_before(ord)?;
        self.display_order.to_column_index(prev_ord)
    }

    /// Computes a bitmask delta between `self` and `other`.
    pub fn column_mask_diff(&self, other: &Self) -> ColumnCacheDiff {
        ColumnCacheDiff {
            enabled_changed: self.enabled_mask_by_index ^ other.enabled_mask_by_index,
            visible_changed: self.visible_mask_by_index ^ other.visible_mask_by_index,
            frozen_changed: self.frozen_mask_by_index ^ other.frozen_mask_by_index,
            sorted_changed: self.sorted_mask_by_index ^ other.sorted_mask_by_index,
            order_changed: !self.display_order.eq_mapping(&other.display_order),
        }
    }

    /// Verifies all internal cache invariants: bijection, `visible ⊆ enabled`,
    /// synchronized `*_by_order` masks, boundary indices, flat slices, pin zones,
    /// and sorted rank list consistency.
    pub fn validate(&self) -> Result<(), ColumnCacheError> {
        let n = self.columns_count;
        self.display_order.validate()?;
        if self.display_order.columns_count() != n {
            return Err(ColumnCacheError::LengthMismatch {
                expected: n,
                actual: self.display_order.columns_count(),
            });
        }
        validate_pin_layout(
            &self.display_order,
            &self.pinned_left_mask_by_index,
            &self.pinned_right_mask_by_index,
            self.freeze_cols_count,
        )?;

        // Check visible ⊆ enabled.
        let vis_minus_en = self
            .visible_mask_by_index
            .and_not(self.enabled_mask_by_index);
        if let Some(col) = vis_minus_en.first_set() {
            return Err(ColumnCacheError::VisibleWithoutEnabled { column_index: col });
        }

        // Check *_by_order mask synchronization.
        let checks: [(&'static str, ColumnBitmask256, ColumnBitmask256); 4] = [
            (
                "enabled",
                self.enabled_mask_by_index,
                self.enabled_mask_by_order,
            ),
            (
                "visible",
                self.visible_mask_by_index,
                self.visible_mask_by_order,
            ),
            (
                "frozen",
                self.frozen_mask_by_index,
                self.frozen_mask_by_order,
            ),
            (
                "sorted",
                self.sorted_mask_by_index,
                self.sorted_mask_by_order,
            ),
        ];
        for (name, by_idx, by_ord) in checks {
            let expected_ord = self.display_order.remap_mask_to_order(&by_idx);
            let diff = expected_ord ^ by_ord;
            if let Some(ord) = diff.first_set() {
                let col = self.display_order.to_column_index(ord).unwrap_or(ord);
                return Err(ColumnCacheError::MaskSyncMismatch {
                    mask_name: name,
                    column_index: col,
                    display_order: ord,
                });
            }
        }

        // Check key boundary indices.
        let exp_lme = self
            .enabled_mask_by_order
            .first_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);
        if self.left_most_enabled_order != exp_lme {
            return Err(ColumnCacheError::BoundaryMismatch {
                field: "left_most_enabled_order",
                expected: exp_lme,
                actual: self.left_most_enabled_order,
            });
        }
        let exp_rme = self
            .enabled_mask_by_order
            .last_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);
        if self.right_most_enabled_order != exp_rme {
            return Err(ColumnCacheError::BoundaryMismatch {
                field: "right_most_enabled_order",
                expected: exp_rme,
                actual: self.right_most_enabled_order,
            });
        }
        let exp_lmv = self
            .visible_mask_by_order
            .first_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);
        if self.left_most_visible_order != exp_lmv {
            return Err(ColumnCacheError::BoundaryMismatch {
                field: "left_most_visible_order",
                expected: exp_lmv,
                actual: self.left_most_visible_order,
            });
        }
        let exp_rmv = self
            .visible_mask_by_order
            .last_set()
            .map_or(INVALID_ORDER_INDEX, |o| o as i16);
        if self.right_most_visible_order != exp_rmv {
            return Err(ColumnCacheError::BoundaryMismatch {
                field: "right_most_visible_order",
                expected: exp_rmv,
                actual: self.right_most_visible_order,
            });
        }

        // Check flat cached slices against bit-scan iterators.
        if !self
            .enabled_columns_in_order
            .iter()
            .copied()
            .eq(self.iter_enabled_in_display_order())
        {
            return Err(ColumnCacheError::CachedListMismatch {
                list_name: "enabled_columns_in_order",
            });
        }
        if !self
            .visible_columns_in_order
            .iter()
            .copied()
            .eq(self.iter_visible_in_display_order())
        {
            return Err(ColumnCacheError::CachedListMismatch {
                list_name: "visible_columns_in_order",
            });
        }
        if !self
            .frozen_columns_in_order
            .iter()
            .copied()
            .eq(self.iter_frozen_in_display_order())
        {
            return Err(ColumnCacheError::CachedListMismatch {
                list_name: "frozen_columns_in_order",
            });
        }
        if !self
            .unfrozen_visible_columns_in_order
            .iter()
            .copied()
            .eq(self.iter_unfrozen_visible_in_display_order())
        {
            return Err(ColumnCacheError::CachedListMismatch {
                list_name: "unfrozen_visible_columns_in_order",
            });
        }

        // Check sorted rank list matches sorted_mask_by_index.
        let mut sorted_from_vec = ColumnBitmask256::EMPTY;
        for &col in &self.sorted_columns_by_rank {
            if col >= n || sorted_from_vec.get(col) {
                return Err(ColumnCacheError::SortedRankMismatch { column_index: col });
            }
            sorted_from_vec.set(col);
        }
        let rank_diff = sorted_from_vec ^ self.sorted_mask_by_index;
        if let Some(col) = rank_diff.first_set() {
            return Err(ColumnCacheError::SortedRankMismatch { column_index: col });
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

    fn make_cols(count: usize) -> Vec<ColumnMeta> {
        let mut cols = Vec::with_capacity(count);
        for i in 0..count {
            let mut c = ColumnMeta::new();
            c.user_id = Id(100 + i as u32);
            c.min_x = (i as f32) * 100.0;
            c.max_x = ((i + 1) as f32) * 100.0;
            c.width_given = 100.0;
            cols.push(c);
        }
        cols
    }

    // --- ColumnBitmask256 tests ---

    #[test]
    fn bitmask_empty_all_and_up_to() {
        assert!(ColumnBitmask256::EMPTY.is_empty());
        assert!(!ColumnBitmask256::EMPTY.any());
        assert_eq!(ColumnBitmask256::EMPTY.count_ones(), 0);
        assert_eq!(ColumnBitmask256::EMPTY.count_zeros(), 256);

        assert!(!ColumnBitmask256::ALL.is_empty());
        assert_eq!(ColumnBitmask256::ALL.count_ones(), 256);
        assert_eq!(ColumnBitmask256::ALL.first_set(), Some(0));
        assert_eq!(ColumnBitmask256::ALL.last_set(), Some(255));

        for boundary in [0usize, 1, 63, 64, 65, 127, 128, 191, 192, 255, 256, 300] {
            let m = ColumnBitmask256::all_set_up_to(boundary);
            let expected = boundary.min(256);
            assert_eq!(m.count_ones(), expected);
            if expected > 0 {
                assert!(m.get(0));
                assert!(m.get(expected - 1));
            }
            if expected < 256 {
                assert!(!m.get(expected));
            }
        }
    }

    #[test]
    fn bitmask_word_boundaries_and_oob_safety() {
        let mut m = ColumnBitmask256::new();
        for idx in [0usize, 63, 64, 127, 128, 191, 192, 255] {
            assert!(!m.get(idx));
            m.set(idx);
            assert!(m.get(idx));
            assert!(m.test(idx));
        }
        assert_eq!(m.count_ones(), 8);
        assert_eq!(m.first_set(), Some(0));
        assert_eq!(m.last_set(), Some(255));

        // Out-of-range operations are safe no-ops.
        m.set(256);
        m.set(usize::MAX);
        m.toggle(999);
        m.clear(500);
        assert!(!m.get(256));
        assert!(!m.get(usize::MAX));
        assert_eq!(m.count_ones(), 8);

        m.toggle(64);
        assert!(!m.get(64));
        m.set_value(64, true);
        assert!(m.get(64));
        m.clear(191);
        assert!(!m.get(191));
    }

    #[test]
    fn bitmask_ranges_swaps_and_bitwise_ops() {
        let mut a = ColumnBitmask256::new();
        a.fill_range(60, 132);
        assert_eq!(a.count_ones(), 72);
        assert!(!a.get(59));
        assert!(a.get(60));
        assert!(a.get(131));
        assert!(!a.get(132));

        a.clear_range(64, 128);
        assert_eq!(a.count_ones(), 8);

        a.swap_bits(60, 200);
        assert!(!a.get(60));
        assert!(a.get(200));

        let b = ColumnBitmask256::from_indices(&[1, 61, 200, 255]);
        assert_eq!((a & b).count_ones(), 2);
        assert_eq!((a | b).count_ones(), 10);
        assert_eq!((a ^ b).count_ones(), 8);
        assert!(a.intersects(&b));
        assert!(!(a & b).is_disjoint(&b));
        assert!((a & b).is_subset_of(&a));
        assert!((a & b).is_subset_of(&b));

        let mut c = a;
        c |= b;
        assert_eq!(c, a | b);
        c &= b;
        assert_eq!(c, b);
        c ^= b;
        assert_eq!(c, ColumnBitmask256::EMPTY);
        let mut d = a;
        d &= b;
        assert_eq!(d, a & b);
        d ^= b;
        assert_eq!(d, (a & b) ^ b);
        assert_eq!(!ColumnBitmask256::EMPTY, ColumnBitmask256::ALL);
    }

    #[test]
    fn bitmask_next_prev_and_double_ended_iter() {
        let indices = [0usize, 5, 63, 64, 130, 191, 192, 254, 255];
        let m = ColumnBitmask256::from_indices(&indices);

        let forward: Vec<usize> = m.iter_ones().collect();
        assert_eq!(forward, indices);

        let backward: Vec<usize> = m.iter_ones_rev().collect();
        let mut expected_rev = indices.to_vec();
        expected_rev.reverse();
        assert_eq!(backward, expected_rev);

        // Interleave next() and next_back() to confirm no overlap/double-yield.
        let mut it = m.iter_ones();
        assert_eq!(it.len(), 9);
        let mut interleaved = Vec::new();
        while let Some(f) = it.next() {
            interleaved.push(f);
            if let Some(b) = it.next_back() {
                interleaved.push(b);
            }
        }
        assert_eq!(interleaved, vec![0, 255, 5, 254, 63, 192, 64, 191, 130]);
        assert_eq!(it.len(), 0);
        assert_eq!(it.next(), None);
        assert_eq!(it.next_back(), None);

        assert_eq!(m.next_set_after(63), Some(64));
        assert_eq!(m.next_set_after(255), None);
        assert_eq!(m.prev_set_before(64), Some(63));
        assert_eq!(m.prev_set_before(0), None);
        assert_eq!(m.prev_set_before(500), Some(255));

        let zeros: Vec<usize> = m.iter_zeros_up_to(8).collect();
        assert_eq!(zeros, vec![1, 2, 3, 4, 6, 7]);
        assert_eq!(
            ColumnBitmask256::from_indices(&[0, 2, 7]).format_indices(),
            "{0,2,7}"
        );
    }

    // --- DisplayOrderMap tests ---

    #[test]
    fn display_order_identity_and_validation() {
        let map = DisplayOrderMap::identity(5);
        assert_eq!(map.columns_count(), 5);
        assert!(map.is_identity());
        assert!(map.is_valid());
        assert!(map.validate().is_ok());
        assert_eq!(map.first_column_index(), Some(0));
        assert_eq!(map.last_column_index(), Some(4));
        assert_eq!(map.next_in_display_order(2), Some(3));
        assert_eq!(map.prev_in_display_order(2), Some(1));
        assert_eq!(map.next_in_display_order(4), None);
        assert_eq!(map.prev_in_display_order(0), None);

        let err = DisplayOrderMap::try_from_display_orders(&[0, 1, 1]).unwrap_err();
        assert!(matches!(err, ColumnCacheError::DuplicateMapping { .. }));
        let err = DisplayOrderMap::try_from_display_orders(&[0, 5]).unwrap_err();
        assert!(matches!(err, ColumnCacheError::IndexOutOfRange { .. }));
        let err = DisplayOrderMap::from_order_to_index(&[0, 0]).unwrap_err();
        assert!(matches!(err, ColumnCacheError::DuplicateMapping { .. }));
    }

    #[test]
    fn display_order_repair_duplicates_negatives_and_oob() {
        let mut map = DisplayOrderMap::empty();
        // Col 0 wants 2, col 1 wants -1, col 2 wants 2 (dup), col 3 wants 99 (oob), col 4 wants 0.
        let repaired = map.apply_permutation_repair(&[2, -1, 2, 99, 0]);
        assert!(repaired);
        assert!(map.validate().is_ok());
        assert!(!map.is_identity());
        // Valid unique claims kept: col 0 -> 2, col 4 -> 0.
        assert_eq!(map.to_display_order(0), Some(2));
        assert_eq!(map.to_display_order(4), Some(0));
        // Remaining columns fill slots 1, 3, 4 in declaration order: col1->1, col2->3, col3->4.
        assert_eq!(map.to_display_order(1), Some(1));
        assert_eq!(map.to_display_order(2), Some(3));
        assert_eq!(map.to_display_order(3), Some(4));

        // Clean input needs no repair.
        assert!(!map.apply_permutation_repair(&[1, 0, 2]));
        assert!(map.validate().is_ok());
        assert_eq!(map.order_to_index_slice(), &[1, 0, 2]);
    }

    #[test]
    fn display_order_move_swap_and_slice_remap() {
        let mut map = DisplayOrderMap::identity(4);
        assert!(map.move_order(0, 2)); // [1, 2, 0, 3]
        assert_eq!(map.order_to_index_slice(), &[1, 2, 0, 3]);
        assert!(map.validate().is_ok());

        assert!(map.move_order(3, 1)); // [1, 3, 2, 0]
        assert_eq!(map.order_to_index_slice(), &[1, 3, 2, 0]);
        assert!(map.validate().is_ok());

        assert!(map.swap_by_index(1, 0)); // swap col 1 (ord 0) and col 0 (ord 3)
        assert_eq!(map.order_to_index_slice(), &[0, 3, 2, 1]);
        assert!(map.validate().is_ok());

        let decl_vals = [10, 20, 30, 40];
        let mut vis_vals = Vec::new();
        map.remap_slice(&decl_vals, &mut vis_vals);
        assert_eq!(vis_vals, vec![10, 40, 30, 20]);

        let mut roundtrip = Vec::new();
        map.unmap_slice(&vis_vals, &mut roundtrip);
        assert_eq!(roundtrip, decl_vals);

        let rev_iter: Vec<usize> = map.iter_display_order().rev().collect();
        assert_eq!(rev_iter, vec![1, 2, 3, 0]);
        let sub: Vec<usize> = map.iter_display_order_range(1, 3).collect();
        assert_eq!(sub, vec![3, 2]);
    }

    // --- Pinning & Reordering Validation tests ---

    #[test]
    fn reorder_validation_freeze_and_barriers() {
        let map = DisplayOrderMap::identity(6);
        let mut cfg = ReorderConstraintConfig::default();
        cfg.freeze_cols_count = 2;
        cfg.no_reorder_mask.set(4);

        // Moving inside frozen zone [0, 1] is permitted.
        assert!(validate_reorder(&map, &cfg, 0, 1).is_ok());
        // Crossing freeze boundary [0 -> 2] or [3 -> 1] is rejected.
        assert!(matches!(
            validate_reorder(&map, &cfg, 0, 2),
            Err(ReorderValidationError::CrossesFreezeBoundary { .. })
        ));
        assert!(matches!(
            validate_reorder(&map, &cfg, 3, 1),
            Err(ReorderValidationError::CrossesFreezeBoundary { .. })
        ));
        // Crossing NO_REORDER barrier at index 4 is rejected.
        assert!(matches!(
            validate_reorder(&map, &cfg, 2, 5),
            Err(ReorderValidationError::CrossesNoReorderBarrier {
                barrier_column_index: 4,
                barrier_order: 4
            })
        ));
        // Legal spans and clamping respect freeze and barriers.
        assert_eq!(legal_reorder_span(&map, &cfg, 2), Some((2, 3)));
        assert_eq!(clamp_reorder_target(&map, &cfg, 2, 5), Some(3));
        assert_eq!(clamp_reorder_target(&map, &cfg, 2, 0), Some(2));
        assert_eq!(legal_reorder_span(&map, &cfg, 4), Some((4, 4)));
        assert!(!can_move_column_dir(&map, &cfg, 2, -1));
        assert!(can_move_column_dir(&map, &cfg, 2, 1));
    }

    #[test]
    fn reorder_validation_table_flag_and_pin_zones() {
        let mut map = DisplayOrderMap::identity(5);
        let mut cfg = ReorderConstraintConfig::default();
        cfg.table_reorderable = false;
        assert_eq!(
            validate_reorder(&map, &cfg, 0, 1),
            Err(ReorderValidationError::TableNotReorderable)
        );
        cfg.table_reorderable = true;

        // Pin col 3 to left and col 1 to right.
        let pos3 = apply_pin_column(&mut map, &mut cfg, 3, PinSide::Left).unwrap();
        assert_eq!(pos3, 0);
        let pos1 = apply_pin_column(&mut map, &mut cfg, 1, PinSide::Right).unwrap();
        assert_eq!(pos1, 4);
        assert_eq!(map.order_to_index_slice(), &[3, 0, 2, 4, 1]);
        assert!(validate_pin_layout(&map, &cfg.pinned_left_mask, &cfg.pinned_right_mask, 0).is_ok());

        // Cannot drag unpinned col 0 into left-pinned or right-pinned zone.
        assert!(matches!(
            validate_reorder(&map, &cfg, 0, 0),
            Err(ReorderValidationError::CrossesPinBoundary { .. })
        ));
        assert!(matches!(
            validate_reorder(&map, &cfg, 0, 4),
            Err(ReorderValidationError::CrossesPinBoundary { .. })
        ));
        // Unpinned zone allows [1..=3].
        assert_eq!(legal_reorder_span(&map, &cfg, 0), Some((1, 3)));

        // Unpin col 3.
        assert!(unpin_column(&mut map, &mut cfg, 3).is_some());
        assert!(validate_pin_layout(&map, &cfg.pinned_left_mask, &cfg.pinned_right_mask, 0).is_ok());
    }

    // --- TableInstanceData & TableInstanceCache tests ---

    #[test]
    fn table_instance_data_two_frame_hover_and_metrics() {
        let mut inst = TableInstanceData::new(Id(42));
        assert_eq!(inst.table_instance_id, Id(42));
        assert_eq!(inst.hovered_row_last, -1);
        assert_eq!(inst.hovered_row_next, -1);

        inst.begin_frame(1);
        assert!(inst.is_first_frame);
        inst.set_hovered_row(7);
        inst.set_hovered_column(2);
        // Hover is visible on the next frame, not immediately.
        assert!(!inst.is_row_hovered(7));
        inst.end_frame(640.0, 400.0, 24.0, 52.0);
        assert!((inst.body_height() - 348.0).abs() < 1e-4);

        inst.begin_frame(2);
        assert!(!inst.is_first_frame);
        assert!(inst.is_row_hovered(7));
        assert!(inst.is_column_hovered(2));
        assert_eq!(inst.hovered_row_next, -1);

        inst.end_frame(f32::NAN, -10.0, 20.0, 20.0);
        assert_eq!(inst.last_outer_width, 0.0);
        assert_eq!(inst.last_outer_height, 0.0);

        let (dx, dy) = inst.update_scroll(15.0, 30.0);
        assert_eq!((dx, dy), (15.0, 30.0));
        let (dx2, dy2) = inst.update_scroll(10.0, 50.0);
        assert_eq!((dx2, dy2), (-5.0, 20.0));
        assert!(inst.has_height_changed(120.0, DEFAULT_HEIGHT_CHANGE_EPSILON));
        assert!(inst.is_stale(100, 10));
        assert!(!inst.is_stale(10, 10));
    }

    #[test]
    fn table_instance_cache_crud_and_prune() {
        let mut pool = TableInstanceCache::new();
        assert!(pool.is_empty());

        pool.get_or_create(Id(1)).begin_frame(10);
        pool.get_or_create(Id(2)).begin_frame(19);
        pool.get_or_create(Id(3)).begin_frame(20);
        assert_eq!(pool.len(), 3);

        // Id(1) is idle for 10 frames (> 5) and gets pruned.
        assert_eq!(pool.prune_stale(20, 5), 1);
        assert!(pool.get(Id(1)).is_none());
        assert!(pool.get(Id(2)).is_some());
        assert_eq!(pool.len(), 2);

        let removed = pool.remove(Id(2)).unwrap();
        assert_eq!(removed.table_instance_id, Id(2));
        assert_eq!(pool.len(), 1);
    }

    // --- TableColumnCache tests ---

    #[test]
    fn column_cache_rebuild_masks_boundaries_and_sorted_ranks() {
        let mut cols = make_cols(6);
        cols[1].is_enabled = false;
        cols[1].is_visible = false;
        cols[3].flags = TableColumnFlags::WIDTH_STRETCH;
        cols[4].flags = TableColumnFlags::WIDTH_STRETCH | TableColumnFlags::NO_REORDER;
        cols[5].sort_order = 0;
        cols[5].sort_direction = SortDirection::Ascending;
        cols[2].sort_order = 1;
        cols[2].sort_direction = SortDirection::Descending;

        let flags = TableFlags::REORDERABLE | TableFlags::HIDEABLE | TableFlags::SORTABLE;
        let mut cache = TableColumnCache::new();
        cache.rebuild(&cols, flags, 2);
        assert!(cache.validate().is_ok());

        assert_eq!(cache.columns_count(), 6);
        assert_eq!(cache.enabled_count(), 5);
        assert_eq!(cache.hidden_count(), 1);
        assert_eq!(cache.frozen_count(), 2);
        assert_eq!(cache.frozen_enabled_count(), 1); // only col 0 enabled in [0, 1]
        assert_eq!(cache.sorted_count(), 2);
        assert_eq!(cache.sorted_by_rank(), &[5, 2]);
        assert_eq!(cache.left_most_enabled_column(), Some(0));
        assert_eq!(cache.right_most_enabled_column(), Some(5));
        assert_eq!(cache.left_most_stretched_column(), Some(3));
        assert_eq!(cache.right_most_stretched_column(), Some(4));
        assert!(cache.is_left_most_enabled(0));
        assert!(cache.is_right_most_enabled(5));
        assert!(!cache.is_reorderable(4));
        assert!(cache.is_reorderable(3));

        let hidden: Vec<usize> = cache.iter_hidden_by_index().collect();
        assert_eq!(hidden, vec![1]);

        let enabled_ord: Vec<usize> = cache.iter_enabled_in_display_order().collect();
        assert_eq!(enabled_ord, vec![0, 2, 3, 4, 5]);
        assert_eq!(cache.next_enabled_column(0), Some(2));
        assert_eq!(cache.prev_enabled_column(2), Some(0));
    }

    #[test]
    fn column_cache_clip_visibility_keeps_frozen_visible() {
        let cols = make_cols(6); // x ranges: [0,100], [100,200], ..., [500,600]
        let mut cache = TableColumnCache::new();
        cache.rebuild(&cols, TableFlags::REORDERABLE, 1); // col 0 frozen

        // Viewport covers [350, 520] -> cols 3, 4, 5 overlap, plus frozen col 0.
        assert!(cache.update_clip_visibility(&cols, 350.0, 520.0));
        assert!(cache.validate().is_ok());

        let vis: Vec<usize> = cache.iter_visible_in_display_order().collect();
        assert_eq!(vis, vec![0, 3, 4, 5]);
        let unfrozen_vis: Vec<usize> = cache.iter_unfrozen_visible_in_display_order().collect();
        assert_eq!(unfrozen_vis, vec![3, 4, 5]);
        assert_eq!(cache.frozen_visible_count(), 1);
        assert_eq!(cache.unfrozen_visible_count(), 3);
        assert_eq!(cache.next_visible_column(0), Some(3));
        assert_eq!(cache.prev_visible_column(3), Some(0));

        // Second identical update reports no change.
        assert!(!cache.update_clip_visibility(&cols, 350.0, 520.0));
    }

    #[test]
    fn column_cache_reorder_pin_mutation_and_diff() {
        let cols = make_cols(5);
        let mut cache = TableColumnCache::new();
        cache.rebuild(&cols, TableFlags::REORDERABLE | TableFlags::HIDEABLE, 0);
        let before = cache.clone();

        // Valid reorder moves col 4 to slot 1.
        let r = cache.apply_validated_reorder(4, 1).unwrap();
        assert_eq!((r.from_order, r.to_order, r.direction), (4, 1, -1));
        assert_eq!(cache.display_order().order_to_index_slice(), &[0, 4, 1, 2, 3]);
        assert!(cache.validate().is_ok());

        // Pin col 2 to left and disable col 3.
        let new_ord = cache.apply_pin(2, PinSide::Left).unwrap();
        assert_eq!(new_ord, 0);
        assert!(cache.set_column_enabled(3, false));
        assert!(cache.validate().is_ok());

        let diff = cache.column_mask_diff(&before);
        assert!(diff.order_changed);
        assert!(diff.enabled_changed.get(3));
        assert!(diff.visible_changed.get(3));
        assert!(!diff.is_empty());

        // Invalid visibility enable on disabled column is clamped.
        assert!(!cache.set_column_visible(3, true));
        assert!(!cache.is_visible(3));

        // Sync instance data from cache.
        let mut inst = TableInstanceData::new(Id(99));
        inst.sync_from_cache(&cache, 1);
        assert_eq!(inst.columns_count_last, 5);
        assert_eq!(inst.enabled_count_last, 4);
        assert_eq!(inst.freeze_rows_last, 1);
    }

    #[test]
    fn column_cache_large_256_column_stress() {
        let mut cols = make_cols(MAX_TABLE_COLUMNS);
        for (i, col) in cols.iter_mut().enumerate() {
            col.is_enabled = i % 3 != 0;
            col.is_visible = col.is_enabled;
            col.display_order = (MAX_TABLE_COLUMNS - 1 - i) as i16;
        }
        let mut cache = TableColumnCache::new();
        cache.rebuild(&cols, TableFlags::REORDERABLE | TableFlags::HIDEABLE, 4);
        assert!(cache.validate().is_ok());
        assert_eq!(cache.columns_count(), 256);
        assert_eq!(cache.frozen_count(), 4);
        assert_eq!(
            cache.iter_enabled_in_display_order().count(),
            cache.enabled_count()
        );
        assert_eq!(
            cache.enabled_in_display_order(),
            cache
                .iter_enabled_in_display_order()
                .collect::<Vec<_>>()
                .as_slice()
        );
        // Verify reverse iteration matches forward reversed.
        let fwd: Vec<usize> = cache.iter_visible_in_display_order().collect();
        let rev: Vec<usize> = cache.iter_visible_in_display_order().rev().collect();
        let mut expected_rev = fwd.clone();
        expected_rev.reverse();
        assert_eq!(rev, expected_rev);
    }

    #[test]
    fn column_cache_validate_catches_corruption() {
        let cols = make_cols(4);
        let mut cache = TableColumnCache::new();
        cache.rebuild(&cols, TableFlags::REORDERABLE, 0);

        // Corrupt visible without enabled.
        cache.enabled_mask_by_index.clear(2);
        assert!(matches!(
            cache.validate(),
            Err(ColumnCacheError::VisibleWithoutEnabled { column_index: 2 })
        ));
        cache.enabled_mask_by_index.set(2);

        // Corrupt by_order sync.
        cache.enabled_mask_by_order.clear(1);
        assert!(matches!(
            cache.validate(),
            Err(ColumnCacheError::MaskSyncMismatch {
                mask_name: "enabled",
                ..
            })
        ));
        cache.rebuild_masks_from_order();
        assert!(cache.validate().is_ok());

        // Corrupt sorted rank list.
        cache.sorted_columns_by_rank.push(0);
        assert!(matches!(
            cache.validate(),
            Err(ColumnCacheError::SortedRankMismatch { column_index: 0 })
        ));
    }

    #[test]
    fn column_cache_error_and_reorder_error_display() {
        let e1 = ColumnCacheError::VisibleWithoutEnabled { column_index: 3 };
        assert!(format!("{e1}").contains('3'));
        let e2 = ReorderValidationError::CrossesFreezeBoundary {
            from_order: 0,
            to_order: 2,
            freeze_cols_count: 1,
        };
        assert!(format!("{e2}").contains("freeze"));
    }
}
