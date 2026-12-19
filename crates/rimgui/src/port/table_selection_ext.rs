// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Table row/cell range selection state machine, keyboard navigation,
//! header select-all checkbox synchronization, and clipboard serializers
//! (RFC 4180 CSV, TSV, and GitHub-Flavored Markdown).
//!
//! # Overview
//!
//! This module provides a standalone, zero-dependency selection engine suitable
//! for virtualized or retained tables:
//!
//! - [`CellCoord`] and [`CellRange`]: normalized `(row, col)` coordinates and
//!   inclusive rectangular regions with overflow-safe iterators.
//! - [`TableSelectionState`]: manages both [`TableSelectionMode::Row`] and
//!   [`TableSelectionMode::Cell`] selection with Excel/desktop-grade semantics:
//!   - Plain click replaces the selection and resets the anchor.
//!   - `Ctrl`-click toggles a single row/cell without disturbing others.
//!   - `Shift`-click / `Shift`+nav extends a contiguous range from the anchor,
//!     cleanly shrinking or reversing when moved back toward the anchor.
//!   - `Ctrl+Shift`-click / `Ctrl+Shift`+nav additively extends from the anchor
//!     while preserving previously selected disjoint items.
//!   - Header select-all checkbox tri-state synchronization
//!     ([`SelectAllCheckState`]: `Unchecked`, `Indeterminate`, `Checked`).
//!   - Keyboard navigation (`Up`/`Down`/`Left`/`Right`/`Home`/`End`/
//!     `PageUp`/`PageDown`/`SelectAll`/`Escape`/`Space`/`Enter`).
//!   - Row mutation helpers for sorting, inserting, and removing rows while
//!     keeping existing selections aligned.
//! - Clipboard serialization:
//!   - RFC 4180 CSV quoting ([`serialize_csv`], [`CsvOptions`]).
//!   - TSV serialization (RFC 4180 quoted or raw tab/newline sanitized).
//!   - GitHub-Flavored Markdown tables with column alignment, padding, pipe
//!     escaping, and newline replacement ([`serialize_markdown`],
//!     [`MarkdownOptions`]).

use core::cmp::{max, min};
use core::fmt;
use std::collections::BTreeSet;

// ---------------------------------------------------------------------------
// CellCoord
// ---------------------------------------------------------------------------

/// Zero-based `(row, col)` coordinate identifying a cell in a table grid.
///
/// Ordering is row-major (`row` first, then `col`), which matches natural
/// reading order and allows direct storage in a [`BTreeSet`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellCoord {
    /// Zero-based row index.
    pub row: usize,
    /// Zero-based column index.
    pub col: usize,
}

impl CellCoord {
    /// Creates a new cell coordinate at `(row, col)`.
    #[inline]
    pub const fn new(row: usize, col: usize) -> Self {
        Self { row, col }
    }

    /// Returns the top-left origin cell `(0, 0)`.
    #[inline]
    pub const fn origin() -> Self {
        Self { row: 0, col: 0 }
    }

    /// Returns a copy with `row` replaced.
    #[inline]
    pub const fn with_row(self, row: usize) -> Self {
        Self { row, col: self.col }
    }

    /// Returns a copy with `col` replaced.
    #[inline]
    pub const fn with_col(self, col: usize) -> Self {
        Self { row: self.row, col }
    }

    /// Returns `true` if this coordinate lies within `0..row_count` and
    /// `0..col_count`.
    #[inline]
    pub const fn is_within(self, row_count: usize, col_count: usize) -> bool {
        self.row < row_count && self.col < col_count
    }

    /// Clamps this coordinate into a `row_count × col_count` grid.
    ///
    /// Returns `None` if either dimension is zero.
    #[inline]
    pub const fn clamp(self, row_count: usize, col_count: usize) -> Option<Self> {
        if row_count == 0 || col_count == 0 {
            return None;
        }
        let max_row = row_count - 1;
        let max_col = col_count - 1;
        Some(Self {
            row: if self.row > max_row {
                max_row
            } else {
                self.row
            },
            col: if self.col > max_col {
                max_col
            } else {
                self.col
            },
        })
    }

    /// Applies a signed `(drow, dcol)` offset strictly within bounds.
    ///
    /// Returns `None` if the result would underflow, overflow, or fall outside
    /// `0..row_count` / `0..col_count`.
    #[inline]
    pub fn offset(self, drow: isize, dcol: isize, row_count: usize, col_count: usize) -> Option<Self> {
        let nr = checked_add_signed(self.row, drow)?;
        let nc = checked_add_signed(self.col, dcol)?;
        let next = Self::new(nr, nc);
        next.is_within(row_count, col_count).then_some(next)
    }

    /// Applies a signed `(drow, dcol)` offset and clamps the result into the
    /// `row_count × col_count` grid.
    ///
    /// Returns `None` if either dimension is zero.
    #[inline]
    pub fn offset_clamped(
        self,
        drow: isize,
        dcol: isize,
        row_count: usize,
        col_count: usize,
    ) -> Option<Self> {
        if row_count == 0 || col_count == 0 {
            return None;
        }
        let nr = saturating_add_signed(self.row, drow).min(row_count - 1);
        let nc = saturating_add_signed(self.col, dcol).min(col_count - 1);
        Some(Self::new(nr, nc))
    }

    /// Returns the Manhattan distance `|r1 - r2| + |c1 - c2|` between two
    /// coordinates using saturating arithmetic.
    #[inline]
    pub const fn manhattan_distance(self, other: Self) -> usize {
        self.row
            .abs_diff(other.row)
            .saturating_add(self.col.abs_diff(other.col))
    }
}

impl fmt::Display for CellCoord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.row, self.col)
    }
}

#[inline]
fn checked_add_signed(base: usize, delta: isize) -> Option<usize> {
    if delta >= 0 {
        base.checked_add(delta.unsigned_abs())
    } else {
        base.checked_sub(delta.unsigned_abs())
    }
}

#[inline]
fn saturating_add_signed(base: usize, delta: isize) -> usize {
    if delta >= 0 {
        base.saturating_add(delta.unsigned_abs())
    } else {
        base.saturating_sub(delta.unsigned_abs())
    }
}

// ---------------------------------------------------------------------------
// CellRange & Iterators
// ---------------------------------------------------------------------------

/// Normalized, inclusive rectangular range of cells in a table grid.
///
/// The invariant `start.row <= end.row && start.col <= end.col` is maintained
/// by all constructors.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CellRange {
    /// Top-left inclusive corner.
    pub start: CellCoord,
    /// Bottom-right inclusive corner.
    pub end: CellCoord,
}

impl CellRange {
    /// Creates a normalized rectangular range spanning both corners `a` and `b`.
    #[inline]
    pub fn new(a: CellCoord, b: CellCoord) -> Self {
        Self {
            start: CellCoord::new(min(a.row, b.row), min(a.col, b.col)),
            end: CellCoord::new(max(a.row, b.row), max(a.col, b.col)),
        }
    }

    /// Creates a 1×1 range containing only `cell`.
    #[inline]
    pub const fn single(cell: CellCoord) -> Self {
        Self {
            start: cell,
            end: cell,
        }
    }

    /// Creates a range spanning rows `a..=b` across all `col_count` columns.
    ///
    /// Returns `None` if `col_count == 0`.
    #[inline]
    pub fn row_span(a: usize, b: usize, col_count: usize) -> Option<Self> {
        if col_count == 0 {
            return None;
        }
        Some(Self {
            start: CellCoord::new(min(a, b), 0),
            end: CellCoord::new(max(a, b), col_count - 1),
        })
    }

    /// Creates a range spanning columns `a..=b` across all `row_count` rows.
    ///
    /// Returns `None` if `row_count == 0`.
    #[inline]
    pub fn col_span(a: usize, b: usize, row_count: usize) -> Option<Self> {
        if row_count == 0 {
            return None;
        }
        Some(Self {
            start: CellCoord::new(0, min(a, b)),
            end: CellCoord::new(row_count - 1, max(a, b)),
        })
    }

    /// Creates a range covering the entire `row_count × col_count` grid.
    ///
    /// Returns `None` if either dimension is zero.
    #[inline]
    pub const fn full(row_count: usize, col_count: usize) -> Option<Self> {
        if row_count == 0 || col_count == 0 {
            return None;
        }
        Some(Self {
            start: CellCoord::new(0, 0),
            end: CellCoord::new(row_count - 1, col_count - 1),
        })
    }

    /// Returns the smallest inclusive row index in the range.
    #[inline]
    pub const fn min_row(self) -> usize {
        self.start.row
    }

    /// Returns the largest inclusive row index in the range.
    #[inline]
    pub const fn max_row(self) -> usize {
        self.end.row
    }

    /// Returns the smallest inclusive column index in the range.
    #[inline]
    pub const fn min_col(self) -> usize {
        self.start.col
    }

    /// Returns the largest inclusive column index in the range.
    #[inline]
    pub const fn max_col(self) -> usize {
        self.end.col
    }

    /// Returns the top-left corner of the range.
    #[inline]
    pub const fn top_left(self) -> CellCoord {
        self.start
    }

    /// Returns the bottom-right corner of the range.
    #[inline]
    pub const fn bottom_right(self) -> CellCoord {
        self.end
    }

    /// Returns the top-right corner of the range.
    #[inline]
    pub const fn top_right(self) -> CellCoord {
        CellCoord::new(self.start.row, self.end.col)
    }

    /// Returns the bottom-left corner of the range.
    #[inline]
    pub const fn bottom_left(self) -> CellCoord {
        CellCoord::new(self.end.row, self.start.col)
    }

    /// Returns the number of rows covered by this range (saturating on extreme
    /// `0..=usize::MAX` bounds).
    #[inline]
    pub const fn row_count(self) -> usize {
        (self.end.row - self.start.row).saturating_add(1)
    }

    /// Returns the number of columns covered by this range (saturating on
    /// extreme `0..=usize::MAX` bounds).
    #[inline]
    pub const fn col_count(self) -> usize {
        (self.end.col - self.start.col).saturating_add(1)
    }

    /// Returns the total number of cells in the range as `u128` to prevent
    /// overflow on large indices.
    #[inline]
    pub const fn cell_count_u128(self) -> u128 {
        let rows = (self.end.row - self.start.row) as u128 + 1;
        let cols = (self.end.col - self.start.col) as u128 + 1;
        rows * cols
    }

    /// Returns the total number of cells in the range, saturating at
    /// `usize::MAX`.
    #[inline]
    pub fn cell_count(self) -> usize {
        let c = self.cell_count_u128();
        if c > usize::MAX as u128 {
            usize::MAX
        } else {
            c as usize
        }
    }

    /// Returns `true` if the range consists of exactly one cell.
    #[inline]
    pub const fn is_single(self) -> bool {
        self.start.row == self.end.row && self.start.col == self.end.col
    }

    /// Returns `true` if `cell` lies within this inclusive range.
    #[inline]
    pub const fn contains(self, cell: CellCoord) -> bool {
        cell.row >= self.start.row
            && cell.row <= self.end.row
            && cell.col >= self.start.col
            && cell.col <= self.end.col
    }

    /// Returns `true` if `row` lies within `min_row..=max_row`.
    #[inline]
    pub const fn contains_row(self, row: usize) -> bool {
        row >= self.start.row && row <= self.end.row
    }

    /// Returns `true` if `col` lies within `min_col..=max_col`.
    #[inline]
    pub const fn contains_col(self, col: usize) -> bool {
        col >= self.start.col && col <= self.end.col
    }

    /// Returns `true` if `self` and `other` share at least one cell.
    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        self.start.row <= other.end.row
            && other.start.row <= self.end.row
            && self.start.col <= other.end.col
            && other.start.col <= self.end.col
    }

    /// Returns the overlapping sub-range, or `None` if disjoint.
    #[inline]
    pub fn intersection(self, other: Self) -> Option<Self> {
        let r0 = max(self.start.row, other.start.row);
        let r1 = min(self.end.row, other.end.row);
        let c0 = max(self.start.col, other.start.col);
        let c1 = min(self.end.col, other.end.col);
        if r0 <= r1 && c0 <= c1 {
            Some(Self {
                start: CellCoord::new(r0, c0),
                end: CellCoord::new(r1, c1),
            })
        } else {
            None
        }
    }

    /// Returns the smallest bounding rectangle enclosing both ranges.
    #[inline]
    pub fn union_bounding(self, other: Self) -> Self {
        Self {
            start: CellCoord::new(
                min(self.start.row, other.start.row),
                min(self.start.col, other.start.col),
            ),
            end: CellCoord::new(
                max(self.end.row, other.end.row),
                max(self.end.col, other.end.col),
            ),
        }
    }

    /// Returns the smallest bounding rectangle enclosing `self` and `cell`.
    #[inline]
    pub fn expand_to_include(self, cell: CellCoord) -> Self {
        Self {
            start: CellCoord::new(min(self.start.row, cell.row), min(self.start.col, cell.col)),
            end: CellCoord::new(max(self.end.row, cell.row), max(self.end.col, cell.col)),
        }
    }

    /// Clamps this range to a `row_count × col_count` grid.
    ///
    /// Returns `None` if the grid is empty or the range lies completely outside
    /// the grid bounds.
    #[inline]
    pub fn clamp(self, row_count: usize, col_count: usize) -> Option<Self> {
        let bounds = Self::full(row_count, col_count)?;
        self.intersection(bounds)
    }

    /// Iterates over every inclusive row index in ascending order.
    #[inline]
    pub const fn iter_rows(self) -> IndexSpanIter {
        IndexSpanIter::new(self.start.row, self.end.row)
    }

    /// Iterates over every inclusive column index in ascending order.
    #[inline]
    pub const fn iter_cols(self) -> IndexSpanIter {
        IndexSpanIter::new(self.start.col, self.end.col)
    }

    /// Iterates over every cell in row-major order.
    #[inline]
    pub const fn iter_cells(self) -> CellRangeIter {
        CellRangeIter::new(self)
    }
}

impl fmt::Display for CellRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..={}", self.start, self.end)
    }
}

/// Overflow-safe inclusive iterator over `usize` indices.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct IndexSpanIter {
    next: usize,
    end: usize,
    done: bool,
}

impl IndexSpanIter {
    #[inline]
    const fn new(start: usize, end: usize) -> Self {
        Self {
            next: start,
            end,
            done: start > end,
        }
    }
}

impl Iterator for IndexSpanIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let val = self.next;
        if val == self.end {
            self.done = true;
        } else {
            self.next += 1;
        }
        Some(val)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.done {
            return (0, Some(0));
        }
        let diff = self.end - self.next;
        if let Some(len) = diff.checked_add(1) {
            (len, Some(len))
        } else {
            (usize::MAX, None)
        }
    }
}

impl DoubleEndedIterator for IndexSpanIter {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let val = self.end;
        if val == self.next {
            self.done = true;
        } else {
            self.end -= 1;
        }
        Some(val)
    }
}

/// Row-major, overflow-safe iterator over all [`CellCoord`] entries inside a
/// [`CellRange`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CellRangeIter {
    range: CellRange,
    cur_row: usize,
    cur_col: usize,
    done: bool,
}

impl CellRangeIter {
    #[inline]
    const fn new(range: CellRange) -> Self {
        Self {
            range,
            cur_row: range.start.row,
            cur_col: range.start.col,
            done: range.start.row > range.end.row || range.start.col > range.end.col,
        }
    }
}

impl Iterator for CellRangeIter {
    type Item = CellCoord;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let out = CellCoord::new(self.cur_row, self.cur_col);
        if self.cur_col < self.range.end.col {
            self.cur_col += 1;
        } else if self.cur_row < self.range.end.row {
            self.cur_row += 1;
            self.cur_col = self.range.start.col;
        } else {
            self.done = true;
        }
        Some(out)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.done {
            return (0, Some(0));
        }
        let cols_per_row = (self.range.end.col - self.range.start.col) as u128 + 1;
        let cur_row_rem = (self.range.end.col - self.cur_col) as u128 + 1;
        let rem_rows = (self.range.end.row - self.cur_row) as u128;
        let total = cur_row_rem + rem_rows * cols_per_row;
        if total <= usize::MAX as u128 {
            let n = total as usize;
            (n, Some(n))
        } else {
            (usize::MAX, None)
        }
    }
}

// ---------------------------------------------------------------------------
// Selection Mode, Modifiers, Flags, Header State & Navigation Types
// ---------------------------------------------------------------------------

/// Selection granularity for a [`TableSelectionState`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TableSelectionMode {
    /// Whole rows are selected and toggled as atomic units.
    #[default]
    Row = 0,
    /// Individual cells and rectangular cell ranges are selected.
    Cell = 1,
}

/// Keyboard modifier snapshot accompanying a pointer click or key event.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SelectionModifiers {
    /// Control (or Cmd on macOS) modifier is held.
    pub ctrl: bool,
    /// Shift modifier is held.
    pub shift: bool,
    /// Alt/Option modifier is held.
    pub alt: bool,
}

impl SelectionModifiers {
    /// No modifier keys pressed.
    pub const NONE: Self = Self {
        ctrl: false,
        shift: false,
        alt: false,
    };

    /// Only Ctrl/Cmd pressed (toggle / disjoint selection / jump).
    pub const CTRL: Self = Self {
        ctrl: true,
        shift: false,
        alt: false,
    };

    /// Only Shift pressed (contiguous range extension).
    pub const SHIFT: Self = Self {
        ctrl: false,
        shift: true,
        alt: false,
    };

    /// Both Ctrl/Cmd and Shift pressed (additive range extension).
    pub const CTRL_SHIFT: Self = Self {
        ctrl: true,
        shift: true,
        alt: false,
    };

    /// Creates modifiers from `ctrl` and `shift` flags (`alt = false`).
    #[inline]
    pub const fn new(ctrl: bool, shift: bool) -> Self {
        Self {
            ctrl,
            shift,
            alt: false,
        }
    }

    /// Creates modifiers from all three flags.
    #[inline]
    pub const fn from_flags(ctrl: bool, shift: bool, alt: bool) -> Self {
        Self { ctrl, shift, alt }
    }

    /// Returns `true` if no modifier keys are held.
    #[inline]
    pub const fn is_empty(self) -> bool {
        !self.ctrl && !self.shift && !self.alt
    }

    /// Returns `true` if only `ctrl` is held.
    #[inline]
    pub const fn is_ctrl_only(self) -> bool {
        self.ctrl && !self.shift
    }

    /// Returns `true` if only `shift` is held.
    #[inline]
    pub const fn is_shift_only(self) -> bool {
        self.shift && !self.ctrl
    }

    /// Returns `true` if both `ctrl` and `shift` are held.
    #[inline]
    pub const fn is_ctrl_shift(self) -> bool {
        self.ctrl && self.shift
    }
}

/// Tri-state visual state of a table header "select all" checkbox.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SelectAllCheckState {
    /// Zero items are selected (or the table is empty).
    #[default]
    Unchecked = 0,
    /// Strictly between `0` and `total` items are selected.
    Indeterminate = 1,
    /// Every item in the non-empty table is selected.
    Checked = 2,
}

impl SelectAllCheckState {
    /// Computes the tri-state value from `(selected, total)` counts.
    #[inline]
    pub const fn from_counts(selected: u128, total: u128) -> Self {
        if total == 0 || selected == 0 {
            Self::Unchecked
        } else if selected >= total {
            Self::Checked
        } else {
            Self::Indeterminate
        }
    }

    /// Returns `true` if fully checked.
    #[inline]
    pub const fn is_checked(self) -> bool {
        matches!(self, Self::Checked)
    }

    /// Returns `true` if partially selected (indeterminate).
    #[inline]
    pub const fn is_indeterminate(self) -> bool {
        matches!(self, Self::Indeterminate)
    }

    /// Returns `true` if nothing is selected.
    #[inline]
    pub const fn is_unchecked(self) -> bool {
        matches!(self, Self::Unchecked)
    }

    /// Returns `true` if clicking the checkbox should select all items
    /// (standard UX: both `Unchecked` and `Indeterminate` promote to `Checked`,
    /// while `Checked` clears all).
    #[inline]
    pub const fn next_click_selects_all(self) -> bool {
        !matches!(self, Self::Checked)
    }
}

/// Summary returned by interactive selection operations.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectionChange {
    /// `true` if the set of selected rows/cells changed.
    pub changed: bool,
    /// `true` if the focus/cursor coordinate changed.
    pub focus_moved: bool,
    /// `true` if the range anchor coordinate changed.
    pub anchor_moved: bool,
    /// Number of selected items after the operation (rows in Row mode, cells
    /// in Cell mode).
    pub selected_count: usize,
}

/// Logical keyboard navigation keys handled by [`TableSelectionState::handle_key`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TableNavKey {
    /// Move up by one row.
    Up = 0,
    /// Move down by one row.
    Down = 1,
    /// Move left by one column.
    Left = 2,
    /// Move right by one column.
    Right = 3,
    /// Jump to start of row (or start of table with `Ctrl`).
    Home = 4,
    /// Jump to end of row (or end of table with `Ctrl`).
    End = 5,
    /// Move up by [`NavConfig::page_size`] rows.
    PageUp = 6,
    /// Move down by [`NavConfig::page_size`] rows.
    PageDown = 7,
    /// Select all (`Ctrl+A`).
    SelectAll = 8,
    /// Clear selection (`Escape`).
    Escape = 9,
    /// Toggle focused item (`Ctrl+Space`), select row (`Shift+Space`), or
    /// select focused item (`Space`).
    Space = 10,
    /// Commit / select focused item (`Enter`).
    Enter = 11,
}

/// Behavioral configuration for [`TableSelectionState`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NavConfig {
    /// Number of rows stepped by [`TableNavKey::PageUp`] and
    /// [`TableNavKey::PageDown`]. Zero is treated as `1`.
    pub page_size: usize,
    /// Wrap horizontally from the last column to the first and vice versa.
    pub wrap_horizontal: bool,
    /// Wrap vertically from the last row to the first and vice versa.
    pub wrap_vertical: bool,
    /// Allow selecting more than one row/cell simultaneously.
    pub allow_multi_select: bool,
    /// Allow `SelectAll` (`Ctrl+A` / header checkbox select-all).
    pub allow_select_all: bool,
    /// Clear selection when [`TableNavKey::Escape`] is pressed.
    pub clear_on_escape: bool,
    /// In Row mode, allow `Left`/`Right` arrow keys to move `focus.col`
    /// across columns while keeping the focused row selected.
    pub track_focus_col_in_row_mode: bool,
}

impl Default for NavConfig {
    fn default() -> Self {
        Self {
            page_size: 10,
            wrap_horizontal: false,
            wrap_vertical: false,
            allow_multi_select: true,
            allow_select_all: true,
            clear_on_escape: true,
            track_focus_col_in_row_mode: true,
        }
    }
}

/// Result of dispatching a [`TableNavKey`] through
/// [`TableSelectionState::handle_key`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct NavOutcome {
    /// `true` if the key event was consumed by the selection state machine.
    pub handled: bool,
    /// `true` if the selection set changed.
    pub selection_changed: bool,
    /// Current focus cell after processing the key.
    pub focus: Option<CellCoord>,
    /// `true` if the table view should scroll to keep `focus` visible.
    pub scroll_to_focus: bool,
}

/// Controls which rows and columns are emitted when exporting a sparse
/// cell-mode selection.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExportSpanMode {
    /// Emit only rows and columns that contain at least one selected cell.
    /// Empty intersections are serialized as `""` so columns remain aligned.
    #[default]
    Compact = 0,
    /// Emit every row in `min_row..=max_row` and every column in
    /// `min_col..=max_col` covering the selection bounding box.
    BoundingBox = 1,
}

// ---------------------------------------------------------------------------
// TableSelectionState
// ---------------------------------------------------------------------------

/// Stateful manager for table row or cell range selection, keyboard
/// navigation, header select-all checkbox sync, and clipboard export.
///
/// # Invariants
///
/// - Every row index in `selected_rows` satisfies `row < row_count`.
/// - Every cell in `selected_cells` satisfies `cell.row < row_count &&
///   cell.col < col_count`.
/// - `anchor` and `focus`, when `Some`, lie within the table dimensions
///   (with `col == 0` permitted in [`TableSelectionMode::Row`] when
///   `col_count == 0` and `row_count > 0`).
#[derive(Clone, Debug)]
pub struct TableSelectionState {
    row_count: usize,
    col_count: usize,
    mode: TableSelectionMode,
    config: NavConfig,
    anchor: Option<CellCoord>,
    focus: Option<CellCoord>,
    selected_rows: BTreeSet<usize>,
    selected_cells: BTreeSet<CellCoord>,
    /// Snapshot captured at the beginning of a Shift-extend sequence so
    /// sweeping back toward the anchor cleanly shrinks the range without
    /// losing previously Ctrl-toggled disjoint items.
    shift_base_rows: Option<BTreeSet<usize>>,
    shift_base_cells: Option<BTreeSet<CellCoord>>,
    /// Most recent Shift-selected range, if the last operation was a Shift
    /// range extension.
    active_range: Option<CellRange>,
}

impl Default for TableSelectionState {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl TableSelectionState {
    /// Creates a new selection state in [`TableSelectionMode::Row`] mode.
    pub fn new(row_count: usize, col_count: usize) -> Self {
        Self {
            row_count,
            col_count,
            mode: TableSelectionMode::Row,
            config: NavConfig::default(),
            anchor: None,
            focus: None,
            selected_rows: BTreeSet::new(),
            selected_cells: BTreeSet::new(),
            shift_base_rows: None,
            shift_base_cells: None,
            active_range: None,
        }
    }

    /// Creates a new selection state configured for whole-row selection.
    pub fn row_mode(row_count: usize, col_count: usize) -> Self {
        Self::new(row_count, col_count)
    }

    /// Creates a new selection state configured for individual cell and
    /// rectangular range selection.
    pub fn cell_mode(row_count: usize, col_count: usize) -> Self {
        let mut s = Self::new(row_count, col_count);
        s.mode = TableSelectionMode::Cell;
        s
    }

    /// Builder-style configuration setter.
    pub fn with_config(mut self, config: NavConfig) -> Self {
        self.config = config;
        self
    }

    /// Returns the active [`TableSelectionMode`].
    #[inline]
    pub const fn mode(&self) -> TableSelectionMode {
        self.mode
    }

    /// Returns a reference to the active [`NavConfig`].
    #[inline]
    pub const fn config(&self) -> &NavConfig {
        &self.config
    }

    /// Returns a mutable reference to the active [`NavConfig`].
    #[inline]
    pub fn config_mut(&mut self) -> &mut NavConfig {
        &mut self.config
    }

    /// Returns the current row count.
    #[inline]
    pub const fn row_count(&self) -> usize {
        self.row_count
    }

    /// Returns the current column count.
    #[inline]
    pub const fn col_count(&self) -> usize {
        self.col_count
    }

    /// Switches between [`TableSelectionMode::Row`] and
    /// [`TableSelectionMode::Cell`], preserving the selection semantics:
    ///
    /// - `Row -> Cell`: each selected row expands to all columns `0..col_count`.
    /// - `Cell -> Row`: every row containing at least one selected cell becomes
    ///   selected.
    pub fn set_mode(&mut self, mode: TableSelectionMode) {
        if self.mode == mode {
            return;
        }
        self.clear_shift_snapshot();
        match (self.mode, mode) {
            (TableSelectionMode::Row, TableSelectionMode::Cell) => {
                self.selected_cells.clear();
                if self.col_count > 0 {
                    for &row in &self.selected_rows {
                        for col in 0..self.col_count {
                            self.selected_cells.insert(CellCoord::new(row, col));
                        }
                    }
                }
                self.selected_rows.clear();
            }
            (TableSelectionMode::Cell, TableSelectionMode::Row) => {
                self.selected_rows.clear();
                for cell in &self.selected_cells {
                    self.selected_rows.insert(cell.row);
                }
                self.selected_cells.clear();
            }
            _ => {}
        }
        self.mode = mode;
        self.clamp_cursors();
    }

    /// Updates table dimensions, pruning out-of-bounds selections and clamping
    /// `anchor`/`focus` into the new grid.
    pub fn set_dimensions(&mut self, row_count: usize, col_count: usize) {
        if self.row_count == row_count && self.col_count == col_count {
            return;
        }
        self.row_count = row_count;
        self.col_count = col_count;
        self.selected_rows.retain(|&r| r < row_count);
        self.selected_cells
            .retain(|c| c.row < row_count && c.col < col_count);
        self.clear_shift_snapshot();
        self.clamp_cursors();
    }

    /// Returns the anchor coordinate used as the fixed endpoint of Shift-range
    /// extensions.
    #[inline]
    pub const fn anchor(&self) -> Option<CellCoord> {
        self.anchor
    }

    /// Returns the active keyboard focus / cursor coordinate.
    #[inline]
    pub const fn focus(&self) -> Option<CellCoord> {
        self.focus
    }

    /// Explicitly sets the anchor coordinate (clamped if needed; ignored if out
    /// of bounds).
    pub fn set_anchor(&mut self, coord: Option<CellCoord>) {
        self.anchor = coord.and_then(|c| self.clamp_coord_for_mode(c));
        self.clear_shift_snapshot();
    }

    /// Explicitly sets the focus coordinate (clamped if needed; ignored if out
    /// of bounds).
    pub fn set_focus(&mut self, coord: Option<CellCoord>) {
        self.focus = coord.and_then(|c| self.clamp_coord_for_mode(c));
    }

    /// Returns the most recent Shift-extended [`CellRange`], if active.
    #[inline]
    pub const fn active_range(&self) -> Option<CellRange> {
        self.active_range
    }

    /// Returns `true` if no rows or cells are selected.
    #[inline]
    pub fn is_empty(&self) -> bool {
        match self.mode {
            TableSelectionMode::Row => self.selected_rows.is_empty(),
            TableSelectionMode::Cell => self.selected_cells.is_empty(),
        }
    }

    /// Returns the number of selected items in the current mode (rows in
    /// `Row` mode, cells in `Cell` mode).
    #[inline]
    pub fn selected_count(&self) -> usize {
        match self.mode {
            TableSelectionMode::Row => self.selected_rows.len(),
            TableSelectionMode::Cell => self.selected_cells.len(),
        }
    }

    /// Returns the number of rows that are selected (in `Row` mode) or contain
    /// at least one selected cell (in `Cell` mode).
    pub fn selected_row_count(&self) -> usize {
        match self.mode {
            TableSelectionMode::Row => self.selected_rows.len(),
            TableSelectionMode::Cell => {
                let mut count = 0usize;
                let mut last: Option<usize> = None;
                for c in &self.selected_cells {
                    if last != Some(c.row) {
                        count += 1;
                        last = Some(c.row);
                    }
                }
                count
            }
        }
    }

    /// Returns the number of selected cells across the table (in `Row` mode,
    /// `selected_rows.len() * col_count` saturating).
    #[inline]
    pub fn selected_cell_count(&self) -> usize {
        match self.mode {
            TableSelectionMode::Row => self.selected_rows.len().saturating_mul(self.col_count),
            TableSelectionMode::Cell => self.selected_cells.len(),
        }
    }

    /// Returns `true` if `row` is selected.
    ///
    /// In `Row` mode, checks membership in the selected-row set. In `Cell`
    /// mode, returns `true` only if *every* column in `row` is selected.
    #[inline]
    pub fn is_row_selected(&self, row: usize) -> bool {
        if row >= self.row_count {
            return false;
        }
        match self.mode {
            TableSelectionMode::Row => self.selected_rows.contains(&row),
            TableSelectionMode::Cell => self.is_row_fully_selected(row),
        }
    }

    /// Returns `true` if every cell in `row` is selected.
    pub fn is_row_fully_selected(&self, row: usize) -> bool {
        if row >= self.row_count {
            return false;
        }
        match self.mode {
            TableSelectionMode::Row => self.selected_rows.contains(&row),
            TableSelectionMode::Cell => {
                if self.col_count == 0 {
                    return false;
                }
                (0..self.col_count).all(|col| self.selected_cells.contains(&CellCoord::new(row, col)))
            }
        }
    }

    /// Returns `true` if at least one cell in `row` is selected.
    pub fn has_selection_in_row(&self, row: usize) -> bool {
        if row >= self.row_count {
            return false;
        }
        match self.mode {
            TableSelectionMode::Row => self.selected_rows.contains(&row),
            TableSelectionMode::Cell => {
                let start = CellCoord::new(row, 0);
                self.selected_cells
                    .range(start..)
                    .next()
                    .is_some_and(|c| c.row == row)
            }
        }
    }

    /// Returns `true` if every row in `col` is selected.
    pub fn is_col_fully_selected(&self, col: usize) -> bool {
        if col >= self.col_count || self.row_count == 0 {
            return false;
        }
        match self.mode {
            TableSelectionMode::Row => self.selected_rows.len() == self.row_count,
            TableSelectionMode::Cell => {
                (0..self.row_count).all(|row| self.selected_cells.contains(&CellCoord::new(row, col)))
            }
        }
    }

    /// Returns `true` if at least one cell in `col` is selected.
    pub fn has_selection_in_col(&self, col: usize) -> bool {
        if col >= self.col_count {
            return false;
        }
        match self.mode {
            TableSelectionMode::Row => !self.selected_rows.is_empty(),
            TableSelectionMode::Cell => self.selected_cells.iter().any(|c| c.col == col),
        }
    }

    /// Returns `true` if `coord` is selected.
    #[inline]
    pub fn is_cell_selected(&self, coord: CellCoord) -> bool {
        if coord.row >= self.row_count || coord.col >= self.col_count {
            return false;
        }
        match self.mode {
            TableSelectionMode::Row => self.selected_rows.contains(&coord.row),
            TableSelectionMode::Cell => self.selected_cells.contains(&coord),
        }
    }

    /// Returns `true` if every item in a non-empty table is selected.
    pub fn is_all_selected(&self) -> bool {
        self.select_all_checkbox_state().is_checked()
    }

    /// Returns the sorted list of selected rows (or rows containing at least
    /// one selected cell in `Cell` mode).
    pub fn selected_rows_vec(&self) -> Vec<usize> {
        match self.mode {
            TableSelectionMode::Row => self.selected_rows.iter().copied().collect(),
            TableSelectionMode::Cell => {
                let mut rows = Vec::new();
                let mut last: Option<usize> = None;
                for c in &self.selected_cells {
                    if last != Some(c.row) {
                        rows.push(c.row);
                        last = Some(c.row);
                    }
                }
                rows
            }
        }
    }

    /// Iterates over selected row indices in ascending order.
    ///
    /// Note: in [`TableSelectionMode::Row`] this yields every selected row; in
    /// [`TableSelectionMode::Cell`] it yields every row that is *fully*
    /// selected or use [`Self::selected_rows_vec`] for rows with any selected
    /// cell.
    pub fn selected_rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.selected_rows.iter().copied()
    }

    /// Iterates over selected cell coordinates in row-major order (for
    /// [`TableSelectionMode::Cell`]).
    pub fn selected_cells(&self) -> impl Iterator<Item = CellCoord> + '_ {
        self.selected_cells.iter().copied()
    }

    /// Returns a sorted row-major vector of all selected cells across both
    /// modes.
    pub fn selected_cells_vec(&self) -> Vec<CellCoord> {
        match self.mode {
            TableSelectionMode::Row => {
                let mut out =
                    Vec::with_capacity(self.selected_rows.len().saturating_mul(self.col_count));
                for &row in &self.selected_rows {
                    for col in 0..self.col_count {
                        out.push(CellCoord::new(row, col));
                    }
                }
                out
            }
            TableSelectionMode::Cell => self.selected_cells.iter().copied().collect(),
        }
    }

    /// Returns the smallest bounding [`CellRange`] covering all selected items,
    /// or `None` if nothing is selected (or `col_count == 0`).
    pub fn selected_bounds(&self) -> Option<CellRange> {
        if self.col_count == 0 {
            return None;
        }
        match self.mode {
            TableSelectionMode::Row => {
                let first = *self.selected_rows.iter().next()?;
                let last = *self.selected_rows.iter().next_back()?;
                CellRange::row_span(first, last, self.col_count)
            }
            TableSelectionMode::Cell => {
                let mut iter = self.selected_cells.iter();
                let first = *iter.next()?;
                let mut min_r = first.row;
                let mut max_r = first.row;
                let mut min_c = first.col;
                let mut max_c = first.col;
                for c in iter {
                    min_r = min(min_r, c.row);
                    max_r = max(max_r, c.row);
                    min_c = min(min_c, c.col);
                    max_c = max(max_c, c.col);
                }
                Some(CellRange {
                    start: CellCoord::new(min_r, min_c),
                    end: CellCoord::new(max_r, max_c),
                })
            }
        }
    }

    /// Merges contiguous selected row indices into inclusive `(start, end)`
    /// intervals in ascending order.
    pub fn coalesced_row_ranges(&self) -> Vec<(usize, usize)> {
        let rows = self.selected_rows_vec();
        let mut ranges = Vec::new();
        let mut iter = rows.into_iter();
        let Some(first) = iter.next() else {
            return ranges;
        };
        let mut start = first;
        let mut end = first;
        for row in iter {
            if row == end + 1 {
                end = row;
            } else {
                ranges.push((start, end));
                start = row;
                end = row;
            }
        }
        ranges.push((start, end));
        ranges
    }

    /// Coalesces selected cells into non-overlapping inclusive rectangles.
    ///
    /// First merges contiguous horizontal runs per row, then merges vertically
    /// adjacent runs with identical `(min_col, max_col)` spans.
    pub fn coalesced_cell_ranges(&self) -> Vec<CellRange> {
        if self.col_count == 0 {
            return Vec::new();
        }
        match self.mode {
            TableSelectionMode::Row => self
                .coalesced_row_ranges()
                .into_iter()
                .filter_map(|(r0, r1)| CellRange::row_span(r0, r1, self.col_count))
                .collect(),
            TableSelectionMode::Cell => {
                // Step 1: horizontal runs (row, col_start, col_end).
                let mut runs: Vec<(usize, usize, usize)> = Vec::new();
                for &cell in &self.selected_cells {
                    if let Some(last) = runs.last_mut() {
                        if last.0 == cell.row && cell.col == last.2 + 1 {
                            last.2 = cell.col;
                            continue;
                        }
                    }
                    runs.push((cell.row, cell.col, cell.col));
                }

                // Step 2: merge vertically adjacent identical column spans.
                let mut rects: Vec<CellRange> = Vec::new();
                for (row, c0, c1) in runs {
                    let mut merged = false;
                    for rect in rects.iter_mut().rev() {
                        if rect.end.row + 1 == row && rect.start.col == c0 && rect.end.col == c1 {
                            rect.end.row = row;
                            merged = true;
                            break;
                        }
                        if rect.end.row + 1 < row {
                            break;
                        }
                    }
                    if !merged {
                        rects.push(CellRange {
                            start: CellCoord::new(row, c0),
                            end: CellCoord::new(row, c1),
                        });
                    }
                }
                rects
            }
        }
    }

    // -----------------------------------------------------------------------
    // Header Select-All Checkbox Sync
    // -----------------------------------------------------------------------

    /// Returns the tri-state value for a header select-all checkbox.
    pub fn select_all_checkbox_state(&self) -> SelectAllCheckState {
        match self.mode {
            TableSelectionMode::Row => {
                SelectAllCheckState::from_counts(self.selected_rows.len() as u128, self.row_count as u128)
            }
            TableSelectionMode::Cell => {
                let total = (self.row_count as u128) * (self.col_count as u128);
                SelectAllCheckState::from_counts(self.selected_cells.len() as u128, total)
            }
        }
    }

    /// Handles a click on the header select-all checkbox:
    ///
    /// - `Checked` -> clears all selections.
    /// - `Unchecked` or `Indeterminate` -> selects all items (when allowed).
    ///
    /// Returns `true` if the selection changed.
    pub fn on_select_all_checkbox_clicked(&mut self) -> bool {
        if self.select_all_checkbox_state().next_click_selects_all() {
            self.select_all()
        } else {
            self.clear()
        }
    }

    /// Synchronizes selection directly with an external boolean checkbox value.
    ///
    /// Returns `true` if the selection changed.
    pub fn sync_select_all_checkbox(&mut self, checked: bool) -> bool {
        if checked {
            self.select_all()
        } else {
            self.clear()
        }
    }

    // -----------------------------------------------------------------------
    // Selection Mutations (Plain, Ctrl-Toggle, Shift-Extend, Select-All)
    // -----------------------------------------------------------------------

    /// Clears all selected items. Returns `true` if the selection was non-empty.
    pub fn clear(&mut self) -> bool {
        self.clear_shift_snapshot();
        match self.mode {
            TableSelectionMode::Row => {
                if self.selected_rows.is_empty() {
                    return false;
                }
                self.selected_rows.clear();
                true
            }
            TableSelectionMode::Cell => {
                if self.selected_cells.is_empty() {
                    return false;
                }
                self.selected_cells.clear();
                true
            }
        }
    }

    /// Selects every row or cell in the table (respecting
    /// `config.allow_select_all` and `config.allow_multi_select`).
    ///
    /// Returns `true` if the selection changed.
    pub fn select_all(&mut self) -> bool {
        if !self.config.allow_select_all || !self.config.allow_multi_select {
            return false;
        }
        if self.row_count == 0 {
            return false;
        }
        self.clear_shift_snapshot();
        match self.mode {
            TableSelectionMode::Row => {
                if self.selected_rows.len() == self.row_count {
                    return false;
                }
                self.selected_rows.extend(0..self.row_count);
                if self.anchor.is_none() {
                    self.anchor = Some(CellCoord::new(0, 0));
                }
                if self.focus.is_none() {
                    self.focus = Some(CellCoord::new(0, 0));
                }
                true
            }
            TableSelectionMode::Cell => {
                if self.col_count == 0 {
                    return false;
                }
                let total = (self.row_count as u128) * (self.col_count as u128);
                if self.selected_cells.len() as u128 == total {
                    return false;
                }
                for row in 0..self.row_count {
                    for col in 0..self.col_count {
                        self.selected_cells.insert(CellCoord::new(row, col));
                    }
                }
                if self.anchor.is_none() {
                    self.anchor = Some(CellCoord::new(0, 0));
                }
                if self.focus.is_none() {
                    self.focus = Some(CellCoord::new(0, 0));
                }
                true
            }
        }
    }

    /// Inverts the selection across the entire grid (respecting
    /// `allow_multi_select`).
    ///
    /// Returns `true` if the selection changed.
    pub fn invert_selection(&mut self) -> bool {
        if !self.config.allow_multi_select || self.row_count == 0 {
            return false;
        }
        self.clear_shift_snapshot();
        match self.mode {
            TableSelectionMode::Row => {
                let mut next = BTreeSet::new();
                for row in 0..self.row_count {
                    if !self.selected_rows.contains(&row) {
                        next.insert(row);
                    }
                }
                if next == self.selected_rows {
                    return false;
                }
                self.selected_rows = next;
                true
            }
            TableSelectionMode::Cell => {
                if self.col_count == 0 {
                    return false;
                }
                let mut next = BTreeSet::new();
                for row in 0..self.row_count {
                    for col in 0..self.col_count {
                        let c = CellCoord::new(row, col);
                        if !self.selected_cells.contains(&c) {
                            next.insert(c);
                        }
                    }
                }
                if next == self.selected_cells {
                    return false;
                }
                self.selected_cells = next;
                true
            }
        }
    }

    /// Processes a pointer click on `row` with `mods`.
    ///
    /// Equivalent to [`Self::select_row`].
    #[inline]
    pub fn click_row(&mut self, row: usize, mods: SelectionModifiers) -> SelectionChange {
        self.select_row(row, mods)
    }

    /// Selects `row` according to `mods`:
    ///
    /// - Plain click: selects only `row`, resets `anchor` & `focus`.
    /// - `Ctrl`: toggles `row` (when multi-select is allowed), updates `anchor`
    ///   & `focus`.
    /// - `Shift`: extends contiguous range from `anchor.row` to `row`.
    /// - `Ctrl+Shift`: additively extends from `anchor.row` to `row`, keeping
    ///   prior disjoint selections.
    pub fn select_row(&mut self, row: usize, mods: SelectionModifiers) -> SelectionChange {
        if row >= self.row_count {
            return self.unchanged();
        }
        let col = self.focus.map_or(0, |f| {
            if self.col_count == 0 {
                0
            } else {
                f.col.min(self.col_count - 1)
            }
        });
        let target = CellCoord::new(row, col);
        if self.mode == TableSelectionMode::Cell {
            return self.select_row_in_cell_mode(row, col, mods);
        }
        let prev_anchor = self.anchor;
        let prev_focus = self.focus;

        let changed = if !self.config.allow_multi_select {
            self.clear_shift_snapshot();
            let c = self.replace_with_single_row(row);
            self.anchor = Some(target);
            self.focus = Some(target);
            c
        } else if mods.is_shift_only() {
            let anchor_row = self.anchor.map_or(row, |a| a.row.min(self.row_count - 1));
            if self.anchor.is_none() {
                self.anchor = Some(CellCoord::new(anchor_row, col));
            }
            let c = self.apply_shift_row_range(anchor_row, row, false);
            self.focus = Some(target);
            c
        } else if mods.is_ctrl_shift() {
            let anchor_row = self.anchor.map_or(row, |a| a.row.min(self.row_count - 1));
            if self.anchor.is_none() {
                self.anchor = Some(CellCoord::new(anchor_row, col));
            }
            let c = self.apply_shift_row_range(anchor_row, row, true);
            self.focus = Some(target);
            c
        } else if mods.is_ctrl_only() {
            self.clear_shift_snapshot();
            let c = self.toggle_row(row);
            self.anchor = Some(target);
            self.focus = Some(target);
            c
        } else {
            self.clear_shift_snapshot();
            let c = self.replace_with_single_row(row);
            self.anchor = Some(target);
            self.focus = Some(target);
            c
        };

        SelectionChange {
            changed,
            focus_moved: self.focus != prev_focus,
            anchor_moved: self.anchor != prev_anchor,
            selected_count: self.selected_count(),
        }
    }

    fn select_row_in_cell_mode(
        &mut self,
        row: usize,
        focus_col: usize,
        mods: SelectionModifiers,
    ) -> SelectionChange {
        if self.col_count == 0 {
            return self.unchanged();
        }
        let prev_anchor = self.anchor;
        let prev_focus = self.focus;
        let target = CellCoord::new(row, focus_col);

        let changed = if !self.config.allow_multi_select {
            self.clear_shift_snapshot();
            let c = self.replace_with_single_cell(target);
            self.anchor = Some(target);
            self.focus = Some(target);
            c
        } else if mods.shift {
            let additive = mods.ctrl;
            let anchor_row = self.anchor.map_or(row, |a| a.row.min(self.row_count - 1));
            if self.anchor.is_none() {
                self.anchor = Some(CellCoord::new(anchor_row, 0));
            }
            let range = CellRange::row_span(anchor_row, row, self.col_count)
                .expect("col_count > 0 checked above");
            let c = self.apply_shift_cell_range(range, additive);
            self.focus = Some(target);
            c
        } else if mods.is_ctrl_only() {
            self.clear_shift_snapshot();
            let range = CellRange::row_span(row, row, self.col_count)
                .expect("col_count > 0 checked above");
            let all_selected = self.is_row_fully_selected(row);
            let c = if all_selected {
                self.deselect_range(range)
            } else {
                self.select_range(range, true)
            };
            self.anchor = Some(target);
            self.focus = Some(target);
            c
        } else {
            self.clear_shift_snapshot();
            let range = CellRange::row_span(row, row, self.col_count)
                .expect("col_count > 0 checked above");
            let c = self.select_range(range, false);
            self.anchor = Some(target);
            self.focus = Some(target);
            c
        };

        SelectionChange {
            changed,
            focus_moved: self.focus != prev_focus,
            anchor_moved: self.anchor != prev_anchor,
            selected_count: self.selected_count(),
        }
    }

    /// Processes a pointer click on `coord` with `mods`.
    ///
    /// Equivalent to [`Self::select_cell`].
    #[inline]
    pub fn click_cell(&mut self, coord: CellCoord, mods: SelectionModifiers) -> SelectionChange {
        self.select_cell(coord, mods)
    }

    /// Selects `coord` according to `mods` (or delegates to [`Self::select_row`]
    /// when in [`TableSelectionMode::Row`]).
    pub fn select_cell(&mut self, coord: CellCoord, mods: SelectionModifiers) -> SelectionChange {
        if coord.row >= self.row_count {
            return self.unchanged();
        }
        if self.mode == TableSelectionMode::Row {
            let mut change = self.select_row(coord.row, mods);
            if coord.col < self.col_count {
                let prev = self.focus;
                self.focus = Some(coord);
                change.focus_moved |= self.focus != prev;
            }
            return change;
        }
        if coord.col >= self.col_count {
            return self.unchanged();
        }

        let prev_anchor = self.anchor;
        let prev_focus = self.focus;

        let changed = if !self.config.allow_multi_select {
            self.clear_shift_snapshot();
            let c = self.replace_with_single_cell(coord);
            self.anchor = Some(coord);
            self.focus = Some(coord);
            c
        } else if mods.is_shift_only() {
            let anchor = self.anchor.unwrap_or(coord);
            if self.anchor.is_none() {
                self.anchor = Some(anchor);
            }
            let range = CellRange::new(anchor, coord);
            let c = self.apply_shift_cell_range(range, false);
            self.focus = Some(coord);
            c
        } else if mods.is_ctrl_shift() {
            let anchor = self.anchor.unwrap_or(coord);
            if self.anchor.is_none() {
                self.anchor = Some(anchor);
            }
            let range = CellRange::new(anchor, coord);
            let c = self.apply_shift_cell_range(range, true);
            self.focus = Some(coord);
            c
        } else if mods.is_ctrl_only() {
            self.clear_shift_snapshot();
            let c = self.toggle_cell(coord);
            self.anchor = Some(coord);
            self.focus = Some(coord);
            c
        } else {
            self.clear_shift_snapshot();
            let c = self.replace_with_single_cell(coord);
            self.anchor = Some(coord);
            self.focus = Some(coord);
            c
        };

        SelectionChange {
            changed,
            focus_moved: self.focus != prev_focus,
            anchor_moved: self.anchor != prev_anchor,
            selected_count: self.selected_count(),
        }
    }

    /// Selects an entire column according to `mods`.
    ///
    /// In [`TableSelectionMode::Row`], selects all rows if allowed and focuses
    /// column `col`.
    pub fn select_column(&mut self, col: usize, mods: SelectionModifiers) -> SelectionChange {
        if col >= self.col_count || self.row_count == 0 {
            return self.unchanged();
        }
        let prev_anchor = self.anchor;
        let prev_focus = self.focus;

        let changed = match self.mode {
            TableSelectionMode::Row => {
                self.clear_shift_snapshot();
                let c = if mods.is_ctrl_only() && self.is_all_selected() {
                    self.clear()
                } else {
                    self.select_all()
                };
                self.anchor = Some(CellCoord::new(0, col));
                self.focus = Some(CellCoord::new(0, col));
                c
            }
            TableSelectionMode::Cell => {
                if !self.config.allow_multi_select {
                    self.clear_shift_snapshot();
                    let target = CellCoord::new(0, col);
                    let c = self.replace_with_single_cell(target);
                    self.anchor = Some(target);
                    self.focus = Some(target);
                    c
                } else if mods.shift {
                    let anchor_col = self.anchor.map_or(col, |a| a.col.min(self.col_count - 1));
                    if self.anchor.is_none() {
                        self.anchor = Some(CellCoord::new(0, anchor_col));
                    }
                    let range = CellRange::col_span(anchor_col, col, self.row_count)
                        .expect("row_count > 0 checked above");
                    let c = self.apply_shift_cell_range(range, mods.ctrl);
                    self.focus = Some(CellCoord::new(0, col));
                    c
                } else if mods.is_ctrl_only() {
                    self.clear_shift_snapshot();
                    let range = CellRange::col_span(col, col, self.row_count)
                        .expect("row_count > 0 checked above");
                    let c = if self.is_col_fully_selected(col) {
                        self.deselect_range(range)
                    } else {
                        self.select_range(range, true)
                    };
                    self.anchor = Some(CellCoord::new(0, col));
                    self.focus = Some(CellCoord::new(0, col));
                    c
                } else {
                    self.clear_shift_snapshot();
                    let range = CellRange::col_span(col, col, self.row_count)
                        .expect("row_count > 0 checked above");
                    let c = self.select_range(range, false);
                    self.anchor = Some(CellCoord::new(0, col));
                    self.focus = Some(CellCoord::new(0, col));
                    c
                }
            }
        };

        SelectionChange {
            changed,
            focus_moved: self.focus != prev_focus,
            anchor_moved: self.anchor != prev_anchor,
            selected_count: self.selected_count(),
        }
    }

    /// Toggles selection membership for `row` without modifying `anchor` or
    /// `focus`. Returns `false` if `row` is out of bounds or multi-select
    /// forbids adding a second item.
    pub fn toggle_row(&mut self, row: usize) -> bool {
        if row >= self.row_count {
            return false;
        }
        self.clear_shift_snapshot();
        match self.mode {
            TableSelectionMode::Row => {
                if self.selected_rows.contains(&row) {
                    self.selected_rows.remove(&row);
                    true
                } else if !self.config.allow_multi_select && !self.selected_rows.is_empty() {
                    self.selected_rows.clear();
                    self.selected_rows.insert(row);
                    true
                } else {
                    self.selected_rows.insert(row)
                }
            }
            TableSelectionMode::Cell => {
                if self.col_count == 0 {
                    return false;
                }
                let range = CellRange::row_span(row, row, self.col_count)
                    .expect("col_count > 0 checked above");
                if self.is_row_fully_selected(row) {
                    self.deselect_range(range)
                } else {
                    self.select_range(range, self.config.allow_multi_select)
                }
            }
        }
    }

    /// Toggles selection membership for `coord` without modifying `anchor` or
    /// `focus`.
    pub fn toggle_cell(&mut self, coord: CellCoord) -> bool {
        if coord.row >= self.row_count || coord.col >= self.col_count {
            return false;
        }
        if self.mode == TableSelectionMode::Row {
            return self.toggle_row(coord.row);
        }
        self.clear_shift_snapshot();
        if self.selected_cells.contains(&coord) {
            self.selected_cells.remove(&coord);
            true
        } else if !self.config.allow_multi_select && !self.selected_cells.is_empty() {
            self.selected_cells.clear();
            self.selected_cells.insert(coord);
            true
        } else {
            self.selected_cells.insert(coord)
        }
    }

    /// Explicitly removes `row` from the selection. Returns `true` if changed.
    pub fn deselect_row(&mut self, row: usize) -> bool {
        if row >= self.row_count {
            return false;
        }
        self.clear_shift_snapshot();
        match self.mode {
            TableSelectionMode::Row => self.selected_rows.remove(&row),
            TableSelectionMode::Cell => {
                let mut changed = false;
                for col in 0..self.col_count {
                    changed |= self.selected_cells.remove(&CellCoord::new(row, col));
                }
                changed
            }
        }
    }

    /// Explicitly removes `coord` from the selection. Returns `true` if
    /// changed.
    pub fn deselect_cell(&mut self, coord: CellCoord) -> bool {
        if coord.row >= self.row_count || coord.col >= self.col_count {
            return false;
        }
        if self.mode == TableSelectionMode::Row {
            return self.deselect_row(coord.row);
        }
        self.clear_shift_snapshot();
        self.selected_cells.remove(&coord)
    }

    /// Selects every row in `start_row..=end_row` (normalized & clamped).
    ///
    /// When `additive` is `false`, existing selections outside the range are
    /// cleared.
    pub fn select_row_range(&mut self, start_row: usize, end_row: usize, additive: bool) -> bool {
        if self.row_count == 0 {
            return false;
        }
        let r0 = min(start_row, end_row);
        let r1 = max(start_row, end_row);
        if r0 >= self.row_count {
            return false;
        }
        let r1 = r1.min(self.row_count - 1);
        self.clear_shift_snapshot();

        match self.mode {
            TableSelectionMode::Row => {
                let mut next = if additive && self.config.allow_multi_select {
                    self.selected_rows.clone()
                } else {
                    BTreeSet::new()
                };
                if !self.config.allow_multi_select {
                    next.clear();
                    next.insert(r0);
                } else {
                    for row in r0..=r1 {
                        next.insert(row);
                    }
                }
                let changed = next != self.selected_rows;
                self.selected_rows = next;
                changed
            }
            TableSelectionMode::Cell => {
                let Some(range) = CellRange::row_span(r0, r1, self.col_count) else {
                    return false;
                };
                self.select_range(range, additive)
            }
        }
    }

    /// Selects every cell within `range` (clamped to table bounds).
    ///
    /// When `additive` is `false`, existing selections outside the range are
    /// cleared. In [`TableSelectionMode::Row`], all rows intersecting `range`
    /// are selected.
    pub fn select_range(&mut self, range: CellRange, additive: bool) -> bool {
        let Some(clamped) = range.clamp(self.row_count, self.col_count) else {
            return false;
        };
        self.clear_shift_snapshot();
        match self.mode {
            TableSelectionMode::Row => {
                self.select_row_range(clamped.min_row(), clamped.max_row(), additive)
            }
            TableSelectionMode::Cell => {
                let mut next = if additive && self.config.allow_multi_select {
                    self.selected_cells.clone()
                } else {
                    BTreeSet::new()
                };
                if !self.config.allow_multi_select {
                    next.clear();
                    next.insert(clamped.start);
                } else {
                    for cell in clamped.iter_cells() {
                        next.insert(cell);
                    }
                }
                let changed = next != self.selected_cells;
                self.selected_cells = next;
                changed
            }
        }
    }

    /// Deselects every row/cell intersecting `range`. Returns `true` if the
    /// selection changed.
    pub fn deselect_range(&mut self, range: CellRange) -> bool {
        let Some(clamped) = range.clamp(self.row_count, self.col_count) else {
            return false;
        };
        self.clear_shift_snapshot();
        let mut changed = false;
        match self.mode {
            TableSelectionMode::Row => {
                for row in clamped.iter_rows() {
                    changed |= self.selected_rows.remove(&row);
                }
            }
            TableSelectionMode::Cell => {
                for cell in clamped.iter_cells() {
                    changed |= self.selected_cells.remove(&cell);
                }
            }
        }
        changed
    }

    // -----------------------------------------------------------------------
    // Row Lifecycle Helpers (Sort / Insert / Remove)
    // -----------------------------------------------------------------------

    /// Remaps selected row indices and cursors after sorting.
    ///
    /// `new_to_old[new_row] == old_row`: provides the original row index now
    /// displayed at `new_row`. Entries out of range are ignored.
    pub fn remap_rows_by_order(&mut self, new_to_old: &[usize]) {
        self.clear_shift_snapshot();
        let mut old_to_new = vec![None; self.row_count];
        for (new_row, &old_row) in new_to_old.iter().enumerate() {
            if old_row < old_to_new.len() && new_row < self.row_count {
                old_to_new[old_row] = Some(new_row);
            }
        }
        self.apply_old_to_new_map(&old_to_new);
    }

    /// Remaps selected row indices and cursors using a forward permutation
    /// `old_to_new[old_row] == new_row`.
    pub fn remap_rows_after_sort(&mut self, old_to_new: &[usize]) {
        self.clear_shift_snapshot();
        let map: Vec<Option<usize>> = old_to_new
            .iter()
            .map(|&n| (n < self.row_count).then_some(n))
            .collect();
        self.apply_old_to_new_map(&map);
    }

    fn apply_old_to_new_map(&mut self, old_to_new: &[Option<usize>]) {
        let map_row = |r: usize| old_to_new.get(r).copied().flatten();
        match self.mode {
            TableSelectionMode::Row => {
                self.selected_rows = self
                    .selected_rows
                    .iter()
                    .filter_map(|&r| map_row(r))
                    .collect();
            }
            TableSelectionMode::Cell => {
                self.selected_cells = self
                    .selected_cells
                    .iter()
                    .filter_map(|c| map_row(c.row).map(|nr| CellCoord::new(nr, c.col)))
                    .collect();
            }
        }
        self.anchor = self.anchor.and_then(|a| map_row(a.row).map(|nr| a.with_row(nr)));
        self.focus = self.focus.and_then(|f| map_row(f.row).map(|nr| f.with_row(nr)));
        self.clamp_cursors();
    }

    /// Shifts existing selections down after inserting `count` rows at `at`.
    pub fn insert_rows_at(&mut self, at: usize, count: usize) {
        if count == 0 {
            return;
        }
        let insert_at = at.min(self.row_count);
        self.row_count = self.row_count.saturating_add(count);
        self.clear_shift_snapshot();

        match self.mode {
            TableSelectionMode::Row => {
                self.selected_rows = self
                    .selected_rows
                    .iter()
                    .map(|&r| if r >= insert_at { r + count } else { r })
                    .collect();
            }
            TableSelectionMode::Cell => {
                self.selected_cells = self
                    .selected_cells
                    .iter()
                    .map(|c| {
                        let nr = if c.row >= insert_at {
                            c.row + count
                        } else {
                            c.row
                        };
                        CellCoord::new(nr, c.col)
                    })
                    .collect();
            }
        }
        self.anchor = self.anchor.map(|a| {
            if a.row >= insert_at {
                a.with_row(a.row + count)
            } else {
                a
            }
        });
        self.focus = self.focus.map(|f| {
            if f.row >= insert_at {
                f.with_row(f.row + count)
            } else {
                f
            }
        });
    }

    /// Removes the specified row indices and compacts remaining row indices
    /// downward. Duplicate or out-of-range entries in `removed` are ignored.
    pub fn remove_rows_at(&mut self, removed: &[usize]) {
        if removed.is_empty() || self.row_count == 0 {
            return;
        }
        let mut to_remove: Vec<usize> = removed
            .iter()
            .copied()
            .filter(|&r| r < self.row_count)
            .collect();
        if to_remove.is_empty() {
            return;
        }
        to_remove.sort_unstable();
        to_remove.dedup();
        self.clear_shift_snapshot();

        let new_row_count = self.row_count - to_remove.len();
        let remap = |r: usize| -> Option<usize> {
            if to_remove.binary_search(&r).is_ok() {
                None
            } else {
                let shift = to_remove.partition_point(|&x| x < r);
                Some(r - shift)
            }
        };

        match self.mode {
            TableSelectionMode::Row => {
                self.selected_rows = self
                    .selected_rows
                    .iter()
                    .filter_map(|&r| remap(r))
                    .collect();
            }
            TableSelectionMode::Cell => {
                self.selected_cells = self
                    .selected_cells
                    .iter()
                    .filter_map(|c| remap(c.row).map(|nr| CellCoord::new(nr, c.col)))
                    .collect();
            }
        }
        self.anchor = self.anchor.and_then(|a| remap(a.row).map(|nr| a.with_row(nr)));
        self.focus = self.focus.and_then(|f| remap(f.row).map(|nr| f.with_row(nr)));
        self.row_count = new_row_count;
        self.clamp_cursors();
    }

    // -----------------------------------------------------------------------
    // Keyboard Navigation
    // -----------------------------------------------------------------------

    /// Processes a keyboard navigation or selection shortcut event.
    ///
    /// - Arrow keys / `Home` / `End` / `PageUp` / `PageDown`:
    ///   - Plain: moves focus, replaces selection, resets anchor.
    ///   - `Shift`: keeps anchor fixed and extends range to new focus.
    ///   - `Ctrl+Shift`: additively extends range from anchor to new focus.
    ///   - `Ctrl`: moves focus cursor without altering selection.
    /// - `SelectAll`: selects all rows/cells (if allowed).
    /// - `Escape`: clears selection (if `config.clear_on_escape`).
    /// - `Space`: toggles focused item with `Ctrl`, selects focused row with
    ///   `Shift`, or selects focused item when plain.
    /// - `Enter`: selects the focused item (plain or with modifiers).
    pub fn handle_key(&mut self, key: TableNavKey, mods: SelectionModifiers) -> NavOutcome {
        match key {
            TableNavKey::SelectAll => {
                let changed = self.select_all();
                return NavOutcome {
                    handled: self.config.allow_select_all && self.config.allow_multi_select,
                    selection_changed: changed,
                    focus: self.focus,
                    scroll_to_focus: false,
                };
            }
            TableNavKey::Escape => {
                if !self.config.clear_on_escape {
                    return NavOutcome::default();
                }
                let changed = self.clear();
                return NavOutcome {
                    handled: true,
                    selection_changed: changed,
                    focus: self.focus,
                    scroll_to_focus: false,
                };
            }
            TableNavKey::Space => return self.handle_space_key(mods),
            TableNavKey::Enter => {
                let Some(target) = self.ensure_focus() else {
                    return NavOutcome::default();
                };
                let change = match self.mode {
                    TableSelectionMode::Row => self.select_row(target.row, mods),
                    TableSelectionMode::Cell => self.select_cell(target, mods),
                };
                return NavOutcome {
                    handled: true,
                    selection_changed: change.changed,
                    focus: self.focus,
                    scroll_to_focus: true,
                };
            }
            _ => {}
        }

        if self.row_count == 0 {
            return NavOutcome::default();
        }
        if self.mode == TableSelectionMode::Cell && self.col_count == 0 {
            return NavOutcome::default();
        }

        let Some(cur) = self.focus.or(self.anchor).or_else(|| self.default_origin()) else {
            return NavOutcome::default();
        };
        let next = self.compute_nav_target(cur, key, mods);
        let Some(target) = next else {
            return NavOutcome::default();
        };

        // Ctrl without Shift moves the focus cursor only, leaving the current
        // selection untouched (standard desktop grid navigation).
        if mods.is_ctrl_only() {
            self.focus = Some(target);
            return NavOutcome {
                handled: true,
                selection_changed: false,
                focus: self.focus,
                scroll_to_focus: true,
            };
        }

        // In Row mode, plain Left/Right moves only the column cursor when
        // tracking focus columns is enabled (unless Shift is held).
        if self.mode == TableSelectionMode::Row
            && matches!(key, TableNavKey::Left | TableNavKey::Right)
            && !mods.shift
        {
            if !self.config.track_focus_col_in_row_mode {
                return NavOutcome::default();
            }
            self.focus = Some(target);
            return NavOutcome {
                handled: true,
                selection_changed: false,
                focus: self.focus,
                scroll_to_focus: true,
            };
        }

        // Apply movement with plain or Shift-extend semantics.
        let change = match self.mode {
            TableSelectionMode::Row => {
                if mods.shift && self.anchor.is_none() {
                    self.anchor = Some(cur);
                }
                let mut ch = self.select_row(target.row, mods);
                if self.col_count > 0 && self.config.track_focus_col_in_row_mode {
                    let prev = self.focus;
                    self.focus = Some(target);
                    ch.focus_moved |= self.focus != prev;
                }
                ch
            }
            TableSelectionMode::Cell => {
                if mods.shift && self.anchor.is_none() {
                    self.anchor = Some(cur);
                }
                self.select_cell(target, mods)
            }
        };

        NavOutcome {
            handled: true,
            selection_changed: change.changed,
            focus: self.focus,
            scroll_to_focus: true,
        }
    }

    fn handle_space_key(&mut self, mods: SelectionModifiers) -> NavOutcome {
        let Some(target) = self.ensure_focus() else {
            return NavOutcome::default();
        };
        if mods.is_shift_only() {
            // Shift+Space selects the entire row containing focus.
            let changed = match self.mode {
                TableSelectionMode::Row => {
                    self.select_row(target.row, SelectionModifiers::NONE).changed
                }
                TableSelectionMode::Cell => {
                    if let Some(range) = CellRange::row_span(target.row, target.row, self.col_count)
                    {
                        self.select_range(range, false)
                    } else {
                        false
                    }
                }
            };
            return NavOutcome {
                handled: true,
                selection_changed: changed,
                focus: self.focus,
                scroll_to_focus: true,
            };
        }
        if mods.is_ctrl_only() {
            let changed = match self.mode {
                TableSelectionMode::Row => self.toggle_row(target.row),
                TableSelectionMode::Cell => self.toggle_cell(target),
            };
            self.anchor = Some(target);
            return NavOutcome {
                handled: true,
                selection_changed: changed,
                focus: self.focus,
                scroll_to_focus: true,
            };
        }
        let change = match self.mode {
            TableSelectionMode::Row => self.select_row(target.row, SelectionModifiers::NONE),
            TableSelectionMode::Cell => self.select_cell(target, SelectionModifiers::NONE),
        };
        NavOutcome {
            handled: true,
            selection_changed: change.changed,
            focus: self.focus,
            scroll_to_focus: true,
        }
    }

    fn compute_nav_target(
        &self,
        cur: CellCoord,
        key: TableNavKey,
        mods: SelectionModifiers,
    ) -> Option<CellCoord> {
        let last_row = self.row_count.checked_sub(1)?;
        let last_col = self.col_count.saturating_sub(1);
        let page = max(1, self.config.page_size);

        let step_row = |row: usize, delta: isize| -> usize {
            if delta < 0 {
                let mag = delta.unsigned_abs();
                if row < mag {
                    if self.config.wrap_vertical && self.row_count > 0 {
                        last_row
                    } else {
                        0
                    }
                } else {
                    row - mag
                }
            } else {
                let mag = delta.unsigned_abs();
                let next = row.saturating_add(mag);
                if next > last_row {
                    if self.config.wrap_vertical && row == last_row {
                        0
                    } else {
                        last_row
                    }
                } else {
                    next
                }
            }
        };

        let step_col = |col: usize, delta: isize| -> usize {
            if self.col_count == 0 {
                return 0;
            }
            if delta < 0 {
                let mag = delta.unsigned_abs();
                if col < mag {
                    if self.config.wrap_horizontal {
                        last_col
                    } else {
                        0
                    }
                } else {
                    col - mag
                }
            } else {
                let mag = delta.unsigned_abs();
                let next = col.saturating_add(mag);
                if next > last_col {
                    if self.config.wrap_horizontal && col == last_col {
                        0
                    } else {
                        last_col
                    }
                } else {
                    next
                }
            }
        };

        let (nr, nc) = match key {
            TableNavKey::Up => (step_row(cur.row, -1), cur.col.min(last_col)),
            TableNavKey::Down => (step_row(cur.row, 1), cur.col.min(last_col)),
            TableNavKey::Left => (cur.row, step_col(cur.col, -1)),
            TableNavKey::Right => (cur.row, step_col(cur.col, 1)),
            TableNavKey::PageUp => (cur.row.saturating_sub(page), cur.col.min(last_col)),
            TableNavKey::PageDown => (cur.row.saturating_add(page).min(last_row), cur.col.min(last_col)),
            TableNavKey::Home => {
                if mods.ctrl || self.mode == TableSelectionMode::Row {
                    (0, 0)
                } else {
                    (cur.row, 0)
                }
            }
            TableNavKey::End => {
                if mods.ctrl || self.mode == TableSelectionMode::Row {
                    (last_row, last_col)
                } else {
                    (cur.row, last_col)
                }
            }
            TableNavKey::SelectAll
            | TableNavKey::Escape
            | TableNavKey::Space
            | TableNavKey::Enter => return None,
        };

        Some(CellCoord::new(nr, nc))
    }

    // -----------------------------------------------------------------------
    // Clipboard Export Integration
    // -----------------------------------------------------------------------

    /// Computes the ordered row and column indices to export for the current
    /// selection using [`ExportSpanMode`].
    pub fn export_plan(&self, span: ExportSpanMode) -> ExportPlan {
        match self.mode {
            TableSelectionMode::Row => ExportPlan {
                rows: self.selected_rows.iter().copied().collect(),
                cols: (0..self.col_count).collect(),
                cell_filtered: false,
            },
            TableSelectionMode::Cell => match span {
                ExportSpanMode::Compact => {
                    let mut row_set = BTreeSet::new();
                    let mut col_set = BTreeSet::new();
                    for &c in &self.selected_cells {
                        row_set.insert(c.row);
                        col_set.insert(c.col);
                    }
                    ExportPlan {
                        rows: row_set.into_iter().collect(),
                        cols: col_set.into_iter().collect(),
                        cell_filtered: true,
                    }
                }
                ExportSpanMode::BoundingBox => {
                    let Some(bounds) = self.selected_bounds() else {
                        return ExportPlan::empty();
                    };
                    ExportPlan {
                        rows: bounds.iter_rows().collect(),
                        cols: bounds.iter_cols().collect(),
                        cell_filtered: true,
                    }
                }
            },
        }
    }

    /// Exports the current selection as CSV using [`CsvOptions`].
    ///
    /// `headers` is optional (`&[]` omits headers even if
    /// `opts.include_headers` is `true`). `cell_fn(row, col)` supplies the
    /// formatted text for each table cell.
    pub fn export_csv<S, F>(
        &self,
        headers: &[&str],
        opts: &CsvOptions,
        mut cell_fn: F,
    ) -> String
    where
        S: AsRef<str>,
        F: FnMut(usize, usize) -> S,
    {
        self.export_csv_with_span(ExportSpanMode::Compact, headers, opts, &mut cell_fn)
    }

    /// Exports the current selection as CSV using an explicit
    /// [`ExportSpanMode`].
    pub fn export_csv_with_span<S, F>(
        &self,
        span: ExportSpanMode,
        headers: &[&str],
        opts: &CsvOptions,
        mut cell_fn: F,
    ) -> String
    where
        S: AsRef<str>,
        F: FnMut(usize, usize) -> S,
    {
        let plan = self.export_plan(span);
        if plan.is_empty() {
            return String::new();
        }
        let header_slice: Vec<&str> = if opts.include_headers && !headers.is_empty() {
            plan.cols
                .iter()
                .map(|&c| headers.get(c).copied().unwrap_or(""))
                .collect()
        } else {
            Vec::new()
        };
        let mut out = String::new();
        if !header_slice.is_empty() {
            write_csv_record(&mut out, &header_slice, opts);
            out.push_str(opts.line_ending.as_str());
        }
        for (ri, &row) in plan.rows.iter().enumerate() {
            for (ci, &col) in plan.cols.iter().enumerate() {
                if ci > 0 {
                    out.push(opts.delimiter);
                }
                if !plan.cell_filtered || self.selected_cells.contains(&CellCoord::new(row, col)) {
                    let val = cell_fn(row, col);
                    write_csv_field(&mut out, val.as_ref(), opts);
                } else {
                    write_csv_field(&mut out, "", opts);
                }
            }
            if ri + 1 < plan.rows.len() {
                out.push_str(opts.line_ending.as_str());
            }
        }
        out
    }

    /// Exports the current selection as TSV using [`CsvOptions`] (defaulting
    /// callers to [`CsvOptions::tsv`]).
    pub fn export_tsv<S, F>(
        &self,
        headers: &[&str],
        opts: &CsvOptions,
        cell_fn: F,
    ) -> String
    where
        S: AsRef<str>,
        F: FnMut(usize, usize) -> S,
    {
        self.export_csv(headers, opts, cell_fn)
    }

    /// Exports the current selection as a GitHub-Flavored Markdown table.
    pub fn export_markdown<S, F>(
        &self,
        headers: &[&str],
        opts: &MarkdownOptions,
        mut cell_fn: F,
    ) -> String
    where
        S: AsRef<str>,
        F: FnMut(usize, usize) -> S,
    {
        self.export_markdown_with_span(ExportSpanMode::Compact, headers, opts, &mut cell_fn)
    }

    /// Exports the current selection as Markdown using an explicit
    /// [`ExportSpanMode`].
    pub fn export_markdown_with_span<S, F>(
        &self,
        span: ExportSpanMode,
        headers: &[&str],
        opts: &MarkdownOptions,
        mut cell_fn: F,
    ) -> String
    where
        S: AsRef<str>,
        F: FnMut(usize, usize) -> S,
    {
        let plan = self.export_plan(span);
        if plan.is_empty() {
            return String::new();
        }
        let header_labels: Vec<String> = plan
            .cols
            .iter()
            .map(|&c| {
                if opts.include_headers {
                    headers.get(c).copied().unwrap_or("").to_string()
                } else {
                    String::new()
                }
            })
            .collect();
        let aligns: Vec<MarkdownAlign> = plan
            .cols
            .iter()
            .map(|&c| opts.align_for_col(c))
            .collect();

        let mut rows_data: Vec<Vec<String>> = Vec::with_capacity(plan.rows.len());
        for &row in &plan.rows {
            let mut row_vals = Vec::with_capacity(plan.cols.len());
            for &col in &plan.cols {
                if !plan.cell_filtered || self.selected_cells.contains(&CellCoord::new(row, col)) {
                    row_vals.push(cell_fn(row, col).as_ref().to_string());
                } else {
                    row_vals.push(String::new());
                }
            }
            rows_data.push(row_vals);
        }

        serialize_markdown_grid(&header_labels, &rows_data, &aligns, opts)
    }

    /// Convenience exporter selecting default format options for
    /// [`ClipboardFormat`].
    pub fn export_to_string<S, F>(
        &self,
        format: ClipboardFormat,
        headers: &[&str],
        cell_fn: F,
    ) -> String
    where
        S: AsRef<str>,
        F: FnMut(usize, usize) -> S,
    {
        match format {
            ClipboardFormat::Csv => self.export_csv(headers, &CsvOptions::csv(), cell_fn),
            ClipboardFormat::Tsv => self.export_tsv(headers, &CsvOptions::tsv(), cell_fn),
            ClipboardFormat::Markdown => {
                self.export_markdown(headers, &MarkdownOptions::default(), cell_fn)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Internal Helpers
    // -----------------------------------------------------------------------

    #[inline]
    fn unchanged(&self) -> SelectionChange {
        SelectionChange {
            changed: false,
            focus_moved: false,
            anchor_moved: false,
            selected_count: self.selected_count(),
        }
    }

    #[inline]
    fn clear_shift_snapshot(&mut self) {
        self.shift_base_rows = None;
        self.shift_base_cells = None;
        self.active_range = None;
    }

    #[inline]
    fn default_origin(&self) -> Option<CellCoord> {
        if self.row_count == 0 {
            return None;
        }
        if self.mode == TableSelectionMode::Cell && self.col_count == 0 {
            return None;
        }
        Some(CellCoord::origin())
    }

    fn ensure_focus(&mut self) -> Option<CellCoord> {
        if let Some(f) = self.focus {
            return self.clamp_coord_for_mode(f);
        }
        if let Some(a) = self.anchor {
            let c = self.clamp_coord_for_mode(a);
            self.focus = c;
            return c;
        }
        let origin = self.default_origin();
        self.focus = origin;
        origin
    }

    fn clamp_coord_for_mode(&self, coord: CellCoord) -> Option<CellCoord> {
        if self.row_count == 0 {
            return None;
        }
        match self.mode {
            TableSelectionMode::Row => {
                let r = coord.row.min(self.row_count - 1);
                let c = if self.col_count == 0 {
                    0
                } else {
                    coord.col.min(self.col_count - 1)
                };
                Some(CellCoord::new(r, c))
            }
            TableSelectionMode::Cell => coord.clamp(self.row_count, self.col_count),
        }
    }

    fn clamp_cursors(&mut self) {
        self.anchor = self.anchor.and_then(|a| self.clamp_coord_for_mode(a));
        self.focus = self.focus.and_then(|f| self.clamp_coord_for_mode(f));
    }

    fn replace_with_single_row(&mut self, row: usize) -> bool {
        if self.selected_rows.len() == 1 && self.selected_rows.contains(&row) {
            return false;
        }
        self.selected_rows.clear();
        self.selected_rows.insert(row);
        true
    }

    fn replace_with_single_cell(&mut self, coord: CellCoord) -> bool {
        if self.selected_cells.len() == 1 && self.selected_cells.contains(&coord) {
            return false;
        }
        self.selected_cells.clear();
        self.selected_cells.insert(coord);
        true
    }

    fn apply_shift_row_range(&mut self, a: usize, b: usize, additive: bool) -> bool {
        let r0 = min(a, b);
        let r1 = max(a, b).min(self.row_count - 1);
        let mut next = if additive {
            self.shift_base_rows
                .get_or_insert_with(|| self.selected_rows.clone())
                .clone()
        } else {
            self.shift_base_rows = Some(BTreeSet::new());
            BTreeSet::new()
        };
        for row in r0..=r1 {
            next.insert(row);
        }
        self.active_range = if self.col_count > 0 {
            CellRange::row_span(r0, r1, self.col_count)
        } else {
            Some(CellRange::new(CellCoord::new(r0, 0), CellCoord::new(r1, 0)))
        };
        let changed = next != self.selected_rows;
        self.selected_rows = next;
        changed
    }

    fn apply_shift_cell_range(&mut self, range: CellRange, additive: bool) -> bool {
        let mut next = if additive {
            self.shift_base_cells
                .get_or_insert_with(|| self.selected_cells.clone())
                .clone()
        } else {
            self.shift_base_cells = Some(BTreeSet::new());
            BTreeSet::new()
        };
        for cell in range.iter_cells() {
            next.insert(cell);
        }
        self.active_range = Some(range);
        let changed = next != self.selected_cells;
        self.selected_cells = next;
        changed
    }
}

// ---------------------------------------------------------------------------
// Export Plan & Clipboard Serializers (CSV / TSV / Markdown)
// ---------------------------------------------------------------------------

/// Row and column projection produced by [`TableSelectionState::export_plan`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExportPlan {
    /// Sorted unique source row indices to export.
    pub rows: Vec<usize>,
    /// Sorted unique source column indices to export.
    pub cols: Vec<usize>,
    /// When `true`, individual cells outside the selection are blanked out to
    /// preserve rectangular column alignment.
    pub cell_filtered: bool,
}

impl ExportPlan {
    /// Returns an empty plan.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            rows: Vec::new(),
            cols: Vec::new(),
            cell_filtered: false,
        }
    }

    /// Returns `true` if either `rows` or `cols` is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty() || self.cols.is_empty()
    }
}

/// Supported clipboard serialization formats.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClipboardFormat {
    /// Comma-Separated Values (RFC 4180).
    #[default]
    Csv = 0,
    /// Tab-Separated Values.
    Tsv = 1,
    /// GitHub-Flavored Markdown table.
    Markdown = 2,
}

impl ClipboardFormat {
    /// Returns the conventional file extension (without leading dot).
    #[inline]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Csv => "csv",
            Self::Tsv => "tsv",
            Self::Markdown => "md",
        }
    }

    /// Returns the MIME content type for this format.
    #[inline]
    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::Csv => "text/csv",
            Self::Tsv => "text/tab-separated-values",
            Self::Markdown => "text/markdown",
        }
    }
}

/// Line ending sequence used by table serializers.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LineEnding {
    /// Unix line feed (`"\n"`).
    #[default]
    Lf = 0,
    /// RFC 4180 / Windows carriage return + line feed (`"\r\n"`).
    CrLf = 1,
}

impl LineEnding {
    /// Returns the string representation of the line ending.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lf => "\n",
            Self::CrLf => "\r\n",
        }
    }
}

/// Configuration for CSV and TSV serialization (RFC 4180 quoting rules).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CsvOptions {
    /// Field delimiter character (`','` for CSV, `'\t'` for TSV).
    pub delimiter: char,
    /// Quote character (RFC 4180 specifies `'"'`).
    pub quote: char,
    /// Record terminator sequence.
    pub line_ending: LineEnding,
    /// Emit header row when headers are supplied.
    pub include_headers: bool,
    /// Wrap every field in quotes regardless of content.
    pub quote_all: bool,
}

impl Default for CsvOptions {
    fn default() -> Self {
        Self::csv()
    }
}

impl CsvOptions {
    /// Standard CSV options with `LF` line endings.
    #[inline]
    pub const fn csv() -> Self {
        Self {
            delimiter: ',',
            quote: '"',
            line_ending: LineEnding::Lf,
            include_headers: true,
            quote_all: false,
        }
    }

    /// Strict RFC 4180 CSV options (`','`, `'"'`, `CRLF`).
    #[inline]
    pub const fn rfc4180() -> Self {
        Self {
            delimiter: ',',
            quote: '"',
            line_ending: LineEnding::CrLf,
            include_headers: true,
            quote_all: false,
        }
    }

    /// Tab-separated options with `LF` line endings and RFC 4180 quoting when
    /// fields contain tabs, quotes, or newlines.
    #[inline]
    pub const fn tsv() -> Self {
        Self {
            delimiter: '\t',
            quote: '"',
            line_ending: LineEnding::Lf,
            include_headers: true,
            quote_all: false,
        }
    }

    /// Overrides the delimiter character.
    #[inline]
    pub const fn with_delimiter(mut self, delimiter: char) -> Self {
        self.delimiter = delimiter;
        self
    }

    /// Overrides the quote character.
    #[inline]
    pub const fn with_quote(mut self, quote: char) -> Self {
        self.quote = quote;
        self
    }

    /// Overrides the line ending sequence.
    #[inline]
    pub const fn with_line_ending(mut self, line_ending: LineEnding) -> Self {
        self.line_ending = line_ending;
        self
    }

    /// Controls whether the header row is emitted.
    #[inline]
    pub const fn with_headers(mut self, include_headers: bool) -> Self {
        self.include_headers = include_headers;
        self
    }

    /// Forces quoting on every field when `true`.
    #[inline]
    pub const fn with_quote_all(mut self, quote_all: bool) -> Self {
        self.quote_all = quote_all;
        self
    }
}

/// Column text alignment marker in a GitHub-Flavored Markdown table.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MarkdownAlign {
    /// No explicit alignment (`---`).
    #[default]
    None = 0,
    /// Left-aligned (`:---`).
    Left = 1,
    /// Center-aligned (`:---:`).
    Center = 2,
    /// Right-aligned (`---:`).
    Right = 3,
}

impl MarkdownAlign {
    /// Formats a Markdown separator cell spanning at least `width` characters
    /// (minimum 3 characters for GFM compatibility).
    pub fn format_separator(self, width: usize) -> String {
        let target = max(3, width);
        match self {
            Self::None => "-".repeat(target),
            Self::Left => {
                let mut s = String::with_capacity(target);
                s.push(':');
                for _ in 0..(target - 1) {
                    s.push('-');
                }
                s
            }
            Self::Right => {
                let mut s = String::with_capacity(target);
                for _ in 0..(target - 1) {
                    s.push('-');
                }
                s.push(':');
                s
            }
            Self::Center => {
                let mut s = String::with_capacity(target);
                s.push(':');
                for _ in 0..(target.saturating_sub(2)) {
                    s.push('-');
                }
                s.push(':');
                s
            }
        }
    }
}

/// Configuration for GitHub-Flavored Markdown table serialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarkdownOptions {
    /// Include provided header labels in the header row. When `false`, an
    /// empty header row is emitted because GFM requires a header row before
    /// the delimiter line.
    pub include_headers: bool,
    /// Pad cells with trailing spaces so vertical pipes align visually.
    pub pad_columns: bool,
    /// Per-column alignment overrides indexed by source column index.
    pub align: Vec<MarkdownAlign>,
    /// Fallback alignment for columns not listed in `align`.
    pub default_align: MarkdownAlign,
    /// Line ending sequence between rows.
    pub line_ending: LineEnding,
    /// Escape literal `|` characters as `\|` (and properly double immediately
    /// preceding backslashes).
    pub escape_pipes: bool,
    /// Replacement string substituted for `\r\n`, `\r`, and `\n` inside cells.
    pub replace_newlines_with: &'static str,
    /// Trim leading and trailing whitespace from cell contents before escaping.
    pub trim_cells: bool,
}

impl Default for MarkdownOptions {
    fn default() -> Self {
        Self {
            include_headers: true,
            pad_columns: true,
            align: Vec::new(),
            default_align: MarkdownAlign::None,
            line_ending: LineEnding::Lf,
            escape_pipes: true,
            replace_newlines_with: "<br>",
            trim_cells: false,
        }
    }
}

impl MarkdownOptions {
    /// Returns compact, unpadded Markdown table options.
    pub fn compact() -> Self {
        Self {
            pad_columns: false,
            ..Self::default()
        }
    }

    /// Returns the alignment configured for source column `col`.
    #[inline]
    pub fn align_for_col(&self, col: usize) -> MarkdownAlign {
        self.align.get(col).copied().unwrap_or(self.default_align)
    }

    /// Sets per-column alignments.
    pub fn with_align(mut self, align: Vec<MarkdownAlign>) -> Self {
        self.align = align;
        self
    }

    /// Enables or disables space padding for aligned pipe columns.
    pub fn with_padding(mut self, pad_columns: bool) -> Self {
        self.pad_columns = pad_columns;
        self
    }

    /// Sets the line ending sequence.
    pub fn with_line_ending(mut self, line_ending: LineEnding) -> Self {
        self.line_ending = line_ending;
        self
    }
}

/// Returns `true` if `field` requires RFC 4180 quoting under `opts`.
#[inline]
pub fn csv_field_needs_quoting(field: &str, opts: &CsvOptions) -> bool {
    opts.quote_all
        || field.contains(opts.delimiter)
        || field.contains(opts.quote)
        || field.contains('\n')
        || field.contains('\r')
}

/// Writes a single RFC 4180 encoded field into `out`.
pub fn write_csv_field(out: &mut String, field: &str, opts: &CsvOptions) {
    if !csv_field_needs_quoting(field, opts) {
        out.push_str(field);
        return;
    }
    out.push(opts.quote);
    for ch in field.chars() {
        if ch == opts.quote {
            out.push(opts.quote);
        }
        out.push(ch);
    }
    out.push(opts.quote);
}

/// Quotes a single field according to RFC 4180 rules and returns a `String`.
pub fn quote_csv_field(field: &str, opts: &CsvOptions) -> String {
    let mut out = String::with_capacity(field.len());
    write_csv_field(&mut out, field, opts);
    out
}

/// Writes a full CSV/TSV record (without trailing line ending) into `out`.
pub fn write_csv_record(out: &mut String, fields: &[&str], opts: &CsvOptions) {
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            out.push(opts.delimiter);
        }
        write_csv_field(out, field, opts);
    }
}

/// Sanitizes a field for *unquoted* TSV export by replacing tabs and newlines
/// with single spaces.
pub fn sanitize_tsv_field(field: &str) -> String {
    let mut out = String::with_capacity(field.len());
    let mut chars = field.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\t' | '\n' => out.push(' '),
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push(' ');
            }
            _ => out.push(ch),
        }
    }
    out
}

/// Escapes a single Markdown table cell according to [`MarkdownOptions`].
pub fn escape_markdown_cell(field: &str, opts: &MarkdownOptions) -> String {
    let src = if opts.trim_cells { field.trim() } else { field };
    let mut out = String::with_capacity(src.len());
    let mut chars = src.chars().peekable();
    let mut pending_backslashes = 0usize;

    while let Some(ch) = chars.next() {
        match ch {
            '\\' if opts.escape_pipes => {
                pending_backslashes += 1;
            }
            '|' if opts.escape_pipes => {
                // Double backslashes immediately preceding a literal pipe so
                // the pipe remains escaped rather than leaving a bare boundary.
                for _ in 0..(pending_backslashes * 2) {
                    out.push('\\');
                }
                pending_backslashes = 0;
                out.push_str("\\|");
            }
            '\r' => {
                for _ in 0..pending_backslashes {
                    out.push('\\');
                }
                pending_backslashes = 0;
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push_str(opts.replace_newlines_with);
            }
            '\n' => {
                for _ in 0..pending_backslashes {
                    out.push('\\');
                }
                pending_backslashes = 0;
                out.push_str(opts.replace_newlines_with);
            }
            _ => {
                for _ in 0..pending_backslashes {
                    out.push('\\');
                }
                pending_backslashes = 0;
                out.push(ch);
            }
        }
    }
    for _ in 0..pending_backslashes {
        out.push('\\');
    }
    out
}

/// Serializes an arbitrary rectangular grid as RFC 4180 CSV.
pub fn serialize_csv<S, F>(
    headers: &[&str],
    row_count: usize,
    col_count: usize,
    opts: &CsvOptions,
    mut cell_fn: F,
) -> String
where
    S: AsRef<str>,
    F: FnMut(usize, usize) -> S,
{
    if col_count == 0 {
        return String::new();
    }
    let mut out = String::new();
    let has_header = opts.include_headers && !headers.is_empty();
    if has_header {
        for col in 0..col_count {
            if col > 0 {
                out.push(opts.delimiter);
            }
            let h = headers.get(col).copied().unwrap_or("");
            write_csv_field(&mut out, h, opts);
        }
        if row_count > 0 {
            out.push_str(opts.line_ending.as_str());
        }
    }
    for row in 0..row_count {
        for col in 0..col_count {
            if col > 0 {
                out.push(opts.delimiter);
            }
            let val = cell_fn(row, col);
            write_csv_field(&mut out, val.as_ref(), opts);
        }
        if row + 1 < row_count {
            out.push_str(opts.line_ending.as_str());
        }
    }
    out
}

/// Serializes an arbitrary rectangular grid as TSV using RFC 4180 quoting.
pub fn serialize_tsv<S, F>(
    headers: &[&str],
    row_count: usize,
    col_count: usize,
    opts: &CsvOptions,
    cell_fn: F,
) -> String
where
    S: AsRef<str>,
    F: FnMut(usize, usize) -> S,
{
    serialize_csv(headers, row_count, col_count, opts, cell_fn)
}

/// Serializes an arbitrary rectangular grid as a GitHub-Flavored Markdown table.
pub fn serialize_markdown<S, F>(
    headers: &[&str],
    row_count: usize,
    col_count: usize,
    opts: &MarkdownOptions,
    mut cell_fn: F,
) -> String
where
    S: AsRef<str>,
    F: FnMut(usize, usize) -> S,
{
    if col_count == 0 {
        return String::new();
    }
    let header_labels: Vec<String> = (0..col_count)
        .map(|c| {
            if opts.include_headers {
                headers.get(c).copied().unwrap_or("").to_string()
            } else {
                String::new()
            }
        })
        .collect();
    let aligns: Vec<MarkdownAlign> = (0..col_count).map(|c| opts.align_for_col(c)).collect();
    let mut rows_data = Vec::with_capacity(row_count);
    for row in 0..row_count {
        let mut row_vals = Vec::with_capacity(col_count);
        for col in 0..col_count {
            row_vals.push(cell_fn(row, col).as_ref().to_string());
        }
        rows_data.push(row_vals);
    }
    serialize_markdown_grid(&header_labels, &rows_data, &aligns, opts)
}

fn serialize_markdown_grid(
    headers: &[String],
    rows: &[Vec<String>],
    aligns: &[MarkdownAlign],
    opts: &MarkdownOptions,
) -> String {
    let col_count = headers.len();
    if col_count == 0 {
        return String::new();
    }

    let escaped_headers: Vec<String> = headers
        .iter()
        .map(|h| escape_markdown_cell(h, opts))
        .collect();
    let escaped_rows: Vec<Vec<String>> = rows
        .iter()
        .map(|r| r.iter().map(|c| escape_markdown_cell(c, opts)).collect())
        .collect();

    let mut widths = vec![3usize; col_count];
    if opts.pad_columns {
        for (c, h) in escaped_headers.iter().enumerate() {
            widths[c] = max(widths[c], h.chars().count());
        }
        for row in &escaped_rows {
            for (c, cell) in row.iter().enumerate() {
                widths[c] = max(widths[c], cell.chars().count());
            }
        }
    }

    let mut out = String::new();
    write_markdown_row(&mut out, &escaped_headers, &widths, opts.pad_columns);
    out.push_str(opts.line_ending.as_str());

    out.push('|');
    for c in 0..col_count {
        out.push(' ');
        let align = aligns.get(c).copied().unwrap_or(opts.default_align);
        let sep = align.format_separator(if opts.pad_columns { widths[c] } else { 3 });
        out.push_str(&sep);
        out.push_str(" |");
    }

    for row in &escaped_rows {
        out.push_str(opts.line_ending.as_str());
        write_markdown_row(&mut out, row, &widths, opts.pad_columns);
    }

    out
}

fn write_markdown_row(out: &mut String, cells: &[String], widths: &[usize], pad: bool) {
    out.push('|');
    for (c, cell) in cells.iter().enumerate() {
        out.push(' ');
        out.push_str(cell);
        if pad {
            let len = cell.chars().count();
            let target = widths.get(c).copied().unwrap_or(0);
            for _ in len..target {
                out.push(' ');
            }
        }
        out.push_str(" |");
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple RFC 4180 parser used strictly to verify round-trip serialization.
    fn parse_rfc4180(input: &str, delimiter: char, quote: char) -> Vec<Vec<String>> {
        if input.is_empty() {
            return Vec::new();
        }
        let mut records = Vec::new();
        let mut row = Vec::new();
        let mut field = String::new();
        let mut chars = input.chars().peekable();
        let mut in_quotes = false;

        while let Some(ch) = chars.next() {
            if in_quotes {
                if ch == quote {
                    if chars.peek() == Some(&quote) {
                        chars.next();
                        field.push(quote);
                    } else {
                        in_quotes = false;
                    }
                } else {
                    field.push(ch);
                }
            } else if ch == quote && field.is_empty() {
                in_quotes = true;
            } else if ch == delimiter {
                row.push(core::mem::take(&mut field));
            } else if ch == '\r' {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                row.push(core::mem::take(&mut field));
                records.push(core::mem::take(&mut row));
            } else if ch == '\n' {
                row.push(core::mem::take(&mut field));
                records.push(core::mem::take(&mut row));
            } else {
                field.push(ch);
            }
        }
        row.push(field);
        records.push(row);
        records
    }

    #[test]
    fn cell_coord_basics_and_offsets() {
        let c = CellCoord::new(2, 3);
        assert_eq!(c.to_string(), "(2, 3)");
        assert!(c.is_within(5, 5));
        assert!(!c.is_within(2, 5));
        assert!(!c.is_within(5, 3));
        assert_eq!(CellCoord::new(10, 10).clamp(4, 3), Some(CellCoord::new(3, 2)));
        assert_eq!(CellCoord::origin().clamp(0, 5), None);
        assert_eq!(c.offset(-1, 1, 5, 5), Some(CellCoord::new(1, 4)));
        assert_eq!(c.offset(-3, 0, 5, 5), None);
        assert_eq!(c.offset_clamped(-10, 10, 5, 4), Some(CellCoord::new(0, 3)));
        assert_eq!(c.manhattan_distance(CellCoord::new(5, 1)), 5);
        assert!(CellCoord::new(0, 5) < CellCoord::new(1, 0));
    }

    #[test]
    fn cell_range_normalization_and_geometry() {
        let r = CellRange::new(CellCoord::new(4, 5), CellCoord::new(1, 2));
        assert_eq!(r.top_left(), CellCoord::new(1, 2));
        assert_eq!(r.bottom_right(), CellCoord::new(4, 5));
        assert_eq!(r.top_right(), CellCoord::new(1, 5));
        assert_eq!(r.bottom_left(), CellCoord::new(4, 2));
        assert_eq!(r.row_count(), 4);
        assert_eq!(r.col_count(), 4);
        assert_eq!(r.cell_count(), 16);
        assert!(!r.is_single());
        assert!(r.contains(CellCoord::new(2, 3)));
        assert!(!r.contains(CellCoord::new(0, 3)));
        assert!(r.contains_row(4));
        assert!(r.contains_col(2));
        assert_eq!(r.to_string(), "(1, 2)..=(4, 5)");

        let other = CellRange::new(CellCoord::new(3, 4), CellCoord::new(6, 7));
        assert!(r.intersects(other));
        assert_eq!(
            r.intersection(other),
            Some(CellRange::new(CellCoord::new(3, 4), CellCoord::new(4, 5)))
        );
        assert_eq!(
            r.union_bounding(other),
            CellRange::new(CellCoord::new(1, 2), CellCoord::new(6, 7))
        );
        assert_eq!(r.clamp(3, 4), Some(CellRange::new(CellCoord::new(1, 2), CellCoord::new(2, 3))));
        assert_eq!(r.clamp(1, 4), None);

        let cells: Vec<_> = CellRange::new(CellCoord::new(1, 1), CellCoord::new(2, 2))
            .iter_cells()
            .collect();
        assert_eq!(
            cells,
            vec![
                CellCoord::new(1, 1),
                CellCoord::new(1, 2),
                CellCoord::new(2, 1),
                CellCoord::new(2, 2),
            ]
        );
        assert_eq!(CellRange::row_span(2, 0, 0), None);
        assert_eq!(CellRange::col_span(2, 0, 0), None);
        assert_eq!(CellRange::full(0, 3), None);
    }

    #[test]
    fn row_mode_plain_ctrl_and_shift_selection() {
        let mut sel = TableSelectionState::row_mode(10, 4);
        assert!(sel.is_empty());
        assert_eq!(sel.select_all_checkbox_state(), SelectAllCheckState::Unchecked);

        // Plain click selects only row 2.
        let ch = sel.click_row(2, SelectionModifiers::NONE);
        assert!(ch.changed);
        assert_eq!(sel.selected_rows_vec(), vec![2]);
        assert_eq!(sel.anchor(), Some(CellCoord::new(2, 0)));
        assert_eq!(sel.select_all_checkbox_state(), SelectAllCheckState::Indeterminate);

        // Shift+Click extends from anchor 2 to 5.
        sel.click_row(5, SelectionModifiers::SHIFT);
        assert_eq!(sel.selected_rows_vec(), vec![2, 3, 4, 5]);
        assert_eq!(sel.anchor(), Some(CellCoord::new(2, 0)));
        assert_eq!(sel.focus(), Some(CellCoord::new(5, 0)));

        // Sweeping Shift+Click back to 3 shrinks the range cleanly.
        sel.click_row(3, SelectionModifiers::SHIFT);
        assert_eq!(sel.selected_rows_vec(), vec![2, 3]);

        // Ctrl+Click toggles row 8 ON while keeping 2 and 3.
        sel.click_row(8, SelectionModifiers::CTRL);
        assert_eq!(sel.selected_rows_vec(), vec![2, 3, 8]);
        assert_eq!(sel.anchor(), Some(CellCoord::new(8, 0)));

        // Ctrl+Shift+Click additively extends 8..=6 preserving 2 and 3.
        sel.click_row(6, SelectionModifiers::CTRL_SHIFT);
        assert_eq!(sel.selected_rows_vec(), vec![2, 3, 6, 7, 8]);

        // Shrinking the Ctrl+Shift sweep back to 7 drops 6 while preserving 2, 3, 8.
        sel.click_row(7, SelectionModifiers::CTRL_SHIFT);
        assert_eq!(sel.selected_rows_vec(), vec![2, 3, 7, 8]);

        // Ctrl+Click toggles row 3 OFF.
        sel.click_row(3, SelectionModifiers::CTRL);
        assert_eq!(sel.selected_rows_vec(), vec![2, 7, 8]);
    }

    #[test]
    fn cell_mode_rectangular_shift_and_coalescing() {
        let mut sel = TableSelectionState::cell_mode(6, 5);
        sel.click_cell(CellCoord::new(1, 1), SelectionModifiers::NONE);
        sel.click_cell(CellCoord::new(3, 3), SelectionModifiers::SHIFT);
        assert_eq!(sel.selected_cell_count(), 9);
        assert_eq!(sel.selected_row_count(), 3);
        assert!(!sel.is_row_fully_selected(1));
        assert!(sel.has_selection_in_row(1));
        assert!(sel.has_selection_in_col(2));
        assert_eq!(
            sel.selected_bounds(),
            Some(CellRange::new(CellCoord::new(1, 1), CellCoord::new(3, 3)))
        );
        assert_eq!(
            sel.coalesced_cell_ranges(),
            vec![CellRange::new(CellCoord::new(1, 1), CellCoord::new(3, 3))]
        );

        // Toggle off center cell (2, 2).
        assert!(sel.toggle_cell(CellCoord::new(2, 2)));
        assert!(!sel.is_cell_selected(CellCoord::new(2, 2)));
        assert_eq!(sel.selected_cell_count(), 8);
        assert_eq!(sel.coalesced_cell_ranges().len(), 4);

        // Column select replaces with entire column 4.
        sel.select_column(4, SelectionModifiers::NONE);
        assert!(sel.is_col_fully_selected(4));
        assert_eq!(sel.selected_cell_count(), 6);
    }

    #[test]
    fn header_select_all_checkbox_sync() {
        let mut sel = TableSelectionState::row_mode(4, 2);
        assert_eq!(sel.select_all_checkbox_state(), SelectAllCheckState::Unchecked);

        // Clicking Unchecked selects all.
        assert!(sel.on_select_all_checkbox_clicked());
        assert!(sel.is_all_selected());
        assert_eq!(sel.select_all_checkbox_state(), SelectAllCheckState::Checked);

        // Clicking Checked clears all.
        assert!(sel.on_select_all_checkbox_clicked());
        assert!(sel.is_empty());
        assert_eq!(sel.select_all_checkbox_state(), SelectAllCheckState::Unchecked);

        // Partial selection shows Indeterminate; clicking promotes to Checked.
        sel.click_row(1, SelectionModifiers::NONE);
        assert_eq!(
            sel.select_all_checkbox_state(),
            SelectAllCheckState::Indeterminate
        );
        assert!(sel.on_select_all_checkbox_clicked());
        assert_eq!(sel.select_all_checkbox_state(), SelectAllCheckState::Checked);

        // External sync unchecked clears selection.
        assert!(sel.sync_select_all_checkbox(false));
        assert!(sel.is_empty());

        // Empty table stays Unchecked even after select-all click.
        sel.set_dimensions(0, 2);
        assert!(!sel.on_select_all_checkbox_clicked());
        assert_eq!(sel.select_all_checkbox_state(), SelectAllCheckState::Unchecked);
    }

    #[test]
    fn keyboard_navigation_arrows_home_end_page() {
        let mut cfg = NavConfig::default();
        cfg.page_size = 3;
        let mut sel = TableSelectionState::cell_mode(10, 4).with_config(cfg);

        // Down initializes focus at (0, 0) and moves to (1, 0).
        let o = sel.handle_key(TableNavKey::Down, SelectionModifiers::NONE);
        assert!(o.handled);
        assert_eq!(o.focus, Some(CellCoord::new(1, 0)));
        assert_eq!(sel.selected_cells_vec(), vec![CellCoord::new(1, 0)]);

        // Right moves to (1, 1).
        sel.handle_key(TableNavKey::Right, SelectionModifiers::NONE);
        assert_eq!(sel.focus(), Some(CellCoord::new(1, 1)));

        // End jumps to end of current row (1, 3).
        sel.handle_key(TableNavKey::End, SelectionModifiers::NONE);
        assert_eq!(sel.focus(), Some(CellCoord::new(1, 3)));

        // Home jumps to start of current row (1, 0).
        sel.handle_key(TableNavKey::Home, SelectionModifiers::NONE);
        assert_eq!(sel.focus(), Some(CellCoord::new(1, 0)));

        // PageDown moves down by 3 to (4, 0).
        sel.handle_key(TableNavKey::PageDown, SelectionModifiers::NONE);
        assert_eq!(sel.focus(), Some(CellCoord::new(4, 0)));

        // Shift+PageDown extends rows 4..=7, col 0.
        sel.handle_key(TableNavKey::PageDown, SelectionModifiers::SHIFT);
        assert_eq!(sel.selected_cell_count(), 4);
        assert_eq!(sel.anchor(), Some(CellCoord::new(4, 0)));
        assert_eq!(sel.focus(), Some(CellCoord::new(7, 0)));

        // Shift+Right extends to 2 columns (4..=7, 0..=1).
        sel.handle_key(TableNavKey::Right, SelectionModifiers::SHIFT);
        assert_eq!(sel.selected_cell_count(), 8);

        // Ctrl+PageUp moves cursor without changing selection.
        let o = sel.handle_key(TableNavKey::PageUp, SelectionModifiers::CTRL);
        assert!(!o.selection_changed);
        assert_eq!(sel.focus(), Some(CellCoord::new(4, 1)));
        assert_eq!(sel.selected_cell_count(), 8);

        // Ctrl+End jumps cursor to bottom-right.
        sel.handle_key(TableNavKey::End, SelectionModifiers::CTRL);
        assert_eq!(sel.focus(), Some(CellCoord::new(9, 3)));

        // Ctrl+Home jumps cursor to top-left.
        sel.handle_key(TableNavKey::Home, SelectionModifiers::CTRL);
        assert_eq!(sel.focus(), Some(CellCoord::new(0, 0)));

        // SelectAll and Escape.
        sel.handle_key(TableNavKey::SelectAll, SelectionModifiers::CTRL);
        assert!(sel.is_all_selected());
        sel.handle_key(TableNavKey::Escape, SelectionModifiers::NONE);
        assert!(sel.is_empty());
    }

    #[test]
    fn keyboard_wrapping_and_space_shortcuts() {
        let cfg = NavConfig {
            wrap_horizontal: true,
            wrap_vertical: true,
            ..NavConfig::default()
        };
        let mut sel = TableSelectionState::cell_mode(3, 3).with_config(cfg);
        sel.click_cell(CellCoord::new(0, 0), SelectionModifiers::NONE);

        // Wrapping Up goes to row 2.
        sel.handle_key(TableNavKey::Up, SelectionModifiers::NONE);
        assert_eq!(sel.focus(), Some(CellCoord::new(2, 0)));

        // Wrapping Left goes to col 2.
        sel.handle_key(TableNavKey::Left, SelectionModifiers::NONE);
        assert_eq!(sel.focus(), Some(CellCoord::new(2, 2)));

        // Shift+Space selects entire row 2.
        sel.handle_key(TableNavKey::Space, SelectionModifiers::SHIFT);
        assert!(sel.is_row_fully_selected(2));
        assert_eq!(sel.selected_cell_count(), 3);

        // Ctrl+Space toggles focused cell (2, 2) off.
        sel.handle_key(TableNavKey::Space, SelectionModifiers::CTRL);
        assert!(!sel.is_cell_selected(CellCoord::new(2, 2)));
        assert_eq!(sel.selected_cell_count(), 2);
    }

    #[test]
    fn single_select_and_disabled_flags() {
        let cfg = NavConfig {
            allow_multi_select: false,
            allow_select_all: false,
            clear_on_escape: false,
            ..NavConfig::default()
        };
        let mut sel = TableSelectionState::row_mode(5, 2).with_config(cfg);
        sel.click_row(1, SelectionModifiers::NONE);
        sel.click_row(3, SelectionModifiers::SHIFT);
        assert_eq!(sel.selected_rows_vec(), vec![3]);
        assert!(!sel.select_all());
        assert!(!sel.handle_key(TableNavKey::Escape, SelectionModifiers::NONE).handled);
        assert_eq!(sel.selected_rows_vec(), vec![3]);
    }

    #[test]
    fn row_mode_cell_conversion_and_coalescing() {
        let mut sel = TableSelectionState::row_mode(6, 3);
        sel.click_row(1, SelectionModifiers::NONE);
        sel.click_row(2, SelectionModifiers::CTRL);
        sel.click_row(4, SelectionModifiers::CTRL);
        assert_eq!(sel.coalesced_row_ranges(), vec![(1, 2), (4, 4)]);

        sel.set_mode(TableSelectionMode::Cell);
        assert_eq!(sel.selected_cell_count(), 9);
        assert!(sel.is_row_fully_selected(2));
        assert!(sel.deselect_cell(CellCoord::new(2, 1)));
        assert!(!sel.is_row_fully_selected(2));

        sel.set_mode(TableSelectionMode::Row);
        assert_eq!(sel.selected_rows_vec(), vec![1, 2, 4]);
    }

    #[test]
    fn row_sort_insert_and_remove_lifecycle() {
        let mut sel = TableSelectionState::row_mode(5, 2);
        sel.click_row(1, SelectionModifiers::NONE);
        sel.click_row(3, SelectionModifiers::CTRL);

        // Sort reversing order: new_to_old = [4, 3, 2, 1, 0].
        sel.remap_rows_by_order(&[4, 3, 2, 1, 0]);
        assert_eq!(sel.selected_rows_vec(), vec![1, 3]);
        assert_eq!(sel.focus(), Some(CellCoord::new(1, 0)));

        // Insert 2 rows at index 2 -> row 3 shifts to row 5.
        sel.insert_rows_at(2, 2);
        assert_eq!(sel.row_count(), 7);
        assert_eq!(sel.selected_rows_vec(), vec![1, 5]);

        // Remove rows 1 and 3 -> row 1 dropped, row 5 compacts to row 3.
        sel.remove_rows_at(&[1, 3, 3, 99]);
        assert_eq!(sel.row_count(), 5);
        assert_eq!(sel.selected_rows_vec(), vec![3]);
    }

    #[test]
    fn rfc4180_csv_quoting_and_roundtrip() {
        let opts = CsvOptions::rfc4180();
        let headers = ["Name", "Quote", "Notes"];
        let data = [
            ["Alice, Jr.", "She said \"hi\"", "Line 1\nLine 2"],
            ["Bob", "plain", "trailing\r\nbreak"],
            ["", "  spaces  ", "a,b\"c"],
        ];

        let csv = serialize_csv(&headers, data.len(), headers.len(), &opts, |r, c| data[r][c]);
        assert_eq!(
            csv,
            concat!(
                "Name,Quote,Notes\r\n",
                "\"Alice, Jr.\",\"She said \"\"hi\"\"\",\"Line 1\nLine 2\"\r\n",
                "Bob,plain,\"trailing\r\nbreak\"\r\n",
                ",  spaces  ,\"a,b\"\"c\""
            )
        );

        let parsed = parse_rfc4180(&csv, ',', '"');
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[0], vec!["Name", "Quote", "Notes"]);
        assert_eq!(parsed[1], vec!["Alice, Jr.", "She said \"hi\"", "Line 1\nLine 2"]);
        assert_eq!(parsed[2], vec!["Bob", "plain", "trailing\r\nbreak"]);
        assert_eq!(parsed[3], vec!["", "  spaces  ", "a,b\"c"]);

        let quote_all = CsvOptions::csv().with_quote_all(true);
        assert_eq!(quote_csv_field("abc", &quote_all), "\"abc\"");
    }

    #[test]
    fn tsv_serialization_and_sanitization() {
        let headers = ["Key", "Value"];
        let data = [["a", "b\tc"], ["d", "e\r\nf"]];
        let tsv = serialize_tsv(&headers, 2, 2, &CsvOptions::tsv(), |r, c| data[r][c]);
        assert_eq!(tsv, "Key\tValue\na\t\"b\tc\"\nd\t\"e\r\nf\"");
        let parsed = parse_rfc4180(&tsv, '\t', '"');
        assert_eq!(parsed[1][1], "b\tc");
        assert_eq!(parsed[2][1], "e\r\nf");

        assert_eq!(sanitize_tsv_field("a\tb\r\nc\nd"), "a b c d");
    }

    #[test]
    fn markdown_serializer_alignment_padding_and_escaping() {
        let headers = ["Item", "Expr", "Count"];
        let data = [
            ["Widget", "a|b", "42"],
            ["Gadget", "line1\nline2", "7"],
            ["Path", r"C:\tmp\a\|b", "1000"],
        ];
        let opts = MarkdownOptions::default().with_align(vec![
            MarkdownAlign::Left,
            MarkdownAlign::Center,
            MarkdownAlign::Right,
        ]);
        let md = serialize_markdown(&headers, 3, 3, &opts, |r, c| data[r][c]);
        let lines: Vec<&str> = md.lines().collect();
        assert_eq!(lines.len(), 5);
        assert_eq!(lines[0], "| Item   | Expr           | Count |");
        assert_eq!(lines[1], "| :----- | :------------: | ----: |");
        assert_eq!(lines[2], "| Widget | a\\|b           | 42    |");
        assert_eq!(lines[3], "| Gadget | line1<br>line2 | 7     |");
        assert_eq!(lines[4], "| Path   | C:\\tmp\\a\\\\\\|b  | 1000  |");

        let compact = serialize_markdown(&["A", "B"], 1, 2, &MarkdownOptions::compact(), |_, c| {
            if c == 0 { "x" } else { "y" }
        });
        assert_eq!(compact, "| A | B |\n| --- | --- |\n| x | y |");
    }

    #[test]
    fn sparse_cell_selection_export_compact_vs_bounding_box() {
        let headers = ["C0", "C1", "C2", "C3"];
        let mut sel = TableSelectionState::cell_mode(4, 4);
        sel.click_cell(CellCoord::new(0, 0), SelectionModifiers::NONE);
        sel.click_cell(CellCoord::new(2, 3), SelectionModifiers::CTRL);

        fn sample_cell(r: usize, c: usize) -> String {
            format!("r{r}c{c}")
        }
        let compact = sel.export_csv_with_span(
            ExportSpanMode::Compact,
            &headers,
            &CsvOptions::csv(),
            sample_cell,
        );
        assert_eq!(compact, "C0,C3\nr0c0,\n,r2c3");

        let bbox = sel.export_csv_with_span(
            ExportSpanMode::BoundingBox,
            &headers,
            &CsvOptions::csv(),
            sample_cell,
        );
        assert_eq!(bbox, "C0,C1,C2,C3\nr0c0,,,\n,,,\n,,,r2c3");

        let md = sel.export_markdown(&headers, &MarkdownOptions::compact(), sample_cell);
        assert_eq!(md, "| C0 | C3 |\n| --- | --- |\n| r0c0 |  |\n|  | r2c3 |");
    }

    #[test]
    fn format_metadata_and_export_to_string() {
        assert_eq!(ClipboardFormat::Csv.extension(), "csv");
        assert_eq!(ClipboardFormat::Tsv.mime_type(), "text/tab-separated-values");
        assert_eq!(ClipboardFormat::Markdown.extension(), "md");

        let mut sel = TableSelectionState::row_mode(2, 2);
        sel.select_all();
        let out = sel.export_to_string(ClipboardFormat::Csv, &["A", "B"], |r, c| {
            format!("{r}:{c}")
        });
        assert_eq!(out, "A,B\n0:0,0:1\n1:0,1:1");
    }
}
