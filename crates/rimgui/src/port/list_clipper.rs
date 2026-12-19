// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Virtual list clipping helper matching Dear ImGui's `ImGuiListClipper`.
//!
//! Computes the visible half-open item range `[display_start, display_end)`
//! from the current window (or table) clip rectangle, supports automatic
//! `items_height` measurement from item `0`, fuses explicit extra ranges
//! submitted via [`ListClipper::include_item_by_index`] /
//! [`ListClipper::include_items_by_index`] /
//! [`ListClipper::force_display_range_by_indices`], and seeks the layout cursor
//! (and table row state/counters) across skipped regions so scrollbars reflect
//! the exact full list height.
//!
//! # Zero-allocation reuse
//!
//! Reusing a [`ListClipper`] instance across frames keeps its internal
//! `Vec<ListClipperRange>` allocation intact via `clear()`, avoiding heap
//! allocations in hot loops after warmup.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::tables::{TableFlags, TableRowFlags};
use crate::types::{Col, Vec2};

define_flags! {
    /// Flags controlling [`ListClipper`] behavior (`ImGuiListClipperFlags_`).
    pub struct ListClipperFlags(u32) {
        /// Default behavior.
        const NONE = 0;
        /// Disable automatic adjustment of `table.current_row` when seeking
        /// inside a table (`ImGuiListClipperFlags_NoSetTableRowCounters`).
        const NO_SET_TABLE_ROW_COUNTERS = 1 << 0;
    }
}

/// A contiguous half-open item index range `[min, max)` or a relative
/// Y-position range awaiting conversion to item indices
/// (`ImGuiListClipperRange`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ListClipperRange {
    pub min: i32,
    pub max: i32,
    pub pos_to_index_convert: bool,
    pub pos_to_index_offset_min: i8,
    pub pos_to_index_offset_max: i8,
}

impl ListClipperRange {
    /// Creates an index-space half-open range `[min, max)`
    /// (`ImGuiListClipperRange::FromIndices`).
    #[inline]
    pub const fn from_indices(min: i32, max: i32) -> Self {
        Self {
            min,
            max,
            pos_to_index_convert: false,
            pos_to_index_offset_min: 0,
            pos_to_index_offset_max: 0,
        }
    }

    /// Creates a position-space range awaiting division by `items_height`
    /// (`ImGuiListClipperRange::FromPositions`).
    ///
    /// Uses `floor()` for `y1` and `ceil()` for `y2` so partially visible
    /// items on either edge are never dropped during integer truncation.
    #[inline]
    pub fn from_positions(y1: f32, y2: f32, off_min: i32, off_max: i32) -> Self {
        Self {
            min: y1.floor() as i32,
            max: y2.ceil() as i32,
            pos_to_index_convert: true,
            pos_to_index_offset_min: off_min.clamp(i8::MIN as i32, i8::MAX as i32) as i8,
            pos_to_index_offset_max: off_max.clamp(i8::MIN as i32, i8::MAX as i32) as i8,
        }
    }

    /// Converts a position-space range to an index-space range using `items_height`
    /// in `f64` precision. Index-space ranges are returned unchanged.
    #[inline]
    pub fn to_indices(self, items_height: f32) -> Self {
        if !self.pos_to_index_convert {
            return self;
        }
        let h = items_height as f64;
        if h <= 0.0 || !h.is_finite() {
            return Self::from_indices(0, 0);
        }
        let min = (self.min as f64 / h).floor() as i64 + self.pos_to_index_offset_min as i64;
        let max = (self.max as f64 / h).ceil() as i64 + self.pos_to_index_offset_max as i64;
        Self::from_indices(
            min.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            max.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        )
    }
}

/// Sorts `ranges[offset..]` by `(min, max)` and fuses overlapping or adjacent
/// half-open ranges in-place (`ImGuiListClipper_SortAndFuseRanges`).
///
/// Only call this after position-space ranges have been converted via
/// [`ListClipperRange::to_indices`].
pub fn sort_and_fuse_ranges(ranges: &mut Vec<ListClipperRange>, offset: usize) {
    if ranges.len().saturating_sub(offset) <= 1 {
        return;
    }
    ranges[offset..].sort_unstable_by_key(|r| (r.min, r.max));

    let mut write = offset;
    for read in offset..ranges.len() {
        let r = ranges[read];
        if write > offset && r.min <= ranges[write - 1].max {
            if r.max > ranges[write - 1].max {
                ranges[write - 1].max = r.max;
            }
        } else {
            ranges[write] = r;
            write += 1;
        }
    }
    ranges.truncate(write);
}

/// Helper to manually clip large lists of items of uniform height
/// (`ImGuiListClipper`).
///
/// # Typical usage
///
/// ```ignore
/// let mut clipper = ListClipper::new();
/// clipper.begin(ctx, items.len() as i32);
/// while clipper.step(ctx) {
///     for i in clipper.display_start..clipper.display_end {
///         // Render item `i`
///     }
/// }
/// ```
///
/// For dynamic-height lists or lists where `items_height` is already known,
/// pass `items_height > 0.0` via [`ListClipper::begin_ex`] to skip the
/// initial single-item measurement pass.
#[derive(Clone, Debug)]
pub struct ListClipper {
    /// First item index to submit (inclusive) for the current step.
    pub display_start: i32,
    /// One past the last item index to submit (exclusive) for the current step.
    pub display_end: i32,
    /// Total number of items (`i32::MAX` when started with unknown count `< 0`).
    pub items_count: i32,
    /// Measured or caller-supplied height of a single item including vertical spacing.
    pub items_height: f32,
    /// Window Y coordinate where item `0` begins.
    pub start_pos_y: f32,
    /// Additional Y offset applied before seeking (`ImGuiListClipper::StartSeekOffsetY`).
    pub start_seek_offset_y: f32,
    /// Clipper behavior flags (`ImGuiListClipperFlags`).
    pub flags: ListClipperFlags,

    step_no: i32,
    items_frozen: i32,
    table_idx: Option<usize>,
    table_start_row: i32,
    ranges: Vec<ListClipperRange>,
    current_range_idx: usize,
    force_display_range: bool,
    is_begun: bool,
}

impl Default for ListClipper {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ListClipper {
    /// Creates an idle clipper with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            display_start: -1,
            display_end: 0,
            items_count: -1,
            items_height: 0.0,
            start_pos_y: 0.0,
            start_seek_offset_y: 0.0,
            flags: ListClipperFlags::NONE,
            step_no: 0,
            items_frozen: 0,
            table_idx: None,
            table_start_row: 0,
            ranges: Vec::new(),
            current_range_idx: 0,
            force_display_range: false,
            is_begun: false,
        }
    }

    /// Sets [`ListClipperFlags`] for this clipper.
    #[inline]
    pub fn set_flags(&mut self, flags: ListClipperFlags) {
        self.flags = flags;
    }

    /// Returns the internal step counter (`0` before first `step()`).
    #[inline]
    pub const fn step_no(&self) -> i32 {
        self.step_no
    }

    /// Returns the number of leading frozen items tracked for this session.
    #[inline]
    pub const fn items_frozen(&self) -> i32 {
        self.items_frozen
    }

    /// Begins a clipping session with automatic `items_height` measurement
    /// (`ImGuiListClipper::Begin(items_count, -1.0f)`).
    #[inline]
    pub fn begin(&mut self, ctx: &mut Context, items_count: i32) {
        self.begin_ex(ctx, items_count, -1.0);
    }

    /// Begins a clipping session with explicit `items_height`
    /// (`ImGuiListClipper::Begin(items_count, items_height)`).
    ///
    /// - Pass `items_count < 0` when the total item count is unknown
    ///   (treated as `i32::MAX`; final end-seek is skipped).
    /// - Pass `items_count == 0` for an empty list (first [`Self::step`] returns `false`).
    /// - Pass `items_height <= 0.0` to auto-measure item height from item `0`.
    pub fn begin_ex(&mut self, ctx: &mut Context, items_count: i32, items_height: f32) {
        let count = if items_count < 0 {
            i32::MAX
        } else {
            items_count
        };

        let table_idx = ctx.current_table_idx;
        let (start_pos_y, table_start_row) = match table_idx {
            Some(tidx) => {
                let y = table_next_row_start_y(ctx, tidx);
                let start_row = ctx.tables[tidx].current_row + 1;
                (y, start_row)
            }
            None => (ctx.current_window().dc.cursor_pos.y, 0),
        };

        self.start_pos_y = start_pos_y;
        self.start_seek_offset_y = 0.0;
        self.items_height = items_height;
        self.items_count = count;
        self.display_start = -1;
        self.display_end = 0;
        self.step_no = 0;
        self.items_frozen = 0;
        self.table_idx = table_idx;
        self.table_start_row = table_start_row;
        self.ranges.clear();
        self.current_range_idx = 0;
        self.force_display_range = false;
        self.is_begun = true;
    }

    /// Ends the current clipping session (`ImGuiListClipper::End`).
    ///
    /// Safe to call multiple times or after breaking out of the `while` loop
    /// early. Automatically called when [`Self::step`] returns `false`.
    pub fn end(&mut self, _ctx: &mut Context) {
        if !self.is_begun {
            return;
        }
        self.items_count = -1;
        self.step_no = 0;
        self.items_frozen = 0;
        self.table_idx = None;
        self.table_start_row = 0;
        self.ranges.clear();
        self.current_range_idx = 0;
        self.force_display_range = false;
        self.is_begun = false;
    }

    /// Requests that a single item index be kept unclipped even when scrolled
    /// out of view (`ImGuiListClipper::IncludeItemByIndex`).
    ///
    /// Call after [`Self::begin`] / [`Self::begin_ex`] and before the
    /// clipping ranges are finalized.
    #[inline]
    pub fn include_item_by_index(&mut self, item_index: i32) {
        self.include_items_by_index(item_index, item_index.saturating_add(1));
    }

    /// Requests that the half-open range `[item_begin, item_end)` be kept
    /// unclipped even when scrolled out of view
    /// (`ImGuiListClipper::IncludeItemsByIndex`).
    #[inline]
    pub fn include_items_by_index(&mut self, item_begin: i32, item_end: i32) {
        if item_begin < item_end {
            self.ranges
                .push(ListClipperRange::from_indices(item_begin, item_end));
        }
    }

    /// Overrides clip-rect range computation with the explicit half-open range
    /// `[item_min, item_max)` (`ImGuiListClipper::ForceDisplayRangeByIndices`).
    ///
    /// Call after [`Self::begin`] / [`Self::begin_ex`] and before the first
    /// [`Self::step`]. If `items_height <= 0.0`, item `0` is still submitted
    /// once first to measure height (and trimmed from `[item_min, item_max)` so
    /// it is never emitted twice).
    #[inline]
    pub fn force_display_range_by_indices(&mut self, item_min: i32, item_max: i32) {
        self.force_display_range = true;
        if item_min < item_max {
            self.ranges
                .push(ListClipperRange::from_indices(item_min, item_max));
        }
    }

    /// Moves the layout cursor (and table row cursor/counter when inside a
    /// table) to the vertical position of `item_n`
    /// (`ImGuiListClipper::SeekCursorForItem`).
    pub fn seek_cursor_for_item(&mut self, ctx: &mut Context, item_n: i32) {
        if self.items_height <= 0.0 {
            return;
        }
        // Compute in f64 to prevent rounding drift on very large lists.
        let pos_y = (self.start_pos_y as f64
            + self.start_seek_offset_y as f64
            + (item_n - self.items_frozen) as f64 * self.items_height as f64)
            as f32;

        if let Some(tidx) = self.table_idx {
            flush_pending_table_row_if_open(ctx, tidx);
            let table = &mut ctx.tables[tidx];
            table.row_pos_y1 = pos_y;
            table.row_pos_y2 = pos_y;
            if !self
                .flags
                .contains(ListClipperFlags::NO_SET_TABLE_ROW_COUNTERS)
            {
                table.current_row = self.table_start_row + item_n - 1;
            }
        }

        seek_cursor_and_setup_prev_line(ctx, pos_y, self.items_height);
    }

    /// Advances the clipper state machine (`ImGuiListClipper::Step`).
    ///
    /// Returns `true` when the caller should submit items in
    /// `self.display_start..self.display_end`, or `false` when clipping is
    /// complete (at which point [`Self::end`] has already been called).
    pub fn step(&mut self, ctx: &mut Context) -> bool {
        if !self.is_begun {
            return false;
        }
        let ret = self.step_internal(ctx);
        if !ret {
            self.end(ctx);
        }
        ret
    }

    fn step_internal(&mut self, ctx: &mut Context) -> bool {
        if self.items_count == 0 || ctx.current_window().skip_items {
            return false;
        }

        // Step 0: either emit item 0 for auto-measurement, or compute ranges
        // immediately when items_height is already known.
        if self.step_no == 0 {
            if self.items_height <= 0.0 {
                self.display_start = 0;
                self.display_end = 1;
                self.step_no = 1;
                return true;
            }
            self.finalize_ranges(ctx, false);
            self.step_no = 2;
        } else if self.step_no == 1 {
            // Step 1: measure items_height from the submitted item 0.
            let measured = match self.table_idx {
                Some(tidx) => {
                    flush_pending_table_row_if_open(ctx, tidx);
                    ctx.tables[tidx].row_pos_y2 - self.start_pos_y
                }
                None => ctx.current_window().dc.cursor_pos.y - self.start_pos_y,
            };

            if measured <= 0.0 || !measured.is_finite() {
                // Degenerate item 0 did not advance cursor vertically; avoid
                // division by zero or infinite loops (matches Dear ImGui's
                // failure exit when ItemsHeight <= 0.0f).
                return false;
            }
            self.items_height = measured;

            if self.items_count <= 1 {
                return false;
            }

            self.finalize_ranges(ctx, true);
            self.step_no = 2;
        }

        // Step >= 2: emit each fused range in order, seeking across gaps.
        while self.current_range_idx < self.ranges.len() {
            let range = self.ranges[self.current_range_idx];
            self.current_range_idx += 1;

            let min = range.min.max(0).min(self.items_count);
            let max = range.max.max(0).min(self.items_count);
            if min < max {
                self.seek_cursor_for_item(ctx, min);
                self.display_start = min;
                self.display_end = max;
                self.step_no += 1;
                return true;
            }
        }

        // All ranges complete: seek to the end of the list so window/table
        // content_size reflects the full unclipped height (skipped for unknown
        // item counts represented as i32::MAX).
        if self.items_count < i32::MAX {
            self.seek_cursor_for_item(ctx, self.items_count);
        }
        false
    }

    /// Computes the visible range from the current window/table clip rect,
    /// converts position ranges to indices, clamps to `[0, items_count]`,
    /// trims item `0` when it was already emitted for measurement, and fuses
    /// overlapping/adjacent ranges in-place.
    fn finalize_ranges(&mut self, ctx: &Context, trim_first_item: bool) {
        if !self.force_display_range
            && let Some(vis_range) = self.calc_visible_range(ctx)
        {
            self.ranges.push(vis_range);
        }

        let items_height = self.items_height;
        let items_count = self.items_count;
        let min_allowed = i32::from(trim_first_item);

        let mut write = 0;
        for read in 0..self.ranges.len() {
            let mut r = self.ranges[read].to_indices(items_height);
            r.min = r.min.max(min_allowed).min(items_count);
            r.max = r.max.max(min_allowed).min(items_count);
            if r.min < r.max {
                self.ranges[write] = r;
                write += 1;
            }
        }
        self.ranges.truncate(write);

        sort_and_fuse_ranges(&mut self.ranges, 0);
        self.current_range_idx = 0;
    }

    /// Returns the visible Y range relative to `start_pos_y + start_seek_offset_y`
    /// derived from the active window or table clip rectangle.
    fn calc_visible_range(&self, ctx: &Context) -> Option<ListClipperRange> {
        let win = ctx.current_window();
        let (mut clip_min_y, clip_max_y) = match self.table_idx {
            Some(tidx) => {
                let table = &ctx.tables[tidx];
                let mut min_y = table.inner_clip_rect.min.y;
                if table.freeze_rows_request > 0 && table.header_row_height > 0.0 {
                    min_y = min_y.max(win.inner_rect.min.y + table.header_row_height);
                }
                (min_y, table.inner_clip_rect.max.y)
            }
            None => (win.clip_rect.min.y, win.clip_rect.max.y),
        };

        // Guard against inverted clip rect heights.
        clip_min_y = clip_min_y.min(clip_max_y);
        let origin_y = self.start_pos_y + self.start_seek_offset_y;
        let y1 = clip_min_y - origin_y;
        let y2 = clip_max_y - origin_y;
        if y2 <= y1 {
            return None;
        }
        Some(ListClipperRange::from_positions(y1, y2, 0, 0))
    }
}

/// Computes the Y coordinate where the next table row will start, accounting
/// for a currently open row (such as right after `table_headers_row()`).
#[inline]
fn table_next_row_start_y(ctx: &Context, tidx: usize) -> f32 {
    let table = &ctx.tables[tidx];
    if table.is_inside_row {
        let y2 = table.row_pos_y2.max(table.row_pos_y1 + table.row_min_height);
        (y2 + table.cell_padding.y).floor()
    } else {
        table.row_pos_y2
    }
}

/// Mirrors `tables::end_table_row` for any open row before a table seek or
/// height measurement, so row backgrounds, borders, and clip rects stay exact
/// when the clipper jumps across rows.
fn flush_pending_table_row_if_open(ctx: &mut Context, tidx: usize) {
    let (
        is_inside,
        cell_clip_pushed,
        flags,
        row_y1,
        row_y2_raw,
        row_min_height,
        outer_x1,
        outer_x2,
        row_bg,
        is_header,
        cell_pad_y,
        col_count,
    ) = {
        let table = &mut ctx.tables[tidx];
        if !table.is_inside_row {
            return;
        }
        let pushed = table.cell_clip_pushed;
        table.cell_clip_pushed = false;
        let win_y = ctx.windows[ctx.current_window_idx.as_usize()]
            .dc
            .cursor_max_pos
            .y;
        table.row_pos_y2 = table.row_pos_y2.max(win_y);
        (
            true,
            pushed,
            table.flags,
            table.row_pos_y1,
            table.row_pos_y2,
            table.row_min_height,
            table.inner_rect.min.x,
            table.inner_rect.max.x,
            table.row_bg_color,
            table.row_flags.contains(TableRowFlags::HEADERS),
            table.cell_padding.y,
            table.columns_count,
        )
    };
    if !is_inside {
        return;
    }

    let dl_idx = ctx.current_window().draw_list_idx;
    if cell_clip_pushed {
        ctx.draw_lists[dl_idx].pop_clip_rect();
    }

    let row_y2 = row_y2_raw.max(row_y1 + row_min_height);
    let y2 = (row_y2 + cell_pad_y).floor();
    let border_col = ctx.get_color_u32(Col::TableBorderLight);
    let border_ch = 1 + col_count;

    let mut splitter = core::mem::take(&mut ctx.tables[tidx].draw_list_splitter);
    splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], 0);
    if row_bg[0] != 0 {
        ctx.draw_lists[dl_idx].add_rect_filled(
            Vec2::new(outer_x1, row_y1),
            Vec2::new(outer_x2, y2),
            row_bg[0],
        );
    }
    if row_bg[1] != 0 {
        ctx.draw_lists[dl_idx].add_rect_filled(
            Vec2::new(outer_x1, row_y1),
            Vec2::new(outer_x2, y2),
            row_bg[1],
        );
    }
    if flags.contains(TableFlags::BORDERS_INNER_H) && !is_header {
        splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], border_ch);
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(outer_x1, y2),
            Vec2::new(outer_x2, y2),
            border_col,
            1.0,
        );
    }
    splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], 1);
    ctx.tables[tidx].draw_list_splitter = splitter;

    let table = &mut ctx.tables[tidx];
    table.row_pos_y2 = y2;
    table.is_inside_row = false;
    table.row_bg_color = [0, 0];
    table.current_column = -1;
}

/// Advances the active window cursor vertically and updates `cursor_max_pos`,
/// `ideal_max_pos`, and previous-line bookkeeping (`ImGuiListClipper_SeekCursorAndSetupPrevLine`).
fn seek_cursor_and_setup_prev_line(ctx: &mut Context, pos_y: f32, line_height: f32) {
    let item_spacing_y = ctx.style.item_spacing.y;
    let win = &mut ctx.windows[ctx.current_window_idx.as_usize()];
    win.dc.cursor_pos.y = pos_y;
    win.dc.cursor_max_pos.y = win.dc.cursor_max_pos.y.max(pos_y - item_spacing_y);
    win.dc.ideal_max_pos.y = win.dc.ideal_max_pos.y.max(pos_y - item_spacing_y);
    win.dc.cursor_pos_prev_line.y = pos_y - line_height;
    win.dc.prev_line_size.y = line_height - item_spacing_y;
    win.dc.curr_line_size.y = 0.0;
    win.dc.is_same_line = false;
    win.dc.is_set_pos = true;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{
        begin_table_ex, end_table, table_headers_row, table_next_row, table_set_column_index,
        table_setup_column,
    };
    use crate::types::{Cond, WindowFlags};

    fn begin_test_window(ctx: &mut Context, pos: Vec2, size: Vec2, scroll_y: f32) {
        ctx.new_frame();
        ctx.set_next_window_pos(pos, Cond::ALWAYS);
        ctx.set_next_window_size(size, Cond::ALWAYS);
        ctx.set_next_window_scroll(Vec2::new(0.0, scroll_y));
        assert!(ctx.begin_ex("TestClipper", None, WindowFlags::NO_TITLE_BAR | WindowFlags::NO_SCROLLBAR));
    }

    fn emit_fixed_item(ctx: &mut Context, item_h: f32) {
        let content_h = (item_h - ctx.style.item_spacing.y).max(0.0);
        ctx.item_size(Vec2::new(100.0, content_h), -1.0);
    }

    #[test]
    fn sort_and_fuse_merges_overlapping_and_adjacent_ranges() {
        let mut ranges = vec![
            ListClipperRange::from_indices(10, 15),
            ListClipperRange::from_indices(2, 5),
            ListClipperRange::from_indices(5, 8),
            ListClipperRange::from_indices(12, 20),
            ListClipperRange::from_indices(14, 16),
            ListClipperRange::from_indices(25, 26),
        ];
        sort_and_fuse_ranges(&mut ranges, 0);
        assert_eq!(
            ranges,
            vec![
                ListClipperRange::from_indices(2, 8),
                ListClipperRange::from_indices(10, 20),
                ListClipperRange::from_indices(25, 26),
            ]
        );
    }

    #[test]
    fn range_from_positions_preserves_partial_edge_items() {
        let exact = ListClipperRange::from_positions(20.0, 60.0, 0, 0).to_indices(20.0);
        assert_eq!((exact.min, exact.max), (1, 3));

        let partial = ListClipperRange::from_positions(19.9, 60.1, 0, 0).to_indices(20.0);
        assert_eq!((partial.min, partial.max), (0, 4));

        let negative_start = ListClipperRange::from_positions(-10.5, 25.0, 0, 0).to_indices(20.0);
        assert_eq!((negative_start.min, negative_start.max), (-1, 2));
    }

    #[test]
    fn empty_list_returns_false_immediately() {
        let mut ctx = Context::new();
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(200.0, 100.0), 0.0);

        let mut clipper = ListClipper::new();
        clipper.begin(&mut ctx, 0);
        assert!(!clipper.step(&mut ctx));
        assert!(!clipper.is_begun);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn auto_measures_item_height_and_clips_without_duplicating_item_zero() {
        let mut ctx = Context::new();
        ctx.style.window_padding = Vec2::ZERO;
        ctx.style.item_spacing = Vec2::new(8.0, 4.0);
        // Viewport height = 60px, item height = 20px -> items 0, 1, 2 visible.
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(200.0, 60.0), 0.0);

        let mut emitted = Vec::new();
        let mut clipper = ListClipper::new();
        clipper.begin(&mut ctx, 100);
        while clipper.step(&mut ctx) {
            for i in clipper.display_start..clipper.display_end {
                emitted.push(i);
                emit_fixed_item(&mut ctx, 20.0);
            }
        }

        assert_eq!(clipper.items_height, 20.0);
        assert_eq!(emitted, vec![0, 1, 2]);
        // Final cursor_max_pos.y must match full 100-item unclipped list: 100 * 20 - 4 = 1996.
        let win = ctx.current_window();
        assert_eq!(win.dc.cursor_max_pos.y, 1996.0);
        assert_eq!(win.dc.cursor_pos.y, 2000.0);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn scrolled_list_with_auto_measure_and_include_item_by_index() {
        let mut ctx = Context::new();
        ctx.style.window_padding = Vec2::ZERO;
        ctx.style.item_spacing = Vec2::new(8.0, 4.0);
        // Scrolled to y = 200.0, viewport height = 60.0 -> visible y = [200, 260) -> items 10, 11, 12.
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(200.0, 60.0), 200.0);

        let mut emitted = Vec::new();
        let mut clipper = ListClipper::new();
        clipper.begin(&mut ctx, 100);
        clipper.include_item_by_index(5);
        clipper.include_item_by_index(12); // Already in visible range; should fuse.
        clipper.include_items_by_index(50, 52);
        while clipper.step(&mut ctx) {
            for i in clipper.display_start..clipper.display_end {
                emitted.push((i, ctx.current_window().dc.cursor_pos.y));
                emit_fixed_item(&mut ctx, 20.0);
            }
        }

        let start_y = -200.0;
        assert_eq!(
            emitted,
            vec![
                (0, start_y),
                (5, start_y + 5.0 * 20.0),
                (10, start_y + 10.0 * 20.0),
                (11, start_y + 11.0 * 20.0),
                (12, start_y + 12.0 * 20.0),
                (50, start_y + 50.0 * 20.0),
                (51, start_y + 51.0 * 20.0),
            ]
        );
        assert_eq!(ctx.current_window().dc.cursor_max_pos.y, start_y + 100.0 * 20.0 - 4.0);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn explicit_items_height_skips_item_zero_measurement() {
        let mut ctx = Context::new();
        ctx.style.window_padding = Vec2::ZERO;
        ctx.style.item_spacing = Vec2::new(8.0, 4.0);
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(200.0, 60.0), 400.0);

        let mut emitted = Vec::new();
        let mut clipper = ListClipper::new();
        clipper.begin_ex(&mut ctx, 100, 20.0);
        while clipper.step(&mut ctx) {
            for i in clipper.display_start..clipper.display_end {
                emitted.push(i);
                emit_fixed_item(&mut ctx, 20.0);
            }
        }

        // Item 0 must NOT be emitted when height is already known.
        assert_eq!(emitted, vec![20, 21, 22]);
        assert_eq!(ctx.current_window().dc.cursor_max_pos.y, -400.0 + 100.0 * 20.0 - 4.0);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn single_item_list_with_auto_measure_emits_once() {
        let mut ctx = Context::new();
        ctx.style.window_padding = Vec2::ZERO;
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(200.0, 100.0), 0.0);

        let mut emitted = Vec::new();
        let mut clipper = ListClipper::new();
        clipper.begin(&mut ctx, 1);
        while clipper.step(&mut ctx) {
            for i in clipper.display_start..clipper.display_end {
                emitted.push(i);
                emit_fixed_item(&mut ctx, 24.0);
            }
        }

        assert_eq!(emitted, vec![0]);
        assert_eq!(clipper.items_height, 24.0);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn zero_height_item_zero_terminates_cleanly() {
        let mut ctx = Context::new();
        ctx.style.window_padding = Vec2::ZERO;
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(200.0, 100.0), 0.0);

        let mut steps = 0;
        let mut clipper = ListClipper::new();
        clipper.begin(&mut ctx, 1000);
        while clipper.step(&mut ctx) {
            steps += 1;
            // Intentionally do not advance cursor.
        }

        assert_eq!(steps, 1);
        assert!(!clipper.is_begun);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn force_display_range_replaces_clip_rect_range() {
        let mut ctx = Context::new();
        ctx.style.window_padding = Vec2::ZERO;
        ctx.style.item_spacing = Vec2::new(8.0, 4.0);
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(200.0, 60.0), 0.0);

        let mut emitted = Vec::new();
        let mut clipper = ListClipper::new();
        clipper.begin_ex(&mut ctx, 50, 20.0);
        clipper.force_display_range_by_indices(10, 13);
        while clipper.step(&mut ctx) {
            for i in clipper.display_start..clipper.display_end {
                emitted.push(i);
                emit_fixed_item(&mut ctx, 20.0);
            }
        }

        assert_eq!(emitted, vec![10, 11, 12]);
        assert_eq!(ctx.current_window().dc.cursor_max_pos.y, 50.0 * 20.0 - 4.0);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn unknown_count_does_not_overflow_cursor_max_pos() {
        let mut ctx = Context::new();
        ctx.style.window_padding = Vec2::ZERO;
        ctx.style.item_spacing = Vec2::new(8.0, 4.0);
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(200.0, 60.0), 0.0);

        let mut emitted = Vec::new();
        let mut clipper = ListClipper::new();
        clipper.begin_ex(&mut ctx, -1, 20.0);
        while clipper.step(&mut ctx) {
            for i in clipper.display_start..clipper.display_end {
                emitted.push(i);
                emit_fixed_item(&mut ctx, 20.0);
            }
        }

        assert_eq!(emitted, vec![0, 1, 2]);
        assert!(ctx.current_window().dc.cursor_max_pos.y < 1000.0);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn scrolled_past_end_still_extends_content_height() {
        let mut ctx = Context::new();
        ctx.style.window_padding = Vec2::ZERO;
        ctx.style.item_spacing = Vec2::new(8.0, 4.0);
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(200.0, 60.0), 5000.0);

        let mut emitted = Vec::new();
        let mut clipper = ListClipper::new();
        clipper.begin_ex(&mut ctx, 100, 20.0);
        while clipper.step(&mut ctx) {
            for i in clipper.display_start..clipper.display_end {
                emitted.push(i);
                emit_fixed_item(&mut ctx, 20.0);
            }
        }

        assert!(emitted.is_empty());
        assert_eq!(ctx.current_window().dc.cursor_max_pos.y, -5000.0 + 100.0 * 20.0 - 4.0);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn table_clipping_updates_row_counters_and_flushes_pending_row() {
        let mut ctx = Context::new();
        ctx.style.window_padding = Vec2::ZERO;
        ctx.style.cell_padding = Vec2::new(4.0, 2.0);
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(300.0, 100.0), 100.0);

        assert!(begin_table_ex(
            &mut ctx,
            "tbl",
            2,
            TableFlags::ROW_BG | TableFlags::BORDERS_INNER_H,
            Vec2::new(300.0, 400.0),
            0.0,
        ));
        table_setup_column(&mut ctx, "A");
        table_setup_column(&mut ctx, "B");
        table_headers_row(&mut ctx);

        let mut rows = Vec::new();
        let mut clipper = ListClipper::new();
        clipper.begin(&mut ctx, 50);
        while clipper.step(&mut ctx) {
            for r in clipper.display_start..clipper.display_end {
                table_next_row(&mut ctx);
                rows.push((r, ctx.tables[ctx.current_table_idx.unwrap()].current_row));
                table_set_column_index(&mut ctx, 0);
                ctx.item_size(Vec2::new(50.0, 16.0), -1.0);
            }
        }

        assert!(rows.iter().any(|&(item, _)| item == 0));
        // Header is row 0, so data item `r` must have table.current_row == r + 1.
        for &(item, table_row) in &rows {
            assert_eq!(table_row, item + 1);
        }
        assert!(rows.len() < 20);
        assert!(clipper.items_height > 0.0);

        end_table(&mut ctx);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn reuse_clipper_across_frames_preserves_capacity() {
        let mut ctx = Context::new();
        ctx.style.window_padding = Vec2::ZERO;
        ctx.style.item_spacing = Vec2::new(8.0, 4.0);
        let mut clipper = ListClipper::new();

        // Warmup frame
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(200.0, 60.0), 200.0);
        clipper.begin_ex(&mut ctx, 100, 20.0);
        clipper.include_item_by_index(2);
        clipper.include_item_by_index(80);
        while clipper.step(&mut ctx) {
            for _ in clipper.display_start..clipper.display_end {
                emit_fixed_item(&mut ctx, 20.0);
            }
        }
        ctx.end();
        ctx.end_frame();
        let cap_after_warmup = clipper.ranges.capacity();
        assert!(cap_after_warmup >= 3);

        // Subsequent frame reuses the same Vec capacity without reallocating.
        begin_test_window(&mut ctx, Vec2::ZERO, Vec2::new(200.0, 60.0), 200.0);
        clipper.begin_ex(&mut ctx, 100, 20.0);
        clipper.include_item_by_index(2);
        clipper.include_item_by_index(80);
        while clipper.step(&mut ctx) {
            for _ in clipper.display_start..clipper.display_end {
                emit_fixed_item(&mut ctx, 20.0);
            }
        }
        ctx.end();
        ctx.end_frame();
        assert_eq!(clipper.ranges.capacity(), cap_after_warmup);
    }
}
