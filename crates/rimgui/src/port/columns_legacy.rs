// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Legacy Dear ImGui columns API (`ImGui::Columns`, `NextColumn`,
//! `GetColumnWidth`, `SetColumnWidth`, `GetColumnOffset`, `SetColumnOffset`).
//!
//! State is held explicitly in [`ColumnsState`] (flat arena indexed by
//! [`WindowIdx`] and [`Id`]) with zero global statics, zero `Rc<RefCell<_>>`,
//! zero raw pointers, and zero heap allocations in hot loops after warmup.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};
use std::collections::HashMap;

use crate::context::Context;
use crate::define_flags;
use crate::draw::DrawListSplitter;
use crate::types::{Col, Id, MouseButton, MouseCursor, Rect, Vec2, WindowFlags, WindowIdx, hash_data};

// ---------------------------------------------------------------------------
// Constants (matching Dear ImGui defaults)
// ---------------------------------------------------------------------------

/// Minimum spacing between adjacent columns (`ImGuiStyle::ColumnsMinSpacing`).
pub const COLUMNS_MIN_SPACING: f32 = 6.0;

/// Minimum width of a column during interactive dragging.
pub const COLUMNS_MIN_WIDTH: f32 = 4.0;

/// Half-width in pixels of the vertical border drag hit rectangle.
pub const COLUMNS_DRAG_HIT_HALF_WIDTH: f32 = 4.0;

// ---------------------------------------------------------------------------
// Flags & Data structures (1:1 Dear ImGui ImGuiOldColumn*)
// ---------------------------------------------------------------------------

define_flags! {
    /// Flags for [`begin_columns`] matching Dear ImGui's `ImGuiOldColumnFlags_`.
    pub struct OldColumnsFlags(u32) {
        const NONE = 0;
        /// Disable column borders.
        const NO_BORDER = 1 << 0;
        /// Disable user resizing of columns by dragging dividers.
        const NO_RESIZE = 1 << 1;
        /// Disable column width preservation when resizing.
        const NO_PRESERVE_WIDTHS = 1 << 2;
        /// Disable forcing columns to fit within the host window work rect.
        const NO_FORCE_WITHIN_WINDOW = 1 << 3;
        /// Grow parent window `cursor_max_pos.x` to cover the full columns span.
        const GROW_PARENT_CONTENTS_SIZE = 1 << 4;
        /// Internal flag: disable direct mouse dragging of column borders.
        const NO_DIRECT_RESIZE = 1 << 30;
    }
}

/// Per-column persistent geometry matching Dear ImGui's `ImGuiOldColumnData`.
#[derive(Copy, Clone, Debug, Default)]
pub struct OldColumnData {
    /// Normalized horizontal offset from `off_min_x` (0.0 at left edge, 1.0 at right edge).
    pub offset_norm: f32,
    /// Snapshot of `offset_norm` captured before an interactive resize begins.
    pub offset_norm_before_resize: f32,
    /// Per-column flags.
    pub flags: OldColumnsFlags,
    /// Screen-space clip rectangle computed for this column.
    pub clip_rect: Rect,
}

/// Persistent state for a legacy column set matching Dear ImGui's `ImGuiOldColumns`.
#[derive(Clone, Debug)]
pub struct OldColumns {
    pub id: Id,
    pub flags: OldColumnsFlags,
    pub is_first_frame: bool,
    pub is_being_resized: bool,
    pub current: usize,
    pub count: usize,
    /// Offset from `window.pos.x` to the left edge of column 0.
    pub off_min_x: f32,
    /// Offset from `window.pos.x` to the right edge of the last column.
    pub off_max_x: f32,
    pub line_min_y: f32,
    pub line_max_y: f32,
    pub host_cursor_pos_y: f32,
    pub host_cursor_max_pos_x: f32,
    pub host_initial_clip_rect: Rect,
    pub host_backup_clip_rect: Rect,
    pub host_backup_parent_work_rect: Rect,
    pub host_backup_work_rect: Rect,
    pub host_backup_indent: f32,
    pub host_backup_columns_offset: f32,
    /// `count + 1` entries where entry `count` is the right-edge sentinel.
    pub columns: Vec<OldColumnData>,
    pub splitter: DrawListSplitter,
    pub splitter_active: bool,
    pub clip_rect_pushed: bool,
    pub background_channel_depth: usize,
    pub saved_channel_before_bg: usize,
    pub last_frame_active: i32,
}

impl OldColumns {
    fn new(id: Id) -> Self {
        Self {
            id,
            flags: OldColumnsFlags::NONE,
            is_first_frame: true,
            is_being_resized: false,
            current: 0,
            count: 0,
            off_min_x: 0.0,
            off_max_x: 0.0,
            line_min_y: 0.0,
            line_max_y: 0.0,
            host_cursor_pos_y: 0.0,
            host_cursor_max_pos_x: 0.0,
            host_initial_clip_rect: Rect::ZERO,
            host_backup_clip_rect: Rect::ZERO,
            host_backup_parent_work_rect: Rect::ZERO,
            host_backup_work_rect: Rect::ZERO,
            host_backup_indent: 0.0,
            host_backup_columns_offset: 0.0,
            columns: Vec::new(),
            splitter: DrawListSplitter::new(),
            splitter_active: false,
            clip_rect_pushed: false,
            background_channel_depth: 0,
            saved_channel_before_bg: 0,
            last_frame_active: -1,
        }
    }
}

/// Reusable arena storing all legacy [`OldColumns`] state across frames.
///
/// Pass a `&mut ColumnsState` alongside `&mut Context` to [`columns`],
/// [`begin_columns`], [`next_column`], [`end_columns`], and related functions.
#[derive(Clone, Debug, Default)]
pub struct ColumnsState {
    pub pool: Vec<OldColumns>,
    pub by_id: HashMap<Id, usize>,
    current_by_window: Vec<Option<usize>>,
}

impl ColumnsState {
    /// Creates an empty [`ColumnsState`].
    #[inline]
    pub fn new() -> Self {
        Self {
            pool: Vec::new(),
            by_id: HashMap::new(),
            current_by_window: Vec::new(),
        }
    }

    /// Clears all stored column sets and active window bindings.
    #[inline]
    pub fn clear(&mut self) {
        self.pool.clear();
        self.by_id.clear();
        self.current_by_window.clear();
    }

    /// Resets per-frame active column bindings while preserving column widths and capacity.
    #[inline]
    pub fn reset_for_new_frame(&mut self) {
        self.current_by_window.fill(None);
    }

    /// Returns the pool index of the active column set for `win_idx`, if any.
    #[inline]
    pub fn current_columns_idx(&self, win_idx: WindowIdx) -> Option<usize> {
        if !win_idx.is_valid() {
            return None;
        }
        self.current_by_window.get(win_idx.as_usize()).copied().flatten()
    }

    /// Returns a shared reference to the active column set for `win_idx`, if any.
    #[inline]
    pub fn current_columns(&self, win_idx: WindowIdx) -> Option<&OldColumns> {
        let idx = self.current_columns_idx(win_idx)?;
        self.pool.get(idx)
    }

    /// Returns a mutable reference to the active column set for `win_idx`, if any.
    #[inline]
    pub fn current_columns_mut(&mut self, win_idx: WindowIdx) -> Option<&mut OldColumns> {
        let idx = self.current_columns_idx(win_idx)?;
        self.pool.get_mut(idx)
    }

    /// Looks up a persistent column set by its [`Id`].
    #[inline]
    pub fn find_columns_by_id(&self, id: Id) -> Option<usize> {
        self.by_id.get(&id).copied()
    }

    /// Finds an existing column set by `id`, or allocates a new one in the arena.
    pub fn find_or_create_columns(&mut self, id: Id) -> usize {
        if let Some(&idx) = self.by_id.get(&id) {
            return idx;
        }
        let idx = self.pool.len();
        self.pool.push(OldColumns::new(id));
        self.by_id.insert(id, idx);
        idx
    }

    #[inline]
    fn set_current_columns_idx(&mut self, win_idx: WindowIdx, col_idx: Option<usize>) {
        if !win_idx.is_valid() {
            return;
        }
        let w = win_idx.as_usize();
        if self.current_by_window.len() <= w {
            self.current_by_window.resize(w + 1, None);
        }
        self.current_by_window[w] = col_idx;
    }
}

// ---------------------------------------------------------------------------
// ID & normalized offset math helpers (1:1 Dear ImGui)
// ---------------------------------------------------------------------------

/// Computes a deterministic column-set [`Id`] matching `ImGui::GetColumnsID`.
///
/// Uses `str_id` hashed against the current window's ID stack when non-empty;
/// otherwise hashes `"#COL_0x<COUNT>"` into a stack buffer (zero allocations).
pub fn get_columns_id(ctx: &Context, str_id: &str, columns_count: usize) -> Id {
    let win = ctx.current_window();
    if !str_id.is_empty() {
        return win.get_id_str(str_id);
    }
    let seed = win.id_stack.last().copied().unwrap_or(win.id);
    let mut buf = [0u8; 32];
    let prefix = b"#COL_0x";
    buf[..prefix.len()].copy_from_slice(prefix);
    let mut len = prefix.len();

    let mut v = columns_count;
    let mut digits = [0u8; 16];
    let mut dlen = 0usize;
    if v == 0 {
        digits[0] = b'0';
        dlen = 1;
    } else {
        while v > 0 && dlen < digits.len() {
            let nibble = (v & 0xF) as u8;
            digits[dlen] = if nibble < 10 {
                b'0' + nibble
            } else {
                b'A' + (nibble - 10)
            };
            dlen += 1;
            v >>= 4;
        }
    }
    for i in (0..dlen).rev() {
        buf[len] = digits[i];
        len += 1;
    }
    hash_data(&buf[..len], seed.raw())
}

/// Converts a normalized column offset `[0..1]` into pixel distance from `off_min_x`.
#[inline]
pub fn get_column_offset_from_norm(columns: &OldColumns, offset_norm: f32) -> f32 {
    offset_norm * (columns.off_max_x - columns.off_min_x)
}

/// Converts a pixel distance from `off_min_x` into a normalized column offset `[0..1]`.
#[inline]
pub fn get_column_norm_from_offset(columns: &OldColumns, offset: f32) -> f32 {
    let span = columns.off_max_x - columns.off_min_x;
    if span.abs() > f32::EPSILON {
        offset / span
    } else {
        0.0
    }
}

/// Returns the width of column `column_index` in pixels (`GetColumnWidthEx`).
#[inline]
pub fn get_column_width_ex(columns: &OldColumns, column_index: usize, before_resize: bool) -> f32 {
    if column_index >= columns.count || column_index + 1 >= columns.columns.len() {
        return 0.0;
    }
    let norm = if before_resize {
        columns.columns[column_index + 1].offset_norm_before_resize
            - columns.columns[column_index].offset_norm_before_resize
    } else {
        columns.columns[column_index + 1].offset_norm - columns.columns[column_index].offset_norm
    };
    get_column_offset_from_norm(columns, norm)
}

/// Clamps a dragged divider offset relative to `off_min_x` between adjacent columns
/// while respecting `min_width` (1:1 Dear ImGui `GetDraggedColumnOffset`).
#[inline]
pub fn get_dragged_column_offset(
    columns: &OldColumns,
    column_index: usize,
    target_offset: f32,
    min_width: f32,
) -> f32 {
    if column_index == 0 || column_index >= columns.count || column_index + 1 >= columns.columns.len()
    {
        return target_offset;
    }
    let left = get_column_offset_from_norm(columns, columns.columns[column_index - 1].offset_norm);
    let right = get_column_offset_from_norm(columns, columns.columns[column_index + 1].offset_norm);
    let clamped_min = min_width.max(0.0).min((right - left).max(0.0) * 0.5);
    target_offset.clamp(left + clamped_min, right - clamped_min)
}

// ---------------------------------------------------------------------------
// Internal layout & clipping helper
// ---------------------------------------------------------------------------

fn apply_column_layout(
    ctx: &mut Context,
    state: &mut ColumnsState,
    win_idx: WindowIdx,
    col_idx: usize,
    target_col: usize,
    cursor_y: Option<f32>,
) {
    let item_spacing_x = ctx.style.item_spacing.x;
    let win_pos_x = ctx.windows[win_idx.as_usize()].pos.x;
    let dl_idx = ctx.windows[win_idx.as_usize()].draw_list_idx;

    let (
        work_min_x,
        work_max_x,
        col_clip_rect,
        host_backup_clip_rect,
        splitter_active,
        was_clip_pushed,
    ) = {
        let cols = &mut state.pool[col_idx];
        let count = cols.count;
        debug_assert!(target_col < count && target_col + 1 < cols.columns.len());
        cols.current = target_col;

        let x1 = (win_pos_x
            + cols.off_min_x
            + get_column_offset_from_norm(cols, cols.columns[target_col].offset_norm))
        .floor();
        let x2 = (win_pos_x
            + cols.off_min_x
            + get_column_offset_from_norm(cols, cols.columns[target_col + 1].offset_norm))
        .floor();

        let half_pad = item_spacing_x * 0.5;
        let pad_l = if target_col == 0 { 0.0 } else { half_pad };
        let pad_r = if target_col + 1 == count { 0.0 } else { half_pad };
        let w_min = (x1 + pad_l).min(x2);
        let w_max = (x2 - pad_r).max(w_min);

        let cr = Rect::from_coords(
            x1,
            cols.host_initial_clip_rect.min.y,
            x2,
            cols.host_initial_clip_rect.max.y,
        )
        .clip_with_full(cols.host_initial_clip_rect);
        cols.columns[target_col].clip_rect = cr;

        let pushed = cols.clip_rect_pushed;
        cols.clip_rect_pushed = false;
        (
            w_min,
            w_max,
            cr,
            cols.host_backup_clip_rect,
            cols.splitter_active,
            pushed,
        )
    };

    if was_clip_pushed {
        ctx.draw_lists[dl_idx].pop_clip_rect();
    }

    if splitter_active {
        let cols = &mut state.pool[col_idx];
        // Channel 0 is reserved for background; column i maps to channel 1 + i.
        cols.splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], 1 + target_col);
    }

    let win = &mut ctx.windows[win_idx.as_usize()];
    win.work_rect.min.x = work_min_x;
    win.work_rect.max.x = work_max_x;
    win.dc.indent = 0.0;
    win.dc.columns_offset = 0.0;
    win.clip_rect = host_backup_clip_rect.clip_with_full(col_clip_rect);

    if let Some(y) = cursor_y {
        win.dc.cursor_pos = Vec2::new(work_min_x, y);
        win.dc.cursor_pos_prev_line = win.dc.cursor_pos;
        win.dc.curr_line_size = Vec2::ZERO;
        win.dc.curr_line_text_base_offset = 0.0;
        win.dc.is_same_line = false;
        win.dc.is_set_pos = false;
    }

    let skip_items = win.skip_items;
    if !skip_items {
        ctx.draw_lists[dl_idx].push_clip_rect(col_clip_rect.min, col_clip_rect.max, true);
        state.pool[col_idx].clip_rect_pushed = true;
    }
}

fn pop_active_column_clip_rect(ctx: &mut Context, state: &mut ColumnsState, win_idx: WindowIdx, col_idx: usize) {
    if state.pool[col_idx].clip_rect_pushed {
        let dl_idx = ctx.windows[win_idx.as_usize()].draw_list_idx;
        ctx.draw_lists[dl_idx].pop_clip_rect();
        state.pool[col_idx].clip_rect_pushed = false;
    }
}

// ---------------------------------------------------------------------------
// Public Columns API (1:1 Dear ImGui)
// ---------------------------------------------------------------------------

/// Sets up a legacy columns layout with default ID and borders enabled (`ImGui::Columns`).
#[inline]
pub fn columns(ctx: &mut Context, state: &mut ColumnsState, count: usize) {
    columns_ex(ctx, state, count, "", true);
}

/// Sets up a legacy columns layout (`ImGui::Columns`).
///
/// Passing `count == 1` terminates any currently active column layout. Calling
/// this again with the same `count` and `id` while already active is a no-op.
pub fn columns_ex(
    ctx: &mut Context,
    state: &mut ColumnsState,
    count: usize,
    id: &str,
    border: bool,
) {
    assert!(count >= 1, "columns_ex() requires count >= 1");
    let win_idx = ctx.current_window_idx;
    if !win_idx.is_valid() {
        return;
    }

    let columns_id = get_columns_id(ctx, id, count);
    if let Some(existing_idx) = state.current_columns_idx(win_idx) {
        let existing = &state.pool[existing_idx];
        if existing.count == count && existing.id == columns_id {
            return;
        }
        end_columns(ctx, state);
    }

    if count != 1 {
        let flags = if border {
            OldColumnsFlags::NONE
        } else {
            OldColumnsFlags::NO_BORDER
        };
        begin_columns(ctx, state, id, count, flags);
    }
}

/// Begins a legacy columns layout block (`ImGui::BeginColumns`).
///
/// Pair every call to [`begin_columns`] with [`end_columns`].
pub fn begin_columns(
    ctx: &mut Context,
    state: &mut ColumnsState,
    str_id: &str,
    count: usize,
    flags: OldColumnsFlags,
) {
    assert!(count > 1, "begin_columns() requires count > 1");
    let win_idx = ctx.current_window_idx;
    if !win_idx.is_valid() {
        return;
    }
    assert!(
        state.current_columns_idx(win_idx).is_none(),
        "begin_columns() called while columns are already active on this window"
    );

    let id = get_columns_id(ctx, str_id, count);
    let frame_count = ctx.frame_count;

    let (
        win_pos,
        work_rect,
        parent_work_rect,
        clip_rect,
        cursor_pos,
        cursor_max_pos,
        indent,
        columns_offset,
        skip_items,
        dl_idx,
    ) = {
        let win = &ctx.windows[win_idx.as_usize()];
        (
            win.pos,
            win.work_rect,
            win.parent_work_rect,
            win.clip_rect,
            win.dc.cursor_pos,
            win.dc.cursor_max_pos,
            win.dc.indent,
            win.dc.columns_offset,
            win.skip_items,
            win.draw_list_idx,
        )
    };

    let off_min_x = (work_rect.min.x - win_pos.x) + indent;
    let off_max_x = (work_rect.max.x - win_pos.x).max(off_min_x + 1.0);

    let col_idx = state.find_or_create_columns(id);
    {
        let cols = &mut state.pool[col_idx];
        let reset = cols.count != count
            || cols.columns.len() != count + 1
            || flags.contains(OldColumnsFlags::NO_PRESERVE_WIDTHS);

        cols.flags = flags;
        cols.count = count;
        cols.current = 0;
        cols.is_being_resized = false;
        cols.off_min_x = off_min_x;
        cols.off_max_x = off_max_x;
        cols.line_min_y = cursor_pos.y;
        cols.line_max_y = cursor_pos.y;
        cols.host_cursor_pos_y = cursor_pos.y;
        cols.host_cursor_max_pos_x = cursor_max_pos.x;
        cols.host_initial_clip_rect = clip_rect;
        cols.host_backup_clip_rect = clip_rect;
        cols.host_backup_parent_work_rect = parent_work_rect;
        cols.host_backup_work_rect = work_rect;
        cols.host_backup_indent = indent;
        cols.host_backup_columns_offset = columns_offset;
        cols.clip_rect_pushed = false;
        cols.background_channel_depth = 0;
        cols.saved_channel_before_bg = 1;
        cols.last_frame_active = frame_count;

        if reset {
            cols.columns.clear();
            cols.columns.resize_with(count + 1, OldColumnData::default);
            let inv_count = 1.0 / count as f32;
            for (i, col) in cols.columns.iter_mut().enumerate() {
                col.offset_norm = if i == count {
                    1.0
                } else {
                    i as f32 * inv_count
                };
                col.offset_norm_before_resize = col.offset_norm;
                col.flags = OldColumnsFlags::NONE;
                col.clip_rect = Rect::ZERO;
            }
            cols.is_first_frame = true;
        } else {
            cols.columns[0].offset_norm = 0.0;
            if !flags.contains(OldColumnsFlags::NO_FORCE_WITHIN_WINDOW) {
                cols.columns[count].offset_norm = 1.0;
            }
            cols.is_first_frame = false;
        }
    }

    // Split draw list into 1 background channel + `count` column channels.
    if !skip_items {
        let mut splitter = core::mem::take(&mut state.pool[col_idx].splitter);
        splitter.split(&mut ctx.draw_lists[dl_idx], 1 + count);
        state.pool[col_idx].splitter = splitter;
        state.pool[col_idx].splitter_active = true;
    } else {
        state.pool[col_idx].splitter_active = false;
    }

    state.set_current_columns_idx(win_idx, Some(col_idx));
    ctx.push_id_bytes(&id.raw().to_le_bytes());

    apply_column_layout(ctx, state, win_idx, col_idx, 0, Some(cursor_pos.y));
}

/// Advances to the next column, wrapping to column 0 on the next row after the
/// last column (`ImGui::NextColumn`).
pub fn next_column(ctx: &mut Context, state: &mut ColumnsState) {
    let win_idx = ctx.current_window_idx;
    if !win_idx.is_valid() {
        return;
    }
    let Some(col_idx) = state.current_columns_idx(win_idx) else {
        return;
    };

    let (cursor_pos_y, cursor_max_pos_x) = {
        let win = &ctx.windows[win_idx.as_usize()];
        (win.dc.cursor_pos.y, win.dc.cursor_max_pos.x)
    };

    let (next_col, cursor_y) = {
        let cols = &mut state.pool[col_idx];
        cols.line_max_y = cols.line_max_y.max(cursor_pos_y);
        cols.host_cursor_max_pos_x = cols.host_cursor_max_pos_x.max(cursor_max_pos_x);

        let next = cols.current + 1;
        if next < cols.count {
            (next, cols.line_min_y)
        } else {
            cols.line_min_y = cols.line_max_y;
            (0, cols.line_min_y)
        }
    };

    apply_column_layout(ctx, state, win_idx, col_idx, next_col, Some(cursor_y));
}

/// Ends the active legacy columns layout, handles interactive divider resizing,
/// merges draw list channels, and renders column borders (`ImGui::EndColumns`).
pub fn end_columns(ctx: &mut Context, state: &mut ColumnsState) {
    let win_idx = ctx.current_window_idx;
    if !win_idx.is_valid() {
        return;
    }
    let Some(col_idx) = state.current_columns_idx(win_idx) else {
        return;
    };

    // Unwind any active clip rect before restoring host window state.
    pop_active_column_clip_rect(ctx, state, win_idx, col_idx);

    let (
        win_pos,
        win_flags,
        skip_items,
        dl_idx,
        cursor_pos_y,
        cursor_max_pos_x,
    ) = {
        let win = &ctx.windows[win_idx.as_usize()];
        (
            win.pos,
            win.flags,
            win.skip_items,
            win.draw_list_idx,
            win.dc.cursor_pos.y,
            win.dc.cursor_max_pos.x,
        )
    };

    let (
        cols_id,
        flags,
        count,
        off_min_x,
        off_max_x,
        y1,
        y2,
        host_max_x,
        backup_clip_rect,
        backup_parent_work_rect,
        backup_work_rect,
        backup_indent,
        backup_columns_offset,
        splitter_active,
    ) = {
        let cols = &mut state.pool[col_idx];
        cols.line_max_y = cols.line_max_y.max(cursor_pos_y);
        cols.host_cursor_max_pos_x = cols.host_cursor_max_pos_x.max(cursor_max_pos_x);
        cols.is_being_resized = false;
        cols.background_channel_depth = 0;

        (
            cols.id,
            cols.flags,
            cols.count,
            cols.off_min_x,
            cols.off_max_x,
            cols.host_cursor_pos_y,
            cols.line_max_y,
            cols.host_cursor_max_pos_x,
            cols.host_backup_clip_rect,
            cols.host_backup_parent_work_rect,
            cols.host_backup_work_rect,
            cols.host_backup_indent,
            cols.host_backup_columns_offset,
            cols.splitter_active,
        )
    };

    // Merge split draw channels back into the host window draw list.
    if splitter_active {
        let mut splitter = core::mem::take(&mut state.pool[col_idx].splitter);
        splitter.merge(&mut ctx.draw_lists[dl_idx]);
        state.pool[col_idx].splitter = splitter;
        state.pool[col_idx].splitter_active = false;
    }

    // Restore host window rects and indent before hit-testing and drawing dividers.
    {
        let win = &mut ctx.windows[win_idx.as_usize()];
        win.clip_rect = backup_clip_rect;
        win.parent_work_rect = backup_parent_work_rect;
        win.work_rect = backup_work_rect;
        win.dc.indent = backup_indent;
        win.dc.columns_offset = backup_columns_offset;
    }

    state.set_current_columns_idx(win_idx, None);
    ctx.pop_id();

    // Handle divider resizing and vertical border rendering.
    if !skip_items && count > 1 && y2 > y1 {
        let allow_resize = !flags.contains(OldColumnsFlags::NO_RESIZE)
            && !flags.contains(OldColumnsFlags::NO_DIRECT_RESIZE)
            && !win_flags.contains(WindowFlags::NO_INPUTS)
            && !ctx.is_disabled();
        let draw_border = !flags.contains(OldColumnsFlags::NO_BORDER);

        let col_sep = ctx.get_color_u32(Col::Separator);
        let col_sep_hovered = ctx.get_color_u32(Col::SeparatorHovered);
        let col_sep_active = ctx.get_color_u32(Col::SeparatorActive);
        let mouse_pos = ctx.io.mouse_pos;
        let mouse_clicked = ctx.io.mouse_clicked[MouseButton::Left.index()];
        let mouse_down = ctx.io.mouse_down[MouseButton::Left.index()];
        let is_hovered_win = ctx.hovered_window_idx == win_idx;
        let min_w = COLUMNS_MIN_WIDTH.max(ctx.style.item_spacing.x * 0.5);

        for i in 1..count {
            let offset_from_min = {
                let cols = &state.pool[col_idx];
                get_column_offset_from_norm(cols, cols.columns[i].offset_norm)
            };
            let x = (win_pos.x + off_min_x + offset_from_min).floor();
            let hit_rect = Rect::from_coords(
                x - COLUMNS_DRAG_HIT_HALF_WIDTH,
                y1,
                x + COLUMNS_DRAG_HIT_HALF_WIDTH,
                y2,
            );
            let resize_id = hash_data(&(i as u32).to_le_bytes(), cols_id.raw());

            let mut hovered = false;
            let mut held = allow_resize && ctx.active_id == resize_id;

            if allow_resize {
                hovered = is_hovered_win
                    && backup_clip_rect.contains(mouse_pos)
                    && hit_rect.contains(mouse_pos);

                if hovered && !ctx.active_id.is_valid() {
                    ctx.set_hovered_id(resize_id);
                    ctx.mouse_cursor = MouseCursor::ResizeEW;
                    if mouse_clicked {
                        // Snapshot normalized offsets before dragging starts.
                        let cols = &mut state.pool[col_idx];
                        for col in &mut cols.columns {
                            col.offset_norm_before_resize = col.offset_norm;
                        }
                        ctx.set_active_id(resize_id, win_idx);
                        ctx.active_id_click_offset = Vec2::new(x - mouse_pos.x, 0.0);
                        held = true;
                    }
                }

                if held {
                    ctx.keep_alive_id(resize_id);
                    ctx.mouse_cursor = MouseCursor::ResizeEW;
                    if mouse_down {
                        let target_x = mouse_pos.x + ctx.active_id_click_offset.x;
                        let raw_offset = target_x - (win_pos.x + off_min_x);
                        let cols = &mut state.pool[col_idx];
                        let clamped = get_dragged_column_offset(cols, i, raw_offset, min_w);
                        cols.columns[i].offset_norm = get_column_norm_from_offset(cols, clamped);
                        cols.is_being_resized = true;
                    } else {
                        ctx.clear_active_id();
                        held = false;
                    }
                }
            }

            if draw_border {
                let color = if held {
                    col_sep_active
                } else if hovered {
                    col_sep_hovered
                } else {
                    col_sep
                };
                ctx.draw_lists[dl_idx].add_line(Vec2::new(x, y1), Vec2::new(x, y2), color, 1.0);
            }
        }
    }

    // Advance host window cursor to below the tallest column.
    {
        let win = &mut ctx.windows[win_idx.as_usize()];
        win.dc.cursor_pos = Vec2::new(backup_work_rect.min.x + backup_indent, y2);
        win.dc.cursor_pos_prev_line = win.dc.cursor_pos;
        win.dc.cursor_max_pos.y = win.dc.cursor_max_pos.y.max(y2);
        if flags.contains(OldColumnsFlags::GROW_PARENT_CONTENTS_SIZE) {
            win.dc.cursor_max_pos.x = win.dc.cursor_max_pos.x.max(win_pos.x + off_max_x);
        } else {
            win.dc.cursor_max_pos.x = win.dc.cursor_max_pos.x.max(host_max_x);
        }
        win.dc.curr_line_size = Vec2::ZERO;
        win.dc.curr_line_text_base_offset = 0.0;
        win.dc.is_same_line = false;
        win.dc.is_set_pos = false;
    }

    let cols = &mut state.pool[col_idx];
    cols.is_first_frame = false;
    cols.last_frame_active = ctx.frame_count;
}

// ---------------------------------------------------------------------------
// Background channel & clip rect helpers (1:1 Dear ImGui internal API)
// ---------------------------------------------------------------------------

/// Switches draw output to the columns background channel (behind column items)
/// matching `ImGui::PushColumnsBackground`.
pub fn push_columns_background(ctx: &mut Context, state: &mut ColumnsState) {
    let win_idx = ctx.current_window_idx;
    if !win_idx.is_valid() {
        return;
    }
    let Some(col_idx) = state.current_columns_idx(win_idx) else {
        return;
    };
    let dl_idx = ctx.windows[win_idx.as_usize()].draw_list_idx;
    let cols = &mut state.pool[col_idx];
    if cols.background_channel_depth == 0 {
        cols.saved_channel_before_bg = 1 + cols.current;
        if cols.splitter_active {
            cols.splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], 0);
        }
    }
    cols.background_channel_depth += 1;
}

/// Restores draw output from the columns background channel back to the active
/// column channel matching `ImGui::PopColumnsBackground`.
pub fn pop_columns_background(ctx: &mut Context, state: &mut ColumnsState) {
    let win_idx = ctx.current_window_idx;
    if !win_idx.is_valid() {
        return;
    }
    let Some(col_idx) = state.current_columns_idx(win_idx) else {
        return;
    };
    let dl_idx = ctx.windows[win_idx.as_usize()].draw_list_idx;
    let cols = &mut state.pool[col_idx];
    if cols.background_channel_depth == 0 {
        return;
    }
    cols.background_channel_depth -= 1;
    if cols.background_channel_depth == 0 && cols.splitter_active {
        let ch = cols.saved_channel_before_bg;
        cols.splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], ch);
    }
}

/// Updates the active clip rectangle to match `column_index`
/// (`ImGui::PushColumnClipRect`).
pub fn push_column_clip_rect(ctx: &mut Context, state: &mut ColumnsState, column_index: usize) {
    let win_idx = ctx.current_window_idx;
    if !win_idx.is_valid() {
        return;
    }
    let Some(col_idx) = state.current_columns_idx(win_idx) else {
        return;
    };
    if column_index >= state.pool[col_idx].count {
        return;
    }
    let win_pos_x = ctx.windows[win_idx.as_usize()].pos.x;
    let dl_idx = ctx.windows[win_idx.as_usize()].draw_list_idx;
    let (cr, host_backup, was_pushed) = {
        let cols = &mut state.pool[col_idx];
        let x1 = (win_pos_x
            + cols.off_min_x
            + get_column_offset_from_norm(cols, cols.columns[column_index].offset_norm))
        .floor();
        let x2 = (win_pos_x
            + cols.off_min_x
            + get_column_offset_from_norm(cols, cols.columns[column_index + 1].offset_norm))
        .floor();
        let cr = Rect::from_coords(
            x1,
            cols.host_initial_clip_rect.min.y,
            x2,
            cols.host_initial_clip_rect.max.y,
        )
        .clip_with_full(cols.host_initial_clip_rect);
        cols.columns[column_index].clip_rect = cr;
        let pushed = cols.clip_rect_pushed;
        cols.clip_rect_pushed = false;
        (cr, cols.host_backup_clip_rect, pushed)
    };
    if was_pushed {
        ctx.draw_lists[dl_idx].pop_clip_rect();
    }
    let win = &mut ctx.windows[win_idx.as_usize()];
    win.clip_rect = host_backup.clip_with_full(cr);
    if !win.skip_items {
        ctx.draw_lists[dl_idx].push_clip_rect(cr.min, cr.max, true);
        state.pool[col_idx].clip_rect_pushed = true;
    }
}

// ---------------------------------------------------------------------------
// Public queries & setters (1:1 Dear ImGui)
// ---------------------------------------------------------------------------

/// Returns the index of the current column (`ImGui::GetColumnIndex`).
#[inline]
pub fn get_column_index(ctx: &Context, state: &ColumnsState) -> usize {
    state
        .current_columns(ctx.current_window_idx)
        .map_or(0, |c| c.current)
}

/// Returns the total number of columns in the current column set, or `1` if not
/// inside columns (`ImGui::GetColumnsCount`).
#[inline]
pub fn get_columns_count(ctx: &Context, state: &ColumnsState) -> usize {
    state
        .current_columns(ctx.current_window_idx)
        .map_or(1, |c| c.count)
}

/// Returns the horizontal offset in pixels of `column_index` from `window.pos.x`
/// (`ImGui::GetColumnOffset`). Pass a negative index to query the current column.
pub fn get_column_offset(ctx: &Context, state: &ColumnsState, column_index: i32) -> f32 {
    let Some(cols) = state.current_columns(ctx.current_window_idx) else {
        return 0.0;
    };
    let ci = if column_index < 0 {
        cols.current
    } else {
        column_index as usize
    };
    if ci >= cols.columns.len() {
        return cols.off_max_x;
    }
    cols.off_min_x + get_column_offset_from_norm(cols, cols.columns[ci].offset_norm)
}

/// Sets the horizontal offset in pixels of `column_index` relative to `window.pos.x`
/// (`ImGui::SetColumnOffset`). Pass a negative index to target the current column.
pub fn set_column_offset(ctx: &mut Context, state: &mut ColumnsState, column_index: i32, offset_x: f32) {
    let win_idx = ctx.current_window_idx;
    if !win_idx.is_valid() {
        return;
    }
    let Some(col_idx) = state.current_columns_idx(win_idx) else {
        return;
    };

    let mut ci = if column_index < 0 {
        state.pool[col_idx].current
    } else {
        column_index as usize
    };
    if ci == 0 || ci >= state.pool[col_idx].columns.len() {
        return;
    }

    let mut target = offset_x;
    let mut needs_layout_refresh = false;
    let min_spacing = COLUMNS_MIN_SPACING;

    {
        let cols = &mut state.pool[col_idx];
        let count = cols.count;
        let force_within = !cols.flags.contains(OldColumnsFlags::NO_FORCE_WITHIN_WINDOW);
        let preserve_widths_flag = !cols.flags.contains(OldColumnsFlags::NO_PRESERVE_WIDTHS);

        // Iterative propagation avoids recursion while matching Dear ImGui semantics.
        loop {
            let cur_offset =
                cols.off_min_x + get_column_offset_from_norm(cols, cols.columns[ci].offset_norm);
            let preserve_width = preserve_widths_flag && target < cur_offset && ci < count;
            let saved_width = if preserve_width {
                get_column_width_ex(cols, ci, false)
            } else {
                0.0
            };

            let min_allowed = if force_within {
                cols.off_min_x + min_spacing * ci as f32
            } else {
                cols.off_min_x
            };
            let max_allowed = if force_within {
                (cols.off_max_x - min_spacing * count.saturating_sub(ci) as f32).max(min_allowed)
            } else {
                f32::MAX
            };
            let clamped = target.clamp(min_allowed, max_allowed);
            cols.columns[ci].offset_norm =
                get_column_norm_from_offset(cols, clamped - cols.off_min_x);

            if ci == cols.current || ci == cols.current + 1 {
                needs_layout_refresh = true;
            }

            if preserve_width && ci + 1 < count {
                target = clamped + saved_width.max(min_spacing);
                ci += 1;
                continue;
            }

            // Keep subsequent columns non-overlapping when pushing forward.
            if ci + 1 < count {
                let next_offset = cols.off_min_x
                    + get_column_offset_from_norm(cols, cols.columns[ci + 1].offset_norm);
                if clamped + min_spacing > next_offset {
                    target = clamped + min_spacing;
                    ci += 1;
                    continue;
                }
            }
            break;
        }
    }

    if needs_layout_refresh {
        let current = state.pool[col_idx].current;
        apply_column_layout(ctx, state, win_idx, col_idx, current, None);
    }
}

/// Returns the width in pixels of `column_index` (`ImGui::GetColumnWidth`).
///
/// Pass a negative index to query the current column. Returns available content
/// region width when no column layout is active.
pub fn get_column_width(ctx: &Context, state: &ColumnsState, column_index: i32) -> f32 {
    let Some(cols) = state.current_columns(ctx.current_window_idx) else {
        return ctx.get_content_region_avail().x;
    };
    let ci = if column_index < 0 {
        cols.current
    } else {
        column_index as usize
    };
    get_column_width_ex(cols, ci, false)
}

/// Sets the width in pixels of `column_index` (`ImGui::SetColumnWidth`).
///
/// Pass a negative index to target the current column. Implemented in terms of
/// [`set_column_offset`] for `column_index + 1` matching Dear ImGui 1:1.
pub fn set_column_width(ctx: &mut Context, state: &mut ColumnsState, column_index: i32, width: f32) {
    let Some(cols) = state.current_columns(ctx.current_window_idx) else {
        return;
    };
    let ci = if column_index < 0 {
        cols.current
    } else {
        column_index as usize
    };
    if ci >= cols.count {
        return;
    }
    let start_offset = get_column_offset(ctx, state, ci as i32);
    set_column_offset(ctx, state, (ci + 1) as i32, start_offset + width);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;

    fn setup_ctx_and_window(w: f32, h: f32) -> (Context, ColumnsState) {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(20.0, 30.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(w, h), Cond::ALWAYS);
        let open = ctx.begin("TestCols");
        assert!(open);
        (ctx, ColumnsState::new())
    }

    #[test]
    fn columns_default_even_split_and_queries() {
        let (mut ctx, mut state) = setup_ctx_and_window(400.0, 300.0);

        // Before entering columns, defaults match Dear ImGui.
        assert_eq!(get_columns_count(&ctx, &state), 1);
        assert_eq!(get_column_index(&ctx, &state), 0);
        assert_eq!(get_column_offset(&ctx, &state, 0), 0.0);
        let avail_w = get_column_width(&ctx, &state, -1);
        assert!(avail_w > 0.0);

        columns_ex(&mut ctx, &mut state, 4, "grid4", true);
        assert_eq!(get_columns_count(&ctx, &state), 4);
        assert_eq!(get_column_index(&ctx, &state), 0);

        let w0 = get_column_width(&ctx, &state, 0);
        let w1 = get_column_width(&ctx, &state, 1);
        let w2 = get_column_width(&ctx, &state, 2);
        let w3 = get_column_width(&ctx, &state, 3);
        assert!((w0 - w1).abs() < 0.01);
        assert!((w1 - w2).abs() < 0.01);
        assert!((w2 - w3).abs() < 0.01);
        assert!((w0 + w1 + w2 + w3 - avail_w).abs() < 1.5);

        // Offsets are strictly increasing.
        let o0 = get_column_offset(&ctx, &state, 0);
        let o1 = get_column_offset(&ctx, &state, 1);
        let o2 = get_column_offset(&ctx, &state, 2);
        let o3 = get_column_offset(&ctx, &state, 3);
        let o4 = get_column_offset(&ctx, &state, 4);
        assert!(o0 < o1 && o1 < o2 && o2 < o3 && o3 < o4);

        columns(&mut ctx, &mut state, 1);
        assert_eq!(get_columns_count(&ctx, &state), 1);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn next_column_advances_and_wraps_rows() {
        let (mut ctx, mut state) = setup_ctx_and_window(400.0, 300.0);
        begin_columns(&mut ctx, &mut state, "wrap_test", 3, OldColumnsFlags::NONE);

        let start_y = ctx.get_cursor_screen_pos().y;
        assert_eq!(get_column_index(&ctx, &state), 0);
        ctx.item_size(Vec2::new(40.0, 20.0), 0.0);

        next_column(&mut ctx, &mut state);
        assert_eq!(get_column_index(&ctx, &state), 1);
        assert_eq!(ctx.get_cursor_screen_pos().y, start_y);
        // Column 1 is taller than column 0.
        ctx.item_size(Vec2::new(40.0, 50.0), 0.0);

        next_column(&mut ctx, &mut state);
        assert_eq!(get_column_index(&ctx, &state), 2);
        assert_eq!(ctx.get_cursor_screen_pos().y, start_y);
        ctx.item_size(Vec2::new(40.0, 10.0), 0.0);

        // Wrapping back to column 0 starts below the tallest column (50 + item_spacing.y).
        next_column(&mut ctx, &mut state);
        assert_eq!(get_column_index(&ctx, &state), 0);
        let row2_y = ctx.get_cursor_screen_pos().y;
        assert!((row2_y - (start_y + 50.0 + ctx.style.item_spacing.y)).abs() < 0.01);

        end_columns(&mut ctx, &mut state);
        assert_eq!(get_columns_count(&ctx, &state), 1);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn set_column_width_and_offset_preserve_adjacent_widths() {
        let (mut ctx, mut state) = setup_ctx_and_window(316.0, 200.0);
        begin_columns(&mut ctx, &mut state, "resize_test", 3, OldColumnsFlags::NONE);

        let w0_init = get_column_width(&ctx, &state, 0);
        let w1_init = get_column_width(&ctx, &state, 1);
        assert!((w0_init - w1_init).abs() < 0.01);

        // Shrink column 0 by 40px; column 1 should preserve its initial width.
        set_column_width(&mut ctx, &mut state, 0, w0_init - 40.0);
        let w0_after = get_column_width(&ctx, &state, 0);
        let w1_after = get_column_width(&ctx, &state, 1);
        assert!((w0_after - (w0_init - 40.0)).abs() < 0.5);
        assert!((w1_after - w1_init).abs() < 0.5);

        // Direct offset clamping prevents exceeding bounds.
        set_column_offset(&mut ctx, &mut state, 1, 9999.0);
        let o1 = get_column_offset(&ctx, &state, 1);
        let o2 = get_column_offset(&ctx, &state, 2);
        let o3 = get_column_offset(&ctx, &state, 3);
        assert!(o1 < o2 && o2 < o3);

        end_columns(&mut ctx, &mut state);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn no_preserve_widths_and_no_force_within_window_flags() {
        let (mut ctx, mut state) = setup_ctx_and_window(300.0, 200.0);
        let flags = OldColumnsFlags::NO_PRESERVE_WIDTHS | OldColumnsFlags::NO_FORCE_WITHIN_WINDOW;
        begin_columns(&mut ctx, &mut state, "flags_test", 3, flags);

        let o2_before = get_column_offset(&ctx, &state, 2);
        set_column_width(&mut ctx, &mut state, 0, 50.0);
        let o2_after = get_column_offset(&ctx, &state, 2);
        // With NO_PRESERVE_WIDTHS, shrinking column 0 leaves divider 2 untouched.
        assert!((o2_before - o2_after).abs() < 0.01);

        // With NO_FORCE_WITHIN_WINDOW, right sentinel may exceed initial window width.
        set_column_width(&mut ctx, &mut state, 2, 500.0);
        assert!(get_column_width(&ctx, &state, 2) > 499.0);

        end_columns(&mut ctx, &mut state);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn same_columns_call_is_noop_and_widths_persist_across_frames() {
        let (mut ctx, mut state) = setup_ctx_and_window(400.0, 300.0);

        columns_ex(&mut ctx, &mut state, 2, "persist", true);
        let id_len_after_begin = ctx.current_window().id_stack.len();
        set_column_width(&mut ctx, &mut state, 0, 120.0);
        // Repeating the identical call must not reset widths or double-push IDs.
        columns_ex(&mut ctx, &mut state, 2, "persist", true);
        assert_eq!(ctx.current_window().id_stack.len(), id_len_after_begin);
        assert!((get_column_width(&ctx, &state, 0) - 120.0).abs() < 0.5);
        columns(&mut ctx, &mut state, 1);
        ctx.end();
        ctx.end_frame();

        // Next frame should reuse the persisted width for "persist".
        state.reset_for_new_frame();
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(20.0, 30.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), Cond::ALWAYS);
        assert!(ctx.begin("TestCols"));
        columns_ex(&mut ctx, &mut state, 2, "persist", true);
        assert!((get_column_width(&ctx, &state, 0) - 120.0).abs() < 0.5);
        columns(&mut ctx, &mut state, 1);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn dragged_column_offset_clamps_cleanly() {
        let mut cols = OldColumns::new(Id(42));
        cols.count = 3;
        cols.off_min_x = 0.0;
        cols.off_max_x = 300.0;
        cols.columns = vec![
            OldColumnData { offset_norm: 0.0, ..OldColumnData::default() },
            OldColumnData { offset_norm: 1.0 / 3.0, ..OldColumnData::default() },
            OldColumnData { offset_norm: 2.0 / 3.0, ..OldColumnData::default() },
            OldColumnData { offset_norm: 1.0, ..OldColumnData::default() },
        ];
        assert_eq!(get_dragged_column_offset(&cols, 1, -50.0, 10.0), 10.0);
        assert_eq!(get_dragged_column_offset(&cols, 1, 250.0, 10.0), 190.0);
        assert_eq!(get_dragged_column_offset(&cols, 1, 120.0, 10.0), 120.0);
        // Very narrow span should clamp to midpoint without inverting.
        assert_eq!(get_dragged_column_offset(&cols, 1, 50.0, 500.0), 100.0);
    }

    #[test]
    fn background_channel_and_border_rendering_balance() {
        let (mut ctx, mut state) = setup_ctx_and_window(400.0, 200.0);
        let dl_idx = ctx.current_window().draw_list_idx;
        let cmds_before = ctx.draw_lists[dl_idx].cmd_buffer.len();
        let clip_before = ctx.draw_lists[dl_idx].current_clip_rect();

        begin_columns(&mut ctx, &mut state, "bg_test", 2, OldColumnsFlags::NONE);
        push_columns_background(&mut ctx, &mut state);
        ctx.draw_lists[dl_idx].add_rect_filled(
            Vec2::new(28.0, 60.0),
            Vec2::new(380.0, 90.0),
            0x40_FF_00_00,
        );
        pop_columns_background(&mut ctx, &mut state);

        ctx.item_size(Vec2::new(50.0, 40.0), 0.0);
        next_column(&mut ctx, &mut state);
        ctx.item_size(Vec2::new(50.0, 40.0), 0.0);
        push_column_clip_rect(&mut ctx, &mut state, 1);
        end_columns(&mut ctx, &mut state);

        let dl = &ctx.draw_lists[dl_idx];
        assert!(dl.cmd_buffer.len() >= cmds_before);
        // Divider line should have emitted vertices/indices.
        assert!(!dl.idx_buffer.is_empty());
        assert_eq!(dl.current_clip_rect(), clip_before);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn interactive_border_drag_updates_column_width() {
        let (mut ctx, mut state) = setup_ctx_and_window(400.0, 200.0);
        begin_columns(&mut ctx, &mut state, "drag_cols", 2, OldColumnsFlags::NONE);
        let divider_x = (ctx.current_window().pos.x + get_column_offset(&ctx, &state, 1)).floor();
        let top_y = ctx.get_cursor_screen_pos().y;
        ctx.item_size(Vec2::new(20.0, 60.0), 0.0);
        end_columns(&mut ctx, &mut state);
        ctx.end();
        ctx.end_frame();

        // Simulate mouse down on divider.
        state.reset_for_new_frame();
        ctx.add_mouse_pos_event(divider_x, top_y + 20.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(20.0, 30.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 200.0), Cond::ALWAYS);
        assert!(ctx.begin("TestCols"));
        ctx.hovered_window_idx = ctx.current_window_idx;
        begin_columns(&mut ctx, &mut state, "drag_cols", 2, OldColumnsFlags::NONE);
        let old_w0 = get_column_width(&ctx, &state, 0);
        ctx.item_size(Vec2::new(20.0, 60.0), 0.0);
        end_columns(&mut ctx, &mut state);
        assert!(ctx.active_id.is_valid());
        assert_eq!(ctx.mouse_cursor, MouseCursor::ResizeEW);
        ctx.end();
        ctx.end_frame();

        // Drag divider right by 35px.
        state.reset_for_new_frame();
        ctx.add_mouse_pos_event(divider_x + 35.0, top_y + 20.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(20.0, 30.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 200.0), Cond::ALWAYS);
        assert!(ctx.begin("TestCols"));
        ctx.hovered_window_idx = ctx.current_window_idx;
        begin_columns(&mut ctx, &mut state, "drag_cols", 2, OldColumnsFlags::NONE);
        ctx.item_size(Vec2::new(20.0, 60.0), 0.0);
        end_columns(&mut ctx, &mut state);
        let new_w0 = {
            let idx = state.find_columns_by_id(get_columns_id(&ctx, "drag_cols", 2)).unwrap();
            get_column_width_ex(&state.pool[idx], 0, false)
        };
        assert!((new_w0 - (old_w0 + 35.0)).abs() < 1.5);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn get_columns_id_is_deterministic_and_unique_per_count() {
        let (ctx, _state) = setup_ctx_and_window(400.0, 200.0);
        let a = get_columns_id(&ctx, "", 2);
        let b = get_columns_id(&ctx, "", 2);
        let c = get_columns_id(&ctx, "", 3);
        let d = get_columns_id(&ctx, "named", 2);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
        assert!(a.is_valid());
    }
}
