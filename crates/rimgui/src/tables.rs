// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::draw::DrawListSplitter;
use crate::types::{
    Col, Id, MouseButton, MouseCursor, Rect, Vec2, find_rendered_text_end, hash_data,
};

// ---------------------------------------------------------------------------
// Table flags & enums (matching Dear ImGui ImGuiTable* enums)
// ---------------------------------------------------------------------------

define_flags! {
    /// Table flags matching Dear ImGui's `ImGuiTableFlags_`.
    pub struct TableFlags(u32) {
        const NONE = 0;
        const RESIZABLE = 1 << 0;
        const REORDERABLE = 1 << 1;
        const HIDEABLE = 1 << 2;
        const SORTABLE = 1 << 3;
        const NO_SAVED_SETTINGS = 1 << 4;
        const CONTEXT_MENU_IN_BODY = 1 << 5;
        const ROW_BG = 1 << 6;
        const BORDERS_INNER_H = 1 << 7;
        const BORDERS_OUTER_H = 1 << 8;
        const BORDERS_INNER_V = 1 << 9;
        const BORDERS_OUTER_V = 1 << 10;
        const BORDERS_H = Self::BORDERS_INNER_H.0 | Self::BORDERS_OUTER_H.0;
        const BORDERS_V = Self::BORDERS_INNER_V.0 | Self::BORDERS_OUTER_V.0;
        const BORDERS_INNER = Self::BORDERS_INNER_V.0 | Self::BORDERS_INNER_H.0;
        const BORDERS_OUTER = Self::BORDERS_OUTER_V.0 | Self::BORDERS_OUTER_H.0;
        const BORDERS = Self::BORDERS_INNER.0 | Self::BORDERS_OUTER.0;
        const NO_BORDERS_IN_BODY = 1 << 11;
        const NO_BORDERS_IN_BODY_UNTIL_RESIZE = 1 << 12;

        // Sizing policies
        const SIZING_FIXED_FIT = 1 << 13;
        const SIZING_FIXED_SAME = 2 << 13;
        const SIZING_STRETCH_PROP = 3 << 13;
        const SIZING_STRETCH_SAME = 4 << 13;
        const SIZING_MASK = Self::SIZING_FIXED_FIT.0
            | Self::SIZING_FIXED_SAME.0
            | Self::SIZING_STRETCH_PROP.0
            | Self::SIZING_STRETCH_SAME.0;

        // Scrolling
        const SCROLL_X = 1 << 24;
        const SCROLL_Y = 1 << 25;

        // Sorting
        const SORT_MULTI = 1 << 26;
        const SORT_TRISTATE = 1 << 27;
    }
}

define_flags! {
    /// Column flags matching Dear ImGui's `ImGuiTableColumnFlags_`.
    pub struct TableColumnFlags(u32) {
        const NONE = 0;
        const DISABLED = 1 << 0;
        const DEFAULT_HIDE = 1 << 1;
        const DEFAULT_SORT = 1 << 2;
        const WIDTH_STRETCH = 1 << 3;
        const WIDTH_FIXED = 1 << 4;
        const NO_RESIZE = 1 << 5;
        const NO_REORDER = 1 << 6;
        const NO_HIDE = 1 << 7;
        const NO_CLIP = 1 << 8;
        const NO_SORT = 1 << 9;
        const NO_SORT_ASCENDING = 1 << 10;
        const NO_SORT_DESCENDING = 1 << 11;
        const NO_HEADER_LABEL = 1 << 12;
        const NO_HEADER_WIDTH = 1 << 13;
        const PREFER_SORT_ASCENDING = 1 << 14;
        const PREFER_SORT_DESCENDING = 1 << 15;
        const INDENT_ENABLE = 1 << 16;
        const INDENT_DISABLE = 1 << 17;

        // Output status flags
        const IS_ENABLED = 1 << 24;
        const IS_VISIBLE = 1 << 25;
        const IS_SORTED = 1 << 26;
        const IS_HOVERED = 1 << 27;
    }
}

define_flags! {
    /// Row flags matching Dear ImGui's `ImGuiTableRowFlags_`.
    pub struct TableRowFlags(u32) {
        const NONE = 0;
        const HEADERS = 1 << 0;
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TableBgTarget {
    #[default]
    None = 0,
    RowBg0 = 1,
    RowBg1 = 2,
    CellBg = 3,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SortDirection {
    #[default]
    None = 0,
    Ascending = 1,
    Descending = 2,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TableColumnSortSpec {
    pub column_user_id: Id,
    pub column_index: i16,
    pub sort_order: i16,
    pub sort_direction: SortDirection,
}

#[derive(Clone, Debug, Default)]
pub struct TableSortSpecs {
    pub specs: Vec<TableColumnSortSpec>,
    pub specs_dirty: bool,
}

// ---------------------------------------------------------------------------
// Table & TableColumn state stored in Context::tables
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct TableColumn {
    pub name: String,
    pub flags: TableColumnFlags,
    pub user_id: Id,
    pub init_stretch_weight_or_width: f32,
    pub width_request: f32,
    pub width_given: f32,
    pub min_x: f32,
    pub max_x: f32,
    pub work_min_x: f32,
    pub work_max_x: f32,
    pub clip_rect: Rect,
    pub sort_direction: SortDirection,
    pub sort_order: i16,
    pub is_enabled: bool,
    pub is_visible: bool,
    pub is_hovered: bool,
    pub manually_resized: bool,
}

impl TableColumn {
    fn new() -> Self {
        Self {
            is_enabled: true,
            is_visible: true,
            sort_order: -1,
            width_request: -1.0,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug)]
pub struct Table {
    pub id: Id,
    pub idx: usize,
    pub flags: TableFlags,
    pub columns: Vec<TableColumn>,
    pub columns_count: usize,
    pub decl_columns_count: usize,
    pub is_layout_locked: bool,

    pub freeze_cols_request: i32,
    pub freeze_rows_request: i32,

    pub outer_rect: Rect,
    pub inner_rect: Rect,
    pub work_rect: Rect,
    pub inner_clip_rect: Rect,
    pub cell_padding: Vec2,

    pub current_row: i32,
    pub current_column: i32,
    pub row_pos_y1: f32,
    pub row_pos_y2: f32,
    pub row_min_height: f32,
    pub row_flags: TableRowFlags,
    pub header_row_height: f32,
    pub is_inside_row: bool,
    pub cell_clip_pushed: bool,

    pub row_bg_color: [u32; 2],
    pub sort_specs: TableSortSpecs,
    pub sort_specs_dirty: bool,
    pub is_sort_specs_multi: bool,
    pub is_resized_once: bool,
    pub held_resize_column: Option<usize>,

    pub backup_cursor_pos: Vec2,
    pub backup_cursor_max_pos: Vec2,
    pub backup_work_rect: Rect,
    pub backup_clip_rect: Rect,
    pub backup_indent: f32,

    pub draw_list_splitter: DrawListSplitter,
    pub header_label_buf: String,
    pub last_table_height: f32,
    pub last_frame_active: i32,
}

impl Table {
    fn new(idx: usize, id: Id, columns_count: usize) -> Self {
        let mut columns = Vec::with_capacity(columns_count);
        for _ in 0..columns_count {
            columns.push(TableColumn::new());
        }
        Self {
            id,
            idx,
            flags: TableFlags::NONE,
            columns,
            columns_count,
            decl_columns_count: 0,
            is_layout_locked: false,
            freeze_cols_request: 0,
            freeze_rows_request: 0,
            outer_rect: Rect::ZERO,
            inner_rect: Rect::ZERO,
            work_rect: Rect::ZERO,
            inner_clip_rect: Rect::ZERO,
            cell_padding: Vec2::new(4.0, 2.0),
            current_row: -1,
            current_column: -1,
            row_pos_y1: 0.0,
            row_pos_y2: 0.0,
            row_min_height: 0.0,
            row_flags: TableRowFlags::NONE,
            header_row_height: 0.0,
            is_inside_row: false,
            cell_clip_pushed: false,
            row_bg_color: [0, 0],
            sort_specs: TableSortSpecs::default(),
            sort_specs_dirty: false,
            is_sort_specs_multi: false,
            is_resized_once: false,
            held_resize_column: None,
            backup_cursor_pos: Vec2::ZERO,
            backup_cursor_max_pos: Vec2::ZERO,
            backup_work_rect: Rect::ZERO,
            backup_clip_rect: Rect::ZERO,
            backup_indent: 0.0,
            draw_list_splitter: DrawListSplitter::new(),
            header_label_buf: String::new(),
            last_table_height: 0.0,
            last_frame_active: -1,
        }
    }

    fn rebuild_sort_specs(&mut self) {
        self.sort_specs.specs.clear();
        let mut sorted: Vec<(i16, usize)> = self
            .columns
            .iter()
            .enumerate()
            .filter(|(_, c)| c.sort_direction != SortDirection::None)
            .map(|(i, c)| (c.sort_order.max(0), i))
            .collect();
        sorted.sort_by_key(|&(order, idx)| (order, idx));
        for (order, (_, col_idx)) in sorted.into_iter().enumerate() {
            let col = &mut self.columns[col_idx];
            col.sort_order = order as i16;
            col.flags.insert(TableColumnFlags::IS_SORTED);
            self.sort_specs.specs.push(TableColumnSortSpec {
                column_user_id: col.user_id,
                column_index: col_idx as i16,
                sort_order: order as i16,
                sort_direction: col.sort_direction,
            });
        }
        self.sort_specs.specs_dirty = true;
        self.sort_specs_dirty = true;
    }

    fn update_layout(&mut self, avail_width: f32) {
        let count = self.columns_count;
        if count == 0 {
            return;
        }
        let sizing = self.flags & TableFlags::SIZING_MASK;
        let effective_sizing = if sizing.is_empty() {
            TableFlags::SIZING_STRETCH_SAME
        } else {
            sizing
        };

        let mut fixed_sum = 0.0_f32;
        let mut stretch_weight_sum = 0.0_f32;
        let mut stretch_count = 0_usize;

        // First pass: resolve fixed & manually resized columns.
        for col in &mut self.columns {
            if !col.is_enabled {
                col.width_given = 0.0;
                continue;
            }
            let is_fixed = col.manually_resized
                || col.flags.contains(TableColumnFlags::WIDTH_FIXED)
                || (!col.flags.contains(TableColumnFlags::WIDTH_STRETCH)
                    && (effective_sizing == TableFlags::SIZING_FIXED_FIT
                        || effective_sizing == TableFlags::SIZING_FIXED_SAME));
            if is_fixed {
                let w = if col.manually_resized && col.width_request > 0.0 {
                    col.width_request
                } else if col.init_stretch_weight_or_width > 0.0 {
                    col.init_stretch_weight_or_width
                } else if effective_sizing == TableFlags::SIZING_FIXED_SAME {
                    (avail_width / count as f32).max(24.0)
                } else {
                    80.0
                };
                col.width_given = w.max(12.0);
                fixed_sum += col.width_given;
            } else {
                let weight = if col.init_stretch_weight_or_width > 0.0
                    && effective_sizing == TableFlags::SIZING_STRETCH_PROP
                {
                    col.init_stretch_weight_or_width
                } else {
                    1.0
                };
                stretch_weight_sum += weight;
                stretch_count += 1;
            }
        }

        // Second pass: distribute remaining width across stretch columns.
        let remaining = (avail_width - fixed_sum).max(0.0);
        for col in &mut self.columns {
            if !col.is_enabled {
                continue;
            }
            let is_fixed = col.manually_resized
                || col.flags.contains(TableColumnFlags::WIDTH_FIXED)
                || (!col.flags.contains(TableColumnFlags::WIDTH_STRETCH)
                    && (effective_sizing == TableFlags::SIZING_FIXED_FIT
                        || effective_sizing == TableFlags::SIZING_FIXED_SAME));
            if !is_fixed {
                let weight = if col.init_stretch_weight_or_width > 0.0
                    && effective_sizing == TableFlags::SIZING_STRETCH_PROP
                {
                    col.init_stretch_weight_or_width
                } else {
                    1.0
                };
                col.width_given = if stretch_weight_sum > 0.0 {
                    (remaining * (weight / stretch_weight_sum)).max(12.0)
                } else if stretch_count > 0 {
                    (remaining / stretch_count as f32).max(12.0)
                } else {
                    80.0
                };
            }
        }

        // Third pass: assign horizontal spans and work/clip rects.
        let pad_x = self.cell_padding.x;
        let mut x = self.inner_rect.min.x;
        for col in &mut self.columns {
            if !col.is_enabled {
                col.is_visible = false;
                col.min_x = x;
                col.max_x = x;
                col.work_min_x = x;
                col.work_max_x = x;
                continue;
            }
            col.min_x = x.floor();
            col.max_x = (x + col.width_given).floor();
            col.work_min_x = (col.min_x + pad_x).min(col.max_x);
            col.work_max_x = (col.max_x - pad_x).max(col.work_min_x);
            col.clip_rect = Rect::from_coords(
                col.min_x,
                self.inner_clip_rect.min.y,
                col.max_x,
                self.inner_clip_rect.max.y,
            )
            .clip_with_full(self.inner_clip_rect);
            col.is_visible = col.max_x > col.min_x;
            col.flags.set(TableColumnFlags::IS_ENABLED, col.is_enabled);
            col.flags.set(TableColumnFlags::IS_VISIBLE, col.is_visible);
            x += col.width_given;
        }

        self.is_layout_locked = true;
    }
}

// ---------------------------------------------------------------------------
// Public Tables API (1:1 with Dear ImGui)
// ---------------------------------------------------------------------------

#[inline]
pub fn begin_table(ctx: &mut Context, str_id: &str, columns: usize) -> bool {
    begin_table_ex(ctx, str_id, columns, TableFlags::NONE, Vec2::ZERO, 0.0)
}

/// Begins a table layout (`ImGui::BeginTable`).
pub fn begin_table_ex(
    ctx: &mut Context,
    str_id: &str,
    columns: usize,
    flags: TableFlags,
    outer_size: Vec2,
    _inner_width: f32,
) -> bool {
    if columns == 0 {
        return false;
    }
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(str_id);
    let cursor_pos = win.dc.cursor_pos;
    let cursor_max_pos = win.dc.cursor_max_pos;
    let work_rect = win.work_rect;
    let clip_rect = win.clip_rect;
    let indent = win.dc.indent;
    let dl_idx = win.draw_list_idx;
    let avail = ctx.get_content_region_avail();
    let cell_padding = ctx.style.cell_padding;
    let frame_count = ctx.frame_count;

    let table_idx = if let Some(&idx) = ctx.tables_by_id.get(&id) {
        idx
    } else {
        let idx = ctx.tables.len();
        ctx.tables.push(Table::new(idx, id, columns));
        ctx.tables_by_id.insert(id, idx);
        idx
    };

    let outer_w = if outer_size.x <= 0.0 {
        avail.x.max(1.0)
    } else {
        outer_size.x
    };
    let outer_h = if outer_size.y <= 0.0 {
        avail.y.max(0.0)
    } else {
        outer_size.y
    };

    let outer_rect = Rect::from_pos_size(cursor_pos, Vec2::new(outer_w, outer_h));
    let inner_rect = outer_rect;
    let inner_clip_rect = inner_rect.clip_with_full(clip_rect);

    // Split window draw list into 1 background channel + 1 channel per column
    // + 1 trailing foreground border channel (1:1 Dear ImGui TableMergeDrawChannels).
    // This reduces draw calls from O(rows * cols) to O(cols).
    let channel_count = 2 + columns;
    let mut splitter = core::mem::take(&mut ctx.tables[table_idx].draw_list_splitter);
    splitter.split(&mut ctx.draw_lists[dl_idx], channel_count);
    splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], 1);

    let table = &mut ctx.tables[table_idx];
    table.draw_list_splitter = splitter;

    // Resize columns vector only if schema changed.
    if table.columns.len() != columns {
        table.columns.clear();
        table.columns.resize_with(columns, TableColumn::new);
        table.columns_count = columns;
    }

    table.flags = flags;
    table.decl_columns_count = 0;
    table.is_layout_locked = false;
    table.cell_padding = cell_padding;
    table.outer_rect = outer_rect;
    table.inner_rect = inner_rect;
    table.work_rect = work_rect;
    table.inner_clip_rect = inner_clip_rect;
    table.current_row = -1;
    table.current_column = -1;
    table.row_pos_y1 = cursor_pos.y;
    table.row_pos_y2 = cursor_pos.y;
    table.row_min_height = 0.0;
    table.row_flags = TableRowFlags::NONE;
    table.header_row_height = 0.0;
    table.is_inside_row = false;
    table.cell_clip_pushed = false;
    table.row_bg_color = [0, 0];
    table.backup_cursor_pos = cursor_pos;
    table.backup_cursor_max_pos = cursor_max_pos;
    table.backup_work_rect = work_rect;
    table.backup_clip_rect = clip_rect;
    table.backup_indent = indent;
    table.last_frame_active = frame_count;

    ctx.current_table_stack.push(table_idx);
    ctx.current_table_idx = Some(table_idx);
    ctx.current_window_mut().dc.current_table_idx = Some(table_idx);
    true
}

#[inline]
pub fn table_setup_column(ctx: &mut Context, label: &str) {
    table_setup_column_ex(ctx, label, TableColumnFlags::NONE, 0.0, Id::INVALID);
}

/// Declares column properties before the first row or header (`ImGui::TableSetupColumn`).
pub fn table_setup_column_ex(
    ctx: &mut Context,
    label: &str,
    flags: TableColumnFlags,
    init_width_or_weight: f32,
    user_id: Id,
) {
    let Some(tidx) = ctx.current_table_idx else {
        return;
    };
    let table = &mut ctx.tables[tidx];
    let col_idx = table.decl_columns_count;
    if col_idx >= table.columns_count {
        return;
    }
    table.decl_columns_count += 1;

    let col = &mut table.columns[col_idx];
    col.name.clear();
    col.name.push_str(label);
    let preserve_sorted = col.flags & TableColumnFlags::IS_SORTED;
    col.flags = flags | preserve_sorted;
    col.user_id = if user_id.is_valid() {
        user_id
    } else {
        hash_data(label.as_bytes(), table.id.raw() ^ col_idx as u32)
    };
    col.init_stretch_weight_or_width = init_width_or_weight;
    col.is_enabled = !flags.contains(TableColumnFlags::DISABLED);

    // Initialize default sort column once when table has no active sort spec yet.
    if flags.contains(TableColumnFlags::DEFAULT_SORT)
        && col.sort_direction == SortDirection::None
        && table.sort_specs.specs.is_empty()
    {
        col.sort_direction = if flags.contains(TableColumnFlags::PREFER_SORT_DESCENDING) {
            SortDirection::Descending
        } else {
            SortDirection::Ascending
        };
        col.sort_order = 0;
        table.rebuild_sort_specs();
    }
}

pub fn table_setup_scroll_freeze(ctx: &mut Context, cols: i32, rows: i32) {
    if let Some(tidx) = ctx.current_table_idx {
        let table = &mut ctx.tables[tidx];
        table.freeze_cols_request = cols;
        table.freeze_rows_request = rows;
    }
}

fn ensure_table_layout(ctx: &mut Context, tidx: usize) {
    let table = &mut ctx.tables[tidx];
    if !table.is_layout_locked {
        let avail_w = table.inner_rect.width().max(1.0);
        table.update_layout(avail_w);
    }
}

fn end_table_cell(ctx: &mut Context, tidx: usize) {
    let (cell_clip_pushed, row_y2) = {
        let table = &mut ctx.tables[tidx];
        let pushed = table.cell_clip_pushed;
        table.cell_clip_pushed = false;
        let win_y = ctx.windows[ctx.current_window_idx.as_usize()]
            .dc
            .cursor_max_pos
            .y;
        table.row_pos_y2 = table.row_pos_y2.max(win_y);
        (pushed, table.row_pos_y2)
    };
    let _ = row_y2;
    if cell_clip_pushed {
        let dl_idx = ctx.current_window().draw_list_idx;
        ctx.draw_lists[dl_idx].pop_clip_rect();
    }
}

fn end_table_row(ctx: &mut Context, tidx: usize) {
    let (is_inside, flags, row_y1, row_y2, outer_x1, outer_x2, row_bg, is_header, cell_pad_y) = {
        let table = &ctx.tables[tidx];
        (
            table.is_inside_row,
            table.flags,
            table.row_pos_y1,
            table.row_pos_y2.max(table.row_pos_y1 + table.row_min_height),
            table.inner_rect.min.x,
            table.inner_rect.max.x,
            table.row_bg_color,
            table.row_flags.contains(TableRowFlags::HEADERS),
            table.cell_padding.y,
        )
    };
    if !is_inside {
        return;
    }
    end_table_cell(ctx, tidx);

    let y2 = (row_y2 + cell_pad_y).floor();
    let dl_idx = ctx.current_window().draw_list_idx;
    let border_col = ctx.get_color_u32(Col::TableBorderLight);

    // Emit row backgrounds on channel 0 so they draw behind all cell widgets.
    let border_ch = 1 + ctx.tables[tidx].columns_count;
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
    // Emit horizontal border on trailing border channel so it draws cleanly on top.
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

#[inline]
pub fn table_next_row(ctx: &mut Context) {
    table_next_row_ex(ctx, TableRowFlags::NONE, 0.0);
}

/// Starts a new table row (`ImGui::TableNextRow`).
pub fn table_next_row_ex(ctx: &mut Context, row_flags: TableRowFlags, min_row_height: f32) {
    let Some(tidx) = ctx.current_table_idx else {
        return;
    };
    ensure_table_layout(ctx, tidx);
    end_table_row(ctx, tidx);

    let (row_idx, row_bg_flag, alt_col, even_col) = {
        let table = &mut ctx.tables[tidx];
        table.current_row += 1;
        table.current_column = -1;
        table.row_flags = row_flags;
        table.row_min_height = min_row_height;
        table.row_pos_y1 = table.row_pos_y2;
        table.row_pos_y2 = table.row_pos_y1 + min_row_height;
        table.is_inside_row = true;
        table.row_bg_color = [0, 0];
        (
            table.current_row,
            table.flags.contains(TableFlags::ROW_BG),
            ctx.get_color_u32(Col::TableRowBgAlt),
            ctx.get_color_u32(Col::TableRowBg),
        )
    };

    if row_bg_flag && !row_flags.contains(TableRowFlags::HEADERS) {
        let table = &mut ctx.tables[tidx];
        table.row_bg_color[0] = if (row_idx & 1) == 1 { alt_col } else { even_col };
    }
}

/// Advances to the next enabled column (`ImGui::TableNextColumn`).
pub fn table_next_column(ctx: &mut Context) -> bool {
    let Some(tidx) = ctx.current_table_idx else {
        return false;
    };
    if !ctx.tables[tidx].is_inside_row {
        table_next_row(ctx);
    }
    let next_col = ctx.tables[tidx].current_column + 1;
    let count = ctx.tables[tidx].columns_count as i32;
    if next_col >= count {
        table_next_row(ctx);
        return table_set_column_index(ctx, 0);
    }
    table_set_column_index(ctx, next_col)
}

/// Moves layout cursor and clipping region to `column_n` (`ImGui::TableSetColumnIndex`).
pub fn table_set_column_index(ctx: &mut Context, column_n: i32) -> bool {
    let Some(tidx) = ctx.current_table_idx else {
        return false;
    };
    ensure_table_layout(ctx, tidx);
    if !ctx.tables[tidx].is_inside_row {
        table_next_row(ctx);
    }
    if column_n < 0 || column_n as usize >= ctx.tables[tidx].columns_count {
        return false;
    }

    end_table_cell(ctx, tidx);

    let win_inner_left = ctx.current_window().inner_rect.min.x;
    let fallback_bg_col = ctx.get_color_u32(Col::WindowBg);
    let (
        mut work_min_x,
        mut work_max_x,
        mut clip_rect,
        row_y1,
        pad_y,
        is_visible,
        no_clip,
        is_frozen_col,
        border_ch,
        col_min_x,
        col_max_x,
        row_min_h,
        is_header,
        row_bg_col,
    ) = {
        let table = &mut ctx.tables[tidx];
        table.current_column = column_n;
        let col = &table.columns[column_n as usize];
        let is_frozen = column_n < table.freeze_cols_request && table.columns_count > 0;
        let scroll_dx = if is_frozen {
            (win_inner_left - table.columns[0].min_x).max(0.0)
        } else {
            0.0
        };
        let row_bg = if table.row_bg_color[0] != 0 {
            table.row_bg_color[0]
        } else {
            fallback_bg_col
        };
        let mut cr = col.clip_rect;
        if scroll_dx > 0.0 {
            cr.min.x += scroll_dx;
            cr.max.x += scroll_dx;
        }
        (
            col.work_min_x + scroll_dx,
            col.work_max_x + scroll_dx,
            cr,
            table.row_pos_y1,
            table.cell_padding.y,
            col.is_visible && col.is_enabled,
            col.flags.contains(TableColumnFlags::NO_CLIP),
            is_frozen && scroll_dx > 0.0,
            1 + table.columns_count,
            col.min_x + scroll_dx,
            col.max_x + scroll_dx,
            table.row_min_height.max(ctx.fonts.font_size + table.cell_padding.y * 2.0),
            table.row_flags.contains(TableRowFlags::HEADERS),
            row_bg,
        )
    };
    let win_inner_clip_rect = ctx.current_window().inner_clip_rect;
    if is_frozen_col {
        clip_rect.min.x = clip_rect.min.x.max(win_inner_left);
        clip_rect = clip_rect.clip_with_full(win_inner_clip_rect);
        work_min_x = work_min_x.max(win_inner_left);
        work_max_x = work_max_x.max(work_min_x);
    }

    let inner_clip_rect = ctx.tables[tidx].inner_clip_rect;
    let win = ctx.current_window_mut();
    win.work_rect.min.x = work_min_x;
    win.work_rect.max.x = work_max_x;
    win.dc.indent = 0.0;
    win.dc.cursor_pos = Vec2::new(work_min_x, row_y1 + pad_y);
    win.dc.cursor_pos_prev_line = win.dc.cursor_pos;
    win.dc.cursor_max_pos.y = win.dc.cursor_pos.y;
    win.clip_rect = if no_clip || is_frozen_col {
        clip_rect
    } else {
        inner_clip_rect.clip_with(clip_rect)
    };

    // Route frozen columns to the top channel so scrolled columns slide underneath.
    let dl_idx = win.draw_list_idx;
    let col_ch = if is_frozen_col {
        border_ch
    } else {
        1 + column_n as usize
    };
    let mut splitter = core::mem::take(&mut ctx.tables[tidx].draw_list_splitter);
    splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], col_ch);
    ctx.tables[tidx].draw_list_splitter = splitter;

    if !no_clip && is_visible {
        ctx.draw_lists[dl_idx].push_clip_rect(clip_rect.min, clip_rect.max, !is_frozen_col);
        ctx.tables[tidx].cell_clip_pushed = true;
    }
    if is_frozen_col && !is_header {
        ctx.draw_lists[dl_idx].add_rect_filled(
            Vec2::new(col_min_x, row_y1),
            Vec2::new(col_max_x, row_y1 + row_min_h),
            row_bg_col,
        );
    }

    is_visible
}

/// Renders a single column header cell (`ImGui::TableHeader`).
pub fn table_header(ctx: &mut Context, label: &str) {
    let Some(tidx) = ctx.current_table_idx else {
        return;
    };
    let col_idx = ctx.tables[tidx].current_column;
    if col_idx < 0 || col_idx as usize >= ctx.tables[tidx].columns_count {
        return;
    }
    let ci = col_idx as usize;
    let (win_inner_left, win_inner_top, win_inner_clip_rect) = {
        let win = ctx.current_window();
        (win.inner_rect.min.x, win.inner_rect.min.y, win.inner_clip_rect)
    };
    let (
        raw_min_x,
        raw_max_x,
        raw_row_y1,
        row_h,
        col_flags,
        sort_dir,
        table_flags,
        table_id,
        is_hovered_win,
        freeze_header,
        last_table_height,
        scroll_dx,
        border_ch,
    ) = {
        let table = &ctx.tables[tidx];
        let col = &table.columns[ci];
        let h = (ctx.fonts.font_size + ctx.style.cell_padding.y * 2.0).max(table.row_min_height);
        let dx = if (ci as i32) < table.freeze_cols_request && table.columns_count > 0 {
            (win_inner_left - table.columns[0].min_x).max(0.0)
        } else {
            0.0
        };
        (
            col.min_x,
            col.max_x,
            table.row_pos_y1,
            h,
            col.flags,
            col.sort_direction,
            table.flags,
            table.id,
            ctx.hovered_window_idx == ctx.current_window_idx,
            table.freeze_rows_request > 0,
            table.last_table_height,
            dx,
            1 + table.columns_count,
        )
    };
    let min_x = raw_min_x + scroll_dx;
    let max_x = raw_max_x + scroll_dx;
    let table_bottom = if last_table_height > 0.0 {
        raw_row_y1 + last_table_height
    } else {
        raw_row_y1 + row_h
    };
    let freeze_sticky_y =
        freeze_header && raw_row_y1 < win_inner_top && table_bottom > win_inner_top;
    let is_sticky = freeze_sticky_y || (scroll_dx > 0.0 && raw_row_y1 + row_h > win_inner_top);
    let row_y1 = if freeze_sticky_y {
        win_inner_top.min(table_bottom - row_h)
    } else {
        raw_row_y1
    };

    let cell_rect = Rect::from_coords(min_x, row_y1, max_x, row_y1 + row_h);
    let bg_col = ctx.get_color_u32(Col::TableHeaderBg);
    let hovered_col = ctx.get_color_u32(Col::HeaderHovered);
    let text_col = ctx.get_color_u32(Col::Text);
    let dl_idx = ctx.current_window().draw_list_idx;

    let can_sort =
        table_flags.contains(TableFlags::SORTABLE) && !col_flags.contains(TableColumnFlags::NO_SORT);
    let can_resize = table_flags.contains(TableFlags::RESIZABLE)
        && !col_flags.contains(TableColumnFlags::NO_RESIZE)
        && ci + 1 < ctx.tables[tidx].columns_count;

    // Interactive column right-border resize handle
    let resize_id = hash_data(&ci.to_le_bytes(), table_id.raw() ^ 0x5245_535A);
    let resize_rect = Rect::from_coords(max_x - 4.0, row_y1, max_x + 4.0, row_y1 + row_h);
    let resize_hovered = can_resize && is_hovered_win && resize_rect.contains(ctx.io.mouse_pos);
    let resize_held = ctx.active_id == resize_id;

    if resize_hovered && !ctx.active_id.is_valid() {
        ctx.mouse_cursor = MouseCursor::ResizeEW;
        if ctx.io.mouse_clicked[MouseButton::Left.index()] {
            ctx.set_active_id(resize_id, ctx.current_window_idx);
            ctx.tables[tidx].held_resize_column = Some(ci);
            ctx.active_id_click_offset = Vec2::new(max_x - ctx.io.mouse_pos.x, 0.0);
        }
    }
    if resize_held {
        ctx.keep_alive_id(resize_id);
        ctx.mouse_cursor = MouseCursor::ResizeEW;
        if ctx.io.mouse_down[MouseButton::Left.index()] {
            let new_max_x = ctx.io.mouse_pos.x + ctx.active_id_click_offset.x;
            let new_w = (new_max_x - min_x).max(20.0);
            let col = &mut ctx.tables[tidx].columns[ci];
            col.manually_resized = true;
            col.width_request = new_w;
            ctx.tables[tidx].is_resized_once = true;
        } else {
            ctx.clear_active_id();
            ctx.tables[tidx].held_resize_column = None;
        }
    }

    let cell_hovered = is_hovered_win
        && !resize_hovered
        && !resize_held
        && win_inner_clip_rect.contains(ctx.io.mouse_pos)
        && cell_rect.contains(ctx.io.mouse_pos);
    ctx.tables[tidx].columns[ci].is_hovered = cell_hovered;

    // Click-to-sort handling
    if can_sort && cell_hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
        let multi = table_flags.contains(TableFlags::SORT_MULTI) && ctx.io.key_shift;
        let tristate = table_flags.contains(TableFlags::SORT_TRISTATE);
        let prefer_desc = col_flags.contains(TableColumnFlags::PREFER_SORT_DESCENDING);

        let next_dir = match sort_dir {
            SortDirection::None => {
                if prefer_desc {
                    SortDirection::Descending
                } else {
                    SortDirection::Ascending
                }
            }
            SortDirection::Ascending => {
                if col_flags.contains(TableColumnFlags::NO_SORT_DESCENDING) {
                    SortDirection::None
                } else {
                    SortDirection::Descending
                }
            }
            SortDirection::Descending => {
                if tristate {
                    SortDirection::None
                } else if col_flags.contains(TableColumnFlags::NO_SORT_ASCENDING) {
                    SortDirection::Descending
                } else {
                    SortDirection::Ascending
                }
            }
        };

        let table = &mut ctx.tables[tidx];
        if !multi {
            for (i, c) in table.columns.iter_mut().enumerate() {
                if i != ci {
                    c.sort_direction = SortDirection::None;
                    c.sort_order = -1;
                    c.flags.remove(TableColumnFlags::IS_SORTED);
                }
            }
            table.columns[ci].sort_order = 0;
        } else if table.columns[ci].sort_order < 0 {
            let next_order = table
                .columns
                .iter()
                .filter(|c| c.sort_direction != SortDirection::None)
                .count() as i16;
            table.columns[ci].sort_order = next_order;
        }
        table.columns[ci].sort_direction = next_dir;
        if next_dir == SortDirection::None {
            table.columns[ci].sort_order = -1;
            table.columns[ci].flags.remove(TableColumnFlags::IS_SORTED);
        }
        table.rebuild_sort_specs();
    }

    // Draw frozen/sticky header on the top border channel clipped to the window so
    // scrolling rows slide under it and it never bleeds outside the window.
    let sticky_clip = cell_rect.clip_with_full(win_inner_clip_rect);
    let sticky_visible = sticky_clip.max.x > sticky_clip.min.x && sticky_clip.max.y > sticky_clip.min.y;
    let mut sticky_splitter = if is_sticky && sticky_visible {
        let mut s = core::mem::take(&mut ctx.tables[tidx].draw_list_splitter);
        s.set_current_channel(&mut ctx.draw_lists[dl_idx], border_ch);
        ctx.draw_lists[dl_idx].push_clip_rect(sticky_clip.min, sticky_clip.max, false);
        Some(s)
    } else {
        None
    };

    if !is_sticky || sticky_visible {
        // Header background
        ctx.draw_lists[dl_idx].add_rect_filled(
            cell_rect.min,
            cell_rect.max,
            if cell_hovered && can_sort {
                hovered_col
            } else {
                bg_col
            },
        );

        // Header label
        let visible = find_rendered_text_end(label);
        let pad = ctx.style.cell_padding;
        ctx.draw_lists[dl_idx].add_text_with_atlas(
            &ctx.fonts,
            Vec2::new(cell_rect.min.x + pad.x, cell_rect.min.y + pad.y),
            text_col,
            visible,
        );

        // Sort indicator triangle
        if sort_dir != SortDirection::None {
            let r = (ctx.fonts.font_size * 0.25).max(3.0);
            let cx = cell_rect.max.x - pad.x - r - 2.0;
            let cy = cell_rect.center().y;
            match sort_dir {
                SortDirection::Ascending => {
                    ctx.draw_lists[dl_idx].add_triangle_filled(
                        Vec2::new(cx, cy - r),
                        Vec2::new(cx + r, cy + r),
                        Vec2::new(cx - r, cy + r),
                        text_col,
                    );
                }
                SortDirection::Descending => {
                    ctx.draw_lists[dl_idx].add_triangle_filled(
                        Vec2::new(cx - r, cy - r),
                        Vec2::new(cx + r, cy - r),
                        Vec2::new(cx, cy + r),
                        text_col,
                    );
                }
                SortDirection::None => {}
            }
        }
    }

    if let Some(mut s) = sticky_splitter.take() {
        ctx.draw_lists[dl_idx].pop_clip_rect();
        s.set_current_channel(&mut ctx.draw_lists[dl_idx], 1 + ci);
        ctx.tables[tidx].draw_list_splitter = s;
    }

    // Keep row_pos_y2 anchored to the document coordinate (unclamped).
    ctx.tables[tidx].row_pos_y2 = ctx.tables[tidx].row_pos_y2.max(raw_row_y1 + row_h);
}

/// Automatically submits a header row using labels from `table_setup_column`
/// (`ImGui::TableHeadersRow`).
pub fn table_headers_row(ctx: &mut Context) {
    let Some(tidx) = ctx.current_table_idx else {
        return;
    };
    let h = ctx.fonts.font_size + ctx.style.cell_padding.y * 2.0;
    table_next_row_ex(ctx, TableRowFlags::HEADERS, h);
    let count = ctx.tables[tidx].columns_count;
    for col_idx in 0..count {
        if !table_set_column_index(ctx, col_idx as i32) {
            continue;
        }
        // Reuse scratch buffer to avoid per-frame heap allocations.
        let mut label = core::mem::take(&mut ctx.tables[tidx].header_label_buf);
        label.clear();
        label.push_str(&ctx.tables[tidx].columns[col_idx].name);
        table_header(ctx, &label);
        ctx.tables[tidx].header_label_buf = label;
    }
    ctx.tables[tidx].header_row_height = h;
}

/// Sets background fill color for the current row or cell (`ImGui::TableSetBgColor`).
pub fn table_set_bg_color(ctx: &mut Context, target: TableBgTarget, color: u32, column_n: i32) {
    let Some(tidx) = ctx.current_table_idx else {
        return;
    };
    match target {
        TableBgTarget::None => {}
        TableBgTarget::RowBg0 => ctx.tables[tidx].row_bg_color[0] = color,
        TableBgTarget::RowBg1 => ctx.tables[tidx].row_bg_color[1] = color,
        TableBgTarget::CellBg => {
            let ci = if column_n < 0 {
                ctx.tables[tidx].current_column
            } else {
                column_n
            };
            if ci >= 0 && (ci as usize) < ctx.tables[tidx].columns_count {
                let (min_x, max_x, y1, y2) = {
                    let t = &ctx.tables[tidx];
                    let c = &t.columns[ci as usize];
                    (c.min_x, c.max_x, t.row_pos_y1, t.row_pos_y2)
                };
                let dl_idx = ctx.current_window().draw_list_idx;
                let mut splitter = core::mem::take(&mut ctx.tables[tidx].draw_list_splitter);
                splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], 0);
                ctx.draw_lists[dl_idx].add_rect_filled(
                    Vec2::new(min_x, y1),
                    Vec2::new(max_x, y2.max(y1 + ctx.fonts.font_size)),
                    color,
                );
                splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], 1);
                ctx.tables[tidx].draw_list_splitter = splitter;
            }
        }
    }
}

/// Returns mutable access to the table's sort specifications (`ImGui::TableGetSortSpecs`).
pub fn table_get_sort_specs(ctx: &mut Context) -> Option<&mut TableSortSpecs> {
    let tidx = ctx.current_table_idx?;
    let table = &mut ctx.tables[tidx];
    if !table.flags.contains(TableFlags::SORTABLE) {
        return None;
    }
    Some(&mut table.sort_specs)
}

#[inline]
pub fn table_get_column_count(ctx: &Context) -> usize {
    ctx.current_table_idx
        .map_or(0, |tidx| ctx.tables[tidx].columns_count)
}

#[inline]
pub fn table_get_column_index(ctx: &Context) -> i32 {
    ctx.current_table_idx
        .map_or(-1, |tidx| ctx.tables[tidx].current_column)
}

#[inline]
pub fn table_get_row_index(ctx: &Context) -> i32 {
    ctx.current_table_idx
        .map_or(-1, |tidx| ctx.tables[tidx].current_row)
}

#[inline]
pub fn table_get_column_name(ctx: &Context, column_n: usize) -> Option<&str> {
    let tidx = ctx.current_table_idx?;
    ctx.tables[tidx]
        .columns
        .get(column_n)
        .map(|c| c.name.as_str())
}

/// Finalizes the current table, draws borders, merges channels, and restores
/// window layout state (`ImGui::EndTable`).
pub fn end_table(ctx: &mut Context) {
    let tidx = ctx
        .current_table_stack
        .pop()
        .expect("end_table() called without matching begin_table()");

    end_table_row(ctx, tidx);

    let (
        flags,
        outer_x1,
        outer_x2,
        y1,
        y2,
        backup_cursor_pos,
        backup_cursor_max_pos,
        backup_work_rect,
        backup_clip_rect,
        backup_indent,
        col_count,
    ) = {
        let t = &ctx.tables[tidx];
        (
            t.flags,
            t.inner_rect.min.x,
            t.inner_rect.max.x,
            t.inner_rect.min.y,
            t.row_pos_y2,
            t.backup_cursor_pos,
            t.backup_cursor_max_pos,
            t.backup_work_rect,
            t.backup_clip_rect,
            t.backup_indent,
            t.columns.len(),
        )
    };

    let dl_idx = ctx.current_window().draw_list_idx;
    let strong_col = ctx.get_color_u32(Col::TableBorderStrong);
    let light_col = ctx.get_color_u32(Col::TableBorderLight);
    let border_ch = 1 + col_count;

    // Draw all table borders on the trailing border channel (above cells & bg).
    let mut splitter = core::mem::take(&mut ctx.tables[tidx].draw_list_splitter);
    splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], border_ch);

    // Draw vertical inner borders without allocating a temporary Vec.
    if flags.contains(TableFlags::BORDERS_INNER_V) {
        let last_enabled = ctx.tables[tidx]
            .columns
            .iter()
            .rposition(|c| c.is_enabled);
        if let Some(last_idx) = last_enabled {
            for ci in 0..col_count {
                if ci == last_idx {
                    break;
                }
                let col = &ctx.tables[tidx].columns[ci];
                if col.is_enabled {
                    let x = col.max_x;
                    ctx.draw_lists[dl_idx].add_line(
                        Vec2::new(x, y1),
                        Vec2::new(x, y2),
                        light_col,
                        1.0,
                    );
                }
            }
        }
    }
    // Draw outer borders.
    if flags.contains(TableFlags::BORDERS_OUTER_H) {
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(outer_x1, y1),
            Vec2::new(outer_x2, y1),
            strong_col,
            1.0,
        );
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(outer_x1, y2),
            Vec2::new(outer_x2, y2),
            strong_col,
            1.0,
        );
    }
    if flags.contains(TableFlags::BORDERS_OUTER_V) {
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(outer_x1, y1),
            Vec2::new(outer_x1, y2),
            strong_col,
            1.0,
        );
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(outer_x2, y1),
            Vec2::new(outer_x2, y2),
            strong_col,
            1.0,
        );
    }

    // Merge background (0), column (1..=N), and border (N+1) channels back into DrawList.
    splitter.merge(&mut ctx.draw_lists[dl_idx]);
    ctx.tables[tidx].draw_list_splitter = splitter;
    ctx.tables[tidx].outer_rect.max.y = y2;

    // Restore parent window layout state and advance cursor past table height.
    let table_h = (y2 - y1).max(0.0);
    ctx.tables[tidx].last_table_height = table_h;
    let table_w = (outer_x2 - outer_x1).max(0.0);
    let parent_table_idx = ctx.current_table_stack.last().copied();
    let win = ctx.current_window_mut();
    win.work_rect = backup_work_rect;
    win.clip_rect = backup_clip_rect;
    win.dc.indent = backup_indent;
    win.dc.cursor_pos = backup_cursor_pos;
    win.dc.cursor_max_pos = backup_cursor_max_pos;
    win.dc.current_table_idx = parent_table_idx;
    ctx.current_table_idx = parent_table_idx;
    ctx.item_size(Vec2::new(table_w, table_h), -1.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;
    use crate::widgets::text;

    #[test]
    fn table_basic_layout_and_row_column_counts() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), Cond::ALWAYS);
        ctx.begin("TableWin");

        assert!(begin_table_ex(
            &mut ctx,
            "MyTable",
            3,
            TableFlags::BORDERS | TableFlags::ROW_BG,
            Vec2::ZERO,
            0.0,
        ));
        table_setup_column(&mut ctx, "ID");
        table_setup_column(&mut ctx, "Name");
        table_setup_column(&mut ctx, "Value");
        table_headers_row(&mut ctx);

        for r in 0..4 {
            table_next_row(&mut ctx);
            assert_eq!(table_get_row_index(&ctx), r + 1);
            assert!(table_next_column(&mut ctx));
            text(&mut ctx, "A");
            assert!(table_next_column(&mut ctx));
            text(&mut ctx, "B");
            assert!(table_next_column(&mut ctx));
            text(&mut ctx, "C");
        }
        assert_eq!(table_get_column_count(&ctx), 3);
        end_table(&mut ctx);
        ctx.end();

        let data = ctx.render();
        assert!(data.valid);
        assert!(!data.commands.is_empty());
        assert!(!data.vertices.is_empty());
    }

    #[test]
    fn table_sorting_click_toggles_direction() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        // Frame 1: establish table header rect.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), Cond::ALWAYS);
        ctx.begin("SortWin");
        begin_table_ex(&mut ctx, "SortTable", 2, TableFlags::SORTABLE | TableFlags::BORDERS, Vec2::ZERO, 0.0);
        table_setup_column(&mut ctx, "ColA");
        table_setup_column(&mut ctx, "ColB");
        table_headers_row(&mut ctx);
        let tidx = ctx.current_table_idx.unwrap();
        let col0_click = Vec2::new(
            (ctx.tables[tidx].columns[0].min_x + ctx.tables[tidx].columns[0].max_x) * 0.5,
            ctx.tables[tidx].row_pos_y1 + 4.0,
        );
        end_table(&mut ctx);
        ctx.end();
        ctx.render();

        // Frame 2: click ColA -> Ascending.
        ctx.add_mouse_pos_event(col0_click.x, col0_click.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("SortWin");
        begin_table_ex(&mut ctx, "SortTable", 2, TableFlags::SORTABLE | TableFlags::BORDERS, Vec2::ZERO, 0.0);
        table_setup_column(&mut ctx, "ColA");
        table_setup_column(&mut ctx, "ColB");
        table_headers_row(&mut ctx);
        let specs = table_get_sort_specs(&mut ctx).unwrap();
        assert!(specs.specs_dirty);
        assert_eq!(specs.specs.len(), 1);
        assert_eq!(specs.specs[0].column_index, 0);
        assert_eq!(specs.specs[0].sort_direction, SortDirection::Ascending);
        specs.specs_dirty = false;
        end_table(&mut ctx);
        ctx.end();
        ctx.render();

        // Frame 3: release & click again -> Descending.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("SortWin");
        begin_table_ex(&mut ctx, "SortTable", 2, TableFlags::SORTABLE | TableFlags::BORDERS, Vec2::ZERO, 0.0);
        table_setup_column(&mut ctx, "ColA");
        table_setup_column(&mut ctx, "ColB");
        table_headers_row(&mut ctx);
        end_table(&mut ctx);
        ctx.end();
        ctx.render();

        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("SortWin");
        begin_table_ex(&mut ctx, "SortTable", 2, TableFlags::SORTABLE | TableFlags::BORDERS, Vec2::ZERO, 0.0);
        table_setup_column(&mut ctx, "ColA");
        table_setup_column(&mut ctx, "ColB");
        table_headers_row(&mut ctx);
        let specs = table_get_sort_specs(&mut ctx).unwrap();
        assert_eq!(specs.specs[0].sort_direction, SortDirection::Descending);
        end_table(&mut ctx);
        ctx.end();
        ctx.render();
    }

    #[test]
    fn table_draw_calls_scale_with_columns_not_rows() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(500.0, 500.0), Cond::ALWAYS);
        ctx.begin("BigTableWin");
        begin_table_ex(
            &mut ctx,
            "BigTable",
            3,
            TableFlags::BORDERS | TableFlags::ROW_BG,
            Vec2::ZERO,
            0.0,
        );
        table_setup_column(&mut ctx, "A");
        table_setup_column(&mut ctx, "B");
        table_setup_column(&mut ctx, "C");
        table_headers_row(&mut ctx);
        for _ in 0..20 {
            table_next_row(&mut ctx);
            for _ in 0..3 {
                table_next_column(&mut ctx);
                text(&mut ctx, "Cell");
            }
        }
        end_table(&mut ctx);
        ctx.end();
        let dd = ctx.render();
        // With 1 bg + 3 column + 1 border channels, 20 rows stay well under 10 DrawCmds!
        assert!(
            dd.commands.len() <= 10,
            "Expected O(columns) draw commands, got {} for a 20-row 3-col table",
            dd.commands.len()
        );
    }

    #[test]
    fn frozen_table_header_pins_to_window_top_when_scrolled() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let draw_tbl = |c: &mut Context| {
            c.new_frame();
            c.set_next_window_pos(Vec2::new(0.0, 0.0), Cond::ALWAYS);
            c.set_next_window_size(Vec2::new(300.0, 120.0), Cond::ALWAYS);
            c.begin("StickyWin");
            begin_table_ex(c, "StickyTbl", 2, TableFlags::BORDERS | TableFlags::ROW_BG, Vec2::ZERO, 0.0);
            table_setup_scroll_freeze(c, 0, 1);
            table_setup_column(c, "ColA");
            table_setup_column(c, "ColB");
            table_headers_row(c);
            for _ in 0..15 {
                table_next_row(c);
                table_next_column(c);
                text(c, "Row");
                table_next_column(c);
                text(c, "Val");
            }
            end_table(c);
            c.end();
            c.end_frame();
        };

        // Warm up, then scroll down.
        let header_bg_col = ctx.style.color_u32(Col::TableHeaderBg);
        draw_tbl(&mut ctx);
        ctx.windows[0].scroll.y = 60.0;
        let inner_top = ctx.windows[0].inner_rect.min.y;
        draw_tbl(&mut ctx);
        let dd = ctx.render();
        assert!(dd.valid);
        let min_header_y = dd
            .vertices
            .iter()
            .filter(|v| v.col == header_bg_col)
            .map(|v| v.pos[1])
            .fold(f32::INFINITY, f32::min);
        assert!(
            (min_header_y - inner_top).abs() < 1.0,
            "Expected frozen header pinned near inner_top={inner_top}, got {min_header_y}"
        );
    }

    #[test]
    fn frozen_table_column_pins_to_window_left_when_scrolled() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let draw_tbl = |c: &mut Context| {
            c.new_frame();
            c.set_next_window_pos(Vec2::new(0.0, 0.0), Cond::ALWAYS);
            c.set_next_window_size(Vec2::new(260.0, 140.0), Cond::ALWAYS);
            c.begin_ex(
                "StickyColWin",
                None,
                crate::types::WindowFlags::HORIZONTAL_SCROLLBAR,
            );
            begin_table_ex(
                c,
                "StickyColTbl",
                3,
                TableFlags::BORDERS | TableFlags::ROW_BG,
                Vec2::new(420.0, 0.0),
                0.0,
            );
            table_setup_scroll_freeze(c, 1, 0);
            table_setup_column_ex(c, "ID", TableColumnFlags::WIDTH_FIXED, 80.0, Id(1));
            table_setup_column_ex(c, "Name", TableColumnFlags::WIDTH_FIXED, 170.0, Id(2));
            table_setup_column_ex(c, "Extra", TableColumnFlags::WIDTH_FIXED, 170.0, Id(3));
            table_headers_row(c);
            table_next_row(c);
            table_next_column(c);
            text(c, "1");
            table_next_column(c);
            text(c, "Alpha");
            table_next_column(c);
            text(c, "Details");
            end_table(c);
            c.end();
            c.end_frame();
        };

        let header_bg_col = ctx.style.color_u32(Col::TableHeaderBg);
        draw_tbl(&mut ctx);
        ctx.windows[0].scroll.x = 70.0;
        let inner_left = ctx.windows[0].inner_rect.min.x;
        draw_tbl(&mut ctx);
        let dd = ctx.render();
        let min_header_x = dd
            .vertices
            .iter()
            .filter(|v| v.col == header_bg_col)
            .map(|v| v.pos[0])
            .fold(f32::INFINITY, f32::min);
        assert!(
            (min_header_x - inner_left).abs() < 1.0,
            "Expected frozen column header pinned near inner_left={inner_left}, got {min_header_x}"
        );
    }

    #[test]
    fn frozen_table_header_unpins_after_scrolling_past_table_bottom() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let draw_tbl = |c: &mut Context| {
            c.new_frame();
            c.set_next_window_pos(Vec2::new(0.0, 0.0), Cond::ALWAYS);
            c.set_next_window_size(Vec2::new(320.0, 140.0), Cond::ALWAYS);
            c.begin("StickyDoneWin");
            begin_table_ex(
                c,
                "StickyDoneTbl",
                2,
                TableFlags::BORDERS | TableFlags::ROW_BG,
                Vec2::ZERO,
                0.0,
            );
            table_setup_scroll_freeze(c, 0, 1);
            table_setup_column(c, "ColA");
            table_setup_column(c, "ColB");
            table_headers_row(c);
            for i in 0..4 {
                table_next_row(c);
                table_next_column(c);
                let _ = i;
                text(c, "Row");
                table_next_column(c);
                text(c, "Val");
            }
            end_table(c);
            // Extra content below the table so we can scroll completely past it.
            c.dummy(Vec2::new(100.0, 400.0));
            c.end();
            c.end_frame();
        };

        let header_bg_col = ctx.style.color_u32(Col::TableHeaderBg);
        draw_tbl(&mut ctx);
        let inner_top = ctx.windows[0].inner_rect.min.y;
        // Scroll far past the entire 4-row table.
        ctx.windows[0].scroll.y = 320.0;
        draw_tbl(&mut ctx);
        let dd = ctx.render();
        let max_header_y = dd
            .vertices
            .iter()
            .filter(|v| v.col == header_bg_col)
            .map(|v| v.pos[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_header_y < inner_top,
            "Expected frozen header to unpin and scroll above inner_top={inner_top}, got max_header_y={max_header_y}"
        );
    }
}
