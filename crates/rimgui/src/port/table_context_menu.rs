// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Table context menu logic ported 1:1 from Dear ImGui (`imgui_tables.cpp`).
//!
//! Provides column visibility toggling (preserving the non-empty table
//! invariant), sort reset, single-column and all-column fit sizing, default
//! reset sizing, equal-width sizing, and right-click popup orchestration.

use core::fmt::Write as _;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::tables::{SortDirection, Table, TableColumnFlags, TableFlags};
use crate::types::{
    Cond, Id, MouseButton, Rect, StackFmt, Vec2, WindowFlags, find_rendered_text_end, hash_data,
};
use crate::widgets::{checkbox, selectable_ex, separator};

/// Minimum enforced column width matching `tables.rs` layout clamping.
pub const TABLE_MIN_COLUMN_WIDTH: f32 = 12.0;

/// Minimum width for context menu items so action labels fit comfortably.
pub const TABLE_CONTEXT_MENU_MIN_WIDTH: f32 = 160.0;

/// Fallback fit width when no measured content width or header width is available.
pub const TABLE_DEFAULT_FIT_WIDTH: f32 = 80.0;

define_flags! {
    /// Optional customization flags controlling which sections appear in the
    /// default table context menu.
    pub struct TableContextMenuFlags(u32) {
        const NONE = 0;
        /// Omit the single-column "Size column to fit" action.
        const NO_SIZE_ONE = 1 << 0;
        /// Omit the "Size all columns to fit / default" action.
        const NO_SIZE_ALL = 1 << 1;
        /// Omit the "Size all columns equal" action.
        const NO_SIZE_EQUAL = 1 << 2;
        /// Omit the "Reset sort" action.
        const NO_RESET_SORT = 1 << 3;
        /// Omit the per-column visibility checkbox list.
        const NO_HIDE_COLUMNS = 1 << 4;
        /// Append a "Show all columns" item when any hideable column is hidden.
        const SHOW_ALL_BUTTON = 1 << 5;
        /// Include columns flagged [`TableColumnFlags::DISABLED`] as disabled entries.
        const INCLUDE_DISABLED_COLUMNS = 1 << 6;
    }
}

/// Action triggered by the user inside the table context menu during a frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TableContextMenuAction {
    #[default]
    None,
    /// Resized a single column to fit its content width.
    SizeOneToFit(usize),
    /// Resized all resizable enabled columns to fit their content widths.
    SizeAllToFit,
    /// Reset all resizable columns back to their setup default sizing.
    SizeAllToDefault,
    /// Distributed available table width equally across resizable enabled columns.
    SizeAllEqual,
    /// Cleared all active column sort specifications.
    ResetSort,
    /// Toggled column visibility from the hideable columns checklist.
    ToggleColumnVisibility { column_index: usize, visible: bool },
    /// Re-enabled all hidden (non-app-disabled) columns.
    ShowAllColumns,
}

/// Lightweight per-table context menu state (`Copy`, zero heap allocations).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TableContextMenuState {
    pub table_id: Id,
    pub popup_id: Id,
    /// Column index targeted when the menu opened (`-1` for table-wide menu).
    pub target_column: i32,
    pub is_open: bool,
    pub last_action: TableContextMenuAction,
    pub flags: TableContextMenuFlags,
}

impl TableContextMenuState {
    /// Creates a new closed context menu state with default flags.
    #[inline]
    pub const fn new() -> Self {
        Self {
            table_id: Id::INVALID,
            popup_id: Id::INVALID,
            target_column: -1,
            is_open: false,
            last_action: TableContextMenuAction::None,
            flags: TableContextMenuFlags::NONE,
        }
    }

    /// Creates a new closed context menu state with custom [`TableContextMenuFlags`].
    #[inline]
    pub const fn with_flags(flags: TableContextMenuFlags) -> Self {
        Self {
            table_id: Id::INVALID,
            popup_id: Id::INVALID,
            target_column: -1,
            is_open: false,
            last_action: TableContextMenuAction::None,
            flags,
        }
    }

    /// Resets transient open/action state while preserving configured flags.
    #[inline]
    pub fn reset(&mut self) {
        self.target_column = -1;
        self.is_open = false;
        self.last_action = TableContextMenuAction::None;
    }
}

// ---------------------------------------------------------------------------
// Pure query & state mutation helpers (matching Dear ImGui Table* rules)
// ---------------------------------------------------------------------------

/// Computes the deterministic popup [`Id`] for a table's context menu.
#[inline]
pub fn table_context_menu_popup_id(table_id: Id) -> Id {
    hash_data(b"##TableContextMenu", table_id.raw())
}

/// Returns `true` if `flags` enables any feature that exposes a context menu.
#[inline]
pub const fn table_has_context_menu(flags: TableFlags) -> bool {
    flags.intersects(TableFlags::from_bits_retain(
        TableFlags::HIDEABLE.bits()
            | TableFlags::REORDERABLE.bits()
            | TableFlags::SORTABLE.bits()
            | TableFlags::RESIZABLE.bits()
            | TableFlags::CONTEXT_MENU_IN_BODY.bits(),
    ))
}

/// Counts currently enabled columns in `table`.
#[inline]
pub fn table_enabled_column_count(table: &Table) -> usize {
    table.columns.iter().filter(|c| c.is_enabled).count()
}

/// Returns `true` if `table` has any active column sort specification.
#[inline]
pub fn table_has_active_sort(table: &Table) -> bool {
    !table.sort_specs.specs.is_empty()
        || table.columns.iter().any(|c| {
            c.sort_direction != SortDirection::None
                || c.sort_order >= 0
                || c.flags.contains(TableColumnFlags::IS_SORTED)
        })
}

/// Returns `true` if `column_n` can currently be toggled by the user.
///
/// Mirrors Dear ImGui's rule preventing the last remaining enabled column from
/// being hidden and respecting [`TableColumnFlags::NO_HIDE`] / `DISABLED`.
pub fn table_can_hide_column(table: &Table, column_n: usize) -> bool {
    let Some(col) = table.columns.get(column_n) else {
        return false;
    };
    if !table.flags.contains(TableFlags::HIDEABLE) {
        return false;
    }
    if col.flags.contains(TableColumnFlags::NO_HIDE)
        || col.flags.contains(TableColumnFlags::DISABLED)
    {
        return false;
    }
    !(col.is_enabled && table_enabled_column_count(table) <= 1)
}

/// Recomputes horizontal column spans and clip rects immediately after a sizing
/// or visibility change so geometry matches `tables.rs` layout rules.
fn recompute_table_column_spans(table: &mut Table) {
    let pad_x = table.cell_padding.x;
    let mut x = table.inner_rect.min.x;
    let clip_y1 = table.inner_clip_rect.min.y;
    let clip_y2 = table.inner_clip_rect.max.y;
    let inner_clip = table.inner_clip_rect;

    for col in &mut table.columns {
        if !col.is_enabled {
            col.is_visible = false;
            col.width_given = 0.0;
            col.min_x = x;
            col.max_x = x;
            col.work_min_x = x;
            col.work_max_x = x;
            col.flags
                .remove(TableColumnFlags::IS_ENABLED | TableColumnFlags::IS_VISIBLE);
            continue;
        }
        col.min_x = x.floor();
        col.max_x = (x + col.width_given).floor();
        col.work_min_x = (col.min_x + pad_x).min(col.max_x);
        col.work_max_x = (col.max_x - pad_x).max(col.work_min_x);
        col.clip_rect =
            Rect::from_coords(col.min_x, clip_y1, col.max_x, clip_y2).clip_with_full(inner_clip);
        col.is_visible = col.max_x > col.min_x;
        col.flags.set(TableColumnFlags::IS_ENABLED, true);
        col.flags.set(TableColumnFlags::IS_VISIBLE, col.is_visible);
        x += col.width_given;
    }
}

/// Enables or disables a single column while enforcing Dear ImGui invariants.
///
/// Returns `true` if the column's enabled state actually changed.
pub fn table_set_column_enabled(table: &mut Table, column_n: usize, enabled: bool) -> bool {
    let Some(current) = table.columns.get(column_n) else {
        return false;
    };
    if current.is_enabled == enabled {
        return false;
    }
    if enabled {
        if current.flags.contains(TableColumnFlags::DISABLED) {
            return false;
        }
    } else {
        if current.flags.contains(TableColumnFlags::NO_HIDE) {
            return false;
        }
        if table_enabled_column_count(table) <= 1 {
            return false;
        }
    }

    let col = &mut table.columns[column_n];
    col.is_enabled = enabled;
    col.flags.set(TableColumnFlags::IS_ENABLED, enabled);
    if !enabled {
        col.is_visible = false;
        col.width_given = 0.0;
        col.flags.remove(TableColumnFlags::IS_VISIBLE);
    } else if col.width_given <= 0.0 {
        let fallback = if col.manually_resized && col.width_request > 0.0 {
            col.width_request
        } else if col.init_stretch_weight_or_width > 0.0 {
            col.init_stretch_weight_or_width
        } else {
            TABLE_DEFAULT_FIT_WIDTH
        };
        col.width_given = fallback.max(TABLE_MIN_COLUMN_WIDTH);
    }

    table.is_layout_locked = false;
    recompute_table_column_spans(table);
    true
}

/// Re-enables all hidden columns that are not flagged [`TableColumnFlags::DISABLED`].
///
/// Returns the number of columns newly enabled.
pub fn table_show_all_columns(table: &mut Table) -> usize {
    let mut changed = 0_usize;
    for col in &mut table.columns {
        if !col.is_enabled && !col.flags.contains(TableColumnFlags::DISABLED) {
            col.is_enabled = true;
            col.flags.insert(TableColumnFlags::IS_ENABLED);
            if col.width_given <= 0.0 {
                let fallback = if col.manually_resized && col.width_request > 0.0 {
                    col.width_request
                } else if col.init_stretch_weight_or_width > 0.0 {
                    col.init_stretch_weight_or_width
                } else {
                    TABLE_DEFAULT_FIT_WIDTH
                };
                col.width_given = fallback.max(TABLE_MIN_COLUMN_WIDTH);
            }
            changed += 1;
        }
    }
    if changed > 0 {
        table.is_layout_locked = false;
        recompute_table_column_spans(table);
    }
    changed
}

/// Clears all active sort specifications on `table`.
///
/// Returns `true` if any column sort state was cleared (and marks sort specs
/// dirty so the caller re-sorts data).
pub fn table_reset_sort(table: &mut Table) -> bool {
    let mut changed = !table.sort_specs.specs.is_empty();
    for col in &mut table.columns {
        if col.sort_direction != SortDirection::None
            || col.sort_order >= 0
            || col.flags.contains(TableColumnFlags::IS_SORTED)
        {
            col.sort_direction = SortDirection::None;
            col.sort_order = -1;
            col.flags.remove(TableColumnFlags::IS_SORTED);
            changed = true;
        }
    }
    if changed {
        table.sort_specs.specs.clear();
        table.sort_specs.specs_dirty = true;
        table.sort_specs_dirty = true;
    }
    changed
}

#[inline]
fn is_fixed_table_sizing(flags: TableFlags) -> bool {
    let sizing = flags & TableFlags::SIZING_MASK;
    sizing == TableFlags::SIZING_FIXED_FIT || sizing == TableFlags::SIZING_FIXED_SAME
}

#[inline]
fn resolve_column_fit_width(
    name: &str,
    col_flags: TableColumnFlags,
    table_flags: TableFlags,
    init_width_or_weight: f32,
    cell_pad_x: f32,
    content_width: Option<f32>,
) -> f32 {
    let raw = if let Some(cw) = content_width
        && cw.is_finite()
        && cw > 0.0
    {
        cw + cell_pad_x * 2.0
    } else {
        let is_fixed_col = col_flags.contains(TableColumnFlags::WIDTH_FIXED)
            || (!col_flags.contains(TableColumnFlags::WIDTH_STRETCH)
                && is_fixed_table_sizing(table_flags));
        if is_fixed_col && init_width_or_weight > 0.0 {
            init_width_or_weight
        } else {
            let visible = find_rendered_text_end(name);
            let char_count = visible.chars().count();
            if char_count > 0 {
                char_count as f32 * 8.0 + cell_pad_x * 2.0
            } else {
                TABLE_DEFAULT_FIT_WIDTH
            }
        }
    };
    raw.max(TABLE_MIN_COLUMN_WIDTH)
}

/// Resizes a single enabled, resizable column to fit its content width.
///
/// Returns `true` if the column was resized.
pub fn table_size_column_to_fit(
    table: &mut Table,
    column_n: usize,
    content_width: Option<f32>,
) -> bool {
    let Some(col) = table.columns.get(column_n) else {
        return false;
    };
    if !col.is_enabled || col.flags.contains(TableColumnFlags::NO_RESIZE) {
        return false;
    }
    let fit_w = resolve_column_fit_width(
        &col.name,
        col.flags,
        table.flags,
        col.init_stretch_weight_or_width,
        table.cell_padding.x,
        content_width,
    );
    let col = &mut table.columns[column_n];
    col.manually_resized = true;
    col.width_request = fit_w;
    col.width_given = fit_w;
    table.is_resized_once = true;
    table.is_layout_locked = false;
    recompute_table_column_spans(table);
    true
}

/// Resizes all enabled resizable columns to fit their content widths using
/// fallback header/init widths.
#[inline]
pub fn table_size_all_to_fit(table: &mut Table) -> usize {
    table_size_all_to_fit_ex(table, None)
}

/// Resizes all enabled resizable columns to fit optional per-column measured
/// content widths (`content_widths` excludes cell padding).
pub fn table_size_all_to_fit_ex(table: &mut Table, content_widths: Option<&[f32]>) -> usize {
    let table_flags = table.flags;
    let pad_x = table.cell_padding.x;
    let mut resized = 0_usize;

    for (ci, col) in table.columns.iter_mut().enumerate() {
        if !col.is_enabled || col.flags.contains(TableColumnFlags::NO_RESIZE) {
            continue;
        }
        let cw = content_widths.and_then(|s| s.get(ci).copied());
        let fit_w = resolve_column_fit_width(
            &col.name,
            col.flags,
            table_flags,
            col.init_stretch_weight_or_width,
            pad_x,
            cw,
        );
        col.manually_resized = true;
        col.width_request = fit_w;
        col.width_given = fit_w;
        resized += 1;
    }

    if resized > 0 {
        table.is_resized_once = true;
        table.is_layout_locked = false;
        recompute_table_column_spans(table);
    }
    resized
}

/// Resets all resizable columns back to their initial setup widths/weights.
///
/// Matches Dear ImGui's `"Size all columns to default"` action on stretch tables.
pub fn table_size_all_to_default(table: &mut Table) -> usize {
    let mut changed = 0_usize;
    for col in &mut table.columns {
        if col.flags.contains(TableColumnFlags::NO_RESIZE) {
            continue;
        }
        if col.manually_resized || col.width_request >= 0.0 {
            col.manually_resized = false;
            col.width_request = -1.0;
            changed += 1;
        }
    }
    table.is_resized_once = false;
    table.is_layout_locked = false;
    changed
}

/// Distributes the table's available width equally across all enabled resizable
/// columns, preserving the widths of enabled `NO_RESIZE` columns.
#[inline]
pub fn table_size_all_equal(table: &mut Table) -> usize {
    table_size_all_equal_ex(table, None)
}

/// Extended variant of [`table_size_all_equal`] accepting an explicit total width.
pub fn table_size_all_equal_ex(table: &mut Table, target_total_width: Option<f32>) -> usize {
    let mut locked_sum = 0.0_f32;
    let mut resizable_count = 0_usize;
    let mut current_enabled_sum = 0.0_f32;

    for col in &table.columns {
        if !col.is_enabled {
            continue;
        }
        let cur_w = if col.width_given > 0.0 {
            col.width_given
        } else if col.init_stretch_weight_or_width > 0.0 {
            col.init_stretch_weight_or_width
        } else {
            TABLE_DEFAULT_FIT_WIDTH
        };
        current_enabled_sum += cur_w;
        if col.flags.contains(TableColumnFlags::NO_RESIZE) {
            locked_sum += cur_w.max(TABLE_MIN_COLUMN_WIDTH);
        } else {
            resizable_count += 1;
        }
    }

    if resizable_count == 0 {
        return 0;
    }

    let avail_width = match target_total_width {
        Some(w) if w.is_finite() && w > 0.0 => w,
        _ => {
            let inner_w = table.inner_rect.width();
            if inner_w > 0.0 {
                inner_w
            } else {
                current_enabled_sum.max(resizable_count as f32 * TABLE_MIN_COLUMN_WIDTH)
            }
        }
    };

    let remaining = (avail_width - locked_sum).max(0.0);
    let equal_w = (remaining / resizable_count as f32).max(TABLE_MIN_COLUMN_WIDTH);

    for col in &mut table.columns {
        if !col.is_enabled || col.flags.contains(TableColumnFlags::NO_RESIZE) {
            continue;
        }
        col.manually_resized = true;
        col.width_request = equal_w;
        col.width_given = equal_w;
    }

    table.is_resized_once = true;
    table.is_layout_locked = false;
    recompute_table_column_spans(table);
    resizable_count
}

// ---------------------------------------------------------------------------
// Context-level popup orchestration & rendering
// ---------------------------------------------------------------------------

/// Opens the context menu popup for the currently active table
/// (`ImGui::TableOpenContextMenu`).
#[inline]
pub fn table_open_context_menu(
    ctx: &mut Context,
    state: &mut TableContextMenuState,
    column_n: i32,
) -> bool {
    let Some(tidx) = ctx.current_table_idx else {
        return false;
    };
    table_open_context_menu_for_table(ctx, tidx, state, column_n)
}

/// Opens the context menu popup for table index `tidx`.
pub fn table_open_context_menu_for_table(
    ctx: &mut Context,
    tidx: usize,
    state: &mut TableContextMenuState,
    column_n: i32,
) -> bool {
    let Some(table) = ctx.tables.get(tidx) else {
        return false;
    };
    if !table_has_context_menu(table.flags) {
        return false;
    }
    let valid_col = if column_n >= 0 && (column_n as usize) < table.columns.len() {
        column_n
    } else {
        -1
    };
    let popup_id = table_context_menu_popup_id(table.id);
    state.table_id = table.id;
    state.popup_id = popup_id;
    state.target_column = valid_col;
    state.is_open = true;

    ctx.open_popup_id(popup_id);
    if ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) {
        ctx.set_next_window_pos(ctx.io.mouse_pos, Cond::ALWAYS);
    }
    true
}

/// Checks right-click triggers on table headers (or body when
/// [`TableFlags::CONTEXT_MENU_IN_BODY`] is set) and opens the context menu.
pub fn table_context_menu_check_trigger(
    ctx: &mut Context,
    tidx: usize,
    state: &mut TableContextMenuState,
) -> bool {
    if !ctx.io.mouse_clicked[MouseButton::Right.index()] {
        return false;
    }
    if ctx.hovered_window_idx != ctx.current_window_idx {
        return false;
    }
    let Some(table) = ctx.tables.get(tidx) else {
        return false;
    };
    if !table_has_context_menu(table.flags) {
        return false;
    }

    let hovered_header = table
        .columns
        .iter()
        .position(|c| c.is_enabled && c.is_hovered)
        .map(|ci| ci as i32);

    if let Some(col_idx) = hovered_header {
        return table_open_context_menu_for_table(ctx, tidx, state, col_idx);
    }

    if table.flags.contains(TableFlags::CONTEXT_MENU_IN_BODY)
        && !ctx.active_id.is_valid()
        && table.outer_rect.contains(ctx.io.mouse_pos)
    {
        return table_open_context_menu_for_table(ctx, tidx, state, -1);
    }

    false
}

fn menu_item_fitted(ctx: &mut Context, label: &str, min_width: f32) -> bool {
    let visible = find_rendered_text_end(label);
    let label_w = ctx.fonts.calc_text_size(visible).x;
    let w = min_width.max(label_w + ctx.style.frame_padding.x * 2.0);
    let pressed = selectable_ex(ctx, label, false, Vec2::new(w, 0.0));
    if pressed {
        ctx.close_current_popup();
    }
    pressed
}

fn measure_column_fit_width(
    ctx: &Context,
    tidx: usize,
    ci: usize,
    content_width: Option<f32>,
) -> f32 {
    let table = &ctx.tables[tidx];
    let col = &table.columns[ci];
    let pad_x = table.cell_padding.x;
    if let Some(cw) = content_width
        && cw.is_finite()
        && cw > 0.0
    {
        return (cw + pad_x * 2.0).max(TABLE_MIN_COLUMN_WIDTH);
    }
    let visible = find_rendered_text_end(&col.name);
    let header_w = ctx.fonts.calc_text_size(visible).x;
    let sort_reserve = if table.flags.contains(TableFlags::SORTABLE)
        && !col.flags.contains(TableColumnFlags::NO_SORT)
    {
        (ctx.fonts.font_size * 0.5).max(6.0) + 4.0
    } else {
        0.0
    };
    let measured = header_w + pad_x * 2.0 + sort_reserve;
    if measured > TABLE_MIN_COLUMN_WIDTH {
        measured
    } else if col.init_stretch_weight_or_width > 0.0 {
        col.init_stretch_weight_or_width.max(TABLE_MIN_COLUMN_WIDTH)
    } else {
        TABLE_DEFAULT_FIT_WIDTH.max(TABLE_MIN_COLUMN_WIDTH)
    }
}

/// Draws the default table context menu items inside an already-open popup
/// (`ImGui::TableDrawDefaultContextMenu`).
#[inline]
pub fn table_draw_default_context_menu(
    ctx: &mut Context,
    state: &mut TableContextMenuState,
) -> TableContextMenuAction {
    table_draw_default_context_menu_ex(ctx, state, None)
}

/// Extended variant of [`table_draw_default_context_menu`] accepting optional
/// measured per-column content widths (excluding cell padding).
pub fn table_draw_default_context_menu_ex(
    ctx: &mut Context,
    state: &mut TableContextMenuState,
    content_widths: Option<&[f32]>,
) -> TableContextMenuAction {
    let Some(tidx) = ctx
        .tables_by_id
        .get(&state.table_id)
        .copied()
        .or(ctx.current_table_idx)
    else {
        return TableContextMenuAction::None;
    };

    let (table_flags, columns_count, is_fixed, has_active_sort) = {
        let t = &ctx.tables[tidx];
        (
            t.flags,
            t.columns.len(),
            is_fixed_table_sizing(t.flags),
            table_has_active_sort(t),
        )
    };
    let menu_flags = state.flags;
    let mut action = TableContextMenuAction::None;
    let mut emitted_section = false;

    // -----------------------------------------------------------------------
    // 1. Sizing actions
    // -----------------------------------------------------------------------
    if table_flags.contains(TableFlags::RESIZABLE) {
        let show_size_one = !menu_flags.contains(TableContextMenuFlags::NO_SIZE_ONE)
            && state.target_column >= 0
            && {
                let ci = state.target_column as usize;
                ctx.tables[tidx]
                    .columns
                    .get(ci)
                    .is_some_and(|c| c.is_enabled && !c.flags.contains(TableColumnFlags::NO_RESIZE))
            };

        if show_size_one {
            emitted_section = true;
            if menu_item_fitted(
                ctx,
                "Size column to fit###SizeOne",
                TABLE_CONTEXT_MENU_MIN_WIDTH,
            ) {
                let ci = state.target_column as usize;
                let cw = content_widths.and_then(|s| s.get(ci).copied());
                let fit_w = measure_column_fit_width(ctx, tidx, ci, cw);
                let pad_x = ctx.tables[tidx].cell_padding.x;
                let inner_w = (fit_w - pad_x * 2.0).max(1.0);
                if table_size_column_to_fit(&mut ctx.tables[tidx], ci, Some(inner_w)) {
                    action = TableContextMenuAction::SizeOneToFit(ci);
                }
            }
        }

        if !menu_flags.contains(TableContextMenuFlags::NO_SIZE_ALL) {
            emitted_section = true;
            let size_all_label = if is_fixed {
                "Size all columns to fit###SizeAll"
            } else {
                "Size all columns to default###SizeAll"
            };
            if menu_item_fitted(ctx, size_all_label, TABLE_CONTEXT_MENU_MIN_WIDTH) {
                if is_fixed {
                    // Apply font-measured widths directly without allocating a Vec.
                    let pad_x = ctx.tables[tidx].cell_padding.x;
                    let mut resized = 0_usize;
                    for ci in 0..columns_count {
                        let cw = content_widths.and_then(|s| s.get(ci).copied());
                        let can_resize = {
                            let c = &ctx.tables[tidx].columns[ci];
                            c.is_enabled && !c.flags.contains(TableColumnFlags::NO_RESIZE)
                        };
                        if can_resize {
                            let fit_w = measure_column_fit_width(ctx, tidx, ci, cw);
                            let inner_w = (fit_w - pad_x * 2.0).max(1.0);
                            if table_size_column_to_fit(&mut ctx.tables[tidx], ci, Some(inner_w)) {
                                resized += 1;
                            }
                        }
                    }
                    if resized > 0 {
                        action = TableContextMenuAction::SizeAllToFit;
                    }
                } else {
                    table_size_all_to_default(&mut ctx.tables[tidx]);
                    action = TableContextMenuAction::SizeAllToDefault;
                }
            }
        }

        if !menu_flags.contains(TableContextMenuFlags::NO_SIZE_EQUAL) {
            emitted_section = true;
            if menu_item_fitted(
                ctx,
                "Size all columns equal###SizeEqual",
                TABLE_CONTEXT_MENU_MIN_WIDTH,
            ) && table_size_all_equal(&mut ctx.tables[tidx]) > 0
            {
                action = TableContextMenuAction::SizeAllEqual;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Sort reset action
    // -----------------------------------------------------------------------
    if table_flags.contains(TableFlags::SORTABLE)
        && !menu_flags.contains(TableContextMenuFlags::NO_RESET_SORT)
    {
        if emitted_section {
            separator(ctx);
        }
        emitted_section = true;

        ctx.begin_disabled(!has_active_sort);
        let reset_clicked =
            menu_item_fitted(ctx, "Reset sort###ResetSort", TABLE_CONTEXT_MENU_MIN_WIDTH);
        ctx.end_disabled();

        if reset_clicked && table_reset_sort(&mut ctx.tables[tidx]) {
            action = TableContextMenuAction::ResetSort;
        }
    }

    // -----------------------------------------------------------------------
    // 3. Column visibility toggle list
    // -----------------------------------------------------------------------
    if table_flags.contains(TableFlags::HIDEABLE)
        && !menu_flags.contains(TableContextMenuFlags::NO_HIDE_COLUMNS)
    {
        if emitted_section {
            separator(ctx);
        }
        let include_disabled = menu_flags.contains(TableContextMenuFlags::INCLUDE_DISABLED_COLUMNS);
        let mut enabled_count = table_enabled_column_count(&ctx.tables[tidx]);
        let mut any_hidden_hideable = false;

        for ci in 0..columns_count {
            let (is_enabled, is_no_hide, is_app_disabled) = {
                let col = &ctx.tables[tidx].columns[ci];
                (
                    col.is_enabled,
                    col.flags.contains(TableColumnFlags::NO_HIDE),
                    col.flags.contains(TableColumnFlags::DISABLED),
                )
            };
            if is_app_disabled && !include_disabled {
                continue;
            }
            if !is_enabled && !is_app_disabled {
                any_hidden_hideable = true;
            }

            // Reuse Table::header_label_buf to avoid per-frame heap allocations.
            let mut label_buf = core::mem::take(&mut ctx.tables[tidx].header_label_buf);
            label_buf.clear();
            label_buf.push_str(&ctx.tables[tidx].columns[ci].name);

            let mut fallback = StackFmt::<64>::new();
            let display_label = if find_rendered_text_end(&label_buf).is_empty() {
                let _ = write!(&mut fallback, "Column {}", ci);
                fallback.as_str()
            } else {
                label_buf.as_str()
            };

            let item_disabled = is_no_hide || is_app_disabled || (is_enabled && enabled_count <= 1);
            let mut checked = is_enabled;

            ctx.push_id_int(ci as i32);
            ctx.begin_disabled(item_disabled);
            let toggled = checkbox(ctx, display_label, &mut checked);
            ctx.end_disabled();
            ctx.pop_id();

            ctx.tables[tidx].header_label_buf = label_buf;

            if toggled && table_set_column_enabled(&mut ctx.tables[tidx], ci, checked) {
                enabled_count = table_enabled_column_count(&ctx.tables[tidx]);
                action = TableContextMenuAction::ToggleColumnVisibility {
                    column_index: ci,
                    visible: checked,
                };
            }
        }

        if menu_flags.contains(TableContextMenuFlags::SHOW_ALL_BUTTON) && any_hidden_hideable {
            separator(ctx);
            if menu_item_fitted(
                ctx,
                "Show all columns###ShowAll",
                TABLE_CONTEXT_MENU_MIN_WIDTH,
            ) && table_show_all_columns(&mut ctx.tables[tidx]) > 0
            {
                action = TableContextMenuAction::ShowAllColumns;
            }
        }
    }

    action
}

/// Checks right-click triggers and renders the table context menu popup if open.
#[inline]
pub fn table_context_menu(
    ctx: &mut Context,
    state: &mut TableContextMenuState,
) -> TableContextMenuAction {
    table_context_menu_ex(ctx, state, None)
}

/// Extended variant of [`table_context_menu`] accepting optional measured
/// per-column content widths (excluding cell padding).
pub fn table_context_menu_ex(
    ctx: &mut Context,
    state: &mut TableContextMenuState,
    content_widths: Option<&[f32]>,
) -> TableContextMenuAction {
    let tidx = ctx
        .current_table_idx
        .or_else(|| ctx.tables_by_id.get(&state.table_id).copied());
    let Some(tidx) = tidx else {
        state.is_open = false;
        state.last_action = TableContextMenuAction::None;
        return TableContextMenuAction::None;
    };

    let table_id = ctx.tables[tidx].id;
    let popup_id = table_context_menu_popup_id(table_id);
    state.table_id = table_id;
    state.popup_id = popup_id;

    let _ = table_context_menu_check_trigger(ctx, tidx, state);

    if ctx.begin_popup_ex_id(popup_id, "##TableContextMenu", WindowFlags::NONE) {
        state.is_open = true;
        let action = table_draw_default_context_menu_ex(ctx, state, content_widths);
        ctx.end_popup();
        state.last_action = action;
        action
    } else {
        state.is_open = false;
        state.last_action = TableContextMenuAction::None;
        TableContextMenuAction::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{
        begin_table_ex, end_table, table_get_sort_specs, table_headers_row, table_next_column,
        table_next_row, table_setup_column_ex,
    };
    use crate::widgets::text;

    fn build_test_table(ctx: &mut Context, flags: TableFlags) -> usize {
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(420.0, 300.0), Cond::ALWAYS);
        ctx.begin("CtxTableWin");
        assert!(begin_table_ex(ctx, "TestTbl", 3, flags, Vec2::new(300.0, 200.0), 0.0));
        table_setup_column_ex(ctx, "ID", TableColumnFlags::NO_HIDE, 60.0, Id(1));
        table_setup_column_ex(ctx, "Name", TableColumnFlags::DEFAULT_SORT, 120.0, Id(2));
        table_setup_column_ex(ctx, "Value", TableColumnFlags::NONE, 120.0, Id(3));
        table_headers_row(ctx);
        table_next_row(ctx);
        table_next_column(ctx);
        text(ctx, "1");
        table_next_column(ctx);
        text(ctx, "Alpha");
        table_next_column(ctx);
        text(ctx, "42");
        let tidx = ctx.current_table_idx.unwrap();
        end_table(ctx);
        ctx.end();
        ctx.end_frame();
        tidx
    }

    #[test]
    fn visibility_toggle_respects_no_hide_and_last_column_invariant() {
        let mut ctx = Context::new();
        let tidx = build_test_table(&mut ctx, TableFlags::HIDEABLE | TableFlags::BORDERS);
        let table = &mut ctx.tables[tidx];

        // NO_HIDE column cannot be hidden.
        assert!(!table_can_hide_column(table, 0));
        assert!(!table_set_column_enabled(table, 0, false));
        assert!(table.columns[0].is_enabled);

        // Hideable columns can be toggled off and back on.
        assert!(table_can_hide_column(table, 1));
        assert!(table_set_column_enabled(table, 1, false));
        assert!(!table.columns[1].is_enabled);
        assert!(!table.columns[1].is_visible);
        assert_eq!(table_enabled_column_count(table), 2);

        // Same-state call returns false.
        assert!(!table_set_column_enabled(table, 1, false));

        // Hide second hideable column -> only NO_HIDE col 0 remains enabled.
        assert!(table_set_column_enabled(table, 2, false));
        assert_eq!(table_enabled_column_count(table), 1);

        // Show all restores both hidden columns.
        assert_eq!(table_show_all_columns(table), 2);
        assert_eq!(table_enabled_column_count(table), 3);
        assert!(table.columns[1].is_enabled);
        assert!(table.columns[2].is_enabled);
    }

    #[test]
    fn last_enabled_column_cannot_be_hidden_even_without_no_hide() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 200.0), Cond::ALWAYS);
        ctx.begin("TwoColWin");
        begin_table_ex(&mut ctx, "TwoCol", 2, TableFlags::HIDEABLE, Vec2::new(200.0, 100.0), 0.0);
        table_setup_column_ex(&mut ctx, "A", TableColumnFlags::NONE, 100.0, Id(10));
        table_setup_column_ex(&mut ctx, "B", TableColumnFlags::NONE, 100.0, Id(11));
        table_headers_row(&mut ctx);
        let tidx = ctx.current_table_idx.unwrap();
        end_table(&mut ctx);
        ctx.end();
        ctx.end_frame();

        let table = &mut ctx.tables[tidx];
        assert!(table_set_column_enabled(table, 0, false));
        assert_eq!(table_enabled_column_count(table), 1);
        assert!(!table_can_hide_column(table, 1));
        assert!(!table_set_column_enabled(table, 1, false));
        assert!(table.columns[1].is_enabled);
    }

    #[test]
    fn disabled_column_cannot_be_enabled_by_menu() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 200.0), Cond::ALWAYS);
        ctx.begin("DisWin");
        begin_table_ex(&mut ctx, "DisTbl", 2, TableFlags::HIDEABLE, Vec2::new(200.0, 100.0), 0.0);
        table_setup_column_ex(&mut ctx, "Keep", TableColumnFlags::NONE, 100.0, Id(20));
        table_setup_column_ex(&mut ctx, "Off", TableColumnFlags::DISABLED, 100.0, Id(21));
        table_headers_row(&mut ctx);
        let tidx = ctx.current_table_idx.unwrap();
        end_table(&mut ctx);
        ctx.end();
        ctx.end_frame();

        let table = &mut ctx.tables[tidx];
        assert!(!table_can_hide_column(table, 1));
        assert!(!table_set_column_enabled(table, 1, true));
        assert_eq!(table_show_all_columns(table), 0);
        assert!(!table.columns[1].is_enabled);
    }

    #[test]
    fn reset_sort_clears_specs_and_marks_dirty_once() {
        let mut ctx = Context::new();
        let tidx = build_test_table(
            &mut ctx,
            TableFlags::SORTABLE | TableFlags::HIDEABLE | TableFlags::BORDERS,
        );

        assert!(table_has_active_sort(&ctx.tables[tidx]));
        assert!(table_reset_sort(&mut ctx.tables[tidx]));
        assert!(!table_has_active_sort(&ctx.tables[tidx]));
        assert!(ctx.tables[tidx].sort_specs.specs.is_empty());
        assert!(ctx.tables[tidx].sort_specs.specs_dirty);
        assert!(ctx.tables[tidx].sort_specs_dirty);

        // Resetting again is a no-op and does not flip dirty back on.
        ctx.tables[tidx].sort_specs.specs_dirty = false;
        ctx.tables[tidx].sort_specs_dirty = false;
        assert!(!table_reset_sort(&mut ctx.tables[tidx]));
        assert!(!ctx.tables[tidx].sort_specs.specs_dirty);
    }

    #[test]
    fn size_all_to_fit_and_size_all_equal_and_default_reset() {
        let mut ctx = Context::new();
        let tidx = build_test_table(
            &mut ctx,
            TableFlags::RESIZABLE | TableFlags::SIZING_FIXED_FIT | TableFlags::BORDERS,
        );
        let pad_x = ctx.tables[tidx].cell_padding.x;

        // Size one column to fit explicit content width.
        assert!(table_size_column_to_fit(&mut ctx.tables[tidx], 1, Some(90.0)));
        assert_eq!(ctx.tables[tidx].columns[1].width_request, 90.0 + pad_x * 2.0);
        assert!(ctx.tables[tidx].columns[1].manually_resized);

        // Size all columns to fit explicit widths (clamped to min width).
        let resized = table_size_all_to_fit_ex(&mut ctx.tables[tidx], Some(&[2.0, 50.0, 100.0]));
        assert_eq!(resized, 3);
        assert_eq!(ctx.tables[tidx].columns[0].width_given, TABLE_MIN_COLUMN_WIDTH);
        assert_eq!(ctx.tables[tidx].columns[1].width_given, 50.0 + pad_x * 2.0);
        assert_eq!(ctx.tables[tidx].columns[2].width_given, 100.0 + pad_x * 2.0);

        // Equal width distribution across 3 resizable columns over 300px.
        let equal_count = table_size_all_equal_ex(&mut ctx.tables[tidx], Some(300.0));
        assert_eq!(equal_count, 3);
        for c in &ctx.tables[tidx].columns {
            assert_eq!(c.width_given, 100.0);
            assert!(c.manually_resized);
        }
        assert_eq!(ctx.tables[tidx].columns[1].min_x - ctx.tables[tidx].columns[0].min_x, 100.0);

        // Reset back to setup defaults clears manual overrides.
        let reset_count = table_size_all_to_default(&mut ctx.tables[tidx]);
        assert_eq!(reset_count, 3);
        assert!(!ctx.tables[tidx].is_resized_once);
        for c in &ctx.tables[tidx].columns {
            assert!(!c.manually_resized);
            assert_eq!(c.width_request, -1.0);
        }
    }

    #[test]
    fn size_all_equal_preserves_no_resize_columns() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 200.0), Cond::ALWAYS);
        ctx.begin("EqWin");
        begin_table_ex(
            &mut ctx,
            "EqTbl",
            3,
            TableFlags::RESIZABLE | TableFlags::SIZING_FIXED_FIT,
            Vec2::new(300.0, 100.0),
            0.0,
        );
        table_setup_column_ex(&mut ctx, "Pin", TableColumnFlags::NO_RESIZE, 60.0, Id(30));
        table_setup_column_ex(&mut ctx, "Flex1", TableColumnFlags::NONE, 100.0, Id(31));
        table_setup_column_ex(&mut ctx, "Flex2", TableColumnFlags::NONE, 140.0, Id(32));
        table_headers_row(&mut ctx);
        let tidx = ctx.current_table_idx.unwrap();
        end_table(&mut ctx);
        ctx.end();
        ctx.end_frame();

        assert_eq!(table_size_all_equal_ex(&mut ctx.tables[tidx], Some(300.0)), 2);
        assert_eq!(ctx.tables[tidx].columns[0].width_given, 60.0);
        assert_eq!(ctx.tables[tidx].columns[1].width_given, 120.0);
        assert_eq!(ctx.tables[tidx].columns[2].width_given, 120.0);
    }

    #[test]
    fn context_menu_opens_on_header_right_click_and_renders_valid_draw_data() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let mut state = TableContextMenuState::with_flags(TableContextMenuFlags::SHOW_ALL_BUTTON);

        let flags = TableFlags::RESIZABLE
            | TableFlags::HIDEABLE
            | TableFlags::SORTABLE
            | TableFlags::CONTEXT_MENU_IN_BODY
            | TableFlags::BORDERS;

        // Frame 1: establish window/table/header rects.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(420.0, 300.0), Cond::ALWAYS);
        ctx.begin("MenuTblWin");
        begin_table_ex(&mut ctx, "MenuTbl", 3, flags, Vec2::new(300.0, 200.0), 0.0);
        table_setup_column_ex(&mut ctx, "ID", TableColumnFlags::NO_HIDE, 60.0, Id(100));
        table_setup_column_ex(&mut ctx, "Name", TableColumnFlags::DEFAULT_SORT, 120.0, Id(101));
        table_setup_column_ex(&mut ctx, "", TableColumnFlags::NONE, 120.0, Id(102));
        table_headers_row(&mut ctx);
        let tidx = ctx.current_table_idx.unwrap();
        let header_pos = Vec2::new(
            (ctx.tables[tidx].columns[1].min_x + ctx.tables[tidx].columns[1].max_x) * 0.5,
            ctx.tables[tidx].row_pos_y1 + 4.0,
        );
        let _ = table_get_sort_specs(&mut ctx);
        assert_eq!(table_context_menu(&mut ctx, &mut state), TableContextMenuAction::None);
        assert!(!state.is_open);
        end_table(&mut ctx);
        ctx.end();
        ctx.render();

        // Frame 2: right-click header of column 1 -> menu opens targeting column 1.
        ctx.add_mouse_pos_event(header_pos.x, header_pos.y);
        ctx.add_mouse_button_event(MouseButton::Right, true);
        ctx.new_frame();
        ctx.begin("MenuTblWin");
        begin_table_ex(&mut ctx, "MenuTbl", 3, flags, Vec2::new(300.0, 200.0), 0.0);
        table_setup_column_ex(&mut ctx, "ID", TableColumnFlags::NO_HIDE, 60.0, Id(100));
        table_setup_column_ex(&mut ctx, "Name", TableColumnFlags::DEFAULT_SORT, 120.0, Id(101));
        table_setup_column_ex(&mut ctx, "", TableColumnFlags::NONE, 120.0, Id(102));
        table_headers_row(&mut ctx);
        let _ = table_context_menu(&mut ctx, &mut state);
        end_table(&mut ctx);
        ctx.end();
        let dd = ctx.render();
        assert!(dd.valid);
        assert!(state.is_open);
        assert_eq!(state.target_column, 1);
        assert!(ctx.is_popup_open_id(state.popup_id));
    }

    #[test]
    fn context_menu_in_body_flag_controls_body_trigger() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let mut state = TableContextMenuState::new();
        let body_pos = Vec2::new(150.0, 140.0);

        // Warmup without CONTEXT_MENU_IN_BODY.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(360.0, 260.0), Cond::ALWAYS);
        ctx.begin("BodyWin");
        begin_table_ex(&mut ctx, "BodyTbl", 2, TableFlags::HIDEABLE, Vec2::new(300.0, 200.0), 0.0);
        table_setup_column_ex(&mut ctx, "A", TableColumnFlags::NONE, 150.0, Id(1));
        table_setup_column_ex(&mut ctx, "B", TableColumnFlags::NONE, 150.0, Id(2));
        table_headers_row(&mut ctx);
        table_next_row(&mut ctx);
        table_next_column(&mut ctx);
        text(&mut ctx, "row");
        let _ = table_context_menu(&mut ctx, &mut state);
        end_table(&mut ctx);
        ctx.end();
        ctx.end_frame();

        // Right-click body without flag -> does not open.
        ctx.add_mouse_pos_event(body_pos.x, body_pos.y);
        ctx.add_mouse_button_event(MouseButton::Right, true);
        ctx.new_frame();
        ctx.begin("BodyWin");
        begin_table_ex(&mut ctx, "BodyTbl", 2, TableFlags::HIDEABLE, Vec2::new(300.0, 200.0), 0.0);
        table_setup_column_ex(&mut ctx, "A", TableColumnFlags::NONE, 150.0, Id(1));
        table_setup_column_ex(&mut ctx, "B", TableColumnFlags::NONE, 150.0, Id(2));
        table_headers_row(&mut ctx);
        let _ = table_context_menu(&mut ctx, &mut state);
        end_table(&mut ctx);
        ctx.end();
        ctx.end_frame();
        assert!(!state.is_open);

        // Release and right-click body WITH CONTEXT_MENU_IN_BODY -> opens with target_column == -1.
        ctx.add_mouse_button_event(MouseButton::Right, false);
        ctx.new_frame();
        ctx.begin("BodyWin");
        begin_table_ex(
            &mut ctx,
            "BodyTbl",
            2,
            TableFlags::HIDEABLE | TableFlags::CONTEXT_MENU_IN_BODY,
            Vec2::new(300.0, 200.0),
            0.0,
        );
        table_setup_column_ex(&mut ctx, "A", TableColumnFlags::NONE, 150.0, Id(1));
        table_setup_column_ex(&mut ctx, "B", TableColumnFlags::NONE, 150.0, Id(2));
        table_headers_row(&mut ctx);
        end_table(&mut ctx);
        ctx.end();
        ctx.end_frame();

        ctx.add_mouse_button_event(MouseButton::Right, true);
        ctx.new_frame();
        ctx.begin("BodyWin");
        begin_table_ex(
            &mut ctx,
            "BodyTbl",
            2,
            TableFlags::HIDEABLE | TableFlags::CONTEXT_MENU_IN_BODY,
            Vec2::new(300.0, 200.0),
            0.0,
        );
        table_setup_column_ex(&mut ctx, "A", TableColumnFlags::NONE, 150.0, Id(1));
        table_setup_column_ex(&mut ctx, "B", TableColumnFlags::NONE, 150.0, Id(2));
        table_headers_row(&mut ctx);
        table_next_row(&mut ctx);
        table_next_column(&mut ctx);
        text(&mut ctx, "row");
        let _ = table_context_menu(&mut ctx, &mut state);
        end_table(&mut ctx);
        ctx.end();
        ctx.end_frame();
        assert!(state.is_open);
        assert_eq!(state.target_column, -1);
    }

    #[test]
    fn table_has_context_menu_checks_relevant_flags() {
        assert!(!table_has_context_menu(TableFlags::NONE));
        assert!(!table_has_context_menu(TableFlags::BORDERS | TableFlags::ROW_BG));
        assert!(table_has_context_menu(TableFlags::RESIZABLE));
        assert!(table_has_context_menu(TableFlags::REORDERABLE));
        assert!(table_has_context_menu(TableFlags::HIDEABLE));
        assert!(table_has_context_menu(TableFlags::SORTABLE));
        assert!(table_has_context_menu(TableFlags::CONTEXT_MENU_IN_BODY));
    }
}
