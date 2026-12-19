// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Faithful 1:1 Rust port of Dear ImGui's `imgui_demo.cpp` **Tables & Columns**
//! showcase sections.
//!
//! All state is explicitly owned by [`TablesDemoState`] (no globals, no
//! `static mut`, no `Rc<RefCell<_>>`, no `unsafe`, zero external dependencies).
//! Render loops format labels into fixed-size [`StackFmt`] buffers to avoid
//! per-frame heap allocations after warmup.
//!
//! Entry points:
//! - [`show_tables_basic_demo`] — Basic rows, `table_next_column` flow, headers, selectable rows
//! - [`show_tables_borders_demo`] — Interactive border/layout flags, content types, cell padding
//! - [`show_tables_row_bg_demo`] — Automatic `ROW_BG` and manual `table_set_bg_color` targets
//! - [`show_tables_sizing_demo`] — `FixedFit`, `FixedSame`, `StretchProp`, `StretchSame`, and mixed
//! - [`show_tables_sortable_demo`] — Multi-column & tristate sorting, filtering, selection, favorites
//! - [`show_tables_frozen_demo`] — Frozen rows/columns inside a scrollable region
//! - [`show_tables_property_grid_demo`] — Two-column expandable property inspector table
//! - [`show_all_tables_demo`] — Combined showcase matching `ShowDemoWindowTables()`

use core::cmp::Ordering;
use core::fmt::Write as _;

use crate::context::Context;
use crate::port::help_marker::help_marker;
use crate::port::separator_text::separator_text;
use crate::tables::{
    SortDirection, TableBgTarget, TableColumnFlags, TableColumnSortSpec, TableFlags, TableRowFlags,
    begin_table, begin_table_ex, end_table, table_get_sort_specs, table_headers_row,
    table_next_column, table_next_row, table_next_row_ex, table_set_bg_color,
    table_set_column_index, table_setup_column, table_setup_column_ex, table_setup_scroll_freeze,
};
use crate::types::{Col, Id, StackFmt, StyleVar, Vec2, WindowFlags, im_col32};
use crate::widgets::{
    align_text_to_frame_padding, begin_combo, button, button_ex, checkbox, checkbox_flags,
    collapsing_header_ex, color_edit3, color_edit4, drag_float, drag_float2, drag_int, end_combo,
    input_text, input_text_hint, progress_bar_ex, radio_button_int, selectable, selectable_ex,
    separator, slider_float, slider_int, small_button, text, text_colored, text_disabled,
    tree_node_ex, tree_pop,
};

// ---------------------------------------------------------------------------
// Data models & constants
// ---------------------------------------------------------------------------

/// Row entry used by [`show_tables_sortable_demo`], mirroring Dear ImGui's
/// `MyItem` struct inside `imgui_demo.cpp`.
#[derive(Clone, Debug, PartialEq)]
pub struct SortableDemoItem {
    pub id: i32,
    pub name: &'static str,
    pub quantity: i32,
    pub weight: f32,
    pub favorite: bool,
}

/// Default unsorted dataset for [`TablesDemoState::sortable_items`].
pub const DEFAULT_SORTABLE_ITEMS: [SortableDemoItem; 16] = [
    SortableDemoItem { id: 10, name: "Corn", quantity: 10, weight: 0.45, favorite: false },
    SortableDemoItem { id: 2, name: "Arugula", quantity: 5, weight: 0.12, favorite: true },
    SortableDemoItem { id: 14, name: "Leek", quantity: 4, weight: 0.30, favorite: false },
    SortableDemoItem { id: 0, name: "Artichoke", quantity: 12, weight: 0.25, favorite: false },
    SortableDemoItem { id: 7, name: "Broccoli", quantity: 8, weight: 0.40, favorite: true },
    SortableDemoItem { id: 4, name: "Avocado", quantity: 5, weight: 0.18, favorite: true },
    SortableDemoItem { id: 15, name: "Lettuce", quantity: 3, weight: 0.35, favorite: false },
    SortableDemoItem { id: 1, name: "Asparagus", quantity: 15, weight: 0.22, favorite: false },
    SortableDemoItem { id: 9, name: "Celery", quantity: 7, weight: 0.28, favorite: false },
    SortableDemoItem { id: 12, name: "Fennel", quantity: 6, weight: 0.32, favorite: false },
    SortableDemoItem { id: 5, name: "Banana", quantity: 20, weight: 0.15, favorite: true },
    SortableDemoItem { id: 8, name: "Cauliflower", quantity: 2, weight: 0.65, favorite: false },
    SortableDemoItem { id: 11, name: "Eggplant", quantity: 9, weight: 0.50, favorite: false },
    SortableDemoItem { id: 3, name: "Beetroot", quantity: 11, weight: 0.20, favorite: false },
    SortableDemoItem { id: 13, name: "Ginger", quantity: 16, weight: 0.08, favorite: false },
    SortableDemoItem { id: 6, name: "Kale", quantity: 5, weight: 0.14, favorite: false },
];

/// Maximum number of sort specs copied onto the stack per frame.
const MAX_SORT_SPECS: usize = 8;

/// Property editor modes displayed inside [`show_tables_property_grid_demo`].
const PROPERTY_MODES: [&str; 4] = ["Standard", "Compact", "Detailed", "Diagnostic"];

/// Interactive state for [`show_tables_property_grid_demo`].
#[derive(Clone, Debug)]
pub struct PropertyGridState {
    pub enabled: bool,
    pub display_name: String,
    pub mode: usize,
    pub count: i32,
    pub scale: f32,
    pub offset: [f32; 2],
    pub opacity: f32,
    pub tint_rgb: [f32; 3],
    pub highlight_rgba: [f32; 4],
    pub progress: f32,
    pub notes: String,
}

impl Default for PropertyGridState {
    fn default() -> Self {
        Self::new()
    }
}

impl PropertyGridState {
    /// Creates a pre-populated property grid model matching a typical inspector.
    pub fn new() -> Self {
        Self {
            enabled: true,
            display_name: String::from("MainPanel"),
            mode: 0,
            count: 42,
            scale: 1.0,
            offset: [12.0, -4.0],
            opacity: 0.85,
            tint_rgb: [0.26, 0.59, 0.98],
            highlight_rgba: [0.95, 0.65, 0.15, 0.70],
            progress: 0.64,
            notes: String::from("Two-column aligned property rows"),
        }
    }
}

/// Persistent caller-owned state for all **Tables & Columns Demo** sections.
#[derive(Clone, Debug)]
pub struct TablesDemoState {
    // Basic demo
    pub basic_rows: i32,
    pub basic_use_headers: bool,
    pub basic_alt_row_bg: bool,
    pub basic_selected_row: Option<i32>,

    // Borders & background demo
    pub borders_flags: TableFlags,
    pub borders_display_headers: bool,
    pub borders_contents_type: i32,
    pub borders_cell_padding: [f32; 2],
    pub borders_row_count: i32,

    // Row background demo
    pub row_bg_mode: i32,
    pub row_bg_target: i32,
    pub row_bg_even_color: [f32; 4],
    pub row_bg_odd_color: [f32; 4],
    pub row_bg_cell_color: [f32; 4],
    pub row_bg_rows: i32,
    pub row_bg_highlight_row: i32,
    pub row_bg_highlight_col: i32,

    // Sizing demo
    pub sizing_flags: TableFlags,
    pub sizing_policy: i32,
    pub sizing_outer_height: f32,
    pub sizing_show_headers: bool,
    pub sizing_stretch_weights: [f32; 3],
    pub sizing_fixed_widths: [f32; 3],

    // Sortable demo
    pub sortable_items: Vec<SortableDemoItem>,
    pub sortable_selected_ids: Vec<i32>,
    pub sortable_multi: bool,
    pub sortable_tristate: bool,
    pub sortable_favorites_only: bool,
    pub sortable_filter: String,
    pub sortable_sort_count: u32,

    // Frozen demo
    pub frozen_cols: i32,
    pub frozen_rows: i32,
    pub frozen_row_count: i32,
    pub frozen_outer_height: f32,
    pub frozen_show_headers: bool,

    // Property grid demo
    pub property_grid: PropertyGridState,
}

impl Default for TablesDemoState {
    fn default() -> Self {
        Self::new()
    }
}

impl TablesDemoState {
    /// Initializes every table demo section with Dear ImGui–matching defaults.
    pub fn new() -> Self {
        Self {
            basic_rows: 4,
            basic_use_headers: true,
            basic_alt_row_bg: false,
            basic_selected_row: Some(1),

            borders_flags: TableFlags::BORDERS | TableFlags::ROW_BG | TableFlags::RESIZABLE,
            borders_display_headers: true,
            borders_contents_type: 0,
            borders_cell_padding: [4.0, 2.0],
            borders_row_count: 5,

            row_bg_mode: 2,
            row_bg_target: 0,
            row_bg_even_color: [0.16, 0.22, 0.30, 0.55],
            row_bg_odd_color: [0.10, 0.14, 0.20, 0.55],
            row_bg_cell_color: [0.80, 0.28, 0.22, 0.65],
            row_bg_rows: 6,
            row_bg_highlight_row: 2,
            row_bg_highlight_col: 1,

            sizing_flags: TableFlags::BORDERS | TableFlags::ROW_BG | TableFlags::RESIZABLE,
            sizing_policy: 2,
            sizing_outer_height: 0.0,
            sizing_show_headers: true,
            sizing_stretch_weights: [1.0, 2.0, 1.0],
            sizing_fixed_widths: [80.0, 140.0, 100.0],

            sortable_items: DEFAULT_SORTABLE_ITEMS.to_vec(),
            sortable_selected_ids: Vec::new(),
            sortable_multi: true,
            sortable_tristate: true,
            sortable_favorites_only: false,
            sortable_filter: String::new(),
            sortable_sort_count: 0,

            frozen_cols: 1,
            frozen_rows: 1,
            frozen_row_count: 16,
            frozen_outer_height: 170.0,
            frozen_show_headers: true,

            property_grid: PropertyGridState::new(),
        }
    }

    /// Restores [`Self::sortable_items`] back to [`DEFAULT_SORTABLE_ITEMS`] order.
    pub fn reset_sortable_items(&mut self) {
        self.sortable_items.clear();
        self.sortable_items.extend_from_slice(&DEFAULT_SORTABLE_ITEMS);
        self.sortable_selected_ids.clear();
    }

    /// Applies one or more [`TableColumnSortSpec`] entries to [`Self::sortable_items`].
    ///
    /// Falls back to ascending `id` ordering when all specs tie or specify
    /// [`SortDirection::None`], matching Dear ImGui's `CompareWithSortSpecs`.
    pub fn sort_sortable_items(&mut self, specs: &[TableColumnSortSpec]) {
        self.sortable_items
            .sort_by(|a, b| compare_with_sort_specs(a, b, specs));
        self.sortable_sort_count = self.sortable_sort_count.wrapping_add(1);
    }

    /// Returns whether `id` is currently selected in the sortable demo table.
    #[inline]
    pub fn is_sortable_selected(&self, id: i32) -> bool {
        self.sortable_selected_ids.contains(&id)
    }

    /// Toggles selection membership for `id`.
    ///
    /// When `multi` is `false`, clears any prior selection and selects only `id`
    /// unless it was already the sole selected item.
    pub fn toggle_sortable_selection(&mut self, id: i32, multi: bool) {
        if let Some(pos) = self.sortable_selected_ids.iter().position(|&v| v == id) {
            if multi || self.sortable_selected_ids.len() == 1 {
                self.sortable_selected_ids.remove(pos);
            } else {
                self.sortable_selected_ids.clear();
                self.sortable_selected_ids.push(id);
            }
        } else {
            if !multi {
                self.sortable_selected_ids.clear();
            }
            self.sortable_selected_ids.push(id);
        }
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn color_f32_to_u32(c: [f32; 4]) -> u32 {
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    im_col32(to_u8(c[0]), to_u8(c[1]), to_u8(c[2]), to_u8(c[3]))
}

#[inline]
fn contains_ascii_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

fn compare_with_sort_specs(
    a: &SortableDemoItem,
    b: &SortableDemoItem,
    specs: &[TableColumnSortSpec],
) -> Ordering {
    for spec in specs {
        if spec.sort_direction == SortDirection::None {
            continue;
        }
        let ord = match spec.column_user_id.raw() {
            1 => a.id.cmp(&b.id),
            2 => a.name.cmp(b.name),
            4 => a.quantity.cmp(&b.quantity),
            5 => a.weight.total_cmp(&b.weight),
            _ => match spec.column_index {
                0 => a.id.cmp(&b.id),
                1 => a.name.cmp(b.name),
                3 => a.quantity.cmp(&b.quantity),
                4 => a.weight.total_cmp(&b.weight),
                _ => Ordering::Equal,
            },
        };
        if ord != Ordering::Equal {
            return match spec.sort_direction {
                SortDirection::Ascending => ord,
                SortDirection::Descending => ord.reverse(),
                SortDirection::None => ord,
            };
        }
    }
    a.id.cmp(&b.id)
}

fn sizing_policy_flag(idx: i32) -> TableFlags {
    match idx {
        0 => TableFlags::SIZING_FIXED_FIT,
        1 => TableFlags::SIZING_FIXED_SAME,
        2 => TableFlags::SIZING_STRETCH_PROP,
        _ => TableFlags::SIZING_STRETCH_SAME,
    }
}

fn format_sort_direction(dir: SortDirection) -> &'static str {
    match dir {
        SortDirection::None => "None",
        SortDirection::Ascending => "Asc",
        SortDirection::Descending => "Desc",
    }
}

fn property_label(ctx: &mut Context, label: &str, tip: Option<&str>) {
    align_text_to_frame_padding(ctx);
    text(ctx, label);
    if let Some(desc) = tip {
        ctx.same_line();
        help_marker(ctx, desc);
    }
}

// ---------------------------------------------------------------------------
// 1. Basic tables demo
// ---------------------------------------------------------------------------

/// Port of Dear ImGui's **"Tables/Basic"** demo section.
///
/// Demonstrates:
/// - Minimal 3-column table using `table_next_row` + `table_set_column_index`
/// - Flowing cell submission using `table_next_column`
/// - Optional headers row, alternating `ROW_BG`, and selectable rows
pub fn show_tables_basic_demo(ctx: &mut Context, state: &mut TablesDemoState) {
    separator_text(ctx, "Basic");
    checkbox(ctx, "Use Headers##Basic", &mut state.basic_use_headers);
    ctx.same_line();
    checkbox(ctx, "Row BG##Basic", &mut state.basic_alt_row_bg);
    ctx.same_line();
    help_marker(
        ctx,
        "Using TableNextRow() + TableSetColumnIndex() vs TableNextColumn() flow.",
    );
    ctx.set_next_item_width(180.0);
    slider_int(ctx, "Rows##Basic", &mut state.basic_rows, 1, 12);

    let flags = if state.basic_alt_row_bg {
        TableFlags::ROW_BG
    } else {
        TableFlags::NONE
    };

    if begin_table_ex(ctx, "##TableBasicIndexed", 3, flags, Vec2::ZERO, 0.0) {
        if state.basic_use_headers {
            table_setup_column(ctx, "One");
            table_setup_column(ctx, "Two");
            table_setup_column(ctx, "Three");
            table_headers_row(ctx);
        }
        for row in 0..state.basic_rows {
            table_next_row(ctx);
            for col in 0..3 {
                if table_set_column_index(ctx, col) {
                    let mut buf = StackFmt::<32>::new();
                    let _ = write!(&mut buf, "Row {row} Column {col}");
                    text(ctx, buf.as_str());
                }
            }
        }
        end_table(ctx);
    }

    ctx.spacing();
    text_disabled(ctx, "Using TableNextColumn() with selectable rows:");

    let flow_flags = flags | TableFlags::BORDERS_INNER_H;
    if begin_table_ex(ctx, "##TableBasicFlow", 3, flow_flags, Vec2::ZERO, 0.0) {
        table_setup_column(ctx, "Index");
        table_setup_column(ctx, "Description");
        table_setup_column(ctx, "Tag");
        if state.basic_use_headers {
            table_headers_row(ctx);
        }
        for row in 0..state.basic_rows {
            ctx.push_id_int(row);
            table_next_column(ctx);
            let mut idx_buf = StackFmt::<16>::new();
            let _ = write!(&mut idx_buf, "#{row:02}");
            let is_sel = state.basic_selected_row == Some(row);
            if selectable(ctx, idx_buf.as_str(), is_sel) {
                state.basic_selected_row = if is_sel { None } else { Some(row) };
            }
            table_next_column(ctx);
            let mut desc_buf = StackFmt::<48>::new();
            let _ = write!(&mut desc_buf, "Hello from row {row}");
            text(ctx, desc_buf.as_str());
            table_next_column(ctx);
            let tag = match row % 3 {
                0 => "alpha",
                1 => "beta",
                _ => "gamma",
            };
            text_disabled(ctx, tag);
            ctx.pop_id();
        }
        end_table(ctx);
    }
}

// ---------------------------------------------------------------------------
// 2. Borders, background & visual flags demo
// ---------------------------------------------------------------------------

/// Port of Dear ImGui's **"Tables/Borders, background"** demo section.
///
/// Exposes interactive checkboxes for all border, row-background, resize,
/// reorder, and hide flags, a cell content switcher (text vs. fill buttons),
/// and live `StyleVar::CellPadding` sliders.
pub fn show_tables_borders_demo(ctx: &mut Context, state: &mut TablesDemoState) {
    separator_text(ctx, "Borders, background");
    checkbox(ctx, "Display headers##Borders", &mut state.borders_display_headers);
    ctx.same_line();
    help_marker(ctx, "Toggle TableFlags combinations matching ImGui::ShowDemoWindow.");

    let mut raw_flags = state.borders_flags.bits();
    if begin_table(ctx, "##BordersFlagsGrid", 3) {
        table_next_column(ctx);
        checkbox_flags(ctx, "ROW_BG", &mut raw_flags, TableFlags::ROW_BG.bits());
        checkbox_flags(ctx, "RESIZABLE", &mut raw_flags, TableFlags::RESIZABLE.bits());
        checkbox_flags(ctx, "REORDERABLE", &mut raw_flags, TableFlags::REORDERABLE.bits());
        checkbox_flags(ctx, "HIDEABLE", &mut raw_flags, TableFlags::HIDEABLE.bits());

        table_next_column(ctx);
        checkbox_flags(ctx, "BORDERS_INNER_H", &mut raw_flags, TableFlags::BORDERS_INNER_H.bits());
        checkbox_flags(ctx, "BORDERS_OUTER_H", &mut raw_flags, TableFlags::BORDERS_OUTER_H.bits());
        checkbox_flags(ctx, "BORDERS_INNER_V", &mut raw_flags, TableFlags::BORDERS_INNER_V.bits());
        checkbox_flags(ctx, "BORDERS_OUTER_V", &mut raw_flags, TableFlags::BORDERS_OUTER_V.bits());

        table_next_column(ctx);
        checkbox_flags(ctx, "BORDERS_H", &mut raw_flags, TableFlags::BORDERS_H.bits());
        checkbox_flags(ctx, "BORDERS_V", &mut raw_flags, TableFlags::BORDERS_V.bits());
        checkbox_flags(ctx, "BORDERS_INNER", &mut raw_flags, TableFlags::BORDERS_INNER.bits());
        checkbox_flags(ctx, "BORDERS_OUTER", &mut raw_flags, TableFlags::BORDERS_OUTER.bits());
        end_table(ctx);
    }
    checkbox_flags(ctx, "BORDERS (All)", &mut raw_flags, TableFlags::BORDERS.bits());
    ctx.same_line();
    checkbox_flags(
        ctx,
        "NO_BORDERS_IN_BODY",
        &mut raw_flags,
        TableFlags::NO_BORDERS_IN_BODY.bits(),
    );
    ctx.same_line();
    checkbox_flags(
        ctx,
        "NO_BORDERS_IN_BODY_UNTIL_RESIZE",
        &mut raw_flags,
        TableFlags::NO_BORDERS_IN_BODY_UNTIL_RESIZE.bits(),
    );
    state.borders_flags = TableFlags::from_bits_retain(raw_flags);

    const CONTENT_MODES: [&str; 2] = ["Text", "Fill Button"];
    let preview = CONTENT_MODES[(state.borders_contents_type.clamp(0, 1)) as usize];
    ctx.set_next_item_width(140.0);
    if begin_combo(ctx, "Contents##Borders", preview) {
        for (i, label) in CONTENT_MODES.iter().enumerate() {
            if selectable(ctx, label, state.borders_contents_type == i as i32) {
                state.borders_contents_type = i as i32;
                ctx.close_current_popup();
            }
        }
        end_combo(ctx);
    }
    ctx.same_line();
    ctx.set_next_item_width(140.0);
    drag_float2(ctx, "CellPadding##Borders", &mut state.borders_cell_padding, 0.25, 0.0, 20.0);

    let pad = Vec2::new(
        state.borders_cell_padding[0].max(0.0),
        state.borders_cell_padding[1].max(0.0),
    );
    ctx.push_style_var_vec2(StyleVar::CellPadding, pad);
    if begin_table_ex(
        ctx,
        "##TableBordersPreview",
        3,
        state.borders_flags,
        Vec2::ZERO,
        0.0,
    ) {
        if state.borders_display_headers {
            table_setup_column(ctx, "One");
            table_setup_column(ctx, "Two");
            table_setup_column(ctx, "Three");
            table_headers_row(ctx);
        }
        for row in 0..state.borders_row_count {
            table_next_row(ctx);
            for col in 0..3 {
                if table_set_column_index(ctx, col) {
                    let mut buf = StackFmt::<32>::new();
                    let _ = write!(&mut buf, "Hello {col},{row}");
                    if state.borders_contents_type == 1 {
                        let _ = button_ex(ctx, buf.as_str(), Vec2::new(-1.0, 0.0));
                    } else {
                        text(ctx, buf.as_str());
                    }
                }
            }
        }
        end_table(ctx);
    }
    ctx.pop_style_var(1);
}

// ---------------------------------------------------------------------------
// 3. Explicit row & cell background coloring demo
// ---------------------------------------------------------------------------

/// Port of Dear ImGui's **"Tables/Row background"** demo section.
///
/// Compares automatic [`TableFlags::ROW_BG`] striping against explicit
/// [`table_set_bg_color`] calls targeting [`TableBgTarget::RowBg0`],
/// [`TableBgTarget::RowBg1`], and [`TableBgTarget::CellBg`].
pub fn show_tables_row_bg_demo(ctx: &mut Context, state: &mut TablesDemoState) {
    separator_text(ctx, "Row background");
    radio_button_int(ctx, "None##RowBgMode", &mut state.row_bg_mode, 0);
    ctx.same_line();
    radio_button_int(ctx, "Auto ROW_BG##RowBgMode", &mut state.row_bg_mode, 1);
    ctx.same_line();
    radio_button_int(ctx, "Manual##RowBgMode", &mut state.row_bg_mode, 2);

    if state.row_bg_mode == 2 {
        text_disabled(ctx, "Manual target:");
        ctx.same_line();
        radio_button_int(ctx, "RowBg0##RowBgTarget", &mut state.row_bg_target, 0);
        ctx.same_line();
        radio_button_int(ctx, "RowBg1##RowBgTarget", &mut state.row_bg_target, 1);
        ctx.same_line();
        radio_button_int(ctx, "CellBg##RowBgTarget", &mut state.row_bg_target, 2);
    }

    ctx.set_next_item_width(180.0);
    color_edit4(ctx, "Even Row##RowBg", &mut state.row_bg_even_color);
    ctx.set_next_item_width(180.0);
    color_edit4(ctx, "Odd Row##RowBg", &mut state.row_bg_odd_color);
    ctx.set_next_item_width(180.0);
    color_edit4(ctx, "Cell Accent##RowBg", &mut state.row_bg_cell_color);

    ctx.set_next_item_width(120.0);
    slider_int(ctx, "Rows##RowBg", &mut state.row_bg_rows, 2, 12);
    ctx.same_line();
    ctx.set_next_item_width(110.0);
    slider_int(
        ctx,
        "HL Row##RowBg",
        &mut state.row_bg_highlight_row,
        0,
        (state.row_bg_rows - 1).max(0),
    );
    ctx.same_line();
    ctx.set_next_item_width(110.0);
    slider_int(ctx, "HL Col##RowBg", &mut state.row_bg_highlight_col, 0, 2);

    let mut flags = TableFlags::BORDERS | TableFlags::RESIZABLE;
    if state.row_bg_mode == 1 {
        flags |= TableFlags::ROW_BG;
    }

    let even_u32 = color_f32_to_u32(state.row_bg_even_color);
    let odd_u32 = color_f32_to_u32(state.row_bg_odd_color);
    let cell_u32 = color_f32_to_u32(state.row_bg_cell_color);

    if begin_table_ex(ctx, "##TableRowBgDemo", 3, flags, Vec2::ZERO, 0.0) {
        table_setup_column(ctx, "Name");
        table_setup_column(ctx, "Category");
        table_setup_column(ctx, "Status");
        table_headers_row(ctx);

        for row in 0..state.row_bg_rows {
            table_next_row(ctx);
            if state.row_bg_mode == 2 {
                let row_col = if (row & 1) == 0 { even_u32 } else { odd_u32 };
                match state.row_bg_target {
                    0 => table_set_bg_color(ctx, TableBgTarget::RowBg0, row_col, -1),
                    1 => table_set_bg_color(ctx, TableBgTarget::RowBg1, row_col, -1),
                    _ => {}
                }
            }
            for col in 0..3 {
                if table_set_column_index(ctx, col) {
                    let is_hl = row == state.row_bg_highlight_row && col == state.row_bg_highlight_col;
                    if is_hl && (state.row_bg_mode != 2 || state.row_bg_target == 2) {
                        table_set_bg_color(ctx, TableBgTarget::CellBg, cell_u32, col);
                    }
                    let mut buf = StackFmt::<48>::new();
                    match col {
                        0 => {
                            let _ = write!(&mut buf, "Item {row}");
                        }
                        1 => {
                            let _ = write!(&mut buf, "{}", if row % 2 == 0 { "Primary" } else { "Secondary" });
                        }
                        _ => {
                            let _ = write!(&mut buf, "{}", if is_hl { "Highlighted" } else { "Normal" });
                        }
                    }
                    text(ctx, buf.as_str());
                }
            }
        }
        end_table(ctx);
    }
}

// ---------------------------------------------------------------------------
// 4. Column sizing policies demo
// ---------------------------------------------------------------------------

/// Port of Dear ImGui's **"Tables/Sizing policies"** demo section.
///
/// Covers `SIZING_FIXED_FIT`, `SIZING_FIXED_SAME`, `SIZING_STRETCH_PROP`,
/// `SIZING_STRETCH_SAME`, plus a mixed fixed/stretch column layout table.
pub fn show_tables_sizing_demo(ctx: &mut Context, state: &mut TablesDemoState) {
    separator_text(ctx, "Sizing policies");
    checkbox(ctx, "Show headers##Sizing", &mut state.sizing_show_headers);
    ctx.same_line();
    help_marker(
        ctx,
        "TableFlags sizing policies determine how initial column widths are distributed.",
    );

    const POLICIES: [&str; 4] = [
        "SizingFixedFit",
        "SizingFixedSame",
        "SizingStretchProp",
        "SizingStretchSame",
    ];
    let preview = POLICIES[(state.sizing_policy.clamp(0, 3)) as usize];
    ctx.set_next_item_width(180.0);
    if begin_combo(ctx, "Policy##Sizing", preview) {
        for (i, name) in POLICIES.iter().enumerate() {
            if selectable(ctx, name, state.sizing_policy == i as i32) {
                state.sizing_policy = i as i32;
                ctx.close_current_popup();
            }
        }
        end_combo(ctx);
    }

    ctx.set_next_item_width(140.0);
    slider_float(ctx, "Outer Height##Sizing", &mut state.sizing_outer_height, 0.0, 220.0);

    let policy_flag = sizing_policy_flag(state.sizing_policy);
    let active_flags = (state.sizing_flags & !TableFlags::SIZING_MASK) | policy_flag;

    let outer = Vec2::new(0.0, state.sizing_outer_height);
    if begin_table_ex(ctx, "##TableSizingPolicy", 3, active_flags, outer, 0.0) {
        let col_vals = if state.sizing_policy == 2 {
            state.sizing_stretch_weights
        } else if state.sizing_policy == 0 {
            state.sizing_fixed_widths
        } else {
            [0.0; 3]
        };
        table_setup_column_ex(ctx, "Alpha", TableColumnFlags::NONE, col_vals[0], Id(101));
        table_setup_column_ex(ctx, "Beta", TableColumnFlags::NONE, col_vals[1], Id(102));
        table_setup_column_ex(ctx, "Gamma", TableColumnFlags::NONE, col_vals[2], Id(103));
        if state.sizing_show_headers {
            table_headers_row(ctx);
        }
        for row in 0..3 {
            table_next_row(ctx);
            for col in 0..3 {
                if table_set_column_index(ctx, col) {
                    let mut buf = StackFmt::<48>::new();
                    match (col, row) {
                        (0, 0) => {
                            let _ = write!(&mut buf, "Short");
                        }
                        (1, 1) => {
                            let _ = write!(&mut buf, "Medium content text");
                        }
                        (2, 2) => {
                            let _ = write!(&mut buf, "Row {row} Col {col}");
                        }
                        _ => {
                            let _ = write!(&mut buf, "Cell {col},{row}");
                        }
                    }
                    text(ctx, buf.as_str());
                }
            }
        }
        end_table(ctx);
    }

    ctx.spacing();
    text_disabled(ctx, "Stretch weights / fixed widths:");
    ctx.set_next_item_width(90.0);
    drag_float(ctx, "W0##Sizing", &mut state.sizing_stretch_weights[0], 0.1, 0.2, 8.0);
    ctx.same_line();
    ctx.set_next_item_width(90.0);
    drag_float(ctx, "W1##Sizing", &mut state.sizing_stretch_weights[1], 0.1, 0.2, 8.0);
    ctx.same_line();
    ctx.set_next_item_width(90.0);
    drag_float(ctx, "W2##Sizing", &mut state.sizing_stretch_weights[2], 0.1, 0.2, 8.0);

    ctx.set_next_item_width(90.0);
    drag_float(ctx, "F0##Sizing", &mut state.sizing_fixed_widths[0], 1.0, 32.0, 260.0);
    ctx.same_line();
    ctx.set_next_item_width(90.0);
    drag_float(ctx, "F1##Sizing", &mut state.sizing_fixed_widths[1], 1.0, 32.0, 260.0);
    ctx.same_line();
    ctx.set_next_item_width(90.0);
    drag_float(ctx, "F2##Sizing", &mut state.sizing_fixed_widths[2], 1.0, 32.0, 260.0);

    ctx.spacing();
    text_disabled(ctx, "Mixed Fixed + Stretch columns:");
    let mixed_flags = TableFlags::BORDERS | TableFlags::ROW_BG | TableFlags::RESIZABLE;
    if begin_table_ex(ctx, "##TableSizingMixed", 4, mixed_flags, Vec2::ZERO, 0.0) {
        table_setup_column_ex(ctx, "ID", TableColumnFlags::WIDTH_FIXED, 56.0, Id(201));
        table_setup_column_ex(ctx, "Fixed", TableColumnFlags::WIDTH_FIXED, 100.0, Id(202));
        table_setup_column_ex(ctx, "Stretch A", TableColumnFlags::WIDTH_STRETCH, 1.0, Id(203));
        table_setup_column_ex(ctx, "Stretch B", TableColumnFlags::WIDTH_STRETCH, 2.0, Id(204));
        table_headers_row(ctx);
        for row in 0..3 {
            table_next_row(ctx);
            table_next_column(ctx);
            let mut id_buf = StackFmt::<16>::new();
            let _ = write!(&mut id_buf, "{row}");
            text(ctx, id_buf.as_str());
            table_next_column(ctx);
            text(ctx, "100px");
            table_next_column(ctx);
            text(ctx, "weight 1");
            table_next_column(ctx);
            text(ctx, "weight 2");
        }
        end_table(ctx);
    }
}

// ---------------------------------------------------------------------------
// 5. Sortable & filterable table demo
// ---------------------------------------------------------------------------

/// Port of Dear ImGui's **"Tables/Sorting"** demo section.
///
/// Supports click-to-sort, Shift-click multi-column sorting (`SORT_MULTI`),
/// tristate clearing (`SORT_TRISTATE`), case-insensitive name filtering,
/// favorites filtering, selectable rows, and inline quantity increment actions.
pub fn show_tables_sortable_demo(ctx: &mut Context, state: &mut TablesDemoState) {
    separator_text(ctx, "Sorting");
    checkbox(ctx, "Multi-sort (Shift+Click)", &mut state.sortable_multi);
    ctx.same_line();
    checkbox(ctx, "Tristate", &mut state.sortable_tristate);
    ctx.same_line();
    checkbox(ctx, "Favorites only", &mut state.sortable_favorites_only);
    ctx.same_line();
    if small_button(ctx, "Reset Order") {
        state.reset_sortable_items();
    }

    ctx.set_next_item_width(220.0);
    input_text_hint(
        ctx,
        "Filter##Sortable",
        "Filter items by name...",
        &mut state.sortable_filter,
        64,
    );
    ctx.same_line();
    help_marker(
        ctx,
        "Click column headers to sort. Hold Shift with Multi-sort enabled for secondary keys.",
    );

    let mut flags = TableFlags::BORDERS
        | TableFlags::ROW_BG
        | TableFlags::RESIZABLE
        | TableFlags::SORTABLE
        | TableFlags::REORDERABLE
        | TableFlags::HIDEABLE;
    if state.sortable_multi {
        flags |= TableFlags::SORT_MULTI;
    }
    if state.sortable_tristate {
        flags |= TableFlags::SORT_TRISTATE;
    }

    let mut pending_specs = [TableColumnSortSpec::default(); MAX_SORT_SPECS];
    let mut pending_len = 0_usize;
    let mut active_specs = [TableColumnSortSpec::default(); MAX_SORT_SPECS];
    let mut active_len = 0_usize;

    if begin_table_ex(ctx, "##TableSortable", 5, flags, Vec2::ZERO, 0.0) {
        table_setup_scroll_freeze(ctx, 0, 1);
        table_setup_column_ex(
            ctx,
            "ID",
            TableColumnFlags::WIDTH_FIXED | TableColumnFlags::DEFAULT_SORT,
            52.0,
            Id(1),
        );
        table_setup_column_ex(
            ctx,
            "Name",
            TableColumnFlags::WIDTH_STRETCH,
            1.0,
            Id(2),
        );
        table_setup_column_ex(
            ctx,
            "Action",
            TableColumnFlags::WIDTH_FIXED | TableColumnFlags::NO_SORT,
            72.0,
            Id(3),
        );
        table_setup_column_ex(
            ctx,
            "Quantity",
            TableColumnFlags::WIDTH_FIXED | TableColumnFlags::PREFER_SORT_DESCENDING,
            82.0,
            Id(4),
        );
        table_setup_column_ex(
            ctx,
            "Weight",
            TableColumnFlags::WIDTH_FIXED,
            72.0,
            Id(5),
        );
        table_headers_row(ctx);

        if let Some(specs) = table_get_sort_specs(ctx) {
            for s in specs.specs.iter().take(MAX_SORT_SPECS) {
                active_specs[active_len] = *s;
                active_len += 1;
            }
            if specs.specs_dirty {
                for s in specs.specs.iter().take(MAX_SORT_SPECS) {
                    pending_specs[pending_len] = *s;
                    pending_len += 1;
                }
                specs.specs_dirty = false;
            }
        }
        if pending_len > 0 {
            state.sort_sortable_items(&pending_specs[..pending_len]);
        }

        let shift_held = ctx.io.key_shift;
        let mut clicked_id: Option<i32> = None;

        for item in &mut state.sortable_items {
            if state.sortable_favorites_only && !item.favorite {
                continue;
            }
            if !state.sortable_filter.is_empty()
                && !contains_ascii_ci(item.name, &state.sortable_filter)
            {
                continue;
            }
            ctx.push_id_int(item.id);
            table_next_row(ctx);

            if table_next_column(ctx) {
                let mut id_buf = StackFmt::<16>::new();
                let _ = write!(&mut id_buf, "{:02}", item.id);
                let is_sel = state.sortable_selected_ids.contains(&item.id);
                if selectable_ex(ctx, id_buf.as_str(), is_sel, Vec2::ZERO) {
                    clicked_id = Some(item.id);
                }
            }
            if table_next_column(ctx) {
                if item.favorite {
                    let check_col = ctx.get_color_u32(Col::CheckMark);
                    text_colored(ctx, check_col, "*");
                    ctx.same_line_ex(0.0, 4.0);
                }
                let is_sel = state.sortable_selected_ids.contains(&item.id);
                if selectable(ctx, item.name, is_sel) {
                    clicked_id = Some(item.id);
                }
            }
            if table_next_column(ctx) {
                if small_button(ctx, "+1") {
                    item.quantity += 1;
                }
                ctx.same_line_ex(0.0, 4.0);
                if small_button(ctx, if item.favorite { "Un*" } else { "*" }) {
                    item.favorite = !item.favorite;
                }
            }
            if table_next_column(ctx) {
                let mut qty_buf = StackFmt::<16>::new();
                let _ = write!(&mut qty_buf, "{}", item.quantity);
                text(ctx, qty_buf.as_str());
            }
            if table_next_column(ctx) {
                let mut w_buf = StackFmt::<24>::new();
                let _ = write!(&mut w_buf, "{:.2} kg", item.weight);
                text(ctx, w_buf.as_str());
            }
            ctx.pop_id();
        }
        if let Some(id) = clicked_id {
            state.toggle_sortable_selection(id, shift_held);
        }
        end_table(ctx);
    }

    let mut summary = StackFmt::<160>::new();
    let _ = write!(&mut summary, "Sort specs: ");
    if active_len == 0 {
        let _ = write!(&mut summary, "(none)");
    } else {
        for (i, s) in active_specs[..active_len].iter().enumerate() {
            if i > 0 {
                let _ = write!(&mut summary, ", ");
            }
            let _ = write!(
                &mut summary,
                "col#{} {}",
                s.column_index,
                format_sort_direction(s.sort_direction)
            );
        }
    }
    let _ = write!(
        &mut summary,
        " | Selected: {} | Sorts: {}",
        state.sortable_selected_ids.len(),
        state.sortable_sort_count
    );
    text_disabled(ctx, summary.as_str());
}

// ---------------------------------------------------------------------------
// 6. Frozen rows & columns demo
// ---------------------------------------------------------------------------

/// Port of Dear ImGui's **"Tables/Scroll freeze"** demo section.
///
/// Hosts a wide, tall table inside a scrollable child region and configures
/// [`table_setup_scroll_freeze`] from caller-editable counters.
pub fn show_tables_frozen_demo(ctx: &mut Context, state: &mut TablesDemoState) {
    separator_text(ctx, "Frozen rows & columns");
    ctx.set_next_item_width(110.0);
    drag_int(ctx, "Frozen Cols", &mut state.frozen_cols, 0.1, 0, 3);
    ctx.same_line();
    ctx.set_next_item_width(110.0);
    drag_int(ctx, "Frozen Rows", &mut state.frozen_rows, 0.1, 0, 3);
    ctx.same_line();
    checkbox(ctx, "Headers##Frozen", &mut state.frozen_show_headers);

    ctx.set_next_item_width(120.0);
    slider_int(ctx, "Row Count##Frozen", &mut state.frozen_row_count, 4, 40);
    ctx.same_line();
    ctx.set_next_item_width(140.0);
    slider_float(ctx, "Height##Frozen", &mut state.frozen_outer_height, 90.0, 280.0);

    let child_size = Vec2::new(0.0, state.frozen_outer_height.max(60.0));
    if ctx.begin_child_ex(
        "##FrozenScrollChild",
        child_size,
        true,
        WindowFlags::HORIZONTAL_SCROLLBAR,
    ) {
        let flags = TableFlags::BORDERS | TableFlags::ROW_BG | TableFlags::SCROLL_X | TableFlags::SCROLL_Y;
        if begin_table_ex(ctx, "##TableFrozen", 6, flags, Vec2::new(660.0, 0.0), 0.0) {
            table_setup_scroll_freeze(ctx, state.frozen_cols, state.frozen_rows);
            table_setup_column_ex(
                ctx,
                "ID",
                TableColumnFlags::WIDTH_FIXED | TableColumnFlags::NO_HIDE,
                70.0,
                Id(301),
            );
            table_setup_column_ex(ctx, "Col A", TableColumnFlags::WIDTH_FIXED, 118.0, Id(302));
            table_setup_column_ex(ctx, "Col B", TableColumnFlags::WIDTH_FIXED, 118.0, Id(303));
            table_setup_column_ex(ctx, "Col C", TableColumnFlags::WIDTH_FIXED, 118.0, Id(304));
            table_setup_column_ex(ctx, "Col D", TableColumnFlags::WIDTH_FIXED, 118.0, Id(305));
            table_setup_column_ex(ctx, "Col E", TableColumnFlags::WIDTH_FIXED, 118.0, Id(306));
            if state.frozen_show_headers {
                table_headers_row(ctx);
            }

            for row in 0..state.frozen_row_count {
                table_next_row_ex(ctx, TableRowFlags::NONE, 0.0);
                for col in 0..6 {
                    if table_set_column_index(ctx, col) {
                        let mut buf = StackFmt::<32>::new();
                        if col == 0 {
                            let _ = write!(&mut buf, "Row {row:02}");
                        } else {
                            let _ = write!(&mut buf, "R{row:02}, C{col}");
                        }
                        text(ctx, buf.as_str());
                    }
                }
            }
            end_table(ctx);
        }
    }
    ctx.end_child();
}

// ---------------------------------------------------------------------------
// 7. Property grid / inspector table demo
// ---------------------------------------------------------------------------

/// Port of Dear ImGui's **"Property Editor"** two-column aligned table pattern.
///
/// Groups aligned label/editor rows inside expandable tree nodes using a fixed
/// label column and a stretching value column.
pub fn show_tables_property_grid_demo(ctx: &mut Context, state: &mut TablesDemoState) {
    separator_text(ctx, "Property grid");
    let flags = TableFlags::BORDERS_OUTER | TableFlags::BORDERS_INNER_H | TableFlags::RESIZABLE | TableFlags::ROW_BG;
    let pg = &mut state.property_grid;

    if begin_table_ex(ctx, "##TablePropertyGrid", 2, flags, Vec2::ZERO, 0.0) {
        table_setup_column_ex(ctx, "Property", TableColumnFlags::WIDTH_FIXED, 150.0, Id(401));
        table_setup_column_ex(ctx, "Value", TableColumnFlags::WIDTH_STRETCH, 1.0, Id(402));
        table_headers_row(ctx);

        // Group: General
        table_next_row(ctx);
        table_set_column_index(ctx, 0);
        let open_general = tree_node_ex(ctx, "General##PropGen", true);
        table_set_column_index(ctx, 1);
        text_disabled(ctx, if pg.enabled { "Active" } else { "Disabled" });
        if open_general {
            table_next_row(ctx);
            table_set_column_index(ctx, 0);
            property_label(ctx, "Enabled", None);
            table_set_column_index(ctx, 1);
            checkbox(ctx, "##PropEnabled", &mut pg.enabled);

            table_next_row(ctx);
            table_set_column_index(ctx, 0);
            property_label(ctx, "Display Name", Some("Editable string property."));
            table_set_column_index(ctx, 1);
            ctx.set_next_item_width(-1.0);
            input_text(ctx, "##PropName", &mut pg.display_name, 64);

            table_next_row(ctx);
            table_set_column_index(ctx, 0);
            property_label(ctx, "Mode", None);
            table_set_column_index(ctx, 1);
            let preview = PROPERTY_MODES[pg.mode.min(PROPERTY_MODES.len() - 1)];
            ctx.set_next_item_width(-1.0);
            if begin_combo(ctx, "##PropMode", preview) {
                for (i, m) in PROPERTY_MODES.iter().enumerate() {
                    if selectable(ctx, m, pg.mode == i) {
                        pg.mode = i;
                        ctx.close_current_popup();
                    }
                }
                end_combo(ctx);
            }
            tree_pop(ctx);
        }

        // Group: Transform
        table_next_row(ctx);
        table_set_column_index(ctx, 0);
        let open_transform = tree_node_ex(ctx, "Transform##PropXform", true);
        table_set_column_index(ctx, 1);
        text_disabled(ctx, "Numeric controls");
        if open_transform {
            table_next_row(ctx);
            table_set_column_index(ctx, 0);
            property_label(ctx, "Count", None);
            table_set_column_index(ctx, 1);
            ctx.set_next_item_width(-1.0);
            drag_int(ctx, "##PropCount", &mut pg.count, 1.0, 0, 1000);

            table_next_row(ctx);
            table_set_column_index(ctx, 0);
            property_label(ctx, "Scale", None);
            table_set_column_index(ctx, 1);
            ctx.set_next_item_width(-1.0);
            drag_float(ctx, "##PropScale", &mut pg.scale, 0.05, 0.1, 10.0);

            table_next_row(ctx);
            table_set_column_index(ctx, 0);
            property_label(ctx, "Offset", None);
            table_set_column_index(ctx, 1);
            ctx.set_next_item_width(-1.0);
            drag_float2(ctx, "##PropOffset", &mut pg.offset, 0.5, -500.0, 500.0);

            table_next_row(ctx);
            table_set_column_index(ctx, 0);
            property_label(ctx, "Opacity", None);
            table_set_column_index(ctx, 1);
            ctx.set_next_item_width(-1.0);
            slider_float(ctx, "##PropOpacity", &mut pg.opacity, 0.0, 1.0);
            tree_pop(ctx);
        }

        // Group: Rendering
        table_next_row(ctx);
        table_set_column_index(ctx, 0);
        let open_render = tree_node_ex(ctx, "Rendering##PropRender", true);
        table_set_column_index(ctx, 1);
        text_disabled(ctx, "Color & progress");
        if open_render {
            table_next_row(ctx);
            table_set_column_index(ctx, 0);
            property_label(ctx, "Tint RGB", None);
            table_set_column_index(ctx, 1);
            ctx.set_next_item_width(-1.0);
            color_edit3(ctx, "##PropTint", &mut pg.tint_rgb);

            table_next_row(ctx);
            table_set_column_index(ctx, 0);
            property_label(ctx, "Highlight RGBA", None);
            table_set_column_index(ctx, 1);
            ctx.set_next_item_width(-1.0);
            color_edit4(ctx, "##PropHighlight", &mut pg.highlight_rgba);

            table_next_row(ctx);
            table_set_column_index(ctx, 0);
            property_label(ctx, "Progress", None);
            table_set_column_index(ctx, 1);
            let mut pct = StackFmt::<16>::new();
            let _ = write!(&mut pct, "{:.0}%", pg.progress * 100.0);
            progress_bar_ex(ctx, pg.progress, Vec2::new(-1.0, 0.0), Some(pct.as_str()));
            tree_pop(ctx);
        }

        // Group: Metadata
        table_next_row(ctx);
        table_set_column_index(ctx, 0);
        let open_meta = tree_node_ex(ctx, "Metadata##PropMeta", false);
        table_set_column_index(ctx, 1);
        text_disabled(ctx, "Optional notes");
        if open_meta {
            table_next_row(ctx);
            table_set_column_index(ctx, 0);
            property_label(ctx, "Notes", None);
            table_set_column_index(ctx, 1);
            ctx.set_next_item_width(-1.0);
            input_text_hint(ctx, "##PropNotes", "Enter description...", &mut pg.notes, 128);
            tree_pop(ctx);
        }

        end_table(ctx);
    }

    separator(ctx);
    if button(ctx, "Reset Property Grid") {
        state.property_grid = PropertyGridState::new();
    }
}

// ---------------------------------------------------------------------------
// 8. Combined showcase entry point
// ---------------------------------------------------------------------------

/// Renders all seven **Tables & Columns** demo sections inside collapsible
/// headers, matching Dear ImGui's `ShowDemoWindowTables()`.
pub fn show_all_tables_demo(ctx: &mut Context, state: &mut TablesDemoState) {
    text(ctx, "Tables & Columns (1:1 Dear ImGui imgui_demo.cpp port)");
    ctx.same_line();
    help_marker(
        ctx,
        "Demonstrates rimgui::tables layout, borders, row backgrounds, sizing, sorting, scroll freeze, and property grids.",
    );

    if collapsing_header_ex(ctx, "Tables/Basic", true) {
        show_tables_basic_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Tables/Borders, background", false) {
        show_tables_borders_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Tables/Row background", false) {
        show_tables_row_bg_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Tables/Sizing policies", false) {
        show_tables_sizing_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Tables/Sorting", true) {
        show_tables_sortable_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Tables/Scroll freeze", false) {
        show_tables_frozen_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Tables/Property grid", false) {
        show_tables_property_grid_demo(ctx, state);
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Cond, MouseButton};

    fn make_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        ctx
    }

    fn assert_draw_data_valid(ctx: &mut Context) {
        let dd = ctx.render();
        assert!(dd.valid);
        assert!(!dd.commands.is_empty());
        for cmd in dd.commands {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= dd.indices.len());
            for &idx in &dd.indices[cmd.idx_offset as usize..end] {
                assert!((cmd.vtx_offset + idx) < dd.vertices.len() as u32);
            }
        }
    }

    fn run_in_window(ctx: &mut Context, f: impl FnOnce(&mut Context)) {
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(680.0, 620.0), Cond::ALWAYS);
        let open = ctx.begin("TablesDemoTestWin");
        assert!(open);
        f(ctx);
        ctx.end();
        assert_draw_data_valid(ctx);
    }

    #[test]
    fn state_defaults_and_reset_sortable_items() {
        let mut state = TablesDemoState::new();
        assert_eq!(state.sortable_items.len(), DEFAULT_SORTABLE_ITEMS.len());
        state.toggle_sortable_selection(5, false);
        assert!(state.is_sortable_selected(5));
        state.toggle_sortable_selection(2, true);
        assert!(state.is_sortable_selected(5) && state.is_sortable_selected(2));
        state.toggle_sortable_selection(2, false);
        assert!(!state.is_sortable_selected(5) && state.is_sortable_selected(2));
        state.toggle_sortable_selection(2, false);
        assert!(state.sortable_selected_ids.is_empty());

        state.sortable_items.reverse();
        state.sortable_selected_ids.push(10);
        state.reset_sortable_items();
        assert_eq!(state.sortable_items, DEFAULT_SORTABLE_ITEMS);
        assert!(state.sortable_selected_ids.is_empty());
    }

    #[test]
    fn sortable_items_single_multi_and_fallback_ordering() {
        let mut state = TablesDemoState::new();

        // Sort by ID ascending.
        state.sort_sortable_items(&[TableColumnSortSpec {
            column_user_id: Id(1),
            column_index: 0,
            sort_order: 0,
            sort_direction: SortDirection::Ascending,
        }]);
        assert_eq!(state.sortable_items[0].id, 0);
        assert_eq!(state.sortable_items.last().unwrap().id, 15);

        // Sort by Name descending.
        state.sort_sortable_items(&[TableColumnSortSpec {
            column_user_id: Id(2),
            column_index: 1,
            sort_order: 0,
            sort_direction: SortDirection::Descending,
        }]);
        assert_eq!(state.sortable_items[0].name, "Lettuce");
        assert_eq!(state.sortable_items.last().unwrap().name, "Artichoke");

        // Multi-sort: Quantity ascending, then Name descending on ties (qty == 5: Arugula, Avocado, Kale).
        state.sort_sortable_items(&[
            TableColumnSortSpec {
                column_user_id: Id(4),
                column_index: 3,
                sort_order: 0,
                sort_direction: SortDirection::Ascending,
            },
            TableColumnSortSpec {
                column_user_id: Id(2),
                column_index: 1,
                sort_order: 1,
                sort_direction: SortDirection::Descending,
            },
        ]);
        let qty5: Vec<&str> = state
            .sortable_items
            .iter()
            .filter(|i| i.quantity == 5)
            .map(|i| i.name)
            .collect();
        assert_eq!(qty5, vec!["Kale", "Avocado", "Arugula"]);

        // None direction falls back to ascending ID.
        state.sort_sortable_items(&[TableColumnSortSpec {
            column_user_id: Id(2),
            column_index: 1,
            sort_order: 0,
            sort_direction: SortDirection::None,
        }]);
        assert_eq!(state.sortable_items[0].id, 0);
        assert_eq!(state.sortable_sort_count, 4);
    }

    #[test]
    fn basic_and_borders_demos_render_valid_geometry() {
        let mut ctx = make_ctx();
        let mut state = TablesDemoState::new();
        run_in_window(&mut ctx, |c| show_tables_basic_demo(c, &mut state));

        state.borders_contents_type = 1;
        state.borders_display_headers = true;
        run_in_window(&mut ctx, |c| show_tables_borders_demo(c, &mut state));

        state.borders_contents_type = 0;
        state.borders_display_headers = false;
        state.borders_flags = TableFlags::BORDERS_H | TableFlags::NO_BORDERS_IN_BODY;
        run_in_window(&mut ctx, |c| show_tables_borders_demo(c, &mut state));
    }

    #[test]
    fn row_bg_demo_supports_all_modes_and_targets() {
        let mut ctx = make_ctx();
        let mut state = TablesDemoState::new();
        for mode in 0..=2 {
            for target in 0..=2 {
                state.row_bg_mode = mode;
                state.row_bg_target = target;
                run_in_window(&mut ctx, |c| show_tables_row_bg_demo(c, &mut state));
            }
        }
    }

    #[test]
    fn sizing_demo_covers_all_four_policies() {
        let mut ctx = make_ctx();
        let mut state = TablesDemoState::new();
        for policy in 0..=3 {
            state.sizing_policy = policy;
            run_in_window(&mut ctx, |c| show_tables_sizing_demo(c, &mut state));
        }
        assert_eq!(sizing_policy_flag(0), TableFlags::SIZING_FIXED_FIT);
        assert_eq!(sizing_policy_flag(1), TableFlags::SIZING_FIXED_SAME);
        assert_eq!(sizing_policy_flag(2), TableFlags::SIZING_STRETCH_PROP);
        assert_eq!(sizing_policy_flag(3), TableFlags::SIZING_STRETCH_SAME);
    }

    #[test]
    fn sortable_demo_header_click_reorders_items() {
        let mut ctx = make_ctx();
        let mut state = TablesDemoState::new();

        // Frame 1: DEFAULT_SORT on ID sorts items ascending and establishes header rects.
        run_in_window(&mut ctx, |c| show_tables_sortable_demo(c, &mut state));
        assert_eq!(state.sortable_items[0].id, 0);

        let table = ctx
            .tables
            .iter()
            .find(|t| t.columns_count == 5 && t.last_frame_active == ctx.frame_count)
            .expect("Expected 5-column sortable table");
        let name_header_click = Vec2::new(
            (table.columns[1].min_x + table.columns[1].max_x) * 0.5,
            table.inner_rect.min.y + 4.0,
        );

        // Frame 2: click Name header -> Name ascending ("Artichoke", "Arugula", ...).
        ctx.add_mouse_pos_event(name_header_click.x, name_header_click.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        run_in_window(&mut ctx, |c| show_tables_sortable_demo(c, &mut state));
        assert_eq!(state.sortable_items[0].name, "Artichoke");
        assert_eq!(state.sortable_items[1].name, "Arugula");
        assert!(state.sortable_sort_count >= 2);
    }

    #[test]
    fn frozen_and_property_grid_demos_render_cleanly() {
        let mut ctx = make_ctx();
        let mut state = TablesDemoState::new();
        run_in_window(&mut ctx, |c| show_tables_frozen_demo(c, &mut state));
        run_in_window(&mut ctx, |c| show_tables_property_grid_demo(c, &mut state));
    }

    #[test]
    fn all_tables_demo_runs_multiple_frames_with_valid_draw_data() {
        let mut ctx = make_ctx();
        let mut state = TablesDemoState::new();
        for _ in 0..3 {
            run_in_window(&mut ctx, |c| show_all_tables_demo(c, &mut state));
        }
    }
}
