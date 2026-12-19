// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Extended Dear ImGui `ShowMetricsWindow` debugger port (`imgui.cpp`).
//!
//! Provides a zero-external-dependency, zero-`unsafe`, zero-allocation-per-frame
//! diagnostic window modeled after Dear ImGui's Metrics/Debugger:
//! - Frame timing, draw buffer totals, IO capture & cursor status
//! - Interactive Windows tree inspector (flags, pos, size, scroll, content, ID,
//!   begin order, rects, storage depth, focus button)
//! - Tables inspector (flags, sizing, freeze counts, sort specs, per-column rects)
//! - DrawLists inspector (`background`, window lists, `foreground`) with command,
//!   clip-rect, texture ID, vertex/index offsets, bounding box & vertex preview
//! - Popups stack inspector (`open_popup_stack` and `begin_popup_stack`)
//! - Live Focus / Nav / ActiveID / HoveredID / LastItem tracker
//! - Internal stacks & tab bar diagnostics
//! - Wireframe overlay toggles rendered onto [`Context::foreground_draw_list`]

use core::fmt::Write as _;

use crate::context::Context;
use crate::draw::{DrawCmd, DrawList, DrawListFlags};
use crate::internal::{ActiveIdSource, Window};
use crate::tables::{
    SortDirection, Table, TableColumnFlags, TableFlags, begin_table_ex, end_table,
    table_headers_row, table_next_column, table_next_row, table_setup_column_ex,
};
use crate::tabs_menus::{begin_tab_bar, begin_tab_item, end_tab_bar, end_tab_item};
use crate::types::{
    Col, Cond, Id, MouseCursor, Rect, StackFmt, Vec2, WindowFlags, WindowIdx, im_col32,
};
use crate::widgets::{
    bullet_text, checkbox, collapsing_header_ex, separator, small_button, text, text_colored,
    text_disabled, tree_node_ex, tree_pop,
};

/// Maximum recursion depth when walking parent/child window trees to guard
/// against any malformed or cyclic `child_windows` links.
pub const MAX_WINDOW_TREE_DEPTH: usize = 16;

/// Default cap on vertex preview rows shown per selected draw command.
pub const DEFAULT_VERTEX_PREVIEW_COUNT: usize = 16;

/// Default cap on wireframe triangles drawn onto `foreground_draw_list`.
pub const DEFAULT_MAX_WIREFRAME_TRIS: usize = 256;

/// Selector for which window geometry rectangle is rendered by the wireframe overlay.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum WindowRectType {
    /// Clipped outer rectangle (`Window::outer_rect_clipped`).
    #[default]
    OuterRectClipped = 0,
    /// Unclipped window rectangle (`Window::rect()`).
    OuterRect,
    /// Inner rectangle inside title bar and borders (`Window::inner_rect`).
    InnerRect,
    /// Inner clipping rectangle (`Window::inner_clip_rect`).
    InnerClipRect,
    /// Work rectangle (`Window::work_rect`).
    WorkRect,
    /// Content region rectangle (`Window::content_region_rect`).
    ContentRegionRect,
    /// Title bar rectangle (`Window::title_bar_rect()`).
    TitleBarRect,
    /// Menu bar rectangle (`Window::menu_bar_rect()`).
    MenuBarRect,
}

impl WindowRectType {
    /// All rect variants in UI display order.
    pub const ALL: [Self; 8] = [
        Self::OuterRectClipped,
        Self::OuterRect,
        Self::InnerRect,
        Self::InnerClipRect,
        Self::WorkRect,
        Self::ContentRegionRect,
        Self::TitleBarRect,
        Self::MenuBarRect,
    ];

    /// Short human-readable name for buttons and readouts.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::OuterRectClipped => "OuterClip",
            Self::OuterRect => "Outer",
            Self::InnerRect => "Inner",
            Self::InnerClipRect => "InnerClip",
            Self::WorkRect => "Work",
            Self::ContentRegionRect => "Content",
            Self::TitleBarRect => "TitleBar",
            Self::MenuBarRect => "MenuBar",
        }
    }
}

/// Selector for which table geometry rectangle is rendered by the wireframe overlay.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TableRectType {
    /// Outer table bounds (`Table::outer_rect`).
    #[default]
    OuterRect = 0,
    /// Inner table bounds (`Table::inner_rect`).
    InnerRect,
    /// Table work rectangle (`Table::work_rect`).
    WorkRect,
    /// Table inner clip rectangle (`Table::inner_clip_rect`).
    InnerClipRect,
    /// Individual column clip rectangles (`TableColumn::clip_rect`).
    ColumnsClipRect,
}

impl TableRectType {
    /// All rect variants in UI display order.
    pub const ALL: [Self; 5] = [
        Self::OuterRect,
        Self::InnerRect,
        Self::WorkRect,
        Self::InnerClipRect,
        Self::ColumnsClipRect,
    ];

    /// Short human-readable name for buttons and readouts.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::OuterRect => "Outer",
            Self::InnerRect => "Inner",
            Self::WorkRect => "Work",
            Self::InnerClipRect => "InnerClip",
            Self::ColumnsClipRect => "ColClips",
        }
    }
}

/// Persistent configuration state for [`show_metrics_debugger_window`].
///
/// Replaces the `static` locals inside Dear ImGui's `ImGui::ShowMetricsWindow`
/// so the debugger stays pure, re-entrant, and free of global mutable state.
#[derive(Clone, Debug)]
pub struct MetricsDebuggerConfig {
    // Wireframe overlays drawn on `Context::foreground_draw_list`
    pub show_windows_rects: bool,
    pub show_windows_rects_type: WindowRectType,
    pub show_clip_rects: bool,
    pub show_windows_begin_order: bool,
    pub show_tables_rects: bool,
    pub show_tables_rects_type: TableRectType,
    pub show_draw_cmd_bounding_boxes: bool,
    pub show_draw_cmd_clip_rects: bool,
    pub show_hovered_item_rect: bool,
    pub show_mouse_crosshair: bool,
    pub show_popup_rects: bool,
    pub show_mesh_wireframe: bool,

    // Inspector UI controls
    pub show_inactive_windows: bool,
    pub show_child_windows_recursive: bool,
    pub show_window_flags_expanded: bool,
    pub show_all_tables: bool,
    pub show_draw_list_details: bool,
    pub show_vertex_preview: bool,
    pub max_vertex_preview_count: usize,
    pub max_wireframe_tris: usize,

    // Selection highlights for cross-referencing UI and foreground overlays
    pub selected_window_idx: Option<WindowIdx>,
    pub selected_table_idx: Option<usize>,
    /// Index into draw lists: `Some(0)` = background, `1..=draw_lists.len()` = window lists,
    /// `draw_lists.len() + 1` = foreground.
    pub selected_draw_list: Option<usize>,
    pub inspect_draw_cmd_idx: Option<usize>,
}

impl Default for MetricsDebuggerConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl MetricsDebuggerConfig {
    /// Constructs default debugger settings with all wireframe overlays disabled.
    #[inline]
    pub const fn new() -> Self {
        Self {
            show_windows_rects: false,
            show_windows_rects_type: WindowRectType::OuterRectClipped,
            show_clip_rects: false,
            show_windows_begin_order: false,
            show_tables_rects: false,
            show_tables_rects_type: TableRectType::OuterRect,
            show_draw_cmd_bounding_boxes: false,
            show_draw_cmd_clip_rects: false,
            show_hovered_item_rect: false,
            show_mouse_crosshair: false,
            show_popup_rects: false,
            show_mesh_wireframe: false,
            show_inactive_windows: false,
            show_child_windows_recursive: true,
            show_window_flags_expanded: false,
            show_all_tables: true,
            show_draw_list_details: true,
            show_vertex_preview: false,
            max_vertex_preview_count: DEFAULT_VERTEX_PREVIEW_COUNT,
            max_wireframe_tris: DEFAULT_MAX_WIREFRAME_TRIS,
            selected_window_idx: None,
            selected_table_idx: None,
            selected_draw_list: None,
            inspect_draw_cmd_idx: None,
        }
    }

    /// Returns a configuration with every foreground wireframe overlay enabled.
    #[inline]
    pub const fn with_all_overlays() -> Self {
        Self {
            show_windows_rects: true,
            show_clip_rects: true,
            show_windows_begin_order: true,
            show_tables_rects: true,
            show_draw_cmd_bounding_boxes: true,
            show_draw_cmd_clip_rects: true,
            show_hovered_item_rect: true,
            show_mouse_crosshair: true,
            show_popup_rects: true,
            show_mesh_wireframe: true,
            ..Self::new()
        }
    }

    /// Disables all wireframe overlays without altering inspector selection state.
    #[inline]
    pub fn clear_overlays(&mut self) {
        self.show_windows_rects = false;
        self.show_clip_rects = false;
        self.show_windows_begin_order = false;
        self.show_tables_rects = false;
        self.show_draw_cmd_bounding_boxes = false;
        self.show_draw_cmd_clip_rects = false;
        self.show_hovered_item_rect = false;
        self.show_mouse_crosshair = false;
        self.show_popup_rects = false;
        self.show_mesh_wireframe = false;
    }

    /// Returns `true` if any foreground wireframe overlay is enabled.
    #[inline]
    pub const fn any_overlay_enabled(&self) -> bool {
        self.show_windows_rects
            || self.show_clip_rects
            || self.show_windows_begin_order
            || self.show_tables_rects
            || self.show_draw_cmd_bounding_boxes
            || self.show_draw_cmd_clip_rects
            || self.show_hovered_item_rect
            || self.show_mouse_crosshair
            || self.show_popup_rects
            || self.show_mesh_wireframe
    }
}

/// Zero-allocation frame metrics snapshot extracted from [`Context`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MetricsDebuggerSnapshot {
    pub frame_count: i32,
    pub fps: f32,
    pub delta_time: f32,
    pub total_windows: usize,
    pub active_windows: usize,
    pub visible_windows: usize,
    pub root_windows: usize,
    pub child_windows: usize,
    pub popup_windows: usize,
    pub total_tables: usize,
    pub active_tables: usize,
    pub draw_list_count: usize,
    pub total_vertices: usize,
    pub total_indices: usize,
    pub total_commands: usize,
    pub bg_vertices: usize,
    pub fg_vertices: usize,
    pub tab_bar_count: usize,
    pub open_popup_count: usize,
    pub begin_popup_count: usize,
    pub color_stack_len: usize,
    pub style_var_stack_len: usize,
    pub item_flags_stack_len: usize,
    pub group_stack_len: usize,
    pub table_stack_len: usize,
    pub menu_bar_stack_len: usize,
    pub pending_input_events: usize,
}

impl MetricsDebuggerSnapshot {
    /// Captures a complete read-only snapshot from `ctx`.
    pub fn capture(ctx: &Context) -> Self {
        let mut active_windows = 0usize;
        let mut visible_windows = 0usize;
        let mut root_windows = 0usize;
        let mut child_windows = 0usize;
        let mut popup_windows = 0usize;

        for w in &ctx.windows {
            if w.active {
                active_windows += 1;
                if !w.hidden {
                    visible_windows += 1;
                }
            }
            if w.root_window_idx == w.idx {
                root_windows += 1;
            }
            if w.flags.contains(WindowFlags::CHILD_WINDOW) {
                child_windows += 1;
            }
            if w.flags.contains(WindowFlags::POPUP) {
                popup_windows += 1;
            }
        }

        let active_tables = ctx
            .tables
            .iter()
            .filter(|t| t.last_frame_active == ctx.frame_count)
            .count();

        let mut total_vertices = ctx.background_draw_list.vtx_buffer.len()
            + ctx.foreground_draw_list.vtx_buffer.len();
        let mut total_indices = ctx.background_draw_list.idx_buffer.len()
            + ctx.foreground_draw_list.idx_buffer.len();
        let mut total_commands = ctx.background_draw_list.cmd_buffer.len()
            + ctx.foreground_draw_list.cmd_buffer.len();

        for dl in &ctx.draw_lists {
            total_vertices += dl.vtx_buffer.len();
            total_indices += dl.idx_buffer.len();
            total_commands += dl.cmd_buffer.len();
        }

        let fps = if ctx.io.delta_time > 0.0 {
            1.0 / ctx.io.delta_time
        } else {
            0.0
        };

        Self {
            frame_count: ctx.frame_count,
            fps,
            delta_time: ctx.io.delta_time,
            total_windows: ctx.windows.len(),
            active_windows,
            visible_windows,
            root_windows,
            child_windows,
            popup_windows,
            total_tables: ctx.tables.len(),
            active_tables,
            draw_list_count: ctx.draw_lists.len() + 2,
            total_vertices,
            total_indices,
            total_commands,
            bg_vertices: ctx.background_draw_list.vtx_buffer.len(),
            fg_vertices: ctx.foreground_draw_list.vtx_buffer.len(),
            tab_bar_count: ctx.tab_bars.len(),
            open_popup_count: ctx.open_popup_stack.len(),
            begin_popup_count: ctx.begin_popup_stack.len(),
            color_stack_len: ctx.color_stack.len(),
            style_var_stack_len: ctx.style_var_stack.len(),
            item_flags_stack_len: ctx.item_flags_stack.len(),
            group_stack_len: ctx.group_stack.len(),
            table_stack_len: ctx.current_table_stack.len(),
            menu_bar_stack_len: ctx.menu_bar_stack.len(),
            pending_input_events: ctx.input_events_queue.len(),
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-allocation formatting & lookup helpers
// ---------------------------------------------------------------------------

#[inline]
fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    let mut end = s.len().min(max_bytes);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[inline]
fn window_name_for_idx(ctx: &Context, idx: WindowIdx) -> &str {
    if idx.is_valid() {
        ctx.windows
            .get(idx.as_usize())
            .map_or("<invalid>", |w| w.name.as_str())
    } else {
        "<none>"
    }
}

#[inline]
fn active_id_source_name(src: ActiveIdSource) -> &'static str {
    match src {
        ActiveIdSource::None => "None",
        ActiveIdSource::Mouse => "Mouse",
        ActiveIdSource::Keyboard => "Keyboard",
        ActiveIdSource::Nav => "Nav",
    }
}

#[inline]
fn mouse_cursor_name(cursor: MouseCursor) -> &'static str {
    match cursor {
        MouseCursor::None => "None",
        MouseCursor::Arrow => "Arrow",
        MouseCursor::TextInput => "TextInput",
        MouseCursor::ResizeAll => "ResizeAll",
        MouseCursor::ResizeNS => "ResizeNS",
        MouseCursor::ResizeEW => "ResizeEW",
        MouseCursor::ResizeNESW => "ResizeNESW",
        MouseCursor::ResizeNWSE => "ResizeNWSE",
        MouseCursor::Hand => "Hand",
        MouseCursor::NotAllowed => "NotAllowed",
    }
}

#[inline]
fn sort_direction_name(dir: SortDirection) -> &'static str {
    match dir {
        SortDirection::None => "None",
        SortDirection::Ascending => "Asc",
        SortDirection::Descending => "Desc",
    }
}

#[inline]
fn push_flag<const N: usize>(out: &mut StackFmt<N>, first: &mut bool, label: &str) {
    if !*first {
        let _ = out.write_str("|");
    }
    let _ = out.write_str(label);
    *first = false;
}

/// Formats [`WindowFlags`] into a fixed-capacity stack buffer with no heap allocation.
pub fn format_window_flags(flags: WindowFlags, out: &mut StackFmt<256>) {
    out.clear();
    if flags.is_empty() {
        let _ = out.write_str("NONE");
        return;
    }
    let mut first = true;
    const TABLE: &[(WindowFlags, &str)] = &[
        (WindowFlags::NO_TITLE_BAR, "NoTitleBar"),
        (WindowFlags::NO_RESIZE, "NoResize"),
        (WindowFlags::NO_MOVE, "NoMove"),
        (WindowFlags::NO_SCROLLBAR, "NoScrollbar"),
        (WindowFlags::NO_SCROLL_WITH_MOUSE, "NoScrollMouse"),
        (WindowFlags::NO_COLLAPSE, "NoCollapse"),
        (WindowFlags::ALWAYS_AUTO_RESIZE, "AutoResize"),
        (WindowFlags::NO_BACKGROUND, "NoBg"),
        (WindowFlags::NO_SAVED_SETTINGS, "NoSaved"),
        (WindowFlags::NO_MOUSE_INPUTS, "NoMouse"),
        (WindowFlags::MENU_BAR, "MenuBar"),
        (WindowFlags::HORIZONTAL_SCROLLBAR, "HScroll"),
        (WindowFlags::NO_FOCUS_ON_APPEARING, "NoFocusAppear"),
        (WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS, "NoBringFront"),
        (WindowFlags::ALWAYS_VERTICAL_SCROLLBAR, "AlwaysVScroll"),
        (WindowFlags::ALWAYS_HORIZONTAL_SCROLLBAR, "AlwaysHScroll"),
        (WindowFlags::NO_NAV_INPUTS, "NoNavIn"),
        (WindowFlags::NO_NAV_FOCUS, "NoNavFocus"),
        (WindowFlags::UNSAVED_DOCUMENT, "Unsaved"),
        (WindowFlags::CHILD_WINDOW, "Child"),
        (WindowFlags::TOOLTIP, "Tooltip"),
        (WindowFlags::POPUP, "Popup"),
        (WindowFlags::MODAL, "Modal"),
        (WindowFlags::CHILD_MENU, "ChildMenu"),
    ];
    for &(bit, name) in TABLE {
        if flags.contains(bit) {
            push_flag(out, &mut first, name);
        }
    }
    if first {
        let _ = write!(out, "0x{:08X}", flags.bits());
    }
}

/// Formats [`TableFlags`] into a fixed-capacity stack buffer with no heap allocation.
pub fn format_table_flags(flags: TableFlags, out: &mut StackFmt<256>) {
    out.clear();
    if flags.is_empty() {
        let _ = out.write_str("NONE");
        return;
    }
    let mut first = true;
    const TABLE: &[(TableFlags, &str)] = &[
        (TableFlags::RESIZABLE, "Resizable"),
        (TableFlags::REORDERABLE, "Reorderable"),
        (TableFlags::HIDEABLE, "Hideable"),
        (TableFlags::SORTABLE, "Sortable"),
        (TableFlags::NO_SAVED_SETTINGS, "NoSaved"),
        (TableFlags::CONTEXT_MENU_IN_BODY, "CtxMenuBody"),
        (TableFlags::ROW_BG, "RowBg"),
        (TableFlags::BORDERS_INNER_H, "InH"),
        (TableFlags::BORDERS_OUTER_H, "OutH"),
        (TableFlags::BORDERS_INNER_V, "InV"),
        (TableFlags::BORDERS_OUTER_V, "OutV"),
        (TableFlags::NO_BORDERS_IN_BODY, "NoBodyBdr"),
        (TableFlags::NO_BORDERS_IN_BODY_UNTIL_RESIZE, "NoBodyBdrUntilResize"),
        (TableFlags::SCROLL_X, "ScrollX"),
        (TableFlags::SCROLL_Y, "ScrollY"),
        (TableFlags::SORT_MULTI, "SortMulti"),
        (TableFlags::SORT_TRISTATE, "SortTri"),
    ];
    for &(bit, name) in TABLE {
        if flags.contains(bit) {
            push_flag(out, &mut first, name);
        }
    }
    let sizing = flags & TableFlags::SIZING_MASK;
    if sizing == TableFlags::SIZING_FIXED_FIT {
        push_flag(out, &mut first, "FixedFit");
    } else if sizing == TableFlags::SIZING_FIXED_SAME {
        push_flag(out, &mut first, "FixedSame");
    } else if sizing == TableFlags::SIZING_STRETCH_PROP {
        push_flag(out, &mut first, "StretchProp");
    } else if sizing == TableFlags::SIZING_STRETCH_SAME {
        push_flag(out, &mut first, "StretchSame");
    }
    if first {
        let _ = write!(out, "0x{:08X}", flags.bits());
    }
}

/// Formats [`TableColumnFlags`] into a fixed-capacity stack buffer with no heap allocation.
pub fn format_table_column_flags(flags: TableColumnFlags, out: &mut StackFmt<256>) {
    out.clear();
    if flags.is_empty() {
        let _ = out.write_str("NONE");
        return;
    }
    let mut first = true;
    const TABLE: &[(TableColumnFlags, &str)] = &[
        (TableColumnFlags::DISABLED, "Dis"),
        (TableColumnFlags::DEFAULT_HIDE, "DefHide"),
        (TableColumnFlags::DEFAULT_SORT, "DefSort"),
        (TableColumnFlags::WIDTH_STRETCH, "Stretch"),
        (TableColumnFlags::WIDTH_FIXED, "Fixed"),
        (TableColumnFlags::NO_RESIZE, "NoResize"),
        (TableColumnFlags::NO_REORDER, "NoReorder"),
        (TableColumnFlags::NO_HIDE, "NoHide"),
        (TableColumnFlags::NO_CLIP, "NoClip"),
        (TableColumnFlags::NO_SORT, "NoSort"),
        (TableColumnFlags::NO_HEADER_LABEL, "NoHdrLbl"),
        (TableColumnFlags::NO_HEADER_WIDTH, "NoHdrW"),
        (TableColumnFlags::PREFER_SORT_ASCENDING, "PrefAsc"),
        (TableColumnFlags::PREFER_SORT_DESCENDING, "PrefDesc"),
        (TableColumnFlags::IS_ENABLED, "Enabled"),
        (TableColumnFlags::IS_VISIBLE, "Visible"),
        (TableColumnFlags::IS_SORTED, "Sorted"),
        (TableColumnFlags::IS_HOVERED, "Hovered"),
    ];
    for &(bit, name) in TABLE {
        if flags.contains(bit) {
            push_flag(out, &mut first, name);
        }
    }
    if first {
        let _ = write!(out, "0x{:08X}", flags.bits());
    }
}

/// Formats [`DrawListFlags`] into a fixed-capacity stack buffer with no heap allocation.
pub fn format_draw_list_flags(flags: DrawListFlags, out: &mut StackFmt<128>) {
    out.clear();
    if flags.is_empty() {
        let _ = out.write_str("NONE");
        return;
    }
    let mut first = true;
    const TABLE: &[(DrawListFlags, &str)] = &[
        (DrawListFlags::ANTI_ALIASED_LINES, "AALines"),
        (DrawListFlags::ANTI_ALIASED_LINES_USE_TEX, "AALinesTex"),
        (DrawListFlags::ANTI_ALIASED_FILL, "AAFill"),
        (DrawListFlags::ALLOW_VTX_OFFSET, "VtxOffset"),
    ];
    for &(bit, name) in TABLE {
        if flags.contains(bit) {
            push_flag(out, &mut first, name);
        }
    }
    if first {
        let _ = write!(out, "0x{:08X}", flags.bits());
    }
}

/// Returns the rectangle selected by `kind` for `window`.
#[inline]
pub fn window_rect_for_type(window: &Window, kind: WindowRectType) -> Rect {
    match kind {
        WindowRectType::OuterRectClipped => window.outer_rect_clipped,
        WindowRectType::OuterRect => window.rect(),
        WindowRectType::InnerRect => window.inner_rect,
        WindowRectType::InnerClipRect => window.inner_clip_rect,
        WindowRectType::WorkRect => window.work_rect,
        WindowRectType::ContentRegionRect => window.content_region_rect,
        WindowRectType::TitleBarRect => window.title_bar_rect(),
        WindowRectType::MenuBarRect => window.menu_bar_rect(),
    }
}

/// Returns the rectangle selected by `kind` for `table` (returns `outer_rect`
/// for [`TableRectType::ColumnsClipRect`], which is expanded per column by the overlay).
#[inline]
pub fn table_rect_for_type(table: &Table, kind: TableRectType) -> Rect {
    match kind {
        TableRectType::OuterRect | TableRectType::ColumnsClipRect => table.outer_rect,
        TableRectType::InnerRect => table.inner_rect,
        TableRectType::WorkRect => table.work_rect,
        TableRectType::InnerClipRect => table.inner_clip_rect,
    }
}

/// Computes the tight axis-aligned bounding box of the vertices referenced by
/// a single [`DrawCmd`], or `None` if the command emits no valid indices.
pub fn compute_draw_cmd_bounds(draw_list: &DrawList, cmd: &DrawCmd) -> Option<Rect> {
    if cmd.elem_count == 0 {
        return None;
    }
    let idx_start = cmd.idx_offset as usize;
    let idx_end = idx_start.saturating_add(cmd.elem_count as usize);
    if idx_start >= draw_list.idx_buffer.len() {
        return None;
    }
    let clamped_end = idx_end.min(draw_list.idx_buffer.len());
    let base_vtx = cmd.vtx_offset as usize;

    let mut initialized = false;
    let mut bounds = Rect::ZERO;
    for &raw_idx in &draw_list.idx_buffer[idx_start..clamped_end] {
        let Some(vtx) = draw_list.vtx_buffer.get(base_vtx.saturating_add(raw_idx as usize)) else {
            continue;
        };
        let p = Vec2::new(vtx.pos[0], vtx.pos[1]);
        if !initialized {
            bounds = Rect::new(p, p);
            initialized = true;
        } else {
            bounds.add_point(p);
        }
    }
    if initialized { Some(bounds) } else { None }
}

// ---------------------------------------------------------------------------
// Foreground wireframe overlays
// ---------------------------------------------------------------------------

/// Emits all enabled wireframe debugging overlays onto [`Context::foreground_draw_list`].
pub fn emit_metrics_overlays(ctx: &mut Context, config: &MetricsDebuggerConfig) {
    if !config.any_overlay_enabled() {
        return;
    }

    let win_col = im_col32(0, 255, 80, 210);
    let win_selected_col = im_col32(255, 220, 40, 255);
    let child_col = im_col32(80, 200, 120, 190);
    let popup_col = im_col32(255, 140, 0, 230);
    let clip_col = im_col32(255, 0, 255, 210);
    let tbl_col = im_col32(0, 220, 255, 220);
    let cmd_clip_col = im_col32(180, 80, 255, 180);
    let cmd_bbox_col = im_col32(160, 255, 0, 190);
    let item_col = im_col32(255, 255, 0, 220);
    let wire_col = im_col32(255, 255, 255, 90);
    let mouse_col = im_col32(255, 230, 0, 235);
    let badge_bg = im_col32(0, 0, 0, 190);

    // Windows rects, clip rects, popup rects, and begin-order badges
    if config.show_windows_rects
        || config.show_clip_rects
        || config.show_popup_rects
        || config.show_windows_begin_order
    {
        let focus_len = ctx.windows_focus_order.len();
        let mut badge_buf = StackFmt::<16>::new();
        for i in 0..focus_len {
            let widx = ctx.windows_focus_order[i];
            let (active, hidden, is_child, is_popup, begin_order, target_rect, inner_clip, outer) = {
                let w = &ctx.windows[widx.as_usize()];
                (
                    w.active,
                    w.hidden,
                    w.flags.contains(WindowFlags::CHILD_WINDOW),
                    w.flags.contains(WindowFlags::POPUP),
                    w.begin_order_within_context,
                    window_rect_for_type(w, config.show_windows_rects_type),
                    w.inner_clip_rect,
                    w.outer_rect_clipped,
                )
            };
            if !active || hidden {
                continue;
            }
            let is_selected = config.selected_window_idx == Some(widx);
            if config.show_windows_rects && !target_rect.is_empty() {
                let col = if is_selected {
                    win_selected_col
                } else if is_popup {
                    popup_col
                } else if is_child {
                    child_col
                } else {
                    win_col
                };
                ctx.foreground_draw_list
                    .add_rect_ex(target_rect.min, target_rect.max, col, 0.0, crate::types::DrawFlags::NONE, if is_selected { 2.0 } else { 1.0 });
            }
            if config.show_popup_rects && is_popup && !outer.is_empty() {
                ctx.foreground_draw_list
                    .add_rect_ex(outer.min, outer.max, popup_col, 0.0, crate::types::DrawFlags::NONE, 1.5);
            }
            if config.show_clip_rects && !inner_clip.is_empty() {
                ctx.foreground_draw_list
                    .add_rect(inner_clip.min, inner_clip.max, clip_col);
            }
            if config.show_windows_begin_order && !outer.is_empty() {
                badge_buf.clear();
                let _ = write!(&mut badge_buf, "#{begin_order}");
                let pos = outer.min + Vec2::new(2.0, 2.0);
                let sz = ctx.fonts.calc_text_size(badge_buf.as_str());
                ctx.foreground_draw_list.add_rect_filled(
                    pos - Vec2::new(1.0, 1.0),
                    pos + sz + Vec2::new(2.0, 1.0),
                    badge_bg,
                );
                ctx.foreground_draw_list.add_text_with_atlas(
                    &ctx.fonts,
                    pos,
                    win_selected_col,
                    badge_buf.as_str(),
                );
            }
        }
    }

    // Tables rects
    if config.show_tables_rects {
        let tcount = ctx.tables.len();
        for ti in 0..tcount {
            let (last_frame, is_selected, tbl_rect) = {
                let t = &ctx.tables[ti];
                (
                    t.last_frame_active,
                    config.selected_table_idx == Some(ti),
                    table_rect_for_type(t, config.show_tables_rects_type),
                )
            };
            if last_frame != ctx.frame_count {
                continue;
            }
            let col = if is_selected { win_selected_col } else { tbl_col };
            if config.show_tables_rects_type == TableRectType::ColumnsClipRect {
                let col_count = ctx.tables[ti].columns.len();
                for ci in 0..col_count {
                    let clip = ctx.tables[ti].columns[ci].clip_rect;
                    if !clip.is_empty() {
                        ctx.foreground_draw_list
                            .add_rect(clip.min, clip.max, col);
                    }
                }
            } else if !tbl_rect.is_empty() {
                ctx.foreground_draw_list.add_rect(tbl_rect.min, tbl_rect.max, col);
            }
        }
    }

    // DrawCmd clip rects, bounding boxes, and optional triangle wireframe
    if config.show_draw_cmd_clip_rects
        || config.show_draw_cmd_bounding_boxes
        || config.show_mesh_wireframe
    {
        let dl_count = ctx.draw_lists.len();
        let mut tris_drawn = 0usize;
        let max_tris = config.max_wireframe_tris;

        for dl_idx in 0..dl_count {
            let slot_id = dl_idx + 1;
            if let Some(sel_dl) = config.selected_draw_list
                && sel_dl != slot_id
            {
                continue;
            }
            let cmd_count = ctx.draw_lists[dl_idx].cmd_buffer.len();
            for ci in 0..cmd_count {
                if let Some(sel_cmd) = config.inspect_draw_cmd_idx
                    && sel_cmd != ci
                {
                    continue;
                }
                let cmd = ctx.draw_lists[dl_idx].cmd_buffer[ci];
                if cmd.elem_count == 0 {
                    continue;
                }
                if config.show_draw_cmd_clip_rects {
                    let clip = Rect::from_coords(
                        cmd.clip_rect[0],
                        cmd.clip_rect[1],
                        cmd.clip_rect[2],
                        cmd.clip_rect[3],
                    );
                    if !clip.is_empty() {
                        ctx.foreground_draw_list
                            .add_rect(clip.min, clip.max, cmd_clip_col);
                    }
                }
                if config.show_draw_cmd_bounding_boxes
                    && let Some(bbox) = compute_draw_cmd_bounds(&ctx.draw_lists[dl_idx], &cmd)
                {
                    ctx.foreground_draw_list
                        .add_rect(bbox.min, bbox.max, cmd_bbox_col);
                }
                if config.show_mesh_wireframe && tris_drawn < max_tris {
                    let start = cmd.idx_offset as usize;
                    let end = start
                        .saturating_add(cmd.elem_count as usize)
                        .min(ctx.draw_lists[dl_idx].idx_buffer.len());
                    let base = cmd.vtx_offset as usize;
                    let mut k = start;
                    while k + 2 < end && tris_drawn < max_tris {
                        let i0 = base.saturating_add(ctx.draw_lists[dl_idx].idx_buffer[k] as usize);
                        let i1 = base.saturating_add(ctx.draw_lists[dl_idx].idx_buffer[k + 1] as usize);
                        let i2 = base.saturating_add(ctx.draw_lists[dl_idx].idx_buffer[k + 2] as usize);
                        if i0 < ctx.draw_lists[dl_idx].vtx_buffer.len()
                            && i1 < ctx.draw_lists[dl_idx].vtx_buffer.len()
                            && i2 < ctx.draw_lists[dl_idx].vtx_buffer.len()
                        {
                            let v0 = ctx.draw_lists[dl_idx].vtx_buffer[i0].pos;
                            let v1 = ctx.draw_lists[dl_idx].vtx_buffer[i1].pos;
                            let v2 = ctx.draw_lists[dl_idx].vtx_buffer[i2].pos;
                            ctx.foreground_draw_list.add_triangle(
                                Vec2::new(v0[0], v0[1]),
                                Vec2::new(v1[0], v1[1]),
                                Vec2::new(v2[0], v2[1]),
                                wire_col,
                                1.0,
                            );
                            tris_drawn += 1;
                        }
                        k += 3;
                    }
                }
            }
        }
    }

    // Last item rect highlight
    if config.show_hovered_item_rect {
        let r = ctx.last_item_data.rect;
        if !r.is_empty() {
            ctx.foreground_draw_list.add_rect(r.min, r.max, item_col);
        }
    }

    // Mouse crosshair with coordinate label
    if config.show_mouse_crosshair && ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) {
        let p = ctx.io.mouse_pos;
        ctx.foreground_draw_list.add_line(
            Vec2::new(p.x - 12.0, p.y),
            Vec2::new(p.x + 12.0, p.y),
            mouse_col,
            1.0,
        );
        ctx.foreground_draw_list.add_line(
            Vec2::new(p.x, p.y - 12.0),
            Vec2::new(p.x, p.y + 12.0),
            mouse_col,
            1.0,
        );
        let mut pos_buf = StackFmt::<32>::new();
        let _ = write!(&mut pos_buf, "({:.0}, {:.0})", p.x, p.y);
        let text_pos = p + Vec2::new(14.0, -6.0);
        let text_sz = ctx.fonts.calc_text_size(pos_buf.as_str());
        ctx.foreground_draw_list.add_rect_filled(
            text_pos - Vec2::new(2.0, 1.0),
            text_pos + text_sz + Vec2::new(2.0, 1.0),
            badge_bg,
        );
        ctx.foreground_draw_list.add_text_with_atlas(
            &ctx.fonts,
            text_pos,
            mouse_col,
            pos_buf.as_str(),
        );
    }
}

// ---------------------------------------------------------------------------
// Interactive Debugger Window & Sections
// ---------------------------------------------------------------------------

/// Shows the extended Dear ImGui-equivalent Metrics/Debugger window and emits
/// configured wireframe overlays onto [`Context::foreground_draw_list`].
///
/// When `*open` is `false`, returns immediately without modifying `ctx`.
pub fn show_metrics_debugger_window(
    ctx: &mut Context,
    open: &mut bool,
    config: &mut MetricsDebuggerConfig,
) {
    if !*open {
        return;
    }

    ctx.set_next_window_pos(Vec2::new(560.0, 80.0), Cond::FIRST_USE_EVER);
    ctx.set_next_window_size(Vec2::new(440.0, 560.0), Cond::FIRST_USE_EVER);

    let expanded = ctx.begin_ex("RimGui Metrics/Debugger (Extended)", Some(open), WindowFlags::NONE);
    if !expanded {
        ctx.end();
        emit_metrics_overlays(ctx, config);
        return;
    }

    show_overview_section(ctx, config);
    separator(ctx);

    if begin_tab_bar(ctx, "##MetricsDebuggerTabs") {
        if begin_tab_item(ctx, "Windows") {
            show_windows_tree_section(ctx, config);
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "Tables") {
            show_tables_section(ctx, config);
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "DrawLists") {
            show_draw_lists_section(ctx, config);
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "Popups") {
            show_popups_stack_section(ctx);
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "Focus/Nav") {
            show_focus_nav_tracker_section(ctx);
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "Overlays") {
            show_overlay_toggles_section(ctx, config);
            end_tab_item(ctx);
        }
        end_tab_bar(ctx);
    }

    ctx.end();
    emit_metrics_overlays(ctx, config);
}

/// Top summary bar matching the header of Dear ImGui's `ShowMetricsWindow`.
pub fn show_overview_section(ctx: &mut Context, config: &mut MetricsDebuggerConfig) {
    let snap = MetricsDebuggerSnapshot::capture(ctx);
    let mut buf = StackFmt::<160>::new();

    let _ = write!(
        &mut buf,
        "RimGui | Frame: {} | {:.1} FPS ({:.2} ms)",
        snap.frame_count,
        snap.fps,
        snap.delta_time * 1000.0
    );
    text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "Verts: {} | Indices: {} | Cmds: {} | DrawLists: {}",
        snap.total_vertices, snap.total_indices, snap.total_commands, snap.draw_list_count
    );
    text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "Windows: {} ({} active, {} visible, {} child, {} popup) | Tables: {}/{}",
        snap.total_windows,
        snap.active_windows,
        snap.visible_windows,
        snap.child_windows,
        snap.popup_windows,
        snap.active_tables,
        snap.total_tables
    );
    text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "Capture: mouse={} kb={} text={} | Cursor: {}",
        u8::from(ctx.io.want_capture_mouse),
        u8::from(ctx.io.want_capture_keyboard),
        u8::from(ctx.io.want_text_input),
        mouse_cursor_name(ctx.mouse_cursor)
    );
    text_disabled(ctx, buf.as_str());

    // Quick inline wireframe toggles matching ImGui's top debugger checkboxes
    checkbox(ctx, "Win Rects", &mut config.show_windows_rects);
    ctx.same_line();
    checkbox(ctx, "Clip Rects", &mut config.show_clip_rects);
    ctx.same_line();
    checkbox(ctx, "Table Rects", &mut config.show_tables_rects);
    ctx.same_line();
    if small_button(ctx, "Clear") {
        config.clear_overlays();
    }
}

/// Interactive Windows tree & Z-order inspector.
pub fn show_windows_tree_section(ctx: &mut Context, config: &mut MetricsDebuggerConfig) {
    checkbox(ctx, "Show Inactive Windows", &mut config.show_inactive_windows);
    ctx.same_line();
    checkbox(ctx, "Expand Flags", &mut config.show_window_flags_expanded);

    if config.selected_window_idx.is_some() {
        ctx.same_line();
        if small_button(ctx, "Clear Win Sel") {
            config.selected_window_idx = None;
        }
    }

    if collapsing_header_ex(ctx, "Windows Tree (Root -> Child)", true) {
        let count = ctx.windows.len();
        for i in 0..count {
            let (idx, is_root, active) = {
                let w = &ctx.windows[i];
                (w.idx, !w.parent_window_idx.is_valid(), w.active)
            };
            if !is_root {
                continue;
            }
            if !config.show_inactive_windows && !active {
                continue;
            }
            show_window_detail_node(ctx, idx, 0, config);
        }
    }

    if collapsing_header_ex(ctx, "Windows Focus Order (Z-order)", false) {
        let zcount = ctx.windows_focus_order.len();
        let mut buf = StackFmt::<160>::new();
        for z in 0..zcount {
            let widx = ctx.windows_focus_order[z];
            let (active, collapsed, is_nav, is_hovered, pos, size, begin_order) = {
                let w = &ctx.windows[widx.as_usize()];
                (
                    w.active,
                    w.collapsed,
                    ctx.nav_window_idx == widx,
                    ctx.hovered_window_idx == widx,
                    w.pos,
                    w.size,
                    w.begin_order_within_context,
                )
            };
            if !config.show_inactive_windows && !active {
                continue;
            }
            buf.clear();
            let name = truncate_utf8(&ctx.windows[widx.as_usize()].name, 26);
            let _ = write!(
                &mut buf,
                "[z={z} b={begin_order}] {name} ({:.0},{:.0}) {:.0}x{:.0}{}{}{}",
                pos.x,
                pos.y,
                size.x,
                size.y,
                if collapsed { " [C]" } else { "" },
                if is_nav { " [NAV]" } else { "" },
                if is_hovered { " [HOV]" } else { "" }
            );
            if is_nav {
                let col = ctx.get_color_u32(Col::CheckMark);
                text_colored(ctx, col, buf.as_str());
            } else if active {
                text(ctx, buf.as_str());
            } else {
                text_disabled(ctx, buf.as_str());
            }
        }
    }
}

fn show_window_detail_node(
    ctx: &mut Context,
    widx: WindowIdx,
    depth: usize,
    config: &mut MetricsDebuggerConfig,
) {
    if depth >= MAX_WINDOW_TREE_DEPTH || widx.as_usize() >= ctx.windows.len() {
        return;
    }

    let mut header = StackFmt::<160>::new();
    let (
        id,
        flags,
        pos,
        size,
        size_full,
        content_size,
        content_size_ideal,
        scroll,
        scroll_max,
        scrollbar_x,
        scrollbar_y,
        active,
        hidden,
        collapsed,
        appearing,
        skip_items,
        begin_count,
        begin_order_ctx,
        begin_order_parent,
        last_frame_active,
        draw_list_idx,
        id_stack_len,
        storage_len,
        outer_clipped,
        inner_rect,
        inner_clip,
        work_rect,
        content_region,
        parent_idx,
        root_idx,
        child_count,
    ) = {
        let w = &ctx.windows[widx.as_usize()];
        let short_name = truncate_utf8(&w.name, 28);
        let _ = write!(
            &mut header,
            "{short_name} (0x{:08X})##win_{}",
            w.id.raw(),
            widx.as_usize()
        );
        (
            w.id,
            w.flags,
            w.pos,
            w.size,
            w.size_full,
            w.content_size,
            w.content_size_ideal,
            w.scroll,
            w.scroll_max,
            w.scrollbar_x,
            w.scrollbar_y,
            w.active,
            w.hidden,
            w.collapsed,
            w.appearing,
            w.skip_items,
            w.begin_count,
            w.begin_order_within_context,
            w.begin_order_within_parent,
            w.last_frame_active,
            w.draw_list_idx,
            w.id_stack.len(),
            w.state_storage.data.len(),
            w.outer_rect_clipped,
            w.inner_rect,
            w.inner_clip_rect,
            w.work_rect,
            w.content_region_rect,
            w.parent_window_idx,
            w.root_window_idx,
            w.dc.child_windows.len(),
        )
    };

    if tree_node_ex(ctx, header.as_str(), depth == 0 && active) {
        let mut buf = StackFmt::<256>::new();
        let mut flags_buf = StackFmt::<256>::new();
        format_window_flags(flags, &mut flags_buf);

        let is_selected = config.selected_window_idx == Some(widx);
        if small_button(ctx, if is_selected { "Unselect" } else { "Highlight" }) {
            config.selected_window_idx = if is_selected { None } else { Some(widx) };
        }
        ctx.same_line();
        if small_button(ctx, "Focus") {
            ctx.focus_window(widx, true);
        }

        buf.clear();
        let _ = write!(
            &mut buf,
            "ID: 0x{:08X} | Idx: {} | Parent: {} | Root: {} | DL: {}",
            id.raw(),
            widx.as_usize(),
            if parent_idx.is_valid() {
                parent_idx.as_usize() as i64
            } else {
                -1
            },
            root_idx.as_usize(),
            draw_list_idx
        );
        text(ctx, buf.as_str());

        buf.clear();
        let _ = write!(
            &mut buf,
            "Pos: ({:.1}, {:.1}) | Size: ({:.1}, {:.1}) | SizeFull: ({:.1}, {:.1})",
            pos.x, pos.y, size.x, size.y, size_full.x, size_full.y
        );
        text(ctx, buf.as_str());

        buf.clear();
        let _ = write!(
            &mut buf,
            "Content: ({:.1}, {:.1}) | Ideal: ({:.1}, {:.1})",
            content_size.x, content_size.y, content_size_ideal.x, content_size_ideal.y
        );
        text(ctx, buf.as_str());

        buf.clear();
        let _ = write!(
            &mut buf,
            "Scroll: ({:.1}, {:.1}) / ({:.1}, {:.1}) | Bars: X={} Y={}",
            scroll.x,
            scroll.y,
            scroll_max.x,
            scroll_max.y,
            u8::from(scrollbar_x),
            u8::from(scrollbar_y)
        );
        text(ctx, buf.as_str());

        buf.clear();
        let _ = write!(
            &mut buf,
            "Active={} Hidden={} Collapsed={} Appearing={} SkipItems={}",
            u8::from(active),
            u8::from(hidden),
            u8::from(collapsed),
            u8::from(appearing),
            u8::from(skip_items)
        );
        text_disabled(ctx, buf.as_str());

        buf.clear();
        let _ = write!(
            &mut buf,
            "BeginCount={} OrderCtx={} OrderPar={} LastFrame={} IDStack={} Storage={}",
            begin_count,
            begin_order_ctx,
            begin_order_parent,
            last_frame_active,
            id_stack_len,
            storage_len
        );
        text_disabled(ctx, buf.as_str());

        buf.clear();
        let _ = write!(&mut buf, "Flags (0x{:08X}): {}", flags.bits(), flags_buf.as_str());
        if config.show_window_flags_expanded {
            text(ctx, buf.as_str());
        } else {
            text_disabled(ctx, truncate_utf8(buf.as_str(), 72));
        }

        if tree_node_ex(ctx, "Rects", false) {
            let rects: &[(&str, Rect)] = &[
                ("OuterClip", outer_clipped),
                ("Inner", inner_rect),
                ("InnerClip", inner_clip),
                ("Work", work_rect),
                ("ContentRegion", content_region),
            ];
            for &(label, r) in rects {
                buf.clear();
                let _ = write!(
                    &mut buf,
                    "{label}: min({:.1},{:.1}) max({:.1},{:.1}) [{:.0}x{:.0}]",
                    r.min.x,
                    r.min.y,
                    r.max.x,
                    r.max.y,
                    r.width(),
                    r.height()
                );
                bullet_text(ctx, buf.as_str());
            }
            tree_pop(ctx);
        }

        if config.show_child_windows_recursive && child_count > 0 {
            for ci in 0..child_count {
                let child_idx = ctx.windows[widx.as_usize()].dc.child_windows[ci];
                show_window_detail_node(ctx, child_idx, depth + 1, config);
            }
        }

        tree_pop(ctx);
    }
}

/// Interactive Tables inspector showing table flags, rects, freeze config,
/// sort specifications, and per-column geometry.
pub fn show_tables_section(ctx: &mut Context, config: &mut MetricsDebuggerConfig) {
    checkbox(ctx, "Show All Tables (incl. inactive)", &mut config.show_all_tables);
    if config.selected_table_idx.is_some() {
        ctx.same_line();
        if small_button(ctx, "Clear Table Sel") {
            config.selected_table_idx = None;
        }
    }

    let tcount = ctx.tables.len();
    if tcount == 0 {
        text_disabled(ctx, "No tables registered yet.");
        return;
    }

    let mut buf = StackFmt::<256>::new();
    let mut flags_buf = StackFmt::<256>::new();
    for ti in 0..tcount {
        let (
            id,
            flags,
            cols,
            decl_cols,
            cur_row,
            cur_col,
            freeze_cols,
            freeze_rows,
            outer_rect,
            inner_rect,
            work_rect,
            inner_clip,
            last_frame,
            last_h,
            specs_dirty,
            specs_len,
            held_col,
        ) = {
            let t = &ctx.tables[ti];
            (
                t.id,
                t.flags,
                t.columns_count,
                t.decl_columns_count,
                t.current_row,
                t.current_column,
                t.freeze_cols_request,
                t.freeze_rows_request,
                t.outer_rect,
                t.inner_rect,
                t.work_rect,
                t.inner_clip_rect,
                t.last_frame_active,
                t.last_table_height,
                t.sort_specs_dirty,
                t.sort_specs.specs.len(),
                t.held_resize_column,
            )
        };

        if !config.show_all_tables && last_frame != ctx.frame_count {
            continue;
        }

        buf.clear();
        let _ = write!(
            &mut buf,
            "Table[{ti}] 0x{:08X} ({cols} cols, {:.0}x{:.0})##tbl_{ti}",
            id.raw(),
            outer_rect.width(),
            outer_rect.height()
        );
        if tree_node_ex(ctx, buf.as_str(), ti == 0) {
            let is_selected = config.selected_table_idx == Some(ti);
            if small_button(ctx, if is_selected { "Unselect" } else { "Highlight" }) {
                config.selected_table_idx = if is_selected { None } else { Some(ti) };
            }

            format_table_flags(flags, &mut flags_buf);
            buf.clear();
            let _ = write!(
                &mut buf,
                "ID: 0x{:08X} | DeclCols: {decl_cols}/{cols} | LastFrame: {last_frame} | Height: {last_h:.1}",
                id.raw()
            );
            text(ctx, buf.as_str());

            buf.clear();
            let _ = write!(
                &mut buf,
                "Cursor: row={cur_row} col={cur_col} | Freeze: cols={freeze_cols} rows={freeze_rows} | Resizing: {:?}",
                held_col
            );
            text_disabled(ctx, buf.as_str());

            buf.clear();
            let _ = write!(&mut buf, "SortSpecs: {specs_len} (dirty={specs_dirty})");
            text_disabled(ctx, buf.as_str());

            buf.clear();
            let _ = write!(&mut buf, "Flags: {}", flags_buf.as_str());
            text_disabled(ctx, buf.as_str());

            buf.clear();
            let _ = write!(
                &mut buf,
                "Outer({:.0},{:.0}..{:.0},{:.0}) Inner({:.0},{:.0}..{:.0},{:.0})",
                outer_rect.min.x,
                outer_rect.min.y,
                outer_rect.max.x,
                outer_rect.max.y,
                inner_rect.min.x,
                inner_rect.min.y,
                inner_rect.max.x,
                inner_rect.max.y
            );
            text_disabled(ctx, buf.as_str());

            buf.clear();
            let _ = write!(
                &mut buf,
                "Work({:.0},{:.0}..{:.0},{:.0}) InnerClip({:.0},{:.0}..{:.0},{:.0})",
                work_rect.min.x,
                work_rect.min.y,
                work_rect.max.x,
                work_rect.max.y,
                inner_clip.min.x,
                inner_clip.min.y,
                inner_clip.max.x,
                inner_clip.max.y
            );
            text_disabled(ctx, buf.as_str());

            let tbl_flags = TableFlags::BORDERS | TableFlags::ROW_BG | TableFlags::RESIZABLE;
            let mut tbl_id = StackFmt::<32>::new();
            let _ = write!(&mut tbl_id, "##TblCols_{ti}");
            if begin_table_ex(ctx, tbl_id.as_str(), 5, tbl_flags, Vec2::ZERO, 0.0) {
                table_setup_column_ex(ctx, "Col", TableColumnFlags::WIDTH_STRETCH, 1.2, Id(1));
                table_setup_column_ex(ctx, "Width", TableColumnFlags::WIDTH_FIXED, 72.0, Id(2));
                table_setup_column_ex(ctx, "X Span", TableColumnFlags::WIDTH_FIXED, 86.0, Id(3));
                table_setup_column_ex(ctx, "Sort", TableColumnFlags::WIDTH_FIXED, 54.0, Id(4));
                table_setup_column_ex(ctx, "Flags", TableColumnFlags::WIDTH_STRETCH, 1.4, Id(5));
                table_headers_row(ctx);

                let col_count = ctx.tables[ti].columns.len();
                for ci in 0..col_count {
                    let (w_req, w_given, min_x, max_x, sdir, sorder, cflags, visible, enabled) = {
                        let c = &ctx.tables[ti].columns[ci];
                        (
                            c.width_request,
                            c.width_given,
                            c.min_x,
                            c.max_x,
                            c.sort_direction,
                            c.sort_order,
                            c.flags,
                            c.is_visible,
                            c.is_enabled,
                        )
                    };
                    table_next_row(ctx);
                    if table_next_column(ctx) {
                        buf.clear();
                        let col_name = truncate_utf8(&ctx.tables[ti].columns[ci].name, 16);
                        let _ = write!(
                            &mut buf,
                            "{ci}: {col_name}{}{}",
                            if enabled { "" } else { " [D]" },
                            if visible { "" } else { " [H]" }
                        );
                        text(ctx, buf.as_str());
                    }
                    if table_next_column(ctx) {
                        buf.clear();
                        let _ = write!(&mut buf, "{w_given:.0}/{w_req:.0}");
                        text(ctx, buf.as_str());
                    }
                    if table_next_column(ctx) {
                        buf.clear();
                        let _ = write!(&mut buf, "{min_x:.0}..{max_x:.0}");
                        text(ctx, buf.as_str());
                    }
                    if table_next_column(ctx) {
                        buf.clear();
                        if sdir == SortDirection::None {
                            let _ = write!(&mut buf, "-");
                        } else {
                            let _ = write!(&mut buf, "{}#{sorder}", sort_direction_name(sdir));
                        }
                        text(ctx, buf.as_str());
                    }
                    if table_next_column(ctx) {
                        format_table_column_flags(cflags, &mut flags_buf);
                        text_disabled(ctx, truncate_utf8(flags_buf.as_str(), 32));
                    }
                }
                end_table(ctx);
            }

            tree_pop(ctx);
        }
    }
}

/// DrawLists inspector covering `background_draw_list`, every window draw list,
/// and `foreground_draw_list` (commands, clip rects, textures, offsets, vertices).
pub fn show_draw_lists_section(ctx: &mut Context, config: &mut MetricsDebuggerConfig) {
    checkbox(ctx, "Show Command Details", &mut config.show_draw_list_details);
    ctx.same_line();
    checkbox(ctx, "Vertex Preview", &mut config.show_vertex_preview);
    if config.selected_draw_list.is_some() || config.inspect_draw_cmd_idx.is_some() {
        ctx.same_line();
        if small_button(ctx, "Clear DL Filter") {
            config.selected_draw_list = None;
            config.inspect_draw_cmd_idx = None;
        }
    }

    let dl_count = ctx.draw_lists.len();
    show_single_draw_list_node(ctx, 0, "BackgroundDrawList", config);
    for i in 0..dl_count {
        let mut label = StackFmt::<48>::new();
        let _ = write!(&mut label, "DrawList[{i}]");
        show_single_draw_list_node(ctx, i + 1, label.as_str(), config);
    }
    show_single_draw_list_node(ctx, dl_count + 1, "ForegroundDrawList", config);
}

fn draw_list_by_slot(ctx: &Context, slot: usize) -> Option<&DrawList> {
    if slot == 0 {
        Some(&ctx.background_draw_list)
    } else if slot <= ctx.draw_lists.len() {
        ctx.draw_lists.get(slot - 1)
    } else if slot == ctx.draw_lists.len() + 1 {
        Some(&ctx.foreground_draw_list)
    } else {
        None
    }
}

fn show_single_draw_list_node(
    ctx: &mut Context,
    slot: usize,
    label: &str,
    config: &mut MetricsDebuggerConfig,
) {
    let (vtx_len, idx_len, cmd_len, dl_flags, tex_white, fringe) = {
        let Some(dl) = draw_list_by_slot(ctx, slot) else {
            return;
        };
        (
            dl.vtx_buffer.len(),
            dl.idx_buffer.len(),
            dl.cmd_buffer.len(),
            dl.flags,
            dl.tex_id_white_pixel,
            dl.fringe_scale,
        )
    };

    let mut header = StackFmt::<128>::new();
    let _ = write!(
        &mut header,
        "{label}: {vtx_len} vtx, {idx_len} idx, {cmd_len} cmds##dl_{slot}"
    );
    if !tree_node_ex(ctx, header.as_str(), false) {
        return;
    }

    let is_selected = config.selected_draw_list == Some(slot);
    if small_button(ctx, if is_selected { "Show All Lists" } else { "Isolate Overlay" }) {
        config.selected_draw_list = if is_selected { None } else { Some(slot) };
        config.inspect_draw_cmd_idx = None;
    }

    let mut flags_buf = StackFmt::<128>::new();
    format_draw_list_flags(dl_flags, &mut flags_buf);
    let mut buf = StackFmt::<200>::new();
    let _ = write!(
        &mut buf,
        "Flags: {} | WhiteTex: 0x{:X} | Fringe: {:.2}",
        flags_buf.as_str(),
        tex_white,
        fringe
    );
    text_disabled(ctx, buf.as_str());

    if config.show_draw_list_details {
        for ci in 0..cmd_len {
            let (cmd, bbox) = {
                let Some(dl) = draw_list_by_slot(ctx, slot) else {
                    break;
                };
                let c = dl.cmd_buffer[ci];
                (c, compute_draw_cmd_bounds(dl, &c))
            };
            buf.clear();
            let _ = write!(
                &mut buf,
                "Cmd[{ci}]: {} elem ({} tris) | Tex 0x{:X} | VtxOff {} IdxOff {}",
                cmd.elem_count,
                cmd.elem_count / 3,
                cmd.texture_id,
                cmd.vtx_offset,
                cmd.idx_offset
            );
            bullet_text(ctx, buf.as_str());

            buf.clear();
            if let Some(bb) = bbox {
                let _ = write!(
                    &mut buf,
                    "  Clip({:.0},{:.0}..{:.0},{:.0}) | BBox({:.0},{:.0}..{:.0},{:.0})",
                    cmd.clip_rect[0],
                    cmd.clip_rect[1],
                    cmd.clip_rect[2],
                    cmd.clip_rect[3],
                    bb.min.x,
                    bb.min.y,
                    bb.max.x,
                    bb.max.y
                );
            } else {
                let _ = write!(
                    &mut buf,
                    "  Clip({:.0},{:.0}..{:.0},{:.0}) | BBox <empty>",
                    cmd.clip_rect[0], cmd.clip_rect[1], cmd.clip_rect[2], cmd.clip_rect[3]
                );
            }
            text_disabled(ctx, buf.as_str());
        }
    }

    if config.show_vertex_preview && vtx_len > 0 {
        let preview_n = vtx_len.min(config.max_vertex_preview_count);
        for vi in 0..preview_n {
            let v = {
                let Some(dl) = draw_list_by_slot(ctx, slot) else {
                    break;
                };
                dl.vtx_buffer[vi]
            };
            buf.clear();
            let _ = write!(
                &mut buf,
                "  v[{vi}]: pos({:.1},{:.1}) uv({:.3},{:.3}) col 0x{:08X}",
                v.pos[0], v.pos[1], v.uv[0], v.uv[1], v.col
            );
            text_disabled(ctx, buf.as_str());
        }
    }

    tree_pop(ctx);
}

/// Popups stack inspector displaying `open_popup_stack` and `begin_popup_stack`.
pub fn show_popups_stack_section(ctx: &mut Context) {
    let mut buf = StackFmt::<160>::new();

    let open_len = ctx.open_popup_stack.len();
    let _ = write!(&mut buf, "OpenPopupStack ({open_len})");
    if collapsing_header_ex(ctx, buf.as_str(), true) {
        if open_len == 0 {
            text_disabled(ctx, "<empty>");
        } else {
            for i in 0..open_len {
                let id = ctx.open_popup_stack[i];
                let win_info = ctx.windows_by_id.get(&id).copied().map(|widx| {
                    let w = &ctx.windows[widx.as_usize()];
                    (widx, w.pos, w.size, w.active)
                });
                buf.clear();
                if let Some((widx, pos, size, active)) = win_info {
                    let name = truncate_utf8(&ctx.windows[widx.as_usize()].name, 24);
                    let _ = write!(
                        &mut buf,
                        "[{i}] 0x{:08X} '{name}' ({:.0},{:.0}) {:.0}x{:.0} active={}",
                        id.raw(),
                        pos.x,
                        pos.y,
                        size.x,
                        size.y,
                        u8::from(active)
                    );
                } else {
                    let _ = write!(&mut buf, "[{i}] 0x{:08X} <window not instantiated>", id.raw());
                }
                bullet_text(ctx, buf.as_str());
            }
        }
    }

    let begin_len = ctx.begin_popup_stack.len();
    buf.clear();
    let _ = write!(&mut buf, "BeginPopupStack ({begin_len})");
    if collapsing_header_ex(ctx, buf.as_str(), true) {
        if begin_len == 0 {
            text_disabled(ctx, "<empty>");
        } else {
            for i in 0..begin_len {
                let id = ctx.begin_popup_stack[i];
                buf.clear();
                let _ = write!(&mut buf, "[{i}] 0x{:08X}", id.raw());
                bullet_text(ctx, buf.as_str());
            }
        }
    }
}

/// Live Focus, Navigation, ActiveID, HoveredID, LastItem, and internal stack tracker.
pub fn show_focus_nav_tracker_section(ctx: &mut Context) {
    let mut buf = StackFmt::<192>::new();

    if collapsing_header_ex(ctx, "Focus & Window Routing", true) {
        let entries: &[(&str, WindowIdx)] = &[
            ("CurrentWindow", ctx.current_window_idx),
            ("NavWindow", ctx.nav_window_idx),
            ("HoveredWindow", ctx.hovered_window_idx),
            ("HoveredUnderMoving", ctx.hovered_window_under_moving_window_idx),
            ("MovingWindow", ctx.moving_window_idx),
            ("ActiveIdWindow", ctx.active_id_window_idx),
            ("WheelWindowY", ctx.wheel_window_y_idx),
            ("WheelWindowX", ctx.wheel_window_x_idx),
        ];
        for &(label, widx) in entries {
            buf.clear();
            let name = truncate_utf8(window_name_for_idx(ctx, widx), 28);
            let _ = write!(&mut buf, "{label}: {name}");
            text(ctx, buf.as_str());
        }

        buf.clear();
        let _ = write!(
            &mut buf,
            "NavID: 0x{:08X} | NavCursorVisible: {}",
            ctx.nav_id.raw(),
            u8::from(ctx.nav_cursor_visible)
        );
        text(ctx, buf.as_str());
    }

    if collapsing_header_ex(ctx, "ActiveID & HoveredID", true) {
        buf.clear();
        let _ = write!(
            &mut buf,
            "HoveredID: 0x{:08X} (prev: 0x{:08X}) timer={:.2}s overlap={} dis={}",
            ctx.hovered_id.raw(),
            ctx.hovered_id_previous_frame.raw(),
            ctx.hovered_id_timer,
            u8::from(ctx.hovered_id_allow_overlap),
            u8::from(ctx.hovered_id_disabled)
        );
        text(ctx, buf.as_str());

        buf.clear();
        let _ = write!(
            &mut buf,
            "ActiveID: 0x{:08X} (prev: 0x{:08X}) alive=0x{:08X} src={}",
            ctx.active_id.raw(),
            ctx.active_id_previous_frame.raw(),
            ctx.active_id_is_alive.raw(),
            active_id_source_name(ctx.active_id_source)
        );
        text(ctx, buf.as_str());

        buf.clear();
        let _ = write!(
            &mut buf,
            "ActiveBtn: {:?} | JustAct={} EditedFrame={} EditedBefore={}",
            ctx.active_id_mouse_button,
            u8::from(ctx.active_id_is_just_activated),
            u8::from(ctx.active_id_has_been_edited_this_frame),
            u8::from(ctx.active_id_has_been_edited_before)
        );
        text_disabled(ctx, buf.as_str());

        buf.clear();
        let _ = write!(
            &mut buf,
            "DeactivatedID: 0x{:08X} (edited={}) | InputText: 0x{:08X} cur={} sel={}",
            ctx.deactivated_item_data_id.raw(),
            u8::from(ctx.deactivated_item_data_has_been_edited),
            ctx.input_text_id.raw(),
            ctx.input_text_cursor,
            ctx.input_text_select_start
        );
        text_disabled(ctx, buf.as_str());

        let r = ctx.last_item_data.rect;
        buf.clear();
        let _ = write!(
            &mut buf,
            "LastItem: 0x{:08X} rect({:.0},{:.0}..{:.0},{:.0}) status=0x{:X}",
            ctx.last_item_data.id.raw(),
            r.min.x,
            r.min.y,
            r.max.x,
            r.max.y,
            ctx.last_item_data.status_flags.bits()
        );
        text_disabled(ctx, buf.as_str());
    }

    show_internal_stacks_section(ctx);
}

/// Internal runtime stack depths and tab bar registry summary.
pub fn show_internal_stacks_section(ctx: &mut Context) {
    if !collapsing_header_ex(ctx, "Internal Stacks & TabBars", false) {
        return;
    }
    let snap = MetricsDebuggerSnapshot::capture(ctx);
    let mut buf = StackFmt::<160>::new();
    let _ = write!(
        &mut buf,
        "Stacks: color={} style_var={} item_flags={} group={} table={} menu_bar={}",
        snap.color_stack_len,
        snap.style_var_stack_len,
        snap.item_flags_stack_len,
        snap.group_stack_len,
        snap.table_stack_len,
        snap.menu_bar_stack_len
    );
    text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "TabBars: {} | InputQueue: {} | FrameEnded: {} | FrameRendered: {}",
        snap.tab_bar_count,
        snap.pending_input_events,
        ctx.frame_count_ended,
        ctx.frame_count_rendered
    );
    text_disabled(ctx, buf.as_str());

    let tb_count = ctx.tab_bars.len();
    for ti in 0..tb_count {
        let (id, sel, rect, last_frame) = {
            let tb = &ctx.tab_bars[ti];
            (tb.id, tb.selected_tab_id, tb.bar_rect, tb.last_frame_active)
        };
        buf.clear();
        let _ = write!(
            &mut buf,
            "TabBar[{ti}] 0x{:08X} sel=0x{:08X} ({:.0}x{:.0}) frame={last_frame}",
            id.raw(),
            sel.raw(),
            rect.width(),
            rect.height()
        );
        bullet_text(ctx, buf.as_str());
    }
}

/// Wireframe overlay toggle panel controlling `foreground_draw_list` diagnostics.
pub fn show_overlay_toggles_section(ctx: &mut Context, config: &mut MetricsDebuggerConfig) {
    checkbox(ctx, "Show Windows Rects", &mut config.show_windows_rects);
    text_disabled(ctx, "Window Rect Type:");
    for &kind in &WindowRectType::ALL {
        let selected = config.show_windows_rects_type == kind;
        let mut lbl = StackFmt::<32>::new();
        let _ = write!(
            &mut lbl,
            "{}{}##wrect_{}",
            if selected { "*" } else { "" },
            kind.name(),
            kind as u8
        );
        if small_button(ctx, lbl.as_str()) {
            config.show_windows_rects_type = kind;
            config.show_windows_rects = true;
        }
        if kind != WindowRectType::InnerClipRect && kind != WindowRectType::MenuBarRect {
            ctx.same_line();
        }
    }

    separator(ctx);
    checkbox(ctx, "Show Clip Rects", &mut config.show_clip_rects);
    checkbox(ctx, "Show Popup Rects", &mut config.show_popup_rects);
    checkbox(ctx, "Show Windows Begin Order", &mut config.show_windows_begin_order);

    separator(ctx);
    checkbox(ctx, "Show Tables Rects", &mut config.show_tables_rects);
    text_disabled(ctx, "Table Rect Type:");
    for &kind in &TableRectType::ALL {
        let selected = config.show_tables_rects_type == kind;
        let mut lbl = StackFmt::<32>::new();
        let _ = write!(
            &mut lbl,
            "{}{}##trect_{}",
            if selected { "*" } else { "" },
            kind.name(),
            kind as u8
        );
        if small_button(ctx, lbl.as_str()) {
            config.show_tables_rects_type = kind;
            config.show_tables_rects = true;
        }
        if kind != TableRectType::ColumnsClipRect {
            ctx.same_line();
        }
    }

    separator(ctx);
    checkbox(ctx, "Show DrawCmd Clip Rects", &mut config.show_draw_cmd_clip_rects);
    checkbox(ctx, "Show DrawCmd Bounding Boxes", &mut config.show_draw_cmd_bounding_boxes);
    checkbox(ctx, "Show Mesh Wireframe", &mut config.show_mesh_wireframe);
    checkbox(ctx, "Show Last Item Rect", &mut config.show_hovered_item_rect);
    checkbox(ctx, "Show Mouse Crosshair", &mut config.show_mouse_crosshair);

    separator(ctx);
    if small_button(ctx, "Enable All") {
        let prev_sel = (
            config.selected_window_idx,
            config.selected_table_idx,
            config.selected_draw_list,
            config.inspect_draw_cmd_idx,
        );
        *config = MetricsDebuggerConfig::with_all_overlays();
        config.selected_window_idx = prev_sel.0;
        config.selected_table_idx = prev_sel.1;
        config.selected_draw_list = prev_sel.2;
        config.inspect_draw_cmd_idx = prev_sel.3;
    }
    ctx.same_line();
    if small_button(ctx, "Disable All") {
        config.clear_overlays();
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo::{DemoWindowState, show_demo_window};
    use crate::tables::table_setup_column;

    #[test]
    fn config_defaults_and_overlay_toggles() {
        let mut cfg = MetricsDebuggerConfig::new();
        assert!(!cfg.any_overlay_enabled());
        assert_eq!(cfg.show_windows_rects_type, WindowRectType::OuterRectClipped);
        assert_eq!(cfg.show_tables_rects_type, TableRectType::OuterRect);
        assert_eq!(cfg.max_vertex_preview_count, DEFAULT_VERTEX_PREVIEW_COUNT);
        assert_eq!(cfg.max_wireframe_tris, DEFAULT_MAX_WIREFRAME_TRIS);

        let all = MetricsDebuggerConfig::with_all_overlays();
        assert!(all.any_overlay_enabled());
        assert!(all.show_windows_rects);
        assert!(all.show_clip_rects);
        assert!(all.show_windows_begin_order);
        assert!(all.show_tables_rects);
        assert!(all.show_draw_cmd_bounding_boxes);
        assert!(all.show_draw_cmd_clip_rects);
        assert!(all.show_hovered_item_rect);
        assert!(all.show_mouse_crosshair);
        assert!(all.show_popup_rects);
        assert!(all.show_mesh_wireframe);

        cfg = all;
        cfg.selected_window_idx = Some(WindowIdx(2));
        cfg.clear_overlays();
        assert!(!cfg.any_overlay_enabled());
        assert_eq!(cfg.selected_window_idx, Some(WindowIdx(2)));
    }

    #[test]
    fn flag_formatters_produce_expected_labels() {
        let mut buf = StackFmt::<256>::new();
        format_window_flags(WindowFlags::NONE, &mut buf);
        assert_eq!(buf.as_str(), "NONE");

        format_window_flags(
            WindowFlags::NO_TITLE_BAR | WindowFlags::POPUP | WindowFlags::CHILD_WINDOW,
            &mut buf,
        );
        assert!(buf.as_str().contains("NoTitleBar"));
        assert!(buf.as_str().contains("Popup"));
        assert!(buf.as_str().contains("Child"));

        format_table_flags(TableFlags::BORDERS | TableFlags::SIZING_STRETCH_PROP, &mut buf);
        assert!(buf.as_str().contains("InH"));
        assert!(buf.as_str().contains("OutV"));
        assert!(buf.as_str().contains("StretchProp"));

        format_table_column_flags(
            TableColumnFlags::WIDTH_FIXED | TableColumnFlags::IS_SORTED,
            &mut buf,
        );
        assert!(buf.as_str().contains("Fixed"));
        assert!(buf.as_str().contains("Sorted"));

        let mut dl_buf = StackFmt::<128>::new();
        format_draw_list_flags(
            DrawListFlags::ANTI_ALIASED_LINES | DrawListFlags::ANTI_ALIASED_FILL,
            &mut dl_buf,
        );
        assert_eq!(dl_buf.as_str(), "AALines|AAFill");
    }

    #[test]
    fn truncate_utf8_respects_multibyte_boundaries() {
        let polish = "Zażółć gęślą jaźń";
        let truncated = truncate_utf8(polish, 5);
        assert!(core::str::from_utf8(truncated.as_bytes()).is_ok());
        assert!(truncated.len() <= 5);
        assert_eq!(truncate_utf8(polish, 256), polish);
        assert_eq!(truncate_utf8("", 4), "");
    }

    #[test]
    fn compute_draw_cmd_bounds_handles_offsets_and_empty_cmds() {
        let mut dl = DrawList::new();
        dl.flags.remove(DrawListFlags::ANTI_ALIASED_FILL);
        dl.add_triangle_filled(
            Vec2::new(10.0, 20.0),
            Vec2::new(50.0, 25.0),
            Vec2::new(30.0, 80.0),
            im_col32(255, 0, 0, 255),
        );
        let cmd = dl.cmd_buffer[0];
        let bbox = compute_draw_cmd_bounds(&dl, &cmd).expect("non-empty triangle command");
        assert_eq!(bbox.min, Vec2::new(10.0, 20.0));
        assert_eq!(bbox.max, Vec2::new(50.0, 80.0));

        let empty = DrawCmd {
            elem_count: 0,
            ..DrawCmd::default()
        };
        assert_eq!(compute_draw_cmd_bounds(&dl, &empty), None);

        let oob = DrawCmd {
            idx_offset: 999,
            elem_count: 3,
            ..DrawCmd::default()
        };
        assert_eq!(compute_draw_cmd_bounds(&dl, &oob), None);
    }

    #[test]
    fn snapshot_and_rect_selectors_match_live_context() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(40.0, 50.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 200.0), Cond::ALWAYS);
        if ctx.begin("Root") {
            if ctx.begin_child("Child", Vec2::new(120.0, 80.0)) {
                text(&mut ctx, "Inside child");
            }
            ctx.end_child();
            if begin_table_ex(&mut ctx, "T1", 2, TableFlags::BORDERS, Vec2::ZERO, 0.0) {
                table_setup_column(&mut ctx, "A");
                table_setup_column(&mut ctx, "B");
                table_headers_row(&mut ctx);
                table_next_row(&mut ctx);
                table_next_column(&mut ctx);
                text(&mut ctx, "1");
                table_next_column(&mut ctx);
                text(&mut ctx, "2");
                end_table(&mut ctx);
            }
        }
        ctx.end();

        let snap = MetricsDebuggerSnapshot::capture(&ctx);
        assert!(snap.total_windows >= 2);
        assert!(snap.active_windows >= 2);
        assert_eq!(snap.child_windows, 1);
        assert_eq!(snap.total_tables, 1);
        assert_eq!(snap.active_tables, 1);
        assert!(snap.total_vertices > 0);
        assert!(snap.total_indices > 0);
        assert!(snap.total_commands > 0);

        let w = &ctx.windows[0];
        assert_eq!(window_rect_for_type(w, WindowRectType::OuterRect), w.rect());
        assert_eq!(
            window_rect_for_type(w, WindowRectType::OuterRectClipped),
            w.outer_rect_clipped
        );
        let t = &ctx.tables[0];
        assert_eq!(table_rect_for_type(t, TableRectType::OuterRect), t.outer_rect);
        assert_eq!(table_rect_for_type(t, TableRectType::WorkRect), t.work_rect);
        ctx.end_frame();
    }

    #[test]
    fn closed_debugger_window_is_noop() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let mut open = false;
        let mut cfg = MetricsDebuggerConfig::with_all_overlays();

        ctx.new_frame();
        show_metrics_debugger_window(&mut ctx, &mut open, &mut cfg);
        assert!(ctx.windows.is_empty());
        assert!(ctx.foreground_draw_list.vtx_buffer.is_empty());
        assert!(ctx.foreground_draw_list.idx_buffer.is_empty());
        ctx.end_frame();
    }

    #[test]
    fn debugger_window_with_all_overlays_renders_cleanly_and_keeps_stacks_balanced() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        ctx.add_mouse_pos_event(320.0, 240.0);

        let mut demo_open = true;
        let mut demo_state = DemoWindowState::new();
        let mut dbg_open = true;
        let mut cfg = MetricsDebuggerConfig::with_all_overlays();
        cfg.show_vertex_preview = true;
        cfg.max_wireframe_tris = 64;

        ctx.new_frame();
        show_demo_window(&mut ctx, &mut demo_open, &mut demo_state);
        ctx.open_popup("TestPopup");
        if ctx.begin_popup("TestPopup") {
            text(&mut ctx, "Popup entry");
            ctx.end_popup();
        }
        show_metrics_debugger_window(&mut ctx, &mut dbg_open, &mut cfg);
        let dd = ctx.render();

        assert!(dd.valid);
        assert!(!ctx.foreground_draw_list.vtx_buffer.is_empty());
        assert!(!ctx.foreground_draw_list.idx_buffer.is_empty());
        assert!(ctx.color_stack.is_empty());
        assert!(ctx.style_var_stack.is_empty());
        assert!(ctx.current_window_stack.is_empty());
        assert!(ctx.current_table_stack.is_empty());
        assert!(ctx.current_tab_bar_stack.is_empty());
    }

    #[test]
    fn wireframe_cap_limits_foreground_geometry() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        ctx.new_frame();
        if ctx.begin("ManyTris") {
            let dl_idx = ctx.current_window().draw_list_idx;
            for i in 0..80 {
                let x = (i as f32) * 8.0;
                ctx.draw_lists[dl_idx].add_triangle_filled(
                    Vec2::new(x, 10.0),
                    Vec2::new(x + 6.0, 10.0),
                    Vec2::new(x + 3.0, 20.0),
                    im_col32(100, 180, 255, 255),
                );
            }
        }
        ctx.end();

        let mut cfg_small = MetricsDebuggerConfig::new();
        cfg_small.show_mesh_wireframe = true;
        cfg_small.max_wireframe_tris = 4;
        emit_metrics_overlays(&mut ctx, &cfg_small);
        let small_vtx = ctx.foreground_draw_list.vtx_buffer.len();

        ctx.foreground_draw_list.clear();
        let mut cfg_large = MetricsDebuggerConfig::new();
        cfg_large.show_mesh_wireframe = true;
        cfg_large.max_wireframe_tris = 40;
        emit_metrics_overlays(&mut ctx, &cfg_large);
        let large_vtx = ctx.foreground_draw_list.vtx_buffer.len();

        assert!(small_vtx > 0);
        assert!(large_vtx > small_vtx);
        ctx.end_frame();
    }
}
