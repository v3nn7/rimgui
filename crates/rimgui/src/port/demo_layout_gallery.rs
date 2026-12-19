// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Faithful 1:1 Dear ImGui `imgui_demo.cpp` port of the **Layout & Scrolling**
//! gallery sections built directly on `rimgui::context::Context`,
//! `rimgui::widgets`, `rimgui::tables`, `rimgui::tabs_menus`, and
//! `rimgui::port::{help_marker, list_clipper, scroll_api, separator_text}`.
//!
//! Provided entry points:
//! - [`LayoutGalleryState`]: caller-owned persistent state (zero globals, zero
//!   `static mut`, zero `Rc<RefCell<_>>`)
//! - [`show_child_windows_demo`]: borderless/bordered child windows, menu bar
//!   child, nested children, goto-line scrolling, and table splits
//! - [`show_widgets_width_demo`]: `push_item_width` / `pop_item_width`,
//!   `set_next_item_width`, negative right-relative widths, and pixel rulers
//! - [`show_basic_horizontal_layout_demo`]: `same_line`, offset/spacing rules,
//!   manual wrapping, `dummy`, `spacing`, `new_line`, and `indent`/`unindent`
//! - [`show_groups_demo`]: `begin_group` / `end_group`, multi-column group
//!   composition, nested groups, and bounding-rect debug overlays
//! - [`show_text_baseline_alignment_demo`]: `align_text_to_frame_padding`
//!   comparison rows, mixed inline widgets, and horizontal baseline guides
//! - [`show_scrolling_demo`]: vertical & horizontal scroll regions,
//!   `set_scroll_x`/`y`, `set_scroll_here_x`/`y`, `set_scroll_from_pos_x`/`y`,
//!   and optional [`ListClipper`] virtualization
//! - [`show_clipping_demo`]: low-level `DrawList::push_clip_rect` /
//!   `pop_clip_rect`, nested intersection math, text clipping, and child clipping
//! - [`show_layout_gallery_demo`]: convenience wrapper rendering all seven
//!   sections inside collapsing headers with expand/collapse and telemetry bar
//!
//! Hot rendering loops format strings into stack-allocated [`StackFmt`] buffers
//! so no heap allocations occur per frame after warmup.

use core::fmt::Write as _;

use crate::context::Context;
use crate::port::help_marker::help_marker;
use crate::port::list_clipper::ListClipper;
use crate::port::scroll_api::{
    apply_scroll_target, get_scroll_max_x, get_scroll_max_y, get_scroll_x, get_scroll_y,
    has_pending_scroll_target, set_scroll_from_pos_x_ex, set_scroll_from_pos_y_ex,
    set_scroll_here_x_ex, set_scroll_here_y_ex, set_scroll_x, set_scroll_y,
};
use crate::port::separator_text::separator_text;
use crate::tables::{
    TableColumnFlags, TableFlags, begin_table_ex, end_table, table_next_column, table_next_row,
    table_setup_column_ex,
};
use crate::tabs_menus::{begin_menu, begin_menu_bar, end_menu, end_menu_bar, menu_item};
use crate::types::{
    ButtonFlags, Col, InputTextFlags, Rect, StackFmt, StyleVar, Vec2, Vec4, WindowFlags, im_col32,
};
use crate::widgets::{
    align_text_to_frame_padding, begin_combo, begin_list_box, bullet_text, button, button_ex,
    checkbox, checkbox_flags, collapsing_header_ex, color_edit4, drag_float, end_combo,
    end_list_box, input_float, input_int, input_text, input_text_multiline, invisible_button,
    plot_lines, progress_bar_ex, radio_button_int, selectable, selectable_ex, separator,
    slider_float, slider_int, small_button, text_colored, text_disabled, text_unformatted,
    text_wrapped, tree_node, tree_node_ex, tree_pop,
};

// ---------------------------------------------------------------------------
// Constants & Static Demo Data
// ---------------------------------------------------------------------------

/// Default line count rendered inside the left child window demo.
pub const DEMO_CHILD_LINE_COUNT: usize = 50;

/// Default row count rendered inside the right bordered table child window.
pub const DEMO_CHILD_TABLE_ROWS: usize = 100;

/// Number of selectable items in the vertical scrolling region.
pub const DEMO_SCROLL_LOG_LINES: usize = 100;

/// Default number of horizontal buttons in the horizontal scrolling region.
pub const DEMO_SCROLL_BUTTON_COUNT: usize = 20;

/// Static fruit labels used by the width & combo demos (matching `imgui_demo.cpp`).
pub const DEMO_COMBO_LABELS: [&str; 6] = [
    "AAAA", "BBBB", "CCCC", "DDDD", "EEEE", "FFFF",
];

/// Static group item labels used by [`show_groups_demo`].
pub const DEMO_GROUP_ITEMS: [&str; 4] = [
    "Group Item 0",
    "Group Item 1",
    "Group Item 2",
    "Group Item 3",
];

/// Default sample values rendered inside the group sparkline plot.
pub const DEMO_GROUP_PLOT_VALUES: [f32; 7] = [0.6, 0.1, 1.0, 0.5, 0.92, 0.1, 0.2];

/// Default multi-line sample text inside the clipping demo.
pub const DEMO_CLIP_MULTILINE_DEFAULT: &str =
    "Clipped multi-line block\nLine 2: horizontal overflow test text...\nLine 3: vertical bounds check";

/// Color presets used for visual debug overlays and rulers.
const COL_GUIDE_RED: u32 = im_col32(235, 80, 80, 220);
const COL_GUIDE_GREEN: u32 = im_col32(80, 220, 110, 220);
const COL_GUIDE_CYAN: u32 = im_col32(70, 200, 235, 220);
const COL_GUIDE_AMBER: u32 = im_col32(245, 190, 65, 220);
const COL_GUIDE_MAGENTA: u32 = im_col32(230, 95, 210, 220);
const COL_GUIDE_MUTED: u32 = im_col32(150, 160, 175, 140);

// ---------------------------------------------------------------------------
// Supporting Enums & Telemetry Snapshot
// ---------------------------------------------------------------------------

/// Alignment strategy demonstrated by [`show_widgets_width_demo`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DemoWidthMode {
    /// Positive fixed pixel width (`push_item_width(120.0)`).
    #[default]
    FixedPositive = 0,
    /// Right-relative negative width (`push_item_width(-100.0)`).
    RightRelativeNegative = 1,
    /// Proportional two-thirds window width (`avail_w * 0.65`).
    TwoThirdsWindow = 2,
    /// Default engine width (`push_item_width(0.0)`).
    EngineDefault = 3,
}

impl DemoWidthMode {
    /// Display name for UI radio buttons and telemetry summaries.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FixedPositive => "Fixed (+px)",
            Self::RightRelativeNegative => "Right-Relative (-px)",
            Self::TwoThirdsWindow => "2/3 Window",
            Self::EngineDefault => "Default (0)",
        }
    }

    /// Converts an integer radio-button index into a [`DemoWidthMode`].
    #[inline]
    pub const fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::RightRelativeNegative,
            2 => Self::TwoThirdsWindow,
            3 => Self::EngineDefault,
            _ => Self::FixedPositive,
        }
    }
}

/// Alignment preset used by [`show_basic_horizontal_layout_demo`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DemoAlignmentPreset {
    /// Items packed tightly from the left margin using `item_spacing.x`.
    #[default]
    Left = 0,
    /// Explicit offset positioning using `same_line_ex(offset, spacing)`.
    OffsetColumns = 1,
    /// Centered single-row button cluster.
    Centered = 2,
    /// Right-aligned single-row button cluster.
    Right = 3,
}

impl DemoAlignmentPreset {
    /// Display label matching the demo radio selector.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Left => "Left",
            Self::OffsetColumns => "Offset",
            Self::Centered => "Center",
            Self::Right => "Right",
        }
    }
}

/// Scroll targeting command recorded by [`show_scrolling_demo`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DemoScrollCommand {
    /// No pending scroll command.
    #[default]
    None = 0,
    /// Apply `set_scroll_here_y_ex(ratio)`.
    HereY = 1,
    /// Apply `set_scroll_from_pos_y_ex(local_y, ratio)`.
    FromPosY = 2,
    /// Apply direct `set_scroll_y(value)`.
    DirectY = 3,
    /// Apply `set_scroll_here_x_ex(ratio)`.
    HereX = 4,
    /// Apply `set_scroll_from_pos_x_ex(local_x, ratio)`.
    FromPosX = 5,
    /// Apply direct `set_scroll_x(value)`.
    DirectX = 6,
}

/// Snapshot of layout, scroll, group, baseline, and clipping metrics captured
/// during the most recent frame for inspection and deterministic unit testing.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct DemoLayoutTelemetry {
    pub child_left_scroll_y: f32,
    pub child_left_scroll_max_y: f32,
    pub child_right_scroll_x: f32,
    pub child_right_scroll_max_x: f32,
    pub child_right_scroll_y: f32,
    pub child_right_scroll_max_y: f32,
    pub widgets_last_item_width: f32,
    pub horizontal_row_wrap_count: u32,
    pub horizontal_row_end_x: f32,
    pub group_left_rect: Rect,
    pub group_middle_rect: Rect,
    pub group_right_rect: Rect,
    pub baseline_unaligned_text_y: f32,
    pub baseline_unaligned_btn_y: f32,
    pub baseline_aligned_text_y: f32,
    pub baseline_aligned_btn_y: f32,
    pub scroll_v_y: f32,
    pub scroll_v_max_y: f32,
    pub scroll_v_visible_items: usize,
    pub scroll_h_x: f32,
    pub scroll_h_max_x: f32,
    pub clip_outer_rect: Rect,
    pub clip_inner_rect: Rect,
    pub clip_intersection_rect: Rect,
    pub clip_draw_cmds_delta: usize,
    pub frames_rendered: u64,
}

// ---------------------------------------------------------------------------
// LayoutGalleryState
// ---------------------------------------------------------------------------

/// Caller-owned persistent state for all **Layout & Scrolling** gallery demos.
///
/// Mirrors the C++ `static` variables inside Dear ImGui's `ShowDemoWindow`
/// Layout & Scrolling sections without global state, `static mut`, or
/// interior mutability (`Rc<RefCell<_>>`).
#[derive(Clone, Debug)]
pub struct LayoutGalleryState {
    // --- Child Windows ---
    pub child_disable_mouse_wheel: bool,
    pub child_disable_menu: bool,
    pub child_show_borders: bool,
    pub child_use_custom_bg: bool,
    pub child_custom_bg_color: [f32; 4],
    pub child_auto_scroll_bottom: bool,
    pub child_nested_enabled: bool,
    pub child_use_clipper_in_table: bool,
    pub child_line_count: i32,
    pub child_goto_line: i32,
    pub child_pending_goto_line: bool,
    pub child_offset_x: f32,
    pub child_menu_clicks: u32,
    pub child_last_menu_item: i32,
    pub child_last_scroll_x: f32,
    pub child_last_scroll_y: f32,
    pub child_last_scroll_max_x: f32,
    pub child_last_scroll_max_y: f32,
    pub child_pending_scroll_bottom: bool,
    pub child_pending_scroll_top: bool,

    // --- Widgets Width ---
    pub width_mode: DemoWidthMode,
    pub width_mode_idx: i32,
    pub width_float_val: f32,
    pub width_fixed: f32,
    pub width_negative: f32,
    pub width_next_override: f32,
    pub width_slider_int: i32,
    pub width_drag_val: f32,
    pub width_combo_idx: usize,
    pub width_input_buf: String,
    pub width_color: [f32; 4],
    pub width_show_guides: bool,
    pub width_show_next_item_demo: bool,

    // --- Basic Horizontal Layout ---
    pub h_wrap_enabled: bool,
    pub h_wrap_width: f32,
    pub h_alignment: DemoAlignmentPreset,
    pub h_alignment_idx: i32,
    pub h_same_line_offset: f32,
    pub h_same_line_spacing: f32,
    pub h_radio_choice: i32,
    pub h_checkbox_flags: u32,
    pub h_button_clicks: u32,
    pub h_show_offset_ruler: bool,
    pub h_use_dummy_spacer: bool,
    pub h_dummy_size: Vec2,
    pub h_indent_width: f32,
    pub h_apply_custom_indent: bool,
    pub h_compact_button_count: i32,

    // --- Groups ---
    pub group_selection: usize,
    pub group_checkbox_a: bool,
    pub group_checkbox_b: bool,
    pub group_drag_value: f32,
    pub group_slider_value: f32,
    pub group_combo_idx: usize,
    pub group_input_text: String,
    pub group_show_bounds: bool,
    pub group_show_inner_bounds: bool,
    pub group_nested_enabled: bool,
    pub group_custom_width: f32,
    pub group_submit_clicks: u32,
    pub group_last_rect: Rect,
    pub group_right_last_rect: Rect,

    // --- Text Baseline Alignment ---
    pub baseline_show_guides: bool,
    pub baseline_frame_padding_y: f32,
    pub baseline_include_small_buttons: bool,
    pub baseline_include_bullets: bool,
    pub baseline_include_headers: bool,
    pub baseline_include_mixed_widgets: bool,
    pub baseline_checkbox_val: bool,
    pub baseline_radio_val: i32,
    pub baseline_input_val: String,
    pub baseline_slider_val: f32,
    pub baseline_tree_open: bool,
    pub baseline_last_text_y: f32,
    pub baseline_last_button_y: f32,

    // --- Scrolling ---
    pub scroll_enable_track_line: bool,
    pub scroll_enable_track_item: bool,
    pub scroll_track_line: i32,
    pub scroll_track_item: i32,
    pub scroll_enable_extra_padding: bool,
    pub scroll_disable_mouse_wheel: bool,
    pub scroll_use_list_clipper: bool,
    pub scroll_log_lines: i32,
    pub scroll_horizontal_buttons: i32,
    pub scroll_center_ratio_x: f32,
    pub scroll_center_ratio_y: f32,
    pub scroll_manual_x: f32,
    pub scroll_manual_y: f32,
    pub scroll_apply_manual_x: bool,
    pub scroll_apply_manual_y: bool,
    pub scroll_apply_pos_x: bool,
    pub scroll_apply_pos_y: bool,
    pub scroll_force_here_x: bool,
    pub scroll_force_here_y: bool,
    pub scroll_last_v_y: f32,
    pub scroll_last_v_max_y: f32,
    pub scroll_last_h_x: f32,
    pub scroll_last_h_max_x: f32,
    pub scroll_last_command: DemoScrollCommand,
    pub scroll_selected_line: i32,
    pub scroll_selected_button: i32,

    // --- Clipping ---
    pub clip_size: Vec2,
    pub clip_offset: Vec2,
    pub clip_show_rect: bool,
    pub clip_intersect: bool,
    pub clip_nested_enabled: bool,
    pub clip_nested_inset: f32,
    pub clip_show_overflow_guides: bool,
    pub clip_use_child_region: bool,
    pub clip_draw_markers: bool,
    pub clip_grid_cols: i32,
    pub clip_grid_rows: i32,
    pub clip_text_sample: String,
    pub clip_multiline_sample: String,
    pub clip_button_clicks: u32,
    pub clip_last_outer_rect: Rect,
    pub clip_last_inner_rect: Rect,
    pub clip_last_draw_cmds: usize,

    // --- Gallery Wrapper Controls ---
    pub open_child_windows: bool,
    pub open_widgets_width: bool,
    pub open_basic_horizontal: bool,
    pub open_groups: bool,
    pub open_text_baseline: bool,
    pub open_scrolling: bool,
    pub open_clipping: bool,
    pub show_telemetry_bar: bool,
    pub expand_all_cmd: Option<bool>,

    // --- Reusable Clipper (zero per-frame heap allocation after warmup) ---
    pub table_clipper: ListClipper,
    pub scroll_clipper: ListClipper,

    // --- Live Telemetry ---
    pub telemetry: DemoLayoutTelemetry,
}

impl Default for LayoutGalleryState {
    fn default() -> Self {
        Self::new()
    }
}

impl LayoutGalleryState {
    /// Creates a new [`LayoutGalleryState`] initialized to Dear ImGui's demo defaults.
    pub fn new() -> Self {
        Self {
            // Child Windows
            child_disable_mouse_wheel: false,
            child_disable_menu: false,
            child_show_borders: true,
            child_use_custom_bg: false,
            child_custom_bg_color: [0.16, 0.20, 0.28, 0.90],
            child_auto_scroll_bottom: false,
            child_nested_enabled: true,
            child_use_clipper_in_table: true,
            child_line_count: DEMO_CHILD_LINE_COUNT as i32,
            child_goto_line: 25,
            child_pending_goto_line: false,
            child_offset_x: 100.0,
            child_menu_clicks: 0,
            child_last_menu_item: -1,
            child_last_scroll_x: 0.0,
            child_last_scroll_y: 0.0,
            child_last_scroll_max_x: 0.0,
            child_last_scroll_max_y: 0.0,
            child_pending_scroll_bottom: false,
            child_pending_scroll_top: false,

            // Widgets Width
            width_mode: DemoWidthMode::FixedPositive,
            width_mode_idx: 0,
            width_float_val: 0.5,
            width_fixed: 120.0,
            width_negative: -100.0,
            width_next_override: 180.0,
            width_slider_int: 42,
            width_drag_val: 3.25,
            width_combo_idx: 0,
            width_input_buf: String::from("Sized text input"),
            width_color: [0.35, 0.65, 0.90, 1.0],
            width_show_guides: true,
            width_show_next_item_demo: true,

            // Basic Horizontal Layout
            h_wrap_enabled: true,
            h_wrap_width: 340.0,
            h_alignment: DemoAlignmentPreset::Left,
            h_alignment_idx: 0,
            h_same_line_offset: 120.0,
            h_same_line_spacing: 8.0,
            h_radio_choice: 0,
            h_checkbox_flags: 0b0101,
            h_button_clicks: 0,
            h_show_offset_ruler: true,
            h_use_dummy_spacer: true,
            h_dummy_size: Vec2::new(48.0, 24.0),
            h_indent_width: 24.0,
            h_apply_custom_indent: true,
            h_compact_button_count: 14,

            // Groups
            group_selection: 0,
            group_checkbox_a: true,
            group_checkbox_b: false,
            group_drag_value: 1.5,
            group_slider_value: 0.4,
            group_combo_idx: 1,
            group_input_text: String::from("Grouped"),
            group_show_bounds: true,
            group_show_inner_bounds: false,
            group_nested_enabled: true,
            group_custom_width: 150.0,
            group_submit_clicks: 0,
            group_last_rect: Rect::ZERO,
            group_right_last_rect: Rect::ZERO,

            // Text Baseline Alignment
            baseline_show_guides: true,
            baseline_frame_padding_y: 6.0,
            baseline_include_small_buttons: true,
            baseline_include_bullets: true,
            baseline_include_headers: true,
            baseline_include_mixed_widgets: true,
            baseline_checkbox_val: true,
            baseline_radio_val: 1,
            baseline_input_val: String::from("Baseline"),
            baseline_slider_val: 0.55,
            baseline_tree_open: true,
            baseline_last_text_y: 0.0,
            baseline_last_button_y: 0.0,

            // Scrolling
            scroll_enable_track_line: false,
            scroll_enable_track_item: false,
            scroll_track_line: 50,
            scroll_track_item: 10,
            scroll_enable_extra_padding: false,
            scroll_disable_mouse_wheel: false,
            scroll_use_list_clipper: false,
            scroll_log_lines: DEMO_SCROLL_LOG_LINES as i32,
            scroll_horizontal_buttons: DEMO_SCROLL_BUTTON_COUNT as i32,
            scroll_center_ratio_x: 0.5,
            scroll_center_ratio_y: 0.5,
            scroll_manual_x: 0.0,
            scroll_manual_y: 0.0,
            scroll_apply_manual_x: false,
            scroll_apply_manual_y: false,
            scroll_apply_pos_x: false,
            scroll_apply_pos_y: false,
            scroll_force_here_x: false,
            scroll_force_here_y: false,
            scroll_last_v_y: 0.0,
            scroll_last_v_max_y: 0.0,
            scroll_last_h_x: 0.0,
            scroll_last_h_max_x: 0.0,
            scroll_last_command: DemoScrollCommand::None,
            scroll_selected_line: 0,
            scroll_selected_button: 0,

            // Clipping
            clip_size: Vec2::new(140.0, 96.0),
            clip_offset: Vec2::new(28.0, 20.0),
            clip_show_rect: true,
            clip_intersect: true,
            clip_nested_enabled: true,
            clip_nested_inset: 18.0,
            clip_show_overflow_guides: true,
            clip_use_child_region: true,
            clip_draw_markers: true,
            clip_grid_cols: 8,
            clip_grid_rows: 6,
            clip_text_sample: String::from("Long unclipped text overflowing its clipping box"),
            clip_multiline_sample: String::from(DEMO_CLIP_MULTILINE_DEFAULT),
            clip_button_clicks: 0,
            clip_last_outer_rect: Rect::ZERO,
            clip_last_inner_rect: Rect::ZERO,
            clip_last_draw_cmds: 0,

            // Gallery wrapper toggles
            open_child_windows: true,
            open_widgets_width: false,
            open_basic_horizontal: false,
            open_groups: false,
            open_text_baseline: false,
            open_scrolling: false,
            open_clipping: false,
            show_telemetry_bar: true,
            expand_all_cmd: None,

            table_clipper: ListClipper::new(),
            scroll_clipper: ListClipper::new(),
            telemetry: DemoLayoutTelemetry::default(),
        }
    }

    /// Resets all interactive controls and telemetry back to defaults while
    /// preserving any reusable clipper buffer capacity.
    pub fn reset(&mut self) {
        let mut fresh = Self::new();
        core::mem::swap(&mut fresh.table_clipper, &mut self.table_clipper);
        core::mem::swap(&mut fresh.scroll_clipper, &mut self.scroll_clipper);
        *self = fresh;
    }

    /// Synchronizes cached enum fields from integer radio indices.
    #[inline]
    pub fn sync_enums_from_indices(&mut self) {
        self.width_mode = DemoWidthMode::from_index(self.width_mode_idx);
        self.h_alignment = match self.h_alignment_idx {
            1 => DemoAlignmentPreset::OffsetColumns,
            2 => DemoAlignmentPreset::Centered,
            3 => DemoAlignmentPreset::Right,
            _ => DemoAlignmentPreset::Left,
        };
    }

    /// Queues an expand-all (`Some(true)`) or collapse-all (`Some(false)`)
    /// command applied on the next [`show_layout_gallery_demo`] frame.
    #[inline]
    pub fn set_all_sections_open(&mut self, open: bool) {
        self.open_child_windows = open;
        self.open_widgets_width = open;
        self.open_basic_horizontal = open;
        self.open_groups = open;
        self.open_text_baseline = open;
        self.open_scrolling = open;
        self.open_clipping = open;
        self.expand_all_cmd = Some(open);
    }
}

// ---------------------------------------------------------------------------
// Internal Zero-Alloc Drawing & Layout Helpers
// ---------------------------------------------------------------------------

/// Applies any pending `scroll_api` target on the current window and resets its
/// layout cursor origin so items emitted during this frame reflect the resolved
/// scroll offset immediately.
#[inline]
fn apply_pending_scroll_and_reset_cursor(ctx: &mut Context) {
    let win = ctx.current_window_mut();
    if has_pending_scroll_target(win) {
        let resolved = apply_scroll_target(win);
        let origin = win.work_rect.min - resolved;
        win.dc.cursor_pos = origin;
        win.dc.cursor_pos_prev_line = origin;
        win.dc.cursor_start_pos = origin;
        win.dc.cursor_max_pos = origin;
    }
}

/// Draws a debug outline around `rect` in the current window's draw list.
#[inline]
fn draw_rect_outline(ctx: &mut Context, rect: Rect, col: u32, thickness: f32) {
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return;
    }
    let dl_idx = ctx.current_window().draw_list_idx;
    ctx.draw_lists[dl_idx].add_rect_ex(
        rect.min,
        rect.max,
        col,
        0.0,
        crate::types::DrawFlags::NONE,
        thickness,
    );
}

/// Draws a thin horizontal guide line with an optional right-side label.
fn draw_horizontal_guide(ctx: &mut Context, x_min: f32, x_max: f32, y: f32, col: u32, tag: &str) {
    let dl_idx = ctx.current_window().draw_list_idx;
    let snapped_y = y.floor() + 0.5;
    ctx.draw_lists[dl_idx].add_line(
        Vec2::new(x_min, snapped_y),
        Vec2::new(x_max, snapped_y),
        col,
        1.0,
    );
    if !tag.is_empty() {
        let text_pos = Vec2::new(x_max + 4.0, (y - ctx.fonts.font_size * 0.5).floor());
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, text_pos, col, tag);
    }
}

/// Draws a thin vertical ruler line with an optional bottom pixel readout.
fn draw_vertical_ruler(ctx: &mut Context, x: f32, y_min: f32, y_max: f32, col: u32, tag: &str) {
    let dl_idx = ctx.current_window().draw_list_idx;
    let snapped_x = x.floor() + 0.5;
    ctx.draw_lists[dl_idx].add_line(
        Vec2::new(snapped_x, y_min),
        Vec2::new(snapped_x, y_max),
        col,
        1.0,
    );
    if !tag.is_empty() {
        let text_pos = Vec2::new(snapped_x + 3.0, y_min);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, text_pos, col, tag);
    }
}

/// Converts a `[f32; 4]` RGBA color to `Vec4` for `push_style_color`.
#[inline]
fn rgba_to_vec4(c: [f32; 4]) -> Vec4 {
    Vec4::new(c[0], c[1], c[2], c[3])
}

/// Formats a signed coordinate pair without heap allocation.
#[inline]
fn fmt_rect_summary(out: &mut StackFmt<128>, prefix: &str, r: Rect) {
    out.clear();
    let _ = write!(
        out,
        "{prefix}: ({:.0}, {:.0})..({:.0}, {:.0}) [{:.0}x{:.0}]",
        r.min.x,
        r.min.y,
        r.max.x,
        r.max.y,
        r.width(),
        r.height()
    );
}

/// Returns the intersection of `a` and `b`, clamping inverted edges to `min`.
#[inline]
fn safe_rect_intersect(a: Rect, b: Rect) -> Rect {
    let mut out = a.clip_with(b);
    if out.min.x > out.max.x {
        out.max.x = out.min.x;
    }
    if out.min.y > out.max.y {
        out.max.y = out.min.y;
    }
    out
}

/// Computes the horizontal scroll/offset position for a row of `count` buttons.
#[inline]
fn compute_row_start_offset(avail_w: f32, content_w: f32, preset: DemoAlignmentPreset) -> f32 {
    match preset {
        DemoAlignmentPreset::Left | DemoAlignmentPreset::OffsetColumns => 0.0,
        DemoAlignmentPreset::Centered => ((avail_w - content_w) * 0.5).max(0.0),
        DemoAlignmentPreset::Right => (avail_w - content_w).max(0.0),
    }
}

// ---------------------------------------------------------------------------
// 1. Child Windows Demo (imgui_demo.cpp: "Child windows")
// ---------------------------------------------------------------------------

/// Renders the **Child windows** section matching `imgui_demo.cpp`:
/// - Mouse-wheel, menu bar, border, custom background, and auto-scroll toggles
/// - Left borderless scrolling child with goto-line targeting
/// - Right bordered child with optional menu bar, horizontal scrollbar, and
///   two-column table split (optionally virtualized with [`ListClipper`])
/// - Nested child window showcase and bottom controls strip
pub fn show_child_windows_demo(ctx: &mut Context, state: &mut LayoutGalleryState) {
    let mut buf = StackFmt::<128>::new();

    help_marker(
        ctx,
        "Use child windows to begin into a self-contained independent \
         scrolling/clipping region within a host window. Child windows can \
         embed their own begin_child/end_child and begin_menu_bar scopes.",
    );
    ctx.same_line();
    text_disabled(ctx, "Independent scrolling & clipping regions");

    // Top option row.
    checkbox(ctx, "Disable Mouse Wheel", &mut state.child_disable_mouse_wheel);
    ctx.same_line();
    checkbox(ctx, "Disable Menu", &mut state.child_disable_menu);
    ctx.same_line();
    checkbox(ctx, "Borders", &mut state.child_show_borders);
    ctx.same_line();
    checkbox(ctx, "Custom Bg", &mut state.child_use_custom_bg);

    checkbox(ctx, "Auto-scroll bottom", &mut state.child_auto_scroll_bottom);
    ctx.same_line();
    checkbox(ctx, "Nested child", &mut state.child_nested_enabled);
    ctx.same_line();
    checkbox(ctx, "Use ListClipper", &mut state.child_use_clipper_in_table);

    if state.child_use_custom_bg {
        ctx.set_next_item_width(220.0);
        color_edit4(ctx, "ChildBg color", &mut state.child_custom_bg_color);
    }

    separator_text(ctx, "Side-by-Side Child Regions");

    let avail_w = ctx.get_content_region_avail().x;
    let left_w = (avail_w * 0.5).floor().max(120.0);
    let child_h = 220.0;
    let line_count = state.child_line_count.clamp(5, 500) as usize;
    let goto_target = state.child_goto_line.clamp(0, line_count.saturating_sub(1) as i32);
    state.child_goto_line = goto_target;

    let mut left_flags = WindowFlags::HORIZONTAL_SCROLLBAR;
    if state.child_disable_mouse_wheel {
        left_flags |= WindowFlags::NO_SCROLL_WITH_MOUSE;
    }

    // Child 1 (borderless left region).
    if state.child_use_custom_bg {
        ctx.push_style_color(Col::ChildBg, rgba_to_vec4(state.child_custom_bg_color));
    }
    if ctx.begin_child_ex("ChildL", Vec2::new(left_w, child_h), false, left_flags) {
        apply_pending_scroll_and_reset_cursor(ctx);

        let mut line_h_acc = 0.0_f32;
        for i in 0..line_count {
            buf.clear();
            let _ = write!(buf, "{i:04}: scrollable region");
            if i == goto_target as usize {
                text_colored(ctx, COL_GUIDE_AMBER, buf.as_str());
                if state.child_pending_goto_line {
                    set_scroll_here_y_ex(ctx, 0.5);
                    state.child_pending_goto_line = false;
                }
            } else {
                text_unformatted(ctx, buf.as_str());
            }
            if i == 0 {
                line_h_acc = ctx.get_item_rect_size().y + ctx.style.item_spacing.y;
            }
        }

        if state.child_pending_scroll_top {
            set_scroll_y(ctx, 0.0);
            state.child_pending_scroll_top = false;
        }
        if state.child_pending_scroll_bottom {
            let max_y = get_scroll_max_y(ctx);
            set_scroll_y(ctx, max_y);
            state.child_pending_scroll_bottom = false;
        } else if state.child_auto_scroll_bottom {
            let max_y = get_scroll_max_y(ctx);
            let cur_y = get_scroll_y(ctx);
            if cur_y >= (max_y - line_h_acc * 2.0).max(0.0) {
                set_scroll_here_y_ex(ctx, 1.0);
            }
        }

        let sx = get_scroll_x(ctx);
        let sy = get_scroll_y(ctx);
        let smx = get_scroll_max_x(ctx);
        let smy = get_scroll_max_y(ctx);
        state.child_last_scroll_x = sx;
        state.child_last_scroll_y = sy;
        state.child_last_scroll_max_x = smx;
        state.child_last_scroll_max_y = smy;
        state.telemetry.child_left_scroll_y = sy;
        state.telemetry.child_left_scroll_max_y = smy;
    }
    ctx.end_child();
    if state.child_use_custom_bg {
        ctx.pop_style_color(1);
    }

    ctx.same_line();

    // Child 2 (bordered right region with menu bar and table split).
    let mut right_flags = WindowFlags::HORIZONTAL_SCROLLBAR;
    if !state.child_disable_menu {
        right_flags |= WindowFlags::MENU_BAR;
    }
    if state.child_disable_mouse_wheel {
        right_flags |= WindowFlags::NO_SCROLL_WITH_MOUSE;
    }

    ctx.push_style_var_float(StyleVar::ChildRounding, 4.0);
    if ctx.begin_child_ex(
        "ChildR",
        Vec2::new(0.0, child_h),
        state.child_show_borders,
        right_flags,
    ) {
        apply_pending_scroll_and_reset_cursor(ctx);

        if !state.child_disable_menu && begin_menu_bar(ctx) {
            if begin_menu(ctx, "Menu") {
                for idx in 0..3 {
                    buf.clear();
                    let _ = write!(buf, "Menu item {idx}");
                    let selected = state.child_last_menu_item == idx;
                    if menu_item(ctx, buf.as_str(), selected) {
                        state.child_last_menu_item = idx;
                        state.child_menu_clicks = state.child_menu_clicks.saturating_add(1);
                    }
                }
                if menu_item(ctx, "Goto top", false) {
                    set_scroll_y(ctx, 0.0);
                }
                if menu_item(ctx, "Goto bottom", false) {
                    let max_y = get_scroll_max_y(ctx);
                    set_scroll_y(ctx, max_y);
                }
                end_menu(ctx);
            }
            end_menu_bar(ctx);
        }

        let table_flags = TableFlags::BORDERS_INNER_V | TableFlags::NO_SAVED_SETTINGS;
        if begin_table_ex(ctx, "split_child_table", 2, table_flags, Vec2::ZERO, 0.0) {
            table_setup_column_ex(
                ctx,
                "Index",
                TableColumnFlags::WIDTH_FIXED,
                64.0,
                ctx.get_id_str("col_idx"),
            );
            table_setup_column_ex(
                ctx,
                "Content",
                TableColumnFlags::WIDTH_STRETCH,
                0.0,
                ctx.get_id_str("col_val"),
            );

            let row_count = DEMO_CHILD_TABLE_ROWS as i32;
            if state.child_use_clipper_in_table {
                state.table_clipper.begin(ctx, row_count);
                while state.table_clipper.step(ctx) {
                    for row in state.table_clipper.display_start..state.table_clipper.display_end {
                        table_next_row(ctx);
                        table_next_column(ctx);
                        buf.clear();
                        let _ = write!(buf, "#{row:03}");
                        text_disabled(ctx, buf.as_str());
                        table_next_column(ctx);
                        buf.clear();
                        let _ = write!(buf, "Hello {row:03}");
                        let is_sel = state.child_goto_line == row;
                        if selectable(ctx, buf.as_str(), is_sel) {
                            state.child_goto_line = row;
                        }
                    }
                }
                state.table_clipper.end(ctx);
            } else {
                for row in 0..row_count {
                    table_next_row(ctx);
                    table_next_column(ctx);
                    buf.clear();
                    let _ = write!(buf, "#{row:03}");
                    text_disabled(ctx, buf.as_str());
                    table_next_column(ctx);
                    buf.clear();
                    let _ = write!(buf, "Hello {row:03}");
                    let is_sel = state.child_goto_line == row;
                    if selectable(ctx, buf.as_str(), is_sel) {
                        state.child_goto_line = row;
                    }
                }
            }
            end_table(ctx);
        }

        state.telemetry.child_right_scroll_x = get_scroll_x(ctx);
        state.telemetry.child_right_scroll_max_x = get_scroll_max_x(ctx);
        state.telemetry.child_right_scroll_y = get_scroll_y(ctx);
        state.telemetry.child_right_scroll_max_y = get_scroll_max_y(ctx);
    }
    ctx.end_child();
    ctx.pop_style_var(1);

    // Optional nested child demonstration.
    if state.child_nested_enabled {
        separator_text(ctx, "Nested Child Windows");
        let outer_w = (avail_w * 0.72).max(200.0);
        if ctx.begin_child_ex("NestedOuter", Vec2::new(outer_w, 96.0), true, WindowFlags::NONE) {
            text_unformatted(ctx, "Outer child container");
            ctx.same_line_ex(state.child_offset_x.max(0.0), 8.0);
            text_disabled(ctx, "(offset X applied)");
            if ctx.begin_child_ex("NestedInner", Vec2::new(0.0, 52.0), true, WindowFlags::NONE) {
                text_colored(ctx, COL_GUIDE_CYAN, "Inner nested child region");
                text_disabled(ctx, "Clips strictly inside Outer's viewport.");
            }
            ctx.end_child();
        }
        ctx.end_child();
    }

    // Footer controls.
    separator(ctx);
    ctx.set_next_item_width(100.0);
    if input_int(ctx, "Goto line", &mut state.child_goto_line, 1) {
        state.child_pending_goto_line = true;
    }
    ctx.same_line();
    if small_button(ctx, "Go") {
        state.child_pending_goto_line = true;
    }
    ctx.same_line();
    if small_button(ctx, "Top") {
        state.child_pending_scroll_top = true;
    }
    ctx.same_line();
    if small_button(ctx, "Bottom") {
        state.child_pending_scroll_bottom = true;
    }

    ctx.set_next_item_width(110.0);
    drag_float(ctx, "Offset X", &mut state.child_offset_x, 1.0, 0.0, 320.0);
    ctx.same_line();
    ctx.set_next_item_width(110.0);
    slider_int(ctx, "Lines", &mut state.child_line_count, 10, 250);

    buf.clear();
    let _ = write!(
        buf,
        "Left scroll Y: {:.0}/{:.0} | Right scroll: ({:.0}/{:.0}, {:.0}/{:.0}) | Menu clicks: {}",
        state.telemetry.child_left_scroll_y,
        state.telemetry.child_left_scroll_max_y,
        state.telemetry.child_right_scroll_x,
        state.telemetry.child_right_scroll_max_x,
        state.telemetry.child_right_scroll_y,
        state.telemetry.child_right_scroll_max_y,
        state.child_menu_clicks
    );
    text_disabled(ctx, buf.as_str());
}

// ---------------------------------------------------------------------------
// 2. Widgets Width Demo (imgui_demo.cpp: "Widgets Width")
// ---------------------------------------------------------------------------

/// Renders the **Widgets Width** section matching `imgui_demo.cpp`:
/// - `push_item_width` / `pop_item_width` using positive pixels, negative
///   right-relative margins, proportional window fractions, and default `0.0`
/// - `set_next_item_width` single-item override
/// - Optional pixel-aligned vertical guide lines showing computed widget spans
pub fn show_widgets_width_demo(ctx: &mut Context, state: &mut LayoutGalleryState) {
    let mut buf = StackFmt::<128>::new();

    help_marker(
        ctx,
        "Use push_item_width()/pop_item_width() or set_next_item_width() to \
         control the horizontal span of labeled widgets. Positive values set \
         exact pixels; negative values leave space from the right edge of the \
         work rect.",
    );
    ctx.same_line();
    checkbox(ctx, "Show width guides", &mut state.width_show_guides);
    ctx.same_line();
    checkbox(ctx, "Show SetNextItemWidth demo", &mut state.width_show_next_item_demo);

    // Mode selector row.
    for (idx, mode) in [
        DemoWidthMode::FixedPositive,
        DemoWidthMode::RightRelativeNegative,
        DemoWidthMode::TwoThirdsWindow,
        DemoWidthMode::EngineDefault,
    ]
    .into_iter()
    .enumerate()
    {
        if idx > 0 {
            ctx.same_line();
        }
        if radio_button_int(ctx, mode.label(), &mut state.width_mode_idx, idx as i32) {
            state.width_mode = mode;
        }
    }
    state.sync_enums_from_indices();

    // Parameters for fixed/negative modes.
    ctx.set_next_item_width(140.0);
    slider_float(ctx, "Fixed px", &mut state.width_fixed, 40.0, 360.0);
    ctx.same_line();
    ctx.set_next_item_width(140.0);
    slider_float(ctx, "Negative margin", &mut state.width_negative, -260.0, -10.0);

    let avail_w = ctx.get_content_region_avail().x;
    let active_push_w = match state.width_mode {
        DemoWidthMode::FixedPositive => state.width_fixed,
        DemoWidthMode::RightRelativeNegative => state.width_negative,
        DemoWidthMode::TwoThirdsWindow => (avail_w * 0.65).max(40.0),
        DemoWidthMode::EngineDefault => 0.0,
    };

    separator_text(ctx, "Active PushItemWidth Scope");

    let guide_top_y = ctx.get_cursor_screen_pos().y;
    let work_max_x = ctx.current_window().work_rect.max.x;

    ctx.push_item_width(active_push_w);
    let effective_w = ctx.calc_item_width();
    state.telemetry.widgets_last_item_width = effective_w;

    drag_float(ctx, "DragFloat (active)", &mut state.width_drag_val, 0.05, 0.0, 100.0);
    slider_float(ctx, "SliderFloat (active)", &mut state.width_float_val, 0.0, 1.0);
    slider_int(ctx, "SliderInt (active)", &mut state.width_slider_int, 0, 100);
    input_text(ctx, "InputText (active)", &mut state.width_input_buf, 128);

    let preview = DEMO_COMBO_LABELS
        .get(state.width_combo_idx)
        .copied()
        .unwrap_or(DEMO_COMBO_LABELS[0]);
    if begin_combo(ctx, "Combo (active)", preview) {
        for (i, label) in DEMO_COMBO_LABELS.iter().enumerate() {
            if selectable(ctx, label, state.width_combo_idx == i) {
                state.width_combo_idx = i;
            }
        }
        end_combo(ctx);
    }

    color_edit4(ctx, "ColorEdit4 (active)", &mut state.width_color);
    progress_bar_ex(ctx, state.width_float_val, Vec2::new(0.0, 0.0), Some("Width = 0.0 (item width)"));
    ctx.pop_item_width();

    let guide_bot_y = ctx.get_cursor_screen_pos().y;

    if state.width_show_guides {
        let origin_x = ctx.current_window().work_rect.min.x - ctx.current_window().scroll.x;
        let guide_x = origin_x + effective_w;
        buf.clear();
        let _ = write!(buf, "{effective_w:.0}px");
        draw_vertical_ruler(ctx, guide_x, guide_top_y, guide_bot_y, COL_GUIDE_CYAN, buf.as_str());
        if active_push_w < 0.0 {
            draw_vertical_ruler(ctx, work_max_x, guide_top_y, guide_bot_y, COL_GUIDE_RED, "work.max");
        }
    }

    // Standard Dear ImGui fixed / relative comparison matrix.
    separator_text(ctx, "PushItemWidth Comparison Matrix");

    let font_sz = ctx.fonts.font_size;
    let matrix: [(&str, f32); 3] = [
        ("font_size * 12", font_sz * 12.0),
        ("Fixed 100px", 100.0),
        ("Right margin -120px", -120.0),
    ];

    for (idx, (tag, w)) in matrix.iter().enumerate() {
        ctx.push_id_int(idx as i32);
        ctx.push_item_width(*w);
        let measured = ctx.calc_item_width();
        buf.clear();
        let _ = write!(buf, "{tag} ({measured:.0}px)");
        slider_float(ctx, buf.as_str(), &mut state.width_float_val, 0.0, 1.0);
        ctx.pop_item_width();
        ctx.pop_id();
    }

    // Nested push/pop stack demonstration.
    separator_text(ctx, "Nested Stack & SetNextItemWidth");
    ctx.push_item_width(220.0);
    input_float(ctx, "Outer 220px", &mut state.width_drag_val, 0.25);
    ctx.push_item_width(110.0);
    input_int(ctx, "Inner 110px", &mut state.width_slider_int, 1);
    ctx.pop_item_width();
    input_float(ctx, "Restored 220px", &mut state.width_drag_val, 0.25);
    ctx.pop_item_width();

    if state.width_show_next_item_demo {
        ctx.set_next_item_width(140.0);
        slider_float(ctx, "One-shot width", &mut state.width_next_override, 40.0, 320.0);
        ctx.set_next_item_width(state.width_next_override);
        slider_float(ctx, "NextItemWidth applied", &mut state.width_float_val, 0.0, 1.0);
        slider_float(ctx, "Reverts to default", &mut state.width_float_val, 0.0, 1.0);
    }

    buf.clear();
    let _ = write!(
        buf,
        "Mode: {} | arg={active_push_w:.1} | calc_item_width()={effective_w:.1}px | avail.x={avail_w:.1}px",
        state.width_mode.label()
    );
    text_disabled(ctx, buf.as_str());
}

// ---------------------------------------------------------------------------
// 3. Basic Horizontal Layout Demo (imgui_demo.cpp: "Basic Horizontal Layout")
// ---------------------------------------------------------------------------

/// Renders the **Basic Horizontal Layout** section matching `imgui_demo.cpp`:
/// - Inline text + `same_line()` / `same_line_ex(offset, spacing)` controls
/// - Manual wrapping using `get_item_rect_max().x` vs window right edge
/// - Alignment presets (`Left`, `Offset`, `Center`, `Right`)
/// - `spacing()`, `dummy()`, `new_line()`, and `indent()` / `unindent()`
pub fn show_basic_horizontal_layout_demo(ctx: &mut Context, state: &mut LayoutGalleryState) {
    let mut buf = StackFmt::<128>::new();

    help_marker(
        ctx,
        "Call same_line() between items to lay them out horizontally. Use \
         same_line_ex(offset, spacing) for columnar offsets or custom gaps.",
    );
    ctx.same_line();
    text_disabled(ctx, "same_line / wrapping / indent / dummy");

    // Basic same_line row.
    separator_text(ctx, "Inline SameLine() Rows");
    text_unformatted(ctx, "Two items:");
    ctx.same_line();
    if button(ctx, "Button A") {
        state.h_button_clicks = state.h_button_clicks.saturating_add(1);
    }
    ctx.same_line();
    if button(ctx, "Button B") {
        state.h_button_clicks = state.h_button_clicks.saturating_add(1);
    }

    // Loop of numbered inline buttons.
    for i in 0..4 {
        if i > 0 {
            ctx.same_line();
        }
        buf.clear();
        let _ = write!(buf, "Item {i}");
        if button(ctx, buf.as_str()) {
            state.h_button_clicks = state.h_button_clicks.saturating_add(1);
        }
    }

    // Inline checkboxes & radio buttons.
    checkbox_flags(ctx, "Flag A", &mut state.h_checkbox_flags, 1 << 0);
    ctx.same_line();
    checkbox_flags(ctx, "Flag B", &mut state.h_checkbox_flags, 1 << 1);
    ctx.same_line();
    checkbox_flags(ctx, "Flag C", &mut state.h_checkbox_flags, 1 << 2);

    radio_button_int(ctx, "Radio 0", &mut state.h_radio_choice, 0);
    ctx.same_line();
    radio_button_int(ctx, "Radio 1", &mut state.h_radio_choice, 1);
    ctx.same_line();
    radio_button_int(ctx, "Radio 2", &mut state.h_radio_choice, 2);

    // Offset & alignment controls.
    separator_text(ctx, "Offset, Spacing & Alignment");
    for (idx, preset) in [
        DemoAlignmentPreset::Left,
        DemoAlignmentPreset::OffsetColumns,
        DemoAlignmentPreset::Centered,
        DemoAlignmentPreset::Right,
    ]
    .into_iter()
    .enumerate()
    {
        if idx > 0 {
            ctx.same_line();
        }
        if radio_button_int(ctx, preset.label(), &mut state.h_alignment_idx, idx as i32) {
            state.h_alignment = preset;
        }
    }
    state.sync_enums_from_indices();

    ctx.set_next_item_width(130.0);
    slider_float(ctx, "Offset X##hl", &mut state.h_same_line_offset, 0.0, 260.0);
    ctx.same_line();
    ctx.set_next_item_width(130.0);
    slider_float(ctx, "Spacing X##hl", &mut state.h_same_line_spacing, 0.0, 32.0);
    ctx.same_line();
    checkbox(ctx, "Show ruler", &mut state.h_show_offset_ruler);

    let avail_w = ctx.get_content_region_avail().x;
    let btn_w = 66.0;
    let gap = state.h_same_line_spacing;
    let cluster_w = btn_w * 3.0 + gap * 2.0;
    let start_pos = ctx.get_cursor_screen_pos();
    let row_start_offset = compute_row_start_offset(avail_w, cluster_w, state.h_alignment);

    if state.h_alignment == DemoAlignmentPreset::OffsetColumns {
        if button_ex(ctx, "Col 0", Vec2::new(btn_w, 0.0)) {
            state.h_button_clicks = state.h_button_clicks.saturating_add(1);
        }
        ctx.same_line_ex(state.h_same_line_offset, gap);
        if button_ex(ctx, "Col 1", Vec2::new(btn_w, 0.0)) {
            state.h_button_clicks = state.h_button_clicks.saturating_add(1);
        }
        ctx.same_line_ex(state.h_same_line_offset * 2.0, gap);
        if button_ex(ctx, "Col 2", Vec2::new(btn_w, 0.0)) {
            state.h_button_clicks = state.h_button_clicks.saturating_add(1);
        }
    } else {
        if row_start_offset > 0.0 {
            ctx.set_cursor_screen_pos(Vec2::new(start_pos.x + row_start_offset, start_pos.y));
        }
        for i in 0..3 {
            if i > 0 {
                ctx.same_line_ex(0.0, gap);
            }
            buf.clear();
            let _ = write!(buf, "Btn {i}");
            if button_ex(ctx, buf.as_str(), Vec2::new(btn_w, 0.0)) {
                state.h_button_clicks = state.h_button_clicks.saturating_add(1);
            }
        }
    }
    state.telemetry.horizontal_row_end_x = ctx.get_item_rect_max().x;

    if state.h_show_offset_ruler {
        let ruler_x = start_pos.x + state.h_same_line_offset;
        buf.clear();
        let _ = write!(buf, "x={:.0}", state.h_same_line_offset);
        draw_vertical_ruler(
            ctx,
            ruler_x,
            start_pos.y - 4.0,
            ctx.get_item_rect_max().y + 4.0,
            COL_GUIDE_MAGENTA,
            buf.as_str(),
        );
    }

    // Manual horizontal wrapping grid.
    separator_text(ctx, "Manual Horizontal Wrapping");
    checkbox(ctx, "Auto-wrap row", &mut state.h_wrap_enabled);
    ctx.same_line();
    ctx.set_next_item_width(140.0);
    slider_float(ctx, "Wrap width", &mut state.h_wrap_width, 160.0, 560.0);
    ctx.same_line();
    ctx.set_next_item_width(100.0);
    slider_int(ctx, "Count", &mut state.h_compact_button_count, 4, 24);

    let wrap_limit_x = ctx.get_cursor_screen_pos().x + state.h_wrap_width.min(avail_w);
    let tile_sz = Vec2::new(42.0, 26.0);
    let sp_x = ctx.style.item_spacing.x;
    let mut wrap_count = 0_u32;
    let grid_top_y = ctx.get_cursor_screen_pos().y;

    for i in 0..state.h_compact_button_count.max(1) {
        buf.clear();
        let _ = write!(buf, "{i:02}");
        if button_ex(ctx, buf.as_str(), tile_sz) {
            state.h_button_clicks = state.h_button_clicks.saturating_add(1);
        }
        let last_x2 = ctx.get_item_rect_max().x;
        let next_x2 = last_x2 + sp_x + tile_sz.x;
        if i + 1 < state.h_compact_button_count {
            if state.h_wrap_enabled && next_x2 >= wrap_limit_x {
                wrap_count += 1;
            } else {
                ctx.same_line();
            }
        }
    }
    state.telemetry.horizontal_row_wrap_count = wrap_count;
    if state.h_show_offset_ruler && state.h_wrap_enabled {
        draw_vertical_ruler(
            ctx,
            wrap_limit_x,
            grid_top_y,
            ctx.get_item_rect_max().y,
            COL_GUIDE_AMBER,
            "wrap",
        );
    }

    // Spacing, dummy, new_line, indent/unindent.
    separator_text(ctx, "Spacing, Dummy & Indent");
    checkbox(ctx, "Use Dummy spacer", &mut state.h_use_dummy_spacer);
    ctx.same_line();
    checkbox(ctx, "Custom Indent", &mut state.h_apply_custom_indent);
    ctx.same_line();
    ctx.set_next_item_width(110.0);
    slider_float(ctx, "Indent W", &mut state.h_indent_width, 8.0, 72.0);

    let left_start = button(ctx, "Left Edge");
    if left_start {
        state.h_button_clicks = state.h_button_clicks.saturating_add(1);
    }
    if state.h_use_dummy_spacer {
        ctx.same_line();
        let d_pos = ctx.get_cursor_screen_pos();
        ctx.dummy(state.h_dummy_size);
        let d_rect = Rect::from_pos_size(d_pos, state.h_dummy_size);
        draw_rect_outline(ctx, d_rect, COL_GUIDE_MUTED, 1.0);
        ctx.same_line();
    } else {
        ctx.same_line();
    }
    if button(ctx, "After Spacer") {
        state.h_button_clicks = state.h_button_clicks.saturating_add(1);
    }

    ctx.spacing();
    ctx.new_line();

    let indent_w = if state.h_apply_custom_indent {
        state.h_indent_width
    } else {
        0.0
    };
    ctx.indent(indent_w);
    text_unformatted(ctx, "Indented level 1");
    ctx.indent(indent_w);
    text_colored(ctx, COL_GUIDE_GREEN, "Indented level 2 (nested)");
    ctx.unindent(indent_w);
    text_unformatted(ctx, "Back at level 1");
    ctx.unindent(indent_w);

    buf.clear();
    let _ = write!(
        buf,
        "Clicks: {} | Flags: 0b{:03b} | Wraps: {} | Row end X: {:.0}",
        state.h_button_clicks,
        state.h_checkbox_flags & 0b111,
        state.telemetry.horizontal_row_wrap_count,
        state.telemetry.horizontal_row_end_x
    );
    text_disabled(ctx, buf.as_str());
}

// ---------------------------------------------------------------------------
// 4. Groups Demo (imgui_demo.cpp: "Groups")
// ---------------------------------------------------------------------------

/// Renders the **Groups** section matching `imgui_demo.cpp`:
/// - `begin_group()` / `end_group()` wrapping multi-row sub-layouts as one
///   logical item so `same_line()` aligns adjacent vertical columns
/// - Sparkline plot + compact micro buttons inside the middle group
/// - Optional nested group demonstrating stacked cursor & indent isolation
/// - Debug bounding-box overlays around `get_item_rect_min()/max()`
pub fn show_groups_demo(ctx: &mut Context, state: &mut LayoutGalleryState) {
    let mut buf = StackFmt::<128>::new();

    help_marker(
        ctx,
        "Using begin_group() / end_group() locks the horizontal starting \
         position and merges all enclosed items into a single bounding \
         rectangle for same_line(), hovering, and tooltips.",
    );
    ctx.same_line();
    checkbox(ctx, "Show group bounds", &mut state.group_show_bounds);
    ctx.same_line();
    checkbox(ctx, "Show inner bounds", &mut state.group_show_inner_bounds);
    ctx.same_line();
    checkbox(ctx, "Nested group", &mut state.group_nested_enabled);

    ctx.set_next_item_width(140.0);
    slider_float(ctx, "Group width", &mut state.group_custom_width, 100.0, 240.0);

    separator_text(ctx, "Side-by-Side Groups");

    let gw = state.group_custom_width;

    // --- Group 1 (left vertical form stack) ---
    ctx.begin_group();
    ctx.push_item_width(gw);
    if button_ex(ctx, "AAA", Vec2::new(gw * 0.48, 0.0)) {
        state.group_selection = 0;
    }
    ctx.same_line();
    if button_ex(ctx, "BBB", Vec2::new(gw * 0.48, 0.0)) {
        state.group_selection = 1;
    }
    checkbox(ctx, "Option A", &mut state.group_checkbox_a);
    checkbox(ctx, "Option B", &mut state.group_checkbox_b);
    drag_float(ctx, "##grp_drag", &mut state.group_drag_value, 0.1, -10.0, 10.0);
    input_text(ctx, "##grp_input", &mut state.group_input_text, 64);

    let preview = DEMO_GROUP_ITEMS
        .get(state.group_selection)
        .copied()
        .unwrap_or(DEMO_GROUP_ITEMS[0]);
    if begin_combo(ctx, "##grp_combo", preview) {
        for (i, item) in DEMO_GROUP_ITEMS.iter().enumerate() {
            if selectable(ctx, item, state.group_selection == i) {
                state.group_selection = i;
            }
        }
        end_combo(ctx);
    }
    ctx.pop_item_width();
    ctx.end_group();

    let left_rect = Rect::new(ctx.get_item_rect_min(), ctx.get_item_rect_max());
    state.group_last_rect = left_rect;
    state.telemetry.group_left_rect = left_rect;
    if state.group_show_bounds {
        draw_rect_outline(ctx, left_rect, COL_GUIDE_GREEN, 1.0);
    }

    // --- Group 2 (middle plot + micro buttons + submit) ---
    ctx.same_line_ex(0.0, 16.0);
    ctx.begin_group();
    let plot_h = ctx.get_frame_height() * 2.5;
    plot_lines(
        ctx,
        "##grp_plot",
        &DEMO_GROUP_PLOT_VALUES,
        Some("Values"),
        0.0,
        1.0,
        Vec2::new(gw, plot_h),
    );
    ctx.same_line();
    // Place mini vertical bar stack next to plot.
    ctx.end_group();
    let mid_rect = Rect::new(ctx.get_item_rect_min(), ctx.get_item_rect_max());
    state.telemetry.group_middle_rect = mid_rect;
    if state.group_show_bounds {
        draw_rect_outline(ctx, mid_rect, COL_GUIDE_CYAN, 1.0);
    }

    // --- Group 3 (right column with optional nested group) ---
    ctx.same_line_ex(0.0, 16.0);
    ctx.begin_group();
    text_unformatted(ctx, "Right Group");
    let mut inner_rect = Rect::ZERO;
    if state.group_nested_enabled {
        ctx.begin_group();
        ctx.indent(10.0);
        for (i, label) in DEMO_GROUP_ITEMS.iter().enumerate() {
            if selectable_ex(ctx, label, state.group_selection == i, Vec2::new(gw * 0.85, 0.0)) {
                state.group_selection = i;
            }
        }
        ctx.unindent(10.0);
        ctx.end_group();
        inner_rect = Rect::new(ctx.get_item_rect_min(), ctx.get_item_rect_max());
    } else {
        ctx.push_item_width(gw * 0.85);
        slider_float(ctx, "##grp_slider", &mut state.group_slider_value, 0.0, 1.0);
        ctx.pop_item_width();
    }

    let action_w = gw * 0.85;
    if button_ex(ctx, "Submit Group", Vec2::new(action_w, 0.0)) {
        state.group_submit_clicks = state.group_submit_clicks.saturating_add(1);
    }
    ctx.end_group();

    let right_rect = Rect::new(ctx.get_item_rect_min(), ctx.get_item_rect_max());
    state.group_right_last_rect = right_rect;
    state.telemetry.group_right_rect = right_rect;
    if state.group_show_bounds {
        draw_rect_outline(ctx, right_rect, COL_GUIDE_AMBER, 1.0);
    }
    if state.group_show_inner_bounds && state.group_nested_enabled {
        draw_rect_outline(ctx, inner_rect, COL_GUIDE_MAGENTA, 1.0);
    }

    // Group bounds readout below the horizontal block.
    separator(ctx);
    fmt_rect_summary(&mut buf, "Left", left_rect);
    text_disabled(ctx, buf.as_str());
    fmt_rect_summary(&mut buf, "Middle", mid_rect);
    text_disabled(ctx, buf.as_str());
    fmt_rect_summary(&mut buf, "Right", right_rect);
    text_disabled(ctx, buf.as_str());
    buf.clear();
    let _ = write!(
        buf,
        "Selected: {} ({}) | Submit clicks: {}",
        state.group_selection, preview, state.group_submit_clicks
    );
    text_disabled(ctx, buf.as_str());
}

// ---------------------------------------------------------------------------
// 5. Text Baseline Alignment Demo (imgui_demo.cpp: "Text baseline alignment")
// ---------------------------------------------------------------------------

/// Renders the **Text baseline alignment** section matching `imgui_demo.cpp`:
/// - Unaligned vs `align_text_to_frame_padding()` comparison rows
/// - Interactive `StyleVar::FramePadding` slider exaggerating baseline offsets
/// - Mixed inline widgets (`text`, `button`, `small_button`, `checkbox`,
///   `radio_button_int`, `input_text`, `slider_float`)
/// - Optional horizontal guide lines confirming baseline alignment deltas
pub fn show_text_baseline_alignment_demo(ctx: &mut Context, state: &mut LayoutGalleryState) {
    let mut buf = StackFmt::<128>::new();

    help_marker(
        ctx,
        "Plain text has zero frame padding, whereas framed widgets (buttons, \
         inputs, sliders) add FramePadding.y above and below text. Call \
         align_text_to_frame_padding() before text on a mixed row to match \
         baselines.",
    );
    ctx.same_line();
    checkbox(ctx, "Show baseline guides", &mut state.baseline_show_guides);
    ctx.same_line();
    checkbox(ctx, "Mixed widgets", &mut state.baseline_include_mixed_widgets);
    ctx.same_line();
    checkbox(ctx, "Bullets & trees", &mut state.baseline_include_bullets);

    ctx.set_next_item_width(180.0);
    slider_float(
        ctx,
        "Demo FramePadding.y",
        &mut state.baseline_frame_padding_y,
        0.0,
        14.0,
    );

    let custom_fp = Vec2::new(ctx.style.frame_padding.x, state.baseline_frame_padding_y);
    ctx.push_style_var_vec2(StyleVar::FramePadding, custom_fp);

    let row_x_min = ctx.get_cursor_screen_pos().x;
    let row_x_max = row_x_min + ctx.get_content_region_avail().x.min(460.0);

    // Row 1: unaligned baseline comparison.
    separator_text(ctx, "Unaligned vs Aligned Baseline");
    text_unformatted(ctx, "Unaligned:");
    let unaligned_text_y = ctx.get_item_rect_min().y;
    ctx.same_line();
    let _ = button(ctx, "Button A");
    let unaligned_btn_y = ctx.get_item_rect_min().y + custom_fp.y;
    if state.baseline_include_small_buttons {
        ctx.same_line();
        let _ = small_button(ctx, "Small");
    }

    state.telemetry.baseline_unaligned_text_y = unaligned_text_y;
    state.telemetry.baseline_unaligned_btn_y = unaligned_btn_y;
    if state.baseline_show_guides {
        draw_horizontal_guide(ctx, row_x_min, row_x_max, unaligned_text_y, COL_GUIDE_RED, "text");
        draw_horizontal_guide(ctx, row_x_min, row_x_max, unaligned_btn_y, COL_GUIDE_CYAN, "btn");
    }

    // Row 2: properly aligned baseline via align_text_to_frame_padding().
    let aligned_row_top_y = ctx.get_cursor_screen_pos().y;
    align_text_to_frame_padding(ctx);
    text_unformatted(ctx, "Aligned:  ");
    let aligned_text_y = ctx.get_item_rect_min().y;
    ctx.same_line();
    let cur_x = ctx.get_cursor_screen_pos().x;
    ctx.set_cursor_screen_pos(Vec2::new(cur_x, aligned_row_top_y));
    let _ = button(ctx, "Button B");
    let aligned_btn_y = ctx.get_item_rect_min().y + custom_fp.y;
    if state.baseline_include_small_buttons {
        ctx.same_line();
        let small_x = ctx.get_cursor_screen_pos().x;
        ctx.set_cursor_screen_pos(Vec2::new(small_x, aligned_row_top_y));
        let _ = small_button(ctx, "Small##aligned");
    }

    state.baseline_last_text_y = aligned_text_y;
    state.baseline_last_button_y = aligned_btn_y;
    state.telemetry.baseline_aligned_text_y = aligned_text_y;
    state.telemetry.baseline_aligned_btn_y = aligned_btn_y;
    if state.baseline_show_guides {
        draw_horizontal_guide(
            ctx,
            row_x_min,
            row_x_max,
            aligned_text_y,
            COL_GUIDE_GREEN,
            "aligned",
        );
    }

    // Row 3: mixed interactive widgets on one row.
    if state.baseline_include_mixed_widgets {
        separator_text(ctx, "Mixed Inline Widget Row");
        let mixed_top_y = ctx.get_cursor_screen_pos().y;
        align_text_to_frame_padding(ctx);
        text_unformatted(ctx, "Label:");
        ctx.same_line();
        let next_x = ctx.get_cursor_screen_pos().x;
        ctx.set_cursor_screen_pos(Vec2::new(next_x, mixed_top_y));
        checkbox(ctx, "Check", &mut state.baseline_checkbox_val);
        ctx.same_line();
        radio_button_int(ctx, "Opt", &mut state.baseline_radio_val, 1);
        ctx.same_line();
        ctx.set_next_item_width(90.0);
        input_text(ctx, "##bl_inp", &mut state.baseline_input_val, 32);
        ctx.same_line();
        ctx.set_next_item_width(90.0);
        slider_float(ctx, "##bl_sld", &mut state.baseline_slider_val, 0.0, 1.0);
    }

    // Row 4: bullets and tree nodes next to framed buttons.
    if state.baseline_include_bullets {
        separator_text(ctx, "Bullets & Tree Nodes");
        let bullet_top_y = ctx.get_cursor_screen_pos().y;
        align_text_to_frame_padding(ctx);
        bullet_text(ctx, "Bullet aligned to frame");
        ctx.same_line();
        let next_x = ctx.get_cursor_screen_pos().x;
        ctx.set_cursor_screen_pos(Vec2::new(next_x, bullet_top_y));
        let _ = button(ctx, "Action");

        let open = tree_node_ex(ctx, "TreeNode baseline check", state.baseline_tree_open);
        state.baseline_tree_open = open;
        if open {
            let child_top_y = ctx.get_cursor_screen_pos().y;
            align_text_to_frame_padding(ctx);
            text_unformatted(ctx, "Child item");
            ctx.same_line();
            let child_x = ctx.get_cursor_screen_pos().x;
            ctx.set_cursor_screen_pos(Vec2::new(child_x, child_top_y));
            let _ = small_button(ctx, "Edit");
            if tree_node(ctx, "Nested leaf") {
                text_disabled(ctx, "Inside nested node");
                tree_pop(ctx);
            }
            tree_pop(ctx);
        }
    }

    ctx.pop_style_var(1);

    let unaligned_delta = (unaligned_btn_y - unaligned_text_y).abs();
    let aligned_delta = (aligned_btn_y - aligned_text_y).abs();
    buf.clear();
    let _ = write!(
        buf,
        "FramePadding.y={:.1} | unaligned delta={unaligned_delta:.1}px | aligned delta={aligned_delta:.1}px",
        state.baseline_frame_padding_y
    );
    text_disabled(ctx, buf.as_str());
}

// ---------------------------------------------------------------------------
// 6. Scrolling Demo (imgui_demo.cpp: "Scrolling")
// ---------------------------------------------------------------------------

/// Renders the **Scrolling** section matching `imgui_demo.cpp`:
/// - **Vertical Scrolling**: track line, `set_scroll_here_y_ex` ratios
///   (`0.0`, `0.5`, `1.0`), `set_scroll_from_pos_y_ex`, direct `set_scroll_y`,
///   and optional [`ListClipper`] mode
/// - **Horizontal Scrolling**: button strip with `HORIZONTAL_SCROLLBAR`,
///   track item, `set_scroll_here_x_ex`, `set_scroll_from_pos_x_ex`, and
///   direct `set_scroll_x`
/// - Live telemetry showing current scroll offsets and maximum scroll bounds
pub fn show_scrolling_demo(ctx: &mut Context, state: &mut LayoutGalleryState) {
    let mut buf = StackFmt::<128>::new();

    help_marker(
        ctx,
        "Scroll setters write to Window::scroll_target and resolve cleanly on \
         the next frame inside scroll_api::apply_scroll_target(). Ratios map \
         0.0=top/left, 0.5=center, 1.0=bottom/right.",
    );
    ctx.same_line();
    checkbox(ctx, "Disable Mouse Wheel##scr", &mut state.scroll_disable_mouse_wheel);
    ctx.same_line();
    checkbox(ctx, "Extra padding##scr", &mut state.scroll_enable_extra_padding);
    ctx.same_line();
    checkbox(ctx, "Use ListClipper##scr", &mut state.scroll_use_list_clipper);

    // --- Vertical scrolling controls ---
    separator_text(ctx, "Vertical Scrolling");

    let line_count = state.scroll_log_lines.clamp(10, 500);
    state.scroll_log_lines = line_count;
    let track_line = state.scroll_track_line.clamp(0, line_count - 1);
    state.scroll_track_line = track_line;

    checkbox(ctx, "Track line", &mut state.scroll_enable_track_line);
    ctx.same_line();
    ctx.set_next_item_width(100.0);
    slider_int(ctx, "Line##scr_v", &mut state.scroll_track_line, 0, line_count - 1);
    ctx.same_line();
    ctx.set_next_item_width(100.0);
    slider_float(ctx, "Ratio Y", &mut state.scroll_center_ratio_y, 0.0, 1.0);

    if small_button(ctx, "Top (0.0)") {
        state.scroll_center_ratio_y = 0.0;
        state.scroll_force_here_y = true;
        state.scroll_last_command = DemoScrollCommand::HereY;
    }
    ctx.same_line();
    if small_button(ctx, "Center (0.5)") {
        state.scroll_center_ratio_y = 0.5;
        state.scroll_force_here_y = true;
        state.scroll_last_command = DemoScrollCommand::HereY;
    }
    ctx.same_line();
    if small_button(ctx, "Bottom (1.0)") {
        state.scroll_center_ratio_y = 1.0;
        state.scroll_force_here_y = true;
        state.scroll_last_command = DemoScrollCommand::HereY;
    }
    ctx.same_line();
    if small_button(ctx, "ScrollFromPosY") {
        state.scroll_apply_pos_y = true;
        state.scroll_last_command = DemoScrollCommand::FromPosY;
    }

    ctx.set_next_item_width(150.0);
    let max_v_hint = state.scroll_last_v_max_y.max(100.0);
    slider_float(ctx, "Direct Y", &mut state.scroll_manual_y, 0.0, max_v_hint);
    ctx.same_line();
    if small_button(ctx, "Apply Y") {
        state.scroll_apply_manual_y = true;
        state.scroll_last_command = DemoScrollCommand::DirectY;
    }

    let mut v_flags = WindowFlags::NONE;
    if state.scroll_disable_mouse_wheel {
        v_flags |= WindowFlags::NO_SCROLL_WITH_MOUSE;
    }
    if state.scroll_enable_extra_padding {
        ctx.push_style_var_vec2(StyleVar::WindowPadding, Vec2::new(16.0, 14.0));
    }

    let mut visible_count = 0_usize;
    let v_height = 170.0;
    if ctx.begin_child_ex("scrolling_region_v", Vec2::new(0.0, v_height), true, v_flags) {
        apply_pending_scroll_and_reset_cursor(ctx);

        let est_line_h = ctx.fonts.font_size + ctx.style.item_spacing.y;

        if state.scroll_apply_manual_y {
            set_scroll_y(ctx, state.scroll_manual_y);
            state.scroll_apply_manual_y = false;
            state.scroll_last_command = DemoScrollCommand::DirectY;
        } else if state.scroll_apply_pos_y {
            let local_y = track_line as f32 * est_line_h + ctx.style.window_padding.y;
            set_scroll_from_pos_y_ex(ctx, local_y, state.scroll_center_ratio_y);
            state.scroll_apply_pos_y = false;
            state.scroll_last_command = DemoScrollCommand::FromPosY;
        }

        if state.scroll_use_list_clipper {
            state.scroll_clipper.begin(ctx, line_count);
            if state.scroll_enable_track_line || state.scroll_force_here_y {
                state.scroll_clipper.include_item_by_index(track_line);
            }
            while state.scroll_clipper.step(ctx) {
                for line in state.scroll_clipper.display_start..state.scroll_clipper.display_end {
                    visible_count += 1;
                    buf.clear();
                    let _ = write!(buf, "{line:04}: scrolling log entry");
                    let is_tracked = line == track_line;
                    if is_tracked {
                        text_colored(ctx, COL_GUIDE_AMBER, buf.as_str());
                        if state.scroll_enable_track_line || state.scroll_force_here_y {
                            set_scroll_here_y_ex(ctx, state.scroll_center_ratio_y);
                            state.scroll_force_here_y = false;
                            state.scroll_last_command = DemoScrollCommand::HereY;
                        }
                    } else if selectable(ctx, buf.as_str(), state.scroll_selected_line == line) {
                        state.scroll_selected_line = line;
                        state.scroll_track_line = line;
                    }
                }
            }
            state.scroll_clipper.end(ctx);
        } else {
            for line in 0..line_count {
                visible_count += 1;
                buf.clear();
                let _ = write!(buf, "{line:04}: scrolling log entry");
                let is_tracked = line == track_line;
                if is_tracked {
                    text_colored(ctx, COL_GUIDE_AMBER, buf.as_str());
                    if state.scroll_enable_track_line || state.scroll_force_here_y {
                        set_scroll_here_y_ex(ctx, state.scroll_center_ratio_y);
                        state.scroll_force_here_y = false;
                        state.scroll_last_command = DemoScrollCommand::HereY;
                    }
                } else if selectable(ctx, buf.as_str(), state.scroll_selected_line == line) {
                    state.scroll_selected_line = line;
                    state.scroll_track_line = line;
                }
            }
        }

        let sy = get_scroll_y(ctx);
        let smy = get_scroll_max_y(ctx);
        state.scroll_last_v_y = sy;
        state.scroll_last_v_max_y = smy;
        state.telemetry.scroll_v_y = sy;
        state.telemetry.scroll_v_max_y = smy;
        state.telemetry.scroll_v_visible_items = visible_count;
    }
    ctx.end_child();
    if state.scroll_enable_extra_padding {
        ctx.pop_style_var(1);
    }

    // --- Horizontal scrolling controls ---
    separator_text(ctx, "Horizontal Scrolling");

    let btn_count = state.scroll_horizontal_buttons.clamp(4, 60);
    state.scroll_horizontal_buttons = btn_count;
    let track_item = state.scroll_track_item.clamp(0, btn_count - 1);
    state.scroll_track_item = track_item;

    checkbox(ctx, "Track item", &mut state.scroll_enable_track_item);
    ctx.same_line();
    ctx.set_next_item_width(100.0);
    slider_int(ctx, "Item##scr_h", &mut state.scroll_track_item, 0, btn_count - 1);
    ctx.same_line();
    ctx.set_next_item_width(100.0);
    slider_float(ctx, "Ratio X", &mut state.scroll_center_ratio_x, 0.0, 1.0);

    if small_button(ctx, "Left (0.0)") {
        state.scroll_center_ratio_x = 0.0;
        state.scroll_force_here_x = true;
        state.scroll_last_command = DemoScrollCommand::HereX;
    }
    ctx.same_line();
    if small_button(ctx, "Center X (0.5)") {
        state.scroll_center_ratio_x = 0.5;
        state.scroll_force_here_x = true;
        state.scroll_last_command = DemoScrollCommand::HereX;
    }
    ctx.same_line();
    if small_button(ctx, "Right (1.0)") {
        state.scroll_center_ratio_x = 1.0;
        state.scroll_force_here_x = true;
        state.scroll_last_command = DemoScrollCommand::HereX;
    }
    ctx.same_line();
    if small_button(ctx, "ScrollFromPosX") {
        state.scroll_apply_pos_x = true;
        state.scroll_last_command = DemoScrollCommand::FromPosX;
    }

    ctx.set_next_item_width(150.0);
    let max_h_hint = state.scroll_last_h_max_x.max(100.0);
    slider_float(ctx, "Direct X", &mut state.scroll_manual_x, 0.0, max_h_hint);
    ctx.same_line();
    if small_button(ctx, "Apply X") {
        state.scroll_apply_manual_x = true;
        state.scroll_last_command = DemoScrollCommand::DirectX;
    }

    let mut h_flags = WindowFlags::HORIZONTAL_SCROLLBAR | WindowFlags::ALWAYS_HORIZONTAL_SCROLLBAR;
    if state.scroll_disable_mouse_wheel {
        h_flags |= WindowFlags::NO_SCROLL_WITH_MOUSE;
    }

    let h_btn_w = 72.0;
    let h_height = ctx.get_frame_height() + ctx.style.window_padding.y * 2.0 + ctx.style.scrollbar_size + 6.0;
    if ctx.begin_child_ex("scrolling_region_h", Vec2::new(0.0, h_height), true, h_flags) {
        apply_pending_scroll_and_reset_cursor(ctx);

        if state.scroll_apply_manual_x {
            set_scroll_x(ctx, state.scroll_manual_x);
            state.scroll_apply_manual_x = false;
            state.scroll_last_command = DemoScrollCommand::DirectX;
        } else if state.scroll_apply_pos_x {
            let local_x =
                track_item as f32 * (h_btn_w + ctx.style.item_spacing.x) + ctx.style.window_padding.x;
            set_scroll_from_pos_x_ex(ctx, local_x, state.scroll_center_ratio_x);
            state.scroll_apply_pos_x = false;
            state.scroll_last_command = DemoScrollCommand::FromPosX;
        }

        for i in 0..btn_count {
            if i > 0 {
                ctx.same_line();
            }
            buf.clear();
            let _ = write!(buf, "Item {i:02}");
            let is_tracked = i == track_item;
            if is_tracked {
                ctx.push_style_color(Col::Button, Vec4::new(0.75, 0.52, 0.12, 1.0));
            }
            if button_ex(ctx, buf.as_str(), Vec2::new(h_btn_w, 0.0)) {
                state.scroll_selected_button = i;
                state.scroll_track_item = i;
            }
            if is_tracked {
                ctx.pop_style_color(1);
                if state.scroll_enable_track_item || state.scroll_force_here_x {
                    set_scroll_here_x_ex(ctx, state.scroll_center_ratio_x);
                    state.scroll_force_here_x = false;
                    state.scroll_last_command = DemoScrollCommand::HereX;
                }
            }
        }

        let sx = get_scroll_x(ctx);
        let smx = get_scroll_max_x(ctx);
        state.scroll_last_h_x = sx;
        state.scroll_last_h_max_x = smx;
        state.telemetry.scroll_h_x = sx;
        state.telemetry.scroll_h_max_x = smx;
    }
    ctx.end_child();

    buf.clear();
    let _ = write!(
        buf,
        "V: {:.0}/{:.0} ({visible_count}/{line_count} drawn) | H: {:.0}/{:.0} | Last cmd: {:?}",
        state.scroll_last_v_y,
        state.scroll_last_v_max_y,
        state.scroll_last_h_x,
        state.scroll_last_h_max_x,
        state.scroll_last_command
    );
    text_disabled(ctx, buf.as_str());
}

// ---------------------------------------------------------------------------
// 7. Clipping Demo (imgui_demo.cpp: "Clipping")
// ---------------------------------------------------------------------------

/// Renders the **Clipping** section matching `imgui_demo.cpp`:
/// - Interactive `Clip Size`, `Clip Offset`, `Intersect`, and nested inset
///   controls driving `DrawList::push_clip_rect` / `pop_clip_rect`
/// - Grid, circle markers, and overflowing text demonstrating exact hardware
///   scissor clipping and nested clip-rect intersection
/// - Child-window viewport clipping and fixed-width text clipping examples
pub fn show_clipping_demo(ctx: &mut Context, state: &mut LayoutGalleryState) {
    let mut buf = StackFmt::<128>::new();

    help_marker(
        ctx,
        "DrawList::push_clip_rect(min, max, intersect) pushes a GPU scissor \
         rectangle. Passing intersect=true intersects with the parent clip \
         rect so nested regions never bleed outside their host.",
    );
    ctx.same_line();
    checkbox(ctx, "Show clip outline", &mut state.clip_show_rect);
    ctx.same_line();
    checkbox(ctx, "Intersect parent", &mut state.clip_intersect);
    ctx.same_line();
    checkbox(ctx, "Nested clip", &mut state.clip_nested_enabled);
    ctx.same_line();
    checkbox(ctx, "Markers", &mut state.clip_draw_markers);

    ctx.set_next_item_width(120.0);
    slider_float(ctx, "Clip W", &mut state.clip_size.x, 20.0, 280.0);
    ctx.same_line();
    ctx.set_next_item_width(120.0);
    slider_float(ctx, "Clip H", &mut state.clip_size.y, 20.0, 180.0);

    ctx.set_next_item_width(120.0);
    slider_float(ctx, "Offset X##clip", &mut state.clip_offset.x, -40.0, 200.0);
    ctx.same_line();
    ctx.set_next_item_width(120.0);
    slider_float(ctx, "Offset Y##clip", &mut state.clip_offset.y, -40.0, 120.0);

    if state.clip_nested_enabled {
        ctx.set_next_item_width(140.0);
        slider_float(ctx, "Nested inset", &mut state.clip_nested_inset, 0.0, 60.0);
    }

    separator_text(ctx, "DrawList PushClipRect Canvas");

    let canvas_w = ctx.get_content_region_avail().x.clamp(160.0, 380.0);
    let canvas_h = 156.0;
    let canvas_pos = ctx.get_cursor_screen_pos();
    let canvas_rect = Rect::from_pos_size(canvas_pos, Vec2::new(canvas_w, canvas_h));

    // Reserve canvas area for interaction & layout advancement.
    let _ = invisible_button(
        ctx,
        "clip_canvas",
        Vec2::new(canvas_w, canvas_h),
        ButtonFlags::NONE,
    );

    let outer_clip = Rect::from_pos_size(canvas_pos + state.clip_offset, state.clip_size);
    let inset = state.clip_nested_inset.max(0.0);
    let inner_raw = Rect::from_coords(
        outer_clip.min.x + inset,
        outer_clip.min.y + inset,
        (outer_clip.max.x - inset).max(outer_clip.min.x + inset),
        (outer_clip.max.y - inset).max(outer_clip.min.y + inset),
    );
    let intersected = if state.clip_intersect {
        safe_rect_intersect(canvas_rect, outer_clip)
    } else {
        outer_clip
    };
    let final_inner = if state.clip_nested_enabled {
        safe_rect_intersect(intersected, inner_raw)
    } else {
        intersected
    };

    state.clip_last_outer_rect = outer_clip;
    state.clip_last_inner_rect = final_inner;
    state.telemetry.clip_outer_rect = outer_clip;
    state.telemetry.clip_inner_rect = final_inner;
    state.telemetry.clip_intersection_rect = safe_rect_intersect(canvas_rect, final_inner);

    let dl_idx = ctx.current_window().draw_list_idx;
    let cmds_before = ctx.draw_lists[dl_idx].cmd_buffer.len();

    // Unclipped canvas backdrop & subtle guide grid.
    ctx.draw_lists[dl_idx].add_rect_filled(canvas_rect.min, canvas_rect.max, im_col32(28, 32, 40, 255));
    if state.clip_show_overflow_guides {
        ctx.draw_lists[dl_idx].add_rect(canvas_rect.min, canvas_rect.max, COL_GUIDE_MUTED);
    }

    // Push outer clip rect and render high-contrast overflowing grid + text.
    ctx.draw_lists[dl_idx].push_clip_rect(outer_clip.min, outer_clip.max, state.clip_intersect);

    let cols = state.clip_grid_cols.clamp(2, 16) as usize;
    let rows = state.clip_grid_rows.clamp(2, 12) as usize;
    let cell_w = canvas_w / cols as f32;
    let cell_h = canvas_h / rows as f32;
    for r in 0..rows {
        for c in 0..cols {
            let p_min = Vec2::new(canvas_pos.x + c as f32 * cell_w, canvas_pos.y + r as f32 * cell_h);
            let p_max = Vec2::new(p_min.x + cell_w - 1.0, p_min.y + cell_h - 1.0);
            let shade = if (r + c) % 2 == 0 {
                im_col32(55, 95, 145, 220)
            } else {
                im_col32(45, 70, 110, 220)
            };
            ctx.draw_lists[dl_idx].add_rect_filled(p_min, p_max, shade);
        }
    }

    // Overflowing single-line sample text across the canvas.
    let txt_pos = Vec2::new(canvas_pos.x + 8.0, canvas_pos.y + 16.0);
    ctx.draw_lists[dl_idx].add_text_with_atlas(
        &ctx.fonts,
        txt_pos,
        im_col32(245, 248, 255, 255),
        &state.clip_text_sample,
    );

    if state.clip_nested_enabled {
        ctx.draw_lists[dl_idx].push_clip_rect(inner_raw.min, inner_raw.max, true);
        // Highlighted diagonal stripes / circles only visible inside inner intersection.
        if state.clip_draw_markers {
            let center = canvas_rect.center();
            ctx.draw_lists[dl_idx].add_circle_filled(center, 36.0, im_col32(235, 130, 50, 220));
            ctx.draw_lists[dl_idx].add_circle(center, 48.0, COL_GUIDE_AMBER);
        }
        ctx.draw_lists[dl_idx].add_text_with_atlas(
            &ctx.fonts,
            Vec2::new(canvas_pos.x + 20.0, canvas_pos.y + canvas_h * 0.55),
            im_col32(255, 235, 150, 255),
            "INNER NESTED CLIP",
        );
        ctx.draw_lists[dl_idx].pop_clip_rect();
    } else if state.clip_draw_markers {
        let center = canvas_rect.center();
        ctx.draw_lists[dl_idx].add_circle_filled(center, 30.0, im_col32(90, 200, 140, 220));
    }

    ctx.draw_lists[dl_idx].pop_clip_rect();

    if state.clip_show_rect {
        draw_rect_outline(ctx, outer_clip, COL_GUIDE_MAGENTA, 1.5);
        if state.clip_nested_enabled {
            draw_rect_outline(ctx, inner_raw, COL_GUIDE_AMBER, 1.0);
        }
    }

    let cmds_after = ctx.draw_lists[dl_idx].cmd_buffer.len();
    let cmds_delta = cmds_after.saturating_sub(cmds_before);
    state.clip_last_draw_cmds = cmds_delta;
    state.telemetry.clip_draw_cmds_delta = cmds_delta;

    // Clipped text input & multi-line widget showcase.
    separator_text(ctx, "Widget & Child Viewport Clipping");
    ctx.set_next_item_width(280.0);
    input_text(ctx, "Clipped text", &mut state.clip_text_sample, 128);
    input_text_multiline(
        ctx,
        "Multiline clip",
        &mut state.clip_multiline_sample,
        Vec2::new(280.0, 58.0),
        256,
        InputTextFlags::NONE,
    );

    checkbox(ctx, "Show child clip viewport", &mut state.clip_use_child_region);
    if state.clip_use_child_region {
        let vp_sz = Vec2::new(200.0, 68.0);
        if ctx.begin_child_ex("clip_child_vp", vp_sz, true, WindowFlags::HORIZONTAL_SCROLLBAR) {
            if button_ex(ctx, "Wide Button Overflowing Viewport", Vec2::new(320.0, 28.0)) {
                state.clip_button_clicks = state.clip_button_clicks.saturating_add(1);
            }
            text_wrapped(
                ctx,
                "Wrapped content clipped automatically by the child window scissor rectangle.",
            );
        }
        ctx.end_child();
    }

    fmt_rect_summary(&mut buf, "Outer", outer_clip);
    text_disabled(ctx, buf.as_str());
    fmt_rect_summary(&mut buf, "Inner", final_inner);
    text_disabled(ctx, buf.as_str());
    buf.clear();
    let _ = write!(
        buf,
        "DrawCmd delta: {cmds_delta} | Child clicks: {} | Intersect: {}",
        state.clip_button_clicks, state.clip_intersect
    );
    text_disabled(ctx, buf.as_str());
}

// ---------------------------------------------------------------------------
// 8. Top-Level Layout & Scrolling Gallery Entry Point
// ---------------------------------------------------------------------------

/// Renders all seven **Layout & Scrolling** gallery demos inside collapsing
/// headers matching the exact section hierarchy of `imgui_demo.cpp`.
pub fn show_layout_gallery_demo(ctx: &mut Context, state: &mut LayoutGalleryState) {
    let mut buf = StackFmt::<160>::new();

    if small_button(ctx, "Expand All") {
        state.set_all_sections_open(true);
    }
    ctx.same_line();
    if small_button(ctx, "Collapse All") {
        state.set_all_sections_open(false);
    }
    ctx.same_line();
    if small_button(ctx, "Reset Gallery") {
        state.reset();
    }
    ctx.same_line();
    checkbox(ctx, "Telemetry bar", &mut state.show_telemetry_bar);

    if state.show_telemetry_bar {
        buf.clear();
        let _ = write!(
            buf,
            "Frame {} | ChildY {:.0}/{:.0} | ItemW {:.0} | ScrollV {:.0}/{:.0} | ScrollH {:.0}/{:.0} | ClipCmds {}",
            state.telemetry.frames_rendered,
            state.telemetry.child_left_scroll_y,
            state.telemetry.child_left_scroll_max_y,
            state.telemetry.widgets_last_item_width,
            state.telemetry.scroll_v_y,
            state.telemetry.scroll_v_max_y,
            state.telemetry.scroll_h_x,
            state.telemetry.scroll_h_max_x,
            state.telemetry.clip_draw_cmds_delta
        );
        text_colored(ctx, im_col32(140, 200, 255, 255), buf.as_str());
    }

    let force_open = state.expand_all_cmd.take();

    macro_rules! gallery_section {
        ($label:expr, $id:expr, $field:ident, $fn_name:ident) => {
            if let Some(open) = force_open {
                let hdr_id = ctx.current_window().get_id_str($label);
                ctx.current_window_mut()
                    .state_storage
                    .set_bool(hdr_id, open);
            }
            let is_open = collapsing_header_ex(ctx, $label, state.$field);
            state.$field = is_open;
            if is_open {
                ctx.push_id_str($id);
                $fn_name(ctx, state);
                ctx.pop_id();
            }
        };
    }

    gallery_section!(
        "Child windows",
        "layout_child_windows",
        open_child_windows,
        show_child_windows_demo
    );
    gallery_section!(
        "Widgets Width",
        "layout_widgets_width",
        open_widgets_width,
        show_widgets_width_demo
    );
    gallery_section!(
        "Basic Horizontal Layout",
        "layout_basic_horizontal",
        open_basic_horizontal,
        show_basic_horizontal_layout_demo
    );
    gallery_section!(
        "Groups",
        "layout_groups",
        open_groups,
        show_groups_demo
    );
    gallery_section!(
        "Text baseline alignment",
        "layout_text_baseline",
        open_text_baseline,
        show_text_baseline_alignment_demo
    );
    gallery_section!(
        "Scrolling",
        "layout_scrolling",
        open_scrolling,
        show_scrolling_demo
    );
    gallery_section!(
        "Clipping",
        "layout_clipping",
        open_clipping,
        show_clipping_demo
    );

    // Compact summary of ListBox layout check for completeness with demo gallery.
    if state.open_widgets_width && begin_list_box(ctx, "##gallery_width_lb", Vec2::new(180.0, 56.0)) {
        for (i, label) in DEMO_COMBO_LABELS.iter().take(4).enumerate() {
            if selectable(ctx, label, state.width_combo_idx == i) {
                state.width_combo_idx = i;
            }
        }
        end_list_box(ctx);
    }

    state.telemetry.frames_rendered = state.telemetry.frames_rendered.saturating_add(1);
}

// ---------------------------------------------------------------------------
// Multi-Frame Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Cond, MouseButton};

    /// Drives `frames` complete frames executing `body` inside a fixed-size host window.
    fn run_frames<F>(
        ctx: &mut Context,
        state: &mut LayoutGalleryState,
        frames: usize,
        mut body: F,
    ) -> (usize, usize)
    where
        F: FnMut(&mut Context, &mut LayoutGalleryState, usize),
    {
        let mut last_vtx = 0usize;
        let mut last_idx = 0usize;
        for f in 0..frames {
            ctx.new_frame();
            ctx.set_next_window_pos(Vec2::new(12.0, 12.0), Cond::ALWAYS);
            ctx.set_next_window_size(Vec2::new(720.0, 620.0), Cond::ALWAYS);
            ctx.begin("LayoutGalleryTest");
            body(ctx, state, f);
            ctx.end();
            let dd = ctx.render();
            last_vtx = dd.vertices.len();
            last_idx = dd.indices.len();
            assert!(ctx.group_stack.is_empty(), "group_stack leaked on frame {f}");
            assert!(ctx.child_stack_depth() == 0, "child_stack leaked on frame {f}");
            assert!(ctx.color_stack.is_empty(), "color_stack leaked on frame {f}");
            assert!(
                ctx.style_var_stack.is_empty(),
                "style_var_stack leaked on frame {f}"
            );
        }
        (last_vtx, last_idx)
    }

    fn new_test_context() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        ctx
    }

    #[test]
    fn state_defaults_and_reset_restore_invariants() {
        let mut state = LayoutGalleryState::new();
        assert_eq!(state.child_line_count, DEMO_CHILD_LINE_COUNT as i32);
        assert_eq!(state.scroll_log_lines, DEMO_SCROLL_LOG_LINES as i32);
        assert_eq!(state.scroll_horizontal_buttons, DEMO_SCROLL_BUTTON_COUNT as i32);
        assert!(state.open_child_windows);
        assert!(!state.open_clipping);

        state.child_line_count = 333;
        state.width_mode_idx = 2;
        state.h_alignment_idx = 3;
        state.sync_enums_from_indices();
        assert_eq!(state.width_mode, DemoWidthMode::TwoThirdsWindow);
        assert_eq!(state.h_alignment, DemoAlignmentPreset::Right);

        state.set_all_sections_open(true);
        assert!(state.open_scrolling);
        assert!(state.open_clipping);
        assert_eq!(state.expand_all_cmd, Some(true));

        state.reset();
        assert_eq!(state.child_line_count, DEMO_CHILD_LINE_COUNT as i32);
        assert_eq!(state.width_mode, DemoWidthMode::FixedPositive);
        assert_eq!(state.h_alignment, DemoAlignmentPreset::Left);
        assert_eq!(state.expand_all_cmd, None);
    }

    #[test]
    fn child_windows_multi_frame_scroll_and_goto_line() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.child_line_count = 80;
        state.child_goto_line = 60;

        let (vtx, idx) = run_frames(&mut ctx, &mut state, 4, |ctx, st, f| {
            if f == 1 {
                st.child_pending_goto_line = true;
            }
            show_child_windows_demo(ctx, st);
        });
        assert!(vtx > 0 && idx > 0);
        assert!(state.telemetry.child_left_scroll_max_y > 0.0);
        assert!(state.telemetry.child_left_scroll_y > 0.0);
        assert!(
            state.telemetry.child_left_scroll_y <= state.telemetry.child_left_scroll_max_y + 0.5
        );
        assert!(state.telemetry.child_right_scroll_max_y > 0.0);

        // Verify Jump to Top resolves back to zero.
        state.child_pending_scroll_top = true;
        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_child_windows_demo(ctx, st);
        });
        assert!((state.telemetry.child_left_scroll_y - 0.0).abs() < 1.0);
    }

    #[test]
    fn child_windows_borderless_custom_bg_and_nested_toggle() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.child_show_borders = false;
        state.child_disable_menu = true;
        state.child_disable_mouse_wheel = true;
        state.child_use_custom_bg = true;
        state.child_nested_enabled = true;
        state.child_use_clipper_in_table = false;

        let (vtx, _) = run_frames(&mut ctx, &mut state, 3, |ctx, st, _| {
            show_child_windows_demo(ctx, st);
        });
        assert!(vtx > 0);

        state.child_nested_enabled = false;
        state.child_auto_scroll_bottom = true;
        state.child_pending_scroll_bottom = true;
        run_frames(&mut ctx, &mut state, 3, |ctx, st, _| {
            show_child_windows_demo(ctx, st);
        });
        assert!(state.telemetry.child_left_scroll_y >= state.telemetry.child_left_scroll_max_y * 0.8);
    }

    #[test]
    fn widgets_width_all_modes_keep_stack_balanced() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();

        for mode_idx in 0..4 {
            state.width_mode_idx = mode_idx;
            state.sync_enums_from_indices();
            let (vtx, idx) = run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
                show_widgets_width_demo(ctx, st);
            });
            assert!(vtx > 0 && idx > 0);
            assert!(state.telemetry.widgets_last_item_width > 0.0);
            if mode_idx == 0 {
                assert!((state.telemetry.widgets_last_item_width - state.width_fixed).abs() < 1.5);
            }
        }
    }

    #[test]
    fn basic_horizontal_layout_alignment_and_wrapping() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.h_wrap_enabled = true;
        state.h_wrap_width = 200.0;
        state.h_compact_button_count = 16;

        for preset_idx in 0..4 {
            state.h_alignment_idx = preset_idx;
            state.sync_enums_from_indices();
            let (vtx, _) = run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
                show_basic_horizontal_layout_demo(ctx, st);
            });
            assert!(vtx > 0);
            assert!(state.telemetry.horizontal_row_end_x > 0.0);
            assert!(state.telemetry.horizontal_row_wrap_count > 0);
        }

        // Disable wrapping and verify wrap count drops to zero.
        state.h_wrap_enabled = false;
        state.h_use_dummy_spacer = false;
        state.h_apply_custom_indent = false;
        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_basic_horizontal_layout_demo(ctx, st);
        });
        assert_eq!(state.telemetry.horizontal_row_wrap_count, 0);
    }

    #[test]
    fn groups_layout_produces_distinct_non_overlapping_bounds() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.group_show_bounds = true;
        state.group_show_inner_bounds = true;
        state.group_nested_enabled = true;

        let (vtx, _) = run_frames(&mut ctx, &mut state, 3, |ctx, st, _| {
            show_groups_demo(ctx, st);
        });
        assert!(vtx > 0);

        let left = state.telemetry.group_left_rect;
        let right = state.telemetry.group_right_rect;
        assert!(left.width() > 0.0 && left.height() > 0.0);
        assert!(right.width() > 0.0 && right.height() > 0.0);
        assert!(
            right.min.x >= left.max.x - 1.0,
            "right group ({right:?}) should start after left group ({left:?})"
        );
    }

    #[test]
    fn text_baseline_alignment_matches_frame_padding_delta() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.baseline_frame_padding_y = 8.0;
        state.baseline_show_guides = true;
        state.baseline_include_mixed_widgets = true;
        state.baseline_include_bullets = true;

        run_frames(&mut ctx, &mut state, 3, |ctx, st, _| {
            show_text_baseline_alignment_demo(ctx, st);
        });

        let unaligned_gap =
            (state.telemetry.baseline_unaligned_btn_y - state.telemetry.baseline_unaligned_text_y)
                .abs();
        let aligned_gap =
            (state.telemetry.baseline_aligned_btn_y - state.telemetry.baseline_aligned_text_y)
                .abs();
        assert!(unaligned_gap >= 7.0, "expected unaligned gap >= 7, got {unaligned_gap}");
        assert!(aligned_gap < unaligned_gap, "aligned ({aligned_gap}) should beat unaligned ({unaligned_gap})");
        assert!(aligned_gap <= 1.0, "expected aligned baseline within 1px, got {aligned_gap}");
    }

    #[test]
    fn scrolling_demo_vertical_direct_here_and_from_pos() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.scroll_log_lines = 120;
        state.scroll_track_line = 90;
        state.scroll_use_list_clipper = false;

        // Warm up so scroll_max_y stabilizes.
        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_scrolling_demo(ctx, st);
        });
        let max_y = state.scroll_last_v_max_y;
        assert!(max_y > 100.0, "expected vertical scroll range, got {max_y}");

        // Direct scroll halfway down.
        state.scroll_manual_y = max_y * 0.5;
        state.scroll_apply_manual_y = true;
        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_scrolling_demo(ctx, st);
        });
        assert!(
            state.scroll_last_v_y > max_y * 0.35 && state.scroll_last_v_y <= max_y,
            "unexpected direct Y scroll: {} / {}",
            state.scroll_last_v_y,
            max_y
        );

        // Over-scroll clamps strictly to scroll_max_y.
        state.scroll_manual_y = max_y * 4.0;
        state.scroll_apply_manual_y = true;
        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_scrolling_demo(ctx, st);
        });
        assert!((state.scroll_last_v_y - max_y).abs() < 1.0);

        // SetScrollHereY to top line 0.
        state.scroll_track_line = 0;
        state.scroll_center_ratio_y = 0.0;
        state.scroll_force_here_y = true;
        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_scrolling_demo(ctx, st);
        });
        assert!(state.scroll_last_v_y < 1.0);

        // SetScrollFromPosY targeting line 90.
        state.scroll_track_line = 90;
        state.scroll_center_ratio_y = 0.5;
        state.scroll_apply_pos_y = true;
        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_scrolling_demo(ctx, st);
        });
        assert!(state.scroll_last_v_y > max_y * 0.4);
    }

    #[test]
    fn scrolling_demo_horizontal_buttons_and_clamping() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.scroll_horizontal_buttons = 30;
        state.scroll_track_item = 24;

        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_scrolling_demo(ctx, st);
        });
        let max_x = state.scroll_last_h_max_x;
        assert!(max_x > 100.0, "expected horizontal scroll range, got {max_x}");

        state.scroll_apply_pos_x = true;
        state.scroll_center_ratio_x = 0.5;
        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_scrolling_demo(ctx, st);
        });
        assert!(state.scroll_last_h_x > 50.0 && state.scroll_last_h_x <= max_x + 0.5);

        state.scroll_manual_x = -50.0;
        state.scroll_apply_manual_x = true;
        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_scrolling_demo(ctx, st);
        });
        assert!(state.scroll_last_h_x.abs() < 1.0);
    }

    #[test]
    fn scrolling_demo_list_clipper_reduces_emitted_items() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.scroll_log_lines = 200;
        state.scroll_use_list_clipper = false;

        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_scrolling_demo(ctx, st);
        });
        let unclipped_count = state.telemetry.scroll_v_visible_items;
        assert_eq!(unclipped_count, 200);

        state.scroll_use_list_clipper = true;
        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_scrolling_demo(ctx, st);
        });
        let clipped_count = state.telemetry.scroll_v_visible_items;
        assert!(
            clipped_count > 0 && clipped_count < unclipped_count,
            "clipper should draw fewer items: {clipped_count} vs {unclipped_count}"
        );
    }

    #[test]
    fn clipping_demo_intersection_and_draw_commands() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.clip_size = Vec2::new(150.0, 90.0);
        state.clip_offset = Vec2::new(20.0, 15.0);
        state.clip_nested_enabled = true;
        state.clip_nested_inset = 12.0;
        state.clip_intersect = true;

        run_frames(&mut ctx, &mut state, 3, |ctx, st, _| {
            show_clipping_demo(ctx, st);
        });

        let outer = state.telemetry.clip_outer_rect;
        let inner = state.telemetry.clip_inner_rect;
        assert!(outer.width() > 0.0 && outer.height() > 0.0);
        assert!(inner.min.x >= outer.min.x - 0.5);
        assert!(inner.min.y >= outer.min.y - 0.5);
        assert!(inner.max.x <= outer.max.x + 0.5);
        assert!(inner.max.y <= outer.max.y + 0.5);
        assert!(state.telemetry.clip_draw_cmds_delta > 0);
    }

    #[test]
    fn clipping_demo_extreme_offsets_never_invert_rects() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.clip_size = Vec2::new(60.0, 40.0);
        state.clip_offset = Vec2::new(-300.0, -200.0);
        state.clip_nested_enabled = true;
        state.clip_nested_inset = 45.0;
        state.clip_intersect = true;

        run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_clipping_demo(ctx, st);
        });

        let inter = state.telemetry.clip_intersection_rect;
        assert!(inter.min.x <= inter.max.x);
        assert!(inter.min.y <= inter.max.y);
        assert_eq!(inter.width(), 0.0);
        assert_eq!(inter.height(), 0.0);
    }

    #[test]
    fn layout_gallery_expand_collapse_and_multi_frame_stability() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.set_all_sections_open(true);

        let (vtx_expanded, idx_expanded) = run_frames(&mut ctx, &mut state, 3, |ctx, st, _| {
            show_layout_gallery_demo(ctx, st);
        });
        assert!(vtx_expanded > 0 && idx_expanded > 0);
        assert_eq!(state.telemetry.frames_rendered, 3);

        state.set_all_sections_open(false);
        let (vtx_collapsed, _) = run_frames(&mut ctx, &mut state, 2, |ctx, st, _| {
            show_layout_gallery_demo(ctx, st);
        });
        assert!(vtx_collapsed > 0);
        assert!(
            vtx_collapsed < vtx_expanded,
            "collapsed gallery ({vtx_collapsed}) should emit fewer vertices than expanded ({vtx_expanded})"
        );
        assert_eq!(state.telemetry.frames_rendered, 5);
    }

    #[test]
    fn layout_gallery_handles_mouse_input_without_panics() {
        let mut ctx = new_test_context();
        let mut state = LayoutGalleryState::new();
        state.set_all_sections_open(true);

        // Move and click across the top toolbar area over several frames.
        for f in 0..4 {
            if f == 1 {
                ctx.add_mouse_pos_event(40.0, 48.0);
                ctx.add_mouse_button_event(MouseButton::Left, true);
            } else if f == 2 {
                ctx.add_mouse_button_event(MouseButton::Left, false);
            }
            ctx.new_frame();
            ctx.set_next_window_pos(Vec2::new(12.0, 12.0), Cond::ALWAYS);
            ctx.set_next_window_size(Vec2::new(720.0, 620.0), Cond::ALWAYS);
            ctx.begin("LayoutGalleryInput");
            show_layout_gallery_demo(&mut ctx, &mut state);
            ctx.end();
            let dd = ctx.render();
            assert!(!dd.indices.is_empty());
            assert!(ctx.group_stack.is_empty());
            assert!(ctx.child_stack_depth() == 0);
        }
    }
}
