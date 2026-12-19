// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

pub mod a11y;
pub mod builtin_font;
pub mod context;
pub mod demo;
pub mod docking_core;
pub mod draw;
pub mod engine;
pub mod input_text_ext;
pub mod integration_gallery;
pub mod internal;
pub mod metrics;
pub mod nav_controller;
pub mod popup_core;
pub mod port;
pub mod scroll_core;
pub mod tables;
pub mod tabs_menus;
pub mod ttf_core;
pub mod types;
pub mod ui;
pub mod viewport_core;
pub mod widgets;

pub use builtin_font::{BuiltinFontTexture, build_builtin_font_atlas};
pub use context::Context;
pub use demo::{DemoTableItem, DemoWindowState, show_demo_window};
pub use draw::{
    DrawCmd, DrawData, DrawList, DrawListFlags, DrawListSplitter, FontAtlas, FontGlyph, Vertex,
};
pub use internal::{
    ActiveIdSource, ColorModBackup, GroupData, InputEvent, InputEventData, Io, LastItemData,
    NextItemData, NextWindowData, Storage, StoragePair, StyleVarBackup, Window, WindowTempData,
};
pub use metrics::{MetricsWindowState, show_metrics_window};
pub use tables::{
    SortDirection, Table, TableBgTarget, TableColumn, TableColumnFlags, TableColumnSortSpec,
    TableFlags, TableRowFlags, TableSortSpecs, begin_table, begin_table_ex, end_table,
    table_get_column_count, table_get_column_index, table_get_column_name, table_get_row_index,
    table_get_sort_specs, table_header, table_headers_row, table_next_column, table_next_row,
    table_next_row_ex, table_set_bg_color, table_set_column_index, table_setup_column,
    table_setup_column_ex, table_setup_scroll_freeze,
};
pub use tabs_menus::{
    MenuBarBackup, TabBar, begin_menu, begin_menu_bar, begin_tab_bar, begin_tab_item, end_menu,
    end_menu_bar, end_tab_bar, end_tab_item, menu_item,
};
pub use types::{
    ButtonFlags, Col, Color, Cond, DataType, Direction, DrawFlags, FocusedFlags, HoveredFlags,
    IM_COL32_A_MASK, IM_COL32_A_SHIFT, IM_COL32_B_SHIFT, IM_COL32_BLACK, IM_COL32_BLACK_TRANS,
    IM_COL32_G_SHIFT, IM_COL32_R_SHIFT, IM_COL32_WHITE, Id, InputTextFlags, ItemFlags,
    ItemStatusFlags, Key, LayoutType, MouseButton, MouseCursor, NextWindowDataFlags, Rect,
    SliderFlags, StackFmt, Style, StyleVar, Vec2, Vec4, WindowFlags, WindowIdx,
    find_rendered_text_end, hash_data, hash_str, im_col32, im_col32_a, im_col32_b, im_col32_g,
    im_col32_r,
};
pub use ui::Ui;
pub use widgets::{
    align_text_to_frame_padding, arrow_button, begin_combo, begin_combo_ex, begin_item_tooltip,
    begin_list_box, begin_tooltip, bullet_text, button, button_behavior, button_ex, checkbox,
    checkbox_flags, collapsing_header,
    collapsing_header_closable, collapsing_header_ex, color_button, color_edit3, color_edit4,
    color_picker3, color_picker4, drag_float, drag_float2, hsv_to_rgb, rgb_to_hsv,
    drag_float3, drag_int, drag_scalar_f32, end_combo, end_list_box, end_tooltip, input_float,
    input_int, input_text, input_text_ex, input_text_hint, input_text_hint_ex,
    input_text_multiline, invisible_button, plot_histogram,
    plot_lines,
    progress_bar, progress_bar_ex, radio_button, radio_button_int, selectable, selectable_ex,
    separator, set_tooltip, slider_float, slider_float2, slider_float3, slider_int,
    slider_scalar_f32, slider_scalar_i32, small_button, text, text_colored, text_disabled,
    text_unformatted, text_wrapped, tree_node, tree_node_ex, tree_pop,
};
