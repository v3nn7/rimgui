// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use core::fmt::Write as _;

use crate::context::Context;
use crate::port::about_window::show_about_window;
use crate::port::debug_log::{DebugLog, DebugLogFlags, DebugLogWindowState, show_debug_log_window};
use crate::port::demo_sections::{
    ExampleAppConsole, ExampleAppLog, PropertyEditorState, show_property_editor,
};
use crate::port::help_marker::help_marker;
use crate::port::id_stack_tool::{IdStackTool, show_id_stack_tool_window};
use crate::port::separator_text::separator_text;
use crate::port::style_editor::{StyleEditorState, show_style_editor_window};
use crate::tables::{
    SortDirection, TableColumnFlags, TableFlags, begin_table_ex, end_table, table_get_sort_specs,
    table_headers_row, table_next_column, table_next_row, table_setup_column_ex,
    table_setup_scroll_freeze,
};
use crate::tabs_menus::{
    begin_menu, begin_menu_bar, begin_tab_bar, begin_tab_item, end_menu, end_menu_bar, end_tab_bar,
    end_tab_item, menu_item,
};
use crate::types::{
    ButtonFlags, Col, Cond, Direction, InputTextFlags, SliderFlags, StackFmt, Vec2, WindowFlags,
};
use crate::widgets::{
    arrow_button, begin_combo, begin_list_box, bullet_text, button, button_ex, checkbox,
    checkbox_flags, collapsing_header_closable, collapsing_header_ex, color_edit3, color_edit4,
    color_picker4, drag_float, drag_float2, drag_int, end_combo, end_list_box, input_float,
    input_int, input_text, input_text_ex, input_text_hint, input_text_multiline, invisible_button,
    plot_histogram, plot_lines, progress_bar, progress_bar_ex, radio_button_int, selectable,
    separator, set_tooltip, slider_float, slider_float2, slider_int, slider_scalar_f32,
    small_button, text, text_colored, text_disabled, text_wrapped, tree_node_ex, tree_pop,
};

/// Row entry used by the sortable/resizable demo table.
#[derive(Clone, Debug)]
pub struct DemoTableItem {
    pub id: i32,
    pub name: &'static str,
    pub quantity: i32,
}

/// Persistent interactive state for [`show_demo_window`].
///
/// Replaces C++ `static` locals inside `ImGui::ShowDemoWindow` so the core
/// stays pure, thread-friendly, and free of global mutable state.
#[derive(Clone, Debug)]
pub struct DemoWindowState {
    pub check_a: bool,
    pub check_b: bool,
    pub counter: i32,
    pub radio_choice: i32,
    pub progress: f32,
    pub slider_f: f32,
    pub slider_log: f32,
    pub slider_i: i32,
    pub slider_v2: [f32; 2],
    pub drag_f: f32,
    pub drag_i: i32,
    pub drag_v2: [f32; 2],
    pub step_i: i32,
    pub step_f: f32,
    pub disable_controls: bool,
    pub text_buf: String,
    pub password_buf: String,
    pub decimal_buf: String,
    pub upper_buf: String,
    pub readonly_buf: String,
    pub multiline_buf: String,
    pub selected_idx: usize,
    pub show_another_window: bool,
    pub accent_rgb: [f32; 3],
    pub tint_rgba: [f32; 4],
    pub bit_flags: u32,
    pub show_closable_section: bool,
    pub show_style_editor: bool,
    pub show_debug_log: bool,
    pub show_id_stack_tool: bool,
    pub show_about: bool,
    pub show_console: bool,
    pub show_log: bool,
    pub show_property_editor: bool,
    pub style_editor_state: StyleEditorState,
    pub debug_log: DebugLog,
    pub debug_log_state: DebugLogWindowState,
    pub id_stack_tool: IdStackTool,
    pub console: ExampleAppConsole,
    pub example_log: ExampleAppLog,
    pub property_editor: PropertyEditorState,
    pub table_filter: String,
    pub table_items: Vec<DemoTableItem>,
}

impl Default for DemoWindowState {
    fn default() -> Self {
        Self::new()
    }
}

impl DemoWindowState {
    pub fn new() -> Self {
        Self {
            check_a: true,
            check_b: false,
            counter: 0,
            radio_choice: 0,
            progress: 0.42,
            slider_f: 0.5,
            slider_log: 10.0,
            slider_i: 25,
            slider_v2: [0.25, 0.75],
            drag_f: 1.25,
            drag_i: 10,
            drag_v2: [1.0, 2.0],
            step_i: 5,
            step_f: 1.5,
            disable_controls: false,
            text_buf: String::from("RimGui"),
            password_buf: String::from("secret"),
            decimal_buf: String::from("3.14"),
            upper_buf: String::from("HELLO"),
            readonly_buf: String::from("Read-only text"),
            multiline_buf: String::from("Line 1\nLine 2\nEdit me!"),
            selected_idx: 0,
            show_another_window: false,
            accent_rgb: [0.26, 0.59, 0.98],
            tint_rgba: [0.95, 0.45, 0.20, 0.55],
            bit_flags: 0b0101,
            show_closable_section: true,
            show_style_editor: false,
            show_debug_log: false,
            show_id_stack_tool: false,
            show_about: false,
            show_console: false,
            show_log: false,
            show_property_editor: false,
            style_editor_state: StyleEditorState::new(),
            debug_log: DebugLog::new(),
            debug_log_state: DebugLogWindowState::new(),
            id_stack_tool: IdStackTool::new(),
            console: ExampleAppConsole::new(),
            example_log: ExampleAppLog::new(),
            property_editor: PropertyEditorState::new_sample(),
            table_filter: String::new(),
            table_items: vec![
                DemoTableItem { id: 0, name: "Cornflower", quantity: 14 },
                DemoTableItem { id: 1, name: "Artichoke", quantity: 3 },
                DemoTableItem { id: 2, name: "Banana", quantity: 27 },
                DemoTableItem { id: 3, name: "Date", quantity: 8 },
                DemoTableItem { id: 4, name: "Elderberry", quantity: 19 },
            ],
        }
    }
}

/// 1:1 acceptance test equivalent of Dear ImGui's `ShowDemoWindow`.
pub fn show_demo_window(ctx: &mut Context, open: &mut bool, state: &mut DemoWindowState) {
    if !*open {
        return;
    }

    ctx.set_next_window_pos(Vec2::new(60.0, 40.0), Cond::FIRST_USE_EVER);
    ctx.set_next_window_size(Vec2::new(560.0, 620.0), Cond::FIRST_USE_EVER);

    let expanded = ctx.begin_ex("RimGui Demo", Some(open), WindowFlags::MENU_BAR);
    if !expanded {
        ctx.end();
        return;
    }

    if begin_menu_bar(ctx) {
        if begin_menu(ctx, "File") {
            if menu_item(ctx, "Reset Counter", false) {
                state.counter = 0;
            }
            if menu_item(ctx, "Another Window", state.show_another_window) {
                state.show_another_window = !state.show_another_window;
            }
            if menu_item(ctx, "Close Demo", false) {
                *open = false;
            }
            end_menu(ctx);
        }
        if begin_menu(ctx, "Tools") {
            if menu_item(ctx, "Style Editor", state.show_style_editor) {
                state.show_style_editor = !state.show_style_editor;
            }
            if menu_item(ctx, "Debug Log", state.show_debug_log) {
                state.show_debug_log = !state.show_debug_log;
            }
            if menu_item(ctx, "ID Stack Tool", state.show_id_stack_tool) {
                state.show_id_stack_tool = !state.show_id_stack_tool;
            }
            if menu_item(ctx, "About RimGui", state.show_about) {
                state.show_about = !state.show_about;
            }
            end_menu(ctx);
        }
        if begin_menu(ctx, "Examples") {
            if menu_item(ctx, "Console", state.show_console) {
                state.show_console = !state.show_console;
            }
            if menu_item(ctx, "Log", state.show_log) {
                state.show_log = !state.show_log;
            }
            if menu_item(ctx, "Property Editor", state.show_property_editor) {
                state.show_property_editor = !state.show_property_editor;
            }
            end_menu(ctx);
        }
        end_menu_bar(ctx);
    }

    text(ctx, "RimGui - faithful 1:1 Dear ImGui port in Rust Edition 2024");
    ctx.same_line();
    help_marker(ctx, "49 ported Dear ImGui modules live under rimgui::port! Open Tools menu above.");
    separator_text(ctx, "Showcase");

    if collapsing_header_ex(ctx, "Widgets", true) {
        if tree_node_ex(ctx, "Basic", true) {
            if button(ctx, "Button") {
                state.counter += 1;
                state.debug_log.log(
                    DebugLogFlags::EVENT_ACTIVE_ID,
                    ctx.frame_count,
                    "Demo Button clicked",
                );
            }
            if ctx.is_item_hovered(crate::types::HoveredFlags::NONE) {
                set_tooltip(ctx, "Click to increment counter");
            }
            ctx.same_line();
            if arrow_button(ctx, "##Dec", Direction::Left) {
                state.counter -= 1;
            }
            ctx.same_line();
            if arrow_button(ctx, "##Inc", Direction::Right) {
                state.counter += 1;
            }
            ctx.same_line();
            let mut counter_buf = StackFmt::<64>::new();
            let _ = write!(&mut counter_buf, "counter = {}", state.counter);
            text(ctx, counter_buf.as_str());

            if small_button(ctx, "Small Button") {
                state.counter = 0;
            }
            ctx.same_line();
            if button_ex(ctx, "Wide##Basic", Vec2::new(140.0, 0.0)) {
                state.progress = (state.progress + 0.1).fract();
            }

            checkbox(ctx, "Option A", &mut state.check_a);
            ctx.same_line();
            checkbox(ctx, "Option B", &mut state.check_b);
            ctx.same_line();
            let _ = checkbox_flags(ctx, "Flag0", &mut state.bit_flags, 1);
            ctx.same_line();
            let _ = checkbox_flags(ctx, "Flag2", &mut state.bit_flags, 4);

            radio_button_int(ctx, "Radio 0", &mut state.radio_choice, 0);
            ctx.same_line();
            radio_button_int(ctx, "Radio 1", &mut state.radio_choice, 1);
            ctx.same_line();
            radio_button_int(ctx, "Radio 2", &mut state.radio_choice, 2);

            progress_bar(ctx, state.progress);
            progress_bar_ex(ctx, state.progress, Vec2::new(200.0, 0.0), Some("Custom"));

            if invisible_button(ctx, "Invisible", Vec2::new(120.0, 20.0), ButtonFlags::NONE) {
                state.counter += 10;
            }
            checkbox(ctx, "Disable block below", &mut state.disable_controls);
            ctx.begin_disabled(state.disable_controls);
            let _ = button(ctx, "Disabled Button");
            ctx.same_line();
            let _ = slider_float(ctx, "Disabled Slider", &mut state.slider_f, 0.0, 1.0);
            ctx.end_disabled();

            bullet_text(ctx, "Polskie znaki: zażółć gęślą jaźń");
            text_wrapped(
                ctx,
                "Wrapped text automatically breaks at the window content region edge without any heap allocation.",
            );
            tree_pop(ctx);
        }

        if tree_node_ex(ctx, "Sliders & Drags", false) {
            slider_float(ctx, "Slider Float", &mut state.slider_f, 0.0, 1.0);
            slider_float2(ctx, "Slider Float2", &mut state.slider_v2, 0.0, 1.0);
            slider_scalar_f32(
                ctx,
                "Slider Log",
                &mut state.slider_log,
                1.0,
                1000.0,
                SliderFlags::LOGARITHMIC,
            );
            slider_int(ctx, "Slider Int", &mut state.slider_i, 0, 100);
            drag_float(ctx, "Drag Float", &mut state.drag_f, 0.05, -10.0, 10.0);
            drag_float2(ctx, "Drag Float2", &mut state.drag_v2, 0.05, -10.0, 10.0);
            drag_int(ctx, "Drag Int", &mut state.drag_i, 0.2, 0, 100);
            input_int(ctx, "Input Int", &mut state.step_i, 1);
            input_float(ctx, "Input Float", &mut state.step_f, 0.25);
            tree_pop(ctx);
        }

        if tree_node_ex(ctx, "Text Inputs", false) {
            input_text(ctx, "Text", &mut state.text_buf, 128);
            input_text_ex(ctx, "Password", &mut state.password_buf, 64, InputTextFlags::PASSWORD);
            input_text_ex(ctx, "Decimal", &mut state.decimal_buf, 32, InputTextFlags::CHARS_DECIMAL);
            input_text_ex(ctx, "Uppercase", &mut state.upper_buf, 64, InputTextFlags::CHARS_UPPERCASE);
            input_text_ex(ctx, "Read-Only", &mut state.readonly_buf, 64, InputTextFlags::READ_ONLY);
            input_text_multiline(
                ctx,
                "Multiline",
                &mut state.multiline_buf,
                Vec2::new(260.0, 56.0),
                512,
                InputTextFlags::NONE,
            );
            tree_pop(ctx);
        }

        if tree_node_ex(ctx, "Selectables & IDs", false) {
            for i in 0..4 {
                let mut label_buf = StackFmt::<64>::new();
                let _ = write!(&mut label_buf, "Selectable Item {i}##Sel{i}");
                if selectable(ctx, label_buf.as_str(), state.selected_idx == i) {
                    state.selected_idx = i;
                }
            }
            text_colored(ctx, ctx.get_color_u32(Col::CheckMark), "Colored text sample");
            text_disabled(ctx, "Disabled text sample");
            tree_pop(ctx);
        }

        if tree_node_ex(ctx, "Combos, Popups & Child", false) {
            const ITEMS: [&str; 4] = ["Alpha", "Beta", "Gamma", "Delta"];
            let preview = ITEMS[state.selected_idx.min(ITEMS.len() - 1)];
            if begin_combo(ctx, "Combo", preview) {
                for (i, item) in ITEMS.iter().enumerate() {
                    if selectable(ctx, item, state.selected_idx == i) {
                        state.selected_idx = i;
                        ctx.close_current_popup();
                    }
                }
                end_combo(ctx);
            }
            if button(ctx, "Open Popup") {
                ctx.open_popup("DemoPopup");
            }
            ctx.same_line();
            if button(ctx, "Open Modal") {
                ctx.open_popup("DemoModal");
            }
            if ctx.begin_popup("DemoPopup") {
                text(ctx, "Hello from popup!");
                if button(ctx, "Close Popup") {
                    ctx.close_current_popup();
                }
                ctx.end_popup();
            }
            if ctx.begin_popup_modal("DemoModal", None, WindowFlags::ALWAYS_AUTO_RESIZE) {
                text(ctx, "Are you sure you want to continue?");
                separator(ctx);
                if button(ctx, "OK") {
                    ctx.close_current_popup();
                }
                ctx.same_line();
                if button(ctx, "Cancel") {
                    ctx.close_current_popup();
                }
                ctx.end_popup();
            }
            if begin_list_box(ctx, "ListBox", Vec2::new(180.0, 74.0)) {
                for (i, item) in ITEMS.iter().enumerate() {
                    if selectable(ctx, item, state.selected_idx == i) {
                        state.selected_idx = i;
                    }
                }
                end_list_box(ctx);
            }
            if ctx.begin_child_ex("DemoChild", Vec2::new(260.0, 64.0), true, WindowFlags::NONE) {
                text(ctx, "Inside bordered child window");
                text_disabled(ctx, "Scrollable region");
            }
            ctx.end_child();
            tree_pop(ctx);
        }
    }

    if collapsing_header_ex(ctx, "Layout & Groups", false) {
        ctx.begin_group();
        text(ctx, "Group Left A");
        text(ctx, "Group Left B");
        ctx.end_group();
        ctx.same_line_ex(0.0, 20.0);
        ctx.begin_group();
        text(ctx, "Group Right A");
        text(ctx, "Group Right B");
        ctx.end_group();

        ctx.spacing();
        ctx.indent(0.0);
        text(ctx, "Indented line");
        ctx.unindent(0.0);

        ctx.set_next_item_width(180.0);
        slider_float(ctx, "Narrow Slider", &mut state.slider_f, 0.0, 1.0);
    }

    if collapsing_header_ex(ctx, "Tables", true) {
        input_text_hint(
            ctx,
            "Filter",
            "Filter by name...",
            &mut state.table_filter,
            64,
        );
        let flags = TableFlags::BORDERS
            | TableFlags::ROW_BG
            | TableFlags::RESIZABLE
            | TableFlags::SORTABLE
            | TableFlags::SORT_TRISTATE;
        if begin_table_ex(ctx, "DemoTable", 3, flags, Vec2::ZERO, 0.0) {
            table_setup_scroll_freeze(ctx, 0, 1);
            table_setup_column_ex(
                ctx,
                "ID",
                TableColumnFlags::WIDTH_FIXED | TableColumnFlags::DEFAULT_SORT,
                60.0,
                crate::types::Id(1),
            );
            table_setup_column_ex(
                ctx,
                "Name",
                TableColumnFlags::WIDTH_STRETCH,
                1.0,
                crate::types::Id(2),
            );
            table_setup_column_ex(
                ctx,
                "Quantity",
                TableColumnFlags::WIDTH_FIXED | TableColumnFlags::PREFER_SORT_DESCENDING,
                90.0,
                crate::types::Id(3),
            );
            table_headers_row(ctx);

            if let Some(specs) = table_get_sort_specs(ctx)
                && specs.specs_dirty
            {
                if let Some(spec) = specs.specs.first() {
                    let dir = spec.sort_direction;
                    match spec.column_index {
                        0 => state.table_items.sort_by(|a, b| match dir {
                            SortDirection::Ascending => a.id.cmp(&b.id),
                            SortDirection::Descending => b.id.cmp(&a.id),
                            SortDirection::None => a.id.cmp(&b.id),
                        }),
                        1 => state.table_items.sort_by(|a, b| match dir {
                            SortDirection::Ascending => a.name.cmp(b.name),
                            SortDirection::Descending => b.name.cmp(a.name),
                            SortDirection::None => a.id.cmp(&b.id),
                        }),
                        2 => state.table_items.sort_by(|a, b| match dir {
                            SortDirection::Ascending => a.quantity.cmp(&b.quantity),
                            SortDirection::Descending => b.quantity.cmp(&a.quantity),
                            SortDirection::None => a.id.cmp(&b.id),
                        }),
                        _ => {}
                    }
                }
                specs.specs_dirty = false;
            }

            let mut clear_filter = false;
            for item in &mut state.table_items {
                if !state.table_filter.is_empty()
                    && !contains_ascii_case_insensitive(item.name, &state.table_filter)
                {
                    continue;
                }
                ctx.push_id_int(item.id);
                table_next_row(ctx);
                if table_next_column(ctx) {
                    let mut id_buf = StackFmt::<32>::new();
                    let _ = write!(&mut id_buf, "{}", item.id);
                    text(ctx, id_buf.as_str());
                }
                if table_next_column(ctx) {
                    let _ = selectable(ctx, item.name, false);
                    if ctx.begin_popup_context_item(Some("##RowCtx")) {
                        if menu_item(ctx, "Copy Name", false) {
                            ctx.set_clipboard_text(item.name);
                        }
                        if menu_item(ctx, "Quantity +1", false) {
                            item.quantity += 1;
                        }
                        if menu_item(ctx, "Quantity -1", false) {
                            item.quantity = (item.quantity - 1).max(0);
                        }
                        if menu_item(ctx, "Clear Filter", false) {
                            clear_filter = true;
                        }
                        ctx.end_popup();
                    }
                }
                if table_next_column(ctx) {
                    let mut qty_buf = StackFmt::<32>::new();
                    let _ = write!(&mut qty_buf, "{}", item.quantity);
                    text(ctx, qty_buf.as_str());
                }
                ctx.pop_id();
            }
            if clear_filter {
                state.table_filter.clear();
            }
            end_table(ctx);
        }
    }

    if collapsing_header_ex(ctx, "Plots, Colors & Tabs", false) {
        const WAVE: [f32; 16] = [
            0.0, 0.38, 0.71, 0.92, 1.0, 0.92, 0.71, 0.38,
            0.0, -0.38, -0.71, -0.92, -1.0, -0.92, -0.71, -0.38,
        ];
        const BARS: [f32; 8] = [0.6, 0.2, 1.0, 0.7, 0.4, 0.85, 0.5, 0.9];
        plot_lines(ctx, "Sine", &WAVE, Some("avg 0.0"), -1.2, 1.2, Vec2::new(220.0, 52.0));
        plot_histogram(ctx, "Histogram", &BARS, None, 0.0, 1.0, Vec2::new(220.0, 52.0));
        color_edit3(ctx, "Accent RGB", &mut state.accent_rgb);
        color_edit4(ctx, "Tint RGBA", &mut state.tint_rgba);
        text_disabled(ctx, "Tip: click a color swatch above or pick directly below:");
        let _ = color_picker4(ctx, "Tint Picker", &mut state.tint_rgba);
        if begin_tab_bar(ctx, "DemoTabs") {
            if begin_tab_item(ctx, "Tab A") {
                text(ctx, "Content of Tab A");
                end_tab_item(ctx);
            }
            if begin_tab_item(ctx, "Tab B") {
                text(ctx, "Content of Tab B");
                end_tab_item(ctx);
            }
            end_tab_bar(ctx);
        }
    }

    if collapsing_header_ex(ctx, "Style & Diagnostics", false) {
        let mut frame_info = StackFmt::<128>::new();
        let _ = write!(
            &mut frame_info,
            "Frame: {} | Windows: {} | Display: {:.0}x{:.0}",
            ctx.frame_count,
            ctx.windows.len(),
            ctx.io.display_size.x,
            ctx.io.display_size.y
        );
        text(ctx, frame_info.as_str());

        let mut id_info = StackFmt::<128>::new();
        let _ = write!(
            &mut id_info,
            "Hovered ID: 0x{:08X} | Active ID: 0x{:08X}",
            ctx.hovered_id.raw(),
            ctx.active_id.raw()
        );
        text(ctx, id_info.as_str());

        let mut alpha = ctx.style.alpha;
        if slider_float(ctx, "Alpha", &mut alpha, 0.2, 1.0) {
            ctx.style.alpha = alpha;
        }
        let mut win_rounding = ctx.style.window_rounding;
        if slider_float(ctx, "Window Rounding", &mut win_rounding, 0.0, 12.0) {
            ctx.style.window_rounding = win_rounding;
        }
        let mut frame_rounding = ctx.style.frame_rounding;
        if slider_float(ctx, "Frame Rounding", &mut frame_rounding, 0.0, 12.0) {
            ctx.style.frame_rounding = frame_rounding;
        }
        if button(ctx, "Dark") {
            ctx.style = crate::types::Style::dark();
        }
        ctx.same_line();
        if button(ctx, "Light") {
            ctx.style = crate::types::Style::light();
        }
        ctx.same_line();
        if button(ctx, "Classic") {
            ctx.style = crate::types::Style::classic();
        }
        checkbox(ctx, "Show Another Window", &mut state.show_another_window);
        if !state.show_closable_section && button(ctx, "Restore Closable Header") {
            state.show_closable_section = true;
        }
    }

    if collapsing_header_closable(
        ctx,
        "Closable Extra",
        &mut state.show_closable_section,
        false,
    ) {
        text(ctx, "Click the X button on the right to hide this section.");
    }

    ctx.end();

    if state.show_another_window {
        ctx.set_next_window_pos(Vec2::new(640.0, 80.0), Cond::FIRST_USE_EVER);
        ctx.set_next_window_size(Vec2::new(260.0, 120.0), Cond::FIRST_USE_EVER);
        if ctx.begin_ex("Another Window", Some(&mut state.show_another_window), WindowFlags::NONE) {
            text(ctx, "Hello from another window!");
            if button(ctx, "Close Me") {
                state.show_another_window = false;
            }
        }
        ctx.end();
    }

    show_style_editor_window(
        ctx,
        &mut state.show_style_editor,
        &mut state.style_editor_state,
    );
    show_debug_log_window(
        ctx,
        &mut state.show_debug_log,
        &mut state.debug_log,
        &mut state.debug_log_state,
    );
    show_id_stack_tool_window(
        ctx,
        &mut state.show_id_stack_tool,
        &mut state.id_stack_tool,
    );
    if state.show_about {
        ctx.set_next_window_pos(Vec2::new(640.0, 420.0), Cond::FIRST_USE_EVER);
        show_about_window(ctx, &mut state.show_about);
    }
    if state.show_console {
        ctx.set_next_window_pos(Vec2::new(40.0, 420.0), Cond::FIRST_USE_EVER);
        ctx.set_next_window_size(Vec2::new(560.0, 260.0), Cond::FIRST_USE_EVER);
        state.console.draw(ctx, "Example: Console", &mut state.show_console);
    }
    if state.show_log {
        ctx.set_next_window_pos(Vec2::new(640.0, 420.0), Cond::FIRST_USE_EVER);
        ctx.set_next_window_size(Vec2::new(520.0, 260.0), Cond::FIRST_USE_EVER);
        state.example_log.draw(ctx, "Example: Log", &mut state.show_log);
    }
    if state.show_property_editor {
        ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::FIRST_USE_EVER);
        ctx.set_next_window_size(Vec2::new(430.0, 360.0), Cond::FIRST_USE_EVER);
        let _ = show_property_editor(
            ctx,
            "Example: Property Editor",
            &mut state.show_property_editor,
            &mut state.property_editor,
        );
    }
}

fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len())
        .any(|w| w.eq_ignore_ascii_case(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_window_runs_multiple_frames_with_valid_draw_data() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        let mut open = true;
        let mut state = DemoWindowState::new();
        state.show_another_window = true;

        for _ in 0..5 {
            ctx.new_frame();
            show_demo_window(&mut ctx, &mut open, &mut state);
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
        assert!(open);
    }
}
