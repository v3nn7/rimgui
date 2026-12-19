// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Faithful 1:1 Dear ImGui `imgui_demo.cpp` port of the interactive **Widgets Demo**
//! sections built directly on top of `rimgui::widgets` and `rimgui::context::Context`.
//!
//! Provided entry points:
//! - [`WidgetsDemoState`]: caller-owned persistent state (no globals, no `Rc<RefCell<_>>`)
//! - [`show_widgets_combos_demo`]: dropdown combo boxes, auto-resize, arrow-only trigger, and presets
//! - [`show_widgets_listboxes_demo`]: single/multi-select, filtered, and dual-transfer list boxes
//! - [`show_widgets_trees_demo`]: basic trees, selectable tree nodes, collapsing headers, and expand/collapse all
//! - [`show_widgets_sliders_drags_demo`]: sliders, drags, scalar flags, multi-component vectors, inputs, and angles
//! - [`show_widgets_progress_demo`]: animated/custom progress bars, line plots, and histograms
//! - [`show_widgets_tooltips_demo`]: basic, rich, disabled-item, and wrapped help-marker tooltips
//! - [`show_widgets_color_demo`]: `ColorEdit3/4`, `ColorPicker3/4`, RGB/HSV inspector, palette grid, and popup picker
//! - [`show_all_widgets_demo`]: convenience wrapper rendering all sections inside collapsing headers
//!
//! Hot rendering loops format strings into stack-allocated [`StackFmt`] buffers for zero
//! per-frame heap allocations.

use core::f32::consts::TAU;
use core::fmt::Write as _;

use crate::context::Context;
use crate::types::{
    Col, Cond, Direction, HoveredFlags, SliderFlags, StackFmt, StyleVar, Vec2, Vec4, WindowFlags,
    im_col32,
};
use crate::widgets::{
    align_text_to_frame_padding, arrow_button, begin_combo, begin_combo_ex, begin_item_tooltip,
    begin_list_box, begin_tooltip, bullet_text, button, button_ex, checkbox, checkbox_flags,
    collapsing_header_closable, collapsing_header_ex, color_button, color_edit3, color_edit4,
    color_picker3, color_picker4, drag_float, drag_float2, drag_float3, drag_int, drag_scalar_f32,
    end_combo, end_list_box, end_tooltip, hsv_to_rgb, input_float, input_int, input_text,
    plot_histogram, plot_lines, progress_bar, progress_bar_ex, radio_button_int, rgb_to_hsv,
    selectable, selectable_ex, separator, set_tooltip, slider_float, slider_float2, slider_float3,
    slider_int, slider_scalar_f32, slider_scalar_i32, small_button, text, text_colored,
    text_disabled, text_unformatted, text_wrapped, tree_node, tree_node_ex, tree_pop,
};

/// Standard Dear ImGui demo combo/listbox item labels (`AAAA`..`OOOO`).
pub const DEMO_COMBO_ITEMS: [&str; 14] = [
    "AAAA", "BBBB", "CCCC", "DDDD", "EEEE", "FFFF", "GGGG", "HHHH", "IIII", "JJJJ", "KKKK", "LLLL",
    "MMMM", "OOOO",
];

/// Labels used by the filterable and dual-transfer list box demos.
pub const DEMO_TRANSFER_ITEMS: [&str; 8] = [
    "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta",
];

/// Labels used by the selectable tree demo (`item 0..5`).
pub const DEMO_TREE_ITEMS: [&str; 6] = [
    "Selectable Node 0",
    "Selectable Node 1",
    "Selectable Node 2",
    "Selectable Leaf 3",
    "Selectable Leaf 4",
    "Selectable Leaf 5",
];

/// Number of generated HSV palette swatches in [`show_widgets_color_demo`].
pub const COLOR_PALETTE_COUNT: usize = 32;

/// Number of samples displayed by the plot line and histogram widgets.
pub const PLOT_SAMPLE_COUNT: usize = 32;

/// Persistent interactive state for all widgets demo sections.
///
/// Replaces C++ `static` locals inside `ImGui::ShowDemoWindow` so callers own
/// all mutable state explicitly.
#[derive(Clone, Debug)]
pub struct WidgetsDemoState {
    // Combos
    pub combo_item_idx: usize,
    pub combo_alt_idx: usize,
    pub combo_auto_resize: bool,
    pub combo_show_index_prefix: bool,
    pub combo_use_disabled_preview: bool,
    pub combo_color_idx: usize,
    pub combo_open_count: u32,

    // ListBoxes
    pub listbox_selected_idx: usize,
    pub listbox_compact_idx: usize,
    pub listbox_multi_mask: u32,
    pub listbox_filter: String,
    pub listbox_transfer_active_mask: u32,
    pub listbox_left_cursor: usize,
    pub listbox_right_cursor: usize,

    // Trees
    pub tree_selection_mask: u32,
    pub tree_default_open_first: bool,
    pub tree_show_leaf_bullets: bool,
    pub tree_show_closable_header: bool,
    pub tree_force_open_cmd: Option<bool>,
    pub tree_last_clicked: i32,

    // Sliders & Drags
    pub slider_flags: u32,
    pub drag_i: i32,
    pub drag_i_bounded: i32,
    pub drag_f: f32,
    pub drag_f_small: f32,
    pub drag_f2: [f32; 2],
    pub drag_f3: [f32; 3],
    pub drag_scalar_f: f32,
    pub slider_i: i32,
    pub slider_i_flags: i32,
    pub slider_f: f32,
    pub slider_f_log: f32,
    pub slider_f2: [f32; 2],
    pub slider_f3: [f32; 3],
    pub slider_angle_rad: f32,
    pub input_i: i32,
    pub input_f: f32,
    pub input_step_i: i32,
    pub input_step_f: f32,
    pub last_edited_label: &'static str,

    // Progress & Plots
    pub progress_animate: bool,
    pub progress: f32,
    pub progress_dir: f32,
    pub progress_speed: f32,
    pub plot_animate: bool,
    pub plot_phase: f32,
    pub plot_scale_min: f32,
    pub plot_scale_max: f32,
    pub plot_samples: [f32; PLOT_SAMPLE_COUNT],

    // Tooltips
    pub tooltip_mode: i32,
    pub tooltip_disable_target: bool,
    pub tooltip_hover_counter: u32,
    pub tooltip_progress: f32,

    // Colors
    pub color_rgb: [f32; 3],
    pub color_rgba: [f32; 4],
    pub color_picker_rgb: [f32; 3],
    pub color_picker_rgba: [f32; 4],
    pub color_backup_rgba: [f32; 4],
    pub color_show_picker_inline: bool,
    pub color_hsv_tint_strength: f32,
    pub color_palette_selected: usize,
    pub color_palette: [[f32; 4]; COLOR_PALETTE_COUNT],
}

impl Default for WidgetsDemoState {
    fn default() -> Self {
        Self::new()
    }
}

impl WidgetsDemoState {
    /// Creates a new [`WidgetsDemoState`] initialized to Dear ImGui demo defaults.
    pub fn new() -> Self {
        let mut palette = [[0.0_f32; 4]; COLOR_PALETTE_COUNT];
        for (i, swatch) in palette.iter_mut().enumerate() {
            let hue = i as f32 / COLOR_PALETTE_COUNT as f32;
            let (r, g, b) = hsv_to_rgb(hue, 0.8, 0.8);
            *swatch = [r, g, b, 1.0];
        }

        let mut samples = [0.0_f32; PLOT_SAMPLE_COUNT];
        fill_wave_samples(&mut samples, 0.0);

        Self {
            // Combos
            combo_item_idx: 0,
            combo_alt_idx: 2,
            combo_auto_resize: true,
            combo_show_index_prefix: false,
            combo_use_disabled_preview: false,
            combo_color_idx: 0,
            combo_open_count: 0,

            // ListBoxes
            listbox_selected_idx: 1,
            listbox_compact_idx: 0,
            listbox_multi_mask: 0b0000_0101,
            listbox_filter: String::new(),
            listbox_transfer_active_mask: 0b0000_0011,
            listbox_left_cursor: 2,
            listbox_right_cursor: 0,

            // Trees
            tree_selection_mask: 1 << 2,
            tree_default_open_first: true,
            tree_show_leaf_bullets: true,
            tree_show_closable_header: true,
            tree_force_open_cmd: None,
            tree_last_clicked: -1,

            // Sliders & Drags
            slider_flags: SliderFlags::NONE.bits(),
            drag_i: 50,
            drag_i_bounded: 42,
            drag_f: 1.0,
            drag_f_small: 0.0067,
            drag_f2: [0.25, 0.75],
            drag_f3: [1.0, 2.0, 3.0],
            drag_scalar_f: 10.0,
            slider_i: 25,
            slider_i_flags: 50,
            slider_f: 0.123,
            slider_f_log: 10.0,
            slider_f2: [0.2, 0.8],
            slider_f3: [0.1, 0.5, 0.9],
            slider_angle_rad: 0.0,
            input_i: 123,
            input_f: 0.001,
            input_step_i: 1,
            input_step_f: 0.25,
            last_edited_label: "none",

            // Progress & Plots
            progress_animate: true,
            progress: 0.0,
            progress_dir: 1.0,
            progress_speed: 0.4,
            plot_animate: false,
            plot_phase: 0.0,
            plot_scale_min: -1.0,
            plot_scale_max: 1.0,
            plot_samples: samples,

            // Tooltips
            tooltip_mode: 0,
            tooltip_disable_target: true,
            tooltip_hover_counter: 0,
            tooltip_progress: 0.68,

            // Colors
            color_rgb: [1.0, 0.0, 0.2],
            color_rgba: [0.4, 0.7, 0.0, 0.5],
            color_picker_rgb: [0.26, 0.59, 0.98],
            color_picker_rgba: [0.95, 0.45, 0.20, 0.85],
            color_backup_rgba: [0.4, 0.7, 0.0, 0.5],
            color_show_picker_inline: false,
            color_hsv_tint_strength: 0.6,
            color_palette_selected: 0,
            color_palette: palette,
        }
    }

    /// Advances time-driven progress bar and waveform plot animation by `dt` seconds.
    pub fn step_animations(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.25);
        if self.progress_animate {
            self.progress += self.progress_dir * self.progress_speed * dt;
            if self.progress >= 1.1 {
                self.progress = 1.1;
                self.progress_dir = -1.0;
            } else if self.progress <= -0.1 {
                self.progress = -0.1;
                self.progress_dir = 1.0;
            }
        }
        if self.plot_animate {
            self.plot_phase = (self.plot_phase + dt * 2.0).rem_euclid(TAU);
            fill_wave_samples(&mut self.plot_samples, self.plot_phase);
        }
    }

    /// Returns the currently selected item label in the primary combo box.
    #[inline]
    pub fn current_combo_label(&self) -> &'static str {
        DEMO_COMBO_ITEMS[self.combo_item_idx.min(DEMO_COMBO_ITEMS.len() - 1)]
    }

    /// Returns the arithmetic mean of [`Self::plot_samples`].
    pub fn plot_average(&self) -> f32 {
        let mut sum = 0.0_f32;
        for &v in &self.plot_samples {
            sum += v;
        }
        sum / (PLOT_SAMPLE_COUNT as f32)
    }

    /// Formats `self.color_rgba` into an uppercase `#RRGGBBAA` hex string on the stack.
    pub fn format_rgba_hex(&self) -> StackFmt<16> {
        format_rgba_hex_impl(self.color_rgba)
    }
}

// ---------------------------------------------------------------------------
// Internal zero-allocation helpers
// ---------------------------------------------------------------------------

fn fill_wave_samples(out: &mut [f32; PLOT_SAMPLE_COUNT], phase: f32) {
    let denom = PLOT_SAMPLE_COUNT as f32;
    for (i, slot) in out.iter_mut().enumerate() {
        let x = (i as f32 / denom) * TAU + phase;
        *slot = (x.sin() * 0.7) + ((x * 3.0).sin() * 0.25);
    }
}

fn format_rgba_hex_impl(col: [f32; 4]) -> StackFmt<16> {
    let r = (col[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (col[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (col[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    let a = (col[3].clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut buf = StackFmt::<16>::new();
    let _ = write!(&mut buf, "#{r:02X}{g:02X}{b:02X}{a:02X}");
    buf
}

fn float_array_to_col32(col: [f32; 4]) -> u32 {
    let r = (col[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (col[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (col[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    let a = (col[3].clamp(0.0, 1.0) * 255.0).round() as u8;
    im_col32(r, g, b, a)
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
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

fn demo_help_marker(ctx: &mut Context, desc: &str) {
    text_disabled(ctx, "(?)");
    if ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos)
        && ctx.is_item_hovered(HoveredFlags::ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
        && ctx.current_window().clip_rect.contains(ctx.io.mouse_pos)
        && !ctx.active_id.is_valid()
    {
        let saved = ctx.last_item_data;
        if begin_tooltip(ctx) {
            text_wrapped(ctx, desc);
            end_tooltip(ctx);
        }
        ctx.last_item_data = saved;
    }
}

fn section_heading(ctx: &mut Context, title: &str) {
    ctx.spacing();
    text_colored(ctx, ctx.get_color_u32(Col::CheckMark), title);
    separator(ctx);
}

fn format_combo_preview(index: usize, show_prefix: bool) -> StackFmt<48> {
    let safe_idx = index.min(DEMO_COMBO_ITEMS.len() - 1);
    let mut buf = StackFmt::<48>::new();
    if show_prefix {
        let _ = write!(&mut buf, "[{safe_idx}] {}", DEMO_COMBO_ITEMS[safe_idx]);
    } else {
        let _ = write!(&mut buf, "{}", DEMO_COMBO_ITEMS[safe_idx]);
    }
    buf
}

fn record_edit(ctx: &Context, state: &mut WidgetsDemoState, label: &'static str) {
    if ctx.is_item_edited() {
        state.last_edited_label = label;
    }
}

// ---------------------------------------------------------------------------
// 1. Combos Demo (`imgui_demo.cpp` -> Widgets/Combo)
// ---------------------------------------------------------------------------

/// Renders Dear ImGui's **Widgets / Combo** demo section.
pub fn show_widgets_combos_demo(ctx: &mut Context, state: &mut WidgetsDemoState) {
    section_heading(ctx, "Combos");
    text(ctx, "Combo boxes with preview formatting, auto-resize, and arrow-only popup:");
    ctx.same_line();
    demo_help_marker(
        ctx,
        "Demonstrates BeginCombo / BeginComboEx / EndCombo with selectable items, \
         custom preview labels, disabled preview state, and a compact arrow-only selector.",
    );

    checkbox(ctx, "Auto-resize popup##Combo", &mut state.combo_auto_resize);
    ctx.same_line();
    checkbox(
        ctx,
        "Index prefix preview##Combo",
        &mut state.combo_show_index_prefix,
    );
    ctx.same_line();
    checkbox(
        ctx,
        "Disable primary##Combo",
        &mut state.combo_use_disabled_preview,
    );

    let preview = format_combo_preview(state.combo_item_idx, state.combo_show_index_prefix);
    let popup_flags = if state.combo_auto_resize {
        WindowFlags::ALWAYS_AUTO_RESIZE
    } else {
        WindowFlags::NONE
    };

    ctx.begin_disabled(state.combo_use_disabled_preview);
    if begin_combo_ex(ctx, "combo 1##Widgets", preview.as_str(), popup_flags) {
        state.combo_open_count = state.combo_open_count.saturating_add(1);
        for (i, item) in DEMO_COMBO_ITEMS.iter().enumerate() {
            let is_selected = state.combo_item_idx == i;
            let mut row = StackFmt::<48>::new();
            let _ = write!(&mut row, "{item}##Combo1_{i}");
            if selectable(ctx, row.as_str(), is_selected) {
                state.combo_item_idx = i;
                ctx.close_current_popup();
            }
        }
        end_combo(ctx);
    }
    ctx.end_disabled();

    // Compact arrow-only trigger mimicking ImGuiComboFlags_NoPreview.
    align_text_to_frame_padding(ctx);
    text(ctx, "Arrow-only trigger:");
    ctx.same_line();
    if arrow_button(ctx, "##ComboPrev", Direction::Left) {
        state.combo_alt_idx = if state.combo_alt_idx == 0 {
            DEMO_COMBO_ITEMS.len() - 1
        } else {
            state.combo_alt_idx - 1
        };
    }
    ctx.same_line();
    if arrow_button(ctx, "##ComboNext", Direction::Right) {
        state.combo_alt_idx = (state.combo_alt_idx + 1) % DEMO_COMBO_ITEMS.len();
    }
    ctx.same_line();
    if button(ctx, "Pick...##ComboArrowPopup") {
        ctx.open_popup("##ComboArrowMenu");
    }
    if ctx.begin_popup("##ComboArrowMenu") {
        for (i, item) in DEMO_COMBO_ITEMS.iter().take(6).enumerate() {
            if selectable(ctx, item, state.combo_alt_idx == i) {
                state.combo_alt_idx = i;
                ctx.close_current_popup();
            }
        }
        ctx.end_popup();
    }
    ctx.same_line();
    let alt_lbl = DEMO_COMBO_ITEMS[state.combo_alt_idx.min(DEMO_COMBO_ITEMS.len() - 1)];
    let mut alt_buf = StackFmt::<64>::new();
    let _ = write!(&mut alt_buf, "selected = {alt_lbl}");
    text_disabled(ctx, alt_buf.as_str());

    // Color swatch combo.
    const COLOR_NAMES: [&str; 4] = ["Coral Red", "Meadow Green", "Sky Blue", "Amber Gold"];
    const COLOR_SWATCHES: [[f32; 4]; 4] = [
        [0.92, 0.32, 0.28, 1.0],
        [0.24, 0.76, 0.42, 1.0],
        [0.26, 0.59, 0.98, 1.0],
        [0.96, 0.72, 0.16, 1.0],
    ];
    let cidx = state.combo_color_idx.min(COLOR_NAMES.len() - 1);
    let _ = color_button(ctx, "##ComboPreviewSwatch", COLOR_SWATCHES[cidx], Vec2::ZERO);
    ctx.same_line();
    if begin_combo(ctx, "Color Combo##Widgets", COLOR_NAMES[cidx]) {
        for (i, name) in COLOR_NAMES.iter().enumerate() {
            let mut lbl = StackFmt::<48>::new();
            let _ = write!(&mut lbl, "{name}##ColCombo_{i}");
            if selectable(ctx, lbl.as_str(), state.combo_color_idx == i) {
                state.combo_color_idx = i;
                ctx.close_current_popup();
            }
        }
        end_combo(ctx);
    }

    let mut summary = StackFmt::<64>::new();
    let _ = write!(
        &mut summary,
        "Primary: {} (open frames seen: {})",
        state.current_combo_label(),
        state.combo_open_count
    );
    text_disabled(ctx, summary.as_str());
}

// ---------------------------------------------------------------------------
// 2. ListBoxes Demo (`imgui_demo.cpp` -> Widgets/List Boxes)
// ---------------------------------------------------------------------------

/// Renders Dear ImGui's **Widgets / List Boxes** demo section.
pub fn show_widgets_listboxes_demo(ctx: &mut Context, state: &mut WidgetsDemoState) {
    section_heading(ctx, "List Boxes");
    text(ctx, "Single-select, multi-select, filtered, and dual-list transfer boxes:");

    let row_h = ctx.fonts.font_size + ctx.style.item_spacing.y;

    // 1) Classic single-select list box.
    if begin_list_box(ctx, "listbox 1##Widgets", Vec2::new(220.0, row_h * 5.25)) {
        for (i, item) in DEMO_COMBO_ITEMS.iter().enumerate() {
            let selected = state.listbox_selected_idx == i;
            let mut lbl = StackFmt::<48>::new();
            let _ = write!(&mut lbl, "{item}##LB1_{i}");
            if selectable(ctx, lbl.as_str(), selected) {
                state.listbox_selected_idx = i;
            }
        }
        end_list_box(ctx);
    }
    let sel_lbl = DEMO_COMBO_ITEMS[state.listbox_selected_idx.min(DEMO_COMBO_ITEMS.len() - 1)];
    let mut sel_buf = StackFmt::<64>::new();
    let _ = write!(&mut sel_buf, "Selected: {sel_lbl} (#{})", state.listbox_selected_idx);
    text_disabled(ctx, sel_buf.as_str());

    // 2) Full-width compact list box.
    if begin_list_box(ctx, "listbox 2 (full width)##Widgets", Vec2::new(-1.0, row_h * 3.5)) {
        for (i, item) in DEMO_COMBO_ITEMS.iter().take(6).enumerate() {
            let mut lbl = StackFmt::<48>::new();
            let _ = write!(&mut lbl, "Row {i}: {item}##LB2_{i}");
            if selectable(ctx, lbl.as_str(), state.listbox_compact_idx == i) {
                state.listbox_compact_idx = i;
            }
        }
        end_list_box(ctx);
    }

    // 3) Multi-select bitmask list box with quick batch controls.
    text(ctx, "Multi-select (click to toggle):");
    ctx.same_line();
    if small_button(ctx, "All##LBMulti") {
        state.listbox_multi_mask = (1u32 << DEMO_TRANSFER_ITEMS.len()) - 1;
    }
    ctx.same_line();
    if small_button(ctx, "None##LBMulti") {
        state.listbox_multi_mask = 0;
    }
    if begin_list_box(ctx, "##LBMultiBox", Vec2::new(220.0, row_h * 4.5)) {
        for (i, item) in DEMO_TRANSFER_ITEMS.iter().enumerate() {
            let bit = 1u32 << i;
            let selected = (state.listbox_multi_mask & bit) != 0;
            let mut lbl = StackFmt::<48>::new();
            let _ = write!(&mut lbl, "{item}##LBM_{i}");
            if selectable(ctx, lbl.as_str(), selected) {
                state.listbox_multi_mask ^= bit;
            }
        }
        end_list_box(ctx);
    }
    let mut multi_buf = StackFmt::<64>::new();
    let _ = write!(
        &mut multi_buf,
        "Selected count: {} (mask = 0x{:02X})",
        state.listbox_multi_mask.count_ones(),
        state.listbox_multi_mask
    );
    text_disabled(ctx, multi_buf.as_str());

    // 4) Filtered list box (zero heap allocation during filtering).
    ctx.set_next_item_width(220.0);
    input_text(ctx, "Filter##LBFilter", &mut state.listbox_filter, 64);
    let mut matches = 0usize;
    if begin_list_box(ctx, "##LBFiltered", Vec2::new(220.0, row_h * 4.25)) {
        for (i, item) in DEMO_TRANSFER_ITEMS.iter().enumerate() {
            if !contains_ascii_case_insensitive(item, &state.listbox_filter) {
                continue;
            }
            matches += 1;
            let mut lbl = StackFmt::<48>::new();
            let _ = write!(&mut lbl, "{item}##LBF_{i}");
            if selectable(ctx, lbl.as_str(), state.listbox_selected_idx == i) {
                state.listbox_selected_idx = i;
            }
        }
        if matches == 0 {
            text_disabled(ctx, "(no matches)");
        }
        end_list_box(ctx);
    }

    // 5) Dual-list transfer shuttle.
    text(ctx, "Dual-list transfer:");
    ctx.begin_group();
    text_disabled(ctx, "Available");
    if begin_list_box(ctx, "##LBAvail", Vec2::new(130.0, row_h * 4.5)) {
        for (i, item) in DEMO_TRANSFER_ITEMS.iter().enumerate() {
            if (state.listbox_transfer_active_mask & (1u32 << i)) != 0 {
                continue;
            }
            if selectable(ctx, item, state.listbox_left_cursor == i) {
                state.listbox_left_cursor = i;
            }
        }
        end_list_box(ctx);
    }
    ctx.end_group();

    ctx.same_line();
    ctx.begin_group();
    ctx.dummy(Vec2::new(0.0, ctx.fonts.font_size));
    if button_ex(ctx, ">##LBAdd", Vec2::new(32.0, 0.0)) {
        state.listbox_transfer_active_mask |= 1u32 << state.listbox_left_cursor.min(7);
    }
    if button_ex(ctx, "<##LBRem", Vec2::new(32.0, 0.0)) {
        state.listbox_transfer_active_mask &= !(1u32 << state.listbox_right_cursor.min(7));
    }
    if button_ex(ctx, ">>##LBAddAll", Vec2::new(32.0, 0.0)) {
        state.listbox_transfer_active_mask = (1u32 << DEMO_TRANSFER_ITEMS.len()) - 1;
    }
    if button_ex(ctx, "<<##LBRemAll", Vec2::new(32.0, 0.0)) {
        state.listbox_transfer_active_mask = 0;
    }
    ctx.end_group();

    ctx.same_line();
    ctx.begin_group();
    text_disabled(ctx, "Active");
    if begin_list_box(ctx, "##LBActive", Vec2::new(130.0, row_h * 4.5)) {
        for (i, item) in DEMO_TRANSFER_ITEMS.iter().enumerate() {
            if (state.listbox_transfer_active_mask & (1u32 << i)) == 0 {
                continue;
            }
            if selectable(ctx, item, state.listbox_right_cursor == i) {
                state.listbox_right_cursor = i;
            }
        }
        end_list_box(ctx);
    }
    ctx.end_group();
}

// ---------------------------------------------------------------------------
// 3. Trees Demo (`imgui_demo.cpp` -> Widgets/Trees)
// ---------------------------------------------------------------------------

/// Renders Dear ImGui's **Widgets / Trees** demo section.
pub fn show_widgets_trees_demo(ctx: &mut Context, state: &mut WidgetsDemoState) {
    section_heading(ctx, "Trees");

    checkbox(ctx, "Default open first node", &mut state.tree_default_open_first);
    ctx.same_line();
    checkbox(ctx, "Show leaf bullets", &mut state.tree_show_leaf_bullets);
    ctx.same_line();
    if small_button(ctx, "Expand All##Trees") {
        state.tree_force_open_cmd = Some(true);
    }
    ctx.same_line();
    if small_button(ctx, "Collapse All##Trees") {
        state.tree_force_open_cmd = Some(false);
    }

    let forced_open = state.tree_force_open_cmd.take();

    // Basic nested trees.
    if let Some(open) = forced_open {
        ctx.set_next_item_open(open, Cond::ALWAYS);
    }
    if tree_node_ex(ctx, "Basic trees##Widgets", state.tree_default_open_first) {
        for i in 0..4 {
            let mut label = StackFmt::<48>::new();
            let _ = write!(&mut label, "Child {i}##BasicTree");
            if let Some(open) = forced_open {
                ctx.set_next_item_open(open, Cond::ALWAYS);
            }
            if tree_node_ex(ctx, label.as_str(), i == 0 && state.tree_default_open_first) {
                text(ctx, "blah blah");
                ctx.same_line();
                if small_button(ctx, "button") {
                    state.tree_last_clicked = i;
                }
                tree_pop(ctx);
            }
        }
        tree_pop(ctx);
    }

    // Advanced selectable tree list.
    if let Some(open) = forced_open {
        ctx.set_next_item_open(open, Cond::ALWAYS);
    }
    if tree_node_ex(ctx, "Advanced, with Selectable nodes##Widgets", false) {
        for (i, label) in DEMO_TREE_ITEMS.iter().enumerate() {
            let bit = 1u32 << i;
            let is_selected = (state.tree_selection_mask & bit) != 0;
            if i < 3 {
                if tree_node(ctx, label) {
                    if selectable(ctx, "Inspect details##Tree", is_selected) {
                        state.tree_selection_mask = bit;
                        state.tree_last_clicked = i as i32;
                    }
                    text_disabled(ctx, "Sub-item content inside node");
                    tree_pop(ctx);
                }
            } else {
                if state.tree_show_leaf_bullets {
                    bullet_text(ctx, "");
                    ctx.same_line_ex(0.0, 4.0);
                }
                let mut leaf_lbl = StackFmt::<64>::new();
                let _ = write!(&mut leaf_lbl, "{label}##TreeLeaf_{i}");
                if selectable_ex(ctx, leaf_lbl.as_str(), is_selected, Vec2::ZERO) {
                    state.tree_selection_mask = bit;
                    state.tree_last_clicked = i as i32;
                }
            }
        }
        let mut mask_buf = StackFmt::<64>::new();
        let _ = write!(
            &mut mask_buf,
            "selection_mask = 0x{:02X} | last_clicked = {}",
            state.tree_selection_mask, state.tree_last_clicked
        );
        text_disabled(ctx, mask_buf.as_str());
        tree_pop(ctx);
    }

    // Scene-like hierarchy.
    if let Some(open) = forced_open {
        ctx.set_next_item_open(open, Cond::ALWAYS);
    }
    if tree_node_ex(ctx, "Scene Hierarchy##Widgets", false) {
        const GROUPS: [(&str, [&str; 2]); 3] = [
            ("Transforms", ["PlayerRig", "WorldOrigin"]),
            ("Meshes", ["TerrainPatch", "SkyDome"]),
            ("Lights", ["SunDirectional", "FillPoint"]),
        ];
        for (group_name, entries) in GROUPS {
            if let Some(open) = forced_open {
                ctx.set_next_item_open(open, Cond::ALWAYS);
            }
            if tree_node(ctx, group_name) {
                for entry in entries {
                    bullet_text(ctx, entry);
                }
                tree_pop(ctx);
            }
        }
        tree_pop(ctx);
    }

    // Collapsing headers (matching Dear ImGui's "Collapsing Headers").
    checkbox(
        ctx,
        "Show closable header##Trees",
        &mut state.tree_show_closable_header,
    );
    if collapsing_header_ex(ctx, "Header##WidgetsTrees", false) {
        text(ctx, "IsItemHovered / IsItemActive can query collapsing headers too.");
        for i in 0..3 {
            let mut item_buf = StackFmt::<48>::new();
            let _ = write!(&mut item_buf, "Some content {i}");
            bullet_text(ctx, item_buf.as_str());
        }
    }
    if collapsing_header_closable(
        ctx,
        "Header with a close button##WidgetsTrees",
        &mut state.tree_show_closable_header,
        false,
    ) {
        text(ctx, "Click the X button on the right to hide this collapsing header.");
    }
}

// ---------------------------------------------------------------------------
// 4. Sliders & Drags Demo (`imgui_demo.cpp` -> Widgets/Drags & Sliders)
// ---------------------------------------------------------------------------

/// Renders Dear ImGui's **Widgets / Drags, Sliders & Data Inputs** demo section.
pub fn show_widgets_sliders_drags_demo(ctx: &mut Context, state: &mut WidgetsDemoState) {
    section_heading(ctx, "Sliders & Drags");

    // Interactive SliderFlags checkboxes matching imgui_demo.cpp.
    text(ctx, "Shared SliderFlags:");
    checkbox_flags(
        ctx,
        "AlwaysClamp",
        &mut state.slider_flags,
        SliderFlags::ALWAYS_CLAMP.bits(),
    );
    ctx.same_line();
    checkbox_flags(
        ctx,
        "Logarithmic",
        &mut state.slider_flags,
        SliderFlags::LOGARITHMIC.bits(),
    );
    ctx.same_line();
    checkbox_flags(
        ctx,
        "NoInput",
        &mut state.slider_flags,
        SliderFlags::NO_INPUT.bits(),
    );
    checkbox_flags(
        ctx,
        "WrapAround",
        &mut state.slider_flags,
        SliderFlags::WRAP_AROUND.bits(),
    );
    ctx.same_line();
    checkbox_flags(
        ctx,
        "NoRoundToFormat",
        &mut state.slider_flags,
        SliderFlags::NO_ROUND_TO_FORMAT.bits(),
    );

    let active_flags = SliderFlags(state.slider_flags);

    separator(ctx);
    text_disabled(ctx, "Drags");
    drag_int(ctx, "drag int##Widgets", &mut state.drag_i, 1.0, 0, 100);
    record_edit(ctx, state, "drag int");
    drag_int(ctx, "drag int 0..100##Widgets", &mut state.drag_i_bounded, 0.5, 0, 100);
    record_edit(ctx, state, "drag int 0..100");
    drag_float(ctx, "drag float##Widgets", &mut state.drag_f, 0.05, -10.0, 10.0);
    record_edit(ctx, state, "drag float");
    drag_float(
        ctx,
        "drag small float##Widgets",
        &mut state.drag_f_small,
        0.0001,
        0.0,
        1.0,
    );
    record_edit(ctx, state, "drag small float");
    drag_scalar_f32(
        ctx,
        "drag scalar (flags)##Widgets",
        &mut state.drag_scalar_f,
        0.25,
        0.0,
        100.0,
        active_flags,
    );
    record_edit(ctx, state, "drag scalar");
    drag_float2(ctx, "drag float2##Widgets", &mut state.drag_f2, 0.05, -5.0, 5.0);
    record_edit(ctx, state, "drag float2");
    drag_float3(ctx, "drag float3##Widgets", &mut state.drag_f3, 0.05, -5.0, 5.0);
    record_edit(ctx, state, "drag float3");

    separator(ctx);
    text_disabled(ctx, "Sliders");
    slider_int(ctx, "slider int (0..100)##Widgets", &mut state.slider_i, 0, 100);
    record_edit(ctx, state, "slider int");
    slider_scalar_i32(
        ctx,
        "slider int (flags)##Widgets",
        &mut state.slider_i_flags,
        0,
        100,
        active_flags,
    );
    record_edit(ctx, state, "slider int (flags)");
    slider_float(ctx, "slider float (0..1)##Widgets", &mut state.slider_f, 0.0, 1.0);
    record_edit(ctx, state, "slider float");
    slider_scalar_f32(
        ctx,
        "slider float (log)##Widgets",
        &mut state.slider_f_log,
        1.0,
        1000.0,
        SliderFlags::LOGARITHMIC,
    );
    record_edit(ctx, state, "slider float (log)");
    slider_float2(ctx, "slider float2##Widgets", &mut state.slider_f2, 0.0, 1.0);
    record_edit(ctx, state, "slider float2");
    slider_float3(ctx, "slider float3##Widgets", &mut state.slider_f3, 0.0, 1.0);
    record_edit(ctx, state, "slider float3");

    // Angle slider (radians + degrees synced readout).
    let deg_limit = 360.0_f32.to_radians();
    slider_float(
        ctx,
        "slider angle (rad)##Widgets",
        &mut state.slider_angle_rad,
        -deg_limit,
        deg_limit,
    );
    record_edit(ctx, state, "slider angle");
    ctx.same_line();
    let mut deg_buf = StackFmt::<48>::new();
    let _ = write!(&mut deg_buf, "{:.1} deg", state.slider_angle_rad.to_degrees());
    text_disabled(ctx, deg_buf.as_str());

    separator(ctx);
    text_disabled(ctx, "Step Inputs");
    input_int(ctx, "input int##Widgets", &mut state.input_i, state.input_step_i);
    record_edit(ctx, state, "input int");
    input_float(ctx, "input float##Widgets", &mut state.input_f, state.input_step_f);
    record_edit(ctx, state, "input float");

    let mut edit_buf = StackFmt::<64>::new();
    let _ = write!(&mut edit_buf, "Last edited widget: {}", state.last_edited_label);
    text_disabled(ctx, edit_buf.as_str());
}

// ---------------------------------------------------------------------------
// 5. Progress & Plots Demo (`imgui_demo.cpp` -> Widgets/Progress & Plotting)
// ---------------------------------------------------------------------------

/// Renders Dear ImGui's **Widgets / Progress Bars & Plots** demo section.
pub fn show_widgets_progress_demo(ctx: &mut Context, state: &mut WidgetsDemoState) {
    section_heading(ctx, "Progress Bars & Plots");

    // Advance animation using context delta time.
    state.step_animations(ctx.io.delta_time);

    checkbox(ctx, "Animate progress##Prog", &mut state.progress_animate);
    ctx.same_line();
    if small_button(ctx, "Reset##Prog") {
        state.progress = 0.0;
        state.progress_dir = 1.0;
    }
    ctx.same_line();
    ctx.set_next_item_width(120.0);
    slider_float(ctx, "Speed##Prog", &mut state.progress_speed, 0.05, 2.0);

    // Classic full-width saturated progress bar.
    progress_bar(ctx, state.progress.clamp(0.0, 1.0));
    ctx.same_line();
    text(ctx, "Progress Bar");

    // Fixed-width progress bar with custom formatted overlay ("N/1753").
    let clamped = state.progress.clamp(0.0, 1.0);
    let mut overlay = StackFmt::<32>::new();
    let _ = write!(&mut overlay, "{}/{}", (clamped * 1753.0) as i32, 1753);
    progress_bar_ex(ctx, clamped, Vec2::new(240.0, 0.0), Some(overlay.as_str()));
    ctx.same_line();
    text(ctx, "Custom overlay");

    // Manual override slider when paused (or to scrub directly).
    slider_float(ctx, "Manual progress##Prog", &mut state.progress, 0.0, 1.0);

    separator(ctx);
    checkbox(ctx, "Animate waveform##Plot", &mut state.plot_animate);
    ctx.same_line();
    if small_button(ctx, "Sample Pulse##Plot") {
        for (i, slot) in state.plot_samples.iter_mut().enumerate() {
            let t = i as f32 / PLOT_SAMPLE_COUNT as f32;
            *slot = if (0.35..0.55).contains(&t) {
                0.95
            } else {
                (t * TAU * 2.0).sin() * 0.25
            };
        }
    }
    let mut avg_buf = StackFmt::<32>::new();
    let _ = write!(&mut avg_buf, "avg {:.2}", state.plot_average());

    plot_lines(
        ctx,
        "Frame Times##PlotLines",
        &state.plot_samples,
        Some(avg_buf.as_str()),
        state.plot_scale_min,
        state.plot_scale_max,
        Vec2::new(260.0, 72.0),
    );
    plot_histogram(
        ctx,
        "Histogram##PlotHist",
        &state.plot_samples,
        Some("samples"),
        state.plot_scale_min,
        state.plot_scale_max,
        Vec2::new(260.0, 72.0),
    );
}

// ---------------------------------------------------------------------------
// 6. Tooltips Demo (`imgui_demo.cpp` -> Widgets/Tooltips)
// ---------------------------------------------------------------------------

/// Renders Dear ImGui's **Widgets / Tooltips** demo section.
pub fn show_widgets_tooltips_demo(ctx: &mut Context, state: &mut WidgetsDemoState) {
    section_heading(ctx, "Tooltips");

    text(ctx, "Mode:");
    ctx.same_line();
    radio_button_int(ctx, "Auto##TipMode", &mut state.tooltip_mode, 0);
    ctx.same_line();
    radio_button_int(ctx, "Muted##TipMode", &mut state.tooltip_mode, 1);
    ctx.same_line();
    radio_button_int(ctx, "Preview##TipMode", &mut state.tooltip_mode, 2);

    // 1) Basic set_tooltip.
    let _ = button(ctx, "Hover me (simple tooltip)##Tip");
    if state.tooltip_mode == 2
        || (state.tooltip_mode == 0 && ctx.is_item_hovered(HoveredFlags::NONE))
    {
        state.tooltip_hover_counter = state.tooltip_hover_counter.saturating_add(1);
        set_tooltip(ctx, "I am a tooltip");
    }

    ctx.same_line();
    // 2) Rich composite tooltip with embedded widgets.
    let _ = button(ctx, "Hover me (rich tooltip)##Tip");
    if state.tooltip_mode == 0 && begin_item_tooltip(ctx) {
        text(ctx, "Rich Tooltip");
        separator(ctx);
        let mut pos_buf = StackFmt::<64>::new();
        let _ = write!(
            &mut pos_buf,
            "Mouse: ({:.0}, {:.0}) | Frame {}",
            ctx.io.mouse_pos.x, ctx.io.mouse_pos.y, ctx.frame_count
        );
        text_disabled(ctx, pos_buf.as_str());
        progress_bar_ex(ctx, state.tooltip_progress, Vec2::new(180.0, 0.0), Some("68%"));
        let _ = color_button(ctx, "##TipSwatch", state.color_rgba, Vec2::new(18.0, 18.0));
        ctx.same_line();
        text_unformatted(ctx, "Embedded swatch");
        end_tooltip(ctx);
    }

    // 3) Tooltip over a disabled item (`HoveredFlags::ALLOW_WHEN_DISABLED`).
    checkbox(ctx, "Disable button below##Tip", &mut state.tooltip_disable_target);
    ctx.begin_disabled(state.tooltip_disable_target);
    let _ = button(ctx, "Disabled target##Tip");
    ctx.end_disabled();
    if state.tooltip_mode == 0 && ctx.is_item_hovered(HoveredFlags::ALLOW_WHEN_DISABLED) {
        set_tooltip(ctx, "Tooltip works even while the widget is disabled!");
    }

    // 4) Inline HelpMarker demonstration.
    text(ctx, "Hover the marker for wrapped help:");
    ctx.same_line();
    demo_help_marker(
        ctx,
        "Tooltips in Dear ImGui are regular windows positioned near the cursor. \
         They can contain text, progress bars, plots, and color swatches.",
    );

    let mut tip_stats = StackFmt::<64>::new();
    let _ = write!(
        &mut tip_stats,
        "Tooltip trigger frames counted: {}",
        state.tooltip_hover_counter
    );
    text_disabled(ctx, tip_stats.as_str());
}

// ---------------------------------------------------------------------------
// 7. Color Demo (`imgui_demo.cpp` -> Widgets/Color)
// ---------------------------------------------------------------------------

/// Renders Dear ImGui's **Widgets / Color / Picker** demo section.
pub fn show_widgets_color_demo(ctx: &mut Context, state: &mut WidgetsDemoState) {
    section_heading(ctx, "Color & Pickers");

    color_edit3(ctx, "color 1 (RGB)##Widgets", &mut state.color_rgb);
    color_edit4(ctx, "color 2 (RGBA)##Widgets", &mut state.color_rgba);

    // Live RGB <-> HSV + Hex inspector.
    let (h, s, v) = rgb_to_hsv(state.color_rgba[0], state.color_rgba[1], state.color_rgba[2]);
    let hex = state.format_rgba_hex();
    let mut hsv_buf = StackFmt::<96>::new();
    let _ = write!(
        &mut hsv_buf,
        "Hex: {} | HSV: ({:.2}, {:.2}, {:.2})",
        hex.as_str(),
        h,
        s,
        v
    );
    text_colored(ctx, float_array_to_col32(state.color_rgba), hsv_buf.as_str());

    // ColorButton + Popup Picker matching Dear ImGui's "Color widget with Popup".
    align_text_to_frame_padding(ctx);
    text(ctx, "Swatch with popup picker:");
    ctx.same_line();
    if color_button(ctx, "##ColorPopupTrigger", state.color_rgba, Vec2::new(36.0, 22.0)) {
        state.color_backup_rgba = state.color_rgba;
        ctx.open_popup("##ColorPickerPopup");
    }
    if ctx.begin_popup("##ColorPickerPopup") {
        text(ctx, "CUSTOM COLOR PICKER");
        separator(ctx);
        color_picker4(ctx, "##PopupPicker4", &mut state.color_rgba);
        separator(ctx);
        if button(ctx, "Restore Previous") {
            state.color_rgba = state.color_backup_rgba;
        }
        ctx.same_line();
        if button(ctx, "Close") {
            ctx.close_current_popup();
        }
        ctx.end_popup();
    }

    // Inline preset buttons.
    const PRESETS: [(&str, [f32; 4]); 4] = [
        ("Red", [0.92, 0.22, 0.20, 1.0]),
        ("Green", [0.22, 0.78, 0.38, 1.0]),
        ("Blue", [0.26, 0.59, 0.98, 1.0]),
        ("Glass", [0.40, 0.70, 0.95, 0.45]),
    ];
    for (i, (name, rgba)) in PRESETS.iter().enumerate() {
        if i > 0 {
            ctx.same_line();
        }
        let mut lbl = StackFmt::<32>::new();
        let _ = write!(&mut lbl, "{name}##ColPreset");
        if small_button(ctx, lbl.as_str()) {
            state.color_rgba = *rgba;
            state.color_rgb = [rgba[0], rgba[1], rgba[2]];
        }
    }

    // 32-swatch HSV palette grid (8 per row).
    text(ctx, "HSV Palette (click a swatch to apply):");
    ctx.push_style_var_vec2(StyleVar::ItemSpacing, Vec2::new(4.0, 4.0));
    for i in 0..COLOR_PALETTE_COUNT {
        if i % 8 != 0 {
            ctx.same_line();
        }
        ctx.push_id_int(i as i32);
        if color_button(ctx, "##PaletteSwatch", state.color_palette[i], Vec2::new(22.0, 22.0)) {
            state.color_palette_selected = i;
            state.color_rgba = state.color_palette[i];
            state.color_rgb = [
                state.color_palette[i][0],
                state.color_palette[i][1],
                state.color_palette[i][2],
            ];
        }
        ctx.pop_id();
    }
    ctx.pop_style_var(1);

    // Optional inline ColorPicker3 / ColorPicker4 expanders.
    checkbox(
        ctx,
        "Show inline ColorPicker3 / ColorPicker4",
        &mut state.color_show_picker_inline,
    );
    if state.color_show_picker_inline {
        ctx.begin_group();
        text_disabled(ctx, "Picker3 (RGB)");
        color_picker3(ctx, "##InlinePicker3", &mut state.color_picker_rgb);
        ctx.end_group();
        ctx.same_line_ex(0.0, 24.0);
        ctx.begin_group();
        text_disabled(ctx, "Picker4 (RGBA)");
        color_picker4(ctx, "##InlinePicker4", &mut state.color_picker_rgba);
        ctx.end_group();
    }

    // Live HSV-tinted buttons loop (mirrors imgui_demo.cpp's 7 rainbow buttons).
    ctx.push_style_var_float(StyleVar::FrameRounding, 4.0);
    slider_float(
        ctx,
        "HSV button saturation",
        &mut state.color_hsv_tint_strength,
        0.1,
        1.0,
    );
    for i in 0..7 {
        if i > 0 {
            ctx.same_line();
        }
        let hue = i as f32 / 7.0;
        let sat = state.color_hsv_tint_strength.clamp(0.1, 1.0);
        let (r0, g0, b0) = hsv_to_rgb(hue, sat, 0.6);
        let (r1, g1, b1) = hsv_to_rgb(hue, (sat + 0.1).min(1.0), 0.7);
        let (r2, g2, b2) = hsv_to_rgb(hue, (sat + 0.2).min(1.0), 0.8);
        ctx.push_style_color(Col::Button, Vec4::new(r0, g0, b0, 1.0));
        ctx.push_style_color(Col::ButtonHovered, Vec4::new(r1, g1, b1, 1.0));
        ctx.push_style_color(Col::ButtonActive, Vec4::new(r2, g2, b2, 1.0));
        let mut lbl = StackFmt::<24>::new();
        let _ = write!(&mut lbl, "Click##HSVBtn{i}");
        if button(ctx, lbl.as_str()) {
            state.color_rgba = [r0, g0, b0, 1.0];
        }
        ctx.pop_style_color(3);
    }
    ctx.pop_style_var(1);
}

// ---------------------------------------------------------------------------
// Convenience All-in-One Renderer
// ---------------------------------------------------------------------------

/// Renders all seven Widgets Demo sections inside collapsible headers.
pub fn show_all_widgets_demo(ctx: &mut Context, state: &mut WidgetsDemoState) {
    if collapsing_header_ex(ctx, "Combos##AllWidgetsDemo", true) {
        show_widgets_combos_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "List Boxes##AllWidgetsDemo", true) {
        show_widgets_listboxes_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Trees##AllWidgetsDemo", true) {
        show_widgets_trees_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Sliders & Drags##AllWidgetsDemo", true) {
        show_widgets_sliders_drags_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Progress & Plots##AllWidgetsDemo", true) {
        show_widgets_progress_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Tooltips##AllWidgetsDemo", true) {
        show_widgets_tooltips_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Color & Pickers##AllWidgetsDemo", true) {
        show_widgets_color_demo(ctx, state);
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn new_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        ctx.io.delta_time = 1.0 / 60.0;
        ctx
    }

    fn assert_valid_draw_data(ctx: &mut Context) {
        let dd = ctx.render();
        assert!(dd.valid, "DrawData must be valid");
        assert!(!dd.commands.is_empty(), "DrawData must contain commands");
        for cmd in dd.commands {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= dd.indices.len());
            for &idx in &dd.indices[cmd.idx_offset as usize..end] {
                assert!((cmd.vtx_offset + idx) < dd.vertices.len() as u32);
            }
        }
    }

    #[test]
    fn default_state_and_helpers_are_consistent() {
        let state = WidgetsDemoState::new();
        assert_eq!(state.current_combo_label(), DEMO_COMBO_ITEMS[0]);
        assert_eq!(state.color_palette.len(), COLOR_PALETTE_COUNT);
        assert_eq!(state.plot_samples.len(), PLOT_SAMPLE_COUNT);
        assert!(state.plot_average().is_finite());

        let hex = state.format_rgba_hex();
        assert_eq!(hex.as_str(), "#66B30080");
        assert!(contains_ascii_case_insensitive("Epsilon", "eps"));
        assert!(!contains_ascii_case_insensitive("Alpha", "xyz"));
    }

    #[test]
    fn progress_and_wave_animations_bounce_and_wrap() {
        let mut state = WidgetsDemoState::new();
        state.progress = 1.05;
        state.progress_dir = 1.0;
        state.progress_speed = 1.0;
        state.plot_animate = true;
        let before = state.plot_samples[0];

        state.step_animations(0.2);
        assert_eq!(state.progress, 1.1);
        assert_eq!(state.progress_dir, -1.0);
        assert_ne!(state.plot_samples[0], before);

        state.progress = -0.05;
        state.step_animations(0.2);
        assert_eq!(state.progress, -0.1);
        assert_eq!(state.progress_dir, 1.0);
    }

    #[test]
    fn all_widgets_demo_sections_render_valid_draw_data() {
        let mut ctx = new_ctx();
        let mut state = WidgetsDemoState::new();
        state.color_show_picker_inline = true;
        state.tooltip_mode = 2; // exercise preview tooltip path

        for frame in 0..4 {
            ctx.new_frame();
            ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::FIRST_USE_EVER);
            ctx.set_next_window_size(Vec2::new(620.0, 680.0), Cond::FIRST_USE_EVER);
            if frame == 1 {
                state.tree_force_open_cmd = Some(true);
            } else if frame == 2 {
                state.tree_force_open_cmd = Some(false);
            }
            if ctx.begin_ex("Widgets Demo Host", None, WindowFlags::NONE) {
                show_all_widgets_demo(&mut ctx, &mut state);
            }
            ctx.end();
            assert_valid_draw_data(&mut ctx);
        }
        assert!(state.tooltip_hover_counter >= 4);
    }

    #[test]
    fn combos_and_color_popup_render_when_opened() {
        let mut ctx = new_ctx();
        let mut state = WidgetsDemoState::new();
        state.combo_show_index_prefix = true;
        state.combo_auto_resize = false;

        ctx.new_frame();
        if ctx.begin("Popup Host") {
            ctx.open_popup("##ColorPickerPopup");
            ctx.open_popup("##ComboArrowMenu");
            show_widgets_combos_demo(&mut ctx, &mut state);
            show_widgets_color_demo(&mut ctx, &mut state);
        }
        ctx.end();
        assert_valid_draw_data(&mut ctx);

        let preview = format_combo_preview(3, true);
        assert_eq!(preview.as_str(), "[3] DDDD");
    }

    #[test]
    fn listboxes_filter_and_transfer_masks_stay_bounded() {
        let mut ctx = new_ctx();
        let mut state = WidgetsDemoState::new();
        state.listbox_filter = String::from("zzz_no_match");
        state.listbox_transfer_active_mask = 0b0000_1111;

        ctx.new_frame();
        if ctx.begin("ListBox Host") {
            show_widgets_listboxes_demo(&mut ctx, &mut state);
        }
        ctx.end();
        assert_valid_draw_data(&mut ctx);
    }

    #[test]
    fn individual_sections_leave_stacks_balanced() {
        let mut ctx = new_ctx();
        let mut state = WidgetsDemoState::new();

        ctx.new_frame();
        if ctx.begin("Balanced Host") {
            show_widgets_combos_demo(&mut ctx, &mut state);
            show_widgets_listboxes_demo(&mut ctx, &mut state);
            show_widgets_trees_demo(&mut ctx, &mut state);
            show_widgets_sliders_drags_demo(&mut ctx, &mut state);
            show_widgets_progress_demo(&mut ctx, &mut state);
            show_widgets_tooltips_demo(&mut ctx, &mut state);
            show_widgets_color_demo(&mut ctx, &mut state);
            assert_eq!(ctx.color_stack.len(), 0);
            assert_eq!(ctx.style_var_stack.len(), 0);
            assert_eq!(ctx.group_stack.len(), 0);
            assert_eq!(ctx.current_window().dc.tree_depth, 0);
        }
        ctx.end();
        assert_valid_draw_data(&mut ctx);
    }

    #[test]
    fn rgb_hsv_roundtrip_for_palette_swatches() {
        let state = WidgetsDemoState::new();
        for swatch in state.color_palette {
            let (h, s, v) = rgb_to_hsv(swatch[0], swatch[1], swatch[2]);
            let (r, g, b) = hsv_to_rgb(h, s, v);
            assert!((r - swatch[0]).abs() < 1e-4);
            assert!((g - swatch[1]).abs() < 1e-4);
            assert!((b - swatch[2]).abs() < 1e-4);
        }
    }
}
