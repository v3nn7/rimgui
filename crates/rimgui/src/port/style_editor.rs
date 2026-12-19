// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 `ShowStyleEditor` port (`StyleEditorState`, `show_style_editor`,
//! style float/`Vec2` editors, and `Col` palette filtering).
//!
//! Pure safe Rust with zero external crates, zero global `static mut`, zero
//! `Rc<RefCell<_>>`, and zero per-frame heap allocations after warmup.

use core::fmt::Write as _;

use crate::context::Context;
use crate::tabs_menus::{
    begin_tab_bar, begin_tab_item, end_tab_bar, end_tab_item,
};
use crate::types::{
    Col, Cond, SliderFlags, StackFmt, Style, Vec2, Vec4, WindowFlags,
};
use crate::widgets::{
    begin_combo, button, checkbox, collapsing_header_ex, color_edit4, drag_float, end_combo,
    input_text_hint, radio_button_int, selectable, separator, slider_float, slider_float2,
    slider_scalar_f32, small_button, text, text_disabled,
};

/// Ordered list of every [`Col`] slot matching Dear ImGui's `ImGuiCol_` enum order.
pub const ALL_COLS: [Col; Col::COUNT] = [
    Col::Text,
    Col::TextDisabled,
    Col::WindowBg,
    Col::ChildBg,
    Col::PopupBg,
    Col::Border,
    Col::BorderShadow,
    Col::FrameBg,
    Col::FrameBgHovered,
    Col::FrameBgActive,
    Col::TitleBg,
    Col::TitleBgActive,
    Col::TitleBgCollapsed,
    Col::MenuBarBg,
    Col::ScrollbarBg,
    Col::ScrollbarGrab,
    Col::ScrollbarGrabHovered,
    Col::ScrollbarGrabActive,
    Col::CheckMark,
    Col::SliderGrab,
    Col::SliderGrabActive,
    Col::Button,
    Col::ButtonHovered,
    Col::ButtonActive,
    Col::Header,
    Col::HeaderHovered,
    Col::HeaderActive,
    Col::Separator,
    Col::SeparatorHovered,
    Col::SeparatorActive,
    Col::ResizeGrip,
    Col::ResizeGripHovered,
    Col::ResizeGripActive,
    Col::InputTextCursor,
    Col::TabHovered,
    Col::Tab,
    Col::TabSelected,
    Col::TabSelectedOverline,
    Col::TabDimmed,
    Col::TabDimmedSelected,
    Col::TabDimmedSelectedOverline,
    Col::PlotLines,
    Col::PlotLinesHovered,
    Col::PlotHistogram,
    Col::PlotHistogramHovered,
    Col::TableHeaderBg,
    Col::TableBorderStrong,
    Col::TableBorderLight,
    Col::TableRowBg,
    Col::TableRowBgAlt,
    Col::TextLink,
    Col::TextSelectedBg,
    Col::TreeLines,
    Col::DragDropTarget,
    Col::NavCursor,
    Col::NavWindowingHighlight,
    Col::NavWindowingDimBg,
    Col::ModalWindowDimBg,
];

/// Alpha visibility filter mode for the `Colors` palette editor.
pub const ALPHA_FILTER_ALL: i32 = 0;
/// Show only opaque color slots (`a >= 1.0`).
pub const ALPHA_FILTER_OPAQUE: i32 = 1;
/// Show only translucent color slots (`a < 1.0`).
pub const ALPHA_FILTER_TRANSLUCENT: i32 = 2;

const FLOAT_EPSILON: f32 = 1e-5;

/// Built-in Dear ImGui theme presets (`StyleColorsDark` / `Light` / `Classic`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum StylePreset {
    #[default]
    Dark = 0,
    Light = 1,
    Classic = 2,
}

impl StylePreset {
    /// All available built-in presets in selector display order.
    pub const ALL: [Self; 3] = [Self::Dark, Self::Light, Self::Classic];

    /// Display name matching Dear ImGui's `ShowStyleSelector` combo entries.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dark => "Dark",
            Self::Light => "Light",
            Self::Classic => "Classic",
        }
    }

    /// Returns the color palette for this preset.
    #[inline]
    pub fn palette(self) -> [Vec4; Col::COUNT] {
        match self {
            Self::Dark => Col::default_dark_palette(),
            Self::Light => Col::default_light_palette(),
            Self::Classic => Col::default_classic_palette(),
        }
    }

    /// Applies this preset's color palette to `style` without modifying sizes.
    #[inline]
    pub fn apply(self, style: &mut Style) {
        style.colors = self.palette();
    }
}

/// Persistent interactive state for [`show_style_editor`] and [`show_style_editor_ex`].
///
/// Replaces the C++ `static` locals inside `ImGui::ShowStyleEditor` so RimGui
/// remains pure, thread-friendly, and free of global mutable state.
#[derive(Clone, Debug)]
pub struct StyleEditorState {
    /// Reference style snapshot used for diffing, `Revert Ref`, and `Save Ref`.
    pub ref_saved_style: Style,
    /// Whether `ref_saved_style` has been initialized from the active context style.
    pub init: bool,
    /// Active built-in theme preset shown in the style selector combo.
    pub color_preset: StylePreset,
    /// Case-insensitive substring filter for `Col` names (reused across frames).
    pub color_filter: String,
    /// When `true`, only color slots that differ from `ref_saved_style` are shown.
    pub only_modified: bool,
    /// Alpha filter mode (`ALPHA_FILTER_ALL`, `ALPHA_FILTER_OPAQUE`, `ALPHA_FILTER_TRANSLUCENT`).
    pub alpha_filter_mode: i32,
    /// Border toggle mirror for `window_border_size`.
    pub window_border: bool,
    /// Border toggle mirror for `frame_border_size`.
    pub frame_border: bool,
    /// Border toggle mirror for `popup_border_size`.
    pub popup_border: bool,
    /// Scale factor used by the `Scale All Sizes` helper button.
    pub scale_factor: f32,
    /// Reusable buffer of matching `Col` indices populated by [`Self::update_filtered_colors`].
    pub filtered_indices: Vec<usize>,
}

impl Default for StyleEditorState {
    fn default() -> Self {
        Self::new()
    }
}

impl StyleEditorState {
    /// Creates a new editor state initialized from [`Style::dark`].
    pub fn new() -> Self {
        Self::from_style(&Style::dark())
    }

    /// Creates a new editor state capturing `style` as the initial reference snapshot.
    pub fn from_style(style: &Style) -> Self {
        Self {
            ref_saved_style: style.clone(),
            init: true,
            color_preset: StylePreset::Dark,
            color_filter: String::new(),
            only_modified: false,
            alpha_filter_mode: ALPHA_FILTER_ALL,
            window_border: style.window_border_size > 0.0,
            frame_border: style.frame_border_size > 0.0,
            popup_border: style.popup_border_size > 0.0,
            scale_factor: 1.0,
            filtered_indices: Vec::with_capacity(Col::COUNT),
        }
    }

    /// Synchronizes border toggle checkboxes with `style`.
    pub fn sync_border_flags(&mut self, style: &Style) {
        self.window_border = style.window_border_size > 0.0;
        self.frame_border = style.frame_border_size > 0.0;
        self.popup_border = style.popup_border_size > 0.0;
    }

    /// Saves `style` into [`Self::ref_saved_style`].
    pub fn save_ref(&mut self, style: &Style) {
        self.ref_saved_style = style.clone();
        self.init = true;
        self.sync_border_flags(style);
    }

    /// Restores all fields of `style` from [`Self::ref_saved_style`].
    pub fn revert_all(&mut self, style: &mut Style) {
        *style = self.ref_saved_style.clone();
        self.sync_border_flags(style);
    }

    /// Applies `preset` to `style` and records it as the active preset.
    pub fn apply_preset(&mut self, style: &mut Style, preset: StylePreset) {
        preset.apply(style);
        self.color_preset = preset;
    }

    /// Returns `true` if color slot `col` differs from `ref_saved_style`.
    #[inline]
    pub fn is_color_modified(&self, style: &Style, col: Col) -> bool {
        let idx = col.index();
        !vec4_approx_eq(style.colors[idx], self.ref_saved_style.colors[idx], FLOAT_EPSILON)
    }

    /// Counts how many color slots in `style` differ from `ref_saved_style`.
    pub fn modified_color_count(&self, style: &Style) -> usize {
        let mut count = 0usize;
        for &col in &ALL_COLS {
            if self.is_color_modified(style, col) {
                count += 1;
            }
        }
        count
    }

    /// Rebuilds [`Self::filtered_indices`] in place without allocating after warmup.
    pub fn update_filtered_colors(&mut self, style: &Style) {
        self.filtered_indices.clear();
        let filter = self.color_filter.trim();
        for (idx, &col) in ALL_COLS.iter().enumerate() {
            if color_matches_filter(
                col,
                style.colors[idx],
                self.ref_saved_style.colors[idx],
                filter,
                self.only_modified,
                self.alpha_filter_mode,
            ) {
                self.filtered_indices.push(idx);
            }
        }
    }

    /// Resets the color name filter, `only_modified`, and alpha visibility filter.
    pub fn clear_color_filters(&mut self) {
        self.color_filter.clear();
        self.only_modified = false;
        self.alpha_filter_mode = ALPHA_FILTER_ALL;
    }
}

/// Converts a raw index (`0..Col::COUNT`) into its corresponding [`Col`] variant.
#[inline]
pub const fn col_from_index(idx: usize) -> Option<Col> {
    if idx < Col::COUNT {
        Some(ALL_COLS[idx])
    } else {
        None
    }
}

/// Returns `true` if `a` and `b` match within `epsilon` on every component.
#[inline]
pub fn vec4_approx_eq(a: Vec4, b: Vec4, epsilon: f32) -> bool {
    (a.x - b.x).abs() <= epsilon
        && (a.y - b.y).abs() <= epsilon
        && (a.z - b.z).abs() <= epsilon
        && (a.w - b.w).abs() <= epsilon
}

/// Returns `true` if `a` and `b` match within `epsilon` on both components.
#[inline]
pub fn vec2_approx_eq(a: Vec2, b: Vec2, epsilon: f32) -> bool {
    (a.x - b.x).abs() <= epsilon && (a.y - b.y).abs() <= epsilon
}

/// Counts differing style parameters (floats, `Vec2`s, bools, and color slots)
/// between `a` and `b`.
pub fn style_diff_count(a: &Style, b: &Style) -> usize {
    let mut diffs = 0usize;
    let floats: [(f32, f32); 17] = [
        (a.alpha, b.alpha),
        (a.disabled_alpha, b.disabled_alpha),
        (a.window_rounding, b.window_rounding),
        (a.window_border_size, b.window_border_size),
        (a.child_rounding, b.child_rounding),
        (a.child_border_size, b.child_border_size),
        (a.popup_rounding, b.popup_rounding),
        (a.popup_border_size, b.popup_border_size),
        (a.frame_rounding, b.frame_rounding),
        (a.frame_border_size, b.frame_border_size),
        (a.indent_spacing, b.indent_spacing),
        (a.scrollbar_size, b.scrollbar_size),
        (a.scrollbar_rounding, b.scrollbar_rounding),
        (a.grab_min_size, b.grab_min_size),
        (a.grab_rounding, b.grab_rounding),
        (a.tab_rounding, b.tab_rounding),
        (a.tab_border_size, b.tab_border_size),
    ];
    for (x, y) in floats {
        if (x - y).abs() > FLOAT_EPSILON {
            diffs += 1;
        }
    }
    if (a.separator_text_border_size - b.separator_text_border_size).abs() > FLOAT_EPSILON {
        diffs += 1;
    }
    if (a.mouse_cursor_scale - b.mouse_cursor_scale).abs() > FLOAT_EPSILON {
        diffs += 1;
    }

    let vec2s: [(Vec2, Vec2); 13] = [
        (a.window_padding, b.window_padding),
        (a.window_min_size, b.window_min_size),
        (a.window_title_align, b.window_title_align),
        (a.frame_padding, b.frame_padding),
        (a.item_spacing, b.item_spacing),
        (a.item_inner_spacing, b.item_inner_spacing),
        (a.cell_padding, b.cell_padding),
        (a.button_text_align, b.button_text_align),
        (a.selectable_text_align, b.selectable_text_align),
        (a.separator_text_align, b.separator_text_align),
        (a.separator_text_padding, b.separator_text_padding),
        (a.display_window_padding, b.display_window_padding),
        (a.display_safe_area_padding, b.display_safe_area_padding),
    ];
    for (x, y) in vec2s {
        if !vec2_approx_eq(x, y, FLOAT_EPSILON) {
            diffs += 1;
        }
    }

    if a.anti_aliased_lines != b.anti_aliased_lines {
        diffs += 1;
    }
    if a.anti_aliased_fill != b.anti_aliased_fill {
        diffs += 1;
    }

    for i in 0..Col::COUNT {
        if !vec4_approx_eq(a.colors[i], b.colors[i], FLOAT_EPSILON) {
            diffs += 1;
        }
    }
    diffs
}

/// Zero-allocation ASCII case-insensitive substring test.
pub fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    let last_start = h.len() - n.len();
    for start in 0..=last_start {
        let mut matched = true;
        for offset in 0..n.len() {
            if !h[start + offset].eq_ignore_ascii_case(&n[offset]) {
                matched = false;
                break;
            }
        }
        if matched {
            return true;
        }
    }
    false
}

/// Returns `true` if `col` passes the name filter, modified filter, and alpha filter.
pub fn color_matches_filter(
    col: Col,
    current: Vec4,
    reference: Vec4,
    filter: &str,
    only_modified: bool,
    alpha_filter_mode: i32,
) -> bool {
    if only_modified && vec4_approx_eq(current, reference, FLOAT_EPSILON) {
        return false;
    }
    match alpha_filter_mode {
        ALPHA_FILTER_OPAQUE if current.w < 1.0 - FLOAT_EPSILON => return false,
        ALPHA_FILTER_TRANSLUCENT if current.w >= 1.0 - FLOAT_EPSILON => return false,
        _ => {}
    }
    contains_ascii_ignore_case(col.name(), filter)
}

/// Renders the Dear ImGui-equivalent theme selector combo (`ImGui::ShowStyleSelector`)
/// modifying `ctx.style`.
pub fn show_style_selector(
    ctx: &mut Context,
    label: &str,
    state: &mut StyleEditorState,
) -> bool {
    let mut style = ctx.style.clone();
    let changed = show_style_selector_for(ctx, label, &mut style, state);
    if changed {
        ctx.style = style;
    }
    changed
}

/// Renders the theme selector combo modifying the provided `style` directly.
pub fn show_style_selector_for(
    ctx: &mut Context,
    label: &str,
    style: &mut Style,
    state: &mut StyleEditorState,
) -> bool {
    let mut changed = false;
    if begin_combo(ctx, label, state.color_preset.name()) {
        for preset in StylePreset::ALL {
            let is_selected = state.color_preset == preset;
            if selectable(ctx, preset.name(), is_selected) {
                state.apply_preset(style, preset);
                changed = true;
                ctx.close_current_popup();
            }
        }
        end_combo(ctx);
    }
    changed
}

/// Standalone Style Editor window convenience wrapper (`"RimGui Style Editor"`).
pub fn show_style_editor_window(
    ctx: &mut Context,
    open: &mut bool,
    state: &mut StyleEditorState,
) {
    if !*open {
        return;
    }
    ctx.set_next_window_pos(Vec2::new(620.0, 40.0), Cond::FIRST_USE_EVER);
    ctx.set_next_window_size(Vec2::new(420.0, 560.0), Cond::FIRST_USE_EVER);
    let expanded = ctx.begin_ex("RimGui Style Editor", Some(open), WindowFlags::NONE);
    if expanded {
        show_style_editor(ctx, state);
    }
    ctx.end();
}

/// Renders the Style Editor panel editing `ctx.style` against `state.ref_saved_style`.
#[inline]
pub fn show_style_editor(ctx: &mut Context, state: &mut StyleEditorState) {
    show_style_editor_ex(ctx, None, state);
}

/// Renders the Style Editor panel matching Dear ImGui's `ImGui::ShowStyleEditor(ImGuiStyle* ref)`.
///
/// When `ref_style` is `Some`, it seeds the reference style comparison if `state.init`
/// is `false` (and is used for `Revert Ref` if the user clicks it).
pub fn show_style_editor_ex(
    ctx: &mut Context,
    ref_style: Option<&Style>,
    state: &mut StyleEditorState,
) {
    if !state.init {
        if let Some(r) = ref_style {
            state.save_ref(r);
        } else {
            let snapshot = ctx.style.clone();
            state.save_ref(&snapshot);
        }
    }

    let mut style = ctx.style.clone();
    let mut changed = false;

    ctx.push_item_width(ctx.get_content_region_avail().x * 0.55);

    if show_style_selector_for(ctx, "Colors##Selector", &mut style, state) {
        changed = true;
    }

    if button(ctx, "Save Ref") {
        state.save_ref(&style);
    }
    ctx.same_line();
    if button(ctx, "Revert Ref") {
        if let Some(r) = ref_style {
            style = r.clone();
            state.sync_border_flags(&style);
        } else {
            state.revert_all(&mut style);
        }
        changed = true;
    }
    ctx.same_line();
    let diff = style_diff_count(&style, &state.ref_saved_style);
    let mut summary = StackFmt::<48>::new();
    let _ = write!(&mut summary, "{diff} diff(s) vs ref");
    text_disabled(ctx, summary.as_str());

    // Size scaling row.
    if slider_float(ctx, "Scale Factor", &mut state.scale_factor, 0.5, 3.0) {
        // Preview slider only; applied on button press below.
    }
    ctx.same_line();
    if small_button(ctx, "Scale All Sizes") && state.scale_factor > 0.0 {
        style.scale_all_sizes(state.scale_factor);
        changed = true;
    }

    separator(ctx);

    if begin_tab_bar(ctx, "##StyleEditorTabs") {
        if begin_tab_item(ctx, "Sizes") {
            let ref_copy = state.ref_saved_style.clone();
            if edit_style_sizes(ctx, &mut style, &ref_copy) {
                state.sync_border_flags(&style);
                changed = true;
            }
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "Colors") {
            if edit_style_colors(ctx, &mut style, state) {
                changed = true;
            }
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "Rendering") {
            if edit_style_rendering(ctx, &mut style) {
                changed = true;
            }
            end_tab_item(ctx);
        }
        end_tab_bar(ctx);
    }

    ctx.pop_item_width();

    if changed {
        ctx.style = style;
    }
}

/// Edits all float, `Vec2`, and border fields of `style`. Returns `true` if modified.
pub fn edit_style_sizes(ctx: &mut Context, style: &mut Style, ref_style: &Style) -> bool {
    let mut changed = false;

    if collapsing_header_ex(ctx, "Main", true) {
        changed |= edit_vec2_slider(ctx, "WindowPadding", &mut style.window_padding, 0.0, 20.0);
        changed |= edit_vec2_slider(ctx, "FramePadding", &mut style.frame_padding, 0.0, 20.0);
        changed |= edit_vec2_slider(ctx, "ItemSpacing", &mut style.item_spacing, 0.0, 20.0);
        changed |= edit_vec2_slider(
            ctx,
            "ItemInnerSpacing",
            &mut style.item_inner_spacing,
            0.0,
            20.0,
        );
        changed |= edit_vec2_slider(ctx, "CellPadding", &mut style.cell_padding, 0.0, 20.0);
        changed |= slider_float(ctx, "IndentSpacing", &mut style.indent_spacing, 0.0, 30.0);
        changed |= slider_float(ctx, "ScrollbarSize", &mut style.scrollbar_size, 1.0, 20.0);
        changed |= slider_float(ctx, "GrabMinSize", &mut style.grab_min_size, 1.0, 20.0);
        changed |= edit_vec2_slider(ctx, "WindowMinSize", &mut style.window_min_size, 1.0, 200.0);
    }

    if collapsing_header_ex(ctx, "Borders", true) {
        changed |= slider_float(
            ctx,
            "WindowBorderSize",
            &mut style.window_border_size,
            0.0,
            4.0,
        );
        changed |= slider_float(
            ctx,
            "ChildBorderSize",
            &mut style.child_border_size,
            0.0,
            4.0,
        );
        changed |= slider_float(
            ctx,
            "PopupBorderSize",
            &mut style.popup_border_size,
            0.0,
            4.0,
        );
        changed |= slider_float(
            ctx,
            "FrameBorderSize",
            &mut style.frame_border_size,
            0.0,
            4.0,
        );
        changed |= slider_float(ctx, "TabBorderSize", &mut style.tab_border_size, 0.0, 4.0);
        changed |= slider_float(
            ctx,
            "SeparatorTextBorderSize",
            &mut style.separator_text_border_size,
            0.0,
            10.0,
        );
    }

    if collapsing_header_ex(ctx, "Rounding", true) {
        changed |= slider_float(ctx, "WindowRounding", &mut style.window_rounding, 0.0, 12.0);
        changed |= slider_float(ctx, "ChildRounding", &mut style.child_rounding, 0.0, 12.0);
        changed |= slider_float(ctx, "FrameRounding", &mut style.frame_rounding, 0.0, 12.0);
        changed |= slider_float(ctx, "PopupRounding", &mut style.popup_rounding, 0.0, 12.0);
        changed |= slider_float(
            ctx,
            "ScrollbarRounding",
            &mut style.scrollbar_rounding,
            0.0,
            12.0,
        );
        changed |= slider_float(ctx, "GrabRounding", &mut style.grab_rounding, 0.0, 12.0);
        changed |= slider_float(ctx, "TabRounding", &mut style.tab_rounding, 0.0, 12.0);
    }

    if collapsing_header_ex(ctx, "Alignment", false) {
        changed |= edit_vec2_slider(
            ctx,
            "WindowTitleAlign",
            &mut style.window_title_align,
            0.0,
            1.0,
        );
        changed |= edit_vec2_slider(
            ctx,
            "ButtonTextAlign",
            &mut style.button_text_align,
            0.0,
            1.0,
        );
        changed |= edit_vec2_slider(
            ctx,
            "SelectableTextAlign",
            &mut style.selectable_text_align,
            0.0,
            1.0,
        );
        changed |= edit_vec2_slider(
            ctx,
            "SeparatorTextAlign",
            &mut style.separator_text_align,
            0.0,
            1.0,
        );
        changed |= edit_vec2_slider(
            ctx,
            "SeparatorTextPadding",
            &mut style.separator_text_padding,
            0.0,
            40.0,
        );
    }

    if collapsing_header_ex(ctx, "Safe Area Padding", false) {
        changed |= edit_vec2_slider(
            ctx,
            "DisplayWindowPadding",
            &mut style.display_window_padding,
            0.0,
            30.0,
        );
        changed |= edit_vec2_slider(
            ctx,
            "DisplaySafeAreaPadding",
            &mut style.display_safe_area_padding,
            0.0,
            30.0,
        );
    }

    if style_sizes_differ(style, ref_style) {
        separator(ctx);
        if small_button(ctx, "Revert Sizes to Ref") {
            copy_style_sizes(style, ref_style);
            changed = true;
        }
    }

    changed
}

/// Edits the `Col` palette with live name filtering, alpha visibility filter,
/// `Only Modified`, and per-slot `Save`/`Revert` buttons. Returns `true` if modified.
pub fn edit_style_colors(
    ctx: &mut Context,
    style: &mut Style,
    state: &mut StyleEditorState,
) -> bool {
    let mut changed = false;

    input_text_hint(
        ctx,
        "Filter colors",
        "Search Col name (e.g. Button, Tab)...",
        &mut state.color_filter,
        64,
    );
    checkbox(ctx, "Only Modified", &mut state.only_modified);
    ctx.same_line();
    if small_button(ctx, "Clear Filters") {
        state.clear_color_filters();
    }

    radio_button_int(ctx, "All", &mut state.alpha_filter_mode, ALPHA_FILTER_ALL);
    ctx.same_line();
    radio_button_int(
        ctx,
        "Opaque",
        &mut state.alpha_filter_mode,
        ALPHA_FILTER_OPAQUE,
    );
    ctx.same_line();
    radio_button_int(
        ctx,
        "Translucent",
        &mut state.alpha_filter_mode,
        ALPHA_FILTER_TRANSLUCENT,
    );

    state.update_filtered_colors(style);

    let mut count_buf = StackFmt::<48>::new();
    let _ = write!(
        &mut count_buf,
        "Showing {} / {} colors ({} modified)",
        state.filtered_indices.len(),
        Col::COUNT,
        state.modified_color_count(style)
    );
    text_disabled(ctx, count_buf.as_str());

    let child_h = (ctx.get_content_region_avail().y - 4.0).max(160.0);
    if ctx.begin_child_ex(
        "##StyleColorsChild",
        Vec2::new(0.0, child_h),
        true,
        WindowFlags::NONE,
    ) {
        if state.filtered_indices.is_empty() {
            text_disabled(ctx, "No style colors match the current filter.");
        } else {
            let match_count = state.filtered_indices.len();
            for pos in 0..match_count {
                let idx = state.filtered_indices[pos];
                let col = ALL_COLS[idx];
                ctx.push_id_int(idx as i32);

                let mut rgba = style.colors[idx].to_array();
                ctx.set_next_item_width(220.0);
                if color_edit4(ctx, col.name(), &mut rgba) {
                    style.colors[idx] = Vec4::from(rgba);
                    changed = true;
                }

                let modified = !vec4_approx_eq(
                    style.colors[idx],
                    state.ref_saved_style.colors[idx],
                    FLOAT_EPSILON,
                );
                if modified {
                    ctx.same_line();
                    if small_button(ctx, "Save") {
                        state.ref_saved_style.colors[idx] = style.colors[idx];
                    }
                    ctx.same_line();
                    if small_button(ctx, "Revert") {
                        style.colors[idx] = state.ref_saved_style.colors[idx];
                        changed = true;
                    }
                }

                ctx.pop_id();
            }
        }
    }
    ctx.end_child();

    changed
}

/// Edits rendering and global opacity fields of `style`. Returns `true` if modified.
pub fn edit_style_rendering(ctx: &mut Context, style: &mut Style) -> bool {
    let mut changed = false;
    changed |= checkbox(ctx, "Anti-aliased lines", &mut style.anti_aliased_lines);
    changed |= checkbox(ctx, "Anti-aliased fill", &mut style.anti_aliased_fill);
    separator(ctx);
    changed |= slider_scalar_f32(
        ctx,
        "Global Alpha",
        &mut style.alpha,
        0.20,
        1.0,
        SliderFlags::ALWAYS_CLAMP,
    );
    changed |= slider_scalar_f32(
        ctx,
        "Disabled Alpha",
        &mut style.disabled_alpha,
        0.0,
        1.0,
        SliderFlags::ALWAYS_CLAMP,
    );
    changed |= drag_float(
        ctx,
        "MouseCursorScale",
        &mut style.mouse_cursor_scale,
        0.05,
        0.5,
        4.0,
    );
    text(ctx, "Changes apply immediately to all active windows.");
    changed
}

#[inline]
fn edit_vec2_slider(
    ctx: &mut Context,
    label: &str,
    value: &mut Vec2,
    v_min: f32,
    v_max: f32,
) -> bool {
    let mut arr = value.to_array();
    if slider_float2(ctx, label, &mut arr, v_min, v_max) {
        *value = Vec2::from(arr);
        true
    } else {
        false
    }
}

fn style_sizes_differ(a: &Style, b: &Style) -> bool {
    !vec2_approx_eq(a.window_padding, b.window_padding, FLOAT_EPSILON)
        || !vec2_approx_eq(a.frame_padding, b.frame_padding, FLOAT_EPSILON)
        || !vec2_approx_eq(a.item_spacing, b.item_spacing, FLOAT_EPSILON)
        || !vec2_approx_eq(a.item_inner_spacing, b.item_inner_spacing, FLOAT_EPSILON)
        || !vec2_approx_eq(a.cell_padding, b.cell_padding, FLOAT_EPSILON)
        || !vec2_approx_eq(a.window_min_size, b.window_min_size, FLOAT_EPSILON)
        || !vec2_approx_eq(a.window_title_align, b.window_title_align, FLOAT_EPSILON)
        || !vec2_approx_eq(a.button_text_align, b.button_text_align, FLOAT_EPSILON)
        || !vec2_approx_eq(
            a.selectable_text_align,
            b.selectable_text_align,
            FLOAT_EPSILON,
        )
        || !vec2_approx_eq(
            a.separator_text_align,
            b.separator_text_align,
            FLOAT_EPSILON,
        )
        || !vec2_approx_eq(
            a.separator_text_padding,
            b.separator_text_padding,
            FLOAT_EPSILON,
        )
        || !vec2_approx_eq(
            a.display_window_padding,
            b.display_window_padding,
            FLOAT_EPSILON,
        )
        || !vec2_approx_eq(
            a.display_safe_area_padding,
            b.display_safe_area_padding,
            FLOAT_EPSILON,
        )
        || (a.window_rounding - b.window_rounding).abs() > FLOAT_EPSILON
        || (a.window_border_size - b.window_border_size).abs() > FLOAT_EPSILON
        || (a.child_rounding - b.child_rounding).abs() > FLOAT_EPSILON
        || (a.child_border_size - b.child_border_size).abs() > FLOAT_EPSILON
        || (a.popup_rounding - b.popup_rounding).abs() > FLOAT_EPSILON
        || (a.popup_border_size - b.popup_border_size).abs() > FLOAT_EPSILON
        || (a.frame_rounding - b.frame_rounding).abs() > FLOAT_EPSILON
        || (a.frame_border_size - b.frame_border_size).abs() > FLOAT_EPSILON
        || (a.indent_spacing - b.indent_spacing).abs() > FLOAT_EPSILON
        || (a.scrollbar_size - b.scrollbar_size).abs() > FLOAT_EPSILON
        || (a.scrollbar_rounding - b.scrollbar_rounding).abs() > FLOAT_EPSILON
        || (a.grab_min_size - b.grab_min_size).abs() > FLOAT_EPSILON
        || (a.grab_rounding - b.grab_rounding).abs() > FLOAT_EPSILON
        || (a.tab_rounding - b.tab_rounding).abs() > FLOAT_EPSILON
        || (a.tab_border_size - b.tab_border_size).abs() > FLOAT_EPSILON
        || (a.separator_text_border_size - b.separator_text_border_size).abs() > FLOAT_EPSILON
}

fn copy_style_sizes(dst: &mut Style, src: &Style) {
    dst.window_padding = src.window_padding;
    dst.window_rounding = src.window_rounding;
    dst.window_border_size = src.window_border_size;
    dst.window_min_size = src.window_min_size;
    dst.window_title_align = src.window_title_align;
    dst.child_rounding = src.child_rounding;
    dst.child_border_size = src.child_border_size;
    dst.popup_rounding = src.popup_rounding;
    dst.popup_border_size = src.popup_border_size;
    dst.frame_padding = src.frame_padding;
    dst.frame_rounding = src.frame_rounding;
    dst.frame_border_size = src.frame_border_size;
    dst.item_spacing = src.item_spacing;
    dst.item_inner_spacing = src.item_inner_spacing;
    dst.indent_spacing = src.indent_spacing;
    dst.cell_padding = src.cell_padding;
    dst.scrollbar_size = src.scrollbar_size;
    dst.scrollbar_rounding = src.scrollbar_rounding;
    dst.grab_min_size = src.grab_min_size;
    dst.grab_rounding = src.grab_rounding;
    dst.tab_rounding = src.tab_rounding;
    dst.tab_border_size = src.tab_border_size;
    dst.button_text_align = src.button_text_align;
    dst.selectable_text_align = src.selectable_text_align;
    dst.separator_text_border_size = src.separator_text_border_size;
    dst.separator_text_align = src.separator_text_align;
    dst.separator_text_padding = src.separator_text_padding;
    dst.display_window_padding = src.display_window_padding;
    dst.display_safe_area_padding = src.display_safe_area_padding;
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_cols_matches_enum_indices_exactly() {
        assert_eq!(ALL_COLS.len(), Col::COUNT);
        for (i, &col) in ALL_COLS.iter().enumerate() {
            assert_eq!(col.index(), i);
            assert_eq!(col_from_index(i), Some(col));
        }
        assert_eq!(col_from_index(Col::COUNT), None);
    }

    #[test]
    fn ascii_case_insensitive_filter_handles_edge_cases() {
        assert!(contains_ascii_ignore_case("ButtonHovered", ""));
        assert!(contains_ascii_ignore_case("ButtonHovered", "button"));
        assert!(contains_ascii_ignore_case("ButtonHovered", "HOVER"));
        assert!(contains_ascii_ignore_case("TabSelectedOverline", "overline"));
        assert!(!contains_ascii_ignore_case("Text", "TextDisabled"));
        assert!(!contains_ascii_ignore_case("Border", "button"));
        assert!(contains_ascii_ignore_case("", ""));
        assert!(!contains_ascii_ignore_case("", "a"));
    }

    #[test]
    fn color_filtering_by_name_modified_and_alpha() {
        let mut style = Style::dark();
        let mut state = StyleEditorState::from_style(&style);

        // No filters: all slots match.
        state.update_filtered_colors(&style);
        assert_eq!(state.filtered_indices.len(), Col::COUNT);

        // Name filter.
        state.color_filter = String::from("tab");
        state.update_filtered_colors(&style);
        assert!(!state.filtered_indices.is_empty());
        assert!(state.filtered_indices.iter().all(|&i| {
            contains_ascii_ignore_case(ALL_COLS[i].name(), "tab")
        }));

        // Modified filter: initially zero.
        state.clear_color_filters();
        state.only_modified = true;
        state.update_filtered_colors(&style);
        assert_eq!(state.filtered_indices.len(), 0);
        assert_eq!(state.modified_color_count(&style), 0);

        // Modify two slots.
        style.colors[Col::Button.index()] = Vec4::new(0.9, 0.1, 0.1, 1.0);
        style.colors[Col::WindowBg.index()] = Vec4::new(0.1, 0.1, 0.1, 0.5);
        state.update_filtered_colors(&style);
        assert_eq!(state.filtered_indices.len(), 2);
        assert_eq!(state.modified_color_count(&style), 2);
        assert!(state.is_color_modified(&style, Col::Button));
        assert!(!state.is_color_modified(&style, Col::Text));

        // Combine modified + alpha opaque / translucent.
        state.alpha_filter_mode = ALPHA_FILTER_OPAQUE;
        state.update_filtered_colors(&style);
        assert_eq!(state.filtered_indices, vec![Col::Button.index()]);

        state.alpha_filter_mode = ALPHA_FILTER_TRANSLUCENT;
        state.update_filtered_colors(&style);
        assert_eq!(state.filtered_indices, vec![Col::WindowBg.index()]);

        // Zero-alloc capacity preserved.
        assert!(state.filtered_indices.capacity() >= Col::COUNT);
    }

    #[test]
    fn preset_save_revert_and_diff_count() {
        let mut style = Style::dark();
        let mut state = StyleEditorState::from_style(&style);
        assert_eq!(style_diff_count(&style, &state.ref_saved_style), 0);

        state.apply_preset(&mut style, StylePreset::Light);
        assert_eq!(state.color_preset, StylePreset::Light);
        assert!(style_diff_count(&style, &state.ref_saved_style) > 0);
        assert_eq!(style.colors[Col::Text.index()], Vec4::new(0.0, 0.0, 0.0, 1.0));

        style.window_rounding = 7.0;
        style.window_padding = Vec2::new(12.0, 14.0);
        style.anti_aliased_lines = false;
        assert!(style_sizes_differ(&style, &state.ref_saved_style));

        state.revert_all(&mut style);
        assert_eq!(style_diff_count(&style, &state.ref_saved_style), 0);
        assert!(!style_sizes_differ(&style, &state.ref_saved_style));

        state.apply_preset(&mut style, StylePreset::Classic);
        state.save_ref(&style);
        assert_eq!(style_diff_count(&style, &state.ref_saved_style), 0);
        assert_eq!(state.color_preset, StylePreset::Classic);
    }

    #[test]
    fn show_style_editor_window_renders_valid_geometry() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        let mut open = true;
        let mut state = StyleEditorState::from_style(&ctx.style);

        ctx.new_frame();
        show_style_editor_window(&mut ctx, &mut open, &mut state);
        let dd = ctx.render();
        assert!(dd.valid);
        assert!(!dd.vertices.is_empty());
        assert!(!dd.indices.is_empty());
    }
}
