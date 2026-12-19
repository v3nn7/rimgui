// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui `ShowStyleSelector` port, zero-allocation theme/style diff checker,
//! and Rust palette/style snippet exporter targeting `core::fmt::Write`
//! (`String` or [`StackFmt`]).
//!
//! No global mutable state, no `Rc<RefCell<_>>`, no raw pointers, and zero heap
//! allocations in hot paths after buffer warmup.

use core::fmt::Write as _;

use crate::context::Context;
use crate::types::{Col, HoveredFlags, StackFmt, Style, Vec2, Vec4};
use crate::widgets::{
    align_text_to_frame_padding, begin_combo, color_button, end_combo, selectable, separator,
    set_tooltip, text, text_disabled,
};

/// Default floating-point comparison tolerance used by style diff helpers.
pub const DEFAULT_DIFF_EPSILON: f32 = 1e-4;

/// Number of non-color fields on [`Style`] tracked by diff and export helpers.
pub const STYLE_FIELD_COUNT: usize = 34;

/// All [`Col`] variants in exact discriminant order (`0..Col::COUNT`).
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

// ---------------------------------------------------------------------------
// StylePreset & ShowStyleSelector
// ---------------------------------------------------------------------------

/// Built-in Dear ImGui theme presets supported by [`show_style_selector`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum StylePreset {
    #[default]
    Dark = 0,
    Light = 1,
    Classic = 2,
}

impl StylePreset {
    /// All built-in presets in exact Dear ImGui combo order (`Dark`, `Light`, `Classic`).
    pub const ALL: [Self; 3] = [Self::Dark, Self::Light, Self::Classic];

    /// Display label matching Dear ImGui's `"Dark\0Light\0Classic\0"`.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dark => "Dark",
            Self::Light => "Light",
            Self::Classic => "Classic",
        }
    }

    /// Rust constructor expression for [`Style`] (e.g. `"Style::dark()"`).
    #[inline]
    pub const fn style_constructor(self) -> &'static str {
        match self {
            Self::Dark => "Style::dark()",
            Self::Light => "Style::light()",
            Self::Classic => "Style::classic()",
        }
    }

    /// Rust constructor expression for the color palette array.
    #[inline]
    pub const fn palette_constructor(self) -> &'static str {
        match self {
            Self::Dark => "Col::default_dark_palette()",
            Self::Light => "Col::default_light_palette()",
            Self::Classic => "Col::default_classic_palette()",
        }
    }

    /// Numeric index matching Dear ImGui's `style_idx` (`0`, `1`, `2`).
    #[inline]
    pub const fn index(self) -> i32 {
        self as i32
    }

    /// Converts an `i32` combo index into a [`StylePreset`].
    #[inline]
    pub const fn from_index(idx: i32) -> Option<Self> {
        match idx {
            0 => Some(Self::Dark),
            1 => Some(Self::Light),
            2 => Some(Self::Classic),
            _ => None,
        }
    }

    /// Returns the default color palette for this preset.
    #[inline]
    pub fn palette(self) -> [Vec4; Col::COUNT] {
        match self {
            Self::Dark => Col::default_dark_palette(),
            Self::Light => Col::default_light_palette(),
            Self::Classic => Col::default_classic_palette(),
        }
    }

    /// Returns a full [`Style`] initialized to this preset.
    #[inline]
    pub fn to_style(self) -> Style {
        match self {
            Self::Dark => Style::dark(),
            Self::Light => Style::light(),
            Self::Classic => Style::classic(),
        }
    }

    /// Applies only the palette colors to `style`, matching Dear ImGui's
    /// `StyleColorsDark` / `StyleColorsLight` / `StyleColorsClassic`.
    #[inline]
    pub fn apply_colors(self, style: &mut Style) {
        style.colors = self.palette();
    }

    /// Replaces the entire `style` (colors and layout metrics) with this preset.
    #[inline]
    pub fn apply_style(self, style: &mut Style) {
        *style = self.to_style();
    }
}

/// Applies the palette colors for `preset` to `style` without touching sizes.
#[inline]
pub fn apply_style_preset_colors(style: &mut Style, preset: StylePreset) {
    preset.apply_colors(style);
}

/// Returns the first built-in [`StylePreset`] whose color palette matches `style`
/// within `epsilon`, or `None` if customized.
pub fn detect_style_preset(style: &Style, epsilon: f32) -> Option<StylePreset> {
    let eps = epsilon.max(0.0);
    for preset in StylePreset::ALL {
        let palette = preset.palette();
        if style_colors_equal(&style.colors, &palette, eps) {
            return Some(preset);
        }
    }
    None
}

/// Persistent widget state for [`show_style_selector`].
///
/// Mirrors Dear ImGui's `static int style_idx = -1;` without global state.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StyleSelectorState {
    /// Selected combo index (`-1` = unselected / empty preview, `0` = Dark,
    /// `1` = Light, `2` = Classic).
    pub selected_idx: i32,
    /// When `true` (default, matching Dear ImGui), only `style.colors` are
    /// replaced so user spacing/rounding tweaks remain intact.
    pub preserve_sizes: bool,
}

impl Default for StyleSelectorState {
    fn default() -> Self {
        Self::new()
    }
}

impl StyleSelectorState {
    /// Creates an unselected selector state (`selected_idx = -1`, `preserve_sizes = true`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            selected_idx: -1,
            preserve_sizes: true,
        }
    }

    /// Creates a selector state pre-initialized to `preset`.
    #[inline]
    pub const fn with_preset(preset: StylePreset) -> Self {
        Self {
            selected_idx: preset.index(),
            preserve_sizes: true,
        }
    }

    /// Returns the currently selected preset, if `selected_idx` is in `0..=2`.
    #[inline]
    pub const fn selected_preset(&self) -> Option<StylePreset> {
        StylePreset::from_index(self.selected_idx)
    }
}

/// Renders Dear ImGui's `ShowStyleSelector` combo box (`Dark`, `Light`, `Classic`).
///
/// Returns `true` when the user picks a theme preset this frame (including
/// re-selecting the active preset to reset edited colors, matching Dear ImGui).
#[inline]
pub fn show_style_selector(
    ctx: &mut Context,
    label: &str,
    state: &mut StyleSelectorState,
) -> bool {
    show_style_selector_ex(ctx, label, &mut state.selected_idx, state.preserve_sizes)
}

/// Explicit-parameter variant of [`show_style_selector`] matching Dear ImGui's
/// `ImGui::ShowStyleSelector(const char* label)` combo semantics.
pub fn show_style_selector_ex(
    ctx: &mut Context,
    label: &str,
    selected_idx: &mut i32,
    preserve_sizes: bool,
) -> bool {
    let preview = StylePreset::from_index(*selected_idx)
        .map(StylePreset::name)
        .unwrap_or("");
    let mut changed = false;

    if begin_combo(ctx, label, preview) {
        for preset in StylePreset::ALL {
            let is_selected = *selected_idx == preset.index();
            if selectable(ctx, preset.name(), is_selected) {
                *selected_idx = preset.index();
                if preserve_sizes {
                    preset.apply_colors(&mut ctx.style);
                } else {
                    preset.apply_style(&mut ctx.style);
                }
                changed = true;
                ctx.close_current_popup();
            }
        }
        end_combo(ctx);
    }

    changed
}

// ---------------------------------------------------------------------------
// Theme / Style Diff Checker
// ---------------------------------------------------------------------------

/// Typed value of a single non-color [`Style`] field.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum StyleFieldValue {
    Float(f32),
    Vec2(Vec2),
    Bool(bool),
}

/// Difference record for one non-color [`Style`] field.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StyleFieldDiff {
    /// Rust struct field name on [`Style`] (e.g. `"window_rounding"`).
    pub field: &'static str,
    /// Dear ImGui-style display name (e.g. `"WindowRounding"`).
    pub label: &'static str,
    /// Value in the current style.
    pub current: StyleFieldValue,
    /// Value in the reference style.
    pub reference: StyleFieldValue,
}

/// Difference record for one [`Col`] palette slot.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColorDiff {
    /// Color slot that differs.
    pub col: Col,
    /// Color value in the current style/palette.
    pub current: Vec4,
    /// Color value in the reference style/palette.
    pub reference: Vec4,
    /// Maximum per-channel absolute delta (`max(|dr|, |dg|, |db|, |da|)`).
    /// NaN if any differing channel is NaN.
    pub max_channel_delta: f32,
}

/// Counts of differing fields and colors returned by diff queries.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct StyleDiffSummary {
    pub field_diffs: usize,
    pub color_diffs: usize,
}

impl StyleDiffSummary {
    /// Total number of differing style fields and palette colors.
    #[inline]
    pub const fn total(&self) -> usize {
        self.field_diffs + self.color_diffs
    }

    /// Returns `true` when no fields or colors differ.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.field_diffs == 0 && self.color_diffs == 0
    }
}

#[derive(Copy, Clone)]
struct StyleFieldEntry {
    field: &'static str,
    label: &'static str,
    value: StyleFieldValue,
}

/// Single source of truth mapping index `0..STYLE_FIELD_COUNT` to every
/// non-color field on [`Style`].
#[inline]
fn style_field_at(style: &Style, idx: usize) -> StyleFieldEntry {
    match idx {
        0 => StyleFieldEntry {
            field: "alpha",
            label: "Alpha",
            value: StyleFieldValue::Float(style.alpha),
        },
        1 => StyleFieldEntry {
            field: "disabled_alpha",
            label: "DisabledAlpha",
            value: StyleFieldValue::Float(style.disabled_alpha),
        },
        2 => StyleFieldEntry {
            field: "window_padding",
            label: "WindowPadding",
            value: StyleFieldValue::Vec2(style.window_padding),
        },
        3 => StyleFieldEntry {
            field: "window_rounding",
            label: "WindowRounding",
            value: StyleFieldValue::Float(style.window_rounding),
        },
        4 => StyleFieldEntry {
            field: "window_border_size",
            label: "WindowBorderSize",
            value: StyleFieldValue::Float(style.window_border_size),
        },
        5 => StyleFieldEntry {
            field: "window_min_size",
            label: "WindowMinSize",
            value: StyleFieldValue::Vec2(style.window_min_size),
        },
        6 => StyleFieldEntry {
            field: "window_title_align",
            label: "WindowTitleAlign",
            value: StyleFieldValue::Vec2(style.window_title_align),
        },
        7 => StyleFieldEntry {
            field: "child_rounding",
            label: "ChildRounding",
            value: StyleFieldValue::Float(style.child_rounding),
        },
        8 => StyleFieldEntry {
            field: "child_border_size",
            label: "ChildBorderSize",
            value: StyleFieldValue::Float(style.child_border_size),
        },
        9 => StyleFieldEntry {
            field: "popup_rounding",
            label: "PopupRounding",
            value: StyleFieldValue::Float(style.popup_rounding),
        },
        10 => StyleFieldEntry {
            field: "popup_border_size",
            label: "PopupBorderSize",
            value: StyleFieldValue::Float(style.popup_border_size),
        },
        11 => StyleFieldEntry {
            field: "frame_padding",
            label: "FramePadding",
            value: StyleFieldValue::Vec2(style.frame_padding),
        },
        12 => StyleFieldEntry {
            field: "frame_rounding",
            label: "FrameRounding",
            value: StyleFieldValue::Float(style.frame_rounding),
        },
        13 => StyleFieldEntry {
            field: "frame_border_size",
            label: "FrameBorderSize",
            value: StyleFieldValue::Float(style.frame_border_size),
        },
        14 => StyleFieldEntry {
            field: "item_spacing",
            label: "ItemSpacing",
            value: StyleFieldValue::Vec2(style.item_spacing),
        },
        15 => StyleFieldEntry {
            field: "item_inner_spacing",
            label: "ItemInnerSpacing",
            value: StyleFieldValue::Vec2(style.item_inner_spacing),
        },
        16 => StyleFieldEntry {
            field: "indent_spacing",
            label: "IndentSpacing",
            value: StyleFieldValue::Float(style.indent_spacing),
        },
        17 => StyleFieldEntry {
            field: "cell_padding",
            label: "CellPadding",
            value: StyleFieldValue::Vec2(style.cell_padding),
        },
        18 => StyleFieldEntry {
            field: "scrollbar_size",
            label: "ScrollbarSize",
            value: StyleFieldValue::Float(style.scrollbar_size),
        },
        19 => StyleFieldEntry {
            field: "scrollbar_rounding",
            label: "ScrollbarRounding",
            value: StyleFieldValue::Float(style.scrollbar_rounding),
        },
        20 => StyleFieldEntry {
            field: "grab_min_size",
            label: "GrabMinSize",
            value: StyleFieldValue::Float(style.grab_min_size),
        },
        21 => StyleFieldEntry {
            field: "grab_rounding",
            label: "GrabRounding",
            value: StyleFieldValue::Float(style.grab_rounding),
        },
        22 => StyleFieldEntry {
            field: "tab_rounding",
            label: "TabRounding",
            value: StyleFieldValue::Float(style.tab_rounding),
        },
        23 => StyleFieldEntry {
            field: "tab_border_size",
            label: "TabBorderSize",
            value: StyleFieldValue::Float(style.tab_border_size),
        },
        24 => StyleFieldEntry {
            field: "button_text_align",
            label: "ButtonTextAlign",
            value: StyleFieldValue::Vec2(style.button_text_align),
        },
        25 => StyleFieldEntry {
            field: "selectable_text_align",
            label: "SelectableTextAlign",
            value: StyleFieldValue::Vec2(style.selectable_text_align),
        },
        26 => StyleFieldEntry {
            field: "separator_text_border_size",
            label: "SeparatorTextBorderSize",
            value: StyleFieldValue::Float(style.separator_text_border_size),
        },
        27 => StyleFieldEntry {
            field: "separator_text_align",
            label: "SeparatorTextAlign",
            value: StyleFieldValue::Vec2(style.separator_text_align),
        },
        28 => StyleFieldEntry {
            field: "separator_text_padding",
            label: "SeparatorTextPadding",
            value: StyleFieldValue::Vec2(style.separator_text_padding),
        },
        29 => StyleFieldEntry {
            field: "display_window_padding",
            label: "DisplayWindowPadding",
            value: StyleFieldValue::Vec2(style.display_window_padding),
        },
        30 => StyleFieldEntry {
            field: "display_safe_area_padding",
            label: "DisplaySafeAreaPadding",
            value: StyleFieldValue::Vec2(style.display_safe_area_padding),
        },
        31 => StyleFieldEntry {
            field: "mouse_cursor_scale",
            label: "MouseCursorScale",
            value: StyleFieldValue::Float(style.mouse_cursor_scale),
        },
        32 => StyleFieldEntry {
            field: "anti_aliased_lines",
            label: "AntiAliasedLines",
            value: StyleFieldValue::Bool(style.anti_aliased_lines),
        },
        33 => StyleFieldEntry {
            field: "anti_aliased_fill",
            label: "AntiAliasedFill",
            value: StyleFieldValue::Bool(style.anti_aliased_fill),
        },
        _ => unreachable!("Style field index out of bounds: {idx}"),
    }
}

#[inline]
fn float_differs(a: f32, b: f32, eps: f32) -> bool {
    if a.is_nan() || b.is_nan() {
        a.is_nan() != b.is_nan()
    } else {
        (a - b).abs() > eps
    }
}

#[inline]
fn value_differs(a: StyleFieldValue, b: StyleFieldValue, eps: f32) -> bool {
    match (a, b) {
        (StyleFieldValue::Float(x), StyleFieldValue::Float(y)) => float_differs(x, y, eps),
        (StyleFieldValue::Vec2(x), StyleFieldValue::Vec2(y)) => {
            float_differs(x.x, y.x, eps) || float_differs(x.y, y.y, eps)
        }
        (StyleFieldValue::Bool(x), StyleFieldValue::Bool(y)) => x != y,
        _ => true,
    }
}

#[inline]
fn color_diff(col: Col, current: Vec4, reference: Vec4, eps: f32) -> Option<ColorDiff> {
    let differs = float_differs(current.x, reference.x, eps)
        || float_differs(current.y, reference.y, eps)
        || float_differs(current.z, reference.z, eps)
        || float_differs(current.w, reference.w, eps);
    if !differs {
        return None;
    }
    let dx = (current.x - reference.x).abs();
    let dy = (current.y - reference.y).abs();
    let dz = (current.z - reference.z).abs();
    let dw = (current.w - reference.w).abs();
    let max_channel_delta = if dx.is_nan() || dy.is_nan() || dz.is_nan() || dw.is_nan() {
        f32::NAN
    } else {
        dx.max(dy).max(dz).max(dw)
    };
    Some(ColorDiff {
        col,
        current,
        reference,
        max_channel_delta,
    })
}

#[inline]
fn style_field_diff_at(
    current: &Style,
    reference: &Style,
    idx: usize,
    eps: f32,
) -> Option<StyleFieldDiff> {
    let cur = style_field_at(current, idx);
    let ref_e = style_field_at(reference, idx);
    if value_differs(cur.value, ref_e.value, eps) {
        Some(StyleFieldDiff {
            field: cur.field,
            label: cur.label,
            current: cur.value,
            reference: ref_e.value,
        })
    } else {
        None
    }
}

/// Visits every non-color [`Style`] field that differs between `current` and
/// `reference` beyond `epsilon`. Zero heap allocations.
///
/// Returns the number of differing fields visited.
pub fn diff_style_fields_with(
    current: &Style,
    reference: &Style,
    epsilon: f32,
    mut f: impl FnMut(StyleFieldDiff),
) -> usize {
    let eps = epsilon.max(0.0);
    let mut count = 0usize;
    for idx in 0..STYLE_FIELD_COUNT {
        if let Some(diff) = style_field_diff_at(current, reference, idx, eps) {
            f(diff);
            count += 1;
        }
    }
    count
}

/// Visits every [`Col`] slot that differs between `current` and `reference`
/// beyond `epsilon`. Zero heap allocations.
///
/// Returns the number of differing palette slots visited.
pub fn diff_palettes_with(
    current: &[Vec4; Col::COUNT],
    reference: &[Vec4; Col::COUNT],
    epsilon: f32,
    mut f: impl FnMut(ColorDiff),
) -> usize {
    let eps = epsilon.max(0.0);
    let mut count = 0usize;
    for &col in &ALL_COLS {
        let idx = col.index();
        if let Some(diff) = color_diff(col, current[idx], reference[idx], eps) {
            f(diff);
            count += 1;
        }
    }
    count
}

/// Visits every [`Col`] slot that differs between `current.colors` and
/// `reference.colors` beyond `epsilon`. Zero heap allocations.
#[inline]
pub fn diff_style_colors_with(
    current: &Style,
    reference: &Style,
    epsilon: f32,
    f: impl FnMut(ColorDiff),
) -> usize {
    diff_palettes_with(&current.colors, &reference.colors, epsilon, f)
}

/// Counts differing non-color fields and palette colors with zero heap allocations.
pub fn diff_style_summary(current: &Style, reference: &Style, epsilon: f32) -> StyleDiffSummary {
    let field_diffs = diff_style_fields_with(current, reference, epsilon, |_| {});
    let color_diffs = diff_style_colors_with(current, reference, epsilon, |_| {});
    StyleDiffSummary {
        field_diffs,
        color_diffs,
    }
}

/// Returns `true` if all palette colors in `a` and `b` match within `epsilon`.
pub fn style_colors_equal(
    a: &[Vec4; Col::COUNT],
    b: &[Vec4; Col::COUNT],
    epsilon: f32,
) -> bool {
    let eps = epsilon.max(0.0);
    for &col in &ALL_COLS {
        let idx = col.index();
        if color_diff(col, a[idx], b[idx], eps).is_some() {
            return false;
        }
    }
    true
}

/// Returns `true` if all non-color fields in `a` and `b` match within `epsilon`.
pub fn style_fields_equal(a: &Style, b: &Style, epsilon: f32) -> bool {
    let eps = epsilon.max(0.0);
    for idx in 0..STYLE_FIELD_COUNT {
        if style_field_diff_at(a, b, idx, eps).is_some() {
            return false;
        }
    }
    true
}

/// Returns `true` if all fields and palette colors in `a` and `b` match within `epsilon`.
#[inline]
pub fn styles_equal(a: &Style, b: &Style, epsilon: f32) -> bool {
    style_fields_equal(a, b, epsilon) && style_colors_equal(&a.colors, &b.colors, epsilon)
}

/// Clears and populates `out` with all differing non-color [`Style`] fields,
/// reusing `out`'s existing allocation after warmup.
pub fn collect_style_field_diffs(
    current: &Style,
    reference: &Style,
    epsilon: f32,
    out: &mut Vec<StyleFieldDiff>,
) -> usize {
    out.clear();
    diff_style_fields_with(current, reference, epsilon, |d| out.push(d))
}

/// Clears and populates `out` with all differing [`Col`] entries, reusing
/// `out`'s existing allocation after warmup.
pub fn collect_style_color_diffs(
    current: &Style,
    reference: &Style,
    epsilon: f32,
    out: &mut Vec<ColorDiff>,
) -> usize {
    out.clear();
    diff_style_colors_with(current, reference, epsilon, |d| out.push(d))
}

/// Renders a compact zero-allocation diff view comparing `ctx.style` against
/// `reference` inside the current window.
#[inline]
pub fn show_style_diff_checker(
    ctx: &mut Context,
    reference: &Style,
    epsilon: f32,
) -> StyleDiffSummary {
    show_style_diff_checker_ex(ctx, reference, epsilon, true, true)
}

/// Extended variant of [`show_style_diff_checker`] with toggles for summary
/// header and side-by-side color swatches.
pub fn show_style_diff_checker_ex(
    ctx: &mut Context,
    reference: &Style,
    epsilon: f32,
    show_header: bool,
    show_swatches: bool,
) -> StyleDiffSummary {
    let eps = epsilon.max(0.0);
    let summary = diff_style_summary(&ctx.style, reference, eps);
    let mut buf = StackFmt::<160>::new();

    if show_header {
        if summary.is_empty() {
            let _ = write!(&mut buf, "Matches reference style (eps={eps:.4})");
            text_disabled(ctx, buf.as_str());
            return summary;
        }
        let _ = write!(
            &mut buf,
            "Diff: {} field(s), {} color(s) (eps={eps:.4})",
            summary.field_diffs, summary.color_diffs
        );
        text(ctx, buf.as_str());
        separator(ctx);
    }

    if summary.is_empty() {
        return summary;
    }

    for idx in 0..STYLE_FIELD_COUNT {
        let Some(diff) = style_field_diff_at(&ctx.style, reference, idx, eps) else {
            continue;
        };
        buf.clear();
        let _ = write!(&mut buf, "{}: ", diff.label);
        let _ = write_field_value(&mut buf, diff.reference, 2);
        let _ = write!(&mut buf, " -> ");
        let _ = write_field_value(&mut buf, diff.current, 2);
        text(ctx, buf.as_str());
    }

    let swatch_sz = Vec2::splat(ctx.get_frame_height());
    for &col in &ALL_COLS {
        let idx = col.index();
        let cur = ctx.style.colors[idx];
        let ref_c = reference.colors[idx];
        let Some(diff) = color_diff(col, cur, ref_c, eps) else {
            continue;
        };
        if show_swatches {
            ctx.push_id_int(idx as i32);
            let _ = color_button(ctx, "##ref", ref_c.to_array(), swatch_sz);
            if ctx.is_item_hovered(HoveredFlags::NONE) {
                buf.clear();
                let _ = write!(
                    &mut buf,
                    "ref {}: ({:.2}, {:.2}, {:.2}, {:.2})",
                    col.name(),
                    ref_c.x,
                    ref_c.y,
                    ref_c.z,
                    ref_c.w
                );
                set_tooltip(ctx, buf.as_str());
            }
            ctx.same_line();
            let _ = color_button(ctx, "##cur", cur.to_array(), swatch_sz);
            if ctx.is_item_hovered(HoveredFlags::NONE) {
                buf.clear();
                let _ = write!(
                    &mut buf,
                    "cur {}: ({:.2}, {:.2}, {:.2}, {:.2})",
                    col.name(),
                    cur.x,
                    cur.y,
                    cur.z,
                    cur.w
                );
                set_tooltip(ctx, buf.as_str());
            }
            ctx.same_line();
            align_text_to_frame_padding(ctx);
            ctx.pop_id();
        }
        buf.clear();
        let _ = write!(
            &mut buf,
            "Col::{} (max delta={:.3})",
            col.name(),
            diff.max_channel_delta
        );
        text(ctx, buf.as_str());
    }

    summary
}

// ---------------------------------------------------------------------------
// Zero-alloc Rust Palette / Style Snippet Exporter
// ---------------------------------------------------------------------------

/// Formatting and filtering options for Rust palette/style snippet export.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StyleExportOptions {
    /// When `true` and a reference style/palette is provided, emit only entries
    /// that differ beyond [`Self::epsilon`].
    pub only_modified: bool,
    /// Emit non-color [`Style`] metric/flag assignments.
    pub include_sizes: bool,
    /// Emit `colors[Col::*.index()]` palette assignments.
    pub include_colors: bool,
    /// Variable name used on the left-hand side of generated assignments.
    /// Falls back to `"style"` when empty.
    pub target_var: &'static str,
    /// Decimal digits for exported `f32` literals (clamped to `1..=6` so every
    /// finite number remains a valid Rust float literal).
    pub precision: usize,
    /// Comparison tolerance used when [`Self::only_modified`] is enabled.
    pub epsilon: f32,
}

impl Default for StyleExportOptions {
    fn default() -> Self {
        Self::modified_from_ref()
    }
}

impl StyleExportOptions {
    /// Default diff-export configuration matching Dear ImGui's "Only Modified" export.
    #[inline]
    pub const fn modified_from_ref() -> Self {
        Self {
            only_modified: true,
            include_sizes: true,
            include_colors: true,
            target_var: "style",
            precision: 2,
            epsilon: DEFAULT_DIFF_EPSILON,
        }
    }

    /// Exports every field and palette color unconditionally.
    #[inline]
    pub const fn all() -> Self {
        Self {
            only_modified: false,
            include_sizes: true,
            include_colors: true,
            target_var: "style",
            precision: 2,
            epsilon: DEFAULT_DIFF_EPSILON,
        }
    }

    /// Exports palette color assignments only (omitting sizes/metrics).
    #[inline]
    pub const fn palette_only() -> Self {
        Self {
            only_modified: true,
            include_sizes: false,
            include_colors: true,
            target_var: "style",
            precision: 2,
            epsilon: DEFAULT_DIFF_EPSILON,
        }
    }

    #[inline]
    fn effective_var(&self) -> &'static str {
        if self.target_var.is_empty() {
            "style"
        } else {
            self.target_var
        }
    }

    #[inline]
    fn effective_precision(&self) -> usize {
        self.precision.clamp(1, 6)
    }
}

#[inline]
fn write_f32_lit<W: core::fmt::Write>(out: &mut W, value: f32, prec: usize) -> core::fmt::Result {
    if value.is_nan() {
        out.write_str("f32::NAN")
    } else if value == f32::INFINITY {
        out.write_str("f32::INFINITY")
    } else if value == f32::NEG_INFINITY {
        out.write_str("f32::NEG_INFINITY")
    } else {
        let normalized = if value == 0.0 { 0.0 } else { value };
        write!(out, "{normalized:.prec$}")
    }
}

#[inline]
fn write_field_value<W: core::fmt::Write>(
    out: &mut W,
    value: StyleFieldValue,
    prec: usize,
) -> core::fmt::Result {
    match value {
        StyleFieldValue::Float(v) => write_f32_lit(out, v, prec),
        StyleFieldValue::Vec2(v) => {
            out.write_str("Vec2::new(")?;
            write_f32_lit(out, v.x, prec)?;
            out.write_str(", ")?;
            write_f32_lit(out, v.y, prec)?;
            out.write_char(')')
        }
        StyleFieldValue::Bool(b) => out.write_str(if b { "true" } else { "false" }),
    }
}

/// Writes a single-line Rust assignment for one palette color (no trailing newline).
pub fn write_single_color_rust<W: core::fmt::Write>(
    out: &mut W,
    target_var: &str,
    col: Col,
    value: Vec4,
    precision: usize,
) -> core::fmt::Result {
    let var = if target_var.is_empty() {
        "style"
    } else {
        target_var
    };
    let prec = precision.clamp(1, 6);
    write!(out, "{var}.colors[Col::{}.index()] = Vec4::new(", col.name())?;
    write_f32_lit(out, value.x, prec)?;
    out.write_str(", ")?;
    write_f32_lit(out, value.y, prec)?;
    out.write_str(", ")?;
    write_f32_lit(out, value.z, prec)?;
    out.write_str(", ")?;
    write_f32_lit(out, value.w, prec)?;
    out.write_str(");")
}

/// Streams Rust assignments for `colors` into any `core::fmt::Write` sink
/// (`String` or [`StackFmt`]) with zero heap allocations.
pub fn write_palette_rust<W: core::fmt::Write>(
    out: &mut W,
    colors: &[Vec4; Col::COUNT],
    reference: Option<&[Vec4; Col::COUNT]>,
    options: &StyleExportOptions,
) -> core::fmt::Result {
    let var = options.effective_var();
    let prec = options.effective_precision();
    let eps = options.epsilon.max(0.0);
    let filter_ref = if options.only_modified {
        reference
    } else {
        None
    };

    for &col in &ALL_COLS {
        let idx = col.index();
        let val = colors[idx];
        if let Some(ref_pal) = filter_ref
            && color_diff(col, val, ref_pal[idx], eps).is_none()
        {
            continue;
        }
        write_single_color_rust(out, var, col, val, prec)?;
        out.write_char('\n')?;
    }
    Ok(())
}

/// Streams Rust assignments for non-color [`Style`] fields into any
/// `core::fmt::Write` sink (`String` or [`StackFmt`]) with zero heap allocations.
pub fn write_style_fields_rust<W: core::fmt::Write>(
    out: &mut W,
    style: &Style,
    reference: Option<&Style>,
    options: &StyleExportOptions,
) -> core::fmt::Result {
    let var = options.effective_var();
    let prec = options.effective_precision();
    let eps = options.epsilon.max(0.0);
    let filter_ref = if options.only_modified {
        reference
    } else {
        None
    };

    for idx in 0..STYLE_FIELD_COUNT {
        let cur = style_field_at(style, idx);
        if let Some(ref_style) = filter_ref {
            let ref_e = style_field_at(ref_style, idx);
            if !value_differs(cur.value, ref_e.value, eps) {
                continue;
            }
        }
        write!(out, "{var}.{} = ", cur.field)?;
        write_field_value(out, cur.value, prec)?;
        out.write_str(";\n")?;
    }
    Ok(())
}

/// Streams Rust assignments for `style` (fields and/or colors according to
/// `options`) into any `core::fmt::Write` sink with zero heap allocations.
pub fn write_style_rust<W: core::fmt::Write>(
    out: &mut W,
    style: &Style,
    reference: Option<&Style>,
    options: &StyleExportOptions,
) -> core::fmt::Result {
    if options.include_sizes {
        write_style_fields_rust(out, style, reference, options)?;
    }
    if options.include_colors {
        let ref_pal = reference.map(|r| &r.colors);
        write_palette_rust(out, &style.colors, ref_pal, options)?;
    }
    Ok(())
}

/// Streams a complete ready-to-paste Rust theme function anchored on `base_preset`.
pub fn write_style_fn_rust<W: core::fmt::Write>(
    out: &mut W,
    fn_name: &str,
    style: &Style,
    base_preset: StylePreset,
    options: &StyleExportOptions,
) -> core::fmt::Result {
    let name = if fn_name.is_empty() {
        "apply_custom_style"
    } else {
        fn_name
    };
    let var = options.effective_var();
    let base_style = base_preset.to_style();

    writeln!(out, "pub fn {name}({var}: &mut Style) {{")?;
    if options.include_sizes {
        writeln!(out, "    *{var} = {};", base_preset.style_constructor())?;
    } else if options.include_colors {
        writeln!(out, "    {var}.colors = {};", base_preset.palette_constructor())?;
    }

    let prec = options.effective_precision();
    let eps = options.epsilon.max(0.0);

    if options.include_sizes {
        for idx in 0..STYLE_FIELD_COUNT {
            let cur = style_field_at(style, idx);
            if options.only_modified {
                let ref_e = style_field_at(&base_style, idx);
                if !value_differs(cur.value, ref_e.value, eps) {
                    continue;
                }
            }
            write!(out, "    {var}.{} = ", cur.field)?;
            write_field_value(out, cur.value, prec)?;
            out.write_str(";\n")?;
        }
    }
    if options.include_colors {
        for &col in &ALL_COLS {
            let idx = col.index();
            let val = style.colors[idx];
            if options.only_modified && color_diff(col, val, base_style.colors[idx], eps).is_none()
            {
                continue;
            }
            out.write_str("    ")?;
            write_single_color_rust(out, var, col, val, prec)?;
            out.write_char('\n')?;
        }
    }

    writeln!(out, "}}")
}

/// Clears and writes exported Rust style assignments into a reusable `String`
/// buffer (zero heap allocations after warmup).
#[inline]
pub fn export_style_rust_into(
    out: &mut String,
    style: &Style,
    reference: Option<&Style>,
    options: &StyleExportOptions,
) {
    out.clear();
    let _ = write_style_rust(out, style, reference, options);
}

/// Clears and writes exported Rust palette assignments into a reusable `String`
/// buffer (zero heap allocations after warmup).
#[inline]
pub fn export_palette_rust_into(
    out: &mut String,
    colors: &[Vec4; Col::COUNT],
    reference: Option<&[Vec4; Col::COUNT]>,
    options: &StyleExportOptions,
) {
    out.clear();
    let _ = write_palette_rust(out, colors, reference, options);
}

/// Clears and writes exported Rust style assignments strictly into a fixed-size
/// [`StackFmt`] buffer (guaranteed zero heap allocation).
///
/// Returns `Err(core::fmt::Error)` if `out` runs out of capacity; `out` remains
/// valid UTF-8 truncated at a char boundary.
#[inline]
pub fn export_style_rust_stack<const N: usize>(
    out: &mut StackFmt<N>,
    style: &Style,
    reference: Option<&Style>,
    options: &StyleExportOptions,
) -> core::fmt::Result {
    out.clear();
    write_style_rust(out, style, reference, options)
}

/// Clears and writes exported Rust palette assignments strictly into a
/// fixed-size [`StackFmt`] buffer (guaranteed zero heap allocation).
#[inline]
pub fn export_palette_rust_stack<const N: usize>(
    out: &mut StackFmt<N>,
    colors: &[Vec4; Col::COUNT],
    reference: Option<&[Vec4; Col::COUNT]>,
    options: &StyleExportOptions,
) -> core::fmt::Result {
    out.clear();
    write_palette_rust(out, colors, reference, options)
}

/// Exports `ctx.style` directly into `ctx.clipboard_text` reusing its existing
/// allocation capacity and marks `ctx.clipboard_dirty = true`.
pub fn copy_style_rust_to_clipboard(
    ctx: &mut Context,
    reference: Option<&Style>,
    options: &StyleExportOptions,
) {
    let mut buf = core::mem::take(&mut ctx.clipboard_text);
    export_style_rust_into(&mut buf, &ctx.style, reference, options);
    ctx.clipboard_text = buf;
    ctx.clipboard_dirty = true;
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Cond, MouseButton};

    #[test]
    fn all_cols_matches_enum_discriminants_and_names() {
        assert_eq!(ALL_COLS.len(), Col::COUNT);
        for (i, &col) in ALL_COLS.iter().enumerate() {
            assert_eq!(col.index(), i, "ALL_COLS[{i}] mismatch for {:?}", col);
            assert!(!col.name().is_empty());
        }
    }

    #[test]
    fn style_preset_roundtrip_and_preserve_sizes() {
        assert_eq!(StylePreset::from_index(-1), None);
        assert_eq!(StylePreset::from_index(3), None);
        for preset in StylePreset::ALL {
            assert_eq!(StylePreset::from_index(preset.index()), Some(preset));
            let s = preset.to_style();
            assert_eq!(detect_style_preset(&s, DEFAULT_DIFF_EPSILON), Some(preset));
        }

        let mut s = Style::dark();
        s.window_rounding = 11.0;
        apply_style_preset_colors(&mut s, StylePreset::Light);
        assert_eq!(s.window_rounding, 11.0);
        assert_eq!(s.color(Col::Text), Vec4::new(0.0, 0.0, 0.0, 1.0));
        assert_eq!(
            detect_style_preset(&s, DEFAULT_DIFF_EPSILON),
            Some(StylePreset::Light)
        );

        StylePreset::Classic.apply_style(&mut s);
        assert_eq!(s.window_rounding, Style::classic().window_rounding);
        assert_eq!(
            detect_style_preset(&s, DEFAULT_DIFF_EPSILON),
            Some(StylePreset::Classic)
        );

        s.colors[Col::WindowBg.index()].x += 0.25;
        assert_eq!(detect_style_preset(&s, DEFAULT_DIFF_EPSILON), None);
    }

    #[test]
    fn style_diff_checker_detects_fields_colors_nan_and_reuses_vecs() {
        let base = Style::dark();
        assert!(styles_equal(&base, &base, DEFAULT_DIFF_EPSILON));
        assert!(diff_style_summary(&base, &base, DEFAULT_DIFF_EPSILON).is_empty());

        let mut modified = base.clone();
        modified.window_rounding = 6.0;
        modified.frame_padding = Vec2::new(7.0, 5.0);
        modified.anti_aliased_lines = false;
        modified.colors[Col::WindowBg.index()] = Vec4::new(0.20, 0.10, 0.30, 1.00);
        modified.colors[Col::Text.index()].x = f32::NAN;

        let summary = diff_style_summary(&modified, &base, -1.0);
        assert_eq!(summary.field_diffs, 3);
        assert_eq!(summary.color_diffs, 2);
        assert_eq!(summary.total(), 5);
        assert!(!styles_equal(&modified, &base, DEFAULT_DIFF_EPSILON));

        let mut field_diffs = Vec::with_capacity(8);
        let mut color_diffs = Vec::with_capacity(8);
        assert_eq!(
            collect_style_field_diffs(&modified, &base, DEFAULT_DIFF_EPSILON, &mut field_diffs),
            3
        );
        assert_eq!(
            collect_style_color_diffs(&modified, &base, DEFAULT_DIFF_EPSILON, &mut color_diffs),
            2
        );
        let f_cap = field_diffs.capacity();
        let c_cap = color_diffs.capacity();
        assert_eq!(field_diffs[0].field, "window_rounding");
        assert!(color_diffs[0].max_channel_delta.is_nan());
        assert!((color_diffs[1].max_channel_delta - 0.24).abs() < 1e-4);

        // Second pass clears and reuses capacities.
        assert_eq!(
            collect_style_field_diffs(&base, &base, DEFAULT_DIFF_EPSILON, &mut field_diffs),
            0
        );
        assert_eq!(
            collect_style_color_diffs(&base, &base, DEFAULT_DIFF_EPSILON, &mut color_diffs),
            0
        );
        assert_eq!(field_diffs.capacity(), f_cap);
        assert_eq!(color_diffs.capacity(), c_cap);

        // NaN == NaN is treated as unchanged so identical NaN structs do not loop forever.
        let mut nan_a = base.clone();
        let mut nan_b = base.clone();
        nan_a.alpha = f32::NAN;
        nan_b.alpha = f32::NAN;
        assert!(style_fields_equal(&nan_a, &nan_b, DEFAULT_DIFF_EPSILON));
    }

    #[test]
    fn zero_alloc_rust_export_matches_between_stack_and_string_and_handles_edge_cases() {
        let base = Style::dark();
        let opts = StyleExportOptions::default();

        // Identical style emits empty diff.
        let mut stack_buf = StackFmt::<1024>::new();
        assert!(export_style_rust_stack(&mut stack_buf, &base, Some(&base), &opts).is_ok());
        assert!(stack_buf.is_empty());

        let mut custom = base.clone();
        custom.window_rounding = -0.0;
        custom.frame_padding = Vec2::new(6.0, 4.0);
        custom.alpha = f32::NAN;
        custom.indent_spacing = f32::INFINITY;
        custom.window_border_size = f32::NEG_INFINITY;
        custom.anti_aliased_fill = false;
        custom.colors[Col::WindowBg.index()] = Vec4::new(0.12, 0.34, 0.56, 1.00);

        let export_opts = StyleExportOptions {
            target_var: "",
            precision: 0, // clamped to 1 so float literals remain valid Rust
            ..StyleExportOptions::modified_from_ref()
        };
        assert!(export_style_rust_stack(&mut stack_buf, &custom, Some(&base), &export_opts).is_ok());
        let expected_snippet = stack_buf.as_str();
        assert!(expected_snippet.contains("style.alpha = f32::NAN;"));
        assert!(expected_snippet.contains("style.window_border_size = f32::NEG_INFINITY;"));
        assert!(expected_snippet.contains("style.frame_padding = Vec2::new(6.0, 4.0);"));
        assert!(expected_snippet.contains("style.indent_spacing = f32::INFINITY;"));
        assert!(expected_snippet.contains("style.anti_aliased_fill = false;"));
        assert!(
            expected_snippet
                .contains("style.colors[Col::WindowBg.index()] = Vec4::new(0.1, 0.3, 0.6, 1.0);")
        );
        // -0.0 is equal to 0.0 within epsilon, so it should be skipped in diff mode.
        assert!(!expected_snippet.contains("window_rounding"));

        // Verify -0.0 normalization when exported unconditionally.
        let mut norm_buf = StackFmt::<128>::new();
        assert!(write_single_color_rust(
            &mut norm_buf,
            "s",
            Col::Text,
            Vec4::new(-0.0, 1.0, 0.5, 1.0),
            2
        )
        .is_ok());
        assert_eq!(
            norm_buf.as_str(),
            "s.colors[Col::Text.index()] = Vec4::new(0.00, 1.00, 0.50, 1.00);"
        );

        // String buffer reuse matches StackFmt output byte-for-byte.
        let mut str_buf = String::with_capacity(512);
        let cap_before = str_buf.capacity();
        export_style_rust_into(&mut str_buf, &custom, Some(&base), &export_opts);
        assert_eq!(str_buf.as_str(), expected_snippet);
        assert_eq!(str_buf.capacity(), cap_before);

        // Palette-only export.
        let pal_opts = StyleExportOptions::palette_only();
        export_palette_rust_into(
            &mut str_buf,
            &custom.colors,
            Some(&base.colors),
            &pal_opts,
        );
        assert_eq!(
            str_buf.as_str(),
            "style.colors[Col::WindowBg.index()] = Vec4::new(0.12, 0.34, 0.56, 1.00);\n"
        );

        // Complete function export.
        str_buf.clear();
        let mut fn_style = Style::dark();
        fn_style.window_rounding = 4.0;
        assert!(
            write_style_fn_rust(&mut str_buf, "", &fn_style, StylePreset::Dark, &opts).is_ok()
        );
        assert!(str_buf.starts_with("pub fn apply_custom_style(style: &mut Style) {\n"));
        assert!(str_buf.contains("    *style = Style::dark();\n"));
        assert!(str_buf.contains("    style.window_rounding = 4.00;\n"));
        assert!(str_buf.ends_with("}\n"));

        // Small StackFmt reports Err on overflow while staying valid UTF-8.
        let mut tiny = StackFmt::<16>::new();
        assert!(export_style_rust_stack(&mut tiny, &custom, None, &StyleExportOptions::all()).is_err());
        assert!(core::str::from_utf8(tiny.as_str().as_bytes()).is_ok());
    }

    #[test]
    fn style_selector_diff_ui_and_clipboard_export_work_without_errors() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.clipboard_text = String::with_capacity(256);
        let clip_cap = ctx.clipboard_text.capacity();
        let mut selector = StyleSelectorState::new();
        assert_eq!(selector.selected_idx, -1);
        assert_eq!(selector.selected_preset(), None);

        let reference = Style::dark();
        ctx.style.window_rounding = 5.0;
        ctx.style.colors[Col::Button.index()] = Vec4::new(0.80, 0.20, 0.20, 1.00);

        // Clipboard export reuses capacity and sets dirty flag.
        copy_style_rust_to_clipboard(&mut ctx, Some(&reference), &StyleExportOptions::default());
        assert!(ctx.clipboard_dirty);
        assert_eq!(ctx.clipboard_text.capacity(), clip_cap);
        assert!(ctx.clipboard_text.contains("style.window_rounding = 5.00;"));
        assert!(ctx.clipboard_text.contains("Col::Button.index()"));

        // Warmup frame renders selector and diff checker cleanly.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(420.0, 320.0), Cond::ALWAYS);
        assert!(ctx.begin("Style Tools"));
        assert!(!show_style_selector(&mut ctx, "Colors##Selector", &mut selector));
        let combo_center = (ctx.get_item_rect_min() + ctx.get_item_rect_max()) * 0.5;
        let summary = show_style_diff_checker(&mut ctx, &reference, DEFAULT_DIFF_EPSILON);
        assert_eq!(summary.field_diffs, 1);
        assert_eq!(summary.color_diffs, 1);
        ctx.end();
        let dd = ctx.render();
        assert!(dd.valid);
        assert!(!dd.vertices.is_empty());

        // Clicking the combo box opens its popup.
        ctx.add_mouse_pos_event(combo_center.x, combo_center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        assert!(ctx.begin("Style Tools"));
        let _ = show_style_selector(&mut ctx, "Colors##Selector", &mut selector);
        ctx.end();
        ctx.end_frame();
        assert!(!ctx.open_popup_stack.is_empty());
    }
}
