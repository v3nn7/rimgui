// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Extended Dear ImGui combo box port (`ImGuiComboFlags_`, height presets,
//! `NO_ARROW_BUTTON` / `NO_PREVIEW` / `WIDTH_FIT_PREVIEW` layout helpers, and
//! `combo_slice`).

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::types::{
    ButtonFlags, Col, Cond, DrawFlags, NextWindowDataFlags, Rect, Vec2, WindowFlags,
    find_rendered_text_end,
};
use crate::widgets::{button_behavior, selectable};

// ---------------------------------------------------------------------------
// Combo height preset item-count constants (matching Dear ImGui)
// ---------------------------------------------------------------------------

/// Maximum visible items for [`ComboFlags::HEIGHT_SMALL`] (~4 items).
pub const COMBO_HEIGHT_SMALL_ITEMS: i32 = 4;
/// Maximum visible items for [`ComboFlags::HEIGHT_REGULAR`] (~8 items, default).
pub const COMBO_HEIGHT_REGULAR_ITEMS: i32 = 8;
/// Maximum visible items for [`ComboFlags::HEIGHT_LARGE`] (~20 items).
pub const COMBO_HEIGHT_LARGE_ITEMS: i32 = 20;
/// Sentinel indicating as many fitting items as possible ([`ComboFlags::HEIGHT_LARGEST`]).
pub const COMBO_HEIGHT_LARGEST_ITEMS: i32 = -1;

// ---------------------------------------------------------------------------
// ComboFlags (ImGuiComboFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Combo box flags matching Dear ImGui's `ImGuiComboFlags_`.
    pub struct ComboFlags(u32) {
        const NONE = 0;
        /// Align the popup toward the left edge of the combo frame by default.
        const POPUP_ALIGN_LEFT = 1 << 0;
        /// Max ~4 items visible.
        const HEIGHT_SMALL = 1 << 1;
        /// Max ~8 items visible (default when no height flag is specified).
        const HEIGHT_REGULAR = 1 << 2;
        /// Max ~20 items visible.
        const HEIGHT_LARGE = 1 << 3;
        /// As many fitting items as possible.
        const HEIGHT_LARGEST = 1 << 4;
        /// Display only the preview box without the square arrow button.
        const NO_ARROW_BUTTON = 1 << 5;
        /// Display only a square arrow button without a preview box.
        const NO_PREVIEW = 1 << 6;
        /// Width dynamically calculated from preview contents.
        const WIDTH_FIT_PREVIEW = 1 << 7;
        /// Bitmask covering all popup height preset flags (`ImGuiComboFlags_HeightMask_`).
        const HEIGHT_MASK = Self::HEIGHT_SMALL.0
            | Self::HEIGHT_REGULAR.0
            | Self::HEIGHT_LARGE.0
            | Self::HEIGHT_LARGEST.0;
    }
}

impl ComboFlags {
    /// Returns the active height flag bit, defaulting to [`Self::HEIGHT_REGULAR`]
    /// when no height flag is set.
    #[inline]
    pub const fn effective_height_flag(self) -> Self {
        let h = self.0 & Self::HEIGHT_MASK.0;
        if h == 0 {
            Self::HEIGHT_REGULAR
        } else {
            Self(h)
        }
    }

    /// Returns a copy of `self` with [`Self::HEIGHT_REGULAR`] filled in if no
    /// height preset bit was set.
    #[inline]
    pub const fn with_default_height(self) -> Self {
        if (self.0 & Self::HEIGHT_MASK.0) == 0 {
            Self(self.0 | Self::HEIGHT_REGULAR.0)
        } else {
            self
        }
    }

    /// Returns `true` if at most one bit in [`Self::HEIGHT_MASK`] is set.
    #[inline]
    pub const fn has_single_or_default_height(self) -> bool {
        (self.0 & Self::HEIGHT_MASK.0).count_ones() <= 1
    }

    /// Returns `true` when `self` satisfies Dear ImGui's combo flag invariants:
    /// - At most one height preset bit in [`Self::HEIGHT_MASK`] is set.
    /// - [`Self::NO_ARROW_BUTTON`] and [`Self::NO_PREVIEW`] are not both set.
    #[inline]
    pub const fn is_valid(self) -> bool {
        let both_hidden = Self::NO_ARROW_BUTTON.0 | Self::NO_PREVIEW.0;
        self.has_single_or_default_height() && (self.0 & both_hidden) != both_hidden
    }

    /// Resolves the [`ComboHeightPreset`] encoded in `self` (defaulting to
    /// [`ComboHeightPreset::Regular`]).
    #[inline]
    pub const fn height_preset(self) -> ComboHeightPreset {
        ComboHeightPreset::from_flags(self)
    }

    /// Returns the max visible item count for this flag set, or `None` for
    /// [`Self::HEIGHT_LARGEST`].
    #[inline]
    pub const fn max_visible_items(self) -> Option<usize> {
        self.height_preset().max_items_opt()
    }

    /// Returns `true` when the right-side arrow button should be drawn.
    #[inline]
    pub const fn has_arrow_button(self) -> bool {
        (self.0 & Self::NO_ARROW_BUTTON.0) == 0
    }

    /// Returns `true` when the preview text box should be drawn.
    #[inline]
    pub const fn has_preview(self) -> bool {
        (self.0 & Self::NO_PREVIEW.0) == 0
    }

    /// Returns `true` when combo width should fit the preview text contents.
    #[inline]
    pub const fn is_width_fit_preview(self) -> bool {
        (self.0 & Self::WIDTH_FIT_PREVIEW.0) != 0
    }

    /// Returns `true` when the popup should align to the combo frame's left edge.
    #[inline]
    pub const fn is_popup_aligned_left(self) -> bool {
        (self.0 & Self::POPUP_ALIGN_LEFT.0) != 0
    }
}

// ---------------------------------------------------------------------------
// ComboHeightPreset
// ---------------------------------------------------------------------------

/// Popup max-height presets matching Dear ImGui's `ImGuiComboFlags_Height*`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ComboHeightPreset {
    /// Max ~4 items visible ([`ComboFlags::HEIGHT_SMALL`]).
    Small = 0,
    /// Max ~8 items visible ([`ComboFlags::HEIGHT_REGULAR`], default).
    #[default]
    Regular = 1,
    /// Max ~20 items visible ([`ComboFlags::HEIGHT_LARGE`]).
    Large = 2,
    /// As many fitting items as possible ([`ComboFlags::HEIGHT_LARGEST`]).
    Largest = 3,
}

impl ComboHeightPreset {
    /// Extracts the height preset from `flags`, defaulting to [`Self::Regular`]
    /// when no height bit is set.
    #[inline]
    pub const fn from_flags(flags: ComboFlags) -> Self {
        let h = flags.0 & ComboFlags::HEIGHT_MASK.0;
        if (h & ComboFlags::HEIGHT_SMALL.0) != 0 {
            Self::Small
        } else if (h & ComboFlags::HEIGHT_LARGE.0) != 0 {
            Self::Large
        } else if (h & ComboFlags::HEIGHT_LARGEST.0) != 0 {
            Self::Largest
        } else {
            Self::Regular
        }
    }

    /// Converts this preset back into its corresponding [`ComboFlags`] bit.
    #[inline]
    pub const fn to_flag(self) -> ComboFlags {
        match self {
            Self::Small => ComboFlags::HEIGHT_SMALL,
            Self::Regular => ComboFlags::HEIGHT_REGULAR,
            Self::Large => ComboFlags::HEIGHT_LARGE,
            Self::Largest => ComboFlags::HEIGHT_LARGEST,
        }
    }

    /// Returns the Dear ImGui `popup_max_height_in_items` integer (`-1` for [`Self::Largest`]).
    #[inline]
    pub const fn max_items(self) -> i32 {
        match self {
            Self::Small => COMBO_HEIGHT_SMALL_ITEMS,
            Self::Regular => COMBO_HEIGHT_REGULAR_ITEMS,
            Self::Large => COMBO_HEIGHT_LARGE_ITEMS,
            Self::Largest => COMBO_HEIGHT_LARGEST_ITEMS,
        }
    }

    /// Returns `Some(n)` for bounded presets and `None` for [`Self::Largest`].
    #[inline]
    pub const fn max_items_opt(self) -> Option<usize> {
        match self {
            Self::Small => Some(COMBO_HEIGHT_SMALL_ITEMS as usize),
            Self::Regular => Some(COMBO_HEIGHT_REGULAR_ITEMS as usize),
            Self::Large => Some(COMBO_HEIGHT_LARGE_ITEMS as usize),
            Self::Largest => None,
        }
    }

    /// Computes the maximum popup height in pixels using Dear ImGui's
    /// `CalcMaxPopupHeightFromItemCount` formula.
    #[inline]
    pub fn calc_max_popup_height(
        self,
        font_size: f32,
        item_spacing_y: f32,
        window_padding_y: f32,
    ) -> f32 {
        calc_max_popup_height_from_item_count(
            self.max_items(),
            font_size,
            item_spacing_y,
            window_padding_y,
        )
    }
}

// ---------------------------------------------------------------------------
// Popup max height & positioning helpers
// ---------------------------------------------------------------------------

/// Computes the maximum popup height for `items_count` visible rows, matching
/// Dear ImGui's `CalcMaxPopupHeightFromItemCount`.
///
/// Formula:
/// - `items_count <= 0`: returns `f32::MAX` (unbounded, matching `FLT_MAX`).
/// - `items_count > 0`: `(font_size + item_spacing_y) * items_count - item_spacing_y + window_padding_y * 2.0`.
#[inline]
pub fn calc_max_popup_height_from_item_count(
    items_count: i32,
    font_size: f32,
    item_spacing_y: f32,
    window_padding_y: f32,
) -> f32 {
    if items_count <= 0 {
        return f32::MAX;
    }
    (font_size + item_spacing_y) * items_count as f32 - item_spacing_y + window_padding_y * 2.0
}

/// Computes the maximum popup height for `flags` using the context's current
/// font and style metrics.
#[inline]
pub fn calc_max_popup_height_for_flags(ctx: &Context, flags: ComboFlags) -> f32 {
    flags.height_preset().calc_max_popup_height(
        ctx.fonts.font_size,
        ctx.style.item_spacing.y,
        ctx.style.window_padding.y,
    )
}

/// Computes the maximum popup height for an explicit `items_count` using the
/// context's current font and style metrics.
#[inline]
pub fn calc_max_popup_height_for_items(ctx: &Context, items_count: i32) -> f32 {
    calc_max_popup_height_from_item_count(
        items_count,
        ctx.fonts.font_size,
        ctx.style.item_spacing.y,
        ctx.style.window_padding.y,
    )
}

/// Computes `(size_min, size_max)` popup size constraints for a combo box.
///
/// When `height_in_items >= 0`, it overrides the height preset in `flags`
/// (`0` produces `f32::MAX`, matching Dear ImGui's `CalcMaxPopupHeightFromItemCount(0)`).
/// When `height_in_items < 0`, the height preset in `flags` is used (defaulting
/// to [`ComboFlags::HEIGHT_REGULAR`]).
pub fn calc_combo_popup_constraints(
    ctx: &Context,
    frame_bb: Rect,
    flags: ComboFlags,
    height_in_items: i32,
) -> (Vec2, Vec2) {
    let max_h = if height_in_items >= 0 {
        calc_max_popup_height_for_items(ctx, height_in_items)
    } else {
        calc_max_popup_height_for_flags(ctx, flags)
    };
    let min_w = frame_bb.width().max(0.0);
    (Vec2::new(min_w, 0.0), Vec2::new(f32::MAX, max_h))
}

/// Computes the preferred top-left popup position below `frame_bb`.
///
/// - When [`ComboFlags::POPUP_ALIGN_LEFT`] is set, aligns the popup's left edge
///   to `frame_bb.min.x` (clamped only if it starts before the viewport padding).
/// - Otherwise, starts at `frame_bb.bl()` and, if `popup_width` would overflow
///   the viewport right edge, shifts left (aligning right edges for narrow
///   [`ComboFlags::NO_PREVIEW`] arrow buttons) while clamping within
///   `display_window_padding`.
pub fn calc_combo_popup_pos(
    frame_bb: Rect,
    popup_width: f32,
    display_size: Vec2,
    display_window_padding: Vec2,
    flags: ComboFlags,
) -> Vec2 {
    let pad_x = display_window_padding.x.max(0.0);
    let max_right = (display_size.x - pad_x).max(pad_x);
    let w = popup_width.max(0.0);

    let x = if flags.is_popup_aligned_left() {
        frame_bb.min.x.max(pad_x)
    } else if display_size.x > 0.0 && frame_bb.min.x + w > max_right {
        if !flags.has_preview() {
            (frame_bb.max.x - w).max(pad_x)
        } else {
            (max_right - w).max(pad_x)
        }
    } else {
        frame_bb.min.x
    };

    Vec2::new(x, frame_bb.max.y)
}

// ---------------------------------------------------------------------------
// Combo layout geometry (NO_ARROW_BUTTON / NO_PREVIEW / WIDTH_FIT_PREVIEW)
// ---------------------------------------------------------------------------

/// Computed geometry for a combo box frame, preview area, optional arrow
/// button, and external label.
///
/// Handles [`ComboFlags::NO_ARROW_BUTTON`], [`ComboFlags::NO_PREVIEW`], and
/// [`ComboFlags::WIDTH_FIT_PREVIEW`] without allocating.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ComboLayout {
    /// Outer interactive frame rectangle (preview + optional arrow button).
    pub frame_bb: Rect,
    /// Total item rectangle including optional right-side label.
    pub total_bb: Rect,
    /// Preview text region (equals `frame_bb` under [`ComboFlags::NO_ARROW_BUTTON`],
    /// zero-width at `frame_bb.min` under [`ComboFlags::NO_PREVIEW`]).
    pub value_bb: Rect,
    /// Right-side square arrow button region (zero-width at `frame_bb.max` under
    /// [`ComboFlags::NO_ARROW_BUTTON`], equals `frame_bb` under [`ComboFlags::NO_PREVIEW`]).
    pub arrow_bb: Rect,
    /// Width reserved for the arrow button (`0.0` when [`ComboFlags::NO_ARROW_BUTTON`] is set).
    pub arrow_size: f32,
    /// Origin for rendering the preview text.
    pub preview_text_pos: Vec2,
    /// Origin for rendering the visible label text.
    pub label_pos: Vec2,
    /// Effective normalized flags used to compute this layout.
    pub flags: ComboFlags,
}

impl ComboLayout {
    /// Returns `true` when the arrow button should be rendered.
    #[inline]
    pub fn is_arrow_visible(&self) -> bool {
        self.flags.has_arrow_button() && self.arrow_size > 0.0 && !self.arrow_bb.is_empty()
    }

    /// Returns `true` when the preview box should be rendered.
    #[inline]
    pub fn is_preview_visible(&self) -> bool {
        self.flags.has_preview() && !self.value_bb.is_empty()
    }

    /// Returns the clipping rectangle for the preview value text.
    ///
    /// Under [`ComboFlags::NO_ARROW_BUTTON`], `value_bb.max.x == frame_bb.max.x`,
    /// so the full frame width (minus `frame_padding_x`) is available for text.
    #[inline]
    pub fn preview_clip_rect(&self, frame_padding_x: f32) -> Rect {
        let max_x = (self.value_bb.max.x - frame_padding_x).max(self.value_bb.min.x);
        Rect::from_coords(
            self.value_bb.min.x,
            self.value_bb.min.y,
            max_x,
            self.value_bb.max.y,
        )
    }

    /// Corner rounding flags for the main frame background.
    #[inline]
    pub fn frame_rounding_flags(&self) -> DrawFlags {
        DrawFlags::ROUND_CORNERS_ALL
    }

    /// Corner rounding flags for the arrow button fill.
    ///
    /// Returns [`DrawFlags::ROUND_CORNERS_ALL`] when [`ComboFlags::NO_PREVIEW`]
    /// is set (the arrow button is the entire widget), [`DrawFlags::NONE`] when
    /// [`ComboFlags::NO_ARROW_BUTTON`] is set, and [`DrawFlags::ROUND_CORNERS_RIGHT`]
    /// in the standard split frame+arrow layout.
    #[inline]
    pub fn arrow_rounding_flags(&self) -> DrawFlags {
        if !self.is_arrow_visible() {
            DrawFlags::NONE
        } else if !self.flags.has_preview() {
            DrawFlags::ROUND_CORNERS_ALL
        } else {
            DrawFlags::ROUND_CORNERS_RIGHT
        }
    }

    /// Computes the three vertices of the downward-pointing triangle centered
    /// inside `arrow_bb`.
    #[inline]
    pub fn arrow_triangle(&self, font_size: f32) -> [Vec2; 3] {
        let c = self.arrow_bb.center();
        let r = (font_size * 0.25).max(3.0);
        [
            Vec2::new(c.x - r, c.y - r * 0.5),
            Vec2::new(c.x + r, c.y - r * 0.5),
            Vec2::new(c.x, c.y + r * 0.7),
        ]
    }
}

/// Computes the exact [`ComboLayout`] for a combo box at `pos`, matching Dear
/// ImGui's `BeginCombo` geometry math.
///
/// Edge cases handled:
/// - [`ComboFlags::NO_ARROW_BUTTON`]: `arrow_size = 0.0`, `value_bb == frame_bb`,
///   `arrow_bb` is empty at `frame_bb.max`.
/// - [`ComboFlags::NO_PREVIEW`]: `frame_bb` width equals `arrow_size`,
///   `value_bb` is empty at `frame_bb.min`, `arrow_bb == frame_bb`.
/// - [`ComboFlags::WIDTH_FIT_PREVIEW`]: frame width fits
///   `preview_size.x + frame_padding.x * 2.0 + arrow_size`.
/// - Narrow `item_width < arrow_size`: `value_bb` is clamped to zero width so
///   rectangles are never inverted.
#[allow(clippy::too_many_arguments)]
pub fn calc_combo_layout(
    pos: Vec2,
    item_width: f32,
    frame_h: f32,
    frame_padding: Vec2,
    inner_spacing: Vec2,
    preview_size: Vec2,
    label_size: Vec2,
    flags: ComboFlags,
) -> ComboLayout {
    let flags = flags.with_default_height();
    let has_arrow = flags.has_arrow_button();
    let has_preview = flags.has_preview();

    let arrow_size = if has_arrow { frame_h.max(0.0) } else { 0.0 };
    let frame_w = if !has_preview {
        arrow_size
    } else if flags.is_width_fit_preview() {
        (preview_size.x + frame_padding.x * 2.0 + arrow_size).max(arrow_size)
    } else {
        item_width.max(0.0)
    };

    let frame_bb = Rect::from_pos_size(pos, Vec2::new(frame_w, frame_h.max(0.0)));
    let total_w = frame_w
        + if label_size.x > 0.0 {
            inner_spacing.x + label_size.x
        } else {
            0.0
        };
    let total_bb = Rect::from_pos_size(pos, Vec2::new(total_w, frame_h.max(0.0)));

    let value_bb = if !has_preview {
        Rect::from_coords(frame_bb.min.x, frame_bb.min.y, frame_bb.min.x, frame_bb.max.y)
    } else {
        let value_max_x = (frame_bb.max.x - arrow_size).max(frame_bb.min.x);
        Rect::from_coords(frame_bb.min.x, frame_bb.min.y, value_max_x, frame_bb.max.y)
    };

    let arrow_bb = if !has_arrow {
        Rect::from_coords(frame_bb.max.x, frame_bb.min.y, frame_bb.max.x, frame_bb.max.y)
    } else if !has_preview {
        frame_bb
    } else {
        let arrow_min_x = (frame_bb.max.x - arrow_size).max(frame_bb.min.x);
        Rect::from_coords(arrow_min_x, frame_bb.min.y, frame_bb.max.x, frame_bb.max.y)
    };

    let preview_text_pos = Vec2::new(
        frame_bb.min.x + frame_padding.x,
        frame_bb.min.y + frame_padding.y,
    );
    let label_pos = Vec2::new(
        frame_bb.max.x + inner_spacing.x,
        frame_bb.min.y + frame_padding.y,
    );

    ComboLayout {
        frame_bb,
        total_bb,
        value_bb,
        arrow_bb,
        arrow_size,
        preview_text_pos,
        label_pos,
        flags,
    }
}

// ---------------------------------------------------------------------------
// Extended BeginCombo / EndCombo / ComboSlice widgets
// ---------------------------------------------------------------------------

/// Begins a dropdown combo box with [`ComboFlags`] (`ImGui::BeginCombo`).
///
/// Uses the height preset encoded in `flags` (defaulting to
/// [`ComboFlags::HEIGHT_REGULAR`]). When this returns `true`, submit items
/// (typically [`selectable`]) and call [`end_combo_with_flags`].
#[inline]
pub fn begin_combo_with_flags(
    ctx: &mut Context,
    label: &str,
    preview_value: &str,
    flags: ComboFlags,
) -> bool {
    begin_combo_with_flags_ex(ctx, label, preview_value, flags, -1, WindowFlags::NONE)
}

/// Full extended variant of `ImGui::BeginCombo` supporting [`ComboFlags`], an
/// optional explicit `height_in_items` override (`-1` defers to `flags`, `0` is
/// unbounded), and extra popup [`WindowFlags`].
///
/// Panics if `flags` violates [`ComboFlags::is_valid`] (multiple height preset
/// bits set, or both [`ComboFlags::NO_ARROW_BUTTON`] and
/// [`ComboFlags::NO_PREVIEW`] set), matching Dear ImGui's `IM_ASSERT`s.
pub fn begin_combo_with_flags_ex(
    ctx: &mut Context,
    label: &str,
    preview_value: &str,
    flags: ComboFlags,
    height_in_items: i32,
    window_flags: WindowFlags,
) -> bool {
    assert!(
        flags.is_valid(),
        "ComboFlags invalid: cannot combine multiple HEIGHT_* bits or both NO_ARROW_BUTTON and NO_PREVIEW"
    );

    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }

    let id = win.get_id_str(label);
    let pos = win.dc.cursor_pos;
    let dl_idx = win.draw_list_idx;

    let item_width = ctx.calc_item_width();
    let visible = find_rendered_text_end(label);
    let label_size = ctx.fonts.calc_text_size(visible);
    let preview_size = if flags.has_preview() && flags.is_width_fit_preview() {
        ctx.fonts.calc_text_size(preview_value)
    } else {
        Vec2::ZERO
    };
    let frame_padding = ctx.style.frame_padding;
    let inner_spacing = ctx.style.item_inner_spacing;
    let frame_h = ctx.get_frame_height();

    let layout = calc_combo_layout(
        pos,
        item_width,
        frame_h,
        frame_padding,
        inner_spacing,
        preview_size,
        label_size,
        flags,
    );

    ctx.item_size(layout.total_bb.size(), frame_padding.y);
    if !ctx.item_add(layout.total_bb, id) {
        return false;
    }

    let (pressed, hovered, held) =
        button_behavior(ctx, layout.frame_bb, id, ButtonFlags::PRESSED_ON_CLICK);
    let popup_open = ctx.is_popup_open_id(id);
    if pressed {
        if popup_open {
            ctx.close_current_popup();
        } else {
            ctx.open_popup_id(id);
        }
    }

    let rounding = ctx.style.frame_rounding;
    let border_size = ctx.style.frame_border_size;
    let text_col = ctx.get_color_u32(Col::Text);
    let bg_col = ctx.get_color_u32(if hovered {
        Col::FrameBgHovered
    } else {
        Col::FrameBg
    });
    let btn_col = ctx.get_color_u32(if held && hovered {
        Col::ButtonActive
    } else if popup_open || hovered {
        Col::ButtonHovered
    } else {
        Col::Button
    });

    // Draw frame background when preview box is visible.
    if layout.is_preview_visible() {
        ctx.draw_lists[dl_idx].add_rect_filled_ex(
            layout.frame_bb.min,
            layout.frame_bb.max,
            bg_col,
            rounding,
            layout.frame_rounding_flags(),
        );
    }

    // Draw optional right-side (or standalone NO_PREVIEW) arrow button.
    if layout.is_arrow_visible() {
        ctx.draw_lists[dl_idx].add_rect_filled_ex(
            layout.arrow_bb.min,
            layout.arrow_bb.max,
            btn_col,
            rounding,
            layout.arrow_rounding_flags(),
        );
        let [p1, p2, p3] = layout.arrow_triangle(ctx.fonts.font_size);
        ctx.draw_lists[dl_idx].add_triangle_filled(p1, p2, p3, text_col);
    }

    // Optional frame border matching Dear ImGui's RenderFrameBorder.
    if border_size > 0.0 {
        let border_col = ctx.get_color_u32(Col::Border);
        ctx.draw_lists[dl_idx].add_rect_ex(
            layout.frame_bb.min,
            layout.frame_bb.max,
            border_col,
            rounding,
            DrawFlags::ROUND_CORNERS_ALL,
            border_size,
        );
    }

    // Preview text clipped to value area (full frame width when NO_ARROW_BUTTON is set).
    if layout.is_preview_visible() && !preview_value.is_empty() {
        let clip = layout.preview_clip_rect(frame_padding.x);
        ctx.draw_lists[dl_idx].push_clip_rect(clip.min, clip.max, true);
        ctx.draw_lists[dl_idx].add_text_with_atlas(
            &ctx.fonts,
            layout.preview_text_pos,
            text_col,
            preview_value,
        );
        ctx.draw_lists[dl_idx].pop_clip_rect();
    }

    // Optional external label.
    if !visible.is_empty() {
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, layout.label_pos, text_col, visible);
    }

    if !ctx.is_popup_open_id(id) {
        return false;
    }

    // Respect caller-provided size constraints when already set before begin_combo.
    if !ctx
        .next_window_data
        .flags
        .contains(NextWindowDataFlags::HAS_SIZE_CONSTRAINT)
    {
        let (size_min, size_max) =
            calc_combo_popup_constraints(ctx, layout.frame_bb, layout.flags, height_in_items);
        ctx.set_next_window_size_constraints(size_min, size_max);
    }

    let popup_pos = calc_combo_popup_pos(
        layout.frame_bb,
        layout.frame_bb.width(),
        ctx.io.display_size,
        ctx.style.display_window_padding,
        layout.flags,
    );
    ctx.set_next_window_pos(popup_pos, Cond::ALWAYS);
    ctx.begin_popup_ex_id(id, label, window_flags)
}

/// Ends a combo box opened by [`begin_combo_with_flags`] or
/// [`begin_combo_with_flags_ex`] (`ImGui::EndCombo`).
#[inline]
pub fn end_combo_with_flags(ctx: &mut Context) {
    ctx.end_popup();
}

/// Simple combo box selecting an index into a slice of labels
/// (`ImGui::Combo` array overload) with default [`ComboFlags::HEIGHT_REGULAR`].
///
/// If `*current_item >= items.len()`, the preview box is rendered empty rather
/// than panicking. Returns `true` when an item was clicked.
#[inline]
pub fn combo_slice(
    ctx: &mut Context,
    label: &str,
    current_item: &mut usize,
    items: &[&str],
) -> bool {
    combo_slice_ex(ctx, label, current_item, items, ComboFlags::NONE, -1)
}

/// Extended combo box selecting an index into a slice of labels with explicit
/// [`ComboFlags`] and optional `popup_max_height_in_items` override (`-1` uses
/// the height preset in `flags`, `0` allows unbounded height).
///
/// Uses `ctx.push_id_int(i as i32)` per row so duplicate labels receive unique
/// IDs with zero heap allocations.
pub fn combo_slice_ex(
    ctx: &mut Context,
    label: &str,
    current_item: &mut usize,
    items: &[&str],
    flags: ComboFlags,
    popup_max_height_in_items: i32,
) -> bool {
    let preview_value = items.get(*current_item).copied().unwrap_or("");
    let combo_id = ctx.get_id_str(label);

    if !begin_combo_with_flags_ex(
        ctx,
        label,
        preview_value,
        flags,
        popup_max_height_in_items,
        WindowFlags::NONE,
    ) {
        return false;
    }

    let mut value_changed = false;
    for (i, &item_text) in items.iter().enumerate() {
        let item_selected = i == *current_item;
        ctx.push_id_int(i as i32);
        if selectable(ctx, item_text, item_selected) {
            value_changed = true;
            *current_item = i;
            ctx.close_current_popup();
        }
        ctx.pop_id();
    }

    end_combo_with_flags(ctx);

    if value_changed {
        ctx.mark_item_edited(combo_id);
    }
    value_changed
}

/// Optional-selection variant of [`combo_slice`] matching Dear ImGui's
/// `*current_item == -1` ("no selection") convention.
#[inline]
pub fn combo_slice_opt(
    ctx: &mut Context,
    label: &str,
    current_item: &mut Option<usize>,
    items: &[&str],
) -> bool {
    combo_slice_opt_ex(ctx, label, current_item, items, ComboFlags::NONE, -1)
}

/// Extended optional-selection variant of [`combo_slice_ex`].
pub fn combo_slice_opt_ex(
    ctx: &mut Context,
    label: &str,
    current_item: &mut Option<usize>,
    items: &[&str],
    flags: ComboFlags,
    popup_max_height_in_items: i32,
) -> bool {
    let preview_value = current_item
        .and_then(|idx| items.get(idx).copied())
        .unwrap_or("");
    let combo_id = ctx.get_id_str(label);

    if !begin_combo_with_flags_ex(
        ctx,
        label,
        preview_value,
        flags,
        popup_max_height_in_items,
        WindowFlags::NONE,
    ) {
        return false;
    }

    let mut value_changed = false;
    for (i, &item_text) in items.iter().enumerate() {
        let item_selected = *current_item == Some(i);
        ctx.push_id_int(i as i32);
        if selectable(ctx, item_text, item_selected) {
            value_changed = true;
            *current_item = Some(i);
            ctx.close_current_popup();
        }
        ctx.pop_id();
    }

    end_combo_with_flags(ctx);

    if value_changed {
        ctx.mark_item_edited(combo_id);
    }
    value_changed
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Key, MouseButton};

    #[test]
    fn combo_flags_match_dear_imgui_bits() {
        assert_eq!(ComboFlags::NONE.bits(), 0);
        assert_eq!(ComboFlags::POPUP_ALIGN_LEFT.bits(), 1 << 0);
        assert_eq!(ComboFlags::HEIGHT_SMALL.bits(), 1 << 1);
        assert_eq!(ComboFlags::HEIGHT_REGULAR.bits(), 1 << 2);
        assert_eq!(ComboFlags::HEIGHT_LARGE.bits(), 1 << 3);
        assert_eq!(ComboFlags::HEIGHT_LARGEST.bits(), 1 << 4);
        assert_eq!(ComboFlags::NO_ARROW_BUTTON.bits(), 1 << 5);
        assert_eq!(ComboFlags::NO_PREVIEW.bits(), 1 << 6);
        assert_eq!(ComboFlags::WIDTH_FIT_PREVIEW.bits(), 1 << 7);
        assert_eq!(
            ComboFlags::HEIGHT_MASK.bits(),
            ComboFlags::HEIGHT_SMALL.bits()
                | ComboFlags::HEIGHT_REGULAR.bits()
                | ComboFlags::HEIGHT_LARGE.bits()
                | ComboFlags::HEIGHT_LARGEST.bits()
        );
    }

    #[test]
    fn combo_flags_validation_and_defaults() {
        assert!(ComboFlags::NONE.is_valid());
        assert_eq!(
            ComboFlags::NONE.with_default_height(),
            ComboFlags::HEIGHT_REGULAR
        );
        assert_eq!(
            ComboFlags::NONE.effective_height_flag(),
            ComboFlags::HEIGHT_REGULAR
        );
        assert_eq!(ComboFlags::NONE.height_preset(), ComboHeightPreset::Regular);
        assert_eq!(ComboFlags::NONE.max_visible_items(), Some(8));

        assert_eq!(
            ComboFlags::HEIGHT_SMALL.max_visible_items(),
            Some(COMBO_HEIGHT_SMALL_ITEMS as usize)
        );
        assert_eq!(
            ComboFlags::HEIGHT_LARGE.max_visible_items(),
            Some(COMBO_HEIGHT_LARGE_ITEMS as usize)
        );
        assert_eq!(ComboFlags::HEIGHT_LARGEST.max_visible_items(), None);

        // Multiple height flags are invalid.
        assert!(!(ComboFlags::HEIGHT_SMALL | ComboFlags::HEIGHT_LARGE).is_valid());
        assert!(!(ComboFlags::HEIGHT_SMALL | ComboFlags::HEIGHT_LARGE).has_single_or_default_height());

        // NO_ARROW_BUTTON + NO_PREVIEW together is invalid.
        assert!(!(ComboFlags::NO_ARROW_BUTTON | ComboFlags::NO_PREVIEW).is_valid());
        assert!((ComboFlags::NO_ARROW_BUTTON | ComboFlags::WIDTH_FIT_PREVIEW).is_valid());
        assert!((ComboFlags::NO_PREVIEW | ComboFlags::POPUP_ALIGN_LEFT).is_valid());
    }

    #[test]
    fn max_popup_height_formula_matches_dear_imgui() {
        // Formula: (font_size + item_spacing_y) * count - item_spacing_y + window_padding_y * 2
        let font = 13.0;
        let sp = 4.0;
        let pad = 8.0;

        assert_eq!(
            calc_max_popup_height_from_item_count(4, font, sp, pad),
            (13.0 + 4.0) * 4.0 - 4.0 + 16.0
        );
        assert_eq!(
            calc_max_popup_height_from_item_count(8, font, sp, pad),
            (13.0 + 4.0) * 8.0 - 4.0 + 16.0
        );
        assert_eq!(
            calc_max_popup_height_from_item_count(20, font, sp, pad),
            (13.0 + 4.0) * 20.0 - 4.0 + 16.0
        );
        assert_eq!(
            calc_max_popup_height_from_item_count(1, font, sp, pad),
            font + pad * 2.0
        );
        assert_eq!(calc_max_popup_height_from_item_count(0, font, sp, pad), f32::MAX);
        assert_eq!(calc_max_popup_height_from_item_count(-1, font, sp, pad), f32::MAX);

        assert_eq!(
            ComboHeightPreset::Small.calc_max_popup_height(font, sp, pad),
            80.0
        );
        assert_eq!(
            ComboHeightPreset::Regular.calc_max_popup_height(font, sp, pad),
            148.0
        );
        assert_eq!(
            ComboHeightPreset::Large.calc_max_popup_height(font, sp, pad),
            352.0
        );
        assert_eq!(
            ComboHeightPreset::Largest.calc_max_popup_height(font, sp, pad),
            f32::MAX
        );
    }

    #[test]
    fn popup_constraints_respect_presets_and_override() {
        let mut ctx = Context::new();
        ctx.fonts.font_size = 13.0;
        ctx.style.item_spacing = Vec2::new(8.0, 4.0);
        ctx.style.window_padding = Vec2::new(8.0, 8.0);
        let frame_bb = Rect::from_pos_size(Vec2::new(10.0, 20.0), Vec2::new(160.0, 19.0));

        let (min_def, max_def) = calc_combo_popup_constraints(&ctx, frame_bb, ComboFlags::NONE, -1);
        assert_eq!(min_def, Vec2::new(160.0, 0.0));
        assert_eq!(max_def, Vec2::new(f32::MAX, 148.0));

        let (_, max_small) =
            calc_combo_popup_constraints(&ctx, frame_bb, ComboFlags::HEIGHT_SMALL, -1);
        assert_eq!(max_small.y, 80.0);

        let (_, max_large) =
            calc_combo_popup_constraints(&ctx, frame_bb, ComboFlags::HEIGHT_LARGE, -1);
        assert_eq!(max_large.y, 352.0);

        let (_, max_largest) =
            calc_combo_popup_constraints(&ctx, frame_bb, ComboFlags::HEIGHT_LARGEST, -1);
        assert_eq!(max_largest.y, f32::MAX);

        // Explicit override takes precedence over preset.
        let (_, max_override) =
            calc_combo_popup_constraints(&ctx, frame_bb, ComboFlags::HEIGHT_SMALL, 5);
        assert_eq!(max_override.y, (13.0 + 4.0) * 5.0 - 4.0 + 16.0);

        // Zero override yields unbounded height.
        let (_, max_zero) =
            calc_combo_popup_constraints(&ctx, frame_bb, ComboFlags::HEIGHT_SMALL, 0);
        assert_eq!(max_zero.y, f32::MAX);
    }

    #[test]
    fn popup_pos_handles_align_left_and_viewport_clamping() {
        let display = Vec2::new(400.0, 300.0);
        let pad = Vec2::new(10.0, 10.0);
        let frame_normal = Rect::from_pos_size(Vec2::new(50.0, 40.0), Vec2::new(120.0, 20.0));
        assert_eq!(
            calc_combo_popup_pos(frame_normal, 120.0, display, pad, ComboFlags::NONE),
            Vec2::new(50.0, 60.0)
        );

        // Near right edge with normal preview: shift left so right edge fits padding.
        let frame_edge = Rect::from_pos_size(Vec2::new(320.0, 40.0), Vec2::new(120.0, 20.0));
        assert_eq!(
            calc_combo_popup_pos(frame_edge, 120.0, display, pad, ComboFlags::NONE),
            Vec2::new(270.0, 60.0)
        );

        // POPUP_ALIGN_LEFT keeps frame's left edge.
        assert_eq!(
            calc_combo_popup_pos(
                frame_edge,
                120.0,
                display,
                pad,
                ComboFlags::POPUP_ALIGN_LEFT
            ),
            Vec2::new(320.0, 60.0)
        );

        // NO_PREVIEW narrow arrow button near right edge right-aligns popup to button max.x.
        let frame_btn = Rect::from_pos_size(Vec2::new(360.0, 40.0), Vec2::new(20.0, 20.0));
        assert_eq!(
            calc_combo_popup_pos(frame_btn, 100.0, display, pad, ComboFlags::NO_PREVIEW),
            Vec2::new(280.0, 60.0)
        );
    }

    #[test]
    fn layout_helpers_standard_no_arrow_no_preview_and_fit() {
        let pos = Vec2::new(10.0, 20.0);
        let pad = Vec2::new(4.0, 3.0);
        let inner = Vec2::new(4.0, 4.0);
        let frame_h = 19.0;

        // Standard layout.
        let std_l = calc_combo_layout(
            pos,
            150.0,
            frame_h,
            pad,
            inner,
            Vec2::new(40.0, 13.0),
            Vec2::new(30.0, 13.0),
            ComboFlags::NONE,
        );
        assert!(std_l.is_arrow_visible());
        assert!(std_l.is_preview_visible());
        assert_eq!(std_l.frame_bb.width(), 150.0);
        assert_eq!(std_l.value_bb.width(), 150.0 - 19.0);
        assert_eq!(std_l.arrow_bb.width(), 19.0);
        assert_eq!(std_l.total_bb.width(), 150.0 + 4.0 + 30.0);
        assert_eq!(std_l.arrow_rounding_flags(), DrawFlags::ROUND_CORNERS_RIGHT);
        assert_eq!(
            std_l.preview_clip_rect(pad.x).max.x,
            std_l.arrow_bb.min.x - pad.x
        );

        let [p1, p2, p3] = std_l.arrow_triangle(13.0);
        assert!(p3.y > p1.y && p1.y == p2.y);
        assert!(std_l.arrow_bb.contains(p3));

        // NO_ARROW_BUTTON: full frame width for preview, empty arrow rect.
        let no_arrow = calc_combo_layout(
            pos,
            150.0,
            frame_h,
            pad,
            inner,
            Vec2::new(40.0, 13.0),
            Vec2::new(0.0, 13.0),
            ComboFlags::NO_ARROW_BUTTON,
        );
        assert!(!no_arrow.is_arrow_visible());
        assert!(no_arrow.is_preview_visible());
        assert_eq!(no_arrow.arrow_size, 0.0);
        assert_eq!(no_arrow.value_bb, no_arrow.frame_bb);
        assert!(no_arrow.arrow_bb.is_empty());
        assert_eq!(no_arrow.arrow_rounding_flags(), DrawFlags::NONE);
        assert_eq!(no_arrow.total_bb, no_arrow.frame_bb);
        assert_eq!(
            no_arrow.preview_clip_rect(pad.x).max.x,
            no_arrow.frame_bb.max.x - pad.x
        );

        // NO_PREVIEW: square arrow button only.
        let no_prev = calc_combo_layout(
            pos,
            150.0,
            frame_h,
            pad,
            inner,
            Vec2::new(40.0, 13.0),
            Vec2::new(20.0, 13.0),
            ComboFlags::NO_PREVIEW,
        );
        assert!(no_prev.is_arrow_visible());
        assert!(!no_prev.is_preview_visible());
        assert_eq!(no_prev.frame_bb.width(), frame_h);
        assert_eq!(no_prev.arrow_bb, no_prev.frame_bb);
        assert!(no_prev.value_bb.is_empty());
        assert_eq!(no_prev.arrow_rounding_flags(), DrawFlags::ROUND_CORNERS_ALL);

        // WIDTH_FIT_PREVIEW with and without arrow button.
        let fit = calc_combo_layout(
            pos,
            150.0,
            frame_h,
            pad,
            inner,
            Vec2::new(60.0, 13.0),
            Vec2::ZERO,
            ComboFlags::WIDTH_FIT_PREVIEW,
        );
        assert_eq!(fit.frame_bb.width(), 60.0 + pad.x * 2.0 + frame_h);

        let fit_no_arrow = calc_combo_layout(
            pos,
            150.0,
            frame_h,
            pad,
            inner,
            Vec2::new(60.0, 13.0),
            Vec2::ZERO,
            ComboFlags::WIDTH_FIT_PREVIEW | ComboFlags::NO_ARROW_BUTTON,
        );
        assert_eq!(fit_no_arrow.frame_bb.width(), 60.0 + pad.x * 2.0);

        // Tiny item width < arrow_size clamps without inverting rects.
        let tiny = calc_combo_layout(
            pos,
            8.0,
            frame_h,
            pad,
            inner,
            Vec2::ZERO,
            Vec2::ZERO,
            ComboFlags::NONE,
        );
        assert!(!tiny.value_bb.is_inverted());
        assert!(!tiny.arrow_bb.is_inverted());
    }

    #[test]
    #[should_panic(expected = "ComboFlags invalid")]
    fn begin_combo_with_invalid_flags_panics() {
        let mut ctx = Context::new();
        ctx.new_frame();
        ctx.begin("W");
        let _ = begin_combo_with_flags(
            &mut ctx,
            "Bad",
            "Val",
            ComboFlags::NO_ARROW_BUTTON | ComboFlags::NO_PREVIEW,
        );
    }

    #[test]
    fn combo_no_arrow_and_escape_close() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        // Frame 1: closed combo with NO_ARROW_BUTTON + HEIGHT_SMALL.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(360.0, 240.0), Cond::ALWAYS);
        ctx.begin("Host");
        assert!(!begin_combo_with_flags(
            &mut ctx,
            "NoArrow",
            "Alpha",
            ComboFlags::NO_ARROW_BUTTON | ComboFlags::HEIGHT_SMALL
        ));
        let rect = ctx.last_item_data.rect;
        let click_pos = Vec2::new(rect.min.x + 20.0, rect.center().y);
        ctx.end();
        ctx.render();

        // Frame 2: click opens popup.
        ctx.add_mouse_pos_event(click_pos.x, click_pos.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("Host");
        let opened = begin_combo_with_flags(
            &mut ctx,
            "NoArrow",
            "Alpha",
            ComboFlags::NO_ARROW_BUTTON | ComboFlags::HEIGHT_SMALL,
        );
        assert!(opened);
        if opened {
            selectable(&mut ctx, "Alpha", true);
            selectable(&mut ctx, "Beta", false);
            end_combo_with_flags(&mut ctx);
        }
        ctx.end();
        ctx.render();

        // Frame 3: Escape closes popup cleanly.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.add_key_event(Key::Escape, true);
        ctx.new_frame();
        ctx.begin("Host");
        assert!(!begin_combo_with_flags(
            &mut ctx,
            "NoArrow",
            "Alpha",
            ComboFlags::NO_ARROW_BUTTON | ComboFlags::HEIGHT_SMALL
        ));
        ctx.end();
        ctx.render();
    }

    #[test]
    fn combo_slice_selects_duplicate_item_and_handles_edge_cases() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let items = ["Dup", "Dup", "Three"];
        let mut selected = 0usize;
        let mut empty_idx = 5usize;
        let mut opt_sel: Option<usize> = None;

        // Frame 1: measure combo center.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), Cond::ALWAYS);
        ctx.begin("Host");
        assert!(!combo_slice(&mut ctx, "Items", &mut selected, &items));
        let rect = ctx.last_item_data.rect;
        let combo_center = Vec2::new(rect.min.x + 20.0, rect.center().y);
        assert!(!combo_slice(&mut ctx, "Empty", &mut empty_idx, &[]));
        assert!(!combo_slice_opt(&mut ctx, "Opt", &mut opt_sel, &items));
        ctx.end();
        ctx.render();

        // Frame 2: click combo to open popup; record popup row 1 position via begin_combo_with_flags.
        ctx.add_mouse_pos_event(combo_center.x, combo_center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("Host");
        assert!(!combo_slice(&mut ctx, "Items", &mut selected, &items));
        ctx.end();
        ctx.render();

        // Frame 3: release mouse while popup is open so popup rect/items are active for hit testing.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("Host");
        let mut row1_center = Vec2::ZERO;
        let items_id = ctx.get_id_str("Items");
        if begin_combo_with_flags(&mut ctx, "Items", items[selected], ComboFlags::NONE) {
            for (i, &name) in items.iter().enumerate() {
                ctx.push_id_int(i as i32);
                let _ = selectable(&mut ctx, name, i == selected);
                if i == 1 {
                    row1_center = ctx.last_item_data.rect.center();
                }
                ctx.pop_id();
            }
            end_combo_with_flags(&mut ctx);
        }
        assert!(ctx.is_popup_open_id(items_id));
        ctx.end();
        ctx.render();

        // Frame 4: click down on row 1 ("Dup" #2).
        ctx.add_mouse_pos_event(row1_center.x, row1_center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("Host");
        let _ = combo_slice(&mut ctx, "Items", &mut selected, &items);
        ctx.end();
        ctx.render();

        // Frame 5: release click on row 1; selectable fires and selects index 1.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("Host");
        let changed = combo_slice(&mut ctx, "Items", &mut selected, &items);
        ctx.end();
        ctx.render();

        assert!(changed);
        assert_eq!(selected, 1);
        assert!(!ctx.is_popup_open_id(items_id));
    }

    #[test]
    fn begin_combo_preserves_caller_size_constraints() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(360.0, 240.0), Cond::ALWAYS);
        ctx.begin("Host");
        let id = ctx.get_id_str("CustomSize");
        ctx.open_popup_id(id);
        ctx.set_next_window_size_constraints(Vec2::new(123.0, 45.0), Vec2::new(222.0, 99.0));
        let opened = begin_combo_with_flags(
            &mut ctx,
            "CustomSize",
            "Alpha",
            ComboFlags::HEIGHT_LARGE,
        );
        assert!(opened);
        if opened {
            let win_size = ctx.current_window().size_full;
            assert!(win_size.y <= 99.0);
            selectable(&mut ctx, "Alpha", true);
            end_combo_with_flags(&mut ctx);
        }
        ctx.end();
        ctx.render();
    }
}
