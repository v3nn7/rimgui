// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Extended menu helpers ported from Dear ImGui (`imgui_widgets.cpp` / `imgui_internal.h`):
//!
//! - [`MenuItemFlags`]: bitflags controlling menu item selection, popup closing,
//!   column spanning, checkmark/submenu gutters, and shortcut styling.
//! - [`MenuColumns`] & [`MenuItemLayout`]: Dear ImGui-style aligned 4-column
//!   menu row metrics (`icon`, `label`, `shortcut`, `mark`) and right-aligned
//!   shortcut label layout helpers (zero heap allocations).
//! - [`HoverDelayConfig`], [`SubmenuHoverAction`], & [`SubmenuHoverState`]:
//!   sub-menu hover open/switch/close delay timer with a diagonal safe-triangle
//!   corridor check so moving toward an open child menu never accidentally
//!   dismisses it.
//! - [`MainMenuBarGeometry`] & [`begin_main_menu_bar`]: viewport-top main menu
//!   bar geometry helpers, `BeginViewportSideBar` rect calculation, popup
//!   placement with viewport edge flipping, and `begin_main_menu_bar` /
//!   `begin_main_menu_bar_ex` / `end_main_menu_bar`.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::tabs_menus::{begin_menu_bar, end_menu_bar};
use crate::types::{
    ButtonFlags, Col, Cond, Direction, DrawFlags, Id, Rect, StyleVar, Vec2, WindowFlags,
    find_rendered_text_end,
};
use crate::widgets::button_behavior;

/// Default window name used by [`begin_main_menu_bar`] (matches Dear ImGui).
pub const MAIN_MENU_BAR_WINDOW_NAME: &str = "##MainMenuBar";

/// Default minimum width for standalone menu items when no explicit width is set.
pub const DEFAULT_MENU_ITEM_MIN_WIDTH: f32 = 140.0;

// ---------------------------------------------------------------------------
// MenuItemFlags (ImGuiMenuItemFlags_ / ImGuiSelectableFlags_ subset)
// ---------------------------------------------------------------------------

define_flags! {
    /// Behavior and layout flags for extended menu items (`ImGuiMenuItemFlags_`).
    ///
    /// Combines the menu-relevant flags from Dear ImGui's `ImGuiSelectableFlags_`
    /// with layout markers for checkmarks, submenu indicators, and shortcut text.
    pub struct MenuItemFlags(u32) {
        const NONE = 0;
        /// Do not auto-close the enclosing popup when this item is activated
        /// (`ImGuiSelectableFlags_NoAutoClosePopups`).
        const DONT_CLOSE_POPUPS = 1 << 0;
        /// Span across all table columns when emitted inside a table
        /// (`ImGuiSelectableFlags_SpanAllColumns`).
        const SPAN_ALL_COLUMNS = 1 << 1;
        /// Trigger activation on double-click (`ImGuiSelectableFlags_AllowDoubleClick`).
        const ALLOW_DOUBLE_CLICK = 1 << 2;
        /// Render disabled and block interaction (`ImGuiSelectableFlags_Disabled`).
        const DISABLED = 1 << 3;
        /// Allow overlapping widgets to capture hover (`ImGuiSelectableFlags_AllowOverlap`).
        const ALLOW_OVERLAP = 1 << 4;
        /// Select when focused via keyboard navigation (`ImGuiSelectableFlags_SelectOnNav`).
        const SELECT_ON_NAV = 1 << 5;
        /// Activate on mouse button release instead of click-release
        /// (`ImGuiSelectableFlags_SelectOnRelease`).
        const SELECT_ON_RELEASE = 1 << 6;
        /// Do not hold `active_id` across frames when pressed
        /// (`ImGuiButtonFlags_NoHoldingActiveId`).
        const NO_HOLDING_ACTIVE_ID = 1 << 7;
        /// Omit half-spacing vertical padding around the row
        /// (`ImGuiSelectableFlags_NoPadWithHalfSpacing`).
        const NO_PAD_WITH_HALF_SPACING = 1 << 8;
        /// Reserve trailing space for a toggleable checkmark gutter.
        const CHECKABLE = 1 << 9;
        /// Reserve trailing space for a submenu arrow indicator.
        const SUB_MENU = 1 << 10;
        /// Draw shortcut text with `Col::Text` instead of `Col::TextDisabled`.
        const HIGHLIGHT_SHORTCUT = 1 << 11;
    }
}

impl MenuItemFlags {
    /// Returns `true` if activating an item with these flags should close the
    /// enclosing popup menu.
    #[inline]
    pub const fn closes_popup(self) -> bool {
        !self.contains(Self::DONT_CLOSE_POPUPS) && !self.contains(Self::SUB_MENU)
    }

    /// Maps menu item flags to the equivalent [`ButtonFlags`] for
    /// [`button_behavior`].
    #[inline]
    pub const fn to_button_flags(self) -> ButtonFlags {
        let mut bits = ButtonFlags::NONE.bits();
        if self.contains(Self::ALLOW_DOUBLE_CLICK) {
            bits |= ButtonFlags::PRESSED_ON_DOUBLE_CLICK.bits();
        } else if self.contains(Self::SELECT_ON_RELEASE) {
            bits |= ButtonFlags::PRESSED_ON_RELEASE.bits();
        } else {
            bits |= ButtonFlags::PRESSED_ON_CLICK_RELEASE.bits();
        }
        if self.contains(Self::ALLOW_OVERLAP) {
            bits |= ButtonFlags::ALLOW_OVERLAP.bits();
        }
        if self.contains(Self::NO_HOLDING_ACTIVE_ID) {
            bits |= ButtonFlags::NO_HOLDING_ACTIVE_ID.bits();
        }
        ButtonFlags::from_bits_retain(bits)
    }

    /// Returns `true` if the trailing mark gutter (checkmark or submenu arrow)
    /// should be reserved.
    #[inline]
    pub const fn has_mark_column(self) -> bool {
        self.contains(Self::CHECKABLE) || self.contains(Self::SUB_MENU)
    }
}

// ---------------------------------------------------------------------------
// MenuColumns (ImGuiMenuColumns) - aligned 4-column menu layout
// ---------------------------------------------------------------------------

/// Tracks column widths across items in a menu window so icons, labels,
/// shortcuts, and checkmarks/submenu arrows align cleanly across frames
/// (`ImGuiMenuColumns`).
///
/// Uses fixed-size arrays only — zero heap allocations.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MenuColumns {
    pub total_width: u32,
    pub next_total_width: u32,
    pub spacing: u16,
    pub offset_icon: u16,
    pub offset_label: u16,
    pub offset_shortcut: u16,
    pub offset_mark: u16,
    /// Per-column maximum widths seen during the current frame:
    /// `[icon, label, shortcut, mark]`.
    pub widths: [u16; 4],
}

impl MenuColumns {
    #[inline]
    pub const fn new() -> Self {
        Self {
            total_width: 0,
            next_total_width: 0,
            spacing: 0,
            offset_icon: 0,
            offset_label: 0,
            offset_shortcut: 0,
            offset_mark: 0,
            widths: [0; 4],
        }
    }

    /// Advances column measurements for a new frame (`ImGuiMenuColumns::Update`).
    ///
    /// Pass `window_reappearing = true` on the first frame a popup opens so
    /// column widths snap immediately instead of lagging by one frame.
    pub fn update(&mut self, spacing: f32, window_reappearing: bool) {
        if window_reappearing {
            self.widths = [0; 4];
        }
        let clamped_spacing = spacing.max(0.0).floor().min(u16::MAX as f32) as u16;
        self.spacing = clamped_spacing;
        self.calc_next_total_width(true);
        self.widths = [0; 4];
        self.total_width = self.next_total_width;
        self.next_total_width = 0;
    }

    /// Declares a single menu row's column widths and returns the row's
    /// minimum required total width (`ImGuiMenuColumns::DeclColumns`).
    pub fn decl_columns(&mut self, w_icon: f32, w_label: f32, w_shortcut: f32, w_mark: f32) -> f32 {
        let w = [
            clamp_to_u16(w_icon),
            clamp_to_u16(w_label),
            clamp_to_u16(w_shortcut),
            clamp_to_u16(w_mark),
        ];
        self.widths[0] = self.widths[0].max(w[0]);
        self.widths[1] = self.widths[1].max(w[1]);
        self.widths[2] = self.widths[2].max(w[2]);
        self.widths[3] = self.widths[3].max(w[3]);
        self.calc_next_total_width(false);
        self.next_total_width as f32
    }

    /// Recomputes `next_total_width` (and optionally column offsets), adding
    /// `spacing` only between non-zero columns (`ImGuiMenuColumns::CalcNextTotalWidth`).
    pub fn calc_next_total_width(&mut self, update_offsets: bool) {
        let mut offset = 0u32;
        let mut want_spacing = false;
        let mut offsets = [0u16; 4];

        for i in 0..4 {
            let w = self.widths[i] as u32;
            if want_spacing && w > 0 {
                offset = offset.saturating_add(self.spacing as u32);
            }
            if update_offsets {
                offsets[i] = offset.min(u16::MAX as u32) as u16;
            }
            offset = offset.saturating_add(w);
            if w > 0 {
                want_spacing = true;
            }
        }

        if update_offsets {
            self.offset_icon = offsets[0];
            self.offset_label = offsets[1];
            self.offset_shortcut = offsets[2];
            self.offset_mark = offsets[3];
        }
        self.next_total_width = offset;
    }

    /// Returns the total width reserved across all columns for the current frame.
    #[inline]
    pub const fn total_width_f32(&self) -> f32 {
        self.total_width as f32
    }
}

#[inline]
fn clamp_to_u16(v: f32) -> u16 {
    if !v.is_finite() || v <= 0.0 {
        0
    } else {
        v.ceil().min(u16::MAX as f32) as u16
    }
}

// ---------------------------------------------------------------------------
// Right-aligned shortcut label layout helpers
// ---------------------------------------------------------------------------

/// Computed screen-space geometry for a single menu item row.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MenuItemLayout {
    /// Full clickable bounding box of the menu row.
    pub row_rect: Rect,
    /// Top-left position for an optional leading icon.
    pub icon_pos: Vec2,
    /// Top-left position for the visible item label.
    pub label_pos: Vec2,
    /// Top-left position for the right-aligned shortcut string.
    pub shortcut_pos: Vec2,
    /// Center position for the trailing checkmark or submenu arrow.
    pub mark_center: Vec2,
    /// `true` when the row is too narrow for the label, spacing, and shortcut
    /// to fit without overlapping.
    pub shortcut_clipped: bool,
    /// Minimum row width required to display all non-empty columns without clipping.
    pub min_content_width: f32,
    /// Minimum row height including vertical padding.
    pub min_content_height: f32,
}

/// Computes the minimum size required for a menu item row with optional icon,
/// label, right-aligned shortcut, and trailing mark column.
pub fn calc_menu_item_min_size(
    label_size: Vec2,
    shortcut_size: Vec2,
    mark_width: f32,
    icon_width: f32,
    spacing_x: f32,
    frame_padding: Vec2,
) -> Vec2 {
    let sp = spacing_x.max(0.0);
    let mut w = 0.0_f32;
    let mut want_sp = false;

    for col_w in [icon_width, label_size.x, shortcut_size.x, mark_width] {
        let cw = col_w.max(0.0);
        if cw > 0.0 {
            if want_sp {
                w += sp;
            }
            w += cw;
            want_sp = true;
        }
    }

    let content_h = label_size.y.max(shortcut_size.y);
    Vec2::new(
        (w + frame_padding.x * 2.0).ceil(),
        (content_h + frame_padding.y * 2.0).ceil(),
    )
}

/// Computes screen-space positions for a single menu item row with a
/// right-aligned shortcut label.
///
/// Mirrors Dear ImGui's `MenuItemEx` horizontal packing:
/// `[pad_x] [icon] [label]  <flex gap>  [shortcut] [mark] [pad_x]`.
///
/// If the row is narrower than the minimum required width, `shortcut_clipped`
/// is set to `true` and `shortcut_pos.x` is clamped to `label_end_x + spacing_x`
/// so callers can clip or omit the shortcut cleanly.
#[allow(clippy::too_many_arguments)]
pub fn calc_menu_item_layout(
    pos: Vec2,
    row_width: f32,
    row_height: f32,
    label_size: Vec2,
    shortcut_size: Vec2,
    mark_width: f32,
    icon_width: f32,
    spacing_x: f32,
    padding_x: f32,
) -> MenuItemLayout {
    let pad_x = padding_x.max(0.0).floor();
    let sp = spacing_x.max(0.0).floor();
    let icon_w = icon_width.max(0.0);
    let mark_w = mark_width.max(0.0);
    let label_w = label_size.x.max(0.0);
    let shortcut_w = shortcut_size.x.max(0.0);

    let min_size = calc_menu_item_min_size(
        label_size,
        shortcut_size,
        mark_w,
        icon_w,
        sp,
        Vec2::new(pad_x, 0.0),
    );
    let eff_w = row_width.max(0.0);
    let eff_h = row_height.max(label_size.y.max(shortcut_size.y));
    let row_rect = Rect::from_pos_size(pos, Vec2::new(eff_w, eff_h));

    let label_y = (pos.y + (eff_h - label_size.y) * 0.5).floor();
    let shortcut_y = (pos.y + (eff_h - shortcut_size.y) * 0.5).floor();
    let center_y = pos.y + eff_h * 0.5;

    let icon_pos = Vec2::new(pos.x + pad_x, label_y);
    let label_x = if icon_w > 0.0 {
        icon_pos.x + icon_w + sp
    } else {
        icon_pos.x
    };
    let label_pos = Vec2::new(label_x, label_y);
    let label_end_x = label_x + label_w;

    let mark_center_x = row_rect.max.x - pad_x - mark_w * 0.5;
    let mark_center = Vec2::new(mark_center_x, center_y);

    // Reserve space for the trailing mark column plus inter-column spacing if present.
    let mark_reserve = if mark_w > 0.0 { mark_w + sp } else { 0.0 };
    let right_edge = row_rect.max.x - pad_x - mark_reserve;
    let desired_shortcut_x = right_edge - shortcut_w;
    let min_shortcut_x = label_end_x + sp;

    let (shortcut_x, shortcut_clipped) = if shortcut_w <= 0.0 {
        (right_edge, false)
    } else if desired_shortcut_x < min_shortcut_x {
        (min_shortcut_x, true)
    } else {
        (desired_shortcut_x.floor(), false)
    };

    MenuItemLayout {
        row_rect,
        icon_pos,
        label_pos,
        shortcut_pos: Vec2::new(shortcut_x, shortcut_y),
        mark_center,
        shortcut_clipped,
        min_content_width: min_size.x,
        min_content_height: eff_h,
    }
}

/// Computes menu item layout aligned to a shared [`MenuColumns`] table
/// (`ImGui::MenuItemEx` with column alignment enabled).
#[allow(clippy::too_many_arguments)]
pub fn calc_menu_item_layout_ex(
    pos: Vec2,
    row_width: f32,
    row_height: f32,
    label_size: Vec2,
    shortcut_size: Vec2,
    columns: &MenuColumns,
    padding_x: f32,
    flags: MenuItemFlags,
) -> MenuItemLayout {
    let pad_x = padding_x.max(0.0).floor();
    let eff_w = row_width.max(columns.total_width_f32() + pad_x * 2.0);
    let eff_h = row_height.max(label_size.y.max(shortcut_size.y));
    let row_rect = Rect::from_pos_size(pos, Vec2::new(eff_w, eff_h));

    let label_y = (pos.y + (eff_h - label_size.y) * 0.5).floor();
    let shortcut_y = (pos.y + (eff_h - shortcut_size.y) * 0.5).floor();
    let center_y = pos.y + eff_h * 0.5;

    let base_x = pos.x + pad_x;
    let icon_pos = Vec2::new(base_x + columns.offset_icon as f32, label_y);
    let label_pos = Vec2::new(base_x + columns.offset_label as f32, label_y);
    let label_end_x = label_pos.x + label_size.x.max(0.0);

    let mark_w = columns.widths[3] as f32;
    let mark_center_x = if flags.has_mark_column() && mark_w > 0.0 {
        base_x + columns.offset_mark as f32 + mark_w * 0.5
    } else if flags.has_mark_column() {
        row_rect.max.x - pad_x - eff_h * 0.25
    } else {
        row_rect.max.x - pad_x
    };

    // Right-align shortcut within the shortcut column (or flush against mark/edge).
    let shortcut_w = shortcut_size.x.max(0.0);
    let right_limit = if columns.offset_mark > 0 && columns.widths[3] > 0 {
        base_x + columns.offset_mark as f32 - columns.spacing as f32
    } else if flags.has_mark_column() {
        (row_rect.max.x - pad_x - eff_h * 0.5 - columns.spacing as f32).max(label_end_x)
    } else {
        row_rect.max.x - pad_x
    };

    let desired_shortcut_x = right_limit - shortcut_w;
    let min_shortcut_x = label_end_x + columns.spacing as f32;
    let (shortcut_x, shortcut_clipped) = if shortcut_w <= 0.0 {
        (right_limit, false)
    } else if desired_shortcut_x < min_shortcut_x {
        (min_shortcut_x, true)
    } else {
        (desired_shortcut_x.floor(), false)
    };

    let min_w = (columns.total_width_f32() + pad_x * 2.0).max(
        calc_menu_item_min_size(
            label_size,
            shortcut_size,
            if flags.has_mark_column() {
                eff_h * 0.5
            } else {
                0.0
            },
            columns.widths[0] as f32,
            columns.spacing as f32,
            Vec2::new(pad_x, 0.0),
        )
        .x,
    );

    MenuItemLayout {
        row_rect,
        icon_pos,
        label_pos,
        shortcut_pos: Vec2::new(shortcut_x, shortcut_y),
        mark_center: Vec2::new(mark_center_x, center_y),
        shortcut_clipped,
        min_content_width: min_w,
        min_content_height: eff_h,
    }
}

/// Computes the 3 vertices of a right-pointing submenu triangle indicator
/// matching Dear ImGui's `RenderArrow(..., ImGuiDir_Right)`.
#[inline]
pub fn calc_submenu_arrow_triangle(center: Vec2, font_size: f32) -> [Vec2; 3] {
    let r = (font_size * 0.25).max(2.5);
    [
        Vec2::new(center.x - r * 0.6, center.y - r),
        Vec2::new(center.x + r * 0.8, center.y),
        Vec2::new(center.x - r * 0.6, center.y + r),
    ]
}

/// Computes the 3 polyline vertices of a checkmark glyph centered at `center`
/// (matching Dear ImGui's `RenderCheckMark`).
#[inline]
pub fn calc_checkmark_polyline(center: Vec2, font_size: f32) -> [Vec2; 3] {
    let s = (font_size * 0.35).max(3.5);
    [
        Vec2::new(center.x - s * 0.75, center.y + s * 0.05),
        Vec2::new(center.x - s * 0.15, center.y + s * 0.65),
        Vec2::new(center.x + s * 0.85, center.y - s * 0.60),
    ]
}

/// Renders a menu item with an optional right-aligned shortcut label and
/// [`MenuItemFlags`] (`ImGui::MenuItemEx`).
///
/// Returns `true` when activated. Automatically closes the current popup unless
/// [`MenuItemFlags::DONT_CLOSE_POPUPS`] or [`MenuItemFlags::SUB_MENU`] is set.
pub fn menu_item_ex(
    ctx: &mut Context,
    label: &str,
    shortcut: Option<&str>,
    selected: bool,
    enabled: bool,
    flags: MenuItemFlags,
) -> bool {
    let visible = find_rendered_text_end(label);
    let shortcut_str = shortcut.unwrap_or("");
    let is_disabled = !enabled || flags.contains(MenuItemFlags::DISABLED);

    let (id, pos, avail_w, dl_idx) = {
        let win = ctx.current_window();
        if win.skip_items {
            return false;
        }
        (
            win.get_id_str(label),
            win.dc.cursor_pos,
            (win.work_rect.max.x - win.dc.cursor_pos.x).max(0.0),
            win.draw_list_idx,
        )
    };

    let fp = ctx.style.frame_padding;
    let spacing_x = ctx.style.item_spacing.x;
    let font_size = ctx.fonts.font_size;
    let label_sz = ctx.fonts.calc_text_size(visible);
    let shortcut_sz = if shortcut_str.is_empty() {
        Vec2::ZERO
    } else {
        ctx.fonts.calc_text_size(shortcut_str)
    };
    let mark_w = if flags.has_mark_column() || selected {
        (font_size * 0.85).ceil()
    } else {
        0.0
    };
    let min_sz = calc_menu_item_min_size(label_sz, shortcut_sz, mark_w, 0.0, spacing_x, fp);
    let row_h = if flags.contains(MenuItemFlags::NO_PAD_WITH_HALF_SPACING) {
        font_size.max(min_sz.y)
    } else {
        ctx.get_frame_height().max(min_sz.y)
    };
    let row_w = avail_w.max(min_sz.x).max(DEFAULT_MENU_ITEM_MIN_WIDTH);
    let layout = calc_menu_item_layout(
        pos,
        row_w,
        row_h,
        label_sz,
        shortcut_sz,
        mark_w,
        0.0,
        spacing_x,
        fp.x,
    );

    ctx.item_size(layout.row_rect.size(), fp.y);
    if !ctx.item_add(layout.row_rect, id) {
        return false;
    }

    if is_disabled {
        ctx.begin_disabled(true);
    }
    let (pressed, hovered, held) =
        button_behavior(ctx, layout.row_rect, id, flags.to_button_flags());
    if is_disabled {
        ctx.end_disabled();
    }

    if hovered || held || selected {
        let bg_col = ctx.get_color_u32(if held && hovered {
            Col::HeaderActive
        } else if hovered {
            Col::HeaderHovered
        } else {
            Col::Header
        });
        ctx.draw_lists[dl_idx].add_rect_filled(layout.row_rect.min, layout.row_rect.max, bg_col);
    }

    let text_col = ctx.get_color_u32(if is_disabled {
        Col::TextDisabled
    } else {
        Col::Text
    });
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, layout.label_pos, text_col, visible);

    if !shortcut_str.is_empty() && !layout.shortcut_clipped {
        let sc_col = ctx.get_color_u32(if !is_disabled && flags.contains(MenuItemFlags::HIGHLIGHT_SHORTCUT) {
            Col::Text
        } else {
            Col::TextDisabled
        });
        ctx.draw_lists[dl_idx].add_text_with_atlas(
            &ctx.fonts,
            layout.shortcut_pos,
            sc_col,
            shortcut_str,
        );
    }

    if flags.contains(MenuItemFlags::SUB_MENU) {
        let tri = calc_submenu_arrow_triangle(layout.mark_center, font_size);
        ctx.draw_lists[dl_idx].add_triangle_filled(tri[0], tri[1], tri[2], text_col);
    } else if selected {
        let check_col = ctx.get_color_u32(if is_disabled {
            Col::TextDisabled
        } else {
            Col::CheckMark
        });
        let pts = calc_checkmark_polyline(layout.mark_center, font_size);
        ctx.draw_lists[dl_idx].add_polyline(&pts, check_col, DrawFlags::NONE, 1.5);
    }

    if pressed && !is_disabled && flags.closes_popup() {
        ctx.close_current_popup();
    }
    pressed && !is_disabled
}

/// Convenience wrapper matching Dear ImGui's
/// `ImGui::MenuItem(label, shortcut, selected, enabled)`.
#[inline]
pub fn menu_item_shortcut(
    ctx: &mut Context,
    label: &str,
    shortcut: Option<&str>,
    selected: bool,
    enabled: bool,
) -> bool {
    menu_item_ex(ctx, label, shortcut, selected, enabled, MenuItemFlags::NONE)
}

// ---------------------------------------------------------------------------
// Sub-menu hover delay timer & safe-triangle corridor
// ---------------------------------------------------------------------------

/// Tuning parameters for sub-menu hover open/switch/close timing
/// (matching Dear ImGui's `BeginMenuEx` hover timer constants).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HoverDelayConfig {
    /// Seconds to wait before opening a submenu on hover when no sibling is open.
    pub open_delay: f32,
    /// Seconds to wait before switching from one open sibling submenu to another.
    pub switch_delay: f32,
    /// Seconds to keep an open submenu alive after the cursor leaves it for a
    /// non-submenu area.
    pub close_delay: f32,
    /// Enable the diagonal safe-triangle check so moving diagonally from a
    /// parent menu item into its open submenu does not trigger a switch.
    pub safe_triangle_enabled: bool,
    /// When `true`, hovering a sibling submenu while another is already open
    /// opens immediately (subject to `safe_triangle_enabled`).
    pub instant_open_when_sibling_open: bool,
}

impl Default for HoverDelayConfig {
    #[inline]
    fn default() -> Self {
        Self {
            open_delay: 0.25,
            switch_delay: 0.30,
            close_delay: 0.30,
            safe_triangle_enabled: true,
            instant_open_when_sibling_open: false,
        }
    }
}

/// Action emitted by [`SubmenuHoverState::update`] each frame.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SubmenuHoverAction {
    /// No state transition required this frame.
    None,
    /// Open the identified submenu immediately.
    Open(Id),
    /// Close the identified currently-open submenu.
    Close(Id),
    /// Stay open because the cursor is inside the safe triangle corridor.
    KeepOpen,
}

/// Stateful per-menu-level timer managing delayed submenu opening, switching,
/// closing, and diagonal safe-triangle protection.
///
/// Pure `Copy` value type — zero heap allocations.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SubmenuHoverState {
    /// Currently hovered submenu candidate ID (`Id::INVALID` if none).
    pub hovered_menu_id: Id,
    /// Currently open submenu ID (`Id::INVALID` if none).
    pub open_menu_id: Id,
    /// Accumulated hover time on `hovered_menu_id`, in seconds.
    pub hover_timer: f32,
    /// Accumulated time spent outside both the open submenu item and its popup.
    pub close_timer: f32,
    /// Screen-space bounding rect of the currently open submenu popup window.
    pub open_menu_rect: Rect,
    /// Last recorded valid mouse position for safe-triangle evaluation.
    pub last_mouse_pos: Vec2,
    /// `true` once `last_mouse_pos` holds a valid sample.
    pub has_last_mouse_pos: bool,
}

impl SubmenuHoverState {
    #[inline]
    pub const fn new() -> Self {
        Self {
            hovered_menu_id: Id::INVALID,
            open_menu_id: Id::INVALID,
            hover_timer: 0.0,
            close_timer: 0.0,
            open_menu_rect: Rect::ZERO,
            last_mouse_pos: Vec2::ZERO,
            has_last_mouse_pos: false,
        }
    }

    /// Resets all timers and IDs (e.g., when the parent menu closes).
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Updates the screen rect of the currently open submenu popup so the
    /// safe-triangle test uses fresh geometry.
    #[inline]
    pub fn set_open_menu_rect(&mut self, rect: Rect) {
        self.open_menu_rect = rect;
    }

    /// Advances the hover delay state machine by `dt` seconds.
    ///
    /// - `hovered_id`: the submenu item currently hovered this frame, or
    ///   `Id::INVALID` if the cursor is not over any submenu trigger.
    /// - `clicked_id`: a submenu item clicked this frame (`Id::INVALID` if none);
    ///   clicking bypasses all hover delays and toggles/opens immediately.
    /// - `pointer_in_open_popup`: `true` when the mouse is inside the currently
    ///   open submenu popup (keeps it open and resets `close_timer`).
    pub fn update(
        &mut self,
        dt: f32,
        hovered_id: Id,
        clicked_id: Id,
        pointer_in_open_popup: bool,
        mouse_pos: Vec2,
        config: &HoverDelayConfig,
    ) -> SubmenuHoverAction {
        let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let prev_mouse = self.last_mouse_pos;
        let had_prev_mouse = self.has_last_mouse_pos;
        self.last_mouse_pos = mouse_pos;
        self.has_last_mouse_pos = true;

        // Explicit click toggles/opens immediately without waiting for timers.
        if clicked_id.is_valid() {
            self.hover_timer = 0.0;
            self.close_timer = 0.0;
            self.hovered_menu_id = clicked_id;
            if self.open_menu_id == clicked_id {
                let closed = clicked_id;
                self.open_menu_id = Id::INVALID;
                self.open_menu_rect = Rect::ZERO;
                return SubmenuHoverAction::Close(closed);
            }
            self.open_menu_id = clicked_id;
            return SubmenuHoverAction::Open(clicked_id);
        }

        // Cursor is inside the open child popup itself.
        if pointer_in_open_popup && self.open_menu_id.is_valid() {
            self.hover_timer = 0.0;
            self.close_timer = 0.0;
            self.hovered_menu_id = Id::INVALID;
            return SubmenuHoverAction::KeepOpen;
        }

        // Hovering the trigger of the already-open submenu.
        if hovered_id.is_valid() && hovered_id == self.open_menu_id {
            self.hovered_menu_id = hovered_id;
            self.hover_timer = 0.0;
            self.close_timer = 0.0;
            return SubmenuHoverAction::KeepOpen;
        }

        // Moving diagonally toward the open child popup preserves it during transition.
        if config.safe_triangle_enabled
            && had_prev_mouse
            && self.open_menu_id.is_valid()
            && !self.open_menu_rect.is_empty()
            && is_moving_toward_submenu(mouse_pos, prev_mouse, self.open_menu_rect)
        {
            self.close_timer = 0.0;
            self.hover_timer = 0.0;
            return SubmenuHoverAction::KeepOpen;
        }

        // Hovering a different submenu trigger.
        if hovered_id.is_valid() {
            if self.hovered_menu_id != hovered_id {
                self.hovered_menu_id = hovered_id;
                self.hover_timer = safe_dt;
            } else {
                self.hover_timer += safe_dt;
            }
            self.close_timer = 0.0;

            let sibling_open = self.open_menu_id.is_valid() && self.open_menu_id != hovered_id;
            let delay = if sibling_open {
                if config.instant_open_when_sibling_open {
                    0.0
                } else {
                    config.switch_delay.max(0.0)
                }
            } else {
                config.open_delay.max(0.0)
            };

            if self.hover_timer >= delay {
                self.hover_timer = 0.0;
                self.open_menu_id = hovered_id;
                return SubmenuHoverAction::Open(hovered_id);
            }
            return SubmenuHoverAction::None;
        }

        // Cursor is not over any submenu trigger or popup.
        self.hovered_menu_id = Id::INVALID;
        self.hover_timer = 0.0;

        if self.open_menu_id.is_valid() {
            self.close_timer += safe_dt;
            if self.close_timer >= config.close_delay.max(0.0) {
                let closed = self.open_menu_id;
                self.open_menu_id = Id::INVALID;
                self.open_menu_rect = Rect::ZERO;
                self.close_timer = 0.0;
                return SubmenuHoverAction::Close(closed);
            }
        } else {
            self.close_timer = 0.0;
        }

        SubmenuHoverAction::None
    }

    /// Context-aware convenience wrapper pulling `delta_time` and `mouse_pos`
    /// directly from `ctx.io`.
    #[inline]
    pub fn update_with_ctx(
        &mut self,
        ctx: &Context,
        hovered_id: Id,
        clicked_id: Id,
        pointer_in_open_popup: bool,
        config: &HoverDelayConfig,
    ) -> SubmenuHoverAction {
        let mouse_pos = if ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) {
            ctx.io.mouse_pos
        } else {
            self.last_mouse_pos
        };
        self.update(
            ctx.io.delta_time,
            hovered_id,
            clicked_id,
            pointer_in_open_popup,
            mouse_pos,
            config,
        )
    }
}

/// Returns `true` if `mouse_pos` lies inside the safe triangle formed by
/// `prev_mouse_pos` and the near vertical edge of `submenu_rect` and moves
/// closer horizontally toward `submenu_rect`.
///
/// Handles both right-opening and left-flipped submenus cleanly and safely
/// rejects degenerate triangles or stationary pointers.
pub fn is_moving_toward_submenu(mouse_pos: Vec2, prev_mouse_pos: Vec2, submenu_rect: Rect) -> bool {
    if submenu_rect.is_empty() {
        return false;
    }
    let dx = mouse_pos.x - prev_mouse_pos.x;
    if dx.abs() < 1e-4 {
        return false;
    }

    // Determine whether submenu opens to the right or is flipped to the left.
    let (near_x, moving_toward) = if prev_mouse_pos.x < submenu_rect.min.x {
        (submenu_rect.min.x, dx > 0.0)
    } else if prev_mouse_pos.x > submenu_rect.max.x {
        (submenu_rect.max.x, dx < 0.0)
    } else {
        return false;
    };

    if !moving_toward {
        return false;
    }

    let edge_top = Vec2::new(near_x, submenu_rect.min.y);
    let edge_bot = Vec2::new(near_x, submenu_rect.max.y);
    point_in_triangle(mouse_pos, prev_mouse_pos, edge_top, edge_bot)
}

/// Exact half-plane sign test for point-in-triangle inclusion (inclusive of edges).
#[inline]
fn point_in_triangle(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let cross = |p1: Vec2, p2: Vec2, p3: Vec2| -> f32 {
        (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y)
    };
    let d1 = cross(p, a, b);
    let d2 = cross(p, b, c);
    let d3 = cross(p, c, a);

    // Reject zero-area degenerate triangles.
    let area2 = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
    if area2.abs() < 1e-6 {
        return false;
    }

    let has_neg = (d1 < 0.0) || (d2 < 0.0) || (d3 < 0.0);
    let has_pos = (d1 > 0.0) || (d2 > 0.0) || (d3 > 0.0);
    !(has_neg && has_pos)
}

// ---------------------------------------------------------------------------
// BeginMainMenuBar geometry helpers (BeginViewportSideBar / BeginMainMenuBar)
// ---------------------------------------------------------------------------

/// Computed geometry for a viewport-top main menu bar (`ImGui::BeginMainMenuBar`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MainMenuBarGeometry {
    /// Full-width rectangle occupied by the main menu bar strip.
    pub bar_rect: Rect,
    /// Padded inner rectangle where menu bar items are laid out.
    pub content_rect: Rect,
    /// Remaining viewport rectangle below the main menu bar (`WorkPos`/`WorkSize`).
    pub work_area_rect: Rect,
    /// Height of the main menu bar strip (`font_size + frame_padding.y * 2`).
    pub height: f32,
    /// Y-coordinate of the bottom separator border line.
    pub border_y: f32,
}

/// Returns the standard Dear ImGui `WindowFlags` used for `##MainMenuBar`.
#[inline]
pub const fn main_menu_bar_window_flags() -> WindowFlags {
    WindowFlags::from_bits_retain(
        WindowFlags::NO_TITLE_BAR.bits()
            | WindowFlags::NO_RESIZE.bits()
            | WindowFlags::NO_MOVE.bits()
            | WindowFlags::NO_SCROLLBAR.bits()
            | WindowFlags::NO_SAVED_SETTINGS.bits()
            | WindowFlags::MENU_BAR.bits()
            | WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS.bits()
            | WindowFlags::NO_NAV_FOCUS.bits(),
    )
}

/// Computes a viewport-edge sidebar rect and the remaining work area rect
/// (1:1 Dear ImGui `BeginViewportSideBar`).
///
/// `thickness` is clamped to `[0.0, axis_extent]`. Returns `(bar_rect, work_rect)`.
pub fn calc_viewport_side_bar_rect(
    viewport_rect: Rect,
    dir: Direction,
    thickness: f32,
) -> (Rect, Rect) {
    let vp_w = viewport_rect.width().max(0.0);
    let vp_h = viewport_rect.height().max(0.0);
    let safe_t = if thickness.is_finite() {
        thickness.max(0.0)
    } else {
        0.0
    };

    match dir {
        Direction::Up => {
            let h = safe_t.min(vp_h).floor();
            let bar = Rect::from_pos_size(viewport_rect.min, Vec2::new(vp_w, h));
            let work = Rect::from_coords(
                viewport_rect.min.x,
                viewport_rect.min.y + h,
                viewport_rect.max.x,
                viewport_rect.max.y,
            );
            (bar, work)
        }
        Direction::Down => {
            let h = safe_t.min(vp_h).floor();
            let bar = Rect::from_pos_size(
                Vec2::new(viewport_rect.min.x, viewport_rect.max.y - h),
                Vec2::new(vp_w, h),
            );
            let work = Rect::from_coords(
                viewport_rect.min.x,
                viewport_rect.min.y,
                viewport_rect.max.x,
                viewport_rect.max.y - h,
            );
            (bar, work)
        }
        Direction::Left => {
            let w = safe_t.min(vp_w).floor();
            let bar = Rect::from_pos_size(viewport_rect.min, Vec2::new(w, vp_h));
            let work = Rect::from_coords(
                viewport_rect.min.x + w,
                viewport_rect.min.y,
                viewport_rect.max.x,
                viewport_rect.max.y,
            );
            (bar, work)
        }
        Direction::Right => {
            let w = safe_t.min(vp_w).floor();
            let bar = Rect::from_pos_size(
                Vec2::new(viewport_rect.max.x - w, viewport_rect.min.y),
                Vec2::new(w, vp_h),
            );
            let work = Rect::from_coords(
                viewport_rect.min.x,
                viewport_rect.min.y,
                viewport_rect.max.x - w,
                viewport_rect.max.y,
            );
            (bar, work)
        }
        Direction::None => (Rect::ZERO, viewport_rect),
    }
}

/// Computes the exact bar rectangle for `BeginMainMenuBar` along the top edge
/// of a viewport.
#[inline]
pub fn calc_main_menu_bar_rect(
    viewport_pos: Vec2,
    viewport_size: Vec2,
    font_size: f32,
    frame_padding: Vec2,
) -> Rect {
    let height = (font_size.max(0.0) + frame_padding.y.max(0.0) * 2.0).floor();
    let vp_rect = Rect::from_pos_size(viewport_pos, viewport_size.max(Vec2::ZERO));
    calc_viewport_side_bar_rect(vp_rect, Direction::Up, height).0
}

/// Computes full [`MainMenuBarGeometry`] (bar rect, padded content rect,
/// remaining work area rect, height, and bottom border line coordinate).
pub fn calc_main_menu_bar_geometry(
    viewport_pos: Vec2,
    viewport_size: Vec2,
    font_size: f32,
    frame_padding: Vec2,
    window_border_size: f32,
) -> MainMenuBarGeometry {
    let height = (font_size.max(0.0) + frame_padding.y.max(0.0) * 2.0).floor();
    let vp_rect = Rect::from_pos_size(viewport_pos, viewport_size.max(Vec2::ZERO));
    let (bar_rect, work_area_rect) = calc_viewport_side_bar_rect(vp_rect, Direction::Up, height);
    let pad_x = frame_padding.x.max(0.0).floor().min(bar_rect.width() * 0.5);
    let content_rect = Rect::from_coords(
        bar_rect.min.x + pad_x,
        bar_rect.min.y,
        (bar_rect.max.x - pad_x).max(bar_rect.min.x + pad_x),
        bar_rect.max.y,
    );
    let border_y = bar_rect.max.y - window_border_size.max(0.0) * 0.5;
    MainMenuBarGeometry {
        bar_rect,
        content_rect,
        work_area_rect,
        height: bar_rect.height(),
        border_y,
    }
}

/// Computes [`MainMenuBarGeometry`] from the active `Context`'s display size,
/// font size, and style parameters.
#[inline]
pub fn calc_main_menu_bar_geometry_for_ctx(ctx: &Context) -> MainMenuBarGeometry {
    calc_main_menu_bar_geometry(
        Vec2::ZERO,
        ctx.io.display_size,
        ctx.fonts.font_size,
        ctx.style.frame_padding,
        ctx.style.window_border_size,
    )
}

/// Positions a dropdown menu or cascading submenu popup relative to its anchor
/// item rect, flipping horizontally or vertically if it would exceed
/// `viewport_rect` (matches Dear ImGui's `FindBestWindowPosForPopupEx`).
pub fn calc_menu_popup_rect(
    anchor_rect: Rect,
    popup_size: Vec2,
    viewport_rect: Rect,
    is_submenu: bool,
) -> Rect {
    let pw = popup_size.x.max(0.0);
    let ph = popup_size.y.max(0.0);

    let mut x = if is_submenu {
        anchor_rect.max.x
    } else {
        anchor_rect.min.x
    };
    let mut y = if is_submenu {
        anchor_rect.min.y
    } else {
        anchor_rect.max.y
    };

    // Flip horizontally if overflowing the right viewport edge.
    if x + pw > viewport_rect.max.x {
        if is_submenu {
            let left_x = anchor_rect.min.x - pw;
            x = if left_x >= viewport_rect.min.x {
                left_x
            } else {
                (viewport_rect.max.x - pw).max(viewport_rect.min.x)
            };
        } else {
            x = (viewport_rect.max.x - pw).max(viewport_rect.min.x);
        }
    }
    if x < viewport_rect.min.x {
        x = viewport_rect.min.x;
    }

    // Flip vertically if overflowing the bottom viewport edge.
    if y + ph > viewport_rect.max.y {
        if is_submenu {
            y = (viewport_rect.max.y - ph).max(viewport_rect.min.y);
        } else {
            let above_y = anchor_rect.min.y - ph;
            y = if above_y >= viewport_rect.min.y {
                above_y
            } else {
                (viewport_rect.max.y - ph).max(viewport_rect.min.y)
            };
        }
    }
    if y < viewport_rect.min.y {
        y = viewport_rect.min.y;
    }

    Rect::from_pos_size(Vec2::new(x, y).floor(), Vec2::new(pw, ph))
}

/// Begins a fullscreen viewport-top main menu bar (`ImGui::BeginMainMenuBar`).
///
/// Always pair a `true` return value with [`end_main_menu_bar`].
#[inline]
pub fn begin_main_menu_bar(ctx: &mut Context) -> bool {
    begin_main_menu_bar_ex(ctx, 0.0)
}

/// Begins a fullscreen viewport-top main menu bar with an optional explicit
/// height override (`height_override <= 0.0` uses the default frame height).
///
/// Always pair a `true` return value with [`end_main_menu_bar`].
pub fn begin_main_menu_bar_ex(ctx: &mut Context, height_override: f32) -> bool {
    let mut geom = calc_main_menu_bar_geometry_for_ctx(ctx);
    if height_override > 0.0 {
        let vp_rect = Rect::from_pos_size(Vec2::ZERO, ctx.io.display_size.max(Vec2::ZERO));
        let (bar_rect, work_area_rect) =
            calc_viewport_side_bar_rect(vp_rect, Direction::Up, height_override);
        geom.bar_rect = bar_rect;
        geom.work_area_rect = work_area_rect;
        geom.height = bar_rect.height();
        geom.border_y = bar_rect.max.y - ctx.style.window_border_size.max(0.0) * 0.5;
    }

    if geom.bar_rect.is_empty() {
        return false;
    }

    let fp = ctx.style.frame_padding;
    ctx.set_next_window_pos(geom.bar_rect.min, Cond::ALWAYS);
    ctx.set_next_window_size(geom.bar_rect.size(), Cond::ALWAYS);

    // Override WindowMinSize to ZERO so a short menu bar (e.g. 19px) is not
    // inflated to Style::window_min_size (default 32px) inside begin_ex.
    ctx.push_style_var_vec2(StyleVar::WindowPadding, fp);
    ctx.push_style_var_float(StyleVar::WindowRounding, 0.0);
    ctx.push_style_var_float(StyleVar::WindowBorderSize, 0.0);
    ctx.push_style_var_vec2(StyleVar::WindowMinSize, Vec2::ZERO);

    let win_open = ctx.begin_ex(MAIN_MENU_BAR_WINDOW_NAME, None, main_menu_bar_window_flags());

    // Pop style vars immediately after begin_ex (1:1 Dear ImGui pattern), so
    // the stack stays balanced regardless of begin_menu_bar outcome.
    ctx.pop_style_var(4);

    if !win_open {
        ctx.end();
        return false;
    }

    // Apply explicit height override to the window's menu bar rect before begin_menu_bar.
    if height_override > 0.0 {
        ctx.current_window_mut().menu_bar_height = geom.height;
    }

    if !begin_menu_bar(ctx) {
        ctx.end();
        return false;
    }

    let border_size = ctx.style.window_border_size;
    if border_size > 0.0 {
        let dl_idx = ctx.current_window().draw_list_idx;
        let border_col = ctx.get_color_u32(Col::Border);
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(geom.bar_rect.min.x, geom.border_y),
            Vec2::new(geom.bar_rect.max.x, geom.border_y),
            border_col,
            border_size,
        );
    }

    true
}

/// Ends a main menu bar opened with [`begin_main_menu_bar`] or
/// [`begin_main_menu_bar_ex`] (`ImGui::EndMainMenuBar`).
#[inline]
pub fn end_main_menu_bar(ctx: &mut Context) {
    end_menu_bar(ctx);
    ctx.end();
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tabs_menus::begin_menu;
    use crate::types::MouseButton;

    #[test]
    fn menu_item_flags_mapping_and_popup_close() {
        assert!(MenuItemFlags::NONE.closes_popup());
        assert!(!MenuItemFlags::DONT_CLOSE_POPUPS.closes_popup());
        assert!(!MenuItemFlags::SUB_MENU.closes_popup());
        assert!(!MenuItemFlags::NONE.has_mark_column());
        assert!(MenuItemFlags::CHECKABLE.has_mark_column());
        assert!(MenuItemFlags::SUB_MENU.has_mark_column());

        let dbl = MenuItemFlags::ALLOW_DOUBLE_CLICK | MenuItemFlags::ALLOW_OVERLAP;
        let bf = dbl.to_button_flags();
        assert!(bf.contains(ButtonFlags::PRESSED_ON_DOUBLE_CLICK));
        assert!(bf.contains(ButtonFlags::ALLOW_OVERLAP));

        let rel = MenuItemFlags::SELECT_ON_RELEASE | MenuItemFlags::NO_HOLDING_ACTIVE_ID;
        let bf_rel = rel.to_button_flags();
        assert!(bf_rel.contains(ButtonFlags::PRESSED_ON_RELEASE));
        assert!(bf_rel.contains(ButtonFlags::NO_HOLDING_ACTIVE_ID));

        assert!(
            MenuItemFlags::NONE
                .to_button_flags()
                .contains(ButtonFlags::PRESSED_ON_CLICK_RELEASE)
        );
    }

    #[test]
    fn menu_columns_aligns_non_empty_columns_only() {
        let mut cols = MenuColumns::new();
        cols.update(8.0, true);
        assert_eq!(cols.total_width, 0);

        // Icon is 0 -> no leading spacing between icon and label.
        let min_w = cols.decl_columns(0.0, 50.0, 40.0, 12.0);
        // 50 + 8 + 40 + 8 + 12 = 118
        assert_eq!(min_w, 118.0);

        cols.decl_columns(16.0, 60.0, 0.0, 12.0);
        cols.update(8.0, false);
        // Max widths: [16, 60, 40, 12] + 3 * 8 = 152
        assert_eq!(cols.total_width, 152);
        assert_eq!(cols.offset_icon, 0);
        assert_eq!(cols.offset_label, 24);
        assert_eq!(cols.offset_shortcut, 92);
        assert_eq!(cols.offset_mark, 140);

        // Reappearing resets widths so stale entries don't inflate the menu.
        cols.update(8.0, true);
        assert_eq!(cols.total_width, 0);
    }

    #[test]
    fn right_aligned_shortcut_layout_and_clipping() {
        let layout = calc_menu_item_layout(
            Vec2::new(10.0, 20.0),
            200.0,
            20.0,
            Vec2::new(40.0, 13.0),
            Vec2::new(36.0, 13.0),
            12.0,
            0.0,
            8.0,
            4.0,
        );
        assert!(!layout.shortcut_clipped);
        assert_eq!(layout.label_pos.x, 14.0);
        // right edge = 210 - 4 - (12 + 8) = 186; shortcut x = 186 - 36 = 150
        assert_eq!(layout.shortcut_pos.x, 150.0);
        assert_eq!(layout.mark_center.x, 200.0);

        // Narrow row triggers shortcut_clipped and clamps shortcut after label + spacing.
        let narrow = calc_menu_item_layout(
            Vec2::ZERO,
            80.0,
            20.0,
            Vec2::new(50.0, 13.0),
            Vec2::new(40.0, 13.0),
            12.0,
            0.0,
            8.0,
            4.0,
        );
        assert!(narrow.shortcut_clipped);
        assert_eq!(narrow.shortcut_pos.x, 4.0 + 50.0 + 8.0);
    }

    #[test]
    fn submenu_hover_delay_and_safe_triangle() {
        let mut state = SubmenuHoverState::new();
        let cfg = HoverDelayConfig {
            open_delay: 0.20,
            switch_delay: 0.30,
            close_delay: 0.25,
            safe_triangle_enabled: true,
            instant_open_when_sibling_open: false,
        };
        let menu_a = Id(1);
        let menu_b = Id(2);

        // Hover menu A before open_delay elapses -> stays closed.
        assert_eq!(
            state.update(0.10, menu_a, Id::INVALID, false, Vec2::new(10.0, 10.0), &cfg),
            SubmenuHoverAction::None
        );
        // Advance past open_delay -> opens menu A.
        assert_eq!(
            state.update(0.15, menu_a, Id::INVALID, false, Vec2::new(10.0, 10.0), &cfg),
            SubmenuHoverAction::Open(menu_a)
        );
        state.set_open_menu_rect(Rect::from_coords(100.0, 0.0, 220.0, 120.0));

        // Moving diagonally toward open menu A hits safe triangle -> KeepOpen.
        assert_eq!(
            state.update(0.10, menu_b, Id::INVALID, false, Vec2::new(50.0, 25.0), &cfg),
            SubmenuHoverAction::KeepOpen
        );

        // Moving away from popup toward menu B starts switch_delay timer.
        assert_eq!(
            state.update(0.10, menu_b, Id::INVALID, false, Vec2::new(40.0, 40.0), &cfg),
            SubmenuHoverAction::None
        );
        assert_eq!(
            state.update(0.15, menu_b, Id::INVALID, false, Vec2::new(40.0, 40.0), &cfg),
            SubmenuHoverAction::None
        );
        assert_eq!(
            state.update(0.20, menu_b, Id::INVALID, false, Vec2::new(40.0, 40.0), &cfg),
            SubmenuHoverAction::Open(menu_b)
        );

        // Leave all triggers -> closes after close_delay.
        assert_eq!(
            state.update(0.10, Id::INVALID, Id::INVALID, false, Vec2::new(0.0, 200.0), &cfg),
            SubmenuHoverAction::None
        );
        assert_eq!(
            state.update(0.20, Id::INVALID, Id::INVALID, false, Vec2::new(0.0, 200.0), &cfg),
            SubmenuHoverAction::Close(menu_b)
        );

        // Immediate click bypasses delays.
        assert_eq!(
            state.update(0.01, menu_a, menu_a, false, Vec2::new(10.0, 10.0), &cfg),
            SubmenuHoverAction::Open(menu_a)
        );
    }

    #[test]
    fn moving_toward_submenu_handles_flipped_and_degenerate_cases() {
        let right_popup = Rect::from_coords(100.0, 20.0, 200.0, 140.0);
        assert!(is_moving_toward_submenu(
            Vec2::new(60.0, 60.0),
            Vec2::new(20.0, 40.0),
            right_popup
        ));
        assert!(!is_moving_toward_submenu(
            Vec2::new(10.0, 40.0),
            Vec2::new(20.0, 40.0),
            right_popup
        ));

        let left_popup = Rect::from_coords(0.0, 20.0, 100.0, 140.0);
        assert!(is_moving_toward_submenu(
            Vec2::new(130.0, 70.0),
            Vec2::new(160.0, 40.0),
            left_popup
        ));

        assert!(!is_moving_toward_submenu(
            Vec2::new(10.0, 10.0),
            Vec2::new(0.0, 0.0),
            Rect::ZERO
        ));
    }

    #[test]
    fn main_menu_bar_and_sidebar_geometry_helpers() {
        let vp = Rect::from_coords(0.0, 0.0, 1280.0, 720.0);
        let (top_bar, top_work) = calc_viewport_side_bar_rect(vp, Direction::Up, 20.0);
        assert_eq!(top_bar, Rect::from_coords(0.0, 0.0, 1280.0, 20.0));
        assert_eq!(top_work, Rect::from_coords(0.0, 20.0, 1280.0, 720.0));

        let (bot_bar, bot_work) = calc_viewport_side_bar_rect(vp, Direction::Down, 24.0);
        assert_eq!(bot_bar, Rect::from_coords(0.0, 696.0, 1280.0, 720.0));
        assert_eq!(bot_work, Rect::from_coords(0.0, 0.0, 1280.0, 696.0));

        let (left_bar, left_work) = calc_viewport_side_bar_rect(vp, Direction::Left, 48.0);
        assert_eq!(left_bar, Rect::from_coords(0.0, 0.0, 48.0, 720.0));
        assert_eq!(left_work, Rect::from_coords(48.0, 0.0, 1280.0, 720.0));

        let (right_bar, right_work) = calc_viewport_side_bar_rect(vp, Direction::Right, 2000.0);
        assert_eq!(right_bar, vp);
        assert!(right_work.is_empty());

        let geom = calc_main_menu_bar_geometry(
            Vec2::ZERO,
            Vec2::new(800.0, 600.0),
            13.0,
            Vec2::new(4.0, 3.0),
            1.0,
        );
        assert_eq!(geom.height, 19.0);
        assert_eq!(geom.bar_rect, Rect::from_coords(0.0, 0.0, 800.0, 19.0));
        assert_eq!(geom.work_area_rect, Rect::from_coords(0.0, 19.0, 800.0, 600.0));
        assert_eq!(geom.border_y, 18.5);
    }

    #[test]
    fn menu_popup_rect_flips_at_viewport_edges() {
        let vp = Rect::from_coords(0.0, 0.0, 400.0, 300.0);
        let anchor = Rect::from_coords(340.0, 260.0, 390.0, 280.0);

        // Dropdown menu clamps x and flips above anchor.
        let drop = calc_menu_popup_rect(anchor, Vec2::new(120.0, 100.0), vp, false);
        assert_eq!(drop.min, Vec2::new(280.0, 160.0));

        // Submenu flips to left of anchor and clamps bottom edge.
        let sub = calc_menu_popup_rect(anchor, Vec2::new(120.0, 100.0), vp, true);
        assert_eq!(sub.min, Vec2::new(220.0, 200.0));
    }

    #[test]
    fn begin_main_menu_bar_uses_exact_height_and_balances_stacks() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let expected_h = ctx.get_frame_height().floor();

        ctx.new_frame();
        assert!(begin_main_menu_bar(&mut ctx));
        assert_eq!(ctx.current_window().size_full.y, expected_h);
        assert_eq!(ctx.current_window().size_full.x, 800.0);
        let _ = begin_menu(&mut ctx, "File");
        end_main_menu_bar(&mut ctx);
        let dd = ctx.render();
        assert!(dd.valid);
        assert!(ctx.style_var_stack.is_empty());
        assert!(ctx.menu_bar_stack.is_empty());
    }

    #[test]
    fn menu_item_ex_emits_shortcut_and_closes_popup_on_click() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        // Two warmup frames so ALWAYS_AUTO_RESIZE popup updates outer_rect_clipped
        // before hover hit-testing runs in new_frame().
        let mut item_bb = Rect::ZERO;
        for frame in 0..2 {
            ctx.new_frame();
            if frame == 0 {
                ctx.open_popup("TestMenu");
            }
            ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::ALWAYS);
            assert!(ctx.begin_popup("TestMenu"));
            let _ = menu_item_shortcut(&mut ctx, "Save", Some("Ctrl+S"), true, true);
            item_bb = ctx.last_item_data.rect;
            ctx.end_popup();
            ctx.render();
        }

        // Frame 3: press mouse button over menu item.
        let click_pos = item_bb.center();
        ctx.add_mouse_pos_event(click_pos.x, click_pos.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        assert!(ctx.begin_popup("TestMenu"));
        let _ = menu_item_shortcut(&mut ctx, "Save", Some("Ctrl+S"), true, true);
        ctx.end_popup();
        ctx.render();

        // Frame 4: release mouse button -> triggers true and closes popup.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        assert!(ctx.begin_popup("TestMenu"));
        let activated = menu_item_shortcut(&mut ctx, "Save", Some("Ctrl+S"), true, true);
        ctx.end_popup();
        ctx.render();
        assert!(activated);
        assert!(ctx.open_popup_stack.is_empty());
    }
}
