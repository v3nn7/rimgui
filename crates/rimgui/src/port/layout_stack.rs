// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 port of layout stacks, balance diagnostics, sizing queries,
//! horizontal wrapping, and group bounding-box propagation.
//!
//! Covers:
//! - [`StackSizes`] / [`StackKind`] / [`StackMismatch`] / [`StackBalanceReport`]
//!   (`ImGuiStackSizes::SetToContextState`, `CompareWithContextState`, `SetToCurrentState`)
//! - [`ItemWidthStack`] and multi-item width helpers
//!   (`PushItemWidth`, `PopItemWidth`, `PushMultiItemsWidths`, `CalcItemWidth`)
//! - [`TextWrapPosStack`] and wrap width calculation
//!   (`PushTextWrapPos`, `PopTextWrapPos`, `CalcWrapWidthForPos`)
//! - [`IndentStack`] and window/group-safe indent helpers
//!   (`Indent`, `Unindent`)
//! - [`GroupStackExt`], [`GroupEndResult`], and [`update_group_bounds`]
//!   (`BeginGroup`, `EndGroup`, group cursor/status/bounds propagation)
//! - [`SameLineParams`], [`SameLineWrapResult`], [`solve_same_line_pos`],
//!   [`same_line_wrap`], [`solve_same_line_wrap`], and [`layout_wrapped_row`]
//! - [`calc_item_size`], [`calc_item_size_ctx`], [`calc_item_size_exact`]
//!   (`ImGui::CalcItemSize`)
//! - [`get_content_region_max`], [`get_content_region_max_abs`],
//!   [`get_window_content_region_min`], [`get_window_content_region_max`],
//!   [`get_window_content_region_width`], and [`get_content_region_avail`]
//!
//! Pure safe Rust (Edition 2024), zero external dependencies, zero `unsafe`,
//! zero `static mut`, zero `Rc<RefCell<_>>`.

use core::fmt::{self, Write};

use crate::context::Context;
use crate::internal::{GroupData, Window};
use crate::types::{Id, ItemStatusFlags, LayoutType, Rect, StackFmt, Vec2};

// ---------------------------------------------------------------------------
// Constants matching Dear ImGui
// ---------------------------------------------------------------------------

/// Sentinel width/height passed to [`calc_item_size`] to request filling the
/// exact remaining content region without subtracting an offset (equivalent to
/// Dear ImGui's `-FLT_MIN`).
pub const FILL_REMAINING: f32 = -f32::MIN_POSITIVE;

/// Default sentinel in [`crate::internal::WindowTempData::text_wrap_pos`] indicating that text
/// wrapping is disabled (`imgui.cpp` uses `-1.0f`).
pub const TEXT_WRAP_DISABLED: f32 = -1.0;

/// Special value in [`push_text_wrap_pos`] indicating that text should wrap at
/// the right edge of the current content region (`imgui.cpp` uses `0.0f`).
pub const TEXT_WRAP_AT_WINDOW_END: f32 = 0.0;

/// Minimum clamped dimension produced by [`calc_item_size`] for negative
/// sizes (`ImMax(4.0f, ...)` in `imgui.cpp`).
pub const CALC_ITEM_SIZE_MIN_NEGATIVE: f32 = 4.0;

/// Minimum clamped width produced by [`calc_item_width`] for negative widths
/// (`ImMax(1.0f, ...)` in `imgui.cpp`).
pub const CALC_ITEM_WIDTH_MIN: f32 = 1.0;

// ---------------------------------------------------------------------------
// StackSizes (ImGuiStackSizes) - zero-alloc balance diagnostics
// ---------------------------------------------------------------------------

/// Identifies an individual stack tracked by [`StackSizes`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum StackKind {
    Id = 0,
    Color,
    StyleVar,
    ItemFlags,
    Group,
    BeginPopup,
    ItemWidth,
    TextWrapPos,
    Table,
    TabBar,
    MenuBar,
    Window,
    Font,
    Disabled,
    FocusScope,
}

impl StackKind {
    /// Total number of stack categories tracked by [`StackSizes`].
    pub const COUNT: usize = Self::FocusScope as usize + 1;

    /// All variants in canonical declaration order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Id,
        Self::Color,
        Self::StyleVar,
        Self::ItemFlags,
        Self::Group,
        Self::BeginPopup,
        Self::ItemWidth,
        Self::TextWrapPos,
        Self::Table,
        Self::TabBar,
        Self::MenuBar,
        Self::Window,
        Self::Font,
        Self::Disabled,
        Self::FocusScope,
    ];

    /// Human-readable stack name matching Dear ImGui diagnostics.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Id => "IDStack",
            Self::Color => "ColorStack",
            Self::StyleVar => "StyleVarStack",
            Self::ItemFlags => "ItemFlagsStack",
            Self::Group => "GroupStack",
            Self::BeginPopup => "BeginPopupStack",
            Self::ItemWidth => "ItemWidthStack",
            Self::TextWrapPos => "TextWrapPosStack",
            Self::Table => "TableStack",
            Self::TabBar => "TabBarStack",
            Self::MenuBar => "MenuBarStack",
            Self::Window => "WindowStack",
            Self::Font => "FontStack",
            Self::Disabled => "DisabledStack",
            Self::FocusScope => "FocusScopeStack",
        }
    }

    /// Corresponding push/begin API call name for diagnostic messages.
    #[inline]
    pub const fn push_fn_name(self) -> &'static str {
        match self {
            Self::Id => "PushID",
            Self::Color => "PushStyleColor",
            Self::StyleVar => "PushStyleVar",
            Self::ItemFlags => "PushItemFlag",
            Self::Group => "BeginGroup",
            Self::BeginPopup => "BeginPopup",
            Self::ItemWidth => "PushItemWidth",
            Self::TextWrapPos => "PushTextWrapPos",
            Self::Table => "BeginTable",
            Self::TabBar => "BeginTabBar",
            Self::MenuBar => "BeginMenuBar",
            Self::Window => "Begin",
            Self::Font => "PushFont",
            Self::Disabled => "BeginDisabled",
            Self::FocusScope => "PushFocusScope",
        }
    }

    /// Corresponding pop/end API call name for diagnostic messages.
    #[inline]
    pub const fn pop_fn_name(self) -> &'static str {
        match self {
            Self::Id => "PopID",
            Self::Color => "PopStyleColor",
            Self::StyleVar => "PopStyleVar",
            Self::ItemFlags => "PopItemFlag",
            Self::Group => "EndGroup",
            Self::BeginPopup => "EndPopup",
            Self::ItemWidth => "PopItemWidth",
            Self::TextWrapPos => "PopTextWrapPos",
            Self::Table => "EndTable",
            Self::TabBar => "EndTabBar",
            Self::MenuBar => "EndMenuBar",
            Self::Window => "End",
            Self::Font => "PopFont",
            Self::Disabled => "EndDisabled",
            Self::FocusScope => "PopFocusScope",
        }
    }
}

/// Describes a single imbalanced stack detected by
/// [`StackSizes::compare_with`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StackMismatch {
    pub kind: StackKind,
    pub expected: usize,
    pub actual: usize,
    /// Signed difference `actual as isize - expected as isize`.
    /// Positive means too many pushes (missing pop); negative means too many pops.
    pub delta: isize,
}

impl StackMismatch {
    /// Returns `true` when `delta > 0` (missing pop/end call).
    #[inline]
    pub const fn is_missing_pop(self) -> bool {
        self.delta > 0
    }

    /// Returns `true` when `delta < 0` (extra pop/end call).
    #[inline]
    pub const fn is_extra_pop(self) -> bool {
        self.delta < 0
    }

    /// Formats a concise diagnostic message into a zero-alloc [`StackFmt`].
    pub fn format_message<const N: usize>(&self, out: &mut StackFmt<N>) -> fmt::Result {
        if self.delta > 0 {
            write!(
                out,
                "{}: expected {}, got {} (+{}, missing {}())",
                self.kind.name(),
                self.expected,
                self.actual,
                self.delta,
                self.kind.pop_fn_name(),
            )
        } else {
            write!(
                out,
                "{}: expected {}, got {} ({}, extra {}())",
                self.kind.name(),
                self.expected,
                self.actual,
                self.delta,
                self.kind.pop_fn_name(),
            )
        }
    }
}

impl fmt::Display for StackMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.delta > 0 {
            write!(
                f,
                "{}: expected {}, got {} (+{}, missing {}())",
                self.kind.name(),
                self.expected,
                self.actual,
                self.delta,
                self.kind.pop_fn_name(),
            )
        } else {
            write!(
                f,
                "{}: expected {}, got {} ({}, extra {}())",
                self.kind.name(),
                self.expected,
                self.actual,
                self.delta,
                self.kind.pop_fn_name(),
            )
        }
    }
}

/// Zero-allocation report returned by [`StackSizes::compare_with`] and
/// [`StackSizes::compare_with_context_state`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StackBalanceReport {
    mismatches: [StackMismatch; StackKind::COUNT],
    len: usize,
}

impl Default for StackBalanceReport {
    #[inline]
    fn default() -> Self {
        Self::balanced()
    }
}

impl StackBalanceReport {
    /// Constructs an empty (balanced) report.
    #[inline]
    pub const fn balanced() -> Self {
        const DUMMY: StackMismatch = StackMismatch {
            kind: StackKind::Id,
            expected: 0,
            actual: 0,
            delta: 0,
        };
        Self {
            mismatches: [DUMMY; StackKind::COUNT],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, mismatch: StackMismatch) {
        if self.len < StackKind::COUNT {
            self.mismatches[self.len] = mismatch;
            self.len += 1;
        }
    }

    /// Returns `true` when every tracked stack matched its snapshot depth.
    #[inline]
    pub const fn is_balanced(&self) -> bool {
        self.len == 0
    }

    /// Number of imbalanced stacks recorded in this report.
    #[inline]
    pub const fn mismatch_count(&self) -> usize {
        self.len
    }

    /// Slice of recorded mismatches.
    #[inline]
    pub fn as_slice(&self) -> &[StackMismatch] {
        &self.mismatches[..self.len]
    }

    /// Iterator over recorded mismatches.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, StackMismatch> {
        self.as_slice().iter()
    }

    /// Finds the mismatch for a specific [`StackKind`], if any.
    #[inline]
    pub fn find(&self, kind: StackKind) -> Option<StackMismatch> {
        self.as_slice().iter().copied().find(|m| m.kind == kind)
    }

    /// Formats a multi-line summary into a fixed-capacity [`StackFmt`] buffer
    /// with zero heap allocations.
    pub fn format_summary<const N: usize>(&self, out: &mut StackFmt<N>) -> fmt::Result {
        if self.is_balanced() {
            return write!(out, "All stacks balanced.");
        }
        for (i, m) in self.iter().enumerate() {
            if i > 0 {
                out.write_str("\n")?;
            }
            m.format_message(out)?;
        }
        Ok(())
    }
}

impl fmt::Display for StackBalanceReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_balanced() {
            return f.write_str("All stacks balanced.");
        }
        for (i, m) in self.iter().enumerate() {
            if i > 0 {
                f.write_str("\n")?;
            }
            write!(f, "{m}")?;
        }
        Ok(())
    }
}

/// Snapshot of push/pop stack depths matching Dear ImGui's `ImGuiStackSizes`.
///
/// Typical usage:
/// ```ignore
/// let mut sizes = StackSizes::from_context(ctx);
/// // ... user UI scope ...
/// let report = sizes.compare_with_context_state(ctx);
/// assert!(report.is_balanced(), "{report}");
/// ```
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct StackSizes {
    pub size_of_id_stack: usize,
    pub size_of_color_stack: usize,
    pub size_of_style_var_stack: usize,
    pub size_of_item_flags_stack: usize,
    pub size_of_group_stack: usize,
    pub size_of_begin_popup_stack: usize,
    pub size_of_item_width_stack: usize,
    pub size_of_text_wrap_pos_stack: usize,
    pub size_of_current_table_stack: usize,
    pub size_of_current_tab_bar_stack: usize,
    pub size_of_menu_bar_stack: usize,
    pub size_of_window_stack: usize,
    /// Optional external font stack depth (matches `ImGuiStackSizes::SizeOfFontStack`).
    pub size_of_font_stack: usize,
    /// Optional external disabled stack depth (`Context::disabled_stack_size` is private).
    pub size_of_disabled_stack: usize,
    /// Optional external focus scope stack depth (e.g. from `port::focus_scope`).
    pub size_of_focus_scope_stack: usize,
}

impl StackSizes {
    /// Creates a zero-initialized snapshot.
    #[inline]
    pub const fn new() -> Self {
        Self {
            size_of_id_stack: 0,
            size_of_color_stack: 0,
            size_of_style_var_stack: 0,
            size_of_item_flags_stack: 0,
            size_of_group_stack: 0,
            size_of_begin_popup_stack: 0,
            size_of_item_width_stack: 0,
            size_of_text_wrap_pos_stack: 0,
            size_of_current_table_stack: 0,
            size_of_current_tab_bar_stack: 0,
            size_of_menu_bar_stack: 0,
            size_of_window_stack: 0,
            size_of_font_stack: 0,
            size_of_disabled_stack: 0,
            size_of_focus_scope_stack: 0,
        }
    }

    /// Captures a snapshot from `ctx` immediately.
    #[inline]
    pub fn from_context(ctx: &Context) -> Self {
        let mut s = Self::new();
        s.set_to_context_state(ctx);
        s
    }

    /// Records all accessible stack depths from `ctx` and its current window
    /// (`ImGuiStackSizes::SetToContextState`).
    ///
    /// If called outside an active window, per-window stack sizes (`IDStack`,
    /// `ItemWidthStack`, `TextWrapPosStack`) are recorded as `0`.
    pub fn set_to_context_state(&mut self, ctx: &Context) {
        if ctx.current_window_idx.is_valid() {
            let win = ctx.current_window();
            self.size_of_id_stack = win.id_stack.len();
            self.size_of_item_width_stack = win.dc.item_width_stack.len();
            self.size_of_text_wrap_pos_stack = win.dc.text_wrap_pos_stack.len();
        } else {
            self.size_of_id_stack = 0;
            self.size_of_item_width_stack = 0;
            self.size_of_text_wrap_pos_stack = 0;
        }
        self.size_of_color_stack = ctx.color_stack.len();
        self.size_of_style_var_stack = ctx.style_var_stack.len();
        self.size_of_item_flags_stack = ctx.item_flags_stack.len();
        self.size_of_group_stack = ctx.group_stack.len();
        self.size_of_begin_popup_stack = ctx.begin_popup_stack.len();
        self.size_of_current_table_stack = ctx.current_table_stack.len();
        self.size_of_current_tab_bar_stack = ctx.current_tab_bar_stack.len();
        self.size_of_menu_bar_stack = ctx.menu_bar_stack.len();
        self.size_of_window_stack = ctx.current_window_stack.len();
    }

    /// Alias matching Dear ImGui's `ImGuiStackSizes::SetToCurrentState`.
    #[inline]
    pub fn set_to_current_state(&mut self, ctx: &Context) {
        self.set_to_context_state(ctx);
    }

    /// Attaches external stack depths that live outside `Context`'s public fields.
    #[inline]
    pub const fn with_external_stacks(
        mut self,
        font_stack: usize,
        disabled_stack: usize,
        focus_scope_stack: usize,
    ) -> Self {
        self.size_of_font_stack = font_stack;
        self.size_of_disabled_stack = disabled_stack;
        self.size_of_focus_scope_stack = focus_scope_stack;
        self
    }

    /// Returns the stored depth for `kind`.
    #[inline]
    pub const fn get(&self, kind: StackKind) -> usize {
        match kind {
            StackKind::Id => self.size_of_id_stack,
            StackKind::Color => self.size_of_color_stack,
            StackKind::StyleVar => self.size_of_style_var_stack,
            StackKind::ItemFlags => self.size_of_item_flags_stack,
            StackKind::Group => self.size_of_group_stack,
            StackKind::BeginPopup => self.size_of_begin_popup_stack,
            StackKind::ItemWidth => self.size_of_item_width_stack,
            StackKind::TextWrapPos => self.size_of_text_wrap_pos_stack,
            StackKind::Table => self.size_of_current_table_stack,
            StackKind::TabBar => self.size_of_current_tab_bar_stack,
            StackKind::MenuBar => self.size_of_menu_bar_stack,
            StackKind::Window => self.size_of_window_stack,
            StackKind::Font => self.size_of_font_stack,
            StackKind::Disabled => self.size_of_disabled_stack,
            StackKind::FocusScope => self.size_of_focus_scope_stack,
        }
    }

    /// Compares this snapshot against another snapshot and returns a zero-alloc
    /// [`StackBalanceReport`] detailing every mismatch (`delta = actual - expected`).
    pub fn compare_with(&self, current: &Self) -> StackBalanceReport {
        let mut report = StackBalanceReport::balanced();
        for kind in StackKind::ALL {
            let expected = self.get(kind);
            let actual = current.get(kind);
            if expected != actual {
                report.push(StackMismatch {
                    kind,
                    expected,
                    actual,
                    delta: actual as isize - expected as isize,
                });
            }
        }
        report
    }

    /// Compares this snapshot against `ctx`'s current state
    /// (`ImGuiStackSizes::CompareWithContextState`).
    #[inline]
    pub fn compare_with_context_state(&self, ctx: &Context) -> StackBalanceReport {
        let current = Self::from_context(ctx).with_external_stacks(
            self.size_of_font_stack,
            self.size_of_disabled_stack,
            self.size_of_focus_scope_stack,
        );
        self.compare_with(&current)
    }

    /// Compares this snapshot against `ctx` plus externally tracked stacks.
    #[inline]
    pub fn compare_with_context_and_external(
        &self,
        ctx: &Context,
        font_stack: usize,
        disabled_stack: usize,
        focus_scope_stack: usize,
    ) -> StackBalanceReport {
        let current = Self::from_context(ctx).with_external_stacks(
            font_stack,
            disabled_stack,
            focus_scope_stack,
        );
        self.compare_with(&current)
    }

    /// Alias matching Dear ImGui's `ImGuiStackSizes::CompareWithCurrentState`.
    #[inline]
    pub fn compare_with_current_state(&self, ctx: &Context) -> StackBalanceReport {
        self.compare_with_context_state(ctx)
    }

    /// Convenience predicate returning `true` if all stacks in `ctx` match.
    #[inline]
    pub fn is_balanced_with(&self, ctx: &Context) -> bool {
        self.compare_with_context_state(ctx).is_balanced()
    }
}

// ---------------------------------------------------------------------------
// Content region queries (GetContentRegionMax, GetWindowContentRegionMin/Max)
// ---------------------------------------------------------------------------

/// Returns the right/bottom boundary of the window's usable content region in
/// absolute screen space (`work_rect.min + content_region_rect.max`).
///
/// In RimGui, `window.content_region_rect` is stored relative to
/// `window.work_rect.min`, initialized to `[0, work_rect.size()]`. Thus this
/// equals `window.work_rect.max` by default.
#[inline]
pub fn get_content_region_max_abs_window(win: &Window) -> Vec2 {
    win.work_rect.min + win.content_region_rect.max
}

/// Returns the content region max boundary in window-local coordinates relative
/// to `work_rect.min - scroll` (`ImGui::GetContentRegionMax`).
///
/// Preserves the fundamental Dear ImGui identity:
/// `get_content_region_max(ctx) - ctx.get_cursor_pos() == get_content_region_avail(ctx)`.
#[inline]
pub fn get_content_region_max_window(win: &Window) -> Vec2 {
    win.content_region_rect.max + win.scroll
}

/// Returns the content region max boundary for the current window
/// (`ImGui::GetContentRegionMax`), or [`Vec2::ZERO`] outside a window.
#[inline]
pub fn get_content_region_max(ctx: &Context) -> Vec2 {
    if !ctx.current_window_idx.is_valid() {
        return Vec2::ZERO;
    }
    get_content_region_max_window(ctx.current_window())
}

/// Returns the absolute screen-space content region max boundary for the
/// current window, or [`Vec2::ZERO`] outside a window.
#[inline]
pub fn get_content_region_max_abs(ctx: &Context) -> Vec2 {
    if !ctx.current_window_idx.is_valid() {
        return Vec2::ZERO;
    }
    get_content_region_max_abs_window(ctx.current_window())
}

/// Returns the remaining available content region from the current cursor
/// position on `win` (`ImGui::GetContentRegionAvail`).
#[inline]
pub fn get_content_region_avail_window(win: &Window) -> Vec2 {
    (get_content_region_max_abs_window(win) - win.dc.cursor_pos).max(Vec2::ZERO)
}

/// Returns the remaining available content region for the current window
/// (`ImGui::GetContentRegionAvail`), or [`Vec2::ZERO`] outside a window.
#[inline]
pub fn get_content_region_avail(ctx: &Context) -> Vec2 {
    if !ctx.current_window_idx.is_valid() {
        return Vec2::ZERO;
    }
    get_content_region_avail_window(ctx.current_window())
}

/// Returns the content region minimum boundary in coordinates relative to
/// `win.pos` (`ImGui::GetWindowContentRegionMin`).
#[inline]
pub fn get_window_content_region_min_window(win: &Window) -> Vec2 {
    win.content_region_rect.min + (win.work_rect.min - win.pos)
}

/// Returns the content region minimum boundary of the current window in
/// window-space coordinates (`ImGui::GetWindowContentRegionMin`).
#[inline]
pub fn get_window_content_region_min(ctx: &Context) -> Vec2 {
    if !ctx.current_window_idx.is_valid() {
        return Vec2::ZERO;
    }
    get_window_content_region_min_window(ctx.current_window())
}

/// Returns the content region maximum boundary in coordinates relative to
/// `win.pos` (`ImGui::GetWindowContentRegionMax`).
#[inline]
pub fn get_window_content_region_max_window(win: &Window) -> Vec2 {
    win.content_region_rect.max + (win.work_rect.min - win.pos)
}

/// Returns the content region maximum boundary of the current window in
/// window-space coordinates (`ImGui::GetWindowContentRegionMax`).
#[inline]
pub fn get_window_content_region_max(ctx: &Context) -> Vec2 {
    if !ctx.current_window_idx.is_valid() {
        return Vec2::ZERO;
    }
    get_window_content_region_max_window(ctx.current_window())
}

/// Returns the width of the window's content region
/// (`ImGui::GetWindowContentRegionWidth`).
#[inline]
pub fn get_window_content_region_width_window(win: &Window) -> f32 {
    let min = get_window_content_region_min_window(win);
    let max = get_window_content_region_max_window(win);
    (max.x - min.x).max(0.0)
}

/// Returns the content region width of the current window
/// (`ImGui::GetWindowContentRegionWidth`), or `0.0` outside a window.
#[inline]
pub fn get_window_content_region_width(ctx: &Context) -> f32 {
    if !ctx.current_window_idx.is_valid() {
        return 0.0;
    }
    get_window_content_region_width_window(ctx.current_window())
}

// ---------------------------------------------------------------------------
// CalcItemSize / CalcItemWidth (imgui.cpp)
// ---------------------------------------------------------------------------

/// Computes an item's resolved size from explicit bounds, cursor position, and
/// fallback defaults (`ImGui::CalcItemSize`).
///
/// Matches Dear ImGui's exact rules:
/// - `size.axis == 0.0` uses `default_axis`.
/// - `size.axis < 0.0` aligns relative to the right/bottom edge of
///   `region_max_abs`, clamping to at least [`CALC_ITEM_SIZE_MIN_NEGATIVE`]
///   (`4.0`). Passing [`FILL_REMAINING`] (`-f32::MIN_POSITIVE`) uses an
///   adjustment of `0.0` to fill the exact remaining span.
/// - `size.axis > 0.0` is returned unchanged.
#[inline]
pub fn calc_item_size_exact(
    region_max_abs: Vec2,
    cursor_pos: Vec2,
    size: Vec2,
    default_w: f32,
    default_h: f32,
) -> Vec2 {
    let mut out = size;
    if out.x == 0.0 {
        out.x = default_w;
    } else if out.x < 0.0 {
        let adjust = if out.x == FILL_REMAINING { 0.0 } else { out.x };
        out.x = (region_max_abs.x - cursor_pos.x + adjust).max(CALC_ITEM_SIZE_MIN_NEGATIVE);
    }
    if out.y == 0.0 {
        out.y = default_h;
    } else if out.y < 0.0 {
        let adjust = if out.y == FILL_REMAINING { 0.0 } else { out.y };
        out.y = (region_max_abs.y - cursor_pos.y + adjust).max(CALC_ITEM_SIZE_MIN_NEGATIVE);
    }
    out
}

/// Computes an item's resolved size inside `win` (`ImGui::CalcItemSize`).
#[inline]
pub fn calc_item_size(win: &Window, size: Vec2, default_w: f32, default_h: f32) -> Vec2 {
    let region_max = if size.x < 0.0 || size.y < 0.0 {
        get_content_region_max_abs_window(win)
    } else {
        Vec2::ZERO
    };
    calc_item_size_exact(region_max, win.dc.cursor_pos, size, default_w, default_h)
}

/// Computes an item's resolved size for the current window in `ctx`
/// (`ImGui::CalcItemSize`).
///
/// If called outside an active window, positive/zero components still resolve
/// against `default_w`/`default_h` and negative components fall back to
/// [`CALC_ITEM_SIZE_MIN_NEGATIVE`].
#[inline]
pub fn calc_item_size_ctx(ctx: &Context, size: Vec2, default_w: f32, default_h: f32) -> Vec2 {
    if !ctx.current_window_idx.is_valid() {
        return calc_item_size_exact(Vec2::ZERO, Vec2::ZERO, size, default_w, default_h);
    }
    calc_item_size(ctx.current_window(), size, default_w, default_h)
}

/// Pure width solver matching Dear ImGui's `ImGui::CalcItemWidth`.
///
/// If `next_item_width` is `Some(w)`, that overrides `current_item_width`.
/// Negative widths are resolved relative to `region_max_x - cursor_pos_x`,
/// clamped to at least [`CALC_ITEM_WIDTH_MIN`] (`1.0`), and floored to integer
/// pixels (`IM_FLOOR`).
#[inline]
pub fn calc_item_width_exact(
    next_item_width: Option<f32>,
    current_item_width: f32,
    region_max_x: f32,
    cursor_pos_x: f32,
) -> f32 {
    let mut w = next_item_width.unwrap_or(current_item_width);
    if w < 0.0 {
        let adjust = if w == FILL_REMAINING { 0.0 } else { w };
        w = (region_max_x - cursor_pos_x + adjust).max(CALC_ITEM_WIDTH_MIN);
    }
    w.floor()
}

/// Computes the effective width for the next widget inside `win`
/// (`ImGui::CalcItemWidth`).
#[inline]
pub fn calc_item_width_for_window(win: &Window, next_item_width: Option<f32>) -> f32 {
    let region_max_x = get_content_region_max_abs_window(win).x;
    calc_item_width_exact(
        next_item_width,
        win.dc.item_width,
        region_max_x,
        win.dc.cursor_pos.x,
    )
}

/// Computes the effective width for the next widget in `ctx` without mutating
/// `ctx.next_item_data` (`ImGui::CalcItemWidth`).
#[inline]
pub fn calc_item_width(ctx: &Context) -> f32 {
    if !ctx.current_window_idx.is_valid() {
        return 0.0;
    }
    let next = ctx
        .next_item_data
        .has_width
        .then_some(ctx.next_item_data.width);
    calc_item_width_for_window(ctx.current_window(), next)
}

// ---------------------------------------------------------------------------
// ItemWidthStack (PushItemWidth / PopItemWidth / PushMultiItemsWidths)
// ---------------------------------------------------------------------------

/// Standalone stack mirroring `WindowTempData::item_width` /
/// `item_width_stack` for pure layout calculations and unit testing.
#[derive(Clone, Debug)]
pub struct ItemWidthStack {
    default_width: f32,
    current: f32,
    stack: Vec<f32>,
}

impl Default for ItemWidthStack {
    #[inline]
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl ItemWidthStack {
    /// Creates a new stack initialized to `default_width`.
    #[inline]
    pub fn new(default_width: f32) -> Self {
        Self {
            default_width,
            current: default_width,
            stack: Vec::with_capacity(8),
        }
    }

    /// Resets the stack and current width to `default_width` while keeping
    /// allocated capacity.
    #[inline]
    pub fn reset(&mut self, default_width: f32) {
        self.default_width = default_width;
        self.current = default_width;
        self.stack.clear();
    }

    /// Pushes an item width (`0.0` resets to `default_width`).
    #[inline]
    pub fn push(&mut self, item_width: f32) {
        self.stack.push(self.current);
        self.current = if item_width == 0.0 {
            self.default_width
        } else {
            item_width
        };
    }

    /// Pops the most recent item width. Returns `None` on underflow (and keeps
    /// `current` at `default_width`).
    #[inline]
    pub fn pop(&mut self) -> Option<f32> {
        let prev = self.stack.pop();
        self.current = prev.unwrap_or(self.default_width);
        prev
    }

    /// Pushes `components` widths dividing `width_full` evenly with integer
    /// pixel rounding and `item_inner_spacing_x` between components
    /// (`ImGui::PushMultiItemsWidths`).
    ///
    /// Entries are pushed in reverse consumption order so that popping each
    /// widget yields `w_item_one` for the first `components - 1` items and
    /// `w_item_last` (absorbing rounding remainder) for the final item.
    pub fn push_multi(&mut self, components: usize, width_full: f32, item_inner_spacing_x: f32) {
        if components == 0 {
            return;
        }
        if components == 1 {
            self.push(width_full.floor().max(CALC_ITEM_WIDTH_MIN));
            return;
        }
        let gaps = (components - 1) as f32;
        let w_item_one = ((width_full - item_inner_spacing_x * gaps) / components as f32)
            .floor()
            .max(CALC_ITEM_WIDTH_MIN);
        let w_item_last = (width_full - (w_item_one + item_inner_spacing_x) * gaps)
            .floor()
            .max(CALC_ITEM_WIDTH_MIN);
        self.push(w_item_last);
        for _ in 0..(components - 1) {
            self.push(w_item_one);
        }
    }

    #[inline]
    pub const fn current(&self) -> f32 {
        self.current
    }

    #[inline]
    pub const fn default_width(&self) -> f32 {
        self.default_width
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.stack.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    /// Resolves the effective pixel width against `region_max_x` and `cursor_pos_x`.
    #[inline]
    pub fn calc(&self, next_item_width: Option<f32>, region_max_x: f32, cursor_pos_x: f32) -> f32 {
        calc_item_width_exact(next_item_width, self.current, region_max_x, cursor_pos_x)
    }
}

/// Computes `(w_item_one, w_item_last)` for [`push_multi_items_widths`]
/// matching Dear ImGui's `PushMultiItemsWidths`.
#[inline]
pub fn calc_multi_items_widths(
    components: usize,
    width_full: f32,
    item_inner_spacing_x: f32,
) -> (f32, f32) {
    if components <= 1 {
        let w = width_full.floor().max(CALC_ITEM_WIDTH_MIN);
        return (w, w);
    }
    let gaps = (components - 1) as f32;
    let w_one = ((width_full - item_inner_spacing_x * gaps) / components as f32)
        .floor()
        .max(CALC_ITEM_WIDTH_MIN);
    let w_last = (width_full - (w_one + item_inner_spacing_x) * gaps)
        .floor()
        .max(CALC_ITEM_WIDTH_MIN);
    (w_one, w_last)
}

/// Pushes `components` widths onto the current window's `item_width_stack`
/// (`ImGui::PushMultiItemsWidths`).
pub fn push_multi_items_widths(ctx: &mut Context, components: usize, width_full: f32) {
    if !ctx.current_window_idx.is_valid() || components == 0 {
        return;
    }
    let spacing_x = ctx.style.item_inner_spacing.x;
    let (w_one, w_last) = calc_multi_items_widths(components, width_full, spacing_x);
    let win = ctx.current_window_mut();
    win.dc.item_width_stack.push(win.dc.item_width);
    win.dc.item_width = w_last;
    for _ in 0..components.saturating_sub(1) {
        win.dc.item_width_stack.push(win.dc.item_width);
        win.dc.item_width = w_one;
    }
}

// ---------------------------------------------------------------------------
// TextWrapPosStack (PushTextWrapPos / PopTextWrapPos / CalcWrapWidthForPos)
// ---------------------------------------------------------------------------

/// Standalone stack mirroring `WindowTempData::text_wrap_pos` /
/// `text_wrap_pos_stack` matching Dear ImGui's `PushTextWrapPos` semantics.
#[derive(Clone, Debug)]
pub struct TextWrapPosStack {
    current: f32,
    stack: Vec<f32>,
}

impl Default for TextWrapPosStack {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl TextWrapPosStack {
    /// Creates a new stack with wrapping disabled (`-1.0`).
    #[inline]
    pub fn new() -> Self {
        Self {
            current: TEXT_WRAP_DISABLED,
            stack: Vec::with_capacity(8),
        }
    }

    /// Resets wrap state to disabled (`-1.0`), preserving capacity.
    #[inline]
    pub fn reset(&mut self) {
        self.current = TEXT_WRAP_DISABLED;
        self.stack.clear();
    }

    /// Pushes a wrap position (`< 0.0` disables wrapping, `0.0` wraps at
    /// window/content region end, `> 0.0` wraps at local X offset).
    #[inline]
    pub fn push(&mut self, wrap_local_pos_x: f32) {
        self.stack.push(self.current);
        self.current = wrap_local_pos_x;
    }

    /// Pops the previous wrap position. Returns `None` on underflow and resets
    /// `current` to [`TEXT_WRAP_DISABLED`].
    #[inline]
    pub fn pop(&mut self) -> Option<f32> {
        let prev = self.stack.pop();
        self.current = prev.unwrap_or(TEXT_WRAP_DISABLED);
        prev
    }

    #[inline]
    pub const fn current(&self) -> f32 {
        self.current
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.stack.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    #[inline]
    pub fn is_wrapping_enabled(&self) -> bool {
        self.current >= 0.0
    }
}

/// Pushes a text wrap position onto the current window's `text_wrap_pos_stack`
/// (`ImGui::PushTextWrapPos`).
///
/// - `< 0.0`: disables word wrapping.
/// - `0.0`: wraps at the right edge of the window's content region.
/// - `> 0.0`: wraps at `work_rect.min.x - scroll.x + wrap_local_pos_x`.
#[inline]
pub fn push_text_wrap_pos(ctx: &mut Context, wrap_local_pos_x: f32) {
    if !ctx.current_window_idx.is_valid() {
        return;
    }
    let win = ctx.current_window_mut();
    win.dc.text_wrap_pos_stack.push(win.dc.text_wrap_pos);
    win.dc.text_wrap_pos = wrap_local_pos_x;
}

/// Pops the most recent text wrap position from the current window
/// (`ImGui::PopTextWrapPos`).
#[inline]
pub fn pop_text_wrap_pos(ctx: &mut Context) {
    if !ctx.current_window_idx.is_valid() {
        return;
    }
    let win = ctx.current_window_mut();
    win.dc.text_wrap_pos = win
        .dc
        .text_wrap_pos_stack
        .pop()
        .unwrap_or(TEXT_WRAP_DISABLED);
}

/// Resolves the wrap width for text beginning at absolute screen coordinate
/// `pos_x` (`ImGui::CalcWrapWidthForPos`).
///
/// Returns `0.0` when wrapping is disabled or when `pos_x` is already at or
/// past the wrap boundary (matching Dear ImGui's `ImMax(wrap_pos_x - pos.x, 0.0f)`).
#[inline]
pub fn calc_wrap_width_for_pos_exact(
    wrap_local_pos_x: f32,
    origin_x: f32,
    region_max_abs_x: f32,
    pos_x: f32,
) -> f32 {
    if wrap_local_pos_x < 0.0 {
        return 0.0;
    }
    let wrap_abs_x = if wrap_local_pos_x == TEXT_WRAP_AT_WINDOW_END {
        region_max_abs_x
    } else {
        origin_x + wrap_local_pos_x
    };
    (wrap_abs_x - pos_x).max(0.0)
}

/// Computes wrap width for `pos` inside `win` (`ImGui::CalcWrapWidthForPos`).
#[inline]
pub fn calc_wrap_width_for_pos_window(win: &Window, pos: Vec2, wrap_pos_x: f32) -> f32 {
    let effective = if wrap_pos_x < 0.0 {
        win.dc.text_wrap_pos
    } else {
        wrap_pos_x
    };
    let origin_x = win.work_rect.min.x - win.scroll.x;
    let region_max_x = get_content_region_max_abs_window(win).x;
    calc_wrap_width_for_pos_exact(effective, origin_x, region_max_x, pos.x)
}

/// Computes wrap width for `pos` in the current window of `ctx`
/// (`ImGui::CalcWrapWidthForPos`). Returns `0.0` outside a window.
#[inline]
pub fn calc_wrap_width_for_pos(ctx: &Context, pos: Vec2, wrap_pos_x: f32) -> f32 {
    if !ctx.current_window_idx.is_valid() {
        return 0.0;
    }
    calc_wrap_width_for_pos_window(ctx.current_window(), pos, wrap_pos_x)
}

// ---------------------------------------------------------------------------
// IndentStack (Indent / Unindent with group-safe cursor updates)
// ---------------------------------------------------------------------------

/// Tracks pushed indent increments so nested UI scopes can verify balance and
/// pop exact widths without floating-point drift.
#[derive(Clone, Debug)]
pub struct IndentStack {
    total: f32,
    stack: Vec<f32>,
}

impl Default for IndentStack {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl IndentStack {
    #[inline]
    pub fn new() -> Self {
        Self {
            total: 0.0,
            stack: Vec::with_capacity(8),
        }
    }

    /// Resets total indent and clears history while retaining capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.total = 0.0;
        self.stack.clear();
    }

    /// Pushes an indent width (`0.0` resolves to `default_indent_spacing`).
    #[inline]
    pub fn push(&mut self, indent_w: f32, default_indent_spacing: f32) -> f32 {
        let w = if indent_w == 0.0 {
            default_indent_spacing
        } else {
            indent_w
        };
        self.stack.push(w);
        self.total += w;
        w
    }

    /// Pops the last pushed indent width, returning `None` on underflow.
    #[inline]
    pub fn pop(&mut self) -> Option<f32> {
        let w = self.stack.pop()?;
        self.total -= w;
        if self.stack.is_empty() {
            // Eliminate accumulated rounding error at depth 0.
            self.total = 0.0;
        }
        Some(w)
    }

    #[inline]
    pub const fn total(&self) -> f32 {
        self.total
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.stack.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }
}

/// Applies `Indent(indent_w)` to `win`, respecting `indent`, `columns_offset`,
/// and `group_offset` so indents inside a group remain anchored to the group.
#[inline]
pub fn indent_window(win: &mut Window, indent_w: f32, default_indent_spacing: f32) {
    let w = if indent_w == 0.0 {
        default_indent_spacing
    } else {
        indent_w
    };
    win.dc.indent += w;
    win.dc.cursor_pos.x =
        win.work_rect.min.x - win.scroll.x + win.dc.indent + win.dc.columns_offset + win.dc.group_offset;
}

/// Applies `Unindent(indent_w)` to `win`, respecting `indent`, `columns_offset`,
/// and `group_offset`.
#[inline]
pub fn unindent_window(win: &mut Window, indent_w: f32, default_indent_spacing: f32) {
    let w = if indent_w == 0.0 {
        default_indent_spacing
    } else {
        indent_w
    };
    win.dc.indent -= w;
    win.dc.cursor_pos.x =
        win.work_rect.min.x - win.scroll.x + win.dc.indent + win.dc.columns_offset + win.dc.group_offset;
}

/// Group-safe `Indent` operating on `ctx` while recording the width in
/// `indent_stack`.
#[inline]
pub fn indent_scoped(ctx: &mut Context, indent_stack: &mut IndentStack, indent_w: f32) {
    if !ctx.current_window_idx.is_valid() {
        return;
    }
    let default_w = ctx.style.indent_spacing;
    let w = indent_stack.push(indent_w, default_w);
    indent_window(ctx.current_window_mut(), w, default_w);
}

/// Group-safe `Unindent` popping the exact matching width from `indent_stack`.
///
/// Returns `false` if `indent_stack` was empty (underflow avoided).
#[inline]
pub fn unindent_scoped(ctx: &mut Context, indent_stack: &mut IndentStack) -> bool {
    let Some(w) = indent_stack.pop() else {
        return false;
    };
    if !ctx.current_window_idx.is_valid() {
        return true;
    }
    let default_w = ctx.style.indent_spacing;
    unindent_window(ctx.current_window_mut(), w, default_w);
    true
}

/// Returns the total horizontal indent offset (`indent + group_offset + columns_offset`)
/// of the current window, or `0.0` outside a window.
#[inline]
pub fn get_indent_offset(ctx: &Context) -> f32 {
    if !ctx.current_window_idx.is_valid() {
        return 0.0;
    }
    let dc = &ctx.current_window().dc;
    dc.indent + dc.group_offset + dc.columns_offset
}

// ---------------------------------------------------------------------------
// GroupStackExt & UpdateGroupBounds (BeginGroup / EndGroup)
// ---------------------------------------------------------------------------

/// Summary returned by [`end_group_ext`] containing the resolved group bounding
/// box and propagated active/hover flags.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct GroupEndResult {
    pub bounds: Rect,
    pub contained_active_id: bool,
    pub contained_hovered_id: bool,
}

/// Computes the live bounding rectangle for an active group entry inside `win`.
#[inline]
pub fn calc_group_bounds(win: &Window, gd: &GroupData) -> Rect {
    Rect::new(
        gd.backup_cursor_pos,
        win.dc.cursor_max_pos.max(gd.backup_cursor_pos),
    )
}

/// Merges a finished group bounding box into a parent `cursor_max_pos` vector.
#[inline]
pub fn merge_group_bounds_into_parent(parent_cursor_max: Vec2, group_bb: Rect) -> Vec2 {
    parent_cursor_max.max(group_bb.max)
}

/// Propagates an item's `[item_min, item_max]` extents into `win`'s cursor
/// bounds and returns the updated live bounding box of the innermost group
/// belonging to `win`, if any.
///
/// Mirrors the bounding-box tracking performed by Dear ImGui during `ItemSize`
/// and `EndGroup`.
pub fn update_group_bounds(
    win: &mut Window,
    item_min: Vec2,
    item_max: Vec2,
    group_stack: &[GroupData],
) -> Option<Rect> {
    let clamped_max = item_min.max(item_max);
    win.dc.cursor_max_pos = win.dc.cursor_max_pos.max(clamped_max);
    win.dc.ideal_max_pos = win.dc.ideal_max_pos.max(clamped_max);

    let gd = group_stack.iter().rev().find(|g| g.window_id == win.id)?;
    Some(calc_group_bounds(win, gd))
}

/// Begins a group with full Dear ImGui backup semantics including
/// `backup_active_id_is_alive`, `backup_hovered_id_is_alive`, and
/// `curr_line_text_base_offset` reset.
pub fn begin_group_ext(ctx: &mut Context, emit_item: bool) {
    assert!(
        ctx.current_window_idx.is_valid(),
        "begin_group_ext() called outside a window"
    );
    let active_alive = ctx.active_id_is_alive;
    let hovered_alive = ctx.hovered_id.is_valid();
    let win = ctx.current_window_mut();
    let gd = GroupData {
        window_id: win.id,
        backup_cursor_pos: win.dc.cursor_pos,
        backup_cursor_max_pos: win.dc.cursor_max_pos,
        backup_cursor_pos_prev_line: win.dc.cursor_pos_prev_line,
        backup_indent: win.dc.indent,
        backup_group_offset: win.dc.group_offset,
        backup_curr_line_size: win.dc.curr_line_size,
        backup_curr_line_text_base_offset: win.dc.curr_line_text_base_offset,
        backup_active_id_is_alive: active_alive,
        backup_hovered_id_is_alive: hovered_alive,
        backup_is_same_line: win.dc.is_same_line,
        emit_item,
    };
    win.dc.group_offset = win.dc.cursor_pos.x - (win.work_rect.min.x - win.scroll.x);
    win.dc.indent = 0.0;
    win.dc.cursor_max_pos = win.dc.cursor_pos;
    win.dc.curr_line_size = Vec2::ZERO;
    win.dc.curr_line_text_base_offset = 0.0;
    ctx.group_stack.push(gd);
}

/// Ends a group with strict window-ID balance verification, full
/// `cursor_max_pos` / `ideal_max_pos` merging, and active/hover propagation.
///
/// Mirrors Dear ImGui's `ImGui::EndGroup`.
pub fn end_group_ext(ctx: &mut Context) -> GroupEndResult {
    assert!(
        ctx.current_window_idx.is_valid(),
        "end_group_ext() called outside a window"
    );
    let gd = ctx
        .group_stack
        .pop()
        .expect("end_group_ext() without matching begin_group_ext()");

    let group_bb = {
        let win = ctx.current_window_mut();
        assert_eq!(
            gd.window_id, win.id,
            "Mismatched begin_group()/end_group() across different windows"
        );
        let bb = calc_group_bounds(win, &gd);
        win.dc.cursor_pos = gd.backup_cursor_pos;
        win.dc.cursor_pos_prev_line = gd.backup_cursor_pos_prev_line;
        win.dc.cursor_max_pos = merge_group_bounds_into_parent(gd.backup_cursor_max_pos, bb);
        win.dc.ideal_max_pos = merge_group_bounds_into_parent(win.dc.ideal_max_pos, bb);
        win.dc.indent = gd.backup_indent;
        win.dc.group_offset = gd.backup_group_offset;
        win.dc.curr_line_size = gd.backup_curr_line_size;
        win.dc.curr_line_text_base_offset = gd.backup_curr_line_text_base_offset;
        win.dc.is_same_line = gd.backup_is_same_line;
        bb
    };

    let contained_active_id = gd.backup_active_id_is_alive != ctx.active_id_is_alive
        && ctx.active_id_is_alive == ctx.active_id
        && ctx.active_id.is_valid();
    let contained_hovered_id = !gd.backup_hovered_id_is_alive && ctx.hovered_id.is_valid();

    if gd.emit_item {
        ctx.item_size(group_bb.size(), -1.0);
        ctx.item_add(group_bb, Id::INVALID);
        if contained_hovered_id {
            ctx.last_item_data
                .status_flags
                .insert(ItemStatusFlags::HOVERED_RECT);
        }
        if contained_active_id && ctx.active_id_has_been_edited_this_frame {
            ctx.last_item_data
                .status_flags
                .insert(ItemStatusFlags::EDITED);
        }
    }

    GroupEndResult {
        bounds: group_bb,
        contained_active_id,
        contained_hovered_id,
    }
}

/// Extension methods for inspecting group stack state on [`Context`].
pub trait GroupStackExt {
    /// Returns the total nesting depth of `group_stack`.
    fn group_depth(&self) -> usize;
    /// Returns `true` if at least one group is active in the current window.
    fn is_inside_group(&self) -> bool;
    /// Returns the current live bounding box of the innermost group in the
    /// active window, if any.
    fn current_group_bounds(&self) -> Option<Rect>;
    /// Returns the backup cursor origin of the innermost group in the active
    /// window, if any.
    fn current_group_origin(&self) -> Option<Vec2>;
    /// Returns the number of active groups owned by the current window.
    fn current_window_group_depth(&self) -> usize;
}

impl GroupStackExt for Context {
    #[inline]
    fn group_depth(&self) -> usize {
        self.group_stack.len()
    }

    #[inline]
    fn is_inside_group(&self) -> bool {
        if !self.current_window_idx.is_valid() {
            return false;
        }
        let id = self.current_window().id;
        self.group_stack.iter().rev().any(|g| g.window_id == id)
    }

    #[inline]
    fn current_group_bounds(&self) -> Option<Rect> {
        if !self.current_window_idx.is_valid() {
            return None;
        }
        let win = self.current_window();
        let gd = self
            .group_stack
            .iter()
            .rev()
            .find(|g| g.window_id == win.id)?;
        Some(calc_group_bounds(win, gd))
    }

    #[inline]
    fn current_group_origin(&self) -> Option<Vec2> {
        if !self.current_window_idx.is_valid() {
            return None;
        }
        let win_id = self.current_window().id;
        self.group_stack
            .iter()
            .rev()
            .find(|g| g.window_id == win_id)
            .map(|g| g.backup_cursor_pos)
    }

    #[inline]
    fn current_window_group_depth(&self) -> usize {
        if !self.current_window_idx.is_valid() {
            return 0;
        }
        let win_id = self.current_window().id;
        self.group_stack
            .iter()
            .filter(|g| g.window_id == win_id)
            .count()
    }
}

// ---------------------------------------------------------------------------
// SameLine wrapping solver (imgui.cpp / imgui_demo.cpp)
// ---------------------------------------------------------------------------

/// Parameters matching Dear ImGui's `SameLine(offset_from_start_x, spacing_w)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SameLineParams {
    pub offset_from_start_x: f32,
    /// Negative value selects `style.item_spacing.x`.
    pub spacing_w: f32,
}

impl Default for SameLineParams {
    #[inline]
    fn default() -> Self {
        Self {
            offset_from_start_x: 0.0,
            spacing_w: -1.0,
        }
    }
}

impl SameLineParams {
    #[inline]
    pub const fn new(offset_from_start_x: f32, spacing_w: f32) -> Self {
        Self {
            offset_from_start_x,
            spacing_w,
        }
    }
}

/// Output produced by [`solve_same_line_wrap`] and [`same_line_wrap`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SameLineWrapResult {
    /// `true` when the next item did not fit on the previous line and wrapped.
    pub wrapped: bool,
    /// Resolved cursor position for the next item.
    pub cursor_pos: Vec2,
    /// Remaining horizontal space on the line after the previous item.
    pub line_remaining_x: f32,
}

/// Computes the exact cursor position `SameLine` would place on `win` without
/// mutating state (`ImGui::SameLine`).
#[inline]
pub fn solve_same_line_pos(
    win: &Window,
    item_spacing_x: f32,
    offset_from_start_x: f32,
    spacing_w: f32,
) -> Vec2 {
    let spacing = if spacing_w < 0.0 {
        item_spacing_x
    } else {
        spacing_w
    };
    let x = if offset_from_start_x != 0.0 {
        (win.work_rect.min.x - win.scroll.x + offset_from_start_x + spacing).floor()
    } else {
        (win.dc.cursor_pos_prev_line.x + spacing).floor()
    };
    let y = win.dc.cursor_pos_prev_line.y;
    Vec2::new(x, y)
}

/// Pure horizontal flow-wrapping solver matching Dear ImGui's demo wrapping
/// formula:
/// `next_item_x2 = prev_item_max_x + spacing_x + next_item_width <= region_max_x`.
///
/// An item that is the first on its line (`is_first_on_line == true`) never
/// wraps even if it exceeds `region_max_x`, avoiding infinite empty lines.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn solve_same_line_wrap(
    prev_item_max_x: f32,
    line_start_x: f32,
    line_y: f32,
    next_line_y: f32,
    region_max_x: f32,
    next_item_width: f32,
    spacing_x: f32,
    is_first_on_line: bool,
) -> SameLineWrapResult {
    let candidate_x = (prev_item_max_x + spacing_x).floor();
    let candidate_x2 = candidate_x + next_item_width;
    let remaining = region_max_x - prev_item_max_x;

    if !is_first_on_line && candidate_x2 <= region_max_x {
        SameLineWrapResult {
            wrapped: false,
            cursor_pos: Vec2::new(candidate_x, line_y),
            line_remaining_x: remaining,
        }
    } else {
        SameLineWrapResult {
            wrapped: !is_first_on_line,
            cursor_pos: Vec2::new(
                line_start_x,
                if is_first_on_line { line_y } else { next_line_y },
            ),
            line_remaining_x: region_max_x - line_start_x,
        }
    }
}

/// Evaluates whether an item of `next_item_width` fits on the previous item's
/// line inside `ctx`; if it fits, invokes `same_line_ex(0.0, spacing_w)`.
///
/// Safe to call in both vertical and horizontal layouts.
pub fn same_line_wrap(
    ctx: &mut Context,
    next_item_width: f32,
    spacing_w: f32,
) -> SameLineWrapResult {
    if !ctx.current_window_idx.is_valid() {
        return SameLineWrapResult::default();
    }
    let spacing = if spacing_w < 0.0 {
        ctx.style.item_spacing.x
    } else {
        spacing_w
    };
    let (res, should_same_line) = {
        let win = ctx.current_window();
        if win.skip_items {
            return SameLineWrapResult::default();
        }
        let region_max_x = get_content_region_max_abs_window(win).x;
        let line_start_x = win.work_rect.min.x - win.scroll.x
            + win.dc.indent
            + win.dc.columns_offset
            + win.dc.group_offset;
        let prev_max_x = if win.dc.layout_type == LayoutType::Horizontal {
            win.dc.cursor_pos.x
        } else {
            win.dc.cursor_pos_prev_line.x
        };
        let is_first = prev_max_x <= line_start_x + 0.001;
        let res = solve_same_line_wrap(
            prev_max_x,
            line_start_x,
            win.dc.cursor_pos_prev_line.y,
            win.dc.cursor_pos.y,
            region_max_x,
            next_item_width,
            spacing,
            is_first,
        );
        (res, !res.wrapped && !is_first)
    };
    if should_same_line {
        ctx.same_line_ex(0.0, spacing);
    }
    let win = ctx.current_window();
    let region_max_x = get_content_region_max_abs_window(win).x;
    let remaining = (region_max_x - win.dc.cursor_pos.x).max(0.0);
    SameLineWrapResult {
        wrapped: res.wrapped,
        cursor_pos: win.dc.cursor_pos,
        line_remaining_x: remaining,
    }
}

/// Computes wrapped screen-space top-left positions for a slice of item widths
/// (e.g. tags, chips, toolbar buttons), clearing and reusing `out_positions`.
///
/// Zero heap allocations once `out_positions` has sufficient capacity.
/// Returns the total bounding height consumed by the wrapped rows.
pub fn layout_wrapped_row(
    item_widths: &[f32],
    start_pos: Vec2,
    region_max_x: f32,
    item_height: f32,
    item_spacing: Vec2,
    out_positions: &mut Vec<Vec2>,
) -> f32 {
    out_positions.clear();
    if item_widths.is_empty() {
        return 0.0;
    }

    let mut cursor_x = start_pos.x;
    let mut cursor_y = start_pos.y;
    let mut row_count = 1usize;

    for (i, &w) in item_widths.iter().enumerate() {
        let clamped_w = w.max(0.0);
        if i > 0 {
            let next_x = (cursor_x + item_spacing.x).floor();
            if next_x + clamped_w <= region_max_x {
                cursor_x = next_x;
            } else {
                cursor_x = start_pos.x;
                cursor_y = (cursor_y + item_height + item_spacing.y).floor();
                row_count += 1;
            }
        }
        out_positions.push(Vec2::new(cursor_x, cursor_y));
        cursor_x += clamped_w;
    }

    let rows = row_count as f32;
    rows * item_height + (rows - 1.0) * item_spacing.y
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        ctx
    }

    #[test]
    fn stack_sizes_detects_balanced_and_imbalanced_stacks() {
        let mut ctx = test_ctx();
        ctx.new_frame();
        ctx.begin("DiagWin");

        let snap = StackSizes::from_context(&ctx);
        assert!(snap.is_balanced_with(&ctx));
        assert_eq!(snap.compare_with_context_state(&ctx).to_string(), "All stacks balanced.");

        // Introduce mismatches: 1 missing PopItemWidth, 2 missing PopID, 1 extra? (push 1 style var)
        ctx.push_item_width(120.0);
        ctx.current_window_mut().id_stack.push(Id(101));
        ctx.current_window_mut().id_stack.push(Id(102));
        ctx.push_style_var_float(crate::types::StyleVar::FrameRounding, 4.0);

        let report = snap.compare_with_context_state(&ctx);
        assert!(!report.is_balanced());
        assert_eq!(report.mismatch_count(), 3);

        let id_m = report.find(StackKind::Id).expect("missing IDStack mismatch");
        assert_eq!(id_m.delta, 2);
        assert!(id_m.is_missing_pop());

        let iw_m = report
            .find(StackKind::ItemWidth)
            .expect("missing ItemWidthStack mismatch");
        assert_eq!(iw_m.delta, 1);

        let sv_m = report
            .find(StackKind::StyleVar)
            .expect("missing StyleVarStack mismatch");
        assert_eq!(sv_m.delta, 1);

        let mut buf = StackFmt::<256>::new();
        report.format_summary(&mut buf).expect("summary fits");
        assert!(buf.as_str().contains("IDStack"));
        assert!(buf.as_str().contains("PopID()"));

        // Restore stacks and confirm clean balance.
        ctx.pop_style_var(1);
        ctx.current_window_mut().id_stack.pop();
        ctx.current_window_mut().id_stack.pop();
        ctx.pop_item_width();
        assert!(snap.is_balanced_with(&ctx));

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn stack_sizes_detects_extra_pop_and_external_stacks() {
        let baseline = StackSizes::new().with_external_stacks(2, 1, 3);
        let current = StackSizes::new().with_external_stacks(1, 3, 3);

        let report = baseline.compare_with(&current);
        assert_eq!(report.mismatch_count(), 2);

        let font_m = report.find(StackKind::Font).unwrap();
        assert_eq!(font_m.delta, -1);
        assert!(font_m.is_extra_pop());

        let dis_m = report.find(StackKind::Disabled).unwrap();
        assert_eq!(dis_m.delta, 2);
        assert!(dis_m.is_missing_pop());
    }

    #[test]
    fn item_width_stack_and_multi_items_widths_match_imgui() {
        let mut s = ItemWidthStack::new(200.0);
        assert_eq!(s.current(), 200.0);

        s.push(120.0);
        assert_eq!(s.current(), 120.0);
        assert_eq!(s.depth(), 1);

        // 0.0 resets to default width
        s.push(0.0);
        assert_eq!(s.current(), 200.0);

        // Negative width resolves against region_max - cursor_pos
        s.push(-20.0);
        assert_eq!(s.calc(None, 300.0, 50.0), 230.0);
        // Clamped to >= 1.0
        assert_eq!(s.calc(None, 60.0, 50.0), 1.0);
        // Next item width overrides stack
        assert_eq!(s.calc(Some(88.7), 300.0, 50.0), 88.0);
        // FILL_REMAINING uses exact remaining span
        assert_eq!(s.calc(Some(FILL_REMAINING), 300.0, 50.0), 250.0);

        s.pop();
        s.pop();
        s.pop();
        assert!(s.is_empty());
        assert_eq!(s.current(), 200.0);

        // PushMultiItemsWidths: 3 components inside 100px with 4px inner spacing
        // gaps = 8px, remaining = 92px -> w_one = floor(92/3) = 30px, w_last = 100 - 2*34 = 32px
        s.push_multi(3, 100.0, 4.0);
        assert_eq!(s.current(), 30.0);
        s.pop();
        assert_eq!(s.current(), 30.0);
        s.pop();
        assert_eq!(s.current(), 32.0);
        s.pop();
        assert!(s.is_empty());
    }

    #[test]
    fn push_multi_items_widths_on_context() {
        let mut ctx = test_ctx();
        ctx.style.item_inner_spacing.x = 4.0;
        ctx.new_frame();
        ctx.begin("MultiWidth");

        push_multi_items_widths(&mut ctx, 3, 100.0);
        assert_eq!(calc_item_width(&ctx), 30.0);
        ctx.pop_item_width();
        assert_eq!(calc_item_width(&ctx), 30.0);
        ctx.pop_item_width();
        assert_eq!(calc_item_width(&ctx), 32.0);
        ctx.pop_item_width();

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn text_wrap_pos_stack_and_calc_wrap_width() {
        let mut ctx = test_ctx();
        ctx.new_frame();
        ctx.begin("WrapWin");

        let start = ctx.get_cursor_screen_pos();
        // Disabled by default (-1.0)
        assert_eq!(calc_wrap_width_for_pos(&ctx, start, -1.0), 0.0);

        // Wrap at window end (0.0)
        push_text_wrap_pos(&mut ctx, TEXT_WRAP_AT_WINDOW_END);
        let expected_w = get_content_region_avail(&ctx).x;
        assert_eq!(calc_wrap_width_for_pos(&ctx, start, -1.0), expected_w);

        // Wrap at explicit local X offset
        push_text_wrap_pos(&mut ctx, 150.0);
        assert_eq!(calc_wrap_width_for_pos(&ctx, start, -1.0), 150.0);
        // Cursor past wrap pos clamps to 0.0
        assert_eq!(
            calc_wrap_width_for_pos(&ctx, Vec2::new(start.x + 200.0, start.y), -1.0),
            0.0
        );

        pop_text_wrap_pos(&mut ctx);
        assert_eq!(calc_wrap_width_for_pos(&ctx, start, -1.0), expected_w);
        pop_text_wrap_pos(&mut ctx);
        assert_eq!(calc_wrap_width_for_pos(&ctx, start, -1.0), 0.0);

        // Standalone stack
        let mut tw = TextWrapPosStack::new();
        assert!(!tw.is_wrapping_enabled());
        tw.push(240.0);
        assert!(tw.is_wrapping_enabled());
        assert_eq!(tw.pop(), Some(TEXT_WRAP_DISABLED));
        assert_eq!(tw.pop(), None);
        assert_eq!(tw.current(), TEXT_WRAP_DISABLED);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn indent_stack_and_group_safe_indent() {
        let mut ctx = test_ctx();
        ctx.style.indent_spacing = 21.0;
        ctx.new_frame();
        ctx.begin("IndentWin");

        let x0 = ctx.get_cursor_screen_pos().x;
        let mut istack = IndentStack::new();

        indent_scoped(&mut ctx, &mut istack, 0.0);
        assert_eq!(ctx.get_cursor_screen_pos().x, x0 + 21.0);
        assert_eq!(get_indent_offset(&ctx), 21.0);

        // Start a group shifted right, then indent inside it.
        ctx.set_cursor_screen_pos(Vec2::new(x0 + 100.0, ctx.get_cursor_screen_pos().y));
        begin_group_ext(&mut ctx, true);
        let group_x0 = ctx.get_cursor_screen_pos().x;
        indent_scoped(&mut ctx, &mut istack, 15.0);
        assert_eq!(ctx.get_cursor_screen_pos().x, group_x0 + 15.0);

        assert!(unindent_scoped(&mut ctx, &mut istack));
        assert_eq!(ctx.get_cursor_screen_pos().x, group_x0);
        end_group_ext(&mut ctx);

        assert!(unindent_scoped(&mut ctx, &mut istack));
        assert!(!unindent_scoped(&mut ctx, &mut istack));
        assert!(istack.is_empty());
        assert_eq!(istack.total(), 0.0);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn content_region_identities_hold_with_scroll() {
        let mut ctx = test_ctx();
        ctx.set_next_window_pos(Vec2::new(50.0, 40.0), crate::types::Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), crate::types::Cond::ALWAYS);
        ctx.new_frame();
        ctx.begin("RegionWin");

        // Simulate scrolled window
        ctx.current_window_mut().scroll = Vec2::new(20.0, 35.0);
        ctx.current_window_mut().dc.cursor_pos += Vec2::new(10.0, 15.0);

        let crm = get_content_region_max(&ctx);
        let cursor = ctx.get_cursor_pos();
        let avail = get_content_region_avail(&ctx);
        assert!((crm.x - cursor.x - avail.x).abs() < 0.001);
        assert!((crm.y - cursor.y - avail.y).abs() < 0.001);
        assert_eq!(avail, ctx.get_content_region_avail());

        let wmin = get_window_content_region_min(&ctx);
        let wmax = get_window_content_region_max(&ctx);
        assert_eq!(get_window_content_region_width(&ctx), wmax.x - wmin.x);
        assert!(wmax.x > wmin.x && wmax.y > wmin.y);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn calc_item_size_matches_imgui_rules() {
        let region_max = Vec2::new(300.0, 200.0);
        let cursor = Vec2::new(50.0, 40.0);

        assert_eq!(
            calc_item_size_exact(region_max, cursor, Vec2::new(0.0, 0.0), 120.0, 24.0),
            Vec2::new(120.0, 24.0)
        );
        assert_eq!(
            calc_item_size_exact(region_max, cursor, Vec2::new(80.0, 30.0), 120.0, 24.0),
            Vec2::new(80.0, 30.0)
        );
        assert_eq!(
            calc_item_size_exact(region_max, cursor, Vec2::new(-10.0, -20.0), 0.0, 0.0),
            Vec2::new(240.0, 140.0)
        );
        assert_eq!(
            calc_item_size_exact(
                region_max,
                cursor,
                Vec2::new(FILL_REMAINING, FILL_REMAINING),
                0.0,
                0.0
            ),
            Vec2::new(250.0, 160.0)
        );
        // Clamp minimum to 4.0
        assert_eq!(
            calc_item_size_exact(region_max, cursor, Vec2::new(-999.0, -999.0), 0.0, 0.0),
            Vec2::new(4.0, 4.0)
        );
    }

    #[test]
    fn group_stack_ext_and_update_group_bounds() {
        let mut ctx = test_ctx();
        ctx.new_frame();
        ctx.begin("GroupWin");

        assert!(!ctx.is_inside_group());
        assert_eq!(ctx.group_depth(), 0);
        assert_eq!(ctx.current_group_bounds(), None);

        let origin = ctx.get_cursor_screen_pos();
        begin_group_ext(&mut ctx, true);
        assert!(ctx.is_inside_group());
        assert_eq!(ctx.group_depth(), 1);
        assert_eq!(ctx.current_window_group_depth(), 1);
        assert_eq!(ctx.current_group_origin(), Some(origin));

        // Submit an item and verify live group bounds expand.
        ctx.item_size(Vec2::new(100.0, 20.0), -1.0);
        ctx.item_size(Vec2::new(140.0, 30.0), -1.0);
        let live = ctx.current_group_bounds().expect("active group bounds");
        assert_eq!(live.min, origin);
        assert_eq!(live.max.x, origin.x + 140.0);
        assert!(live.max.y >= origin.y + 50.0);

        // Manually propagate an external bound using update_group_bounds.
        let win_idx = ctx.current_window_idx.as_usize();
        let updated = update_group_bounds(
            &mut ctx.windows[win_idx],
            origin,
            origin + Vec2::new(210.0, 90.0),
            &ctx.group_stack,
        )
        .expect("updated group bounds");
        assert_eq!(updated.max, origin + Vec2::new(210.0, 90.0));

        // Simulate active + hovered item inside the group.
        ctx.active_id = Id(77);
        ctx.active_id_is_alive = Id(77);
        ctx.active_id_has_been_edited_this_frame = true;
        ctx.hovered_id = Id(77);

        let res = end_group_ext(&mut ctx);
        assert_eq!(res.bounds, updated);
        assert!(res.contained_active_id);
        assert!(res.contained_hovered_id);
        assert!(
            ctx.last_item_data
                .status_flags
                .contains(ItemStatusFlags::HOVERED_RECT)
        );
        assert!(
            ctx.last_item_data
                .status_flags
                .contains(ItemStatusFlags::EDITED)
        );
        assert!(!ctx.is_inside_group());

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn same_line_wrap_solver_and_batch_layout() {
        // Fits on line
        let r1 = solve_same_line_wrap(100.0, 10.0, 20.0, 44.0, 200.0, 50.0, 8.0, false);
        assert!(!r1.wrapped);
        assert_eq!(r1.cursor_pos, Vec2::new(108.0, 20.0));
        assert_eq!(r1.line_remaining_x, 100.0);

        // Overflows line -> wraps
        let r2 = solve_same_line_wrap(160.0, 10.0, 20.0, 44.0, 200.0, 50.0, 8.0, false);
        assert!(r2.wrapped);
        assert_eq!(r2.cursor_pos, Vec2::new(10.0, 44.0));

        // First item on line never wraps even if wider than region
        let r3 = solve_same_line_wrap(10.0, 10.0, 20.0, 44.0, 100.0, 250.0, 8.0, true);
        assert!(!r3.wrapped);
        assert_eq!(r3.cursor_pos, Vec2::new(10.0, 20.0));

        // Batch wrapped row
        let mut out = Vec::new();
        let total_h = layout_wrapped_row(
            &[60.0, 60.0, 60.0, 40.0],
            Vec2::new(0.0, 0.0),
            150.0,
            20.0,
            Vec2::new(8.0, 4.0),
            &mut out,
        );
        assert_eq!(
            out,
            vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(68.0, 0.0),
                Vec2::new(0.0, 24.0),
                Vec2::new(68.0, 24.0),
            ]
        );
        assert_eq!(total_h, 44.0);
    }

    #[test]
    fn same_line_wrap_with_context() {
        let mut ctx = test_ctx();
        ctx.style.item_spacing = Vec2::new(8.0, 4.0);
        ctx.new_frame();
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), crate::types::Cond::ALWAYS);
        ctx.begin("WrapCtx");

        // Item 1: 80px wide
        let y0 = ctx.get_cursor_screen_pos().y;
        ctx.dummy(Vec2::new(80.0, 20.0));
        // Item 2: 60px wide -> 80 + 8 + 60 = 148 <= 184 (fits)
        let res_fit = same_line_wrap(&mut ctx, 60.0, -1.0);
        assert!(!res_fit.wrapped);
        assert_eq!(ctx.get_cursor_screen_pos().y, y0);
        ctx.dummy(Vec2::new(60.0, 20.0));

        // Item 3: 80px wide -> 148 + 8 + 80 = 236 > 184 (wraps)
        let res_wrap = same_line_wrap(&mut ctx, 80.0, -1.0);
        assert!(res_wrap.wrapped);
        assert!(ctx.get_cursor_screen_pos().y > y0);

        ctx.end();
        ctx.end_frame();
    }
}
