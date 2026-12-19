// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui `imgui_tables.cpp` column layout math port.
//!
//! Pure, headless, allocation-light layout solver covering:
//! - Stretch weight normalization and water-filling distribution
//!   ([`distribute_stretch_weights`], [`normalize_stretch_weights`]).
//! - Minimum column width computation ([`calc_min_column_widths`]).
//! - Auto-fit width measurement and application
//!   ([`calc_column_auto_width`], [`set_column_width_auto_single`],
//!   [`set_column_width_auto_all`]).
//! - Interactive resizing across all four Dear ImGui sizing policies
//!   ([`SizingPolicy`], [`resize_column_with_policy`],
//!   [`table_get_max_column_width`]).
//! - Proportional shrinking to fit a total width budget while respecting per-column
//!   minimums ([`clamp_column_widths_to_total`]).
//! - Outer, inner, header, frozen-divider, and active-resize border line generation
//!   ([`calc_border_lines`]).
//! - End-to-end stateful table layout pass ([`TableLayoutSolver`]).
//!
//! ## Contract for Content Widths
//!
//! On [`ColumnLayoutSpec`], `content_width_body` and `content_width_headers` store
//! **inner** content widths excluding horizontal cell padding. Functions such as
//! [`calc_column_auto_width`] and [`TableLayoutSolver::solve`] add
//! `cell_padding_x * 2.0` explicitly when converting to full column widths.

use crate::tables::{TableColumnFlags, TableFlags};
use crate::types::{Rect, Vec2};

// ---------------------------------------------------------------------------
// Constants (matching imgui_tables.cpp)
// ---------------------------------------------------------------------------

/// Default thickness in pixels for table border lines.
pub const TABLE_LAYOUT_BORDER_THICKNESS: f32 = 1.0;

/// Default half-thickness in pixels for column resize separator hit-testing
/// (`TABLE_RESIZE_SEPARATOR_HALF_THICKNESS` in `imgui_tables.cpp`).
pub const TABLE_RESIZE_SEPARATOR_HALF_THICKNESS: f32 = 4.0;

/// Hard minimum column width floor in pixels (`ImMax(4.0f, ...)` in ImGui).
pub const TABLE_MIN_COLUMN_WIDTH_FLOOR: f32 = 4.0;

/// Sentinel representing an unbounded maximum column width (`FLT_MAX` in ImGui).
pub const TABLE_MAX_COLUMN_WIDTH_UNBOUNDED: f32 = f32::MAX;

/// Small epsilon guarding stretch-weight and slack divisions against zero.
pub const TABLE_STRETCH_EPSILON: f32 = 1e-6;

/// Default minimum width left visible for unfrozen columns next to frozen columns
/// when horizontal scrolling is enabled.
pub const TABLE_MIN_UNFROZEN_WIDTH: f32 = 4.0;

// ---------------------------------------------------------------------------
// Internal numeric helpers
// ---------------------------------------------------------------------------

#[inline]
fn sanitize_non_neg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn sanitize_positive(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        fallback
    }
}

#[inline]
fn resolve_column_max_cap(width_max: f32) -> f32 {
    if width_max.is_finite() && width_max > 0.0 {
        width_max
    } else {
        TABLE_MAX_COLUMN_WIDTH_UNBOUNDED
    }
}

/// Builds column indices sorted by `(display_order, declaration_index)`.
fn sorted_display_indices(columns: &[ColumnLayoutSpec]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..columns.len()).collect();
    order.sort_by_key(|&idx| (columns[idx].display_order, idx));
    order
}

/// Resolves a column's effective positive stretch weight.
#[inline]
fn effective_stretch_weight(col: &ColumnLayoutSpec) -> f32 {
    if col.stretch_weight.is_finite() && col.stretch_weight > 0.0 {
        col.stretch_weight
    } else if col.init_stretch_weight_or_width.is_finite() && col.init_stretch_weight_or_width > 0.0
    {
        col.init_stretch_weight_or_width
    } else {
        1.0
    }
}

// ---------------------------------------------------------------------------
// SizingPolicy (ImGuiTableFlags_Sizing*)
// ---------------------------------------------------------------------------

/// Decoded Dear ImGui table sizing policy (`ImGuiTableFlags_SizingMask_`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SizingPolicy {
    /// Columns default to fixed width fitting their content (`SizingFixedFit`).
    FixedFit = 0,
    /// All resizable columns share the same fixed width (`SizingFixedSame`).
    FixedSame = 1,
    /// Columns stretch proportionally to content/weights (`SizingStretchProp`).
    StretchProp = 2,
    /// Columns stretch equally by default (`SizingStretchSame`).
    #[default]
    StretchSame = 3,
}

impl SizingPolicy {
    /// Decodes the sizing policy from `flags`, applying Dear ImGui's default
    /// policy when no explicit sizing bits are set.
    #[inline]
    pub fn from_table_flags(flags: TableFlags, columns_count: usize) -> Self {
        let masked = flags & TableFlags::SIZING_MASK;
        if masked == TableFlags::SIZING_FIXED_FIT {
            Self::FixedFit
        } else if masked == TableFlags::SIZING_FIXED_SAME {
            Self::FixedSame
        } else if masked == TableFlags::SIZING_STRETCH_PROP {
            Self::StretchProp
        } else if masked == TableFlags::SIZING_STRETCH_SAME {
            Self::StretchSame
        } else if flags.contains(TableFlags::SCROLL_X) || columns_count == 1 {
            Self::FixedFit
        } else {
            Self::StretchSame
        }
    }

    /// Returns the corresponding `TableFlags` sizing bit combination.
    #[inline]
    pub const fn to_table_flags(self) -> TableFlags {
        match self {
            Self::FixedFit => TableFlags::SIZING_FIXED_FIT,
            Self::FixedSame => TableFlags::SIZING_FIXED_SAME,
            Self::StretchProp => TableFlags::SIZING_STRETCH_PROP,
            Self::StretchSame => TableFlags::SIZING_STRETCH_SAME,
        }
    }

    /// Returns `true` for fixed-width policies (`FixedFit`, `FixedSame`).
    #[inline]
    pub const fn is_fixed(self) -> bool {
        matches!(self, Self::FixedFit | Self::FixedSame)
    }

    /// Returns `true` for stretch policies (`StretchProp`, `StretchSame`).
    #[inline]
    pub const fn is_stretch(self) -> bool {
        matches!(self, Self::StretchProp | Self::StretchSame)
    }

    /// Returns `true` for uniform-width policies (`FixedSame`, `StretchSame`).
    #[inline]
    pub const fn is_same(self) -> bool {
        matches!(self, Self::FixedSame | Self::StretchSame)
    }
}

// ---------------------------------------------------------------------------
// Border geometry types (TableDrawBorders)
// ---------------------------------------------------------------------------

/// Classification of a generated table border line.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BorderKind {
    OuterLeft,
    OuterRight,
    OuterTop,
    OuterBottom,
    /// Vertical separator drawn along the right edge of `column_index`.
    InnerVertical { column_index: usize },
    /// Horizontal separator drawn below `row_index`.
    InnerHorizontal { row_index: usize },
    /// Horizontal separator directly beneath the header row.
    HeaderSeparator,
}

/// Pure geometric description of a single table border line.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BorderLine {
    pub kind: BorderKind,
    pub p1: Vec2,
    pub p2: Vec2,
    pub thickness: f32,
    /// `true` for outer borders, frozen dividers, and active resize separators.
    pub is_strong: bool,
    /// `true` when this line marks the boundary of frozen columns or rows.
    pub is_frozen_divider: bool,
    /// Declared column index for vertical inner lines, otherwise `None`.
    pub column_index: Option<usize>,
}

/// Parameters controlling border line generation in [`calc_border_lines`].
#[derive(Clone, Debug, PartialEq)]
pub struct TableBorderSpec {
    /// Outer table rectangle including borders and headers.
    pub outer_rect: Rect,
    /// Inner scrollable/body rectangle inside outer borders.
    pub inner_rect: Rect,
    /// Y coordinates of horizontal row bottom edges (excluding outer bottom).
    pub row_y_positions: Vec<f32>,
    /// Table flags controlling border visibility and suppression rules.
    pub flags: TableFlags,
    /// Number of frozen columns starting at display order `0`.
    pub freeze_cols: usize,
    /// Number of frozen rows starting at row index `0`.
    pub freeze_rows: usize,
    /// Whether the table contains a header row ending at `header_bottom_y`.
    pub has_header_row: bool,
    /// Y coordinate of the bottom edge of the header row.
    pub header_bottom_y: f32,
    /// Whether the user has manually resized any column at least once.
    pub is_resized_once: bool,
    /// Line thickness in pixels (clamped to `>= 0.0`).
    pub border_thickness: f32,
    /// Whether border generation covers the body area below the header.
    pub is_in_body: bool,
    /// Column currently being resized by the user, if any.
    pub active_resize_column: Option<usize>,
}

impl Default for TableBorderSpec {
    fn default() -> Self {
        Self {
            outer_rect: Rect::ZERO,
            inner_rect: Rect::ZERO,
            row_y_positions: Vec::new(),
            flags: TableFlags::BORDERS,
            freeze_cols: 0,
            freeze_rows: 0,
            has_header_row: false,
            header_bottom_y: 0.0,
            is_resized_once: false,
            border_thickness: TABLE_LAYOUT_BORDER_THICKNESS,
            is_in_body: true,
            active_resize_column: None,
        }
    }
}

// ---------------------------------------------------------------------------
// ColumnLayoutSpec (ImGuiTableColumn layout fields)
// ---------------------------------------------------------------------------

/// Per-column layout specification and computed geometry matching the layout
/// fields of Dear ImGui's `ImGuiTableColumn`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColumnLayoutSpec {
    /// Column configuration flags (`TableColumnFlags`).
    pub flags: TableColumnFlags,
    /// Visual left-to-right display order (`0..columns.len()`).
    pub display_order: usize,
    /// Whether the column is enabled (not hidden via column settings/menu).
    pub is_enabled: bool,
    /// Whether the column is currently visible within the table clip region.
    pub is_visible: bool,
    /// Initial stretch weight (if stretch) or fixed width in pixels (if fixed).
    pub init_stretch_weight_or_width: f32,
    /// Requested fixed width (`< 0.0` means unset / automatic).
    pub width_request: f32,
    /// Latest auto-fitted column width (`<= 0.0` means not yet computed).
    pub width_auto: f32,
    /// Resolved final column width in pixels.
    pub width_given: f32,
    /// Optional explicit upper bound on width (`f32::MAX` means unbounded).
    pub width_max: f32,
    /// Current stretch weight (`<= 0.0` means unset).
    pub stretch_weight: f32,
    /// Inner header content width (excluding horizontal cell padding).
    pub content_width_headers: f32,
    /// Inner maximum body content width across rows (excluding cell padding).
    pub content_width_body: f32,
    /// Minimum permitted width in pixels.
    pub min_width: f32,
    /// Outer left X coordinate of this column.
    pub min_x: f32,
    /// Outer right X coordinate of this column.
    pub max_x: f32,
    /// Inner padded left X coordinate of this column.
    pub work_min_x: f32,
    /// Inner padded right X coordinate of this column.
    pub work_max_x: f32,
    /// Per-column clipping rectangle.
    pub clip_rect: Rect,
    /// Resolved sizing mode (`true` = stretch, `false` = fixed).
    pub is_stretch: bool,
    /// Pending auto-fit request for the next layout pass.
    pub auto_fit_queue: bool,
    /// Preserves `width_auto` across frames rather than re-measuring.
    pub is_preserve_width_auto: bool,
    /// `true` once the user has manually resized this column.
    pub manually_resized: bool,
}

impl Default for ColumnLayoutSpec {
    fn default() -> Self {
        Self::new()
    }
}

impl ColumnLayoutSpec {
    /// Creates a default enabled, visible column with automatic sizing.
    #[inline]
    pub const fn new() -> Self {
        Self {
            flags: TableColumnFlags::NONE,
            display_order: 0,
            is_enabled: true,
            is_visible: true,
            init_stretch_weight_or_width: 0.0,
            width_request: -1.0,
            width_auto: 0.0,
            width_given: 0.0,
            width_max: TABLE_MAX_COLUMN_WIDTH_UNBOUNDED,
            stretch_weight: -1.0,
            content_width_headers: 0.0,
            content_width_body: 0.0,
            min_width: 0.0,
            min_x: 0.0,
            max_x: 0.0,
            work_min_x: 0.0,
            work_max_x: 0.0,
            clip_rect: Rect::ZERO,
            is_stretch: false,
            auto_fit_queue: false,
            is_preserve_width_auto: false,
            manually_resized: false,
        }
    }

    /// Creates a fixed-width column initialized to `width` pixels.
    #[inline]
    pub fn fixed(width: f32) -> Self {
        let w = sanitize_non_neg(width);
        Self {
            flags: TableColumnFlags::WIDTH_FIXED,
            init_stretch_weight_or_width: w,
            width_request: w,
            width_given: w,
            is_stretch: false,
            ..Self::new()
        }
    }

    /// Creates a stretch column initialized with relative `weight`.
    #[inline]
    pub fn stretch(weight: f32) -> Self {
        let wt = sanitize_positive(weight, 1.0);
        Self {
            flags: TableColumnFlags::WIDTH_STRETCH,
            init_stretch_weight_or_width: wt,
            stretch_weight: wt,
            is_stretch: true,
            ..Self::new()
        }
    }

    /// Creates a column carrying explicit `TableColumnFlags`.
    #[inline]
    pub fn with_flags(flags: TableColumnFlags) -> Self {
        Self {
            flags,
            is_stretch: flags.contains(TableColumnFlags::WIDTH_STRETCH),
            ..Self::new()
        }
    }

    /// Builder-style helper to set display order.
    #[inline]
    pub fn with_display_order(mut self, order: usize) -> Self {
        self.display_order = order;
        self
    }

    /// Builder-style helper to set inner header and body content widths.
    #[inline]
    pub fn with_content_widths(mut self, header: f32, body: f32) -> Self {
        self.content_width_headers = sanitize_non_neg(header);
        self.content_width_body = sanitize_non_neg(body);
        self
    }

    /// Builder-style helper to set explicit min/max width bounds.
    #[inline]
    pub fn with_bounds(mut self, min_width: f32, max_width: f32) -> Self {
        self.min_width = sanitize_non_neg(min_width);
        self.width_max = resolve_column_max_cap(max_width);
        self
    }

    /// Returns `true` when this column participates in horizontal layout.
    #[inline]
    pub fn is_active_for_layout(&self) -> bool {
        self.is_enabled && self.is_visible
    }

    /// Returns `true` when this column may be resized under `table_flags`.
    #[inline]
    pub fn is_resizable(&self, table_flags: TableFlags) -> bool {
        table_flags.contains(TableFlags::RESIZABLE)
            && !self.flags.contains(TableColumnFlags::NO_RESIZE)
            && self.is_active_for_layout()
    }

    /// Returns the maximum inner content width (body and optionally header).
    #[inline]
    pub fn effective_content_width(&self, include_header: bool) -> f32 {
        let body = sanitize_non_neg(self.content_width_body);
        if include_header && !self.flags.contains(TableColumnFlags::NO_HEADER_WIDTH) {
            body.max(sanitize_non_neg(self.content_width_headers))
        } else {
            body
        }
    }
}

// ---------------------------------------------------------------------------
// Stretch weight normalization & distribution
// ---------------------------------------------------------------------------

/// Normalizes stretch weights across active stretch columns so that their sum
/// equals the count of active stretch columns (matching Dear ImGui's
/// `StretchWeight` invariant).
///
/// Returns the total raw weight before normalization (or `0.0` if no active
/// stretch columns exist).
pub fn normalize_stretch_weights(columns: &mut [ColumnLayoutSpec]) -> f32 {
    let mut active_count = 0usize;
    let mut raw_sum = 0.0f32;
    for col in columns.iter_mut() {
        if col.is_active_for_layout() && col.is_stretch {
            let w = effective_stretch_weight(col);
            col.stretch_weight = w;
            raw_sum += w;
            active_count += 1;
        }
    }
    if active_count == 0 || raw_sum <= TABLE_STRETCH_EPSILON {
        return 0.0;
    }
    let scale = (active_count as f32) / raw_sum;
    for col in columns.iter_mut() {
        if col.is_active_for_layout() && col.is_stretch {
            col.stretch_weight *= scale;
        }
    }
    raw_sum
}

/// Solves exact weighted water-filling: finds `lambda >= 0` such that
/// `sum_i clamp(lambda * weights[i], mins[i], maxs[i]) == budget` whenever
/// `sum(mins) <= budget <= sum(maxs)`.
///
/// Requires `mins.len() == weights.len() == maxs.len()` and `mins[i] <= maxs[i]`
/// with strictly positive finite `weights[i]`.
fn solve_bounded_water_fill(
    weights: &[f32],
    mins: &[f32],
    maxs: &[f32],
    budget: f32,
) -> Vec<f32> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }

    let mut min_sum = 0.0f64;
    let mut max_sum = 0.0f64;
    let mut all_max_finite = true;
    for i in 0..n {
        min_sum += mins[i] as f64;
        if maxs[i] < TABLE_MAX_COLUMN_WIDTH_UNBOUNDED * 0.5 {
            max_sum += maxs[i] as f64;
        } else {
            all_max_finite = false;
        }
    }

    let target = budget as f64;
    if target <= min_sum {
        return mins.to_vec();
    }
    if all_max_finite && target >= max_sum {
        return maxs.to_vec();
    }

    let eval_sum = |lambda: f64| -> f64 {
        let mut s = 0.0f64;
        for i in 0..n {
            let raw = lambda * (weights[i] as f64);
            s += raw.clamp(mins[i] as f64, maxs[i] as f64);
        }
        s
    };

    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    for _ in 0..128 {
        if eval_sum(hi) >= target {
            break;
        }
        hi *= 2.0;
    }

    for _ in 0..96 {
        let mid = 0.5 * (lo + hi);
        if eval_sum(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lambda = 0.5 * (lo + hi);

    let mut out = vec![0.0f32; n];
    let mut last_interior = None;
    let mut sum_out = 0.0f64;
    for i in 0..n {
        let val = (lambda * (weights[i] as f64)).clamp(mins[i] as f64, maxs[i] as f64) as f32;
        if val > mins[i] && val < maxs[i] {
            last_interior = Some(i);
        }
        out[i] = val;
        sum_out += val as f64;
    }

    if let Some(idx) = last_interior {
        let residual = (target - sum_out) as f32;
        if residual.is_finite() {
            out[idx] = (out[idx] + residual).clamp(mins[idx], maxs[idx]);
        }
    }
    out
}

/// Distributes `avail_width` across active stretch columns proportionally to
/// their weights using exact bounded water-filling to honor per-column
/// `min_width` and `width_max` constraints.
///
/// Fixed columns and disabled/hidden columns are left untouched. When
/// constraints allow, the returned sum equals `avail_width`.
///
/// Returns the total width assigned across all active stretch columns.
pub fn distribute_stretch_weights(columns: &mut [ColumnLayoutSpec], avail_width: f32) -> f32 {
    let budget = sanitize_non_neg(avail_width);
    let active: Vec<usize> = columns
        .iter()
        .enumerate()
        .filter_map(|(idx, col)| (col.is_active_for_layout() && col.is_stretch).then_some(idx))
        .collect();

    if active.is_empty() {
        return 0.0;
    }

    let weights: Vec<f32> = active
        .iter()
        .map(|&idx| effective_stretch_weight(&columns[idx]))
        .collect();
    let mins: Vec<f32> = active
        .iter()
        .map(|&idx| sanitize_non_neg(columns[idx].min_width))
        .collect();
    let maxs: Vec<f32> = active
        .iter()
        .enumerate()
        .map(|(slot, &idx)| resolve_column_max_cap(columns[idx].width_max).max(mins[slot]))
        .collect();

    let assigned = solve_bounded_water_fill(&weights, &mins, &maxs, budget);
    let mut total = 0.0f32;
    for (slot, &col_idx) in active.iter().enumerate() {
        columns[col_idx].width_given = assigned[slot];
        total += assigned[slot];
    }
    total
}

// ---------------------------------------------------------------------------
// Minimum & auto column width calculations
// ---------------------------------------------------------------------------

/// Computes minimum widths for every column in `columns`, matching Dear ImGui's
/// `MinColumnWidth` calculation (`max(4.0, cell_padding_x * 2.0)` plus sort
/// indicator allowance on sortable header columns).
///
/// Disabled/hidden columns receive `min_width = 0.0`. Explicit finite
/// `width_max` values smaller than the computed floor clamp `min_width` so the
/// invariant `min_width <= width_max` always holds.
///
/// Returns the sum of `min_width` across all active (enabled & visible) columns.
pub fn calc_min_column_widths(
    columns: &mut [ColumnLayoutSpec],
    cell_padding_x: f32,
    font_size: f32,
    flags: TableFlags,
) -> f32 {
    let pad_x = sanitize_non_neg(cell_padding_x);
    let fsize = sanitize_non_neg(font_size);
    let base_min = (pad_x * 2.0).max(TABLE_MIN_COLUMN_WIDTH_FLOOR);
    let sortable = flags.contains(TableFlags::SORTABLE);

    let mut total_min = 0.0f32;
    for col in columns.iter_mut() {
        if !col.is_active_for_layout() {
            col.min_width = 0.0;
            continue;
        }
        let mut floor = base_min;
        if sortable
            && !col.flags.contains(TableColumnFlags::NO_SORT)
            && !col.flags.contains(TableColumnFlags::NO_HEADER_LABEL)
            && !col.flags.contains(TableColumnFlags::NO_HEADER_WIDTH)
            && fsize > 0.0
        {
            floor = floor.max(pad_x * 2.0 + fsize * 0.75);
        }
        let max_w = resolve_column_max_cap(col.width_max);
        col.min_width = floor.min(max_w);
        total_min += col.min_width;
    }
    total_min
}

/// Computes the auto-fitted width for a single column (1:1 port of
/// `ImGui::TableGetColumnWidthAuto`).
#[inline]
pub fn calc_column_auto_width(
    col: &ColumnLayoutSpec,
    cell_padding_x: f32,
    table_flags: TableFlags,
) -> f32 {
    let content = col.effective_content_width(true);
    let padding = sanitize_non_neg(cell_padding_x) * 2.0;
    let mut width = content + padding;

    if col.flags.contains(TableColumnFlags::WIDTH_FIXED)
        && col.init_stretch_weight_or_width.is_finite()
        && col.init_stretch_weight_or_width > 0.0
        && !table_flags.contains(TableFlags::RESIZABLE)
    {
        width = width.max(col.init_stretch_weight_or_width);
    }

    let min_w = sanitize_non_neg(col.min_width);
    let max_w = resolve_column_max_cap(col.width_max).max(min_w);
    width.clamp(min_w, max_w)
}

/// Applies auto-fit width to a single column (1:1 port of
/// `ImGui::TableSetColumnWidthAutoSingle`).
///
/// For stretch columns, updates the column's `stretch_weight` proportionally
/// relative to its previous width when other active stretch columns exist.
/// Returns `None` if `column_idx` is out of bounds or disabled.
pub fn set_column_width_auto_single(
    columns: &mut [ColumnLayoutSpec],
    column_idx: usize,
    cell_padding_x: f32,
    table_flags: TableFlags,
) -> Option<f32> {
    let col = columns.get(column_idx)?;
    if !col.is_enabled {
        return None;
    }

    let auto_w = calc_column_auto_width(col, cell_padding_x, table_flags);
    let old_w = col.width_given;
    let is_stretch = col.is_stretch;

    let col_mut = &mut columns[column_idx];
    col_mut.width_auto = auto_w;
    col_mut.width_request = auto_w;
    col_mut.auto_fit_queue = false;
    col_mut.is_preserve_width_auto = false;
    col_mut.manually_resized = false;

    if is_stretch {
        let mut other_stretch_w = 0.0f32;
        let mut other_weight = 0.0f32;
        for (idx, other) in columns.iter().enumerate() {
            if idx != column_idx && other.is_active_for_layout() && other.is_stretch {
                other_stretch_w += sanitize_non_neg(other.width_given);
                other_weight += effective_stretch_weight(other);
            }
        }
        if other_stretch_w > TABLE_STRETCH_EPSILON && other_weight > TABLE_STRETCH_EPSILON {
            columns[column_idx].stretch_weight = auto_w * (other_weight / other_stretch_w);
            normalize_stretch_weights(columns);
        } else if old_w > TABLE_STRETCH_EPSILON {
            columns[column_idx].stretch_weight =
                effective_stretch_weight(&columns[column_idx]) * (auto_w / old_w);
            normalize_stretch_weights(columns);
        }
    }

    columns[column_idx].width_given = auto_w;
    Some(auto_w)
}

/// Applies auto-fit width to all enabled columns (1:1 port of
/// `ImGui::TableSetColumnWidthAutoAll`).
///
/// Fixed columns receive their auto width directly. When stretch columns are
/// present and `avail_width > 0.0`, their weights are derived from their auto
/// widths and distributed across the remaining space after fixed columns.
///
/// Returns the total width of all active (enabled & visible) columns.
pub fn set_column_width_auto_all(
    columns: &mut [ColumnLayoutSpec],
    cell_padding_x: f32,
    avail_width: f32,
    table_flags: TableFlags,
) -> f32 {
    let mut fixed_total = 0.0f32;
    let mut has_stretch = false;

    for col in columns.iter_mut() {
        if !col.is_enabled {
            continue;
        }
        let auto_w = calc_column_auto_width(col, cell_padding_x, table_flags);
        col.width_auto = auto_w;
        col.width_request = auto_w;
        col.auto_fit_queue = false;
        col.is_preserve_width_auto = false;
        col.manually_resized = false;

        if col.is_stretch {
            has_stretch = true;
            col.stretch_weight = auto_w.max(TABLE_STRETCH_EPSILON);
            col.width_given = auto_w;
        } else {
            col.width_given = auto_w;
            if col.is_visible {
                fixed_total += auto_w;
            }
        }
    }

    let budget = sanitize_non_neg(avail_width);
    if has_stretch && budget > 0.0 {
        normalize_stretch_weights(columns);
        let remaining = (budget - fixed_total).max(0.0);
        distribute_stretch_weights(columns, remaining);
    }

    columns
        .iter()
        .filter(|c| c.is_active_for_layout())
        .map(|c| c.width_given)
        .sum()
}

// ---------------------------------------------------------------------------
// Max width & interactive resizing (TableGetMaxColumnWidth / TableSetColumnWidth)
// ---------------------------------------------------------------------------

/// Computes the maximum allowable width for `column_idx` matching Dear ImGui's
/// `ImGui::TableGetMaxColumnWidth`.
///
/// - When `TableFlags::SCROLL_X` is set and the column is **not** frozen, the
///   column may grow unboundedly (capped only by any finite `col.width_max`).
/// - When `TableFlags::SCROLL_X` is set and the column **is** frozen, it must
///   leave space for the other frozen columns plus [`TABLE_MIN_UNFROZEN_WIDTH`].
/// - In non-scrolling tables, columns to the left (in display order) retain
///   their current `width_given`, while resizable columns to the right may
///   shrink down to their `min_width`.
pub fn table_get_max_column_width(
    columns: &[ColumnLayoutSpec],
    column_idx: usize,
    avail_width: f32,
    flags: TableFlags,
    freeze_cols: usize,
    inner_borders_padding: f32,
) -> f32 {
    let Some(target) = columns.get(column_idx) else {
        return 0.0;
    };
    if !target.is_active_for_layout() {
        return 0.0;
    }

    let min_w = sanitize_non_neg(target.min_width);
    let explicit_cap = resolve_column_max_cap(target.width_max);
    let scroll_x = flags.contains(TableFlags::SCROLL_X);
    let is_frozen = target.display_order < freeze_cols;

    if scroll_x && !is_frozen {
        return explicit_cap.max(min_w);
    }

    let budget = (sanitize_non_neg(avail_width) - sanitize_non_neg(inner_borders_padding)).max(0.0);
    let policy = SizingPolicy::from_table_flags(flags, columns.len());
    let target_order = target.display_order;

    let max_width = if scroll_x && is_frozen {
        let mut other_frozen = 0.0f32;
        for (idx, col) in columns.iter().enumerate() {
            if idx == column_idx || !col.is_active_for_layout() {
                continue;
            }
            if col.display_order < freeze_cols {
                let reserve = if col.display_order < target_order {
                    sanitize_non_neg(col.width_given)
                } else if col.flags.contains(TableColumnFlags::NO_RESIZE) {
                    sanitize_non_neg(col.width_given)
                } else {
                    sanitize_non_neg(col.min_width)
                };
                other_frozen += reserve;
            }
        }
        budget - other_frozen - TABLE_MIN_UNFROZEN_WIDTH
    } else if policy == SizingPolicy::FixedSame {
        let mut resizable_count = 0usize;
        let mut non_resizable_width = 0.0f32;
        for col in columns {
            if !col.is_active_for_layout() {
                continue;
            }
            if col.flags.contains(TableColumnFlags::NO_RESIZE) {
                non_resizable_width += sanitize_non_neg(col.width_given);
            } else {
                resizable_count += 1;
            }
        }
        if resizable_count > 0 {
            (budget - non_resizable_width) / (resizable_count as f32)
        } else {
            sanitize_non_neg(target.width_given)
        }
    } else if policy == SizingPolicy::FixedFit {
        // Non-scrolling FixedFit allows columns to grow up to available space
        // minus all other active columns' minimums (or fixed widths).
        let mut other_reserve = 0.0f32;
        for (idx, col) in columns.iter().enumerate() {
            if idx == column_idx || !col.is_active_for_layout() {
                continue;
            }
            other_reserve += if col.flags.contains(TableColumnFlags::NO_RESIZE) {
                sanitize_non_neg(col.width_given)
            } else {
                sanitize_non_neg(col.min_width)
            };
        }
        budget - other_reserve
    } else {
        // StretchProp / StretchSame without ScrollX:
        // Left columns preserve current width_given; right resizable columns
        // may shrink down to min_width.
        let mut left_total = 0.0f32;
        let mut right_reserve = 0.0f32;
        for (idx, col) in columns.iter().enumerate() {
            if idx == column_idx || !col.is_active_for_layout() {
                continue;
            }
            if col.display_order < target_order {
                left_total += sanitize_non_neg(col.width_given);
            } else if col.flags.contains(TableColumnFlags::NO_RESIZE) || !col.is_stretch {
                right_reserve += sanitize_non_neg(col.width_given);
            } else {
                right_reserve += sanitize_non_neg(col.min_width);
            }
        }
        budget - left_total - right_reserve
    };

    max_width.min(explicit_cap).max(min_w)
}

/// Resizes `column_idx` to `new_width` according to `policy` (1:1 port of
/// `ImGui::TableSetColumnWidth` sizing branches).
///
/// - [`SizingPolicy::FixedFit`]: sets only the target column; if non-scrolling
///   with trailing explicit stretch columns, they absorb the delta.
/// - [`SizingPolicy::FixedSame`]: updates every active resizable column to the
///   same target width (individually clamped to `[min_width, width_max]`).
/// - [`SizingPolicy::StretchProp`]: gives the target column `target` and
///   absorbs `-delta` sequentially across right resizable stretch neighbors
///   (falling back to left neighbors when resizing the last column), then
///   re-normalizes `stretch_weight`.
/// - [`SizingPolicy::StretchSame`]: gives the target column `target`, keeps
///   left columns unchanged, and redistributes remaining space equally across
///   right resizable stretch columns via water-filling, then re-normalizes
///   `stretch_weight`.
///
/// Returns the actual clamped width achieved by `column_idx` (or `0.0` if out
/// of bounds / inactive).
#[allow(clippy::too_many_arguments)]
pub fn resize_column_with_policy(
    columns: &mut [ColumnLayoutSpec],
    column_idx: usize,
    new_width: f32,
    avail_width: f32,
    policy: SizingPolicy,
    flags: TableFlags,
    freeze_cols: usize,
    inner_borders_padding: f32,
) -> f32 {
    if column_idx >= columns.len() || !columns[column_idx].is_active_for_layout() {
        return 0.0;
    }
    let old_width = sanitize_non_neg(columns[column_idx].width_given);
    if columns[column_idx]
        .flags
        .contains(TableColumnFlags::NO_RESIZE)
    {
        return old_width;
    }
    if !new_width.is_finite() {
        return old_width;
    }

    // Ensure policy bits in flags agree with the explicit policy parameter so
    // `table_get_max_column_width` matches the caller's chosen branch.
    let effective_flags = TableFlags::from_bits_retain(
        (flags.bits() & !TableFlags::SIZING_MASK.bits()) | policy.to_table_flags().bits(),
    );

    let min_w = sanitize_non_neg(columns[column_idx].min_width);
    let max_w = table_get_max_column_width(
        columns,
        column_idx,
        avail_width,
        effective_flags,
        freeze_cols,
        inner_borders_padding,
    );
    let target = new_width.clamp(min_w, max_w.max(min_w));
    let delta = target - old_width;
    let target_order = columns[column_idx].display_order;
    let budget = (sanitize_non_neg(avail_width) - sanitize_non_neg(inner_borders_padding)).max(0.0);
    let scroll_x = effective_flags.contains(TableFlags::SCROLL_X);

    columns[column_idx].manually_resized = true;

    match policy {
        SizingPolicy::FixedFit => {
            columns[column_idx].width_given = target;
            columns[column_idx].width_request = target;
            columns[column_idx].width_auto = 0.0;

            if !scroll_x {
                let order = sorted_display_indices(columns);
                let has_right_stretch = order.iter().any(|&idx| {
                    idx != column_idx
                        && columns[idx].display_order > target_order
                        && columns[idx].is_active_for_layout()
                        && columns[idx].is_stretch
                        && !columns[idx].flags.contains(TableColumnFlags::NO_RESIZE)
                });
                if has_right_stretch {
                    let fixed_and_left: f32 = columns
                        .iter()
                        .filter(|c| c.is_active_for_layout() && !c.is_stretch)
                        .map(|c| sanitize_non_neg(c.width_given))
                        .sum();
                    distribute_stretch_weights(columns, (budget - fixed_and_left).max(0.0));
                }
            }
        }
        SizingPolicy::FixedSame => {
            for col in columns.iter_mut() {
                if !col.is_active_for_layout() || col.flags.contains(TableColumnFlags::NO_RESIZE) {
                    continue;
                }
                let cmin = sanitize_non_neg(col.min_width);
                let cmax = resolve_column_max_cap(col.width_max).max(cmin);
                let w = target.clamp(cmin, cmax);
                col.width_given = w;
                col.width_request = w;
                col.width_auto = 0.0;
                col.manually_resized = true;
            }
        }
        SizingPolicy::StretchProp => {
            columns[column_idx].width_given = target;
            columns[column_idx].width_request = target;

            if !scroll_x && delta.abs() > TABLE_STRETCH_EPSILON {
                let order = sorted_display_indices(columns);
                let right_neighbors: Vec<usize> = order
                    .iter()
                    .copied()
                    .filter(|&idx| {
                        idx != column_idx
                            && columns[idx].display_order > target_order
                            && columns[idx].is_active_for_layout()
                            && columns[idx].is_stretch
                            && !columns[idx].flags.contains(TableColumnFlags::NO_RESIZE)
                    })
                    .collect();

                let mut remaining_absorb = -delta;
                if !right_neighbors.is_empty() {
                    absorb_delta_sequential(columns, &right_neighbors, &mut remaining_absorb);
                } else {
                    let left_neighbors: Vec<usize> = order
                        .iter()
                        .copied()
                        .rev()
                        .filter(|&idx| {
                            idx != column_idx
                                && columns[idx].display_order < target_order
                                && columns[idx].is_active_for_layout()
                                && columns[idx].is_stretch
                                && !columns[idx].flags.contains(TableColumnFlags::NO_RESIZE)
                        })
                        .collect();
                    absorb_delta_sequential(columns, &left_neighbors, &mut remaining_absorb);
                }
            }

            sync_stretch_weights_from_widths(columns);
        }
        SizingPolicy::StretchSame => {
            columns[column_idx].width_given = target;
            columns[column_idx].width_request = target;

            if !scroll_x {
                let order = sorted_display_indices(columns);
                let right_resizable: Vec<usize> = order
                    .iter()
                    .copied()
                    .filter(|&idx| {
                        idx != column_idx
                            && columns[idx].display_order > target_order
                            && columns[idx].is_active_for_layout()
                            && columns[idx].is_stretch
                            && !columns[idx].flags.contains(TableColumnFlags::NO_RESIZE)
                    })
                    .collect();

                if !right_resizable.is_empty() {
                    let mut fixed_other = 0.0f32;
                    for (idx, col) in columns.iter().enumerate() {
                        if idx == column_idx || !col.is_active_for_layout() {
                            continue;
                        }
                        if !right_resizable.contains(&idx) {
                            fixed_other += sanitize_non_neg(col.width_given);
                        }
                    }
                    let remaining = (budget - target - fixed_other).max(0.0);
                    distribute_equal_subset(columns, &right_resizable, remaining);
                } else if delta.abs() > TABLE_STRETCH_EPSILON {
                    let left_resizable: Vec<usize> = order
                        .iter()
                        .copied()
                        .filter(|&idx| {
                            idx != column_idx
                                && columns[idx].display_order < target_order
                                && columns[idx].is_active_for_layout()
                                && columns[idx].is_stretch
                                && !columns[idx].flags.contains(TableColumnFlags::NO_RESIZE)
                        })
                        .collect();
                    if !left_resizable.is_empty() {
                        let mut fixed_other = 0.0f32;
                        for (idx, col) in columns.iter().enumerate() {
                            if idx == column_idx || !col.is_active_for_layout() {
                                continue;
                            }
                            if !left_resizable.contains(&idx) {
                                fixed_other += sanitize_non_neg(col.width_given);
                            }
                        }
                        let remaining = (budget - target - fixed_other).max(0.0);
                        distribute_equal_subset(columns, &left_resizable, remaining);
                    }
                }
            }

            sync_stretch_weights_from_widths(columns);
        }
    }

    columns[column_idx].width_given
}

/// Absorbs `remaining_absorb` (positive = grow neighbors, negative = shrink
/// neighbors) sequentially along `neighbors`, clamping each to `[min_width, width_max]`.
fn absorb_delta_sequential(
    columns: &mut [ColumnLayoutSpec],
    neighbors: &[usize],
    remaining_absorb: &mut f32,
) {
    for &idx in neighbors {
        if remaining_absorb.abs() <= TABLE_STRETCH_EPSILON {
            break;
        }
        let col = &mut columns[idx];
        let min_w = sanitize_non_neg(col.min_width);
        let max_w = resolve_column_max_cap(col.width_max).max(min_w);
        let cur = sanitize_non_neg(col.width_given);
        let desired = (cur + *remaining_absorb).clamp(min_w, max_w);
        let applied = desired - cur;
        col.width_given = desired;
        col.width_request = desired;
        *remaining_absorb -= applied;
    }
}

/// Distributes `budget` equally across the column indices in `subset` with
/// water-filling clamps for `min_width` and `width_max`.
fn distribute_equal_subset(columns: &mut [ColumnLayoutSpec], subset: &[usize], budget: f32) {
    if subset.is_empty() {
        return;
    }
    let weights = vec![1.0f32; subset.len()];
    let mins: Vec<f32> = subset
        .iter()
        .map(|&idx| sanitize_non_neg(columns[idx].min_width))
        .collect();
    let maxs: Vec<f32> = subset
        .iter()
        .enumerate()
        .map(|(slot, &idx)| resolve_column_max_cap(columns[idx].width_max).max(mins[slot]))
        .collect();
    let assigned = solve_bounded_water_fill(&weights, &mins, &maxs, sanitize_non_neg(budget));
    for (slot, &col_idx) in subset.iter().enumerate() {
        columns[col_idx].width_given = assigned[slot];
        columns[col_idx].width_request = assigned[slot];
    }
}

/// Re-derives stretch weights from current `width_given` values and normalizes.
fn sync_stretch_weights_from_widths(columns: &mut [ColumnLayoutSpec]) {
    let mut any = false;
    for col in columns.iter_mut() {
        if col.is_active_for_layout() && col.is_stretch {
            col.stretch_weight = sanitize_non_neg(col.width_given).max(TABLE_STRETCH_EPSILON);
            any = true;
        }
    }
    if any {
        normalize_stretch_weights(columns);
    }
}

// ---------------------------------------------------------------------------
// Clamp total width
// ---------------------------------------------------------------------------

/// Shrinks active columns proportionally to their available slack
/// (`width_given - min_width`) so that their combined width does not exceed
/// `max_total_width`, while never shrinking any column below its `min_width`.
///
/// If the sum is already `<= max_total_width`, columns are left unchanged.
/// Returns the resulting total width of all active columns.
pub fn clamp_column_widths_to_total(
    columns: &mut [ColumnLayoutSpec],
    max_total_width: f32,
) -> f32 {
    let cap = sanitize_non_neg(max_total_width);
    let active: Vec<usize> = columns
        .iter()
        .enumerate()
        .filter_map(|(idx, col)| col.is_active_for_layout().then_some(idx))
        .collect();

    if active.is_empty() {
        return 0.0;
    }

    let current_total: f32 = active
        .iter()
        .map(|&idx| sanitize_non_neg(columns[idx].width_given))
        .sum();
    if current_total <= cap {
        return current_total;
    }

    let excess = current_total - cap;
    let total_slack: f32 = active
        .iter()
        .map(|&idx| {
            let col = &columns[idx];
            (sanitize_non_neg(col.width_given) - sanitize_non_neg(col.min_width)).max(0.0)
        })
        .sum();

    if total_slack <= TABLE_STRETCH_EPSILON {
        return current_total;
    }

    if excess >= total_slack {
        let mut min_sum = 0.0f32;
        for &idx in &active {
            let min_w = sanitize_non_neg(columns[idx].min_width);
            if columns[idx].width_given > min_w {
                columns[idx].width_given = min_w;
            }
            min_sum += sanitize_non_neg(columns[idx].width_given);
        }
        return min_sum;
    }

    // Proportional shrink with last-slack rounding compensation.
    let mut last_slack_idx = None;
    for &idx in &active {
        let slack = sanitize_non_neg(columns[idx].width_given)
            - sanitize_non_neg(columns[idx].min_width);
        if slack > TABLE_STRETCH_EPSILON {
            last_slack_idx = Some(idx);
        }
    }

    let mut shrunk_so_far = 0.0f32;
    let mut new_total = 0.0f32;
    for &idx in &active {
        let col = &mut columns[idx];
        let cur = sanitize_non_neg(col.width_given);
        let min_w = sanitize_non_neg(col.min_width);
        let slack = (cur - min_w).max(0.0);

        if slack <= TABLE_STRETCH_EPSILON {
            new_total += cur;
            continue;
        }

        let shrink = if Some(idx) == last_slack_idx {
            (excess - shrunk_so_far).clamp(0.0, slack)
        } else {
            (excess * (slack / total_slack)).clamp(0.0, slack)
        };
        let next_w = cur - shrink;
        col.width_given = next_w;
        shrunk_so_far += shrink;
        new_total += next_w;
    }

    new_total
}

// ---------------------------------------------------------------------------
// Border line calculation (TableDrawBorders)
// ---------------------------------------------------------------------------

/// Computes all visible outer, inner-vertical, inner-horizontal, header,
/// frozen-divider, and active-resize border lines for a table (matching Dear
/// ImGui's `TableDrawBorders` rules).
///
/// Returns an empty `Vec` when `spec.outer_rect` has zero or negative area.
pub fn calc_border_lines(columns: &[ColumnLayoutSpec], spec: &TableBorderSpec) -> Vec<BorderLine> {
    if spec.outer_rect.width() <= 0.0 || spec.outer_rect.height() <= 0.0 {
        return Vec::new();
    }

    let thickness = sanitize_non_neg(spec.border_thickness);
    let flags = spec.flags;
    let outer = spec.outer_rect;
    let mut lines = Vec::new();

    // Outer borders.
    if flags.contains(TableFlags::BORDERS_OUTER_H) {
        lines.push(BorderLine {
            kind: BorderKind::OuterTop,
            p1: Vec2::new(outer.min.x, outer.min.y),
            p2: Vec2::new(outer.max.x, outer.min.y),
            thickness,
            is_strong: true,
            is_frozen_divider: false,
            column_index: None,
        });
        lines.push(BorderLine {
            kind: BorderKind::OuterBottom,
            p1: Vec2::new(outer.min.x, outer.max.y),
            p2: Vec2::new(outer.max.x, outer.max.y),
            thickness,
            is_strong: true,
            is_frozen_divider: false,
            column_index: None,
        });
    }

    if flags.contains(TableFlags::BORDERS_OUTER_V) {
        lines.push(BorderLine {
            kind: BorderKind::OuterLeft,
            p1: Vec2::new(outer.min.x, outer.min.y),
            p2: Vec2::new(outer.min.x, outer.max.y),
            thickness,
            is_strong: true,
            is_frozen_divider: false,
            column_index: None,
        });
        lines.push(BorderLine {
            kind: BorderKind::OuterRight,
            p1: Vec2::new(outer.max.x, outer.min.y),
            p2: Vec2::new(outer.max.x, outer.max.y),
            thickness,
            is_strong: true,
            is_frozen_divider: false,
            column_index: None,
        });
    }

    // Header separator line.
    if spec.has_header_row
        && (flags.contains(TableFlags::BORDERS_INNER_H)
            || flags.contains(TableFlags::BORDERS_OUTER_H)
            || spec.freeze_rows > 0)
    {
        let hy = spec.header_bottom_y.clamp(outer.min.y, outer.max.y);
        let is_frozen = spec.freeze_rows > 0;
        lines.push(BorderLine {
            kind: BorderKind::HeaderSeparator,
            p1: Vec2::new(outer.min.x, hy),
            p2: Vec2::new(outer.max.x, hy),
            thickness,
            is_strong: is_frozen,
            is_frozen_divider: is_frozen,
            column_index: None,
        });
    }

    // Inner horizontal row borders.
    let draw_inner_h = flags.contains(TableFlags::BORDERS_INNER_H);
    for (row_idx, &ry) in spec.row_y_positions.iter().enumerate() {
        let is_frozen_divider = spec.freeze_rows > 0 && row_idx + 1 == spec.freeze_rows;
        if !draw_inner_h && !is_frozen_divider {
            continue;
        }
        if ry <= outer.min.y || ry >= outer.max.y {
            continue;
        }
        lines.push(BorderLine {
            kind: BorderKind::InnerHorizontal { row_index: row_idx },
            p1: Vec2::new(outer.min.x, ry),
            p2: Vec2::new(outer.max.x, ry),
            thickness,
            is_strong: is_frozen_divider,
            is_frozen_divider,
            column_index: None,
        });
    }

    // Inner vertical column borders (in visual display order).
    let draw_inner_v = flags.contains(TableFlags::BORDERS_INNER_V);
    let suppress_body_v = flags.contains(TableFlags::NO_BORDERS_IN_BODY)
        || (flags.contains(TableFlags::NO_BORDERS_IN_BODY_UNTIL_RESIZE) && !spec.is_resized_once);

    let active_order: Vec<usize> = sorted_display_indices(columns)
        .into_iter()
        .filter(|&idx| columns[idx].is_active_for_layout())
        .collect();

    if active_order.len() > 1 {
        let header_y2 = if spec.has_header_row {
            spec.header_bottom_y.clamp(outer.min.y, outer.max.y)
        } else {
            outer.min.y
        };

        for (pos, &col_idx) in active_order.iter().enumerate() {
            // No inner separator after the last visible column.
            if pos + 1 == active_order.len() {
                continue;
            }
            let col = &columns[col_idx];
            let x = col.max_x;
            let is_frozen_divider = spec.freeze_cols > 0 && pos + 1 == spec.freeze_cols;
            let is_active_resize = spec.active_resize_column == Some(col_idx);

            if !draw_inner_v && !is_frozen_divider && !is_active_resize {
                continue;
            }

            let y1 = outer.min.y;
            let y2 = if is_frozen_divider || is_active_resize {
                outer.max.y
            } else if suppress_body_v {
                if spec.has_header_row {
                    header_y2
                } else {
                    continue;
                }
            } else if spec.is_in_body {
                outer.max.y
            } else {
                header_y2
            };

            if y2 <= y1 {
                continue;
            }
            if x < outer.min.x || x > outer.max.x {
                continue;
            }

            lines.push(BorderLine {
                kind: BorderKind::InnerVertical {
                    column_index: col_idx,
                },
                p1: Vec2::new(x, y1),
                p2: Vec2::new(x, y2),
                thickness,
                is_strong: is_frozen_divider || is_active_resize,
                is_frozen_divider,
                column_index: Some(col_idx),
            });
        }
    }

    lines
}

// ---------------------------------------------------------------------------
// TableLayoutSolver (TableUpdateLayout orchestrator)
// ---------------------------------------------------------------------------

/// High-level table layout solver matching Dear ImGui's `TableUpdateLayout`
/// pass on pure data structures.
#[derive(Clone, Debug)]
pub struct TableLayoutSolver {
    pub flags: TableFlags,
    pub cell_padding_x: f32,
    pub outer_padding_x: f32,
    pub font_size: f32,
    pub freeze_cols: usize,
    pub freeze_rows: usize,
    pub border_thickness: f32,
    pub outer_rect: Rect,
    pub inner_rect: Rect,
    pub columns: Vec<ColumnLayoutSpec>,
    pub display_order_to_index: Vec<usize>,
    pub min_column_width: f32,
    pub total_content_width: f32,
    pub is_resized_once: bool,
    pub active_resize_column: Option<usize>,
}

impl TableLayoutSolver {
    /// Creates a new layout solver for `flags` and `columns`.
    pub fn new(flags: TableFlags, mut columns: Vec<ColumnLayoutSpec>) -> Self {
        // Assign sequential display orders if every column still has default 0.
        if columns.len() > 1 && columns.iter().all(|c| c.display_order == 0) {
            for (idx, col) in columns.iter_mut().enumerate() {
                col.display_order = idx;
            }
        }
        let order = sorted_display_indices(&columns);
        Self {
            flags,
            cell_padding_x: 4.0,
            outer_padding_x: 0.0,
            font_size: 13.0,
            freeze_cols: 0,
            freeze_rows: 0,
            border_thickness: TABLE_LAYOUT_BORDER_THICKNESS,
            outer_rect: Rect::ZERO,
            inner_rect: Rect::ZERO,
            columns,
            display_order_to_index: order,
            min_column_width: TABLE_MIN_COLUMN_WIDTH_FLOOR,
            total_content_width: 0.0,
            is_resized_once: false,
            active_resize_column: None,
        }
    }

    /// Configures horizontal cell padding, outer padding, and font size.
    #[inline]
    pub fn with_padding(
        mut self,
        cell_padding_x: f32,
        outer_padding_x: f32,
        font_size: f32,
    ) -> Self {
        self.cell_padding_x = sanitize_non_neg(cell_padding_x);
        self.outer_padding_x = sanitize_non_neg(outer_padding_x);
        self.font_size = sanitize_non_neg(font_size);
        self
    }

    /// Configures frozen column and row counts.
    #[inline]
    pub fn with_freeze(mut self, freeze_cols: usize, freeze_rows: usize) -> Self {
        self.freeze_cols = freeze_cols;
        self.freeze_rows = freeze_rows;
        self
    }

    /// Sets outer and inner table geometry rectangles.
    #[inline]
    pub fn with_rects(mut self, outer_rect: Rect, inner_rect: Rect) -> Self {
        self.outer_rect = outer_rect;
        self.inner_rect = inner_rect;
        self
    }

    /// Returns the decoded sizing policy for this table.
    #[inline]
    pub fn sizing_policy(&self) -> SizingPolicy {
        SizingPolicy::from_table_flags(self.flags, self.columns.len())
    }

    /// Recomputes `display_order_to_index` from each column's `display_order`.
    pub fn rebuild_display_order(&mut self) {
        self.display_order_to_index = sorted_display_indices(&self.columns);
    }

    /// Returns the number of enabled and visible columns.
    #[inline]
    pub fn active_column_count(&self) -> usize {
        self.columns
            .iter()
            .filter(|c| c.is_active_for_layout())
            .count()
    }

    /// Returns the total horizontal width reserved for inner vertical borders.
    #[inline]
    pub fn inner_borders_padding(&self) -> f32 {
        if !self.flags.contains(TableFlags::BORDERS_INNER_V) {
            return 0.0;
        }
        let count = self.active_column_count();
        if count <= 1 {
            0.0
        } else {
            ((count - 1) as f32) * sanitize_non_neg(self.border_thickness)
        }
    }

    /// Resolves `col.is_stretch` for every column from explicit column flags
    /// and the table's [`SizingPolicy`].
    pub fn resolve_column_sizing_modes(&mut self) {
        let policy_stretch = self.sizing_policy().is_stretch();
        for col in &mut self.columns {
            if col.flags.contains(TableColumnFlags::WIDTH_FIXED) {
                col.is_stretch = false;
            } else if col.flags.contains(TableColumnFlags::WIDTH_STRETCH) {
                col.is_stretch = true;
            } else {
                col.is_stretch = policy_stretch;
            }
        }
    }

    /// Runs a complete table layout pass for `avail_width` pixels.
    ///
    /// Computes minimum widths, initializes fixed and stretch column widths,
    /// distributes remaining width across stretch columns, clamps non-scrolling
    /// tables to `avail_width`, and updates per-column coordinates and clip rects.
    pub fn solve(&mut self, avail_width: f32) {
        self.rebuild_display_order();
        self.resolve_column_sizing_modes();
        let policy = self.sizing_policy();

        let _ = calc_min_column_widths(
            &mut self.columns,
            self.cell_padding_x,
            self.font_size,
            self.flags,
        );
        self.min_column_width = (self.cell_padding_x * 2.0).max(TABLE_MIN_COLUMN_WIDTH_FLOOR);

        let outer_pad = sanitize_non_neg(self.outer_padding_x);
        let border_pad = self.inner_borders_padding();
        let work_avail = (sanitize_non_neg(avail_width) - outer_pad * 2.0 - border_pad).max(0.0);

        // Pass 1: resolve fixed columns and seed unset stretch weights.
        let mut fixed_total = 0.0f32;
        let mut has_stretch = false;
        let mut uniform_fixed_w = 0.0f32;

        if policy == SizingPolicy::FixedSame {
            for col in &self.columns {
                if !col.is_active_for_layout() || col.is_stretch {
                    continue;
                }
                let candidate = if col.width_request > 0.0 {
                    col.width_request
                } else if col.init_stretch_weight_or_width > 0.0 {
                    col.init_stretch_weight_or_width
                } else {
                    calc_column_auto_width(col, self.cell_padding_x, self.flags)
                };
                uniform_fixed_w = uniform_fixed_w.max(candidate);
            }
        }

        for col in &mut self.columns {
            if !col.is_active_for_layout() {
                col.width_given = 0.0;
                continue;
            }
            if col.is_stretch {
                has_stretch = true;
                if col.auto_fit_queue {
                    let auto_w = calc_column_auto_width(col, self.cell_padding_x, self.flags);
                    col.width_auto = auto_w;
                    col.stretch_weight = auto_w.max(TABLE_STRETCH_EPSILON);
                    col.auto_fit_queue = false;
                } else if !(col.stretch_weight.is_finite() && col.stretch_weight > 0.0) {
                    if col.init_stretch_weight_or_width.is_finite()
                        && col.init_stretch_weight_or_width > 0.0
                    {
                        col.stretch_weight = col.init_stretch_weight_or_width;
                    } else if policy == SizingPolicy::StretchProp {
                        let auto_w = calc_column_auto_width(col, self.cell_padding_x, self.flags);
                        col.width_auto = auto_w;
                        col.stretch_weight = auto_w.max(TABLE_STRETCH_EPSILON);
                    } else {
                        col.stretch_weight = 1.0;
                    }
                }
            } else {
                let raw_w = if col.auto_fit_queue {
                    let auto_w = calc_column_auto_width(col, self.cell_padding_x, self.flags);
                    col.width_auto = auto_w;
                    col.width_request = auto_w;
                    col.auto_fit_queue = false;
                    auto_w
                } else if policy == SizingPolicy::FixedSame && !col.manually_resized {
                    uniform_fixed_w
                } else if col.width_request.is_finite() && col.width_request > 0.0 {
                    col.width_request
                } else if col.init_stretch_weight_or_width.is_finite()
                    && col.init_stretch_weight_or_width > 0.0
                {
                    col.init_stretch_weight_or_width
                } else {
                    let auto_w = calc_column_auto_width(col, self.cell_padding_x, self.flags);
                    col.width_auto = auto_w;
                    auto_w
                };
                let min_w = sanitize_non_neg(col.min_width);
                let max_w = resolve_column_max_cap(col.width_max).max(min_w);
                col.width_given = raw_w.clamp(min_w, max_w);
                fixed_total += col.width_given;
            }
        }

        // Pass 2: distribute remaining space across stretch columns.
        if has_stretch {
            normalize_stretch_weights(&mut self.columns);
            let remaining = (work_avail - fixed_total).max(0.0);
            distribute_stretch_weights(&mut self.columns, remaining);
        }

        // Pass 3: clamp non-scrolling tables to work_avail.
        if !self.flags.contains(TableFlags::SCROLL_X) {
            clamp_column_widths_to_total(&mut self.columns, work_avail);
        }

        // Pass 4: lay out column X ranges and clip rectangles in display order.
        self.compute_column_rects();
        self.total_content_width = self.total_width() + outer_pad * 2.0 + border_pad;
    }

    /// Updates `min_x`, `max_x`, `work_min_x`, `work_max_x`, and `clip_rect` for
    /// all columns in display order using `inner_rect`.
    pub fn compute_column_rects(&mut self) {
        let mut cursor_x = self.inner_rect.min.x + sanitize_non_neg(self.outer_padding_x);
        let pad_x = sanitize_non_neg(self.cell_padding_x);
        let border_step = if self.flags.contains(TableFlags::BORDERS_INNER_V) {
            sanitize_non_neg(self.border_thickness)
        } else {
            0.0
        };
        let min_y = self.inner_rect.min.y;
        let max_y = self.inner_rect.max.y.max(min_y);

        let order = self.display_order_to_index.clone();
        let active_count = order
            .iter()
            .filter(|&&idx| self.columns[idx].is_active_for_layout())
            .count();
        let mut seen_active = 0usize;

        for idx in order {
            let col = &mut self.columns[idx];
            if !col.is_active_for_layout() {
                col.min_x = cursor_x;
                col.max_x = cursor_x;
                col.work_min_x = cursor_x;
                col.work_max_x = cursor_x;
                col.clip_rect = Rect::from_coords(cursor_x, min_y, cursor_x, max_y);
                continue;
            }
            let w = sanitize_non_neg(col.width_given);
            col.min_x = cursor_x;
            col.max_x = cursor_x + w;
            col.work_min_x = col.min_x + pad_x;
            col.work_max_x = (col.max_x - pad_x).max(col.work_min_x);
            col.clip_rect = Rect::from_coords(col.min_x, min_y, col.max_x, max_y);

            seen_active += 1;
            cursor_x = col.max_x;
            if seen_active < active_count {
                cursor_x += border_step;
            }
        }
    }

    /// Auto-fits a single column and recomputes column rectangles.
    pub fn set_column_width_auto_single(&mut self, column_idx: usize) -> Option<f32> {
        let result = set_column_width_auto_single(
            &mut self.columns,
            column_idx,
            self.cell_padding_x,
            self.flags,
        );
        if result.is_some() {
            self.compute_column_rects();
        }
        result
    }

    /// Auto-fits all enabled columns and recomputes column rectangles.
    pub fn set_column_width_auto_all(&mut self, avail_width: f32) -> f32 {
        let outer_pad = sanitize_non_neg(self.outer_padding_x);
        let work_avail =
            (sanitize_non_neg(avail_width) - outer_pad * 2.0 - self.inner_borders_padding())
                .max(0.0);
        let total = set_column_width_auto_all(
            &mut self.columns,
            self.cell_padding_x,
            work_avail,
            self.flags,
        );
        self.compute_column_rects();
        total
    }

    /// Resizes a single column using the solver's sizing policy and updates
    /// column coordinates.
    pub fn resize_column(&mut self, column_idx: usize, new_width: f32, avail_width: f32) -> f32 {
        let policy = self.sizing_policy();
        let border_pad = self.inner_borders_padding() + sanitize_non_neg(self.outer_padding_x) * 2.0;
        let achieved = resize_column_with_policy(
            &mut self.columns,
            column_idx,
            new_width,
            avail_width,
            policy,
            self.flags,
            self.freeze_cols,
            border_pad,
        );
        self.is_resized_once = true;
        self.compute_column_rects();
        achieved
    }

    /// Returns the maximum allowable width for `column_idx`.
    pub fn max_column_width(&self, column_idx: usize, avail_width: f32) -> f32 {
        let border_pad = self.inner_borders_padding() + sanitize_non_neg(self.outer_padding_x) * 2.0;
        table_get_max_column_width(
            &self.columns,
            column_idx,
            avail_width,
            self.flags,
            self.freeze_cols,
            border_pad,
        )
    }

    /// Returns the total width summed over all active columns (excluding borders
    /// and outer padding).
    #[inline]
    pub fn total_width(&self) -> f32 {
        self.columns
            .iter()
            .filter(|c| c.is_active_for_layout())
            .map(|c| sanitize_non_neg(c.width_given))
            .sum()
    }

    /// Generates geometric border lines for the current table state.
    pub fn border_lines(
        &self,
        row_y_positions: Vec<f32>,
        has_header_row: bool,
        header_bottom_y: f32,
        is_in_body: bool,
    ) -> Vec<BorderLine> {
        let spec = TableBorderSpec {
            outer_rect: self.outer_rect,
            inner_rect: self.inner_rect,
            row_y_positions,
            flags: self.flags,
            freeze_cols: self.freeze_cols,
            freeze_rows: self.freeze_rows,
            has_header_row,
            header_bottom_y,
            is_resized_once: self.is_resized_once,
            border_thickness: self.border_thickness,
            is_in_body,
            active_resize_column: self.active_resize_column,
        };
        calc_border_lines(&self.columns, &spec)
    }

    /// Hit-tests `pos` against resizable column borders, returning the declared
    /// index of the closest column whose right separator lies within
    /// `half_thickness`.
    pub fn hit_test_resize_border(&self, pos: Vec2, half_thickness: f32) -> Option<usize> {
        if !self.flags.contains(TableFlags::RESIZABLE) {
            return None;
        }
        if pos.y < self.outer_rect.min.y || pos.y > self.outer_rect.max.y {
            return None;
        }
        let half = sanitize_non_neg(half_thickness);
        let mut best: Option<(usize, f32)> = None;

        for &idx in &self.display_order_to_index {
            let col = &self.columns[idx];
            if !col.is_resizable(self.flags) {
                continue;
            }
            let dist = (pos.x - col.max_x).abs();
            if dist <= half && best.is_none_or(|(_, best_d)| dist < best_d) {
                best = Some((idx, dist));
            }
        }
        best.map(|(idx, _)| idx)
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-3;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() <= EPS
    }

    fn stretch_cols(weights: &[f32]) -> Vec<ColumnLayoutSpec> {
        weights
            .iter()
            .enumerate()
            .map(|(i, &w)| ColumnLayoutSpec::stretch(w).with_display_order(i))
            .collect()
    }

    #[test]
    fn sizing_policy_decoding_and_defaults() {
        assert_eq!(
            SizingPolicy::from_table_flags(TableFlags::NONE, 3),
            SizingPolicy::StretchSame
        );
        assert_eq!(
            SizingPolicy::from_table_flags(TableFlags::NONE, 1),
            SizingPolicy::FixedFit
        );
        assert_eq!(
            SizingPolicy::from_table_flags(TableFlags::SCROLL_X, 4),
            SizingPolicy::FixedFit
        );
        assert_eq!(
            SizingPolicy::from_table_flags(TableFlags::SIZING_FIXED_FIT, 3),
            SizingPolicy::FixedFit
        );
        assert_eq!(
            SizingPolicy::from_table_flags(TableFlags::SIZING_FIXED_SAME, 3),
            SizingPolicy::FixedSame
        );
        assert_eq!(
            SizingPolicy::from_table_flags(TableFlags::SIZING_STRETCH_PROP, 3),
            SizingPolicy::StretchProp
        );
        assert_eq!(
            SizingPolicy::from_table_flags(TableFlags::SIZING_STRETCH_SAME, 3),
            SizingPolicy::StretchSame
        );
        assert!(SizingPolicy::FixedFit.is_fixed());
        assert!(SizingPolicy::FixedSame.is_same());
        assert!(SizingPolicy::StretchProp.is_stretch());
        assert!(SizingPolicy::StretchSame.is_same());
    }

    #[test]
    fn distribute_stretch_weights_proportional_and_exact_sum() {
        let mut cols = stretch_cols(&[1.0, 2.0, 1.0]);
        let total = distribute_stretch_weights(&mut cols, 400.0);
        assert!(approx_eq(total, 400.0));
        assert!(approx_eq(cols[0].width_given, 100.0));
        assert!(approx_eq(cols[1].width_given, 200.0));
        assert!(approx_eq(cols[2].width_given, 100.0));
    }

    #[test]
    fn distribute_stretch_weights_water_filling_min_and_max() {
        let mut cols = vec![
            ColumnLayoutSpec::stretch(1.0)
                .with_display_order(0)
                .with_bounds(80.0, 500.0),
            ColumnLayoutSpec::stretch(9.0)
                .with_display_order(1)
                .with_bounds(10.0, 120.0),
            ColumnLayoutSpec::stretch(1.0)
                .with_display_order(2)
                .with_bounds(10.0, 500.0),
        ];
        let total = distribute_stretch_weights(&mut cols, 300.0);
        assert!(approx_eq(total, 300.0));
        assert!(approx_eq(cols[0].width_given, 90.0));
        assert!(approx_eq(cols[1].width_given, 120.0));
        assert!(approx_eq(cols[2].width_given, 90.0));
    }

    #[test]
    fn distribute_stretch_weights_handles_zero_nan_and_hidden() {
        let mut cols = vec![
            ColumnLayoutSpec::stretch(0.0).with_display_order(0),
            ColumnLayoutSpec::stretch(f32::NAN).with_display_order(1),
            ColumnLayoutSpec::fixed(50.0).with_display_order(2),
            ColumnLayoutSpec::stretch(5.0).with_display_order(3),
        ];
        cols[3].is_visible = false;
        let total = distribute_stretch_weights(&mut cols, 200.0);
        assert!(approx_eq(total, 200.0));
        assert!(approx_eq(cols[0].width_given, 100.0));
        assert!(approx_eq(cols[1].width_given, 100.0));
        assert!(approx_eq(cols[2].width_given, 50.0)); // fixed untouched
        assert!(approx_eq(cols[3].width_given, 0.0)); // hidden untouched

        let zero_total = distribute_stretch_weights(&mut cols, f32::NAN);
        assert!(approx_eq(zero_total, 0.0));
        assert!(approx_eq(cols[0].width_given, 0.0));
        assert!(approx_eq(cols[1].width_given, 0.0));
    }

    #[test]
    fn calc_min_column_widths_respects_sortable_and_max_cap() {
        let mut cols = vec![
            ColumnLayoutSpec::new().with_display_order(0),
            ColumnLayoutSpec::with_flags(TableColumnFlags::NO_SORT).with_display_order(1),
            ColumnLayoutSpec::new()
                .with_display_order(2)
                .with_bounds(0.0, 6.0),
            ColumnLayoutSpec::new().with_display_order(3),
        ];
        cols[3].is_enabled = false;

        let total = calc_min_column_widths(&mut cols, 4.0, 16.0, TableFlags::SORTABLE);
        // Col 0: sort allowance = 8 + 12 = 20
        assert!(approx_eq(cols[0].min_width, 20.0));
        // Col 1: base = max(4, 8) = 8
        assert!(approx_eq(cols[1].min_width, 8.0));
        // Col 2: capped by width_max = 6
        assert!(approx_eq(cols[2].min_width, 6.0));
        // Col 3: disabled -> 0
        assert!(approx_eq(cols[3].min_width, 0.0));
        assert!(approx_eq(total, 34.0));
    }

    #[test]
    fn auto_width_single_and_all_fixed_and_stretch() {
        let mut cols = vec![
            ColumnLayoutSpec::fixed(10.0)
                .with_display_order(0)
                .with_content_widths(40.0, 80.0),
            ColumnLayoutSpec::stretch(1.0)
                .with_display_order(1)
                .with_content_widths(120.0, 60.0),
            ColumnLayoutSpec::with_flags(TableColumnFlags::NO_HEADER_WIDTH)
                .with_display_order(2)
                .with_content_widths(200.0, 50.0),
        ];
        cols[2].is_stretch = true;

        // cell_padding_x = 5 -> +10 padding per column.
        let single = set_column_width_auto_single(&mut cols, 0, 5.0, TableFlags::RESIZABLE);
        assert_eq!(single, Some(90.0));
        assert!(approx_eq(cols[0].width_given, 90.0));
        assert!(approx_eq(cols[0].width_auto, 90.0));
        assert!(approx_eq(cols[0].width_request, 90.0));

        // Disabled column returns None.
        cols[2].is_enabled = false;
        assert_eq!(
            set_column_width_auto_single(&mut cols, 2, 5.0, TableFlags::RESIZABLE),
            None
        );
        cols[2].is_enabled = true;

        // Auto-fit all with 390px budget:
        // col 0 fixed = 90; remaining = 300.
        // col 1 auto = 120 + 10 = 130; col 2 (NO_HEADER_WIDTH) auto = 50 + 10 = 60.
        let total = set_column_width_auto_all(&mut cols, 5.0, 390.0, TableFlags::RESIZABLE);
        assert!(approx_eq(total, 390.0));
        assert!(approx_eq(cols[0].width_given, 90.0));
        assert!(cols[1].width_given > cols[2].width_given);
        assert!(approx_eq(
            cols[1].width_given / cols[2].width_given,
            130.0 / 60.0
        ));
    }

    #[test]
    fn table_get_max_column_width_scroll_and_frozen() {
        let mut cols = vec![
            ColumnLayoutSpec::fixed(100.0)
                .with_display_order(0)
                .with_bounds(20.0, 500.0),
            ColumnLayoutSpec::fixed(100.0)
                .with_display_order(1)
                .with_bounds(20.0, 500.0),
            ColumnLayoutSpec::fixed(100.0)
                .with_display_order(2)
                .with_bounds(20.0, 500.0),
        ];
        // ScrollX unfrozen column -> explicit width_max cap.
        let m_unfrozen = table_get_max_column_width(
            &cols,
            2,
            300.0,
            TableFlags::SCROLL_X | TableFlags::RESIZABLE,
            1,
            0.0,
        );
        assert!(approx_eq(m_unfrozen, 500.0));

        // ScrollX frozen column 0 with 1 frozen column -> 300 - TABLE_MIN_UNFROZEN_WIDTH.
        let m_frozen = table_get_max_column_width(
            &cols,
            0,
            300.0,
            TableFlags::SCROLL_X | TableFlags::RESIZABLE,
            1,
            0.0,
        );
        assert!(approx_eq(m_frozen, 300.0 - TABLE_MIN_UNFROZEN_WIDTH));

        // Non-scrolling StretchProp: col 0 locked, col 1 max leaves col 0 (100) + col 2 min (20).
        for c in &mut cols {
            c.is_stretch = true;
        }
        let m_mid = table_get_max_column_width(
            &cols,
            1,
            300.0,
            TableFlags::SIZING_STRETCH_PROP | TableFlags::RESIZABLE,
            0,
            0.0,
        );
        assert!(approx_eq(m_mid, 180.0));
    }

    #[test]
    fn resize_fixed_fit_and_fixed_same() {
        let flags = TableFlags::RESIZABLE | TableFlags::SIZING_FIXED_FIT;
        let mut fit_cols = vec![
            ColumnLayoutSpec::fixed(100.0)
                .with_display_order(0)
                .with_bounds(20.0, 500.0),
            ColumnLayoutSpec::fixed(100.0)
                .with_display_order(1)
                .with_bounds(20.0, 500.0),
        ];
        let achieved = resize_column_with_policy(
            &mut fit_cols,
            0,
            140.0,
            300.0,
            SizingPolicy::FixedFit,
            flags,
            0,
            0.0,
        );
        assert!(approx_eq(achieved, 140.0));
        assert!(approx_eq(fit_cols[0].width_given, 140.0));
        assert!(approx_eq(fit_cols[1].width_given, 100.0));

        let same_flags = TableFlags::RESIZABLE | TableFlags::SIZING_FIXED_SAME;
        let mut same_cols = vec![
            ColumnLayoutSpec::fixed(100.0)
                .with_display_order(0)
                .with_bounds(20.0, 500.0),
            ColumnLayoutSpec::fixed(100.0)
                .with_display_order(1)
                .with_bounds(20.0, 120.0),
            ColumnLayoutSpec::with_flags(TableColumnFlags::WIDTH_FIXED | TableColumnFlags::NO_RESIZE)
                .with_display_order(2)
                .with_bounds(20.0, 500.0),
        ];
        same_cols[2].width_given = 60.0;
        let _ = resize_column_with_policy(
            &mut same_cols,
            0,
            150.0,
            400.0,
            SizingPolicy::FixedSame,
            same_flags,
            0,
            0.0,
        );
        // max for FixedSame with 2 resizable cols and 60px non-resizable = (400 - 60) / 2 = 170.
        assert!(approx_eq(same_cols[0].width_given, 150.0));
        assert!(approx_eq(same_cols[1].width_given, 120.0)); // capped by own width_max
        assert!(approx_eq(same_cols[2].width_given, 60.0)); // NO_RESIZE untouched
    }

    #[test]
    fn resize_stretch_prop_and_stretch_same() {
        let flags_prop = TableFlags::RESIZABLE | TableFlags::SIZING_STRETCH_PROP;
        let mut prop_cols = stretch_cols(&[1.0, 1.0, 1.0]);
        for c in &mut prop_cols {
            c.min_width = 20.0;
        }
        distribute_stretch_weights(&mut prop_cols, 300.0);

        // Grow col 0 by +120: col 1 shrinks by 80 to its min (20), col 2 absorbs remaining 40 -> 60.
        let got = resize_column_with_policy(
            &mut prop_cols,
            0,
            220.0,
            300.0,
            SizingPolicy::StretchProp,
            flags_prop,
            0,
            0.0,
        );
        assert!(approx_eq(got, 220.0));
        assert!(approx_eq(prop_cols[1].width_given, 20.0));
        assert!(approx_eq(prop_cols[2].width_given, 60.0));

        // StretchSame: growing col 0 to 160 keeps left fixed and splits remaining 140 equally.
        let flags_same = TableFlags::RESIZABLE | TableFlags::SIZING_STRETCH_SAME;
        let mut same_cols = stretch_cols(&[1.0, 1.0, 1.0]);
        for c in &mut same_cols {
            c.min_width = 20.0;
        }
        distribute_stretch_weights(&mut same_cols, 300.0);

        let got_same = resize_column_with_policy(
            &mut same_cols,
            0,
            160.0,
            300.0,
            SizingPolicy::StretchSame,
            flags_same,
            0,
            0.0,
        );
        assert!(approx_eq(got_same, 160.0));
        assert!(approx_eq(same_cols[1].width_given, 70.0));
        assert!(approx_eq(same_cols[2].width_given, 70.0));
    }

    #[test]
    fn clamp_column_widths_to_total_respects_slack_and_minimums() {
        let mut cols = vec![
            ColumnLayoutSpec::fixed(100.0)
                .with_display_order(0)
                .with_bounds(90.0, 500.0), // slack 10
            ColumnLayoutSpec::fixed(100.0)
                .with_display_order(1)
                .with_bounds(10.0, 500.0), // slack 90
        ];
        let total = clamp_column_widths_to_total(&mut cols, 150.0);
        assert!(approx_eq(total, 150.0));
        assert!(approx_eq(cols[0].width_given, 95.0));
        assert!(approx_eq(cols[1].width_given, 55.0));

        // Below sum of minimums -> stops cleanly at minimums.
        let floored = clamp_column_widths_to_total(&mut cols, 50.0);
        assert!(approx_eq(floored, 100.0));
        assert!(approx_eq(cols[0].width_given, 90.0));
        assert!(approx_eq(cols[1].width_given, 10.0));
    }

    #[test]
    fn calc_border_lines_suppresses_body_and_marks_frozen_dividers() {
        let mut cols = vec![
            ColumnLayoutSpec::fixed(100.0).with_display_order(0),
            ColumnLayoutSpec::fixed(100.0).with_display_order(1),
            ColumnLayoutSpec::fixed(100.0).with_display_order(2),
        ];
        cols[0].max_x = 100.0;
        cols[1].max_x = 200.0;
        cols[2].max_x = 300.0;

        let spec = TableBorderSpec {
            outer_rect: Rect::from_coords(0.0, 0.0, 300.0, 120.0),
            inner_rect: Rect::from_coords(0.0, 0.0, 300.0, 120.0),
            row_y_positions: vec![40.0, 60.0, 80.0],
            flags: TableFlags::BORDERS | TableFlags::NO_BORDERS_IN_BODY_UNTIL_RESIZE,
            freeze_cols: 1,
            freeze_rows: 1,
            has_header_row: true,
            header_bottom_y: 20.0,
            is_resized_once: false,
            border_thickness: 1.0,
            is_in_body: true,
            active_resize_column: None,
        };

        let lines = calc_border_lines(&cols, &spec);
        // 4 outer + 1 header + 3 row horizontals + 2 inner verticals = 10 lines.
        assert_eq!(lines.len(), 10);

        let v0 = lines
            .iter()
            .find(|l| l.kind == BorderKind::InnerVertical { column_index: 0 })
            .unwrap();
        assert!(v0.is_frozen_divider);
        assert!(v0.is_strong);
        assert!(approx_eq(v0.p2.y, 120.0)); // frozen divider spans full height

        let v1 = lines
            .iter()
            .find(|l| l.kind == BorderKind::InnerVertical { column_index: 1 })
            .unwrap();
        assert!(!v1.is_frozen_divider);
        assert!(approx_eq(v1.p2.y, 20.0)); // clipped to header until resized

        // Empty outer rect produces zero lines.
        let empty_spec = TableBorderSpec {
            outer_rect: Rect::ZERO,
            ..spec
        };
        assert!(calc_border_lines(&cols, &empty_spec).is_empty());
    }

    #[test]
    fn solver_end_to_end_reordered_borders_and_hit_test() {
        let flags = TableFlags::BORDERS | TableFlags::RESIZABLE | TableFlags::SIZING_STRETCH_PROP;
        let cols = vec![
            ColumnLayoutSpec::fixed(80.0)
                .with_display_order(1)
                .with_content_widths(40.0, 70.0),
            ColumnLayoutSpec::stretch(1.0)
                .with_display_order(0)
                .with_content_widths(60.0, 100.0),
            ColumnLayoutSpec::stretch(2.0)
                .with_display_order(2)
                .with_content_widths(80.0, 140.0),
        ];

        let mut solver = TableLayoutSolver::new(flags, cols)
            .with_padding(4.0, 0.0, 13.0)
            .with_rects(
                Rect::from_coords(0.0, 0.0, 400.0, 200.0),
                Rect::from_coords(0.0, 0.0, 400.0, 200.0),
            );
        solver.solve(400.0);

        // Two inner 1px vertical borders -> work_avail = 398, fixed = 80, stretch = 318.
        assert!(approx_eq(solver.inner_borders_padding(), 2.0));
        assert!(approx_eq(solver.total_width(), 398.0));
        assert_eq!(solver.display_order_to_index, vec![1, 0, 2]);
        assert!(approx_eq(solver.columns[1].min_x, 0.0));
        assert!(approx_eq(solver.columns[0].min_x, solver.columns[1].max_x + 1.0));
        assert!(approx_eq(solver.columns[2].min_x, solver.columns[0].max_x + 1.0));
        assert!(approx_eq(solver.columns[2].max_x, 400.0));

        // Hit test on column 1's right separator.
        let sep_x = solver.columns[1].max_x;
        assert_eq!(
            solver.hit_test_resize_border(Vec2::new(sep_x + 2.0, 50.0), 4.0),
            Some(1)
        );
        assert_eq!(
            solver.hit_test_resize_border(Vec2::new(sep_x + 2.0, 250.0), 4.0),
            None
        );

        let lines = solver.border_lines(vec![40.0, 80.0], true, 22.0, true);
        assert!(lines.iter().any(|l| l.kind == BorderKind::HeaderSeparator));
        assert!(
            lines
                .iter()
                .any(|l| l.kind == BorderKind::InnerVertical { column_index: 1 })
        );
    }
}
