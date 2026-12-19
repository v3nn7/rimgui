// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1.90+ angled table header row geometry and rotated quad math.
//!
//! Mirrors `ImGui::TableAngledHeadersRow`, `ImGui::TableAngledHeadersRowEx`,
//! `ImGuiTableColumnFlags_AngledHeader`, `ImGuiStyle::TableAngledHeadersAngle`,
//! and `ImGuiStyle::TableAngledHeadersTextAlign` from `imgui_tables.cpp`.
//!
//! Convention (matching Dear ImGui 1.90+):
//! - `angle_rad` is measured from the vertical axis, positive leaning right
//!   (`/`) and negative leaning left (`\`).
//! - Default angle is `+35°` (`0.61086524 rad`); supported range is
//!   `[-50°, +50°]`.
//! - Bottom edges of angled header quads stay anchored to `[col.min_x, col.max_x]`
//!   at `y_bot` where they meet the body columns; top edges shift horizontally
//!   by `height * tan(angle_rad)`.
//! - Text reads bottom-left → top-right for `angle_rad >= 0.0` and
//!   top-left → bottom-right for `angle_rad < 0.0` so labels always stay
//!   upright and readable.
//! - All geometry helpers are pure safe Rust with zero external dependencies
//!   and zero heap allocations in hot loops after warmup.

use core::f32::consts::PI;

use crate::context::Context;
use crate::draw::{DrawList, FontAtlas, FontGlyph};
use crate::tables::{
    SortDirection, Table, TableColumnFlags, TableColumnSortSpec, TableFlags, TableRowFlags,
    table_next_row_ex,
};
use crate::types::{
    Col, IM_COL32_A_MASK, Id, MouseButton, Rect, Vec2, find_rendered_text_end,
};

// ---------------------------------------------------------------------------
// Constants (matching Dear ImGui 1.90+ defaults & limits)
// ---------------------------------------------------------------------------

/// Bit flag matching `ImGuiTableColumnFlags_AngledHeader = 1 << 18`.
pub const TABLE_COLUMN_FLAG_ANGLED_HEADER: u32 = 1 << 18;

/// Default angled header tilt in degrees (`35.0°`).
pub const DEFAULT_ANGLED_HEADERS_ANGLE_DEG: f32 = 35.0;

/// Minimum supported angled header tilt in degrees (`-50.0°`).
pub const MIN_ANGLED_HEADERS_ANGLE_DEG: f32 = -50.0;

/// Maximum supported angled header tilt in degrees (`+50.0°`).
pub const MAX_ANGLED_HEADERS_ANGLE_DEG: f32 = 50.0;

/// Default angled header tilt in radians (`ImGuiStyle::TableAngledHeadersAngle`).
pub const DEFAULT_ANGLED_HEADERS_ANGLE: f32 = DEFAULT_ANGLED_HEADERS_ANGLE_DEG * (PI / 180.0);

/// Minimum supported angled header tilt in radians (`-50.0°`).
pub const MIN_ANGLED_HEADERS_ANGLE: f32 = MIN_ANGLED_HEADERS_ANGLE_DEG * (PI / 180.0);

/// Maximum supported angled header tilt in radians (`+50.0°`).
pub const MAX_ANGLED_HEADERS_ANGLE: f32 = MAX_ANGLED_HEADERS_ANGLE_DEG * (PI / 180.0);

/// Default text alignment within angled header cells (`ImGuiStyle::TableAngledHeadersTextAlign`).
///
/// `x = 0.5` centers text across the slanted strip; `y = 0.0` anchors text near
/// the bottom edge closest to the table body rows.
pub const DEFAULT_ANGLED_HEADERS_TEXT_ALIGN: Vec2 = Vec2::new(0.5, 0.0);

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

/// Configuration controlling angled table header layout and rendering.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TableAngledHeadersConfig {
    /// Tilt angle from vertical in radians (clamped to `[-50°, +50°]`).
    pub angle_rad: f32,
    /// Alignment inside the slanted cell (`(0.5, 0.0)` matches Dear ImGui default).
    pub text_align: Vec2,
}

impl Default for TableAngledHeadersConfig {
    #[inline]
    fn default() -> Self {
        Self {
            angle_rad: DEFAULT_ANGLED_HEADERS_ANGLE,
            text_align: DEFAULT_ANGLED_HEADERS_TEXT_ALIGN,
        }
    }
}

/// Per-column styling descriptor matching Dear ImGui's `ImGuiTableHeaderData`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AngledHeaderData {
    /// Column index in the active table.
    pub column_index: i32,
    /// Label text color (`0` falls back to `Col::Text`).
    pub text_color: u32,
    /// Base cell fill color (`0` falls back to `Col::TableHeaderBg`).
    pub bg_color0: u32,
    /// Optional overlay fill color drawn on top of `bg_color0` (`0` = disabled).
    pub bg_color1: u32,
}

impl AngledHeaderData {
    /// Creates a descriptor using the current style's default header colors.
    #[inline]
    pub const fn new(column_index: i32) -> Self {
        Self {
            column_index,
            text_color: 0,
            bg_color0: 0,
            bg_color1: 0,
        }
    }

    /// Creates a descriptor with explicit colors (`0` uses theme fallback).
    #[inline]
    pub const fn with_colors(
        column_index: i32,
        text_color: u32,
        bg_color0: u32,
        bg_color1: u32,
    ) -> Self {
        Self {
            column_index,
            text_color,
            bg_color0,
            bg_color1,
        }
    }
}

/// Orthonormal 2D basis and slant metrics derived from an angled header tilt.
///
/// In screen space (`+X` right, `+Y` down):
/// - `u` is the unit baseline advance direction along the label text.
/// - `v` is rotated `+90°` clockwise from `u` (downward-from-baseline glyph axis),
///   guaranteeing `u.x * v.y - u.y * v.x == +1.0` so rotated glyph quads keep
///   clockwise winding without mirroring.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AngledHeaderBasis {
    /// Clamped header angle in radians.
    pub angle_rad: f32,
    /// `angle_rad.cos()` (always strictly positive within `[-50°, +50°]`).
    pub cos_a: f32,
    /// `angle_rad.sin()`.
    pub sin_a: f32,
    /// Slant slope `sin_a / cos_a` (`= tan(angle_rad)`), i.e. `dx` per unit upward `dy`.
    pub slope: f32,
    /// Unit text advance direction along the header slant.
    pub u: Vec2,
    /// Unit perpendicular glyph-down axis (`u × v == +1`).
    pub v: Vec2,
    /// `true` when `angle_rad < 0.0` (backslash `\` slant, top-left → bottom-right text).
    pub is_negative: bool,
}

/// Computed parallelogram geometry and text placement for a single angled header cell.
///
/// Vertices `[p_tl, p_tr, p_br, p_bl]` are ordered clockwise in screen space (`+Y` down).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AngledHeaderQuad {
    /// Top-left corner (shifted horizontally by `offset_x`).
    pub p_tl: Vec2,
    /// Top-right corner (shifted horizontally by `offset_x`).
    pub p_tr: Vec2,
    /// Bottom-right corner (anchored to `col.max_x, y_bot`).
    pub p_br: Vec2,
    /// Bottom-left corner (anchored to `col.min_x, y_bot`).
    pub p_bl: Vec2,
    /// Orthonormal rotated text basis and slant trigonometry.
    pub basis: AngledHeaderBasis,
    /// Horizontal base width (`max_x - min_x`).
    pub width: f32,
    /// Vertical row height (`y_bot - y_top`).
    pub height: f32,
    /// Horizontal shift applied to the top edge (`height * basis.slope`).
    pub offset_x: f32,
    /// Anchor position for rotated text rendering (`origin` for glyph quads).
    pub text_origin: Vec2,
    /// Unrotated measured label dimensions `(width, height)`.
    pub text_size: Vec2,
}

impl AngledHeaderQuad {
    /// Returns the four corners in clockwise screen-space order `[TL, TR, BR, BL]`.
    #[inline]
    pub const fn points(&self) -> [Vec2; 4] {
        [self.p_tl, self.p_tr, self.p_br, self.p_bl]
    }

    /// Returns the tight axis-aligned bounding rectangle enclosing the parallelogram.
    #[inline]
    pub fn bounds(&self) -> Rect {
        let min_x = self.p_tl.x.min(self.p_bl.x);
        let max_x = self.p_tr.x.max(self.p_br.x);
        Rect::from_coords(min_x, self.p_tl.y, max_x, self.p_bl.y)
    }

    /// Returns the signed screen-space area (`width * height` for valid clockwise quads).
    #[inline]
    pub fn signed_area(&self) -> f32 {
        let e1 = self.p_tr - self.p_tl;
        let e2 = self.p_bl - self.p_tl;
        e1.x * e2.y - e1.y * e2.x
    }

    /// Returns the perpendicular thickness of the slanted header strip (`width * cos_a`).
    #[inline]
    pub fn perpendicular_width(&self) -> f32 {
        self.width * self.basis.cos_a
    }

    /// Returns the length along a slanted side edge (`height / cos_a`).
    #[inline]
    pub fn slant_length(&self) -> f32 {
        if self.basis.cos_a > 0.0 {
            self.height / self.basis.cos_a
        } else {
            self.height
        }
    }

    /// Returns the horizontal center of the quad at vertical coordinate `y`.
    #[inline]
    pub fn center_x_at_y(&self, y: f32) -> f32 {
        let x_shift = (self.p_bl.y - y) * self.basis.slope;
        0.5 * (self.p_bl.x + self.p_br.x) + x_shift
    }

    /// Exact half-open parallelogram hit test matching the rendered slanted cell.
    ///
    /// Matches `Rect::contains` identically when `basis.angle_rad == 0.0`.
    #[inline]
    pub fn contains(&self, point: Vec2) -> bool {
        if self.width <= 0.0 || self.height <= 0.0 {
            return false;
        }
        if point.y < self.p_tl.y || point.y >= self.p_bl.y {
            return false;
        }
        let x_shift = (self.p_bl.y - point.y) * self.basis.slope;
        let min_x = self.p_bl.x + x_shift;
        let max_x = self.p_br.x + x_shift;
        point.x >= min_x && point.x < max_x
    }

    /// Computes upright screen-space triangle vertices for a sort direction indicator
    /// centered along the slanted strip near the outer top edge.
    ///
    /// Returns `None` for `SortDirection::None` or degenerate quads.
    pub fn sort_triangle(&self, radius: f32, pad_y: f32, dir: SortDirection) -> Option<[Vec2; 3]> {
        if dir == SortDirection::None || self.width <= 0.0 || self.height <= 0.0 || radius <= 0.0 {
            return None;
        }
        let r = radius.min(self.width * 0.35).min(self.height * 0.25);
        let cy = (self.p_tl.y + pad_y + r).min(0.5 * (self.p_tl.y + self.p_bl.y));
        let cx = self.center_x_at_y(cy);
        Some(match dir {
            SortDirection::Ascending => [
                Vec2::new(cx, cy - r),
                Vec2::new(cx + r, cy + r),
                Vec2::new(cx - r, cy + r),
            ],
            SortDirection::Descending => [
                Vec2::new(cx - r, cy - r),
                Vec2::new(cx + r, cy - r),
                Vec2::new(cx, cy + r),
            ],
            SortDirection::None => return None,
        })
    }
}

// ---------------------------------------------------------------------------
// Pure geometry helpers
// ---------------------------------------------------------------------------

/// Returns `true` if `flags` includes `ImGuiTableColumnFlags_AngledHeader` (`1 << 18`).
#[inline]
pub const fn is_angled_header_flag(flags: TableColumnFlags) -> bool {
    (flags.bits() & TABLE_COLUMN_FLAG_ANGLED_HEADER) != 0
}

/// Clamps an angled header tilt angle to Dear ImGui's supported `[-50°, +50°]` range.
///
/// Non-finite inputs fall back to [`DEFAULT_ANGLED_HEADERS_ANGLE`].
#[inline]
pub fn clamp_angled_header_angle(angle_rad: f32) -> f32 {
    if !angle_rad.is_finite() {
        return DEFAULT_ANGLED_HEADERS_ANGLE;
    }
    angle_rad.clamp(MIN_ANGLED_HEADERS_ANGLE, MAX_ANGLED_HEADERS_ANGLE)
}

/// Builds the orthonormal 2D rotated text basis and slant metrics for `angle_rad`.
///
/// - For `angle_rad >= 0.0`: `/` slant, text advances bottom-left → top-right along
///   `(sin(a), -cos(a))` with glyph-down axis `(cos(a), sin(a))`.
/// - For `angle_rad < 0.0`: `\` slant, text advances top-left → bottom-right along
///   `(-sin(a), cos(a))` with glyph-down axis `(-cos(a), -sin(a))`.
#[inline]
pub fn calc_angled_header_basis(angle_rad: f32) -> AngledHeaderBasis {
    let clamped = clamp_angled_header_angle(angle_rad);
    let cos_a = clamped.cos();
    let sin_a = clamped.sin();
    let slope = sin_a / cos_a;
    let is_negative = clamped < 0.0;
    let (u, v) = if is_negative {
        (Vec2::new(-sin_a, cos_a), Vec2::new(-cos_a, -sin_a))
    } else {
        (Vec2::new(sin_a, -cos_a), Vec2::new(cos_a, sin_a))
    };
    AngledHeaderBasis {
        angle_rad: clamped,
        cos_a,
        sin_a,
        slope,
        u,
        v,
        is_negative,
    }
}

/// Computes the required vertical height for an angled header row (`ImGui::TableAngledHeadersRow`).
///
/// Projects the padded label width along the vertical component of the slant (`cos_a`)
/// and the line height along the perpendicular projection (`|sin_a|`), guaranteeing at
/// least one standard flat header row height (`font_size + cell_padding.y * 2.0`).
#[inline]
pub fn calc_angled_header_row_height(
    max_label_width: f32,
    font_size: f32,
    cell_padding: Vec2,
    angle_rad: f32,
) -> f32 {
    let basis = calc_angled_header_basis(angle_rad);
    let label_span = max_label_width.max(0.0) + cell_padding.x * 2.0;
    let line_h = font_size.max(0.0) + cell_padding.y * 2.0;
    let rotated_h = label_span * basis.cos_a + line_h * basis.sin_a.abs();
    rotated_h.floor().max(line_h.floor())
}

/// Computes the enclosing axis-aligned bounds for a contiguous span of angled headers.
///
/// Expands horizontally by `height * tan(angle_rad)` on the side toward which the
/// headers lean so clip rects cover the full slanted overhang.
#[inline]
pub fn calc_angled_header_row_bounds(
    first_min_x: f32,
    last_max_x: f32,
    y_top: f32,
    y_bot: f32,
    angle_rad: f32,
) -> Rect {
    let basis = calc_angled_header_basis(angle_rad);
    let height = (y_bot - y_top).max(0.0);
    let offset_x = height * basis.slope;
    let min_x = if offset_x < 0.0 {
        first_min_x + offset_x
    } else {
        first_min_x
    };
    let max_x = if offset_x > 0.0 {
        last_max_x + offset_x
    } else {
        last_max_x
    };
    Rect::from_coords(min_x, y_top, max_x, y_bot)
}

/// Computes the full slanted parallelogram quad and aligned text origin for a single column.
///
/// The bottom edge is anchored at `[min_x, max_x]` on `y_bot`, while the top edge is
/// shifted horizontally by `(y_bot - y_top) * tan(angle_rad)`.
#[allow(clippy::too_many_arguments)]
pub fn calc_angled_header_quad(
    min_x: f32,
    max_x: f32,
    y_top: f32,
    y_bot: f32,
    angle_rad: f32,
    text_size: Vec2,
    text_align: Vec2,
    cell_padding: Vec2,
) -> AngledHeaderQuad {
    let basis = calc_angled_header_basis(angle_rad);
    let width = (max_x - min_x).max(0.0);
    let height = (y_bot - y_top).max(0.0);
    let offset_x = height * basis.slope;

    let p_bl = Vec2::new(min_x, y_bot);
    let p_br = Vec2::new(max_x, y_bot);
    let p_tl = Vec2::new(min_x + offset_x, y_top);
    let p_tr = Vec2::new(max_x + offset_x, y_top);

    let align_x = text_align.x.clamp(0.0, 1.0);
    let align_y = text_align.y.clamp(0.0, 1.0);
    let perp_width = width * basis.cos_a;
    let slant_len = if basis.cos_a > 0.0 {
        height / basis.cos_a
    } else {
        height
    };
    let pad_along = cell_padding.x.max(0.0);
    let along_slack = (slant_len - text_size.x - pad_along * 2.0).max(0.0);
    let perp_slack = perp_width - text_size.y;

    let text_origin = if basis.is_negative {
        let p_top_mid = Vec2::new(0.5 * (p_tl.x + p_tr.x), y_top);
        let along_from_top = pad_along + (1.0 - align_y) * along_slack;
        let cross = (0.5 - align_x) * perp_slack - 0.5 * text_size.y;
        p_top_mid + basis.u * along_from_top + basis.v * cross
    } else {
        let p_bot_mid = Vec2::new(0.5 * (p_bl.x + p_br.x), y_bot);
        let along_from_bot = pad_along + align_y * along_slack;
        let cross = (align_x - 0.5) * perp_slack - 0.5 * text_size.y;
        p_bot_mid + basis.u * along_from_bot + basis.v * cross
    };

    AngledHeaderQuad {
        p_tl,
        p_tr,
        p_br,
        p_bl,
        basis,
        width,
        height,
        offset_x,
        text_origin,
        text_size,
    }
}

/// Convenience wrapper for [`AngledHeaderQuad::contains`].
#[inline]
pub fn angled_header_contains_point(quad: &AngledHeaderQuad, point: Vec2) -> bool {
    quad.contains(point)
}

/// Transforms a single glyph's local rectangle into rotated screen-space quad corners
/// ordered clockwise `[TL, TR, BR, BL]`, matching `DrawList::prim_quad_uv`.
#[inline]
pub fn transform_glyph_quad(
    origin: Vec2,
    basis: AngledHeaderBasis,
    glyph: &FontGlyph,
    pen_x: f32,
) -> [Vec2; 4] {
    let x0 = pen_x + glyph.x0;
    let x1 = pen_x + glyph.x1;
    let y0 = glyph.y0;
    let y1 = glyph.y1;
    let a = origin + basis.u * x0 + basis.v * y0;
    let b = origin + basis.u * x1 + basis.v * y0;
    let c = origin + basis.u * x1 + basis.v * y1;
    let d = origin + basis.u * x0 + basis.v * y1;
    [a, b, c, d]
}

// ---------------------------------------------------------------------------
// Rotated text & angled cell drawing
// ---------------------------------------------------------------------------

/// Emits UTF-8 text rotated along `basis` into `dl` using glyphs from `atlas`.
///
/// Mirrors `DrawList::add_text_with_atlas` with rotated `prim_quad_uv` emission;
/// performs zero heap allocations.
pub fn add_angled_text_with_atlas(
    dl: &mut DrawList,
    atlas: &FontAtlas,
    origin: Vec2,
    basis: AngledHeaderBasis,
    col: u32,
    text: &str,
) {
    if text.is_empty() || (col & IM_COL32_A_MASK) == 0 || atlas.glyphs.is_empty() {
        return;
    }
    let pushed_tex = atlas.tex_id != dl.current_texture_id();
    if pushed_tex {
        dl.push_texture_id(atlas.tex_id);
    }
    let mut pen_x = 0.0_f32;
    let mut line_y = 0.0_f32;
    for ch in text.chars() {
        if ch == '\n' {
            pen_x = 0.0;
            line_y += atlas.font_size;
            continue;
        }
        if ch == '\r' {
            continue;
        }
        if let Some(g) = atlas.glyph(ch) {
            if g.x1 > g.x0 && g.y1 > g.y0 {
                let line_origin = origin + basis.v * line_y;
                let [a, b, c, d] = transform_glyph_quad(line_origin, basis, g, pen_x);
                dl.prim_reserve(6, 4);
                dl.prim_quad_uv(
                    a,
                    b,
                    c,
                    d,
                    Vec2::new(g.u0, g.v0),
                    Vec2::new(g.u1, g.v0),
                    Vec2::new(g.u1, g.v1),
                    Vec2::new(g.u0, g.v1),
                    col,
                );
            }
            pen_x += g.advance_x;
        } else {
            pen_x += atlas.fallback_advance_x;
        }
    }
    if pushed_tex {
        dl.pop_texture_id();
    }
}

/// Renders one angled header cell: slanted background fill, optional border edges,
/// rotated label text, and optional sort direction indicator triangle.
#[allow(clippy::too_many_arguments)]
pub fn draw_angled_header_cell(
    dl: &mut DrawList,
    atlas: &FontAtlas,
    quad: &AngledHeaderQuad,
    label: &str,
    bg_col: u32,
    text_col: u32,
    border_col: u32,
    draw_left_border: bool,
    draw_right_border: bool,
    draw_top_border: bool,
    draw_bottom_border: bool,
    sort_dir: SortDirection,
) {
    if quad.width <= 0.0 || quad.height <= 0.0 {
        return;
    }

    let pts = quad.points();
    if (bg_col & IM_COL32_A_MASK) != 0 {
        dl.add_convex_poly_filled(&pts, bg_col);
    }

    if (border_col & IM_COL32_A_MASK) != 0 {
        if draw_left_border {
            dl.add_line(quad.p_bl, quad.p_tl, border_col, 1.0);
        }
        if draw_right_border {
            dl.add_line(quad.p_br, quad.p_tr, border_col, 1.0);
        }
        if draw_top_border {
            dl.add_line(quad.p_tl, quad.p_tr, border_col, 1.0);
        }
        if draw_bottom_border {
            dl.add_line(quad.p_bl, quad.p_br, border_col, 1.0);
        }
    }

    let visible = find_rendered_text_end(label);
    if !visible.is_empty() {
        add_angled_text_with_atlas(dl, atlas, quad.text_origin, quad.basis, text_col, visible);
    }

    if let Some([t0, t1, t2]) = quad.sort_triangle((atlas.font_size * 0.25).max(3.0), 3.0, sort_dir)
    {
        dl.add_triangle_filled(t0, t1, t2, text_col);
    }
}

// ---------------------------------------------------------------------------
// High-level TableAngledHeadersRow API (1:1 with Dear ImGui 1.90+)
// ---------------------------------------------------------------------------

/// Rebuilds `table.sort_specs` in-place without allocating temporary buffers.
fn rebuild_table_sort_specs(table: &mut Table) {
    table.sort_specs.specs.clear();
    for (col_idx, col) in table.columns.iter_mut().enumerate() {
        if col.sort_direction != SortDirection::None {
            col.flags.insert(TableColumnFlags::IS_SORTED);
            table.sort_specs.specs.push(TableColumnSortSpec {
                column_user_id: col.user_id,
                column_index: col_idx as i16,
                sort_order: col.sort_order.max(0),
                sort_direction: col.sort_direction,
            });
        } else {
            col.flags.remove(TableColumnFlags::IS_SORTED);
        }
    }
    table
        .sort_specs
        .specs
        .sort_by_key(|s| (s.sort_order.max(0), s.column_index));
    for (order, spec) in table.sort_specs.specs.iter_mut().enumerate() {
        let ord = order as i16;
        spec.sort_order = ord;
        if let Some(col) = table.columns.get_mut(spec.column_index as usize) {
            col.sort_order = ord;
        }
    }
    table.sort_specs.specs_dirty = true;
    table.sort_specs_dirty = true;
}

/// Applies Dear ImGui click-to-sort state transitions to column `ci`.
fn apply_column_sort_click(table: &mut Table, ci: usize, shift_held: bool) {
    let table_flags = table.flags;
    let col_flags = table.columns[ci].flags;
    let sort_dir = table.columns[ci].sort_direction;
    let multi = table_flags.contains(TableFlags::SORT_MULTI) && shift_held;
    let tristate = table_flags.contains(TableFlags::SORT_TRISTATE);
    let prefer_desc = col_flags.contains(TableColumnFlags::PREFER_SORT_DESCENDING);

    let next_dir = match sort_dir {
        SortDirection::None => {
            if prefer_desc {
                SortDirection::Descending
            } else {
                SortDirection::Ascending
            }
        }
        SortDirection::Ascending => {
            if col_flags.contains(TableColumnFlags::NO_SORT_DESCENDING) {
                SortDirection::None
            } else {
                SortDirection::Descending
            }
        }
        SortDirection::Descending => {
            if tristate {
                SortDirection::None
            } else if col_flags.contains(TableColumnFlags::NO_SORT_ASCENDING) {
                SortDirection::Descending
            } else {
                SortDirection::Ascending
            }
        }
    };

    if !multi {
        for (i, c) in table.columns.iter_mut().enumerate() {
            if i != ci {
                c.sort_direction = SortDirection::None;
                c.sort_order = -1;
                c.flags.remove(TableColumnFlags::IS_SORTED);
            }
        }
        table.columns[ci].sort_order = 0;
    } else if table.columns[ci].sort_order < 0 {
        let next_order = table
            .columns
            .iter()
            .filter(|c| c.sort_direction != SortDirection::None)
            .count() as i16;
        table.columns[ci].sort_order = next_order;
    }

    table.columns[ci].sort_direction = next_dir;
    if next_dir == SortDirection::None {
        table.columns[ci].sort_order = -1;
        table.columns[ci].flags.remove(TableColumnFlags::IS_SORTED);
    }
    rebuild_table_sort_specs(table);
}

#[allow(clippy::too_many_arguments)]
fn emit_single_angled_header(
    ctx: &mut Context,
    tidx: usize,
    ci: usize,
    angle_rad: f32,
    text_align: Vec2,
    raw_row_y1: f32,
    row_y1: f32,
    row_h: f32,
    override_text_col: u32,
    override_bg0: u32,
    override_bg1: u32,
    draw_left_border: bool,
    draw_right_border: bool,
    draw_top_border: bool,
    draw_bottom_border: bool,
) {
    let win_inner_left = ctx.current_window().inner_rect.min.x;
    let dl_idx = ctx.current_window().draw_list_idx;
    let is_hovered_win = ctx.hovered_window_idx == ctx.current_window_idx;

    let (min_x, max_x, col_flags, sort_dir, table_flags, cell_padding, border_ch) = {
        let table = &ctx.tables[tidx];
        let col = &table.columns[ci];
        let scroll_dx = if (ci as i32) < table.freeze_cols_request && table.columns_count > 0 {
            (win_inner_left - table.columns[0].min_x).max(0.0)
        } else {
            0.0
        };
        (
            col.min_x + scroll_dx,
            col.max_x + scroll_dx,
            col.flags,
            col.sort_direction,
            table.flags,
            table.cell_padding,
            1 + table.columns_count,
        )
    };

    if max_x <= min_x {
        return;
    }

    // Reuse the table's scratch label buffer to avoid per-frame allocations.
    let mut label = core::mem::take(&mut ctx.tables[tidx].header_label_buf);
    label.clear();
    if !col_flags.contains(TableColumnFlags::NO_HEADER_LABEL) {
        label.push_str(&ctx.tables[tidx].columns[ci].name);
    }

    let visible = find_rendered_text_end(&label);
    let text_size = if visible.is_empty() {
        Vec2::new(0.0, ctx.fonts.font_size)
    } else {
        ctx.fonts.calc_text_size(visible)
    };

    let quad = calc_angled_header_quad(
        min_x,
        max_x,
        row_y1,
        row_y1 + row_h,
        angle_rad,
        text_size,
        text_align,
        cell_padding,
    );

    let can_sort =
        table_flags.contains(TableFlags::SORTABLE) && !col_flags.contains(TableColumnFlags::NO_SORT);
    let cell_hovered = is_hovered_win && quad.contains(ctx.io.mouse_pos);
    ctx.tables[tidx].columns[ci].is_hovered = cell_hovered;

    if can_sort && cell_hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
        let shift_held = ctx.io.key_shift;
        apply_column_sort_click(&mut ctx.tables[tidx], ci, shift_held);
    }

    let default_bg = ctx.get_color_u32(Col::TableHeaderBg);
    let hovered_bg = ctx.get_color_u32(Col::HeaderHovered);
    let default_text = ctx.get_color_u32(Col::Text);
    let border_col = ctx.get_color_u32(Col::TableBorderLight);

    let base_bg = if cell_hovered && can_sort {
        hovered_bg
    } else if override_bg0 != 0 {
        override_bg0
    } else {
        default_bg
    };
    let text_col = if override_text_col != 0 {
        override_text_col
    } else {
        default_text
    };

    // Emit slanted geometry on the trailing overlay/border channel so headers are
    // never clipped against narrow vertical column separators.
    let mut splitter = core::mem::take(&mut ctx.tables[tidx].draw_list_splitter);
    splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], border_ch);

    draw_angled_header_cell(
        &mut ctx.draw_lists[dl_idx],
        &ctx.fonts,
        &quad,
        &label,
        base_bg,
        text_col,
        border_col,
        draw_left_border,
        draw_right_border,
        draw_top_border,
        draw_bottom_border,
        sort_dir,
    );
    if (override_bg1 & IM_COL32_A_MASK) != 0 {
        let pts = quad.points();
        ctx.draw_lists[dl_idx].add_convex_poly_filled(&pts, override_bg1);
    }

    splitter.set_current_channel(&mut ctx.draw_lists[dl_idx], 1 + ci);
    ctx.tables[tidx].draw_list_splitter = splitter;
    ctx.tables[tidx].header_label_buf = label;

    ctx.tables[tidx].row_pos_y2 = ctx.tables[tidx].row_pos_y2.max(raw_row_y1 + row_h);
}

/// Automatically submits an angled header row for all enabled columns carrying
/// [`TABLE_COLUMN_FLAG_ANGLED_HEADER`] using Dear ImGui's default `35°` tilt and
/// `(0.5, 0.0)` text alignment (`ImGui::TableAngledHeadersRow`).
pub fn table_angled_headers_row(ctx: &mut Context) {
    let Some(tidx) = ctx.current_table_idx else {
        return;
    };
    let (count, cell_padding, max_label_width, any_angled) = {
        let table = &ctx.tables[tidx];
        let mut max_w = 0.0_f32;
        let mut any = false;
        for col in &table.columns {
            if !col.is_enabled || !is_angled_header_flag(col.flags) {
                continue;
            }
            any = true;
            if !col.flags.contains(TableColumnFlags::NO_HEADER_LABEL) {
                let visible = find_rendered_text_end(&col.name);
                if !visible.is_empty() {
                    let w = ctx.fonts.calc_text_size(visible).x;
                    if w > max_w {
                        max_w = w;
                    }
                }
            }
        }
        (table.columns_count, table.cell_padding, max_w, any)
    };
    if !any_angled {
        return;
    }

    let angle_rad = DEFAULT_ANGLED_HEADERS_ANGLE;
    let text_align = DEFAULT_ANGLED_HEADERS_TEXT_ALIGN;
    let row_h = calc_angled_header_row_height(max_label_width, ctx.fonts.font_size, cell_padding, angle_rad);
    table_next_row_ex(ctx, TableRowFlags::HEADERS, row_h);

    let (win_inner_top, dl_idx) = {
        let win = ctx.current_window();
        (win.inner_rect.min.y, win.draw_list_idx)
    };
    let (raw_row_y1, freeze_header, table_flags, outer_clip, row_bounds, first_enabled, last_enabled) = {
        let table = &ctx.tables[tidx];
        let y1 = table.row_pos_y1;
        let clamped_y1 = if table.freeze_rows_request > 0 && y1 < win_inner_top {
            win_inner_top
        } else {
            y1
        };
        let bounds = calc_angled_header_row_bounds(
            table.inner_rect.min.x,
            table.inner_rect.max.x,
            clamped_y1,
            clamped_y1 + row_h,
            angle_rad,
        );
        let first = table.columns.iter().position(|c| c.is_enabled && is_angled_header_flag(c.flags));
        let last = table.columns.iter().rposition(|c| c.is_enabled && is_angled_header_flag(c.flags));
        (
            y1,
            table.freeze_rows_request > 0,
            table.flags,
            table.backup_clip_rect,
            bounds,
            first,
            last,
        )
    };
    let row_y1 = if freeze_header && raw_row_y1 < win_inner_top {
        win_inner_top
    } else {
        raw_row_y1
    };

    let clip = row_bounds.clip_with_full(outer_clip);
    let inner_v = table_flags.contains(TableFlags::BORDERS_INNER_V);
    let outer_v = table_flags.contains(TableFlags::BORDERS_OUTER_V);
    let outer_h = table_flags.contains(TableFlags::BORDERS_OUTER_H);
    let inner_h = table_flags.contains(TableFlags::BORDERS_INNER_H);

    ctx.draw_lists[dl_idx].push_clip_rect(clip.min, clip.max, false);
    for ci in 0..count {
        let should_draw = {
            let col = &ctx.tables[tidx].columns[ci];
            col.is_enabled && is_angled_header_flag(col.flags)
        };
        if !should_draw {
            continue;
        }
        let is_first = first_enabled == Some(ci);
        let is_last = last_enabled == Some(ci);
        let draw_left = if is_first { outer_v || inner_v } else { inner_v };
        let draw_right = if is_last { outer_v || inner_v } else { false };
        emit_single_angled_header(
            ctx,
            tidx,
            ci,
            angle_rad,
            text_align,
            raw_row_y1,
            row_y1,
            row_h,
            0,
            0,
            0,
            draw_left,
            draw_right,
            outer_h,
            inner_h || outer_h,
        );
    }
    ctx.draw_lists[dl_idx].pop_clip_rect();
    ctx.tables[tidx].header_row_height = row_h;
}

/// Low-level angled headers row submission matching Dear ImGui's
/// `ImGui::TableAngledHeadersRowEx`.
///
/// Renders only the columns listed in `headers` with optional per-column color
/// overrides, using `angle_rad` and `text_align`. Returns the computed header
/// row height in pixels (`0.0` if no active table or `headers` is empty).
pub fn table_angled_headers_row_ex(
    ctx: &mut Context,
    row_id: Id,
    angle_rad: f32,
    max_label_width: f32,
    text_align: Vec2,
    headers: &[AngledHeaderData],
) -> f32 {
    let _ = row_id;
    let Some(tidx) = ctx.current_table_idx else {
        return 0.0;
    };
    if headers.is_empty() {
        return 0.0;
    }

    let cell_padding = ctx.tables[tidx].cell_padding;
    let row_h =
        calc_angled_header_row_height(max_label_width, ctx.fonts.font_size, cell_padding, angle_rad);
    table_next_row_ex(ctx, TableRowFlags::HEADERS, row_h);

    let (win_inner_top, dl_idx) = {
        let win = ctx.current_window();
        (win.inner_rect.min.y, win.draw_list_idx)
    };
    let (raw_row_y1, freeze_header, table_flags, outer_clip, row_bounds, col_count) = {
        let table = &ctx.tables[tidx];
        let y1 = table.row_pos_y1;
        let clamped_y1 = if table.freeze_rows_request > 0 && y1 < win_inner_top {
            win_inner_top
        } else {
            y1
        };
        let bounds = calc_angled_header_row_bounds(
            table.inner_rect.min.x,
            table.inner_rect.max.x,
            clamped_y1,
            clamped_y1 + row_h,
            angle_rad,
        );
        (
            y1,
            table.freeze_rows_request > 0,
            table.flags,
            table.backup_clip_rect,
            bounds,
            table.columns_count,
        )
    };
    let row_y1 = if freeze_header && raw_row_y1 < win_inner_top {
        win_inner_top
    } else {
        raw_row_y1
    };

    let clip = row_bounds.clip_with_full(outer_clip);
    let inner_v = table_flags.contains(TableFlags::BORDERS_INNER_V);
    let outer_v = table_flags.contains(TableFlags::BORDERS_OUTER_V);
    let outer_h = table_flags.contains(TableFlags::BORDERS_OUTER_H);
    let inner_h = table_flags.contains(TableFlags::BORDERS_INNER_H);

    ctx.draw_lists[dl_idx].push_clip_rect(clip.min, clip.max, false);
    for (idx, hdr) in headers.iter().enumerate() {
        if hdr.column_index < 0 || hdr.column_index as usize >= col_count {
            continue;
        }
        let ci = hdr.column_index as usize;
        if !ctx.tables[tidx].columns[ci].is_enabled {
            continue;
        }
        let is_first = idx == 0;
        let is_last = idx + 1 == headers.len();
        let draw_left = if is_first { outer_v || inner_v } else { inner_v };
        let draw_right = if is_last { outer_v || inner_v } else { false };
        emit_single_angled_header(
            ctx,
            tidx,
            ci,
            angle_rad,
            text_align,
            raw_row_y1,
            row_y1,
            row_h,
            hdr.text_color,
            hdr.bg_color0,
            hdr.bg_color1,
            draw_left,
            draw_right,
            outer_h,
            inner_h || outer_h,
        );
    }
    ctx.draw_lists[dl_idx].pop_clip_rect();
    ctx.tables[tidx].header_row_height = row_h;
    row_h
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{begin_table_ex, end_table, table_setup_column_ex};
    use crate::types::{Cond, im_col32};

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn make_test_atlas() -> FontAtlas {
        let mut atlas = FontAtlas::new();
        atlas.tex_id = 7;
        atlas.font_size = 13.0;
        atlas.glyphs.insert(
            'A',
            FontGlyph {
                codepoint: 'A',
                advance_x: 8.0,
                x0: 0.0,
                y0: 0.0,
                x1: 7.0,
                y1: 11.0,
                u0: 0.0,
                v0: 0.0,
                u1: 0.5,
                v1: 0.5,
            },
        );
        atlas.glyphs.insert(
            'B',
            FontGlyph {
                codepoint: 'B',
                advance_x: 8.0,
                x0: 0.0,
                y0: 0.0,
                x1: 7.0,
                y1: 11.0,
                u0: 0.5,
                v0: 0.0,
                u1: 1.0,
                v1: 0.5,
            },
        );
        atlas
    }

    #[test]
    fn angle_clamping_handles_limits_and_non_finite() {
        assert_eq!(clamp_angled_header_angle(f32::NAN), DEFAULT_ANGLED_HEADERS_ANGLE);
        assert_eq!(
            clamp_angled_header_angle(f32::INFINITY),
            DEFAULT_ANGLED_HEADERS_ANGLE
        );
        assert_eq!(
            clamp_angled_header_angle(-90.0_f32.to_radians()),
            MIN_ANGLED_HEADERS_ANGLE
        );
        assert_eq!(
            clamp_angled_header_angle(85.0_f32.to_radians()),
            MAX_ANGLED_HEADERS_ANGLE
        );
        assert!(approx_eq(
            clamp_angled_header_angle(35.0_f32.to_radians()),
            DEFAULT_ANGLED_HEADERS_ANGLE,
            1e-6
        ));
    }

    #[test]
    fn basis_is_orthonormal_and_preserves_positive_winding() {
        for deg in [-50.0_f32, -35.0, -15.0, 0.0, 15.0, 35.0, 50.0] {
            let b = calc_angled_header_basis(deg.to_radians());
            assert!(approx_eq(b.u.length(), 1.0, 1e-5), "u not unit at {deg}°");
            assert!(approx_eq(b.v.length(), 1.0, 1e-5), "v not unit at {deg}°");
            assert!(approx_eq(b.u.dot(b.v), 0.0, 1e-5), "u,v not orthogonal at {deg}°");
            let cross = b.u.x * b.v.y - b.u.y * b.v.x;
            assert!(
                approx_eq(cross, 1.0, 1e-5),
                "expected CW winding cross=+1 at {deg}°, got {cross}"
            );
            assert!(b.cos_a > 0.0);
        }

        let pos = calc_angled_header_basis(35.0_f32.to_radians());
        assert!(!pos.is_negative);
        assert!(pos.u.x > 0.0 && pos.u.y < 0.0); // up-right

        let neg = calc_angled_header_basis(-35.0_f32.to_radians());
        assert!(neg.is_negative);
        assert!(neg.u.x > 0.0 && neg.u.y > 0.0); // down-right

        let zero = calc_angled_header_basis(0.0);
        assert!(approx_eq(zero.slope, 0.0, 1e-6));
        assert!(approx_eq(zero.u.x, 0.0, 1e-6));
        assert!(approx_eq(zero.u.y, -1.0, 1e-6));
    }

    #[test]
    fn row_height_matches_vertical_projection_at_key_angles() {
        let pad = Vec2::new(4.0, 2.0);
        // At 0°, full padded label width becomes row height.
        let h0 = calc_angled_header_row_height(100.0, 13.0, pad, 0.0);
        assert_eq!(h0, 108.0);

        // At 35°, height is strictly smaller than at 0° yet larger than one flat header row.
        let h35 = calc_angled_header_row_height(100.0, 13.0, pad, DEFAULT_ANGLED_HEADERS_ANGLE);
        assert!(h35 < h0 && h35 > 17.0);

        // Symmetry: +35° and -35° produce identical heights.
        let hm35 = calc_angled_header_row_height(100.0, 13.0, pad, -DEFAULT_ANGLED_HEADERS_ANGLE);
        assert_eq!(h35, hm35);

        // Empty label still reserves at least one standard header row height.
        let h_min = calc_angled_header_row_height(0.0, 13.0, pad, DEFAULT_ANGLED_HEADERS_ANGLE);
        assert_eq!(h_min, 17.0);
    }

    #[test]
    fn quad_geometry_preserves_area_and_slant_overhang() {
        let pad = Vec2::new(4.0, 2.0);
        let q_pos = calc_angled_header_quad(
            100.0,
            130.0,
            20.0,
            100.0,
            35.0_f32.to_radians(),
            Vec2::new(50.0, 13.0),
            DEFAULT_ANGLED_HEADERS_TEXT_ALIGN,
            pad,
        );
        assert!(approx_eq(q_pos.signed_area(), 30.0 * 80.0, 1e-2));
        assert!(q_pos.p_tl.x > q_pos.p_bl.x);
        assert!(approx_eq(q_pos.p_bl.x, 100.0, 1e-6));
        assert!(approx_eq(q_pos.p_br.x, 130.0, 1e-6));
        assert!(q_pos.perpendicular_width() < q_pos.width);
        assert!(q_pos.slant_length() > q_pos.height);

        let q_neg = calc_angled_header_quad(
            100.0,
            130.0,
            20.0,
            100.0,
            -35.0_f32.to_radians(),
            Vec2::new(50.0, 13.0),
            DEFAULT_ANGLED_HEADERS_TEXT_ALIGN,
            pad,
        );
        assert!(approx_eq(q_neg.signed_area(), 30.0 * 80.0, 1e-2));
        assert!(q_neg.p_tl.x < q_neg.p_bl.x);
        assert!(approx_eq(q_neg.offset_x, -q_pos.offset_x, 1e-4));
    }

    #[test]
    fn parallelogram_hit_test_matches_slanted_edges() {
        let q = calc_angled_header_quad(
            100.0,
            130.0,
            0.0,
            100.0,
            35.0_f32.to_radians(),
            Vec2::new(40.0, 13.0),
            DEFAULT_ANGLED_HEADERS_TEXT_ALIGN,
            Vec2::new(4.0, 2.0),
        );
        // Bottom midpoint is inside.
        assert!(q.contains(Vec2::new(115.0, 99.0)));
        // Directly above bottom midpoint (y=10) has shifted right by ~63px, so x=115 is outside!
        assert!(!q.contains(Vec2::new(115.0, 10.0)));
        // Shifted midpoint near the top edge is inside.
        let top_mid_x = q.center_x_at_y(10.0);
        assert!(angled_header_contains_point(&q, Vec2::new(top_mid_x, 10.0)));
        // Vertical half-open bounds [y_top, y_bot).
        assert!(!q.contains(Vec2::new(115.0, 100.0)));
        assert!(!q.contains(Vec2::new(q.center_x_at_y(-0.1), -0.1)));
    }

    #[test]
    fn row_bounds_expand_toward_lean_direction() {
        let b_pos = calc_angled_header_row_bounds(50.0, 200.0, 10.0, 90.0, 35.0_f32.to_radians());
        assert_eq!(b_pos.min.x, 50.0);
        assert!(b_pos.max.x > 200.0);

        let b_neg = calc_angled_header_row_bounds(50.0, 200.0, 10.0, 90.0, -35.0_f32.to_radians());
        assert!(b_neg.min.x < 50.0);
        assert_eq!(b_neg.max.x, 200.0);

        let b_zero = calc_angled_header_row_bounds(50.0, 200.0, 10.0, 90.0, 0.0);
        assert_eq!(b_zero, Rect::from_coords(50.0, 10.0, 200.0, 90.0));
    }

    #[test]
    fn rotated_glyph_quad_preserves_dimensions_and_winding() {
        let atlas = make_test_atlas();
        let glyph = atlas.glyph('A').unwrap();
        let basis = calc_angled_header_basis(35.0_f32.to_radians());
        let [a, b, c, d] = transform_glyph_quad(Vec2::new(100.0, 100.0), basis, glyph, 4.0);
        assert!(approx_eq((b - a).length(), glyph.x1 - glyph.x0, 1e-4));
        assert!(approx_eq((d - a).length(), glyph.y1 - glyph.y0, 1e-4));
        let cross = (b - a).x * (d - a).y - (b - a).y * (d - a).x;
        assert!(cross > 0.0, "rotated glyph quad must remain CW");
        // Verify parallelogram closure: c == b + (d - a).
        assert!(approx_eq(c.x, b.x + (d.x - a.x), 1e-4));
        assert!(approx_eq(c.y, b.y + (d.y - a.y), 1e-4));
    }

    #[test]
    fn draw_angled_header_cell_emits_bg_borders_text_and_sort_arrow() {
        let atlas = make_test_atlas();
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let quad = calc_angled_header_quad(
            40.0,
            70.0,
            20.0,
            100.0,
            DEFAULT_ANGLED_HEADERS_ANGLE,
            atlas.calc_text_size("AB"),
            DEFAULT_ANGLED_HEADERS_TEXT_ALIGN,
            Vec2::new(4.0, 2.0),
        );
        draw_angled_header_cell(
            &mut dl,
            &atlas,
            &quad,
            "AB##Hidden",
            im_col32(50, 50, 60, 255),
            im_col32(255, 255, 255, 255),
            im_col32(120, 120, 130, 255),
            true,
            true,
            true,
            true,
            SortDirection::Ascending,
        );
        assert!(!dl.vtx_buffer.is_empty());
        assert!(!dl.idx_buffer.is_empty());
        // Sort triangle returns None when unsorted.
        assert!(quad.sort_triangle(4.0, 3.0, SortDirection::None).is_none());
        assert!(quad.sort_triangle(4.0, 3.0, SortDirection::Descending).is_some());
    }

    #[test]
    fn table_angled_headers_row_and_ex_integrate_with_context() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.fonts = make_test_atlas();
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), Cond::ALWAYS);
        ctx.begin("AngledTableWin");

        let angled_flag = TableColumnFlags::from_bits_retain(TABLE_COLUMN_FLAG_ANGLED_HEADER);
        assert!(begin_table_ex(
            &mut ctx,
            "AngledTable",
            3,
            TableFlags::BORDERS | TableFlags::SORTABLE,
            Vec2::ZERO,
            0.0,
        ));
        table_setup_column_ex(&mut ctx, "Name", TableColumnFlags::NONE, 0.0, Id::INVALID);
        table_setup_column_ex(&mut ctx, "AB", angled_flag, 0.0, Id::INVALID);
        table_setup_column_ex(&mut ctx, "BA", angled_flag, 0.0, Id::INVALID);

        table_angled_headers_row(&mut ctx);
        let tidx = ctx.current_table_idx.unwrap();
        assert!(ctx.tables[tidx].header_row_height > ctx.fonts.font_size);

        let headers = [
            AngledHeaderData::new(1),
            AngledHeaderData::with_colors(
                2,
                im_col32(255, 255, 0, 255),
                im_col32(40, 60, 80, 255),
                0,
            ),
        ];
        let h_ex = table_angled_headers_row_ex(
            &mut ctx,
            Id(99),
            -30.0_f32.to_radians(),
            24.0,
            Vec2::new(0.5, 0.5),
            &headers,
        );
        assert!(h_ex > ctx.fonts.font_size);

        end_table(&mut ctx);
        ctx.end();

        let dd = ctx.render();
        assert!(dd.valid);
        assert!(!dd.vertices.is_empty());
        assert!(!dd.indices.is_empty());
    }
}
