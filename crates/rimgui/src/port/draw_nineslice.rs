// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure safe Rust 1:1 port of Dear ImGui's frame, indicator, software mouse
//! cursor, arbitrary/rounded image quad helpers, and a crisp 9-slice panel
//! drawer.
//!
//! Covers:
//! - [`render_frame`], [`render_frame_border`], [`render_frame_border_ex`]
//!   (`ImGui::RenderFrame` / `ImGui::RenderFrameBorder`)
//! - [`NavRenderCursorFlags`], [`render_nav_cursor`], [`render_nav_cursor_ex`]
//!   (`ImGui::RenderNavCursor` / `ImGui::RenderNavHighlight`)
//! - [`render_check_mark`] (`ImGui::RenderCheckMark`)
//! - [`render_bullet`], [`render_bullet_ex`] (`ImGui::RenderBullet`)
//! - [`render_arrow`], [`render_arrow_ex`] (`ImGui::RenderArrow`)
//! - [`render_arrow_pointing_at`] (`ImGui::RenderArrowPointingAt`)
//! - [`render_mouse_cursor`], [`render_mouse_cursor_default`],
//!   [`mouse_cursor_hotspot`] (`ImGui::RenderMouseCursor`, all [`MouseCursor`]
//!   shapes)
//! - [`add_image_quad`], [`add_image_quad_default_uv`]
//!   (`ImDrawList::AddImageQuad`)
//! - [`add_image_rounded`], [`add_image_rounded_ex`]
//!   (`ImDrawList::AddImageRounded`)
//! - [`NineSliceInsets`], [`add_nine_slice_image`],
//!   [`add_nine_slice_image_ex`], [`add_nine_slice_image_uv`]
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, and zero
//! heap allocations per call.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::draw::DrawList;
use crate::types::{
    Col, Direction, DrawFlags, IM_COL32_A_MASK, IM_COL32_BLACK, IM_COL32_WHITE, MouseCursor, Rect,
    Style, Vec2, im_col32,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default reference font height used by [`render_arrow`] when no explicit
/// font size is supplied (matches [`crate::draw::FontAtlas::new`]).
pub const DEFAULT_ARROW_FONT_SIZE: f32 = 13.0;

/// Default bullet circle radius matching Dear ImGui's `RenderBullet`.
pub const DEFAULT_BULLET_RADIUS: f32 = 4.0;

/// Default bullet tessellation segment count matching Dear ImGui.
pub const DEFAULT_BULLET_SEGMENTS: usize = 8;

/// Default translucent shadow color for software mouse cursors.
pub const DEFAULT_CURSOR_SHADOW_COL: u32 = im_col32(0, 0, 0, 128);

/// Default navigation cursor stroke thickness in pixels.
const NAV_CURSOR_THICKNESS: f32 = 2.0;

/// Default outer expansion of the navigation cursor beyond the item rect.
const NAV_CURSOR_DISTANCE: f32 = 3.0;

// ---------------------------------------------------------------------------
// NavRenderCursorFlags (ImGuiNavRenderCursorFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Flags controlling [`render_nav_cursor`] / [`render_nav_cursor_ex`],
    /// matching Dear ImGui's `ImGuiNavRenderCursorFlags_`.
    pub struct NavRenderCursorFlags(u32) {
        /// Standard padded highlight around the target rectangle.
        const NONE = 0;
        /// Compact highlight drawn flush along the target rectangle.
        const COMPACT = 1 << 0;
        /// Always draw even when keyboard/gamepad navigation is not active.
        const ALWAYS_DRAW = 1 << 1;
        /// Disable corner rounding even if `style.frame_rounding > 0.0`.
        const NO_ROUNDING = 1 << 2;
    }
}

// ---------------------------------------------------------------------------
// Frame & border rendering (ImGui::RenderFrame / RenderFrameBorder)
// ---------------------------------------------------------------------------

/// Renders a filled UI frame with an optional shadow + border outline,
/// matching Dear ImGui's `ImGui::RenderFrame`.
///
/// The border and its `(1, 1)` drop shadow are emitted only when `border` is
/// `true` and `style.frame_border_size > 0.0`.
pub fn render_frame(
    draw_list: &mut DrawList,
    p_min: Vec2,
    p_max: Vec2,
    fill_col: u32,
    border: bool,
    rounding: f32,
    style: &Style,
) {
    draw_list.add_rect_filled_ex(p_min, p_max, fill_col, rounding, DrawFlags::NONE);
    if border {
        render_frame_border(draw_list, p_min, p_max, rounding, style);
    }
}

/// Renders the drop-shadowed frame border using `style.frame_border_size`,
/// [`Col::BorderShadow`], and [`Col::Border`], matching Dear ImGui's
/// `ImGui::RenderFrameBorder`.
#[inline]
pub fn render_frame_border(
    draw_list: &mut DrawList,
    p_min: Vec2,
    p_max: Vec2,
    rounding: f32,
    style: &Style,
) {
    render_frame_border_ex(
        draw_list,
        p_min,
        p_max,
        rounding,
        style.frame_border_size,
        style.color_u32(Col::Border),
        style.color_u32(Col::BorderShadow),
        DrawFlags::NONE,
    );
}

/// Extended frame border helper with explicit border size, colors, and corner
/// rounding flags.
#[allow(clippy::too_many_arguments)]
pub fn render_frame_border_ex(
    draw_list: &mut DrawList,
    p_min: Vec2,
    p_max: Vec2,
    rounding: f32,
    border_size: f32,
    border_col: u32,
    border_shadow_col: u32,
    flags: DrawFlags,
) {
    if border_size <= 0.0 || p_min.x >= p_max.x || p_min.y >= p_max.y {
        return;
    }
    if (border_shadow_col & IM_COL32_A_MASK) != 0 {
        let shadow_off = Vec2::ONE;
        draw_list.add_rect_ex(
            p_min + shadow_off,
            p_max + shadow_off,
            border_shadow_col,
            rounding,
            flags,
            border_size,
        );
    }
    if (border_col & IM_COL32_A_MASK) != 0 {
        draw_list.add_rect_ex(p_min, p_max, border_col, rounding, flags, border_size);
    }
}

// ---------------------------------------------------------------------------
// Navigation cursor highlight (ImGui::RenderNavCursor / RenderNavHighlight)
// ---------------------------------------------------------------------------

/// Draws the keyboard/gamepad navigation cursor rectangle around `bb`,
/// matching Dear ImGui's `ImGui::RenderNavCursor`.
///
/// When `nav_highlight_visible` is `false` and
/// [`NavRenderCursorFlags::ALWAYS_DRAW`] is not set, nothing is emitted.
pub fn render_nav_cursor(
    draw_list: &mut DrawList,
    bb: Rect,
    nav_highlight_visible: bool,
    flags: NavRenderCursorFlags,
    style: &Style,
) {
    if !nav_highlight_visible && !flags.contains(NavRenderCursorFlags::ALWAYS_DRAW) {
        return;
    }
    let col = style.color_u32(Col::NavCursor);
    let rounding = if flags.contains(NavRenderCursorFlags::NO_ROUNDING) {
        0.0
    } else if flags.contains(NavRenderCursorFlags::COMPACT) {
        style.frame_rounding
    } else if style.frame_rounding > 0.0 {
        style.frame_rounding + 1.0
    } else {
        0.0
    };
    render_nav_cursor_ex(draw_list, bb, col, rounding, NAV_CURSOR_THICKNESS, flags, None);
}

/// Extended navigation cursor renderer with explicit color, rounding,
/// thickness, and optional scissor clip rectangle.
pub fn render_nav_cursor_ex(
    draw_list: &mut DrawList,
    bb: Rect,
    col: u32,
    rounding: f32,
    thickness: f32,
    flags: NavRenderCursorFlags,
    clip_rect: Option<Rect>,
) {
    if (col & IM_COL32_A_MASK) == 0 || thickness <= 0.0 || bb.is_inverted() {
        return;
    }

    let compact = flags.contains(NavRenderCursorFlags::COMPACT);
    let mut display_rect = if compact {
        bb
    } else {
        bb.expand(NAV_CURSOR_DISTANCE)
    };
    display_rect = display_rect.floor();

    if display_rect.is_empty() {
        return;
    }

    let draw_rounding = if flags.contains(NavRenderCursorFlags::NO_ROUNDING) {
        0.0
    } else {
        rounding.max(0.0)
    };

    if let Some(cr) = clip_rect {
        if compact {
            display_rect = display_rect.clip_with(cr);
            if display_rect.is_empty() {
                return;
            }
            draw_list.add_rect_ex(
                display_rect.min,
                display_rect.max,
                col,
                draw_rounding,
                DrawFlags::NONE,
                thickness,
            );
        } else {
            draw_list.push_clip_rect(cr.min, cr.max, true);
            draw_list.add_rect_ex(
                display_rect.min,
                display_rect.max,
                col,
                draw_rounding,
                DrawFlags::NONE,
                thickness,
            );
            draw_list.pop_clip_rect();
        }
    } else {
        draw_list.add_rect_ex(
            display_rect.min,
            display_rect.max,
            col,
            draw_rounding,
            DrawFlags::NONE,
            thickness,
        );
    }
}

// ---------------------------------------------------------------------------
// Check mark, bullet, and arrows (imgui_widgets.cpp)
// ---------------------------------------------------------------------------

/// Draws a crisp anti-aliased checkmark inside the square `[pos, pos + sz]`,
/// matching Dear ImGui's `ImGui::RenderCheckMark`.
pub fn render_check_mark(draw_list: &mut DrawList, pos: Vec2, col: u32, sz: f32) {
    if (col & IM_COL32_A_MASK) == 0 || sz <= 0.0 || !sz.is_finite() {
        return;
    }
    let thickness = (sz / 5.0).max(1.0);
    let inner_sz = (sz - thickness * 0.5).max(0.0);
    let origin = pos + Vec2::splat(thickness * 0.25);

    let third = inner_sz / 3.0;
    let bx = origin.x + third;
    let by = origin.y + inner_sz - third * 0.5;

    draw_list.path_clear();
    draw_list.path_line_to(Vec2::new(bx - third, by - third));
    draw_list.path_line_to(Vec2::new(bx, by));
    draw_list.path_line_to(Vec2::new(bx + third * 2.0, by - third * 2.0));
    draw_list.path_stroke(col, DrawFlags::NONE, thickness);
}

/// Draws a filled bullet dot centered at `pos` with Dear ImGui's default
/// radius (`4.0`) and segment count (`8`), matching `ImGui::RenderBullet`.
#[inline]
pub fn render_bullet(draw_list: &mut DrawList, pos: Vec2, col: u32) {
    render_bullet_ex(draw_list, pos, col, DEFAULT_BULLET_RADIUS);
}

/// Draws a filled bullet dot centered at `pos` with a custom `radius`.
#[inline]
pub fn render_bullet_ex(draw_list: &mut DrawList, pos: Vec2, col: u32, radius: f32) {
    if (col & IM_COL32_A_MASK) == 0 || radius < 0.5 || !radius.is_finite() {
        return;
    }
    draw_list.add_circle_filled_ex(pos, radius, col, DEFAULT_BULLET_SEGMENTS);
}

/// Draws a filled equilateral triangle arrow matching Dear ImGui's
/// `ImGui::RenderArrow`, using [`DEFAULT_ARROW_FONT_SIZE`].
#[inline]
pub fn render_arrow(draw_list: &mut DrawList, pos: Vec2, col: u32, dir: Direction, scale: f32) {
    render_arrow_ex(draw_list, pos, col, dir, scale, DEFAULT_ARROW_FONT_SIZE);
}

/// Draws a filled equilateral triangle arrow scaled relative to `font_size`,
/// matching Dear ImGui's `ImGui::RenderArrow`.
///
/// Triangle vertices are always emitted in clockwise winding order in screen
/// space (`+Y` down) so anti-aliased fill fringes point outward.
pub fn render_arrow_ex(
    draw_list: &mut DrawList,
    pos: Vec2,
    col: u32,
    dir: Direction,
    scale: f32,
    font_size: f32,
) {
    if (col & IM_COL32_A_MASK) == 0 || scale <= 0.0 || font_size <= 0.0 {
        return;
    }

    let h = font_size;
    let mut r = h * 0.40 * scale;
    let center = pos + Vec2::new(h * 0.50, h * 0.50 * scale);

    let (a, b, c) = match dir {
        Direction::Up | Direction::Down => {
            if dir == Direction::Up {
                r = -r;
            }
            (
                Vec2::new(0.000, 0.750) * r,
                Vec2::new(-0.866, -0.750) * r,
                Vec2::new(0.866, -0.750) * r,
            )
        }
        Direction::Left | Direction::Right => {
            if dir == Direction::Left {
                r = -r;
            }
            (
                Vec2::new(0.750, 0.000) * r,
                Vec2::new(-0.750, 0.866) * r,
                Vec2::new(-0.750, -0.866) * r,
            )
        }
        Direction::None => return,
    };

    draw_list.add_triangle_filled(center + a, center + b, center + c, col);
}

/// Draws a filled triangle whose apex sits exactly at `pos` and points toward
/// `dir`, matching Dear ImGui's `ImGui::RenderArrowPointingAt`.
///
/// All four directions emit vertices in clockwise winding order (`+Y` down).
pub fn render_arrow_pointing_at(
    draw_list: &mut DrawList,
    pos: Vec2,
    half_sz: Vec2,
    dir: Direction,
    col: u32,
) {
    if (col & IM_COL32_A_MASK) == 0 || half_sz.x <= 0.0 || half_sz.y <= 0.0 {
        return;
    }

    match dir {
        Direction::Left => draw_list.add_triangle_filled(
            Vec2::new(pos.x + half_sz.x, pos.y - half_sz.y),
            Vec2::new(pos.x + half_sz.x, pos.y + half_sz.y),
            pos,
            col,
        ),
        Direction::Right => draw_list.add_triangle_filled(
            Vec2::new(pos.x - half_sz.x, pos.y + half_sz.y),
            Vec2::new(pos.x - half_sz.x, pos.y - half_sz.y),
            pos,
            col,
        ),
        Direction::Up => draw_list.add_triangle_filled(
            Vec2::new(pos.x + half_sz.x, pos.y + half_sz.y),
            Vec2::new(pos.x - half_sz.x, pos.y + half_sz.y),
            pos,
            col,
        ),
        Direction::Down => draw_list.add_triangle_filled(
            Vec2::new(pos.x - half_sz.x, pos.y - half_sz.y),
            Vec2::new(pos.x + half_sz.x, pos.y - half_sz.y),
            pos,
            col,
        ),
        Direction::None => {}
    }
}

// ---------------------------------------------------------------------------
// Software mouse cursors (ImGui::RenderMouseCursor)
// ---------------------------------------------------------------------------

/// Returns the unscaled hotspot offset for `mouse_cursor`, relative to the
/// cursor's top-left anchor.
#[inline]
pub const fn mouse_cursor_hotspot(mouse_cursor: MouseCursor) -> Vec2 {
    match mouse_cursor {
        MouseCursor::None => Vec2::ZERO,
        MouseCursor::Arrow => Vec2::ZERO,
        MouseCursor::TextInput => Vec2::new(0.0, 0.0),
        MouseCursor::ResizeAll => Vec2::ZERO,
        MouseCursor::ResizeNS => Vec2::ZERO,
        MouseCursor::ResizeEW => Vec2::ZERO,
        MouseCursor::ResizeNESW => Vec2::ZERO,
        MouseCursor::ResizeNWSE => Vec2::ZERO,
        MouseCursor::Hand => Vec2::new(5.5, 1.0),
        MouseCursor::NotAllowed => Vec2::ZERO,
    }
}

/// Renders a software mouse cursor using `style.mouse_cursor_scale` and
/// Dear ImGui's default white-fill / black-border / translucent-shadow palette.
#[inline]
pub fn render_mouse_cursor_default(
    draw_list: &mut DrawList,
    pos: Vec2,
    mouse_cursor: MouseCursor,
    style: &Style,
) {
    render_mouse_cursor(
        draw_list,
        pos,
        style.mouse_cursor_scale,
        mouse_cursor,
        IM_COL32_WHITE,
        IM_COL32_BLACK,
        DEFAULT_CURSOR_SHADOW_COL,
    );
}

/// Renders a crisp software mouse cursor for every [`MouseCursor`] shape in
/// three layered passes (shadow, border, fill), matching Dear ImGui's
/// `ImGui::RenderMouseCursor`.
pub fn render_mouse_cursor(
    draw_list: &mut DrawList,
    pos: Vec2,
    scale: f32,
    mouse_cursor: MouseCursor,
    col_fill: u32,
    col_border: u32,
    col_shadow: u32,
) {
    if mouse_cursor == MouseCursor::None || scale <= 0.0 || !scale.is_finite() {
        return;
    }
    if ((col_fill | col_border | col_shadow) & IM_COL32_A_MASK) == 0 {
        return;
    }

    let shadow_off = Vec2::new(1.0, 2.0) * scale;
    let passes = [
        (pos + shadow_off, col_shadow, 1.15 * scale),
        (pos, col_border, 1.0 * scale),
        (pos, col_fill, 0.0),
    ];

    for (base, col, expand) in passes {
        if (col & IM_COL32_A_MASK) == 0 {
            continue;
        }
        match mouse_cursor {
            MouseCursor::None => return,
            MouseCursor::Arrow => draw_cursor_arrow(draw_list, base, scale, col, expand),
            MouseCursor::TextInput => draw_cursor_text_input(draw_list, base, scale, col, expand),
            MouseCursor::ResizeAll => draw_cursor_resize_all(draw_list, base, scale, col, expand),
            MouseCursor::ResizeNS => {
                draw_double_arrow(draw_list, base, Vec2::new(0.0, 1.0), scale, col, expand);
            }
            MouseCursor::ResizeEW => {
                draw_double_arrow(draw_list, base, Vec2::new(1.0, 0.0), scale, col, expand);
            }
            MouseCursor::ResizeNESW => {
                const INV_SQRT2: f32 = core::f32::consts::FRAC_1_SQRT_2;
                draw_double_arrow(
                    draw_list,
                    base,
                    Vec2::new(INV_SQRT2, -INV_SQRT2),
                    scale,
                    col,
                    expand,
                );
            }
            MouseCursor::ResizeNWSE => {
                const INV_SQRT2: f32 = core::f32::consts::FRAC_1_SQRT_2;
                draw_double_arrow(
                    draw_list,
                    base,
                    Vec2::new(INV_SQRT2, INV_SQRT2),
                    scale,
                    col,
                    expand,
                );
            }
            MouseCursor::Hand => draw_cursor_hand(draw_list, base, scale, col, expand),
            MouseCursor::NotAllowed => draw_cursor_not_allowed(draw_list, base, scale, col, expand),
        }
    }
}

/// Emits a strictly clockwise oriented quad around segment `[a, b]` with
/// half-width `half_w`, given unit `dir` and `perp = (-dir.y, dir.x)`.
#[inline]
fn draw_oriented_quad_cw(
    draw_list: &mut DrawList,
    a: Vec2,
    b: Vec2,
    perp: Vec2,
    half_w: f32,
    col: u32,
) {
    let off = perp * half_w;
    let pts = [a - off, b - off, b + off, a + off];
    draw_list.add_convex_poly_filled(&pts, col);
}

/// Emits a rounded capsule between `p0` and `p1` with radius `radius`.
fn draw_capsule(draw_list: &mut DrawList, p0: Vec2, p1: Vec2, radius: f32, col: u32) {
    if radius < 0.5 {
        return;
    }
    let delta = p1 - p0;
    let len_sq = delta.length_sqr();
    draw_list.add_circle_filled_ex(p0, radius, col, 12);
    if len_sq > 1e-4 {
        let dir = delta * len_sq.sqrt().recip();
        let perp = Vec2::new(-dir.y, dir.x);
        draw_oriented_quad_cw(draw_list, p0, p1, perp, radius, col);
        draw_list.add_circle_filled_ex(p1, radius, col, 12);
    }
}

fn draw_cursor_arrow(draw_list: &mut DrawList, base: Vec2, scale: f32, col: u32, expand: f32) {
    let p_tip = base;
    let p_left = base + Vec2::new(0.0, 15.0) * scale;
    let p_notch_l = base + Vec2::new(4.0, 11.5) * scale;
    let p_tail_bl = base + Vec2::new(6.8, 17.5) * scale;
    let p_tail_br = base + Vec2::new(9.0, 16.5) * scale;
    let p_notch_r = base + Vec2::new(6.2, 10.6) * scale;
    let p_right = base + Vec2::new(10.8, 10.6) * scale;

    if expand > 0.0 {
        let outline = [
            p_tip, p_right, p_notch_r, p_tail_br, p_tail_bl, p_notch_l, p_left,
        ];
        draw_list.add_polyline(&outline, col, DrawFlags::CLOSED, expand * 2.0);
    }

    // Decomposed into 3 CW triangles + 1 strictly convex CW tail quad.
    draw_list.add_triangle_filled(p_tip, p_right, p_notch_r, col);
    draw_list.add_triangle_filled(p_tip, p_notch_r, p_notch_l, col);
    draw_list.add_triangle_filled(p_tip, p_notch_l, p_left, col);
    draw_list.add_convex_poly_filled(&[p_notch_l, p_notch_r, p_tail_br, p_tail_bl], col);
}

fn draw_cursor_text_input(
    draw_list: &mut DrawList,
    center: Vec2,
    scale: f32,
    col: u32,
    expand: f32,
) {
    let half_h = 8.0 * scale;
    let half_serif = 3.5 * scale;
    let half_w = 0.85 * scale + expand;
    let bar_h = 1.6 * scale + expand * 2.0;

    // Vertical stem
    draw_list.add_rect_filled(
        Vec2::new(center.x - half_w, center.y - half_h - expand),
        Vec2::new(center.x + half_w, center.y + half_h + expand),
        col,
    );
    // Top serif bar
    draw_list.add_rect_filled(
        Vec2::new(center.x - half_serif - expand, center.y - half_h - bar_h * 0.5),
        Vec2::new(center.x + half_serif + expand, center.y - half_h + bar_h * 0.5),
        col,
    );
    // Bottom serif bar
    draw_list.add_rect_filled(
        Vec2::new(center.x - half_serif - expand, center.y + half_h - bar_h * 0.5),
        Vec2::new(center.x + half_serif + expand, center.y + half_h + bar_h * 0.5),
        col,
    );
}

/// Draws a symmetric double-headed resize arrow aligned along unit vector `dir`.
fn draw_double_arrow(
    draw_list: &mut DrawList,
    center: Vec2,
    dir: Vec2,
    scale: f32,
    col: u32,
    expand: f32,
) {
    let dir = dir.normalized_or_zero();
    if dir.length_sqr() == 0.0 {
        return;
    }
    let perp = Vec2::new(-dir.y, dir.x);
    let shaft_half = 4.6 * scale;
    let head_len = 4.2 * scale + expand * 1.4;
    let head_half_w = 3.6 * scale + expand * 1.15;
    let shaft_half_w = 1.0 * scale + expand;

    draw_oriented_quad_cw(
        draw_list,
        center - dir * shaft_half,
        center + dir * shaft_half,
        perp,
        shaft_half_w,
        col,
    );

    // Positive-direction arrowhead (CW when dir x perp > 0).
    let base_pos = center + dir * (shaft_half - expand * 0.35);
    draw_list.add_triangle_filled(
        base_pos + dir * head_len,
        base_pos + perp * head_half_w,
        base_pos - perp * head_half_w,
        col,
    );

    // Negative-direction arrowhead (negating both dir and perp keeps CW).
    let nd = -dir;
    let np = -perp;
    let base_neg = center + nd * (shaft_half - expand * 0.35);
    draw_list.add_triangle_filled(
        base_neg + nd * head_len,
        base_neg + np * head_half_w,
        base_neg - np * head_half_w,
        col,
    );
}

fn draw_cursor_resize_all(
    draw_list: &mut DrawList,
    center: Vec2,
    scale: f32,
    col: u32,
    expand: f32,
) {
    draw_double_arrow(draw_list, center, Vec2::new(1.0, 0.0), scale, col, expand);
    draw_double_arrow(draw_list, center, Vec2::new(0.0, 1.0), scale, col, expand);
}

fn draw_cursor_hand(draw_list: &mut DrawList, base: Vec2, scale: f32, col: u32, expand: f32) {
    let off = base - mouse_cursor_hotspot(MouseCursor::Hand) * scale;
    let s = scale;

    // Pointing index finger
    draw_capsule(
        draw_list,
        off + Vec2::new(5.5, 1.8) * s,
        off + Vec2::new(5.5, 9.5) * s,
        1.55 * s + expand,
        col,
    );
    // Thumb angled to the left
    draw_capsule(
        draw_list,
        off + Vec2::new(1.8, 9.8) * s,
        off + Vec2::new(4.2, 13.0) * s,
        1.5 * s + expand,
        col,
    );
    // Middle, ring, and pinky curled knuckles
    draw_capsule(
        draw_list,
        off + Vec2::new(8.2, 6.8) * s,
        off + Vec2::new(8.2, 10.6) * s,
        1.45 * s + expand,
        col,
    );
    draw_capsule(
        draw_list,
        off + Vec2::new(10.8, 7.6) * s,
        off + Vec2::new(10.8, 11.4) * s,
        1.4 * s + expand,
        col,
    );
    draw_capsule(
        draw_list,
        off + Vec2::new(13.1, 8.8) * s,
        off + Vec2::new(13.1, 12.2) * s,
        1.3 * s + expand,
        col,
    );
    // Palm body connecting knuckles down to the wrist
    draw_list.add_rect_filled_ex(
        off + Vec2::new(4.0, 8.6) * s - Vec2::splat(expand),
        off + Vec2::new(14.0, 15.6) * s + Vec2::splat(expand),
        col,
        2.5 * s,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    // Lower wrist cuff
    draw_list.add_rect_filled_ex(
        off + Vec2::new(5.0, 13.8) * s - Vec2::new(expand, 0.0),
        off + Vec2::new(12.8, 17.4) * s + Vec2::splat(expand),
        col,
        1.5 * s,
        DrawFlags::ROUND_CORNERS_BOTTOM,
    );
}

fn draw_cursor_not_allowed(
    draw_list: &mut DrawList,
    center: Vec2,
    scale: f32,
    col: u32,
    expand: f32,
) {
    let radius = 7.0 * scale;
    let thickness = 2.1 * scale + expand * 2.0;
    draw_list.add_circle_ex(center, radius, col, 20, thickness);

    let diag = radius * core::f32::consts::FRAC_1_SQRT_2 * 0.92;
    let p0 = center + Vec2::new(-diag, -diag);
    let p1 = center + Vec2::new(diag, diag);
    let dir = (p1 - p0).normalized_or_zero();
    let perp = Vec2::new(-dir.y, dir.x);
    draw_oriented_quad_cw(draw_list, p0, p1, perp, thickness * 0.5, col);
}

// ---------------------------------------------------------------------------
// Image quads & rounded images (ImDrawList::AddImageQuad / AddImageRounded)
// ---------------------------------------------------------------------------

/// Draws an arbitrary textured quadrilateral `(p1, p2, p3, p4)` with default
/// unit UVs `(0,0), (1,0), (1,1), (0,1)` and opaque white tint.
#[inline]
pub fn add_image_quad_default_uv(
    draw_list: &mut DrawList,
    user_texture_id: u64,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    p4: Vec2,
    col: u32,
) {
    add_image_quad(
        draw_list,
        user_texture_id,
        p1,
        p2,
        p3,
        p4,
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
        col,
    );
}

/// Draws an arbitrary textured quadrilateral with per-vertex UV coordinates
/// and tint color, matching Dear ImGui's `ImDrawList::AddImageQuad`.
///
/// Vertices should be ordered clockwise (`top-left, top-right, bottom-right,
/// bottom-left`) to match Dear ImGui's front-face winding convention.
#[allow(clippy::too_many_arguments)]
pub fn add_image_quad(
    draw_list: &mut DrawList,
    user_texture_id: u64,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    p4: Vec2,
    uv1: Vec2,
    uv2: Vec2,
    uv3: Vec2,
    uv4: Vec2,
    col: u32,
) {
    if (col & IM_COL32_A_MASK) == 0 {
        return;
    }

    let push_tex = user_texture_id != draw_list.current_texture_id();
    if push_tex {
        draw_list.push_texture_id(user_texture_id);
    }

    draw_list.prim_reserve(6, 4);
    draw_list.prim_quad_uv(p1, p2, p3, p4, uv1, uv2, uv3, uv4, col);

    if push_tex {
        draw_list.pop_texture_id();
    }
}

/// Draws a rounded textured rectangle with all corners rounded, matching Dear
/// ImGui's `ImDrawList::AddImageRounded`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn add_image_rounded(
    draw_list: &mut DrawList,
    user_texture_id: u64,
    p_min: Vec2,
    p_max: Vec2,
    uv_min: Vec2,
    uv_max: Vec2,
    col: u32,
    rounding: f32,
) {
    add_image_rounded_ex(
        draw_list,
        user_texture_id,
        p_min,
        p_max,
        uv_min,
        uv_max,
        col,
        rounding,
        DrawFlags::NONE,
    );
}

/// Draws a rounded textured rectangle with explicit corner rounding flags,
/// matching Dear ImGui's `ImDrawList::AddImageRounded`.
///
/// Guards against zero-alpha tints and empty/inverted destination bounds.
#[allow(clippy::too_many_arguments)]
pub fn add_image_rounded_ex(
    draw_list: &mut DrawList,
    user_texture_id: u64,
    p_min: Vec2,
    p_max: Vec2,
    uv_min: Vec2,
    uv_max: Vec2,
    col: u32,
    rounding: f32,
    flags: DrawFlags,
) {
    if (col & IM_COL32_A_MASK) == 0 || p_min.x >= p_max.x || p_min.y >= p_max.y {
        return;
    }
    draw_list.add_image_rounded_ex(
        user_texture_id,
        p_min,
        p_max,
        uv_min,
        uv_max,
        col,
        rounding,
        flags,
    );
}

// ---------------------------------------------------------------------------
// 9-slice panel drawer (NineSliceInsets / add_nine_slice_image)
// ---------------------------------------------------------------------------

/// Border insets used by [`add_nine_slice_image`] and related helpers to split
/// a textured panel into 4 unstretched corners, 4 1-axis-stretched edges, and
/// a 2-axis-stretched center.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct NineSliceInsets {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

impl NineSliceInsets {
    /// Zero border insets (emits a single stretched quad).
    pub const ZERO: Self = Self {
        left: 0.0,
        top: 0.0,
        right: 0.0,
        bottom: 0.0,
    };

    /// Constructs insets from explicit `(left, top, right, bottom)` sizes.
    #[inline]
    pub const fn new(left: f32, top: f32, right: f32, bottom: f32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    /// Constructs uniform insets on all four sides.
    #[inline]
    pub const fn all(v: f32) -> Self {
        Self {
            left: v,
            top: v,
            right: v,
            bottom: v,
        }
    }

    /// Constructs symmetric horizontal (`left == right`) and vertical
    /// (`top == bottom`) insets.
    #[inline]
    pub const fn symmetric(horizontal: f32, vertical: f32) -> Self {
        Self {
            left: horizontal,
            top: vertical,
            right: horizontal,
            bottom: vertical,
        }
    }

    /// Returns a copy with negative or non-finite values clamped to `0.0`.
    #[inline]
    pub fn sanitized(self) -> Self {
        let clean = |v: f32| if v.is_finite() && v > 0.0 { v } else { 0.0 };
        Self {
            left: clean(self.left),
            top: clean(self.top),
            right: clean(self.right),
            bottom: clean(self.bottom),
        }
    }

    /// Total horizontal border width (`left + right`).
    #[inline]
    pub fn horizontal(self) -> f32 {
        self.left + self.right
    }

    /// Total vertical border height (`top + bottom`).
    #[inline]
    pub fn vertical(self) -> f32 {
        self.top + self.bottom
    }
}

/// Computes the 4 monotonic screen coordinates and corresponding UV
/// coordinates along one axis for a 9-slice grid.
#[allow(clippy::too_many_arguments)]
fn compute_axis_slices(
    dst_min: f32,
    dst_max: f32,
    uv_min: f32,
    uv_max: f32,
    px_start: f32,
    px_end: f32,
    uv_start: f32,
    uv_end: f32,
    pixel_snap: bool,
) -> ([f32; 4], [f32; 4]) {
    let dst_len = dst_max - dst_min;
    let px_sum = px_start + px_end;
    let px_scale = if px_sum > dst_len && px_sum > 0.0 {
        dst_len / px_sum
    } else {
        1.0
    };
    let s_px = px_start * px_scale;
    let e_px = px_end * px_scale;

    let mut pos = [dst_min, dst_min + s_px, dst_max - e_px, dst_max];
    if pixel_snap {
        pos[0] = pos[0].round();
        pos[3] = pos[3].round();
        pos[1] = pos[1].round().clamp(pos[0], pos[3]);
        pos[2] = pos[2].round().clamp(pos[1], pos[3]);
    }

    let uv_delta = uv_max - uv_min;
    let uv_span = uv_delta.abs();
    let uv_sign = if uv_delta >= 0.0 { 1.0 } else { -1.0 };
    let uv_sum = uv_start + uv_end;
    let uv_scale = if uv_sum > uv_span && uv_sum > 0.0 {
        uv_span / uv_sum
    } else {
        1.0
    };
    let s_uv = uv_start * uv_scale;
    let e_uv = uv_end * uv_scale;

    let uv = [
        uv_min,
        uv_min + uv_sign * s_uv,
        uv_max - uv_sign * e_uv,
        uv_max,
    ];
    (pos, uv)
}

/// Draws a crisp 9-slice panel from a texture region whose full backing
/// texture has dimensions `tex_size` (in pixels).
///
/// `insets` are specified in pixels (matching both source texels and rendered
/// border thickness). If the destination rectangle is smaller than the sum of
/// opposing borders, borders scale down proportionally so corners never
/// overlap or invert.
///
/// All emitted slices share a single texture bind so the entire panel batches
/// into one [`crate::draw::DrawCmd`].
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn add_nine_slice_image(
    draw_list: &mut DrawList,
    user_texture_id: u64,
    p_min: Vec2,
    p_max: Vec2,
    uv_min: Vec2,
    uv_max: Vec2,
    tex_size: Vec2,
    insets: NineSliceInsets,
    col: u32,
) {
    add_nine_slice_image_ex(
        draw_list,
        user_texture_id,
        p_min,
        p_max,
        uv_min,
        uv_max,
        tex_size,
        insets,
        col,
        true,
        true,
    );
}

/// Extended 9-slice panel drawer with toggles for emitting the center quad
/// (`draw_center`) and snapping grid edges to integer pixel coordinates
/// (`pixel_snap`).
#[allow(clippy::too_many_arguments)]
pub fn add_nine_slice_image_ex(
    draw_list: &mut DrawList,
    user_texture_id: u64,
    p_min: Vec2,
    p_max: Vec2,
    uv_min: Vec2,
    uv_max: Vec2,
    tex_size: Vec2,
    insets: NineSliceInsets,
    col: u32,
    draw_center: bool,
    pixel_snap: bool,
) {
    if (col & IM_COL32_A_MASK) == 0 || p_min.x >= p_max.x || p_min.y >= p_max.y {
        return;
    }

    let ins = insets.sanitized();
    let inv_w = if tex_size.x.is_finite() && tex_size.x > 0.0 {
        tex_size.x.recip()
    } else {
        0.0
    };
    let inv_h = if tex_size.y.is_finite() && tex_size.y > 0.0 {
        tex_size.y.recip()
    } else {
        0.0
    };

    let uv_insets = NineSliceInsets::new(
        ins.left * inv_w,
        ins.top * inv_h,
        ins.right * inv_w,
        ins.bottom * inv_h,
    );
    emit_nine_slice(
        draw_list,
        user_texture_id,
        p_min,
        p_max,
        uv_min,
        uv_max,
        ins,
        uv_insets,
        col,
        draw_center,
        pixel_snap,
    );
}

/// Draws a 9-slice panel using separate screen-pixel border sizes
/// (`px_insets`) and normalized UV border offsets (`uv_insets`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn add_nine_slice_image_uv(
    draw_list: &mut DrawList,
    user_texture_id: u64,
    p_min: Vec2,
    p_max: Vec2,
    uv_min: Vec2,
    uv_max: Vec2,
    px_insets: NineSliceInsets,
    uv_insets: NineSliceInsets,
    col: u32,
    draw_center: bool,
    pixel_snap: bool,
) {
    if (col & IM_COL32_A_MASK) == 0 || p_min.x >= p_max.x || p_min.y >= p_max.y {
        return;
    }
    emit_nine_slice(
        draw_list,
        user_texture_id,
        p_min,
        p_max,
        uv_min,
        uv_max,
        px_insets.sanitized(),
        uv_insets.sanitized(),
        col,
        draw_center,
        pixel_snap,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_nine_slice(
    draw_list: &mut DrawList,
    user_texture_id: u64,
    p_min: Vec2,
    p_max: Vec2,
    uv_min: Vec2,
    uv_max: Vec2,
    px_ins: NineSliceInsets,
    uv_ins: NineSliceInsets,
    col: u32,
    draw_center: bool,
    pixel_snap: bool,
) {
    let (xs, us) = compute_axis_slices(
        p_min.x,
        p_max.x,
        uv_min.x,
        uv_max.x,
        px_ins.left,
        px_ins.right,
        uv_ins.left,
        uv_ins.right,
        pixel_snap,
    );
    let (ys, vs) = compute_axis_slices(
        p_min.y,
        p_max.y,
        uv_min.y,
        uv_max.y,
        px_ins.top,
        px_ins.bottom,
        uv_ins.top,
        uv_ins.bottom,
        pixel_snap,
    );

    let mut active_quads = 0usize;
    for ry in 0..3 {
        if ys[ry + 1] <= ys[ry] {
            continue;
        }
        for cx in 0..3 {
            if !draw_center && ry == 1 && cx == 1 {
                continue;
            }
            if xs[cx + 1] > xs[cx] {
                active_quads += 1;
            }
        }
    }
    if active_quads == 0 {
        return;
    }

    let push_tex = user_texture_id != draw_list.current_texture_id();
    if push_tex {
        draw_list.push_texture_id(user_texture_id);
    }

    draw_list.prim_reserve(active_quads * 6, active_quads * 4);
    for ry in 0..3 {
        if ys[ry + 1] <= ys[ry] {
            continue;
        }
        for cx in 0..3 {
            if !draw_center && ry == 1 && cx == 1 {
                continue;
            }
            if xs[cx + 1] <= xs[cx] {
                continue;
            }
            draw_list.prim_rect_uv(
                Vec2::new(xs[cx], ys[ry]),
                Vec2::new(xs[cx + 1], ys[ry + 1]),
                Vec2::new(us[cx], vs[ry]),
                Vec2::new(us[cx + 1], vs[ry + 1]),
                col,
            );
        }
    }

    if push_tex {
        draw_list.pop_texture_id();
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::IM_COL32_BLACK_TRANS;

    fn assert_indices_valid(list: &DrawList) {
        for cmd in &list.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= list.idx_buffer.len(), "cmd idx range out of bounds");
            for &idx in &list.idx_buffer[cmd.idx_offset as usize..end] {
                assert!(
                    (cmd.vtx_offset + idx) < list.vtx_buffer.len() as u32,
                    "vertex index out of bounds"
                );
            }
        }
    }

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn signed_area_cw(a: Vec2, b: Vec2, c: Vec2) -> f32 {
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    }

    #[test]
    fn render_frame_and_border_respect_style_border_size() {
        let mut list = DrawList::new();
        let mut style = Style::dark();

        // Default frame_border_size is 0.0 -> fill only (1 quad).
        render_frame(
            &mut list,
            Vec2::new(10.0, 10.0),
            Vec2::new(110.0, 40.0),
            IM_COL32_WHITE,
            true,
            0.0,
            &style,
        );
        assert_eq!(list.vtx_buffer.len(), 4);
        assert_eq!(list.idx_buffer.len(), 6);

        // Enabling border_size adds the border outline (and shadow when opaque).
        list.clear();
        style.frame_border_size = 1.0;
        style.colors[Col::BorderShadow.index()] = crate::types::Vec4::new(0.0, 0.0, 0.0, 0.5);
        render_frame(
            &mut list,
            Vec2::new(10.0, 10.0),
            Vec2::new(110.0, 40.0),
            IM_COL32_WHITE,
            true,
            4.0,
            &style,
        );
        let with_border_vtx = list.vtx_buffer.len();
        assert!(with_border_vtx > 4);
        assert_indices_valid(&list);

        // border = false skips border even when frame_border_size > 0.
        list.clear();
        render_frame(
            &mut list,
            Vec2::new(10.0, 10.0),
            Vec2::new(110.0, 40.0),
            IM_COL32_WHITE,
            false,
            0.0,
            &style,
        );
        assert_eq!(list.vtx_buffer.len(), 4);
    }

    #[test]
    fn render_nav_cursor_modes_and_visibility() {
        let mut list = DrawList::new();
        let style = Style::dark();
        let bb = Rect::from_coords(20.0, 30.0, 120.0, 60.0);

        // Hidden without ALWAYS_DRAW emits nothing.
        render_nav_cursor(&mut list, bb, false, NavRenderCursorFlags::NONE, &style);
        assert!(list.vtx_buffer.is_empty());

        // Visible emits geometry.
        render_nav_cursor(&mut list, bb, true, NavRenderCursorFlags::NONE, &style);
        assert!(!list.vtx_buffer.is_empty());
        assert_indices_valid(&list);

        // ALWAYS_DRAW emits even when nav_highlight_visible is false.
        list.clear();
        render_nav_cursor(
            &mut list,
            bb,
            false,
            NavRenderCursorFlags::COMPACT | NavRenderCursorFlags::ALWAYS_DRAW,
            &style,
        );
        assert!(!list.vtx_buffer.is_empty());
        assert_indices_valid(&list);

        // Clipped compact rect outside clip_rect emits nothing.
        list.clear();
        render_nav_cursor_ex(
            &mut list,
            bb,
            IM_COL32_WHITE,
            0.0,
            2.0,
            NavRenderCursorFlags::COMPACT,
            Some(Rect::from_coords(500.0, 500.0, 600.0, 600.0)),
        );
        assert!(list.vtx_buffer.is_empty());
    }

    #[test]
    fn check_mark_bullet_and_arrows_emit_valid_geometry() {
        let mut list = DrawList::new();

        render_check_mark(&mut list, Vec2::new(5.0, 5.0), IM_COL32_WHITE, 14.0);
        let after_check = list.vtx_buffer.len();
        assert!(after_check > 0);

        // Zero-size checkmark and transparent bullet are no-ops.
        render_check_mark(&mut list, Vec2::ZERO, IM_COL32_WHITE, 0.0);
        render_bullet(&mut list, Vec2::new(20.0, 20.0), IM_COL32_BLACK_TRANS);
        assert_eq!(list.vtx_buffer.len(), after_check);

        render_bullet(&mut list, Vec2::new(20.0, 20.0), IM_COL32_WHITE);
        let after_bullet = list.vtx_buffer.len();
        assert!(after_bullet > after_check);

        // All four directions emit triangles; Direction::None emits nothing.
        for dir in [
            Direction::Up,
            Direction::Down,
            Direction::Left,
            Direction::Right,
        ] {
            let before = list.vtx_buffer.len();
            render_arrow(&mut list, Vec2::new(30.0, 30.0), IM_COL32_WHITE, dir, 1.0);
            assert!(list.vtx_buffer.len() > before);

            let before_at = list.vtx_buffer.len();
            render_arrow_pointing_at(
                &mut list,
                Vec2::new(60.0, 60.0),
                Vec2::new(5.0, 4.0),
                dir,
                IM_COL32_WHITE,
            );
            assert!(list.vtx_buffer.len() > before_at);
        }

        let before_none = list.vtx_buffer.len();
        render_arrow(
            &mut list,
            Vec2::ZERO,
            IM_COL32_WHITE,
            Direction::None,
            1.0,
        );
        render_arrow_pointing_at(
            &mut list,
            Vec2::ZERO,
            Vec2::new(4.0, 4.0),
            Direction::None,
            IM_COL32_WHITE,
        );
        assert_eq!(list.vtx_buffer.len(), before_none);
        assert_indices_valid(&list);
    }

    #[test]
    fn arrow_pointing_at_apex_winding_is_clockwise() {
        let pos = Vec2::new(100.0, 50.0);
        let h = Vec2::new(6.0, 4.0);
        let tris = [
            (
                Vec2::new(pos.x + h.x, pos.y - h.y),
                Vec2::new(pos.x + h.x, pos.y + h.y),
                pos,
            ),
            (
                Vec2::new(pos.x - h.x, pos.y + h.y),
                Vec2::new(pos.x - h.x, pos.y - h.y),
                pos,
            ),
            (
                Vec2::new(pos.x + h.x, pos.y + h.y),
                Vec2::new(pos.x - h.x, pos.y + h.y),
                pos,
            ),
            (
                Vec2::new(pos.x - h.x, pos.y - h.y),
                Vec2::new(pos.x + h.x, pos.y - h.y),
                pos,
            ),
        ];
        for (a, b, c) in tris {
            assert!(
                signed_area_cw(a, b, c) > 0.0,
                "expected clockwise winding in +Y down coordinates"
            );
        }
    }

    #[test]
    fn render_mouse_cursor_supports_all_variants() {
        let style = Style::dark();
        let all_cursors = [
            MouseCursor::Arrow,
            MouseCursor::TextInput,
            MouseCursor::ResizeAll,
            MouseCursor::ResizeNS,
            MouseCursor::ResizeEW,
            MouseCursor::ResizeNESW,
            MouseCursor::ResizeNWSE,
            MouseCursor::Hand,
            MouseCursor::NotAllowed,
        ];

        let mut list = DrawList::new();
        render_mouse_cursor_default(&mut list, Vec2::new(50.0, 50.0), MouseCursor::None, &style);
        assert!(list.vtx_buffer.is_empty());

        for cursor in all_cursors {
            list.clear();
            render_mouse_cursor_default(&mut list, Vec2::new(50.0, 50.0), cursor, &style);
            assert!(
                !list.vtx_buffer.is_empty(),
                "cursor {cursor:?} emitted no vertices"
            );
            assert_indices_valid(&list);
        }
    }

    #[test]
    fn add_image_quad_and_rounded_emit_expected_texture_and_uvs() {
        let mut list = DrawList::new();
        list.reset_for_new_frame();

        add_image_quad(
            &mut list,
            77,
            Vec2::new(10.0, 10.0),
            Vec2::new(60.0, 15.0),
            Vec2::new(55.0, 70.0),
            Vec2::new(5.0, 65.0),
            Vec2::new(0.1, 0.2),
            Vec2::new(0.9, 0.2),
            Vec2::new(0.9, 0.8),
            Vec2::new(0.1, 0.8),
            IM_COL32_WHITE,
        );
        assert_eq!(list.vtx_buffer.len(), 4);
        assert_eq!(list.idx_buffer.len(), 6);
        let non_empty: Vec<_> = list
            .cmd_buffer
            .iter()
            .filter(|c| c.elem_count > 0)
            .collect();
        assert_eq!(non_empty.len(), 1);
        assert_eq!(non_empty[0].texture_id, 77);
        assert_eq!(list.current_texture_id(), list.tex_id_white_pixel);
        assert!(approx_eq(list.vtx_buffer[0].uv[0], 0.1, 1e-6));
        assert!(approx_eq(list.vtx_buffer[2].uv[1], 0.8, 1e-6));
        assert_indices_valid(&list);

        // Rounded image restores previous texture ID and clamps UVs inside [uv_min, uv_max].
        let before = list.vtx_buffer.len();
        add_image_rounded(
            &mut list,
            88,
            Vec2::new(0.0, 0.0),
            Vec2::new(80.0, 40.0),
            Vec2::new(0.2, 0.25),
            Vec2::new(0.7, 0.75),
            IM_COL32_WHITE,
            8.0,
        );
        assert!(list.vtx_buffer.len() > before + 4);
        assert_eq!(list.current_texture_id(), list.tex_id_white_pixel);
        for v in &list.vtx_buffer[before..] {
            assert!(v.uv[0] >= 0.2 - 1e-5 && v.uv[0] <= 0.7 + 1e-5);
            assert!(v.uv[1] >= 0.25 - 1e-5 && v.uv[1] <= 0.75 + 1e-5);
        }

        // Empty/inverted rounded image emits nothing.
        let before_empty = list.vtx_buffer.len();
        add_image_rounded(
            &mut list,
            88,
            Vec2::new(20.0, 20.0),
            Vec2::new(10.0, 40.0),
            Vec2::ZERO,
            Vec2::ONE,
            IM_COL32_WHITE,
            6.0,
        );
        assert_eq!(list.vtx_buffer.len(), before_empty);
        assert_indices_valid(&list);
    }

    #[test]
    fn nine_slice_batches_full_hollow_shrunk_and_zero_inset_panels() {
        let mut list = DrawList::new();
        list.reset_for_new_frame();

        // Standard 9-slice panel -> 9 quads in 1 draw command.
        add_nine_slice_image(
            &mut list,
            99,
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 80.0),
            Vec2::ZERO,
            Vec2::ONE,
            Vec2::new(32.0, 32.0),
            NineSliceInsets::all(8.0),
            IM_COL32_WHITE,
        );
        assert_eq!(list.vtx_buffer.len(), 9 * 4);
        assert_eq!(list.idx_buffer.len(), 9 * 6);
        let non_empty: Vec<_> = list
            .cmd_buffer
            .iter()
            .filter(|c| c.elem_count > 0)
            .collect();
        assert_eq!(non_empty.len(), 1);
        assert_eq!(non_empty[0].texture_id, 99);
        assert_eq!(list.current_texture_id(), list.tex_id_white_pixel);
        assert!(approx_eq(list.vtx_buffer[0].uv[0], 0.0, 1e-6));
        assert!(approx_eq(list.vtx_buffer[2].uv[0], 0.25, 1e-6));
        assert_indices_valid(&list);

        // Hollow frame (draw_center = false) -> 8 quads.
        list.clear();
        add_nine_slice_image_ex(
            &mut list,
            99,
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 80.0),
            Vec2::ZERO,
            Vec2::ONE,
            Vec2::new(32.0, 32.0),
            NineSliceInsets::all(8.0),
            IM_COL32_WHITE,
            false,
            true,
        );
        assert_eq!(list.vtx_buffer.len(), 8 * 4);
        assert_eq!(list.idx_buffer.len(), 8 * 6);
        assert_indices_valid(&list);

        // Shrunk panel smaller than left+right / top+bottom -> 4 corner quads, no overlap.
        list.clear();
        add_nine_slice_image(
            &mut list,
            99,
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::ZERO,
            Vec2::ONE,
            Vec2::new(32.0, 32.0),
            NineSliceInsets::all(8.0),
            IM_COL32_WHITE,
        );
        assert_eq!(list.vtx_buffer.len(), 4 * 4);
        assert_eq!(list.idx_buffer.len(), 4 * 6);
        // First quad (top-left) ends at (5, 5).
        assert!(approx_eq(list.vtx_buffer[2].pos[0], 5.0, 1e-5));
        assert!(approx_eq(list.vtx_buffer[2].pos[1], 5.0, 1e-5));
        assert_indices_valid(&list);

        // Zero insets -> 1 quad.
        list.clear();
        add_nine_slice_image(
            &mut list,
            99,
            Vec2::new(0.0, 0.0),
            Vec2::new(50.0, 30.0),
            Vec2::ZERO,
            Vec2::ONE,
            Vec2::new(32.0, 32.0),
            NineSliceInsets::ZERO,
            IM_COL32_WHITE,
        );
        assert_eq!(list.vtx_buffer.len(), 4);
        assert_eq!(list.idx_buffer.len(), 6);
        assert_indices_valid(&list);
    }

    #[test]
    fn nine_slice_handles_flipped_uvs_and_bad_tex_size() {
        let mut list = DrawList::new();
        add_nine_slice_image_uv(
            &mut list,
            55,
            Vec2::new(0.2, 0.4),
            Vec2::new(60.8, 40.6),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 0.0),
            NineSliceInsets::symmetric(10.0, 8.0),
            NineSliceInsets::all(0.25),
            IM_COL32_WHITE,
            true,
            true,
        );
        assert_eq!(list.vtx_buffer.len(), 9 * 4);
        // Top-left vertex snapped to (0, 0) with flipped UV (1.0, 1.0) -> (0.75, 0.75).
        assert_eq!(list.vtx_buffer[0].pos, [0.0, 0.0]);
        assert!(approx_eq(list.vtx_buffer[0].uv[0], 1.0, 1e-6));
        assert!(approx_eq(list.vtx_buffer[2].uv[0], 0.75, 1e-6));
        assert!(approx_eq(list.vtx_buffer[2].uv[1], 0.75, 1e-6));
        assert_indices_valid(&list);

        // Non-positive tex_size safely falls back to zero UV insets without NaN.
        list.clear();
        add_nine_slice_image(
            &mut list,
            55,
            Vec2::ZERO,
            Vec2::new(40.0, 40.0),
            Vec2::ZERO,
            Vec2::ONE,
            Vec2::ZERO,
            NineSliceInsets::all(8.0),
            IM_COL32_WHITE,
        );
        assert_indices_valid(&list);
        for v in &list.vtx_buffer {
            assert!(v.uv[0].is_finite() && v.uv[1].is_finite());
            assert!(v.pos[0].is_finite() && v.pos[1].is_finite());
        }
    }
}
