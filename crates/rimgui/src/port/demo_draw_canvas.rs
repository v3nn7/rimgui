// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! 1:1 Rust port of Dear ImGui's `imgui_demo.cpp` **Custom Rendering & Canvas**
//! gallery (`ShowExampleAppCustomRendering`):
//!
//! - [`show_primitives_gallery_demo`] — interactive grid of vector outlines,
//!   filled primitives, Bezier curves, N-gons, rotated ellipses, corner
//!   rounding presets, multi-color gradient bars, and a [`DrawListSplitter`]
//!   out-of-order channel merge demonstration.
//! - [`show_bg_fg_draw_list_demo`] — drawing behind all windows onto
//!   [`Context::background_draw_list`] and above all windows onto
//!   [`Context::foreground_draw_list`] (circles, viewport markers, window
//!   highlight frame, safe-area inset, and cursor crosshair).
//! - [`show_drawing_canvas_demo`] — interactive pan/zoom drawing canvas with
//!   adaptive minor/major grid, origin axes, snap-to-grid, freehand/line/rect/
//!   circle tools, undo/redo stacks, mouse-wheel zoom anchored at the cursor,
//!   middle/right-drag panning, and right-click context menu.
//! - [`show_aa_comparison_demo`] — side-by-side **AA ON** vs **AA OFF**
//!   comparison across diagonal lines, circles, triangles, rounded rectangles,
//!   cubic Beziers, zig-zags, and sub-pixel strokes, with quantitative
//!   vertex/index delta telemetry and a magnified edge schematic loupe.
//! - [`show_draw_canvas_gallery_demo`] — tabbed gallery combining all four
//!   sections matching Dear ImGui's *Example: Custom rendering* window.
//!
//! All state lives inside the caller-owned [`CanvasDemoState`] struct with zero
//! external dependencies, zero `unsafe`, zero `static mut`, and zero
//! `Rc<RefCell<_>>`. Text formatting reuses stack-allocated [`StackFmt`]
//! buffers to avoid per-frame heap allocations after warmup.

use core::f32::consts::{PI, TAU};
use core::fmt::Write as _;

use crate::context::Context;
use crate::draw::{DrawList, DrawListFlags, DrawListSplitter};
use crate::port::path_bezier::{
    add_bezier_cubic_ex, add_bezier_quadratic_ex, bezier_cubic_calc,
};
use crate::tabs_menus::{begin_tab_bar, begin_tab_item, end_tab_bar, end_tab_item, menu_item};
use crate::types::{
    ButtonFlags, Col, DrawFlags, HoveredFlags, MouseButton, Rect, StackFmt, Vec2, im_col32,
    im_col32_a,
};
use crate::widgets::{
    button, checkbox, collapsing_header_ex, color_edit4, drag_float, hsv_to_rgb, invisible_button,
    radio_button_int, separator, slider_float, slider_int, small_button, text, text_colored,
    text_disabled, text_wrapped,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default world-space spacing between minor grid lines on the canvas.
pub const DEFAULT_GRID_STEP: f32 = 64.0;

/// Minimum allowed zoom factor for the interactive canvas.
pub const CANVAS_MIN_ZOOM: f32 = 0.25;

/// Maximum allowed zoom factor for the interactive canvas.
pub const CANVAS_MAX_ZOOM: f32 = 4.0;

/// Default minimum squared movement (in canvas units) before appending another
/// point to a freehand stroke, preventing duplicate vertex pile-ups.
pub const DEFAULT_MIN_POINT_DISTANCE: f32 = 1.5;

/// Maximum number of undone strokes retained in the redo history.
pub const MAX_REDO_HISTORY: usize = 64;

/// Default background fill color of the interactive canvas matching
/// `imgui_demo.cpp` (`IM_COL32(50, 50, 50, 255)`).
pub const CANVAS_BG_COL: u32 = im_col32(50, 50, 50, 255);

/// Default border color of the interactive canvas matching `imgui_demo.cpp`
/// (`IM_COL32(255, 255, 255, 255)`).
pub const CANVAS_BORDER_COL: u32 = im_col32(255, 255, 255, 255);

/// Default number of segments used when baking a circle stamp into a polyline.
const CIRCLE_STAMP_SEGMENTS: usize = 32;

/// Number of gradient bands in the rainbow preview bar.
const RAINBOW_BANDS: usize = 6;

// ---------------------------------------------------------------------------
// Helper math / color utilities
// ---------------------------------------------------------------------------

/// Converts normalized floating-point RGBA `[0.0, 1.0]` into packed `IM_COL32`.
#[inline]
pub fn rgba_f_to_u32(col: [f32; 4]) -> u32 {
    let to_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 };
    im_col32(to_u8(col[0]), to_u8(col[1]), to_u8(col[2]), to_u8(col[3]))
}

/// Converts packed `IM_COL32` into normalized floating-point RGBA `[0.0, 1.0]`.
#[inline]
pub fn u32_to_rgba_f(col: u32) -> [f32; 4] {
    let inv = 1.0 / 255.0;
    [
        (col & 0xFF) as f32 * inv,
        ((col >> 8) & 0xFF) as f32 * inv,
        ((col >> 16) & 0xFF) as f32 * inv,
        ((col >> 24) & 0xFF) as f32 * inv,
    ]
}

/// Replaces the alpha channel of a packed `IM_COL32` color with `alpha_scale`
/// multiplied against the existing alpha.
#[inline]
pub fn multiply_alpha_u32(col: u32, alpha_scale: f32) -> u32 {
    let base_a = im_col32_a(col) as f32;
    let new_a = (base_a * alpha_scale.clamp(0.0, 1.0) + 0.5) as u32;
    (col & 0x00FF_FFFF) | (new_a.min(255) << 24)
}

/// Linearly interpolates between two `Vec2` positions.
#[inline]
pub fn lerp_vec2(a: Vec2, b: Vec2, t: f32) -> Vec2 {
    Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

/// Computes a positive modulo matching Dear ImGui's `fmodf` grid wrapping logic
/// so grid lines stay continuous across negative scroll offsets.
#[inline]
pub fn wrap_grid_offset(offset: f32, step: f32) -> f32 {
    if step <= 0.0 || !step.is_finite() {
        return 0.0;
    }
    let m = offset % step;
    if m < 0.0 { m + step } else { m }
}

/// Snaps a canvas-space point to the nearest grid intersection with spacing `step`.
#[inline]
pub fn snap_to_grid(pt: Vec2, step: f32) -> Vec2 {
    if step <= 0.0 || !step.is_finite() {
        return pt;
    }
    Vec2::new((pt.x / step).round() * step, (pt.y / step).round() * step)
}

/// Converts a screen-space position into canvas world-space given the canvas
/// origin (screen position of world `(0, 0)`) and zoom factor.
#[inline]
pub fn screen_to_canvas_point(screen_pos: Vec2, origin: Vec2, zoom: f32) -> Vec2 {
    let safe_zoom = zoom.max(CANVAS_MIN_ZOOM);
    Vec2::new(
        (screen_pos.x - origin.x) / safe_zoom,
        (screen_pos.y - origin.y) / safe_zoom,
    )
}

/// Converts a canvas world-space position into screen-space given the canvas
/// origin (screen position of world `(0, 0)`) and zoom factor.
#[inline]
pub fn canvas_to_screen_point(canvas_pos: Vec2, origin: Vec2, zoom: f32) -> Vec2 {
    let safe_zoom = zoom.max(CANVAS_MIN_ZOOM);
    Vec2::new(
        origin.x + canvas_pos.x * safe_zoom,
        origin.y + canvas_pos.y * safe_zoom,
    )
}

/// Computes a new pan offset that keeps the canvas point currently under
/// `anchor_screen` stationary when zooming from `old_zoom` to `new_zoom`.
#[inline]
pub fn zoom_around_anchor(
    canvas_p0: Vec2,
    scrolling: Vec2,
    anchor_screen: Vec2,
    old_zoom: f32,
    new_zoom: f32,
) -> Vec2 {
    let old_origin = canvas_p0 + scrolling;
    let world_at_anchor = screen_to_canvas_point(anchor_screen, old_origin, old_zoom);
    let new_origin_x = anchor_screen.x - world_at_anchor.x * new_zoom;
    let new_origin_y = anchor_screen.y - world_at_anchor.y * new_zoom;
    Vec2::new(new_origin_x - canvas_p0.x, new_origin_y - canvas_p0.y)
}

/// Generates a closed regular star polygon into `out`, clearing it first.
fn fill_star_points(out: &mut Vec<Vec2>, center: Vec2, outer_r: f32, inner_r: f32, points: usize) {
    out.clear();
    let count = points.max(3);
    let total = count * 2;
    for i in 0..total {
        let a = -PI * 0.5 + (i as f32 / total as f32) * TAU;
        let r = if i % 2 == 0 { outer_r } else { inner_r };
        out.push(Vec2::new(center.x + a.cos() * r, center.y + a.sin() * r));
    }
}

/// Generates a closed rectangle polyline matching corners `a` and `b`.
fn rect_corners_closed(a: Vec2, b: Vec2) -> [Vec2; 4] {
    let min_x = a.x.min(b.x);
    let min_y = a.y.min(b.y);
    let max_x = a.x.max(b.x);
    let max_y = a.y.max(b.y);
    [
        Vec2::new(min_x, min_y),
        Vec2::new(max_x, min_y),
        Vec2::new(max_x, max_y),
        Vec2::new(min_x, max_y),
    ]
}

/// Generates a closed circle polyline around `center` with radius `radius`.
fn build_circle_polyline(out: &mut Vec<Vec2>, center: Vec2, radius: f32, segments: usize) {
    out.clear();
    let segs = segments.max(6);
    for i in 0..segs {
        let a = (i as f32 / segs as f32) * TAU;
        out.push(Vec2::new(
            center.x + a.cos() * radius,
            center.y + a.sin() * radius,
        ));
    }
}

/// Draws a dashed line segment between `p0` and `p1` using `dash_len` and
/// `gap_len` in screen pixels.
fn draw_dashed_line(
    dl: &mut DrawList,
    p0: Vec2,
    p1: Vec2,
    col: u32,
    thickness: f32,
    dash_len: f32,
    gap_len: f32,
) {
    let delta = p1 - p0;
    let total = delta.length();
    if total <= 0.001 || dash_len <= 0.0 {
        return;
    }
    let dir = delta * (1.0 / total);
    let period = dash_len + gap_len.max(0.0);
    let mut dist = 0.0_f32;
    while dist < total {
        let end_dist = (dist + dash_len).min(total);
        let a = p0 + dir * dist;
        let b = p0 + dir * end_dist;
        dl.add_line(a, b, col, thickness);
        dist += period;
    }
}

// ---------------------------------------------------------------------------
// Public configuration & telemetry types
// ---------------------------------------------------------------------------

/// Active tab inside [`show_draw_canvas_gallery_demo`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CanvasDemoTab {
    #[default]
    Primitives = 0,
    BgFgDrawLists = 1,
    Canvas = 2,
    AntiAliasing = 3,
}

/// Interactive drawing tool active inside [`show_drawing_canvas_demo`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CanvasTool {
    /// Multi-point freehand stroke captured continuously while dragging.
    #[default]
    FreehandLine = 0,
    /// Two-point straight segment committed on mouse release.
    Line = 1,
    /// Axis-aligned rectangle committed on mouse release.
    Rect = 2,
    /// Circle defined by center and edge radius, committed on mouse release.
    Circle = 3,
}

impl CanvasTool {
    /// Short display label used in toolbar buttons and status readouts.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FreehandLine => "Freehand",
            Self::Line => "Line",
            Self::Rect => "Rect",
            Self::Circle => "Circle",
        }
    }

    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    #[inline]
    pub const fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::Line,
            2 => Self::Rect,
            3 => Self::Circle,
            _ => Self::FreehandLine,
        }
    }
}

/// Corner rounding preset matching Dear ImGui's `ImDrawFlags_RoundCorners*`
/// combinations showcased in the Primitives gallery.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrimitiveCornerPreset {
    #[default]
    All = 0,
    None = 1,
    Top = 2,
    Bottom = 3,
    Left = 4,
    Right = 5,
    TopLeft = 6,
}

impl PrimitiveCornerPreset {
    /// Converts the preset into the corresponding [`DrawFlags`] bitmask.
    #[inline]
    pub const fn draw_flags(self) -> DrawFlags {
        match self {
            Self::All => DrawFlags::ROUND_CORNERS_ALL,
            Self::None => DrawFlags::ROUND_CORNERS_NONE,
            Self::Top => DrawFlags::ROUND_CORNERS_TOP,
            Self::Bottom => DrawFlags::ROUND_CORNERS_BOTTOM,
            Self::Left => DrawFlags::ROUND_CORNERS_LEFT,
            Self::Right => DrawFlags::ROUND_CORNERS_RIGHT,
            Self::TopLeft => DrawFlags::ROUND_CORNERS_TOP_LEFT,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::None => "None",
            Self::Top => "Top",
            Self::Bottom => "Bottom",
            Self::Left => "Left",
            Self::Right => "Right",
            Self::TopLeft => "TL",
        }
    }

    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    #[inline]
    pub const fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::None,
            2 => Self::Top,
            3 => Self::Bottom,
            4 => Self::Left,
            5 => Self::Right,
            6 => Self::TopLeft,
            _ => Self::All,
        }
    }
}

/// A single committed vector stroke on the interactive canvas.
#[derive(Clone, Debug, PartialEq)]
pub struct CanvasStroke {
    /// World-space vertices defining the stroke.
    pub points: Vec<Vec2>,
    /// Packed RGBA8 stroke color (`IM_COL32`).
    pub color: u32,
    /// Stroke thickness in world-space pixels (scaled softly with zoom).
    pub thickness: f32,
    /// Whether the polyline closes its last vertex back to its first.
    pub closed: bool,
    /// Tool that produced this stroke.
    pub tool: CanvasTool,
}

impl CanvasStroke {
    /// Creates an open polyline stroke from a point slice.
    pub fn new(points: Vec<Vec2>, color: u32, thickness: f32, closed: bool, tool: CanvasTool) -> Self {
        Self {
            points,
            color,
            thickness: thickness.max(0.5),
            closed,
            tool,
        }
    }

    /// Creates a two-point straight line stroke.
    pub fn line(p0: Vec2, p1: Vec2, color: u32, thickness: f32) -> Self {
        Self::new(vec![p0, p1], color, thickness, false, CanvasTool::Line)
    }

    /// Creates a closed rectangle stroke from opposite corners.
    pub fn rect(p0: Vec2, p1: Vec2, color: u32, thickness: f32) -> Self {
        let corners = rect_corners_closed(p0, p1);
        Self::new(corners.to_vec(), color, thickness, true, CanvasTool::Rect)
    }

    /// Creates a closed circle stroke centered at `center` passing through `edge`.
    pub fn circle(center: Vec2, radius: f32, color: u32, thickness: f32) -> Self {
        let mut pts = Vec::with_capacity(CIRCLE_STAMP_SEGMENTS);
        build_circle_polyline(&mut pts, center, radius.max(1.0), CIRCLE_STAMP_SEGMENTS);
        Self::new(pts, color, thickness, true, CanvasTool::Circle)
    }

    /// Returns the number of vertices in this stroke.
    #[inline]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns `true` if this stroke contains no vertices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Computes the axis-aligned bounding rectangle of this stroke in world space.
    pub fn bounds(&self) -> Option<Rect> {
        let &first = self.points.first()?;
        let mut min = first;
        let mut max = first;
        for &pt in &self.points[1..] {
            min = min.min(pt);
            max = max.max(pt);
        }
        Some(Rect::new(min, max))
    }
}

/// Snapshot of vertex, index, and command deltas emitted into a [`DrawList`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DrawStats {
    pub vertices: usize,
    pub indices: usize,
    pub commands: usize,
}

impl DrawStats {
    /// Captures the current buffer lengths of `dl`.
    #[inline]
    pub fn capture(dl: &DrawList) -> Self {
        Self {
            vertices: dl.vtx_buffer.len(),
            indices: dl.idx_buffer.len(),
            commands: dl.cmd_buffer.len(),
        }
    }

    /// Returns the delta emitted between `before` and `after`.
    #[inline]
    pub const fn delta(before: Self, after: Self) -> Self {
        Self {
            vertices: after.vertices.saturating_sub(before.vertices),
            indices: after.indices.saturating_sub(before.indices),
            commands: after.commands.saturating_sub(before.commands),
        }
    }

    /// Returns the triangle count (`indices / 3`).
    #[inline]
    pub const fn triangles(self) -> usize {
        self.indices / 3
    }
}

/// Summary of the interactive canvas coordinate mapping captured on the last frame.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CanvasGridMetrics {
    pub canvas_rect: Rect,
    pub origin: Vec2,
    pub zoom: f32,
    pub scaled_step: f32,
    pub hovered: bool,
    pub active: bool,
}

// ---------------------------------------------------------------------------
// CanvasDemoState
// ---------------------------------------------------------------------------

/// Caller-owned state backing all **Custom Rendering & Canvas** demo views.
///
/// Mirrors the static local state variables inside Dear ImGui's
/// `ShowExampleAppCustomRendering` so multiple independent instances can run
/// simultaneously without global state or interior mutability.
#[derive(Clone, Debug)]
pub struct CanvasDemoState {
    // Active tab tracking
    pub active_tab: CanvasDemoTab,

    // --- Primitives tab state (1:1 imgui_demo.cpp) ---
    pub sz: f32,
    pub thickness: f32,
    pub ngon_sides: i32,
    pub circle_segments_override: bool,
    pub circle_segments_override_v: i32,
    pub curve_segments_override: bool,
    pub curve_segments_override_v: i32,
    pub colf: [f32; 4],
    pub rounding: f32,
    pub corner_preset: PrimitiveCornerPreset,
    pub ellipse_rotation_deg: f32,
    pub show_bezier_handles: bool,
    pub show_bounding_guides: bool,
    pub use_splitter_layers: bool,
    pub animate_primitives: bool,
    pub animation_time: f32,
    pub last_primitives_stats: DrawStats,

    // --- BG/FG draw list tab state (1:1 imgui_demo.cpp) ---
    pub draw_bg_circle: bool,
    pub draw_fg_circle: bool,
    pub draw_bg_grid_markers: bool,
    pub draw_bg_safe_area: bool,
    pub draw_fg_window_frame: bool,
    pub draw_fg_crosshair: bool,
    pub bg_fg_radius: f32,
    pub bg_fg_thickness: f32,
    pub bg_fg_segments: i32,
    pub bg_fg_offset_x: f32,
    pub bg_fg_offset_y: f32,
    pub bg_col: [f32; 4],
    pub fg_col: [f32; 4],
    pub last_bg_stats: DrawStats,
    pub last_fg_stats: DrawStats,

    // --- Interactive Canvas tab state (1:1 imgui_demo.cpp + pan/zoom/tools) ---
    pub strokes: Vec<CanvasStroke>,
    pub redo_stack: Vec<CanvasStroke>,
    pub active_stroke: Vec<Vec2>,
    pub active_tool: CanvasTool,
    pub stroke_col: [f32; 4],
    pub stroke_thickness: f32,
    pub scrolling: Vec2,
    pub zoom: f32,
    pub grid_step: f32,
    pub opt_enable_grid: bool,
    pub opt_enable_context_menu: bool,
    pub opt_snap_to_grid: bool,
    pub opt_show_axes: bool,
    pub opt_show_hud: bool,
    pub adding_line: bool,
    pub min_point_distance: f32,
    pub canvas_min_size: Vec2,
    pub canvas_context_popup_open: bool,
    pub last_grid_metrics: CanvasGridMetrics,
    pub last_canvas_stats: DrawStats,
    pub last_mouse_canvas_pos: Vec2,

    // --- Anti-aliasing comparison tab state ---
    pub aa_sync_style: bool,
    pub aa_fringe_scale: f32,
    pub aa_line_thickness: f32,
    pub aa_circle_radius: f32,
    pub aa_show_diff_readout: bool,
    pub aa_show_loupe: bool,
    pub aa_col: [f32; 4],
    pub last_aa_on_stats: DrawStats,
    pub last_aa_off_stats: DrawStats,

    // Reusable scratch buffers to avoid per-frame allocations after warmup
    scratch_points: Vec<Vec2>,
    splitter: DrawListSplitter,
}

impl Default for CanvasDemoState {
    fn default() -> Self {
        Self::new()
    }
}

impl CanvasDemoState {
    /// Creates a new state initialized with Dear ImGui's default Custom
    /// Rendering & Canvas values.
    pub fn new() -> Self {
        Self {
            active_tab: CanvasDemoTab::Primitives,

            // Primitives defaults matching imgui_demo.cpp
            sz: 36.0,
            thickness: 3.0,
            ngon_sides: 6,
            circle_segments_override: false,
            circle_segments_override_v: 12,
            curve_segments_override: false,
            curve_segments_override_v: 8,
            colf: [1.0, 1.0, 0.4, 1.0],
            rounding: 8.0,
            corner_preset: PrimitiveCornerPreset::All,
            ellipse_rotation_deg: 25.0,
            show_bezier_handles: true,
            show_bounding_guides: false,
            use_splitter_layers: true,
            animate_primitives: false,
            animation_time: 0.0,
            last_primitives_stats: DrawStats::default(),

            // BG/FG defaults
            draw_bg_circle: true,
            draw_fg_circle: true,
            draw_bg_grid_markers: true,
            draw_bg_safe_area: false,
            draw_fg_window_frame: false,
            draw_fg_crosshair: false,
            bg_fg_radius: 110.0,
            bg_fg_thickness: 6.0,
            bg_fg_segments: 0,
            bg_fg_offset_x: 0.0,
            bg_fg_offset_y: 0.0,
            bg_col: [1.0, 0.25, 0.25, 0.85],
            fg_col: [0.25, 0.85, 1.0, 0.90],
            last_bg_stats: DrawStats::default(),
            last_fg_stats: DrawStats::default(),

            // Canvas defaults matching imgui_demo.cpp
            strokes: Vec::new(),
            redo_stack: Vec::new(),
            active_stroke: Vec::new(),
            active_tool: CanvasTool::FreehandLine,
            stroke_col: [1.0, 1.0, 0.0, 1.0],
            stroke_thickness: 2.0,
            scrolling: Vec2::ZERO,
            zoom: 1.0,
            grid_step: DEFAULT_GRID_STEP,
            opt_enable_grid: true,
            opt_enable_context_menu: true,
            opt_snap_to_grid: false,
            opt_show_axes: true,
            opt_show_hud: true,
            adding_line: false,
            min_point_distance: DEFAULT_MIN_POINT_DISTANCE,
            canvas_min_size: Vec2::new(50.0, 50.0),
            canvas_context_popup_open: false,
            last_grid_metrics: CanvasGridMetrics::default(),
            last_canvas_stats: DrawStats::default(),
            last_mouse_canvas_pos: Vec2::ZERO,

            // AA comparison defaults
            aa_sync_style: false,
            aa_fringe_scale: 1.0,
            aa_line_thickness: 1.5,
            aa_circle_radius: 28.0,
            aa_show_diff_readout: true,
            aa_show_loupe: true,
            aa_col: [0.95, 0.95, 0.98, 1.0],
            last_aa_on_stats: DrawStats::default(),
            last_aa_off_stats: DrawStats::default(),

            scratch_points: Vec::with_capacity(64),
            splitter: DrawListSplitter::new(),
        }
    }

    /// Resets the Primitives gallery controls to their defaults.
    pub fn reset_primitives(&mut self) {
        self.sz = 36.0;
        self.thickness = 3.0;
        self.ngon_sides = 6;
        self.circle_segments_override = false;
        self.circle_segments_override_v = 12;
        self.curve_segments_override = false;
        self.curve_segments_override_v = 8;
        self.colf = [1.0, 1.0, 0.4, 1.0];
        self.rounding = 8.0;
        self.corner_preset = PrimitiveCornerPreset::All;
        self.ellipse_rotation_deg = 25.0;
        self.show_bezier_handles = true;
        self.show_bounding_guides = false;
        self.use_splitter_layers = true;
        self.animate_primitives = false;
        self.animation_time = 0.0;
    }

    /// Resets the BG/FG draw list demo controls to their defaults.
    pub fn reset_bg_fg(&mut self) {
        self.draw_bg_circle = true;
        self.draw_fg_circle = true;
        self.draw_bg_grid_markers = true;
        self.draw_bg_safe_area = false;
        self.draw_fg_window_frame = false;
        self.draw_fg_crosshair = false;
        self.bg_fg_radius = 110.0;
        self.bg_fg_thickness = 6.0;
        self.bg_fg_segments = 0;
        self.bg_fg_offset_x = 0.0;
        self.bg_fg_offset_y = 0.0;
        self.bg_col = [1.0, 0.25, 0.25, 0.85];
        self.fg_col = [0.25, 0.85, 1.0, 0.90];
    }

    /// Resets the canvas pan offset and zoom factor back to `(0, 0)` at `1.0x`.
    #[inline]
    pub fn reset_view(&mut self) {
        self.scrolling = Vec2::ZERO;
        self.zoom = 1.0;
    }

    /// Clears all strokes, redo history, and any in-progress stroke.
    pub fn clear_strokes(&mut self) {
        self.strokes.clear();
        self.redo_stack.clear();
        self.active_stroke.clear();
        self.adding_line = false;
    }

    /// Resets the entire interactive canvas (view + strokes + active tool).
    pub fn reset_canvas(&mut self) {
        self.clear_strokes();
        self.reset_view();
        self.active_tool = CanvasTool::FreehandLine;
        self.stroke_col = [1.0, 1.0, 0.0, 1.0];
        self.stroke_thickness = 2.0;
        self.grid_step = DEFAULT_GRID_STEP;
        self.opt_enable_grid = true;
        self.opt_enable_context_menu = true;
        self.opt_snap_to_grid = false;
        self.opt_show_axes = true;
        self.opt_show_hud = true;
    }

    /// Pushes a completed stroke onto [`Self::strokes`] and clears redo history.
    pub fn push_stroke(&mut self, stroke: CanvasStroke) {
        if stroke.points.len() >= 2 {
            self.strokes.push(stroke);
            self.redo_stack.clear();
        }
    }

    /// Removes the last committed stroke and places it on the redo stack.
    /// Returns `true` if a stroke was undone.
    pub fn undo_stroke(&mut self) -> bool {
        if let Some(stroke) = self.strokes.pop() {
            if self.redo_stack.len() >= MAX_REDO_HISTORY {
                self.redo_stack.remove(0);
            }
            self.redo_stack.push(stroke);
            true
        } else {
            false
        }
    }

    /// Re-applies the most recently undone stroke. Returns `true` if restored.
    pub fn redo_stroke(&mut self) -> bool {
        if let Some(stroke) = self.redo_stack.pop() {
            self.strokes.push(stroke);
            true
        } else {
            false
        }
    }

    /// Cancels an in-progress stroke without committing it.
    #[inline]
    pub fn cancel_active_stroke(&mut self) {
        self.active_stroke.clear();
        self.adding_line = false;
    }

    /// Clamps and updates the canvas zoom factor.
    #[inline]
    pub fn set_zoom(&mut self, zoom: f32) {
        self.zoom = zoom.clamp(CANVAS_MIN_ZOOM, CANVAS_MAX_ZOOM);
    }

    /// Multiplies the zoom factor by `factor`, keeping `anchor_screen` fixed
    /// relative to `canvas_p0`.
    pub fn zoom_by_at(&mut self, factor: f32, canvas_p0: Vec2, anchor_screen: Vec2) {
        let old_zoom = self.zoom;
        let new_zoom = (old_zoom * factor).clamp(CANVAS_MIN_ZOOM, CANVAS_MAX_ZOOM);
        if (new_zoom - old_zoom).abs() > 1e-5 {
            self.scrolling =
                zoom_around_anchor(canvas_p0, self.scrolling, anchor_screen, old_zoom, new_zoom);
            self.zoom = new_zoom;
        }
    }

    /// Returns the total vertex count across all committed strokes.
    pub fn total_point_count(&self) -> usize {
        self.strokes.iter().map(|s| s.points.len()).sum()
    }

    /// Returns the vertex count currently recorded in the active stroke.
    #[inline]
    pub fn active_stroke_point_count(&self) -> usize {
        self.active_stroke.len()
    }

    /// Populates the canvas with deterministic sample vector artwork (frame,
    /// diagonal X, circle stamp, and sine wave) for quick visual inspection.
    pub fn add_sample_artwork(&mut self) {
        self.push_stroke(CanvasStroke::rect(
            Vec2::new(64.0, 64.0),
            Vec2::new(320.0, 224.0),
            im_col32(120, 200, 255, 255),
            2.0,
        ));
        self.push_stroke(CanvasStroke::circle(
            Vec2::new(192.0, 144.0),
            56.0,
            im_col32(255, 190, 80, 255),
            2.5,
        ));
        self.push_stroke(CanvasStroke::line(
            Vec2::new(64.0, 64.0),
            Vec2::new(320.0, 224.0),
            im_col32(255, 110, 110, 220),
            1.5,
        ));
        let mut wave = Vec::with_capacity(49);
        for i in 0..=48 {
            let t = i as f32 / 48.0;
            let x = 64.0 + t * 256.0;
            let y = 272.0 + (t * TAU * 2.0).sin() * 24.0;
            wave.push(Vec2::new(x, y));
        }
        self.push_stroke(CanvasStroke::new(
            wave,
            im_col32(110, 255, 160, 255),
            2.5,
            false,
            CanvasTool::FreehandLine,
        ));
    }

    /// Returns the effective circle segment count (`0` means auto-tessellate).
    #[inline]
    pub fn effective_circle_segments(&self) -> usize {
        if self.circle_segments_override {
            self.circle_segments_override_v.max(3) as usize
        } else {
            0
        }
    }

    /// Returns the effective Bezier curve segment count (`0` means adaptive
    /// de Casteljau tessellation).
    #[inline]
    pub fn effective_curve_segments(&self) -> usize {
        if self.curve_segments_override {
            self.curve_segments_override_v.max(1) as usize
        } else {
            0
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Primitives Gallery Demo (imgui_demo.cpp: "Primitives" tab)
// ---------------------------------------------------------------------------

/// Emits the complete primitives showcase into `dl` anchored at `origin` and
/// returns the bounding rectangle consumed. Separated from widget submission so
/// geometry can be reused cleanly and tested directly.
fn draw_primitives_showcase(
    dl: &mut DrawList,
    state: &mut CanvasDemoState,
    origin: Vec2,
    avail_w: f32,
) -> Vec2 {
    let sz = state.sz.clamp(4.0, 100.0);
    let th = state.thickness.clamp(0.5, 12.0);
    let ngon_sides = state.ngon_sides.clamp(3, 12) as usize;
    let circle_segments = state.effective_circle_segments();
    let curve_segments = state.effective_curve_segments();
    let rounding = state.rounding.clamp(0.0, sz * 0.5);
    let corner_flags = state.corner_preset.draw_flags();
    let col = rgba_f_to_u32(state.colf);
    let guide_col = im_col32(110, 130, 160, 110);
    let handle_col = im_col32(255, 140, 80, 200);
    let accent_col = im_col32(80, 210, 255, 255);
    let phase = if state.animate_primitives {
        state.animation_time
    } else {
        0.0
    };
    let rot_rad = (state.ellipse_rotation_deg + phase * 35.0).to_radians();

    let cell_spacing = 10.0;
    let stride_x = sz + cell_spacing;
    let stride_y = sz + cell_spacing;
    let cols_fit = (((avail_w.max(stride_x)) / stride_x).floor() as usize).max(1);

    let mut x = origin.x;
    let mut y = origin.y;
    let mut col_idx = 0usize;
    let mut max_x = origin.x;

    let advance = |x: &mut f32, y: &mut f32, col_idx: &mut usize, max_x: &mut f32| {
        *max_x = max_x.max(*x + sz);
        *col_idx += 1;
        if *col_idx >= cols_fit {
            *col_idx = 0;
            *x = origin.x;
            *y += stride_y;
        } else {
            *x += stride_x;
        }
    };

    let draw_guide = |dl: &mut DrawList, p: Vec2, show: bool| {
        if show {
            dl.add_rect(p, Vec2::new(p.x + sz, p.y + sz), guide_col);
        }
    };

    // --- Row 1: Outlined primitives ---
    let half = sz * 0.5;
    let p_cur = |x: f32, y: f32| Vec2::new(x, y);
    let c_cur = |x: f32, y: f32| Vec2::new(x + half, y + half);

    // 1. N-gon outline
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_ngon_ex(c_cur(x, y), half, col, ngon_sides, th);
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 2. Circle outline
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_circle_ex(c_cur(x, y), half, col, circle_segments, th);
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 3. Rotated ellipse outline
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_ellipse_ex(
        c_cur(x, y),
        Vec2::new(half, half * 0.55),
        col,
        rot_rad,
        circle_segments,
        th,
    );
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 4. Square sharp outline
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_rect_ex(
        Vec2::new(x, y),
        Vec2::new(x + sz, y + sz),
        col,
        0.0,
        DrawFlags::NONE,
        th,
    );
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 5. Square rounded with selected corner preset
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_rect_ex(
        Vec2::new(x, y),
        Vec2::new(x + sz, y + sz),
        col,
        rounding,
        corner_flags,
        th,
    );
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 6. Square rounded top corners only
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_rect_ex(
        Vec2::new(x, y),
        Vec2::new(x + sz, y + sz),
        col,
        rounding.max(4.0).min(half),
        DrawFlags::ROUND_CORNERS_TOP,
        th,
    );
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 7. Triangle outline
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_triangle(
        Vec2::new(x + half, y),
        Vec2::new(x + sz, y + sz - 0.5),
        Vec2::new(x, y + sz - 0.5),
        col,
        th,
    );
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 8. Open zig-zag polyline
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    let zig = [
        Vec2::new(x, y + sz),
        Vec2::new(x + sz * 0.25, y + sz * 0.2),
        Vec2::new(x + sz * 0.5, y + sz * 0.8),
        Vec2::new(x + sz * 0.75, y + sz * 0.2),
        Vec2::new(x + sz, y + sz),
    ];
    dl.add_polyline(&zig, col, DrawFlags::NONE, th);
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 9. Lines (horizontal, vertical, diagonal)
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_line(
        Vec2::new(x, y + half),
        Vec2::new(x + sz, y + half),
        col,
        th,
    );
    dl.add_line(
        Vec2::new(x + half, y),
        Vec2::new(x + half, y + sz),
        col,
        th,
    );
    dl.add_line(Vec2::new(x, y), Vec2::new(x + sz, y + sz), accent_col, th * 0.7);
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 10. Cubic Bezier curve + optional handles
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    let bp1 = Vec2::new(x, y + sz * 0.85);
    let bp2 = Vec2::new(x + sz * 0.3, y + sz * 0.05);
    let bp3 = Vec2::new(x + sz * 0.7, y + sz * 0.95);
    let bp4 = Vec2::new(x + sz, y + sz * 0.15);
    dl.path_clear();
    add_bezier_cubic_ex(dl, bp1, bp2, bp3, bp4, col, th, curve_segments);
    if state.show_bezier_handles {
        dl.add_line(bp1, bp2, handle_col, 1.0);
        dl.add_line(bp4, bp3, handle_col, 1.0);
        dl.add_circle_filled(bp2, 2.5, handle_col);
        dl.add_circle_filled(bp3, 2.5, handle_col);
    }
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 11. Quadratic Bezier arch + optional handle
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    let qp1 = Vec2::new(x, y + sz * 0.9);
    let qp2 = Vec2::new(x + half, y - sz * 0.15);
    let qp3 = Vec2::new(x + sz, y + sz * 0.9);
    dl.path_clear();
    add_bezier_quadratic_ex(dl, qp1, qp2, qp3, col, th, curve_segments);
    if state.show_bezier_handles {
        dl.add_line(qp1, qp2, handle_col, 1.0);
        dl.add_line(qp2, qp3, handle_col, 1.0);
        dl.add_circle_filled(qp2, 2.5, handle_col);
    }
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 12. Star polyline (closed concave outline)
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    fill_star_points(&mut state.scratch_points, c_cur(x, y), half, half * 0.45, 5);
    dl.add_polyline(&state.scratch_points, col, DrawFlags::CLOSED, th.min(2.5));
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // Start new row for filled primitives
    if col_idx != 0 {
        col_idx = 0;
        x = origin.x;
        y += stride_y + 4.0;
    } else {
        y += 4.0;
    }

    // --- Row 2: Filled primitives ---
    // 1. N-gon filled
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_ngon_filled(c_cur(x, y), half, col, ngon_sides);
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 2. Circle filled
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_circle_filled_ex(c_cur(x, y), half, col, circle_segments);
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 3. Ellipse filled (rotated)
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_ellipse_filled_ex(
        c_cur(x, y),
        Vec2::new(half, half * 0.55),
        col,
        rot_rad,
        circle_segments,
    );
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 4. Rect filled sharp
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_rect_filled(Vec2::new(x, y), Vec2::new(x + sz, y + sz), col);
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 5. Rect filled rounded (selected preset)
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_rect_filled_ex(
        Vec2::new(x, y),
        Vec2::new(x + sz, y + sz),
        col,
        rounding,
        corner_flags,
    );
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 6. Rect filled rounded bottom corners only
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_rect_filled_ex(
        Vec2::new(x, y),
        Vec2::new(x + sz, y + sz),
        col,
        rounding.max(4.0).min(half),
        DrawFlags::ROUND_CORNERS_BOTTOM,
    );
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 7. Triangle filled
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_triangle_filled(
        Vec2::new(x + half, y),
        Vec2::new(x + sz, y + sz),
        Vec2::new(x, y + sz),
        col,
    );
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 8. Multi-color gradient quad (matching imgui_demo.cpp)
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.add_rect_filled_multi_color(
        Vec2::new(x, y),
        Vec2::new(x + sz, y + sz),
        im_col32(0, 0, 0, 255),
        im_col32(255, 0, 0, 255),
        im_col32(255, 255, 0, 255),
        im_col32(0, 255, 0, 255),
    );
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 9. Convex filled pentagon (clockwise +Y down)
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    let mut penta = [Vec2::ZERO; 5];
    for (i, slot) in penta.iter_mut().enumerate() {
        let a = -PI * 0.5 + (i as f32 / 5.0) * TAU;
        *slot = Vec2::new(x + half + a.cos() * half, y + half + a.sin() * half);
    }
    dl.add_convex_poly_filled(&penta, col);
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 10. Filled pie wedge (arc + center)
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    let wedge_start = -PI * 0.25 + phase * 0.8;
    let wedge_end = wedge_start + PI * 1.35;
    dl.path_clear();
    dl.path_line_to(c_cur(x, y));
    dl.path_arc_to(c_cur(x, y), half, wedge_start, wedge_end, 20);
    dl.path_fill_convex(col);
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 11. Partial open arc + radial ticks
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    dl.path_clear();
    dl.path_arc_to(c_cur(x, y), half * 0.85, -PI * 0.8, PI * 0.35, 20);
    dl.path_stroke(col, DrawFlags::NONE, th);
    for tick in 0..8 {
        let a = (tick as f32 / 8.0) * TAU;
        let inner = c_cur(x, y) + Vec2::new(a.cos(), a.sin()) * (half * 0.35);
        let outer = c_cur(x, y) + Vec2::new(a.cos(), a.sin()) * (half * 0.62);
        dl.add_line(inner, outer, accent_col, 1.0);
    }
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // 12. Pure-vector 4x4 checkerboard preview tile
    draw_guide(dl, p_cur(x, y), state.show_bounding_guides);
    let cell = sz * 0.25;
    for r in 0..4 {
        for c in 0..4 {
            let tile_col = if (r + c) % 2 == 0 {
                im_col32(205, 205, 205, 255)
            } else {
                im_col32(75, 75, 85, 255)
            };
            let p0 = Vec2::new(x + c as f32 * cell, y + r as f32 * cell);
            dl.add_rect_filled(p0, Vec2::new(p0.x + cell, p0.y + cell), tile_col);
        }
    }
    dl.add_rect(Vec2::new(x, y), Vec2::new(x + sz, y + sz), im_col32(255, 255, 255, 180));
    advance(&mut x, &mut y, &mut col_idx, &mut max_x);

    // Ensure new row for gradient bar + splitter showcase
    if col_idx != 0 {
        y += stride_y;
    }
    y += 6.0;

    // --- Row 3: HSV rainbow gradient bar (imgui_demo.cpp multi-color quads) ---
    let bar_w = (avail_w.max(120.0)).min(440.0);
    let bar_h = 18.0;
    let seg_w = bar_w / RAINBOW_BANDS as f32;
    for i in 0..RAINBOW_BANDS {
        let h0 = i as f32 / RAINBOW_BANDS as f32;
        let h1 = (i + 1) as f32 / RAINBOW_BANDS as f32;
        let (r0, g0, b0) = hsv_to_rgb(h0, 1.0, 1.0);
        let (r1, g1, b1) = hsv_to_rgb(h1, 1.0, 1.0);
        let c0 = rgba_f_to_u32([r0, g0, b0, 1.0]);
        let c1 = rgba_f_to_u32([r1, g1, b1, 1.0]);
        let p0 = Vec2::new(origin.x + i as f32 * seg_w, y);
        let p1 = Vec2::new(p0.x + seg_w, y + bar_h);
        dl.add_rect_filled_multi_color(p0, p1, c0, c1, c1, c0);
    }
    dl.add_rect(
        Vec2::new(origin.x, y),
        Vec2::new(origin.x + bar_w, y + bar_h),
        im_col32(255, 255, 255, 140),
    );
    max_x = max_x.max(origin.x + bar_w);
    y += bar_h + 10.0;

    // --- Row 4: DrawListSplitter out-of-order layering demo ---
    let demo_h = 44.0;
    let card_w = (bar_w * 0.45).max(120.0);
    let card_min = Vec2::new(origin.x, y);
    let card_max = Vec2::new(origin.x + card_w, y + demo_h);

    if state.use_splitter_layers {
        // Emit foreground ring (channel 1) FIRST, then background plate (channel 0).
        // After merge(), channel 0 renders strictly behind channel 1.
        state.splitter.split(dl, 2);
        state.splitter.set_current_channel(dl, 1);
        dl.add_circle_filled(
            Vec2::new(card_min.x + card_w * 0.3, card_min.y + demo_h * 0.5),
            14.0,
            im_col32(255, 100, 80, 235),
        );
        dl.add_circle_ex(
            Vec2::new(card_min.x + card_w * 0.65, card_min.y + demo_h * 0.5),
            14.0,
            im_col32(80, 230, 255, 255),
            24,
            2.5,
        );

        state.splitter.set_current_channel(dl, 0);
        dl.add_rect_filled_ex(
            card_min,
            card_max,
            im_col32(45, 58, 82, 255),
            6.0,
            DrawFlags::ROUND_CORNERS_ALL,
        );
        dl.add_rect_ex(
            card_min,
            card_max,
            im_col32(140, 175, 225, 220),
            6.0,
            DrawFlags::ROUND_CORNERS_ALL,
            1.5,
        );
        state.splitter.merge(dl);
    } else {
        // Without splitter, emitting foreground first causes the background plate to cover it.
        dl.add_circle_filled(
            Vec2::new(card_min.x + card_w * 0.3, card_min.y + demo_h * 0.5),
            14.0,
            im_col32(255, 100, 80, 235),
        );
        dl.add_rect_filled_ex(
            card_min,
            card_max,
            im_col32(45, 58, 82, 255),
            6.0,
            DrawFlags::ROUND_CORNERS_ALL,
        );
    }

    // Dashed reference line alongside splitter card
    draw_dashed_line(
        dl,
        Vec2::new(card_max.x + 16.0, y + demo_h * 0.5),
        Vec2::new(origin.x + bar_w, y + demo_h * 0.5),
        accent_col,
        2.0,
        8.0,
        5.0,
    );
    y += demo_h + 6.0;

    Vec2::new((max_x - origin.x).max(1.0), (y - origin.y).max(1.0))
}

/// Renders Dear ImGui's **Primitives** custom rendering gallery tab.
///
/// Includes live controls for primitive size, stroke thickness, N-gon side
/// count, circle/curve segment overrides, rounding and corner flags, color,
/// Bezier handle overlays, and a [`DrawListSplitter`] layer-ordering toggle.
pub fn show_primitives_gallery_demo(ctx: &mut Context, state: &mut CanvasDemoState) {
    if state.animate_primitives {
        state.animation_time += ctx.io.delta_time.max(0.0);
    }

    text_wrapped(
        ctx,
        "Vector primitives rendered directly onto the window DrawList (outlines, fills, curves, gradients, and DrawListSplitter layers).",
    );
    separator(ctx);

    // Controls matching imgui_demo.cpp Primitives tab
    drag_float(ctx, "Size##PrimSz", &mut state.sz, 0.2, 4.0, 100.0);
    drag_float(ctx, "Thickness##PrimTh", &mut state.thickness, 0.05, 1.0, 8.0);
    slider_int(ctx, "N-gon sides##PrimNgon", &mut state.ngon_sides, 3, 12);
    drag_float(ctx, "Rounding##PrimRnd", &mut state.rounding, 0.2, 0.0, 24.0);
    drag_float(
        ctx,
        "Ellipse rotation##PrimRot",
        &mut state.ellipse_rotation_deg,
        0.5,
        -180.0,
        180.0,
    );

    checkbox(
        ctx,
        "Circle segments override##PrimCircleOv",
        &mut state.circle_segments_override,
    );
    if state.circle_segments_override {
        ctx.same_line();
        slider_int(
            ctx,
            "##PrimCircleSegs",
            &mut state.circle_segments_override_v,
            3,
            40,
        );
    }

    checkbox(
        ctx,
        "Curve segments override##PrimCurveOv",
        &mut state.curve_segments_override,
    );
    if state.curve_segments_override {
        ctx.same_line();
        slider_int(
            ctx,
            "##PrimCurveSegs",
            &mut state.curve_segments_override_v,
            1,
            40,
        );
    }

    color_edit4(ctx, "Color##PrimCol", &mut state.colf);

    // Corner rounding flag presets
    text(ctx, "Corner flags:");
    let presets = [
        PrimitiveCornerPreset::All,
        PrimitiveCornerPreset::None,
        PrimitiveCornerPreset::Top,
        PrimitiveCornerPreset::Bottom,
        PrimitiveCornerPreset::Left,
        PrimitiveCornerPreset::Right,
        PrimitiveCornerPreset::TopLeft,
    ];
    let mut corner_i = state.corner_preset.as_i32();
    for preset in presets {
        ctx.same_line();
        if radio_button_int(ctx, preset.label(), &mut corner_i, preset.as_i32()) {
            state.corner_preset = PrimitiveCornerPreset::from_i32(corner_i);
        }
    }

    checkbox(ctx, "Bezier handles##PrimHandles", &mut state.show_bezier_handles);
    ctx.same_line();
    checkbox(ctx, "Bounding guides##PrimGuides", &mut state.show_bounding_guides);
    ctx.same_line();
    checkbox(ctx, "Splitter layers##PrimSplit", &mut state.use_splitter_layers);
    ctx.same_line();
    checkbox(ctx, "Animate##PrimAnim", &mut state.animate_primitives);
    ctx.same_line();
    if small_button(ctx, "Reset##PrimReset") {
        state.reset_primitives();
    }

    ctx.spacing();
    separator(ctx);

    let origin = ctx.get_cursor_screen_pos();
    let avail_w = ctx.get_content_region_avail().x.max(240.0);

    let (used, delta) = {
        let dl = ctx.current_draw_list_mut();
        let before = DrawStats::capture(dl);
        let used = draw_primitives_showcase(dl, state, origin, avail_w);
        let after = DrawStats::capture(dl);
        (used, DrawStats::delta(before, after))
    };

    state.last_primitives_stats = delta;
    ctx.item_size(used, -1.0);

    let mut stats_buf = StackFmt::<128>::new();
    let _ = write!(
        &mut stats_buf,
        "Primitives emitted: {} vtx, {} idx ({} tris), {} cmd",
        delta.vertices,
        delta.indices,
        delta.triangles(),
        delta.commands
    );
    text_disabled(ctx, stats_buf.as_str());
}

// ---------------------------------------------------------------------------
// 2. BG / FG Draw Lists Demo (imgui_demo.cpp: "BG/FG draw lists" tab)
// ---------------------------------------------------------------------------

/// Renders Dear ImGui's **BG/FG draw lists** tab.
///
/// Emits shapes directly onto [`Context::background_draw_list`] (rendered
/// behind all windows) and [`Context::foreground_draw_list`] (rendered on top
/// of all windows), recording vertex/index/command deltas into
/// [`CanvasDemoState::last_bg_stats`] and [`CanvasDemoState::last_fg_stats`].
pub fn show_bg_fg_draw_list_demo(ctx: &mut Context, state: &mut CanvasDemoState) {
    text_wrapped(
        ctx,
        "Draw behind all windows via Context::background_draw_list or above all windows via Context::foreground_draw_list.",
    );
    separator(ctx);

    checkbox(ctx, "Draw in Background draw list", &mut state.draw_bg_circle);
    checkbox(ctx, "Draw in Foreground draw list", &mut state.draw_fg_circle);
    checkbox(ctx, "Viewport corner markers (BG)", &mut state.draw_bg_grid_markers);
    checkbox(ctx, "Safe-area margin rect (BG)", &mut state.draw_bg_safe_area);
    checkbox(ctx, "Window highlight frame (FG)", &mut state.draw_fg_window_frame);
    checkbox(ctx, "Cursor crosshair overlay (FG)", &mut state.draw_fg_crosshair);

    slider_float(ctx, "Circle radius##BgFgRad", &mut state.bg_fg_radius, 10.0, 240.0);
    slider_float(ctx, "Thickness##BgFgTh", &mut state.bg_fg_thickness, 1.0, 12.0);
    slider_int(ctx, "Segments (0=auto)##BgFgSeg", &mut state.bg_fg_segments, 0, 64);
    slider_float(ctx, "Offset X##BgFgOx", &mut state.bg_fg_offset_x, -200.0, 200.0);
    slider_float(ctx, "Offset Y##BgFgOy", &mut state.bg_fg_offset_y, -200.0, 200.0);
    color_edit4(ctx, "BG color##BgCol", &mut state.bg_col);
    color_edit4(ctx, "FG color##FgCol", &mut state.fg_col);

    if button(ctx, "Reset BG/FG##BgFgReset") {
        state.reset_bg_fg();
    }

    let (win_pos, win_size) = {
        let win = ctx.current_window();
        (win.pos, win.size)
    };
    let display = ctx.io.display_size;
    let center = Vec2::new(
        win_pos.x + win_size.x * 0.5 + state.bg_fg_offset_x,
        win_pos.y + win_size.y * 0.5 + state.bg_fg_offset_y,
    );
    let radius = state.bg_fg_radius.max(1.0);
    let th = state.bg_fg_thickness.max(0.5);
    let segs = state.bg_fg_segments.max(0) as usize;
    let bg_u32 = rgba_f_to_u32(state.bg_col);
    let fg_u32 = rgba_f_to_u32(state.fg_col);
    let mouse_pos = ctx.io.mouse_pos;
    let mouse_valid = ctx.io.is_mouse_pos_valid(mouse_pos);

    // Emit into Background DrawList (behind all windows)
    {
        let bg = &mut ctx.background_draw_list;
        let before = DrawStats::capture(bg);

        if state.draw_bg_circle {
            bg.add_circle_ex(center, radius, bg_u32, segs, th);
        }

        if state.draw_bg_safe_area && display.x > 64.0 && display.y > 64.0 {
            let pad = Vec2::new(24.0, 24.0);
            draw_dashed_line(
                bg,
                pad,
                Vec2::new(display.x - pad.x, pad.y),
                multiply_alpha_u32(bg_u32, 0.45),
                1.0,
                10.0,
                6.0,
            );
            draw_dashed_line(
                bg,
                Vec2::new(display.x - pad.x, pad.y),
                Vec2::new(display.x - pad.x, display.y - pad.y),
                multiply_alpha_u32(bg_u32, 0.45),
                1.0,
                10.0,
                6.0,
            );
            draw_dashed_line(
                bg,
                Vec2::new(display.x - pad.x, display.y - pad.y),
                Vec2::new(pad.x, display.y - pad.y),
                multiply_alpha_u32(bg_u32, 0.45),
                1.0,
                10.0,
                6.0,
            );
            draw_dashed_line(
                bg,
                Vec2::new(pad.x, display.y - pad.y),
                pad,
                multiply_alpha_u32(bg_u32, 0.45),
                1.0,
                10.0,
                6.0,
            );
        }

        if state.draw_bg_grid_markers && display.x > 16.0 && display.y > 16.0 {
            let m = 18.0;
            let mark_col = multiply_alpha_u32(bg_u32, 0.75);
            // Top-left L
            bg.add_line(Vec2::new(4.0, 4.0), Vec2::new(4.0 + m, 4.0), mark_col, 2.0);
            bg.add_line(Vec2::new(4.0, 4.0), Vec2::new(4.0, 4.0 + m), mark_col, 2.0);
            // Top-right L
            bg.add_line(
                Vec2::new(display.x - 4.0, 4.0),
                Vec2::new(display.x - 4.0 - m, 4.0),
                mark_col,
                2.0,
            );
            bg.add_line(
                Vec2::new(display.x - 4.0, 4.0),
                Vec2::new(display.x - 4.0, 4.0 + m),
                mark_col,
                2.0,
            );
            // Bottom-left L
            bg.add_line(
                Vec2::new(4.0, display.y - 4.0),
                Vec2::new(4.0 + m, display.y - 4.0),
                mark_col,
                2.0,
            );
            bg.add_line(
                Vec2::new(4.0, display.y - 4.0),
                Vec2::new(4.0, display.y - 4.0 - m),
                mark_col,
                2.0,
            );
            // Bottom-right L
            bg.add_line(
                Vec2::new(display.x - 4.0, display.y - 4.0),
                Vec2::new(display.x - 4.0 - m, display.y - 4.0),
                mark_col,
                2.0,
            );
            bg.add_line(
                Vec2::new(display.x - 4.0, display.y - 4.0),
                Vec2::new(display.x - 4.0, display.y - 4.0 - m),
                mark_col,
                2.0,
            );
        }

        let after = DrawStats::capture(bg);
        state.last_bg_stats = DrawStats::delta(before, after);
    }

    // Emit into Foreground DrawList (on top of all windows)
    {
        let fg = &mut ctx.foreground_draw_list;
        let before = DrawStats::capture(fg);

        if state.draw_fg_circle {
            fg.add_circle_ex(center, radius * 0.65, fg_u32, segs, th);
        }

        if state.draw_fg_window_frame {
            fg.add_rect_ex(
                win_pos - Vec2::splat(3.0),
                win_pos + win_size + Vec2::splat(3.0),
                multiply_alpha_u32(fg_u32, 0.8),
                4.0,
                DrawFlags::ROUND_CORNERS_ALL,
                2.0,
            );
        }

        if state.draw_fg_crosshair && mouse_valid {
            let arm = 16.0;
            let cross_col = multiply_alpha_u32(fg_u32, 0.9);
            fg.add_line(
                Vec2::new(mouse_pos.x - arm, mouse_pos.y),
                Vec2::new(mouse_pos.x + arm, mouse_pos.y),
                cross_col,
                1.0,
            );
            fg.add_line(
                Vec2::new(mouse_pos.x, mouse_pos.y - arm),
                Vec2::new(mouse_pos.x, mouse_pos.y + arm),
                cross_col,
                1.0,
            );
            fg.add_circle_ex(mouse_pos, 6.0, cross_col, 16, 1.0);
        }

        let after = DrawStats::capture(fg);
        state.last_fg_stats = DrawStats::delta(before, after);
    }

    ctx.spacing();
    separator(ctx);
    let mut bg_buf = StackFmt::<128>::new();
    let _ = write!(
        &mut bg_buf,
        "BG DrawList delta: {} vtx, {} idx, {} cmd",
        state.last_bg_stats.vertices, state.last_bg_stats.indices, state.last_bg_stats.commands
    );
    text_disabled(ctx, bg_buf.as_str());

    let mut fg_buf = StackFmt::<128>::new();
    let _ = write!(
        &mut fg_buf,
        "FG DrawList delta: {} vtx, {} idx, {} cmd",
        state.last_fg_stats.vertices, state.last_fg_stats.indices, state.last_fg_stats.commands
    );
    text_disabled(ctx, fg_buf.as_str());
}

// ---------------------------------------------------------------------------
// 3. Interactive Drawing Canvas Demo (imgui_demo.cpp: "Canvas" tab)
// ---------------------------------------------------------------------------

/// Emits the adaptive minor/major pan-and-zoom grid and optional origin axes
/// into `dl` inside `[canvas_p0, canvas_p1]`.
fn draw_canvas_grid(
    dl: &mut DrawList,
    canvas_p0: Vec2,
    canvas_p1: Vec2,
    origin: Vec2,
    zoom: f32,
    base_step: f32,
    show_axes: bool,
) {
    let raw_step = (base_step.max(8.0)) * zoom;
    // Subdivide or coarsen automatically so screen-space grid spacing stays readable.
    let mut scaled_step = raw_step;
    while scaled_step < 16.0 {
        scaled_step *= 2.0;
    }
    while scaled_step > 160.0 {
        scaled_step *= 0.5;
    }
    let major_every = 4_i32;

    let canvas_w = canvas_p1.x - canvas_p0.x;
    let canvas_h = canvas_p1.y - canvas_p0.y;
    let minor_col = im_col32(200, 200, 200, 40);
    let major_col = im_col32(220, 220, 235, 80);

    let scroll_x = origin.x - canvas_p0.x;
    let scroll_y = origin.y - canvas_p0.y;
    let off_x = wrap_grid_offset(scroll_x, scaled_step);
    let off_y = wrap_grid_offset(scroll_y, scaled_step);
    let first_ix = ((off_x - scroll_x) / scaled_step).round() as i32;
    let first_iy = ((off_y - scroll_y) / scaled_step).round() as i32;

    let mut x = off_x;
    let mut ix = first_ix;
    while x < canvas_w {
        let col = if ix.rem_euclid(major_every) == 0 {
            major_col
        } else {
            minor_col
        };
        dl.add_line(
            Vec2::new(canvas_p0.x + x, canvas_p0.y),
            Vec2::new(canvas_p0.x + x, canvas_p1.y),
            col,
            1.0,
        );
        x += scaled_step;
        ix += 1;
    }

    let mut y = off_y;
    let mut iy = first_iy;
    while y < canvas_h {
        let col = if iy.rem_euclid(major_every) == 0 {
            major_col
        } else {
            minor_col
        };
        dl.add_line(
            Vec2::new(canvas_p0.x, canvas_p0.y + y),
            Vec2::new(canvas_p1.x, canvas_p0.y + y),
            col,
            1.0,
        );
        y += scaled_step;
        iy += 1;
    }

    if show_axes {
        if origin.x >= canvas_p0.x && origin.x <= canvas_p1.x {
            dl.add_line(
                Vec2::new(origin.x, canvas_p0.y),
                Vec2::new(origin.x, canvas_p1.y),
                im_col32(110, 220, 120, 150),
                1.5,
            );
        }
        if origin.y >= canvas_p0.y && origin.y <= canvas_p1.y {
            dl.add_line(
                Vec2::new(canvas_p0.x, origin.y),
                Vec2::new(canvas_p1.x, origin.y),
                im_col32(235, 110, 110, 150),
                1.5,
            );
        }
        if origin.x >= canvas_p0.x - 6.0
            && origin.x <= canvas_p1.x + 6.0
            && origin.y >= canvas_p0.y - 6.0
            && origin.y <= canvas_p1.y + 6.0
        {
            dl.add_circle_filled(origin, 4.0, im_col32(255, 255, 255, 220));
        }
    }
}

/// Renders a single committed [`CanvasStroke`] transformed into screen space.
fn draw_canvas_stroke(
    dl: &mut DrawList,
    stroke: &CanvasStroke,
    origin: Vec2,
    zoom: f32,
    scratch: &mut Vec<Vec2>,
) {
    if stroke.points.len() < 2 {
        return;
    }
    scratch.clear();
    scratch.reserve(stroke.points.len());
    for &pt in &stroke.points {
        scratch.push(canvas_to_screen_point(pt, origin, zoom));
    }
    let flags = if stroke.closed {
        DrawFlags::CLOSED
    } else {
        DrawFlags::NONE
    };
    let scaled_th = (stroke.thickness * zoom).clamp(0.75, 24.0);
    dl.add_polyline(scratch, stroke.color, flags, scaled_th);
}

/// Builds a preview stroke for the currently dragged tool without committing it.
fn draw_active_stroke_preview(
    dl: &mut DrawList,
    tool: CanvasTool,
    active_pts: &[Vec2],
    origin: Vec2,
    zoom: f32,
    col: u32,
    thickness: f32,
    scratch: &mut Vec<Vec2>,
) {
    if active_pts.is_empty() {
        return;
    }
    let scaled_th = (thickness * zoom).clamp(0.75, 24.0);
    match tool {
        CanvasTool::FreehandLine => {
            if active_pts.len() >= 2 {
                scratch.clear();
                for &pt in active_pts {
                    scratch.push(canvas_to_screen_point(pt, origin, zoom));
                }
                dl.add_polyline(scratch, col, DrawFlags::NONE, scaled_th);
            } else {
                let p = canvas_to_screen_point(active_pts[0], origin, zoom);
                dl.add_circle_filled(p, (scaled_th * 0.6).max(2.0), col);
            }
        }
        CanvasTool::Line => {
            if active_pts.len() >= 2 {
                let p0 = canvas_to_screen_point(active_pts[0], origin, zoom);
                let p1 = canvas_to_screen_point(active_pts[active_pts.len() - 1], origin, zoom);
                dl.add_line(p0, p1, col, scaled_th);
                dl.add_circle_filled(p0, 3.0, col);
                dl.add_circle_filled(p1, 3.0, col);
            }
        }
        CanvasTool::Rect => {
            if active_pts.len() >= 2 {
                let p0 = canvas_to_screen_point(active_pts[0], origin, zoom);
                let p1 = canvas_to_screen_point(active_pts[active_pts.len() - 1], origin, zoom);
                let min_p = p0.min(p1);
                let max_p = p0.max(p1);
                dl.add_rect_ex(min_p, max_p, col, 0.0, DrawFlags::NONE, scaled_th);
            }
        }
        CanvasTool::Circle => {
            if active_pts.len() >= 2 {
                let center_w = active_pts[0];
                let edge_w = active_pts[active_pts.len() - 1];
                let radius_s = (edge_w - center_w).length() * zoom;
                let center_s = canvas_to_screen_point(center_w, origin, zoom);
                if radius_s >= 1.0 {
                    dl.add_circle_ex(center_s, radius_s, col, CIRCLE_STAMP_SEGMENTS, scaled_th);
                }
                dl.add_circle_filled(center_s, 2.5, col);
            }
        }
    }
}

/// Renders Dear ImGui's **Canvas** tab with freehand stroke drawing, geometric
/// stamps (line/rect/circle), adaptive pan/zoom grid, undo/redo, snap-to-grid,
/// and a right-click context menu.
///
/// Interaction bindings:
/// - **Left drag**: draw with the active tool (`Freehand`, `Line`, `Rect`, `Circle`).
/// - **Right drag** (or **Middle drag**): pan the canvas.
/// - **Right click** (without dragging past threshold): open context menu.
/// - **Mouse wheel** (while hovered): zoom toward/away from the cursor.
pub fn show_drawing_canvas_demo(ctx: &mut Context, state: &mut CanvasDemoState) {
    checkbox(ctx, "Enable grid", &mut state.opt_enable_grid);
    ctx.same_line();
    checkbox(ctx, "Enable context menu", &mut state.opt_enable_context_menu);
    ctx.same_line();
    checkbox(ctx, "Snap to grid", &mut state.opt_snap_to_grid);
    ctx.same_line();
    checkbox(ctx, "Axes", &mut state.opt_show_axes);
    ctx.same_line();
    checkbox(ctx, "HUD", &mut state.opt_show_hud);

    // Tool selector row
    text(ctx, "Tool:");
    let mut tool_i = state.active_tool.as_i32();
    for tool in [
        CanvasTool::FreehandLine,
        CanvasTool::Line,
        CanvasTool::Rect,
        CanvasTool::Circle,
    ] {
        ctx.same_line();
        if radio_button_int(ctx, tool.label(), &mut tool_i, tool.as_i32()) {
            state.active_tool = CanvasTool::from_i32(tool_i);
            state.cancel_active_stroke();
        }
    }

    color_edit4(ctx, "Stroke color##CanvasCol", &mut state.stroke_col);
    slider_float(
        ctx,
        "Thickness##CanvasTh",
        &mut state.stroke_thickness,
        1.0,
        12.0,
    );
    let mut zoom_val = state.zoom;
    if slider_float(
        ctx,
        "Zoom##CanvasZoom",
        &mut zoom_val,
        CANVAS_MIN_ZOOM,
        CANVAS_MAX_ZOOM,
    ) {
        state.set_zoom(zoom_val);
    }

    // Action buttons row
    if small_button(ctx, "Undo") {
        let _ = state.undo_stroke();
    }
    ctx.same_line();
    if small_button(ctx, "Redo") {
        let _ = state.redo_stroke();
    }
    ctx.same_line();
    if small_button(ctx, "Clear") {
        state.clear_strokes();
    }
    ctx.same_line();
    if small_button(ctx, "Sample") {
        state.add_sample_artwork();
    }
    ctx.same_line();
    if small_button(ctx, "Reset View") {
        state.reset_view();
    }

    text_disabled(
        ctx,
        "Left drag: draw | Right/Middle drag: pan | Right click: menu | Wheel: zoom",
    );

    // Status line
    let mut status_buf = StackFmt::<160>::new();
    let _ = write!(
        &mut status_buf,
        "Strokes: {} | Points: {} | Pan: ({:.0}, {:.0}) | Zoom: {:.2}x | Tool: {}",
        state.strokes.len(),
        state.total_point_count(),
        state.scrolling.x,
        state.scrolling.y,
        state.zoom,
        state.active_tool.label(),
    );
    text(ctx, status_buf.as_str());

    // Canvas rect allocation
    let canvas_p0 = ctx.get_cursor_screen_pos();
    let avail = ctx.get_content_region_avail();
    let min_sz = state.canvas_min_size.max(Vec2::new(50.0, 50.0));
    let canvas_sz = Vec2::new(avail.x.max(min_sz.x), avail.y.max(min_sz.y));
    let canvas_p1 = canvas_p0 + canvas_sz;

    // Catch pointer interactions over the canvas region.
    // `invisible_button` only tracks a single mouse button from `flags`
    // (prioritizing Right > Middle > Left), so bind Left via `invisible_button`
    // and manage Right/Middle panning activation explicitly below.
    let _ = invisible_button(ctx, "##DrawingCanvas", canvas_sz, ButtonFlags::MOUSE_BUTTON_LEFT);
    let canvas_id = ctx.last_item_data.id;
    let is_hovered = ctx.is_item_hovered(HoveredFlags::NONE);

    if !ctx.is_item_active() && is_hovered {
        if ctx.io.mouse_clicked[MouseButton::Right.index()] {
            ctx.set_active_id(canvas_id, ctx.current_window_idx);
            ctx.active_id_mouse_button = Some(MouseButton::Right);
        } else if ctx.io.mouse_clicked[MouseButton::Middle.index()] {
            ctx.set_active_id(canvas_id, ctx.current_window_idx);
            ctx.active_id_mouse_button = Some(MouseButton::Middle);
        }
    } else if ctx.active_id == canvas_id {
        if let Some(btn @ (MouseButton::Right | MouseButton::Middle)) = ctx.active_id_mouse_button
        {
            ctx.keep_alive_id(canvas_id);
            if ctx.io.mouse_released[btn.index()] || !ctx.io.mouse_down[btn.index()] {
                ctx.clear_active_id();
            }
        }
    }

    let is_active = ctx.is_item_active();

    let mouse_pos = ctx.io.mouse_pos;
    let mouse_valid = ctx.io.is_mouse_pos_valid(mouse_pos);

    // Mouse-wheel zoom anchored at cursor (or canvas center when cursor invalid)
    if is_hovered && ctx.io.mouse_wheel.abs() > 0.0 {
        let factor = if ctx.io.mouse_wheel > 0.0 { 1.15 } else { 1.0 / 1.15 };
        let anchor = if mouse_valid {
            mouse_pos
        } else {
            Vec2::new(
                (canvas_p0.x + canvas_p1.x) * 0.5,
                (canvas_p0.y + canvas_p1.y) * 0.5,
            )
        };
        state.zoom_by_at(factor, canvas_p0, anchor);
    }

    // Pan with right button drag (above threshold) or middle button drag
    let drag_thresh_sq = ctx.io.mouse_drag_threshold * ctx.io.mouse_drag_threshold;
    let right_drag_sq = ctx.io.mouse_drag_max_distance_sqr[MouseButton::Right.index()];
    let panning_right = is_active
        && ctx.io.mouse_down[MouseButton::Right.index()]
        && right_drag_sq >= drag_thresh_sq;
    let panning_middle = is_active && ctx.io.mouse_down[MouseButton::Middle.index()];
    if panning_right || panning_middle {
        state.scrolling += ctx.io.mouse_delta;
    }

    let origin = canvas_p0 + state.scrolling;
    let mouse_world_raw = if mouse_valid {
        screen_to_canvas_point(mouse_pos, origin, state.zoom)
    } else {
        state.last_mouse_canvas_pos
    };
    let mouse_world = if state.opt_snap_to_grid {
        snap_to_grid(mouse_world_raw, state.grid_step)
    } else {
        mouse_world_raw
    };
    if mouse_valid {
        state.last_mouse_canvas_pos = mouse_world;
    }

    // Active stroke capture (Left button)
    let left_down = ctx.io.mouse_down[MouseButton::Left.index()];
    let left_clicked = ctx.io.mouse_clicked[MouseButton::Left.index()];
    let left_released = ctx.io.mouse_released[MouseButton::Left.index()];

    let left_active = is_active && ctx.active_id_mouse_button == Some(MouseButton::Left);
    if mouse_valid && !state.adding_line && left_active && (left_clicked || left_down) {
        state.active_stroke.clear();
        state.active_stroke.push(mouse_world);
        if state.active_tool != CanvasTool::FreehandLine {
            state.active_stroke.push(mouse_world);
        }
        state.adding_line = true;
    }

    if state.adding_line {
        if mouse_valid {
            match state.active_tool {
                CanvasTool::FreehandLine => {
                    let min_dist_sq =
                        state.min_point_distance.max(0.1) * state.min_point_distance.max(0.1);
                    if let Some(&last) = state.active_stroke.last() {
                        if (mouse_world - last).length_sqr() >= min_dist_sq {
                            state.active_stroke.push(mouse_world);
                        }
                    } else {
                        state.active_stroke.push(mouse_world);
                    }
                }
                CanvasTool::Line | CanvasTool::Rect | CanvasTool::Circle => {
                    if state.active_stroke.len() >= 2 {
                        let last_idx = state.active_stroke.len() - 1;
                        state.active_stroke[last_idx] = mouse_world;
                    } else {
                        state.active_stroke.push(mouse_world);
                    }
                }
            }
        }

        if left_released || !left_down {
            let stroke_col = rgba_f_to_u32(state.stroke_col);
            let stroke_th = state.stroke_thickness;
            let committed = match state.active_tool {
                CanvasTool::FreehandLine => {
                    if state.active_stroke.len() >= 2 {
                        Some(CanvasStroke::new(
                            core::mem::take(&mut state.active_stroke),
                            stroke_col,
                            stroke_th,
                            false,
                            CanvasTool::FreehandLine,
                        ))
                    } else {
                        None
                    }
                }
                CanvasTool::Line => {
                    if state.active_stroke.len() >= 2 {
                        let p0 = state.active_stroke[0];
                        let p1 = state.active_stroke[state.active_stroke.len() - 1];
                        if (p1 - p0).length_sqr() >= 1.0 {
                            Some(CanvasStroke::line(p0, p1, stroke_col, stroke_th))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                CanvasTool::Rect => {
                    if state.active_stroke.len() >= 2 {
                        let p0 = state.active_stroke[0];
                        let p1 = state.active_stroke[state.active_stroke.len() - 1];
                        if (p1.x - p0.x).abs() >= 1.0 || (p1.y - p0.y).abs() >= 1.0 {
                            Some(CanvasStroke::rect(p0, p1, stroke_col, stroke_th))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                CanvasTool::Circle => {
                    if state.active_stroke.len() >= 2 {
                        let center = state.active_stroke[0];
                        let radius = (state.active_stroke[state.active_stroke.len() - 1] - center).length();
                        if radius >= 1.0 {
                            Some(CanvasStroke::circle(center, radius, stroke_col, stroke_th))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
            };
            if let Some(stroke) = committed {
                state.push_stroke(stroke);
            }
            state.active_stroke.clear();
            state.adding_line = false;
        }
    }

    // Context menu on stationary right-click release (matching imgui_demo.cpp)
    if state.opt_enable_context_menu
        && is_hovered
        && ctx.io.mouse_released[MouseButton::Right.index()]
        && right_drag_sq < drag_thresh_sq
    {
        ctx.open_popup("##CanvasContextMenu");
        state.canvas_context_popup_open = true;
    }

    if ctx.begin_popup("##CanvasContextMenu") {
        state.canvas_context_popup_open = true;
        if menu_item(ctx, "Undo stroke", false) {
            let _ = state.undo_stroke();
        }
        if menu_item(ctx, "Redo stroke", false) {
            let _ = state.redo_stroke();
        }
        if menu_item(ctx, "Remove last stroke", false) {
            let _ = state.strokes.pop();
        }
        if menu_item(ctx, "Clear all", false) {
            state.clear_strokes();
        }
        separator(ctx);
        if menu_item(ctx, "Add sample artwork", false) {
            state.add_sample_artwork();
        }
        if menu_item(ctx, "Toggle grid", state.opt_enable_grid) {
            state.opt_enable_grid = !state.opt_enable_grid;
        }
        if menu_item(ctx, "Reset view", false) {
            state.reset_view();
        }
        ctx.end_popup();
    } else {
        state.canvas_context_popup_open = false;
    }

    // Save grid metrics for telemetry & unit tests
    state.last_grid_metrics = CanvasGridMetrics {
        canvas_rect: Rect::new(canvas_p0, canvas_p1),
        origin,
        zoom: state.zoom,
        scaled_step: state.grid_step * state.zoom,
        hovered: is_hovered,
        active: is_active,
    };

    // Draw background, grid, committed strokes, active preview, cursor, HUD
    let active_col = rgba_f_to_u32(state.stroke_col);
    let delta = {
        let dl = ctx.current_draw_list_mut();
        let before = DrawStats::capture(dl);

        dl.add_rect_filled(canvas_p0, canvas_p1, CANVAS_BG_COL);
        dl.add_rect(canvas_p0, canvas_p1, CANVAS_BORDER_COL);

        dl.push_clip_rect(canvas_p0, canvas_p1, true);

        if state.opt_enable_grid {
            draw_canvas_grid(
                dl,
                canvas_p0,
                canvas_p1,
                origin,
                state.zoom,
                state.grid_step,
                state.opt_show_axes,
            );
        }

        for stroke in &state.strokes {
            draw_canvas_stroke(dl, stroke, origin, state.zoom, &mut state.scratch_points);
        }

        if state.adding_line {
            draw_active_stroke_preview(
                dl,
                state.active_tool,
                &state.active_stroke,
                origin,
                state.zoom,
                active_col,
                state.stroke_thickness,
                &mut state.scratch_points,
            );
        }

        if is_hovered && mouse_valid {
            let snap_screen = canvas_to_screen_point(mouse_world, origin, state.zoom);
            let indicator_col = if state.opt_snap_to_grid {
                im_col32(80, 255, 160, 220)
            } else {
                im_col32(255, 255, 255, 130)
            };
            dl.add_circle_ex(snap_screen, 4.0, indicator_col, 12, 1.0);
        }

        if state.opt_show_hud {
            let hud_min = Vec2::new(canvas_p0.x + 8.0, canvas_p0.y + 8.0);
            let hud_max = Vec2::new(hud_min.x + 122.0, hud_min.y + 24.0);
            dl.add_rect_filled_ex(
                hud_min,
                hud_max,
                im_col32(20, 24, 30, 185),
                4.0,
                DrawFlags::ROUND_CORNERS_ALL,
            );
            dl.add_rect_ex(
                hud_min,
                hud_max,
                im_col32(160, 190, 230, 160),
                4.0,
                DrawFlags::ROUND_CORNERS_ALL,
                1.0,
            );
            // Tiny visual zoom gauge bar inside the HUD pill
            let t = ((state.zoom - CANVAS_MIN_ZOOM) / (CANVAS_MAX_ZOOM - CANVAS_MIN_ZOOM))
                .clamp(0.0, 1.0);
            let g0 = Vec2::new(hud_min.x + 8.0, hud_min.y + 9.0);
            let g1 = Vec2::new(hud_max.x - 8.0, hud_max.y - 9.0);
            dl.add_rect_filled(g0, g1, im_col32(60, 70, 88, 220));
            dl.add_rect_filled(
                g0,
                Vec2::new(g0.x + (g1.x - g0.x) * t, g1.y),
                im_col32(100, 200, 255, 240),
            );
        }

        dl.pop_clip_rect();

        let after = DrawStats::capture(dl);
        DrawStats::delta(before, after)
    };
    state.last_canvas_stats = delta;
}

// ---------------------------------------------------------------------------
// 4. Anti-Aliasing Comparison Demo
// ---------------------------------------------------------------------------

/// Emits an identical set of high-contrast geometric specimens at `origin` so
/// the AA ON and AA OFF columns produce directly comparable meshes.
fn draw_aa_specimen_panel(
    dl: &mut DrawList,
    origin: Vec2,
    panel_w: f32,
    col: u32,
    thickness: f32,
    radius: f32,
) {
    let accent = im_col32(255, 190, 80, 255);
    let r = radius.clamp(8.0, (panel_w * 0.22).max(12.0));

    // Radial fan of angled lines (exposes stair-stepping clearly)
    let fan_center = Vec2::new(origin.x + r + 10.0, origin.y + r + 12.0);
    for i in 0..12 {
        let a = (i as f32 / 12.0) * TAU;
        let tip = Vec2::new(fan_center.x + a.cos() * r, fan_center.y + a.sin() * r);
        dl.add_line(fan_center, tip, col, thickness);
    }

    // Circle outline & filled circle
    let c_out = Vec2::new(fan_center.x + r * 2.4 + 8.0, fan_center.y);
    dl.add_circle_ex(c_out, r, col, 28, thickness);
    let c_fill = Vec2::new(c_out.x + r * 2.2 + 6.0, fan_center.y);
    dl.add_circle_filled_ex(c_fill, r * 0.85, col, 28);

    // Second row: rounded rect, rotated triangle, cubic Bezier wave
    let row2_y = fan_center.y + r + 18.0;
    let rect_min = Vec2::new(origin.x + 8.0, row2_y);
    let rect_max = Vec2::new(rect_min.x + r * 2.0, row2_y + r * 1.4);
    dl.add_rect_ex(
        rect_min,
        rect_max,
        col,
        8.0,
        DrawFlags::ROUND_CORNERS_ALL,
        thickness,
    );

    let tri_base = Vec2::new(rect_max.x + 14.0, row2_y);
    dl.add_triangle_filled(
        Vec2::new(tri_base.x + r * 0.8, tri_base.y),
        Vec2::new(tri_base.x + r * 1.7, tri_base.y + r * 1.4),
        Vec2::new(tri_base.x, tri_base.y + r * 1.3),
        accent,
    );
    dl.add_triangle(
        Vec2::new(tri_base.x + r * 0.8, tri_base.y),
        Vec2::new(tri_base.x + r * 1.7, tri_base.y + r * 1.4),
        Vec2::new(tri_base.x, tri_base.y + r * 1.3),
        col,
        thickness,
    );

    let bz_x = tri_base.x + r * 1.9 + 10.0;
    let bz_w = (origin.x + panel_w - 10.0 - bz_x).max(36.0);
    let p1 = Vec2::new(bz_x, row2_y + r * 1.2);
    let p2 = Vec2::new(bz_x + bz_w * 0.33, row2_y - r * 0.2);
    let p3 = Vec2::new(bz_x + bz_w * 0.66, row2_y + r * 1.7);
    let p4 = Vec2::new(bz_x + bz_w, row2_y + r * 0.3);
    dl.path_clear();
    add_bezier_cubic_ex(dl, p1, p2, p3, p4, col, thickness, 0);

    // Third row: thickness ladder (sub-pixel 0.5px -> 3.0px)
    let row3_y = row2_y + r * 1.4 + 16.0;
    let ladder_th = [0.5_f32, 1.0, 1.5, 2.0, 3.0];
    for (i, &lt) in ladder_th.iter().enumerate() {
        let ly = row3_y + i as f32 * 8.0;
        dl.add_line(
            Vec2::new(origin.x + 8.0, ly),
            Vec2::new(origin.x + panel_w - 12.0, ly + 4.0),
            col,
            lt,
        );
    }

    // Fourth row: closed diagonal zig-zag polyline
    let row4_y = row3_y + ladder_th.len() as f32 * 8.0 + 12.0;
    let zig_w = (panel_w - 20.0).max(40.0);
    let steps = 6_usize;
    let mut pts = [Vec2::ZERO; 7];
    for (i, slot) in pts.iter_mut().enumerate() {
        let t = i as f32 / steps as f32;
        let py = if i % 2 == 0 { row4_y } else { row4_y + 20.0 };
        *slot = Vec2::new(origin.x + 10.0 + t * zig_w, py);
    }
    dl.add_polyline(&pts, accent, DrawFlags::NONE, thickness);
}

/// Renders a schematic magnified diagonal pixel loupe showing feathered AA
/// coverage vs hard binary coverage.
fn draw_aa_loupe_schematic(dl: &mut DrawList, origin: Vec2, panel_w: f32, anti_aliased: bool) {
    let cols = 12_usize;
    let rows = 5_usize;
    let cell = ((panel_w - 20.0) / cols as f32).clamp(6.0, 16.0);
    let grid_w = cell * cols as f32;
    let start = Vec2::new(origin.x + (panel_w - grid_w) * 0.5, origin.y);
    let slope = (rows as f32 - 1.0) / (cols as f32 - 1.0);

    for r in 0..rows {
        for c in 0..cols {
            let line_y = c as f32 * slope;
            let dist = (r as f32 - line_y).abs();
            let cov = if anti_aliased {
                (1.0 - dist * 0.72).clamp(0.0, 1.0)
            } else if dist < 0.5 {
                1.0
            } else {
                0.0
            };
            let shade = (32.0 + cov * 215.0) as u8;
            let p0 = Vec2::new(start.x + c as f32 * cell, start.y + r as f32 * cell);
            let p1 = Vec2::new(p0.x + cell - 1.0, p0.y + cell - 1.0);
            dl.add_rect_filled(p0, p1, im_col32(shade, shade, shade, 255));
        }
    }
    dl.add_rect(
        start - Vec2::splat(1.0),
        Vec2::new(start.x + grid_w, start.y + rows as f32 * cell),
        im_col32(130, 150, 185, 160),
    );
}

/// Renders Dear ImGui's **Anti-Aliasing Comparison** demo side by side.
///
/// The left panel renders with `ANTI_ALIASED_LINES | ANTI_ALIASED_FILL` and the
/// right panel renders with `DrawListFlags::NONE`. Original `DrawList::flags`
/// and `DrawList::fringe_scale` are always restored before returning.
pub fn show_aa_comparison_demo(ctx: &mut Context, state: &mut CanvasDemoState) {
    text_wrapped(
        ctx,
        "Compare anti-aliased fringe geometry (left) against crisp non-AA geometry (right) on identical shapes.",
    );
    separator(ctx);

    if checkbox(ctx, "Sync global Style AA flags", &mut state.aa_sync_style) && state.aa_sync_style {
        ctx.style.anti_aliased_lines = true;
        ctx.style.anti_aliased_fill = true;
    }
    if state.aa_sync_style {
        ctx.same_line();
        let mut aa_lines = ctx.style.anti_aliased_lines;
        if checkbox(ctx, "AA lines##StyleAAL", &mut aa_lines) {
            ctx.style.anti_aliased_lines = aa_lines;
        }
        ctx.same_line();
        let mut aa_fill = ctx.style.anti_aliased_fill;
        if checkbox(ctx, "AA fill##StyleAAF", &mut aa_fill) {
            ctx.style.anti_aliased_fill = aa_fill;
        }
    }

    slider_float(ctx, "Fringe scale##AAFringe", &mut state.aa_fringe_scale, 0.5, 3.0);
    slider_float(ctx, "Line thickness##AATh", &mut state.aa_line_thickness, 0.5, 6.0);
    slider_float(ctx, "Circle radius##AARad", &mut state.aa_circle_radius, 8.0, 48.0);
    color_edit4(ctx, "Specimen color##AACol", &mut state.aa_col);
    checkbox(ctx, "Show vertex/index diff readout", &mut state.aa_show_diff_readout);
    ctx.same_line();
    checkbox(ctx, "Show pixel-zoom loupe", &mut state.aa_show_loupe);

    ctx.spacing();

    let origin = ctx.get_cursor_screen_pos();
    let avail_w = ctx.get_content_region_avail().x.max(320.0);
    let gap = 14.0;
    let panel_w = ((avail_w - gap) * 0.5).max(140.0);
    let r = state.aa_circle_radius.clamp(8.0, (panel_w * 0.22).max(12.0));
    let specimen_h = (r * 2.0 + 12.0) + (r * 1.4 + 24.0) + 5.0 * 8.0 + 46.0;
    let loupe_h = if state.aa_show_loupe { 90.0 } else { 0.0 };
    let panel_h = specimen_h + loupe_h + 18.0;

    let left_min = origin;
    let left_max = Vec2::new(origin.x + panel_w, origin.y + panel_h);
    let right_min = Vec2::new(origin.x + panel_w + gap, origin.y);
    let right_max = Vec2::new(right_min.x + panel_w, origin.y + panel_h);

    let col_u32 = rgba_f_to_u32(state.aa_col);
    let bg_col = im_col32(28, 32, 38, 255);
    let border_on = im_col32(95, 200, 140, 220);
    let border_off = im_col32(220, 120, 95, 220);
    let thickness = state.aa_line_thickness.clamp(0.5, 6.0);
    let fringe = state.aa_fringe_scale.clamp(0.5, 3.0);

    let (aa_on_stats, aa_off_stats) = {
        let dl = ctx.current_draw_list_mut();
        let saved_flags = dl.flags;
        let saved_fringe = dl.fringe_scale;

        // Panel backgrounds & headers (drawn with original flags)
        dl.add_rect_filled_ex(left_min, left_max, bg_col, 4.0, DrawFlags::ROUND_CORNERS_ALL);
        dl.add_rect_filled_ex(right_min, right_max, bg_col, 4.0, DrawFlags::ROUND_CORNERS_ALL);
        dl.add_rect_ex(left_min, left_max, border_on, 4.0, DrawFlags::ROUND_CORNERS_ALL, 1.5);
        dl.add_rect_ex(right_min, right_max, border_off, 4.0, DrawFlags::ROUND_CORNERS_ALL, 1.5);

        // --- LEFT: AA ON ---
        dl.flags = DrawListFlags::ANTI_ALIASED_LINES | DrawListFlags::ANTI_ALIASED_FILL;
        dl.fringe_scale = fringe;
        dl.push_clip_rect(left_min, left_max, true);
        let b_on = DrawStats::capture(dl);
        draw_aa_specimen_panel(dl, left_min + Vec2::new(0.0, 8.0), panel_w, col_u32, thickness, r);
        let a_on = DrawStats::capture(dl);
        if state.aa_show_loupe {
            draw_aa_loupe_schematic(
                dl,
                Vec2::new(left_min.x, left_min.y + specimen_h + 10.0),
                panel_w,
                true,
            );
        }
        dl.pop_clip_rect();

        // --- RIGHT: AA OFF ---
        dl.flags = DrawListFlags::NONE;
        dl.fringe_scale = fringe;
        dl.push_clip_rect(right_min, right_max, true);
        let b_off = DrawStats::capture(dl);
        draw_aa_specimen_panel(dl, right_min + Vec2::new(0.0, 8.0), panel_w, col_u32, thickness, r);
        let a_off = DrawStats::capture(dl);
        if state.aa_show_loupe {
            draw_aa_loupe_schematic(
                dl,
                Vec2::new(right_min.x, right_min.y + specimen_h + 10.0),
                panel_w,
                false,
            );
        }
        dl.pop_clip_rect();

        // Always restore DrawList flags & fringe scale!
        dl.flags = saved_flags;
        dl.fringe_scale = saved_fringe;

        (DrawStats::delta(b_on, a_on), DrawStats::delta(b_off, a_off))
    };

    state.last_aa_on_stats = aa_on_stats;
    state.last_aa_off_stats = aa_off_stats;
    ctx.item_size(Vec2::new(panel_w * 2.0 + gap, panel_h), -1.0);

    if state.aa_show_diff_readout {
        let mut on_buf = StackFmt::<128>::new();
        let _ = write!(
            &mut on_buf,
            "AA ON  (left):  {} vtx, {} idx ({} tris)",
            aa_on_stats.vertices,
            aa_on_stats.indices,
            aa_on_stats.triangles()
        );
        text_colored(ctx, border_on, on_buf.as_str());

        let mut off_buf = StackFmt::<128>::new();
        let _ = write!(
            &mut off_buf,
            "AA OFF (right): {} vtx, {} idx ({} tris)",
            aa_off_stats.vertices,
            aa_off_stats.indices,
            aa_off_stats.triangles()
        );
        text_colored(ctx, border_off, off_buf.as_str());

        let ratio = if aa_off_stats.indices > 0 {
            aa_on_stats.indices as f32 / aa_off_stats.indices as f32
        } else {
            0.0
        };
        let mut ratio_buf = StackFmt::<96>::new();
        let _ = write!(
            &mut ratio_buf,
            "AA fringe overhead: +{} vtx, +{} idx ({:.2}x indices)",
            aa_on_stats.vertices.saturating_sub(aa_off_stats.vertices),
            aa_on_stats.indices.saturating_sub(aa_off_stats.indices),
            ratio
        );
        text_disabled(ctx, ratio_buf.as_str());
    }
}

// ---------------------------------------------------------------------------
// 5. Top-level Custom Rendering & Canvas Gallery Demo
// ---------------------------------------------------------------------------

/// Renders the complete Dear ImGui **Custom Rendering & Canvas** gallery inside
/// the currently active window, organized into four tabs matching
/// `imgui_demo.cpp`:
///
/// 1. **Primitives** ([`show_primitives_gallery_demo`])
/// 2. **BG/FG draw lists** ([`show_bg_fg_draw_list_demo`])
/// 3. **Canvas** ([`show_drawing_canvas_demo`])
/// 4. **Anti-Aliasing** ([`show_aa_comparison_demo`])
pub fn show_draw_canvas_gallery_demo(ctx: &mut Context, state: &mut CanvasDemoState) {
    let tip = ctx.get_color_u32(Col::TextDisabled);
    text_colored(ctx, tip, "Custom Rendering & Canvas (1:1 imgui_demo.cpp port)");
    ctx.spacing();

    if begin_tab_bar(ctx, "##CustomRenderingTabBar") {
        if begin_tab_item(ctx, "Primitives") {
            state.active_tab = CanvasDemoTab::Primitives;
            show_primitives_gallery_demo(ctx, state);
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "BG/FG draw lists") {
            state.active_tab = CanvasDemoTab::BgFgDrawLists;
            show_bg_fg_draw_list_demo(ctx, state);
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "Canvas") {
            state.active_tab = CanvasDemoTab::Canvas;
            show_drawing_canvas_demo(ctx, state);
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "Anti-Aliasing") {
            state.active_tab = CanvasDemoTab::AntiAliasing;
            show_aa_comparison_demo(ctx, state);
            end_tab_item(ctx);
        }
        end_tab_bar(ctx);
    }
}

/// Convenience wrapper presenting the gallery inside a collapsible section
/// header (useful when embedding inside a master demo window).
pub fn show_draw_canvas_gallery_section(ctx: &mut Context, state: &mut CanvasDemoState) {
    if collapsing_header_ex(ctx, "Custom Rendering & Canvas", false) {
        show_draw_canvas_gallery_demo(ctx, state);
    }
}

/// Helper verifying cubic Bezier endpoints remain numerically consistent with
/// [`bezier_cubic_calc`] (re-exported for geometry checks).
#[inline]
pub fn evaluate_demo_bezier_sample(p1: Vec2, p2: Vec2, p3: Vec2, p4: Vec2, t: f32) -> Vec2 {
    bezier_cubic_calc(p1, p2, p3, p4, t.clamp(0.0, 1.0))
}

// ---------------------------------------------------------------------------
// Unit tests (multi-frame interaction & geometry invariants)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;

    fn make_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 800.0);
        ctx
    }

    fn begin_test_window(ctx: &mut Context, name: &str, size: Vec2) {
        ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::ALWAYS);
        ctx.set_next_window_size(size, Cond::ALWAYS);
        assert!(ctx.begin(name));
    }

    fn assert_draw_list_indices_valid(list: &DrawList) {
        for cmd in &list.cmd_buffer {
            let start = cmd.idx_offset as usize;
            let end = start + cmd.elem_count as usize;
            assert!(
                end <= list.idx_buffer.len(),
                "cmd index range {start}..{end} exceeds idx_buffer len {}",
                list.idx_buffer.len()
            );
            for &idx in &list.idx_buffer[start..end] {
                let abs = (cmd.vtx_offset + idx) as usize;
                assert!(
                    abs < list.vtx_buffer.len(),
                    "vertex index {abs} out of bounds {}",
                    list.vtx_buffer.len()
                );
            }
        }
    }

    #[test]
    fn color_round_trip_and_alpha_multiply() {
        let orig = im_col32(64, 128, 255, 200);
        let f = u32_to_rgba_f(orig);
        let back = rgba_f_to_u32(f);
        assert_eq!(back, orig);

        let half = multiply_alpha_u32(orig, 0.5);
        assert_eq!(im_col32_a(half), 100);
        assert_eq!(half & 0x00FF_FFFF, orig & 0x00FF_FFFF);

        let zero = multiply_alpha_u32(orig, 0.0);
        assert_eq!(im_col32_a(zero), 0);
        let full = multiply_alpha_u32(orig, 1.5);
        assert_eq!(im_col32_a(full), 200);
    }

    #[test]
    fn grid_wrap_snap_and_zoom_anchor_invariants() {
        assert!((wrap_grid_offset(70.0, 64.0) - 6.0).abs() < 1e-4);
        assert!((wrap_grid_offset(-10.0, 64.0) - 54.0).abs() < 1e-4);
        assert_eq!(wrap_grid_offset(10.0, 0.0), 0.0);

        let snapped = snap_to_grid(Vec2::new(66.0, -30.0), 32.0);
        assert_eq!(snapped, Vec2::new(64.0, -32.0));

        // Zooming around an anchor must keep the world point under that anchor fixed.
        let p0 = Vec2::new(100.0, 80.0);
        let scrolling = Vec2::new(25.0, -15.0);
        let anchor = Vec2::new(340.0, 220.0);
        let old_zoom = 1.0;
        let new_zoom = 2.0;

        let world_before = screen_to_canvas_point(anchor, p0 + scrolling, old_zoom);
        let new_scroll = zoom_around_anchor(p0, scrolling, anchor, old_zoom, new_zoom);
        let world_after = screen_to_canvas_point(anchor, p0 + new_scroll, new_zoom);
        assert!((world_before.x - world_after.x).abs() < 1e-3);
        assert!((world_before.y - world_after.y).abs() < 1e-3);
    }

    #[test]
    fn state_stroke_undo_redo_and_clear() {
        let mut state = CanvasDemoState::new();
        assert_eq!(state.strokes.len(), 0);
        assert!(!state.undo_stroke());
        assert!(!state.redo_stroke());

        state.push_stroke(CanvasStroke::line(
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 50.0),
            im_col32(255, 0, 0, 255),
            2.0,
        ));
        // Degenerate single-point stroke is rejected.
        state.push_stroke(CanvasStroke::new(
            vec![Vec2::new(5.0, 5.0)],
            im_col32(255, 0, 0, 255),
            2.0,
            false,
            CanvasTool::FreehandLine,
        ));
        assert_eq!(state.strokes.len(), 1);
        assert_eq!(state.total_point_count(), 2);

        state.add_sample_artwork();
        let after_sample = state.strokes.len();
        assert!(after_sample > 1);

        assert!(state.undo_stroke());
        assert_eq!(state.strokes.len(), after_sample - 1);
        assert_eq!(state.redo_stack.len(), 1);

        assert!(state.redo_stroke());
        assert_eq!(state.strokes.len(), after_sample);
        assert_eq!(state.redo_stack.len(), 0);

        state.clear_strokes();
        assert_eq!(state.strokes.len(), 0);
        assert_eq!(state.redo_stack.len(), 0);
        assert!(!state.adding_line);
    }

    #[test]
    fn redo_history_respects_max_cap() {
        let mut state = CanvasDemoState::new();
        for i in 0..(MAX_REDO_HISTORY + 10) {
            state.push_stroke(CanvasStroke::line(
                Vec2::new(i as f32, 0.0),
                Vec2::new(i as f32 + 10.0, 10.0),
                im_col32(255, 255, 255, 255),
                1.0,
            ));
        }
        while state.undo_stroke() {}
        assert_eq!(state.redo_stack.len(), MAX_REDO_HISTORY);
    }

    #[test]
    fn stroke_bounds_and_lerp_helpers() {
        let rect = CanvasStroke::rect(
            Vec2::new(40.0, 80.0),
            Vec2::new(10.0, 20.0),
            im_col32(255, 255, 255, 255),
            2.0,
        );
        let b = rect.bounds().expect("non-empty bounds");
        assert_eq!(b.min, Vec2::new(10.0, 20.0));
        assert_eq!(b.max, Vec2::new(40.0, 80.0));
        assert!(rect.closed);
        assert_eq!(rect.len(), 4);

        let mid = lerp_vec2(Vec2::new(0.0, 10.0), Vec2::new(20.0, 30.0), 0.5);
        assert_eq!(mid, Vec2::new(10.0, 20.0));

        let b_sample = evaluate_demo_bezier_sample(
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 20.0),
            Vec2::new(30.0, 20.0),
            Vec2::new(40.0, 0.0),
            0.0,
        );
        assert_eq!(b_sample, Vec2::new(0.0, 0.0));
    }

    #[test]
    fn primitives_gallery_multi_frame_and_splitter_toggle() {
        let mut ctx = make_ctx();
        let mut state = CanvasDemoState::new();
        state.animate_primitives = true;
        state.show_bounding_guides = true;

        // Frame 1: splitter enabled
        ctx.new_frame();
        begin_test_window(&mut ctx, "PrimTest", Vec2::new(720.0, 620.0));
        show_primitives_gallery_demo(&mut ctx, &mut state);
        let dl_idx = ctx.current_window().draw_list_idx;
        ctx.end();
        ctx.render();

        let split_stats = state.last_primitives_stats;
        assert!(split_stats.vertices > 100);
        assert!(split_stats.indices > 150);
        // `DrawListSplitter::merge` batches adjacent same-state commands into
        // the window's existing draw command, so `split_stats.commands` (delta)
        // may be 0 even when geometry was merged into a live command.
        assert!(!ctx.draw_lists[dl_idx].cmd_buffer.is_empty());
        assert_draw_list_indices_valid(&ctx.draw_lists[dl_idx]);
        assert!(state.animation_time > 0.0);

        // Frame 2: disable splitter, override circle/curve segments, switch corner preset
        state.use_splitter_layers = false;
        state.circle_segments_override = true;
        state.circle_segments_override_v = 6;
        state.curve_segments_override = true;
        state.curve_segments_override_v = 4;
        state.corner_preset = PrimitiveCornerPreset::Top;

        ctx.new_frame();
        begin_test_window(&mut ctx, "PrimTest", Vec2::new(720.0, 620.0));
        show_primitives_gallery_demo(&mut ctx, &mut state);
        let dl_idx = ctx.current_window().draw_list_idx;
        ctx.end();
        ctx.render();

        assert!(state.last_primitives_stats.vertices > 50);
        assert_draw_list_indices_valid(&ctx.draw_lists[dl_idx]);

        state.reset_primitives();
        assert!(!state.circle_segments_override);
        assert!(state.use_splitter_layers);
        assert_eq!(state.corner_preset, PrimitiveCornerPreset::All);
    }

    #[test]
    fn bg_fg_draw_lists_emit_and_respect_toggles() {
        let mut ctx = make_ctx();
        let mut state = CanvasDemoState::new();
        state.draw_bg_safe_area = true;
        state.draw_fg_window_frame = true;
        state.draw_fg_crosshair = true;
        ctx.add_mouse_pos_event(420.0, 310.0);

        // Frame 1: both enabled
        ctx.new_frame();
        begin_test_window(&mut ctx, "BgFgTest", Vec2::new(500.0, 420.0));
        show_bg_fg_draw_list_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();

        assert!(state.last_bg_stats.vertices > 0);
        assert!(state.last_fg_stats.vertices > 0);
        assert_draw_list_indices_valid(&ctx.background_draw_list);
        assert_draw_list_indices_valid(&ctx.foreground_draw_list);

        // Frame 2: disable all overlays -> zero emitted deltas
        state.draw_bg_circle = false;
        state.draw_bg_grid_markers = false;
        state.draw_bg_safe_area = false;
        state.draw_fg_circle = false;
        state.draw_fg_window_frame = false;
        state.draw_fg_crosshair = false;

        ctx.new_frame();
        begin_test_window(&mut ctx, "BgFgTest", Vec2::new(500.0, 420.0));
        show_bg_fg_draw_list_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();

        assert_eq!(state.last_bg_stats.vertices, 0);
        assert_eq!(state.last_fg_stats.vertices, 0);
    }

    #[test]
    fn canvas_multi_frame_freehand_draw_pan_and_zoom() {
        let mut ctx = make_ctx();
        let mut state = CanvasDemoState::new();
        state.opt_enable_grid = true;
        state.opt_snap_to_grid = false;

        // Frame 1: discover canvas screen rect
        ctx.new_frame();
        begin_test_window(&mut ctx, "CanvasTest", Vec2::new(720.0, 560.0));
        show_drawing_canvas_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();

        let rect = state.last_grid_metrics.canvas_rect;
        assert!(rect.width() >= 50.0 && rect.height() >= 50.0);
        let p_start = rect.center() - Vec2::new(40.0, 20.0);
        let p_mid = rect.center();
        let p_end = rect.center() + Vec2::new(50.0, 30.0);

        // Frame 2: press left button inside canvas
        ctx.add_mouse_pos_event(p_start.x, p_start.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        begin_test_window(&mut ctx, "CanvasTest", Vec2::new(720.0, 560.0));
        show_drawing_canvas_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();
        assert!(state.adding_line, "stroke should begin on left click");

        // Frame 3: drag to midpoint
        ctx.add_mouse_pos_event(p_mid.x, p_mid.y);
        ctx.new_frame();
        begin_test_window(&mut ctx, "CanvasTest", Vec2::new(720.0, 560.0));
        show_drawing_canvas_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();
        assert!(state.active_stroke_point_count() >= 2);

        // Frame 4: drag to endpoint and release -> stroke committed
        ctx.add_mouse_pos_event(p_end.x, p_end.y);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        begin_test_window(&mut ctx, "CanvasTest", Vec2::new(720.0, 560.0));
        show_drawing_canvas_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();
        assert!(!state.adding_line, "stroke should finish on release");
        assert_eq!(state.strokes.len(), 1);
        assert!(state.strokes[0].len() >= 3);

        // Frame 5: middle-button drag pans canvas
        let pan_before = state.scrolling;
        ctx.add_mouse_button_event(MouseButton::Middle, true);
        ctx.add_mouse_pos_event(p_end.x + 30.0, p_end.y + 15.0);
        // The press and the move that follows it land on separate frames.
        for _ in 0..2 {
            ctx.new_frame();
            begin_test_window(&mut ctx, "CanvasTest", Vec2::new(720.0, 560.0));
            show_drawing_canvas_demo(&mut ctx, &mut state);
            ctx.end();
            ctx.render();
        }
        assert!((state.scrolling.x - (pan_before.x + 30.0)).abs() < 1e-2);
        assert!((state.scrolling.y - (pan_before.y + 15.0)).abs() < 1e-2);
        ctx.add_mouse_button_event(MouseButton::Middle, false);
        ctx.new_frame();
        begin_test_window(&mut ctx, "CanvasTest", Vec2::new(720.0, 560.0));
        show_drawing_canvas_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();

        // Frame 6: mouse wheel zooms in
        let zoom_before = state.zoom;
        ctx.add_mouse_wheel_event(0.0, 1.0);
        ctx.new_frame();
        begin_test_window(&mut ctx, "CanvasTest", Vec2::new(720.0, 560.0));
        show_drawing_canvas_demo(&mut ctx, &mut state);
        let dl_idx = ctx.current_window().draw_list_idx;
        ctx.end();
        ctx.render();
        assert!(state.zoom > zoom_before);
        assert!(state.last_canvas_stats.vertices > 0);
        assert_draw_list_indices_valid(&ctx.draw_lists[dl_idx]);
    }

    #[test]
    fn canvas_circle_and_rect_tools_commit_closed_shapes() {
        let mut ctx = make_ctx();
        let mut state = CanvasDemoState::new();

        // Warmup frame to capture rect
        ctx.new_frame();
        begin_test_window(&mut ctx, "ShapesCanvas", Vec2::new(720.0, 560.0));
        show_drawing_canvas_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();

        let rect = state.last_grid_metrics.canvas_rect;
        let a = rect.center() - Vec2::new(30.0, 30.0);
        let b = rect.center() + Vec2::new(30.0, 30.0);

        // Rect tool
        state.active_tool = CanvasTool::Rect;
        ctx.add_mouse_pos_event(a.x, a.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        begin_test_window(&mut ctx, "ShapesCanvas", Vec2::new(720.0, 560.0));
        show_drawing_canvas_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();

        ctx.add_mouse_pos_event(b.x, b.y);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        begin_test_window(&mut ctx, "ShapesCanvas", Vec2::new(720.0, 560.0));
        show_drawing_canvas_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();

        assert_eq!(state.strokes.len(), 1);
        assert_eq!(state.strokes[0].tool, CanvasTool::Rect);
        assert!(state.strokes[0].closed);

        // Circle tool
        state.active_tool = CanvasTool::Circle;
        ctx.add_mouse_pos_event(a.x, a.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        begin_test_window(&mut ctx, "ShapesCanvas", Vec2::new(720.0, 560.0));
        show_drawing_canvas_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();

        ctx.add_mouse_pos_event(b.x, b.y);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        begin_test_window(&mut ctx, "ShapesCanvas", Vec2::new(720.0, 560.0));
        show_drawing_canvas_demo(&mut ctx, &mut state);
        ctx.end();
        ctx.render();

        assert_eq!(state.strokes.len(), 2);
        assert_eq!(state.strokes[1].tool, CanvasTool::Circle);
        assert!(state.strokes[1].closed);
        assert_eq!(state.strokes[1].len(), CIRCLE_STAMP_SEGMENTS);
    }

    #[test]
    fn aa_comparison_emits_more_geometry_with_aa_and_restores_flags() {
        let mut ctx = make_ctx();
        let mut state = CanvasDemoState::new();
        state.aa_show_loupe = true;
        state.aa_show_diff_readout = true;

        ctx.new_frame();
        begin_test_window(&mut ctx, "AATest", Vec2::new(760.0, 620.0));
        let original_flags = ctx.current_draw_list_mut().flags;
        let original_fringe = ctx.current_draw_list_mut().fringe_scale;
        show_aa_comparison_demo(&mut ctx, &mut state);
        let restored_flags = ctx.current_draw_list_mut().flags;
        let restored_fringe = ctx.current_draw_list_mut().fringe_scale;
        let dl_idx = ctx.current_window().draw_list_idx;
        ctx.end();
        ctx.render();

        assert_eq!(restored_flags, original_flags);
        assert_eq!(restored_fringe, original_fringe);
        assert!(state.last_aa_on_stats.vertices > state.last_aa_off_stats.vertices);
        assert!(state.last_aa_on_stats.indices > state.last_aa_off_stats.indices);
        assert_draw_list_indices_valid(&ctx.draw_lists[dl_idx]);
    }

    #[test]
    fn full_gallery_runs_cleanly_across_multiple_frames() {
        let mut ctx = make_ctx();
        let mut state = CanvasDemoState::new();

        for _ in 0..3 {
            ctx.new_frame();
            begin_test_window(&mut ctx, "GalleryTest", Vec2::new(840.0, 640.0));
            show_draw_canvas_gallery_demo(&mut ctx, &mut state);
            let dl_idx = ctx.current_window().draw_list_idx;
            ctx.end();
            let draw_data = ctx.render();
            assert!(draw_data.valid);
            assert_draw_list_indices_valid(&ctx.draw_lists[dl_idx]);
        }

        // First tab selected by default is Primitives.
        assert_eq!(state.active_tab, CanvasDemoTab::Primitives);
        assert!(state.last_primitives_stats.vertices > 0);
    }

    #[test]
    fn gallery_section_header_runs_without_panic() {
        let mut ctx = make_ctx();
        let mut state = CanvasDemoState::new();
        ctx.new_frame();
        begin_test_window(&mut ctx, "SectionTest", Vec2::new(800.0, 600.0));
        show_draw_canvas_gallery_section(&mut ctx, &mut state);
        ctx.end();
        let dd = ctx.render();
        assert!(dd.valid);
    }
}
