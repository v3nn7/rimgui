// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! 1:1 Dear ImGui 8-direction window border/corner resize and snap engine.
//!
//! Covers:
//! - [`ResizeEdge`] (`N`, `S`, `E`, `W`, `NE`, `NW`, `SE`, `SW`) with Dear ImGui
//!   border/grip index mapping and [`MouseCursor`] icon resolution.
//! - [`compute_resize_hit_rect`], [`compute_imgui_border_rect`],
//!   [`compute_resize_grip_rect`], and [`hit_test_resize_edge`] matching Dear
//!   ImGui's edge/corner hit-test geometry and hover feedback timer.
//! - [`resize_rect_with_constraints`] with anchor preservation, min/max bounds,
//!   aspect-ratio locking, size step snapping, viewport clamping, and pixel
//!   rounding.
//! - [`SnapTarget`], [`WindowSnapConfig`], and [`snap_window_pos_to_targets`]
//!   for viewport, window-to-window (interior & exterior with margin), center,
//!   guide-line, and grid snapping with priority tie-breaking and visual guide
//!   line output.
//! - [`WindowMoveResizeState`] for driving interactive move/resize drags with
//!   Escape cancellation and modifier snap bypass.
//!
//! Pure safe Rust (Edition 2024) with zero external dependencies, zero `unsafe`,
//! zero global mutable state, and zero `Rc<RefCell<_>>`.

use crate::types::{Id, MouseCursor, Rect, Vec2};

// ---------------------------------------------------------------------------
// Constants (matching Dear ImGui's imgui.cpp / imgui_internal.h defaults)
// ---------------------------------------------------------------------------

/// Default extra outward padding around windows when hit-testing resize edges,
/// matching Dear ImGui's `WINDOWS_HOVER_PADDING`.
pub const WINDOWS_HOVER_PADDING: f32 = 4.0;

/// Delay (seconds) before showing the hovered resize border highlight, matching
/// Dear ImGui's `WINDOWS_RESIZE_FROM_EDGES_FEEDBACK_TIMER` (40 ms).
pub const WINDOWS_RESIZE_FROM_EDGES_FEEDBACK_TIMER: f32 = 0.04;

/// Default half-thickness of resize border hit zones, matching Dear ImGui's
/// `WINDOWS_RESIZE_FROM_EDGES_HALF_THICKNESS`.
pub const WINDOWS_RESIZE_FROM_EDGES_HALF_THICKNESS: f32 = 4.0;

/// Default fade-in duration (seconds) for the resize border highlight after
/// [`WINDOWS_RESIZE_FROM_EDGES_FEEDBACK_TIMER`] has elapsed.
pub const DEFAULT_RESIZE_FEEDBACK_FADE: f32 = 0.08;

/// Default corner hit-zone extent along each axis (pixels).
pub const DEFAULT_CORNER_HIT_SIZE: f32 = 18.0;

/// Default triangular corner resize grip leg length (pixels).
pub const DEFAULT_RESIZE_GRIP_SIZE: f32 = 14.0;

/// Default minimum window size matching `Style::dark().window_min_size`.
pub const DEFAULT_MIN_WINDOW_SIZE: Vec2 = Vec2::new(32.0, 32.0);

/// Default maximum window size (effectively unbounded).
pub const DEFAULT_MAX_WINDOW_SIZE: Vec2 = Vec2::new(f32::MAX, f32::MAX);

/// Default magnetic snap distance threshold in pixels.
pub const DEFAULT_SNAP_THRESHOLD: f32 = 8.0;

/// Default tie-breaking epsilon (pixels) for comparing competing snap targets.
pub const DEFAULT_SNAP_TIE_EPSILON: f32 = 0.5;

/// Total number of 8-way [`ResizeEdge`] directions.
pub const RESIZE_EDGE_COUNT: usize = 8;

/// Minimum sane value for reciprocal division guards.
const EPSILON: f32 = 1e-6;

// ---------------------------------------------------------------------------
// Internal numeric helpers
// ---------------------------------------------------------------------------

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn vec2_is_finite(v: Vec2) -> bool {
    v.x.is_finite() && v.y.is_finite()
}

#[inline]
fn rect_is_finite(r: Rect) -> bool {
    vec2_is_finite(r.min) && vec2_is_finite(r.max)
}

#[inline]
fn rect_contains_inclusive(r: Rect, p: Vec2) -> bool {
    p.x >= r.min.x && p.x <= r.max.x && p.y >= r.min.y && p.y <= r.max.y
}

#[inline]
fn normalize_non_inverted(mut min: f32, mut max: f32) -> (f32, f32) {
    if min > max {
        let mid = (min + max) * 0.5;
        min = mid;
        max = mid;
    }
    (min, max)
}

#[inline]
fn snap_scalar_to_step(value: f32, step: f32, origin: f32) -> f32 {
    if step.is_finite() && step > 0.0 {
        let rel = value - origin;
        (rel / step).round() * step + origin
    } else {
        value
    }
}

#[inline]
fn nearest_grid_coord(pos: f32, spacing: f32, offset: f32) -> f32 {
    let rel = pos - offset;
    (rel / spacing).round() * spacing + offset
}

// ---------------------------------------------------------------------------
// ResizeEdge (8-direction cardinal + diagonal handles)
// ---------------------------------------------------------------------------

/// Identifies one of the 8 window border/corner resize directions.
///
/// Cardinal edges (`N`, `S`, `E`, `W`) resize along a single axis (or drive the
/// perpendicular axis when aspect-ratio locking is enabled). Corner handles
/// (`NE`, `NW`, `SE`, `SW`) resize along both axes simultaneously.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ResizeEdge {
    /// North (top) border edge.
    N = 0,
    /// South (bottom) border edge.
    S = 1,
    /// East (right) border edge.
    E = 2,
    /// West (left) border edge.
    W = 3,
    /// North-East (top-right) corner handle.
    NE = 4,
    /// North-West (top-left) corner handle.
    NW = 5,
    /// South-East (bottom-right) corner handle.
    SE = 6,
    /// South-West (bottom-left) corner handle.
    SW = 7,
}

impl ResizeEdge {
    /// All 8 directions in discriminant order.
    pub const ALL: [Self; RESIZE_EDGE_COUNT] = [
        Self::N,
        Self::S,
        Self::E,
        Self::W,
        Self::NE,
        Self::NW,
        Self::SE,
        Self::SW,
    ];

    /// The 4 cardinal border edges (`N`, `S`, `E`, `W`).
    pub const CARDINALS: [Self; 4] = [Self::N, Self::S, Self::E, Self::W];

    /// The 4 diagonal corner handles (`NE`, `NW`, `SE`, `SW`).
    pub const CORNERS: [Self; 4] = [Self::NE, Self::NW, Self::SE, Self::SW];

    /// Returns the bit index (`0..8`) for this direction.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Converts a numeric index (`0..8`) back to a [`ResizeEdge`].
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::N),
            1 => Some(Self::S),
            2 => Some(Self::E),
            3 => Some(Self::W),
            4 => Some(Self::NE),
            5 => Some(Self::NW),
            6 => Some(Self::SE),
            7 => Some(Self::SW),
            _ => None,
        }
    }

    /// Returns a human-readable short label (`"N"`, `"SE"`, etc.).
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::N => "N",
            Self::S => "S",
            Self::E => "E",
            Self::W => "W",
            Self::NE => "NE",
            Self::NW => "NW",
            Self::SE => "SE",
            Self::SW => "SW",
        }
    }

    /// Returns `true` if dragging this handle moves the top (north) edge.
    #[inline]
    pub const fn moves_north(self) -> bool {
        matches!(self, Self::N | Self::NE | Self::NW)
    }

    /// Returns `true` if dragging this handle moves the bottom (south) edge.
    #[inline]
    pub const fn moves_south(self) -> bool {
        matches!(self, Self::S | Self::SE | Self::SW)
    }

    /// Returns `true` if dragging this handle moves the right (east) edge.
    #[inline]
    pub const fn moves_east(self) -> bool {
        matches!(self, Self::E | Self::NE | Self::SE)
    }

    /// Returns `true` if dragging this handle moves the left (west) edge.
    #[inline]
    pub const fn moves_west(self) -> bool {
        matches!(self, Self::W | Self::NW | Self::SW)
    }

    /// Returns `true` if this handle affects the X axis (`E`, `W`, or any corner).
    #[inline]
    pub const fn has_horizontal(self) -> bool {
        self.moves_east() || self.moves_west()
    }

    /// Returns `true` if this handle affects the Y axis (`N`, `S`, or any corner).
    #[inline]
    pub const fn has_vertical(self) -> bool {
        self.moves_north() || self.moves_south()
    }

    /// Returns `true` if this is one of the 4 diagonal corner handles.
    #[inline]
    pub const fn is_corner(self) -> bool {
        matches!(self, Self::NE | Self::NW | Self::SE | Self::SW)
    }

    /// Returns `true` if this is one of the 4 cardinal border edges.
    #[inline]
    pub const fn is_cardinal(self) -> bool {
        !self.is_corner()
    }

    /// Returns the opposite direction (`N <-> S`, `NW <-> SE`, etc.).
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Self::N => Self::S,
            Self::S => Self::N,
            Self::E => Self::W,
            Self::W => Self::E,
            Self::NE => Self::SW,
            Self::NW => Self::SE,
            Self::SE => Self::NW,
            Self::SW => Self::NE,
        }
    }

    /// Mirrors the direction horizontally (`E <-> W`, `NE <-> NW`, `SE <-> SW`).
    #[inline]
    pub const fn flip_x(self) -> Self {
        match self {
            Self::N => Self::N,
            Self::S => Self::S,
            Self::E => Self::W,
            Self::W => Self::E,
            Self::NE => Self::NW,
            Self::NW => Self::NE,
            Self::SE => Self::SW,
            Self::SW => Self::SE,
        }
    }

    /// Mirrors the direction vertically (`N <-> S`, `NE <-> SE`, `NW <-> SW`).
    #[inline]
    pub const fn flip_y(self) -> Self {
        match self {
            Self::N => Self::S,
            Self::S => Self::N,
            Self::E => Self::E,
            Self::W => Self::W,
            Self::NE => Self::SE,
            Self::NW => Self::SW,
            Self::SE => Self::NE,
            Self::SW => Self::NW,
        }
    }

    /// Returns signed axis directions `(dx, dy)` where `W = -1`, `E = +1`,
    /// `N = -1`, `S = +1`, and `0` indicates an unaffected axis.
    #[inline]
    pub const fn to_axes(self) -> (i8, i8) {
        let dx = if self.moves_west() {
            -1
        } else if self.moves_east() {
            1
        } else {
            0
        };
        let dy = if self.moves_north() {
            -1
        } else if self.moves_south() {
            1
        } else {
            0
        };
        (dx, dy)
    }

    /// Builds a [`ResizeEdge`] from signed axis deltas (`dx < 0` => W,
    /// `dx > 0` => E, `dy < 0` => N, `dy > 0` => S). Returns `None` when both
    /// axes are `0`.
    #[inline]
    pub const fn from_axes(dx: i8, dy: i8) -> Option<Self> {
        let h = if dx < 0 {
            -1
        } else if dx > 0 {
            1
        } else {
            0
        };
        let v = if dy < 0 {
            -1
        } else if dy > 0 {
            1
        } else {
            0
        };
        match (h, v) {
            (0, -1) => Some(Self::N),
            (0, 1) => Some(Self::S),
            (1, 0) => Some(Self::E),
            (-1, 0) => Some(Self::W),
            (1, -1) => Some(Self::NE),
            (-1, -1) => Some(Self::NW),
            (1, 1) => Some(Self::SE),
            (-1, 1) => Some(Self::SW),
            _ => None,
        }
    }

    /// Returns the outward unit normal vector pointing away from the window.
    #[inline]
    pub fn unit_normal(self) -> Vec2 {
        let (dx, dy) = self.to_axes();
        Vec2::new(dx as f32, dy as f32).normalized_or_zero()
    }

    /// Returns the point on `rect` that stays anchored while dragging `self`.
    ///
    /// For corners this is the opposite corner; for cardinal edges this is the
    /// midpoint of the opposite edge.
    #[inline]
    pub fn anchor_point(self, rect: Rect) -> Vec2 {
        let x = if self.moves_west() {
            rect.max.x
        } else if self.moves_east() {
            rect.min.x
        } else {
            (rect.min.x + rect.max.x) * 0.5
        };
        let y = if self.moves_north() {
            rect.max.y
        } else if self.moves_south() {
            rect.min.y
        } else {
            (rect.min.y + rect.max.y) * 0.5
        };
        Vec2::new(x, y)
    }

    /// Maps Dear ImGui's border index (`0=Left, 1=Right, 2=Top, 3=Bottom`) to a
    /// cardinal [`ResizeEdge`].
    #[inline]
    pub const fn from_imgui_border_index(border_idx: usize) -> Option<Self> {
        match border_idx {
            0 => Some(Self::W),
            1 => Some(Self::E),
            2 => Some(Self::N),
            3 => Some(Self::S),
            _ => None,
        }
    }

    /// Maps a cardinal [`ResizeEdge`] back to Dear ImGui's border index
    /// (`W=0, E=1, N=2, S=3`). Returns `None` for corners.
    #[inline]
    pub const fn to_imgui_border_index(self) -> Option<usize> {
        match self {
            Self::W => Some(0),
            Self::E => Some(1),
            Self::N => Some(2),
            Self::S => Some(3),
            Self::NE | Self::NW | Self::SE | Self::SW => None,
        }
    }

    /// Maps Dear ImGui's grip index (`0=SE, 1=SW, 2=NW, 3=NE`, matching
    /// `resize_grip_def[4]`) to a corner [`ResizeEdge`].
    #[inline]
    pub const fn from_imgui_grip_index(grip_idx: usize) -> Option<Self> {
        match grip_idx {
            0 => Some(Self::SE),
            1 => Some(Self::SW),
            2 => Some(Self::NW),
            3 => Some(Self::NE),
            _ => None,
        }
    }

    /// Maps a corner [`ResizeEdge`] back to Dear ImGui's grip index
    /// (`SE=0, SW=1, NW=2, NE=3`). Returns `None` for cardinal edges.
    #[inline]
    pub const fn to_imgui_grip_index(self) -> Option<usize> {
        match self {
            Self::SE => Some(0),
            Self::SW => Some(1),
            Self::NW => Some(2),
            Self::NE => Some(3),
            Self::N | Self::S | Self::E | Self::W => None,
        }
    }

    /// Returns the appropriate [`MouseCursor`] icon for dragging this edge or
    /// corner handle.
    #[inline]
    pub const fn cursor(self) -> MouseCursor {
        resize_edge_cursor(self)
    }
}

/// Maps a [`ResizeEdge`] to its corresponding Dear ImGui [`MouseCursor`].
#[inline]
pub const fn resize_edge_cursor(edge: ResizeEdge) -> MouseCursor {
    match edge {
        ResizeEdge::N | ResizeEdge::S => MouseCursor::ResizeNS,
        ResizeEdge::E | ResizeEdge::W => MouseCursor::ResizeEW,
        ResizeEdge::NE | ResizeEdge::SW => MouseCursor::ResizeNESW,
        ResizeEdge::NW | ResizeEdge::SE => MouseCursor::ResizeNWSE,
    }
}

/// Maps an optional hovered/active [`ResizeEdge`] to a [`MouseCursor`],
/// returning [`MouseCursor::Arrow`] when no edge is targeted.
#[inline]
pub const fn cursor_for_resize_edge(edge: Option<ResizeEdge>) -> MouseCursor {
    match edge {
        Some(e) => resize_edge_cursor(e),
        None => MouseCursor::Arrow,
    }
}

/// Maps window-move state to the corresponding [`MouseCursor`].
#[inline]
pub const fn cursor_for_move(is_moving: bool) -> MouseCursor {
    if is_moving {
        MouseCursor::ResizeAll
    } else {
        MouseCursor::Arrow
    }
}

// ---------------------------------------------------------------------------
// ResizeEdgeMask (compact bitset over all 8 ResizeEdge variants)
// ---------------------------------------------------------------------------

/// Bitmask enabling or disabling individual [`ResizeEdge`] handles.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResizeEdgeMask(pub u8);

impl Default for ResizeEdgeMask {
    #[inline]
    fn default() -> Self {
        Self::ALL
    }
}

impl ResizeEdgeMask {
    /// No resize handles enabled.
    pub const NONE: Self = Self(0);
    /// All 8 resize handles enabled.
    pub const ALL: Self = Self(0xFF);
    /// Only the 4 cardinal border edges (`N`, `S`, `E`, `W`).
    pub const CARDINALS: Self = Self(
        (1 << ResizeEdge::N.index())
            | (1 << ResizeEdge::S.index())
            | (1 << ResizeEdge::E.index())
            | (1 << ResizeEdge::W.index()),
    );
    /// Only the 4 diagonal corner handles (`NE`, `NW`, `SE`, `SW`).
    pub const CORNERS: Self = Self(
        (1 << ResizeEdge::NE.index())
            | (1 << ResizeEdge::NW.index())
            | (1 << ResizeEdge::SE.index())
            | (1 << ResizeEdge::SW.index()),
    );
    /// Classic bottom-right grip only (`SE`).
    pub const BOTTOM_RIGHT_ONLY: Self = Self(1 << ResizeEdge::SE.index());
    /// Bottom and right borders plus bottom-right corner (`E`, `S`, `SE`).
    pub const RIGHT_AND_BOTTOM: Self = Self(
        (1 << ResizeEdge::E.index())
            | (1 << ResizeEdge::S.index())
            | (1 << ResizeEdge::SE.index()),
    );

    /// Creates a mask containing only `edge`.
    #[inline]
    pub const fn from_edge(edge: ResizeEdge) -> Self {
        Self(1 << edge.index())
    }

    /// Returns `true` if `edge` is enabled in this mask.
    #[inline]
    pub const fn contains(self, edge: ResizeEdge) -> bool {
        (self.0 & (1 << edge.index())) != 0
    }

    /// Returns `true` if no edges are enabled.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns the number of enabled edges.
    #[inline]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    /// Enables or disables `edge` in place.
    #[inline]
    pub fn set(&mut self, edge: ResizeEdge, enabled: bool) {
        let bit = 1u8 << edge.index();
        if enabled {
            self.0 |= bit;
        } else {
            self.0 &= !bit;
        }
    }

    /// Returns a copy of this mask with `edge` added.
    #[inline]
    pub const fn with(self, edge: ResizeEdge) -> Self {
        Self(self.0 | (1 << edge.index()))
    }

    /// Returns a copy of this mask with `edge` removed.
    #[inline]
    pub const fn without(self, edge: ResizeEdge) -> Self {
        Self(self.0 & !(1 << edge.index()))
    }

    /// Returns the union of two masks.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection of two masks.
    #[inline]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

// ---------------------------------------------------------------------------
// Dear ImGui resize border & grip descriptor tables
// ---------------------------------------------------------------------------

/// Descriptor for one of Dear ImGui's 4 window resize borders, matching
/// `ImGuiResizeBorderDef` in `imgui.cpp`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResizeBorderDef {
    /// Unit vector pointing inward from the border.
    pub inner_dir: Vec2,
    /// Normalized start corner `(x, y)` in `[0, 1]` along the window rect.
    pub segment_n1: Vec2,
    /// Normalized end corner `(x, y)` in `[0, 1]` along the window rect.
    pub segment_n2: Vec2,
    /// Outward arc angle (radians) used for rounded corner blending.
    pub outer_angle: f32,
}

/// Exact table matching Dear ImGui's `resize_border_def[4]` (`Left`, `Right`,
/// `Top`, `Bottom`).
pub const RESIZE_BORDER_DEFS: [ResizeBorderDef; 4] = [
    // Left (W)
    ResizeBorderDef {
        inner_dir: Vec2::new(1.0, 0.0),
        segment_n1: Vec2::new(0.0, 1.0),
        segment_n2: Vec2::new(0.0, 0.0),
        outer_angle: core::f32::consts::PI * 1.00,
    },
    // Right (E)
    ResizeBorderDef {
        inner_dir: Vec2::new(-1.0, 0.0),
        segment_n1: Vec2::new(1.0, 0.0),
        segment_n2: Vec2::new(1.0, 1.0),
        outer_angle: core::f32::consts::PI * 0.00,
    },
    // Top (N)
    ResizeBorderDef {
        inner_dir: Vec2::new(0.0, 1.0),
        segment_n1: Vec2::new(0.0, 0.0),
        segment_n2: Vec2::new(1.0, 0.0),
        outer_angle: core::f32::consts::PI * 1.50,
    },
    // Bottom (S)
    ResizeBorderDef {
        inner_dir: Vec2::new(0.0, -1.0),
        segment_n1: Vec2::new(1.0, 1.0),
        segment_n2: Vec2::new(0.0, 1.0),
        outer_angle: core::f32::consts::PI * 0.50,
    },
];

/// Descriptor for one of Dear ImGui's 4 window resize corner grips, matching
/// `ImGuiResizeGripDef` in `imgui.cpp`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResizeGripDef {
    /// Normalized corner position `(x, y)` in `[0, 1]`.
    pub corner_pos_n: Vec2,
    /// Unit diagonal signs pointing inward toward the window center.
    pub inner_dir: Vec2,
    /// Start angle in twelfths of a full turn (units of `PI / 6`).
    pub angle_min12: i32,
    /// End angle in twelfths of a full turn (units of `PI / 6`).
    pub angle_max12: i32,
}

/// Exact table matching Dear ImGui's `resize_grip_def[4]` (`SE`, `SW`, `NW`, `NE`).
pub const RESIZE_GRIP_DEFS: [ResizeGripDef; 4] = [
    // Bottom-right (SE)
    ResizeGripDef {
        corner_pos_n: Vec2::new(1.0, 1.0),
        inner_dir: Vec2::new(-1.0, -1.0),
        angle_min12: 0,
        angle_max12: 3,
    },
    // Bottom-left (SW)
    ResizeGripDef {
        corner_pos_n: Vec2::new(0.0, 1.0),
        inner_dir: Vec2::new(1.0, -1.0),
        angle_min12: 3,
        angle_max12: 6,
    },
    // Top-left (NW)
    ResizeGripDef {
        corner_pos_n: Vec2::new(0.0, 0.0),
        inner_dir: Vec2::new(1.0, 1.0),
        angle_min12: 6,
        angle_max12: 9,
    },
    // Top-right (NE)
    ResizeGripDef {
        corner_pos_n: Vec2::new(1.0, 0.0),
        inner_dir: Vec2::new(-1.0, 1.0),
        angle_min12: 9,
        angle_max12: 12,
    },
];

// ---------------------------------------------------------------------------
// ResizeHitConfig & Resize hit-rect computation
// ---------------------------------------------------------------------------

/// Configuration controlling border/corner hit-test zone dimensions and
/// priorities.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResizeHitConfig {
    /// Extra outward hover margin matching Dear ImGui's `WINDOWS_HOVER_PADDING`.
    pub hover_padding: f32,
    /// Half-thickness of a border hit strip matching Dear ImGui's
    /// `WINDOWS_RESIZE_FROM_EDGES_HALF_THICKNESS`.
    pub half_thickness: f32,
    /// Extent of each corner hit zone measured inward along each axis.
    pub corner_hit_size: f32,
    /// Distance inside the window border edge that accepts a border resize drag.
    pub border_hit_padding_inner: f32,
    /// Distance outside the window border edge that accepts a border resize drag.
    pub border_hit_padding_outer: f32,
    /// Visual window border thickness (`style.window_border_size`).
    pub window_border_size: f32,
    /// Visual window corner rounding (`style.window_rounding`).
    pub window_rounding: f32,
    /// Leg length of the triangular corner resize grip (pixels).
    pub grip_size: f32,
    /// When `false`, disables resizing from the top (`N`) border edge.
    pub include_top_border: bool,
    /// When `false`, disables the 4 corner hit zones.
    pub enable_corners: bool,
    /// When `false`, disables the 4 cardinal border hit zones.
    pub enable_edges: bool,
    /// When `true`, prioritizes the triangular bottom-right (`SE`) grip over
    /// edges and rectangular corner overlap (matching Dear ImGui).
    pub allow_grip_se_priority: bool,
    /// Per-edge enable bitmask.
    pub enabled_edges: ResizeEdgeMask,
}

impl Default for ResizeHitConfig {
    #[inline]
    fn default() -> Self {
        Self {
            hover_padding: WINDOWS_HOVER_PADDING,
            half_thickness: WINDOWS_RESIZE_FROM_EDGES_HALF_THICKNESS,
            corner_hit_size: DEFAULT_CORNER_HIT_SIZE,
            border_hit_padding_inner: WINDOWS_RESIZE_FROM_EDGES_HALF_THICKNESS,
            border_hit_padding_outer: WINDOWS_RESIZE_FROM_EDGES_HALF_THICKNESS,
            window_border_size: 1.0,
            window_rounding: 0.0,
            grip_size: DEFAULT_RESIZE_GRIP_SIZE,
            include_top_border: true,
            enable_corners: true,
            enable_edges: true,
            allow_grip_se_priority: true,
            enabled_edges: ResizeEdgeMask::ALL,
        }
    }
}

impl ResizeHitConfig {
    /// Derives hit-test metrics from window geometry, closely matching Dear
    /// ImGui's grip and border sizing formulas.
    #[inline]
    pub fn from_window_metrics(
        window_rounding: f32,
        window_border_size: f32,
        title_bar_height: f32,
        scrollbar_size: f32,
    ) -> Self {
        let rounding = finite_or(window_rounding, 0.0).max(0.0);
        let border = finite_or(window_border_size, 0.0).max(0.0);
        let scrollbar = finite_or(scrollbar_size, 0.0).max(0.0);
        let title_h = finite_or(title_bar_height, 0.0).max(0.0);
        let grip = (scrollbar + border * 2.0 + 4.0)
            .max(rounding + 6.0)
            .max(DEFAULT_RESIZE_GRIP_SIZE);
        let corner_hit = grip.max(title_h * 0.5).max(DEFAULT_CORNER_HIT_SIZE);
        let half = (WINDOWS_RESIZE_FROM_EDGES_HALF_THICKNESS + border * 0.5).max(2.0);
        Self {
            window_border_size: border,
            window_rounding: rounding,
            grip_size: grip,
            corner_hit_size: corner_hit,
            half_thickness: half,
            border_hit_padding_inner: half,
            border_hit_padding_outer: half,
            ..Self::default()
        }
    }

    /// Returns `true` if `edge` is allowed by both the category booleans and
    /// [`Self::enabled_edges`].
    #[inline]
    pub const fn is_edge_enabled(&self, edge: ResizeEdge) -> bool {
        if !self.enabled_edges.contains(edge) {
            return false;
        }
        if edge.is_corner() && !self.enable_corners {
            return false;
        }
        if edge.is_cardinal() && !self.enable_edges {
            return false;
        }
        if matches!(edge, ResizeEdge::N) && !self.include_top_border {
            return false;
        }
        true
    }

    /// Sets the uniform inner and outer border padding.
    #[inline]
    pub fn with_border_padding(mut self, inner: f32, outer: f32) -> Self {
        self.border_hit_padding_inner = inner.max(0.0);
        self.border_hit_padding_outer = outer.max(0.0);
        self
    }

    /// Sets the corner hit-zone extent.
    #[inline]
    pub fn with_corner_hit_size(mut self, size: f32) -> Self {
        self.corner_hit_size = size.max(0.0);
        self
    }

    /// Restricts hit testing to `mask`.
    #[inline]
    pub const fn with_enabled_edges(mut self, mask: ResizeEdgeMask) -> Self {
        self.enabled_edges = mask;
        self
    }
}

/// Computes the Dear ImGui border hit rectangle for border index `border_idx`
/// (`0=Left/W, 1=Right/E, 2=Top/N, 3=Bottom/S`), matching `GetResizeBorderRect`
/// in `imgui.cpp`.
///
/// `perp_padding` shrinks the border strip inward from each corner so corner
/// zones do not overlap the border strip. Returns [`Rect::ZERO`] if
/// `border_idx >= 4`.
pub fn compute_imgui_border_rect(
    window_rect: Rect,
    border_idx: usize,
    perp_padding: f32,
    thickness: f32,
) -> Rect {
    if border_idx >= 4 || !rect_is_finite(window_rect) {
        return Rect::ZERO;
    }
    let perp = finite_or(perp_padding, 0.0);
    let thick = finite_or(thickness, 0.0);
    let mut r = window_rect;
    if perp != 0.0 || thick != 0.0 {
        match border_idx {
            0 => {
                // Left
                r.min.x = window_rect.min.x - thick;
                r.max.x = window_rect.min.x + thick;
                r.min.y = window_rect.min.y + perp;
                r.max.y = window_rect.max.y - perp;
            }
            1 => {
                // Right
                r.min.x = window_rect.max.x - thick;
                r.max.x = window_rect.max.x + thick;
                r.min.y = window_rect.min.y + perp;
                r.max.y = window_rect.max.y - perp;
            }
            2 => {
                // Top
                r.min.x = window_rect.min.x + perp;
                r.max.x = window_rect.max.x - perp;
                r.min.y = window_rect.min.y - thick;
                r.max.y = window_rect.min.y + thick;
            }
            _ => {
                // Bottom
                r.min.x = window_rect.min.x + perp;
                r.max.x = window_rect.max.x - perp;
                r.min.y = window_rect.max.y - thick;
                r.max.y = window_rect.max.y + thick;
            }
        }
    }
    let (min_x, max_x) = normalize_non_inverted(r.min.x, r.max.x);
    let (min_y, max_y) = normalize_non_inverted(r.min.y, r.max.y);
    Rect::from_coords(min_x, min_y, max_x, max_y)
}

/// Computes the hit-test rectangle for a specific [`ResizeEdge`] around
/// `window_rect`.
///
/// The 8 zones partition the perimeter cleanly without inversion:
/// - Cardinal edges span between adjacent corner zones (or the full window edge
///   when `config.enable_corners` is `false`).
/// - Corner zones are clamped to at most half the window width/height so
///   opposite corners never cross on tiny windows.
/// - Returns [`Rect::ZERO`] for inverted/non-finite window rectangles.
pub fn compute_resize_hit_rect(
    window_rect: Rect,
    edge: ResizeEdge,
    config: &ResizeHitConfig,
) -> Rect {
    if !rect_is_finite(window_rect) || window_rect.is_inverted() {
        return Rect::ZERO;
    }
    let w = (window_rect.max.x - window_rect.min.x).max(0.0);
    let h = (window_rect.max.y - window_rect.min.y).max(0.0);
    let inner = finite_or(config.border_hit_padding_inner, 0.0).max(0.0);
    let outer = finite_or(config.border_hit_padding_outer, 0.0).max(0.0);
    let corner_req = finite_or(config.corner_hit_size, 0.0).max(inner);
    let cx = if config.enable_corners {
        corner_req.min(w * 0.5)
    } else {
        0.0
    };
    let cy = if config.enable_corners {
        corner_req.min(h * 0.5)
    } else {
        0.0
    };

    let (x0, y0, x1, y1) = (
        window_rect.min.x,
        window_rect.min.y,
        window_rect.max.x,
        window_rect.max.y,
    );

    let (mut rx0, mut ry0, mut rx1, mut ry1) = match edge {
        ResizeEdge::N => (x0 + cx, y0 - outer, x1 - cx, y0 + inner),
        ResizeEdge::S => (x0 + cx, y1 - inner, x1 - cx, y1 + outer),
        ResizeEdge::W => (x0 - outer, y0 + cy, x0 + inner, y1 - cy),
        ResizeEdge::E => (x1 - inner, y0 + cy, x1 + outer, y1 - cy),
        ResizeEdge::NW => (x0 - outer, y0 - outer, x0 + cx, y0 + cy),
        ResizeEdge::NE => (x1 - cx, y0 - outer, x1 + outer, y0 + cy),
        ResizeEdge::SW => (x0 - outer, y1 - cy, x0 + cx, y1 + outer),
        ResizeEdge::SE => (x1 - cx, y1 - cy, x1 + outer, y1 + outer),
    };

    (rx0, rx1) = normalize_non_inverted(rx0, rx1);
    (ry0, ry1) = normalize_non_inverted(ry0, ry1);
    Rect::from_coords(rx0, ry0, rx1, ry1)
}

/// Computes the square bounding rectangle of a triangular corner resize grip.
///
/// Only corner edges (`NE`, `NW`, `SE`, `SW`) produce a non-empty rect; cardinal
/// edges return [`Rect::ZERO`].
pub fn compute_resize_grip_rect(
    window_rect: Rect,
    grip_edge: ResizeEdge,
    grip_size: f32,
    border_size: f32,
) -> Rect {
    if !grip_edge.is_corner() || !rect_is_finite(window_rect) || window_rect.is_inverted() {
        return Rect::ZERO;
    }
    let b = finite_or(border_size, 0.0).max(0.0);
    let w = (window_rect.max.x - window_rect.min.x).max(0.0);
    let h = (window_rect.max.y - window_rect.min.y).max(0.0);
    let max_leg = w.min(h);
    let s = finite_or(grip_size, 0.0).max(0.0).min(max_leg);

    let (x0, y0, x1, y1) = match grip_edge {
        ResizeEdge::SE => (
            window_rect.max.x - s,
            window_rect.max.y - s,
            window_rect.max.x + b,
            window_rect.max.y + b,
        ),
        ResizeEdge::SW => (
            window_rect.min.x - b,
            window_rect.max.y - s,
            window_rect.min.x + s,
            window_rect.max.y + b,
        ),
        ResizeEdge::NW => (
            window_rect.min.x - b,
            window_rect.min.y - b,
            window_rect.min.x + s,
            window_rect.min.y + s,
        ),
        ResizeEdge::NE => (
            window_rect.max.x - s,
            window_rect.min.y - b,
            window_rect.max.x + b,
            window_rect.min.y + s,
        ),
        _ => return Rect::ZERO,
    };
    Rect::from_coords(x0, y0, x1, y1)
}

/// Tests whether `point` lies inside the triangular resize grip at corner
/// `edge`.
///
/// Matches Dear ImGui's diagonal half-plane check so interior widgets near the
/// corner are not obscured by the grip hitbox.
pub fn point_in_corner_grip_triangle(
    point: Vec2,
    window_rect: Rect,
    edge: ResizeEdge,
    grip_size: f32,
) -> bool {
    if !edge.is_corner()
        || !vec2_is_finite(point)
        || !rect_is_finite(window_rect)
        || window_rect.is_empty()
    {
        return false;
    }
    let s = finite_or(grip_size, 0.0).max(0.0);
    if s <= 0.0 {
        return false;
    }
    let rect = compute_resize_grip_rect(window_rect, edge, s, 0.0);
    if !rect_contains_inclusive(rect, point) {
        return false;
    }
    // Distance from the corner along inward X and Y axes.
    let (dx, dy) = match edge {
        ResizeEdge::SE => (window_rect.max.x - point.x, window_rect.max.y - point.y),
        ResizeEdge::SW => (point.x - window_rect.min.x, window_rect.max.y - point.y),
        ResizeEdge::NW => (point.x - window_rect.min.x, point.y - window_rect.min.y),
        ResizeEdge::NE => (window_rect.max.x - point.x, point.y - window_rect.min.y),
        _ => return false,
    };
    dx >= 0.0 && dy >= 0.0 && (dx + dy) <= s
}

/// Hit-tests `mouse_pos` against the 8 window resize borders and corners.
///
/// Priority order:
/// 1. Triangular `SE` grip when `config.allow_grip_se_priority` is enabled.
/// 2. Corner rectangles (`SE`, `SW`, `NE`, `NW`).
/// 3. Cardinal border rectangles (`S`, `E`, `W`, `N`).
///
/// Returns `None` for non-finite coordinates, empty/inverted window rectangles,
/// or points outside every enabled resize zone.
pub fn hit_test_resize_edge(
    window_rect: Rect,
    mouse_pos: Vec2,
    config: &ResizeHitConfig,
) -> Option<ResizeEdge> {
    if !vec2_is_finite(mouse_pos) || !rect_is_finite(window_rect) || window_rect.is_empty() {
        return None;
    }

    // 1. Prioritize SE triangular grip (matches Dear ImGui's bottom-right grip).
    if config.allow_grip_se_priority
        && config.is_edge_enabled(ResizeEdge::SE)
        && point_in_corner_grip_triangle(mouse_pos, window_rect, ResizeEdge::SE, config.grip_size)
    {
        return Some(ResizeEdge::SE);
    }

    // 2. Corner hit rectangles (deterministic priority order).
    const CORNER_ORDER: [ResizeEdge; 4] = [
        ResizeEdge::SE,
        ResizeEdge::SW,
        ResizeEdge::NE,
        ResizeEdge::NW,
    ];
    for edge in CORNER_ORDER {
        if config.is_edge_enabled(edge) {
            let r = compute_resize_hit_rect(window_rect, edge, config);
            if rect_contains_inclusive(r, mouse_pos) {
                return Some(edge);
            }
        }
    }

    // 3. Cardinal border hit rectangles.
    const EDGE_ORDER: [ResizeEdge; 4] = [ResizeEdge::S, ResizeEdge::E, ResizeEdge::W, ResizeEdge::N];
    for edge in EDGE_ORDER {
        if config.is_edge_enabled(edge) {
            let r = compute_resize_hit_rect(window_rect, edge, config);
            if rect_contains_inclusive(r, mouse_pos) {
                return Some(edge);
            }
        }
    }

    None
}

/// Like [`hit_test_resize_edge`], but also returns the perpendicular distance
/// (pixels) from `mouse_pos` to the matched window edge or corner vertex.
pub fn hit_test_resize_edge_with_distance(
    window_rect: Rect,
    mouse_pos: Vec2,
    config: &ResizeHitConfig,
) -> Option<(ResizeEdge, f32)> {
    let edge = hit_test_resize_edge(window_rect, mouse_pos, config)?;
    let dist = match edge {
        ResizeEdge::N => (mouse_pos.y - window_rect.min.y).abs(),
        ResizeEdge::S => (mouse_pos.y - window_rect.max.y).abs(),
        ResizeEdge::W => (mouse_pos.x - window_rect.min.x).abs(),
        ResizeEdge::E => (mouse_pos.x - window_rect.max.x).abs(),
        ResizeEdge::NW => Vec2::new(
            mouse_pos.x - window_rect.min.x,
            mouse_pos.y - window_rect.min.y,
        )
        .length(),
        ResizeEdge::NE => Vec2::new(
            mouse_pos.x - window_rect.max.x,
            mouse_pos.y - window_rect.min.y,
        )
        .length(),
        ResizeEdge::SW => Vec2::new(
            mouse_pos.x - window_rect.min.x,
            mouse_pos.y - window_rect.max.y,
        )
        .length(),
        ResizeEdge::SE => Vec2::new(
            mouse_pos.x - window_rect.max.x,
            mouse_pos.y - window_rect.max.y,
        )
        .length(),
    };
    Some((edge, dist))
}

// ---------------------------------------------------------------------------
// ResizeHoverFeedback (Dear ImGui 40 ms border feedback timer)
// ---------------------------------------------------------------------------

/// Tracks the hover delay timer before rendering resize border highlights,
/// matching Dear ImGui's `WINDOWS_RESIZE_FROM_EDGES_FEEDBACK_TIMER`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ResizeHoverFeedback {
    /// Currently hovered resize edge, if any.
    pub hovered_edge: Option<ResizeEdge>,
    /// Accumulated continuous hover duration (seconds) on `hovered_edge`.
    pub timer: f32,
}

impl ResizeHoverFeedback {
    /// Creates a new idle hover feedback tracker.
    #[inline]
    pub const fn new() -> Self {
        Self {
            hovered_edge: None,
            timer: 0.0,
        }
    }

    /// Resets the tracker to idle.
    #[inline]
    pub fn reset(&mut self) {
        self.hovered_edge = None;
        self.timer = 0.0;
    }

    /// Advances hover feedback by `dt` seconds for `hovered_edge` and returns
    /// whether the border highlight should be shown now.
    pub fn update(&mut self, hovered_edge: Option<ResizeEdge>, dt: f32, delay: f32) -> bool {
        let safe_dt = finite_or(dt, 0.0).max(0.0);
        let safe_delay = finite_or(delay, 0.0).max(0.0);
        if hovered_edge != self.hovered_edge {
            self.hovered_edge = hovered_edge;
            self.timer = 0.0;
        } else if hovered_edge.is_some() {
            self.timer += safe_dt;
        }
        hovered_edge.is_some() && self.timer >= safe_delay
    }

    /// Computes a normalized `[0.0, 1.0]` highlight opacity using `delay` and
    /// `fade_duration`.
    pub fn alpha(&self, delay: f32, fade_duration: f32) -> f32 {
        if self.hovered_edge.is_none() {
            return 0.0;
        }
        let d = finite_or(delay, 0.0).max(0.0);
        if self.timer < d {
            return 0.0;
        }
        let fade = finite_or(fade_duration, 0.0).max(0.0);
        if fade <= EPSILON {
            1.0
        } else {
            ((self.timer - d) / fade).clamp(0.0, 1.0)
        }
    }
}

// ---------------------------------------------------------------------------
// Constrained Resize Solver (min/max, aspect ratio, step grid, bounds)
// ---------------------------------------------------------------------------

/// Strategy for resolving width vs. height when locking aspect ratio during a
/// corner resize drag.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AspectRatioFit {
    /// Width drives height (`height = width / ratio`).
    WidthDrivesHeight = 0,
    /// Height drives width (`width = height * ratio`).
    HeightDrivesWidth,
    /// Picks the largest box matching the aspect ratio that fits inside the
    /// desired size.
    Contain,
    /// Picks the smallest box matching the aspect ratio that covers the desired
    /// size.
    Cover,
    /// Picks whichever axis changed relatively more from the initial window
    /// size so dragging feels natural on both axes.
    #[default]
    DominantAxis,
}

/// Constraints applied by [`resize_rect_with_constraints`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResizeConstraints {
    /// Minimum allowed window size `(width, height)`.
    pub min_size: Vec2,
    /// Maximum allowed window size `(width, height)`.
    pub max_size: Vec2,
    /// Optional locked aspect ratio (`width / height`, must be finite and `> 0`).
    pub aspect_ratio: Option<f32>,
    /// Resolution strategy when dragging a corner handle with
    /// [`Self::aspect_ratio`] enabled.
    pub aspect_fit: AspectRatioFit,
    /// Optional size step increment per axis (`<= 0.0` disables snapping).
    pub step_size: Vec2,
    /// Fixed non-stepped chrome offset subtracted before snapping to
    /// [`Self::step_size`] and added back afterward (e.g. title bar height).
    pub step_origin: Vec2,
    /// Optional outer boundary rectangle (such as a viewport work area). Moving
    /// edges are clamped inside this rect while keeping opposite edges pinned.
    pub bounds_rect: Option<Rect>,
    /// When `true`, snaps resulting coordinates to integer pixel boundaries
    /// while keeping anchored edges fixed.
    pub round_to_pixels: bool,
}

impl Default for ResizeConstraints {
    #[inline]
    fn default() -> Self {
        Self {
            min_size: DEFAULT_MIN_WINDOW_SIZE,
            max_size: DEFAULT_MAX_WINDOW_SIZE,
            aspect_ratio: None,
            aspect_fit: AspectRatioFit::DominantAxis,
            step_size: Vec2::ZERO,
            step_origin: Vec2::ZERO,
            bounds_rect: None,
            round_to_pixels: true,
        }
    }
}

impl ResizeConstraints {
    /// Unconstrained resize except non-negative size and pixel rounding.
    pub const UNCONSTRAINED: Self = Self {
        min_size: Vec2::ZERO,
        max_size: DEFAULT_MAX_WINDOW_SIZE,
        aspect_ratio: None,
        aspect_fit: AspectRatioFit::DominantAxis,
        step_size: Vec2::ZERO,
        step_origin: Vec2::ZERO,
        bounds_rect: None,
        round_to_pixels: true,
    };

    /// Creates constraints with explicit min and max sizes.
    #[inline]
    pub const fn new(min_size: Vec2, max_size: Vec2) -> Self {
        Self {
            min_size,
            max_size,
            ..Self::UNCONSTRAINED
        }
    }

    /// Locks width to `width` while leaving height unrestricted.
    #[inline]
    pub const fn fixed_width(width: f32) -> Self {
        Self::new(Vec2::new(width, 0.0), Vec2::new(width, f32::MAX))
    }

    /// Locks height to `height` while leaving width unrestricted.
    #[inline]
    pub const fn fixed_height(height: f32) -> Self {
        Self::new(Vec2::new(0.0, height), Vec2::new(f32::MAX, height))
    }

    /// Locks both width and height to `size`.
    #[inline]
    pub const fn fixed_size(size: Vec2) -> Self {
        Self::new(size, size)
    }

    /// Sets the aspect ratio (`width / height`).
    #[inline]
    pub const fn with_aspect_ratio(mut self, ratio: f32) -> Self {
        self.aspect_ratio = Some(ratio);
        self
    }

    /// Sets the corner aspect-ratio fit strategy.
    #[inline]
    pub const fn with_aspect_fit(mut self, fit: AspectRatioFit) -> Self {
        self.aspect_fit = fit;
        self
    }

    /// Enables size stepping on each axis (`<= 0.0` disables an axis).
    #[inline]
    pub const fn with_step(mut self, step: Vec2) -> Self {
        self.step_size = step;
        self
    }

    /// Sets the non-stepped chrome origin subtracted before step snapping.
    #[inline]
    pub const fn with_step_origin(mut self, origin: Vec2) -> Self {
        self.step_origin = origin;
        self
    }

    /// Sets the outer viewport/work-area bounds rectangle.
    #[inline]
    pub const fn with_bounds(mut self, bounds: Rect) -> Self {
        self.bounds_rect = Some(bounds);
        self
    }

    /// Enables or disables rounding the resized rectangle to integer pixels.
    #[inline]
    pub const fn with_round_to_pixels(mut self, round: bool) -> Self {
        self.round_to_pixels = round;
        self
    }

    /// Returns sanitized `(min_size, max_size)` with `0 <= min <= max`.
    #[inline]
    fn sanitized_bounds(&self) -> (Vec2, Vec2) {
        let min_x = finite_or(self.min_size.x, 0.0).max(0.0);
        let min_y = finite_or(self.min_size.y, 0.0).max(0.0);
        let max_x = finite_or(self.max_size.x, f32::MAX).max(min_x);
        let max_y = finite_or(self.max_size.y, f32::MAX).max(min_y);
        (Vec2::new(min_x, min_y), Vec2::new(max_x, max_y))
    }

    /// Returns a validated positive finite aspect ratio if configured.
    #[inline]
    fn valid_aspect_ratio(&self) -> Option<f32> {
        match self.aspect_ratio {
            Some(r) if r.is_finite() && r > EPSILON => Some(r),
            _ => None,
        }
    }
}

/// Diagnostic result returned by [`resize_rect_with_constraints_ex`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResizeResult {
    /// Resulting window rectangle after clamping and aspect resolution.
    pub rect: Rect,
    /// Handle that drove the resize.
    pub edge: ResizeEdge,
    /// `true` when width was clamped to min/max constraints.
    pub size_clamped_x: bool,
    /// `true` when height was clamped to min/max constraints.
    pub size_clamped_y: bool,
    /// `true` when an edge was clamped by [`ResizeConstraints::bounds_rect`].
    pub bounds_clamped: bool,
    /// Change in top-left position (`rect.min - initial_rect.min`).
    pub delta_pos: Vec2,
    /// Change in size (`rect.size() - initial_rect.size()`).
    pub delta_size: Vec2,
}

/// Resizes `initial_rect` by dragging `edge` by `delta`, preserving opposite
/// edge anchors and enforcing `constraints`.
///
/// Key invariants:
/// - Dragging past `min_size` or `max_size` never pushes the opposite anchored
///   edge across the screen.
/// - With `aspect_ratio` set, cardinal edges drive the perpendicular axis while
///   keeping `min` pinned on the perpendicular axis; corner drags follow
///   [`ResizeConstraints::aspect_fit`].
/// - Non-finite `delta` components are treated as `0.0`.
#[inline]
pub fn resize_rect_with_constraints(
    initial_rect: Rect,
    edge: ResizeEdge,
    delta: Vec2,
    constraints: &ResizeConstraints,
) -> Rect {
    resize_rect_with_constraints_ex(initial_rect, edge, delta, constraints).rect
}

/// Extended variant of [`resize_rect_with_constraints`] that also reports
/// clamping diagnostics and exact deltas.
pub fn resize_rect_with_constraints_ex(
    initial_rect: Rect,
    edge: ResizeEdge,
    delta: Vec2,
    constraints: &ResizeConstraints,
) -> ResizeResult {
    let initial_size = initial_rect.size();
    if !rect_is_finite(initial_rect) {
        return ResizeResult {
            rect: Rect::ZERO,
            edge,
            size_clamped_x: false,
            size_clamped_y: false,
            bounds_clamped: false,
            delta_pos: Vec2::ZERO,
            delta_size: Vec2::ZERO,
        };
    }

    let safe_delta = Vec2::new(finite_or(delta.x, 0.0), finite_or(delta.y, 0.0));
    let init_w = initial_size.x.max(0.0);
    let init_h = initial_size.y.max(0.0);

    // 1. Compute raw desired dimensions from the dragged edge.
    let raw_w = if edge.moves_west() {
        init_w - safe_delta.x
    } else if edge.moves_east() {
        init_w + safe_delta.x
    } else {
        init_w
    };
    let raw_h = if edge.moves_north() {
        init_h - safe_delta.y
    } else if edge.moves_south() {
        init_h + safe_delta.y
    } else {
        init_h
    };

    let (min_sz, max_sz) = constraints.sanitized_bounds();
    let mut w = raw_w.max(0.0);
    let mut h = raw_h.max(0.0);
    let mut size_clamped_x = raw_w < min_sz.x || raw_w > max_sz.x;
    let mut size_clamped_y = raw_h < min_sz.y || raw_h > max_sz.y;

    // 2. Apply optional aspect-ratio locking intersected with [min_sz, max_sz].
    if let Some(ratio) = constraints.valid_aspect_ratio() {
        let min_h_eff = min_sz.y.max(min_sz.x / ratio);
        let max_h_eff = max_sz.y.min(max_sz.x / ratio);

        let desired_h = if edge.is_cardinal() {
            if edge.has_horizontal() {
                // E / W drag: width drives height.
                w / ratio
            } else {
                // N / S drag: height drives width.
                h
            }
        } else {
            match constraints.aspect_fit {
                AspectRatioFit::WidthDrivesHeight => w / ratio,
                AspectRatioFit::HeightDrivesWidth => h,
                AspectRatioFit::Contain => h.min(w / ratio),
                AspectRatioFit::Cover => h.max(w / ratio),
                AspectRatioFit::DominantAxis => {
                    let rel_x = (w - init_w).abs() / init_w.max(1.0);
                    let rel_y = (h - init_h).abs() / init_h.max(1.0);
                    if rel_x >= rel_y { w / ratio } else { h }
                }
            }
        };

        if min_h_eff <= max_h_eff {
            let clamped_h = desired_h.clamp(min_h_eff, max_h_eff);
            let clamped_w = clamped_h * ratio;
            if (clamped_h - desired_h).abs() > EPSILON {
                size_clamped_x = true;
                size_clamped_y = true;
            }
            w = clamped_w;
            h = clamped_h;
        } else {
            // Incompatible min/max vs aspect ratio: fall back to independent clamp.
            w = w.clamp(min_sz.x, max_sz.x);
            h = h.clamp(min_sz.y, max_sz.y);
            size_clamped_x = true;
            size_clamped_y = true;
        }
    } else {
        let cw = w.clamp(min_sz.x, max_sz.x);
        let ch = h.clamp(min_sz.y, max_sz.y);
        size_clamped_x = (cw - raw_w).abs() > EPSILON;
        size_clamped_y = (ch - raw_h).abs() > EPSILON;
        w = cw;
        h = ch;
    }

    // 3. Apply optional step-size snapping (re-clamping to min/max).
    if constraints.step_size.x > 0.0 {
        w = snap_scalar_to_step(w, constraints.step_size.x, constraints.step_origin.x)
            .clamp(min_sz.x, max_sz.x);
    }
    if constraints.step_size.y > 0.0 {
        h = snap_scalar_to_step(h, constraints.step_size.y, constraints.step_origin.y)
            .clamp(min_sz.y, max_sz.y);
    }

    // 4. Optional pixel rounding before reconstruction so anchored edges never drift.
    if constraints.round_to_pixels {
        w = w.round();
        h = h.round();
    }

    // 5. Reconstruct rectangle from the anchored opposite edge(s).
    let (mut min_x, mut max_x) = if edge.moves_west() {
        (initial_rect.max.x - w, initial_rect.max.x)
    } else {
        (initial_rect.min.x, initial_rect.min.x + w)
    };
    let (mut min_y, mut max_y) = if edge.moves_north() {
        (initial_rect.max.y - h, initial_rect.max.y)
    } else {
        (initial_rect.min.y, initial_rect.min.y + h)
    };

    // 6. Clamp moving edges to optional outer bounds_rect without shifting anchors.
    let mut bounds_clamped = false;
    if let Some(bounds) = constraints.bounds_rect {
        if rect_is_finite(bounds) && !bounds.is_inverted() {
        if edge.moves_west() && min_x < bounds.min.x {
            let max_allowed_w = (max_x - bounds.min.x).max(0.0);
            let target_w = max_allowed_w.min(w).max(min_sz.x.min(max_allowed_w));
            min_x = max_x - target_w;
            bounds_clamped = true;
        }
        if edge.moves_east() && max_x > bounds.max.x {
            let max_allowed_w = (bounds.max.x - min_x).max(0.0);
            let target_w = max_allowed_w.min(w).max(min_sz.x.min(max_allowed_w));
            max_x = min_x + target_w;
            bounds_clamped = true;
        }
        if edge.moves_north() && min_y < bounds.min.y {
            let max_allowed_h = (max_y - bounds.min.y).max(0.0);
            let target_h = max_allowed_h.min(h).max(min_sz.y.min(max_allowed_h));
            min_y = max_y - target_h;
            bounds_clamped = true;
        }
        if edge.moves_south() && max_y > bounds.max.y {
            let max_allowed_h = (bounds.max.y - min_y).max(0.0);
            let target_h = max_allowed_h.min(h).max(min_sz.y.min(max_allowed_h));
            max_y = min_y + target_h;
            bounds_clamped = true;
        }

        // Preserve exact aspect ratio after bounds clamping when feasible.
        if bounds_clamped {
            if let Some(ratio) = constraints.valid_aspect_ratio() {
                let cur_w = (max_x - min_x).max(0.0);
                let cur_h = (max_y - min_y).max(0.0);
                let fit_h = cur_h.min(cur_w / ratio);
                let fit_w = fit_h * ratio;
                if constraints.round_to_pixels {
                    let rh = fit_h.round().max(0.0);
                    let rw = fit_w.round().max(0.0);
                    if edge.moves_west() {
                        min_x = max_x - rw;
                    } else {
                        max_x = min_x + rw;
                    }
                    if edge.moves_north() {
                        min_y = max_y - rh;
                    } else {
                        max_y = min_y + rh;
                    }
                } else {
                    if edge.moves_west() {
                        min_x = max_x - fit_w;
                    } else {
                        max_x = min_x + fit_w;
                    }
                    if edge.moves_north() {
                        min_y = max_y - fit_h;
                    } else {
                        max_y = min_y + fit_h;
                    }
                }
            }
        }
        }
    }

    let rect = Rect::from_coords(min_x, min_y, max_x, max_y);
    ResizeResult {
        rect,
        edge,
        size_clamped_x,
        size_clamped_y,
        bounds_clamped,
        delta_pos: rect.min - initial_rect.min,
        delta_size: rect.size() - initial_rect.size(),
    }
}

/// Convenience helper computing a constrained resize from absolute grab and
/// current mouse coordinates.
#[inline]
pub fn resize_rect_from_mouse(
    initial_rect: Rect,
    edge: ResizeEdge,
    grab_pos: Vec2,
    mouse_pos: Vec2,
    constraints: &ResizeConstraints,
) -> Rect {
    resize_rect_with_constraints(initial_rect, edge, mouse_pos - grab_pos, constraints)
}

/// Simple `(pos, size)` resize wrapper matching Dear ImGui's
/// `CalcWindowSizeAfterConstraint` / `SetWindowPos` call sites.
#[inline]
pub fn compute_resize_from_cursor_delta(
    window_pos: Vec2,
    window_size: Vec2,
    edge: ResizeEdge,
    drag_delta: Vec2,
    min_size: Vec2,
    max_size: Vec2,
) -> (Vec2, Vec2) {
    let initial = Rect::from_pos_size(window_pos, window_size);
    let constraints = ResizeConstraints::new(min_size, max_size);
    let next = resize_rect_with_constraints(initial, edge, drag_delta, &constraints);
    (next.min, next.size())
}

// ---------------------------------------------------------------------------
// Snapping Engine (Viewport, Windows, Guides, Grid)
// ---------------------------------------------------------------------------

/// Classification of a [`SnapTarget`] controlling how edges interact.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SnapTargetKind {
    /// Usable viewport work area (excludes taskbars/docks). Snaps window edges
    /// flush to the interior edges of the work area.
    ViewportWorkArea = 0,
    /// Full monitor/display viewport rectangle.
    ViewportFull,
    /// Another floating window. Supports both exterior flush docking (with
    /// optional gap margin) and interior edge alignment.
    #[default]
    Window,
    /// A single horizontal or vertical alignment guide line.
    GuideLine,
    /// Application-defined custom rectangle target.
    Custom,
}

/// Describes a snap destination such as a viewport, sibling window, or guide
/// line.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SnapTarget {
    /// Identifier of the target object (used for diagnostics and guides).
    pub id: Id,
    /// Bounding rectangle (for [`SnapTargetKind::GuideLine`], a zero-width rect
    /// represents a vertical guide at `min.x`, and a zero-height rect represents
    /// a horizontal guide at `min.y`).
    pub rect: Rect,
    /// Semantic kind of target.
    pub kind: SnapTargetKind,
    /// Spacing gap (pixels) used when snapping exterior window edges opposite to
    /// this target's edges (e.g., `4.0` keeps a 4 px gutter between windows).
    pub margin: f32,
    /// Priority for tie-breaking when two candidates are within
    /// [`WindowSnapConfig::edge_tie_epsilon`]. Higher values win.
    pub priority: i16,
    /// Allows aligning same-side edges (`min->min`, `max->max`).
    pub snap_interior: bool,
    /// Allows aligning opposite-side edges (`min->max+margin`, `max->min-margin`).
    pub snap_exterior: bool,
    /// Allows aligning window centers to the target's center.
    pub snap_centers: bool,
}

impl SnapTarget {
    /// Creates a viewport work-area target (interior edge snapping only).
    #[inline]
    pub const fn viewport_work_area(id: Id, rect: Rect) -> Self {
        Self {
            id,
            rect,
            kind: SnapTargetKind::ViewportWorkArea,
            margin: 0.0,
            priority: 10,
            snap_interior: true,
            snap_exterior: false,
            snap_centers: true,
        }
    }

    /// Creates a full viewport target (interior edge snapping only).
    #[inline]
    pub const fn viewport_full(id: Id, rect: Rect) -> Self {
        Self {
            id,
            rect,
            kind: SnapTargetKind::ViewportFull,
            margin: 0.0,
            priority: 5,
            snap_interior: true,
            snap_exterior: false,
            snap_centers: false,
        }
    }

    /// Creates a sibling window target with both interior alignment and flush
    /// exterior snapping (`margin = 0.0`).
    #[inline]
    pub const fn window(id: Id, rect: Rect) -> Self {
        Self::window_with_margin(id, rect, 0.0)
    }

    /// Creates a sibling window target with an exterior snap gutter `margin`.
    #[inline]
    pub const fn window_with_margin(id: Id, rect: Rect, margin: f32) -> Self {
        Self {
            id,
            rect,
            kind: SnapTargetKind::Window,
            margin,
            priority: 0,
            snap_interior: true,
            snap_exterior: true,
            snap_centers: true,
        }
    }

    /// Creates a vertical alignment guide line at `x`.
    #[inline]
    pub const fn vertical_guide(id: Id, x: f32) -> Self {
        Self {
            id,
            rect: Rect::from_coords(x, -1.0e18, x, 1.0e18),
            kind: SnapTargetKind::GuideLine,
            margin: 0.0,
            priority: 20,
            snap_interior: true,
            snap_exterior: false,
            snap_centers: true,
        }
    }

    /// Creates a horizontal alignment guide line at `y`.
    #[inline]
    pub const fn horizontal_guide(id: Id, y: f32) -> Self {
        Self {
            id,
            rect: Rect::from_coords(-1.0e18, y, 1.0e18, y),
            kind: SnapTargetKind::GuideLine,
            margin: 0.0,
            priority: 20,
            snap_interior: true,
            snap_exterior: false,
            snap_centers: true,
        }
    }

    /// Creates a custom rectangle snap target with explicit flags.
    #[inline]
    pub const fn custom(
        id: Id,
        rect: Rect,
        snap_interior: bool,
        snap_exterior: bool,
        snap_centers: bool,
    ) -> Self {
        Self {
            id,
            rect,
            kind: SnapTargetKind::Custom,
            margin: 0.0,
            priority: 0,
            snap_interior,
            snap_exterior,
            snap_centers,
        }
    }

    /// Returns a copy with an overridden tie-break priority.
    #[inline]
    pub const fn with_priority(mut self, priority: i16) -> Self {
        self.priority = priority;
        self
    }

    /// Returns a copy with an overridden exterior snap margin.
    #[inline]
    pub const fn with_margin(mut self, margin: f32) -> Self {
        self.margin = margin;
        self
    }

    /// Returns `true` if this target represents a vertical guide line.
    #[inline]
    pub fn is_vertical_guide(&self) -> bool {
        self.kind == SnapTargetKind::GuideLine && (self.rect.max.x - self.rect.min.x).abs() <= EPSILON
    }

    /// Returns `true` if this target represents a horizontal guide line.
    #[inline]
    pub fn is_horizontal_guide(&self) -> bool {
        self.kind == SnapTargetKind::GuideLine && (self.rect.max.y - self.rect.min.y).abs() <= EPSILON
    }
}

/// Configuration for [`snap_window_pos_to_targets`] and
/// [`snap_resize_rect_to_targets`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WindowSnapConfig {
    /// Master enable switch.
    pub enabled: bool,
    /// Maximum distance (pixels) at which edges/centers magnetically snap.
    pub threshold: f32,
    /// Grid spacing `(step_x, step_y)`. Components `<= 0.0` disable grid snap on
    /// that axis.
    pub grid_size: Vec2,
    /// Grid origin offset `(offset_x, offset_y)`.
    pub grid_offset: Vec2,
    /// Maximum distance to snap to a grid line. `0.0` means always snap to the
    /// nearest grid line whenever grid snapping is active.
    pub grid_threshold: f32,
    /// Enable snapping to target edges.
    pub snap_to_edges: bool,
    /// Enable snapping window centers to target centers/guides.
    pub snap_to_centers: bool,
    /// Enable snapping to the regular grid defined by [`Self::grid_size`].
    pub snap_to_grid: bool,
    /// When `true`, grid snapping only runs on an axis that did not already snap
    /// to a target edge or center.
    pub grid_fallback_only: bool,
    /// When `true`, higher-priority targets beat lower-priority targets anywhere
    /// within [`Self::threshold`]; otherwise distance wins and priority only
    /// breaks ties within [`Self::edge_tie_epsilon`].
    pub priority_over_distance: bool,
    /// Distance tolerance (pixels) within which target priority breaks ties.
    pub edge_tie_epsilon: f32,
    /// When `true`, callers should bypass snapping while a modifier key (e.g.
    /// Alt) is held.
    pub bypass_when_modifier_held: bool,
    /// Inset padding applied to interior edges of viewport snap targets.
    pub snap_padding: f32,
    /// When `true`, rounds the final snapped position to integer pixels.
    pub round_result: bool,
}

impl Default for WindowSnapConfig {
    #[inline]
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: DEFAULT_SNAP_THRESHOLD,
            grid_size: Vec2::ZERO,
            grid_offset: Vec2::ZERO,
            grid_threshold: 0.0,
            snap_to_edges: true,
            snap_to_centers: false,
            snap_to_grid: false,
            grid_fallback_only: true,
            priority_over_distance: false,
            edge_tie_epsilon: DEFAULT_SNAP_TIE_EPSILON,
            bypass_when_modifier_held: true,
            snap_padding: 0.0,
            round_result: false,
        }
    }
}

impl WindowSnapConfig {
    /// Disabled snap configuration.
    pub const DISABLED: Self = Self {
        enabled: false,
        threshold: 0.0,
        grid_size: Vec2::ZERO,
        grid_offset: Vec2::ZERO,
        grid_threshold: 0.0,
        snap_to_edges: false,
        snap_to_centers: false,
        snap_to_grid: false,
        grid_fallback_only: true,
        priority_over_distance: false,
        edge_tie_epsilon: DEFAULT_SNAP_TIE_EPSILON,
        bypass_when_modifier_held: true,
        snap_padding: 0.0,
        round_result: false,
    };

    /// Creates a config with the given magnetic edge threshold.
    #[inline]
    pub const fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    /// Enables grid snapping with spacing `grid_size` and offset `grid_offset`.
    #[inline]
    pub const fn with_grid(mut self, grid_size: Vec2, grid_offset: Vec2) -> Self {
        self.snap_to_grid = true;
        self.grid_size = grid_size;
        self.grid_offset = grid_offset;
        self
    }

    /// Sets the grid snap distance threshold (`0.0` = always snap to nearest).
    #[inline]
    pub const fn with_grid_threshold(mut self, threshold: f32) -> Self {
        self.grid_threshold = threshold;
        self
    }

    /// Enables or disables center-to-center snapping.
    #[inline]
    pub const fn with_centers(mut self, enabled: bool) -> Self {
        self.snap_to_centers = enabled;
        self
    }

    /// Sets interior padding for viewport snap targets.
    #[inline]
    pub const fn with_snap_padding(mut self, padding: f32) -> Self {
        self.snap_padding = padding;
        self
    }

    /// Enables or disables rounding the final snapped position to integer pixels.
    #[inline]
    pub const fn with_round_result(mut self, round: bool) -> Self {
        self.round_result = round;
        self
    }

    /// Enables or disables priority-first selection over pure closest distance.
    #[inline]
    pub const fn with_priority_over_distance(mut self, enabled: bool) -> Self {
        self.priority_over_distance = enabled;
        self
    }
}

/// Describes what produced a snap adjustment on a single axis.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum SnapSource {
    /// No snap occurred on this axis.
    #[default]
    None,
    /// Snapped a moving window edge (`min` or `max`) to a target edge/guide.
    TargetEdge {
        target_id: Id,
        kind: SnapTargetKind,
        /// `false` if the moving window's `min` edge snapped, `true` if `max`.
        moving_edge_max: bool,
        /// World coordinate of the snapped edge line.
        target_coord: f32,
    },
    /// Snapped the moving window's center to a target center or guide.
    TargetCenter {
        target_id: Id,
        kind: SnapTargetKind,
        /// World coordinate of the center alignment line.
        target_coord: f32,
    },
    /// Snapped the moving window's `min` edge to a regular grid line.
    Grid {
        /// World coordinate of the grid line.
        coord: f32,
    },
}

/// Snap outcome for one axis (X or Y).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SnapAxisResult {
    /// Resulting coordinate on this axis.
    pub snapped_pos: f32,
    /// Applied offset (`snapped_pos - desired_pos`).
    pub delta: f32,
    /// `true` if a snap source adjusted this axis.
    pub snapped: bool,
    /// Detailed source metadata.
    pub source: SnapSource,
}

impl SnapAxisResult {
    #[inline]
    fn unchanged(pos: f32) -> Self {
        Self {
            snapped_pos: pos,
            delta: 0.0,
            snapped: false,
            source: SnapSource::None,
        }
    }
}

/// Visual guide line segment derived from a [`SnapResult`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SnapGuideLine {
    /// `true` for a vertical line (`x = coord`), `false` for horizontal (`y = coord`).
    pub is_vertical: bool,
    /// Line coordinate on its perpendicular axis.
    pub coord: f32,
    /// Start coordinate along the line axis.
    pub start: f32,
    /// End coordinate along the line axis.
    pub end: f32,
    /// Identifier of the target that triggered this guide (invalid for grid).
    pub target_id: Id,
    /// Target classification.
    pub source_kind: SnapTargetKind,
}

/// Combined X/Y outcome returned by [`snap_window_pos_to_targets`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SnapResult {
    /// Final resolved top-left window position.
    pub pos: Vec2,
    /// Horizontal axis outcome.
    pub x: SnapAxisResult,
    /// Vertical axis outcome.
    pub y: SnapAxisResult,
}

impl SnapResult {
    /// Creates an unsnapped result preserving `pos`.
    #[inline]
    pub fn unchanged(pos: Vec2) -> Self {
        Self {
            pos,
            x: SnapAxisResult::unchanged(pos.x),
            y: SnapAxisResult::unchanged(pos.y),
        }
    }

    /// Returns `true` if either axis snapped.
    #[inline]
    pub const fn any_snapped(&self) -> bool {
        self.x.snapped || self.y.snapped
    }

    /// Builds optional `(vertical_guide, horizontal_guide)` segments bounded by
    /// `viewport_bounds` for drawing magnetic alignment overlays.
    pub fn guide_lines(&self, viewport_bounds: Rect) -> (Option<SnapGuideLine>, Option<SnapGuideLine>) {
        let v_guide = match self.x.source {
            SnapSource::TargetEdge {
                target_id,
                kind,
                target_coord,
                ..
            }
            | SnapSource::TargetCenter {
                target_id,
                kind,
                target_coord,
            } => Some(SnapGuideLine {
                is_vertical: true,
                coord: target_coord,
                start: viewport_bounds.min.y,
                end: viewport_bounds.max.y,
                target_id,
                source_kind: kind,
            }),
            SnapSource::Grid { coord } => Some(SnapGuideLine {
                is_vertical: true,
                coord,
                start: viewport_bounds.min.y,
                end: viewport_bounds.max.y,
                target_id: Id::INVALID,
                source_kind: SnapTargetKind::Custom,
            }),
            SnapSource::None => None,
        };

        let h_guide = match self.y.source {
            SnapSource::TargetEdge {
                target_id,
                kind,
                target_coord,
                ..
            }
            | SnapSource::TargetCenter {
                target_id,
                kind,
                target_coord,
            } => Some(SnapGuideLine {
                is_vertical: false,
                coord: target_coord,
                start: viewport_bounds.min.x,
                end: viewport_bounds.max.x,
                target_id,
                source_kind: kind,
            }),
            SnapSource::Grid { coord } => Some(SnapGuideLine {
                is_vertical: false,
                coord,
                start: viewport_bounds.min.x,
                end: viewport_bounds.max.x,
                target_id: Id::INVALID,
                source_kind: SnapTargetKind::Custom,
            }),
            SnapSource::None => None,
        };

        (v_guide, h_guide)
    }
}

#[derive(Copy, Clone, Debug)]
struct AxisCandidate {
    distance: f32,
    priority: i16,
    snapped_pos: f32,
    source: SnapSource,
}

#[inline]
fn candidate_is_better(
    cand: &AxisCandidate,
    best: &Option<AxisCandidate>,
    priority_over_distance: bool,
    tie_epsilon: f32,
) -> bool {
    let Some(cur) = best else {
        return true;
    };
    if priority_over_distance {
        if cand.priority != cur.priority {
            return cand.priority > cur.priority;
        }
        return cand.distance < cur.distance;
    }
    let diff = cand.distance - cur.distance;
    if diff.abs() <= tie_epsilon {
        cand.priority > cur.priority
            || (cand.priority == cur.priority && cand.distance < cur.distance)
    } else {
        diff < 0.0
    }
}

#[inline]
fn consider_axis_candidate(
    best: &mut Option<AxisCandidate>,
    threshold: f32,
    desired_pos: f32,
    snapped_pos: f32,
    priority: i16,
    source: SnapSource,
    priority_over_distance: bool,
    tie_epsilon: f32,
) {
    if !snapped_pos.is_finite() {
        return;
    }
    let dist = (snapped_pos - desired_pos).abs();
    if dist <= threshold {
        let cand = AxisCandidate {
            distance: dist,
            priority,
            snapped_pos,
            source,
        };
        if candidate_is_better(&cand, best, priority_over_distance, tie_epsilon) {
            *best = Some(cand);
        }
    }
}

fn snap_axis_to_grid(
    desired_pos: f32,
    spacing: f32,
    offset: f32,
    grid_threshold: f32,
) -> Option<SnapAxisResult> {
    if !spacing.is_finite() || spacing <= EPSILON || !desired_pos.is_finite() {
        return None;
    }
    let off = finite_or(offset, 0.0);
    let coord = nearest_grid_coord(desired_pos, spacing, off);
    let dist = (coord - desired_pos).abs();
    let max_dist = finite_or(grid_threshold, 0.0).max(0.0);
    if max_dist == 0.0 || dist <= max_dist {
        Some(SnapAxisResult {
            snapped_pos: coord,
            delta: coord - desired_pos,
            snapped: true,
            source: SnapSource::Grid { coord },
        })
    } else {
        None
    }
}

/// Snaps a single position vector directly to a regular grid without target
/// edge consideration. Axes with `grid_size <= 0.0` are left unchanged.
#[inline]
pub fn snap_point_to_grid(pos: Vec2, grid_size: Vec2, grid_offset: Vec2) -> Vec2 {
    let x = if grid_size.x.is_finite() && grid_size.x > EPSILON && pos.x.is_finite() {
        nearest_grid_coord(pos.x, grid_size.x, finite_or(grid_offset.x, 0.0))
    } else {
        pos.x
    };
    let y = if grid_size.y.is_finite() && grid_size.y > EPSILON && pos.y.is_finite() {
        nearest_grid_coord(pos.y, grid_size.y, finite_or(grid_offset.y, 0.0))
    } else {
        pos.y
    };
    Vec2::new(x, y)
}

/// Snaps a moving window position `(desired_pos, window_size)` to `targets`
/// and/or a regular grid according to `config`.
///
/// The X and Y axes are solved independently, so a window can snap horizontally
/// to a sibling window while snapping vertically to the viewport work area.
pub fn snap_window_pos_to_targets(
    desired_pos: Vec2,
    window_size: Vec2,
    targets: &[SnapTarget],
    config: &WindowSnapConfig,
) -> SnapResult {
    if !config.enabled || !vec2_is_finite(desired_pos) || !vec2_is_finite(window_size) {
        return SnapResult::unchanged(desired_pos);
    }

    let size_x = window_size.x.max(0.0);
    let size_y = window_size.y.max(0.0);
    let threshold = finite_or(config.threshold, 0.0).max(0.0);
    let tie_eps = finite_or(config.edge_tie_epsilon, 0.0).max(0.0);
    let pad = finite_or(config.snap_padding, 0.0).max(0.0);

    let mut best_x: Option<AxisCandidate> = None;
    let mut best_y: Option<AxisCandidate> = None;

    if (config.snap_to_edges || config.snap_to_centers) && threshold > 0.0 {
        for target in targets {
            if !rect_is_finite(target.rect) {
                continue;
            }
            let margin = finite_or(target.margin, 0.0).max(0.0);
            let is_vp = matches!(
                target.kind,
                SnapTargetKind::ViewportWorkArea | SnapTargetKind::ViewportFull
            );

            // Guide lines only apply to their own axis.
            if target.kind == SnapTargetKind::GuideLine {
                if target.is_vertical_guide() {
                    let gx = target.rect.min.x;
                    if config.snap_to_edges && target.snap_interior {
                        consider_axis_candidate(
                            &mut best_x,
                            threshold,
                            desired_pos.x,
                            gx,
                            target.priority,
                            SnapSource::TargetEdge {
                                target_id: target.id,
                                kind: target.kind,
                                moving_edge_max: false,
                                target_coord: gx,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                        consider_axis_candidate(
                            &mut best_x,
                            threshold,
                            desired_pos.x,
                            gx - size_x,
                            target.priority,
                            SnapSource::TargetEdge {
                                target_id: target.id,
                                kind: target.kind,
                                moving_edge_max: true,
                                target_coord: gx,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                    }
                    if config.snap_to_centers && target.snap_centers {
                        consider_axis_candidate(
                            &mut best_x,
                            threshold,
                            desired_pos.x,
                            gx - size_x * 0.5,
                            target.priority,
                            SnapSource::TargetCenter {
                                target_id: target.id,
                                kind: target.kind,
                                target_coord: gx,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                    }
                } else if target.is_horizontal_guide() {
                    let gy = target.rect.min.y;
                    if config.snap_to_edges && target.snap_interior {
                        consider_axis_candidate(
                            &mut best_y,
                            threshold,
                            desired_pos.y,
                            gy,
                            target.priority,
                            SnapSource::TargetEdge {
                                target_id: target.id,
                                kind: target.kind,
                                moving_edge_max: false,
                                target_coord: gy,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                        consider_axis_candidate(
                            &mut best_y,
                            threshold,
                            desired_pos.y,
                            gy - size_y,
                            target.priority,
                            SnapSource::TargetEdge {
                                target_id: target.id,
                                kind: target.kind,
                                moving_edge_max: true,
                                target_coord: gy,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                    }
                    if config.snap_to_centers && target.snap_centers {
                        consider_axis_candidate(
                            &mut best_y,
                            threshold,
                            desired_pos.y,
                            gy - size_y * 0.5,
                            target.priority,
                            SnapSource::TargetCenter {
                                target_id: target.id,
                                kind: target.kind,
                                target_coord: gy,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                    }
                }
                continue;
            }

            // Standard rectangular targets (Viewport, Window, Custom).
            let t_min_x = if is_vp {
                target.rect.min.x + pad
            } else {
                target.rect.min.x
            };
            let t_max_x = if is_vp {
                target.rect.max.x - pad
            } else {
                target.rect.max.x
            };
            let t_min_y = if is_vp {
                target.rect.min.y + pad
            } else {
                target.rect.min.y
            };
            let t_max_y = if is_vp {
                target.rect.max.y - pad
            } else {
                target.rect.max.y
            };

            if config.snap_to_edges {
                if target.snap_interior {
                    // X: left-to-left, right-to-right
                    consider_axis_candidate(
                        &mut best_x,
                        threshold,
                        desired_pos.x,
                        t_min_x,
                        target.priority,
                        SnapSource::TargetEdge {
                            target_id: target.id,
                            kind: target.kind,
                            moving_edge_max: false,
                            target_coord: t_min_x,
                        },
                        config.priority_over_distance,
                        tie_eps,
                    );
                    consider_axis_candidate(
                        &mut best_x,
                        threshold,
                        desired_pos.x,
                        t_max_x - size_x,
                        target.priority,
                        SnapSource::TargetEdge {
                            target_id: target.id,
                            kind: target.kind,
                            moving_edge_max: true,
                            target_coord: t_max_x,
                        },
                        config.priority_over_distance,
                        tie_eps,
                    );
                    // Y: top-to-top, bottom-to-bottom
                    consider_axis_candidate(
                        &mut best_y,
                        threshold,
                        desired_pos.y,
                        t_min_y,
                        target.priority,
                        SnapSource::TargetEdge {
                            target_id: target.id,
                            kind: target.kind,
                            moving_edge_max: false,
                            target_coord: t_min_y,
                        },
                        config.priority_over_distance,
                        tie_eps,
                    );
                    consider_axis_candidate(
                        &mut best_y,
                        threshold,
                        desired_pos.y,
                        t_max_y - size_y,
                        target.priority,
                        SnapSource::TargetEdge {
                            target_id: target.id,
                            kind: target.kind,
                            moving_edge_max: true,
                            target_coord: t_max_y,
                        },
                        config.priority_over_distance,
                        tie_eps,
                    );
                }

                if target.snap_exterior {
                    // X: moving.min -> target.max + margin, moving.max -> target.min - margin
                    consider_axis_candidate(
                        &mut best_x,
                        threshold,
                        desired_pos.x,
                        target.rect.max.x + margin,
                        target.priority,
                        SnapSource::TargetEdge {
                            target_id: target.id,
                            kind: target.kind,
                            moving_edge_max: false,
                            target_coord: target.rect.max.x + margin,
                        },
                        config.priority_over_distance,
                        tie_eps,
                    );
                    consider_axis_candidate(
                        &mut best_x,
                        threshold,
                        desired_pos.x,
                        target.rect.min.x - margin - size_x,
                        target.priority,
                        SnapSource::TargetEdge {
                            target_id: target.id,
                            kind: target.kind,
                            moving_edge_max: true,
                            target_coord: target.rect.min.x - margin,
                        },
                        config.priority_over_distance,
                        tie_eps,
                    );
                    // Y: moving.min -> target.max + margin, moving.max -> target.min - margin
                    consider_axis_candidate(
                        &mut best_y,
                        threshold,
                        desired_pos.y,
                        target.rect.max.y + margin,
                        target.priority,
                        SnapSource::TargetEdge {
                            target_id: target.id,
                            kind: target.kind,
                            moving_edge_max: false,
                            target_coord: target.rect.max.y + margin,
                        },
                        config.priority_over_distance,
                        tie_eps,
                    );
                    consider_axis_candidate(
                        &mut best_y,
                        threshold,
                        desired_pos.y,
                        target.rect.min.y - margin - size_y,
                        target.priority,
                        SnapSource::TargetEdge {
                            target_id: target.id,
                            kind: target.kind,
                            moving_edge_max: true,
                            target_coord: target.rect.min.y - margin,
                        },
                        config.priority_over_distance,
                        tie_eps,
                    );
                }
            }

            if config.snap_to_centers && target.snap_centers {
                let cx = (t_min_x + t_max_x) * 0.5;
                let cy = (t_min_y + t_max_y) * 0.5;
                consider_axis_candidate(
                    &mut best_x,
                    threshold,
                    desired_pos.x,
                    cx - size_x * 0.5,
                    target.priority,
                    SnapSource::TargetCenter {
                        target_id: target.id,
                        kind: target.kind,
                        target_coord: cx,
                    },
                    config.priority_over_distance,
                    tie_eps,
                );
                consider_axis_candidate(
                    &mut best_y,
                    threshold,
                    desired_pos.y,
                    cy - size_y * 0.5,
                    target.priority,
                    SnapSource::TargetCenter {
                        target_id: target.id,
                        kind: target.kind,
                        target_coord: cy,
                    },
                    config.priority_over_distance,
                    tie_eps,
                );
            }
        }
    }

    let mut x_res = match best_x {
        Some(c) => SnapAxisResult {
            snapped_pos: c.snapped_pos,
            delta: c.snapped_pos - desired_pos.x,
            snapped: true,
            source: c.source,
        },
        None => SnapAxisResult::unchanged(desired_pos.x),
    };
    let mut y_res = match best_y {
        Some(c) => SnapAxisResult {
            snapped_pos: c.snapped_pos,
            delta: c.snapped_pos - desired_pos.y,
            snapped: true,
            source: c.source,
        },
        None => SnapAxisResult::unchanged(desired_pos.y),
    };

    // Grid snapping (either fallback or always-override when grid_fallback_only is false).
    if config.snap_to_grid {
        if !config.grid_fallback_only || !x_res.snapped {
            if let Some(gx) = snap_axis_to_grid(
                desired_pos.x,
                config.grid_size.x,
                config.grid_offset.x,
                config.grid_threshold,
            ) {
                x_res = gx;
            }
        }
        if !config.grid_fallback_only || !y_res.snapped {
            if let Some(gy) = snap_axis_to_grid(
                desired_pos.y,
                config.grid_size.y,
                config.grid_offset.y,
                config.grid_threshold,
            ) {
                y_res = gy;
            }
        }
    }

    if config.round_result {
        x_res.snapped_pos = x_res.snapped_pos.round();
        x_res.delta = x_res.snapped_pos - desired_pos.x;
        y_res.snapped_pos = y_res.snapped_pos.round();
        y_res.delta = y_res.snapped_pos - desired_pos.y;
    }

    SnapResult {
        pos: Vec2::new(x_res.snapped_pos, y_res.snapped_pos),
        x: x_res,
        y: y_res,
    }
}

/// Snaps ONLY the moving edge(s) of `rect` while dragging `edge`, keeping
/// opposite edges pinned and enforcing `constraints`.
pub fn snap_resize_rect_to_targets(
    rect: Rect,
    edge: ResizeEdge,
    targets: &[SnapTarget],
    config: &WindowSnapConfig,
    constraints: &ResizeConstraints,
) -> (Rect, SnapResult) {
    if !config.enabled || !rect_is_finite(rect) {
        return (rect, SnapResult::unchanged(rect.min));
    }
    let threshold = finite_or(config.threshold, 0.0).max(0.0);
    let tie_eps = finite_or(config.edge_tie_epsilon, 0.0).max(0.0);
    let pad = finite_or(config.snap_padding, 0.0).max(0.0);

    let mut best_x: Option<AxisCandidate> = None;
    let mut best_y: Option<AxisCandidate> = None;

    let moving_x = if edge.moves_west() {
        Some((rect.min.x, false))
    } else if edge.moves_east() {
        Some((rect.max.x, true))
    } else {
        None
    };
    let moving_y = if edge.moves_north() {
        Some((rect.min.y, false))
    } else if edge.moves_south() {
        Some((rect.max.y, true))
    } else {
        None
    };

    if config.snap_to_edges && threshold > 0.0 {
        for target in targets {
            if !rect_is_finite(target.rect) {
                continue;
            }
            let margin = finite_or(target.margin, 0.0).max(0.0);
            let is_vp = matches!(
                target.kind,
                SnapTargetKind::ViewportWorkArea | SnapTargetKind::ViewportFull
            );

            if let Some((coord_x, is_max)) = moving_x {
                if target.kind == SnapTargetKind::GuideLine {
                    if target.is_vertical_guide() && target.snap_interior {
                        let gx = target.rect.min.x;
                        consider_axis_candidate(
                            &mut best_x,
                            threshold,
                            coord_x,
                            gx,
                            target.priority,
                            SnapSource::TargetEdge {
                                target_id: target.id,
                                kind: target.kind,
                                moving_edge_max: is_max,
                                target_coord: gx,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                    }
                } else {
                    if target.snap_interior {
                        let edge_coord = if is_max {
                            if is_vp {
                                target.rect.max.x - pad
                            } else {
                                target.rect.max.x
                            }
                        } else if is_vp {
                            target.rect.min.x + pad
                        } else {
                            target.rect.min.x
                        };
                        consider_axis_candidate(
                            &mut best_x,
                            threshold,
                            coord_x,
                            edge_coord,
                            target.priority,
                            SnapSource::TargetEdge {
                                target_id: target.id,
                                kind: target.kind,
                                moving_edge_max: is_max,
                                target_coord: edge_coord,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                    }
                    if target.snap_exterior {
                        let ext_coord = if is_max {
                            target.rect.min.x - margin
                        } else {
                            target.rect.max.x + margin
                        };
                        consider_axis_candidate(
                            &mut best_x,
                            threshold,
                            coord_x,
                            ext_coord,
                            target.priority,
                            SnapSource::TargetEdge {
                                target_id: target.id,
                                kind: target.kind,
                                moving_edge_max: is_max,
                                target_coord: ext_coord,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                    }
                }
            }

            if let Some((coord_y, is_max)) = moving_y {
                if target.kind == SnapTargetKind::GuideLine {
                    if target.is_horizontal_guide() && target.snap_interior {
                        let gy = target.rect.min.y;
                        consider_axis_candidate(
                            &mut best_y,
                            threshold,
                            coord_y,
                            gy,
                            target.priority,
                            SnapSource::TargetEdge {
                                target_id: target.id,
                                kind: target.kind,
                                moving_edge_max: is_max,
                                target_coord: gy,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                    }
                } else {
                    if target.snap_interior {
                        let edge_coord = if is_max {
                            if is_vp {
                                target.rect.max.y - pad
                            } else {
                                target.rect.max.y
                            }
                        } else if is_vp {
                            target.rect.min.y + pad
                        } else {
                            target.rect.min.y
                        };
                        consider_axis_candidate(
                            &mut best_y,
                            threshold,
                            coord_y,
                            edge_coord,
                            target.priority,
                            SnapSource::TargetEdge {
                                target_id: target.id,
                                kind: target.kind,
                                moving_edge_max: is_max,
                                target_coord: edge_coord,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                    }
                    if target.snap_exterior {
                        let ext_coord = if is_max {
                            target.rect.min.y - margin
                        } else {
                            target.rect.max.y + margin
                        };
                        consider_axis_candidate(
                            &mut best_y,
                            threshold,
                            coord_y,
                            ext_coord,
                            target.priority,
                            SnapSource::TargetEdge {
                                target_id: target.id,
                                kind: target.kind,
                                moving_edge_max: is_max,
                                target_coord: ext_coord,
                            },
                            config.priority_over_distance,
                            tie_eps,
                        );
                    }
                }
            }
        }
    }

    let mut dx = 0.0;
    let mut x_res = match (moving_x, best_x) {
        (Some((coord_x, _)), Some(c)) => {
            dx = c.snapped_pos - coord_x;
            SnapAxisResult {
                snapped_pos: c.snapped_pos,
                delta: dx,
                snapped: true,
                source: c.source,
            }
        }
        (Some((coord_x, _)), None) => {
            if config.snap_to_grid {
                if let Some(gx) = snap_axis_to_grid(
                    coord_x,
                    config.grid_size.x,
                    config.grid_offset.x,
                    config.grid_threshold,
                ) {
                    dx = gx.delta;
                    gx
                } else {
                    SnapAxisResult::unchanged(coord_x)
                }
            } else {
                SnapAxisResult::unchanged(coord_x)
            }
        }
        _ => SnapAxisResult::unchanged(rect.min.x),
    };

    let mut dy = 0.0;
    let mut y_res = match (moving_y, best_y) {
        (Some((coord_y, _)), Some(c)) => {
            dy = c.snapped_pos - coord_y;
            SnapAxisResult {
                snapped_pos: c.snapped_pos,
                delta: dy,
                snapped: true,
                source: c.source,
            }
        }
        (Some((coord_y, _)), None) => {
            if config.snap_to_grid {
                if let Some(gy) = snap_axis_to_grid(
                    coord_y,
                    config.grid_size.y,
                    config.grid_offset.y,
                    config.grid_threshold,
                ) {
                    dy = gy.delta;
                    gy
                } else {
                    SnapAxisResult::unchanged(coord_y)
                }
            } else {
                SnapAxisResult::unchanged(coord_y)
            }
        }
        _ => SnapAxisResult::unchanged(rect.min.y),
    };

    let next_rect = if dx != 0.0 || dy != 0.0 {
        resize_rect_with_constraints(rect, edge, Vec2::new(dx, dy), constraints)
    } else {
        rect
    };

    // Keep snap result aligned with actual clamped movement.
    if next_rect == rect {
        x_res.snapped = false;
        x_res.delta = 0.0;
        x_res.source = SnapSource::None;
        y_res.snapped = false;
        y_res.delta = 0.0;
        y_res.source = SnapSource::None;
    }

    let snap_result = SnapResult {
        pos: next_rect.min,
        x: x_res,
        y: y_res,
    };
    (next_rect, snap_result)
}

/// Clamps a window top-left position so at least `min_visible` pixels of the
/// window remain reachable inside `viewport_rect`, matching Dear ImGui's
/// `ClampWindowPos`.
#[inline]
pub fn clamp_window_pos_keep_visible(
    pos: Vec2,
    size: Vec2,
    viewport_rect: Rect,
    min_visible: Vec2,
) -> Vec2 {
    if !vec2_is_finite(pos) || !vec2_is_finite(size) || !rect_is_finite(viewport_rect) {
        return pos;
    }
    let vis_x = finite_or(min_visible.x, 0.0).max(0.0).min(size.x.max(0.0));
    let vis_y = finite_or(min_visible.y, 0.0).max(0.0).min(size.y.max(0.0));
    let min_x = viewport_rect.min.x + vis_x - size.x.max(0.0);
    let max_x = viewport_rect.max.x - vis_x;
    let min_y = viewport_rect.min.y;
    let max_y = viewport_rect.max.y - vis_y;
    let x = if min_x <= max_x {
        pos.x.clamp(min_x, max_x)
    } else {
        viewport_rect.min.x
    };
    let y = if min_y <= max_y {
        pos.y.clamp(min_y, max_y)
    } else {
        viewport_rect.min.y
    };
    Vec2::new(x, y)
}

/// Computes the draggable title-bar move rectangle excluding right-side chrome
/// buttons (close, collapse, maximize).
#[inline]
pub fn compute_title_bar_move_rect(
    window_rect: Rect,
    title_bar_height: f32,
    reserved_right_width: f32,
) -> Rect {
    if !rect_is_finite(window_rect) || window_rect.is_inverted() {
        return Rect::ZERO;
    }
    let h = finite_or(title_bar_height, 0.0).max(0.0).min(window_rect.height());
    let right_pad = finite_or(reserved_right_width, 0.0).max(0.0);
    let max_x = (window_rect.max.x - right_pad).max(window_rect.min.x);
    Rect::from_coords(window_rect.min.x, window_rect.min.y, max_x, window_rect.min.y + h)
}

// ---------------------------------------------------------------------------
// Interactive Move / Resize State Machine
// ---------------------------------------------------------------------------

/// Active interaction state of [`WindowMoveResizeState`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MoveResizeMode {
    /// No move or resize interaction is active or hovered.
    #[default]
    Idle = 0,
    /// Mouse is hovering a resize border or corner handle.
    HoveringEdge,
    /// Actively resizing via a border or corner handle.
    Resizing,
    /// Actively dragging the window position via its title bar / body.
    Moving,
}

/// Per-frame input snapshot fed to [`WindowMoveResizeState::update`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MoveResizeFrameInput {
    /// Current window rectangle before this frame's interaction step.
    pub window_rect: Rect,
    /// Optional draggable title-bar rect (when `None`, moving cannot start
    /// automatically from this input).
    pub title_bar_rect: Option<Rect>,
    /// Current pointer position in screen/viewport coordinates.
    pub mouse_pos: Vec2,
    /// `true` on the frame the primary mouse button transitioned down.
    pub mouse_pressed: bool,
    /// `true` while the primary mouse button is held down.
    pub mouse_down: bool,
    /// `true` on the frame the Cancel/Escape key was pressed.
    pub escape_pressed: bool,
    /// `true` when the snap-bypass modifier key (e.g. Alt) is held.
    pub snap_bypass_held: bool,
    /// Frame delta time in seconds (for resize hover feedback delay).
    pub delta_time: f32,
    /// Allow initiating a resize drag this frame.
    pub can_resize: bool,
    /// Allow initiating a move drag this frame.
    pub can_move: bool,
    /// Optional viewport rect used to keep the window reachable when moving.
    pub keep_visible_viewport: Option<Rect>,
    /// Minimum visible grab area kept inside `keep_visible_viewport`.
    pub keep_visible_padding: Vec2,
}

impl Default for MoveResizeFrameInput {
    #[inline]
    fn default() -> Self {
        Self {
            window_rect: Rect::ZERO,
            title_bar_rect: None,
            mouse_pos: Vec2::ZERO,
            mouse_pressed: false,
            mouse_down: false,
            escape_pressed: false,
            snap_bypass_held: false,
            delta_time: 1.0 / 60.0,
            can_resize: true,
            can_move: true,
            keep_visible_viewport: None,
            keep_visible_padding: Vec2::new(32.0, 24.0),
        }
    }
}

/// Output returned by [`WindowMoveResizeState::update`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MoveResizeFrameOutput {
    /// Resulting window rectangle for this frame.
    pub rect: Rect,
    /// Current interaction mode.
    pub mode: MoveResizeMode,
    /// Recommended mouse cursor icon.
    pub cursor: MouseCursor,
    /// Hovered or actively dragged resize edge, if any.
    pub active_edge: Option<ResizeEdge>,
    /// Snap outcome produced during this frame.
    pub snap: SnapResult,
    /// `true` on the frame a move or resize drag began.
    pub started: bool,
    /// `true` on the frame a move or resize drag ended normally.
    pub ended: bool,
    /// `true` on the frame a drag was cancelled (e.g., via Escape).
    pub cancelled: bool,
    /// `true` if `rect` differs from `input.window_rect`.
    pub changed: bool,
    /// Normalized `[0.0, 1.0]` highlight opacity for border hover feedback.
    pub border_highlight_alpha: f32,
}

/// Self-contained per-window interactive move/resize state machine.
///
/// Requires zero global state and zero interior mutability.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WindowMoveResizeState {
    /// Window identifier owning this controller.
    pub window_id: Id,
    /// Current interaction mode.
    pub mode: MoveResizeMode,
    /// Edge currently hovered or being resized.
    pub active_edge: Option<ResizeEdge>,
    /// Rectangle captured when the current drag began (restored on Escape).
    pub drag_start_rect: Rect,
    /// Pointer coordinate captured when the current drag began.
    pub drag_start_mouse: Vec2,
    /// Pointer offset from `window_rect.min` captured when a move drag began.
    pub grab_offset: Vec2,
    /// Latest window rectangle produced by the controller.
    pub active_rect: Rect,
    /// Hover delay timer for resize border visual feedback.
    pub hover_feedback: ResizeHoverFeedback,
    /// Most recent snap result from moving or resizing.
    pub last_snap: SnapResult,
    /// Hover delay (seconds) before showing border highlights.
    pub feedback_delay: f32,
    /// Fade-in duration (seconds) after `feedback_delay` elapses.
    pub feedback_fade: f32,
}

impl Default for WindowMoveResizeState {
    #[inline]
    fn default() -> Self {
        Self::new(Id::INVALID)
    }
}

impl WindowMoveResizeState {
    /// Creates a new idle move/resize controller for `window_id`.
    #[inline]
    pub const fn new(window_id: Id) -> Self {
        Self {
            window_id,
            mode: MoveResizeMode::Idle,
            active_edge: None,
            drag_start_rect: Rect::ZERO,
            drag_start_mouse: Vec2::ZERO,
            grab_offset: Vec2::ZERO,
            active_rect: Rect::ZERO,
            hover_feedback: ResizeHoverFeedback::new(),
            last_snap: SnapResult {
                pos: Vec2::ZERO,
                x: SnapAxisResult {
                    snapped_pos: 0.0,
                    delta: 0.0,
                    snapped: false,
                    source: SnapSource::None,
                },
                y: SnapAxisResult {
                    snapped_pos: 0.0,
                    delta: 0.0,
                    snapped: false,
                    source: SnapSource::None,
                },
            },
            feedback_delay: WINDOWS_RESIZE_FROM_EDGES_FEEDBACK_TIMER,
            feedback_fade: DEFAULT_RESIZE_FEEDBACK_FADE,
        }
    }

    /// Returns `true` when actively moving or resizing.
    #[inline]
    pub const fn is_dragging(&self) -> bool {
        matches!(self.mode, MoveResizeMode::Resizing | MoveResizeMode::Moving)
    }

    /// Programmatically starts a resize drag on `edge`.
    pub fn begin_resize(&mut self, window_rect: Rect, edge: ResizeEdge, mouse_pos: Vec2) {
        self.mode = MoveResizeMode::Resizing;
        self.active_edge = Some(edge);
        self.drag_start_rect = window_rect;
        self.active_rect = window_rect;
        self.drag_start_mouse = mouse_pos;
        self.grab_offset = mouse_pos - window_rect.min;
        self.last_snap = SnapResult::unchanged(window_rect.min);
    }

    /// Programmatically starts a window move drag.
    pub fn begin_move(&mut self, window_rect: Rect, mouse_pos: Vec2) {
        self.mode = MoveResizeMode::Moving;
        self.active_edge = None;
        self.drag_start_rect = window_rect;
        self.active_rect = window_rect;
        self.drag_start_mouse = mouse_pos;
        self.grab_offset = mouse_pos - window_rect.min;
        self.last_snap = SnapResult::unchanged(window_rect.min);
    }

    /// Cancels an active drag and returns the original `drag_start_rect` if a
    /// drag was in progress.
    pub fn cancel(&mut self) -> Option<Rect> {
        if self.is_dragging() {
            let restored = self.drag_start_rect;
            self.mode = MoveResizeMode::Idle;
            self.active_edge = None;
            self.active_rect = restored;
            self.hover_feedback.reset();
            self.last_snap = SnapResult::unchanged(restored.min);
            Some(restored)
        } else {
            None
        }
    }

    /// Resets the controller to [`MoveResizeMode::Idle`].
    pub fn reset(&mut self) {
        self.mode = MoveResizeMode::Idle;
        self.active_edge = None;
        self.hover_feedback.reset();
        self.last_snap = SnapResult::unchanged(self.active_rect.min);
    }

    /// Advances the move/resize state machine by one frame.
    pub fn update(
        &mut self,
        input: &MoveResizeFrameInput,
        targets: &[SnapTarget],
        hit_config: &ResizeHitConfig,
        constraints: &ResizeConstraints,
        snap_config: &WindowSnapConfig,
    ) -> MoveResizeFrameOutput {
        let mut started = false;
        let mut ended = false;
        let mut cancelled = false;
        let mut rect = input.window_rect;
        let mut snap = SnapResult::unchanged(rect.min);
        let bypass_snap = snap_config.bypass_when_modifier_held && input.snap_bypass_held;

        match self.mode {
            MoveResizeMode::Resizing => {
                if input.escape_pressed {
                    if let Some(restored) = self.cancel() {
                        rect = restored;
                        cancelled = true;
                    }
                } else if let Some(edge) = self.active_edge {
                    let raw = resize_rect_from_mouse(
                        self.drag_start_rect,
                        edge,
                        self.drag_start_mouse,
                        input.mouse_pos,
                        constraints,
                    );
                    if !bypass_snap && snap_config.enabled {
                        let (snapped_rect, snap_res) =
                            snap_resize_rect_to_targets(raw, edge, targets, snap_config, constraints);
                        rect = snapped_rect;
                        snap = snap_res;
                    } else {
                        rect = raw;
                        snap = SnapResult::unchanged(rect.min);
                    }
                    self.active_rect = rect;
                    self.last_snap = snap;
                    if !input.mouse_down {
                        self.mode = MoveResizeMode::Idle;
                        self.active_edge = None;
                        self.hover_feedback.reset();
                        ended = true;
                    }
                } else {
                    self.mode = MoveResizeMode::Idle;
                }
            }
            MoveResizeMode::Moving => {
                if input.escape_pressed {
                    if let Some(restored) = self.cancel() {
                        rect = restored;
                        cancelled = true;
                    }
                } else {
                    let size = self.drag_start_rect.size();
                    let desired_pos = input.mouse_pos - self.grab_offset;
                    let mut next_pos = if !bypass_snap && snap_config.enabled {
                        snap = snap_window_pos_to_targets(desired_pos, size, targets, snap_config);
                        snap.pos
                    } else {
                        snap = SnapResult::unchanged(desired_pos);
                        desired_pos
                    };
                    if let Some(vp) = input.keep_visible_viewport {
                        next_pos = clamp_window_pos_keep_visible(
                            next_pos,
                            size,
                            vp,
                            input.keep_visible_padding,
                        );
                        snap.pos = next_pos;
                    }
                    rect = Rect::from_pos_size(next_pos, size);
                    self.active_rect = rect;
                    self.last_snap = snap;
                    if !input.mouse_down {
                        self.mode = MoveResizeMode::Idle;
                        self.active_edge = None;
                        ended = true;
                    }
                }
            }
            MoveResizeMode::Idle | MoveResizeMode::HoveringEdge => {
                let hovered = if input.can_resize {
                    hit_test_resize_edge(input.window_rect, input.mouse_pos, hit_config)
                } else {
                    None
                };
                self.hover_feedback
                    .update(hovered, input.delta_time, self.feedback_delay);

                if let Some(edge) = hovered {
                    if input.mouse_pressed {
                        self.begin_resize(input.window_rect, edge, input.mouse_pos);
                        started = true;
                    } else {
                        self.mode = MoveResizeMode::HoveringEdge;
                        self.active_edge = Some(edge);
                    }
                } else {
                    self.active_edge = None;
                    let over_title = input
                        .title_bar_rect
                        .is_some_and(|r| r.contains(input.mouse_pos));
                    if input.can_move && over_title && input.mouse_pressed {
                        self.begin_move(input.window_rect, input.mouse_pos);
                        started = true;
                    } else {
                        self.mode = MoveResizeMode::Idle;
                    }
                }
                self.active_rect = rect;
                self.last_snap = snap;
            }
        }

        let cursor = match self.mode {
            MoveResizeMode::Resizing | MoveResizeMode::HoveringEdge => {
                cursor_for_resize_edge(self.active_edge)
            }
            MoveResizeMode::Moving => MouseCursor::ResizeAll,
            MoveResizeMode::Idle => MouseCursor::Arrow,
        };

        let border_highlight_alpha = match self.mode {
            MoveResizeMode::Resizing => 1.0,
            MoveResizeMode::HoveringEdge => {
                self.hover_feedback.alpha(self.feedback_delay, self.feedback_fade)
            }
            MoveResizeMode::Idle | MoveResizeMode::Moving => 0.0,
        };

        MoveResizeFrameOutput {
            rect,
            mode: self.mode,
            cursor,
            active_edge: self.active_edge,
            snap,
            started,
            ended,
            cancelled,
            changed: rect != input.window_rect,
            border_highlight_alpha,
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    fn assert_rect_approx(actual: Rect, expected: Rect) {
        assert!(
            approx_eq(actual.min.x, expected.min.x)
                && approx_eq(actual.min.y, expected.min.y)
                && approx_eq(actual.max.x, expected.max.x)
                && approx_eq(actual.max.y, expected.max.y),
            "rect mismatch:\n  actual:   {actual:?}\n  expected: {expected:?}"
        );
    }

    fn assert_vec2_approx(actual: Vec2, expected: Vec2) {
        assert!(
            approx_eq(actual.x, expected.x) && approx_eq(actual.y, expected.y),
            "vec2 mismatch:\n  actual:   {actual:?}\n  expected: {expected:?}"
        );
    }

    // -- ResizeEdge & cursor mapping ----------------------------------------

    #[test]
    fn resize_edge_index_round_trip_and_labels() {
        for (i, &edge) in ResizeEdge::ALL.iter().enumerate() {
            assert_eq!(edge.index(), i);
            assert_eq!(ResizeEdge::from_index(i), Some(edge));
            assert!(!edge.label().is_empty());
        }
        assert_eq!(ResizeEdge::from_index(RESIZE_EDGE_COUNT), None);
        assert_eq!(ResizeEdge::from_index(99), None);
    }

    #[test]
    fn resize_edge_cursor_mapping_exhaustive() {
        assert_eq!(resize_edge_cursor(ResizeEdge::N), MouseCursor::ResizeNS);
        assert_eq!(resize_edge_cursor(ResizeEdge::S), MouseCursor::ResizeNS);
        assert_eq!(resize_edge_cursor(ResizeEdge::E), MouseCursor::ResizeEW);
        assert_eq!(resize_edge_cursor(ResizeEdge::W), MouseCursor::ResizeEW);
        assert_eq!(resize_edge_cursor(ResizeEdge::NE), MouseCursor::ResizeNESW);
        assert_eq!(resize_edge_cursor(ResizeEdge::SW), MouseCursor::ResizeNESW);
        assert_eq!(resize_edge_cursor(ResizeEdge::NW), MouseCursor::ResizeNWSE);
        assert_eq!(resize_edge_cursor(ResizeEdge::SE), MouseCursor::ResizeNWSE);

        assert_eq!(cursor_for_resize_edge(None), MouseCursor::Arrow);
        assert_eq!(
            cursor_for_resize_edge(Some(ResizeEdge::NW)),
            MouseCursor::ResizeNWSE
        );
        assert_eq!(cursor_for_move(true), MouseCursor::ResizeAll);
        assert_eq!(cursor_for_move(false), MouseCursor::Arrow);
        for &edge in &ResizeEdge::ALL {
            assert_eq!(edge.cursor(), resize_edge_cursor(edge));
        }
    }

    #[test]
    fn resize_edge_symmetries_and_axes() {
        for &edge in &ResizeEdge::ALL {
            assert_eq!(edge.opposite().opposite(), edge);
            assert_eq!(edge.flip_x().flip_x(), edge);
            assert_eq!(edge.flip_y().flip_y(), edge);
            assert_eq!(edge.flip_x().flip_y(), edge.opposite());
            let (dx, dy) = edge.to_axes();
            assert_eq!(ResizeEdge::from_axes(dx, dy), Some(edge));
            assert!(edge.is_cardinal() ^ edge.is_corner());
            let n = edge.unit_normal();
            assert!(approx_eq(n.length(), 1.0));
        }
        assert_eq!(ResizeEdge::from_axes(0, 0), None);
        assert_eq!(ResizeEdge::from_axes(-5, 3), Some(ResizeEdge::SW));

        let r = Rect::from_coords(10.0, 20.0, 110.0, 70.0);
        assert_eq!(ResizeEdge::SE.anchor_point(r), Vec2::new(10.0, 20.0));
        assert_eq!(ResizeEdge::NW.anchor_point(r), Vec2::new(110.0, 70.0));
        assert_eq!(ResizeEdge::NE.anchor_point(r), Vec2::new(10.0, 70.0));
        assert_eq!(ResizeEdge::SW.anchor_point(r), Vec2::new(110.0, 20.0));
        assert_eq!(ResizeEdge::N.anchor_point(r), Vec2::new(60.0, 70.0));
        assert_eq!(ResizeEdge::S.anchor_point(r), Vec2::new(60.0, 20.0));
        assert_eq!(ResizeEdge::E.anchor_point(r), Vec2::new(10.0, 45.0));
        assert_eq!(ResizeEdge::W.anchor_point(r), Vec2::new(110.0, 45.0));
    }

    #[test]
    fn resize_edge_imgui_border_and_grip_indices() {
        assert_eq!(ResizeEdge::from_imgui_border_index(0), Some(ResizeEdge::W));
        assert_eq!(ResizeEdge::from_imgui_border_index(1), Some(ResizeEdge::E));
        assert_eq!(ResizeEdge::from_imgui_border_index(2), Some(ResizeEdge::N));
        assert_eq!(ResizeEdge::from_imgui_border_index(3), Some(ResizeEdge::S));
        assert_eq!(ResizeEdge::from_imgui_border_index(4), None);

        for i in 0..4 {
            let e = ResizeEdge::from_imgui_border_index(i).unwrap();
            assert_eq!(e.to_imgui_border_index(), Some(i));
            assert_eq!(e.to_imgui_grip_index(), None);
        }

        assert_eq!(ResizeEdge::from_imgui_grip_index(0), Some(ResizeEdge::SE));
        assert_eq!(ResizeEdge::from_imgui_grip_index(1), Some(ResizeEdge::SW));
        assert_eq!(ResizeEdge::from_imgui_grip_index(2), Some(ResizeEdge::NW));
        assert_eq!(ResizeEdge::from_imgui_grip_index(3), Some(ResizeEdge::NE));
        assert_eq!(ResizeEdge::from_imgui_grip_index(4), None);

        for i in 0..4 {
            let e = ResizeEdge::from_imgui_grip_index(i).unwrap();
            assert_eq!(e.to_imgui_grip_index(), Some(i));
            assert_eq!(e.to_imgui_border_index(), None);
        }
    }

    #[test]
    fn resize_edge_mask_operations() {
        assert!(ResizeEdgeMask::NONE.is_empty());
        assert_eq!(ResizeEdgeMask::ALL.count(), 8);
        assert_eq!(ResizeEdgeMask::CARDINALS.count(), 4);
        assert_eq!(ResizeEdgeMask::CORNERS.count(), 4);
        assert_eq!(
            ResizeEdgeMask::CARDINALS.union(ResizeEdgeMask::CORNERS),
            ResizeEdgeMask::ALL
        );
        assert!(
            ResizeEdgeMask::CARDINALS
                .intersection(ResizeEdgeMask::CORNERS)
                .is_empty()
        );

        let mut m = ResizeEdgeMask::BOTTOM_RIGHT_ONLY;
        assert!(m.contains(ResizeEdge::SE));
        assert!(!m.contains(ResizeEdge::NW));
        m.set(ResizeEdge::N, true);
        assert!(m.contains(ResizeEdge::N));
        m.set(ResizeEdge::SE, false);
        assert_eq!(m, ResizeEdgeMask::from_edge(ResizeEdge::N));
        assert_eq!(m.with(ResizeEdge::E).without(ResizeEdge::N).0, ResizeEdgeMask::from_edge(ResizeEdge::E).0);
    }

    // -- Hit geometry & hit testing -----------------------------------------

    #[test]
    fn compute_resize_hit_rect_all_eight_edges() {
        let win = Rect::from_coords(100.0, 100.0, 300.0, 260.0);
        let cfg = ResizeHitConfig {
            corner_hit_size: 20.0,
            border_hit_padding_inner: 4.0,
            border_hit_padding_outer: 6.0,
            ..ResizeHitConfig::default()
        };

        assert_eq!(
            compute_resize_hit_rect(win, ResizeEdge::N, &cfg),
            Rect::from_coords(120.0, 94.0, 280.0, 104.0)
        );
        assert_eq!(
            compute_resize_hit_rect(win, ResizeEdge::S, &cfg),
            Rect::from_coords(120.0, 256.0, 280.0, 266.0)
        );
        assert_eq!(
            compute_resize_hit_rect(win, ResizeEdge::W, &cfg),
            Rect::from_coords(94.0, 120.0, 104.0, 240.0)
        );
        assert_eq!(
            compute_resize_hit_rect(win, ResizeEdge::E, &cfg),
            Rect::from_coords(296.0, 120.0, 306.0, 240.0)
        );
        assert_eq!(
            compute_resize_hit_rect(win, ResizeEdge::NW, &cfg),
            Rect::from_coords(94.0, 94.0, 120.0, 120.0)
        );
        assert_eq!(
            compute_resize_hit_rect(win, ResizeEdge::NE, &cfg),
            Rect::from_coords(280.0, 94.0, 306.0, 120.0)
        );
        assert_eq!(
            compute_resize_hit_rect(win, ResizeEdge::SW, &cfg),
            Rect::from_coords(94.0, 240.0, 120.0, 266.0)
        );
        assert_eq!(
            compute_resize_hit_rect(win, ResizeEdge::SE, &cfg),
            Rect::from_coords(280.0, 240.0, 306.0, 266.0)
        );
    }

    #[test]
    fn compute_resize_hit_rect_tiny_window_never_inverts() {
        let tiny = Rect::from_coords(10.0, 20.0, 18.0, 26.0);
        let cfg = ResizeHitConfig {
            corner_hit_size: 40.0,
            border_hit_padding_inner: 8.0,
            border_hit_padding_outer: 4.0,
            ..ResizeHitConfig::default()
        };
        for &edge in &ResizeEdge::ALL {
            let r = compute_resize_hit_rect(tiny, edge, &cfg);
            assert!(!r.is_inverted(), "inverted hit rect for {edge:?}: {r:?}");
        }
        let inverted = Rect::from_coords(50.0, 50.0, 10.0, 10.0);
        assert_eq!(compute_resize_hit_rect(inverted, ResizeEdge::SE, &cfg), Rect::ZERO);
    }

    #[test]
    fn compute_resize_hit_rect_full_span_when_corners_disabled() {
        let win = Rect::from_coords(0.0, 0.0, 200.0, 100.0);
        let cfg = ResizeHitConfig {
            enable_corners: false,
            border_hit_padding_inner: 3.0,
            border_hit_padding_outer: 3.0,
            ..ResizeHitConfig::default()
        };
        assert_eq!(
            compute_resize_hit_rect(win, ResizeEdge::N, &cfg),
            Rect::from_coords(0.0, -3.0, 200.0, 3.0)
        );
        assert_eq!(
            compute_resize_hit_rect(win, ResizeEdge::E, &cfg),
            Rect::from_coords(197.0, 0.0, 203.0, 100.0)
        );
    }

    #[test]
    fn compute_imgui_border_rect_matches_formula() {
        let win = Rect::from_coords(10.0, 20.0, 110.0, 120.0);
        assert_eq!(
            compute_imgui_border_rect(win, 0, 8.0, 4.0),
            Rect::from_coords(6.0, 28.0, 14.0, 112.0)
        );
        assert_eq!(
            compute_imgui_border_rect(win, 1, 8.0, 4.0),
            Rect::from_coords(106.0, 28.0, 114.0, 112.0)
        );
        assert_eq!(
            compute_imgui_border_rect(win, 2, 8.0, 4.0),
            Rect::from_coords(18.0, 16.0, 102.0, 24.0)
        );
        assert_eq!(
            compute_imgui_border_rect(win, 3, 8.0, 4.0),
            Rect::from_coords(18.0, 116.0, 102.0, 124.0)
        );
        assert_eq!(compute_imgui_border_rect(win, 4, 8.0, 4.0), Rect::ZERO);
    }

    #[test]
    fn corner_grip_triangle_hit_test() {
        let win = Rect::from_coords(0.0, 0.0, 100.0, 100.0);
        // SE grip leg 20
        assert!(point_in_corner_grip_triangle(Vec2::new(99.0, 99.0), win, ResizeEdge::SE, 20.0));
        assert!(point_in_corner_grip_triangle(Vec2::new(90.0, 90.0), win, ResizeEdge::SE, 20.0));
        assert!(!point_in_corner_grip_triangle(Vec2::new(81.0, 81.0), win, ResizeEdge::SE, 20.0));
        // NW grip leg 20
        assert!(point_in_corner_grip_triangle(Vec2::new(2.0, 2.0), win, ResizeEdge::NW, 20.0));
        assert!(!point_in_corner_grip_triangle(Vec2::new(15.0, 15.0), win, ResizeEdge::NW, 20.0));
        // Cardinal edges never match grip triangle
        assert!(!point_in_corner_grip_triangle(Vec2::new(50.0, 0.0), win, ResizeEdge::N, 20.0));
        // NE and SW grips
        assert!(point_in_corner_grip_triangle(Vec2::new(98.0, 2.0), win, ResizeEdge::NE, 20.0));
        assert!(point_in_corner_grip_triangle(Vec2::new(2.0, 98.0), win, ResizeEdge::SW, 20.0));
    }

    #[test]
    fn hit_test_resize_edge_all_zones_and_filters() {
        let win = Rect::from_coords(100.0, 100.0, 300.0, 260.0);
        let cfg = ResizeHitConfig {
            corner_hit_size: 16.0,
            border_hit_padding_inner: 4.0,
            border_hit_padding_outer: 4.0,
            grip_size: 14.0,
            ..ResizeHitConfig::default()
        };

        // Interior center misses.
        assert_eq!(hit_test_resize_edge(win, Vec2::new(200.0, 180.0), &cfg), None);
        // Far exterior misses.
        assert_eq!(hit_test_resize_edge(win, Vec2::new(50.0, 50.0), &cfg), None);
        // Cardinal edges.
        assert_eq!(hit_test_resize_edge(win, Vec2::new(200.0, 100.0), &cfg), Some(ResizeEdge::N));
        assert_eq!(hit_test_resize_edge(win, Vec2::new(200.0, 260.0), &cfg), Some(ResizeEdge::S));
        assert_eq!(hit_test_resize_edge(win, Vec2::new(100.0, 180.0), &cfg), Some(ResizeEdge::W));
        assert_eq!(hit_test_resize_edge(win, Vec2::new(300.0, 180.0), &cfg), Some(ResizeEdge::E));
        // Corners.
        assert_eq!(hit_test_resize_edge(win, Vec2::new(100.0, 100.0), &cfg), Some(ResizeEdge::NW));
        assert_eq!(hit_test_resize_edge(win, Vec2::new(300.0, 100.0), &cfg), Some(ResizeEdge::NE));
        assert_eq!(hit_test_resize_edge(win, Vec2::new(100.0, 260.0), &cfg), Some(ResizeEdge::SW));
        assert_eq!(hit_test_resize_edge(win, Vec2::new(300.0, 260.0), &cfg), Some(ResizeEdge::SE));

        // Non-finite coords rejected.
        assert_eq!(hit_test_resize_edge(win, Vec2::new(f32::NAN, 100.0), &cfg), None);
        assert_eq!(hit_test_resize_edge(win, Vec2::new(100.0, f32::INFINITY), &cfg), None);

        // Disable top border.
        let mut no_top = cfg;
        no_top.include_top_border = false;
        assert_eq!(hit_test_resize_edge(win, Vec2::new(200.0, 100.0), &no_top), None);

        // Bottom-right-only mask.
        let br_only = cfg.with_enabled_edges(ResizeEdgeMask::BOTTOM_RIGHT_ONLY);
        assert_eq!(hit_test_resize_edge(win, Vec2::new(100.0, 100.0), &br_only), None);
        assert_eq!(hit_test_resize_edge(win, Vec2::new(299.0, 259.0), &br_only), Some(ResizeEdge::SE));

        // Distance query.
        let (edge, dist) =
            hit_test_resize_edge_with_distance(win, Vec2::new(200.0, 102.5), &cfg).unwrap();
        assert_eq!(edge, ResizeEdge::N);
        assert!(approx_eq(dist, 2.5));
    }

    #[test]
    fn resize_hover_feedback_delay_and_fade() {
        let mut fb = ResizeHoverFeedback::new();
        assert!(!fb.update(Some(ResizeEdge::E), 0.02, 0.04));
        assert!(approx_eq(fb.alpha(0.04, 0.08), 0.0));
        // Switch edge resets timer.
        assert!(!fb.update(Some(ResizeEdge::W), 0.03, 0.04));
        assert!(!fb.update(Some(ResizeEdge::W), 0.02, 0.04));
        assert!(fb.update(Some(ResizeEdge::W), 0.04, 0.04));
        // timer = 0.06 -> (0.06 - 0.04) / 0.08 = 0.25
        assert!(approx_eq(fb.alpha(0.04, 0.08), 0.25));
        assert!(fb.update(Some(ResizeEdge::W), 0.10, 0.04));
        assert!(approx_eq(fb.alpha(0.04, 0.08), 1.0));
        // Leaving edge clears immediately.
        assert!(!fb.update(None, 0.01, 0.04));
        assert!(approx_eq(fb.alpha(0.04, 0.08), 0.0));
    }

    // -- Constrained resize math --------------------------------------------

    #[test]
    fn resize_rect_all_eight_edges_basic() {
        let r = Rect::from_coords(100.0, 100.0, 300.0, 200.0);
        let c = ResizeConstraints::UNCONSTRAINED;

        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::E, Vec2::new(40.0, 99.0), &c),
            Rect::from_coords(100.0, 100.0, 340.0, 200.0),
        );
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::W, Vec2::new(-30.0, 99.0), &c),
            Rect::from_coords(70.0, 100.0, 300.0, 200.0),
        );
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::S, Vec2::new(99.0, 50.0), &c),
            Rect::from_coords(100.0, 100.0, 300.0, 250.0),
        );
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::N, Vec2::new(99.0, -25.0), &c),
            Rect::from_coords(100.0, 75.0, 300.0, 200.0),
        );
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::SE, Vec2::new(20.0, 30.0), &c),
            Rect::from_coords(100.0, 100.0, 320.0, 230.0),
        );
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::SW, Vec2::new(-20.0, 30.0), &c),
            Rect::from_coords(80.0, 100.0, 300.0, 230.0),
        );
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::NE, Vec2::new(20.0, -30.0), &c),
            Rect::from_coords(100.0, 70.0, 320.0, 200.0),
        );
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::NW, Vec2::new(-20.0, -30.0), &c),
            Rect::from_coords(80.0, 70.0, 300.0, 200.0),
        );
    }

    #[test]
    fn resize_rect_preserves_anchor_under_min_and_max_clamping() {
        let r = Rect::from_coords(100.0, 100.0, 300.0, 200.0);
        let c = ResizeConstraints::new(Vec2::new(80.0, 60.0), Vec2::new(250.0, 180.0));

        // Drag NW far past min_size: bottom-right (300, 200) must stay pinned!
        let min_res = resize_rect_with_constraints_ex(r, ResizeEdge::NW, Vec2::new(500.0, 500.0), &c);
        assert_rect_approx(min_res.rect, Rect::from_coords(220.0, 140.0, 300.0, 200.0));
        assert!(min_res.size_clamped_x);
        assert!(min_res.size_clamped_y);

        // Drag NW far past max_size: bottom-right (300, 200) must stay pinned!
        let max_res =
            resize_rect_with_constraints_ex(r, ResizeEdge::NW, Vec2::new(-500.0, -500.0), &c);
        assert_rect_approx(max_res.rect, Rect::from_coords(50.0, 20.0, 300.0, 200.0));
        assert!(max_res.size_clamped_x);
        assert!(max_res.size_clamped_y);

        // Drag W past min_size: right edge (300) must stay pinned!
        let w_res = resize_rect_with_constraints(r, ResizeEdge::W, Vec2::new(400.0, 0.0), &c);
        assert!(approx_eq(w_res.max.x, 300.0));
        assert!(approx_eq(w_res.width(), 80.0));
    }

    #[test]
    fn resize_rect_aspect_ratio_all_modes() {
        let r = Rect::from_coords(0.0, 0.0, 200.0, 100.0); // 2:1

        // WidthDrivesHeight: desired (300, 250) -> height = 150
        let c_wdh = ResizeConstraints::UNCONSTRAINED
            .with_aspect_ratio(2.0)
            .with_aspect_fit(AspectRatioFit::WidthDrivesHeight);
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::SE, Vec2::new(100.0, 150.0), &c_wdh),
            Rect::from_coords(0.0, 0.0, 300.0, 150.0),
        );

        // HeightDrivesWidth: desired (300, 200) -> width = 400
        let c_hdw = ResizeConstraints::UNCONSTRAINED
            .with_aspect_ratio(2.0)
            .with_aspect_fit(AspectRatioFit::HeightDrivesWidth);
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::SE, Vec2::new(100.0, 100.0), &c_hdw),
            Rect::from_coords(0.0, 0.0, 400.0, 200.0),
        );

        // Contain: desired (300, 200) -> min(200, 150) = 150 -> (300, 150)
        let c_in = ResizeConstraints::UNCONSTRAINED
            .with_aspect_ratio(2.0)
            .with_aspect_fit(AspectRatioFit::Contain);
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::SE, Vec2::new(100.0, 100.0), &c_in),
            Rect::from_coords(0.0, 0.0, 300.0, 150.0),
        );

        // Cover: desired (300, 200) -> max(200, 150) = 200 -> (400, 200)
        let c_cov = ResizeConstraints::UNCONSTRAINED
            .with_aspect_ratio(2.0)
            .with_aspect_fit(AspectRatioFit::Cover);
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::SE, Vec2::new(100.0, 100.0), &c_cov),
            Rect::from_coords(0.0, 0.0, 400.0, 200.0),
        );

        // DominantAxis: delta (20, 80) -> rel_y=0.8 > rel_x=0.1 -> height drives
        let c_dom = ResizeConstraints::UNCONSTRAINED
            .with_aspect_ratio(2.0)
            .with_aspect_fit(AspectRatioFit::DominantAxis);
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::SE, Vec2::new(20.0, 80.0), &c_dom),
            Rect::from_coords(0.0, 0.0, 360.0, 180.0),
        );

        // Aspect ratio intersected with min/max keeps exact 2:1 ratio.
        let c_bounded = ResizeConstraints::new(Vec2::new(100.0, 100.0), Vec2::new(400.0, 300.0))
            .with_aspect_ratio(2.0);
        let shrunk = resize_rect_with_constraints(r, ResizeEdge::SE, Vec2::new(-180.0, -90.0), &c_bounded);
        assert_rect_approx(shrunk, Rect::from_coords(0.0, 0.0, 200.0, 100.0));
        let grown = resize_rect_with_constraints(r, ResizeEdge::SE, Vec2::new(600.0, 600.0), &c_bounded);
        assert_rect_approx(grown, Rect::from_coords(0.0, 0.0, 400.0, 200.0));
    }

    #[test]
    fn resize_rect_step_snapping_and_viewport_bounds() {
        let r = Rect::from_coords(50.0, 50.0, 250.0, 170.0);
        let c_step = ResizeConstraints::UNCONSTRAINED
            .with_step(Vec2::new(25.0, 20.0))
            .with_step_origin(Vec2::new(0.0, 10.0));
        // desired w=237 -> nearest 25 = 225; desired h=144 -> (134/20).round()*20+10 = 150
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::SE, Vec2::new(37.0, 24.0), &c_step),
            Rect::from_coords(50.0, 50.0, 275.0, 200.0),
        );

        let bounds = Rect::from_coords(20.0, 30.0, 300.0, 220.0);
        let c_bounds = ResizeConstraints::new(Vec2::new(40.0, 40.0), Vec2::new(1000.0, 1000.0))
            .with_bounds(bounds);
        let res = resize_rect_with_constraints_ex(r, ResizeEdge::SE, Vec2::new(200.0, 200.0), &c_bounds);
        assert!(res.bounds_clamped);
        assert_rect_approx(res.rect, Rect::from_coords(50.0, 50.0, 300.0, 220.0));

        let res_nw =
            resize_rect_with_constraints_ex(r, ResizeEdge::NW, Vec2::new(-200.0, -200.0), &c_bounds);
        assert!(res_nw.bounds_clamped);
        assert_rect_approx(res_nw.rect, Rect::from_coords(20.0, 30.0, 250.0, 170.0));
    }

    #[test]
    fn resize_rect_handles_non_finite_delta() {
        let r = Rect::from_coords(10.0, 20.0, 110.0, 120.0);
        let c = ResizeConstraints::default();
        assert_rect_approx(
            resize_rect_with_constraints(r, ResizeEdge::SE, Vec2::new(f32::NAN, f32::INFINITY), &c),
            r,
        );
        let (pos, sz) = compute_resize_from_cursor_delta(
            r.min,
            r.size(),
            ResizeEdge::SE,
            Vec2::new(20.0, 10.0),
            Vec2::new(32.0, 32.0),
            Vec2::new(500.0, 500.0),
        );
        assert_vec2_approx(pos, Vec2::new(10.0, 20.0));
        assert_vec2_approx(sz, Vec2::new(120.0, 110.0));
    }

    // -- Snapping engine ----------------------------------------------------

    #[test]
    fn snap_window_to_viewport_work_area_and_padding() {
        let vp = SnapTarget::viewport_work_area(Id(1), Rect::from_coords(0.0, 0.0, 1280.0, 720.0));
        let cfg = WindowSnapConfig::default()
            .with_threshold(10.0)
            .with_snap_padding(4.0);

        // Near top-left corner -> snaps to (4, 4).
        let res = snap_window_pos_to_targets(
            Vec2::new(9.0, 12.0),
            Vec2::new(200.0, 150.0),
            &[vp],
            &cfg,
        );
        assert!(res.x.snapped && res.y.snapped);
        assert_vec2_approx(res.pos, Vec2::new(4.0, 4.0));

        // Near bottom-right corner -> max aligns to (1276, 716).
        let br = snap_window_pos_to_targets(
            Vec2::new(1070.0, 560.0),
            Vec2::new(200.0, 150.0),
            &[vp],
            &cfg,
        );
        assert_vec2_approx(br.pos, Vec2::new(1076.0, 566.0));
    }

    #[test]
    fn snap_window_to_sibling_exterior_with_margin_and_interior() {
        let sibling = SnapTarget::window_with_margin(
            Id(2),
            Rect::from_coords(100.0, 100.0, 300.0, 250.0),
            6.0,
        );
        let cfg = WindowSnapConfig::default().with_threshold(10.0);

        // Place right of sibling within threshold: x=310 -> snaps to 306; y=104 -> aligns top 100.
        let res = snap_window_pos_to_targets(
            Vec2::new(310.0, 104.0),
            Vec2::new(120.0, 100.0),
            &[sibling],
            &cfg,
        );
        assert!(res.x.snapped && res.y.snapped);
        assert_vec2_approx(res.pos, Vec2::new(306.0, 100.0));

        // Place left of sibling: moving.max (100 - 6 = 94) -> pos.x = 94 - 120 = -26.
        let left = snap_window_pos_to_targets(
            Vec2::new(-20.0, 155.0),
            Vec2::new(120.0, 100.0),
            &[sibling],
            &cfg,
        );
        assert!(left.x.snapped && left.y.snapped);
        assert_vec2_approx(left.pos, Vec2::new(-26.0, 150.0));
    }

    #[test]
    fn snap_window_centers_and_guide_lines() {
        let vp = SnapTarget::viewport_work_area(Id(1), Rect::from_coords(0.0, 0.0, 1000.0, 800.0));
        let vg = SnapTarget::vertical_guide(Id(10), 250.0);
        let hg = SnapTarget::horizontal_guide(Id(11), 400.0);
        let cfg = WindowSnapConfig::default()
            .with_threshold(12.0)
            .with_centers(true);

        // Moving center near viewport center (500, 400).
        let res = snap_window_pos_to_targets(
            Vec2::new(405.0, 345.0),
            Vec2::new(200.0, 100.0),
            &[vp],
            &cfg,
        );
        assert_vec2_approx(res.pos, Vec2::new(400.0, 350.0));

        let (v_line, h_line) = res.guide_lines(Rect::from_coords(0.0, 0.0, 1000.0, 800.0));
        assert_eq!(v_line.unwrap().coord, 500.0);
        assert_eq!(h_line.unwrap().coord, 400.0);

        // Snap left edge to vertical guide (250) and center Y to horizontal guide (400).
        let gres = snap_window_pos_to_targets(
            Vec2::new(255.0, 348.0),
            Vec2::new(100.0, 100.0),
            &[vg, hg],
            &cfg,
        );
        assert_vec2_approx(gres.pos, Vec2::new(250.0, 350.0));
    }

    #[test]
    fn snap_window_priority_tie_breaking() {
        let low = SnapTarget::vertical_guide(Id(1), 100.0).with_priority(0);
        let high = SnapTarget::vertical_guide(Id(2), 100.4).with_priority(50);
        let cfg = WindowSnapConfig::default().with_threshold(10.0);

        // Tie epsilon is 0.5, so high priority wins even though slightly farther.
        let res = snap_window_pos_to_targets(
            Vec2::new(100.0, 0.0),
            Vec2::new(50.0, 50.0),
            &[low, high],
            &cfg,
        );
        assert!(approx_eq(res.pos.x, 100.4));

        // Priority-over-distance mode lets high priority win anywhere within threshold.
        let far_high = SnapTarget::vertical_guide(Id(3), 108.0).with_priority(50);
        let cfg_p = cfg.with_priority_over_distance(true);
        let res_p = snap_window_pos_to_targets(
            Vec2::new(100.0, 0.0),
            Vec2::new(50.0, 50.0),
            &[low, far_high],
            &cfg_p,
        );
        assert!(approx_eq(res_p.pos.x, 108.0));
    }

    #[test]
    fn snap_window_grid_fallback_and_override() {
        let vg = SnapTarget::vertical_guide(Id(1), 103.0);
        let cfg = WindowSnapConfig::default()
            .with_threshold(8.0)
            .with_grid(Vec2::new(16.0, 16.0), Vec2::new(4.0, 0.0));

        // X snaps to guide (103), Y falls back to grid (nearest 16 to 53 is 48).
        let res = snap_window_pos_to_targets(
            Vec2::new(101.0, 53.0),
            Vec2::new(100.0, 100.0),
            &[vg],
            &cfg,
        );
        assert_vec2_approx(res.pos, Vec2::new(103.0, 48.0));
        assert!(matches!(res.y.source, SnapSource::Grid { coord: 48.0 }));

        // With grid_fallback_only=false, grid overrides X (nearest 16*k+4 to 101 is 100).
        let mut override_cfg = cfg;
        override_cfg.grid_fallback_only = false;
        let res_ov = snap_window_pos_to_targets(
            Vec2::new(101.0, 53.0),
            Vec2::new(100.0, 100.0),
            &[vg],
            &override_cfg,
        );
        assert_vec2_approx(res_ov.pos, Vec2::new(100.0, 48.0));

        // Direct grid helper.
        assert_vec2_approx(
            snap_point_to_grid(Vec2::new(33.0, 22.0), Vec2::new(10.0, 0.0), Vec2::new(2.0, 0.0)),
            Vec2::new(32.0, 22.0),
        );

        // Thresholded grid ignores points beyond grid_threshold.
        let thresh_cfg = cfg.with_grid_threshold(2.0);
        let res_th = snap_window_pos_to_targets(
            Vec2::new(10.0, 53.0),
            Vec2::new(50.0, 50.0),
            &[],
            &thresh_cfg,
        );
        assert!(!res_th.x.snapped && !res_th.y.snapped);
        assert_vec2_approx(res_th.pos, Vec2::new(10.0, 53.0));
    }

    #[test]
    fn snap_resize_rect_snaps_only_moving_edge() {
        let guide = SnapTarget::vertical_guide(Id(7), 320.0);
        let cfg = WindowSnapConfig::default().with_threshold(10.0);
        let constraints = ResizeConstraints::default();
        let rect = Rect::from_coords(100.0, 100.0, 314.0, 240.0);

        let (snapped, res) =
            snap_resize_rect_to_targets(rect, ResizeEdge::E, &[guide], &cfg, &constraints);
        assert_rect_approx(snapped, Rect::from_coords(100.0, 100.0, 320.0, 240.0));
        assert!(res.x.snapped && !res.y.snapped);
    }

    #[test]
    fn clamp_window_pos_keep_visible_matches_imgui() {
        let vp = Rect::from_coords(0.0, 0.0, 800.0, 600.0);
        // Far off right & bottom keeps min_visible reachable.
        let clamped = clamp_window_pos_keep_visible(
            Vec2::new(1200.0, 900.0),
            Vec2::new(200.0, 150.0),
            vp,
            Vec2::new(32.0, 24.0),
        );
        assert_vec2_approx(clamped, Vec2::new(768.0, 576.0));
        // Far off left & top clamps left edge so 32 px visible and top >= vp.min.y.
        let clamped_tl = clamp_window_pos_keep_visible(
            Vec2::new(-500.0, -100.0),
            Vec2::new(200.0, 150.0),
            vp,
            Vec2::new(32.0, 24.0),
        );
        assert_vec2_approx(clamped_tl, Vec2::new(-168.0, 0.0));
    }

    // -- Interactive state machine ------------------------------------------

    #[test]
    fn state_machine_resize_snap_and_escape_cancel() {
        let mut state = WindowMoveResizeState::new(Id(42));
        let start = Rect::from_coords(100.0, 100.0, 300.0, 220.0);
        let guide = SnapTarget::vertical_guide(Id(9), 360.0);
        let hit_cfg = ResizeHitConfig::default();
        let constraints = ResizeConstraints::default();
        let snap_cfg = WindowSnapConfig::default().with_threshold(10.0);

        // Hover E edge (delay not yet elapsed).
        let out_hover = state.update(
            &MoveResizeFrameInput {
                window_rect: start,
                mouse_pos: Vec2::new(300.0, 160.0),
                delta_time: 0.02,
                ..MoveResizeFrameInput::default()
            },
            &[guide],
            &hit_cfg,
            &constraints,
            &snap_cfg,
        );
        assert_eq!(out_hover.mode, MoveResizeMode::HoveringEdge);
        assert_eq!(out_hover.cursor, MouseCursor::ResizeEW);
        assert_eq!(out_hover.border_highlight_alpha, 0.0);

        // Press to start resizing.
        let out_start = state.update(
            &MoveResizeFrameInput {
                window_rect: start,
                mouse_pos: Vec2::new(300.0, 160.0),
                mouse_pressed: true,
                mouse_down: true,
                ..MoveResizeFrameInput::default()
            },
            &[guide],
            &hit_cfg,
            &constraints,
            &snap_cfg,
        );
        assert!(out_start.started);
        assert_eq!(out_start.mode, MoveResizeMode::Resizing);
        assert_eq!(out_start.border_highlight_alpha, 1.0);

        // Drag to x=354 -> snaps to guide at 360.
        let out_drag = state.update(
            &MoveResizeFrameInput {
                window_rect: start,
                mouse_pos: Vec2::new(354.0, 160.0),
                mouse_down: true,
                ..MoveResizeFrameInput::default()
            },
            &[guide],
            &hit_cfg,
            &constraints,
            &snap_cfg,
        );
        assert_rect_approx(out_drag.rect, Rect::from_coords(100.0, 100.0, 360.0, 220.0));
        assert!(out_drag.snap.x.snapped);

        // Escape cancels and restores start rect.
        let out_cancel = state.update(
            &MoveResizeFrameInput {
                window_rect: out_drag.rect,
                mouse_pos: Vec2::new(354.0, 160.0),
                mouse_down: true,
                escape_pressed: true,
                ..MoveResizeFrameInput::default()
            },
            &[guide],
            &hit_cfg,
            &constraints,
            &snap_cfg,
        );
        assert!(out_cancel.cancelled);
        assert_eq!(out_cancel.mode, MoveResizeMode::Idle);
        assert_rect_approx(out_cancel.rect, start);
    }

    #[test]
    fn state_machine_move_snap_bypass_and_release() {
        let mut state = WindowMoveResizeState::new(Id(99));
        let start = Rect::from_coords(100.0, 100.0, 300.0, 220.0);
        let title = compute_title_bar_move_rect(start, 24.0, 20.0);
        let vp = SnapTarget::viewport_work_area(Id(1), Rect::from_coords(0.0, 0.0, 800.0, 600.0));
        let hit_cfg = ResizeHitConfig::default();
        let constraints = ResizeConstraints::default();
        let snap_cfg = WindowSnapConfig::default().with_threshold(12.0);

        // Start move inside title bar.
        let out_start = state.update(
            &MoveResizeFrameInput {
                window_rect: start,
                title_bar_rect: Some(title),
                mouse_pos: Vec2::new(150.0, 112.0),
                mouse_pressed: true,
                mouse_down: true,
                ..MoveResizeFrameInput::default()
            },
            &[vp],
            &hit_cfg,
            &constraints,
            &snap_cfg,
        );
        assert!(out_start.started);
        assert_eq!(out_start.mode, MoveResizeMode::Moving);
        assert_eq!(out_start.cursor, MouseCursor::ResizeAll);

        // Drag near left/top (desired pos (8, 6)) -> snaps to (0, 0).
        let out_snap = state.update(
            &MoveResizeFrameInput {
                window_rect: start,
                mouse_pos: Vec2::new(58.0, 18.0),
                mouse_down: true,
                ..MoveResizeFrameInput::default()
            },
            &[vp],
            &hit_cfg,
            &constraints,
            &snap_cfg,
        );
        assert_rect_approx(out_snap.rect, Rect::from_coords(0.0, 0.0, 200.0, 120.0));

        // Hold snap bypass -> stays at raw (8, 6).
        let out_bypass = state.update(
            &MoveResizeFrameInput {
                window_rect: out_snap.rect,
                mouse_pos: Vec2::new(58.0, 18.0),
                mouse_down: true,
                snap_bypass_held: true,
                ..MoveResizeFrameInput::default()
            },
            &[vp],
            &hit_cfg,
            &constraints,
            &snap_cfg,
        );
        assert_rect_approx(out_bypass.rect, Rect::from_coords(8.0, 6.0, 208.0, 126.0));
        assert!(!out_bypass.snap.any_snapped());

        // Release commits and returns to Idle.
        let out_end = state.update(
            &MoveResizeFrameInput {
                window_rect: out_bypass.rect,
                mouse_pos: Vec2::new(58.0, 18.0),
                mouse_down: false,
                ..MoveResizeFrameInput::default()
            },
            &[vp],
            &hit_cfg,
            &constraints,
            &snap_cfg,
        );
        assert!(out_end.ended);
        assert_eq!(out_end.mode, MoveResizeMode::Idle);
    }
}
