// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure safe-Rust 1:1 port of `imstb_truetype.h`'s glyph outline decoder,
//! curve flattener, affine transform, compound glyph composer, edge builder,
//! and scanline edge sorter.
//!
//! # Correspondence with `imstb_truetype.h`
//!
//! | C symbol (`imstb_truetype.h`) | Rust symbol |
//! | --- | --- |
//! | `STBTT_vmove` / `vline` / `vcurve` / `vcubic` | [`VertexType`] |
//! | `stbtt_vertex` | [`OutlineVertex`] |
//! | `stbtt__point` | [`OutlinePoint`] |
//! | `stbtt__edge` | [`Edge`] |
//! | `stbtt__close_shape` | [`close_shape`] |
//! | `stbtt__tesselate_curve` | [`flatten_quadratic_bezier`] |
//! | `stbtt__tesselate_cubic` | [`flatten_cubic_bezier`] |
//! | `stbtt_FlattenCurves` | [`flatten_curves`] / [`flatten_curves_flat`] |
//! | `stbtt_GetGlyphBox` | [`glyph_bounds`] / [`glyph_control_bounds`] |
//! | `stbtt_GetGlyphShapeTT` (simple) | [`decode_simple_glyph`] |
//! | `stbtt_GetGlyphShapeTT` (compound) | [`parse_compound_components`] / [`compose_compound_glyph`] |
//! | `stbtt__sort_edges_ins_sort` | [`sort_edges_ins_sort`] |
//! | `stbtt__sort_edges_quicksort` | [`sort_edges_quicksort`] |
//! | `stbtt__sort_edges` | [`sort_edges`] |
//!
//! # Coordinate & Winding Conventions
//!
//! - TrueType font outlines use integer `i16` coordinates in a **Y-up**
//!   coordinate system (ascenders positive, descenders negative).
//! - Flattened contours preserve font coordinate orientation unless an affine
//!   transform or `invert_y` flag is applied when converting contours to
//!   [`Edge`] segments for a Y-down rasterizer.
//! - Curve flattening uses iterative de Casteljau subdivision with a bounded
//!   stack of size `MAX_FLATTEN_DEPTH + 2`, preventing call-stack overflow on
//!   pathological outlines while emitting vertices in the exact same order as
//!   the recursive C implementation.
//! - [`sort_edges_quicksort`] uses a strict weak ordering on `Edge::y0` (finite
//!   values ordered numerically, `NaN` ordered last) and fixes the classic
//!   off-by-one boundary condition when partitioning equal keys so it produces
//!   a fully sorted slice on its own.

use core::cmp::Ordering;
use core::error::Error;
use core::fmt;

use crate::types::{Rect, Vec2};

// ---------------------------------------------------------------------------
// Constants matching imstb_truetype.h & OpenType glyf specification
// ---------------------------------------------------------------------------

/// Raw vertex tag matching `STBTT_vmove`.
pub const STBTT_VMOVE: u8 = 1;
/// Raw vertex tag matching `STBTT_vline`.
pub const STBTT_VLINE: u8 = 2;
/// Raw vertex tag matching `STBTT_vcurve` (quadratic Bezier).
pub const STBTT_VCURVE: u8 = 3;
/// Raw vertex tag matching `STBTT_vcubic` (cubic Bezier).
pub const STBTT_VCUBIC: u8 = 4;

/// Default pixel-space flatness tolerance for rasterization (`0.35` px).
pub const DEFAULT_FLATNESS: f32 = 0.35;

/// Minimum allowed flatness tolerance when sanitizing zero or negative inputs.
pub const MIN_FLATNESS: f32 = 1e-4;

/// Maximum curve subdivision depth matching `imstb_truetype.h` (`n > 16`).
pub const MAX_FLATTEN_DEPTH: usize = 16;

/// Subarray threshold below which [`sort_edges_quicksort`] switches to
/// [`sort_edges_ins_sort`] (`while (n > 12)` in `imstb_truetype.h`).
pub const EDGE_INSERTION_SORT_THRESHOLD: usize = 12;

/// Default recursion guard for nested compound glyphs.
pub const DEFAULT_MAX_COMPOUND_DEPTH: usize = 16;

// Simple glyph `flags` bits (OpenType `glyf` table, section "Simple Glyph").
/// Point lies on the curve outline.
pub const GLYF_ON_CURVE_POINT: u8 = 0x01;
/// X coordinate delta is encoded as an unsigned byte (`0..=255`).
pub const GLYF_X_SHORT_VECTOR: u8 = 0x02;
/// Y coordinate delta is encoded as an unsigned byte (`0..=255`).
pub const GLYF_Y_SHORT_VECTOR: u8 = 0x04;
/// Next byte gives how many additional times this flag repeats.
pub const GLYF_REPEAT_FLAG: u8 = 0x08;
/// If short: positive X delta; if long: X delta is zero (same as previous).
pub const GLYF_X_IS_SAME_OR_POS_SHORT: u8 = 0x10;
/// If short: positive Y delta; if long: Y delta is zero (same as previous).
pub const GLYF_Y_IS_SAME_OR_POS_SHORT: u8 = 0x20;
/// Contours in the glyph may overlap (OpenType 1.8+).
pub const GLYF_OVERLAP_SIMPLE: u8 = 0x40;

// Compound glyph `flags` bits (OpenType `glyf` table, section "Composite Glyph").
/// Arguments are 16-bit (`i16`/`u16`) instead of 8-bit (`i8`/`u8`).
pub const COMP_ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
/// Arguments are signed X/Y translation offsets rather than point indices.
pub const COMP_ARGS_ARE_XY_VALUES: u16 = 0x0002;
/// Round XY translation values to the nearest pixel grid coordinate.
pub const COMP_ROUND_XY_TO_GRID: u16 = 0x0004;
/// A single F2Dot14 uniform scale factor follows the arguments.
pub const COMP_WE_HAVE_A_SCALE: u16 = 0x0008;
/// At least one more component record follows this one.
pub const COMP_MORE_COMPONENTS: u16 = 0x0020;
/// Separate F2Dot14 X and Y scale factors follow the arguments.
pub const COMP_WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
/// A 2x2 F2Dot14 linear transform matrix follows the arguments.
pub const COMP_WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;
/// TrueType hinting instructions follow the final component record.
pub const COMP_WE_HAVE_INSTRUCTIONS: u16 = 0x0100;
/// Use this component's horizontal metrics for the composite glyph.
pub const COMP_USE_MY_METRICS: u16 = 0x0200;
/// Components overlap.
pub const COMP_OVERLAP_COMPOUND: u16 = 0x0400;
/// Component X/Y offset is scaled by the component transform.
pub const COMP_SCALED_COMPONENT_OFFSET: u16 = 0x0800;
/// Component X/Y offset is NOT scaled by the component transform (default).
pub const COMP_UNSCALED_COMPONENT_OFFSET: u16 = 0x1000;

/// Scale denominator for TrueType signed 2.14 fixed-point numbers (`2^14`).
const F2DOT14_SCALE: f32 = 16384.0;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors produced when decoding simple or compound TrueType glyph outlines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutlineError {
    /// Input byte slice ended before all required fields could be read.
    TruncatedData { needed: usize, available: usize },
    /// Negative or unsupported contour count (e.g. `< -1` in `glyf` header).
    InvalidContourCount { count: i16 },
    /// A contour end-point index decreased or violated ordering.
    InvalidContourEnd {
        contour_index: usize,
        end_point: u16,
        prev_end: Option<u16>,
    },
    /// A point-matching compound glyph referenced an out-of-range vertex index.
    InvalidPointIndex {
        role: &'static str,
        index: usize,
        count: usize,
    },
    /// Compound glyph nesting exceeded `max_depth` (or formed a cycle).
    CompoundDepthExceeded { max_depth: usize },
    /// A referenced component glyph could not be resolved by the caller.
    MissingComponent { glyph_index: u16 },
    /// Cyclic reference detected while decoding nested compound glyphs.
    CompoundCycle { glyph_index: u16 },
    /// Caller supplied an invalid non-finite transform matrix.
    InvalidTransform,
}

impl fmt::Display for OutlineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedData { needed, available } => {
                write!(
                    f,
                    "truncated glyph data: needed {needed} bytes, only {available} available"
                )
            }
            Self::InvalidContourCount { count } => {
                write!(f, "invalid glyph contour count: {count}")
            }
            Self::InvalidContourEnd {
                contour_index,
                end_point,
                prev_end,
            } => {
                write!(
                    f,
                    "invalid contour end at contour {contour_index}: end={end_point}, prev={prev_end:?}"
                )
            }
            Self::InvalidPointIndex { role, index, count } => {
                write!(
                    f,
                    "invalid {role} point index {index} (vertex count is {count})"
                )
            }
            Self::CompoundDepthExceeded { max_depth } => {
                write!(f, "compound glyph nesting exceeded limit of {max_depth}")
            }
            Self::MissingComponent { glyph_index } => {
                write!(f, "missing compound component glyph {glyph_index}")
            }
            Self::CompoundCycle { glyph_index } => {
                write!(f, "cyclic compound glyph reference to glyph {glyph_index}")
            }
            Self::InvalidTransform => {
                write!(f, "affine transform contains non-finite values")
            }
        }
    }
}

impl Error for OutlineError {}

// ---------------------------------------------------------------------------
// VertexType & OutlineVertex (stbtt_vertex)
// ---------------------------------------------------------------------------

/// Outline path command tag matching `STBTT_vmove`..`STBTT_vcubic`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum VertexType {
    /// Start a new contour at `(x, y)` without drawing a segment.
    #[default]
    Move = STBTT_VMOVE,
    /// Straight line segment from the current point to `(x, y)`.
    Line = STBTT_VLINE,
    /// Quadratic Bezier curve with control point `(cx, cy)` and endpoint `(x, y)`.
    Curve = STBTT_VCURVE,
    /// Cubic Bezier curve with control points `(cx, cy)`, `(cx1, cy1)` and endpoint `(x, y)`.
    Cubic = STBTT_VCUBIC,
}

impl VertexType {
    /// Converts a raw `STBTT_v*` discriminant back into a [`VertexType`].
    #[inline]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            STBTT_VMOVE => Some(Self::Move),
            STBTT_VLINE => Some(Self::Line),
            STBTT_VCURVE => Some(Self::Curve),
            STBTT_VCUBIC => Some(Self::Cubic),
            _ => None,
        }
    }

    /// Returns the raw `STBTT_v*` tag byte.
    #[inline]
    pub const fn to_raw(self) -> u8 {
        self as u8
    }

    /// Returns `true` for quadratic or cubic Bezier curve segments.
    #[inline]
    pub const fn is_curve(self) -> bool {
        matches!(self, Self::Curve | Self::Cubic)
    }

    /// Returns a human-readable lowercase label for diagnostics.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Move => "move",
            Self::Line => "line",
            Self::Curve => "curve",
            Self::Cubic => "cubic",
        }
    }
}

impl fmt::Display for VertexType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Single glyph outline command matching `stbtt_vertex` 1:1.
///
/// All coordinates are stored as `i16` font units (identical to
/// `stbtt_vertex_type` in `imstb_truetype.h`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct OutlineVertex {
    /// Segment endpoint X coordinate.
    pub x: i16,
    /// Segment endpoint Y coordinate.
    pub y: i16,
    /// First control point X coordinate (used by `Curve` and `Cubic`).
    pub cx: i16,
    /// First control point Y coordinate (used by `Curve` and `Cubic`).
    pub cy: i16,
    /// Second control point X coordinate (used by `Cubic`).
    pub cx1: i16,
    /// Second control point Y coordinate (used by `Cubic`).
    pub cy1: i16,
    /// Command tag (`Move`, `Line`, `Curve`, or `Cubic`).
    pub vertex_type: VertexType,
}

impl OutlineVertex {
    /// Creates a `Move` vertex (`STBTT_vmove`).
    #[inline]
    pub const fn move_to(x: i16, y: i16) -> Self {
        Self {
            x,
            y,
            cx: 0,
            cy: 0,
            cx1: 0,
            cy1: 0,
            vertex_type: VertexType::Move,
        }
    }

    /// Creates a `Line` vertex (`STBTT_vline`).
    #[inline]
    pub const fn line_to(x: i16, y: i16) -> Self {
        Self {
            x,
            y,
            cx: 0,
            cy: 0,
            cx1: 0,
            cy1: 0,
            vertex_type: VertexType::Line,
        }
    }

    /// Creates a quadratic Bezier `Curve` vertex (`STBTT_vcurve`).
    #[inline]
    pub const fn curve_to(cx: i16, cy: i16, x: i16, y: i16) -> Self {
        Self {
            x,
            y,
            cx,
            cy,
            cx1: 0,
            cy1: 0,
            vertex_type: VertexType::Curve,
        }
    }

    /// Creates a cubic Bezier `Cubic` vertex (`STBTT_vcubic`).
    #[inline]
    pub const fn cubic_to(cx: i16, cy: i16, cx1: i16, cy1: i16, x: i16, y: i16) -> Self {
        Self {
            x,
            y,
            cx,
            cy,
            cx1,
            cy1,
            vertex_type: VertexType::Cubic,
        }
    }

    /// Endpoint as a floating-point [`Vec2`].
    #[inline]
    pub const fn end_point(self) -> Vec2 {
        Vec2::new(self.x as f32, self.y as f32)
    }

    /// First control point as a floating-point [`Vec2`].
    #[inline]
    pub const fn ctrl1(self) -> Vec2 {
        Vec2::new(self.cx as f32, self.cy as f32)
    }

    /// Second control point as a floating-point [`Vec2`].
    #[inline]
    pub const fn ctrl2(self) -> Vec2 {
        Vec2::new(self.cx1 as f32, self.cy1 as f32)
    }

    /// Returns `true` if this segment collapses to the exact starting point.
    #[inline]
    pub const fn is_degenerate_from(self, start_x: i16, start_y: i16) -> bool {
        match self.vertex_type {
            VertexType::Move => false,
            VertexType::Line => self.x == start_x && self.y == start_y,
            VertexType::Curve => {
                self.x == start_x && self.y == start_y && self.cx == start_x && self.cy == start_y
            }
            VertexType::Cubic => {
                self.x == start_x
                    && self.y == start_y
                    && self.cx == start_x
                    && self.cy == start_y
                    && self.cx1 == start_x
                    && self.cy1 == start_y
            }
        }
    }

    /// Evaluates this segment from `start` at curve parameter `t` in `[0, 1]`.
    #[inline]
    pub fn evaluate_at(self, start: OutlinePoint, t: f32) -> OutlinePoint {
        let end = OutlinePoint::new(self.x as f32, self.y as f32);
        match self.vertex_type {
            VertexType::Move => end,
            VertexType::Line => start.lerp(end, t),
            VertexType::Curve => eval_quadratic(
                start,
                OutlinePoint::new(self.cx as f32, self.cy as f32),
                end,
                t,
            ),
            VertexType::Cubic => eval_cubic(
                start,
                OutlinePoint::new(self.cx as f32, self.cy as f32),
                OutlinePoint::new(self.cx1 as f32, self.cy1 as f32),
                end,
                t,
            ),
        }
    }

    /// Applies an affine transform, rounding each coordinate to the nearest `i16`.
    #[inline]
    pub fn transformed(self, m: &AffineTransform2D) -> Self {
        let (x, y) = m.transform_i16(self.x, self.y);
        let (cx, cy) = match self.vertex_type {
            VertexType::Curve | VertexType::Cubic => m.transform_i16(self.cx, self.cy),
            VertexType::Move | VertexType::Line => (self.cx, self.cy),
        };
        let (cx1, cy1) = match self.vertex_type {
            VertexType::Cubic => m.transform_i16(self.cx1, self.cy1),
            VertexType::Move | VertexType::Line | VertexType::Curve => (self.cx1, self.cy1),
        };
        Self {
            x,
            y,
            cx,
            cy,
            cx1,
            cy1,
            vertex_type: self.vertex_type,
        }
    }

    /// Translates all active coordinates by `(dx, dy)` with saturation.
    #[inline]
    pub const fn translated(self, dx: i16, dy: i16) -> Self {
        let x = self.x.saturating_add(dx);
        let y = self.y.saturating_add(dy);
        let (cx, cy) = match self.vertex_type {
            VertexType::Curve | VertexType::Cubic => {
                (self.cx.saturating_add(dx), self.cy.saturating_add(dy))
            }
            VertexType::Move | VertexType::Line => (self.cx, self.cy),
        };
        let (cx1, cy1) = match self.vertex_type {
            VertexType::Cubic => (self.cx1.saturating_add(dx), self.cy1.saturating_add(dy)),
            VertexType::Move | VertexType::Line | VertexType::Curve => (self.cx1, self.cy1),
        };
        Self {
            x,
            y,
            cx,
            cy,
            cx1,
            cy1,
            vertex_type: self.vertex_type,
        }
    }
}

// ---------------------------------------------------------------------------
// OutlinePoint (stbtt__point)
// ---------------------------------------------------------------------------

/// 2D floating-point point used by flattened contours (`stbtt__point`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct OutlinePoint {
    pub x: f32,
    pub y: f32,
}

impl OutlinePoint {
    /// Origin point `(0, 0)`.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub const fn from_vec2(v: Vec2) -> Self {
        Self { x: v.x, y: v.y }
    }

    #[inline]
    pub const fn to_vec2(self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    #[inline]
    pub fn distance_sq(self, other: Self) -> f32 {
        let dx = other.x - self.x;
        let dy = other.y - self.y;
        dx * dx + dy * dy
    }

    #[inline]
    pub fn distance(self, other: Self) -> f32 {
        self.distance_sq(other).sqrt()
    }

    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            x: self.x + (other.x - self.x) * t,
            y: self.y + (other.y - self.y) * t,
        }
    }

    #[inline]
    pub fn approx_eq(self, other: Self, eps: f32) -> bool {
        (self.x - other.x).abs() <= eps && (self.y - other.y).abs() <= eps
    }
}

impl From<Vec2> for OutlinePoint {
    #[inline]
    fn from(v: Vec2) -> Self {
        Self::from_vec2(v)
    }
}

impl From<OutlinePoint> for Vec2 {
    #[inline]
    fn from(p: OutlinePoint) -> Self {
        p.to_vec2()
    }
}

impl From<(f32, f32)> for OutlinePoint {
    #[inline]
    fn from((x, y): (f32, f32)) -> Self {
        Self { x, y }
    }
}

// ---------------------------------------------------------------------------
// Bounds types (GlyphBoundsI16, OutlineBounds)
// ---------------------------------------------------------------------------

/// Integer glyph bounding box in font units matching `stbtt_GetGlyphBox`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct GlyphBoundsI16 {
    pub x0: i16,
    pub y0: i16,
    pub x1: i16,
    pub y1: i16,
}

impl GlyphBoundsI16 {
    #[inline]
    pub const fn new(x0: i16, y0: i16, x1: i16, y1: i16) -> Self {
        Self { x0, y0, x1, y1 }
    }

    #[inline]
    pub const fn width(self) -> i32 {
        self.x1 as i32 - self.x0 as i32
    }

    #[inline]
    pub const fn height(self) -> i32 {
        self.y1 as i32 - self.y0 as i32
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self {
            x0: if self.x0 < other.x0 {
                self.x0
            } else {
                other.x0
            },
            y0: if self.y0 < other.y0 {
                self.y0
            } else {
                other.y0
            },
            x1: if self.x1 > other.x1 {
                self.x1
            } else {
                other.x1
            },
            y1: if self.y1 > other.y1 {
                self.y1
            } else {
                other.y1
            },
        }
    }

    #[inline]
    pub const fn to_outline_bounds(self) -> OutlineBounds {
        OutlineBounds {
            min_x: self.x0 as f32,
            min_y: self.y0 as f32,
            max_x: self.x1 as f32,
            max_y: self.y1 as f32,
        }
    }

    #[inline]
    pub const fn to_rect(self) -> Rect {
        Rect::from_coords(
            self.x0 as f32,
            self.y0 as f32,
            self.x1 as f32,
            self.y1 as f32,
        )
    }

    /// Computes the integer bitmap bounding box matching
    /// `stbtt_GetGlyphBitmapBoxSubpixel`.
    #[inline]
    pub fn to_bitmap_box_subpixel(
        self,
        scale_x: f32,
        scale_y: f32,
        shift_x: f32,
        shift_y: f32,
    ) -> (i32, i32, i32, i32) {
        self.to_outline_bounds()
            .to_bitmap_box_subpixel(scale_x, scale_y, shift_x, shift_y)
    }
}

/// Floating-point axis-aligned bounding box for curves, contours, and edges.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OutlineBounds {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
}

impl Default for OutlineBounds {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl OutlineBounds {
    /// Inverted empty sentinel suitable for accumulating points with [`Self::include_point`].
    pub const EMPTY: Self = Self {
        min_x: f32::INFINITY,
        min_y: f32::INFINITY,
        max_x: f32::NEG_INFINITY,
        max_y: f32::NEG_INFINITY,
    };

    #[inline]
    pub const fn new(min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    /// Builds a tight box containing a single point.
    #[inline]
    pub const fn from_point(p: OutlinePoint) -> Self {
        Self {
            min_x: p.x,
            min_y: p.y,
            max_x: p.x,
            max_y: p.y,
        }
    }

    /// Computes the bounding box of a slice of points, or `None` if empty.
    pub fn from_points(points: &[OutlinePoint]) -> Option<Self> {
        let first = *points.first()?;
        let mut b = Self::from_point(first);
        for &p in &points[1..] {
            b.include_point(p);
        }
        Some(b)
    }

    #[inline]
    pub fn include_xy(&mut self, x: f32, y: f32) {
        if x.is_finite() {
            if x < self.min_x {
                self.min_x = x;
            }
            if x > self.max_x {
                self.max_x = x;
            }
        }
        if y.is_finite() {
            if y < self.min_y {
                self.min_y = y;
            }
            if y > self.max_y {
                self.max_y = y;
            }
        }
    }

    #[inline]
    pub fn include_point(&mut self, p: OutlinePoint) {
        self.include_xy(p.x, p.y);
    }

    #[inline]
    pub fn include_bounds(&mut self, other: Self) {
        if other.is_valid() {
            self.include_xy(other.min_x, other.min_y);
            self.include_xy(other.max_x, other.max_y);
        }
    }

    #[inline]
    pub fn is_valid(self) -> bool {
        self.min_x <= self.max_x && self.min_y <= self.max_y && self.is_finite()
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.min_x.is_finite()
            && self.min_y.is_finite()
            && self.max_x.is_finite()
            && self.max_y.is_finite()
    }

    #[inline]
    pub fn width(self) -> f32 {
        if self.min_x <= self.max_x {
            self.max_x - self.min_x
        } else {
            0.0
        }
    }

    #[inline]
    pub fn height(self) -> f32 {
        if self.min_y <= self.max_y {
            self.max_y - self.min_y
        } else {
            0.0
        }
    }

    #[inline]
    pub fn center(self) -> OutlinePoint {
        OutlinePoint::new(
            (self.min_x + self.max_x) * 0.5,
            (self.min_y + self.max_y) * 0.5,
        )
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        let mut out = self;
        out.include_bounds(other);
        out
    }

    #[inline]
    pub fn expand(self, margin: f32) -> Self {
        if !self.is_valid() {
            return self;
        }
        Self {
            min_x: self.min_x - margin,
            min_y: self.min_y - margin,
            max_x: self.max_x + margin,
            max_y: self.max_y + margin,
        }
    }

    #[inline]
    pub fn contains(self, p: OutlinePoint) -> bool {
        p.x >= self.min_x && p.x <= self.max_x && p.y >= self.min_y && p.y <= self.max_y
    }

    #[inline]
    pub fn intersects(self, other: Self) -> bool {
        self.is_valid()
            && other.is_valid()
            && self.min_x <= other.max_x
            && self.max_x >= other.min_x
            && self.min_y <= other.max_y
            && self.max_y >= other.min_y
    }

    #[inline]
    pub fn to_rect(self) -> Rect {
        Rect::from_coords(self.min_x, self.min_y, self.max_x, self.max_y)
    }

    /// Rounds outward to an integer [`GlyphBoundsI16`], clamping to `i16` range.
    #[inline]
    pub fn to_glyph_bounds_i16(self) -> Option<GlyphBoundsI16> {
        if !self.is_valid() {
            return None;
        }
        Some(GlyphBoundsI16 {
            x0: clamp_to_i16(self.min_x.floor()),
            y0: clamp_to_i16(self.min_y.floor()),
            x1: clamp_to_i16(self.max_x.ceil()),
            y1: clamp_to_i16(self.max_y.ceil()),
        })
    }

    /// Computes the pixel-space bounding box `(ix0, iy0, ix1, iy1)` matching
    /// `stbtt_GetGlyphBitmapBoxSubpixel` (with Y inverted from font units to
    /// Y-down bitmap coordinates).
    #[inline]
    pub fn to_bitmap_box_subpixel(
        self,
        scale_x: f32,
        scale_y: f32,
        shift_x: f32,
        shift_y: f32,
    ) -> (i32, i32, i32, i32) {
        let ix0 = (self.min_x * scale_x + shift_x).floor() as i32;
        let iy0 = (-self.max_y * scale_y + shift_y).floor() as i32;
        let ix1 = (self.max_x * scale_x + shift_x).ceil() as i32;
        let iy1 = (-self.min_y * scale_y + shift_y).ceil() as i32;
        (ix0, iy0, ix1, iy1)
    }
}

/// Rounds a float to `i16` with clamping so extreme values never wrap.
#[inline]
fn clamp_to_i16(v: f32) -> i16 {
    if !v.is_finite() {
        return 0;
    }
    v.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16
}

// ---------------------------------------------------------------------------
// AffineTransform2D (TrueType 2x3 compound glyph matrix)
// ---------------------------------------------------------------------------

/// 2D affine transform matching the 6-element TrueType compound glyph matrix:
///
/// ```text
/// x' = a * x + c * y + e
/// y' = b * x + d * y + f
/// ```
///
/// In `imstb_truetype.h` this corresponds to `mtx[0..6] = [a, b, c, d, e, f]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AffineTransform2D {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub e: f32,
    pub f: f32,
}

impl Default for AffineTransform2D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl AffineTransform2D {
    /// Identity transform `(x, y) -> (x, y)`.
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    #[inline]
    pub const fn new(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32) -> Self {
        Self { a, b, c, d, e, f }
    }

    #[inline]
    pub const fn from_array(mtx: [f32; 6]) -> Self {
        Self {
            a: mtx[0],
            b: mtx[1],
            c: mtx[2],
            d: mtx[3],
            e: mtx[4],
            f: mtx[5],
        }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 6] {
        [self.a, self.b, self.c, self.d, self.e, self.f]
    }

    #[inline]
    pub const fn from_translation(tx: f32, ty: f32) -> Self {
        Self::new(1.0, 0.0, 0.0, 1.0, tx, ty)
    }

    #[inline]
    pub const fn from_scale(sx: f32, sy: f32) -> Self {
        Self::new(sx, 0.0, 0.0, sy, 0.0, 0.0)
    }

    #[inline]
    pub fn from_rotation(radians: f32) -> Self {
        let (sin_r, cos_r) = radians.sin_cos();
        Self::new(cos_r, sin_r, -sin_r, cos_r, 0.0, 0.0)
    }

    #[inline]
    pub fn from_skew(skew_x_rad: f32, skew_y_rad: f32) -> Self {
        Self::new(1.0, skew_y_rad.tan(), skew_x_rad.tan(), 1.0, 0.0, 0.0)
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.a.is_finite()
            && self.b.is_finite()
            && self.c.is_finite()
            && self.d.is_finite()
            && self.e.is_finite()
            && self.f.is_finite()
    }

    #[inline]
    pub fn is_identity(self) -> bool {
        self == Self::IDENTITY
    }

    /// Determinant of the 2x2 linear part (`a*d - b*c`).
    #[inline]
    pub fn determinant(self) -> f32 {
        self.a * self.d - self.b * self.c
    }

    /// Column norms `(m, n)` corresponding to `stbtt_GetGlyphShapeTT`'s scale factors.
    #[inline]
    pub fn scale_factors(self) -> (f32, f32) {
        let m = (self.a * self.a + self.b * self.b).sqrt();
        let n = (self.c * self.c + self.d * self.d).sqrt();
        (m, n)
    }

    /// Applies the transform to a floating-point coordinate pair.
    #[inline]
    pub fn transform_xy(self, x: f32, y: f32) -> (f32, f32) {
        (
            self.a * x + self.c * y + self.e,
            self.b * x + self.d * y + self.f,
        )
    }

    /// Applies the transform, optionally scaling the translation offset by the
    /// column norms `(m, n)` (OpenType `SCALED_COMPONENT_OFFSET` flag).
    #[inline]
    pub fn transform_xy_offset_mode(self, x: f32, y: f32, scaled_offset: bool) -> (f32, f32) {
        if scaled_offset {
            let (m, n) = self.scale_factors();
            (
                self.a * x + self.c * y + m * self.e,
                self.b * x + self.d * y + n * self.f,
            )
        } else {
            self.transform_xy(x, y)
        }
    }

    /// Applies the transform to an [`OutlinePoint`].
    #[inline]
    pub fn transform_point(self, p: OutlinePoint) -> OutlinePoint {
        let (x, y) = self.transform_xy(p.x, p.y);
        OutlinePoint::new(x, y)
    }

    /// Applies the transform to an `i16` font coordinate with rounded clamping.
    #[inline]
    pub fn transform_i16(self, x: i16, y: i16) -> (i16, i16) {
        let (fx, fy) = self.transform_xy(x as f32, y as f32);
        (clamp_to_i16(fx), clamp_to_i16(fy))
    }

    /// Returns the composed transform `self * other` (applies `other` first, then `self`).
    #[inline]
    pub fn then_after(self, other: Self) -> Self {
        Self {
            a: self.a * other.a + self.c * other.b,
            b: self.b * other.a + self.d * other.b,
            c: self.a * other.c + self.c * other.d,
            d: self.b * other.c + self.d * other.d,
            e: self.a * other.e + self.c * other.f + self.e,
            f: self.b * other.e + self.d * other.f + self.f,
        }
    }

    /// Computes the inverse transform, or `None` if singular or non-finite.
    pub fn inverse(self) -> Option<Self> {
        let det = self.determinant();
        if !det.is_finite() || det.abs() <= 1e-12 {
            return None;
        }
        let inv = det.recip();
        let a = self.d * inv;
        let b = -self.b * inv;
        let c = -self.c * inv;
        let d = self.a * inv;
        let e = -(a * self.e + c * self.f);
        let f = -(b * self.e + d * self.f);
        let out = Self::new(a, b, c, d, e, f);
        out.is_finite().then_some(out)
    }
}

// ---------------------------------------------------------------------------
// OutlineContour
// ---------------------------------------------------------------------------

/// A single flattened polyline contour produced by [`flatten_curves`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OutlineContour {
    /// Ordered vertices around the contour.
    pub points: Vec<OutlinePoint>,
    /// Whether the final vertex connects back to `points[0]`.
    pub closed: bool,
}

impl OutlineContour {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            points: Vec::with_capacity(capacity),
            closed: false,
        }
    }

    #[inline]
    pub fn from_points(points: Vec<OutlinePoint>, closed: bool) -> Self {
        Self { points, closed }
    }

    #[inline]
    pub fn from_vec2s(points: &[Vec2], closed: bool) -> Self {
        Self {
            points: points.iter().copied().map(OutlinePoint::from_vec2).collect(),
            closed,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Returns `true` if the contour is closed and encloses non-zero vertex count (`>= 3`).
    #[inline]
    pub fn is_valid_closed(&self) -> bool {
        self.closed && self.points.len() >= 3
    }

    /// Appends a point, suppressing an exact duplicate of the previous point.
    #[inline]
    pub fn push_point(&mut self, x: f32, y: f32) {
        let p = OutlinePoint::new(x, y);
        if self.points.last().copied() != Some(p) {
            self.points.push(p);
        }
    }

    /// Marks the contour closed and pops a trailing point equal to `points[0]`.
    #[inline]
    pub fn close(&mut self) {
        if self.points.len() > 1 && self.points.last() == self.points.first() {
            self.points.pop();
        }
        self.closed = !self.points.is_empty();
    }

    /// Computes signed area via the shoelace formula (`> 0` for CCW in Y-up).
    pub fn signed_area(&self) -> f32 {
        let n = self.points.len();
        if n < 3 {
            return 0.0;
        }
        let mut sum = 0.0f64;
        let mut j = n - 1;
        for i in 0..n {
            let p0 = self.points[j];
            let p1 = self.points[i];
            sum += (p0.x as f64) * (p1.y as f64) - (p1.x as f64) * (p0.y as f64);
            j = i;
        }
        (sum * 0.5) as f32
    }

    #[inline]
    pub fn area(&self) -> f32 {
        self.signed_area().abs()
    }

    #[inline]
    pub fn is_ccw(&self) -> bool {
        self.signed_area() > 0.0
    }

    #[inline]
    pub fn is_cw(&self) -> bool {
        self.signed_area() < 0.0
    }

    /// Reverses contour winding direction while keeping `points[0]` anchored if closed.
    pub fn reverse(&mut self) {
        if self.points.len() <= 1 {
            return;
        }
        if self.closed {
            self.points[1..].reverse();
        } else {
            self.points.reverse();
        }
    }

    /// Total arc length along all segments of the contour.
    pub fn perimeter(&self) -> f32 {
        let n = self.points.len();
        if n < 2 {
            return 0.0;
        }
        let mut len = 0.0f32;
        for i in 1..n {
            len += self.points[i - 1].distance(self.points[i]);
        }
        if self.closed {
            len += self.points[n - 1].distance(self.points[0]);
        }
        len
    }

    #[inline]
    pub fn bounds(&self) -> Option<OutlineBounds> {
        OutlineBounds::from_points(&self.points)
    }

    /// Removes nearly collinear interior vertices (cross product magnitude `<= eps`).
    pub fn remove_collinear(&mut self, eps: f32) {
        if self.points.len() < 3 {
            return;
        }
        let tol = eps.max(0.0);
        let mut out: Vec<OutlinePoint> = Vec::with_capacity(self.points.len());
        let n = self.points.len();
        for i in 0..n {
            let prev = if i == 0 {
                if self.closed {
                    self.points[n - 1]
                } else {
                    out.push(self.points[i]);
                    continue;
                }
            } else {
                self.points[i - 1]
            };
            let curr = self.points[i];
            let next = if i + 1 == n {
                if self.closed {
                    self.points[0]
                } else {
                    out.push(curr);
                    continue;
                }
            } else {
                self.points[i + 1]
            };
            let dx1 = curr.x - prev.x;
            let dy1 = curr.y - prev.y;
            let dx2 = next.x - curr.x;
            let dy2 = next.y - curr.y;
            let cross = (dx1 * dy2 - dy1 * dx2).abs();
            let base = ((dx1 * dx1 + dy1 * dy1).sqrt() * (dx2 * dx2 + dy2 * dy2).sqrt()).max(1.0);
            if cross > tol * base {
                out.push(curr);
            }
        }
        if out.len() >= 3 || !self.closed {
            self.points = out;
        }
    }

    /// Computes this contour's contribution to the non-zero winding number at `(px, py)`.
    pub fn winding_contribution(&self, px: f32, py: f32) -> i32 {
        let n = self.points.len();
        if !self.closed || n < 3 {
            return 0;
        }
        let mut winding = 0i32;
        let mut j = n - 1;
        for i in 0..n {
            let a = self.points[j];
            let b = self.points[i];
            let cross = (b.x - a.x) * (py - a.y) - (px - a.x) * (b.y - a.y);
            if a.y <= py {
                if b.y > py && cross > 0.0 {
                    winding += 1;
                }
            } else if b.y <= py && cross < 0.0 {
                winding -= 1;
            }
            j = i;
        }
        winding
    }

    /// Appends oriented non-horizontal rasterizer [`Edge`]s for this contour.
    pub fn append_edges(
        &self,
        out: &mut Vec<Edge>,
        scale_x: f32,
        scale_y: f32,
        shift_x: f32,
        shift_y: f32,
        invert_y: bool,
    ) {
        let n = self.points.len();
        if !self.closed || n < 2 {
            return;
        }
        let y_scale = if invert_y { -scale_y } else { scale_y };
        let mut j = n - 1;
        for i in 0..n {
            let p_a = self.points[j];
            let p_b = self.points[i];
            j = i;
            let xa = p_a.x * scale_x + shift_x;
            let ya = p_a.y * y_scale + shift_y;
            let xb = p_b.x * scale_x + shift_x;
            let yb = p_b.y * y_scale + shift_y;
            if ya == yb {
                continue;
            }
            out.push(Edge::from_screen_segment(xa, ya, xb, yb));
        }
    }
}

// ---------------------------------------------------------------------------
// Edge (stbtt__edge)
// ---------------------------------------------------------------------------

/// Directed scanline edge segment matching `stbtt__edge` 1:1.
///
/// Edges emitted by [`contours_to_edges`] always satisfy `y0 < y1`. The
/// `invert` flag records whether the original contour segment was reversed to
/// enforce top-to-bottom ordering (used by the signed-area rasterizer to
/// determine winding polarity).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Edge {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub invert: bool,
}

impl Edge {
    #[inline]
    pub const fn new(x0: f32, y0: f32, x1: f32, y1: f32, invert: bool) -> Self {
        Self {
            x0,
            y0,
            x1,
            y1,
            invert,
        }
    }

    /// Constructs a Y-normalized edge from screen-space endpoints.
    ///
    /// If `yb < ya`, the endpoints are swapped and `invert` is set to `true`.
    #[inline]
    pub fn from_screen_segment(xa: f32, ya: f32, xb: f32, yb: f32) -> Self {
        if yb < ya {
            Self {
                x0: xb,
                y0: yb,
                x1: xa,
                y1: ya,
                invert: true,
            }
        } else {
            Self {
                x0: xa,
                y0: ya,
                x1: xb,
                y1: yb,
                invert: false,
            }
        }
    }

    /// Constructs a sentinel edge matching `imstb_truetype.h`'s terminator edge
    /// (`y0 = y_limit`, `y1 = y_limit`, `x0 = 0`, `x1 = 0`).
    #[inline]
    pub const fn sentinel(y_limit: f32) -> Self {
        Self {
            x0: 0.0,
            y0: y_limit,
            x1: 0.0,
            y1: y_limit,
            invert: false,
        }
    }

    #[inline]
    pub fn is_horizontal(self) -> bool {
        self.y0 == self.y1
    }

    #[inline]
    pub fn dx(self) -> f32 {
        self.x1 - self.x0
    }

    #[inline]
    pub fn dy(self) -> f32 {
        self.y1 - self.y0
    }

    /// Returns `dx / dy`, or `0.0` for horizontal edges.
    #[inline]
    pub fn slope_dx_dy(self) -> f32 {
        let dy = self.dy();
        if dy == 0.0 { 0.0 } else { self.dx() / dy }
    }

    /// Evaluates the edge X coordinate at scanline height `y`.
    #[inline]
    pub fn x_at_y(self, y: f32) -> f32 {
        self.x0 + (y - self.y0) * self.slope_dx_dy()
    }

    #[inline]
    pub fn bounds(self) -> OutlineBounds {
        OutlineBounds::new(
            self.x0.min(self.x1),
            self.y0.min(self.y1),
            self.x0.max(self.x1),
            self.y0.max(self.y1),
        )
    }

    /// Strict weak ordering on `y0` with `NaN` ordered after `+INFINITY`.
    #[inline]
    pub fn cmp_by_y0(&self, other: &Self) -> Ordering {
        edge_y_ord(self.y0, other.y0)
    }
}

/// Strict weak ordering on edge Y coordinates (`NaN` sorts last).
#[inline]
fn edge_y_ord(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

/// Comparison predicate matching `STBTT__COMPARE(a, b) ((a)->y0 < (b)->y0)`
/// with NaN-safe strict weak ordering.
#[inline]
pub fn edge_less_than(a: &Edge, b: &Edge) -> bool {
    edge_y_ord(a.y0, b.y0) == Ordering::Less
}

// ---------------------------------------------------------------------------
// Simple glyph decoding & stbtt__close_shape
// ---------------------------------------------------------------------------

/// Emits the closing segment(s) of a TrueType quadratic contour, matching
/// `stbtt__close_shape` 1:1.
///
/// - `was_off`: the last raw point visited was off-curve.
/// - `start_off`: the contour's first raw point was off-curve.
/// - `(sx, sy)`: resolved starting point of the contour.
/// - `(scx, scy)`: saved first off-curve control point (valid when `start_off`).
/// - `(cx, cy)`: pending trailing off-curve control point (valid when `was_off`).
pub fn close_shape(
    out: &mut Vec<OutlineVertex>,
    was_off: bool,
    start_off: bool,
    sx: i32,
    sy: i32,
    scx: i32,
    scy: i32,
    cx: i32,
    cy: i32,
) {
    if start_off {
        if was_off {
            out.push(OutlineVertex::curve_to(
                cx as i16,
                cy as i16,
                ((cx + scx) >> 1) as i16,
                ((cy + scy) >> 1) as i16,
            ));
        }
        out.push(OutlineVertex::curve_to(
            scx as i16, scy as i16, sx as i16, sy as i16,
        ));
    } else if was_off {
        out.push(OutlineVertex::curve_to(
            cx as i16, cy as i16, sx as i16, sy as i16,
        ));
    } else {
        out.push(OutlineVertex::line_to(sx as i16, sy as i16));
    }
}

/// Converts TrueType on/off-curve contour point streams directly into
/// [`OutlineVertex`] commands using `imstb_truetype.h`'s implicit-midpoint
/// reconstruction rules.
///
/// Each element of `points` is `(x, y, on_curve)`, and `end_pts` holds the
/// inclusive index of the last point of each contour (strictly ascending).
pub fn raw_points_to_outline_vertices(
    points: &[(i16, i16, bool)],
    end_pts: &[u16],
) -> Result<Vec<OutlineVertex>, OutlineError> {
    if end_pts.is_empty() {
        return Ok(Vec::new());
    }
    let mut prev_end: Option<u16> = None;
    for (ci, &end_pt) in end_pts.iter().enumerate() {
        if let Some(prev) = prev_end {
            if end_pt <= prev {
                return Err(OutlineError::InvalidContourEnd {
                    contour_index: ci,
                    end_point: end_pt,
                    prev_end,
                });
            }
        }
        if end_pt as usize >= points.len() {
            return Err(OutlineError::InvalidPointIndex {
                role: "contour end",
                index: end_pt as usize,
                count: points.len(),
            });
        }
        prev_end = Some(end_pt);
    }

    let mut out = Vec::with_capacity(points.len() * 2);
    let mut contour_start = 0usize;
    for &end_pt in end_pts {
        let contour_end = end_pt as usize;
        let slice = &points[contour_start..=contour_end];
        contour_start = contour_end + 1;
        if slice.is_empty() {
            continue;
        }

        let last = slice[slice.len() - 1];
        let first = slice[0];
        let mut was_off = false;
        let mut sx: i32;
        let mut sy: i32;
        let mut cx: i32 = 0;
        let mut cy: i32 = 0;
        let mut ends_at_start = false;

        if !first.2 {
            // First point is off-curve: seed it as the pending quadratic control point
            // and start either at the on-curve last point or the implicit midpoint
            // between the last and first off-curve points.
            cx = first.0 as i32;
            cy = first.1 as i32;
            was_off = true;
            if !last.2 {
                sx = (first.0 as i32 + last.0 as i32) >> 1;
                sy = (first.1 as i32 + last.1 as i32) >> 1;
            } else {
                sx = last.0 as i32;
                sy = last.1 as i32;
                ends_at_start = slice.len() > 1;
            }
        } else {
            sx = first.0 as i32;
            sy = first.1 as i32;
        }
        out.push(OutlineVertex::move_to(sx as i16, sy as i16));

        for &(px, py, on_curve) in &slice[1..] {
            let x = px as i32;
            let y = py as i32;
            if !on_curve {
                if was_off {
                    out.push(OutlineVertex::curve_to(
                        cx as i16,
                        cy as i16,
                        ((cx + x) >> 1) as i16,
                        ((cy + y) >> 1) as i16,
                    ));
                }
                cx = x;
                cy = y;
                was_off = true;
            } else {
                if was_off {
                    out.push(OutlineVertex::curve_to(
                        cx as i16, cy as i16, x as i16, y as i16,
                    ));
                } else {
                    out.push(OutlineVertex::line_to(x as i16, y as i16));
                }
                was_off = false;
            }
        }

        if !ends_at_start {
            close_shape(&mut out, was_off, false, sx, sy, 0, 0, cx, cy);
        }
    }

    Ok(out)
}

/// Decodes a TrueType `glyf` simple glyph payload (starting immediately after
/// the 10-byte glyph header `numberOfContours, xMin, yMin, xMax, yMax`).
pub fn decode_simple_glyph(
    data: &[u8],
    num_contours: i16,
) -> Result<Vec<OutlineVertex>, OutlineError> {
    if num_contours == 0 {
        return Ok(Vec::new());
    }
    if num_contours < 0 {
        return Err(OutlineError::InvalidContourCount {
            count: num_contours,
        });
    }
    let contour_count = num_contours as usize;
    let end_pts_bytes = contour_count * 2;
    if data.len() < end_pts_bytes + 2 {
        return Err(OutlineError::TruncatedData {
            needed: end_pts_bytes + 2,
            available: data.len(),
        });
    }

    let mut end_pts = Vec::with_capacity(contour_count);
    let mut prev_end: Option<u16> = None;
    for i in 0..contour_count {
        let ep = read_u16_be(data, i * 2);
        if let Some(prev) = prev_end {
            if ep <= prev {
                return Err(OutlineError::InvalidContourEnd {
                    contour_index: i,
                    end_point: ep,
                    prev_end,
                });
            }
        }
        prev_end = Some(ep);
        end_pts.push(ep);
    }

    let num_points = end_pts[contour_count - 1] as usize + 1;
    let ins_len = read_u16_be(data, end_pts_bytes) as usize;
    let mut cursor = end_pts_bytes + 2 + ins_len;
    if cursor > data.len() {
        return Err(OutlineError::TruncatedData {
            needed: cursor,
            available: data.len(),
        });
    }

    // Read packed flags with run-length repeat expansion.
    let mut flags = Vec::with_capacity(num_points);
    while flags.len() < num_points {
        if cursor >= data.len() {
            return Err(OutlineError::TruncatedData {
                needed: cursor + 1,
                available: data.len(),
            });
        }
        let flag = data[cursor];
        cursor += 1;
        flags.push(flag);
        if (flag & GLYF_REPEAT_FLAG) != 0 {
            if cursor >= data.len() {
                return Err(OutlineError::TruncatedData {
                    needed: cursor + 1,
                    available: data.len(),
                });
            }
            let repeat = data[cursor] as usize;
            cursor += 1;
            if flags.len() + repeat > num_points {
                return Err(OutlineError::InvalidPointIndex {
                    role: "flag repeat",
                    index: flags.len() + repeat,
                    count: num_points,
                });
            }
            for _ in 0..repeat {
                flags.push(flag);
            }
        }
    }

    // Decode delta-encoded X coordinates.
    let mut xs = Vec::with_capacity(num_points);
    let mut acc_x: i32 = 0;
    for &flag in &flags {
        let short = (flag & GLYF_X_SHORT_VECTOR) != 0;
        let same_or_pos = (flag & GLYF_X_IS_SAME_OR_POS_SHORT) != 0;
        if short {
            if cursor >= data.len() {
                return Err(OutlineError::TruncatedData {
                    needed: cursor + 1,
                    available: data.len(),
                });
            }
            let dx = data[cursor] as i32;
            cursor += 1;
            acc_x += if same_or_pos { dx } else { -dx };
        } else if !same_or_pos {
            if cursor + 2 > data.len() {
                return Err(OutlineError::TruncatedData {
                    needed: cursor + 2,
                    available: data.len(),
                });
            }
            acc_x += read_i16_be(data, cursor) as i32;
            cursor += 2;
        }
        xs.push(acc_x.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
    }

    // Decode delta-encoded Y coordinates.
    let mut ys = Vec::with_capacity(num_points);
    let mut acc_y: i32 = 0;
    for &flag in &flags {
        let short = (flag & GLYF_Y_SHORT_VECTOR) != 0;
        let same_or_pos = (flag & GLYF_Y_IS_SAME_OR_POS_SHORT) != 0;
        if short {
            if cursor >= data.len() {
                return Err(OutlineError::TruncatedData {
                    needed: cursor + 1,
                    available: data.len(),
                });
            }
            let dy = data[cursor] as i32;
            cursor += 1;
            acc_y += if same_or_pos { dy } else { -dy };
        } else if !same_or_pos {
            if cursor + 2 > data.len() {
                return Err(OutlineError::TruncatedData {
                    needed: cursor + 2,
                    available: data.len(),
                });
            }
            acc_y += read_i16_be(data, cursor) as i32;
            cursor += 2;
        }
        ys.push(acc_y.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
    }

    let mut raw_points = Vec::with_capacity(num_points);
    for i in 0..num_points {
        raw_points.push((xs[i], ys[i], (flags[i] & GLYF_ON_CURVE_POINT) != 0));
    }
    raw_points_to_outline_vertices(&raw_points, &end_pts)
}

#[inline]
fn read_u16_be(data: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes([data[offset], data[offset + 1]])
}

#[inline]
fn read_i16_be(data: &[u8], offset: usize) -> i16 {
    i16::from_be_bytes([data[offset], data[offset + 1]])
}

#[inline]
fn read_f2dot14_be(data: &[u8], offset: usize) -> f32 {
    read_i16_be(data, offset) as f32 / F2DOT14_SCALE
}

// ---------------------------------------------------------------------------
// Compound glyphs
// ---------------------------------------------------------------------------

/// Parsed record describing one component inside a TrueType compound glyph.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CompoundComponent {
    /// Glyph index of the referenced component outline.
    pub glyph_index: u16,
    /// 2x3 affine transformation applied to the component outline.
    pub transform: AffineTransform2D,
    /// `true` if `transform.e/f` are XY offsets; `false` for point-index matching.
    pub args_are_xy_values: bool,
    /// Parent contour point index (used when `!args_are_xy_values`).
    pub parent_point_index: u16,
    /// Child contour point index (used when `!args_are_xy_values`).
    pub child_point_index: u16,
    /// Round translation offsets to integer grid units (`COMP_ROUND_XY_TO_GRID`).
    pub round_xy_to_grid: bool,
    /// Scale translation offset by component scale factors (`COMP_SCALED_COMPONENT_OFFSET`).
    pub scaled_component_offset: bool,
    /// Propagate this component's horizontal advance metrics (`COMP_USE_MY_METRICS`).
    pub use_my_metrics: bool,
    /// Hint indicating components overlap (`COMP_OVERLAP_COMPOUND`).
    pub overlap_compound: bool,
}

impl CompoundComponent {
    /// Convenience constructor for a pure XY-translated component.
    #[inline]
    pub const fn translated(glyph_index: u16, dx: f32, dy: f32) -> Self {
        Self {
            glyph_index,
            transform: AffineTransform2D::from_translation(dx, dy),
            args_are_xy_values: true,
            parent_point_index: 0,
            child_point_index: 0,
            round_xy_to_grid: false,
            scaled_component_offset: false,
            use_my_metrics: false,
            overlap_compound: false,
        }
    }

    /// Convenience constructor for a component with a full affine transform.
    #[inline]
    pub const fn transformed(glyph_index: u16, transform: AffineTransform2D) -> Self {
        Self {
            glyph_index,
            transform,
            args_are_xy_values: true,
            parent_point_index: 0,
            child_point_index: 0,
            round_xy_to_grid: false,
            scaled_component_offset: false,
            use_my_metrics: false,
            overlap_compound: false,
        }
    }
}

/// Parses all component records from a TrueType `glyf` compound glyph payload
/// (starting immediately after the 10-byte glyph header).
///
/// Returns `(components, has_instructions)`.
pub fn parse_compound_components(
    data: &[u8],
) -> Result<(Vec<CompoundComponent>, bool), OutlineError> {
    let mut components = Vec::new();
    let mut cursor = 0usize;
    let mut more = true;
    let mut has_instructions = false;

    while more {
        if cursor + 4 > data.len() {
            return Err(OutlineError::TruncatedData {
                needed: cursor + 4,
                available: data.len(),
            });
        }
        let flags = read_u16_be(data, cursor);
        let glyph_index = read_u16_be(data, cursor + 2);
        cursor += 4;

        let args_are_words = (flags & COMP_ARG_1_AND_2_ARE_WORDS) != 0;
        let args_are_xy_values = (flags & COMP_ARGS_ARE_XY_VALUES) != 0;
        let mut transform = AffineTransform2D::IDENTITY;
        let mut parent_point_index = 0u16;
        let mut child_point_index = 0u16;

        if args_are_words {
            if cursor + 4 > data.len() {
                return Err(OutlineError::TruncatedData {
                    needed: cursor + 4,
                    available: data.len(),
                });
            }
            if args_are_xy_values {
                transform.e = read_i16_be(data, cursor) as f32;
                transform.f = read_i16_be(data, cursor + 2) as f32;
            } else {
                parent_point_index = read_u16_be(data, cursor);
                child_point_index = read_u16_be(data, cursor + 2);
            }
            cursor += 4;
        } else {
            if cursor + 2 > data.len() {
                return Err(OutlineError::TruncatedData {
                    needed: cursor + 2,
                    available: data.len(),
                });
            }
            if args_are_xy_values {
                transform.e = data[cursor] as i8 as f32;
                transform.f = data[cursor + 1] as i8 as f32;
            } else {
                parent_point_index = data[cursor] as u16;
                child_point_index = data[cursor + 1] as u16;
            }
            cursor += 2;
        }

        if (flags & COMP_WE_HAVE_A_SCALE) != 0 {
            if cursor + 2 > data.len() {
                return Err(OutlineError::TruncatedData {
                    needed: cursor + 2,
                    available: data.len(),
                });
            }
            let s = read_f2dot14_be(data, cursor);
            cursor += 2;
            transform.a = s;
            transform.d = s;
        } else if (flags & COMP_WE_HAVE_AN_X_AND_Y_SCALE) != 0 {
            if cursor + 4 > data.len() {
                return Err(OutlineError::TruncatedData {
                    needed: cursor + 4,
                    available: data.len(),
                });
            }
            transform.a = read_f2dot14_be(data, cursor);
            transform.d = read_f2dot14_be(data, cursor + 2);
            cursor += 4;
        } else if (flags & COMP_WE_HAVE_A_TWO_BY_TWO) != 0 {
            if cursor + 8 > data.len() {
                return Err(OutlineError::TruncatedData {
                    needed: cursor + 8,
                    available: data.len(),
                });
            }
            transform.a = read_f2dot14_be(data, cursor);
            transform.b = read_f2dot14_be(data, cursor + 2);
            transform.c = read_f2dot14_be(data, cursor + 4);
            transform.d = read_f2dot14_be(data, cursor + 6);
            cursor += 8;
        }

        let scaled_offset = (flags & COMP_SCALED_COMPONENT_OFFSET) != 0
            && (flags & COMP_UNSCALED_COMPONENT_OFFSET) == 0;

        components.push(CompoundComponent {
            glyph_index,
            transform,
            args_are_xy_values,
            parent_point_index,
            child_point_index,
            round_xy_to_grid: (flags & COMP_ROUND_XY_TO_GRID) != 0,
            scaled_component_offset: scaled_offset,
            use_my_metrics: (flags & COMP_USE_MY_METRICS) != 0,
            overlap_compound: (flags & COMP_OVERLAP_COMPOUND) != 0,
        });

        more = (flags & COMP_MORE_COMPONENTS) != 0;
        if (flags & COMP_WE_HAVE_INSTRUCTIONS) != 0 {
            has_instructions = true;
        }
    }

    Ok((components, has_instructions))
}

/// Composes a single-level compound glyph outline from its component descriptors.
///
/// For each component, `get_glyph_vertices(glyph_index)` supplies the base
/// outline vertices. Transforms, optional `SCALED_COMPONENT_OFFSET` scaling,
/// `ROUND_XY_TO_GRID` rounding, and point-index anchor matching are applied in
/// declaration order.
fn append_transformed_component(
    output: &mut Vec<OutlineVertex>,
    comp: &CompoundComponent,
    base_verts: &[OutlineVertex],
) -> Result<(), OutlineError> {
    if !comp.transform.is_finite() {
        return Err(OutlineError::InvalidTransform);
    }
    let mut mtx = comp.transform;
    if comp.args_are_xy_values {
        if comp.scaled_component_offset {
            let (m, n) = mtx.scale_factors();
            mtx.e *= m;
            mtx.f *= n;
        }
        if comp.round_xy_to_grid {
            mtx.e = mtx.e.round();
            mtx.f = mtx.f.round();
        }
    } else {
        // Point-matching mode: align child anchor onto already-composed parent anchor.
        let parent_idx = comp.parent_point_index as usize;
        let child_idx = comp.child_point_index as usize;
        let parent = output.get(parent_idx).ok_or(OutlineError::InvalidPointIndex {
            role: "parent",
            index: parent_idx,
            count: output.len(),
        })?;
        let child = base_verts.get(child_idx).ok_or(OutlineError::InvalidPointIndex {
            role: "child",
            index: child_idx,
            count: base_verts.len(),
        })?;
        let mut lin = mtx;
        lin.e = 0.0;
        lin.f = 0.0;
        let (cx, cy) = lin.transform_xy(child.x as f32, child.y as f32);
        mtx.e = parent.x as f32 - cx;
        mtx.f = parent.y as f32 - cy;
    }

    output.reserve(base_verts.len());
    for &v in base_verts {
        output.push(v.transformed(&mtx));
    }
    Ok(())
}

pub fn compose_compound_glyph<F>(
    components: &[CompoundComponent],
    mut get_glyph_vertices: F,
) -> Result<Vec<OutlineVertex>, OutlineError>
where
    F: FnMut(u16) -> Option<Vec<OutlineVertex>>,
{
    let mut output: Vec<OutlineVertex> = Vec::new();
    for comp in components {
        let base_verts = get_glyph_vertices(comp.glyph_index).ok_or(
            OutlineError::MissingComponent {
                glyph_index: comp.glyph_index,
            },
        )?;
        append_transformed_component(&mut output, comp, &base_verts)?;
    }
    Ok(output)
}

/// Recursively composes nested compound glyphs with cycle detection and a hard
/// depth guard (`max_depth`).
pub fn compose_compound_glyph_recursive<F>(
    root_glyph: u16,
    components: &[CompoundComponent],
    max_depth: usize,
    resolve_components: &mut F,
) -> Result<Vec<OutlineVertex>, OutlineError>
where
    F: FnMut(u16) -> Result<GlyphOutlineSource, OutlineError>,
{
    let mut active = vec![root_glyph];
    compose_compound_inner(components, 0, max_depth, &mut active, resolve_components)
}

/// Outline source returned when recursively resolving a glyph for composition.
#[derive(Clone, Debug, PartialEq)]
pub enum GlyphOutlineSource {
    /// Terminal simple glyph outline.
    Simple(Vec<OutlineVertex>),
    /// Nested compound glyph referencing additional components.
    Compound(Vec<CompoundComponent>),
}

fn compose_compound_inner<F>(
    components: &[CompoundComponent],
    depth: usize,
    max_depth: usize,
    active_stack: &mut Vec<u16>,
    resolve: &mut F,
) -> Result<Vec<OutlineVertex>, OutlineError>
where
    F: FnMut(u16) -> Result<GlyphOutlineSource, OutlineError>,
{
    if depth > max_depth {
        return Err(OutlineError::CompoundDepthExceeded { max_depth });
    }
    let mut output = Vec::new();
    for comp in components {
        if active_stack.contains(&comp.glyph_index) {
            return Err(OutlineError::CompoundCycle {
                glyph_index: comp.glyph_index,
            });
        }
        let child_verts = match resolve(comp.glyph_index)? {
            GlyphOutlineSource::Simple(verts) => verts,
            GlyphOutlineSource::Compound(sub_comps) => {
                active_stack.push(comp.glyph_index);
                let res = compose_compound_inner(
                    &sub_comps,
                    depth + 1,
                    max_depth,
                    active_stack,
                    resolve,
                );
                active_stack.pop();
                res?
            }
        };
        append_transformed_component(&mut output, comp, &child_verts)?;
    }
    Ok(output)
}

// ---------------------------------------------------------------------------
// Bezier evaluation, splitting, elevation, and exact analytic bounds
// ---------------------------------------------------------------------------

/// Evaluates a quadratic Bezier curve `(p0, p1, p2)` at `t` in `[0, 1]`.
#[inline]
pub fn eval_quadratic(p0: OutlinePoint, p1: OutlinePoint, p2: OutlinePoint, t: f32) -> OutlinePoint {
    let u = 1.0 - t;
    let w0 = u * u;
    let w1 = 2.0 * u * t;
    let w2 = t * t;
    OutlinePoint::new(
        w0 * p0.x + w1 * p1.x + w2 * p2.x,
        w0 * p0.y + w1 * p1.y + w2 * p2.y,
    )
}

/// Evaluates a cubic Bezier curve `(p0, p1, p2, p3)` at `t` in `[0, 1]`.
#[inline]
pub fn eval_cubic(
    p0: OutlinePoint,
    p1: OutlinePoint,
    p2: OutlinePoint,
    p3: OutlinePoint,
    t: f32,
) -> OutlinePoint {
    let u = 1.0 - t;
    let u2 = u * u;
    let t2 = t * t;
    let w0 = u2 * u;
    let w1 = 3.0 * u2 * t;
    let w2 = 3.0 * u * t2;
    let w3 = t2 * t;
    OutlinePoint::new(
        w0 * p0.x + w1 * p1.x + w2 * p2.x + w3 * p3.x,
        w0 * p0.y + w1 * p1.y + w2 * p2.y + w3 * p3.y,
    )
}

/// Splits a quadratic Bezier at parameter `t` via de Casteljau's algorithm.
#[inline]
pub fn split_quadratic(
    p0: OutlinePoint,
    p1: OutlinePoint,
    p2: OutlinePoint,
    t: f32,
) -> ((OutlinePoint, OutlinePoint, OutlinePoint), (OutlinePoint, OutlinePoint, OutlinePoint)) {
    let p01 = p0.lerp(p1, t);
    let p12 = p1.lerp(p2, t);
    let m = p01.lerp(p12, t);
    ((p0, p01, m), (m, p12, p2))
}

/// Splits a cubic Bezier at parameter `t` via de Casteljau's algorithm.
#[inline]
pub fn split_cubic(
    p0: OutlinePoint,
    p1: OutlinePoint,
    p2: OutlinePoint,
    p3: OutlinePoint,
    t: f32,
) -> (
    (OutlinePoint, OutlinePoint, OutlinePoint, OutlinePoint),
    (OutlinePoint, OutlinePoint, OutlinePoint, OutlinePoint),
) {
    let p01 = p0.lerp(p1, t);
    let p12 = p1.lerp(p2, t);
    let p23 = p2.lerp(p3, t);
    let a = p01.lerp(p12, t);
    let b = p12.lerp(p23, t);
    let m = a.lerp(b, t);
    ((p0, p01, a, m), (m, b, p23, p3))
}

/// Degree-elevates a quadratic Bezier `(p0, p1, p2)` to an exact equivalent cubic.
#[inline]
pub fn elevate_quadratic_to_cubic(
    p0: OutlinePoint,
    p1: OutlinePoint,
    p2: OutlinePoint,
) -> (OutlinePoint, OutlinePoint, OutlinePoint, OutlinePoint) {
    let c1 = OutlinePoint::new(
        p0.x + (2.0 / 3.0) * (p1.x - p0.x),
        p0.y + (2.0 / 3.0) * (p1.y - p0.y),
    );
    let c2 = OutlinePoint::new(
        p2.x + (2.0 / 3.0) * (p1.x - p2.x),
        p2.y + (2.0 / 3.0) * (p1.y - p2.y),
    );
    (p0, c1, c2, p2)
}

/// Computes the exact analytic bounding box of a quadratic Bezier curve.
pub fn quadratic_exact_bounds(
    p0: OutlinePoint,
    p1: OutlinePoint,
    p2: OutlinePoint,
) -> OutlineBounds {
    let mut b = OutlineBounds::from_point(p0);
    b.include_point(p2);
    let denom_x = p0.x - 2.0 * p1.x + p2.x;
    if denom_x.abs() > 1e-12 {
        let tx = (p0.x - p1.x) / denom_x;
        if tx > 0.0 && tx < 1.0 {
            let u = 1.0 - tx;
            let x = u * u * p0.x + 2.0 * u * tx * p1.x + tx * tx * p2.x;
            b.include_xy(x, p0.y);
        }
    }
    let denom_y = p0.y - 2.0 * p1.y + p2.y;
    if denom_y.abs() > 1e-12 {
        let ty = (p0.y - p1.y) / denom_y;
        if ty > 0.0 && ty < 1.0 {
            let u = 1.0 - ty;
            let y = u * u * p0.y + 2.0 * u * ty * p1.y + ty * ty * p2.y;
            b.include_xy(p0.x, y);
        }
    }
    b
}

/// Computes the exact analytic bounding box of a cubic Bezier curve.
pub fn cubic_exact_bounds(
    p0: OutlinePoint,
    p1: OutlinePoint,
    p2: OutlinePoint,
    p3: OutlinePoint,
) -> OutlineBounds {
    let mut b = OutlineBounds::from_point(p0);
    b.include_point(p3);
    for axis in 0..2 {
        let (v0, v1, v2, v3) = if axis == 0 {
            (p0.x, p1.x, p2.x, p3.x)
        } else {
            (p0.y, p1.y, p2.y, p3.y)
        };
        // Derivative B'(t) = 3 * (a*t^2 + b*t + c) = 0
        let a = -v0 + 3.0 * v1 - 3.0 * v2 + v3;
        let coeff_b = 2.0 * (v0 - 2.0 * v1 + v2);
        let c = v1 - v0;
        let mut include_t = |t: f32| {
            if t > 0.0 && t < 1.0 {
                let u = 1.0 - t;
                let v = u * u * u * v0
                    + 3.0 * u * u * t * v1
                    + 3.0 * u * t * t * v2
                    + t * t * t * v3;
                if axis == 0 {
                    b.include_xy(v, p0.y);
                } else {
                    b.include_xy(p0.x, v);
                }
            }
        };
        if a.abs() <= 1e-12 {
            if coeff_b.abs() > 1e-12 {
                include_t(-c / coeff_b);
            }
        } else {
            let disc = coeff_b * coeff_b - 4.0 * a * c;
            if disc >= 0.0 {
                let s = disc.sqrt();
                include_t((-coeff_b - s) / (2.0 * a));
                include_t((-coeff_b + s) / (2.0 * a));
            }
        }
    }
    b
}

// ---------------------------------------------------------------------------
// Curve flattener (stbtt__tesselate_curve, stbtt__tesselate_cubic, stbtt_FlattenCurves)
// ---------------------------------------------------------------------------

/// Flattens a quadratic Bezier curve into line segment endpoints appended to `out`,
/// matching `stbtt__tesselate_curve` in `imstb_truetype.h`.
///
/// The starting point `(x0, y0)` is assumed to already be present in `out`; all
/// intermediate points and the endpoint `(x2, y2)` are appended in traversal order.
/// Uses an iterative stack bounded by `MAX_FLATTEN_DEPTH + 2` (zero heap growth
/// during subdivision).
///
/// Returns `true` if every sub-curve satisfied `objspace_flatness_squared`, or
/// `false` if subdivision hit [`MAX_FLATTEN_DEPTH`] on at least one branch
/// (the endpoint is still emitted so no contour gap is created).
#[allow(clippy::too_many_arguments)]
pub fn flatten_quadratic_bezier(
    out: &mut Vec<OutlinePoint>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    objspace_flatness_squared: f32,
    initial_depth: usize,
) -> bool {
    let flat_sq = sanitize_flatness_sq(objspace_flatness_squared);
    let mut stack = [(0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0usize); MAX_FLATTEN_DEPTH + 2];
    let mut sp = 1usize;
    stack[0] = (x0, y0, x1, y1, x2, y2, initial_depth);
    let mut all_within_tol = true;

    while sp > 0 {
        sp -= 1;
        let (ax, ay, bx, by, cx, cy, n) = stack[sp];
        // Midpoint of quadratic curve at t = 0.5 vs midpoint of chord (a, c).
        let mx = (ax + 2.0 * bx + cx) * 0.25;
        let my = (ay + 2.0 * by + cy) * 0.25;
        let dx = (ax + cx) * 0.5 - mx;
        let dy = (ay + cy) * 0.5 - my;
        let dist_sq = dx * dx + dy * dy;

        if n > MAX_FLATTEN_DEPTH {
            all_within_tol = false;
            push_unique_point(out, cx, cy);
            continue;
        }
        if dist_sq.is_finite() && dist_sq > flat_sq && sp + 2 <= stack.len() {
            let abx = (ax + bx) * 0.5;
            let aby = (ay + by) * 0.5;
            let bcx = (bx + cx) * 0.5;
            let bcy = (by + cy) * 0.5;
            // Push right half first so left half pops and emits first.
            stack[sp] = (mx, my, bcx, bcy, cx, cy, n + 1);
            stack[sp + 1] = (ax, ay, abx, aby, mx, my, n + 1);
            sp += 2;
        } else {
            push_unique_point(out, cx, cy);
        }
    }

    all_within_tol
}

/// Flattens a cubic Bezier curve into line segment endpoints appended to `out`,
/// matching `stbtt__tesselate_cubic` in `imstb_truetype.h`.
///
/// Uses the exact `longlen^2 - shortlen^2 > objspace_flatness_squared` criterion
/// from `imstb_truetype.h` with an iterative stack bounded by
/// `MAX_FLATTEN_DEPTH + 2`.
///
/// Returns `true` if every sub-curve satisfied `objspace_flatness_squared`, or
/// `false` if subdivision hit [`MAX_FLATTEN_DEPTH`] on at least one branch
/// (the endpoint is still emitted so no contour gap is created).
#[allow(clippy::too_many_arguments)]
pub fn flatten_cubic_bezier(
    out: &mut Vec<OutlinePoint>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    x3: f32,
    y3: f32,
    objspace_flatness_squared: f32,
    initial_depth: usize,
) -> bool {
    let flat_sq = sanitize_flatness_sq(objspace_flatness_squared);
    let mut stack =
        [(0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0usize);
            MAX_FLATTEN_DEPTH + 2];
    let mut sp = 1usize;
    stack[0] = (x0, y0, x1, y1, x2, y2, x3, y3, initial_depth);
    let mut all_within_tol = true;

    while sp > 0 {
        sp -= 1;
        let (ax, ay, bx, by, cx, cy, dx3, dy3, n) = stack[sp];
        let dx0 = bx - ax;
        let dy0 = by - ay;
        let dx1 = cx - bx;
        let dy1 = cy - by;
        let dx2 = dx3 - cx;
        let dy2 = dy3 - cy;
        let dx = dx3 - ax;
        let dy = dy3 - ay;
        let longlen = (dx0 * dx0 + dy0 * dy0).sqrt()
            + (dx1 * dx1 + dy1 * dy1).sqrt()
            + (dx2 * dx2 + dy2 * dy2).sqrt();
        let shortlen = (dx * dx + dy * dy).sqrt();
        let flatness_sq = longlen * longlen - shortlen * shortlen;

        if n > MAX_FLATTEN_DEPTH {
            all_within_tol = false;
            push_unique_point(out, dx3, dy3);
            continue;
        }
        if flatness_sq.is_finite() && flatness_sq > flat_sq && sp + 2 <= stack.len() {
            let x01 = (ax + bx) * 0.5;
            let y01 = (ay + by) * 0.5;
            let x12 = (bx + cx) * 0.5;
            let y12 = (by + cy) * 0.5;
            let x23 = (cx + dx3) * 0.5;
            let y23 = (cy + dy3) * 0.5;
            let xa = (x01 + x12) * 0.5;
            let ya = (y01 + y12) * 0.5;
            let xb = (x12 + x23) * 0.5;
            let yb = (y12 + y23) * 0.5;
            let mx = (xa + xb) * 0.5;
            let my = (ya + yb) * 0.5;
            // Push right half first so left half pops and emits first.
            stack[sp] = (mx, my, xb, yb, x23, y23, dx3, dy3, n + 1);
            stack[sp + 1] = (ax, ay, x01, y01, xa, ya, mx, my, n + 1);
            sp += 2;
        } else {
            push_unique_point(out, dx3, dy3);
        }
    }

    all_within_tol
}

#[inline]
fn sanitize_flatness_sq(flatness_sq: f32) -> f32 {
    if !flatness_sq.is_finite() || flatness_sq <= 0.0 {
        MIN_FLATNESS * MIN_FLATNESS
    } else {
        flatness_sq
    }
}

#[inline]
fn push_unique_point(out: &mut Vec<OutlinePoint>, x: f32, y: f32) {
    let p = OutlinePoint::new(x, y);
    if out.last().copied() != Some(p) {
        out.push(p);
    }
}

/// Flattens a slice of [`OutlineVertex`] commands into closed polyline
/// [`OutlineContour`]s, matching `stbtt_FlattenCurves`.
pub fn flatten_curves(vertices: &[OutlineVertex], objspace_flatness: f32) -> Vec<OutlineContour> {
    let flat = if !objspace_flatness.is_finite() || objspace_flatness <= 0.0 {
        MIN_FLATNESS
    } else {
        objspace_flatness
    };
    let flat_sq = flat * flat;

    let mut contours: Vec<OutlineContour> = Vec::new();
    let mut current: Option<OutlineContour> = None;
    let mut cur_x = 0.0f32;
    let mut cur_y = 0.0f32;

    for v in vertices {
        let vx = v.x as f32;
        let vy = v.y as f32;
        match v.vertex_type {
            VertexType::Move => {
                if let Some(mut prev) = current.take() {
                    prev.close();
                    if !prev.is_empty() {
                        contours.push(prev);
                    }
                }
                let mut c = OutlineContour::with_capacity(8);
                c.push_point(vx, vy);
                current = Some(c);
                cur_x = vx;
                cur_y = vy;
            }
            VertexType::Line => {
                let c = current.get_or_insert_with(OutlineContour::new);
                c.push_point(vx, vy);
                cur_x = vx;
                cur_y = vy;
            }
            VertexType::Curve => {
                let c = current.get_or_insert_with(|| {
                    let mut nc = OutlineContour::new();
                    nc.push_point(cur_x, cur_y);
                    nc
                });
                flatten_quadratic_bezier(
                    &mut c.points,
                    cur_x,
                    cur_y,
                    v.cx as f32,
                    v.cy as f32,
                    vx,
                    vy,
                    flat_sq,
                    0,
                );
                cur_x = vx;
                cur_y = vy;
            }
            VertexType::Cubic => {
                let c = current.get_or_insert_with(|| {
                    let mut nc = OutlineContour::new();
                    nc.push_point(cur_x, cur_y);
                    nc
                });
                flatten_cubic_bezier(
                    &mut c.points,
                    cur_x,
                    cur_y,
                    v.cx as f32,
                    v.cy as f32,
                    v.cx1 as f32,
                    v.cy1 as f32,
                    vx,
                    vy,
                    flat_sq,
                    0,
                );
                cur_x = vx;
                cur_y = vy;
            }
        }
    }

    if let Some(mut last) = current.take() {
        last.close();
        if !last.is_empty() {
            contours.push(last);
        }
    }
    contours
}

/// Flattens outlines into the exact contiguous `(points, contour_lengths)`
/// representation returned by `stbtt_FlattenCurves`.
pub fn flatten_curves_flat(
    vertices: &[OutlineVertex],
    objspace_flatness: f32,
) -> (Vec<OutlinePoint>, Vec<usize>) {
    let contours = flatten_curves(vertices, objspace_flatness);
    let total: usize = contours.iter().map(OutlineContour::len).sum();
    let mut points = Vec::with_capacity(total);
    let mut lengths = Vec::with_capacity(contours.len());
    for c in contours {
        lengths.push(c.points.len());
        points.extend(c.points);
    }
    (points, lengths)
}

/// Convenience wrapper matching `stbtt_Rasterize`'s flatness calculation
/// (`objspace_flatness = flatness_pixels / scale`).
#[inline]
pub fn flatten_curves_for_scale(
    vertices: &[OutlineVertex],
    flatness_pixels: f32,
    scale: f32,
) -> Vec<OutlineContour> {
    let eff_scale = if scale.is_finite() && scale.abs() > 1e-9 {
        scale.abs()
    } else {
        1.0
    };
    flatten_curves(vertices, flatness_pixels / eff_scale)
}

// ---------------------------------------------------------------------------
// Bounds & outline transformations
// ---------------------------------------------------------------------------

/// Computes the tight integer bounding box of a glyph outline (evaluating
/// analytic extrema for quadratic and cubic Bezier segments).
///
/// Returns `None` if `vertices` is empty.
pub fn glyph_bounds(vertices: &[OutlineVertex]) -> Option<GlyphBoundsI16> {
    if vertices.is_empty() {
        return None;
    }
    let mut bounds = OutlineBounds::EMPTY;
    let mut cur = OutlinePoint::ZERO;
    let mut has_cur = false;

    for v in vertices {
        let end = OutlinePoint::new(v.x as f32, v.y as f32);
        match v.vertex_type {
            VertexType::Move | VertexType::Line => {
                bounds.include_point(end);
            }
            VertexType::Curve => {
                let start = if has_cur { cur } else { end };
                let c1 = OutlinePoint::new(v.cx as f32, v.cy as f32);
                bounds.include_bounds(quadratic_exact_bounds(start, c1, end));
            }
            VertexType::Cubic => {
                let start = if has_cur { cur } else { end };
                let c1 = OutlinePoint::new(v.cx as f32, v.cy as f32);
                let c2 = OutlinePoint::new(v.cx1 as f32, v.cy1 as f32);
                bounds.include_bounds(cubic_exact_bounds(start, c1, c2, end));
            }
        }
        cur = end;
        has_cur = true;
    }

    bounds.to_glyph_bounds_i16()
}

/// Computes the conservative integer control-point hull bounding box of an
/// outline (faster than [`glyph_bounds`], guaranteed to enclose the curve).
pub fn glyph_control_bounds(vertices: &[OutlineVertex]) -> Option<GlyphBoundsI16> {
    let first = *vertices.first()?;
    let mut x0 = first.x;
    let mut y0 = first.y;
    let mut x1 = first.x;
    let mut y1 = first.y;
    let mut include = |x: i16, y: i16| {
        if x < x0 {
            x0 = x;
        }
        if x > x1 {
            x1 = x;
        }
        if y < y0 {
            y0 = y;
        }
        if y > y1 {
            y1 = y;
        }
    };
    for v in vertices {
        include(v.x, v.y);
        if v.vertex_type.is_curve() {
            include(v.cx, v.cy);
        }
        if v.vertex_type == VertexType::Cubic {
            include(v.cx1, v.cy1);
        }
    }
    Some(GlyphBoundsI16::new(x0, y0, x1, y1))
}

/// Computes the combined floating-point bounding box across all contours.
pub fn outline_bounds(contours: &[OutlineContour]) -> Option<OutlineBounds> {
    let mut out = OutlineBounds::EMPTY;
    let mut any = false;
    for c in contours {
        if let Some(b) = c.bounds() {
            out.include_bounds(b);
            any = true;
        }
    }
    any.then_some(out)
}

/// Returns a new outline with `transform` applied to every vertex and active
/// Bezier control point.
pub fn transform_outline(
    vertices: &[OutlineVertex],
    transform: &AffineTransform2D,
) -> Vec<OutlineVertex> {
    vertices.iter().map(|v| v.transformed(transform)).collect()
}

/// Transforms an outline's vertices and active control points in place.
pub fn transform_outline_in_place(
    vertices: &mut [OutlineVertex],
    transform: &AffineTransform2D,
) {
    for v in vertices.iter_mut() {
        *v = v.transformed(transform);
    }
}

/// Transforms every point across a slice of flattened contours in place.
pub fn transform_contours(contours: &mut [OutlineContour], transform: &AffineTransform2D) {
    for c in contours.iter_mut() {
        for p in c.points.iter_mut() {
            *p = transform.transform_point(*p);
        }
    }
}

/// Computes the total non-zero winding number of `(px, py)` across all contours.
pub fn compute_winding_number(contours: &[OutlineContour], px: f32, py: f32) -> i32 {
    contours.iter().map(|c| c.winding_contribution(px, py)).sum()
}

// ---------------------------------------------------------------------------
// Contour-to-edge conversion & clipping
// ---------------------------------------------------------------------------

/// Converts closed flattened contours into oriented scanline [`Edge`] segments
/// ready for [`sort_edges_quicksort`] and rasterization.
pub fn contours_to_edges(
    contours: &[OutlineContour],
    scale_x: f32,
    scale_y: f32,
    shift_x: f32,
    shift_y: f32,
    invert_y: bool,
) -> Vec<Edge> {
    let cap: usize = contours.iter().map(OutlineContour::len).sum();
    let mut edges = Vec::with_capacity(cap);
    for c in contours {
        c.append_edges(&mut edges, scale_x, scale_y, shift_x, shift_y, invert_y);
    }
    edges
}

/// Clips edges to the vertical scanline band `[y_min, y_max]`, discarding edges
/// wholly outside or collapsed to zero height.
pub fn clip_edges_to_y_band(edges: &[Edge], y_min: f32, y_max: f32) -> Vec<Edge> {
    if y_max <= y_min {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(edges.len());
    for &e in edges {
        if e.y1 <= y_min || e.y0 >= y_max || e.y1 <= e.y0 {
            continue;
        }
        let inv_dy = 1.0 / (e.y1 - e.y0);
        let mut x0 = e.x0;
        let mut y0 = e.y0;
        let mut x1 = e.x1;
        let mut y1 = e.y1;
        if y0 < y_min {
            let t = (y_min - y0) * inv_dy;
            x0 += (x1 - x0) * t;
            y0 = y_min;
        }
        if y1 > y_max {
            let t = (y_max - e.y0) * inv_dy;
            x1 = e.x0 + (e.x1 - e.x0) * t;
            y1 = y_max;
        }
        if y1 > y0 {
            out.push(Edge::new(x0, y0, x1, y1, e.invert));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Edge sorting (stbtt__sort_edges_ins_sort, stbtt__sort_edges_quicksort)
// ---------------------------------------------------------------------------

/// Stable insertion sort over `Edge::y0`, ported 1:1 from
/// `stbtt__sort_edges_ins_sort`.
pub fn sort_edges_ins_sort(edges: &mut [Edge]) {
    let n = edges.len();
    for i in 1..n {
        let t = edges[i];
        let mut j = i;
        while j > 0 && edge_less_than(&t, &edges[j - 1]) {
            edges[j] = edges[j - 1];
            j -= 1;
        }
        if i != j {
            edges[j] = t;
        }
    }
}

/// Median-of-three quicksort over `Edge::y0` with tail-call optimization and
/// insertion-sort cutoff (`EDGE_INSERTION_SORT_THRESHOLD = 12`), matching
/// `stbtt__sort_edges_quicksort`.
///
/// Uses a strict weak ordering (`NaN` ordered last) and splits at the exact
/// partition cursor `i` (`1 <= i <= n - 1`), guaranteeing termination and a
/// completely sorted slice without requiring a follow-up fix-up pass.
pub fn sort_edges_quicksort(mut edges: &mut [Edge]) {
    while edges.len() > EDGE_INSERTION_SORT_THRESHOLD {
        let n = edges.len();
        let m = n >> 1;

        // Median-of-three selection matching imstb_truetype.h.
        let c01 = edge_less_than(&edges[0], &edges[m]);
        let c12 = edge_less_than(&edges[m], &edges[n - 1]);
        if c01 != c12 {
            let c = edge_less_than(&edges[0], &edges[n - 1]);
            let z = if c == c12 { 0 } else { n - 1 };
            edges.swap(z, m);
        }
        // Move selected pivot to slot 0.
        edges.swap(0, m);

        let pivot = edges[0];
        let mut i = 1usize;
        let mut j = n - 1;
        loop {
            while i < n && edge_less_than(&edges[i], &pivot) {
                i += 1;
            }
            while j > 0 && edge_less_than(&pivot, &edges[j]) {
                j -= 1;
            }
            if i >= j {
                break;
            }
            edges.swap(i, j);
            i += 1;
            j -= 1;
        }

        // Split strictly at `i` so every element in `..i` is <= pivot and
        // every element in `i..` is >= pivot. Recurse on the smaller side
        // to bound stack depth to O(log n).
        let (left, right) = edges.split_at_mut(i);
        if left.len() < right.len() {
            sort_edges_quicksort(left);
            edges = right;
        } else {
            sort_edges_quicksort(right);
            edges = left;
        }
    }

    sort_edges_ins_sort(edges);
}

/// Top-level edge sort matching `stbtt__sort_edges`.
#[inline]
pub fn sort_edges(edges: &mut [Edge]) {
    sort_edges_quicksort(edges);
}

/// Returns `true` if `edges` is sorted in non-decreasing `y0` order.
pub fn is_sorted_edges(edges: &[Edge]) -> bool {
    edges
        .windows(2)
        .all(|w| edge_y_ord(w[0].y0, w[1].y0) != Ordering::Greater)
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u16(buf: &mut Vec<u8>, v: u16) {
        buf.extend_from_slice(&v.to_be_bytes());
    }

    fn push_i16(buf: &mut Vec<u8>, v: i16) {
        buf.extend_from_slice(&v.to_be_bytes());
    }

    fn max_chord_deviation(points: &[OutlinePoint], mut sample: impl FnMut(f32) -> OutlinePoint) -> f32 {
        let mut worst = 0.0f32;
        for step in 0..=64 {
            let t = step as f32 / 64.0;
            let p = sample(t);
            let mut best = f32::INFINITY;
            for seg in points.windows(2) {
                let a = seg[0];
                let b = seg[1];
                let abx = b.x - a.x;
                let aby = b.y - a.y;
                let len_sq = abx * abx + aby * aby;
                let proj = if len_sq > 0.0 {
                    (((p.x - a.x) * abx + (p.y - a.y) * aby) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let qx = a.x + abx * proj;
                let qy = a.y + aby * proj;
                let d = ((p.x - qx) * (p.x - qx) + (p.y - qy) * (p.y - qy)).sqrt();
                if d < best {
                    best = d;
                }
            }
            if best > worst {
                worst = best;
            }
        }
        worst
    }

    fn deterministic_edges(count: usize, seed: u64) -> Vec<Edge> {
        let mut state = seed;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let y0 = ((state >> 33) as i32 - 500_000) as f32 * 0.01;
            out.push(Edge::new(i as f32, y0, i as f32 + 1.0, y0 + 10.0, i & 1 == 1));
        }
        out
    }

    #[test]
    fn vertex_type_roundtrip_and_helpers() {
        for (raw, ty, is_curve, name) in [
            (STBTT_VMOVE, VertexType::Move, false, "move"),
            (STBTT_VLINE, VertexType::Line, false, "line"),
            (STBTT_VCURVE, VertexType::Curve, true, "curve"),
            (STBTT_VCUBIC, VertexType::Cubic, true, "cubic"),
        ] {
            assert_eq!(VertexType::from_raw(raw), Some(ty));
            assert_eq!(ty.to_raw(), raw);
            assert_eq!(ty.is_curve(), is_curve);
            assert_eq!(ty.as_str(), name);
            assert_eq!(ty.to_string(), name);
        }
        assert_eq!(VertexType::from_raw(0), None);
        assert_eq!(VertexType::from_raw(5), None);
    }

    #[test]
    fn outline_vertex_constructors_and_evaluate() {
        let start = OutlinePoint::new(0.0, 0.0);
        let l = OutlineVertex::line_to(100, 50);
        assert!(!l.is_degenerate_from(0, 0));
        assert!(OutlineVertex::line_to(0, 0).is_degenerate_from(0, 0));
        assert!(l.evaluate_at(start, 0.5).approx_eq(OutlinePoint::new(50.0, 25.0), 1e-4));

        let q = OutlineVertex::curve_to(50, 100, 100, 0);
        assert!(q.evaluate_at(start, 0.5).approx_eq(OutlinePoint::new(50.0, 50.0), 1e-4));
        assert!(OutlineVertex::curve_to(10, 20, 10, 20).is_degenerate_from(10, 20));

        let c = OutlineVertex::cubic_to(0, 100, 100, 100, 100, 0);
        assert!(c.evaluate_at(start, 0.0).approx_eq(start, 1e-4));
        assert!(c.evaluate_at(start, 1.0).approx_eq(OutlinePoint::new(100.0, 0.0), 1e-4));
        assert!(c.evaluate_at(start, 0.5).approx_eq(OutlinePoint::new(50.0, 75.0), 1e-4));
    }

    #[test]
    fn flatten_quadratic_straight_line_minimal_points() {
        let mut pts = vec![OutlinePoint::new(0.0, 0.0)];
        let ok = flatten_quadratic_bezier(&mut pts, 0.0, 0.0, 50.0, 50.0, 100.0, 100.0, 0.25, 0);
        assert!(ok);
        assert_eq!(pts.len(), 2);
        assert_eq!(pts[1], OutlinePoint::new(100.0, 100.0));
    }

    #[test]
    fn flatten_quadratic_accuracy_and_ordering() {
        let p0 = OutlinePoint::new(0.0, 0.0);
        let p1 = OutlinePoint::new(50.0, 120.0);
        let p2 = OutlinePoint::new(100.0, 0.0);
        let flatness = 0.5;
        let mut pts = vec![p0];
        let ok = flatten_quadratic_bezier(
            &mut pts,
            p0.x,
            p0.y,
            p1.x,
            p1.y,
            p2.x,
            p2.y,
            flatness * flatness,
            0,
        );
        assert!(ok);
        assert!(pts.len() > 8);
        assert_eq!(pts.first().copied(), Some(p0));
        assert_eq!(pts.last().copied(), Some(p2));
        // Strictly monotonic in X for this symmetric parabola.
        assert!(pts.windows(2).all(|w| w[0].x < w[1].x));
        let dev = max_chord_deviation(&pts, |t| eval_quadratic(p0, p1, p2, t));
        assert!(dev <= flatness * 1.15, "max deviation {dev} exceeded {flatness}");
    }

    #[test]
    fn flatten_cubic_accuracy_and_s_curve() {
        let p0 = OutlinePoint::new(0.0, 0.0);
        let p1 = OutlinePoint::new(0.0, 120.0);
        let p2 = OutlinePoint::new(100.0, -120.0);
        let p3 = OutlinePoint::new(100.0, 0.0);
        let flatness = 0.5;
        let mut pts = vec![p0];
        let ok = flatten_cubic_bezier(
            &mut pts,
            p0.x,
            p0.y,
            p1.x,
            p1.y,
            p2.x,
            p2.y,
            p3.x,
            p3.y,
            flatness * flatness,
            0,
        );
        assert!(ok);
        assert!(pts.len() > 10);
        assert_eq!(pts.first().copied(), Some(p0));
        assert_eq!(pts.last().copied(), Some(p3));
        let dev = max_chord_deviation(&pts, |t| eval_cubic(p0, p1, p2, p3, t));
        assert!(dev <= flatness * 1.2, "max deviation {dev} exceeded {flatness}");
    }

    #[test]
    fn flatten_cubic_collinear_terminates_immediately() {
        let mut pts = vec![OutlinePoint::new(0.0, 0.0)];
        let ok = flatten_cubic_bezier(
            &mut pts, 0.0, 0.0, 30.0, 30.0, 60.0, 60.0, 90.0, 90.0, 0.01, 0,
        );
        assert!(ok);
        assert_eq!(pts.len(), 2);
        assert_eq!(pts[1], OutlinePoint::new(90.0, 90.0));
    }

    #[test]
    fn flatten_depth_guard_returns_false_without_panic() {
        let mut qpts = vec![OutlinePoint::new(0.0, 0.0)];
        let qok = flatten_quadratic_bezier(
            &mut qpts,
            0.0,
            0.0,
            5000.0,
            10_000.0,
            10_000.0,
            0.0,
            1e-6,
            MAX_FLATTEN_DEPTH + 1,
        );
        assert!(!qok);
        assert_eq!(qpts.last().copied(), Some(OutlinePoint::new(10_000.0, 0.0)));

        let mut cpts = vec![OutlinePoint::new(0.0, 0.0)];
        let cok = flatten_cubic_bezier(
            &mut cpts,
            0.0,
            0.0,
            0.0,
            10_000.0,
            10_000.0,
            -10_000.0,
            10_000.0,
            0.0,
            1e-6,
            MAX_FLATTEN_DEPTH + 1,
        );
        assert!(!cok);
        assert_eq!(cpts.last().copied(), Some(OutlinePoint::new(10_000.0, 0.0)));
    }

    #[test]
    fn flatten_curves_multi_contour_and_flat_form() {
        // Outer square + inner curved hole.
        let verts = vec![
            OutlineVertex::move_to(0, 0),
            OutlineVertex::line_to(100, 0),
            OutlineVertex::line_to(100, 100),
            OutlineVertex::line_to(0, 100),
            OutlineVertex::line_to(0, 0),
            OutlineVertex::move_to(25, 25),
            OutlineVertex::curve_to(50, 10, 75, 25),
            OutlineVertex::cubic_to(90, 50, 90, 70, 75, 75),
            OutlineVertex::line_to(25, 75),
            OutlineVertex::line_to(25, 25),
        ];
        let contours = flatten_curves(&verts, 1.0);
        assert_eq!(contours.len(), 2);
        assert!(contours[0].closed);
        assert_eq!(contours[0].len(), 4);
        assert!((contours[0].area() - 10_000.0).abs() < 1e-2);
        assert!(contours[0].is_ccw());
        assert!(contours[1].closed);
        assert!(contours[1].len() > 6);

        let (flat_pts, flat_lens) = flatten_curves_flat(&verts, 1.0);
        assert_eq!(flat_lens.len(), 2);
        assert_eq!(flat_lens.iter().sum::<usize>(), flat_pts.len());
        assert_eq!(flat_lens[0], 4);

        let scaled = flatten_curves_for_scale(&verts, DEFAULT_FLATNESS, 0.5);
        assert_eq!(scaled.len(), 2);
    }

    #[test]
    fn bezier_split_and_elevation_exactness() {
        let p0 = OutlinePoint::new(10.0, 20.0);
        let p1 = OutlinePoint::new(60.0, 130.0);
        let p2 = OutlinePoint::new(140.0, 30.0);
        let (l, r) = split_quadratic(p0, p1, p2, 0.3);
        assert!(l.2.approx_eq(r.0, 1e-5));
        assert!(l.2.approx_eq(eval_quadratic(p0, p1, p2, 0.3), 1e-4));

        let (c0, c1, c2, c3) = elevate_quadratic_to_cubic(p0, p1, p2);
        for k in 0..=10 {
            let t = k as f32 / 10.0;
            assert!(eval_quadratic(p0, p1, p2, t).approx_eq(eval_cubic(c0, c1, c2, c3, t), 1e-3));
        }

        let (cl, cr) = split_cubic(c0, c1, c2, c3, 0.65);
        assert!(cl.3.approx_eq(cr.0, 1e-5));
        assert!(cl.3.approx_eq(eval_cubic(c0, c1, c2, c3, 0.65), 1e-4));
    }

    #[test]
    fn glyph_bounds_tight_vs_control_hull() {
        let verts = vec![
            OutlineVertex::move_to(0, 0),
            OutlineVertex::curve_to(50, 100, 100, 0),
        ];
        // Analytic apex of (0,0)-(50,100)-(100,0) is at y = 50.
        let tight = glyph_bounds(&verts).expect("non-empty");
        assert_eq!(tight, GlyphBoundsI16::new(0, 0, 100, 50));
        let hull = glyph_control_bounds(&verts).expect("non-empty");
        assert_eq!(hull, GlyphBoundsI16::new(0, 0, 100, 100));

        // Cubic loop whose control points overshoot.
        let cverts = vec![
            OutlineVertex::move_to(0, 0),
            OutlineVertex::cubic_to(0, 100, 100, 100, 100, 0),
        ];
        let cb = glyph_bounds(&cverts).expect("non-empty");
        assert_eq!(cb, GlyphBoundsI16::new(0, 0, 100, 75));
        assert_eq!(glyph_bounds(&[]), None);
        assert_eq!(glyph_control_bounds(&[]), None);

        // Bitmap box Y-inversion check.
        assert_eq!(cb.to_bitmap_box_subpixel(0.5, 0.5, 0.0, 0.0), (0, -38, 50, 0));
    }

    #[test]
    fn affine_transform_and_outline_transform() {
        let m = AffineTransform2D::from_translation(10.0, -20.0)
            .then_after(AffineTransform2D::from_scale(2.0, 3.0));
        assert!(m.is_finite());
        let inv = m.inverse().expect("invertible");
        let id = m.then_after(inv);
        assert!((id.a - 1.0).abs() < 1e-5);
        assert!((id.d - 1.0).abs() < 1e-5);
        assert!(id.e.abs() < 1e-4);
        assert!(id.f.abs() < 1e-4);
        assert_eq!(AffineTransform2D::from_scale(0.0, 1.0).inverse(), None);

        let verts = vec![
            OutlineVertex::move_to(0, 0),
            OutlineVertex::cubic_to(10, 20, 30, 40, 50, 60),
        ];
        let tx = transform_outline(&verts, &m);
        assert_eq!(tx[0], OutlineVertex::move_to(10, -20));
        assert_eq!(tx[1], OutlineVertex::cubic_to(30, 40, 70, 100, 110, 160));

        let mut in_place = verts.clone();
        transform_outline_in_place(&mut in_place, &m);
        assert_eq!(in_place, tx);

        // Scaled offset mode check.
        let scaled = AffineTransform2D::new(2.0, 0.0, 0.0, 3.0, 5.0, 10.0);
        assert_eq!(scaled.transform_xy_offset_mode(1.0, 1.0, false), (7.0, 13.0));
        assert_eq!(scaled.transform_xy_offset_mode(1.0, 1.0, true), (12.0, 33.0));
    }

    #[test]
    fn raw_points_and_simple_glyph_decoder() {
        // Build a synthetic simple glyph with one all-off-curve diamond contour.
        let mut data = Vec::new();
        push_u16(&mut data, 3); // endPtsOfContours[0] = 3 (4 points)
        push_u16(&mut data, 0); // instructionLength = 0
        // Flags: repeat off-curve flag (0) three additional times.
        data.push(GLYF_REPEAT_FLAG);
        data.push(3);
        // X deltas: 50, 50, -50, -50 (all i16)
        for dx in [50i16, 50, -50, -50] {
            push_i16(&mut data, dx);
        }
        // Y deltas: 0, 50, 50, -50 (all i16)
        for dy in [0i16, 50, 50, -50] {
            push_i16(&mut data, dy);
        }
        let verts = decode_simple_glyph(&data, 1).expect("valid simple glyph");
        assert_eq!(verts[0].vertex_type, VertexType::Move);
        // Start is midpoint of first (50,0) and last (0,50) => (25, 25).
        assert_eq!((verts[0].x, verts[0].y), (25, 25));
        assert!(verts[1..].iter().all(|v| v.vertex_type == VertexType::Curve));
        assert_eq!((verts.last().unwrap().x, verts.last().unwrap().y), (25, 25));

        // Short-vector encoding round-trip (rectangle).
        let mut rect = Vec::new();
        push_u16(&mut rect, 3);
        push_u16(&mut rect, 0);
        // 4 on-curve points using short vectors
        rect.push(GLYF_ON_CURVE_POINT | GLYF_X_IS_SAME_OR_POS_SHORT | GLYF_Y_IS_SAME_OR_POS_SHORT); // (0, 0)
        rect.push(GLYF_ON_CURVE_POINT | GLYF_X_SHORT_VECTOR | GLYF_X_IS_SAME_OR_POS_SHORT | GLYF_Y_IS_SAME_OR_POS_SHORT); // (+40, 0)
        rect.push(GLYF_ON_CURVE_POINT | GLYF_X_IS_SAME_OR_POS_SHORT | GLYF_Y_SHORT_VECTOR | GLYF_Y_IS_SAME_OR_POS_SHORT); // (0, +80)
        rect.push(GLYF_ON_CURVE_POINT | GLYF_X_SHORT_VECTOR | GLYF_Y_IS_SAME_OR_POS_SHORT); // (-40, 0)
        rect.push(40); // dx for p1
        rect.push(40); // dx for p3 (negative)
        rect.push(80); // dy for p2
        let rv = decode_simple_glyph(&rect, 1).expect("valid rect");
        assert_eq!(glyph_bounds(&rv), Some(GlyphBoundsI16::new(0, 0, 40, 80)));

        // Contour starting off-curve and ending on-curve: [off0, on1, on2, on3].
        let mixed = raw_points_to_outline_vertices(
            &[
                (50, 100, false),
                (100, 0, true),
                (100, -20, true),
                (0, 0, true),
            ],
            &[3],
        )
        .expect("valid mixed contour");
        assert_eq!(
            mixed,
            vec![
                OutlineVertex::move_to(0, 0),
                OutlineVertex::curve_to(50, 100, 100, 0),
                OutlineVertex::line_to(100, -20),
                OutlineVertex::line_to(0, 0),
            ]
        );

        // Error cases.
        assert!(matches!(
            decode_simple_glyph(&[], -2),
            Err(OutlineError::InvalidContourCount { count: -2 })
        ));
        assert!(matches!(
            decode_simple_glyph(&[0, 0], 1),
            Err(OutlineError::TruncatedData { .. })
        ));
        assert_eq!(decode_simple_glyph(&[], 0).unwrap(), Vec::new());
    }

    #[test]
    fn compound_glyph_parsing_and_composition() {
        // Component 1: glyph 10, word XY args (+100, -50), uniform scale 0.5, more components.
        // Component 2: glyph 11, byte point match (parent=1, child=0), 2x2 matrix, instructions.
        let mut data = Vec::new();
        push_u16(
            &mut data,
            COMP_ARG_1_AND_2_ARE_WORDS
                | COMP_ARGS_ARE_XY_VALUES
                | COMP_WE_HAVE_A_SCALE
                | COMP_MORE_COMPONENTS
                | COMP_ROUND_XY_TO_GRID,
        );
        push_u16(&mut data, 10);
        push_i16(&mut data, 100);
        push_i16(&mut data, -50);
        push_i16(&mut data, 8192); // 0.5 in F2Dot14

        push_u16(
            &mut data,
            COMP_WE_HAVE_A_TWO_BY_TWO | COMP_WE_HAVE_INSTRUCTIONS,
        );
        push_u16(&mut data, 11);
        data.push(1); // parent point idx
        data.push(0); // child point idx
        push_i16(&mut data, 16384); // a = 1.0
        push_i16(&mut data, 0); // b = 0.0
        push_i16(&mut data, 0); // c = 0.0
        push_i16(&mut data, 16384); // d = 1.0

        let (comps, has_ins) = parse_compound_components(&data).expect("valid compound");
        assert!(has_ins);
        assert_eq!(comps.len(), 2);
        assert_eq!(comps[0].glyph_index, 10);
        assert!((comps[0].transform.a - 0.5).abs() < 1e-5);
        assert!((comps[0].transform.d - 0.5).abs() < 1e-5);
        assert_eq!(comps[0].transform.e, 100.0);
        assert_eq!(comps[0].transform.f, -50.0);
        assert!(!comps[1].args_are_xy_values);
        assert_eq!((comps[1].parent_point_index, comps[1].child_point_index), (1, 0));

        let g10 = vec![
            OutlineVertex::move_to(0, 0),
            OutlineVertex::line_to(200, 100),
        ];
        let g11 = vec![
            OutlineVertex::move_to(10, 20),
            OutlineVertex::line_to(30, 40),
        ];
        let composed = compose_compound_glyph(&comps, |idx| match idx {
            10 => Some(g10.clone()),
            11 => Some(g11.clone()),
            _ => None,
        })
        .expect("compose ok");
        assert_eq!(composed.len(), 4);
        // g10 * 0.5 + (100, -50) => (100, -50) -> (200, 0)
        assert_eq!(composed[0], OutlineVertex::move_to(100, -50));
        assert_eq!(composed[1], OutlineVertex::line_to(200, 0));
        // g11 point 0 (10,20) aligned to parent point 1 (200, 0) => offset (190, -20)
        assert_eq!(composed[2], OutlineVertex::move_to(200, 0));
        assert_eq!(composed[3], OutlineVertex::line_to(220, 20));

        // Missing component error.
        let err = compose_compound_glyph(&comps, |_| None);
        assert_eq!(err, Err(OutlineError::MissingComponent { glyph_index: 10 }));

        // Recursive cycle detection.
        let cyclic = vec![CompoundComponent::translated(2, 0.0, 0.0)];
        let cyc_err = compose_compound_glyph_recursive(1, &cyclic, 8, &mut |id| match id {
            2 => Ok(GlyphOutlineSource::Compound(vec![
                CompoundComponent::translated(1, 0.0, 0.0),
            ])),
            _ => Err(OutlineError::MissingComponent { glyph_index: id }),
        });
        assert_eq!(cyc_err, Err(OutlineError::CompoundCycle { glyph_index: 1 }));
    }

    #[test]
    fn contours_winding_edges_and_clipping() {
        let outer = OutlineContour::from_points(
            vec![
                OutlinePoint::new(0.0, 0.0),
                OutlinePoint::new(100.0, 0.0),
                OutlinePoint::new(100.0, 100.0),
                OutlinePoint::new(0.0, 100.0),
            ],
            true,
        );
        let hole = OutlineContour::from_points(
            vec![
                OutlinePoint::new(25.0, 25.0),
                OutlinePoint::new(25.0, 75.0),
                OutlinePoint::new(75.0, 75.0),
                OutlinePoint::new(75.0, 25.0),
            ],
            true,
        );
        assert!(outer.is_ccw());
        assert!(hole.is_cw());
        let contours = vec![outer.clone(), hole];
        assert_eq!(compute_winding_number(&contours, 10.0, 10.0), 1);
        assert_eq!(compute_winding_number(&contours, 50.0, 50.0), 0);
        assert_eq!(compute_winding_number(&contours, -5.0, 50.0), 0);

        let mut rev = outer.clone();
        rev.reverse();
        assert!(rev.is_cw());
        assert!((rev.area() - outer.area()).abs() < 1e-3);

        // Two horizontal edges are skipped; two vertical edges remain.
        let edges = contours_to_edges(&[outer], 1.0, 1.0, 0.0, 0.0, true);
        assert_eq!(edges.len(), 2);
        assert!(edges.iter().all(|e| e.y0 < e.y1));
        let clipped = clip_edges_to_y_band(&edges, -75.0, -25.0);
        assert_eq!(clipped.len(), 2);
        assert!(clipped.iter().all(|e| e.y0 == -75.0 && e.y1 == -25.0));
    }

    #[test]
    fn sort_edges_ins_sort_and_quicksort_all_patterns() {
        // Insertion sort stability check on equal y0 keys.
        let mut eq = vec![
            Edge::new(1.0, 5.0, 1.0, 9.0, false),
            Edge::new(2.0, 5.0, 2.0, 9.0, false),
            Edge::new(3.0, 2.0, 3.0, 9.0, false),
            Edge::new(4.0, 5.0, 4.0, 9.0, false),
        ];
        sort_edges_ins_sort(&mut eq);
        assert!(is_sorted_edges(&eq));
        assert_eq!(eq[0].x0, 3.0);
        assert_eq!([eq[1].x0, eq[2].x0, eq[3].x0], [1.0, 2.0, 4.0]);

        // Test sizes around threshold (0, 1, 12, 13, 14, 64, 512).
        for n in [0usize, 1, 2, 12, 13, 14, 64, 512] {
            let mut rand_edges = deterministic_edges(n, 0xCAFE_BABE_u64 + n as u64);
            let mut expected = rand_edges.clone();
            sort_edges_ins_sort(&mut expected);
            sort_edges_quicksort(&mut rand_edges);
            assert!(is_sorted_edges(&rand_edges), "not sorted for n={n}");
            assert_eq!(
                rand_edges.iter().map(|e| e.y0).collect::<Vec<_>>(),
                expected.iter().map(|e| e.y0).collect::<Vec<_>>(),
                "mismatch for n={n}"
            );
        }

        // All equal keys, reverse sorted, and sawtooth with NaN at end.
        let mut all_eq = vec![Edge::new(0.0, 7.0, 0.0, 9.0, false); 64];
        sort_edges(&mut all_eq);
        assert!(is_sorted_edges(&all_eq));

        let mut rev: Vec<Edge> = (0..128)
            .rev()
            .map(|i| Edge::new(0.0, i as f32, 0.0, i as f32 + 1.0, false))
            .collect();
        sort_edges_quicksort(&mut rev);
        assert!(is_sorted_edges(&rev));
        assert_eq!(rev[0].y0, 0.0);
        assert_eq!(rev[127].y0, 127.0);

        let mut with_duplicates_edge = vec![
            5.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0,
        ]
        .into_iter()
        .map(|y| Edge::new(0.0, y, 0.0, y + 1.0, false))
        .collect::<Vec<_>>();
        sort_edges_quicksort(&mut with_duplicates_edge);
        assert!(is_sorted_edges(&with_duplicates_edge));
        assert_eq!(with_duplicates_edge[10].y0, 1.0);
        assert_eq!(with_duplicates_edge[11].y0, 5.0);
        assert_eq!(with_duplicates_edge[12].y0, 5.0);

        let mut with_nan: Vec<Edge> = (0..20)
            .map(|i| {
                let y = if i == 5 { f32::NAN } else { (20 - i) as f32 };
                Edge::new(0.0, y, 0.0, 100.0, false)
            })
            .collect();
        sort_edges_quicksort(&mut with_nan);
        assert!(is_sorted_edges(&with_nan));
        assert!(with_nan.last().unwrap().y0.is_nan());
    }
}
