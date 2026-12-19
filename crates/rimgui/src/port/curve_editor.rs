// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Interactive spline and easing curve editor widget for `rimgui`.
//!
//! Provides a pure-Rust, zero-dependency curve model, exact evaluators, lookup
//! table (LUT) baking, preset easing curves, undo/redo history, coordinate
//! mapping, hit-testing, and an immediate-mode [`draw_curve_editor`] widget.
//!
//! # Supported curve types
//!
//! - [`CurveType::Linear`] — piecewise linear interpolation.
//! - [`CurveType::CubicBezier`] — cubic Bezier segments solved in `x` with
//!   safeguarded Newton–Raphson + bisection.
//! - [`CurveType::CatmullRom`] — C1-continuous Catmull–Rom spline using
//!   chord-scaled slopes (reproduces straight lines even under non-uniform `x`
//!   spacing).
//! - [`CurveType::Hermite`] — cubic Hermite interpolation driven by explicit
//!   incoming/outgoing tangent vectors (or automatic neighbor slopes).
//! - [`CurveType::Step`] — constant hold (step-left) interpolation.
//!
//! # Quick example
//!
//! ```ignore
//! let mut state = CurveEditorState::from_preset("Easing", CurvePreset::EaseInOut);
//! if draw_curve_editor(&mut ctx, &mut state) {
//!     let mut lut = [0.0_f32; 256];
//!     bake_curve_lut(&state.points, state.curve_type, &mut lut);
//! }
//! ```

use core::f32::consts::PI;
use core::fmt::Write as _;

use crate::context::Context;
use crate::define_flags;
use crate::draw::DrawList;
use crate::types::{
    Col, Color, DrawFlags, FocusedFlags, ItemFlags, Key, MouseButton, MouseCursor, Rect, StackFmt,
    Vec2, Vec4,
};
use crate::widgets::small_button;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default canvas width in pixels.
pub const DEFAULT_CANVAS_WIDTH: f32 = 360.0;

/// Default canvas height in pixels.
pub const DEFAULT_CANVAS_HEIGHT: f32 = 220.0;

/// Default visual radius for control point nodes.
pub const DEFAULT_HANDLE_RADIUS: f32 = 5.5;

/// Default visual radius for Bezier/Hermite tangent handles.
pub const DEFAULT_TANGENT_HANDLE_RADIUS: f32 = 4.0;

/// Default pointer hit-testing radius in pixels.
pub const DEFAULT_HIT_RADIUS: f32 = 10.0;

/// Default number of tessellation segments per curve span when rendering.
pub const DEFAULT_CURVE_SEGMENTS: usize = 32;

/// Default curve stroke thickness in pixels.
pub const DEFAULT_CURVE_THICKNESS: f32 = 2.0;

/// Default maximum number of control points allowed by interactive insertion.
pub const DEFAULT_MAX_POINTS: usize = 64;

/// Default maximum undo history depth.
pub const DEFAULT_MAX_UNDO: usize = 64;

/// Small epsilon guarding against division by zero in segment spans.
const SPAN_EPS: f32 = 1e-6;

/// Small epsilon guarding against vertical tangent slope singularities.
const TANGENT_EPS: f32 = 1e-5;

/// Maximum magnitude allowed when converting a tangent vector into a slope.
const MAX_HERMITE_SLOPE: f32 = 1.0e4;

/// Maximum Newton–Raphson / bisection iterations for cubic Bezier inversion.
const BEZIER_SOLVE_MAX_ITERS: usize = 24;

/// Convergence tolerance for solving `Bx(u) = x` in normalized segment space.
const BEZIER_SOLVE_EPS: f32 = 1e-6;

/// Stack chunk size used when emitting curve polylines without allocation.
const POLYLINE_CHUNK_CAP: usize = 64;

/// Finite-difference step for fallback derivative evaluation.
const DERIVATIVE_EPS: f32 = 1e-4;

/// Default tangent handle length fraction for newly inserted points.
const AUTO_TANGENT_WEIGHT: f32 = 1.0 / 3.0;

// ---------------------------------------------------------------------------
// Core enums and flags
// ---------------------------------------------------------------------------

/// Interpolation mode used between adjacent [`CurvePoint`]s.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CurveType {
    /// Piecewise linear interpolation between consecutive control points.
    Linear = 0,
    /// Cubic Bezier segments with explicit outgoing/incoming control handles.
    #[default]
    CubicBezier = 1,
    /// C1 Catmull–Rom spline interpolating every control point.
    CatmullRom = 2,
    /// Cubic Hermite spline parameterized by explicit or automatic slopes.
    Hermite = 3,
    /// Constant hold step function (`y = p0.y` until `x >= p1.x`).
    Step = 4,
}

impl CurveType {
    /// All supported curve types in UI display order.
    pub const ALL: [Self; 5] = [
        Self::Linear,
        Self::CubicBezier,
        Self::CatmullRom,
        Self::Hermite,
        Self::Step,
    ];

    /// Human-readable name for menus, toolbars, and logs.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::CubicBezier => "Cubic Bezier",
            Self::CatmullRom => "Catmull-Rom",
            Self::Hermite => "Hermite",
            Self::Step => "Step",
        }
    }

    /// Compact toolbar label.
    #[inline]
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::Linear => "Lin",
            Self::CubicBezier => "Bez",
            Self::CatmullRom => "Cat",
            Self::Hermite => "Hrm",
            Self::Step => "Stp",
        }
    }

    /// Returns `true` if this interpolation mode reads per-point tangents.
    #[inline]
    pub const fn uses_tangents(self) -> bool {
        matches!(self, Self::CubicBezier | Self::Hermite)
    }

    /// Returns `true` if interior segments produce smooth curved motion.
    #[inline]
    pub const fn is_smooth(self) -> bool {
        matches!(self, Self::CubicBezier | Self::CatmullRom | Self::Hermite)
    }
}

/// Coupling rule between a [`CurvePoint`]'s incoming and outgoing tangents.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TangentMode {
    /// Incoming and outgoing tangent handles move independently.
    #[default]
    Free = 0,
    /// Tangents share a collinear direction while keeping independent lengths.
    Aligned = 1,
    /// Tangents are collinear with equal length (`in_tangent == -out_tangent`).
    Mirrored = 2,
    /// Tangent slopes are derived automatically from neighboring points.
    Auto = 3,
    /// Zero-slope horizontal tangents (`y == 0`).
    Flat = 4,
}

impl TangentMode {
    /// Human-readable label for tangent mode selectors.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Free => "Free",
            Self::Aligned => "Aligned",
            Self::Mirrored => "Mirrored",
            Self::Auto => "Auto",
            Self::Flat => "Flat",
        }
    }
}

/// Identifies an interactive handle inside a curve editor canvas.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CurveHandle {
    /// Control point node at index `usize`.
    Point(usize),
    /// Incoming tangent handle belonging to point `usize`.
    InTangent(usize),
    /// Outgoing tangent handle belonging to point `usize`.
    OutTangent(usize),
}

impl CurveHandle {
    /// Returns the index of the owning [`CurvePoint`].
    #[inline]
    pub const fn point_index(self) -> usize {
        match self {
            Self::Point(i) | Self::InTangent(i) | Self::OutTangent(i) => i,
        }
    }

    /// Returns `true` if this handle represents a tangent arm rather than a node.
    #[inline]
    pub const fn is_tangent(self) -> bool {
        matches!(self, Self::InTangent(_) | Self::OutTangent(_))
    }
}

define_flags! {
    /// Behavior and display flags for [`draw_curve_editor`].
    pub struct CurveEditorFlags(u32) {
        /// No optional decorations or editing behaviors enabled.
        const NONE = 0;
        /// Draw major and minor background grid lines.
        const SHOW_GRID = 1 << 0;
        /// Draw tangent arms and handles when the active curve type uses tangents.
        const SHOW_TANGENTS = 1 << 1;
        /// Show compact curve type, preset, and undo/redo toolbar above the canvas.
        const SHOW_TOOLBAR = 1 << 2;
        /// Draw numeric domain bounds along the canvas edges.
        const SHOW_AXIS_LABELS = 1 << 3;
        /// Draw an animated playhead indicator when `CurveEditorState::playhead_t` is set.
        const SHOW_PREVIEW_PLAYHEAD = 1 << 4;
        /// Show live `(x, y)` readout of the hovered or selected point.
        const SHOW_READOUT = 1 << 5;
        /// Snap dragged control points to the configured grid step.
        const SNAP_TO_GRID = 1 << 6;
        /// Keep the first and last control points pinned to `domain_min.x` / `domain_max.x`.
        const LOCK_ENDPOINTS_X = 1 << 7;
        /// Clamp dragged point `y` values to `[domain_min.y, domain_max.y]`.
        const CLAMP_Y_TO_DOMAIN = 1 << 8;
        /// Allow inserting points via double-click and removing via right-click or Delete.
        const ALLOW_ADD_DELETE = 1 << 9;
        /// Disable all interactive edits while keeping rendering and hover readout active.
        const READ_ONLY = 1 << 10;
        /// Draw subtle translucent shading between the curve and the `y = 0` baseline.
        const SHOW_AREA_FILL = 1 << 11;
        /// Draw a faint diagonal guide from `(domain_min.x, domain_min.y)` to `(domain_max.x, domain_max.y)`.
        const SHOW_DIAGONAL_GUIDE = 1 << 12;
        /// Standard interactive editor configuration.
        const DEFAULT = Self::SHOW_GRID.0
            | Self::SHOW_TANGENTS.0
            | Self::SHOW_TOOLBAR.0
            | Self::SHOW_AXIS_LABELS.0
            | Self::SHOW_PREVIEW_PLAYHEAD.0
            | Self::SHOW_READOUT.0
            | Self::LOCK_ENDPOINTS_X.0
            | Self::ALLOW_ADD_DELETE.0
            | Self::SHOW_AREA_FILL.0
            | Self::SHOW_DIAGONAL_GUIDE.0;
    }
}

// ---------------------------------------------------------------------------
// CurvePoint
// ---------------------------------------------------------------------------

/// A single control point along a curve in domain coordinates.
///
/// Tangent vectors (`in_tangent`, `out_tangent`) are stored relative to `pos`:
///
/// - For [`CurveType::CubicBezier`], the segment `[p0, p1]` uses absolute
///   control points `p0.pos + p0.out_tangent` and `p1.pos + p1.in_tangent`.
/// - For [`CurveType::Hermite`], the segment slope is derived from
///   `tangent.y / tangent.x` (guarded safely against zero `x`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CurvePoint {
    /// Control point position `(x, y)` in domain space.
    pub pos: Vec2,
    /// Incoming tangent offset relative to `pos`.
    pub in_tangent: Vec2,
    /// Outgoing tangent offset relative to `pos`.
    pub out_tangent: Vec2,
    /// Coupling mode applied when editing handles interactively.
    pub tangent_mode: TangentMode,
    /// When `true`, interactive dragging and deletion ignore this point.
    pub locked: bool,
}

impl Default for CurvePoint {
    fn default() -> Self {
        Self::new(0.0, 0.0)
    }
}

impl CurvePoint {
    /// Creates a point at `(x, y)` with symmetric horizontal default tangents.
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self {
            pos: Vec2::new(x, y),
            in_tangent: Vec2::new(-0.1, 0.0),
            out_tangent: Vec2::new(0.1, 0.0),
            tangent_mode: TangentMode::Free,
            locked: false,
        }
    }

    /// Creates a point with explicit relative incoming and outgoing tangents.
    #[inline]
    pub const fn with_tangents(x: f32, y: f32, in_tangent: Vec2, out_tangent: Vec2) -> Self {
        Self {
            pos: Vec2::new(x, y),
            in_tangent,
            out_tangent,
            tangent_mode: TangentMode::Free,
            locked: false,
        }
    }

    /// Returns a copy with the specified [`TangentMode`].
    #[inline]
    pub const fn with_mode(mut self, mode: TangentMode) -> Self {
        self.tangent_mode = mode;
        self
    }

    /// Returns a copy with the specified lock flag.
    #[inline]
    pub const fn with_locked(mut self, locked: bool) -> Self {
        self.locked = locked;
        self
    }

    /// Absolute domain position of the incoming tangent handle.
    #[inline]
    pub fn in_handle_pos(self) -> Vec2 {
        self.pos + self.in_tangent
    }

    /// Absolute domain position of the outgoing tangent handle.
    #[inline]
    pub fn out_handle_pos(self) -> Vec2 {
        self.pos + self.out_tangent
    }

    /// Moves the incoming tangent handle to `world_pos` and enforces
    /// `self.tangent_mode`. Incoming Bezier handles are constrained to `x <= 0`.
    pub fn set_in_handle_pos(&mut self, world_pos: Vec2) {
        let mut t = world_pos - self.pos;
        if t.x > 0.0 {
            t.x = 0.0;
        }
        self.in_tangent = sanitize_vec2(t);
        self.enforce_tangent_mode(false);
    }

    /// Moves the outgoing tangent handle to `world_pos` and enforces
    /// `self.tangent_mode`. Outgoing Bezier handles are constrained to `x >= 0`.
    pub fn set_out_handle_pos(&mut self, world_pos: Vec2) {
        let mut t = world_pos - self.pos;
        if t.x < 0.0 {
            t.x = 0.0;
        }
        self.out_tangent = sanitize_vec2(t);
        self.enforce_tangent_mode(true);
    }

    /// Applies `self.tangent_mode` constraints after modifying either handle.
    pub fn enforce_tangent_mode(&mut self, edited_out: bool) {
        match self.tangent_mode {
            TangentMode::Free | TangentMode::Auto => {}
            TangentMode::Flat => {
                self.in_tangent.y = 0.0;
                self.out_tangent.y = 0.0;
            }
            TangentMode::Mirrored => {
                if edited_out {
                    self.in_tangent = -self.out_tangent;
                } else {
                    self.out_tangent = -self.in_tangent;
                }
            }
            TangentMode::Aligned => {
                if edited_out {
                    let len = self.in_tangent.length();
                    let dir = self.out_tangent.normalized_or_zero();
                    if dir != Vec2::ZERO && len > 0.0 {
                        self.in_tangent = -dir * len;
                    }
                } else {
                    let len = self.out_tangent.length();
                    let dir = self.in_tangent.normalized_or_zero();
                    if dir != Vec2::ZERO && len > 0.0 {
                        self.out_tangent = -dir * len;
                    }
                }
            }
        }
    }

    /// Computes the incoming Hermite slope `dy/dx` safely bounded to finite values.
    #[inline]
    pub fn in_slope(self) -> f32 {
        tangent_to_slope(self.in_tangent)
    }

    /// Computes the outgoing Hermite slope `dy/dx` safely bounded to finite values.
    #[inline]
    pub fn out_slope(self) -> f32 {
        tangent_to_slope(self.out_tangent)
    }

    /// Clamps `self.pos` into the supplied domain rectangle.
    #[inline]
    pub fn clamp_to_domain(&mut self, dmin: Vec2, dmax: Vec2) {
        let lo = dmin.min(dmax);
        let hi = dmin.max(dmax);
        self.pos = self.pos.clamp(lo, hi);
    }

    /// Replaces any NaN or infinite coordinates with finite zeros.
    #[inline]
    pub fn sanitize(&mut self) {
        self.pos = sanitize_vec2(self.pos);
        self.in_tangent = sanitize_vec2(self.in_tangent);
        self.out_tangent = sanitize_vec2(self.out_tangent);
    }
}

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn sanitize_vec2(v: Vec2) -> Vec2 {
    Vec2::new(sanitize_f32(v.x), sanitize_f32(v.y))
}

#[inline]
fn tangent_to_slope(t: Vec2) -> f32 {
    if !t.x.is_finite() || !t.y.is_finite() || t.x.abs() <= TANGENT_EPS {
        return 0.0;
    }
    (t.y / t.x).clamp(-MAX_HERMITE_SLOPE, MAX_HERMITE_SLOPE)
}

#[inline]
fn clamp_f32_ordered(v: f32, a: f32, b: f32) -> f32 {
    v.clamp(a.min(b), a.max(b))
}

// ---------------------------------------------------------------------------
// CurvePreset & analytical easing reference curves
// ---------------------------------------------------------------------------

/// Built-in easing and motion presets for quick curve initialization.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CurvePreset {
    /// Constant velocity straight line `y = x`.
    Linear = 0,
    /// Slow start, accelerating into the end (`t^3`).
    EaseIn = 1,
    /// Fast start, decelerating cleanly to rest (`1 - (1 - t)^3`).
    EaseOut = 2,
    /// Smooth acceleration and deceleration (cubic S-curve).
    #[default]
    EaseInOut = 3,
    /// Gravity-like bounce settle onto `y = 1`.
    Bounce = 4,
    /// Underdamped elastic oscillation settling at `y = 1`.
    Elastic = 5,
    /// Critically/lightly damped harmonic spring with overshoot.
    Spring = 6,
}

impl CurvePreset {
    /// All presets in toolbar order.
    pub const ALL: [Self; 7] = [
        Self::Linear,
        Self::EaseIn,
        Self::EaseOut,
        Self::EaseInOut,
        Self::Bounce,
        Self::Elastic,
        Self::Spring,
    ];

    /// Human-readable display name.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::EaseIn => "Ease In",
            Self::EaseOut => "Ease Out",
            Self::EaseInOut => "Ease In/Out",
            Self::Bounce => "Bounce",
            Self::Elastic => "Elastic",
            Self::Spring => "Spring",
        }
    }

    /// Compact toolbar button label.
    #[inline]
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::Linear => "Lin",
            Self::EaseIn => "In",
            Self::EaseOut => "Out",
            Self::EaseInOut => "InOut",
            Self::Bounce => "Bnc",
            Self::Elastic => "Ela",
            Self::Spring => "Spr",
        }
    }

    /// Recommended [`CurveType`] paired with this preset.
    #[inline]
    pub const fn curve_type(self) -> CurveType {
        match self {
            Self::Linear => CurveType::Linear,
            Self::EaseIn | Self::EaseOut | Self::EaseInOut => CurveType::CubicBezier,
            Self::Bounce => CurveType::Hermite,
            Self::Elastic | Self::Spring => CurveType::CatmullRom,
        }
    }

    /// Recommended Y domain `(y_min, y_max)` so overshoot presets stay visible.
    #[inline]
    pub const fn recommended_y_domain(self) -> (f32, f32) {
        match self {
            Self::Elastic => (-0.4, 1.4),
            Self::Spring => (0.0, 1.3),
            Self::Linear
            | Self::EaseIn
            | Self::EaseOut
            | Self::EaseInOut
            | Self::Bounce => (0.0, 1.0),
        }
    }

    /// Builds normalized `[0, 1]` control points approximating this preset.
    pub fn build_points(self) -> Vec<CurvePoint> {
        match self {
            Self::Linear => vec![
                CurvePoint::with_tangents(0.0, 0.0, Vec2::ZERO, Vec2::new(0.25, 0.25)),
                CurvePoint::with_tangents(1.0, 1.0, Vec2::new(-0.25, -0.25), Vec2::ZERO),
            ],
            // CSS-style cubic-bezier(0.55, 0.0, 1.0, 0.45)
            Self::EaseIn => vec![
                CurvePoint::with_tangents(0.0, 0.0, Vec2::ZERO, Vec2::new(0.55, 0.0)),
                CurvePoint::with_tangents(1.0, 1.0, Vec2::new(0.0, -0.55), Vec2::ZERO),
            ],
            // CSS-style cubic-bezier(0.0, 0.55, 0.45, 1.0)
            Self::EaseOut => vec![
                CurvePoint::with_tangents(0.0, 0.0, Vec2::ZERO, Vec2::new(0.0, 0.55)),
                CurvePoint::with_tangents(1.0, 1.0, Vec2::new(-0.55, 0.0), Vec2::ZERO),
            ],
            // Smooth symmetric S-curve cubic-bezier(0.42, 0.0, 0.58, 1.0)
            Self::EaseInOut => vec![
                CurvePoint::with_tangents(0.0, 0.0, Vec2::ZERO, Vec2::new(0.42, 0.0)),
                CurvePoint::with_tangents(1.0, 1.0, Vec2::new(-0.42, 0.0), Vec2::ZERO),
            ],
            // Piecewise parabolic bounce-out with cusp rebounds at x = 4/11, 8/11, 10/11.
            // Exact derivative of 7.5625 * u^2 is 15.125 * u.
            Self::Bounce => {
                let n1 = 7.5625_f32;
                let s = 2.0 * n1;
                let t1 = 1.0 / 2.75; // ~0.3636
                let t2 = 2.0 / 2.75; // ~0.7273
                let t3 = 2.5 / 2.75; // ~0.9091
                let h1 = 0.75_f32;
                let h2 = 0.9375_f32;
                let h3 = 0.984_375_f32;

                let p0 = CurvePoint::with_tangents(
                    0.0,
                    0.0,
                    Vec2::ZERO,
                    Vec2::new(0.1, 0.0),
                );
                let p1 = CurvePoint::with_tangents(
                    t1,
                    1.0,
                    Vec2::new(-0.1, -0.1 * (s * t1)),
                    Vec2::new(0.1, 0.1 * (-s * (0.5 / 2.75))),
                );
                let p1_mid = CurvePoint::with_tangents(
                    (t1 + t2) * 0.5,
                    h1,
                    Vec2::new(-0.08, 0.0),
                    Vec2::new(0.08, 0.0),
                );
                let p2 = CurvePoint::with_tangents(
                    t2,
                    1.0,
                    Vec2::new(-0.08, -0.08 * (s * (0.5 / 2.75))),
                    Vec2::new(0.05, 0.05 * (-s * (0.25 / 2.75))),
                );
                let p2_mid = CurvePoint::with_tangents(
                    (t2 + t3) * 0.5,
                    h2,
                    Vec2::new(-0.05, 0.0),
                    Vec2::new(0.05, 0.0),
                );
                let p3 = CurvePoint::with_tangents(
                    t3,
                    1.0,
                    Vec2::new(-0.04, -0.04 * (s * (0.25 / 2.75))),
                    Vec2::new(0.03, 0.03 * (-s * (0.125 / 2.75))),
                );
                let p3_mid = CurvePoint::with_tangents(
                    (t3 + 1.0) * 0.5,
                    h3,
                    Vec2::new(-0.025, 0.0),
                    Vec2::new(0.025, 0.0),
                );
                let p4 = CurvePoint::with_tangents(
                    1.0,
                    1.0,
                    Vec2::new(-0.02, -0.02 * (s * (0.125 / 2.75))),
                    Vec2::ZERO,
                );
                vec![p0, p1, p1_mid, p2, p2_mid, p3, p3_mid, p4]
            }
            // Sampled damped elastic-out curve through extrema so Catmull-Rom reproduces oscillations.
            Self::Elastic => {
                const SAMPLES: usize = 13;
                let mut pts = Vec::with_capacity(SAMPLES);
                for i in 0..SAMPLES {
                    let t = i as f32 / (SAMPLES - 1) as f32;
                    let y = eval_preset_easing(Self::Elastic, t);
                    pts.push(CurvePoint::new(t, y).with_mode(TangentMode::Auto));
                }
                pts
            }
            // Sampled lightly damped harmonic spring with overshoot around 1.0.
            Self::Spring => {
                const SAMPLES: usize = 11;
                let mut pts = Vec::with_capacity(SAMPLES);
                for i in 0..SAMPLES {
                    let t = i as f32 / (SAMPLES - 1) as f32;
                    let y = eval_preset_easing(Self::Spring, t);
                    pts.push(CurvePoint::new(t, y).with_mode(TangentMode::Auto));
                }
                pts
            }
        }
    }

    /// Replaces `state`'s curve type, points, and (optionally expanded) Y domain
    /// with this preset. Records an undo snapshot if points/type changed.
    pub fn apply_to(self, state: &mut CurveEditorState) {
        state.push_undo_snapshot();
        state.curve_type = self.curve_type();
        state.points = self.build_points();
        let (y_min, y_max) = self.recommended_y_domain();
        state.domain_min = Vec2::new(0.0, y_min);
        state.domain_max = Vec2::new(1.0, y_max);
        state.selected_point = Some(0);
        state.active_handle = None;
        state.hovered_handle = None;
        state.last_preset = Some(self);
        state.dirty = true;
    }
}

/// Evaluates the exact analytical easing reference curve for `preset` at `t` in `[0, 1]`.
pub fn eval_preset_easing(preset: CurvePreset, t: f32) -> f32 {
    if !t.is_finite() {
        return 0.0;
    }
    let u = t.clamp(0.0, 1.0);
    match preset {
        CurvePreset::Linear => u,
        CurvePreset::EaseIn => u * u * u,
        CurvePreset::EaseOut => {
            let inv = 1.0 - u;
            1.0 - inv * inv * inv
        }
        CurvePreset::EaseInOut => {
            if u < 0.5 {
                4.0 * u * u * u
            } else {
                let k = -2.0 * u + 2.0;
                1.0 - (k * k * k) * 0.5
            }
        }
        CurvePreset::Bounce => eval_bounce_out(u),
        CurvePreset::Elastic => eval_elastic_out(u),
        CurvePreset::Spring => eval_spring(u),
    }
}

#[inline]
fn eval_bounce_out(mut x: f32) -> f32 {
    const N1: f32 = 7.5625;
    const D1: f32 = 2.75;
    if x < 1.0 / D1 {
        N1 * x * x
    } else if x < 2.0 / D1 {
        x -= 1.5 / D1;
        N1 * x * x + 0.75
    } else if x < 2.5 / D1 {
        x -= 2.25 / D1;
        N1 * x * x + 0.9375
    } else {
        x -= 2.625 / D1;
        N1 * x * x + 0.984_375
    }
}

#[inline]
fn eval_elastic_out(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let decay = 2.0_f32.powf(-10.0 * x);
    let freq = (x * 10.0 - 0.75) * (2.0 * PI / 3.0);
    decay * freq.sin() + 1.0
}

/// Damped harmonic spring response starting at `0.0` with zero velocity and
/// settling cleanly to `1.0` at `x = 1.0`.
#[inline]
fn eval_spring(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    // Underdamped step response: zeta = 0.42, omega_n = 11.0
    const ZETA: f32 = 0.42;
    const OMEGA_N: f32 = 11.0;
    let omega_d = OMEGA_N * (1.0 - ZETA * ZETA).sqrt();
    let decay = (-ZETA * OMEGA_N * x).exp();
    let raw = 1.0 - decay * ((omega_d * x).cos() + (ZETA / (1.0 - ZETA * ZETA).sqrt()) * (omega_d * x).sin());
    // Smooth tiny tail residual (~0.004) linearly to guarantee exact 1.0 at x = 1.0.
    let end_decay = (-ZETA * OMEGA_N).exp();
    let end_raw =
        1.0 - end_decay * (omega_d.cos() + (ZETA / (1.0 - ZETA * ZETA).sqrt()) * omega_d.sin());
    if end_raw.abs() > SPAN_EPS {
        raw / end_raw
    } else {
        raw
    }
}

// ---------------------------------------------------------------------------
// Curve sorting, sampling, derivatives, and LUT baking (zero allocations)
// ---------------------------------------------------------------------------

/// Sorts control points in ascending `pos.x` order using a stable sort so
/// duplicate `x` coordinates preserve their authored step order.
pub fn sort_curve_points(points: &mut [CurvePoint]) {
    points.sort_by(|a, b| {
        let ax = sanitize_f32(a.pos.x);
        let bx = sanitize_f32(b.pos.x);
        ax.total_cmp(&bx)
    });
}

/// Evaluates `points` with `curve_type` at domain coordinate `x`.
///
/// Assumes `points` are sorted by ascending `pos.x` (guaranteed by
/// [`CurveEditorState`] and [`sort_curve_points`]). Performs zero allocations
/// and returns safe finite values for empty slices, degenerate spans, and
/// non-finite `x`.
pub fn sample_curve(points: &[CurvePoint], curve_type: CurveType, x: f32) -> f32 {
    let n = points.len();
    if n == 0 {
        return 0.0;
    }
    if x.is_nan() {
        return 0.0;
    }
    let first = points[0];
    if n == 1 || x <= first.pos.x {
        return sanitize_f32(first.pos.y);
    }
    let last = points[n - 1];
    if x >= last.pos.x {
        return sanitize_f32(last.pos.y);
    }

    let seg = find_segment_index(points, x);
    let p0 = points[seg];
    let p1 = points[seg + 1];
    let dx = p1.pos.x - p0.pos.x;

    // Duplicate X acts as an instantaneous step jump.
    if dx.abs() <= SPAN_EPS {
        return sanitize_f32(if x < p1.pos.x { p0.pos.y } else { p1.pos.y });
    }

    let val = match curve_type {
        CurveType::Linear => {
            let u = ((x - p0.pos.x) / dx).clamp(0.0, 1.0);
            p0.pos.y + (p1.pos.y - p0.pos.y) * u
        }
        CurveType::Step => {
            if x < p1.pos.x {
                p0.pos.y
            } else {
                p1.pos.y
            }
        }
        CurveType::CubicBezier => sample_cubic_bezier_segment(p0, p1, x),
        CurveType::CatmullRom => {
            let (m0, m1) = catmull_rom_slopes(points, seg);
            let u = ((x - p0.pos.x) / dx).clamp(0.0, 1.0);
            eval_hermite_basis(p0.pos.y, m0 * dx, p1.pos.y, m1 * dx, u)
        }
        CurveType::Hermite => {
            let (auto_m0, auto_m1) = catmull_rom_slopes(points, seg);
            let m0 = match p0.tangent_mode {
                TangentMode::Auto => auto_m0,
                TangentMode::Flat => 0.0,
                TangentMode::Free | TangentMode::Aligned | TangentMode::Mirrored => p0.out_slope(),
            };
            let m1 = match p1.tangent_mode {
                TangentMode::Auto => auto_m1,
                TangentMode::Flat => 0.0,
                TangentMode::Free | TangentMode::Aligned | TangentMode::Mirrored => p1.in_slope(),
            };
            let u = ((x - p0.pos.x) / dx).clamp(0.0, 1.0);
            eval_hermite_basis(p0.pos.y, m0 * dx, p1.pos.y, m1 * dx, u)
        }
    };

    sanitize_f32(val)
}

/// Estimates or computes the derivative `dy/dx` of the curve at domain coordinate `x`.
pub fn sample_curve_derivative(points: &[CurvePoint], curve_type: CurveType, x: f32) -> f32 {
    let n = points.len();
    if n < 2 || !x.is_finite() {
        return 0.0;
    }
    if x <= points[0].pos.x || x >= points[n - 1].pos.x {
        return 0.0;
    }

    let seg = find_segment_index(points, x);
    let p0 = points[seg];
    let p1 = points[seg + 1];
    let dx = p1.pos.x - p0.pos.x;
    if dx.abs() <= SPAN_EPS {
        return 0.0;
    }

    match curve_type {
        CurveType::Linear => sanitize_f32((p1.pos.y - p0.pos.y) / dx),
        CurveType::Step => 0.0,
        CurveType::CatmullRom => {
            let (m0, m1) = catmull_rom_slopes(points, seg);
            let u = ((x - p0.pos.x) / dx).clamp(0.0, 1.0);
            sanitize_f32(eval_hermite_derivative(p0.pos.y, m0 * dx, p1.pos.y, m1 * dx, u) / dx)
        }
        CurveType::Hermite => {
            let (auto_m0, auto_m1) = catmull_rom_slopes(points, seg);
            let m0 = match p0.tangent_mode {
                TangentMode::Auto => auto_m0,
                TangentMode::Flat => 0.0,
                TangentMode::Free | TangentMode::Aligned | TangentMode::Mirrored => p0.out_slope(),
            };
            let m1 = match p1.tangent_mode {
                TangentMode::Auto => auto_m1,
                TangentMode::Flat => 0.0,
                TangentMode::Free | TangentMode::Aligned | TangentMode::Mirrored => p1.in_slope(),
            };
            let u = ((x - p0.pos.x) / dx).clamp(0.0, 1.0);
            sanitize_f32(eval_hermite_derivative(p0.pos.y, m0 * dx, p1.pos.y, m1 * dx, u) / dx)
        }
        CurveType::CubicBezier => {
            let lo_x = points[0].pos.x;
            let hi_x = points[n - 1].pos.x;
            let x0 = (x - DERIVATIVE_EPS).max(lo_x);
            let x1 = (x + DERIVATIVE_EPS).min(hi_x);
            let h = x1 - x0;
            if h <= SPAN_EPS {
                return 0.0;
            }
            let y0 = sample_curve(points, curve_type, x0);
            let y1 = sample_curve(points, curve_type, x1);
            sanitize_f32((y1 - y0) / h)
        }
    }
}

/// Bakes the curve evenly across `[first.pos.x, last.pos.x]` (or `[0, 1]` when
/// fewer than two points exist) into the caller-supplied LUT buffer `out`.
///
/// Zero heap allocations. For `out.len() == 1`, writes the sample at `x = 0`
/// (or `first.pos.x`).
pub fn bake_curve_lut(points: &[CurvePoint], curve_type: CurveType, out: &mut [f32]) {
    let len = out.len();
    if len == 0 {
        return;
    }
    let (x_min, x_max) = if points.len() >= 2 {
        (points[0].pos.x, points[points.len() - 1].pos.x)
    } else if points.len() == 1 {
        (points[0].pos.x, points[0].pos.x)
    } else {
        (0.0, 1.0)
    };
    bake_curve_lut_range(points, curve_type, x_min, x_max, out);
}

/// Bakes the curve evenly across an explicit domain range `[x_min, x_max]` into `out`.
pub fn bake_curve_lut_range(
    points: &[CurvePoint],
    curve_type: CurveType,
    x_min: f32,
    x_max: f32,
    out: &mut [f32],
) {
    let len = out.len();
    if len == 0 {
        return;
    }
    if len == 1 {
        out[0] = sample_curve(points, curve_type, x_min);
        return;
    }
    let inv = 1.0 / (len - 1) as f32;
    let span = x_max - x_min;
    for (i, slot) in out.iter_mut().enumerate() {
        let x = x_min + span * (i as f32 * inv);
        *slot = sample_curve(points, curve_type, x);
    }
}

/// Convenience helper allocating and returning a baked LUT of length `sample_count`.
pub fn bake_curve_lut_vec(
    points: &[CurvePoint],
    curve_type: CurveType,
    sample_count: usize,
) -> Vec<f32> {
    let mut lut = vec![0.0_f32; sample_count];
    bake_curve_lut(points, curve_type, &mut lut);
    lut
}

/// Samples a previously baked LUT at normalized parameter `t` in `[0, 1]` using
/// linear interpolation between adjacent entries.
#[inline]
pub fn evaluate_lut(lut: &[f32], t: f32) -> f32 {
    let len = lut.len();
    if len == 0 || t.is_nan() {
        return 0.0;
    }
    if len == 1 || t <= 0.0 {
        return sanitize_f32(lut[0]);
    }
    if t >= 1.0 {
        return sanitize_f32(lut[len - 1]);
    }
    let scaled = t * (len - 1) as f32;
    let idx = scaled.floor() as usize;
    if idx + 1 >= len {
        return sanitize_f32(lut[len - 1]);
    }
    let frac = scaled - idx as f32;
    sanitize_f32(lut[idx] + (lut[idx + 1] - lut[idx]) * frac)
}

/// Finds segment index `i` such that `points[i].pos.x <= x < points[i + 1].pos.x`
/// (returning the last valid segment `len - 2` when `x` hits the end boundary).
#[inline]
fn find_segment_index(points: &[CurvePoint], x: f32) -> usize {
    debug_assert!(points.len() >= 2);
    let last_seg = points.len() - 2;
    let mut lo = 0_usize;
    let mut hi = points.len() - 1;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if points[mid].pos.x <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo.min(last_seg)
}

/// Computes chord-scaled Catmull–Rom slopes `(m0, m1)` for segment `[seg, seg + 1]`.
///
/// Matches classic uniform Catmull–Rom when knot spacing is uniform, reproduces
/// linear functions exactly under non-uniform spacing, and preserves C1
/// continuity across interior knots.
fn catmull_rom_slopes(points: &[CurvePoint], seg: usize) -> (f32, f32) {
    let n = points.len();
    let p0 = points[seg];
    let p1 = points[seg + 1];
    let secant = safe_slope(p0.pos, p1.pos);

    let m0 = if seg == 0 {
        secant
    } else {
        let pm1 = points[seg - 1];
        safe_slope(pm1.pos, p1.pos)
    };

    let m1 = if seg + 2 >= n {
        secant
    } else {
        let p2 = points[seg + 2];
        safe_slope(p0.pos, p2.pos)
    };

    (m0, m1)
}

#[inline]
fn safe_slope(a: Vec2, b: Vec2) -> f32 {
    let dx = b.x - a.x;
    if dx.abs() <= SPAN_EPS {
        0.0
    } else {
        ((b.y - a.y) / dx).clamp(-MAX_HERMITE_SLOPE, MAX_HERMITE_SLOPE)
    }
}

/// Evaluates the cubic Hermite basis on normalized `u` in `[0, 1]`.
#[inline]
fn eval_hermite_basis(y0: f32, t0: f32, y1: f32, t1: f32, u: f32) -> f32 {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    h00 * y0 + h10 * t0 + h01 * y1 + h11 * t1
}

/// Derivative of [`eval_hermite_basis`] with respect to `u`.
#[inline]
fn eval_hermite_derivative(y0: f32, t0: f32, y1: f32, t1: f32, u: f32) -> f32 {
    let u2 = u * u;
    let dh00 = 6.0 * u2 - 6.0 * u;
    let dh10 = 3.0 * u2 - 4.0 * u + 1.0;
    let dh01 = -6.0 * u2 + 6.0 * u;
    let dh11 = 3.0 * u2 - 2.0 * u;
    dh00 * y0 + dh10 * t0 + dh01 * y1 + dh11 * t1
}

/// Evaluates a 1D cubic Bezier polynomial with endpoints `(a, d)` and interior
/// control values `(b, c)` at parameter `u`.
#[inline]
fn eval_bezier_1d(a: f32, b: f32, c: f32, d: f32, u: f32) -> f32 {
    let v = 1.0 - u;
    let v2 = v * v;
    let u2 = u * u;
    v2 * v * a + 3.0 * v2 * u * b + 3.0 * v * u2 * c + u2 * u * d
}

/// Derivative of [`eval_bezier_1d`] with respect to `u`.
#[inline]
fn eval_bezier_1d_deriv(a: f32, b: f32, c: f32, d: f32, u: f32) -> f32 {
    let v = 1.0 - u;
    3.0 * v * v * (b - a) + 6.0 * v * u * (c - b) + 3.0 * u * u * (d - c)
}

/// Solves `Bx(u) = x` using safeguarded Newton–Raphson with bisection fallback
/// and evaluates `By(u)`.
fn sample_cubic_bezier_segment(p0: CurvePoint, p1: CurvePoint, x: f32) -> f32 {
    let x0 = p0.pos.x;
    let x3 = p1.pos.x;
    let c1 = p0.pos + p0.out_tangent;
    let c2 = p1.pos + p1.in_tangent;
    let x1 = clamp_f32_ordered(c1.x, x0, x3);
    let x2 = clamp_f32_ordered(c2.x, x0, x3);
    let y0 = p0.pos.y;
    let y1 = c1.y;
    let y2 = c2.y;
    let y3 = p1.pos.y;

    let target_x = clamp_f32_ordered(x, x0, x3);
    let span = x3 - x0;
    if span <= SPAN_EPS {
        return y0;
    }

    // Initial guess from linear interpolation.
    let mut lo = 0.0_f32;
    let mut hi = 1.0_f32;
    let mut u = ((target_x - x0) / span).clamp(0.0, 1.0);
    let tol = BEZIER_SOLVE_EPS * span.max(1.0);

    for _ in 0..BEZIER_SOLVE_MAX_ITERS {
        let bx = eval_bezier_1d(x0, x1, x2, x3, u);
        let err = bx - target_x;
        if err.abs() <= tol {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }

        let dbx = eval_bezier_1d_deriv(x0, x1, x2, x3, u);
        let next = if dbx.abs() > TANGENT_EPS {
            u - err / dbx
        } else {
            (lo + hi) * 0.5
        };

        // Keep the iterate strictly inside the active bisection bracket.
        if next.is_finite() && next > lo && next < hi {
            u = next;
        } else {
            u = (lo + hi) * 0.5;
        }
    }

    eval_bezier_1d(y0, y1, y2, y3, u.clamp(0.0, 1.0))
}

/// Evaluates a 2D point on a cubic Bezier segment at parametric `u` in `[0, 1]`.
#[inline]
pub fn eval_cubic_bezier_2d(p0: CurvePoint, p1: CurvePoint, u: f32) -> Vec2 {
    let c1 = p0.pos + p0.out_tangent;
    let c2 = p1.pos + p1.in_tangent;
    Vec2::new(
        eval_bezier_1d(p0.pos.x, c1.x, c2.x, p1.pos.x, u),
        eval_bezier_1d(p0.pos.y, c1.y, c2.y, p1.pos.y, u),
    )
}

// ---------------------------------------------------------------------------
// Configuration, theme colors, and undo snapshot
// ---------------------------------------------------------------------------

/// Grid division and snapping configuration for the curve editor canvas.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CurveGridConfig {
    /// Number of major vertical grid cells across the X domain.
    pub major_x: u32,
    /// Number of major horizontal grid cells across the Y domain.
    pub major_y: u32,
    /// Subdivisions per major grid cell (set to `0` or `1` to hide minor lines).
    pub minor_subdivs: u32,
    /// Horizontal snapping interval used when `SNAP_TO_GRID` or Shift is active.
    pub snap_step_x: f32,
    /// Vertical snapping interval used when `SNAP_TO_GRID` or Shift is active.
    pub snap_step_y: f32,
}

impl Default for CurveGridConfig {
    fn default() -> Self {
        Self {
            major_x: 4,
            major_y: 4,
            minor_subdivs: 2,
            snap_step_x: 0.05,
            snap_step_y: 0.05,
        }
    }
}

/// Explicit packed RGBA8 (`IM_COL32`) color palette for the curve editor.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CurveColors {
    pub bg: u32,
    pub border: u32,
    pub grid_major: u32,
    pub grid_minor: u32,
    pub axis: u32,
    pub diagonal_guide: u32,
    pub curve: u32,
    pub curve_fill: u32,
    pub tangent_line: u32,
    pub tangent_handle: u32,
    pub tangent_handle_active: u32,
    pub point: u32,
    pub point_selected: u32,
    pub point_hovered: u32,
    pub point_locked: u32,
    pub point_outline: u32,
    pub playhead: u32,
    pub crosshair: u32,
    pub text: u32,
    pub text_dim: u32,
}

impl Default for CurveColors {
    fn default() -> Self {
        Self {
            bg: Color::from_rgba(24, 26, 32, 255).to_u32(),
            border: Color::from_rgba(84, 92, 110, 255).to_u32(),
            grid_major: Color::from_rgba(68, 74, 88, 180).to_u32(),
            grid_minor: Color::from_rgba(44, 48, 58, 140).to_u32(),
            axis: Color::from_rgba(128, 140, 165, 220).to_u32(),
            diagonal_guide: Color::from_rgba(110, 120, 140, 90).to_u32(),
            curve: Color::from_rgba(92, 188, 255, 255).to_u32(),
            curve_fill: Color::from_rgba(92, 188, 255, 38).to_u32(),
            tangent_line: Color::from_rgba(220, 180, 90, 200).to_u32(),
            tangent_handle: Color::from_rgba(235, 195, 95, 255).to_u32(),
            tangent_handle_active: Color::from_rgba(255, 240, 175, 255).to_u32(),
            point: Color::from_rgba(225, 232, 242, 255).to_u32(),
            point_selected: Color::from_rgba(255, 146, 72, 255).to_u32(),
            point_hovered: Color::from_rgba(120, 225, 255, 255).to_u32(),
            point_locked: Color::from_rgba(155, 162, 175, 255).to_u32(),
            point_outline: Color::from_rgba(16, 18, 24, 255).to_u32(),
            playhead: Color::from_rgba(120, 240, 155, 230).to_u32(),
            crosshair: Color::from_rgba(180, 190, 210, 110).to_u32(),
            text: Color::from_rgba(225, 230, 240, 255).to_u32(),
            text_dim: Color::from_rgba(150, 158, 175, 210).to_u32(),
        }
    }
}

impl CurveColors {
    /// Derives a cohesive color set blending the active `Context` style with
    /// legible curve editor defaults.
    pub fn from_context(ctx: &Context) -> Self {
        let mut pal = Self::default();
        pal.border = ctx.get_color_u32(Col::Border);
        pal.text = ctx.get_color_u32(Col::Text);
        pal.text_dim = ctx.get_color_u32(Col::TextDisabled);
        let plot_col = ctx.get_color_u32(Col::PlotLines);
        if Color::from_u32(plot_col).a() > 0 {
            pal.curve = plot_col;
            pal.curve_fill = Color::from_u32(plot_col).with_alpha(38).to_u32();
        }
        let bg = Color::from_u32(ctx.get_color_u32(Col::FrameBg));
        if bg.a() > 0 {
            pal.bg = bg.with_alpha(255).to_u32();
        }
        pal
    }
}

/// Snapshot stored on the undo/redo stacks.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveUndoSnapshot {
    pub curve_type: CurveType,
    pub points: Vec<CurvePoint>,
    pub domain_min: Vec2,
    pub domain_max: Vec2,
    pub selected_point: Option<usize>,
}

// ---------------------------------------------------------------------------
// CurveEditorState
// ---------------------------------------------------------------------------

/// Persistent widget state for [`draw_curve_editor`].
#[derive(Clone, Debug)]
pub struct CurveEditorState {
    /// Widget label / ImGui ID seed (supports `##` hidden ID suffixes).
    pub label: String,
    /// Active spline/interpolation mode.
    pub curve_type: CurveType,
    /// Sorted list of control points in ascending `pos.x` order.
    pub points: Vec<CurvePoint>,
    /// Requested canvas size in pixels.
    pub size: Vec2,
    /// Minimum `(x, y)` corner of the visible editing domain.
    pub domain_min: Vec2,
    /// Maximum `(x, y)` corner of the visible editing domain.
    pub domain_max: Vec2,
    /// Feature and display flags.
    pub flags: CurveEditorFlags,
    /// Grid subdivision and snap step settings.
    pub grid: CurveGridConfig,
    /// Currently selected control point index.
    pub selected_point: Option<usize>,
    /// Handle currently being dragged by the primary mouse button.
    pub active_handle: Option<CurveHandle>,
    /// Handle currently under the mouse pointer.
    pub hovered_handle: Option<CurveHandle>,
    /// Visual radius of control point nodes.
    pub handle_radius: f32,
    /// Visual radius of tangent handle dots.
    pub tangent_handle_radius: f32,
    /// Pointer hit-testing radius in pixels.
    pub hit_radius: f32,
    /// Tessellation subdivisions per curve span.
    pub curve_segments: usize,
    /// Stroke thickness of the plotted curve.
    pub curve_thickness: f32,
    /// Optional playhead position in normalized `[0, 1]` domain X.
    pub playhead_t: Option<f32>,
    /// Most recently applied preset (cleared when the user modifies the curve).
    pub last_preset: Option<CurvePreset>,
    /// Set to `true` whenever the curve changes; callers may clear after re-baking.
    pub dirty: bool,
    /// Maximum control points permitted via interactive insertion.
    pub max_points: usize,
    /// Maximum number of retained undo snapshots.
    pub max_undo: usize,
    /// History stack for undo operations (oldest first).
    pub undo_stack: Vec<CurveUndoSnapshot>,
    /// History stack for redo operations (oldest first).
    pub redo_stack: Vec<CurveUndoSnapshot>,
    /// Internal flag ensuring a continuous drag records exactly one undo entry.
    pub drag_snapshot_pending: bool,
    /// Optional explicit color overrides; `None` derives colors from `ctx.style`.
    pub colors: Option<CurveColors>,
    /// Canvas screen rectangle from the most recent [`draw_curve_editor`] call.
    pub last_canvas_rect: Rect,
    /// Domain coordinate under the mouse during the most recent hovered frame.
    pub hovered_curve_pos: Option<Vec2>,
}

impl Default for CurveEditorState {
    fn default() -> Self {
        Self::from_preset("Curve Editor", CurvePreset::EaseInOut)
    }
}

impl CurveEditorState {
    /// Creates a linear `[0, 1] -> [0, 1]` curve editor state with the given label.
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            curve_type: CurveType::CubicBezier,
            points: CurvePreset::EaseInOut.build_points(),
            size: Vec2::new(DEFAULT_CANVAS_WIDTH, DEFAULT_CANVAS_HEIGHT),
            domain_min: Vec2::ZERO,
            domain_max: Vec2::ONE,
            flags: CurveEditorFlags::DEFAULT,
            grid: CurveGridConfig::default(),
            selected_point: Some(0),
            active_handle: None,
            hovered_handle: None,
            handle_radius: DEFAULT_HANDLE_RADIUS,
            tangent_handle_radius: DEFAULT_TANGENT_HANDLE_RADIUS,
            hit_radius: DEFAULT_HIT_RADIUS,
            curve_segments: DEFAULT_CURVE_SEGMENTS,
            curve_thickness: DEFAULT_CURVE_THICKNESS,
            playhead_t: None,
            last_preset: Some(CurvePreset::EaseInOut),
            dirty: false,
            max_points: DEFAULT_MAX_POINTS,
            max_undo: DEFAULT_MAX_UNDO,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            drag_snapshot_pending: false,
            colors: None,
            last_canvas_rect: Rect::ZERO,
            hovered_curve_pos: None,
        }
    }

    /// Creates an editor initialized to the given [`CurvePreset`].
    pub fn from_preset(label: impl Into<String>, preset: CurvePreset) -> Self {
        let mut state = Self::new(label);
        state.curve_type = preset.curve_type();
        state.points = preset.build_points();
        let (y_min, y_max) = preset.recommended_y_domain();
        state.domain_min = Vec2::new(0.0, y_min);
        state.domain_max = Vec2::new(1.0, y_max);
        state.last_preset = Some(preset);
        state
    }

    /// Evaluates the curve at domain coordinate `x`.
    #[inline]
    pub fn sample(&self, x: f32) -> f32 {
        sample_curve(&self.points, self.curve_type, x)
    }

    /// Evaluates the curve derivative `dy/dx` at domain coordinate `x`.
    #[inline]
    pub fn derivative(&self, x: f32) -> f32 {
        sample_curve_derivative(&self.points, self.curve_type, x)
    }

    /// Bakes the curve across the editor's configured `[domain_min.x, domain_max.x]`
    /// range into `out`.
    #[inline]
    pub fn bake_lut(&self, out: &mut [f32]) {
        bake_curve_lut_range(
            &self.points,
            self.curve_type,
            self.domain_min.x,
            self.domain_max.x,
            out,
        );
    }

    /// Switches the interpolation mode, pushing an undo snapshot if changed.
    pub fn set_curve_type(&mut self, curve_type: CurveType) -> bool {
        if self.curve_type == curve_type {
            return false;
        }
        self.push_undo_snapshot();
        self.curve_type = curve_type;
        self.last_preset = None;
        self.dirty = true;
        true
    }

    /// Applies a [`CurvePreset`] and records an undo snapshot.
    pub fn apply_preset(&mut self, preset: CurvePreset) {
        preset.apply_to(self);
    }

    /// Sorts points by `pos.x` while keeping `selected_point` and `active_handle`
    /// referencing the same physical control point.
    pub fn sort_points_preserving_selection(&mut self) {
        if self.points.len() < 2 {
            return;
        }
        let sel = self.selected_point;
        let act = self.active_handle;

        let mut order: Vec<usize> = (0..self.points.len()).collect();
        order.sort_by(|&a, &b| {
            sanitize_f32(self.points[a].pos.x).total_cmp(&sanitize_f32(self.points[b].pos.x))
        });

        let already_sorted = order.iter().enumerate().all(|(i, &orig)| i == orig);
        if already_sorted {
            return;
        }

        let old_points = core::mem::take(&mut self.points);
        self.points.reserve(old_points.len());
        let mut new_sel = None;
        let mut new_act = None;

        for (new_idx, &old_idx) in order.iter().enumerate() {
            self.points.push(old_points[old_idx]);
            if sel == Some(old_idx) {
                new_sel = Some(new_idx);
            }
            if let Some(h) = act {
                if h.point_index() == old_idx {
                    new_act = Some(match h {
                        CurveHandle::Point(_) => CurveHandle::Point(new_idx),
                        CurveHandle::InTangent(_) => CurveHandle::InTangent(new_idx),
                        CurveHandle::OutTangent(_) => CurveHandle::OutTangent(new_idx),
                    });
                }
            }
        }

        self.selected_point = new_sel;
        self.active_handle = new_act;
    }

    /// Inserts a point at domain coordinate `pos` (clamped inside domain and
    /// respecting `max_points`), returning its sorted index if inserted.
    pub fn insert_point(&mut self, pos: Vec2) -> Option<usize> {
        if self.points.len() >= self.max_points.max(2) {
            return None;
        }
        let clamped = Vec2::new(
            clamp_f32_ordered(pos.x, self.domain_min.x, self.domain_max.x),
            if self.flags.contains(CurveEditorFlags::CLAMP_Y_TO_DOMAIN) {
                clamp_f32_ordered(pos.y, self.domain_min.y, self.domain_max.y)
            } else {
                sanitize_f32(pos.y)
            },
        );
        self.push_undo_snapshot();

        // Derive reasonable initial horizontal tangent lengths from neighboring span.
        let (in_len, out_len) = estimate_neighbor_tangent_lengths(&self.points, clamped.x);
        let pt = CurvePoint::with_tangents(
            clamped.x,
            clamped.y,
            Vec2::new(-in_len, 0.0),
            Vec2::new(out_len, 0.0),
        );

        let insert_idx = self.points.len();
        self.points.push(pt);
        self.selected_point = Some(insert_idx);
        self.sort_points_preserving_selection();
        self.last_preset = None;
        self.dirty = true;
        self.selected_point
    }

    /// Removes the control point at `index` if unlocked and at least two points
    /// would remain. Returns `true` when removed.
    pub fn remove_point(&mut self, index: usize) -> bool {
        if index >= self.points.len() || self.points.len() <= 2 {
            return false;
        }
        if self.points[index].locked {
            return false;
        }
        // Protect endpoints when LOCK_ENDPOINTS_X is enabled.
        if self.flags.contains(CurveEditorFlags::LOCK_ENDPOINTS_X)
            && (index == 0 || index + 1 == self.points.len())
        {
            return false;
        }

        self.push_undo_snapshot();
        self.points.remove(index);
        self.selected_point = if self.points.is_empty() {
            None
        } else {
            Some(index.min(self.points.len() - 1))
        };
        if let Some(h) = self.active_handle {
            if h.point_index() >= self.points.len() {
                self.active_handle = None;
            }
        }
        if let Some(h) = self.hovered_handle {
            if h.point_index() >= self.points.len() {
                self.hovered_handle = None;
            }
        }
        self.last_preset = None;
        self.dirty = true;
        true
    }

    /// Updates point `index` to `target_pos`, applying snapping, domain clamping,
    /// endpoint X locking, and re-sorting. Returns `true` if the point moved.
    pub fn move_point(&mut self, index: usize, mut target_pos: Vec2, snap: bool) -> bool {
        if index >= self.points.len() || self.points[index].locked {
            return false;
        }
        target_pos = sanitize_vec2(target_pos);
        if snap {
            target_pos.x = snap_value(target_pos.x, self.grid.snap_step_x);
            target_pos.y = snap_value(target_pos.y, self.grid.snap_step_y);
        }

        let is_first = index == 0;
        let is_last = index + 1 == self.points.len();
        if self.flags.contains(CurveEditorFlags::LOCK_ENDPOINTS_X) && (is_first || is_last) {
            target_pos.x = if is_first {
                self.domain_min.x
            } else {
                self.domain_max.x
            };
        } else {
            target_pos.x = clamp_f32_ordered(target_pos.x, self.domain_min.x, self.domain_max.x);
        }

        if self.flags.contains(CurveEditorFlags::CLAMP_Y_TO_DOMAIN) {
            target_pos.y = clamp_f32_ordered(target_pos.y, self.domain_min.y, self.domain_max.y);
        }

        if self.points[index].pos == target_pos {
            return false;
        }

        self.points[index].pos = target_pos;
        if !(self.flags.contains(CurveEditorFlags::LOCK_ENDPOINTS_X) && (is_first || is_last)) {
            self.sort_points_preserving_selection();
        }
        self.last_preset = None;
        self.dirty = true;
        true
    }

    /// Moves a tangent handle belonging to `index` to `world_pos`.
    pub fn move_tangent(
        &mut self,
        index: usize,
        is_out: bool,
        mut world_pos: Vec2,
        snap: bool,
    ) -> bool {
        if index >= self.points.len() || self.points[index].locked {
            return false;
        }
        world_pos = sanitize_vec2(world_pos);
        if snap {
            world_pos.x = snap_value(world_pos.x, self.grid.snap_step_x);
            world_pos.y = snap_value(world_pos.y, self.grid.snap_step_y);
        }
        // Clamp tangent X to the adjacent segment span so handles stay legible.
        if is_out {
            let x_min = self.points[index].pos.x;
            let x_max = self
                .points
                .get(index + 1)
                .map_or(self.domain_max.x, |p| p.pos.x);
            world_pos.x = clamp_f32_ordered(world_pos.x, x_min, x_max);
        } else {
            let x_min = if index > 0 {
                self.points[index - 1].pos.x
            } else {
                self.domain_min.x
            };
            let x_max = self.points[index].pos.x;
            world_pos.x = clamp_f32_ordered(world_pos.x, x_min, x_max);
        }

        let before = self.points[index];
        if is_out {
            self.points[index].set_out_handle_pos(world_pos);
        } else {
            self.points[index].set_in_handle_pos(world_pos);
        }
        if self.points[index] == before {
            return false;
        }
        self.last_preset = None;
        self.dirty = true;
        true
    }

    /// Captures the current curve into the undo stack and clears redo history.
    pub fn push_undo_snapshot(&mut self) {
        if self.max_undo == 0 {
            return;
        }
        let snap = CurveUndoSnapshot {
            curve_type: self.curve_type,
            points: self.points.clone(),
            domain_min: self.domain_min,
            domain_max: self.domain_max,
            selected_point: self.selected_point,
        };
        // Avoid pushing consecutive identical snapshots.
        if self.undo_stack.last() == Some(&snap) {
            return;
        }
        if self.undo_stack.len() >= self.max_undo {
            let overflow = self.undo_stack.len() - self.max_undo + 1;
            self.undo_stack.drain(0..overflow);
        }
        self.undo_stack.push(snap);
        self.redo_stack.clear();
    }

    /// Returns `true` when at least one undo step is available.
    #[inline]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Returns `true` when at least one redo step is available.
    #[inline]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Reverts to the most recent undo snapshot. Returns `true` if state changed.
    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        let curr = CurveUndoSnapshot {
            curve_type: self.curve_type,
            points: self.points.clone(),
            domain_min: self.domain_min,
            domain_max: self.domain_max,
            selected_point: self.selected_point,
        };
        self.redo_stack.push(curr);
        self.restore_snapshot(prev);
        true
    }

    /// Re-applies the most recently undone snapshot. Returns `true` if state changed.
    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        let curr = CurveUndoSnapshot {
            curve_type: self.curve_type,
            points: self.points.clone(),
            domain_min: self.domain_min,
            domain_max: self.domain_max,
            selected_point: self.selected_point,
        };
        self.undo_stack.push(curr);
        self.restore_snapshot(next);
        true
    }

    /// Clears both undo and redo stacks.
    #[inline]
    pub fn clear_history(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    fn restore_snapshot(&mut self, snap: CurveUndoSnapshot) {
        self.curve_type = snap.curve_type;
        self.points = snap.points;
        self.domain_min = snap.domain_min;
        self.domain_max = snap.domain_max;
        self.selected_point = snap.selected_point;
        self.active_handle = None;
        self.hovered_handle = None;
        self.drag_snapshot_pending = false;
        self.last_preset = None;
        self.dirty = true;
    }

    /// Computes screen position for a domain coordinate using `last_canvas_rect`.
    #[inline]
    pub fn domain_to_screen(&self, p: Vec2, canvas: Rect) -> Vec2 {
        domain_to_screen(p, canvas, self.domain_min, self.domain_max)
    }

    /// Computes domain coordinate for a screen position using `last_canvas_rect`.
    #[inline]
    pub fn screen_to_domain(&self, s: Vec2, canvas: Rect) -> Vec2 {
        screen_to_domain(s, canvas, self.domain_min, self.domain_max)
    }
}

#[inline]
fn estimate_neighbor_tangent_lengths(points: &[CurvePoint], x: f32) -> (f32, f32) {
    if points.len() < 2 {
        return (0.1, 0.1);
    }
    let mut left = points[0].pos.x;
    let mut right = points[points.len() - 1].pos.x;
    for p in points {
        if p.pos.x <= x {
            left = p.pos.x;
        }
        if p.pos.x >= x {
            right = p.pos.x;
            break;
        }
    }
    let l = ((x - left) * AUTO_TANGENT_WEIGHT).max(0.02);
    let r = ((right - x) * AUTO_TANGENT_WEIGHT).max(0.02);
    (l, r)
}

// ---------------------------------------------------------------------------
// Coordinate conversion, snapping, and hit-testing
// ---------------------------------------------------------------------------

/// Maps a point `p` from domain space `[dmin, dmax]` to screen coordinates
/// inside `canvas` (Y increases upward in domain space and downward on screen).
#[inline]
pub fn domain_to_screen(p: Vec2, canvas: Rect, dmin: Vec2, dmax: Vec2) -> Vec2 {
    let dx = dmax.x - dmin.x;
    let dy = dmax.y - dmin.y;
    let nx = if dx.abs() > SPAN_EPS {
        (p.x - dmin.x) / dx
    } else {
        0.5
    };
    let ny = if dy.abs() > SPAN_EPS {
        (p.y - dmin.y) / dy
    } else {
        0.5
    };
    Vec2::new(
        canvas.min.x + nx * canvas.width(),
        canvas.max.y - ny * canvas.height(),
    )
}

/// Inverse of [`domain_to_screen`], mapping screen pixels back into domain space.
#[inline]
pub fn screen_to_domain(s: Vec2, canvas: Rect, dmin: Vec2, dmax: Vec2) -> Vec2 {
    let w = canvas.width();
    let h = canvas.height();
    let nx = if w.abs() > SPAN_EPS {
        (s.x - canvas.min.x) / w
    } else {
        0.0
    };
    let ny = if h.abs() > SPAN_EPS {
        (canvas.max.y - s.y) / h
    } else {
        0.0
    };
    Vec2::new(dmin.x + nx * (dmax.x - dmin.x), dmin.y + ny * (dmax.y - dmin.y))
}

/// Snaps `value` to the nearest multiple of `step`. Returns `value` unchanged
/// if `step` is non-positive or non-finite.
#[inline]
pub fn snap_value(value: f32, step: f32) -> f32 {
    if !step.is_finite() || step <= 0.0 || !value.is_finite() {
        return value;
    }
    (value / step).round() * step
}

/// Hit-tests control points and visible tangent handles against `mouse_screen`.
///
/// Tangent handles belonging to the selected point (or any point when tangents
/// are displayed) take precedence over point nodes so tight handles remain
/// reachable.
pub fn hit_test_handles(
    state: &CurveEditorState,
    mouse_screen: Vec2,
    canvas: Rect,
) -> Option<CurveHandle> {
    let max_dist_sq = state.hit_radius.max(1.0) * state.hit_radius.max(1.0);
    let show_tangents = state.flags.contains(CurveEditorFlags::SHOW_TANGENTS)
        && state.curve_type.uses_tangents();

    if show_tangents {
        let mut best_tangent: Option<(CurveHandle, f32)> = None;
        for (i, pt) in state.points.iter().enumerate() {
            if pt.locked || pt.tangent_mode == TangentMode::Auto {
                continue;
            }
            if state.selected_point != Some(i) {
                continue;
            }
            if i > 0 {
                let h = domain_to_screen(pt.in_handle_pos(), canvas, state.domain_min, state.domain_max);
                let d2 = (mouse_screen - h).length_sqr();
                if d2 <= max_dist_sq && best_tangent.is_none_or(|(_, bd)| d2 < bd) {
                    best_tangent = Some((CurveHandle::InTangent(i), d2));
                }
            }
            if i + 1 < state.points.len() {
                let h = domain_to_screen(pt.out_handle_pos(), canvas, state.domain_min, state.domain_max);
                let d2 = (mouse_screen - h).length_sqr();
                if d2 <= max_dist_sq && best_tangent.is_none_or(|(_, bd)| d2 < bd) {
                    best_tangent = Some((CurveHandle::OutTangent(i), d2));
                }
            }
        }
        if let Some((handle, _)) = best_tangent {
            return Some(handle);
        }
    }

    let mut best_point: Option<(CurveHandle, f32)> = None;
    for (i, pt) in state.points.iter().enumerate() {
        let s = domain_to_screen(pt.pos, canvas, state.domain_min, state.domain_max);
        let d2 = (mouse_screen - s).length_sqr();
        if d2 <= max_dist_sq && best_point.is_none_or(|(_, bd)| d2 < bd) {
            best_point = Some((CurveHandle::Point(i), d2));
        }
    }
    best_point.map(|(h, _)| h)
}

/// Computes the shortest Euclidean distance (in screen pixels) from `point` to
/// the sampled curve polyline inside `canvas`.
pub fn distance_to_curve_screen(
    state: &CurveEditorState,
    point: Vec2,
    canvas: Rect,
    samples: usize,
) -> f32 {
    if state.points.is_empty() || samples == 0 {
        return f32::INFINITY;
    }
    if state.points.len() == 1 {
        let s = domain_to_screen(state.points[0].pos, canvas, state.domain_min, state.domain_max);
        return (point - s).length();
    }

    let x0 = state.domain_min.x;
    let x1 = state.domain_max.x;
    let inv = 1.0 / samples as f32;
    let mut prev = domain_to_screen(
        Vec2::new(x0, state.sample(x0)),
        canvas,
        state.domain_min,
        state.domain_max,
    );
    let mut best_sq = (point - prev).length_sqr();

    for i in 1..=samples {
        let x = x0 + (x1 - x0) * (i as f32 * inv);
        let curr = domain_to_screen(
            Vec2::new(x, state.sample(x)),
            canvas,
            state.domain_min,
            state.domain_max,
        );
        let d2 = point_to_segment_dist_sq(point, prev, curr);
        if d2 < best_sq {
            best_sq = d2;
        }
        prev = curr;
    }

    best_sq.sqrt()
}

#[inline]
fn point_to_segment_dist_sq(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sqr();
    if len_sq <= SPAN_EPS {
        return (p - a).length_sqr();
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    (p - proj).length_sqr()
}

// ---------------------------------------------------------------------------
// Immediate-mode widget: draw_curve_editor
// ---------------------------------------------------------------------------

/// Draws and updates an interactive spline/easing curve editor widget.
///
/// Returns `true` if the user modified the curve during this frame (moved a
/// point or tangent, inserted or removed a point, switched curve type, applied
/// a preset, or invoked undo/redo).
pub fn draw_curve_editor(ctx: &mut Context, state: &mut CurveEditorState) -> bool {
    if ctx.current_window().skip_items {
        return false;
    }

    let mut changed = false;
    ctx.push_id_str(&state.label);

    if state.flags.contains(CurveEditorFlags::SHOW_TOOLBAR) {
        if draw_toolbar(ctx, state) {
            changed = true;
        }
    }

    let cursor_pos = ctx.current_window().dc.cursor_pos;
    let canvas_size = Vec2::new(state.size.x.max(64.0), state.size.y.max(48.0));
    let canvas_bb = Rect::from_pos_size(cursor_pos, canvas_size);
    let canvas_id = ctx.current_window().get_id_str("##curve_canvas");
    state.last_canvas_rect = canvas_bb;

    ctx.item_size(canvas_size, 0.0);
    if !ctx.item_add(canvas_bb, canvas_id) {
        ctx.pop_id();
        return changed;
    }

    if handle_canvas_interaction(ctx, state, canvas_bb, canvas_id) {
        changed = true;
    }

    let colors = state
        .colors
        .unwrap_or_else(|| CurveColors::from_context(ctx));
    let rounding = ctx.style.frame_rounding;
    let border_size = ctx.style.frame_border_size.max(1.0);
    let dl_idx = ctx.current_window().draw_list_idx;

    render_canvas(ctx, dl_idx, state, canvas_bb, &colors, rounding, border_size);

    if state.flags.contains(CurveEditorFlags::SHOW_READOUT) {
        draw_readout_line(ctx, dl_idx, state, canvas_bb, &colors);
    }

    ctx.pop_id();
    changed
}

fn draw_toolbar(ctx: &mut Context, state: &mut CurveEditorState) -> bool {
    let mut changed = false;
    let inner_sp = ctx.style.item_inner_spacing.x;
    let read_only = state.flags.contains(CurveEditorFlags::READ_ONLY) || ctx.is_disabled();
    let active_col = Vec4::new(0.24, 0.52, 0.82, 1.0);

    // Row 1: curve types + undo/redo.
    for (idx, &ct) in CurveType::ALL.iter().enumerate() {
        if idx > 0 {
            ctx.same_line_ex(0.0, inner_sp);
        }
        let is_active = state.curve_type == ct;
        if is_active {
            ctx.push_style_color(Col::Button, active_col);
        }
        let pressed = small_button(ctx, ct.short_name());
        if is_active {
            ctx.pop_style_color(1);
        }
        if pressed && !read_only && state.set_curve_type(ct) {
            changed = true;
        }
    }

    ctx.same_line_ex(0.0, inner_sp * 2.5);
    if small_button(ctx, "Undo") && !read_only && state.undo() {
        changed = true;
    }
    ctx.same_line_ex(0.0, inner_sp);
    if small_button(ctx, "Redo") && !read_only && state.redo() {
        changed = true;
    }

    // Row 2: preset easing buttons.
    for (idx, &preset) in CurvePreset::ALL.iter().enumerate() {
        if idx > 0 {
            ctx.same_line_ex(0.0, inner_sp);
        }
        let is_active = state.last_preset == Some(preset);
        if is_active {
            ctx.push_style_color(Col::Button, active_col);
        }
        let pressed = small_button(ctx, preset.short_name());
        if is_active {
            ctx.pop_style_color(1);
        }
        if pressed && !read_only {
            state.apply_preset(preset);
            changed = true;
        }
    }

    changed
}

fn handle_canvas_interaction(
    ctx: &mut Context,
    state: &mut CurveEditorState,
    canvas: Rect,
    canvas_id: crate::types::Id,
) -> bool {
    let mut changed = false;
    let read_only = state.flags.contains(CurveEditorFlags::READ_ONLY) || ctx.is_disabled();
    let pad = state.hit_radius.max(1.0);
    let hover_bb = Rect::from_coords(
        canvas.min.x - pad,
        canvas.min.y - pad,
        canvas.max.x + pad,
        canvas.max.y + pad,
    );
    let hovered = ctx.item_hoverable(hover_bb, canvas_id, ItemFlags::NONE);
    let mouse_pos = ctx.io.mouse_pos;
    let mouse_valid = ctx.io.is_mouse_pos_valid(mouse_pos);
    let inside_canvas = mouse_valid && canvas.contains(mouse_pos);

    if hovered && inside_canvas {
        state.hovered_curve_pos = Some(state.screen_to_domain(mouse_pos, canvas));
    } else if ctx.active_id != canvas_id {
        state.hovered_curve_pos = None;
    }

    // Active drag continuation.
    if ctx.active_id == canvas_id && state.active_handle.is_some() {
        ctx.keep_alive_id(canvas_id);
        let left_down = ctx.io.mouse_down[MouseButton::Left.index()];
        if left_down && !read_only && mouse_valid {
            ctx.mouse_cursor = MouseCursor::Hand;
            let snap = state.flags.contains(CurveEditorFlags::SNAP_TO_GRID) || ctx.io.key_shift;
            let domain_pos = state.screen_to_domain(mouse_pos, canvas);
            let handle = state.active_handle.unwrap();

            if state.drag_snapshot_pending {
                state.push_undo_snapshot();
                state.drag_snapshot_pending = false;
            }

            let did_move = match handle {
                CurveHandle::Point(idx) => state.move_point(idx, domain_pos, snap),
                CurveHandle::InTangent(idx) => state.move_tangent(idx, false, domain_pos, snap),
                CurveHandle::OutTangent(idx) => state.move_tangent(idx, true, domain_pos, snap),
            };
            if did_move {
                ctx.mark_item_edited(canvas_id);
                changed = true;
            }
        } else {
            state.active_handle = None;
            state.drag_snapshot_pending = false;
            ctx.clear_active_id();
        }
        return changed;
    }

    state.hovered_handle = if hovered && mouse_valid {
        hit_test_handles(state, mouse_pos, canvas)
    } else {
        None
    };

    if read_only {
        return false;
    }

    if hovered && mouse_valid {
        if state.hovered_handle.is_some() {
            ctx.mouse_cursor = MouseCursor::Hand;
        }

        let allow_add_del = state.flags.contains(CurveEditorFlags::ALLOW_ADD_DELETE);
        let double_clicked = ctx.io.mouse_double_clicked[MouseButton::Left.index()];
        let left_clicked = ctx.io.mouse_clicked[MouseButton::Left.index()];
        let right_clicked = ctx.io.mouse_clicked[MouseButton::Right.index()];

        if double_clicked && allow_add_del {
            match state.hovered_handle {
                Some(CurveHandle::Point(idx)) => {
                    if state.remove_point(idx) {
                        ctx.mark_item_edited(canvas_id);
                        changed = true;
                    }
                }
                None if inside_canvas => {
                    let dom = state.screen_to_domain(mouse_pos, canvas);
                    let y = if state.flags.contains(CurveEditorFlags::SNAP_TO_GRID) {
                        snap_value(state.sample(dom.x), state.grid.snap_step_y)
                    } else {
                        state.sample(dom.x)
                    };
                    let x = if state.flags.contains(CurveEditorFlags::SNAP_TO_GRID) {
                        snap_value(dom.x, state.grid.snap_step_x)
                    } else {
                        dom.x
                    };
                    if state.insert_point(Vec2::new(x, y)).is_some() {
                        ctx.mark_item_edited(canvas_id);
                        changed = true;
                    }
                }
                Some(CurveHandle::InTangent(_) | CurveHandle::OutTangent(_)) | None => {}
            }
        } else if left_clicked {
            if let Some(handle) = state.hovered_handle {
                state.selected_point = Some(handle.point_index());
                state.active_handle = Some(handle);
                state.drag_snapshot_pending = true;
                ctx.set_active_id(canvas_id, ctx.current_window_idx);
                ctx.active_id_mouse_button = Some(MouseButton::Left);
            }
        } else if right_clicked && allow_add_del {
            if let Some(CurveHandle::Point(idx)) = state.hovered_handle {
                if state.remove_point(idx) {
                    ctx.mark_item_edited(canvas_id);
                    changed = true;
                }
            }
        }
    }

    // Keyboard shortcuts when window is focused and not typing into a text input.
    if ctx.is_window_focused(FocusedFlags::NONE) && !ctx.io.want_text_input {
        if ctx.io.key_ctrl && ctx.io.is_key_pressed(Key::Z, false) {
            if ctx.io.key_shift {
                if state.redo() {
                    ctx.mark_item_edited(canvas_id);
                    changed = true;
                }
            } else if state.undo() {
                ctx.mark_item_edited(canvas_id);
                changed = true;
            }
        } else if ctx.io.key_ctrl && ctx.io.is_key_pressed(Key::Y, false) {
            if state.redo() {
                ctx.mark_item_edited(canvas_id);
                changed = true;
            }
        } else if state.flags.contains(CurveEditorFlags::ALLOW_ADD_DELETE)
            && (ctx.io.is_key_pressed(Key::Delete, false)
                || ctx.io.is_key_pressed(Key::Backspace, false))
        {
            if let Some(sel) = state.selected_point {
                if state.remove_point(sel) {
                    ctx.mark_item_edited(canvas_id);
                    changed = true;
                }
            }
        }
    }

    changed
}

fn render_canvas(
    ctx: &mut Context,
    dl_idx: usize,
    state: &CurveEditorState,
    canvas: Rect,
    colors: &CurveColors,
    rounding: f32,
    border_size: f32,
) {
    let dl = &mut ctx.draw_lists[dl_idx];
    dl.add_rect_filled_ex(
        canvas.min,
        canvas.max,
        colors.bg,
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    dl.push_clip_rect(canvas.min, canvas.max, true);

    if state.flags.contains(CurveEditorFlags::SHOW_GRID) {
        draw_grid(dl, canvas, state, colors);
    }

    if state.flags.contains(CurveEditorFlags::SHOW_DIAGONAL_GUIDE) {
        let p0 = domain_to_screen(state.domain_min, canvas, state.domain_min, state.domain_max);
        let p1 = domain_to_screen(state.domain_max, canvas, state.domain_min, state.domain_max);
        dl.add_line(p0, p1, colors.diagonal_guide, 1.0);
    }

    if state.flags.contains(CurveEditorFlags::SHOW_AREA_FILL) {
        draw_curve_area_fill(dl, canvas, state, colors);
    }

    draw_curve_polyline(dl, canvas, state, colors);

    if state.flags.contains(CurveEditorFlags::SHOW_TANGENTS) && state.curve_type.uses_tangents() {
        draw_tangents(dl, canvas, state, colors);
    }

    draw_control_points(dl, canvas, state, colors);

    if state.flags.contains(CurveEditorFlags::SHOW_PREVIEW_PLAYHEAD) {
        if let Some(t) = state.playhead_t {
            if t.is_finite() {
                draw_playhead(dl, canvas, state, colors, t.clamp(0.0, 1.0));
            }
        }
    }

    if let Some(dom) = state.hovered_curve_pos {
        if state.active_handle.is_none() {
            let sx = domain_to_screen(dom, canvas, state.domain_min, state.domain_max).x;
            let sy = domain_to_screen(
                Vec2::new(dom.x, state.sample(dom.x)),
                canvas,
                state.domain_min,
                state.domain_max,
            )
            .y;
            dl.add_line(
                Vec2::new(sx, canvas.min.y),
                Vec2::new(sx, canvas.max.y),
                colors.crosshair,
                1.0,
            );
            dl.add_circle_filled_ex(Vec2::new(sx, sy), 3.0, colors.curve, 12);
        }
    }

    dl.pop_clip_rect();

    if state.flags.contains(CurveEditorFlags::SHOW_AXIS_LABELS) {
        draw_axis_labels(ctx, dl_idx, canvas, state, colors);
    }

    ctx.draw_lists[dl_idx].add_rect_ex(
        canvas.min,
        canvas.max,
        colors.border,
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
        border_size,
    );
}

fn draw_grid(dl: &mut DrawList, canvas: Rect, state: &CurveEditorState, colors: &CurveColors) {
    let major_x = state.grid.major_x.max(1);
    let major_y = state.grid.major_y.max(1);
    let minor = state.grid.minor_subdivs;

    if minor > 1 {
        let total_x = major_x.saturating_mul(minor);
        for i in 1..total_x {
            if i % minor == 0 {
                continue;
            }
            let x = canvas.min.x + (i as f32 / total_x as f32) * canvas.width();
            dl.add_line(
                Vec2::new(x, canvas.min.y),
                Vec2::new(x, canvas.max.y),
                colors.grid_minor,
                1.0,
            );
        }
        let total_y = major_y.saturating_mul(minor);
        for j in 1..total_y {
            if j % minor == 0 {
                continue;
            }
            let y = canvas.min.y + (j as f32 / total_y as f32) * canvas.height();
            dl.add_line(
                Vec2::new(canvas.min.x, y),
                Vec2::new(canvas.max.x, y),
                colors.grid_minor,
                1.0,
            );
        }
    }

    for i in 1..major_x {
        let x = canvas.min.x + (i as f32 / major_x as f32) * canvas.width();
        dl.add_line(
            Vec2::new(x, canvas.min.y),
            Vec2::new(x, canvas.max.y),
            colors.grid_major,
            1.0,
        );
    }
    for j in 1..major_y {
        let y = canvas.min.y + (j as f32 / major_y as f32) * canvas.height();
        dl.add_line(
            Vec2::new(canvas.min.x, y),
            Vec2::new(canvas.max.x, y),
            colors.grid_major,
            1.0,
        );
    }

    // Highlight x = 0 and y = 0 reference axes when visible inside the domain.
    if state.domain_min.y <= 0.0 && state.domain_max.y >= 0.0 {
        let y0 = domain_to_screen(Vec2::ZERO, canvas, state.domain_min, state.domain_max).y;
        dl.add_line(
            Vec2::new(canvas.min.x, y0),
            Vec2::new(canvas.max.x, y0),
            colors.axis,
            1.2,
        );
    }
    if state.domain_min.x <= 0.0 && state.domain_max.x >= 0.0 {
        let x0 = domain_to_screen(Vec2::ZERO, canvas, state.domain_min, state.domain_max).x;
        dl.add_line(
            Vec2::new(x0, canvas.min.y),
            Vec2::new(x0, canvas.max.y),
            colors.axis,
            1.2,
        );
    }
}

fn draw_curve_area_fill(
    dl: &mut DrawList,
    canvas: Rect,
    state: &CurveEditorState,
    colors: &CurveColors,
) {
    if state.points.is_empty() || (colors.curve_fill & 0xFF00_0000) == 0 {
        return;
    }
    let steps = (state.curve_segments.max(8) * state.points.len().max(1)).min(256);
    let baseline_y = domain_to_screen(
        Vec2::new(0.0, clamp_f32_ordered(0.0, state.domain_min.y, state.domain_max.y)),
        canvas,
        state.domain_min,
        state.domain_max,
    )
    .y;
    let x_min = state.domain_min.x;
    let x_max = state.domain_max.x;
    let inv = 1.0 / steps as f32;

    let mut prev = domain_to_screen(
        Vec2::new(x_min, state.sample(x_min)),
        canvas,
        state.domain_min,
        state.domain_max,
    );
    for i in 1..=steps {
        let x = x_min + (x_max - x_min) * (i as f32 * inv);
        let curr = domain_to_screen(
            Vec2::new(x, state.sample(x)),
            canvas,
            state.domain_min,
            state.domain_max,
        );
        let b0 = Vec2::new(prev.x, baseline_y);
        let b1 = Vec2::new(curr.x, baseline_y);
        dl.add_triangle_filled(prev, curr, b1, colors.curve_fill);
        dl.add_triangle_filled(prev, b1, b0, colors.curve_fill);
        prev = curr;
    }
}

/// Renders the curve using a fixed-size stack chunk buffer (zero heap allocations).
fn draw_curve_polyline(
    dl: &mut DrawList,
    canvas: Rect,
    state: &CurveEditorState,
    colors: &CurveColors,
) {
    if state.points.is_empty() {
        return;
    }
    if state.points.len() == 1 {
        let y = domain_to_screen(state.points[0].pos, canvas, state.domain_min, state.domain_max).y;
        dl.add_line(
            Vec2::new(canvas.min.x, y),
            Vec2::new(canvas.max.x, y),
            colors.curve,
            state.curve_thickness,
        );
        return;
    }

    let mut chunk = [Vec2::ZERO; POLYLINE_CHUNK_CAP];
    let mut len = 0_usize;

    let mut push_pt = |pt: Vec2, dl: &mut DrawList| {
        chunk[len] = pt;
        len += 1;
        if len == POLYLINE_CHUNK_CAP {
            dl.add_polyline(&chunk[..len], colors.curve, DrawFlags::NONE, state.curve_thickness);
            chunk[0] = chunk[len - 1];
            len = 1;
        }
    };

    let dmin = state.domain_min;
    let dmax = state.domain_max;

    // Flat lead-in from domain_min.x to first point.
    if state.points[0].pos.x > dmin.x {
        let y0 = state.points[0].pos.y;
        push_pt(domain_to_screen(Vec2::new(dmin.x, y0), canvas, dmin, dmax), dl);
        push_pt(domain_to_screen(state.points[0].pos, canvas, dmin, dmax), dl);
    }

    let segs = state.curve_segments.max(4);
    for seg in 0..(state.points.len() - 1) {
        let p0 = state.points[seg];
        let p1 = state.points[seg + 1];

        match state.curve_type {
            CurveType::Linear => {
                if seg == 0 {
                    push_pt(domain_to_screen(p0.pos, canvas, dmin, dmax), dl);
                }
                push_pt(domain_to_screen(p1.pos, canvas, dmin, dmax), dl);
            }
            CurveType::Step => {
                let s0 = domain_to_screen(p0.pos, canvas, dmin, dmax);
                let corner = domain_to_screen(Vec2::new(p1.pos.x, p0.pos.y), canvas, dmin, dmax);
                let s1 = domain_to_screen(p1.pos, canvas, dmin, dmax);
                if seg == 0 {
                    push_pt(s0, dl);
                }
                push_pt(corner, dl);
                push_pt(s1, dl);
            }
            CurveType::CubicBezier | CurveType::CatmullRom | CurveType::Hermite => {
                let dx = p1.pos.x - p0.pos.x;
                if dx.abs() <= SPAN_EPS {
                    push_pt(domain_to_screen(p0.pos, canvas, dmin, dmax), dl);
                    push_pt(domain_to_screen(p1.pos, canvas, dmin, dmax), dl);
                    continue;
                }
                let start_k = if seg == 0 { 0 } else { 1 };
                for k in start_k..=segs {
                    let u = k as f32 / segs as f32;
                    let x = p0.pos.x + dx * u;
                    let y = sample_curve(&state.points, state.curve_type, x);
                    push_pt(domain_to_screen(Vec2::new(x, y), canvas, dmin, dmax), dl);
                }
            }
        }
    }

    // Flat lead-out from last point to domain_max.x.
    let last = state.points[state.points.len() - 1];
    if last.pos.x < dmax.x {
        push_pt(domain_to_screen(Vec2::new(dmax.x, last.pos.y), canvas, dmin, dmax), dl);
    }

    if len >= 2 {
        dl.add_polyline(&chunk[..len], colors.curve, DrawFlags::NONE, state.curve_thickness);
    }
}

fn draw_tangents(dl: &mut DrawList, canvas: Rect, state: &CurveEditorState, colors: &CurveColors) {
    let Some(sel_idx) = state.selected_point else {
        return;
    };
    if sel_idx >= state.points.len() {
        return;
    }
    let pt = state.points[sel_idx];
    if pt.locked || pt.tangent_mode == TangentMode::Auto {
        return;
    }
    let p_scr = domain_to_screen(pt.pos, canvas, state.domain_min, state.domain_max);
    let r = state.tangent_handle_radius.max(2.5);

    if sel_idx > 0 {
        let h_scr = domain_to_screen(pt.in_handle_pos(), canvas, state.domain_min, state.domain_max);
        let active = state.active_handle == Some(CurveHandle::InTangent(sel_idx))
            || state.hovered_handle == Some(CurveHandle::InTangent(sel_idx));
        dl.add_line(p_scr, h_scr, colors.tangent_line, 1.2);
        dl.add_circle_filled_ex(
            h_scr,
            if active { r + 1.2 } else { r },
            if active {
                colors.tangent_handle_active
            } else {
                colors.tangent_handle
            },
            12,
        );
        dl.add_circle_ex(h_scr, if active { r + 1.2 } else { r }, colors.point_outline, 12, 1.0);
    }

    if sel_idx + 1 < state.points.len() {
        let h_scr = domain_to_screen(pt.out_handle_pos(), canvas, state.domain_min, state.domain_max);
        let active = state.active_handle == Some(CurveHandle::OutTangent(sel_idx))
            || state.hovered_handle == Some(CurveHandle::OutTangent(sel_idx));
        dl.add_line(p_scr, h_scr, colors.tangent_line, 1.2);
        dl.add_circle_filled_ex(
            h_scr,
            if active { r + 1.2 } else { r },
            if active {
                colors.tangent_handle_active
            } else {
                colors.tangent_handle
            },
            12,
        );
        dl.add_circle_ex(h_scr, if active { r + 1.2 } else { r }, colors.point_outline, 12, 1.0);
    }
}

fn draw_control_points(
    dl: &mut DrawList,
    canvas: Rect,
    state: &CurveEditorState,
    colors: &CurveColors,
) {
    let base_r = state.handle_radius.max(3.0);
    for (i, pt) in state.points.iter().enumerate() {
        let pos = domain_to_screen(pt.pos, canvas, state.domain_min, state.domain_max);
        let is_selected = state.selected_point == Some(i);
        let is_hovered = state.hovered_handle == Some(CurveHandle::Point(i));
        let is_active = state.active_handle == Some(CurveHandle::Point(i));

        let fill = if pt.locked {
            colors.point_locked
        } else if is_active || is_selected {
            colors.point_selected
        } else if is_hovered {
            colors.point_hovered
        } else {
            colors.point
        };
        let r = if is_active {
            base_r + 1.8
        } else if is_hovered || is_selected {
            base_r + 1.0
        } else {
            base_r
        };

        dl.add_circle_filled_ex(pos, r, fill, 16);
        dl.add_circle_ex(pos, r, colors.point_outline, 16, 1.4);
    }
}

fn draw_playhead(
    dl: &mut DrawList,
    canvas: Rect,
    state: &CurveEditorState,
    colors: &CurveColors,
    t: f32,
) {
    let x = state.domain_min.x + (state.domain_max.x - state.domain_min.x) * t;
    let y = state.sample(x);
    let scr = domain_to_screen(Vec2::new(x, y), canvas, state.domain_min, state.domain_max);
    dl.add_line(
        Vec2::new(scr.x, canvas.min.y),
        Vec2::new(scr.x, canvas.max.y),
        colors.playhead,
        1.2,
    );
    dl.add_circle_filled_ex(scr, 4.5, colors.playhead, 16);
    dl.add_circle_ex(scr, 4.5, colors.point_outline, 16, 1.0);
}

fn draw_axis_labels(
    ctx: &mut Context,
    dl_idx: usize,
    canvas: Rect,
    state: &CurveEditorState,
    colors: &CurveColors,
) {
    let mut buf = StackFmt::<32>::new();
    let pad = 4.0;
    let font_h = ctx.fonts.font_size;

    // Top-left: y_max
    let _ = write!(&mut buf, "{:.2}", state.domain_max.y);
    ctx.draw_lists[dl_idx].add_text_with_atlas(
        &ctx.fonts,
        Vec2::new(canvas.min.x + pad, canvas.min.y + pad),
        colors.text_dim,
        buf.as_str(),
    );

    // Bottom-left: (x_min, y_min)
    buf.clear();
    let _ = write!(&mut buf, "{:.2}", state.domain_min.y);
    ctx.draw_lists[dl_idx].add_text_with_atlas(
        &ctx.fonts,
        Vec2::new(canvas.min.x + pad, canvas.max.y - font_h - pad),
        colors.text_dim,
        buf.as_str(),
    );

    // Bottom-right: x_max
    buf.clear();
    let _ = write!(&mut buf, "{:.2}", state.domain_max.x);
    let w = ctx.fonts.calc_text_size(buf.as_str()).x;
    ctx.draw_lists[dl_idx].add_text_with_atlas(
        &ctx.fonts,
        Vec2::new(canvas.max.x - w - pad, canvas.max.y - font_h - pad),
        colors.text_dim,
        buf.as_str(),
    );
}

fn draw_readout_line(
    ctx: &mut Context,
    dl_idx: usize,
    state: &CurveEditorState,
    canvas: Rect,
    colors: &CurveColors,
) {
    let mut buf = StackFmt::<96>::new();
    if let Some(pos) = state.hovered_curve_pos {
        let y = state.sample(pos.x);
        let _ = write!(
            &mut buf,
            "{} | x={:.3} y={:.3} (pts: {})",
            state.curve_type.name(),
            pos.x,
            y,
            state.points.len()
        );
    } else if let Some(sel) = state.selected_point.filter(|&i| i < state.points.len()) {
        let p = state.points[sel].pos;
        let _ = write!(
            &mut buf,
            "{} | #{sel} ({:.3}, {:.3}) (pts: {})",
            state.curve_type.name(),
            p.x,
            p.y,
            state.points.len()
        );
    } else {
        let _ = write!(
            &mut buf,
            "{} | pts: {}",
            state.curve_type.name(),
            state.points.len()
        );
    }

    let line_h = ctx.fonts.font_size + ctx.style.item_spacing.y;
    let pos = Vec2::new(canvas.min.x, canvas.max.y + 2.0);
    ctx.item_size(Vec2::new(canvas.width(), line_h), 0.0);
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, pos, colors.text_dim, buf.as_str());
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;

    const EPS: f32 = 1e-4;

    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    fn setup_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        ctx
    }

    fn run_frame(ctx: &mut Context, state: &mut CurveEditorState) -> bool {
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(500.0, 400.0), Cond::ALWAYS);
        ctx.begin("CurveTest");
        let changed = draw_curve_editor(ctx, state);
        ctx.end();
        ctx.render();
        changed
    }

    fn assert_draw_data_valid(ctx: &Context) {
        let dd = ctx.get_draw_data();
        assert!(dd.valid);
        for cmd in dd.commands {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= dd.indices.len(), "index range out of bounds");
            for &idx in &dd.indices[cmd.idx_offset as usize..end] {
                assert!(
                    (cmd.vtx_offset + idx) < dd.vertices.len() as u32,
                    "vertex index out of bounds"
                );
            }
        }
    }

    // --- Degenerate & boundary handling ---

    #[test]
    fn sample_curve_handles_empty_single_nan_and_out_of_bounds() {
        for &ct in &CurveType::ALL {
            assert_eq!(sample_curve(&[], ct, 0.5), 0.0);
            assert_eq!(sample_curve(&[], ct, f32::NAN), 0.0);

            let single = [CurvePoint::new(0.4, 0.75)];
            assert!(approx(sample_curve(&single, ct, -1.0), 0.75, EPS));
            assert!(approx(sample_curve(&single, ct, 0.4), 0.75, EPS));
            assert!(approx(sample_curve(&single, ct, 2.0), 0.75, EPS));
            assert_eq!(sample_curve(&single, ct, f32::NAN), 0.0);

            let pair = [CurvePoint::new(0.2, 0.1), CurvePoint::new(0.8, 0.9)];
            assert!(approx(sample_curve(&pair, ct, -5.0), 0.1, EPS));
            assert!(approx(sample_curve(&pair, ct, 0.2), 0.1, EPS));
            assert!(approx(sample_curve(&pair, ct, 0.8), 0.9, EPS));
            assert!(approx(sample_curve(&pair, ct, 5.0), 0.9, EPS));
            assert!(approx(sample_curve(&pair, ct, f32::NEG_INFINITY), 0.1, EPS));
            assert!(approx(sample_curve(&pair, ct, f32::INFINITY), 0.9, EPS));
            assert_eq!(sample_curve(&pair, ct, f32::NAN), 0.0);
        }
    }

    #[test]
    fn duplicate_x_acts_as_step_jump_without_nan() {
        let pts = [
            CurvePoint::new(0.0, 0.0),
            CurvePoint::new(0.5, 0.2),
            CurvePoint::new(0.5, 0.8),
            CurvePoint::new(1.0, 1.0),
        ];
        for &ct in &CurveType::ALL {
            let y_before = sample_curve(&pts, ct, 0.499);
            let y_after = sample_curve(&pts, ct, 0.501);
            assert!(y_before.is_finite() && y_after.is_finite());
            assert!(y_after > y_before + 0.4, "expected jump for {ct:?}");
        }
    }

    #[test]
    fn sort_curve_points_is_stable_for_equal_x() {
        let mut pts = [
            CurvePoint::new(1.0, 1.0),
            CurvePoint::new(0.5, 0.2),
            CurvePoint::new(0.5, 0.8),
            CurvePoint::new(0.0, 0.0),
        ];
        sort_curve_points(&mut pts);
        assert_eq!(pts[0].pos.x, 0.0);
        assert_eq!(pts[1].pos, Vec2::new(0.5, 0.2));
        assert_eq!(pts[2].pos, Vec2::new(0.5, 0.8));
        assert_eq!(pts[3].pos.x, 1.0);
    }

    // --- Interpolation math ---

    #[test]
    fn linear_and_step_interpolation_exactness() {
        let pts = [
            CurvePoint::new(0.0, 0.0),
            CurvePoint::new(0.25, 0.5),
            CurvePoint::new(1.0, 0.2),
        ];
        assert!(approx(sample_curve(&pts, CurveType::Linear, 0.125), 0.25, EPS));
        assert!(approx(sample_curve(&pts, CurveType::Linear, 0.25), 0.5, EPS));
        assert!(approx(sample_curve(&pts, CurveType::Linear, 0.625), 0.35, EPS));

        assert!(approx(sample_curve(&pts, CurveType::Step, 0.0), 0.0, EPS));
        assert!(approx(sample_curve(&pts, CurveType::Step, 0.249), 0.0, EPS));
        assert!(approx(sample_curve(&pts, CurveType::Step, 0.25), 0.5, EPS));
        assert!(approx(sample_curve(&pts, CurveType::Step, 0.999), 0.5, EPS));
        assert!(approx(sample_curve(&pts, CurveType::Step, 1.0), 0.2, EPS));
    }

    #[test]
    fn cubic_bezier_matches_parametric_eval_across_segment() {
        let p0 = CurvePoint::with_tangents(0.0, 0.0, Vec2::ZERO, Vec2::new(0.42, 0.0));
        let p1 = CurvePoint::with_tangents(1.0, 1.0, Vec2::new(-0.42, 0.0), Vec2::ZERO);
        let pts = [p0, p1];

        for i in 0..=20 {
            let u = i as f32 / 20.0;
            let p = eval_cubic_bezier_2d(p0, p1, u);
            let sampled = sample_curve(&pts, CurveType::CubicBezier, p.x);
            assert!(
                approx(sampled, p.y, 1e-4),
                "u={u}: expected {}, got {sampled}",
                p.y
            );
        }
    }

    #[test]
    fn cubic_bezier_handles_vertical_and_extreme_tangents() {
        let p0 = CurvePoint::with_tangents(0.0, 0.0, Vec2::ZERO, Vec2::new(0.0, 1.0));
        let p1 = CurvePoint::with_tangents(1.0, 1.0, Vec2::new(0.0, -1.0), Vec2::ZERO);
        let pts = [p0, p1];
        for i in 0..=50 {
            let x = i as f32 / 50.0;
            let y = sample_curve(&pts, CurveType::CubicBezier, x);
            assert!(y.is_finite());
        }
        assert!(approx(sample_curve(&pts, CurveType::CubicBezier, 0.5), 0.5, 1e-3));

        // Overshooting out-of-range X handles are clamped safely into segment span.
        let extreme = [
            CurvePoint::with_tangents(0.0, 0.0, Vec2::ZERO, Vec2::new(5.0, 0.2)),
            CurvePoint::with_tangents(1.0, 1.0, Vec2::new(-5.0, -0.2), Vec2::ZERO),
        ];
        for i in 0..=20 {
            let x = i as f32 / 20.0;
            assert!(sample_curve(&extreme, CurveType::CubicBezier, x).is_finite());
        }
    }

    #[test]
    fn catmull_rom_interpolates_knots_and_reproduces_lines() {
        let linear_pts = [
            CurvePoint::new(0.0, 0.0),
            CurvePoint::new(0.15, 0.15),
            CurvePoint::new(0.7, 0.7),
            CurvePoint::new(1.0, 1.0),
        ];
        for i in 0..=40 {
            let x = i as f32 / 40.0;
            let y = sample_curve(&linear_pts, CurveType::CatmullRom, x);
            assert!(approx(y, x, 1e-3), "x={x}: expected {x}, got {y}");
        }

        let wave = [
            CurvePoint::new(0.0, 0.0),
            CurvePoint::new(0.25, 0.9),
            CurvePoint::new(0.55, 0.2),
            CurvePoint::new(1.0, 1.0),
        ];
        for pt in &wave {
            let y = sample_curve(&wave, CurveType::CatmullRom, pt.pos.x);
            assert!(approx(y, pt.pos.y, 1e-5));
        }

        // Check C1 continuity across interior knots.
        let eps = 1e-3;
        for &k in &[0.25_f32, 0.55_f32] {
            let dl = sample_curve_derivative(&wave, CurveType::CatmullRom, k - eps);
            let dr = sample_curve_derivative(&wave, CurveType::CatmullRom, k + eps);
            assert!(approx(dl, dr, 0.15), "C1 mismatch at x={k}: {dl} vs {dr}");
        }
    }

    #[test]
    fn hermite_respects_slopes_and_tangent_modes() {
        let flat = [
            CurvePoint::new(0.0, 0.0).with_mode(TangentMode::Flat),
            CurvePoint::new(1.0, 1.0).with_mode(TangentMode::Flat),
        ];
        // Smoothstep: 3x^2 - 2x^3
        for i in 0..=20 {
            let x = i as f32 / 20.0;
            let expected = 3.0 * x * x - 2.0 * x * x * x;
            let got = sample_curve(&flat, CurveType::Hermite, x);
            assert!(approx(got, expected, 1e-4));
        }

        // Vertical tangent vector returns finite zero slope safely.
        let vert = CurvePoint::with_tangents(0.0, 0.0, Vec2::new(0.0, 10.0), Vec2::new(0.0, 10.0));
        assert_eq!(vert.in_slope(), 0.0);
        assert_eq!(vert.out_slope(), 0.0);

        // Mirrored and aligned enforcement.
        let mut m = CurvePoint::new(0.5, 0.5).with_mode(TangentMode::Mirrored);
        m.set_out_handle_pos(Vec2::new(0.7, 0.8));
        assert!(approx(m.in_tangent.x, -0.2, EPS));
        assert!(approx(m.in_tangent.y, -0.3, EPS));

        let mut a = CurvePoint::with_tangents(
            0.5,
            0.5,
            Vec2::new(-0.1, 0.0),
            Vec2::new(0.2, 0.0),
        )
        .with_mode(TangentMode::Aligned);
        a.set_out_handle_pos(Vec2::new(0.5, 0.9));
        assert!(approx(a.in_tangent.length(), 0.1, EPS));
        assert!(approx(a.in_tangent.x, 0.0, EPS));
        assert!(approx(a.in_tangent.y, -0.1, EPS));
    }

    #[test]
    fn derivatives_match_finite_differences() {
        for &ct in &[
            CurveType::Linear,
            CurveType::CubicBezier,
            CurveType::CatmullRom,
            CurveType::Hermite,
        ] {
            let pts = match ct {
                CurveType::Linear => CurvePreset::Linear.build_points(),
                CurveType::CubicBezier => CurvePreset::EaseInOut.build_points(),
                CurveType::CatmullRom => CurvePreset::Spring.build_points(),
                CurveType::Hermite => CurvePreset::EaseInOut
                    .build_points()
                    .into_iter()
                    .map(|p| p.with_mode(TangentMode::Flat))
                    .collect(),
                CurveType::Step => unreachable!(),
            };
            let h = 1e-3;
            for i in 1..10 {
                let x = i as f32 * 0.1;
                let fd = (sample_curve(&pts, ct, x + h) - sample_curve(&pts, ct, x - h)) / (2.0 * h);
                let d = sample_curve_derivative(&pts, ct, x);
                assert!(approx(d, fd, 0.05), "{ct:?} at x={x}: deriv={d}, fd={fd}");
            }
        }
        let step_pts = CurvePreset::Linear.build_points();
        assert_eq!(sample_curve_derivative(&step_pts, CurveType::Step, 0.5), 0.0);
    }

    // --- Presets ---

    #[test]
    fn all_presets_hit_endpoints_and_exhibit_expected_shapes() {
        for &preset in &CurvePreset::ALL {
            let pts = preset.build_points();
            let ct = preset.curve_type();
            assert!(pts.len() >= 2);
            let y0 = sample_curve(&pts, ct, 0.0);
            let y1 = sample_curve(&pts, ct, 1.0);
            assert!(approx(y0, 0.0, 0.02), "{preset:?} start={y0}");
            assert!(approx(y1, 1.0, 0.02), "{preset:?} end={y1}");

            assert!(approx(eval_preset_easing(preset, 0.0), 0.0, 1e-4));
            assert!(approx(eval_preset_easing(preset, 1.0), 1.0, 1e-4));
        }

        let ei = CurvePreset::EaseIn;
        assert!(sample_curve(&ei.build_points(), ei.curve_type(), 0.25) < 0.25);

        let eo = CurvePreset::EaseOut;
        assert!(sample_curve(&eo.build_points(), eo.curve_type(), 0.25) > 0.25);

        let eio = CurvePreset::EaseInOut;
        assert!(sample_curve(&eio.build_points(), eio.curve_type(), 0.25) < 0.25);
        assert!(sample_curve(&eio.build_points(), eio.curve_type(), 0.75) > 0.75);

        // Bounce hits peak 1.0 and dips below 1.0 during rebound.
        let bnc = CurvePreset::Bounce;
        let bnc_pts = bnc.build_points();
        let dip = sample_curve(&bnc_pts, bnc.curve_type(), 0.545);
        assert!(dip < 0.85, "expected bounce dip, got {dip}");

        // Elastic and Spring overshoot 1.0.
        let ela_pts = CurvePreset::Elastic.build_points();
        let max_ela = (0..=100)
            .map(|i| sample_curve(&ela_pts, CurvePreset::Elastic.curve_type(), i as f32 / 100.0))
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(max_ela > 1.15, "expected elastic overshoot, got {max_ela}");

        let spr_pts = CurvePreset::Spring.build_points();
        let max_spr = (0..=100)
            .map(|i| sample_curve(&spr_pts, CurvePreset::Spring.curve_type(), i as f32 / 100.0))
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(max_spr > 1.08, "expected spring overshoot, got {max_spr}");
    }

    // --- LUT baking & lookup ---

    #[test]
    fn bake_curve_lut_and_evaluate_lut_roundtrip() {
        let mut empty: [f32; 0] = [];
        bake_curve_lut(&CurvePreset::Linear.build_points(), CurveType::Linear, &mut empty);
        assert_eq!(evaluate_lut(&empty, 0.5), 0.0);

        let mut single = [0.0_f32; 1];
        bake_curve_lut(&[CurvePoint::new(0.0, 0.42)], CurveType::Linear, &mut single);
        assert!(approx(single[0], 0.42, EPS));
        assert!(approx(evaluate_lut(&single, 0.8), 0.42, EPS));

        let pts = CurvePreset::EaseInOut.build_points();
        let lut = bake_curve_lut_vec(&pts, CurveType::CubicBezier, 256);
        assert_eq!(lut.len(), 256);
        assert!(approx(lut[0], 0.0, EPS));
        assert!(approx(lut[255], 1.0, EPS));

        for i in 0..=50 {
            let t = i as f32 / 50.0;
            let exact = sample_curve(&pts, CurveType::CubicBezier, t);
            let from_lut = evaluate_lut(&lut, t);
            assert!(approx(from_lut, exact, 2e-3), "t={t}: exact={exact}, lut={from_lut}");
        }

        // Clamping beyond [0, 1].
        assert!(approx(evaluate_lut(&lut, -1.0), lut[0], EPS));
        assert!(approx(evaluate_lut(&lut, 2.0), lut[255], EPS));
        assert_eq!(evaluate_lut(&lut, f32::NAN), 0.0);
    }

    // --- Coordinate mapping & snapping ---

    #[test]
    fn domain_screen_roundtrip_and_degenerate_guards() {
        let canvas = Rect::from_coords(50.0, 100.0, 450.0, 300.0);
        let dmin = Vec2::new(-2.0, -1.0);
        let dmax = Vec2::new(8.0, 3.0);

        for p in [
            Vec2::new(-2.0, -1.0),
            Vec2::new(8.0, 3.0),
            Vec2::new(3.0, 1.0),
            Vec2::new(0.5, 2.25),
        ] {
            let s = domain_to_screen(p, canvas, dmin, dmax);
            let back = screen_to_domain(s, canvas, dmin, dmax);
            assert!(approx(back.x, p.x, 1e-4) && approx(back.y, p.y, 1e-4));
        }

        // Y is inverted on screen: higher domain Y maps to smaller screen Y.
        let low = domain_to_screen(Vec2::new(0.0, -1.0), canvas, dmin, dmax);
        let high = domain_to_screen(Vec2::new(0.0, 3.0), canvas, dmin, dmax);
        assert!(high.y < low.y);

        // Degenerate domain/canvas must remain finite.
        let s = domain_to_screen(Vec2::ONE, Rect::ZERO, Vec2::ONE, Vec2::ONE);
        assert!(s.x.is_finite() && s.y.is_finite());
        let d = screen_to_domain(Vec2::ONE, Rect::ZERO, Vec2::ZERO, Vec2::ONE);
        assert!(d.x.is_finite() && d.y.is_finite());

        assert!(approx(snap_value(0.13, 0.05), 0.15, EPS));
        assert!(approx(snap_value(0.12, 0.05), 0.10, EPS));
        assert_eq!(snap_value(0.13, 0.0), 0.13);
        assert_eq!(snap_value(0.13, -1.0), 0.13);
    }

    // --- State mutations, hit-testing, and undo/redo ---

    #[test]
    fn insert_move_remove_and_undo_redo_lifecycle() {
        let mut state = CurveEditorState::from_preset("Anim", CurvePreset::Linear);
        state.max_undo = 3;
        assert_eq!(state.points.len(), 2);

        let inserted = state.insert_point(Vec2::new(0.5, 0.25)).unwrap();
        assert_eq!(inserted, 1);
        assert_eq!(state.points.len(), 3);
        assert!(state.can_undo());

        // Locked endpoints reject removal and retain X coordinate.
        assert!(!state.remove_point(0));
        assert!(!state.remove_point(2));
        assert!(state.move_point(0, Vec2::new(0.3, 0.2), false));
        assert_eq!(state.points[0].pos.x, 0.0);
        assert!(approx(state.points[0].pos.y, 0.2, EPS));

        // Moving middle point updates and sorts cleanly.
        assert!(state.move_point(1, Vec2::new(0.75, 0.6), false));
        assert!(approx(state.points[1].pos.x, 0.75, EPS));

        // Remove interior point.
        assert!(state.remove_point(1));
        assert_eq!(state.points.len(), 2);

        // Undo brings back interior point; redo removes it again.
        assert!(state.undo());
        assert_eq!(state.points.len(), 3);
        assert!(state.redo());
        assert_eq!(state.points.len(), 2);

        // New edit invalidates redo stack and respects max_undo cap.
        state.push_undo_snapshot();
        assert!(!state.can_redo());
        for i in 1..=10 {
            state.move_point(1, Vec2::new(1.0, i as f32 * 0.05), false);
            state.push_undo_snapshot();
        }
        assert!(state.undo_stack.len() <= state.max_undo);
    }

    #[test]
    fn hit_test_prioritizes_tangents_over_nodes() {
        let mut state = CurveEditorState::from_preset("Test", CurvePreset::EaseInOut);
        state.selected_point = Some(0);
        state.points[0].out_tangent = Vec2::new(0.01, 0.01);
        let canvas = Rect::from_coords(0.0, 0.0, 200.0, 200.0);
        let p0_scr = domain_to_screen(state.points[0].pos, canvas, state.domain_min, state.domain_max);
        assert_eq!(
            hit_test_handles(&state, p0_scr, canvas),
            Some(CurveHandle::OutTangent(0))
        );

        let far = Vec2::new(100.0, 100.0);
        assert_eq!(hit_test_handles(&state, far, canvas), None);
    }

    #[test]
    fn distance_to_curve_screen_is_zero_on_curve() {
        let state = CurveEditorState::from_preset("Line", CurvePreset::Linear);
        let canvas = Rect::from_coords(0.0, 0.0, 200.0, 200.0);
        let mid = domain_to_screen(Vec2::new(0.5, 0.5), canvas, state.domain_min, state.domain_max);
        let off = domain_to_screen(Vec2::new(0.5, 0.75), canvas, state.domain_min, state.domain_max);
        assert!(distance_to_curve_screen(&state, mid, canvas, 32) < 0.5);
        assert!(distance_to_curve_screen(&state, off, canvas, 32) > 25.0);
    }

    // --- Full Context widget integration tests ---

    #[test]
    fn widget_renders_valid_draw_data_for_all_curve_types() {
        let mut ctx = setup_ctx();
        let mut state = CurveEditorState::from_preset("Editor", CurvePreset::EaseInOut);
        state.playhead_t = Some(0.35);

        for &ct in &CurveType::ALL {
            state.curve_type = ct;
            run_frame(&mut ctx, &mut state);
            assert_draw_data_valid(&ctx);
            assert!(!state.last_canvas_rect.is_empty());
        }
    }

    #[test]
    fn widget_drag_point_records_single_undo_snapshot() {
        let mut ctx = setup_ctx();
        let mut state = CurveEditorState::from_preset("Drag", CurvePreset::EaseInOut);
        state.flags.remove(CurveEditorFlags::LOCK_ENDPOINTS_X);
        state.insert_point(Vec2::new(0.5, 0.5));
        state.clear_history();

        // Frame 1: lay out canvas.
        assert!(!run_frame(&mut ctx, &mut state));
        let canvas = state.last_canvas_rect;
        let p_mid = domain_to_screen(state.points[1].pos, canvas, state.domain_min, state.domain_max);

        // Frame 2: press on middle node.
        ctx.add_mouse_pos_event(p_mid.x, p_mid.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        run_frame(&mut ctx, &mut state);
        assert_eq!(state.active_handle, Some(CurveHandle::Point(1)));

        // Frames 3 & 4: drag upward twice -> only one undo snapshot added.
        ctx.add_mouse_pos_event(p_mid.x, p_mid.y - 30.0);
        assert!(run_frame(&mut ctx, &mut state));
        ctx.add_mouse_pos_event(p_mid.x, p_mid.y - 55.0);
        assert!(run_frame(&mut ctx, &mut state));
        assert_eq!(state.undo_stack.len(), 1);
        assert!(state.points[1].pos.y > 0.65);

        // Frame 5: release.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        run_frame(&mut ctx, &mut state);
        assert!(state.active_handle.is_none());
    }

    #[test]
    fn widget_read_only_and_disabled_block_edits() {
        let mut ctx = setup_ctx();
        let mut state = CurveEditorState::from_preset("RO", CurvePreset::Linear);
        state.flags.insert(CurveEditorFlags::READ_ONLY);

        run_frame(&mut ctx, &mut state);
        let canvas = state.last_canvas_rect;
        let p0 = domain_to_screen(state.points[0].pos, canvas, state.domain_min, state.domain_max);

        ctx.add_mouse_pos_event(p0.x, p0.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        assert!(!run_frame(&mut ctx, &mut state));
        assert!(state.active_handle.is_none());

        // Disabled scope also blocks edits even without READ_ONLY.
        state.flags.remove(CurveEditorFlags::READ_ONLY);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(500.0, 400.0), Cond::ALWAYS);
        ctx.begin("DisabledCurve");
        ctx.begin_disabled(true);
        assert!(!draw_curve_editor(&mut ctx, &mut state));
        ctx.end_disabled();
        ctx.end();
        ctx.render();
        assert!(state.active_handle.is_none());
    }

    #[test]
    fn widget_respects_skip_items_and_right_click_delete() {
        let mut ctx = setup_ctx();
        let mut state = CurveEditorState::from_preset("Del", CurvePreset::Linear);
        state.insert_point(Vec2::new(0.5, 0.5));
        assert_eq!(state.points.len(), 3);

        // Collapsed window sets skip_items -> early return without panicking.
        ctx.new_frame();
        ctx.set_next_window_collapsed(true, Cond::ALWAYS);
        ctx.begin("Collapsed");
        assert!(!draw_curve_editor(&mut ctx, &mut state));
        ctx.end();
        ctx.render();

        // Right-click interior point removes it.
        run_frame(&mut ctx, &mut state);
        let canvas = state.last_canvas_rect;
        let mid = domain_to_screen(state.points[1].pos, canvas, state.domain_min, state.domain_max);
        ctx.add_mouse_pos_event(mid.x, mid.y);
        ctx.add_mouse_button_event(MouseButton::Right, true);
        assert!(run_frame(&mut ctx, &mut state));
        assert_eq!(state.points.len(), 2);
    }

    #[test]
    fn widget_keyboard_delete_undo_and_redo() {
        let mut ctx = setup_ctx();
        let mut state = CurveEditorState::from_preset("Keys", CurvePreset::Linear);
        state.insert_point(Vec2::new(0.5, 0.5));
        state.selected_point = Some(1);

        // Focus window.
        run_frame(&mut ctx, &mut state);
        assert_eq!(state.points.len(), 3);

        // Press Delete.
        ctx.add_key_event(Key::Delete, true);
        assert!(run_frame(&mut ctx, &mut state));
        assert_eq!(state.points.len(), 2);
        ctx.add_key_event(Key::Delete, false);
        run_frame(&mut ctx, &mut state);

        // Ctrl+Z -> undo restores point.
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::Z, true);
        assert!(run_frame(&mut ctx, &mut state));
        assert_eq!(state.points.len(), 3);
        ctx.add_key_event(Key::Z, false);
        run_frame(&mut ctx, &mut state);

        // Ctrl+Y -> redo removes point again.
        ctx.add_key_event(Key::Y, true);
        assert!(run_frame(&mut ctx, &mut state));
        assert_eq!(state.points.len(), 2);
        ctx.add_key_event(Key::Y, false);
        ctx.add_key_event(Key::LeftCtrl, false);
        run_frame(&mut ctx, &mut state);
    }

    #[test]
    fn widget_snap_to_grid_and_tangent_drag() {
        let mut ctx = setup_ctx();
        let mut state = CurveEditorState::from_preset("Snap", CurvePreset::EaseInOut);
        state.flags.insert(CurveEditorFlags::SNAP_TO_GRID);
        state.grid.snap_step_x = 0.25;
        state.grid.snap_step_y = 0.25;
        state.selected_point = Some(0);

        run_frame(&mut ctx, &mut state);
        let canvas = state.last_canvas_rect;
        let out_h = domain_to_screen(
            state.points[0].out_handle_pos(),
            canvas,
            state.domain_min,
            state.domain_max,
        );

        // Grab outgoing tangent handle of point 0.
        ctx.add_mouse_pos_event(out_h.x, out_h.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        run_frame(&mut ctx, &mut state);
        assert_eq!(state.active_handle, Some(CurveHandle::OutTangent(0)));

        // Drag to roughly (0.52, 0.23) -> snaps to (0.5, 0.25).
        let target = domain_to_screen(
            Vec2::new(0.52, 0.23),
            canvas,
            state.domain_min,
            state.domain_max,
        );
        ctx.add_mouse_pos_event(target.x, target.y);
        assert!(run_frame(&mut ctx, &mut state));
        let h = state.points[0].out_handle_pos();
        assert!(approx(h.x, 0.5, EPS), "expected snapped x=0.5, got {}", h.x);
        assert!(approx(h.y, 0.25, EPS), "expected snapped y=0.25, got {}", h.y);

        ctx.add_mouse_button_event(MouseButton::Left, false);
        run_frame(&mut ctx, &mut state);
    }

    #[test]
    fn widget_double_click_inserts_and_deletes_point() {
        let mut ctx = setup_ctx();
        let mut state = CurveEditorState::from_preset("Dbl", CurvePreset::Linear);
        assert_eq!(state.points.len(), 2);

        run_frame(&mut ctx, &mut state);
        let canvas = state.last_canvas_rect;
        let empty = domain_to_screen(Vec2::new(0.4, 0.6), canvas, state.domain_min, state.domain_max);

        // Drive two real clicks within mouse_double_click_time on empty canvas.
        ctx.add_mouse_pos_event(empty.x, empty.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        run_frame(&mut ctx, &mut state);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        run_frame(&mut ctx, &mut state);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        assert!(run_frame(&mut ctx, &mut state));
        assert_eq!(state.points.len(), 3);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        run_frame(&mut ctx, &mut state);

        // Now double-click the newly inserted point to remove it.
        let pt_scr = domain_to_screen(state.points[1].pos, canvas, state.domain_min, state.domain_max);
        ctx.add_mouse_pos_event(pt_scr.x, pt_scr.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        run_frame(&mut ctx, &mut state);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        run_frame(&mut ctx, &mut state);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        assert!(run_frame(&mut ctx, &mut state));
        assert_eq!(state.points.len(), 2);
    }

    #[test]
    fn bounce_preset_uses_cusp_tangents_and_stays_bounded() {
        let pts = CurvePreset::Bounce.build_points();
        assert_eq!(pts.len(), 8);
        for i in 0..=100 {
            let x = i as f32 / 100.0;
            let y = sample_curve(&pts, CurveType::Hermite, x);
            assert!(y >= -0.05 && y <= 1.05, "bounce out of range at x={x}: {y}");
        }
    }

    #[test]
    fn max_points_limit_prevents_unbounded_growth() {
        let mut state = CurveEditorState::from_preset("Cap", CurvePreset::Linear);
        state.max_points = 4;
        assert!(state.insert_point(Vec2::new(0.25, 0.25)).is_some());
        assert!(state.insert_point(Vec2::new(0.75, 0.75)).is_some());
        assert_eq!(state.points.len(), 4);
        assert!(state.insert_point(Vec2::new(0.5, 0.5)).is_none());
        assert_eq!(state.points.len(), 4);
    }

    #[test]
    fn curve_colors_from_context_uses_style_colors() {
        let ctx = setup_ctx();
        let pal = CurveColors::from_context(&ctx);
        assert_eq!(pal.border, ctx.get_color_u32(Col::Border));
        assert_eq!(pal.text, ctx.get_color_u32(Col::Text));
        assert_eq!(pal.text_dim, ctx.get_color_u32(Col::TextDisabled));
    }

    #[test]
    fn tangent_mode_flat_and_free_roundtrip() {
        let mut pt = CurvePoint::with_tangents(
            0.5,
            0.5,
            Vec2::new(-0.2, -0.4),
            Vec2::new(0.2, 0.4),
        )
        .with_mode(TangentMode::Flat);
        pt.enforce_tangent_mode(true);
        assert_eq!(pt.in_tangent.y, 0.0);
        assert_eq!(pt.out_tangent.y, 0.0);

        pt.tangent_mode = TangentMode::Free;
        pt.set_out_handle_pos(Vec2::new(0.8, 0.9));
        assert!(approx(pt.out_tangent.x, 0.3, EPS));
        assert!(approx(pt.out_tangent.y, 0.4, EPS));
        assert_eq!(pt.in_tangent.y, 0.0);
    }
}
