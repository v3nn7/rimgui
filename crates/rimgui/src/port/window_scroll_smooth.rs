// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 scrolling helpers and smooth inertia engine.
//!
//! Covers:
//! - [`ScrollAlignMode`]: `Center`, `Top`, `Bottom`, `Left`, `Right`, and
//!   `AlwaysVisible` alignment policies for target and rect scrolling.
//! - [`ScrollTargetRequest`]: structured, axis-independent pending scroll
//!   request supporting absolute offsets, aligned positions, and padded rects.
//! - [`SmoothScrollState`] & [`SmoothScrollConfig`]: frame-rate independent
//!   exponential target damping, exact analytical friction momentum, and
//!   configurable overscroll handling (`Clamp`, `RubberBand`, `Allow`).
//! - [`calc_scroll_from_pos`] & [`calc_scroll_here`]: exact 1:1 ports of Dear
//!   ImGui's `SetScrollFromPosX/Y`, `SetScrollHereX/Y`, and
//!   `CalcNextScrollFromScrollTargetAndClamp`.
//! - [`scroll_to_rect`]: content-space and screen-space rect bring-into-view
//!   solver with anti-oscillation handling for oversized items.
//! - [`update_smooth_scroll`]: advances damping, momentum, rubber-band spring
//!   return, and boundary clamping with subpixel preservation.
//! - [`calc_edge_autoscroll_velocity`]: drag/selection edge auto-scroll speed
//!   computation with dead-zone, power curve, overlap handling, and outside
//!   pointer boost.
//! - Additional scrollbar layout, grab metric, mouse-wheel step, rubber-band
//!   pull curve, virtualized index range, wheel accumulator, flick velocity
//!   estimator, and [`Window`] integration adapters.
//!
//! Pure safe Rust (Edition 2024), zero external dependencies, zero heap
//! allocations, zero `unsafe`, zero `static mut`, zero `Rc<RefCell>`.

use crate::internal::Window;
use crate::port::scroll_api::{DEFAULT_SCROLL_CENTER_RATIO, SCROLL_TARGET_NONE};
use crate::types::{LayoutType, Rect, Vec2};

/// Default exponential damping rate (1/s) for target tracking.
pub const DEFAULT_SCROLL_DAMPING: f32 = 12.0;

/// Default exponential friction rate (1/s) for momentum inertia.
pub const DEFAULT_SCROLL_FRICTION: f32 = 6.0;

/// Default distance threshold (px) below which smooth scroll snaps to target.
pub const DEFAULT_SNAP_EPSILON: f32 = 0.25;

/// Default velocity threshold (px/s) below which inertia halts.
pub const DEFAULT_VELOCITY_STOP_THRESHOLD: f32 = 4.0;

/// Default maximum velocity magnitude (px/s) clamped during updates.
pub const DEFAULT_MAX_SCROLL_VELOCITY: f32 = 12_000.0;

/// Default upper clamp for simulation timestep `dt` (seconds).
pub const DEFAULT_MAX_SCROLL_DT: f32 = 0.1;

/// Default maximum rubber-band overscroll excursion (px).
pub const DEFAULT_OVERSCROLL_MAX: f32 = 48.0;

/// Default rubber-band spring return stiffness (1/s).
pub const DEFAULT_OVERSCROLL_STIFFNESS: f32 = 18.0;

/// Default resistance factor applied to outward velocity while overscrolled.
pub const DEFAULT_OVERSCROLL_DRAG_FACTOR: f32 = 0.35;

/// Default edge auto-scroll hot-zone margin (px).
pub const DEFAULT_EDGE_AUTOSCROLL_MARGIN: f32 = 24.0;

/// Default edge auto-scroll minimum creep speed (px/s).
pub const DEFAULT_EDGE_AUTOSCROLL_MIN_SPEED: f32 = 60.0;

/// Default edge auto-scroll maximum speed at the viewport border (px/s).
pub const DEFAULT_EDGE_AUTOSCROLL_MAX_SPEED: f32 = 900.0;

/// Default tolerance used by Dear ImGui when matching `last_item_rect.max.x`
/// against `dc.cursor_pos_prev_line.x` in horizontal layouts.
const HORIZ_ITEM_MATCH_EPS: f32 = 0.001;

/// Threshold below which friction is treated as zero (linear integration limit).
const FRICTION_ZERO_EPS: f32 = 1.0e-5;

/// Maximum number of drag samples kept in [`FlickVelocityEstimator`].
pub const FLICK_SAMPLE_CAPACITY: usize = 8;

/// Default maximum age (seconds) of drag samples used for flick velocity.
pub const DEFAULT_FLICK_MAX_AGE: f32 = 0.12;

/// Default viewport fraction cap used by Dear ImGui's mouse wheel scrolling.
const WHEEL_VIEWPORT_FRACTION: f32 = 0.67;

/// Default font-size multiplier used by Dear ImGui's vertical wheel scrolling.
const WHEEL_VERTICAL_LINES: f32 = 5.0;

/// Default font-size multiplier used by Dear ImGui's horizontal wheel scrolling.
const WHEEL_HORIZONTAL_LINES: f32 = 3.0;

// ---------------------------------------------------------------------------
// Internal numeric helpers
// ---------------------------------------------------------------------------

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn sanitize_max(max_val: f32) -> f32 {
    if max_val.is_finite() {
        max_val.max(0.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_vec2_max(v: Vec2) -> Vec2 {
    Vec2::new(sanitize_max(v.x), sanitize_max(v.y))
}

#[inline]
fn clamp_axis(v: f32, max_val: f32) -> f32 {
    let m = sanitize_max(max_val);
    finite_or(v, 0.0).clamp(0.0, m)
}

#[inline]
fn trunc_if(v: f32, truncate: bool) -> f32 {
    if truncate { v.trunc() } else { v }
}

#[inline]
fn is_target_set(v: f32) -> bool {
    v.is_finite() && v < SCROLL_TARGET_NONE
}

#[inline]
fn sanitize_dt(dt: f32, max_dt: f32) -> f32 {
    if !dt.is_finite() || dt <= 0.0 {
        return 0.0;
    }
    let cap = if max_dt.is_finite() && max_dt > 0.0 {
        max_dt
    } else {
        DEFAULT_MAX_SCROLL_DT
    };
    dt.min(cap)
}

/// Frame-rate independent exponential smoothing factor: `1 - exp(-rate * dt)`.
#[inline]
fn exp_alpha(rate: f32, dt: f32) -> f32 {
    if !rate.is_finite() || rate <= 0.0 || dt <= 0.0 {
        return 0.0;
    }
    (1.0 - (-rate * dt).exp()).clamp(0.0, 1.0)
}

/// Exact analytical displacement and end velocity for `dv/dt = -friction * v`.
#[inline]
fn integrate_friction(v0: f32, friction: f32, dt: f32) -> (f32, f32) {
    if dt <= 0.0 || !v0.is_finite() || v0 == 0.0 {
        return (0.0, finite_or(v0, 0.0));
    }
    let k = if friction.is_finite() && friction > 0.0 {
        friction
    } else {
        0.0
    };
    if k < FRICTION_ZERO_EPS {
        return (v0 * dt, v0);
    }
    let decay = (-k * dt).exp();
    let dx = v0 * (1.0 - decay) / k;
    let v1 = v0 * decay;
    (dx, v1)
}

// ---------------------------------------------------------------------------
// Core enums
// ---------------------------------------------------------------------------

/// Alignment strategy controlling how a target position or rectangle is framed
/// within a scrollable viewport.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScrollAlignMode {
    /// Center the target in the viewport (Dear ImGui ratio `0.5`).
    #[default]
    Center = 0,
    /// Align the target's top edge with the top of the viewport (ratio `0.0`).
    Top = 1,
    /// Align the target's bottom edge with the bottom of the viewport (ratio `1.0`).
    Bottom = 2,
    /// Align the target's left edge with the left of the viewport (ratio `0.0`).
    Left = 3,
    /// Align the target's right edge with the right of the viewport (ratio `1.0`).
    Right = 4,
    /// Scroll only the minimal amount necessary to make the target visible;
    /// leave scroll unchanged if already completely in view.
    AlwaysVisible = 5,
}

impl ScrollAlignMode {
    /// All six alignment modes in declaration order.
    pub const ALL: [Self; 6] = [
        Self::Center,
        Self::Top,
        Self::Bottom,
        Self::Left,
        Self::Right,
        Self::AlwaysVisible,
    ];

    /// Converts this mode to a Dear ImGui center ratio on the X axis.
    ///
    /// Returns `None` for [`Self::AlwaysVisible`] because minimal visibility
    /// depends on the current scroll offset and item bounds.
    #[inline]
    pub const fn center_ratio_x(self) -> Option<f32> {
        match self {
            Self::Center => Some(0.5),
            Self::Left | Self::Top => Some(0.0),
            Self::Right | Self::Bottom => Some(1.0),
            Self::AlwaysVisible => None,
        }
    }

    /// Converts this mode to a Dear ImGui center ratio on the Y axis.
    ///
    /// Returns `None` for [`Self::AlwaysVisible`].
    #[inline]
    pub const fn center_ratio_y(self) -> Option<f32> {
        match self {
            Self::Center => Some(0.5),
            Self::Top | Self::Left => Some(0.0),
            Self::Bottom | Self::Right => Some(1.0),
            Self::AlwaysVisible => None,
        }
    }

    /// Converts this mode to a numeric ratio (`0.0`, `0.5`, or `1.0`), falling
    /// back to `DEFAULT_SCROLL_CENTER_RATIO` (`0.5`) for `AlwaysVisible`.
    #[inline]
    pub const fn to_center_ratio(self) -> f32 {
        match self {
            Self::Top | Self::Left => 0.0,
            Self::Center | Self::AlwaysVisible => DEFAULT_SCROLL_CENTER_RATIO,
            Self::Bottom | Self::Right => 1.0,
        }
    }

    /// Maps a Dear ImGui center ratio (`0.0..=1.0`) to the nearest vertical
    /// alignment mode.
    #[inline]
    pub fn from_center_ratio_y(ratio: f32) -> Self {
        if !ratio.is_finite() {
            return Self::Center;
        }
        if ratio <= 0.25 {
            Self::Top
        } else if ratio >= 0.75 {
            Self::Bottom
        } else {
            Self::Center
        }
    }

    /// Maps a Dear ImGui center ratio (`0.0..=1.0`) to the nearest horizontal
    /// alignment mode.
    #[inline]
    pub fn from_center_ratio_x(ratio: f32) -> Self {
        if !ratio.is_finite() {
            return Self::Center;
        }
        if ratio <= 0.25 {
            Self::Left
        } else if ratio >= 0.75 {
            Self::Right
        } else {
            Self::Center
        }
    }

    /// Returns `true` if this mode performs minimal bring-into-view scrolling.
    #[inline]
    pub const fn is_minimal(self) -> bool {
        matches!(self, Self::AlwaysVisible)
    }

    /// Returns `true` if this mode is primarily horizontal (`Left` / `Right`).
    #[inline]
    pub const fn is_horizontal(self) -> bool {
        matches!(self, Self::Left | Self::Right)
    }

    /// Returns `true` if this mode is primarily vertical (`Top` / `Bottom`).
    #[inline]
    pub const fn is_vertical(self) -> bool {
        matches!(self, Self::Top | Self::Bottom)
    }

    /// Returns a static human-readable label for debugging and UI selectors.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Center => "Center",
            Self::Top => "Top",
            Self::Bottom => "Bottom",
            Self::Left => "Left",
            Self::Right => "Right",
            Self::AlwaysVisible => "AlwaysVisible",
        }
    }
}

/// Identifies one or both scroll axes for scoped state operations.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScrollAxis {
    /// Horizontal axis only.
    X = 0,
    /// Vertical axis only.
    Y = 1,
    /// Both horizontal and vertical axes.
    #[default]
    Both = 2,
}

impl ScrollAxis {
    /// Returns `true` if this selection includes the X axis.
    #[inline]
    pub const fn includes_x(self) -> bool {
        matches!(self, Self::X | Self::Both)
    }

    /// Returns `true` if this selection includes the Y axis.
    #[inline]
    pub const fn includes_y(self) -> bool {
        matches!(self, Self::Y | Self::Both)
    }
}

/// Controls how [`update_smooth_scroll`] behaves when scroll moves past
/// `[0.0, scroll_max]`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScrollOverscrollMode {
    /// Hard-clamp to `[0.0, scroll_max]` and zero velocity on contact.
    #[default]
    Clamp = 0,
    /// Permit bounded excursion past the edge with drag resistance and spring
    /// return back into `[0.0, scroll_max]`.
    RubberBand = 1,
    /// Leave scroll unclamped while still reporting signed overscroll.
    Allow = 2,
}

/// Specifies what kind of value is stored in a [`ScrollTargetRequest`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScrollRequestKind {
    /// Request contains no pending target.
    #[default]
    None = 0,
    /// Direct scroll offset in `[0, scroll_max]`.
    Offset = 1,
    /// Content-space point aligned with `center_ratio` or `align_*`.
    Position = 2,
    /// Content-space rectangle framed using `align_x`/`align_y` and `padding`.
    Rect = 3,
}

// ---------------------------------------------------------------------------
// ScrollTargetRequest
// ---------------------------------------------------------------------------

/// Axis-independent scroll request that can target a raw offset, a
/// content-space position, or a content-space rectangle.
///
/// Mirrors Dear ImGui's `ScrollTarget` + `ScrollTargetCenterRatio` while also
/// supporting `AlwaysVisible`, padding, rectangle extents, and smooth vs.
/// instant transitions.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ScrollTargetRequest {
    /// Interpretation of the horizontal component.
    pub kind_x: ScrollRequestKind,
    /// Interpretation of the vertical component.
    pub kind_y: ScrollRequestKind,
    /// Target offset or point (uses `SCROLL_TARGET_NONE` when unset).
    pub target: Vec2,
    /// Optional content-space rectangle when `kind_x` or `kind_y` is `Rect`.
    pub target_rect: Rect,
    /// Alignment ratio in `[0.0, 1.0]` used for `Position` requests.
    pub center_ratio: Vec2,
    /// Horizontal alignment policy.
    pub align_x: ScrollAlignMode,
    /// Vertical alignment policy.
    pub align_y: ScrollAlignMode,
    /// Extra breathing room around target points or rects (px).
    pub padding: Vec2,
    /// When `true`, snap immediately instead of animating smoothly.
    pub instant: bool,
}

impl Default for ScrollTargetRequest {
    #[inline]
    fn default() -> Self {
        Self::none()
    }
}

impl ScrollTargetRequest {
    /// Creates an empty scroll request with no pending axes.
    #[inline]
    pub const fn none() -> Self {
        Self {
            kind_x: ScrollRequestKind::None,
            kind_y: ScrollRequestKind::None,
            target: Vec2::new(SCROLL_TARGET_NONE, SCROLL_TARGET_NONE),
            target_rect: Rect::ZERO,
            center_ratio: Vec2::new(DEFAULT_SCROLL_CENTER_RATIO, DEFAULT_SCROLL_CENTER_RATIO),
            align_x: ScrollAlignMode::Center,
            align_y: ScrollAlignMode::Center,
            padding: Vec2::ZERO,
            instant: false,
        }
    }

    /// Requests direct scrolling to `(x, y)` scroll offsets.
    #[inline]
    pub fn to_offset(x: f32, y: f32) -> Self {
        let mut req = Self::none();
        if x.is_finite() {
            req.kind_x = ScrollRequestKind::Offset;
            req.target.x = x;
            req.center_ratio.x = 0.0;
        }
        if y.is_finite() {
            req.kind_y = ScrollRequestKind::Offset;
            req.target.y = y;
            req.center_ratio.y = 0.0;
        }
        req
    }

    /// Requests direct horizontal scrolling to `x`.
    #[inline]
    pub fn to_offset_x(x: f32) -> Self {
        let mut req = Self::none();
        if x.is_finite() {
            req.kind_x = ScrollRequestKind::Offset;
            req.target.x = x;
            req.center_ratio.x = 0.0;
        }
        req
    }

    /// Requests direct vertical scrolling to `y`.
    #[inline]
    pub fn to_offset_y(y: f32) -> Self {
        let mut req = Self::none();
        if y.is_finite() {
            req.kind_y = ScrollRequestKind::Offset;
            req.target.y = y;
            req.center_ratio.y = 0.0;
        }
        req
    }

    /// Requests scrolling to align content-space point `pos`.
    #[inline]
    pub fn to_pos(pos: Vec2, align_x: ScrollAlignMode, align_y: ScrollAlignMode) -> Self {
        let mut req = Self::none();
        if pos.x.is_finite() {
            req.kind_x = ScrollRequestKind::Position;
            req.target.x = pos.x;
            req.align_x = align_x;
            req.center_ratio.x = align_x.to_center_ratio();
        }
        if pos.y.is_finite() {
            req.kind_y = ScrollRequestKind::Position;
            req.target.y = pos.y;
            req.align_y = align_y;
            req.center_ratio.y = align_y.to_center_ratio();
        }
        req
    }

    /// Requests scrolling to position a content-space point using explicit
    /// Dear ImGui center ratios.
    #[inline]
    pub fn to_pos_with_ratio(pos: Vec2, center_ratio: Vec2) -> Self {
        let mut req = Self::none();
        if pos.x.is_finite() && center_ratio.x.is_finite() {
            req.kind_x = ScrollRequestKind::Position;
            req.target.x = pos.x;
            req.center_ratio.x = center_ratio.x;
            req.align_x = ScrollAlignMode::from_center_ratio_x(center_ratio.x);
        }
        if pos.y.is_finite() && center_ratio.y.is_finite() {
            req.kind_y = ScrollRequestKind::Position;
            req.target.y = pos.y;
            req.center_ratio.y = center_ratio.y;
            req.align_y = ScrollAlignMode::from_center_ratio_y(center_ratio.y);
        }
        req
    }

    /// Requests scrolling to bring content-space `rect` into view.
    #[inline]
    pub fn to_rect(
        rect: Rect,
        align_x: ScrollAlignMode,
        align_y: ScrollAlignMode,
        padding: Vec2,
    ) -> Self {
        let valid_x = rect.min.x.is_finite() && rect.max.x.is_finite();
        let valid_y = rect.min.y.is_finite() && rect.max.y.is_finite();
        let mut req = Self::none();
        req.target_rect = rect;
        req.padding = Vec2::new(sanitize_max(padding.x), sanitize_max(padding.y));
        if valid_x {
            req.kind_x = ScrollRequestKind::Rect;
            req.align_x = align_x;
            req.center_ratio.x = align_x.to_center_ratio();
            req.target.x = (rect.min.x + rect.max.x) * 0.5;
        }
        if valid_y {
            req.kind_y = ScrollRequestKind::Rect;
            req.align_y = align_y;
            req.center_ratio.y = align_y.to_center_ratio();
            req.target.y = (rect.min.y + rect.max.y) * 0.5;
        }
        req
    }

    /// Marks this request as an immediate snap (no smoothing animation).
    #[inline]
    pub const fn instant(mut self) -> Self {
        self.instant = true;
        self
    }

    /// Sets extra padding around the target point or rectangle.
    #[inline]
    pub fn with_padding(mut self, padding: Vec2) -> Self {
        self.padding = Vec2::new(sanitize_max(padding.x), sanitize_max(padding.y));
        self
    }

    /// Restricts this request to a single axis.
    #[inline]
    pub fn with_axis(mut self, axis: ScrollAxis) -> Self {
        if !axis.includes_x() {
            self.clear_axis(ScrollAxis::X);
        }
        if !axis.includes_y() {
            self.clear_axis(ScrollAxis::Y);
        }
        self
    }

    /// Returns `true` if a horizontal request is active.
    #[inline]
    pub fn has_x(&self) -> bool {
        self.kind_x != ScrollRequestKind::None
    }

    /// Returns `true` if a vertical request is active.
    #[inline]
    pub fn has_y(&self) -> bool {
        self.kind_y != ScrollRequestKind::None
    }

    /// Returns `true` if neither axis has an active request.
    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.has_x() && !self.has_y()
    }

    /// Clears both axes and resets alignment metadata.
    #[inline]
    pub fn clear(&mut self) {
        *self = Self::none();
    }

    /// Clears the specified axis (or both).
    #[inline]
    pub fn clear_axis(&mut self, axis: ScrollAxis) {
        if axis.includes_x() {
            self.kind_x = ScrollRequestKind::None;
            self.target.x = SCROLL_TARGET_NONE;
            self.center_ratio.x = DEFAULT_SCROLL_CENTER_RATIO;
            self.align_x = ScrollAlignMode::Center;
        }
        if axis.includes_y() {
            self.kind_y = ScrollRequestKind::None;
            self.target.y = SCROLL_TARGET_NONE;
            self.center_ratio.y = DEFAULT_SCROLL_CENTER_RATIO;
            self.align_y = ScrollAlignMode::Center;
        }
    }

    /// Merges `next` into `self`, overwriting only the axes present in `next`.
    pub fn merge(&mut self, next: Self) {
        if next.has_x() {
            self.kind_x = next.kind_x;
            self.target.x = next.target.x;
            self.center_ratio.x = next.center_ratio.x;
            self.align_x = next.align_x;
            self.target_rect.min.x = next.target_rect.min.x;
            self.target_rect.max.x = next.target_rect.max.x;
            self.padding.x = next.padding.x;
            self.instant = next.instant;
        }
        if next.has_y() {
            self.kind_y = next.kind_y;
            self.target.y = next.target.y;
            self.center_ratio.y = next.center_ratio.y;
            self.align_y = next.align_y;
            self.target_rect.min.y = next.target_rect.min.y;
            self.target_rect.max.y = next.target_rect.max.y;
            self.padding.y = next.padding.y;
            self.instant = next.instant;
        }
    }

    /// Resolves this request against the current scroll offset, viewport inner
    /// size, and maximum scroll bounds.
    ///
    /// Axes without a request retain their value from `current_scroll`.
    pub fn resolve(
        &self,
        viewport_size: Vec2,
        current_scroll: Vec2,
        scroll_max: Vec2,
    ) -> Vec2 {
        let mut out = current_scroll;
        let max_s = sanitize_vec2_max(scroll_max);
        let view = Vec2::new(sanitize_max(viewport_size.x), sanitize_max(viewport_size.y));

        if self.has_x() {
            out.x = match self.kind_x {
                ScrollRequestKind::None => current_scroll.x,
                ScrollRequestKind::Offset => clamp_axis(self.target.x, max_s.x),
                ScrollRequestKind::Position => {
                    if self.align_x == ScrollAlignMode::AlwaysVisible {
                        scroll_to_rect_axis(
                            self.target.x,
                            self.target.x,
                            view.x,
                            current_scroll.x,
                            max_s.x,
                            ScrollAlignMode::AlwaysVisible,
                            self.padding.x,
                        )
                    } else {
                        let raw = self.target.x - self.center_ratio.x * view.x;
                        clamp_axis(raw, max_s.x)
                    }
                }
                ScrollRequestKind::Rect => scroll_to_rect_axis(
                    self.target_rect.min.x,
                    self.target_rect.max.x,
                    view.x,
                    current_scroll.x,
                    max_s.x,
                    self.align_x,
                    self.padding.x,
                ),
            };
        }

        if self.has_y() {
            out.y = match self.kind_y {
                ScrollRequestKind::None => current_scroll.y,
                ScrollRequestKind::Offset => clamp_axis(self.target.y, max_s.y),
                ScrollRequestKind::Position => {
                    if self.align_y == ScrollAlignMode::AlwaysVisible {
                        scroll_to_rect_axis(
                            self.target.y,
                            self.target.y,
                            view.y,
                            current_scroll.y,
                            max_s.y,
                            ScrollAlignMode::AlwaysVisible,
                            self.padding.y,
                        )
                    } else {
                        let raw = self.target.y - self.center_ratio.y * view.y;
                        clamp_axis(raw, max_s.y)
                    }
                }
                ScrollRequestKind::Rect => scroll_to_rect_axis(
                    self.target_rect.min.y,
                    self.target_rect.max.y,
                    view.y,
                    current_scroll.y,
                    max_s.y,
                    self.align_y,
                    self.padding.y,
                ),
            };
        }

        out
    }
}

// ---------------------------------------------------------------------------
// Configuration & telemetry structs
// ---------------------------------------------------------------------------

/// Tuning parameters for [`update_smooth_scroll`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SmoothScrollConfig {
    /// Exponential target-tracking decay rate (1/s). Higher is snappier; `<= 0`
    /// snaps instantaneously.
    pub damping: f32,
    /// Exponential friction drag rate (1/s) applied to momentum velocity.
    /// Higher stops faster; `0.0` coasts without drag.
    pub friction: f32,
    /// Distance (px) below which target tracking snaps directly to target.
    pub snap_epsilon: f32,
    /// Speed (px/s) below which momentum velocity is zeroed out.
    pub velocity_stop_threshold: f32,
    /// Maximum allowed speed magnitude per axis (px/s).
    pub max_velocity: f32,
    /// Upper clamp for timestep `dt` (s) to keep large frame stalls stable.
    pub max_dt: f32,
    /// Boundary behavior when scrolling beyond `[0.0, scroll_max]`.
    pub overscroll_mode: ScrollOverscrollMode,
    /// Maximum rubber-band excursion past either boundary per axis (px).
    pub overscroll_max: Vec2,
    /// Spring return rate (1/s) pulling rubber-band overscroll back to bounds.
    pub overscroll_stiffness: f32,
    /// Velocity multiplier resisting outward motion while already overscrolled.
    pub overscroll_drag_factor: f32,
    /// When `true`, reported scroll offsets are truncated toward zero
    /// (`IM_TRUNC`) while preserving subpixel precision in state.
    pub truncate_output: bool,
}

impl Default for SmoothScrollConfig {
    #[inline]
    fn default() -> Self {
        Self {
            damping: DEFAULT_SCROLL_DAMPING,
            friction: DEFAULT_SCROLL_FRICTION,
            snap_epsilon: DEFAULT_SNAP_EPSILON,
            velocity_stop_threshold: DEFAULT_VELOCITY_STOP_THRESHOLD,
            max_velocity: DEFAULT_MAX_SCROLL_VELOCITY,
            max_dt: DEFAULT_MAX_SCROLL_DT,
            overscroll_mode: ScrollOverscrollMode::Clamp,
            overscroll_max: Vec2::splat(DEFAULT_OVERSCROLL_MAX),
            overscroll_stiffness: DEFAULT_OVERSCROLL_STIFFNESS,
            overscroll_drag_factor: DEFAULT_OVERSCROLL_DRAG_FACTOR,
            truncate_output: true,
        }
    }
}

impl SmoothScrollConfig {
    /// Crisp, responsive smoothing preset suitable for desktop tool UIs.
    #[inline]
    pub fn snappy() -> Self {
        Self {
            damping: 22.0,
            friction: 10.0,
            snap_epsilon: 0.25,
            velocity_stop_threshold: 6.0,
            ..Self::default()
        }
    }

    /// Soft, cinematic smoothing preset with longer momentum coast.
    #[inline]
    pub fn gentle() -> Self {
        Self {
            damping: 7.5,
            friction: 3.5,
            snap_epsilon: 0.2,
            velocity_stop_threshold: 2.0,
            ..Self::default()
        }
    }

    /// Instant preset matching stock Dear ImGui immediate scroll snapping.
    #[inline]
    pub fn instant() -> Self {
        Self {
            damping: 0.0,
            friction: 0.0,
            snap_epsilon: 0.0,
            velocity_stop_threshold: f32::MAX,
            overscroll_mode: ScrollOverscrollMode::Clamp,
            truncate_output: true,
            ..Self::default()
        }
    }

    /// Rubber-band preset with soft overscroll bounce at viewport edges.
    #[inline]
    pub fn bouncy() -> Self {
        Self {
            damping: 14.0,
            friction: 5.0,
            overscroll_mode: ScrollOverscrollMode::RubberBand,
            overscroll_max: Vec2::splat(56.0),
            overscroll_stiffness: 16.0,
            overscroll_drag_factor: 0.3,
            ..Self::default()
        }
    }

    /// Returns a sanitized copy with finite, non-negative parameters.
    #[inline]
    pub fn sanitized(&self) -> Self {
        Self {
            damping: sanitize_max(self.damping),
            friction: sanitize_max(self.friction),
            snap_epsilon: sanitize_max(self.snap_epsilon),
            velocity_stop_threshold: sanitize_max(self.velocity_stop_threshold),
            max_velocity: sanitize_max(self.max_velocity),
            max_dt: if self.max_dt.is_finite() && self.max_dt > 0.0 {
                self.max_dt
            } else {
                DEFAULT_MAX_SCROLL_DT
            },
            overscroll_mode: self.overscroll_mode,
            overscroll_max: sanitize_vec2_max(self.overscroll_max),
            overscroll_stiffness: sanitize_max(self.overscroll_stiffness),
            overscroll_drag_factor: finite_or(self.overscroll_drag_factor, 0.0).clamp(0.0, 1.0),
            truncate_output: self.truncate_output,
        }
    }
}

/// Tuning parameters for [`calc_edge_autoscroll_velocity`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EdgeAutoScrollConfig {
    /// Thickness of the inner hot zone along each viewport edge (px).
    pub margin: Vec2,
    /// Minimum scroll speed (px/s) immediately after entering the margin.
    pub min_speed: Vec2,
    /// Maximum scroll speed (px/s) at the viewport edge.
    pub max_speed: Vec2,
    /// Response curve exponent (`1.0` = linear, `2.0` = quadratic ease-in).
    pub curve_exponent: f32,
    /// Fraction of `margin` closest to the interior where velocity stays `0.0`.
    pub dead_zone_ratio: f32,
    /// Whether dragging outside the viewport border increases speed further.
    pub allow_outside_boost: bool,
    /// Maximum multiplier applied when dragging past the edge (`>= 1.0`).
    pub max_outside_multiplier: f32,
    /// Distance (px) outside the edge where `max_outside_multiplier` is reached.
    pub outside_boost_distance: f32,
}

impl Default for EdgeAutoScrollConfig {
    #[inline]
    fn default() -> Self {
        Self {
            margin: Vec2::splat(DEFAULT_EDGE_AUTOSCROLL_MARGIN),
            min_speed: Vec2::splat(DEFAULT_EDGE_AUTOSCROLL_MIN_SPEED),
            max_speed: Vec2::splat(DEFAULT_EDGE_AUTOSCROLL_MAX_SPEED),
            curve_exponent: 1.8,
            dead_zone_ratio: 0.0,
            allow_outside_boost: true,
            max_outside_multiplier: 2.5,
            outside_boost_distance: 64.0,
        }
    }
}

impl EdgeAutoScrollConfig {
    /// Preset tuned for drag-and-drop reordering near container borders.
    #[inline]
    pub fn drag_drop() -> Self {
        Self {
            margin: Vec2::splat(32.0),
            min_speed: Vec2::splat(80.0),
            max_speed: Vec2::splat(720.0),
            curve_exponent: 1.5,
            dead_zone_ratio: 0.1,
            allow_outside_boost: true,
            max_outside_multiplier: 2.0,
            outside_boost_distance: 48.0,
        }
    }

    /// Preset tuned for marquee/text selection auto-scrolling.
    #[inline]
    pub fn text_selection() -> Self {
        Self {
            margin: Vec2::new(20.0, 24.0),
            min_speed: Vec2::new(40.0, 50.0),
            max_speed: Vec2::new(600.0, 1000.0),
            curve_exponent: 2.0,
            dead_zone_ratio: 0.0,
            allow_outside_boost: true,
            max_outside_multiplier: 3.0,
            outside_boost_distance: 80.0,
        }
    }

    /// Returns a sanitized copy with safe positive bounds.
    #[inline]
    pub fn sanitized(&self) -> Self {
        let min_s = sanitize_vec2_max(self.min_speed);
        let max_s = Vec2::new(
            sanitize_max(self.max_speed.x).max(min_s.x),
            sanitize_max(self.max_speed.y).max(min_s.y),
        );
        Self {
            margin: sanitize_vec2_max(self.margin),
            min_speed: min_s,
            max_speed: max_s,
            curve_exponent: if self.curve_exponent.is_finite() && self.curve_exponent > 0.0 {
                self.curve_exponent
            } else {
                1.0
            },
            dead_zone_ratio: finite_or(self.dead_zone_ratio, 0.0).clamp(0.0, 0.95),
            allow_outside_boost: self.allow_outside_boost,
            max_outside_multiplier: finite_or(self.max_outside_multiplier, 1.0).max(1.0),
            outside_boost_distance: if self.outside_boost_distance.is_finite()
                && self.outside_boost_distance > 0.0
            {
                self.outside_boost_distance
            } else {
                1.0
            },
        }
    }
}

/// Output summary returned by [`update_smooth_scroll`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ScrollUpdateReport {
    /// Scroll offset to render with (truncated if `config.truncate_output`).
    pub scroll: Vec2,
    /// Change in displayed scroll offset since the previous step.
    pub delta: Vec2,
    /// Signed excursion beyond `[0.0, scroll_max]`.
    pub overscroll: Vec2,
    /// Post-step momentum velocity (px/s).
    pub velocity: Vec2,
    /// `true` if either axis is still moving, tracking a target, or overscrolled.
    pub is_moving: bool,
    /// `true` if X contacted or exceeded `0.0`.
    pub hit_min_x: bool,
    /// `true` if X contacted or exceeded `scroll_max.x`.
    pub hit_max_x: bool,
    /// `true` if Y contacted or exceeded `0.0`.
    pub hit_min_y: bool,
    /// `true` if Y contacted or exceeded `scroll_max.y`.
    pub hit_max_y: bool,
    /// `true` if a tracked X target finished snapping on this frame.
    pub reached_target_x: bool,
    /// `true` if a tracked Y target finished snapping on this frame.
    pub reached_target_y: bool,
}

impl ScrollUpdateReport {
    /// Returns `true` if any boundary was hit on either axis.
    #[inline]
    pub const fn hit_any_edge(&self) -> bool {
        self.hit_min_x || self.hit_max_x || self.hit_min_y || self.hit_max_y
    }

    /// Returns `true` if either axis finished tracking a target this frame.
    #[inline]
    pub const fn reached_any_target(&self) -> bool {
        self.reached_target_x || self.reached_target_y
    }
}

/// Snapshot of window scroll geometry used by pure helper functions.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ScrollViewport {
    /// Window top-left position in screen space.
    pub window_pos: Vec2,
    /// Full window size including decorations and scrollbars.
    pub size_full: Vec2,
    /// Left/top outer decoration sizes (`deco_outer_size_x1`, `deco_outer_size_y1`).
    pub deco_outer_min: Vec2,
    /// Right/bottom outer decoration sizes (`deco_outer_size_x2`, `deco_outer_size_y2`).
    pub deco_outer_max: Vec2,
    /// Window inner padding (`style.window_padding`).
    pub window_padding: Vec2,
    /// Item spacing (`style.item_spacing`).
    pub item_spacing: Vec2,
    /// Current scroll offset.
    pub scroll: Vec2,
    /// Maximum scroll offset.
    pub scroll_max: Vec2,
}

impl ScrollViewport {
    /// Constructs a viewport with zero outer decorations and zero padding.
    #[inline]
    pub const fn new(window_pos: Vec2, size_full: Vec2, scroll: Vec2, scroll_max: Vec2) -> Self {
        Self {
            window_pos,
            size_full,
            deco_outer_min: Vec2::ZERO,
            deco_outer_max: Vec2::ZERO,
            window_padding: Vec2::ZERO,
            item_spacing: Vec2::ZERO,
            scroll,
            scroll_max,
        }
    }

    /// Constructs a viewport directly from an inner screen-space rectangle.
    #[inline]
    pub fn from_inner_rect(inner_rect: Rect, scroll: Vec2, scroll_max: Vec2) -> Self {
        Self::new(inner_rect.min, inner_rect.size(), scroll, scroll_max)
    }

    /// Captures geometry from an existing [`Window`].
    #[inline]
    pub fn from_window(win: &Window, item_spacing: Vec2) -> Self {
        Self {
            window_pos: win.pos,
            size_full: win.size_full,
            deco_outer_min: Vec2::new(win.deco_outer_size_x1, win.deco_outer_size_y1),
            deco_outer_max: Vec2::new(win.deco_outer_size_x2, win.deco_outer_size_y2),
            window_padding: win.window_padding,
            item_spacing,
            scroll: win.scroll,
            scroll_max: win.scroll_max,
        }
    }

    /// Inner scrollable viewport size (`size_full - deco_outer_min - deco_outer_max`).
    #[inline]
    pub fn inner_size(&self) -> Vec2 {
        Vec2::new(
            (self.size_full.x - self.deco_outer_min.x - self.deco_outer_max.x).max(0.0),
            (self.size_full.y - self.deco_outer_min.y - self.deco_outer_max.y).max(0.0),
        )
    }

    /// Inner scrollable rectangle in screen space.
    #[inline]
    pub fn inner_rect(&self) -> Rect {
        let min = self.window_pos + self.deco_outer_min;
        Rect::from_pos_size(min, self.inner_size())
    }

    /// Screen-space position corresponding to content-space `(0.0, 0.0)`.
    #[inline]
    pub fn content_origin_screen(&self) -> Vec2 {
        self.window_pos + self.deco_outer_min - self.scroll
    }
}

/// Cursor layout snapshot matching the subset of Dear ImGui's `WindowTempData`
/// read by `SetScrollHereX` and `SetScrollHereY`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CursorScrollMetrics {
    /// Current screen-space cursor position (`dc.cursor_pos`).
    pub cursor_pos: Vec2,
    /// Previous line cursor position (`dc.cursor_pos_prev_line`).
    pub cursor_pos_prev_line: Vec2,
    /// Previous line bounding size (`dc.prev_line_size`).
    pub prev_line_size: Vec2,
    /// Whether `cursor_pos` was set explicitly right before this call
    /// (`dc.is_set_pos`).
    pub is_set_pos: bool,
    /// Whether current layout direction is vertical (`LayoutType::Vertical`).
    pub is_vertical_layout: bool,
    /// Optional previous item screen-space rect used as horizontal fallback.
    pub last_item_rect: Option<Rect>,
}

impl CursorScrollMetrics {
    /// Extracts cursor scroll metrics from a [`Window`] and optional last item rect.
    #[inline]
    pub fn from_window(win: &Window, last_item_rect: Option<Rect>) -> Self {
        Self {
            cursor_pos: win.dc.cursor_pos,
            cursor_pos_prev_line: win.dc.cursor_pos_prev_line,
            prev_line_size: win.dc.prev_line_size,
            is_set_pos: win.dc.is_set_pos,
            is_vertical_layout: win.dc.layout_type == LayoutType::Vertical,
            last_item_rect,
        }
    }
}

/// Coupled scrollbar visibility and resulting inner viewport geometry.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ScrollbarLayout {
    /// Whether the horizontal scrollbar is visible.
    pub scrollbar_x: bool,
    /// Whether the vertical scrollbar is visible.
    pub scrollbar_y: bool,
    /// Reserved scrollbar thicknesses `(vertical_width, horizontal_height)`.
    pub scrollbar_sizes: Vec2,
    /// Resulting inner viewport size after subtracting decorations & scrollbars.
    pub inner_size: Vec2,
    /// Resulting maximum scroll offset `[scroll_max_x, scroll_max_y]`.
    pub scroll_max: Vec2,
}

/// Computed thumb/grab rectangle metrics for a single scrollbar axis.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ScrollbarGrabMetrics {
    /// Offset of the grab handle from the start of the track (px).
    pub grab_pos: f32,
    /// Length of the grab handle along the track (px).
    pub grab_size: f32,
    /// Travel distance available to the grab handle (`track_length - grab_size`).
    pub travel: f32,
    /// Normalized scroll position in `[0.0, 1.0]`.
    pub normalized: f32,
}

// ---------------------------------------------------------------------------
// SmoothScrollState
// ---------------------------------------------------------------------------

/// Persistent per-window state for smooth target damping, inertia momentum,
/// and overscroll rubber-banding.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SmoothScrollState {
    /// Current continuous (subpixel) scroll offset.
    pub current: Vec2,
    /// Desired target scroll offset when tracking is enabled per axis.
    pub target: Vec2,
    /// Current momentum velocity (px/s).
    pub velocity: Vec2,
    /// Per-axis flag indicating active exponential target tracking.
    pub tracking_x: bool,
    /// Per-axis flag indicating active exponential target tracking.
    pub tracking_y: bool,
    /// Signed excursion beyond `[0.0, scroll_max]` from the last update.
    pub overscroll: Vec2,
    /// Displayed scroll delta emitted by the most recent update.
    pub last_delta: Vec2,
    /// `true` when both axes are idle (no tracking, zero velocity, no overscroll).
    pub settled: bool,
}

impl Default for SmoothScrollState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SmoothScrollState {
    /// Creates a new state resting at `(0.0, 0.0)`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            current: Vec2::ZERO,
            target: Vec2::ZERO,
            velocity: Vec2::ZERO,
            tracking_x: false,
            tracking_y: false,
            overscroll: Vec2::ZERO,
            last_delta: Vec2::ZERO,
            settled: true,
        }
    }

    /// Creates a new state resting at `pos`.
    #[inline]
    pub fn at(pos: Vec2) -> Self {
        let p = Vec2::new(finite_or(pos.x, 0.0), finite_or(pos.y, 0.0));
        Self {
            current: p,
            target: p,
            velocity: Vec2::ZERO,
            tracking_x: false,
            tracking_y: false,
            overscroll: Vec2::ZERO,
            last_delta: Vec2::ZERO,
            settled: true,
        }
    }

    /// Immediately jumps to `pos` (clamped to `[0, scroll_max]`) and clears
    /// velocity, target tracking, and overscroll.
    pub fn set_immediate(&mut self, pos: Vec2, scroll_max: Vec2) {
        let clamped = Vec2::new(
            clamp_axis(pos.x, scroll_max.x),
            clamp_axis(pos.y, scroll_max.y),
        );
        self.last_delta = clamped - self.current;
        self.current = clamped;
        self.target = clamped;
        self.velocity = Vec2::ZERO;
        self.tracking_x = false;
        self.tracking_y = false;
        self.overscroll = Vec2::ZERO;
        self.settled = true;
    }

    /// Begins smoothly tracking `target` on both axes.
    pub fn set_target(&mut self, target: Vec2, scroll_max: Vec2) {
        self.set_target_x(target.x, scroll_max.x);
        self.set_target_y(target.y, scroll_max.y);
    }

    /// Begins smoothly tracking `target_x` on the horizontal axis.
    pub fn set_target_x(&mut self, target_x: f32, max_x: f32) {
        if !target_x.is_finite() {
            return;
        }
        self.target.x = clamp_axis(target_x, max_x);
        self.tracking_x = true;
        self.settled = false;
    }

    /// Begins smoothly tracking `target_y` on the vertical axis.
    pub fn set_target_y(&mut self, target_y: f32, max_y: f32) {
        if !target_y.is_finite() {
            return;
        }
        self.target.y = clamp_axis(target_y, max_y);
        self.tracking_y = true;
        self.settled = false;
    }

    /// Resolves and applies a [`ScrollTargetRequest`] to this state.
    pub fn apply_request(
        &mut self,
        req: &ScrollTargetRequest,
        viewport_size: Vec2,
        scroll_max: Vec2,
    ) {
        if req.is_empty() {
            return;
        }
        let base = Vec2::new(
            if self.tracking_x {
                self.target.x
            } else {
                self.current.x
            },
            if self.tracking_y {
                self.target.y
            } else {
                self.current.y
            },
        );
        let resolved = req.resolve(viewport_size, base, scroll_max);
        if req.has_x() {
            if req.instant {
                self.current.x = resolved.x;
                self.target.x = resolved.x;
                self.velocity.x = 0.0;
                self.tracking_x = false;
                self.overscroll.x = 0.0;
            } else {
                self.set_target_x(resolved.x, scroll_max.x);
            }
        }
        if req.has_y() {
            if req.instant {
                self.current.y = resolved.y;
                self.target.y = resolved.y;
                self.velocity.y = 0.0;
                self.tracking_y = false;
                self.overscroll.y = 0.0;
            } else {
                self.set_target_y(resolved.y, scroll_max.y);
            }
        }
        self.settled = !self.is_animating();
    }

    /// Adds a relative smooth scroll delta (e.g. from mouse wheel notches)
    /// targeting `target + delta` (or `current + delta` if not currently tracking).
    pub fn add_target_delta(&mut self, delta: Vec2, scroll_max: Vec2) {
        if delta.x.is_finite() && delta.x != 0.0 {
            let origin = if self.tracking_x {
                self.target.x
            } else {
                self.current.x
            };
            self.set_target_x(origin + delta.x, scroll_max.x);
        }
        if delta.y.is_finite() && delta.y != 0.0 {
            let origin = if self.tracking_y {
                self.target.y
            } else {
                self.current.y
            };
            self.set_target_y(origin + delta.y, scroll_max.y);
        }
    }

    /// Applies a mouse wheel impulse directly into momentum velocity.
    ///
    /// Positive `wheel_delta` scrolls toward larger offsets (caller may pass
    /// negated `io.mouse_wheel` to match natural scroll direction).
    pub fn add_wheel_impulse(&mut self, wheel_delta: Vec2, impulse_scale: f32) {
        let scale = finite_or(impulse_scale, 0.0);
        if scale == 0.0 {
            return;
        }
        if wheel_delta.x.is_finite() && wheel_delta.x != 0.0 {
            // Reversing direction cancels opposing momentum for crisp control.
            if self.velocity.x * wheel_delta.x < 0.0 {
                self.velocity.x = 0.0;
            }
            self.velocity.x += wheel_delta.x * scale;
            self.tracking_x = false;
            self.settled = false;
        }
        if wheel_delta.y.is_finite() && wheel_delta.y != 0.0 {
            if self.velocity.y * wheel_delta.y < 0.0 {
                self.velocity.y = 0.0;
            }
            self.velocity.y += wheel_delta.y * scale;
            self.tracking_y = false;
            self.settled = false;
        }
    }

    /// Adds velocity (px/s) and cancels target tracking on affected axes.
    pub fn add_velocity(&mut self, dv: Vec2) {
        if dv.x.is_finite() && dv.x != 0.0 {
            self.velocity.x += dv.x;
            self.tracking_x = false;
            self.settled = false;
        }
        if dv.y.is_finite() && dv.y != 0.0 {
            self.velocity.y += dv.y;
            self.tracking_y = false;
            self.settled = false;
        }
    }

    /// Replaces momentum velocity (px/s) and cancels target tracking.
    pub fn set_velocity(&mut self, v: Vec2) {
        self.velocity = Vec2::new(finite_or(v.x, 0.0), finite_or(v.y, 0.0));
        self.tracking_x = false;
        self.tracking_y = false;
        self.settled = !self.is_animating();
    }

    /// Halts all motion and target tracking on both axes.
    #[inline]
    pub fn stop(&mut self) {
        self.velocity = Vec2::ZERO;
        self.tracking_x = false;
        self.tracking_y = false;
        self.target = self.current;
        self.last_delta = Vec2::ZERO;
        self.settled = !self.is_overscrolled();
    }

    /// Halts motion and target tracking on the specified axis.
    #[inline]
    pub fn stop_axis(&mut self, axis: ScrollAxis) {
        if axis.includes_x() {
            self.velocity.x = 0.0;
            self.tracking_x = false;
            self.target.x = self.current.x;
            self.last_delta.x = 0.0;
        }
        if axis.includes_y() {
            self.velocity.y = 0.0;
            self.tracking_y = false;
            self.target.y = self.current.y;
            self.last_delta.y = 0.0;
        }
        self.settled = !self.is_animating();
    }

    /// Cancels active target tracking while keeping current velocity intact.
    #[inline]
    pub fn cancel_target(&mut self) {
        self.tracking_x = false;
        self.tracking_y = false;
        self.target = self.current;
        self.settled = !self.is_animating();
    }

    /// Cancels active target tracking on the selected axis.
    #[inline]
    pub fn cancel_target_axis(&mut self, axis: ScrollAxis) {
        if axis.includes_x() {
            self.tracking_x = false;
            self.target.x = self.current.x;
        }
        if axis.includes_y() {
            self.tracking_y = false;
            self.target.y = self.current.y;
        }
        self.settled = !self.is_animating();
    }

    /// Returns `true` if tracking a target, carrying momentum, or overscrolled.
    #[inline]
    pub fn is_animating(&self) -> bool {
        self.tracking_x
            || self.tracking_y
            || self.velocity.x != 0.0
            || self.velocity.y != 0.0
            || self.is_overscrolled()
    }

    /// Returns `true` if either axis has non-zero overscroll excursion.
    #[inline]
    pub fn is_overscrolled(&self) -> bool {
        self.overscroll.x.abs() > 0.0 || self.overscroll.y.abs() > 0.0
    }

    /// Returns `self.current` clamped to `[0.0, scroll_max]`.
    #[inline]
    pub fn clamped_current(&self, scroll_max: Vec2) -> Vec2 {
        Vec2::new(
            clamp_axis(self.current.x, scroll_max.x),
            clamp_axis(self.current.y, scroll_max.y),
        )
    }

    /// Returns normalized scroll progress `[0.0, 1.0]` within `scroll_max`.
    #[inline]
    pub fn progress(&self, scroll_max: Vec2) -> Vec2 {
        calc_scroll_progress(self.current, scroll_max)
    }

    /// Copies the current scroll position into `win.scroll` (truncated).
    #[inline]
    pub fn apply_to_window(&self, win: &mut Window) {
        win.scroll = Vec2::new(
            clamp_axis(self.current.x, win.scroll_max.x).trunc(),
            clamp_axis(self.current.y, win.scroll_max.y).trunc(),
        );
    }

    /// Synchronizes state from `win.scroll`, consuming any pending
    /// `win.scroll_target` as a smooth tracking target.
    pub fn sync_from_window(&mut self, win: &Window) {
        if is_target_set(win.scroll_target.x) || is_target_set(win.scroll_target.y) {
            let resolved = calc_next_scroll_from_target_and_clamp(
                win.scroll,
                win.scroll_target,
                win.scroll_target_center_ratio,
                Vec2::new(
                    (win.size_full.x - win.deco_outer_size_x1 - win.deco_outer_size_x2).max(0.0),
                    (win.size_full.y - win.deco_outer_size_y1 - win.deco_outer_size_y2).max(0.0),
                ),
                win.scroll_max,
            );
            if is_target_set(win.scroll_target.x) {
                self.set_target_x(resolved.x, win.scroll_max.x);
            }
            if is_target_set(win.scroll_target.y) {
                self.set_target_y(resolved.y, win.scroll_max.y);
            }
        } else if !self.is_animating() {
            self.set_immediate(win.scroll, win.scroll_max);
        }
    }
}

// ---------------------------------------------------------------------------
// Wheel accumulator & flick velocity estimator (zero-alloc)
// ---------------------------------------------------------------------------

/// Coalesces discrete or high-resolution wheel events and detects direction
/// reversals so rapid wheel reversals feel immediate.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ScrollWheelAccumulator {
    /// Accumulated pending displacement in pixels.
    pub pending: Vec2,
    /// Time remaining before unconsumed residual decays (seconds).
    pub decay_timer: f32,
}

impl ScrollWheelAccumulator {
    /// Creates an empty accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            pending: Vec2::ZERO,
            decay_timer: 0.0,
        }
    }

    /// Pushes a wheel delta (already converted to pixels). Reversing sign on an
    /// axis immediately discards stale residual on that axis.
    pub fn push(&mut self, delta: Vec2, reset_timeout: f32) {
        if delta.x.is_finite() && delta.x != 0.0 {
            if self.pending.x * delta.x < 0.0 {
                self.pending.x = 0.0;
            }
            self.pending.x += delta.x;
        }
        if delta.y.is_finite() && delta.y != 0.0 {
            if self.pending.y * delta.y < 0.0 {
                self.pending.y = 0.0;
            }
            self.pending.y += delta.y;
        }
        self.decay_timer = sanitize_max(reset_timeout);
    }

    /// Consumes a fraction of pending scroll delta using exponential smoothing.
    pub fn consume(&mut self, dt: f32, rate: f32, snap_epsilon: f32) -> Vec2 {
        let safe_dt = sanitize_dt(dt, DEFAULT_MAX_SCROLL_DT);
        if safe_dt <= 0.0 {
            return Vec2::ZERO;
        }
        let eps = sanitize_max(snap_epsilon);
        let alpha = if rate > 0.0 { exp_alpha(rate, safe_dt) } else { 1.0 };

        let mut step = Vec2::new(self.pending.x * alpha, self.pending.y * alpha);
        self.pending.x -= step.x;
        self.pending.y -= step.y;

        if self.pending.x.abs() <= eps {
            step.x += self.pending.x;
            self.pending.x = 0.0;
        }
        if self.pending.y.abs() <= eps {
            step.y += self.pending.y;
            self.pending.y = 0.0;
        }

        if self.pending == Vec2::ZERO {
            self.decay_timer = 0.0;
        } else if self.decay_timer > 0.0 {
            self.decay_timer = (self.decay_timer - safe_dt).max(0.0);
        }

        step
    }

    /// Clears all accumulated scroll delta immediately.
    #[inline]
    pub fn clear(&mut self) {
        self.pending = Vec2::ZERO;
        self.decay_timer = 0.0;
    }

    /// Returns `true` if unconsumed delta remains on either axis.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.pending.x != 0.0 || self.pending.y != 0.0
    }
}

/// One drag-displacement sample recorded inside [`FlickVelocityEstimator`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct FlickSample {
    delta: Vec2,
    dt: f32,
    age: f32,
}

/// Fixed-capacity ring buffer estimating release velocity (px/s) for touch or
/// middle-mouse drag-to-scroll flick gestures without heap allocations.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FlickVelocityEstimator {
    samples: [FlickSample; FLICK_SAMPLE_CAPACITY],
    write_idx: usize,
    count: usize,
    /// Samples older than this duration (seconds) are ignored on release.
    pub max_age: f32,
}

impl Default for FlickVelocityEstimator {
    #[inline]
    fn default() -> Self {
        Self::new(DEFAULT_FLICK_MAX_AGE)
    }
}

impl FlickVelocityEstimator {
    /// Creates an empty estimator retaining samples up to `max_age` seconds old.
    #[inline]
    pub fn new(max_age: f32) -> Self {
        Self {
            samples: [FlickSample::default(); FLICK_SAMPLE_CAPACITY],
            write_idx: 0,
            count: 0,
            max_age: if max_age.is_finite() && max_age > 0.0 {
                max_age
            } else {
                DEFAULT_FLICK_MAX_AGE
            },
        }
    }

    /// Clears all stored samples.
    #[inline]
    pub fn reset(&mut self) {
        self.samples = [FlickSample::default(); FLICK_SAMPLE_CAPACITY];
        self.write_idx = 0;
        self.count = 0;
    }

    /// Records a drag displacement `delta` taken over `dt` seconds.
    pub fn push(&mut self, delta: Vec2, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let d = Vec2::new(finite_or(delta.x, 0.0), finite_or(delta.y, 0.0));
        // Advance ages of existing samples.
        for i in 0..self.count {
            self.samples[i].age += dt;
        }
        self.samples[self.write_idx] = FlickSample {
            delta: d,
            dt,
            age: 0.0,
        };
        self.write_idx = (self.write_idx + 1) % FLICK_SAMPLE_CAPACITY;
        if self.count < FLICK_SAMPLE_CAPACITY {
            self.count += 1;
        }
    }

    /// Returns the number of currently stored samples.
    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if no drag samples have been recorded.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Computes a recency-weighted release velocity in px/s, capped to
    /// `max_speed` per axis.
    pub fn estimate(&self, max_speed: f32) -> Vec2 {
        let mut weighted_delta = Vec2::ZERO;
        let mut weighted_dt = 0.0_f32;
        for i in 0..self.count {
            let s = self.samples[i];
            if s.age > self.max_age || s.dt <= 0.0 {
                continue;
            }
            // Newer samples receive linearly stronger weight.
            let weight = (1.0 - s.age / self.max_age).clamp(0.1, 1.0);
            weighted_delta.x += s.delta.x * weight;
            weighted_delta.y += s.delta.y * weight;
            weighted_dt += s.dt * weight;
        }
        if weighted_dt <= 1.0e-6 {
            return Vec2::ZERO;
        }
        let cap = sanitize_max(max_speed);
        let vx = (weighted_delta.x / weighted_dt).clamp(-cap, cap);
        let vy = (weighted_delta.y / weighted_dt).clamp(-cap, cap);
        Vec2::new(vx, vy)
    }
}

// ---------------------------------------------------------------------------
// 1:1 Dear ImGui core scroll math
// ---------------------------------------------------------------------------

/// Computes a single-axis clamped scroll offset from a window-local coordinate
/// (matching `SetScrollFromPosX/Y` followed by `CalcNextScrollFromScrollTargetAndClamp`).
#[inline]
pub fn calc_scroll_from_pos_axis(
    local_pos: f32,
    viewport_inner_size: f32,
    current_scroll: f32,
    scroll_max: f32,
    deco_outer_min: f32,
    center_ratio: f32,
) -> f32 {
    if !local_pos.is_finite()
        || !center_ratio.is_finite()
        || !current_scroll.is_finite()
        || !deco_outer_min.is_finite()
    {
        return clamp_axis(current_scroll, scroll_max).trunc();
    }
    let view = sanitize_max(viewport_inner_size);
    let target = (local_pos - deco_outer_min + current_scroll).trunc();
    let next = target - center_ratio * view;
    clamp_axis(next, scroll_max).trunc()
}

/// Computes the clamped `(scroll_x, scroll_y)` required to place a window-local
/// coordinate (`screen_pos - window_pos`) at `center_ratio` inside the viewport.
///
/// Matches Dear ImGui's `SetScrollFromPosX`/`SetScrollFromPosY` followed by
/// `CalcNextScrollFromScrollTargetAndClamp`.
pub fn calc_scroll_from_pos(
    local_pos: Vec2,
    viewport_inner_size: Vec2,
    current_scroll: Vec2,
    scroll_max: Vec2,
    deco_outer_min: Vec2,
    center_ratio: Vec2,
) -> Vec2 {
    Vec2::new(
        calc_scroll_from_pos_axis(
            local_pos.x,
            viewport_inner_size.x,
            current_scroll.x,
            scroll_max.x,
            deco_outer_min.x,
            center_ratio.x,
        ),
        calc_scroll_from_pos_axis(
            local_pos.y,
            viewport_inner_size.y,
            current_scroll.y,
            scroll_max.y,
            deco_outer_min.y,
            center_ratio.y,
        ),
    )
}

/// Variant of [`calc_scroll_from_pos`] accepting [`ScrollAlignMode`] per axis.
///
/// When an axis uses [`ScrollAlignMode::AlwaysVisible`], it scrolls minimally
/// relative to the current viewport.
pub fn calc_scroll_from_pos_aligned(
    local_pos: Vec2,
    viewport_inner_size: Vec2,
    current_scroll: Vec2,
    scroll_max: Vec2,
    deco_outer_min: Vec2,
    align_x: ScrollAlignMode,
    align_y: ScrollAlignMode,
) -> Vec2 {
    let view = Vec2::new(
        sanitize_max(viewport_inner_size.x),
        sanitize_max(viewport_inner_size.y),
    );
    let sx = if align_x == ScrollAlignMode::AlwaysVisible {
        let content_x = (local_pos.x - deco_outer_min.x + current_scroll.x).trunc();
        scroll_to_rect_axis(
            content_x,
            content_x,
            view.x,
            current_scroll.x,
            scroll_max.x,
            ScrollAlignMode::AlwaysVisible,
            0.0,
        )
    } else {
        calc_scroll_from_pos_axis(
            local_pos.x,
            view.x,
            current_scroll.x,
            scroll_max.x,
            deco_outer_min.x,
            align_x.to_center_ratio(),
        )
    };
    let sy = if align_y == ScrollAlignMode::AlwaysVisible {
        let content_y = (local_pos.y - deco_outer_min.y + current_scroll.y).trunc();
        scroll_to_rect_axis(
            content_y,
            content_y,
            view.y,
            current_scroll.y,
            scroll_max.y,
            ScrollAlignMode::AlwaysVisible,
            0.0,
        )
    } else {
        calc_scroll_from_pos_axis(
            local_pos.y,
            view.y,
            current_scroll.y,
            scroll_max.y,
            deco_outer_min.y,
            align_y.to_center_ratio(),
        )
    };
    Vec2::new(sx, sy)
}

/// Computes the clamped scroll offset from a screen-space point relative to a
/// [`ScrollViewport`].
#[inline]
pub fn calc_scroll_from_screen_pos(
    screen_pos: Vec2,
    viewport: &ScrollViewport,
    center_ratio: Vec2,
) -> Vec2 {
    let local = screen_pos - viewport.window_pos;
    calc_scroll_from_pos(
        local,
        viewport.inner_size(),
        viewport.scroll,
        viewport.scroll_max,
        viewport.deco_outer_min,
        center_ratio,
    )
}

/// Resolves a Dear ImGui `(scroll_target, scroll_target_center_ratio)` pair
/// against `inner_size` and clamps to `[0.0, scroll_max]` with truncation.
pub fn calc_next_scroll_from_target_and_clamp(
    current_scroll: Vec2,
    scroll_target: Vec2,
    center_ratio: Vec2,
    inner_size: Vec2,
    scroll_max: Vec2,
) -> Vec2 {
    let mut scroll = current_scroll;
    let view = Vec2::new(sanitize_max(inner_size.x), sanitize_max(inner_size.y));

    if is_target_set(scroll_target.x) {
        let ratio_x = finite_or(center_ratio.x, DEFAULT_SCROLL_CENTER_RATIO);
        scroll.x = scroll_target.x - ratio_x * view.x;
    }
    if is_target_set(scroll_target.y) {
        let ratio_y = finite_or(center_ratio.y, DEFAULT_SCROLL_CENTER_RATIO);
        scroll.y = scroll_target.y - ratio_y * view.y;
    }

    Vec2::new(
        clamp_axis(scroll.x, scroll_max.x).trunc(),
        clamp_axis(scroll.y, scroll_max.y).trunc(),
    )
}

/// Computes the target horizontal scroll offset for `SetScrollHereX`.
pub fn calc_scroll_here_x(
    cursor: &CursorScrollMetrics,
    viewport: &ScrollViewport,
    center_x_ratio: f32,
) -> f32 {
    if !center_x_ratio.is_finite() {
        return clamp_axis(viewport.scroll.x, viewport.scroll_max.x).trunc();
    }
    let spacing_x = viewport.window_padding.x.max(viewport.item_spacing.x).max(0.0);
    let (min_x, max_x) = if cursor.is_set_pos {
        (cursor.cursor_pos.x, cursor.cursor_pos.x)
    } else if cursor.is_vertical_layout {
        let max_x = cursor.cursor_pos_prev_line.x;
        let min_x = max_x - cursor.prev_line_size.x.max(0.0);
        (min_x, max_x)
    } else {
        let max_x = cursor.cursor_pos_prev_line.x;
        let min_x = match cursor.last_item_rect {
            Some(r)
                if (r.max.x - max_x).abs() < HORIZ_ITEM_MATCH_EPS && r.max.x >= r.min.x =>
            {
                r.min.x
            }
            _ => max_x,
        };
        (min_x, max_x)
    };
    let target_pos_x = lerp(min_x - spacing_x, max_x + spacing_x, center_x_ratio);
    let local_x = target_pos_x - viewport.window_pos.x;
    calc_scroll_from_pos_axis(
        local_x,
        viewport.inner_size().x,
        viewport.scroll.x,
        viewport.scroll_max.x,
        viewport.deco_outer_min.x,
        center_x_ratio,
    )
}

/// Computes the target vertical scroll offset for `SetScrollHereY`.
pub fn calc_scroll_here_y(
    cursor: &CursorScrollMetrics,
    viewport: &ScrollViewport,
    center_y_ratio: f32,
) -> f32 {
    if !center_y_ratio.is_finite() {
        return clamp_axis(viewport.scroll.y, viewport.scroll_max.y).trunc();
    }
    let spacing_y = viewport.window_padding.y.max(viewport.item_spacing.y).max(0.0);
    let (min_y, max_y) = if cursor.is_set_pos {
        (cursor.cursor_pos.y, cursor.cursor_pos.y)
    } else {
        let min_y = cursor.cursor_pos_prev_line.y;
        let max_y = min_y + cursor.prev_line_size.y.max(0.0);
        (min_y, max_y)
    };
    let target_pos_y = lerp(min_y - spacing_y, max_y + spacing_y, center_y_ratio);
    let local_y = target_pos_y - viewport.window_pos.y;
    calc_scroll_from_pos_axis(
        local_y,
        viewport.inner_size().y,
        viewport.scroll.y,
        viewport.scroll_max.y,
        viewport.deco_outer_min.y,
        center_y_ratio,
    )
}

/// Computes `(scroll_x, scroll_y)` matching Dear ImGui's `SetScrollHereX` and
/// `SetScrollHereY`.
#[inline]
pub fn calc_scroll_here(
    cursor: &CursorScrollMetrics,
    viewport: &ScrollViewport,
    center_ratio: Vec2,
) -> Vec2 {
    Vec2::new(
        calc_scroll_here_x(cursor, viewport, center_ratio.x),
        calc_scroll_here_y(cursor, viewport, center_ratio.y),
    )
}

/// Computes target scroll offset for the previous cursor item using
/// [`ScrollAlignMode`] per axis (including [`ScrollAlignMode::AlwaysVisible`]).
pub fn calc_scroll_here_aligned(
    cursor: &CursorScrollMetrics,
    viewport: &ScrollViewport,
    align_x: ScrollAlignMode,
    align_y: ScrollAlignMode,
) -> Vec2 {
    let spacing_x = viewport.window_padding.x.max(viewport.item_spacing.x).max(0.0);
    let spacing_y = viewport.window_padding.y.max(viewport.item_spacing.y).max(0.0);

    let sx = if align_x == ScrollAlignMode::AlwaysVisible {
        let (min_x, max_x) = if cursor.is_set_pos {
            (cursor.cursor_pos.x, cursor.cursor_pos.x)
        } else if cursor.is_vertical_layout {
            let max_x = cursor.cursor_pos_prev_line.x;
            (max_x - cursor.prev_line_size.x.max(0.0), max_x)
        } else {
            let max_x = cursor.cursor_pos_prev_line.x;
            let min_x = match cursor.last_item_rect {
                Some(r)
                    if (r.max.x - max_x).abs() < HORIZ_ITEM_MATCH_EPS && r.max.x >= r.min.x =>
                {
                    r.min.x
                }
                _ => max_x,
            };
            (min_x, max_x)
        };
        let origin_x = viewport.window_pos.x + viewport.deco_outer_min.x - viewport.scroll.x;
        scroll_to_rect_axis(
            min_x - origin_x,
            max_x - origin_x,
            viewport.inner_size().x,
            viewport.scroll.x,
            viewport.scroll_max.x,
            ScrollAlignMode::AlwaysVisible,
            spacing_x,
        )
    } else {
        calc_scroll_here_x(cursor, viewport, align_x.to_center_ratio())
    };

    let sy = if align_y == ScrollAlignMode::AlwaysVisible {
        let (min_y, max_y) = if cursor.is_set_pos {
            (cursor.cursor_pos.y, cursor.cursor_pos.y)
        } else {
            let min_y = cursor.cursor_pos_prev_line.y;
            (min_y, min_y + cursor.prev_line_size.y.max(0.0))
        };
        let origin_y = viewport.window_pos.y + viewport.deco_outer_min.y - viewport.scroll.y;
        scroll_to_rect_axis(
            min_y - origin_y,
            max_y - origin_y,
            viewport.inner_size().y,
            viewport.scroll.y,
            viewport.scroll_max.y,
            ScrollAlignMode::AlwaysVisible,
            spacing_y,
        )
    } else {
        calc_scroll_here_y(cursor, viewport, align_y.to_center_ratio())
    };

    Vec2::new(sx, sy)
}

// ---------------------------------------------------------------------------
// Rect bring-into-view math (ScrollToRect / ScrollToBringRectIntoView)
// ---------------------------------------------------------------------------

/// Computes the clamped scroll offset along a single axis to frame
/// `[item_min, item_max]` inside a viewport of length `view_size`.
///
/// For [`ScrollAlignMode::AlwaysVisible`]:
/// - Items that fit within `view_size` scroll minimally only when outside the
///   visible window `[current_scroll, current_scroll + view_size]`.
/// - Oversized items (larger than `view_size`) hold steady if already covering
///   the entire viewport, preventing jarring back-and-forth oscillation.
pub fn scroll_to_rect_axis(
    item_min: f32,
    item_max: f32,
    view_size: f32,
    current_scroll: f32,
    scroll_max: f32,
    align: ScrollAlignMode,
    padding: f32,
) -> f32 {
    if !item_min.is_finite() || !item_max.is_finite() {
        return clamp_axis(current_scroll, scroll_max).trunc();
    }
    let cur = clamp_axis(current_scroll, scroll_max);
    let view = sanitize_max(view_size);
    let pad = sanitize_max(padding);
    let lo = item_min.min(item_max) - pad;
    let hi = item_min.max(item_max) + pad;

    let raw = match align {
        ScrollAlignMode::Center => (lo + hi - view) * 0.5,
        ScrollAlignMode::Top | ScrollAlignMode::Left => lo,
        ScrollAlignMode::Bottom | ScrollAlignMode::Right => hi - view,
        ScrollAlignMode::AlwaysVisible => {
            let vis_min = cur;
            let vis_max = cur + view;
            let item_span = hi - lo;
            if item_span <= view {
                if lo < vis_min {
                    lo
                } else if hi > vis_max {
                    hi - view
                } else {
                    cur
                }
            } else if lo <= vis_min && hi >= vis_max {
                // Already fills the viewport completely; avoid jumping edges.
                cur
            } else if lo > vis_min {
                lo
            } else {
                hi - view
            }
        }
    };

    clamp_axis(raw, scroll_max).trunc()
}

/// Computes the clamped `(scroll_x, scroll_y)` to frame a **content-space**
/// rectangle inside a viewport of size `viewport_size`.
pub fn scroll_to_rect(
    target_rect: Rect,
    viewport_size: Vec2,
    current_scroll: Vec2,
    scroll_max: Vec2,
    align_x: ScrollAlignMode,
    align_y: ScrollAlignMode,
    padding: Vec2,
) -> Vec2 {
    Vec2::new(
        scroll_to_rect_axis(
            target_rect.min.x,
            target_rect.max.x,
            viewport_size.x,
            current_scroll.x,
            scroll_max.x,
            align_x,
            padding.x,
        ),
        scroll_to_rect_axis(
            target_rect.min.y,
            target_rect.max.y,
            viewport_size.y,
            current_scroll.y,
            scroll_max.y,
            align_y,
            padding.y,
        ),
    )
}

/// Variant of [`scroll_to_rect`] taking **screen-space** target and viewport
/// rectangles (matches Dear ImGui's `ScrollToRect`).
pub fn scroll_to_rect_screen(
    target_screen_rect: Rect,
    viewport_screen_rect: Rect,
    current_scroll: Vec2,
    scroll_max: Vec2,
    align_x: ScrollAlignMode,
    align_y: ScrollAlignMode,
    padding: Vec2,
) -> Vec2 {
    let content_origin = viewport_screen_rect.min - current_scroll;
    let target_content = Rect::new(
        target_screen_rect.min - content_origin,
        target_screen_rect.max - content_origin,
    );
    scroll_to_rect(
        target_content,
        viewport_screen_rect.size(),
        current_scroll,
        scroll_max,
        align_x,
        align_y,
        padding,
    )
}

/// Returns `true` if `content_rect` is completely inside the visible viewport.
#[inline]
pub fn is_rect_fully_visible(
    content_rect: Rect,
    current_scroll: Vec2,
    viewport_size: Vec2,
) -> bool {
    let view_rect = Rect::from_pos_size(
        current_scroll,
        Vec2::new(sanitize_max(viewport_size.x), sanitize_max(viewport_size.y)),
    );
    view_rect.contains_rect(content_rect)
}

/// Returns `true` if any portion of `content_rect` overlaps the visible viewport.
#[inline]
pub fn is_rect_partially_visible(
    content_rect: Rect,
    current_scroll: Vec2,
    viewport_size: Vec2,
) -> bool {
    let view_rect = Rect::from_pos_size(
        current_scroll,
        Vec2::new(sanitize_max(viewport_size.x), sanitize_max(viewport_size.y)),
    );
    view_rect.overlaps(content_rect)
}

// ---------------------------------------------------------------------------
// Smooth scroll physics engine
// ---------------------------------------------------------------------------

/// Hyperbolic asymptotic rubber-band resistance curve mapping an unbounded raw
/// pull distance into `(-max_overscroll, +max_overscroll)`.
///
/// Uses `x * c * max / (|x| * c + max)` where `c = 0.55`, matching the classic
/// damped elastic drag feel at list boundaries.
#[inline]
pub fn calc_scroll_rubber_band_offset(raw_overscroll: f32, max_overscroll: f32) -> f32 {
    if !raw_overscroll.is_finite() || raw_overscroll == 0.0 {
        return 0.0;
    }
    let limit = sanitize_max(max_overscroll);
    if limit <= 0.0 {
        return 0.0;
    }
    const RESISTANCE: f32 = 0.55;
    let abs_x = raw_overscroll.abs();
    let mag = (abs_x * RESISTANCE * limit) / (abs_x * RESISTANCE + limit);
    mag.copysign(raw_overscroll)
}

/// Advances one axis of [`SmoothScrollState`] with exponential damping,
/// analytical friction momentum, and overscroll handling.
#[allow(clippy::too_many_arguments)]
fn update_smooth_scroll_axis(
    pos: &mut f32,
    target: &mut f32,
    velocity: &mut f32,
    tracking: &mut bool,
    overscroll: &mut f32,
    max_scroll: f32,
    dt: f32,
    cfg: &SmoothScrollConfig,
) -> (f32, bool, bool, bool) {
    let m = sanitize_max(max_scroll);
    *pos = finite_or(*pos, 0.0);
    *target = clamp_axis(*target, m);
    *velocity = finite_or(*velocity, 0.0).clamp(-cfg.max_velocity, cfg.max_velocity);

    let prev_pos = *pos;
    let mut hit_min = false;
    let mut hit_max = false;
    let mut reached_target = false;

    if *tracking {
        if cfg.damping <= 0.0 || dt <= 0.0 {
            if cfg.damping <= 0.0 {
                *pos = *target;
                *velocity = 0.0;
                *tracking = false;
                reached_target = true;
            }
        } else {
            let alpha = exp_alpha(cfg.damping, dt);
            let next = lerp(*pos, *target, alpha);
            let diff = (*target - next).abs();
            if diff <= cfg.snap_epsilon {
                *pos = *target;
                *velocity = 0.0;
                *tracking = false;
                reached_target = true;
            } else {
                *velocity = ((next - prev_pos) / dt).clamp(-cfg.max_velocity, cfg.max_velocity);
                *pos = next;
            }
        }
    } else if dt > 0.0 {
        // Momentum / inertia phase using exact analytical exponential drag.
        let cur_over = if *pos < 0.0 {
            *pos
        } else if *pos > m {
            *pos - m
        } else {
            0.0
        };

        // If overscrolled in RubberBand mode and moving deeper outward, damp velocity.
        if cfg.overscroll_mode == ScrollOverscrollMode::RubberBand && cur_over != 0.0 {
            let moving_outward = (cur_over < 0.0 && *velocity < 0.0)
                || (cur_over > 0.0 && *velocity > 0.0);
            if moving_outward {
                *velocity *= cfg.overscroll_drag_factor.powf(dt * 60.0);
            }
        }

        let (dx, v_after) = integrate_friction(*velocity, cfg.friction, dt);
        *pos += dx;
        *velocity = v_after;

        if velocity.abs() < cfg.velocity_stop_threshold {
            *velocity = 0.0;
        }
    }

    // Apply overscroll / boundary policy.
    match cfg.overscroll_mode {
        ScrollOverscrollMode::Clamp => {
            if *pos <= 0.0 {
                hit_min = *pos < 0.0 || (prev_pos > 0.0 && *pos == 0.0);
                *pos = 0.0;
                if *velocity < 0.0 {
                    *velocity = 0.0;
                }
                if *tracking && *target <= 0.0 {
                    *tracking = false;
                    reached_target = true;
                }
            }
            if *pos >= m {
                hit_max = *pos > m || (prev_pos < m && *pos == m);
                *pos = m;
                if *velocity > 0.0 {
                    *velocity = 0.0;
                }
                if *tracking && *target >= m {
                    *tracking = false;
                    reached_target = true;
                }
            }
            *overscroll = 0.0;
        }
        ScrollOverscrollMode::RubberBand => {
            let max_over = cfg.overscroll_max.x.max(0.0);
            if *pos < -max_over {
                *pos = -max_over;
                if *velocity < 0.0 {
                    *velocity = 0.0;
                }
                hit_min = true;
            } else if *pos > m + max_over {
                *pos = m + max_over;
                if *velocity > 0.0 {
                    *velocity = 0.0;
                }
                hit_max = true;
            }

            if !*tracking && dt > 0.0 {
                if *pos < 0.0 {
                    hit_min = true;
                    let pull = exp_alpha(cfg.overscroll_stiffness, dt);
                    *pos = lerp(*pos, 0.0, pull);
                    if *velocity < 0.0 {
                        *velocity *= (1.0 - pull).max(0.0);
                    }
                    if pos.abs() <= cfg.snap_epsilon
                        && velocity.abs() <= cfg.velocity_stop_threshold
                    {
                        *pos = 0.0;
                        *velocity = 0.0;
                    }
                } else if *pos > m {
                    hit_max = true;
                    let pull = exp_alpha(cfg.overscroll_stiffness, dt);
                    *pos = lerp(*pos, m, pull);
                    if *velocity > 0.0 {
                        *velocity *= (1.0 - pull).max(0.0);
                    }
                    if (*pos - m).abs() <= cfg.snap_epsilon
                        && velocity.abs() <= cfg.velocity_stop_threshold
                    {
                        *pos = m;
                        *velocity = 0.0;
                    }
                }
            }

            *overscroll = if *pos < 0.0 {
                *pos
            } else if *pos > m {
                *pos - m
            } else {
                0.0
            };
        }
        ScrollOverscrollMode::Allow => {
            *overscroll = if *pos < 0.0 {
                *pos
            } else if *pos > m {
                *pos - m
            } else {
                0.0
            };
            hit_min = *pos < 0.0;
            hit_max = *pos > m;
        }
    }

    let displayed = trunc_if(*pos, cfg.truncate_output);
    (displayed, hit_min, hit_max, reached_target)
}

/// Advances smooth scrolling for both axes by `dt` seconds.
///
/// Combines:
/// - **Exponential target damping** when tracking a target (`tracking_x`/`y`).
/// - **Exact analytical friction momentum** when coasting under velocity.
/// - **Configurable overscroll** (`Clamp`, `RubberBand` spring return, or `Allow`).
///
/// Subpixel coordinates are retained inside `state.current` even when
/// `config.truncate_output` is `true`, so slow drags never stall due to
/// repeated integer rounding.
pub fn update_smooth_scroll(
    state: &mut SmoothScrollState,
    scroll_max: Vec2,
    dt: f32,
    config: &SmoothScrollConfig,
) -> ScrollUpdateReport {
    let cfg = config.sanitized();
    let safe_dt = sanitize_dt(dt, cfg.max_dt);
    let max_s = sanitize_vec2_max(scroll_max);

    let prev_disp = Vec2::new(
        trunc_if(state.current.x, cfg.truncate_output),
        trunc_if(state.current.y, cfg.truncate_output),
    );

    let cfg_x = cfg;
    let mut cfg_y = cfg;
    cfg_y.overscroll_max = Vec2::splat(cfg.overscroll_max.y);

    let (disp_x, hit_min_x, hit_max_x, reached_x) = update_smooth_scroll_axis(
        &mut state.current.x,
        &mut state.target.x,
        &mut state.velocity.x,
        &mut state.tracking_x,
        &mut state.overscroll.x,
        max_s.x,
        safe_dt,
        &cfg_x,
    );

    let (disp_y, hit_min_y, hit_max_y, reached_y) = update_smooth_scroll_axis(
        &mut state.current.y,
        &mut state.target.y,
        &mut state.velocity.y,
        &mut state.tracking_y,
        &mut state.overscroll.y,
        max_s.y,
        safe_dt,
        &cfg_y,
    );

    let scroll = Vec2::new(disp_x, disp_y);
    let delta = scroll - prev_disp;
    let is_moving = state.is_animating();
    state.last_delta = delta;
    state.settled = !is_moving;

    ScrollUpdateReport {
        scroll,
        delta,
        overscroll: state.overscroll,
        velocity: state.velocity,
        is_moving,
        hit_min_x,
        hit_max_x,
        hit_min_y,
        hit_max_y,
        reached_target_x: reached_x,
        reached_target_y: reached_y,
    }
}

// ---------------------------------------------------------------------------
// Edge auto-scroll velocity
// ---------------------------------------------------------------------------

/// Computes signed auto-scroll velocity (px/s) along a single axis for a
/// pointer near or outside `[vp_min, vp_max]`.
///
/// Negative values scroll toward `vp_min` (left/up); positive values scroll
/// toward `vp_max` (right/down).
pub fn calc_edge_autoscroll_axis(
    pointer: f32,
    vp_min: f32,
    vp_max: f32,
    margin: f32,
    min_speed: f32,
    max_speed: f32,
    curve_exponent: f32,
    dead_zone_ratio: f32,
    allow_outside_boost: bool,
    max_outside_multiplier: f32,
    outside_boost_distance: f32,
) -> f32 {
    if !pointer.is_finite() || !vp_min.is_finite() || !vp_max.is_finite() {
        return 0.0;
    }
    let span = vp_max - vp_min;
    if span <= 0.0 {
        return 0.0;
    }
    let raw_margin = sanitize_max(margin);
    if raw_margin <= 0.0 {
        return 0.0;
    }
    // Clamp overlapping margins so opposite hot zones never cancel out.
    let eff_margin = raw_margin.min(span * 0.5);
    let dead_zone = eff_margin * finite_or(dead_zone_ratio, 0.0).clamp(0.0, 0.95);
    let active_zone = (eff_margin - dead_zone).max(0.0);
    if active_zone <= 0.0 {
        return 0.0;
    }

    let min_s = sanitize_max(min_speed);
    let max_s = sanitize_max(max_speed).max(min_s);
    if max_s <= 0.0 {
        return 0.0;
    }
    let exp = if curve_exponent.is_finite() && curve_exponent > 0.0 {
        curve_exponent
    } else {
        1.0
    };
    let boost_cap = finite_or(max_outside_multiplier, 1.0).max(1.0);
    let boost_dist = if outside_boost_distance.is_finite() && outside_boost_distance > 0.0 {
        outside_boost_distance
    } else {
        1.0
    };

    let (dir, dist_from_edge, outside_dist) = if pointer < vp_min {
        (-1.0_f32, 0.0, vp_min - pointer)
    } else if pointer > vp_max {
        (1.0_f32, 0.0, pointer - vp_max)
    } else {
        let d_min = pointer - vp_min;
        let d_max = vp_max - pointer;
        if d_min < d_max && d_min < eff_margin {
            (-1.0_f32, d_min, 0.0)
        } else if d_max <= d_min && d_max < eff_margin {
            (1.0_f32, d_max, 0.0)
        } else {
            return 0.0;
        }
    };

    if outside_dist > 0.0 {
        let mult = if allow_outside_boost {
            let bt = (outside_dist / boost_dist).clamp(0.0, 1.0);
            lerp(1.0, boost_cap, bt)
        } else {
            1.0
        };
        return dir * max_s * mult;
    }

    // Distance measured from the inner boundary of the active zone toward the border.
    let penetration = eff_margin - dead_zone - dist_from_edge;
    if penetration <= 0.0 {
        return 0.0;
    }
    let t = (penetration / active_zone).clamp(0.0, 1.0);
    let curved = t.powf(exp);
    dir * lerp(min_s, max_s, curved)
}

/// Computes the 2D auto-scroll velocity (px/s) for a pointer dragging or
/// selecting near or outside `viewport_rect`.
///
/// Returns `Vec2::ZERO` when the pointer is inside the safe interior or when
/// `viewport_rect` is empty/degenerate.
pub fn calc_edge_autoscroll_velocity(
    pointer_pos: Vec2,
    viewport_rect: Rect,
    config: &EdgeAutoScrollConfig,
) -> Vec2 {
    let cfg = config.sanitized();
    if viewport_rect.is_empty() {
        return Vec2::ZERO;
    }
    let vx = calc_edge_autoscroll_axis(
        pointer_pos.x,
        viewport_rect.min.x,
        viewport_rect.max.x,
        cfg.margin.x,
        cfg.min_speed.x,
        cfg.max_speed.x,
        cfg.curve_exponent,
        cfg.dead_zone_ratio,
        cfg.allow_outside_boost,
        cfg.max_outside_multiplier,
        cfg.outside_boost_distance,
    );
    let vy = calc_edge_autoscroll_axis(
        pointer_pos.y,
        viewport_rect.min.y,
        viewport_rect.max.y,
        cfg.margin.y,
        cfg.min_speed.y,
        cfg.max_speed.y,
        cfg.curve_exponent,
        cfg.dead_zone_ratio,
        cfg.allow_outside_boost,
        cfg.max_outside_multiplier,
        cfg.outside_boost_distance,
    );
    Vec2::new(vx, vy)
}

/// Computes the frame displacement (`velocity * dt`) produced by edge
/// auto-scrolling.
#[inline]
pub fn calc_edge_autoscroll_step(
    pointer_pos: Vec2,
    viewport_rect: Rect,
    config: &EdgeAutoScrollConfig,
    dt: f32,
) -> Vec2 {
    let safe_dt = sanitize_dt(dt, DEFAULT_MAX_SCROLL_DT);
    if safe_dt <= 0.0 {
        return Vec2::ZERO;
    }
    calc_edge_autoscroll_velocity(pointer_pos, viewport_rect, config) * safe_dt
}

// ---------------------------------------------------------------------------
// Scrollbar layout, grab metrics, wheel step, and virtualization helpers
// ---------------------------------------------------------------------------

/// Computes maximum scroll offset matching Dear ImGui:
/// `max(0, content_size + window_padding * 2 - inner_size)`.
#[inline]
pub fn calc_scroll_max(content_size: Vec2, window_padding: Vec2, inner_size: Vec2) -> Vec2 {
    let pad_x = sanitize_max(window_padding.x);
    let pad_y = sanitize_max(window_padding.y);
    let c_x = sanitize_max(content_size.x);
    let c_y = sanitize_max(content_size.y);
    let v_x = sanitize_max(inner_size.x);
    let v_y = sanitize_max(inner_size.y);
    Vec2::new(
        (c_x + pad_x * 2.0 - v_x).max(0.0),
        (c_y + pad_y * 2.0 - v_y).max(0.0),
    )
}

/// Resolves the coupled X/Y scrollbar visibility loop from Dear ImGui `Begin()`.
///
/// Adding a vertical scrollbar narrows the inner width, which can force a
/// horizontal scrollbar to appear (and vice versa). This solves the fixed point
/// deterministically in at most two passes.
#[allow(clippy::too_many_arguments)]
pub fn calc_scrollbar_visibility(
    content_size: Vec2,
    window_padding: Vec2,
    outer_size: Vec2,
    deco_outer: Vec2,
    scrollbar_size: f32,
    allow_x: bool,
    allow_y: bool,
    always_x: bool,
    always_y: bool,
) -> ScrollbarLayout {
    let sb = sanitize_max(scrollbar_size);
    let base_w = (sanitize_max(outer_size.x) - sanitize_max(deco_outer.x)).max(0.0);
    let base_h = (sanitize_max(outer_size.y) - sanitize_max(deco_outer.y)).max(0.0);
    let full_w = sanitize_max(content_size.x) + sanitize_max(window_padding.x) * 2.0;
    let full_h = sanitize_max(content_size.y) + sanitize_max(window_padding.y) * 2.0;

    let mut need_x = allow_x && always_x;
    let mut need_y = allow_y && always_y;

    for _ in 0..2 {
        let avail_w = (base_w - if need_y { sb } else { 0.0 }).max(0.0);
        let avail_h = (base_h - if need_x { sb } else { 0.0 }).max(0.0);
        if allow_y && !need_y && full_h > avail_h + 0.001 {
            need_y = true;
        }
        if allow_x && !need_x && full_w > avail_w + 0.001 {
            need_x = true;
        }
    }

    let sizes = Vec2::new(if need_y { sb } else { 0.0 }, if need_x { sb } else { 0.0 });
    let inner_size = Vec2::new((base_w - sizes.x).max(0.0), (base_h - sizes.y).max(0.0));
    let scroll_max = Vec2::new(
        (full_w - inner_size.x).max(0.0),
        (full_h - inner_size.y).max(0.0),
    );

    ScrollbarLayout {
        scrollbar_x: need_x,
        scrollbar_y: need_y,
        scrollbar_sizes: sizes,
        inner_size,
        scroll_max,
    }
}

/// Computes grab position and size along a scrollbar track, matching Dear
/// ImGui's `ScrollbarEx` formula.
pub fn calc_scrollbar_grab(
    scroll: f32,
    scroll_max: f32,
    view_size: f32,
    track_length: f32,
    grab_min_size: f32,
) -> ScrollbarGrabMetrics {
    let track = sanitize_max(track_length);
    if track <= 0.0 {
        return ScrollbarGrabMetrics::default();
    }
    let m = sanitize_max(scroll_max);
    let view = sanitize_max(view_size);
    let content_total = view + m;
    if m <= 0.0 || content_total <= 0.0 {
        return ScrollbarGrabMetrics {
            grab_pos: 0.0,
            grab_size: track,
            travel: 0.0,
            normalized: 0.0,
        };
    }

    let min_grab = sanitize_max(grab_min_size).min(track);
    let ratio = (view / content_total).clamp(0.0, 1.0);
    let grab_size = (track * ratio).clamp(min_grab, track);
    let travel = (track - grab_size).max(0.0);
    let normalized = (clamp_axis(scroll, m) / m).clamp(0.0, 1.0);
    let grab_pos = normalized * travel;

    ScrollbarGrabMetrics {
        grab_pos,
        grab_size,
        travel,
        normalized,
    }
}

/// Inverse of [`calc_scrollbar_grab`]: converts a drag position along the track
/// back into a clamped scroll offset.
#[inline]
pub fn calc_scroll_from_grab_pos(
    grab_pos: f32,
    track_length: f32,
    grab_size: f32,
    scroll_max: f32,
) -> f32 {
    let m = sanitize_max(scroll_max);
    let travel = (sanitize_max(track_length) - sanitize_max(grab_size)).max(0.0);
    if m <= 0.0 || travel <= 0.0 || !grab_pos.is_finite() {
        return 0.0;
    }
    let t = (grab_pos / travel).clamp(0.0, 1.0);
    t * m
}

/// Computes Dear ImGui's mouse wheel scroll step in pixels.
///
/// Matches `ImGui::UpdateMouseWheel`:
/// - Vertical: `wheel_delta * ImMin(viewport_height * 0.67, font_size * 5.0)`
/// - Horizontal: `wheel_delta * ImMin(viewport_width * 0.67, font_size * 3.0)`
#[inline]
pub fn calc_scroll_wheel_step(
    wheel_delta: f32,
    font_size: f32,
    viewport_extent: f32,
    is_horizontal: bool,
) -> f32 {
    if !wheel_delta.is_finite() || wheel_delta == 0.0 {
        return 0.0;
    }
    let lines = if is_horizontal {
        WHEEL_HORIZONTAL_LINES
    } else {
        WHEEL_VERTICAL_LINES
    };
    let line_step = sanitize_max(font_size) * lines;
    let page_cap = sanitize_max(viewport_extent) * WHEEL_VIEWPORT_FRACTION;
    let step = line_step.min(page_cap).max(0.0);
    wheel_delta * step
}

/// Returns normalized scroll progress `[0.0, 1.0]` for each axis.
#[inline]
pub fn calc_scroll_progress(scroll: Vec2, scroll_max: Vec2) -> Vec2 {
    let mx = sanitize_max(scroll_max.x);
    let my = sanitize_max(scroll_max.y);
    Vec2::new(
        if mx > 0.0 {
            (clamp_axis(scroll.x, mx) / mx).clamp(0.0, 1.0)
        } else {
            0.0
        },
        if my > 0.0 {
            (clamp_axis(scroll.y, my) / my).clamp(0.0, 1.0)
        } else {
            0.0
        },
    )
}

/// Converts normalized scroll progress `[0.0, 1.0]` back into scroll offsets.
#[inline]
pub fn calc_scroll_from_progress(progress: Vec2, scroll_max: Vec2) -> Vec2 {
    let mx = sanitize_max(scroll_max.x);
    let my = sanitize_max(scroll_max.y);
    Vec2::new(
        finite_or(progress.x, 0.0).clamp(0.0, 1.0) * mx,
        finite_or(progress.y, 0.0).clamp(0.0, 1.0) * my,
    )
}

/// Computes the scroll step distance for PageUp/PageDown navigation, keeping
/// `overlap` pixels of context visible across page jumps.
#[inline]
pub fn calc_page_scroll_delta(viewport_extent: f32, overlap: f32) -> f32 {
    let view = sanitize_max(viewport_extent);
    let ov = sanitize_max(overlap).min(view * 0.5);
    (view - ov).max(0.0)
}

/// Computes the half-open `[start, end)` visible item index range for a
/// uniform-height virtualized list, expanded by `overscan` items on each side.
pub fn calc_visible_index_range(
    scroll_offset: f32,
    viewport_extent: f32,
    item_height: f32,
    total_items: usize,
    overscan: usize,
) -> (usize, usize) {
    if total_items == 0 || !item_height.is_finite() || item_height <= 0.0 {
        return (0, 0);
    }
    let off = sanitize_max(scroll_offset);
    let view = sanitize_max(viewport_extent);
    if view <= 0.0 {
        return (0, 0);
    }
    let first = (off / item_height).floor() as isize;
    let last_excl = ((off + view) / item_height).ceil() as isize;

    let start = (first - overscan as isize).max(0).min(total_items as isize) as usize;
    let end = (last_excl + overscan as isize)
        .max(0)
        .min(total_items as isize) as usize;
    (start, end.max(start))
}

// ---------------------------------------------------------------------------
// Window integration adapters
// ---------------------------------------------------------------------------

/// Resolves a [`ScrollTargetRequest`] directly against a [`Window`].
#[inline]
pub fn calc_scroll_target_window(win: &Window, req: &ScrollTargetRequest) -> Vec2 {
    let inner_size = Vec2::new(
        (win.size_full.x - win.deco_outer_size_x1 - win.deco_outer_size_x2).max(0.0),
        (win.size_full.y - win.deco_outer_size_y1 - win.deco_outer_size_y2).max(0.0),
    );
    req.resolve(inner_size, win.scroll, win.scroll_max)
}

/// Writes a [`ScrollTargetRequest`] into `win.scroll_target` and
/// `win.scroll_target_center_ratio` (preserving Dear ImGui's deferred model).
pub fn apply_scroll_target_request_to_window(win: &mut Window, req: &ScrollTargetRequest) {
    if req.is_empty() {
        return;
    }
    let resolved = calc_scroll_target_window(win, req);
    if req.has_x() {
        if req.instant {
            win.scroll.x = resolved.x.trunc();
            win.scroll_target.x = SCROLL_TARGET_NONE;
            win.scroll_target_center_ratio.x = DEFAULT_SCROLL_CENTER_RATIO;
        } else {
            win.scroll_target.x = resolved.x;
            win.scroll_target_center_ratio.x = 0.0;
        }
    }
    if req.has_y() {
        if req.instant {
            win.scroll.y = resolved.y.trunc();
            win.scroll_target.y = SCROLL_TARGET_NONE;
            win.scroll_target_center_ratio.y = DEFAULT_SCROLL_CENTER_RATIO;
        } else {
            win.scroll_target.y = resolved.y;
            win.scroll_target_center_ratio.y = 0.0;
        }
    }
}

/// Consumes any pending `win.scroll_target`, steps `state` via
/// [`update_smooth_scroll`], writes the resulting offset to `win.scroll`, and
/// returns the update report.
pub fn apply_smooth_scroll_to_window(
    win: &mut Window,
    state: &mut SmoothScrollState,
    dt: f32,
    config: &SmoothScrollConfig,
) -> ScrollUpdateReport {
    if is_target_set(win.scroll_target.x) || is_target_set(win.scroll_target.y) {
        let inner_size = Vec2::new(
            (win.size_full.x - win.deco_outer_size_x1 - win.deco_outer_size_x2).max(0.0),
            (win.size_full.y - win.deco_outer_size_y1 - win.deco_outer_size_y2).max(0.0),
        );
        let resolved = calc_next_scroll_from_target_and_clamp(
            state.current,
            win.scroll_target,
            win.scroll_target_center_ratio,
            inner_size,
            win.scroll_max,
        );
        if is_target_set(win.scroll_target.x) {
            state.set_target_x(resolved.x, win.scroll_max.x);
            win.scroll_target.x = SCROLL_TARGET_NONE;
            win.scroll_target_center_ratio.x = DEFAULT_SCROLL_CENTER_RATIO;
        }
        if is_target_set(win.scroll_target.y) {
            state.set_target_y(resolved.y, win.scroll_max.y);
            win.scroll_target.y = SCROLL_TARGET_NONE;
            win.scroll_target_center_ratio.y = DEFAULT_SCROLL_CENTER_RATIO;
        }
    }

    let report = update_smooth_scroll(state, win.scroll_max, dt, config);
    win.scroll = Vec2::new(
        clamp_axis(report.scroll.x, win.scroll_max.x).trunc(),
        clamp_axis(report.scroll.y, win.scroll_max.y).trunc(),
    );
    report
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Id, WindowIdx};

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn make_window() -> Window {
        let mut win = Window::new(WindowIdx(0), Id(42), "SmoothScrollTest", 0);
        win.pos = Vec2::new(100.0, 50.0);
        win.size_full = Vec2::new(320.0, 240.0);
        win.deco_outer_size_x1 = 0.0;
        win.deco_outer_size_y1 = 20.0;
        win.deco_outer_size_x2 = 14.0;
        win.deco_outer_size_y2 = 14.0;
        win.window_padding = Vec2::new(8.0, 8.0);
        win.scroll = Vec2::new(0.0, 0.0);
        win.scroll_max = Vec2::new(600.0, 1200.0);
        win
    }

    // -- ScrollAlignMode tests ------------------------------------------------

    #[test]
    fn align_mode_ratios_and_predicates() {
        assert_eq!(ScrollAlignMode::ALL.len(), 6);
        assert_eq!(ScrollAlignMode::default(), ScrollAlignMode::Center);

        assert_eq!(ScrollAlignMode::Center.center_ratio_x(), Some(0.5));
        assert_eq!(ScrollAlignMode::Center.center_ratio_y(), Some(0.5));
        assert_eq!(ScrollAlignMode::Left.center_ratio_x(), Some(0.0));
        assert_eq!(ScrollAlignMode::Right.center_ratio_x(), Some(1.0));
        assert_eq!(ScrollAlignMode::Top.center_ratio_y(), Some(0.0));
        assert_eq!(ScrollAlignMode::Bottom.center_ratio_y(), Some(1.0));
        assert_eq!(ScrollAlignMode::AlwaysVisible.center_ratio_x(), None);
        assert_eq!(ScrollAlignMode::AlwaysVisible.center_ratio_y(), None);

        assert!(ScrollAlignMode::AlwaysVisible.is_minimal());
        assert!(!ScrollAlignMode::Center.is_minimal());
        assert!(ScrollAlignMode::Left.is_horizontal());
        assert!(ScrollAlignMode::Right.is_horizontal());
        assert!(!ScrollAlignMode::Top.is_horizontal());
        assert!(ScrollAlignMode::Top.is_vertical());
        assert!(ScrollAlignMode::Bottom.is_vertical());
        assert!(!ScrollAlignMode::Left.is_vertical());

        assert_eq!(ScrollAlignMode::Top.to_center_ratio(), 0.0);
        assert_eq!(ScrollAlignMode::Left.to_center_ratio(), 0.0);
        assert_eq!(ScrollAlignMode::Center.to_center_ratio(), 0.5);
        assert_eq!(ScrollAlignMode::AlwaysVisible.to_center_ratio(), 0.5);
        assert_eq!(ScrollAlignMode::Bottom.to_center_ratio(), 1.0);
        assert_eq!(ScrollAlignMode::Right.to_center_ratio(), 1.0);

        for mode in ScrollAlignMode::ALL {
            assert!(!mode.as_str().is_empty());
        }
    }

    #[test]
    fn align_mode_from_ratio_handles_edges_and_nan() {
        assert_eq!(ScrollAlignMode::from_center_ratio_y(0.0), ScrollAlignMode::Top);
        assert_eq!(ScrollAlignMode::from_center_ratio_y(0.2), ScrollAlignMode::Top);
        assert_eq!(ScrollAlignMode::from_center_ratio_y(0.5), ScrollAlignMode::Center);
        assert_eq!(ScrollAlignMode::from_center_ratio_y(0.8), ScrollAlignMode::Bottom);
        assert_eq!(ScrollAlignMode::from_center_ratio_y(1.0), ScrollAlignMode::Bottom);
        assert_eq!(ScrollAlignMode::from_center_ratio_y(f32::NAN), ScrollAlignMode::Center);

        assert_eq!(ScrollAlignMode::from_center_ratio_x(0.0), ScrollAlignMode::Left);
        assert_eq!(ScrollAlignMode::from_center_ratio_x(0.5), ScrollAlignMode::Center);
        assert_eq!(ScrollAlignMode::from_center_ratio_x(1.0), ScrollAlignMode::Right);
        assert_eq!(
            ScrollAlignMode::from_center_ratio_x(f32::INFINITY),
            ScrollAlignMode::Center
        );
    }

    #[test]
    fn scroll_axis_includes_flags() {
        assert!(ScrollAxis::X.includes_x());
        assert!(!ScrollAxis::X.includes_y());
        assert!(!ScrollAxis::Y.includes_x());
        assert!(ScrollAxis::Y.includes_y());
        assert!(ScrollAxis::Both.includes_x());
        assert!(ScrollAxis::Both.includes_y());
    }

    // -- ScrollTargetRequest tests --------------------------------------------

    #[test]
    fn target_request_constructors_and_merge() {
        let mut req = ScrollTargetRequest::none();
        assert!(req.is_empty());
        assert!(!req.has_x());
        assert!(!req.has_y());

        let rx = ScrollTargetRequest::to_offset_x(120.0);
        assert!(rx.has_x());
        assert!(!rx.has_y());
        req.merge(rx);
        assert_eq!(req.target.x, 120.0);

        let ry = ScrollTargetRequest::to_offset_y(240.0).instant();
        req.merge(ry);
        assert!(req.has_x());
        assert!(req.has_y());
        assert_eq!(req.target.x, 120.0);
        assert_eq!(req.target.y, 240.0);
        assert!(req.instant);

        req.clear_axis(ScrollAxis::X);
        assert!(!req.has_x());
        assert!(req.has_y());

        let only_y = ScrollTargetRequest::to_offset(10.0, 20.0).with_axis(ScrollAxis::Y);
        assert!(!only_y.has_x());
        assert!(only_y.has_y());

        req.clear();
        assert!(req.is_empty());
    }

    #[test]
    fn target_request_ignores_non_finite_values() {
        let r1 = ScrollTargetRequest::to_offset(f32::NAN, 50.0);
        assert!(!r1.has_x());
        assert!(r1.has_y());

        let r2 = ScrollTargetRequest::to_pos(
            Vec2::new(f32::INFINITY, 100.0),
            ScrollAlignMode::Center,
            ScrollAlignMode::Top,
        );
        assert!(!r2.has_x());
        assert!(r2.has_y());

        let r3 = ScrollTargetRequest::to_pos_with_ratio(
            Vec2::new(20.0, 30.0),
            Vec2::new(f32::NAN, 0.5),
        );
        assert!(!r3.has_x());
        assert!(r3.has_y());
    }

    #[test]
    fn target_request_resolve_offset_pos_and_rect() {
        let view = Vec2::new(200.0, 100.0);
        let cur = Vec2::new(10.0, 20.0);
        let max_s = Vec2::new(500.0, 800.0);

        // Offset request clamps cleanly and preserves unset axis.
        let ro = ScrollTargetRequest::to_offset_y(999.0);
        assert_eq!(ro.resolve(view, cur, max_s), Vec2::new(10.0, 800.0));

        // Position centered.
        let rp = ScrollTargetRequest::to_pos(
            Vec2::new(300.0, 400.0),
            ScrollAlignMode::Center,
            ScrollAlignMode::Center,
        );
        assert_eq!(rp.resolve(view, cur, max_s), Vec2::new(200.0, 350.0));

        // Position AlwaysVisible when already visible does not move.
        let rv_in = ScrollTargetRequest::to_pos(
            Vec2::new(50.0, 50.0),
            ScrollAlignMode::AlwaysVisible,
            ScrollAlignMode::AlwaysVisible,
        );
        assert_eq!(rv_in.resolve(view, cur, max_s), cur);

        // Rect with padding aligned Bottom/Right.
        let rr = ScrollTargetRequest::to_rect(
            Rect::from_coords(300.0, 200.0, 360.0, 240.0),
            ScrollAlignMode::Right,
            ScrollAlignMode::Bottom,
            Vec2::new(10.0, 5.0),
        );
        // Right: (360 + 10) - 200 = 170; Bottom: (240 + 5) - 100 = 145
        assert_eq!(rr.resolve(view, cur, max_s), Vec2::new(170.0, 145.0));
    }

    // -- calc_scroll_from_pos tests -------------------------------------------

    #[test]
    fn calc_scroll_from_pos_matches_dear_imgui_formula() {
        let view = Vec2::new(200.0, 100.0);
        let cur = Vec2::new(50.0, 80.0);
        let max_s = Vec2::new(600.0, 1000.0);
        let deco = Vec2::new(4.0, 20.0);

        // Center ratio 0.5:
        // target_x = trunc(104.7 - 4 + 50) = 150, scroll_x = trunc(150 - 0.5*200) = 50
        // target_y = trunc(120.9 - 20 + 80) = 180, scroll_y = trunc(180 - 0.5*100) = 130
        let out = calc_scroll_from_pos(
            Vec2::new(104.7, 120.9),
            view,
            cur,
            max_s,
            deco,
            Vec2::new(0.5, 0.5),
        );
        assert_eq!(out, Vec2::new(50.0, 130.0));

        // Top/left ratio 0.0:
        let tl = calc_scroll_from_pos(
            Vec2::new(104.0, 120.0),
            view,
            cur,
            max_s,
            deco,
            Vec2::new(0.0, 0.0),
        );
        assert_eq!(tl, Vec2::new(150.0, 180.0));

        // Bottom/right clamps at scroll_max and 0.0:
        let clamped_low = calc_scroll_from_pos(
            Vec2::new(-500.0, -500.0),
            view,
            cur,
            max_s,
            deco,
            Vec2::new(1.0, 1.0),
        );
        assert_eq!(clamped_low, Vec2::ZERO);

        let clamped_high = calc_scroll_from_pos(
            Vec2::new(5000.0, 5000.0),
            view,
            cur,
            max_s,
            deco,
            Vec2::new(0.0, 0.0),
        );
        assert_eq!(clamped_high, max_s);
    }

    #[test]
    fn calc_scroll_from_pos_handles_nan_safely() {
        let out = calc_scroll_from_pos(
            Vec2::new(f32::NAN, 100.0),
            Vec2::new(200.0, 100.0),
            Vec2::new(33.4, 20.0),
            Vec2::new(500.0, 500.0),
            Vec2::ZERO,
            Vec2::new(0.5, f32::NAN),
        );
        assert_eq!(out, Vec2::new(33.0, 20.0));
    }

    #[test]
    fn calc_scroll_from_pos_aligned_always_visible() {
        let view = Vec2::new(200.0, 100.0);
        let cur = Vec2::new(100.0, 100.0);
        let max_s = Vec2::new(500.0, 500.0);

        // Local (50, 50) -> content (150, 150), already inside [100..300] x [100..200]
        let unchanged = calc_scroll_from_pos_aligned(
            Vec2::new(50.0, 50.0),
            view,
            cur,
            max_s,
            Vec2::ZERO,
            ScrollAlignMode::AlwaysVisible,
            ScrollAlignMode::AlwaysVisible,
        );
        assert_eq!(unchanged, cur);

        // Local (-20, 130) -> content (80, 230) -> x scrolls to 80, y scrolls to 130
        let moved = calc_scroll_from_pos_aligned(
            Vec2::new(-20.0, 130.0),
            view,
            cur,
            max_s,
            Vec2::ZERO,
            ScrollAlignMode::AlwaysVisible,
            ScrollAlignMode::AlwaysVisible,
        );
        assert_eq!(moved, Vec2::new(80.0, 130.0));
    }

    // -- calc_scroll_here tests -----------------------------------------------

    #[test]
    fn calc_scroll_here_vertical_and_is_set_pos() {
        let vp = ScrollViewport {
            window_pos: Vec2::new(10.0, 20.0),
            size_full: Vec2::new(200.0, 120.0),
            deco_outer_min: Vec2::new(0.0, 20.0),
            deco_outer_max: Vec2::ZERO,
            window_padding: Vec2::new(8.0, 8.0),
            item_spacing: Vec2::new(4.0, 4.0),
            scroll: Vec2::ZERO,
            scroll_max: Vec2::new(500.0, 500.0),
        };
        // Previous line item in screen space: X=[110..190], Y=[240..260]
        let cursor = CursorScrollMetrics {
            cursor_pos: Vec2::new(10.0, 264.0),
            cursor_pos_prev_line: Vec2::new(190.0, 240.0),
            prev_line_size: Vec2::new(80.0, 20.0),
            is_set_pos: false,
            is_vertical_layout: true,
            last_item_rect: None,
        };
        // Center X: target screen x = (110-8 + 190+8)*0.5 = 150, local = 140, scroll = 140 - 100 = 40
        // Center Y: target screen y = (240-8 + 260+8)*0.5 = 250, local = 230, target = 210, scroll = 210 - 50 = 160
        let centered = calc_scroll_here(&cursor, &vp, Vec2::new(0.5, 0.5));
        assert_eq!(centered, Vec2::new(40.0, 160.0));

        // With is_set_pos = true, targets cursor_pos directly.
        let cursor_set = CursorScrollMetrics {
            cursor_pos: Vec2::new(10.0, 340.0),
            is_set_pos: true,
            ..cursor
        };
        // Top ratio 0.0: target_y = 340 - 8 = 332, local_y = 312, scroll = 312 - 20 = 292
        assert_eq!(calc_scroll_here_y(&cursor_set, &vp, 0.0), 292.0);
    }

    #[test]
    fn calc_scroll_here_horizontal_fallback_uses_last_item_rect() {
        let vp = ScrollViewport::new(
            Vec2::new(0.0, 0.0),
            Vec2::new(200.0, 100.0),
            Vec2::ZERO,
            Vec2::new(800.0, 400.0),
        );
        let cursor = CursorScrollMetrics {
            cursor_pos: Vec2::ZERO,
            cursor_pos_prev_line: Vec2::new(260.0, 40.0),
            // Stale prev_line_size.x must be ignored in horizontal layout.
            prev_line_size: Vec2::new(999.0, 20.0),
            is_set_pos: false,
            is_vertical_layout: false,
            last_item_rect: Some(Rect::from_pos_size(
                Vec2::new(200.0, 40.0),
                Vec2::new(60.0, 20.0),
            )),
        };
        // Center of [200, 260] is 230 -> scroll_x = 230 - 100 = 130
        assert_eq!(calc_scroll_here_x(&cursor, &vp, 0.5), 130.0);

        // When last_item_rect does not match cursor_pos_prev_line.x, falls back to max_x.
        let cursor_mismatch = CursorScrollMetrics {
            last_item_rect: Some(Rect::from_pos_size(
                Vec2::new(10.0, 40.0),
                Vec2::new(20.0, 20.0),
            )),
            ..cursor
        };
        // target = 260 -> scroll_x = 260 - 100 = 160
        assert_eq!(calc_scroll_here_x(&cursor_mismatch, &vp, 0.5), 160.0);
    }

    #[test]
    fn calc_scroll_here_aligned_always_visible_no_jump_when_in_view() {
        let vp = ScrollViewport::new(
            Vec2::ZERO,
            Vec2::new(200.0, 100.0),
            Vec2::new(50.0, 50.0),
            Vec2::new(500.0, 500.0),
        );
        // Item in screen space: X=[20..80] (content [70..130]), Y=[20..40] (content [70..90])
        let cursor = CursorScrollMetrics {
            cursor_pos: Vec2::ZERO,
            cursor_pos_prev_line: Vec2::new(80.0, 20.0),
            prev_line_size: Vec2::new(60.0, 20.0),
            is_set_pos: false,
            is_vertical_layout: true,
            last_item_rect: None,
        };
        let s = calc_scroll_here_aligned(
            &cursor,
            &vp,
            ScrollAlignMode::AlwaysVisible,
            ScrollAlignMode::AlwaysVisible,
        );
        assert_eq!(s, Vec2::new(50.0, 50.0));
    }

    // -- scroll_to_rect tests -------------------------------------------------

    #[test]
    fn scroll_to_rect_all_align_modes() {
        let view = Vec2::new(200.0, 100.0);
        let cur = Vec2::new(50.0, 50.0);
        let max_s = Vec2::new(800.0, 800.0);
        let item = Rect::from_coords(300.0, 200.0, 340.0, 220.0);

        assert_eq!(
            scroll_to_rect(
                item,
                view,
                cur,
                max_s,
                ScrollAlignMode::Center,
                ScrollAlignMode::Center,
                Vec2::ZERO
            ),
            Vec2::new(220.0, 160.0)
        );
        assert_eq!(
            scroll_to_rect(
                item,
                view,
                cur,
                max_s,
                ScrollAlignMode::Left,
                ScrollAlignMode::Top,
                Vec2::ZERO
            ),
            Vec2::new(300.0, 200.0)
        );
        assert_eq!(
            scroll_to_rect(
                item,
                view,
                cur,
                max_s,
                ScrollAlignMode::Right,
                ScrollAlignMode::Bottom,
                Vec2::ZERO
            ),
            Vec2::new(140.0, 120.0)
        );
        // AlwaysVisible scrolls minimally to trailing edges (340-200=140, 220-100=120).
        assert_eq!(
            scroll_to_rect(
                item,
                view,
                cur,
                max_s,
                ScrollAlignMode::AlwaysVisible,
                ScrollAlignMode::AlwaysVisible,
                Vec2::ZERO
            ),
            Vec2::new(140.0, 120.0)
        );

        // With padding, AlwaysVisible adds padding outside item bounds.
        assert_eq!(
            scroll_to_rect(
                item,
                view,
                cur,
                max_s,
                ScrollAlignMode::AlwaysVisible,
                ScrollAlignMode::AlwaysVisible,
                Vec2::new(10.0, 8.0)
            ),
            Vec2::new(150.0, 128.0)
        );
    }

    #[test]
    fn scroll_to_rect_oversized_item_does_not_oscillate() {
        // Item taller than viewport [100..500] (height 400 vs view 100)
        // Currently showing [200..300] which is completely inside the item.
        let s = scroll_to_rect_axis(
            100.0,
            500.0,
            100.0,
            200.0,
            800.0,
            ScrollAlignMode::AlwaysVisible,
            0.0,
        );
        assert_eq!(s, 200.0);

        // If item starts below viewport top, align leading edge (lo).
        let s_lead = scroll_to_rect_axis(
            250.0,
            650.0,
            100.0,
            200.0,
            800.0,
            ScrollAlignMode::AlwaysVisible,
            0.0,
        );
        assert_eq!(s_lead, 250.0);

        // If item ends above viewport bottom, align trailing edge (hi - view).
        let s_trail = scroll_to_rect_axis(
            0.0,
            250.0,
            100.0,
            200.0,
            800.0,
            ScrollAlignMode::AlwaysVisible,
            0.0,
        );
        assert_eq!(s_trail, 150.0);
    }

    #[test]
    fn scroll_to_rect_screen_matches_content_space() {
        let vp_screen = Rect::from_pos_size(Vec2::new(100.0, 50.0), Vec2::new(200.0, 100.0));
        let cur = Vec2::new(40.0, 60.0);
        let max_s = Vec2::new(500.0, 500.0);
        // Item at content (200, 300)..(240, 330) => screen origin is (60, -10)
        let target_screen = Rect::from_coords(260.0, 290.0, 300.0, 320.0);
        let target_content = Rect::from_coords(200.0, 300.0, 240.0, 330.0);

        let a = scroll_to_rect_screen(
            target_screen,
            vp_screen,
            cur,
            max_s,
            ScrollAlignMode::Center,
            ScrollAlignMode::Center,
            Vec2::new(4.0, 4.0),
        );
        let b = scroll_to_rect(
            target_content,
            vp_screen.size(),
            cur,
            max_s,
            ScrollAlignMode::Center,
            ScrollAlignMode::Center,
            Vec2::new(4.0, 4.0),
        );
        assert_eq!(a, b);
    }

    #[test]
    fn visibility_predicates_work() {
        let cur = Vec2::new(100.0, 100.0);
        let view = Vec2::new(200.0, 100.0);
        let inside = Rect::from_coords(120.0, 110.0, 180.0, 150.0);
        let partial = Rect::from_coords(250.0, 110.0, 350.0, 150.0);
        let outside = Rect::from_coords(400.0, 400.0, 450.0, 450.0);

        assert!(is_rect_fully_visible(inside, cur, view));
        assert!(is_rect_partially_visible(inside, cur, view));
        assert!(!is_rect_fully_visible(partial, cur, view));
        assert!(is_rect_partially_visible(partial, cur, view));
        assert!(!is_rect_fully_visible(outside, cur, view));
        assert!(!is_rect_partially_visible(outside, cur, view));
    }

    // -- Smooth scroll physics tests ------------------------------------------

    #[test]
    fn smooth_scroll_exponential_damping_converges_and_snaps() {
        let mut state = SmoothScrollState::new();
        let max_s = Vec2::new(0.0, 1000.0);
        let cfg = SmoothScrollConfig {
            truncate_output: false,
            ..SmoothScrollConfig::default()
        };
        state.set_target_y(500.0, max_s.y);
        assert!(state.is_animating());

        let mut last_y = -1.0_f32;
        let mut reached = false;
        for _ in 0..120 {
            let report = update_smooth_scroll(&mut state, max_s, 1.0 / 60.0, &cfg);
            assert!(report.scroll.y >= last_y);
            last_y = report.scroll.y;
            if report.reached_target_y {
                reached = true;
                break;
            }
        }
        assert!(reached);
        assert_eq!(state.current.y, 500.0);
        assert!(!state.is_animating());
        assert!(state.settled);
    }

    #[test]
    fn smooth_scroll_damping_is_frame_rate_independent() {
        let max_s = Vec2::new(0.0, 1000.0);
        let cfg = SmoothScrollConfig {
            damping: 10.0,
            snap_epsilon: 0.001,
            truncate_output: false,
            ..SmoothScrollConfig::default()
        };

        let mut s60 = SmoothScrollState::new();
        s60.set_target_y(400.0, max_s.y);
        for _ in 0..15 {
            update_smooth_scroll(&mut s60, max_s, 1.0 / 60.0, &cfg);
        }

        let mut s240 = SmoothScrollState::new();
        s240.set_target_y(400.0, max_s.y);
        for _ in 0..60 {
            update_smooth_scroll(&mut s240, max_s, 1.0 / 240.0, &cfg);
        }

        assert!(approx_eq(s60.current.y, s240.current.y, 0.05));
    }

    #[test]
    fn smooth_scroll_friction_momentum_is_frame_rate_independent() {
        let max_s = Vec2::new(0.0, 5000.0);
        let cfg = SmoothScrollConfig {
            friction: 4.0,
            velocity_stop_threshold: 0.0,
            truncate_output: false,
            ..SmoothScrollConfig::default()
        };

        let mut s30 = SmoothScrollState::new();
        s30.set_velocity(Vec2::new(0.0, 1200.0));
        for _ in 0..15 {
            update_smooth_scroll(&mut s30, max_s, 1.0 / 30.0, &cfg);
        }

        let mut s120 = SmoothScrollState::new();
        s120.set_velocity(Vec2::new(0.0, 1200.0));
        for _ in 0..60 {
            update_smooth_scroll(&mut s120, max_s, 1.0 / 120.0, &cfg);
        }

        // Exact integral over 0.5s: 1200 * (1 - exp(-2)) / 4
        let expected_y = 1200.0 * (1.0 - (-2.0_f32).exp()) / 4.0;
        assert!(approx_eq(s30.current.y, expected_y, 0.05));
        assert!(approx_eq(s120.current.y, expected_y, 0.05));
        assert!(approx_eq(s30.velocity.y, s120.velocity.y, 0.05));
    }

    #[test]
    fn smooth_scroll_clamp_mode_stops_at_bounds() {
        let max_s = Vec2::new(100.0, 200.0);
        let cfg = SmoothScrollConfig::default();

        let mut state = SmoothScrollState::at(Vec2::new(90.0, 10.0));
        state.set_velocity(Vec2::new(2000.0, -2000.0));
        let report = update_smooth_scroll(&mut state, max_s, 0.05, &cfg);

        assert_eq!(report.scroll, Vec2::new(100.0, 0.0));
        assert_eq!(report.velocity, Vec2::ZERO);
        assert_eq!(report.overscroll, Vec2::ZERO);
        assert!(report.hit_max_x);
        assert!(report.hit_min_y);
        assert!(report.hit_any_edge());
        assert!(!report.is_moving);
    }

    #[test]
    fn smooth_scroll_rubber_band_overscrolls_and_returns() {
        let max_s = Vec2::new(0.0, 500.0);
        let cfg = SmoothScrollConfig {
            truncate_output: false,
            overscroll_max: Vec2::splat(40.0),
            overscroll_stiffness: 18.0,
            ..SmoothScrollConfig::bouncy()
        };

        let mut state = SmoothScrollState::at(Vec2::new(0.0, 495.0));
        state.set_velocity(Vec2::new(0.0, 1800.0));
        let r1 = update_smooth_scroll(&mut state, max_s, 1.0 / 60.0, &cfg);
        assert!(r1.overscroll.y > 0.0);
        assert!(r1.overscroll.y <= 40.0);
        assert!(state.is_overscrolled());
        assert!(r1.hit_max_y);

        // Let spring pull back to 500.0.
        for _ in 0..120 {
            update_smooth_scroll(&mut state, max_s, 1.0 / 60.0, &cfg);
        }
        assert!(approx_eq(state.current.y, 500.0, 0.3));
        assert!(!state.is_overscrolled());
        assert!(state.settled);
    }

    #[test]
    fn smooth_scroll_allow_mode_reports_signed_overscroll() {
        let max_s = Vec2::new(100.0, 100.0);
        let cfg = SmoothScrollConfig {
            overscroll_mode: ScrollOverscrollMode::Allow,
            friction: 0.0,
            truncate_output: false,
            ..SmoothScrollConfig::default()
        };

        let mut state = SmoothScrollState::at(Vec2::new(10.0, 90.0));
        state.set_velocity(Vec2::new(-1000.0, 1000.0));
        let report = update_smooth_scroll(&mut state, max_s, 0.05, &cfg);
        assert!(approx_eq(report.scroll.x, -40.0, 0.01));
        assert!(approx_eq(report.overscroll.x, -40.0, 0.01));
        assert!(approx_eq(report.scroll.y, 140.0, 0.01));
        assert!(approx_eq(report.overscroll.y, 40.0, 0.01));
        assert!(report.hit_min_x);
        assert!(report.hit_max_y);
    }

    #[test]
    fn smooth_scroll_instant_preset_and_bad_dt() {
        let max_s = Vec2::new(500.0, 500.0);
        let mut state = SmoothScrollState::new();
        state.set_target(Vec2::new(250.0, 300.0), max_s);

        let report = update_smooth_scroll(&mut state, max_s, 0.016, &SmoothScrollConfig::instant());
        assert_eq!(report.scroll, Vec2::new(250.0, 300.0));
        assert!(report.reached_target_x);
        assert!(report.reached_target_y);
        assert!(!report.is_moving);

        // Zero / NaN / negative dt must not corrupt state.
        state.set_target(Vec2::new(10.0, 20.0), max_s);
        let cfg = SmoothScrollConfig::default();
        for bad_dt in [0.0, -1.0, f32::NAN, f32::NEG_INFINITY] {
            let r = update_smooth_scroll(&mut state, max_s, bad_dt, &cfg);
            assert_eq!(r.scroll, Vec2::new(250.0, 300.0));
            assert_eq!(r.delta, Vec2::ZERO);
        }
    }

    #[test]
    fn smooth_scroll_preserves_subpixel_accumulator_with_truncation() {
        let max_s = Vec2::new(0.0, 500.0);
        let cfg = SmoothScrollConfig {
            friction: 0.0,
            velocity_stop_threshold: 0.0,
            truncate_output: true,
            ..SmoothScrollConfig::default()
        };
        let mut state = SmoothScrollState::new();
        state.set_velocity(Vec2::new(0.0, 12.0)); // 0.2 px per 60Hz frame

        for _ in 0..10 {
            update_smooth_scroll(&mut state, max_s, 1.0 / 60.0, &cfg);
        }
        // Should advance ~2.0 px despite each frame moving only 0.2 px.
        assert!(approx_eq(state.current.y, 2.0, 0.05));
    }

    #[test]
    fn rubber_band_offset_is_symmetric_and_bounded() {
        assert_eq!(calc_scroll_rubber_band_offset(0.0, 50.0), 0.0);
        assert_eq!(calc_scroll_rubber_band_offset(f32::NAN, 50.0), 0.0);
        assert_eq!(calc_scroll_rubber_band_offset(100.0, 0.0), 0.0);

        let pos = calc_scroll_rubber_band_offset(1000.0, 50.0);
        let neg = calc_scroll_rubber_band_offset(-1000.0, 50.0);
        assert!(pos > 0.0 && pos < 50.0);
        assert!(approx_eq(pos, -neg, 1.0e-5));
    }

    #[test]
    fn smooth_scroll_state_wheel_reversal_and_axis_stop() {
        let mut state = SmoothScrollState::new();
        state.add_wheel_impulse(Vec2::new(0.0, 10.0), 100.0);
        assert_eq!(state.velocity.y, 1000.0);
        // Reversing cancels old velocity before applying new impulse.
        state.add_wheel_impulse(Vec2::new(0.0, -3.0), 100.0);
        assert_eq!(state.velocity.y, -300.0);

        state.add_velocity(Vec2::new(400.0, 0.0));
        state.stop_axis(ScrollAxis::Y);
        assert_eq!(state.velocity.y, 0.0);
        assert_eq!(state.velocity.x, 400.0);
        state.stop();
        assert!(!state.is_animating());
    }

    // -- Edge auto-scroll tests -----------------------------------------------

    #[test]
    fn edge_autoscroll_all_regions_and_interior_deadzone() {
        let vp = Rect::from_coords(100.0, 100.0, 500.0, 400.0);
        let cfg = EdgeAutoScrollConfig {
            margin: Vec2::splat(30.0),
            min_speed: Vec2::splat(50.0),
            max_speed: Vec2::splat(500.0),
            curve_exponent: 1.0,
            dead_zone_ratio: 0.0,
            allow_outside_boost: true,
            max_outside_multiplier: 2.0,
            outside_boost_distance: 50.0,
        };

        // Interior center is stationary.
        assert_eq!(
            calc_edge_autoscroll_velocity(Vec2::new(300.0, 250.0), vp, &cfg),
            Vec2::ZERO
        );

        // Near all 4 borders.
        let left = calc_edge_autoscroll_velocity(Vec2::new(100.0, 250.0), vp, &cfg);
        assert!(approx_eq(left.x, -500.0, 0.01) && left.y == 0.0);

        let right = calc_edge_autoscroll_velocity(Vec2::new(500.0, 250.0), vp, &cfg);
        assert!(approx_eq(right.x, 500.0, 0.01) && right.y == 0.0);

        let top = calc_edge_autoscroll_velocity(Vec2::new(300.0, 100.0), vp, &cfg);
        assert!(top.x == 0.0 && approx_eq(top.y, -500.0, 0.01));

        let bottom = calc_edge_autoscroll_velocity(Vec2::new(300.0, 400.0), vp, &cfg);
        assert!(bottom.x == 0.0 && approx_eq(bottom.y, 500.0, 0.01));

        // Top-left corner drives both axes negatively.
        let tl = calc_edge_autoscroll_velocity(Vec2::new(105.0, 105.0), vp, &cfg);
        assert!(tl.x < 0.0 && tl.y < 0.0);

        // Bottom-right corner drives both axes positively.
        let br = calc_edge_autoscroll_velocity(Vec2::new(495.0, 395.0), vp, &cfg);
        assert!(br.x > 0.0 && br.y > 0.0);

        // Outside boost scales linearly up to max_outside_multiplier.
        let far_right = calc_edge_autoscroll_velocity(Vec2::new(550.0, 250.0), vp, &cfg);
        assert!(approx_eq(far_right.x, 1000.0, 0.01));

        // With outside boost disabled, caps at max_speed.
        let no_boost = EdgeAutoScrollConfig {
            allow_outside_boost: false,
            ..cfg
        };
        let capped = calc_edge_autoscroll_velocity(Vec2::new(600.0, 250.0), vp, &no_boost);
        assert!(approx_eq(capped.x, 500.0, 0.01));
    }

    #[test]
    fn edge_autoscroll_overlap_deadzone_and_degenerate_rect() {
        // Tiny viewport smaller than 2 * margin clamps effective margin to span * 0.5.
        let tiny = Rect::from_coords(0.0, 0.0, 20.0, 20.0);
        let cfg = EdgeAutoScrollConfig {
            margin: Vec2::splat(100.0),
            min_speed: Vec2::splat(10.0),
            max_speed: Vec2::splat(100.0),
            curve_exponent: 1.0,
            dead_zone_ratio: 0.5,
            ..EdgeAutoScrollConfig::default()
        };
        // Center is inside dead zone.
        assert_eq!(
            calc_edge_autoscroll_velocity(Vec2::new(10.0, 10.0), tiny, &cfg),
            Vec2::ZERO
        );
        // Right at x = 0 hits full negative max speed.
        let edge = calc_edge_autoscroll_velocity(Vec2::new(0.0, 10.0), tiny, &cfg);
        assert!(approx_eq(edge.x, -100.0, 0.01));

        // Empty rect always returns zero.
        assert_eq!(
            calc_edge_autoscroll_velocity(Vec2::new(0.0, 0.0), Rect::ZERO, &cfg),
            Vec2::ZERO
        );

        // Step helper scales velocity by dt.
        let step = calc_edge_autoscroll_step(Vec2::new(0.0, 10.0), tiny, &cfg, 0.05);
        assert!(approx_eq(step.x, -5.0, 0.01));
    }

    // -- Scrollbar, wheel, virtualization, and utility tests ------------------

    #[test]
    fn scrollbar_visibility_coupled_dependency() {
        // Content height fits 100px window without X scrollbar, but content width
        // overflows, forcing X scrollbar (14px) which reduces height to 86px and
        // therefore ALSO forces Y scrollbar!
        let layout = calc_scrollbar_visibility(
            Vec2::new(300.0, 95.0),
            Vec2::ZERO,
            Vec2::new(200.0, 100.0),
            Vec2::ZERO,
            14.0,
            true,
            true,
            false,
            false,
        );
        assert!(layout.scrollbar_x);
        assert!(layout.scrollbar_y);
        assert_eq!(layout.scrollbar_sizes, Vec2::new(14.0, 14.0));
        assert_eq!(layout.inner_size, Vec2::new(186.0, 86.0));
        assert_eq!(layout.scroll_max, Vec2::new(114.0, 9.0));
    }

    #[test]
    fn scrollbar_grab_round_trip() {
        let g = calc_scrollbar_grab(250.0, 1000.0, 200.0, 300.0, 20.0);
        assert!(approx_eq(g.grab_size, 50.0, 0.01));
        assert!(approx_eq(g.travel, 250.0, 0.01));
        assert!(approx_eq(g.normalized, 0.25, 0.001));
        assert!(approx_eq(g.grab_pos, 62.5, 0.01));

        let back = calc_scroll_from_grab_pos(g.grab_pos, 300.0, g.grab_size, 1000.0);
        assert!(approx_eq(back, 250.0, 0.01));
    }

    #[test]
    fn wheel_step_progress_page_and_virtual_range() {
        // Vertical wheel: min(100 * 0.67 = 67, 16 * 5 = 80) = 67
        assert!(approx_eq(calc_scroll_wheel_step(2.0, 16.0, 100.0, false), 134.0, 0.01));
        // Horizontal wheel: min(500 * 0.67 = 335, 16 * 3 = 48) = 48
        assert!(approx_eq(calc_scroll_wheel_step(-1.0, 16.0, 500.0, true), -48.0, 0.01));

        let p = calc_scroll_progress(Vec2::new(100.0, 250.0), Vec2::new(400.0, 1000.0));
        assert_eq!(p, Vec2::new(0.25, 0.25));
        assert_eq!(
            calc_scroll_from_progress(p, Vec2::new(400.0, 1000.0)),
            Vec2::new(100.0, 250.0)
        );

        assert_eq!(calc_page_scroll_delta(200.0, 24.0), 176.0);
        assert_eq!(calc_visible_index_range(100.0, 90.0, 20.0, 100, 1), (4, 11));
        assert_eq!(calc_visible_index_range(0.0, 90.0, 20.0, 0, 2), (0, 0));
    }

    #[test]
    fn wheel_accumulator_and_flick_estimator() {
        let mut acc = ScrollWheelAccumulator::new();
        acc.push(Vec2::new(0.0, 100.0), 0.25);
        assert!(acc.has_pending());
        // Opposite push cancels stale residual.
        acc.push(Vec2::new(0.0, -40.0), 0.25);
        assert_eq!(acc.pending.y, -40.0);

        let mut total = 0.0_f32;
        for _ in 0..60 {
            total += acc.consume(1.0 / 60.0, 16.0, 0.25).y;
        }
        assert!(approx_eq(total, -40.0, 0.01));
        assert!(!acc.has_pending());

        let mut est = FlickVelocityEstimator::new(0.12);
        assert!(est.is_empty());
        for _ in 0..4 {
            est.push(Vec2::new(0.0, 16.0), 0.016);
        }
        assert_eq!(est.len(), 4);
        let v = est.estimate(5000.0);
        assert!(approx_eq(v.y, 1000.0, 1.0));
        est.reset();
        assert!(est.is_empty());
        assert_eq!(est.estimate(5000.0), Vec2::ZERO);
    }

    // -- Window adapter tests -------------------------------------------------

    #[test]
    fn window_adapters_sync_and_smooth_scroll() {
        let mut win = make_window();
        let mut state = SmoothScrollState::new();

        let req = ScrollTargetRequest::to_rect(
            Rect::from_coords(100.0, 400.0, 180.0, 440.0),
            ScrollAlignMode::Center,
            ScrollAlignMode::Center,
            Vec2::ZERO,
        );
        apply_scroll_target_request_to_window(&mut win, &req);
        assert!(win.scroll_target.x < SCROLL_TARGET_NONE);
        assert!(win.scroll_target.y < SCROLL_TARGET_NONE);

        let cfg = SmoothScrollConfig::snappy();
        for _ in 0..120 {
            apply_smooth_scroll_to_window(&mut win, &mut state, 1.0 / 60.0, &cfg);
        }
        assert_eq!(win.scroll_target.x, SCROLL_TARGET_NONE);
        assert_eq!(win.scroll_target.y, SCROLL_TARGET_NONE);
        // Inner size: (320 - 14, 240 - 20 - 14) = (306, 206)
        // Expected X: clamp((100+180-306)*0.5, 0..600) = 0
        // Expected Y: clamp((400+440-206)*0.5, 0..1200) = 317
        assert_eq!(win.scroll, Vec2::new(0.0, 317.0));
    }

    #[test]
    fn cursor_scroll_metrics_from_window() {
        let mut win = make_window();
        win.dc.cursor_pos = Vec2::new(120.0, 180.0);
        win.dc.cursor_pos_prev_line = Vec2::new(220.0, 150.0);
        win.dc.prev_line_size = Vec2::new(100.0, 24.0);
        win.dc.is_set_pos = false;
        win.dc.layout_type = LayoutType::Vertical;

        let vp = ScrollViewport::from_window(&win, Vec2::new(8.0, 4.0));
        assert_eq!(vp.inner_size(), Vec2::new(306.0, 206.0));
        assert_eq!(vp.inner_rect().min, Vec2::new(100.0, 70.0));
        assert_eq!(vp.content_origin_screen(), Vec2::new(100.0, 70.0));

        let m = CursorScrollMetrics::from_window(&win, None);
        assert!(m.is_vertical_layout);
        assert!(!m.is_set_pos);
        assert_eq!(m.prev_line_size, Vec2::new(100.0, 24.0));
    }
}
