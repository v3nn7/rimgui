// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Mouse and touch gesture recognizer matching Dear ImGui's click, double-click,
//! triple-click, drag, pan, flick, and pinch-to-zoom state machines.
//!
//! Pure safe Rust (Edition 2024), zero external dependencies, zero `unsafe`,
//! zero global mutable state, and zero heap allocations during normal operation.
//!
//! # Architecture
//!
//! - [`GestureConfig`] — timing, distance, velocity, flick, axis-lock, panning,
//!   and pinch thresholds with Dear ImGui–matching defaults.
//! - [`VelocityEstimator`] — fixed-capacity ring buffer computing weighted
//!   pointer velocity (px/s) over a sliding time window.
//! - [`DragState`] — per-button drag origin, locked delta, axis locking,
//!   `max_distance_abs`/`max_distance_sqr`, velocity estimation, and flick
//!   detection on release.
//! - [`ButtonGestureState`] — per-button press/hold/release state machine with
//!   Dear ImGui–faithful `down_duration`, `clicked_count`, `clicked_last_count`,
//!   double/triple-click time + radius window, long-press, and repeat timing.
//! - [`PinchZoomState`] — two-finger pinch-to-zoom, angle-unwrapped rotation,
//!   midpoint panning, and anchor-preserving zoom offset helpers.
//! - [`MouseGestureTracker`] — full multi-button + multi-touch orchestrator
//!   emitting [`GestureFrameEvents`] per frame, supporting right/middle button
//!   panning with exponential inertia decay.

use core::f32::consts::PI;

use crate::types::{MouseButton, Vec2};

// ---------------------------------------------------------------------------
// Constants (Dear ImGui defaults)
// ---------------------------------------------------------------------------

/// Number of tracked mouse buttons (matches `MouseButton::COUNT`).
pub const MOUSE_BUTTON_COUNT: usize = MouseButton::COUNT;

/// Default maximum time delta in seconds between successive clicks to form a
/// double- or triple-click (`ImGuiIO::MouseDoubleClickTime = 0.30f`).
pub const DEFAULT_DOUBLE_CLICK_TIME: f32 = 0.30;

/// Default maximum Euclidean distance in pixels between successive clicks to
/// form a double- or triple-click (`ImGuiIO::MouseDoubleClickMaxDist = 6.0f`).
pub const DEFAULT_DOUBLE_CLICK_MAX_DIST: f32 = 6.0;

/// Default Euclidean distance in pixels before a mouse button press transitions
/// into a drag (`ImGuiIO::MouseDragThreshold = 6.0f`).
pub const DEFAULT_DRAG_THRESHOLD: f32 = 6.0;

/// Default Euclidean distance in pixels before a touch press transitions into
/// a drag. Slightly larger than mouse threshold to absorb finger jitter.
pub const DEFAULT_DRAG_THRESHOLD_TOUCH: f32 = 10.0;

/// Default hold duration in seconds required to trigger a long-press gesture
/// when the pointer has not exceeded the drag threshold.
pub const DEFAULT_LONG_PRESS_TIME: f32 = 0.50;

/// Default sliding time window in seconds used by [`VelocityEstimator`].
pub const DEFAULT_VELOCITY_WINDOW_SECS: f32 = 0.12;

/// Minimum elapsed time delta in seconds accepted for velocity division.
pub const DEFAULT_VELOCITY_MIN_DT: f32 = 1.0e-4;

/// Default minimum release speed (px/s) required to classify a drag release as
/// a flick gesture.
pub const DEFAULT_FLICK_MIN_SPEED: f32 = 450.0;

/// Default maximum total duration in seconds for a drag to qualify as a flick.
pub const DEFAULT_FLICK_MAX_DURATION: f32 = 0.35;

/// Default minimum straight-line displacement (px) required for a flick.
pub const DEFAULT_FLICK_MIN_DISTANCE: f32 = 24.0;

/// Default dominance ratio used when [`GestureConfig::axis_lock_enabled`] is
/// enabled (`dominant_axis >= other_axis * ratio`).
pub const DEFAULT_AXIS_LOCK_RATIO: f32 = 1.25;

/// Default minimum displacement (px) before axis locking chooses an axis.
pub const DEFAULT_AXIS_LOCK_MIN_DIST: f32 = 6.0;

/// Default minimum finger separation in pixels clamped inside
/// [`PinchZoomState`] to prevent division spikes.
pub const DEFAULT_PINCH_MIN_SPAN: f32 = 8.0;

/// Default span change in pixels before a two-finger contact activates pinch
/// scaling.
pub const DEFAULT_PINCH_THRESHOLD: f32 = 4.0;

/// Default exponential friction rate (`1/s`) applied to panning inertia after
/// a pan drag release.
pub const DEFAULT_PAN_INERTIA_FRICTION: f32 = 6.0;

/// Fixed sample capacity for [`VelocityEstimator`].
pub const VELOCITY_SAMPLE_CAPACITY: usize = 16;

/// Maximum number of simultaneous touch points tracked by
/// [`MouseGestureTracker`].
pub const MAX_TOUCH_POINTS: usize = 10;

/// Sentinel invalid mouse position (matches Dear ImGui's `-FLT_MAX` pattern).
pub const MOUSE_POS_INVALID: Vec2 = Vec2::new(-f32::MAX, -f32::MAX);

// ---------------------------------------------------------------------------
// Internal Math Helpers
// ---------------------------------------------------------------------------

#[inline]
fn vec2_is_finite(v: Vec2) -> bool {
    v.x.is_finite() && v.y.is_finite()
}

#[inline]
fn vec2_sanitize(v: Vec2) -> Vec2 {
    if vec2_is_finite(v) { v } else { Vec2::ZERO }
}

#[inline]
fn is_valid_mouse_pos(pos: Vec2) -> bool {
    vec2_is_finite(pos) && pos.x > -f32::MAX * 0.5 && pos.y > -f32::MAX * 0.5
}

#[inline]
fn vec2_dist_sqr(a: Vec2, b: Vec2) -> f32 {
    (b - a).length_sqr()
}

#[inline]
fn vec2_dist(a: Vec2, b: Vec2) -> f32 {
    (b - a).length()
}

#[inline]
fn sanitize_positive(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

#[inline]
fn sanitize_non_negative(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value >= 0.0 {
        value
    } else {
        fallback
    }
}

/// Wraps an angle delta in radians into `(-PI, PI]`.
#[inline]
pub fn normalize_angle_delta(mut delta: f32) -> f32 {
    if !delta.is_finite() {
        return 0.0;
    }
    let two_pi = 2.0 * PI;
    while delta > PI {
        delta -= two_pi;
    }
    while delta <= -PI {
        delta += two_pi;
    }
    delta
}

#[inline]
fn classify_direction(v: Vec2) -> Option<FlickDirection> {
    if !vec2_is_finite(v) || v.length_sqr() <= 0.0 {
        return None;
    }
    if v.x.abs() >= v.y.abs() {
        if v.x >= 0.0 {
            Some(FlickDirection::Right)
        } else {
            Some(FlickDirection::Left)
        }
    } else if v.y >= 0.0 {
        Some(FlickDirection::Down)
    } else {
        Some(FlickDirection::Up)
    }
}

/// Computes Dear ImGui's repeat tick check for a held button (`t - delay`
/// modulo `rate`, matching `CalcTypematicRepeatAmount`).
#[inline]
fn calc_repeat_triggered(t_prev: f32, t: f32, repeat_delay: f32, repeat_rate: f32) -> bool {
    if repeat_rate <= 0.0 || !repeat_rate.is_finite() || t < repeat_delay {
        return false;
    }
    if t_prev < repeat_delay {
        return true;
    }
    let prev_step = ((t_prev - repeat_delay) / repeat_rate).floor();
    let curr_step = ((t - repeat_delay) / repeat_rate).floor();
    curr_step > prev_step
}

// ---------------------------------------------------------------------------
// Core Enums & Configuration
// ---------------------------------------------------------------------------

/// Input device class producing pointer coordinates.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PointerSource {
    /// Traditional mouse or trackpad cursor.
    #[default]
    Mouse = 0,
    /// Capacitive touch screen contact.
    Touch = 1,
    /// Stylus / pen digitizer.
    Pen = 2,
}

/// Semantic click classification derived from consecutive click count.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClickKind {
    /// No click occurred.
    #[default]
    None,
    /// Single click (`count == 1`).
    Single,
    /// Double-click (`count == 2`).
    Double,
    /// Triple-click (`count == 3`).
    Triple,
    /// Four or more rapid clicks within the click window.
    Multi(u16),
}

impl ClickKind {
    /// Converts a raw click count into a semantic [`ClickKind`].
    #[inline]
    pub const fn from_count(count: u16) -> Self {
        match count {
            0 => Self::None,
            1 => Self::Single,
            2 => Self::Double,
            3 => Self::Triple,
            n => Self::Multi(n),
        }
    }

    /// Returns the numeric click count represented by this value.
    #[inline]
    pub const fn count(self) -> u16 {
        match self {
            Self::None => 0,
            Self::Single => 1,
            Self::Double => 2,
            Self::Triple => 3,
            Self::Multi(n) => n,
        }
    }
}

/// Active axis lock state during a drag gesture.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DragAxisLock {
    /// Drag moves freely in both axes.
    #[default]
    None = 0,
    /// Locked to horizontal (`x`) movement.
    Horizontal = 1,
    /// Locked to vertical (`y`) movement.
    Vertical = 2,
}

/// Cardinal direction of a detected flick gesture (screen coordinates: +Y down).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FlickDirection {
    /// Flick toward `+X`.
    Right = 0,
    /// Flick toward `+Y`.
    Down = 1,
    /// Flick toward `-X`.
    Left = 2,
    /// Flick toward `-Y`.
    Up = 3,
}

impl FlickDirection {
    /// Returns the unit vector for this direction in screen coordinates.
    #[inline]
    pub const fn unit_vec(self) -> Vec2 {
        match self {
            Self::Right => Vec2::new(1.0, 0.0),
            Self::Down => Vec2::new(0.0, 1.0),
            Self::Left => Vec2::new(-1.0, 0.0),
            Self::Up => Vec2::new(0.0, -1.0),
        }
    }

    /// Returns `true` if this direction is `Left` or `Right`.
    #[inline]
    pub const fn is_horizontal(self) -> bool {
        matches!(self, Self::Left | Self::Right)
    }

    /// Returns `true` if this direction is `Up` or `Down`.
    #[inline]
    pub const fn is_vertical(self) -> bool {
        matches!(self, Self::Up | Self::Down)
    }
}

/// Configuration parameters for [`MouseGestureTracker`] and its sub-states.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GestureConfig {
    /// Max seconds between clicks to increment click count (`ImGuiIO::MouseDoubleClickTime`).
    pub double_click_time: f32,
    /// Max pixel radius between clicks to increment click count (`ImGuiIO::MouseDoubleClickMaxDist`).
    pub double_click_max_dist: f32,
    /// Drag activation threshold in pixels for mouse/pen (`ImGuiIO::MouseDragThreshold`).
    pub drag_threshold: f32,
    /// Drag activation threshold in pixels for touch input.
    pub touch_drag_threshold: f32,
    /// Maximum click count before wrapping back to `1`. `0` disables wrapping
    /// (matches Dear ImGui's unbounded `MouseClickedCount`).
    pub max_click_count: u16,
    /// Hold duration in seconds before a stationary press emits a long-press.
    pub long_press_time: f32,
    /// Sliding window duration in seconds used by velocity estimation.
    pub velocity_window_secs: f32,
    /// Minimum time span in seconds required for a valid velocity estimate.
    pub velocity_min_dt: f32,
    /// Minimum pointer speed (px/s) on release to trigger a flick.
    pub flick_min_speed: f32,
    /// Maximum press-to-release duration (s) eligible for a flick.
    pub flick_max_duration: f32,
    /// Minimum Euclidean distance (px) between press and release for a flick.
    pub flick_min_distance: f32,
    /// Enables automatic horizontal/vertical axis locking during drags.
    pub axis_lock_enabled: bool,
    /// Ratio required for one axis to dominate the other during axis locking.
    pub axis_lock_ratio: f32,
    /// Minimum displacement (px) before axis locking locks onto an axis.
    pub axis_lock_min_dist: f32,
    /// Treat right mouse button drags as viewport panning gestures.
    pub pan_button_right: bool,
    /// Treat middle mouse button drags as viewport panning gestures.
    pub pan_button_middle: bool,
    /// Minimum clamped finger span (px) for pinch ratio math.
    pub pinch_min_span: f32,
    /// Minimum span change (px) from initial contact before pinch activates.
    pub pinch_threshold: f32,
    /// Exponential damping rate (`1/s`) for post-pan inertia decay.
    pub pan_inertia_friction: f32,
}

impl Default for GestureConfig {
    #[inline]
    fn default() -> Self {
        Self {
            double_click_time: DEFAULT_DOUBLE_CLICK_TIME,
            double_click_max_dist: DEFAULT_DOUBLE_CLICK_MAX_DIST,
            drag_threshold: DEFAULT_DRAG_THRESHOLD,
            touch_drag_threshold: DEFAULT_DRAG_THRESHOLD_TOUCH,
            max_click_count: 0,
            long_press_time: DEFAULT_LONG_PRESS_TIME,
            velocity_window_secs: DEFAULT_VELOCITY_WINDOW_SECS,
            velocity_min_dt: DEFAULT_VELOCITY_MIN_DT,
            flick_min_speed: DEFAULT_FLICK_MIN_SPEED,
            flick_max_duration: DEFAULT_FLICK_MAX_DURATION,
            flick_min_distance: DEFAULT_FLICK_MIN_DISTANCE,
            axis_lock_enabled: false,
            axis_lock_ratio: DEFAULT_AXIS_LOCK_RATIO,
            axis_lock_min_dist: DEFAULT_AXIS_LOCK_MIN_DIST,
            pan_button_right: true,
            pan_button_middle: true,
            pinch_min_span: DEFAULT_PINCH_MIN_SPAN,
            pinch_threshold: DEFAULT_PINCH_THRESHOLD,
            pan_inertia_friction: DEFAULT_PAN_INERTIA_FRICTION,
        }
    }
}

impl GestureConfig {
    /// Returns a copy of `self` with any NaN, infinite, or negative parameters
    /// clamped to safe defaults.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        Self {
            double_click_time: sanitize_non_negative(
                self.double_click_time,
                DEFAULT_DOUBLE_CLICK_TIME,
            ),
            double_click_max_dist: sanitize_non_negative(
                self.double_click_max_dist,
                DEFAULT_DOUBLE_CLICK_MAX_DIST,
            ),
            drag_threshold: sanitize_non_negative(self.drag_threshold, DEFAULT_DRAG_THRESHOLD),
            touch_drag_threshold: sanitize_non_negative(
                self.touch_drag_threshold,
                DEFAULT_DRAG_THRESHOLD_TOUCH,
            ),
            max_click_count: self.max_click_count,
            long_press_time: sanitize_positive(self.long_press_time, DEFAULT_LONG_PRESS_TIME),
            velocity_window_secs: sanitize_positive(
                self.velocity_window_secs,
                DEFAULT_VELOCITY_WINDOW_SECS,
            ),
            velocity_min_dt: sanitize_positive(self.velocity_min_dt, DEFAULT_VELOCITY_MIN_DT),
            flick_min_speed: sanitize_non_negative(self.flick_min_speed, DEFAULT_FLICK_MIN_SPEED),
            flick_max_duration: sanitize_positive(
                self.flick_max_duration,
                DEFAULT_FLICK_MAX_DURATION,
            ),
            flick_min_distance: sanitize_non_negative(
                self.flick_min_distance,
                DEFAULT_FLICK_MIN_DISTANCE,
            ),
            axis_lock_enabled: self.axis_lock_enabled,
            axis_lock_ratio: sanitize_positive(self.axis_lock_ratio, DEFAULT_AXIS_LOCK_RATIO)
                .max(1.0),
            axis_lock_min_dist: sanitize_non_negative(
                self.axis_lock_min_dist,
                DEFAULT_AXIS_LOCK_MIN_DIST,
            ),
            pan_button_right: self.pan_button_right,
            pan_button_middle: self.pan_button_middle,
            pinch_min_span: sanitize_positive(self.pinch_min_span, DEFAULT_PINCH_MIN_SPAN),
            pinch_threshold: sanitize_non_negative(self.pinch_threshold, DEFAULT_PINCH_THRESHOLD),
            pan_inertia_friction: sanitize_non_negative(
                self.pan_inertia_friction,
                DEFAULT_PAN_INERTIA_FRICTION,
            ),
        }
    }

    /// Returns the default drag threshold for a given [`PointerSource`].
    #[inline]
    pub const fn drag_threshold_for_source(&self, source: PointerSource) -> f32 {
        match source {
            PointerSource::Touch => self.touch_drag_threshold,
            PointerSource::Mouse | PointerSource::Pen => self.drag_threshold,
        }
    }

    /// Returns `true` if `button` is configured to act as a panning drag button.
    #[inline]
    pub const fn is_pan_button(&self, button: MouseButton) -> bool {
        match button {
            MouseButton::Right => self.pan_button_right,
            MouseButton::Middle => self.pan_button_middle,
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Gesture Event Payloads
// ---------------------------------------------------------------------------

/// Payload emitted when a drag release qualifies as a flick gesture.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FlickEvent {
    /// Mouse button (or synthetic touch button) that performed the flick.
    pub button: MouseButton,
    /// Estimated release velocity vector in pixels per second.
    pub velocity: Vec2,
    /// Magnitude of [`Self::velocity`] in pixels per second.
    pub speed: f32,
    /// Dominant cardinal direction of the flick.
    pub direction: FlickDirection,
    /// Straight-line distance between press origin and release point.
    pub distance: f32,
    /// Total press-to-release duration in seconds.
    pub duration: f32,
    /// Press origin position in screen coordinates.
    pub start_pos: Vec2,
    /// Release position in screen coordinates.
    pub end_pos: Vec2,
}

/// Snapshot of right/middle button drag panning for the current frame.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PanEvent {
    /// Panning button currently engaged.
    pub button: MouseButton,
    /// `true` while the pan drag exceeds the drag threshold.
    pub active: bool,
    /// `true` on the frame panning became active.
    pub started: bool,
    /// `true` on the frame the pan button was released.
    pub ended: bool,
    /// Frame-to-frame pan displacement in pixels.
    pub delta: Vec2,
    /// Total locked displacement from the pan origin in pixels.
    pub total_delta: Vec2,
    /// Press origin of the pan drag.
    pub origin: Vec2,
    /// Current pointer position.
    pub position: Vec2,
    /// Estimated instantaneous pan velocity (px/s).
    pub velocity: Vec2,
}

/// Consolidated per-frame summary produced by [`MouseGestureTracker::update`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GestureFrameEvents {
    /// Click count on the press edge per button (`0` when not clicked this frame).
    pub clicked_count: [u16; MOUSE_BUTTON_COUNT],
    /// `true` on the frame a double-click occurred for each button.
    pub double_clicked: [bool; MOUSE_BUTTON_COUNT],
    /// `true` on the frame a triple-click occurred for each button.
    pub triple_clicked: [bool; MOUSE_BUTTON_COUNT],
    /// `true` on the frame each button transitioned from down to up.
    pub released: [bool; MOUSE_BUTTON_COUNT],
    /// `true` on the single frame a stationary press crossed `long_press_time`.
    pub long_pressed: [bool; MOUSE_BUTTON_COUNT],
    /// `true` on the frame a drag crossed its threshold.
    pub drag_started: [bool; MOUSE_BUTTON_COUNT],
    /// `true` on the frame an active drag ended via button release.
    pub drag_ended: [bool; MOUSE_BUTTON_COUNT],
    /// Flick event emitted on release for each button, if detected.
    pub flicks: [Option<FlickEvent>; MOUSE_BUTTON_COUNT],
    /// Active or ending right/middle panning event for this frame.
    pub pan: Option<PanEvent>,
    /// `true` on the frame a two-finger pinch became active.
    pub pinch_started: bool,
    /// `true` on the frame an active pinch ended.
    pub pinch_ended: bool,
    /// `true` while a two-finger pinch gesture is active.
    pub pinch_active: bool,
    /// Multiplicative scale factor for this frame (`1.0` when inactive).
    pub pinch_scale_delta: f32,
    /// Rotation delta in radians for this frame (`0.0` when inactive).
    pub pinch_rotation_delta: f32,
    /// Midpoint pan delta in pixels for this frame (`Vec2::ZERO` when inactive).
    pub pinch_pan_delta: Vec2,
}

impl Default for GestureFrameEvents {
    fn default() -> Self {
        Self::new()
    }
}

impl GestureFrameEvents {
    /// Creates an empty event summary with neutral pinch values.
    #[inline]
    pub const fn new() -> Self {
        Self {
            clicked_count: [0; MOUSE_BUTTON_COUNT],
            double_clicked: [false; MOUSE_BUTTON_COUNT],
            triple_clicked: [false; MOUSE_BUTTON_COUNT],
            released: [false; MOUSE_BUTTON_COUNT],
            long_pressed: [false; MOUSE_BUTTON_COUNT],
            drag_started: [false; MOUSE_BUTTON_COUNT],
            drag_ended: [false; MOUSE_BUTTON_COUNT],
            flicks: [None; MOUSE_BUTTON_COUNT],
            pan: None,
            pinch_started: false,
            pinch_ended: false,
            pinch_active: false,
            pinch_scale_delta: 1.0,
            pinch_rotation_delta: 0.0,
            pinch_pan_delta: Vec2::ZERO,
        }
    }

    /// Returns `true` if any button generated a click, release, long-press,
    /// drag transition, flick, pan, or pinch transition this frame.
    pub fn has_any_event(&self) -> bool {
        if self.pan.is_some() || self.pinch_started || self.pinch_ended || self.pinch_active {
            return true;
        }
        let mut i = 0;
        while i < MOUSE_BUTTON_COUNT {
            if self.clicked_count[i] > 0
                || self.released[i]
                || self.long_pressed[i]
                || self.drag_started[i]
                || self.drag_ended[i]
                || self.flicks[i].is_some()
            {
                return true;
            }
            i += 1;
        }
        false
    }
}

// ---------------------------------------------------------------------------
// Velocity Estimator (fixed-size ring buffer, zero allocation)
// ---------------------------------------------------------------------------

/// A timestamped pointer position sample recorded by [`VelocityEstimator`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct VelocitySample {
    /// Pointer position in screen coordinates.
    pub pos: Vec2,
    /// Monotonic sample timestamp in seconds.
    pub time: f64,
}

/// Fixed-capacity sliding-window pointer velocity estimator.
///
/// Uses a ring buffer of [`VELOCITY_SAMPLE_CAPACITY`] samples so zero heap
/// allocations ever occur. Computes velocity via recency-weighted least-squares
/// slope across samples within the configured time window, which suppresses
/// single-frame quantization spikes while staying responsive to quick flicks.
#[derive(Copy, Clone, Debug)]
pub struct VelocityEstimator {
    samples: [VelocitySample; VELOCITY_SAMPLE_CAPACITY],
    head: usize,
    len: usize,
}

impl Default for VelocityEstimator {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl VelocityEstimator {
    /// Creates an empty velocity estimator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            samples: [VelocitySample {
                pos: Vec2::ZERO,
                time: 0.0,
            }; VELOCITY_SAMPLE_CAPACITY],
            head: 0,
            len: 0,
        }
    }

    /// Removes all recorded samples.
    #[inline]
    pub fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Number of samples currently buffered (`0..=VELOCITY_SAMPLE_CAPACITY`).
    #[inline]
    pub const fn sample_count(&self) -> usize {
        self.len
    }

    /// Returns the most recently pushed sample, if any.
    #[inline]
    pub fn last_sample(&self) -> Option<VelocitySample> {
        if self.len == 0 {
            return None;
        }
        let idx = (self.head + self.len - 1) % VELOCITY_SAMPLE_CAPACITY;
        Some(self.samples[idx])
    }

    /// Returns sample `i` ordered oldest (`0`) to newest (`len - 1`).
    #[inline]
    fn get_ordered(&self, i: usize) -> VelocitySample {
        let idx = (self.head + i) % VELOCITY_SAMPLE_CAPACITY;
        self.samples[idx]
    }

    /// Records a new sample `(pos, time)`.
    ///
    /// Non-finite inputs are ignored. If `time` jumps backwards relative to the
    /// newest sample, the buffer resets to start cleanly from the new sample.
    /// Identical timestamps overwrite the newest sample position in place.
    pub fn push(&mut self, pos: Vec2, time: f64) {
        if !vec2_is_finite(pos) || !time.is_finite() {
            return;
        }
        if let Some(last) = self.last_sample() {
            if time < last.time {
                self.reset();
            } else if (time - last.time).abs() <= 1.0e-9 {
                let idx = (self.head + self.len - 1) % VELOCITY_SAMPLE_CAPACITY;
                self.samples[idx] = VelocitySample { pos, time };
                return;
            }
        }
        let sample = VelocitySample { pos, time };
        if self.len < VELOCITY_SAMPLE_CAPACITY {
            let idx = (self.head + self.len) % VELOCITY_SAMPLE_CAPACITY;
            self.samples[idx] = sample;
            self.len += 1;
        } else {
            self.samples[self.head] = sample;
            self.head = (self.head + 1) % VELOCITY_SAMPLE_CAPACITY;
        }
    }

    /// Discards samples older than `now - window_secs`.
    pub fn prune(&mut self, now: f64, window_secs: f32) {
        if !now.is_finite() {
            return;
        }
        let cutoff = now - sanitize_positive(window_secs, DEFAULT_VELOCITY_WINDOW_SECS) as f64;
        while self.len > 0 {
            let oldest = self.samples[self.head];
            if oldest.time < cutoff {
                self.head = (self.head + 1) % VELOCITY_SAMPLE_CAPACITY;
                self.len -= 1;
            } else {
                break;
            }
        }
    }

    /// Estimates pointer velocity (px/s) using recency-weighted linear
    /// regression over samples within `[now - window_secs, now]`.
    pub fn estimate(&self, now: f64, window_secs: f32, min_dt: f32) -> Vec2 {
        if self.len < 2 || !now.is_finite() {
            return Vec2::ZERO;
        }
        let window = sanitize_positive(window_secs, DEFAULT_VELOCITY_WINDOW_SECS) as f64;
        let min_dt_f64 = sanitize_positive(min_dt, DEFAULT_VELOCITY_MIN_DT) as f64;
        let cutoff = now - window;

        // Collect window bounds and compute weighted means.
        let mut count = 0usize;
        let mut min_t = f64::MAX;
        let mut max_t = -f64::MAX;
        let mut sum_w = 0.0_f64;
        let mut sum_wt = 0.0_f64;
        let mut sum_wx = 0.0_f64;
        let mut sum_wy = 0.0_f64;

        for i in 0..self.len {
            let s = self.get_ordered(i);
            if s.time < cutoff || s.time > now {
                continue;
            }
            let age = (now - s.time).max(0.0);
            let weight = 1.0 - 0.5 * (age / window).clamp(0.0, 1.0);
            let dt_rel = s.time - now;
            sum_w += weight;
            sum_wt += weight * dt_rel;
            sum_wx += weight * s.pos.x as f64;
            sum_wy += weight * s.pos.y as f64;
            if s.time < min_t {
                min_t = s.time;
            }
            if s.time > max_t {
                max_t = s.time;
            }
            count += 1;
        }

        if count < 2 || (max_t - min_t) < min_dt_f64 || sum_w <= 0.0 {
            return Vec2::ZERO;
        }

        let mean_t = sum_wt / sum_w;
        let mean_x = sum_wx / sum_w;
        let mean_y = sum_wy / sum_w;

        let mut cov_tx = 0.0_f64;
        let mut cov_ty = 0.0_f64;
        let mut var_t = 0.0_f64;

        for i in 0..self.len {
            let s = self.get_ordered(i);
            if s.time < cutoff || s.time > now {
                continue;
            }
            let age = (now - s.time).max(0.0);
            let weight = 1.0 - 0.5 * (age / window).clamp(0.0, 1.0);
            let dt_centered = (s.time - now) - mean_t;
            var_t += weight * dt_centered * dt_centered;
            cov_tx += weight * dt_centered * (s.pos.x as f64 - mean_x);
            cov_ty += weight * dt_centered * (s.pos.y as f64 - mean_y);
        }

        if var_t <= 1.0e-12 {
            return Vec2::ZERO;
        }

        let vx = (cov_tx / var_t) as f32;
        let vy = (cov_ty / var_t) as f32;
        vec2_sanitize(Vec2::new(vx, vy))
    }

    /// Estimates velocity (px/s) purely from oldest-to-newest samples inside
    /// `[now - window_secs, now]`. Useful for deterministic unit checks and
    /// low-latency fallback calculations.
    pub fn estimate_unweighted(&self, now: f64, window_secs: f32, min_dt: f32) -> Vec2 {
        if self.len < 2 || !now.is_finite() {
            return Vec2::ZERO;
        }
        let window = sanitize_positive(window_secs, DEFAULT_VELOCITY_WINDOW_SECS) as f64;
        let min_dt_f64 = sanitize_positive(min_dt, DEFAULT_VELOCITY_MIN_DT) as f64;
        let cutoff = now - window;

        let mut first: Option<VelocitySample> = None;
        let mut last: Option<VelocitySample> = None;

        for i in 0..self.len {
            let s = self.get_ordered(i);
            if s.time < cutoff || s.time > now {
                continue;
            }
            if first.is_none() {
                first = Some(s);
            }
            last = Some(s);
        }

        if let (Some(a), Some(b)) = (first, last) {
            let dt = b.time - a.time;
            if dt >= min_dt_f64 {
                let v = (b.pos - a.pos) / (dt as f32);
                return vec2_sanitize(v);
            }
        }
        Vec2::ZERO
    }

    /// Returns the cumulative Euclidean path length across all buffered samples.
    pub fn total_path_length(&self) -> f32 {
        if self.len < 2 {
            return 0.0;
        }
        let mut sum = 0.0_f32;
        let mut prev = self.get_ordered(0).pos;
        for i in 1..self.len {
            let curr = self.get_ordered(i).pos;
            sum += vec2_dist(prev, curr);
            prev = curr;
        }
        sum
    }
}

// ---------------------------------------------------------------------------
// DragState
// ---------------------------------------------------------------------------

/// Per-button drag state matching Dear ImGui's drag tracking model with locked
/// delta, optional axis locking, velocity estimation, and flick detection.
#[derive(Copy, Clone, Debug)]
pub struct DragState {
    /// `true` while the button is held down (even before drag threshold).
    pub tracking: bool,
    /// `true` while dragging past the configured threshold.
    pub active: bool,
    /// `true` only on the frame the drag crossed its threshold.
    pub started_this_frame: bool,
    /// `true` only on the frame an active drag ended via button release.
    pub ended_this_frame: bool,
    /// Pointer position where the button was pressed (`MouseClickedPos`).
    pub origin: Vec2,
    /// Current pointer position.
    pub current: Vec2,
    /// Pointer position on the previous frame.
    pub prev: Vec2,
    /// Unfiltered frame-to-frame delta (`current - prev`).
    pub frame_delta: Vec2,
    /// Unfiltered total delta from [`Self::origin`] (`current - origin`).
    pub raw_delta: Vec2,
    /// Threshold-locked total delta (`Vec2::ZERO` until threshold crossed;
    /// perpendicular axis zeroed when [`Self::axis_lock`] is active).
    pub locked_delta: Vec2,
    /// Change in [`Self::locked_delta`] on the current frame.
    pub locked_frame_delta: Vec2,
    /// Per-axis maximum absolute displacement (`MouseDragMaxDistanceAbs`).
    pub max_distance_abs: Vec2,
    /// Maximum squared Euclidean displacement (`MouseDragMaxDistanceSqr`).
    pub max_distance_sqr: f32,
    /// `true` once `max_distance_sqr >= threshold^2` (remains `true` on release frame).
    pub threshold_exceeded: bool,
    /// Drag threshold in pixels captured when the press began.
    pub threshold_used: f32,
    /// Automatic axis lock state chosen after moving past `axis_lock_min_dist`.
    pub axis_lock: DragAxisLock,
    /// Timestamp when the button was pressed.
    pub start_time: f64,
    /// Timestamp when the drag crossed its threshold (`-1.0` if not yet active).
    pub drag_begin_time: f64,
    /// Total elapsed press duration in seconds.
    pub elapsed: f32,
    /// Cumulative path length traveled while held.
    pub path_length: f32,
    /// Last computed instantaneous drag velocity (px/s).
    pub velocity: Vec2,
    /// Flick event emitted by the most recent release, if any.
    pub last_flick: Option<FlickEvent>,
    /// Sliding-window velocity estimator updated during the drag.
    pub velocity_estimator: VelocityEstimator,
}

impl Default for DragState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DragState {
    /// Creates an idle drag state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            tracking: false,
            active: false,
            started_this_frame: false,
            ended_this_frame: false,
            origin: Vec2::ZERO,
            current: Vec2::ZERO,
            prev: Vec2::ZERO,
            frame_delta: Vec2::ZERO,
            raw_delta: Vec2::ZERO,
            locked_delta: Vec2::ZERO,
            locked_frame_delta: Vec2::ZERO,
            max_distance_abs: Vec2::ZERO,
            max_distance_sqr: 0.0,
            threshold_exceeded: false,
            threshold_used: DEFAULT_DRAG_THRESHOLD,
            axis_lock: DragAxisLock::None,
            start_time: -1.0,
            drag_begin_time: -1.0,
            elapsed: 0.0,
            path_length: 0.0,
            velocity: Vec2::ZERO,
            last_flick: None,
            velocity_estimator: VelocityEstimator::new(),
        }
    }

    /// Resets all drag state back to idle.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Clears single-frame edge flags (`started_this_frame`, `ended_this_frame`)
    /// and frame deltas.
    #[inline]
    pub fn clear_frame_edges(&mut self) {
        self.started_this_frame = false;
        self.ended_this_frame = false;
        self.frame_delta = Vec2::ZERO;
        self.locked_frame_delta = Vec2::ZERO;
    }

    /// Begins tracking a press at `origin` with the supplied drag `threshold`.
    pub fn begin(&mut self, origin: Vec2, time: f64, threshold: f32) {
        let p = vec2_sanitize(origin);
        let t = if time.is_finite() { time } else { 0.0 };
        self.tracking = true;
        self.active = false;
        self.started_this_frame = false;
        self.ended_this_frame = false;
        self.origin = p;
        self.current = p;
        self.prev = p;
        self.frame_delta = Vec2::ZERO;
        self.raw_delta = Vec2::ZERO;
        self.locked_delta = Vec2::ZERO;
        self.locked_frame_delta = Vec2::ZERO;
        self.max_distance_abs = Vec2::ZERO;
        self.max_distance_sqr = 0.0;
        self.threshold_exceeded = false;
        self.threshold_used = sanitize_non_negative(threshold, DEFAULT_DRAG_THRESHOLD);
        self.axis_lock = DragAxisLock::None;
        self.start_time = t;
        self.drag_begin_time = -1.0;
        self.elapsed = 0.0;
        self.path_length = 0.0;
        self.velocity = Vec2::ZERO;
        self.last_flick = None;
        self.velocity_estimator.reset();
        self.velocity_estimator.push(p, t);
    }

    /// Advances drag tracking while the button remains pressed.
    pub fn update(&mut self, pos: Vec2, time: f64, config: &GestureConfig) {
        self.started_this_frame = false;
        self.ended_this_frame = false;
        if !self.tracking {
            return;
        }
        let p = vec2_sanitize(pos);
        let t = if time.is_finite() {
            time
        } else {
            self.start_time
        };
        let prev_locked = self.locked_delta;

        self.prev = self.current;
        self.current = p;
        self.frame_delta = self.current - self.prev;
        self.path_length += self.frame_delta.length();
        self.raw_delta = self.current - self.origin;
        self.elapsed = ((t - self.start_time).max(0.0)) as f32;

        let abs_delta = self.raw_delta.abs();
        self.max_distance_abs = self.max_distance_abs.max(abs_delta);
        let dist_sqr = self.raw_delta.length_sqr();
        if dist_sqr > self.max_distance_sqr {
            self.max_distance_sqr = dist_sqr;
        }

        self.velocity_estimator.push(p, t);
        self.velocity_estimator
            .prune(t, config.velocity_window_secs);
        self.velocity = self
            .velocity_estimator
            .estimate(t, config.velocity_window_secs, config.velocity_min_dt);

        let threshold_sqr = self.threshold_used * self.threshold_used;
        let crosses = if self.threshold_used <= 0.0 {
            true
        } else {
            self.max_distance_sqr >= threshold_sqr
        };
        if !self.threshold_exceeded && crosses {
            self.threshold_exceeded = true;
            self.active = true;
            self.started_this_frame = true;
            self.drag_begin_time = t;
        }

        if config.axis_lock_enabled && self.axis_lock == DragAxisLock::None {
            let min_dist_sqr = config.axis_lock_min_dist * config.axis_lock_min_dist;
            if self.raw_delta.length_sqr() >= min_dist_sqr {
                if abs_delta.x >= abs_delta.y * config.axis_lock_ratio {
                    self.axis_lock = DragAxisLock::Horizontal;
                } else if abs_delta.y >= abs_delta.x * config.axis_lock_ratio {
                    self.axis_lock = DragAxisLock::Vertical;
                }
            }
        }

        self.locked_delta = if self.threshold_exceeded {
            self.apply_axis_lock(self.raw_delta)
        } else {
            Vec2::ZERO
        };
        self.locked_frame_delta = self.locked_delta - prev_locked;
    }

    /// Finishes tracking on button release and returns a [`FlickEvent`] if the
    /// release satisfies speed, distance, and duration criteria.
    pub fn end(
        &mut self,
        button: MouseButton,
        pos: Vec2,
        time: f64,
        config: &GestureConfig,
    ) -> Option<FlickEvent> {
        if !self.tracking {
            self.started_this_frame = false;
            self.ended_this_frame = false;
            return None;
        }

        // Incorporate the release position before computing final velocity/flick.
        self.update(pos, time, config);

        let was_active = self.active;
        self.tracking = false;
        self.active = false;
        self.started_this_frame = false;
        self.ended_this_frame = was_active;

        let speed = self.velocity.length();
        let distance = self.raw_delta.length();
        let duration = self.elapsed;
        let flick = if was_active
            && speed >= config.flick_min_speed
            && distance >= config.flick_min_distance
            && duration <= config.flick_max_duration
        {
            classify_direction(self.velocity).map(|direction| FlickEvent {
                button,
                velocity: self.velocity,
                speed,
                direction,
                distance,
                duration,
                start_pos: self.origin,
                end_pos: self.current,
            })
        } else {
            None
        };
        self.last_flick = flick;
        flick
    }

    /// Re-anchors the drag origin to the current pointer position, clearing
    /// accumulated deltas and max-distance trackers (matches Dear ImGui's
    /// `ResetMouseDragDelta`).
    pub fn reset_delta(&mut self) {
        self.origin = self.current;
        self.raw_delta = Vec2::ZERO;
        self.locked_delta = Vec2::ZERO;
        self.locked_frame_delta = Vec2::ZERO;
        self.max_distance_abs = Vec2::ZERO;
        self.max_distance_sqr = 0.0;
        self.threshold_exceeded = false;
        self.active = false;
        self.started_this_frame = false;
        self.axis_lock = DragAxisLock::None;
        self.path_length = 0.0;
    }

    #[inline]
    fn apply_axis_lock(&self, raw: Vec2) -> Vec2 {
        match self.axis_lock {
            DragAxisLock::None => raw,
            DragAxisLock::Horizontal => Vec2::new(raw.x, 0.0),
            DragAxisLock::Vertical => Vec2::new(0.0, raw.y),
        }
    }

    /// Returns `true` if a drag is currently active past its threshold.
    #[inline]
    pub const fn is_dragging(&self) -> bool {
        self.active
    }

    /// Returns `true` if the button is held and max displacement has reached
    /// `threshold` (if `threshold <= 0.0`, returns `true` whenever held).
    #[inline]
    pub fn is_dragging_with_threshold(&self, threshold: f32) -> bool {
        if !self.tracking {
            return false;
        }
        if threshold <= 0.0 {
            return true;
        }
        self.max_distance_sqr >= threshold * threshold
    }

    /// Resolves `lock_threshold`: negative values select `default_threshold`
    /// (matching Dear ImGui's `lock_threshold = -1.0f` convention).
    #[inline]
    pub fn effective_threshold(lock_threshold: f32, default_threshold: f32) -> f32 {
        if lock_threshold < 0.0 {
            sanitize_non_negative(default_threshold, DEFAULT_DRAG_THRESHOLD)
        } else {
            sanitize_non_negative(lock_threshold, 0.0)
        }
    }

    /// Returns the threshold-locked drag delta (`Vec2::ZERO` before crossing
    /// threshold).
    #[inline]
    pub const fn drag_delta(&self) -> Vec2 {
        self.locked_delta
    }

    /// Returns the drag delta gated against a caller-supplied `lock_threshold`
    /// (negative selects `default_threshold`). Matches `ImGui::GetMouseDragDelta`.
    pub fn drag_delta_with_threshold(&self, lock_threshold: f32, default_threshold: f32) -> Vec2 {
        let thr = Self::effective_threshold(lock_threshold, default_threshold);
        let allowed = self.tracking || self.ended_this_frame;
        if !allowed {
            return Vec2::ZERO;
        }
        if thr <= 0.0 || self.max_distance_sqr >= thr * thr {
            self.apply_axis_lock(self.raw_delta)
        } else {
            Vec2::ZERO
        }
    }

    /// Returns the unfiltered `current - origin` delta.
    #[inline]
    pub const fn raw_drag_delta(&self) -> Vec2 {
        self.raw_delta
    }

    /// Returns the maximum Euclidean distance reached from [`Self::origin`].
    #[inline]
    pub fn max_distance(&self) -> f32 {
        self.max_distance_sqr.sqrt()
    }

    /// Returns `raw_delta.length() / path_length` clamped to `[0.0, 1.0]`.
    /// Returns `1.0` when no distance has been traveled.
    pub fn straightness_ratio(&self) -> f32 {
        if self.path_length <= 1.0e-6 {
            return 1.0;
        }
        (self.raw_delta.length() / self.path_length).clamp(0.0, 1.0)
    }

    /// Returns `true` if the most recent release produced a flick event.
    #[inline]
    pub const fn is_flick(&self) -> bool {
        self.last_flick.is_some()
    }
}

// ---------------------------------------------------------------------------
// ButtonGestureState
// ---------------------------------------------------------------------------

/// Per-button click, double-click, triple-click, long-press, repeat, and drag
/// state machine matching Dear ImGui's `UpdateMouseInputs` semantics.
#[derive(Copy, Clone, Debug)]
pub struct ButtonGestureState {
    /// Current frame button-down state (`ImGuiIO::MouseDown`).
    pub down: bool,
    /// Previous frame button-down state.
    pub down_prev: bool,
    /// Seconds the button has been held (`-1.0` when up, `0.0` on press frame).
    pub down_duration: f32,
    /// Previous frame's [`Self::down_duration`].
    pub down_duration_prev: f32,
    /// `true` on the frame the button transitioned up -> down.
    pub clicked: bool,
    /// Screen position recorded on the most recent press edge.
    pub clicked_pos: Vec2,
    /// Timestamp recorded on the most recent press edge (`-1.0` initially).
    pub clicked_time: f64,
    /// Consecutive click count on the press edge (`0` when not clicked this frame).
    pub clicked_count: u16,
    /// Most recent non-zero click count (`ImGuiIO::MouseClickedLastCount`).
    pub clicked_last_count: u16,
    /// `true` on the frame the button transitioned down -> up.
    pub released: bool,
    /// Timestamp of the most recent release (`-1.0` initially).
    pub released_time: f64,
    /// Screen position of the most recent release.
    pub released_pos: Vec2,
    /// Click count preserved on release when the press was not cancelled by a drag.
    pub released_click_count: u16,
    /// `true` on the press edge of a double-click (`clicked_count == 2`).
    pub double_clicked: bool,
    /// `true` on the press edge of a triple-click (`clicked_count == 3`).
    pub triple_clicked: bool,
    /// `true` only on the frame `long_press_time` is reached without dragging.
    pub long_pressed: bool,
    /// Guard preventing repeated long-press emission during the same hold.
    pub long_press_fired: bool,
    /// `true` if the current or just-released press exceeded its drag threshold.
    pub click_cancelled_by_drag: bool,
    /// Device source associated with the most recent press.
    pub last_source: PointerSource,
    /// Associated drag, velocity, and flick state machine.
    pub drag: DragState,
}

impl Default for ButtonGestureState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ButtonGestureState {
    /// Creates a freshly initialized button state matching Dear ImGui defaults.
    #[inline]
    pub const fn new() -> Self {
        Self {
            down: false,
            down_prev: false,
            down_duration: -1.0,
            down_duration_prev: -1.0,
            clicked: false,
            clicked_pos: Vec2::ZERO,
            clicked_time: -1.0,
            clicked_count: 0,
            clicked_last_count: 0,
            released: false,
            released_time: -1.0,
            released_pos: Vec2::ZERO,
            released_click_count: 0,
            double_clicked: false,
            triple_clicked: false,
            long_pressed: false,
            long_press_fired: false,
            click_cancelled_by_drag: false,
            last_source: PointerSource::Mouse,
            drag: DragState::new(),
        }
    }

    /// Resets button and drag state completely.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Clears click timing/count history while keeping current hold state intact.
    pub fn clear_click_history(&mut self) {
        self.clicked_time = -1.0;
        self.clicked_count = 0;
        self.clicked_last_count = 0;
        self.released_click_count = 0;
        self.double_clicked = false;
        self.triple_clicked = false;
    }

    /// Advances the button state machine for one frame and returns an optional
    /// [`FlickEvent`] if the button released from a qualifying flick drag.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        button: MouseButton,
        is_down: bool,
        pos: Vec2,
        time: f64,
        dt: f32,
        source: PointerSource,
        config: &GestureConfig,
    ) -> Option<FlickEvent> {
        let p = vec2_sanitize(pos);
        let t = if time.is_finite() { time } else { 0.0 };
        let dt_safe = if dt.is_finite() && dt >= 0.0 { dt } else { 0.0 };

        self.down_prev = self.down;
        self.down = is_down;
        self.down_duration_prev = self.down_duration;
        self.down_duration = if self.down {
            if self.down_duration < 0.0 {
                0.0
            } else {
                self.down_duration + dt_safe
            }
        } else {
            -1.0
        };

        self.clicked = self.down && self.down_duration_prev < 0.0;
        self.released = !self.down && self.down_duration_prev >= 0.0;
        self.double_clicked = false;
        self.triple_clicked = false;
        self.long_pressed = false;
        self.released_click_count = 0;

        let mut flick = None;

        if self.clicked {
            self.last_source = source;
            self.long_press_fired = false;
            self.click_cancelled_by_drag = false;

            let in_window = self.is_within_click_window(p, t, config);
            let next_count = if in_window {
                let inc = self.clicked_last_count.saturating_add(1);
                if config.max_click_count > 0 && inc > config.max_click_count {
                    1
                } else {
                    inc
                }
            } else {
                1
            };

            self.clicked_count = next_count;
            self.clicked_last_count = next_count;
            self.clicked_time = t;
            self.clicked_pos = p;
            self.double_clicked = next_count == 2;
            self.triple_clicked = next_count == 3;

            let threshold = config.drag_threshold_for_source(source);
            self.drag.begin(p, t, threshold);
        } else if self.down {
            self.clicked_count = 0;
            self.drag.update(p, t, config);
            if self.drag.threshold_exceeded {
                self.click_cancelled_by_drag = true;
            }
            if !self.long_press_fired
                && !self.click_cancelled_by_drag
                && self.down_duration >= config.long_press_time
            {
                self.long_pressed = true;
                self.long_press_fired = true;
            }
        } else if self.released {
            self.clicked_count = 0;
            self.released_time = t;
            self.released_pos = p;
            flick = self.drag.end(button, p, t, config);
            if self.drag.threshold_exceeded {
                self.click_cancelled_by_drag = true;
            }
            self.released_click_count = if self.click_cancelled_by_drag {
                0
            } else {
                self.clicked_last_count
            };
            self.long_press_fired = false;
        } else {
            self.clicked_count = 0;
            self.drag.clear_frame_edges();
        }

        flick
    }

    /// Checks whether a press at `(pos, time)` falls inside both the temporal
    /// and spatial click-chaining window of the previous press.
    pub fn is_within_click_window(&self, pos: Vec2, time: f64, config: &GestureConfig) -> bool {
        if self.clicked_time < 0.0 || !time.is_finite() || time < self.clicked_time {
            return false;
        }
        let elapsed = (time - self.clicked_time) as f32;
        if elapsed >= config.double_click_time {
            return false;
        }
        let max_dist = config.double_click_max_dist;
        if max_dist <= 0.0 {
            return vec2_dist_sqr(self.clicked_pos, pos) == 0.0;
        }
        vec2_dist_sqr(self.clicked_pos, pos) < max_dist * max_dist
    }

    /// Returns `true` if the button is currently held down.
    #[inline]
    pub const fn is_down(&self) -> bool {
        self.down
    }

    /// Returns `true` on the frame the button was pressed.
    #[inline]
    pub const fn is_clicked(&self) -> bool {
        self.clicked
    }

    /// Matches Dear ImGui's repeating click helper (`IsMouseClicked(btn, true)`).
    pub fn is_clicked_repeat(&self, repeat_delay: f32, repeat_rate: f32) -> bool {
        if self.clicked {
            return true;
        }
        if !self.down || self.down_duration <= 0.0 {
            return false;
        }
        calc_repeat_triggered(
            self.down_duration_prev,
            self.down_duration,
            sanitize_non_negative(repeat_delay, 0.275),
            sanitize_positive(repeat_rate, 0.05),
        )
    }

    /// Returns `true` on the press edge of a double-click.
    #[inline]
    pub const fn is_double_clicked(&self) -> bool {
        self.double_clicked
    }

    /// Returns `true` on the press edge of a triple-click.
    #[inline]
    pub const fn is_triple_clicked(&self) -> bool {
        self.triple_clicked
    }

    /// Returns the semantic [`ClickKind`] for the current press frame.
    #[inline]
    pub const fn click_kind(&self) -> ClickKind {
        ClickKind::from_count(self.clicked_count)
    }

    /// Returns `true` on the frame the button was released.
    #[inline]
    pub const fn is_released(&self) -> bool {
        self.released
    }

    /// Returns `true` on the frame the button was released without crossing its
    /// drag threshold.
    #[inline]
    pub const fn is_released_without_drag(&self) -> bool {
        self.released && !self.click_cancelled_by_drag
    }

    /// Returns `true` on the single frame long-press fired.
    #[inline]
    pub const fn is_long_pressed(&self) -> bool {
        self.long_pressed
    }

    /// Returns `true` while the button remains held after a long-press fired.
    #[inline]
    pub const fn is_long_press_held(&self) -> bool {
        self.down && self.long_press_fired && !self.click_cancelled_by_drag
    }

    /// Returns `true` if held and drag distance meets `lock_threshold`
    /// (negative selects `default_threshold`).
    #[inline]
    pub fn is_dragging(&self, lock_threshold: f32, default_threshold: f32) -> bool {
        let thr = DragState::effective_threshold(lock_threshold, default_threshold);
        self.drag.is_dragging_with_threshold(thr)
    }

    /// Returns the drag delta gated against `lock_threshold`
    /// (negative selects `default_threshold`).
    #[inline]
    pub fn drag_delta(&self, lock_threshold: f32, default_threshold: f32) -> Vec2 {
        self.drag
            .drag_delta_with_threshold(lock_threshold, default_threshold)
    }

    /// Returns `true` if the current pointer lies within `radius` pixels of the
    /// press origin.
    #[inline]
    pub fn is_pos_hovering_down_origin(&self, radius: f32) -> bool {
        if !self.down && !self.released {
            return false;
        }
        let r = sanitize_non_negative(radius, 0.0);
        vec2_dist_sqr(self.drag.origin, self.drag.current) <= r * r
    }
}

// ---------------------------------------------------------------------------
// TouchPoint & PinchZoomState
// ---------------------------------------------------------------------------

/// Active or vacant touch contact slot tracked by [`MouseGestureTracker`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct TouchPoint {
    /// Platform-assigned pointer/finger identifier.
    pub id: u64,
    /// Current contact position in screen coordinates.
    pub pos: Vec2,
    /// Previous contact position in screen coordinates.
    pub prev_pos: Vec2,
    /// Initial contact position where touch-down occurred.
    pub start_pos: Vec2,
    /// Monotonic timestamp of touch-down.
    pub start_time: f64,
    /// `true` while this slot holds an active contact.
    pub active: bool,
}

impl TouchPoint {
    /// Returns the contact movement delta since the previous update.
    #[inline]
    pub fn delta(&self) -> Vec2 {
        self.pos - self.prev_pos
    }

    /// Returns the total displacement from [`Self::start_pos`].
    #[inline]
    pub fn total_delta(&self) -> Vec2 {
        self.pos - self.start_pos
    }
}

/// Two-finger pinch-to-zoom, rotation, and midpoint panning recognizer.
///
/// Tracks finger IDs stably so swapped contact order never causes a `PI`
/// rotation flip, unwraps angles across the `-PI/+PI` branch cut, clamps span
/// against [`GestureConfig::pinch_min_span`], and cleanly re-anchors if one of
/// the two fingers is replaced by a different touch ID.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PinchZoomState {
    /// `true` while a pinch is active (2 contacts AND span change >= threshold).
    pub active: bool,
    /// `true` whenever two valid contacts are being tracked.
    pub tracking: bool,
    /// `true` on the frame pinch transitioned into active scaling.
    pub started_this_frame: bool,
    /// `true` on the frame an active pinch ended.
    pub ended_this_frame: bool,
    /// IDs of the two tracked contacts.
    pub pointer_ids: [u64; 2],
    /// Clamped Euclidean span when the pair was first acquired.
    pub initial_span: f32,
    /// Clamped Euclidean span on the previous frame.
    pub prev_span: f32,
    /// Clamped Euclidean span on the current frame.
    pub current_span: f32,
    /// Midpoint between the two fingers when acquired.
    pub initial_center: Vec2,
    /// Midpoint between the two fingers on the previous frame.
    pub prev_center: Vec2,
    /// Midpoint between the two fingers on the current frame.
    pub current_center: Vec2,
    /// Angle (radians) of vector `pos_b - pos_a` when acquired.
    pub initial_angle: f32,
    /// Angle (radians) on the previous frame.
    pub prev_angle: f32,
    /// Angle (radians) on the current frame.
    pub current_angle: f32,
    /// Cumulative scale ratio (`current_span / initial_span`, starts at `1.0`).
    pub total_scale: f32,
    /// Per-frame multiplicative scale delta (`current_span / prev_span`).
    pub scale_delta: f32,
    /// Per-frame additive span change in pixels.
    pub span_delta: f32,
    /// Total additive span change in pixels from acquisition.
    pub total_span_delta: f32,
    /// Cumulative unwrapped rotation in radians.
    pub total_rotation: f32,
    /// Per-frame angle delta wrapped into `(-PI, PI]`.
    pub rotation_delta: f32,
    /// Per-frame midpoint translation in pixels.
    pub pan_delta: Vec2,
    /// Cumulative midpoint translation in pixels.
    pub total_pan_delta: Vec2,
    /// Instantaneous span rate of change (px/s).
    pub span_velocity: f32,
    /// Instantaneous scale velocity (ratio/s relative to `1.0`).
    pub scale_velocity: f32,
    /// Last update timestamp in seconds.
    pub last_time: f64,
}

impl Default for PinchZoomState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PinchZoomState {
    /// Creates an idle pinch-zoom state with neutral `1.0` scale.
    #[inline]
    pub const fn new() -> Self {
        Self {
            active: false,
            tracking: false,
            started_this_frame: false,
            ended_this_frame: false,
            pointer_ids: [0, 0],
            initial_span: 0.0,
            prev_span: 0.0,
            current_span: 0.0,
            initial_center: Vec2::ZERO,
            prev_center: Vec2::ZERO,
            current_center: Vec2::ZERO,
            initial_angle: 0.0,
            prev_angle: 0.0,
            current_angle: 0.0,
            total_scale: 1.0,
            scale_delta: 1.0,
            span_delta: 0.0,
            total_span_delta: 0.0,
            total_rotation: 0.0,
            rotation_delta: 0.0,
            pan_delta: Vec2::ZERO,
            total_pan_delta: Vec2::ZERO,
            span_velocity: 0.0,
            scale_velocity: 0.0,
            last_time: -1.0,
        }
    }

    /// Resets all pinch tracking state to idle.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Updates pinch state directly from two known contact IDs and positions.
    ///
    /// Automatically reorders `(b, a)` to match the previously stored
    /// [`Self::pointer_ids`] so rotation remains continuous.
    pub fn update_pair(
        &mut self,
        id_a: u64,
        pos_a: Vec2,
        id_b: u64,
        pos_b: Vec2,
        time: f64,
        config: &GestureConfig,
    ) {
        self.started_this_frame = false;
        self.ended_this_frame = false;

        if !vec2_is_finite(pos_a) || !vec2_is_finite(pos_b) || !time.is_finite() {
            return;
        }

        let min_span = sanitize_positive(config.pinch_min_span, DEFAULT_PINCH_MIN_SPAN);
        let threshold = sanitize_non_negative(config.pinch_threshold, DEFAULT_PINCH_THRESHOLD);

        let same_order = self.tracking && self.pointer_ids == [id_a, id_b];
        let swapped = self.tracking && self.pointer_ids == [id_b, id_a];

        let (pa, pb, ids) = if swapped {
            (pos_b, pos_a, [id_b, id_a])
        } else {
            (pos_a, pos_b, [id_a, id_b])
        };

        let diff = pb - pa;
        let raw_span = diff.length();
        let span = raw_span.max(min_span);
        let center = (pa + pb) * 0.5;
        let angle = if raw_span > 1.0e-5 {
            diff.y.atan2(diff.x)
        } else if same_order || swapped {
            self.current_angle
        } else {
            0.0
        };

        if !(same_order || swapped) {
            // Fresh pair (or one finger changed IDs): emit ended if we were active.
            let was_active = self.active;
            self.tracking = true;
            self.active = false;
            self.ended_this_frame = was_active;
            self.pointer_ids = ids;
            self.initial_span = span;
            self.prev_span = span;
            self.current_span = span;
            self.initial_center = center;
            self.prev_center = center;
            self.current_center = center;
            self.initial_angle = angle;
            self.prev_angle = angle;
            self.current_angle = angle;
            self.total_scale = 1.0;
            self.scale_delta = 1.0;
            self.span_delta = 0.0;
            self.total_span_delta = 0.0;
            self.total_rotation = 0.0;
            self.rotation_delta = 0.0;
            self.pan_delta = Vec2::ZERO;
            self.total_pan_delta = Vec2::ZERO;
            self.span_velocity = 0.0;
            self.scale_velocity = 0.0;
            self.last_time = time;
            return;
        }

        let dt = (time - self.last_time).max(0.0);
        self.prev_span = self.current_span;
        self.current_span = span;
        self.prev_center = self.current_center;
        self.current_center = center;
        self.prev_angle = self.current_angle;
        self.current_angle = angle;
        self.last_time = time;

        self.span_delta = self.current_span - self.prev_span;
        self.total_span_delta = self.current_span - self.initial_span;
        self.scale_delta = if self.prev_span > 0.0 {
            self.current_span / self.prev_span
        } else {
            1.0
        };
        self.total_scale = if self.initial_span > 0.0 {
            self.current_span / self.initial_span
        } else {
            1.0
        };
        self.rotation_delta = normalize_angle_delta(self.current_angle - self.prev_angle);
        self.total_rotation += self.rotation_delta;
        self.pan_delta = self.current_center - self.prev_center;
        self.total_pan_delta = self.current_center - self.initial_center;

        let min_dt = sanitize_positive(config.velocity_min_dt, DEFAULT_VELOCITY_MIN_DT) as f64;
        if dt >= min_dt {
            let dt_f32 = dt as f32;
            self.span_velocity = self.span_delta / dt_f32;
            self.scale_velocity = (self.scale_delta - 1.0) / dt_f32;
        } else {
            self.span_velocity = 0.0;
            self.scale_velocity = 0.0;
        }

        if !self.active && self.total_span_delta.abs() >= threshold {
            self.active = true;
            self.started_this_frame = true;
        }
    }

    /// Scans a slice of [`TouchPoint`] slots and updates pinch state from the
    /// first two active contacts, or ends pinch cleanly if fewer than two are
    /// active.
    pub fn update_from_touches(&mut self, touches: &[TouchPoint], time: f64, config: &GestureConfig) {
        let mut first: Option<&TouchPoint> = None;
        let mut second: Option<&TouchPoint> = None;
        for tp in touches {
            if !tp.active {
                continue;
            }
            if first.is_none() {
                first = Some(tp);
            } else {
                second = Some(tp);
                break;
            }
        }
        if let (Some(a), Some(b)) = (first, second) {
            self.update_pair(a.id, a.pos, b.id, b.pos, time, config);
        } else {
            self.end_pinch();
        }
    }

    /// Terminates any active or tracking pinch gesture and resets per-frame
    /// deltas to neutral values.
    pub fn end_pinch(&mut self) {
        let was_active = self.active;
        self.started_this_frame = false;
        self.ended_this_frame = was_active;
        self.tracking = false;
        self.active = false;
        self.pointer_ids = [0, 0];
        self.scale_delta = 1.0;
        self.span_delta = 0.0;
        self.rotation_delta = 0.0;
        self.pan_delta = Vec2::ZERO;
        self.span_velocity = 0.0;
        self.scale_velocity = 0.0;
        self.last_time = -1.0;
    }

    /// Applies [`Self::scale_delta`] to `current_zoom`, clamped to
    /// `[min_zoom, max_zoom]`. Returns `current_zoom` unchanged when inactive.
    #[inline]
    pub fn apply_to_zoom(&self, current_zoom: f32, min_zoom: f32, max_zoom: f32) -> f32 {
        if !self.active || !current_zoom.is_finite() {
            return current_zoom;
        }
        let lo = min_zoom.min(max_zoom);
        let hi = min_zoom.max(max_zoom);
        (current_zoom * self.scale_delta).clamp(lo, hi)
    }

    /// Computes a new viewport pan offset that keeps the world point under
    /// [`Self::current_center`] visually stationary when zooming from
    /// `current_zoom` to `new_zoom` (including any simultaneous pan delta).
    #[inline]
    pub fn zoom_anchor_offset(
        &self,
        current_offset: Vec2,
        current_zoom: f32,
        new_zoom: f32,
    ) -> Vec2 {
        if !current_zoom.is_finite() || current_zoom <= 0.0 || !new_zoom.is_finite() {
            return current_offset;
        }
        let ratio = new_zoom / current_zoom;
        let panned = current_offset + self.pan_delta;
        self.current_center - (self.current_center - panned) * ratio
    }

    /// Returns `true` when actively spreading fingers apart (`scale_delta > 1`).
    #[inline]
    pub const fn is_zooming_in(&self) -> bool {
        self.active && self.scale_delta > 1.0
    }

    /// Returns `true` when actively pinching fingers together (`scale_delta < 1`).
    #[inline]
    pub const fn is_zooming_out(&self) -> bool {
        self.active && self.scale_delta < 1.0
    }

    /// Returns `true` if pinch scaling is currently active.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.active
    }
}

// ---------------------------------------------------------------------------
// MouseGestureTracker
// ---------------------------------------------------------------------------

/// Multi-button mouse and multi-touch gesture recognizer combining Dear ImGui's
/// click/double/triple-click state machine with drag thresholds, locked deltas,
/// axis locking, velocity estimation, flick detection, right/middle drag
/// panning with inertia, and two-finger pinch-to-zoom.
#[derive(Copy, Clone, Debug)]
pub struct MouseGestureTracker {
    config: GestureConfig,
    buttons: [ButtonGestureState; MOUSE_BUTTON_COUNT],
    mouse_pos: Vec2,
    mouse_pos_prev: Vec2,
    mouse_delta: Vec2,
    mouse_source: PointerSource,
    time: f64,
    dt: f32,
    frame_count: u64,
    active_pan_button: Option<MouseButton>,
    pan_inertia_velocity: Vec2,
    touches: [TouchPoint; MAX_TOUCH_POINTS],
    touch_count: usize,
    pinch: PinchZoomState,
    last_events: GestureFrameEvents,
}

impl Default for MouseGestureTracker {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MouseGestureTracker {
    /// Creates a new tracker initialized with default Dear ImGui thresholds.
    #[inline]
    pub fn new() -> Self {
        Self::with_config(GestureConfig::default())
    }

    /// Creates a new tracker using a sanitized copy of `config`.
    pub fn with_config(config: GestureConfig) -> Self {
        Self {
            config: config.sanitized(),
            buttons: [ButtonGestureState::new(); MOUSE_BUTTON_COUNT],
            mouse_pos: MOUSE_POS_INVALID,
            mouse_pos_prev: MOUSE_POS_INVALID,
            mouse_delta: Vec2::ZERO,
            mouse_source: PointerSource::Mouse,
            time: 0.0,
            dt: 0.0,
            frame_count: 0,
            active_pan_button: None,
            pan_inertia_velocity: Vec2::ZERO,
            touches: [TouchPoint::default(); MAX_TOUCH_POINTS],
            touch_count: 0,
            pinch: PinchZoomState::new(),
            last_events: GestureFrameEvents::new(),
        }
    }

    /// Resets all button, drag, touch, pinch, clock, and inertia state while
    /// preserving the current [`GestureConfig`].
    pub fn reset(&mut self) {
        let cfg = self.config;
        *self = Self::with_config(cfg);
    }

    /// Replaces the active configuration (automatically sanitized).
    #[inline]
    pub fn set_config(&mut self, config: GestureConfig) {
        self.config = config.sanitized();
    }

    /// Returns the active [`GestureConfig`].
    #[inline]
    pub const fn config(&self) -> &GestureConfig {
        &self.config
    }

    /// Advances the internal clock by `dt` seconds and updates all mouse button
    /// states, panning state, and pinch summary using [`PointerSource::Mouse`].
    pub fn update(
        &mut self,
        pos: Vec2,
        buttons_down: [bool; MOUSE_BUTTON_COUNT],
        dt: f32,
    ) -> GestureFrameEvents {
        let dt_safe = if dt.is_finite() && dt >= 0.0 { dt } else { 0.0 };
        let next_time = self.time + dt_safe as f64;
        self.update_with_time(pos, buttons_down, next_time, PointerSource::Mouse)
    }

    /// Updates all mouse button states, panning state, and pinch summary at an
    /// explicit monotonic timestamp `time` (seconds).
    pub fn update_with_time(
        &mut self,
        pos: Vec2,
        buttons_down: [bool; MOUSE_BUTTON_COUNT],
        time: f64,
        source: PointerSource,
    ) -> GestureFrameEvents {
        let t = if time.is_finite() { time } else { self.time };
        let dt = if self.frame_count == 0 {
            0.0
        } else if t >= self.time {
            (t - self.time) as f32
        } else {
            0.0
        };
        self.time = t;
        self.dt = dt;
        self.frame_count = self.frame_count.saturating_add(1);
        self.mouse_source = source;

        self.mouse_pos_prev = self.mouse_pos;
        if is_valid_mouse_pos(pos) {
            self.mouse_pos = pos;
            if is_valid_mouse_pos(self.mouse_pos_prev) {
                self.mouse_delta = self.mouse_pos - self.mouse_pos_prev;
            } else {
                self.mouse_delta = Vec2::ZERO;
            }
        } else {
            self.mouse_delta = Vec2::ZERO;
        }

        let effective_pos = if is_valid_mouse_pos(self.mouse_pos) {
            self.mouse_pos
        } else {
            Vec2::ZERO
        };

        let mut events = GestureFrameEvents::new();

        for idx in 0..MOUSE_BUTTON_COUNT {
            let Some(btn) = MouseButton::from_index(idx) else {
                continue;
            };
            let flick = self.buttons[idx].update(
                btn,
                buttons_down[idx],
                effective_pos,
                t,
                dt,
                source,
                &self.config,
            );
            let b = &self.buttons[idx];
            events.clicked_count[idx] = b.clicked_count;
            events.double_clicked[idx] = b.double_clicked;
            events.triple_clicked[idx] = b.triple_clicked;
            events.released[idx] = b.released;
            events.long_pressed[idx] = b.long_pressed;
            events.drag_started[idx] = b.drag.started_this_frame;
            events.drag_ended[idx] = b.drag.ended_this_frame;
            events.flicks[idx] = flick;
        }

        // Right / middle button panning state machine.
        events.pan = self.update_pan_state(effective_pos);

        // Include current pinch state in frame summary.
        events.pinch_started = self.pinch.started_this_frame;
        events.pinch_ended = self.pinch.ended_this_frame;
        events.pinch_active = self.pinch.active;
        events.pinch_scale_delta = if self.pinch.active {
            self.pinch.scale_delta
        } else {
            1.0
        };
        events.pinch_rotation_delta = if self.pinch.active {
            self.pinch.rotation_delta
        } else {
            0.0
        };
        events.pinch_pan_delta = if self.pinch.active {
            self.pinch.pan_delta
        } else {
            Vec2::ZERO
        };

        self.last_events = events;
        events
    }

    fn update_pan_state(&mut self, effective_pos: Vec2) -> Option<PanEvent> {
        // Check if current active pan button just ended or is still held.
        if let Some(pan_btn) = self.active_pan_button {
            let b = &self.buttons[pan_btn.index()];
            if !self.config.is_pan_button(pan_btn) {
                self.active_pan_button = None;
            } else if b.released {
                let was_active = b.drag.ended_this_frame;
                let event = if was_active {
                    self.pan_inertia_velocity = b.drag.velocity;
                    Some(PanEvent {
                        button: pan_btn,
                        active: false,
                        started: false,
                        ended: true,
                        delta: b.drag.locked_frame_delta,
                        total_delta: b.drag.locked_delta,
                        origin: b.drag.origin,
                        position: effective_pos,
                        velocity: b.drag.velocity,
                    })
                } else {
                    None
                };
                self.active_pan_button = None;
                return event;
            } else if b.down {
                if b.drag.active {
                    // Cancel leftover inertia as soon as the user actively drags.
                    self.pan_inertia_velocity = Vec2::ZERO;
                    return Some(PanEvent {
                        button: pan_btn,
                        active: true,
                        started: b.drag.started_this_frame,
                        ended: false,
                        delta: b.drag.locked_frame_delta,
                        total_delta: b.drag.locked_delta,
                        origin: b.drag.origin,
                        position: effective_pos,
                        velocity: b.drag.velocity,
                    });
                }
                return None;
            } else {
                self.active_pan_button = None;
            }
        }

        // Acquire a new panning button (Middle takes precedence over Right when both pressed).
        let candidates = [MouseButton::Middle, MouseButton::Right];
        for btn in candidates {
            if !self.config.is_pan_button(btn) {
                continue;
            }
            let b = &self.buttons[btn.index()];
            if b.down {
                self.active_pan_button = Some(btn);
                if b.drag.active {
                    self.pan_inertia_velocity = Vec2::ZERO;
                    return Some(PanEvent {
                        button: btn,
                        active: true,
                        started: b.drag.started_this_frame,
                        ended: false,
                        delta: b.drag.locked_frame_delta,
                        total_delta: b.drag.locked_delta,
                        origin: b.drag.origin,
                        position: effective_pos,
                        velocity: b.drag.velocity,
                    });
                }
                break;
            }
        }
        None
    }

    // -----------------------------------------------------------------------
    // Touch & Pinch-to-Zoom API
    // -----------------------------------------------------------------------

    /// Registers a new touch contact. Returns `false` if the contact table is
    /// full or `pos` is non-finite. If `id` is already active, updates its
    /// position in place.
    pub fn on_touch_down(&mut self, id: u64, pos: Vec2, time: f64) -> bool {
        if !vec2_is_finite(pos) || !time.is_finite() {
            return false;
        }
        if let Some(slot) = self.touches.iter_mut().find(|tp| tp.active && tp.id == id) {
            slot.prev_pos = slot.pos;
            slot.pos = pos;
            self.update_pinch(time);
            return true;
        }
        if let Some(slot) = self.touches.iter_mut().find(|tp| !tp.active) {
            *slot = TouchPoint {
                id,
                pos,
                prev_pos: pos,
                start_pos: pos,
                start_time: time,
                active: true,
            };
            self.touch_count += 1;
            self.update_pinch(time);
            return true;
        }
        false
    }

    /// Updates an active touch contact position. Returns `false` if `id` is not
    /// currently active or `pos` is non-finite.
    pub fn on_touch_move(&mut self, id: u64, pos: Vec2, time: f64) -> bool {
        if !vec2_is_finite(pos) || !time.is_finite() {
            return false;
        }
        let Some(slot) = self.touches.iter_mut().find(|tp| tp.active && tp.id == id) else {
            return false;
        };
        slot.prev_pos = slot.pos;
        slot.pos = pos;
        self.update_pinch(time);
        true
    }

    /// Releases an active touch contact. Returns `true` if the contact existed.
    pub fn on_touch_up(&mut self, id: u64, pos: Vec2, time: f64) -> bool {
        let Some(slot) = self.touches.iter_mut().find(|tp| tp.active && tp.id == id) else {
            return false;
        };
        if vec2_is_finite(pos) {
            slot.prev_pos = slot.pos;
            slot.pos = pos;
        }
        slot.active = false;
        self.touch_count = self.touch_count.saturating_sub(1);
        self.update_pinch(if time.is_finite() { time } else { self.time });
        true
    }

    /// Cancels an active touch contact without emitting a synthetic release move.
    pub fn on_touch_cancel(&mut self, id: u64) -> bool {
        let Some(slot) = self.touches.iter_mut().find(|tp| tp.active && tp.id == id) else {
            return false;
        };
        slot.active = false;
        self.touch_count = self.touch_count.saturating_sub(1);
        self.update_pinch(self.time);
        true
    }

    /// Clears all active touch contacts and ends any active pinch gesture.
    pub fn clear_touches(&mut self) {
        self.touches = [TouchPoint::default(); MAX_TOUCH_POINTS];
        self.touch_count = 0;
        self.pinch.end_pinch();
    }

    /// Re-evaluates [`PinchZoomState`] from currently active touch contacts.
    pub fn update_pinch(&mut self, time: f64) -> &PinchZoomState {
        self.pinch.update_from_touches(&self.touches, time, &self.config);
        &self.pinch
    }

    /// Returns the number of active touch contacts.
    #[inline]
    pub const fn active_touch_count(&self) -> usize {
        self.touch_count
    }

    /// Looks up an active touch contact by platform ID.
    #[inline]
    pub fn touch_by_id(&self, id: u64) -> Option<&TouchPoint> {
        self.touches.iter().find(|tp| tp.active && tp.id == id)
    }

    /// Returns the current [`PinchZoomState`].
    #[inline]
    pub const fn pinch(&self) -> &PinchZoomState {
        &self.pinch
    }

    // -----------------------------------------------------------------------
    // Panning Inertia
    // -----------------------------------------------------------------------

    /// Advances post-pan momentum using exponential damping and returns the
    /// displacement delta to apply for this `dt` step.
    pub fn step_pan_inertia(&mut self, dt: f32) -> Vec2 {
        if !dt.is_finite() || dt <= 0.0 || self.active_pan_button.is_some() {
            return Vec2::ZERO;
        }
        let speed_sq = self.pan_inertia_velocity.length_sqr();
        if speed_sq <= 1.0 {
            self.pan_inertia_velocity = Vec2::ZERO;
            return Vec2::ZERO;
        }
        let displacement = self.pan_inertia_velocity * dt;
        let decay = (-self.config.pan_inertia_friction * dt).exp();
        self.pan_inertia_velocity *= decay;
        if self.pan_inertia_velocity.length_sqr() <= 1.0 {
            self.pan_inertia_velocity = Vec2::ZERO;
        }
        displacement
    }

    /// Immediately stops any ongoing panning inertia momentum.
    #[inline]
    pub fn stop_pan_inertia(&mut self) {
        self.pan_inertia_velocity = Vec2::ZERO;
    }

    /// Returns the current panning inertia velocity (px/s).
    #[inline]
    pub const fn pan_inertia_velocity(&self) -> Vec2 {
        self.pan_inertia_velocity
    }

    // -----------------------------------------------------------------------
    // Button, Drag & Query Helpers (Dear ImGui–style API)
    // -----------------------------------------------------------------------

    /// Returns the full [`ButtonGestureState`] for `button`.
    #[inline]
    pub const fn button(&self, button: MouseButton) -> &ButtonGestureState {
        &self.buttons[button.index()]
    }

    /// Returns `true` if `button` is currently held down.
    #[inline]
    pub const fn is_down(&self, button: MouseButton) -> bool {
        self.buttons[button.index()].down
    }

    /// Returns `true` on the press edge of `button`.
    #[inline]
    pub const fn is_clicked(&self, button: MouseButton) -> bool {
        self.buttons[button.index()].clicked
    }

    /// Matches `ImGui::IsMouseClicked(button, repeat)`.
    #[inline]
    pub fn is_clicked_repeat(
        &self,
        button: MouseButton,
        repeat_delay: f32,
        repeat_rate: f32,
    ) -> bool {
        self.buttons[button.index()].is_clicked_repeat(repeat_delay, repeat_rate)
    }

    /// Returns `true` on the press edge of a double-click.
    #[inline]
    pub const fn is_double_clicked(&self, button: MouseButton) -> bool {
        self.buttons[button.index()].double_clicked
    }

    /// Returns `true` on the press edge of a triple-click.
    #[inline]
    pub const fn is_triple_clicked(&self, button: MouseButton) -> bool {
        self.buttons[button.index()].triple_clicked
    }

    /// Returns the press-edge click count (`0` if not clicked this frame).
    #[inline]
    pub const fn click_count(&self, button: MouseButton) -> u16 {
        self.buttons[button.index()].clicked_count
    }

    /// Returns the semantic [`ClickKind`] on the current press edge.
    #[inline]
    pub const fn click_kind(&self, button: MouseButton) -> ClickKind {
        self.buttons[button.index()].click_kind()
    }

    /// Returns `true` on the frame `button` was released.
    #[inline]
    pub const fn is_released(&self, button: MouseButton) -> bool {
        self.buttons[button.index()].released
    }

    /// Returns `true` when `button` released without crossing its drag threshold.
    #[inline]
    pub const fn is_released_without_drag(&self, button: MouseButton) -> bool {
        self.buttons[button.index()].is_released_without_drag()
    }

    /// Returns `true` on the frame `button` crossed `long_press_time`.
    #[inline]
    pub const fn is_long_pressed(&self, button: MouseButton) -> bool {
        self.buttons[button.index()].long_pressed
    }

    /// Returns the default drag threshold for the given [`PointerSource`].
    #[inline]
    pub const fn sync_drag_threshold_for_source(&self, source: PointerSource) -> f32 {
        self.config.drag_threshold_for_source(source)
    }

    /// Matches `ImGui::IsMouseDragging(button, lock_threshold)`.
    /// Pass `lock_threshold < 0.0` to use the active source's default threshold.
    #[inline]
    pub fn is_dragging(&self, button: MouseButton, lock_threshold: f32) -> bool {
        let default_thr = self
            .config
            .drag_threshold_for_source(self.buttons[button.index()].last_source);
        self.buttons[button.index()].is_dragging(lock_threshold, default_thr)
    }

    /// Matches `ImGui::GetMouseDragDelta(button, lock_threshold)`.
    /// Pass `lock_threshold < 0.0` to use the active source's default threshold.
    #[inline]
    pub fn drag_delta(&self, button: MouseButton, lock_threshold: f32) -> Vec2 {
        let default_thr = self
            .config
            .drag_threshold_for_source(self.buttons[button.index()].last_source);
        self.buttons[button.index()].drag_delta(lock_threshold, default_thr)
    }

    /// Returns the raw, unlocked drag delta (`current - origin`) for `button`.
    #[inline]
    pub const fn raw_drag_delta(&self, button: MouseButton) -> Vec2 {
        self.buttons[button.index()].drag.raw_delta
    }

    /// Matches `ImGui::ResetMouseDragDelta(button)`.
    #[inline]
    pub fn reset_drag_delta(&mut self, button: MouseButton) {
        self.buttons[button.index()].drag.reset_delta();
    }

    /// Returns the estimated drag velocity (px/s) for `button`.
    #[inline]
    pub const fn drag_velocity(&self, button: MouseButton) -> Vec2 {
        self.buttons[button.index()].drag.velocity
    }

    /// Returns the most recent flick emitted by `button`, if any.
    #[inline]
    pub const fn last_flick(&self, button: MouseButton) -> Option<FlickEvent> {
        self.buttons[button.index()].drag.last_flick
    }

    /// Returns the squared max drag distance recorded for `button`.
    #[inline]
    pub const fn mouse_clicked_max_dist_sqr(&self, button: MouseButton) -> f32 {
        self.buttons[button.index()].drag.max_distance_sqr
    }

    /// Returns `true` when right- or middle-button panning is actively dragging.
    #[inline]
    pub fn is_panning(&self) -> bool {
        self.active_pan_button
            .is_some_and(|btn| self.buttons[btn.index()].drag.active)
    }

    /// Returns the button currently driving panning, if any.
    #[inline]
    pub const fn active_pan_button(&self) -> Option<MouseButton> {
        self.active_pan_button
    }

    /// Returns the current frame's pan delta (`Vec2::ZERO` if not panning).
    #[inline]
    pub fn pan_delta(&self) -> Vec2 {
        match self.active_pan_button {
            Some(btn) if self.buttons[btn.index()].drag.active => {
                self.buttons[btn.index()].drag.locked_frame_delta
            }
            _ => Vec2::ZERO,
        }
    }

    /// Returns the current mouse position (`MOUSE_POS_INVALID` before first valid update).
    #[inline]
    pub const fn mouse_pos(&self) -> Vec2 {
        self.mouse_pos
    }

    /// Returns the frame-to-frame mouse displacement.
    #[inline]
    pub const fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }

    /// Returns the last [`GestureFrameEvents`] emitted by [`Self::update`].
    #[inline]
    pub const fn last_events(&self) -> &GestureFrameEvents {
        &self.last_events
    }

    /// Returns `true` if any mouse button is currently held down.
    pub fn is_any_mouse_down(&self) -> bool {
        self.buttons.iter().any(|b| b.down)
    }

    /// Returns `true` if any mouse button is currently dragging past threshold.
    pub fn is_any_dragging(&self) -> bool {
        self.buttons.iter().any(|b| b.drag.active)
    }

    /// Returns the current internal monotonic timestamp in seconds.
    #[inline]
    pub const fn elapsed_time(&self) -> f64 {
        self.time
    }

    /// Returns the delta time (seconds) computed during the most recent update.
    #[inline]
    pub const fn last_dt(&self) -> f32 {
        self.dt
    }

    /// Returns the [`PointerSource`] passed to the most recent update.
    #[inline]
    pub const fn mouse_source(&self) -> PointerSource {
        self.mouse_source
    }

    /// Returns the total number of [`Self::update`] calls processed.
    #[inline]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Clears click history for a single mouse button.
    #[inline]
    pub fn clear_click_history(&mut self, button: MouseButton) {
        self.buttons[button.index()].clear_click_history();
    }

    /// Clears click history for all mouse buttons.
    pub fn clear_all_click_history(&mut self) {
        for b in &mut self.buttons {
            b.clear_click_history();
        }
    }
}

// ---------------------------------------------------------------------------
// Exhaustive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1.0e-3;

    fn assert_approx(a: f32, b: f32, tol: f32) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} to be within {tol} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    fn assert_vec_approx(a: Vec2, b: Vec2, tol: f32) {
        assert!(
            (a.x - b.x).abs() <= tol && (a.y - b.y).abs() <= tol,
            "expected ({}, {}) to be within {tol} of ({}, {})",
            a.x,
            a.y,
            b.x,
            b.y
        );
    }

    fn buttons_only(btn: MouseButton) -> [bool; MOUSE_BUTTON_COUNT] {
        let mut arr = [false; MOUSE_BUTTON_COUNT];
        arr[btn.index()] = true;
        arr
    }

    fn buttons_none() -> [bool; MOUSE_BUTTON_COUNT] {
        [false; MOUSE_BUTTON_COUNT]
    }

    // -----------------------------------------------------------------------
    // Helper & Config Tests
    // -----------------------------------------------------------------------

    #[test]
    fn normalize_angle_delta_wraps_correctly() {
        assert_approx(normalize_angle_delta(0.0), 0.0, EPS);
        assert_approx(normalize_angle_delta(PI), PI, EPS);
        assert_approx(normalize_angle_delta(-PI), PI, EPS);
        assert_approx(normalize_angle_delta(3.0 * PI * 0.5), -PI * 0.5, EPS);
        assert_approx(normalize_angle_delta(-3.0 * PI * 0.5), PI * 0.5, EPS);
        assert_approx(normalize_angle_delta(10.0 * PI + 0.25), 0.25, 1.0e-2);
        assert_approx(normalize_angle_delta(f32::NAN), 0.0, EPS);
        assert_approx(normalize_angle_delta(f32::INFINITY), 0.0, EPS);
    }

    #[test]
    fn config_sanitizes_invalid_values() {
        let bad = GestureConfig {
            double_click_time: -1.0,
            double_click_max_dist: f32::NAN,
            drag_threshold: -5.0,
            touch_drag_threshold: f32::INFINITY,
            long_press_time: 0.0,
            velocity_window_secs: -0.2,
            velocity_min_dt: 0.0,
            flick_min_speed: -10.0,
            flick_max_duration: -1.0,
            flick_min_distance: f32::NAN,
            axis_lock_ratio: 0.5,
            axis_lock_min_dist: -2.0,
            pinch_min_span: 0.0,
            pinch_threshold: -3.0,
            pan_inertia_friction: -4.0,
            ..GestureConfig::default()
        };
        let clean = bad.sanitized();
        assert_approx(clean.double_click_time, DEFAULT_DOUBLE_CLICK_TIME, EPS);
        assert_approx(
            clean.double_click_max_dist,
            DEFAULT_DOUBLE_CLICK_MAX_DIST,
            EPS,
        );
        assert_approx(clean.drag_threshold, DEFAULT_DRAG_THRESHOLD, EPS);
        assert_approx(
            clean.touch_drag_threshold,
            DEFAULT_DRAG_THRESHOLD_TOUCH,
            EPS,
        );
        assert_approx(clean.long_press_time, DEFAULT_LONG_PRESS_TIME, EPS);
        assert_approx(
            clean.velocity_window_secs,
            DEFAULT_VELOCITY_WINDOW_SECS,
            EPS,
        );
        assert_approx(clean.velocity_min_dt, DEFAULT_VELOCITY_MIN_DT, 1.0e-6);
        assert_approx(clean.flick_min_speed, DEFAULT_FLICK_MIN_SPEED, EPS);
        assert_approx(clean.flick_max_duration, DEFAULT_FLICK_MAX_DURATION, EPS);
        assert_approx(clean.flick_min_distance, DEFAULT_FLICK_MIN_DISTANCE, EPS);
        assert_approx(clean.axis_lock_ratio, 1.0, EPS);
        assert_approx(clean.axis_lock_min_dist, DEFAULT_AXIS_LOCK_MIN_DIST, EPS);
        assert_approx(clean.pinch_min_span, DEFAULT_PINCH_MIN_SPAN, EPS);
        assert_approx(clean.pinch_threshold, DEFAULT_PINCH_THRESHOLD, EPS);
        assert_approx(
            clean.pan_inertia_friction,
            DEFAULT_PAN_INERTIA_FRICTION,
            EPS,
        );
    }

    #[test]
    fn click_kind_and_flick_direction_helpers() {
        assert_eq!(ClickKind::from_count(0), ClickKind::None);
        assert_eq!(ClickKind::from_count(1), ClickKind::Single);
        assert_eq!(ClickKind::from_count(2), ClickKind::Double);
        assert_eq!(ClickKind::from_count(3), ClickKind::Triple);
        assert_eq!(ClickKind::from_count(4), ClickKind::Multi(4));
        assert_eq!(ClickKind::Multi(7).count(), 7);

        assert!(FlickDirection::Left.is_horizontal());
        assert!(FlickDirection::Right.is_horizontal());
        assert!(!FlickDirection::Up.is_horizontal());
        assert!(FlickDirection::Up.is_vertical());
        assert!(FlickDirection::Down.is_vertical());
        assert_eq!(FlickDirection::Right.unit_vec(), Vec2::new(1.0, 0.0));
        assert_eq!(FlickDirection::Down.unit_vec(), Vec2::new(0.0, 1.0));
        assert_eq!(FlickDirection::Left.unit_vec(), Vec2::new(-1.0, 0.0));
        assert_eq!(FlickDirection::Up.unit_vec(), Vec2::new(0.0, -1.0));
    }

    // -----------------------------------------------------------------------
    // VelocityEstimator Tests
    // -----------------------------------------------------------------------

    #[test]
    fn velocity_estimator_constant_linear_motion() {
        let mut est = VelocityEstimator::new();
        for i in 0..=5 {
            let t = i as f64 * 0.016;
            let pos = Vec2::new(i as f32 * 16.0, i as f32 * -8.0);
            est.push(pos, t);
        }
        let now = 5.0 * 0.016;
        let v = est.estimate(now, 0.12, 1.0e-4);
        assert_vec_approx(v, Vec2::new(1000.0, -500.0), 1.0);
        let vu = est.estimate_unweighted(now, 0.12, 1.0e-4);
        assert_vec_approx(vu, Vec2::new(1000.0, -500.0), 1.0);
        assert_approx(est.total_path_length(), (80.0_f32).hypot(40.0), 0.1);
    }

    #[test]
    fn velocity_estimator_ring_buffer_wrap_and_prune() {
        let mut est = VelocityEstimator::new();
        for i in 0..40 {
            let t = i as f64 * 0.01;
            est.push(Vec2::new(i as f32 * 5.0, 0.0), t);
        }
        assert_eq!(est.sample_count(), VELOCITY_SAMPLE_CAPACITY);
        let now = 0.39;
        let v = est.estimate(now, 0.10, 1.0e-4);
        assert_vec_approx(v, Vec2::new(500.0, 0.0), 1.0);

        est.prune(now, 0.05);
        assert!(est.sample_count() <= 6);
        assert!(est.sample_count() >= 5);
    }

    #[test]
    fn velocity_estimator_ignores_non_finite_and_handles_clock_jump() {
        let mut est = VelocityEstimator::new();
        est.push(Vec2::new(10.0, 10.0), 1.0);
        est.push(Vec2::new(f32::NAN, 10.0), 1.01);
        est.push(Vec2::new(10.0, 10.0), f64::INFINITY);
        assert_eq!(est.sample_count(), 1);

        // Same-timestamp overwrite keeps count at 1.
        est.push(Vec2::new(20.0, 30.0), 1.0);
        assert_eq!(est.sample_count(), 1);
        assert_eq!(est.last_sample().unwrap().pos, Vec2::new(20.0, 30.0));

        // Backward clock resets history cleanly.
        est.push(Vec2::new(1.0, 2.0), 0.5);
        assert_eq!(est.sample_count(), 1);
        assert_eq!(est.last_sample().unwrap().pos, Vec2::new(1.0, 2.0));
        assert_eq!(est.estimate(0.5, 0.12, 1.0e-4), Vec2::ZERO);
    }

    #[test]
    fn velocity_estimator_zero_when_dt_below_min() {
        let mut est = VelocityEstimator::new();
        est.push(Vec2::new(0.0, 0.0), 1.0);
        est.push(Vec2::new(100.0, 0.0), 1.00001);
        assert_eq!(est.estimate(1.00001, 0.12, 1.0e-3), Vec2::ZERO);
        assert_eq!(est.estimate_unweighted(1.00001, 0.12, 1.0e-3), Vec2::ZERO);
    }

    // -----------------------------------------------------------------------
    // Click / Double-Click / Triple-Click State Machine Tests
    // -----------------------------------------------------------------------

    #[test]
    fn single_double_triple_and_quadruple_click_sequence() {
        let mut tracker = MouseGestureTracker::new();
        let pos = Vec2::new(100.0, 200.0);

        // Click 1 at t = 0.00
        let e1 = tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.00, PointerSource::Mouse);
        assert_eq!(e1.clicked_count[0], 1);
        assert!(!e1.double_clicked[0]);
        assert!(!e1.triple_clicked[0]);
        assert_eq!(tracker.click_kind(MouseButton::Left), ClickKind::Single);
        assert_eq!(tracker.button(MouseButton::Left).down_duration, 0.0);
        assert_eq!(tracker.button(MouseButton::Left).clicked_last_count, 1);

        // Hold for one frame: clicked_count resets to 0, clicked_last_count stays 1.
        let e_hold = tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.02, PointerSource::Mouse);
        assert_eq!(e_hold.clicked_count[0], 0);
        assert_eq!(tracker.button(MouseButton::Left).clicked_last_count, 1);
        assert_approx(tracker.button(MouseButton::Left).down_duration, 0.02, EPS);

        // Release
        let e_rel1 = tracker.update_with_time(pos, buttons_none(), 0.05, PointerSource::Mouse);
        assert!(e_rel1.released[0]);
        assert!(tracker.is_released_without_drag(MouseButton::Left));
        assert_eq!(tracker.button(MouseButton::Left).released_click_count, 1);

        // Click 2 at t = 0.20 (within 0.30s) -> double-click
        let e2 = tracker.update_with_time(
            pos + Vec2::new(2.0, -1.0),
            buttons_only(MouseButton::Left),
            0.20,
            PointerSource::Mouse,
        );
        assert_eq!(e2.clicked_count[0], 2);
        assert!(e2.double_clicked[0]);
        assert!(!e2.triple_clicked[0]);
        assert_eq!(tracker.click_kind(MouseButton::Left), ClickKind::Double);

        tracker.update_with_time(pos, buttons_none(), 0.25, PointerSource::Mouse);

        // Click 3 at t = 0.42 (0.22s after click 2) -> triple-click
        let e3 = tracker.update_with_time(
            pos + Vec2::new(1.0, 2.0),
            buttons_only(MouseButton::Left),
            0.42,
            PointerSource::Mouse,
        );
        assert_eq!(e3.clicked_count[0], 3);
        assert!(!e3.double_clicked[0]);
        assert!(e3.triple_clicked[0]);
        assert_eq!(tracker.click_kind(MouseButton::Left), ClickKind::Triple);

        tracker.update_with_time(pos, buttons_none(), 0.45, PointerSource::Mouse);

        // Click 4 at t = 0.60 (unbounded by default) -> Multi(4)
        let e4 = tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.60, PointerSource::Mouse);
        assert_eq!(e4.clicked_count[0], 4);
        assert_eq!(tracker.click_kind(MouseButton::Left), ClickKind::Multi(4));
    }

    #[test]
    fn double_click_rejected_outside_time_window() {
        let mut tracker = MouseGestureTracker::new();
        let pos = Vec2::new(50.0, 50.0);

        tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.00, PointerSource::Mouse);
        tracker.update_with_time(pos, buttons_none(), 0.05, PointerSource::Mouse);
        // Exact boundary 0.30s is NOT `< 0.30`, so it resets to single click.
        let e = tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.30, PointerSource::Mouse);
        assert_eq!(e.clicked_count[0], 1);
        assert!(!e.double_clicked[0]);
    }

    #[test]
    fn double_click_rejected_outside_radius() {
        let mut tracker = MouseGestureTracker::new();
        let pos = Vec2::new(50.0, 50.0);

        tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.00, PointerSource::Mouse);
        tracker.update_with_time(pos, buttons_none(), 0.05, PointerSource::Mouse);
        // Distance = 6.0 (exact boundary is NOT `< 6.0`), so resets to 1.
        let e = tracker.update_with_time(
            pos + Vec2::new(6.0, 0.0),
            buttons_only(MouseButton::Left),
            0.15,
            PointerSource::Mouse,
        );
        assert_eq!(e.clicked_count[0], 1);
        assert!(!e.double_clicked[0]);

        tracker.update_with_time(pos + Vec2::new(6.0, 0.0), buttons_none(), 0.18, PointerSource::Mouse);
        // Distance = 5.0 (< 6.0) succeeds.
        let e2 = tracker.update_with_time(
            pos + Vec2::new(6.0, 5.0),
            buttons_only(MouseButton::Left),
            0.25,
            PointerSource::Mouse,
        );
        assert_eq!(e2.clicked_count[0], 2);
        assert!(e2.double_clicked[0]);
    }

    #[test]
    fn max_click_count_wraps_back_to_single() {
        let cfg = GestureConfig {
            max_click_count: 3,
            ..GestureConfig::default()
        };
        let mut tracker = MouseGestureTracker::with_config(cfg);
        let pos = Vec2::new(10.0, 10.0);
        for (i, expected) in [1u16, 2, 3, 1, 2].iter().enumerate() {
            let t = i as f64 * 0.10;
            let e = tracker.update_with_time(pos, buttons_only(MouseButton::Left), t, PointerSource::Mouse);
            assert_eq!(e.clicked_count[0], *expected);
            tracker.update_with_time(pos, buttons_none(), t + 0.03, PointerSource::Mouse);
        }
    }

    #[test]
    fn long_press_fires_once_and_cancels_on_drag() {
        let mut tracker = MouseGestureTracker::new();
        let pos = Vec2::new(40.0, 40.0);

        tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.00, PointerSource::Mouse);
        let e1 = tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.49, PointerSource::Mouse);
        assert!(!e1.long_pressed[0]);
        let e2 = tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.50, PointerSource::Mouse);
        assert!(e2.long_pressed[0]);
        assert!(tracker.button(MouseButton::Left).is_long_press_held());
        let e3 = tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.65, PointerSource::Mouse);
        assert!(!e3.long_pressed[0]);
        assert!(tracker.button(MouseButton::Left).is_long_press_held());

        // Dragging cancels long-press held state.
        tracker.update_with_time(
            pos + Vec2::new(20.0, 0.0),
            buttons_only(MouseButton::Left),
            0.70,
            PointerSource::Mouse,
        );
        assert!(!tracker.button(MouseButton::Left).is_long_press_held());

        // Fresh press that drags before long_press_time never emits long-press.
        tracker.update_with_time(pos, buttons_none(), 0.80, PointerSource::Mouse);
        tracker.update_with_time(pos, buttons_only(MouseButton::Left), 1.00, PointerSource::Mouse);
        tracker.update_with_time(
            pos + Vec2::new(15.0, 0.0),
            buttons_only(MouseButton::Left),
            1.10,
            PointerSource::Mouse,
        );
        let e_no = tracker.update_with_time(
            pos + Vec2::new(15.0, 0.0),
            buttons_only(MouseButton::Left),
            1.70,
            PointerSource::Mouse,
        );
        assert!(!e_no.long_pressed[0]);
    }

    #[test]
    fn repeat_click_cadence_matches_typematic_formula() {
        let mut tracker = MouseGestureTracker::new();
        let pos = Vec2::new(10.0, 10.0);
        let delay = 0.25;
        let rate = 0.10;

        tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.00, PointerSource::Mouse);
        assert!(tracker.is_clicked_repeat(MouseButton::Left, delay, rate));

        tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.20, PointerSource::Mouse);
        assert!(!tracker.is_clicked_repeat(MouseButton::Left, delay, rate));

        tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.26, PointerSource::Mouse);
        assert!(tracker.is_clicked_repeat(MouseButton::Left, delay, rate));

        tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.31, PointerSource::Mouse);
        assert!(!tracker.is_clicked_repeat(MouseButton::Left, delay, rate));

        tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.36, PointerSource::Mouse);
        assert!(tracker.is_clicked_repeat(MouseButton::Left, delay, rate));
    }

    // -----------------------------------------------------------------------
    // Drag Threshold, Locked Delta, Axis Lock & Reset Tests
    // -----------------------------------------------------------------------

    #[test]
    fn drag_threshold_and_locked_delta_behavior() {
        let mut tracker = MouseGestureTracker::new();
        let origin = Vec2::new(100.0, 100.0);

        tracker.update_with_time(origin, buttons_only(MouseButton::Left), 0.0, PointerSource::Mouse);
        assert!(!tracker.is_dragging(MouseButton::Left, -1.0));
        assert!(tracker.is_dragging(MouseButton::Left, 0.0));
        assert_eq!(tracker.drag_delta(MouseButton::Left, -1.0), Vec2::ZERO);

        // Move 4px (< 6px threshold): still locked to ZERO, raw_delta updates.
        let p1 = origin + Vec2::new(4.0, 0.0);
        let e1 = tracker.update_with_time(p1, buttons_only(MouseButton::Left), 0.05, PointerSource::Mouse);
        assert!(!e1.drag_started[0]);
        assert!(!tracker.is_dragging(MouseButton::Left, -1.0));
        assert_eq!(tracker.drag_delta(MouseButton::Left, -1.0), Vec2::ZERO);
        assert_eq!(tracker.raw_drag_delta(MouseButton::Left), Vec2::new(4.0, 0.0));
        assert_eq!(tracker.drag_delta(MouseButton::Left, 3.0), Vec2::new(4.0, 0.0));

        // Move 8px (>= 6px threshold): drag starts, locked_delta unlocks.
        let p2 = origin + Vec2::new(8.0, 6.0);
        let e2 = tracker.update_with_time(p2, buttons_only(MouseButton::Left), 0.10, PointerSource::Mouse);
        assert!(e2.drag_started[0]);
        assert!(tracker.is_dragging(MouseButton::Left, -1.0));
        assert_eq!(tracker.drag_delta(MouseButton::Left, -1.0), Vec2::new(8.0, 6.0));
        assert_approx(tracker.mouse_clicked_max_dist_sqr(MouseButton::Left), 100.0, EPS);
        assert_eq!(
            tracker.button(MouseButton::Left).drag.max_distance_abs,
            Vec2::new(8.0, 6.0)
        );

        // Returning back to origin keeps max_distance_sqr and drag active.
        let e3 = tracker.update_with_time(origin, buttons_only(MouseButton::Left), 0.15, PointerSource::Mouse);
        assert!(!e3.drag_started[0]);
        assert!(tracker.is_dragging(MouseButton::Left, -1.0));
        assert_approx(tracker.mouse_clicked_max_dist_sqr(MouseButton::Left), 100.0, EPS);

        // Release emits drag_ended and cancels click release flag.
        let e4 = tracker.update_with_time(origin, buttons_none(), 0.20, PointerSource::Mouse);
        assert!(e4.drag_ended[0]);
        assert!(!tracker.is_released_without_drag(MouseButton::Left));
        assert_eq!(tracker.button(MouseButton::Left).released_click_count, 0);
    }

    #[test]
    fn touch_uses_larger_default_drag_threshold() {
        let mut tracker = MouseGestureTracker::new();
        let origin = Vec2::new(0.0, 0.0);

        tracker.update_with_time(origin, buttons_only(MouseButton::Left), 0.0, PointerSource::Touch);
        // 8px exceeds mouse threshold (6px) but NOT touch threshold (10px).
        tracker.update_with_time(
            Vec2::new(8.0, 0.0),
            buttons_only(MouseButton::Left),
            0.05,
            PointerSource::Touch,
        );
        assert!(!tracker.is_dragging(MouseButton::Left, -1.0));
        assert_eq!(tracker.drag_delta(MouseButton::Left, -1.0), Vec2::ZERO);

        tracker.update_with_time(
            Vec2::new(10.0, 0.0),
            buttons_only(MouseButton::Left),
            0.10,
            PointerSource::Touch,
        );
        assert!(tracker.is_dragging(MouseButton::Left, -1.0));
        assert_eq!(tracker.drag_delta(MouseButton::Left, -1.0), Vec2::new(10.0, 0.0));
    }

    #[test]
    fn axis_lock_locks_dominant_axis() {
        let cfg = GestureConfig {
            axis_lock_enabled: true,
            axis_lock_ratio: 1.25,
            axis_lock_min_dist: 6.0,
            ..GestureConfig::default()
        };
        let mut tracker = MouseGestureTracker::with_config(cfg);

        // Horizontal lock
        tracker.update_with_time(Vec2::ZERO, buttons_only(MouseButton::Left), 0.0, PointerSource::Mouse);
        tracker.update_with_time(
            Vec2::new(12.0, 3.0),
            buttons_only(MouseButton::Left),
            0.05,
            PointerSource::Mouse,
        );
        assert_eq!(
            tracker.button(MouseButton::Left).drag.axis_lock,
            DragAxisLock::Horizontal
        );
        assert_eq!(tracker.drag_delta(MouseButton::Left, -1.0), Vec2::new(12.0, 0.0));
        assert_eq!(tracker.raw_drag_delta(MouseButton::Left), Vec2::new(12.0, 3.0));

        // Vertical lock
        tracker.update_with_time(Vec2::ZERO, buttons_none(), 0.10, PointerSource::Mouse);
        tracker.update_with_time(Vec2::ZERO, buttons_only(MouseButton::Left), 0.50, PointerSource::Mouse);
        tracker.update_with_time(
            Vec2::new(2.0, -15.0),
            buttons_only(MouseButton::Left),
            0.55,
            PointerSource::Mouse,
        );
        assert_eq!(
            tracker.button(MouseButton::Left).drag.axis_lock,
            DragAxisLock::Vertical
        );
        assert_eq!(tracker.drag_delta(MouseButton::Left, -1.0), Vec2::new(0.0, -15.0));
    }

    #[test]
    fn reset_drag_delta_reanchors_origin() {
        let mut tracker = MouseGestureTracker::new();
        tracker.update_with_time(Vec2::new(10.0, 10.0), buttons_only(MouseButton::Left), 0.0, PointerSource::Mouse);
        tracker.update_with_time(Vec2::new(30.0, 10.0), buttons_only(MouseButton::Left), 0.05, PointerSource::Mouse);
        assert!(tracker.is_dragging(MouseButton::Left, -1.0));

        tracker.reset_drag_delta(MouseButton::Left);
        assert!(!tracker.is_dragging(MouseButton::Left, -1.0));
        assert_eq!(tracker.drag_delta(MouseButton::Left, -1.0), Vec2::ZERO);
        assert_eq!(tracker.raw_drag_delta(MouseButton::Left), Vec2::ZERO);
        assert_eq!(
            tracker.button(MouseButton::Left).drag.origin,
            Vec2::new(30.0, 10.0)
        );

        tracker.update_with_time(Vec2::new(40.0, 10.0), buttons_only(MouseButton::Left), 0.10, PointerSource::Mouse);
        assert!(tracker.is_dragging(MouseButton::Left, -1.0));
        assert_eq!(tracker.drag_delta(MouseButton::Left, -1.0), Vec2::new(10.0, 0.0));
    }

    // -----------------------------------------------------------------------
    // Flick Detection Tests
    // -----------------------------------------------------------------------

    #[test]
    fn flick_detection_all_cardinal_directions() {
        let cases = [
            (Vec2::new(1.0, 0.0), FlickDirection::Right),
            (Vec2::new(-1.0, 0.0), FlickDirection::Left),
            (Vec2::new(0.0, 1.0), FlickDirection::Down),
            (Vec2::new(0.0, -1.0), FlickDirection::Up),
        ];
        for (dir_vec, expected_dir) in cases {
            let mut tracker = MouseGestureTracker::new();
            let start = Vec2::new(200.0, 200.0);
            tracker.update_with_time(start, buttons_only(MouseButton::Left), 0.0, PointerSource::Mouse);
            for step in 1..=4 {
                let t = step as f64 * 0.02;
                let p = start + dir_vec * (step as f32 * 20.0); // 1000 px/s
                tracker.update_with_time(p, buttons_only(MouseButton::Left), t, PointerSource::Mouse);
            }
            let release_pos = start + dir_vec * 100.0;
            let ev = tracker.update_with_time(release_pos, buttons_none(), 0.10, PointerSource::Mouse);
            let flick = ev.flicks[0].expect("expected flick event");
            assert_eq!(flick.direction, expected_dir);
            assert_eq!(flick.button, MouseButton::Left);
            assert!(flick.speed >= DEFAULT_FLICK_MIN_SPEED);
            assert_approx(flick.distance, 100.0, EPS);
            assert!(tracker.last_flick(MouseButton::Left).is_some());
        }
    }

    #[test]
    fn flick_rejected_when_too_slow_too_short_or_too_long() {
        let mut tracker = MouseGestureTracker::new();

        // Too slow: 40px over 0.2s = 200 px/s (< 450 px/s).
        tracker.update_with_time(Vec2::ZERO, buttons_only(MouseButton::Left), 0.0, PointerSource::Mouse);
        tracker.update_with_time(Vec2::new(20.0, 0.0), buttons_only(MouseButton::Left), 0.10, PointerSource::Mouse);
        let slow = tracker.update_with_time(Vec2::new(40.0, 0.0), buttons_none(), 0.20, PointerSource::Mouse);
        assert!(slow.flicks[0].is_none());

        // Too short: 15px (< 24px) even though fast (750 px/s).
        tracker.update_with_time(Vec2::ZERO, buttons_only(MouseButton::Left), 1.0, PointerSource::Mouse);
        tracker.update_with_time(Vec2::new(8.0, 0.0), buttons_only(MouseButton::Left), 1.01, PointerSource::Mouse);
        let short = tracker.update_with_time(Vec2::new(15.0, 0.0), buttons_none(), 1.02, PointerSource::Mouse);
        assert!(short.flicks[0].is_none());

        // Too long: duration 0.50s (> 0.35s) even though ending fast.
        tracker.update_with_time(Vec2::ZERO, buttons_only(MouseButton::Left), 2.0, PointerSource::Mouse);
        tracker.update_with_time(Vec2::new(10.0, 0.0), buttons_only(MouseButton::Left), 2.40, PointerSource::Mouse);
        tracker.update_with_time(Vec2::new(50.0, 0.0), buttons_only(MouseButton::Left), 2.45, PointerSource::Mouse);
        let long = tracker.update_with_time(Vec2::new(90.0, 0.0), buttons_none(), 2.50, PointerSource::Mouse);
        assert!(long.flicks[0].is_none());
    }

    // -----------------------------------------------------------------------
    // Right / Middle Drag Panning & Inertia Tests
    // -----------------------------------------------------------------------

    #[test]
    fn right_and_middle_drag_panning_with_inertia() {
        let mut tracker = MouseGestureTracker::new();

        // Right drag pan
        tracker.update_with_time(Vec2::new(100.0, 100.0), buttons_only(MouseButton::Right), 0.0, PointerSource::Mouse);
        assert_eq!(tracker.active_pan_button(), Some(MouseButton::Right));
        assert!(!tracker.is_panning()); // still below threshold

        let e_start = tracker.update_with_time(
            Vec2::new(120.0, 100.0),
            buttons_only(MouseButton::Right),
            0.02,
            PointerSource::Mouse,
        );
        let pan = e_start.pan.expect("pan should start");
        assert!(pan.active && pan.started && !pan.ended);
        assert_eq!(pan.button, MouseButton::Right);
        assert_eq!(pan.delta, Vec2::new(20.0, 0.0));
        assert!(tracker.is_panning());

        let e_move = tracker.update_with_time(
            Vec2::new(140.0, 110.0),
            buttons_only(MouseButton::Right),
            0.04,
            PointerSource::Mouse,
        );
        let pan2 = e_move.pan.expect("pan should continue");
        assert!(pan2.active && !pan2.started);
        assert_eq!(pan2.delta, Vec2::new(20.0, 10.0));
        assert_eq!(pan2.total_delta, Vec2::new(40.0, 10.0));

        // Release starts inertia
        let e_end = tracker.update_with_time(Vec2::new(160.0, 110.0), buttons_none(), 0.06, PointerSource::Mouse);
        let pan_end = e_end.pan.expect("pan end event");
        assert!(!pan_end.active && pan_end.ended);
        assert!(tracker.pan_inertia_velocity().length() > 100.0);

        let v0 = tracker.pan_inertia_velocity().length();
        let d1 = tracker.step_pan_inertia(0.016);
        assert!(d1.length() > 0.0);
        let v1 = tracker.pan_inertia_velocity().length();
        assert!(v1 < v0);

        // Drain inertia until zero.
        for _ in 0..200 {
            tracker.step_pan_inertia(0.016);
        }
        assert_eq!(tracker.pan_inertia_velocity(), Vec2::ZERO);

        // Middle button precedence when both Middle & Right pressed.
        let mut both = buttons_none();
        both[MouseButton::Right.index()] = true;
        both[MouseButton::Middle.index()] = true;
        tracker.update_with_time(Vec2::ZERO, both, 1.0, PointerSource::Mouse);
        assert_eq!(tracker.active_pan_button(), Some(MouseButton::Middle));
    }

    #[test]
    fn disabled_pan_buttons_do_not_emit_pan_events() {
        let cfg = GestureConfig {
            pan_button_right: false,
            pan_button_middle: false,
            ..GestureConfig::default()
        };
        let mut tracker = MouseGestureTracker::with_config(cfg);
        tracker.update_with_time(Vec2::ZERO, buttons_only(MouseButton::Right), 0.0, PointerSource::Mouse);
        let e = tracker.update_with_time(
            Vec2::new(40.0, 0.0),
            buttons_only(MouseButton::Right),
            0.05,
            PointerSource::Mouse,
        );
        assert!(e.pan.is_none());
        assert!(!tracker.is_panning());
    }

    // -----------------------------------------------------------------------
    // Touch & Pinch-to-Zoom Tests
    // -----------------------------------------------------------------------

    #[test]
    fn pinch_zoom_spread_rotation_and_pan() {
        let mut tracker = MouseGestureTracker::new();

        // Finger 1 down: no pinch yet.
        assert!(tracker.on_touch_down(1, Vec2::new(100.0, 200.0), 0.00));
        assert_eq!(tracker.active_touch_count(), 1);
        assert!(!tracker.pinch().tracking);
        assert!(!tracker.pinch().active);

        // Finger 2 down 100px apart: tracking begins, still below threshold.
        assert!(tracker.on_touch_down(2, Vec2::new(200.0, 200.0), 0.01));
        assert_eq!(tracker.active_touch_count(), 2);
        assert!(tracker.pinch().tracking);
        assert!(!tracker.pinch().active);
        assert_approx(tracker.pinch().initial_span, 100.0, EPS);
        assert_vec_approx(tracker.pinch().initial_center, Vec2::new(150.0, 200.0), EPS);

        // Spread to 200px while shifting midpoint by (+20, +10).
        assert!(tracker.on_touch_move(1, Vec2::new(70.0, 210.0), 0.05));
        assert!(tracker.on_touch_move(2, Vec2::new(270.0, 210.0), 0.05));
        assert!(tracker.pinch().is_active());
        assert!(tracker.pinch().is_zooming_in());
        assert_approx(tracker.pinch().total_scale, 2.0, EPS);
        assert_vec_approx(tracker.pinch().total_pan_delta, Vec2::new(20.0, 10.0), EPS);

        // Check zoom clamping.
        let zoom = tracker.pinch().apply_to_zoom(1.0, 0.25, 1.5);
        assert_approx(zoom, tracker.pinch().scale_delta.min(1.5), EPS);

        // Release one finger -> pinch ends cleanly.
        assert!(tracker.on_touch_up(1, Vec2::new(70.0, 210.0), 0.10));
        assert!(tracker.pinch().ended_this_frame);
        assert!(!tracker.pinch().active);
        assert!(!tracker.pinch().tracking);
        assert_eq!(tracker.active_touch_count(), 1);
    }

    #[test]
    fn pinch_handles_swapped_order_and_angle_wrap_smoothly() {
        let cfg = GestureConfig::default();
        let mut pinch = PinchZoomState::new();

        // Start slightly below +PI (angle ~ +3.04 rad).
        let a0 = Vec2::new(100.0, 0.0);
        let b0 = Vec2::new(0.0, 10.0);
        pinch.update_pair(1, a0, 2, b0, 0.0, &cfg);

        // Cross the +PI/-PI branch cut while passing swapped argument order!
        let a1 = Vec2::new(100.0, 0.0);
        let b1 = Vec2::new(0.0, -10.0);
        pinch.update_pair(2, b1, 1, a1, 0.05, &cfg);

        // Small positive rotation (~+0.2 rad), NOT a jump of ~3.14 or ~6.08 rad!
        assert!(pinch.rotation_delta.abs() < 0.3);
        assert!(pinch.total_rotation > 0.0);
    }

    #[test]
    fn pinch_reanchors_when_finger_id_changes() {
        let cfg = GestureConfig::default();
        let mut pinch = PinchZoomState::new();

        pinch.update_pair(1, Vec2::new(0.0, 0.0), 2, Vec2::new(100.0, 0.0), 0.0, &cfg);
        pinch.update_pair(1, Vec2::new(0.0, 0.0), 2, Vec2::new(120.0, 0.0), 0.02, &cfg);
        assert!(pinch.active);

        // Finger 2 replaced by finger 3 far away: emits ended and resets scale to 1.0.
        pinch.update_pair(1, Vec2::new(0.0, 0.0), 3, Vec2::new(400.0, 0.0), 0.04, &cfg);
        assert!(pinch.ended_this_frame);
        assert!(!pinch.active);
        assert_approx(pinch.total_scale, 1.0, EPS);
        assert_approx(pinch.initial_span, 400.0, EPS);
    }

    #[test]
    fn pinch_min_span_clamp_prevents_division_spike() {
        let cfg = GestureConfig {
            pinch_min_span: 10.0,
            ..GestureConfig::default()
        };
        let mut pinch = PinchZoomState::new();
        pinch.update_pair(1, Vec2::new(50.0, 50.0), 2, Vec2::new(50.0, 50.0), 0.0, &cfg);
        assert_approx(pinch.initial_span, 10.0, EPS);
        pinch.update_pair(1, Vec2::new(50.0, 50.0), 2, Vec2::new(51.0, 50.0), 0.02, &cfg);
        assert!(pinch.total_scale.is_finite());
        assert_approx(pinch.total_scale, 1.0, EPS);
    }

    #[test]
    fn pinch_zoom_anchor_keeps_midpoint_stationary() {
        let cfg = GestureConfig::default();
        let mut pinch = PinchZoomState::new();
        pinch.update_pair(1, Vec2::new(100.0, 100.0), 2, Vec2::new(200.0, 100.0), 0.0, &cfg);
        pinch.update_pair(1, Vec2::new(50.0, 100.0), 2, Vec2::new(250.0, 100.0), 0.05, &cfg);
        // Midpoint stays at (150, 100), scale doubles from 1.0 -> 2.0.
        let old_offset = Vec2::new(30.0, -20.0);
        let world_under_center = (pinch.current_center - old_offset) / 1.0;
        let new_offset = pinch.zoom_anchor_offset(old_offset, 1.0, 2.0);
        let screen_after = world_under_center * 2.0 + new_offset;
        assert_vec_approx(screen_after, pinch.current_center, EPS);
    }

    #[test]
    fn touch_capacity_and_cancel_and_clear() {
        let mut tracker = MouseGestureTracker::new();
        for i in 0..MAX_TOUCH_POINTS {
            assert!(tracker.on_touch_down(i as u64, Vec2::new(i as f32, 0.0), 0.0));
        }
        assert_eq!(tracker.active_touch_count(), MAX_TOUCH_POINTS);
        // Full table rejects extra contact.
        assert!(!tracker.on_touch_down(99, Vec2::new(1.0, 1.0), 0.0));
        assert!(tracker.touch_by_id(3).is_some());
        assert!(tracker.on_touch_cancel(3));
        assert_eq!(tracker.active_touch_count(), MAX_TOUCH_POINTS - 1);
        assert!(tracker.touch_by_id(3).is_none());
        assert!(!tracker.on_touch_cancel(3));

        tracker.clear_touches();
        assert_eq!(tracker.active_touch_count(), 0);
        assert!(!tracker.pinch().tracking);
    }

    // -----------------------------------------------------------------------
    // Tracker Misc & Reset Tests
    // -----------------------------------------------------------------------

    #[test]
    fn update_advances_clock_and_tracks_invalid_mouse_pos() {
        let mut tracker = MouseGestureTracker::new();
        tracker.update(MOUSE_POS_INVALID, buttons_none(), 0.016);
        assert_eq!(tracker.mouse_delta(), Vec2::ZERO);
        assert_eq!(tracker.frame_count(), 1);

        tracker.update(Vec2::new(10.0, 20.0), buttons_none(), 0.016);
        assert_eq!(tracker.mouse_delta(), Vec2::ZERO);

        tracker.update(Vec2::new(15.0, 32.0), buttons_none(), 0.016);
        assert_eq!(tracker.mouse_delta(), Vec2::new(5.0, 12.0));
        assert_approx(tracker.elapsed_time() as f32, 0.048, EPS);
    }

    #[test]
    fn reset_and_clear_click_history() {
        let mut tracker = MouseGestureTracker::new();
        let pos = Vec2::new(20.0, 20.0);
        tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.0, PointerSource::Mouse);
        tracker.update_with_time(pos, buttons_none(), 0.02, PointerSource::Mouse);
        tracker.clear_click_history(MouseButton::Left);

        let e = tracker.update_with_time(pos, buttons_only(MouseButton::Left), 0.05, PointerSource::Mouse);
        assert_eq!(e.clicked_count[0], 1);
        assert!(!e.double_clicked[0]);

        tracker.on_touch_down(1, pos, 0.05);
        tracker.reset();
        assert_eq!(tracker.frame_count(), 0);
        assert_eq!(tracker.active_touch_count(), 0);
        assert!(!tracker.is_any_mouse_down());
        assert!(!tracker.is_any_dragging());
        assert_eq!(tracker.last_events(), &GestureFrameEvents::new());
    }

    #[test]
    fn frame_events_has_any_event() {
        let mut ev = GestureFrameEvents::new();
        assert!(!ev.has_any_event());
        ev.double_clicked[0] = true; // note: clicked_count is what triggers has_any_event
        ev.clicked_count[0] = 2;
        assert!(ev.has_any_event());

        let mut ev2 = GestureFrameEvents::new();
        ev2.pinch_started = true;
        assert!(ev2.has_any_event());
    }

    #[test]
    fn drag_straightness_ratio() {
        let mut drag = DragState::new();
        drag.begin(Vec2::ZERO, 0.0, 4.0);
        assert_approx(drag.straightness_ratio(), 1.0, EPS);
        let cfg = GestureConfig::default();
        drag.update(Vec2::new(10.0, 0.0), 0.02, &cfg);
        assert_approx(drag.straightness_ratio(), 1.0, EPS);
        // Backtrack: path = 20, displacement = 0 -> ratio = 0.
        drag.update(Vec2::ZERO, 0.04, &cfg);
        assert_approx(drag.straightness_ratio(), 0.0, EPS);
    }

    #[test]
    fn is_pos_hovering_down_origin_respects_radius() {
        let mut btn = ButtonGestureState::new();
        let cfg = GestureConfig::default();
        assert!(!btn.is_pos_hovering_down_origin(10.0));
        btn.update(MouseButton::Left, true, Vec2::new(50.0, 50.0), 0.0, 0.016, PointerSource::Mouse, &cfg);
        assert!(btn.is_pos_hovering_down_origin(0.0));
        btn.update(MouseButton::Left, true, Vec2::new(53.0, 54.0), 0.02, 0.016, PointerSource::Mouse, &cfg);
        assert!(btn.is_pos_hovering_down_origin(5.0));
        assert!(!btn.is_pos_hovering_down_origin(4.9));
    }

    #[test]
    fn zero_dt_while_held_does_not_retrigger_click() {
        let mut tracker = MouseGestureTracker::new();
        let pos = Vec2::new(25.0, 25.0);
        let e1 = tracker.update(pos, buttons_only(MouseButton::Left), 0.0);
        assert_eq!(e1.clicked_count[0], 1);
        assert_eq!(tracker.mouse_source(), PointerSource::Mouse);
        assert_approx(tracker.last_dt(), 0.0, EPS);

        let e2 = tracker.update(pos, buttons_only(MouseButton::Left), 0.0);
        assert_eq!(e2.clicked_count[0], 0);
        assert!(!tracker.is_clicked(MouseButton::Left));
        assert!(tracker.is_down(MouseButton::Left));
    }
}
