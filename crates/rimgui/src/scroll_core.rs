// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Smooth scrolling and momentum controller with zero per-frame allocations.
//!
//! Provides frame-rate-independent exponential decay settling, wheel impulse
//! accumulation, drag-to-scroll inertia, strict `[0, max_scroll]` clamping,
//! and item-rect visibility snapping (`scroll_to_rect_y`).

/// Configuration parameters for [`SmoothScrollState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScrollConfig {
    /// Scroll distance in logical pixels applied per unit of wheel delta.
    pub wheel_step: f32,
    /// Multiplier applied to accumulated wheel impulses.
    pub wheel_impulse_scale: f32,
    /// Exponential decay rate (1/seconds) for settling toward the target offset.
    /// Higher values feel snappier; lower values feel smoother.
    pub decay_rate: f32,
    /// Exponential friction rate (1/seconds) applied to drag inertia velocity.
    pub drag_friction: f32,
    /// Maximum allowed inertia velocity in pixels/second.
    pub max_velocity: f32,
    /// Minimum release velocity (pixels/second) required to trigger drag inertia.
    pub min_drag_velocity: f32,
    /// Smoothing factor in `[0.0, 1.0]` used to blend instantaneous drag velocity.
    pub drag_velocity_smoothing: f32,
    /// Distance threshold (pixels) below which current scroll snaps to target.
    pub settle_epsilon: f32,
    /// Velocity threshold (pixels/second) below which inertia velocity zeroes out.
    pub velocity_epsilon: f32,
    /// Maximum delta time (seconds) accepted by a single `update` step.
    pub max_dt: f32,
}

impl Default for ScrollConfig {
    fn default() -> Self {
        Self {
            wheel_step: 48.0,
            wheel_impulse_scale: 1.0,
            decay_rate: 14.0,
            drag_friction: 5.5,
            max_velocity: 4000.0,
            min_drag_velocity: 35.0,
            drag_velocity_smoothing: 0.35,
            settle_epsilon: 0.1,
            velocity_epsilon: 1.0,
            max_dt: 0.1,
        }
    }
}

/// Pure value-type smooth scrolling and momentum controller state.
///
/// All fields are plain scalars so every method executes with zero heap
/// allocations and deterministic behavior.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmoothScrollState {
    /// Configuration parameters governing feel and clamping limits.
    pub config: ScrollConfig,
    scroll_x: f32,
    scroll_y: f32,
    target_x: f32,
    target_y: f32,
    velocity_x: f32,
    velocity_y: f32,
    max_scroll_x: f32,
    max_scroll_y: f32,
    is_dragging: bool,
}

impl Default for SmoothScrollState {
    fn default() -> Self {
        Self::new(ScrollConfig::default())
    }
}

impl SmoothScrollState {
    /// Creates a new scroll state initialized at `(0.0, 0.0)`.
    #[inline]
    pub const fn new(config: ScrollConfig) -> Self {
        Self {
            config,
            scroll_x: 0.0,
            scroll_y: 0.0,
            target_x: 0.0,
            target_y: 0.0,
            velocity_x: 0.0,
            velocity_y: 0.0,
            max_scroll_x: 0.0,
            max_scroll_y: 0.0,
            is_dragging: false,
        }
    }

    /// Current horizontal scroll offset in pixels.
    #[inline]
    pub const fn scroll_x(&self) -> f32 {
        self.scroll_x
    }

    /// Current vertical scroll offset in pixels.
    #[inline]
    pub const fn scroll_y(&self) -> f32 {
        self.scroll_y
    }

    /// Current target horizontal scroll offset in pixels.
    #[inline]
    pub const fn target_x(&self) -> f32 {
        self.target_x
    }

    /// Current target vertical scroll offset in pixels.
    #[inline]
    pub const fn target_y(&self) -> f32 {
        self.target_y
    }

    /// Current horizontal inertia velocity in pixels/second.
    #[inline]
    pub const fn velocity_x(&self) -> f32 {
        self.velocity_x
    }

    /// Current vertical inertia velocity in pixels/second.
    #[inline]
    pub const fn velocity_y(&self) -> f32 {
        self.velocity_y
    }

    /// Maximum horizontal scroll offset in pixels (`>= 0.0`).
    #[inline]
    pub const fn max_scroll_x(&self) -> f32 {
        self.max_scroll_x
    }

    /// Maximum vertical scroll offset in pixels (`>= 0.0`).
    #[inline]
    pub const fn max_scroll_y(&self) -> f32 {
        self.max_scroll_y
    }

    /// Returns `true` while a drag-to-scroll gesture is active.
    #[inline]
    pub const fn is_dragging(&self) -> bool {
        self.is_dragging
    }

    /// Returns `true` if scroll is still moving toward its target or coasting.
    #[inline]
    pub fn is_settling(&self) -> bool {
        let eps = self.config.settle_epsilon.max(0.0);
        let veps = self.config.velocity_epsilon.max(0.0);
        (self.target_x - self.scroll_x).abs() > eps
            || (self.target_y - self.scroll_y).abs() > eps
            || self.velocity_x.abs() > veps
            || self.velocity_y.abs() > veps
    }

    /// Updates the maximum scroll bounds (`max_scroll = content_size - view_size`)
    /// and clamps current and target offsets immediately.
    #[inline]
    pub fn set_max_scroll(&mut self, max_x: f32, max_y: f32) {
        self.max_scroll_x = sanitize_non_negative(max_x);
        self.max_scroll_y = sanitize_non_negative(max_y);
        self.clamp_all();
    }

    /// Immediately jumps both current and target scroll offsets to `(x, y)`
    /// (clamped to `[0, max_scroll]`) and clears inertia velocity.
    #[inline]
    pub fn set_scroll_immediate(&mut self, x: f32, y: f32) {
        self.scroll_x = clamp_finite(x, 0.0, self.max_scroll_x);
        self.scroll_y = clamp_finite(y, 0.0, self.max_scroll_y);
        self.target_x = self.scroll_x;
        self.target_y = self.scroll_y;
        self.velocity_x = 0.0;
        self.velocity_y = 0.0;
    }

    /// Sets the smooth target scroll offset (clamped to `[0, max_scroll]`).
    #[inline]
    pub fn set_scroll_target(&mut self, x: f32, y: f32) {
        self.target_x = clamp_finite(x, 0.0, self.max_scroll_x);
        self.target_y = clamp_finite(y, 0.0, self.max_scroll_y);
    }

    /// Cancels any active inertia velocity and snaps the target to the current
    /// scroll offset.
    #[inline]
    pub fn stop(&mut self) {
        self.target_x = self.scroll_x;
        self.target_y = self.scroll_y;
        self.velocity_x = 0.0;
        self.velocity_y = 0.0;
        self.is_dragging = false;
    }

    /// Accumulates a mouse-wheel impulse into the smooth scroll target.
    ///
    /// Positive `wheel_y` typically means scrolling down; pass the inverted
    /// value if your platform reports positive as scrolling up.
    #[inline]
    pub fn add_wheel_impulse(&mut self, wheel_x: f32, wheel_y: f32) {
        let scale = sanitize_finite(self.config.wheel_step)
            * sanitize_finite(self.config.wheel_impulse_scale);
        let dx = sanitize_finite(wheel_x) * scale;
        let dy = sanitize_finite(wheel_y) * scale;

        if dx != 0.0 {
            self.velocity_x = 0.0;
            self.target_x = (self.target_x + dx).clamp(0.0, self.max_scroll_x);
        }
        if dy != 0.0 {
            self.velocity_y = 0.0;
            self.target_y = (self.target_y + dy).clamp(0.0, self.max_scroll_y);
        }
    }

    /// Begins a drag-to-scroll gesture, halting any in-flight target settling
    /// or residual velocity.
    #[inline]
    pub fn begin_drag(&mut self) {
        self.is_dragging = true;
        self.target_x = self.scroll_x;
        self.target_y = self.scroll_y;
        self.velocity_x = 0.0;
        self.velocity_y = 0.0;
    }

    /// Applies a drag delta (in scroll-offset coordinates) during an active
    /// drag gesture and updates the smoothed release velocity estimate.
    #[inline]
    pub fn update_drag(&mut self, delta_x: f32, delta_y: f32, dt: f32) {
        if !self.is_dragging {
            self.begin_drag();
        }

        let dx = sanitize_finite(delta_x);
        let dy = sanitize_finite(delta_y);

        let prev_x = self.scroll_x;
        let prev_y = self.scroll_y;
        self.scroll_x = (self.scroll_x + dx).clamp(0.0, self.max_scroll_x);
        self.scroll_y = (self.scroll_y + dy).clamp(0.0, self.max_scroll_y);
        self.target_x = self.scroll_x;
        self.target_y = self.scroll_y;

        let safe_dt = sanitize_dt(dt, self.config.max_dt);
        if safe_dt > 0.0 {
            let applied_dx = self.scroll_x - prev_x;
            let applied_dy = self.scroll_y - prev_y;
            let inst_vx = applied_dx / safe_dt;
            let inst_vy = applied_dy / safe_dt;
            let alpha = clamp_finite(self.config.drag_velocity_smoothing, 0.0, 1.0);
            let max_v = sanitize_non_negative(self.config.max_velocity);

            self.velocity_x =
                clamp_finite(lerp(self.velocity_x, inst_vx, alpha), -max_v, max_v);
            self.velocity_y =
                clamp_finite(lerp(self.velocity_y, inst_vy, alpha), -max_v, max_v);
        }
    }

    /// Ends a drag-to-scroll gesture. If the tracked velocity exceeds
    /// `config.min_drag_velocity`, inertia coasting continues automatically on
    /// subsequent [`update`](Self::update) calls.
    #[inline]
    pub fn end_drag(&mut self) {
        self.is_dragging = false;
        let min_v = sanitize_non_negative(self.config.min_drag_velocity);
        let max_v = sanitize_non_negative(self.config.max_velocity);

        if self.velocity_x.abs() < min_v {
            self.velocity_x = 0.0;
        } else {
            self.velocity_x = self.velocity_x.clamp(-max_v, max_v);
        }

        if self.velocity_y.abs() < min_v {
            self.velocity_y = 0.0;
        } else {
            self.velocity_y = self.velocity_y.clamp(-max_v, max_v);
        }

        self.target_x = self.scroll_x;
        self.target_y = self.scroll_y;
    }

    /// Computes a new vertical target scroll offset so the item interval
    /// `[item_min_y, item_max_y]` is visible inside the viewport of height
    /// `view_height`, with optional `margin` padding inside both edges.
    ///
    /// If the item is already fully visible (accounting for `margin`), the
    /// current target is left untouched. If the item is taller than the
    /// available viewport height, its top edge is aligned to the top.
    ///
    /// When `immediate` is `true`, the scroll offset jumps directly without
    /// smoothing; otherwise it settles smoothly on subsequent `update` calls.
    #[inline]
    pub fn scroll_to_rect_y(
        &mut self,
        item_min_y: f32,
        item_max_y: f32,
        view_height: f32,
        margin: f32,
        immediate: bool,
    ) {
        let min_y = sanitize_finite(item_min_y);
        let max_y = sanitize_finite(item_max_y).max(min_y);
        let view_h = sanitize_non_negative(view_height);
        let pad = sanitize_non_negative(margin).min(view_h * 0.5);

        let visible_top = self.target_y + pad;
        let visible_bottom = self.target_y + view_h - pad;
        let item_height = max_y - min_y;
        let inner_height = (view_h - 2.0 * pad).max(0.0);

        let new_target = if item_height >= inner_height {
            min_y - pad
        } else if min_y < visible_top {
            min_y - pad
        } else if max_y > visible_bottom {
            max_y + pad - view_h
        } else {
            self.target_y
        };

        let clamped = new_target.clamp(0.0, self.max_scroll_y);
        self.velocity_y = 0.0;
        self.target_y = clamped;
        if immediate {
            self.scroll_y = clamped;
        }
    }

    /// Advances smooth settling and drag inertia by `dt` seconds.
    ///
    /// Performs zero heap allocations and is frame-rate independent using
    /// exact exponential decay factors.
    #[inline]
    pub fn update(&mut self, dt: f32) {
        let safe_dt = sanitize_dt(dt, self.config.max_dt);
        if safe_dt <= 0.0 || self.is_dragging {
            self.clamp_all();
            return;
        }

        let decay = sanitize_non_negative(self.config.decay_rate);
        let friction = sanitize_non_negative(self.config.drag_friction);
        let settle_eps = sanitize_non_negative(self.config.settle_epsilon);
        let vel_eps = sanitize_non_negative(self.config.velocity_epsilon);

        let (next_x, next_tx, next_vx) = step_axis(
            self.scroll_x,
            self.target_x,
            self.velocity_x,
            self.max_scroll_x,
            safe_dt,
            decay,
            friction,
            settle_eps,
            vel_eps,
        );
        let (next_y, next_ty, next_vy) = step_axis(
            self.scroll_y,
            self.target_y,
            self.velocity_y,
            self.max_scroll_y,
            safe_dt,
            decay,
            friction,
            settle_eps,
            vel_eps,
        );

        self.scroll_x = next_x;
        self.target_x = next_tx;
        self.velocity_x = next_vx;

        self.scroll_y = next_y;
        self.target_y = next_ty;
        self.velocity_y = next_vy;
    }

    #[inline]
    fn clamp_all(&mut self) {
        self.scroll_x = clamp_finite(self.scroll_x, 0.0, self.max_scroll_x);
        self.scroll_y = clamp_finite(self.scroll_y, 0.0, self.max_scroll_y);
        self.target_x = clamp_finite(self.target_x, 0.0, self.max_scroll_x);
        self.target_y = clamp_finite(self.target_y, 0.0, self.max_scroll_y);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_axis(
    mut pos: f32,
    mut target: f32,
    mut vel: f32,
    max_scroll: f32,
    dt: f32,
    decay_rate: f32,
    drag_friction: f32,
    settle_eps: f32,
    vel_eps: f32,
) -> (f32, f32, f32) {
    if vel.abs() > 0.0 {
        // Integrate velocity with exact exponential friction over [0, dt].
        let decay_factor = (-drag_friction * dt).exp();
        let displacement = if drag_friction > 1e-5 {
            vel * (1.0 - decay_factor) / drag_friction
        } else {
            vel * dt
        };
        let unclamped = pos + displacement;
        if unclamped <= 0.0 {
            pos = 0.0;
            vel = 0.0;
        } else if unclamped >= max_scroll {
            pos = max_scroll;
            vel = 0.0;
        } else {
            pos = unclamped;
            vel *= decay_factor;
            if vel.abs() <= vel_eps {
                vel = 0.0;
            }
        }
        target = pos;
    } else {
        let diff = target - pos;
        if diff.abs() <= settle_eps {
            pos = target;
        } else {
            let alpha = 1.0 - (-decay_rate * dt).exp();
            pos += diff * alpha;
            if (target - pos).abs() <= settle_eps {
                pos = target;
            }
        }
    }

    pos = pos.clamp(0.0, max_scroll);
    target = target.clamp(0.0, max_scroll);
    (pos, target, vel)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn sanitize_finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn sanitize_non_negative(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn clamp_finite(v: f32, min: f32, max: f32) -> f32 {
    sanitize_finite(v).clamp(min, max)
}

#[inline]
fn sanitize_dt(dt: f32, max_dt: f32) -> f32 {
    if !dt.is_finite() || dt <= 0.0 {
        return 0.0;
    }
    let cap = if max_dt.is_finite() && max_dt > 0.0 {
        max_dt
    } else {
        0.1
    };
    dt.min(cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn default_starts_at_zero_and_not_settling() {
        let s = SmoothScrollState::default();
        assert_eq!(s.scroll_x(), 0.0);
        assert_eq!(s.scroll_y(), 0.0);
        assert_eq!(s.target_x(), 0.0);
        assert_eq!(s.target_y(), 0.0);
        assert_eq!(s.velocity_x(), 0.0);
        assert_eq!(s.velocity_y(), 0.0);
        assert!(!s.is_dragging());
        assert!(!s.is_settling());
    }

    #[test]
    fn wheel_impulse_accumulates_and_clamps() {
        let mut s = SmoothScrollState::new(ScrollConfig {
            wheel_step: 40.0,
            wheel_impulse_scale: 1.5,
            ..ScrollConfig::default()
        });
        s.set_max_scroll(100.0, 200.0);

        s.add_wheel_impulse(0.0, 1.0);
        assert!(approx_eq(s.target_y(), 60.0, 1e-4));

        // Second impulse accumulates onto the existing target.
        s.add_wheel_impulse(0.0, 1.0);
        assert!(approx_eq(s.target_y(), 120.0, 1e-4));

        // Overflow clamps to max_scroll_y.
        s.add_wheel_impulse(0.0, 10.0);
        assert!(approx_eq(s.target_y(), 200.0, 1e-4));

        // Negative overflow clamps to 0.0.
        s.add_wheel_impulse(0.0, -20.0);
        assert!(approx_eq(s.target_y(), 0.0, 1e-4));
    }

    #[test]
    fn exponential_decay_settles_smoothly_to_target() {
        let mut s = SmoothScrollState::default();
        s.set_max_scroll(0.0, 1000.0);
        s.add_wheel_impulse(0.0, 4.0); // target = 192.0
        assert!(s.is_settling());

        let initial_target = s.target_y();
        s.update(1.0 / 60.0);
        assert!(s.scroll_y() > 0.0);
        assert!(s.scroll_y() < initial_target);

        for _ in 0..120 {
            s.update(1.0 / 60.0);
        }
        assert_eq!(s.scroll_y(), initial_target);
        assert!(!s.is_settling());
    }

    #[test]
    fn exponential_decay_is_frame_rate_independent() {
        let mut s60 = SmoothScrollState::default();
        let mut s120 = SmoothScrollState::default();
        s60.set_max_scroll(0.0, 1000.0);
        s120.set_max_scroll(0.0, 1000.0);
        s60.add_wheel_impulse(0.0, 5.0);
        s120.add_wheel_impulse(0.0, 5.0);

        // Simulate 0.25 seconds at 60 Hz vs 120 Hz.
        for _ in 0..15 {
            s60.update(1.0 / 60.0);
        }
        for _ in 0..30 {
            s120.update(1.0 / 120.0);
        }

        assert!(approx_eq(s60.scroll_y(), s120.scroll_y(), 0.5));
    }

    #[test]
    fn drag_to_scroll_direct_movement_and_inertia() {
        let mut s = SmoothScrollState::new(ScrollConfig {
            drag_velocity_smoothing: 1.0,
            min_drag_velocity: 20.0,
            ..ScrollConfig::default()
        });
        s.set_max_scroll(0.0, 2000.0);

        s.begin_drag();
        assert!(s.is_dragging());
        s.update_drag(0.0, 30.0, 1.0 / 60.0);
        assert!(approx_eq(s.scroll_y(), 30.0, 1e-4));
        assert!(s.velocity_y() > 1000.0);

        // During drag, update() should not coast.
        let pos_during_drag = s.scroll_y();
        s.update(1.0 / 60.0);
        assert_eq!(s.scroll_y(), pos_during_drag);

        s.end_drag();
        assert!(!s.is_dragging());
        let release_pos = s.scroll_y();
        s.update(1.0 / 60.0);
        assert!(s.scroll_y() > release_pos);

        // Eventually friction brings velocity to zero.
        for _ in 0..300 {
            s.update(1.0 / 60.0);
        }
        assert_eq!(s.velocity_y(), 0.0);
        assert!(!s.is_settling());
    }

    #[test]
    fn drag_release_below_threshold_has_no_inertia() {
        let mut s = SmoothScrollState::new(ScrollConfig {
            drag_velocity_smoothing: 1.0,
            min_drag_velocity: 100.0,
            ..ScrollConfig::default()
        });
        s.set_max_scroll(0.0, 500.0);

        s.begin_drag();
        // 0.5 px over 1/60 s = 30 px/s < 100 px/s threshold
        s.update_drag(0.0, 0.5, 1.0 / 60.0);
        s.end_drag();

        assert_eq!(s.velocity_y(), 0.0);
        let pos = s.scroll_y();
        s.update(1.0 / 60.0);
        assert_eq!(s.scroll_y(), pos);
    }

    #[test]
    fn inertia_stops_cleanly_at_bounds() {
        let mut s = SmoothScrollState::new(ScrollConfig {
            drag_velocity_smoothing: 1.0,
            ..ScrollConfig::default()
        });
        s.set_max_scroll(0.0, 100.0);

        s.begin_drag();
        s.update_drag(0.0, 50.0, 1.0 / 60.0); // 3000 px/s
        s.end_drag();

        for _ in 0..10 {
            s.update(1.0 / 60.0);
        }
        assert_eq!(s.scroll_y(), 100.0);
        assert_eq!(s.velocity_y(), 0.0);
    }

    #[test]
    fn shrinking_max_scroll_clamps_current_and_target() {
        let mut s = SmoothScrollState::default();
        s.set_max_scroll(300.0, 500.0);
        s.set_scroll_immediate(250.0, 400.0);
        s.set_scroll_target(300.0, 500.0);

        s.set_max_scroll(100.0, 150.0);
        assert_eq!(s.scroll_x(), 100.0);
        assert_eq!(s.scroll_y(), 150.0);
        assert_eq!(s.target_x(), 100.0);
        assert_eq!(s.target_y(), 150.0);

        // Negative max scroll clamps to 0.
        s.set_max_scroll(-50.0, -20.0);
        assert_eq!(s.max_scroll_x(), 0.0);
        assert_eq!(s.max_scroll_y(), 0.0);
        assert_eq!(s.scroll_x(), 0.0);
        assert_eq!(s.scroll_y(), 0.0);
    }

    #[test]
    fn scroll_to_rect_y_covers_all_visibility_cases() {
        let mut s = SmoothScrollState::default();
        s.set_max_scroll(0.0, 1000.0);
        s.set_scroll_immediate(0.0, 100.0);
        let view_h = 200.0;
        let margin = 10.0;

        // Already fully visible inside [110, 290]: no change.
        s.scroll_to_rect_y(120.0, 180.0, view_h, margin, false);
        assert_eq!(s.target_y(), 100.0);

        // Above visible region: align top with margin.
        s.scroll_to_rect_y(50.0, 90.0, view_h, margin, false);
        assert_eq!(s.target_y(), 40.0);

        // Below visible region: align bottom with margin.
        s.set_scroll_immediate(0.0, 100.0);
        s.scroll_to_rect_y(320.0, 360.0, view_h, margin, true);
        assert_eq!(s.scroll_y(), 170.0); // 360 + 10 - 200
        assert_eq!(s.target_y(), 170.0);

        // Item taller than viewport inner height: align top with margin.
        s.scroll_to_rect_y(400.0, 700.0, view_h, margin, true);
        assert_eq!(s.scroll_y(), 390.0);

        // Clamp to [0, max_scroll_y].
        s.scroll_to_rect_y(-50.0, 10.0, view_h, margin, true);
        assert_eq!(s.scroll_y(), 0.0);
        s.scroll_to_rect_y(1150.0, 1250.0, view_h, margin, true);
        assert_eq!(s.scroll_y(), 1000.0);
    }

    #[test]
    fn non_positive_and_nan_dt_are_safe() {
        let mut s = SmoothScrollState::default();
        s.set_max_scroll(0.0, 500.0);
        s.add_wheel_impulse(0.0, 2.0);
        let before = s.scroll_y();

        s.update(0.0);
        s.update(-0.5);
        s.update(f32::NAN);
        s.update(f32::INFINITY);
        assert_eq!(s.scroll_y(), before);
        assert!(s.scroll_y().is_finite());
        assert!(s.velocity_y().is_finite());
    }

    #[test]
    fn stop_cancels_momentum_and_snaps_target() {
        let mut s = SmoothScrollState::default();
        s.set_max_scroll(0.0, 500.0);
        s.add_wheel_impulse(0.0, 5.0);
        s.update(1.0 / 60.0);
        let current = s.scroll_y();

        s.stop();
        assert_eq!(s.target_y(), current);
        assert_eq!(s.velocity_y(), 0.0);
        assert!(!s.is_dragging());
        assert!(!s.is_settling());
    }
}
