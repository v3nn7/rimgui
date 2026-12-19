// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Smooth exponential-damped editor orbit camera controller.

/// Minimum allowed pitch angle in radians (~ -83.1°).
pub const MIN_PITCH: f32 = -1.45;
/// Maximum allowed pitch angle in radians (~ +83.1°).
pub const MAX_PITCH: f32 = 1.45;
/// Minimum allowed orbit distance from the target point.
pub const MIN_DISTANCE: f32 = 1.5;
/// Maximum allowed orbit distance from the target point.
pub const MAX_DISTANCE: f32 = 40.0;

/// Default horizontal orbit angle in radians (45°).
pub const DEFAULT_YAW: f32 = core::f32::consts::FRAC_PI_4;
/// Default vertical pitch angle in radians (~25.8°).
pub const DEFAULT_PITCH: f32 = 0.45;
/// Default orbit distance from the target point.
pub const DEFAULT_DISTANCE: f32 = 8.0;
/// Default world-space focus point.
pub const DEFAULT_TARGET: [f32; 3] = [0.0, 0.0, 0.0];

/// Default orbit drag sensitivity (radians per pixel).
pub const DEFAULT_ORBIT_SENSITIVITY: f32 = 0.006;
/// Default pan drag sensitivity (world units per pixel per unit distance).
pub const DEFAULT_PAN_SENSITIVITY: f32 = 0.0015;
/// Default zoom sensitivity (exponential factor per scroll notch).
pub const DEFAULT_ZOOM_SENSITIVITY: f32 = 0.12;
/// Default exponential damping rate (higher converges faster).
pub const DEFAULT_DAMPING: f32 = 12.0;
/// Default auto-rotation angular velocity (radians per second).
pub const DEFAULT_AUTO_ROTATE_SPEED: f32 = 0.35;

/// Right-handed Y-up spherical orbit camera with smooth exponential damping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitCamera {
    /// Current smoothed horizontal angle in radians around the +Y axis.
    pub yaw: f32,
    /// Current smoothed elevation angle in radians, clamped to `[MIN_PITCH, MAX_PITCH]`.
    pub pitch: f32,
    /// Current smoothed distance from `target`, clamped to `[MIN_DISTANCE, MAX_DISTANCE]`.
    pub distance: f32,
    /// Current smoothed world-space focus point.
    pub target: [f32; 3],

    /// Desired undamped yaw interpolated toward during [`Self::update`].
    pub target_yaw: f32,
    /// Desired undamped pitch interpolated toward during [`Self::update`].
    pub target_pitch: f32,
    /// Desired undamped distance interpolated toward during [`Self::update`].
    pub target_distance: f32,
    /// Desired undamped focus point interpolated toward during [`Self::update`].
    pub desired_target: [f32; 3],

    /// When enabled, continuously advances `target_yaw` in [`Self::update`].
    pub auto_rotate: bool,
    /// Angular speed in radians/second used when `auto_rotate` is enabled.
    pub auto_rotate_speed: f32,
    /// Orbit sensitivity in radians per pixel.
    pub orbit_sensitivity: f32,
    /// Pan sensitivity scaled by `target_distance`.
    pub pan_sensitivity: f32,
    /// Exponential zoom sensitivity per wheel notch.
    pub zoom_sensitivity: f32,
    /// Exponential interpolation rate (1/seconds). Values `<= 0.0` snap immediately.
    pub damping: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self::new()
    }
}

impl OrbitCamera {
    /// Creates a new `OrbitCamera` initialized to the default pose and tuning values.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            yaw: DEFAULT_YAW,
            pitch: DEFAULT_PITCH,
            distance: DEFAULT_DISTANCE,
            target: DEFAULT_TARGET,
            target_yaw: DEFAULT_YAW,
            target_pitch: DEFAULT_PITCH,
            target_distance: DEFAULT_DISTANCE,
            desired_target: DEFAULT_TARGET,
            auto_rotate: false,
            auto_rotate_speed: DEFAULT_AUTO_ROTATE_SPEED,
            orbit_sensitivity: DEFAULT_ORBIT_SENSITIVITY,
            pan_sensitivity: DEFAULT_PAN_SENSITIVITY,
            zoom_sensitivity: DEFAULT_ZOOM_SENSITIVITY,
            damping: DEFAULT_DAMPING,
        }
    }

    /// Advances auto-rotation (if enabled) and smoothly interpolates current state
    /// toward the desired damped values using frame-rate-independent exponential decay.
    pub fn update(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }

        if self.auto_rotate && self.auto_rotate_speed.is_finite() {
            self.target_yaw += self.auto_rotate_speed * dt;
        }

        self.target_pitch = self.target_pitch.clamp(MIN_PITCH, MAX_PITCH);
        self.target_distance = self.target_distance.clamp(MIN_DISTANCE, MAX_DISTANCE);

        let alpha = if self.damping <= 0.0 || !self.damping.is_finite() {
            1.0
        } else {
            (1.0 - (-self.damping * dt).exp()).clamp(0.0, 1.0)
        };

        self.yaw = lerp(self.yaw, self.target_yaw, alpha);
        self.pitch = lerp(self.pitch, self.target_pitch, alpha).clamp(MIN_PITCH, MAX_PITCH);
        self.distance =
            lerp(self.distance, self.target_distance, alpha).clamp(MIN_DISTANCE, MAX_DISTANCE);
        self.target = [
            lerp(self.target[0], self.desired_target[0], alpha),
            lerp(self.target[1], self.desired_target[1], alpha),
            lerp(self.target[2], self.desired_target[2], alpha),
        ];
    }

    /// Applies a screen-space pointer drag delta to orbit the camera around its target.
    pub fn orbit_drag(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        self.target_yaw -= dx * self.orbit_sensitivity;
        self.target_pitch =
            (self.target_pitch + dy * self.orbit_sensitivity).clamp(MIN_PITCH, MAX_PITCH);
    }

    /// Pans the camera focus point in the view plane, scaled by distance so dragging
    /// feels consistent across zoom levels.
    pub fn pan_drag(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let scale = self.pan_sensitivity * self.target_distance;
        let right = right_vector(self.target_yaw);
        let up = up_vector(self.target_yaw, self.target_pitch);
        self.desired_target[0] += (-dx * right[0] + dy * up[0]) * scale;
        self.desired_target[1] += (-dx * right[1] + dy * up[1]) * scale;
        self.desired_target[2] += (-dx * right[2] + dy * up[2]) * scale;
    }

    /// Zooms the camera exponentially based on scroll wheel input.
    /// Positive `wheel` zooms in (reduces distance); negative zooms out.
    pub fn zoom(&mut self, wheel: f32) {
        if !wheel.is_finite() {
            return;
        }
        let exponent = (-wheel * self.zoom_sensitivity).clamp(-10.0, 10.0);
        let factor = exponent.exp();
        self.target_distance = (self.target_distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    /// Computes the current smoothed world-space eye position.
    #[must_use]
    pub fn eye_position(&self) -> [f32; 3] {
        let clamped_pitch = self.pitch.clamp(MIN_PITCH, MAX_PITCH);
        let clamped_distance = self.distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
        let cos_p = clamped_pitch.cos();
        let sin_p = clamped_pitch.sin();
        let cos_y = self.yaw.cos();
        let sin_y = self.yaw.sin();

        [
            self.target[0] + clamped_distance * cos_p * sin_y,
            self.target[1] + clamped_distance * sin_p,
            self.target[2] + clamped_distance * cos_p * cos_y,
        ]
    }

    /// Returns the unit forward direction vector from the eye toward `target`.
    #[must_use]
    pub fn forward(&self) -> [f32; 3] {
        let clamped_pitch = self.pitch.clamp(MIN_PITCH, MAX_PITCH);
        let cos_p = clamped_pitch.cos();
        let sin_p = clamped_pitch.sin();
        let cos_y = self.yaw.cos();
        let sin_y = self.yaw.sin();
        [-cos_p * sin_y, -sin_p, -cos_p * cos_y]
    }

    /// Returns the unit right vector perpendicular to `forward` and world +Y.
    #[must_use]
    pub fn right(&self) -> [f32; 3] {
        right_vector(self.yaw)
    }

    /// Returns the unit camera-local up vector (`right × forward`).
    #[must_use]
    pub fn up(&self) -> [f32; 3] {
        up_vector(self.yaw, self.pitch.clamp(MIN_PITCH, MAX_PITCH))
    }

    /// Immediately aligns the smoothed state with the desired target values.
    pub fn snap_to_target(&mut self) {
        self.target_pitch = self.target_pitch.clamp(MIN_PITCH, MAX_PITCH);
        self.target_distance = self.target_distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
        self.yaw = self.target_yaw;
        self.pitch = self.target_pitch;
        self.distance = self.target_distance;
        self.target = self.desired_target;
    }

    /// Resets both current and desired camera pose to the default values.
    pub fn reset(&mut self) {
        self.yaw = DEFAULT_YAW;
        self.pitch = DEFAULT_PITCH;
        self.distance = DEFAULT_DISTANCE;
        self.target = DEFAULT_TARGET;
        self.target_yaw = DEFAULT_YAW;
        self.target_pitch = DEFAULT_PITCH;
        self.target_distance = DEFAULT_DISTANCE;
        self.desired_target = DEFAULT_TARGET;
    }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn right_vector(yaw: f32) -> [f32; 3] {
    [yaw.cos(), 0.0, -yaw.sin()]
}

#[inline]
fn up_vector(yaw: f32, pitch: f32) -> [f32; 3] {
    let sin_p = pitch.sin();
    let cos_p = pitch.cos();
    let sin_y = yaw.sin();
    let cos_y = yaw.cos();
    [-sin_p * sin_y, cos_p, -sin_p * cos_y]
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-4;

    fn assert_approx(actual: f32, expected: f32, tol: f32) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    fn vec_len(v: [f32; 3]) -> f32 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    }

    fn vec_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn vec_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    #[test]
    fn defaults_are_valid() {
        let cam = OrbitCamera::default();
        assert_approx(cam.yaw, DEFAULT_YAW, EPS);
        assert_approx(cam.pitch, DEFAULT_PITCH, EPS);
        assert_approx(cam.distance, DEFAULT_DISTANCE, EPS);
        assert_eq!(cam.target, DEFAULT_TARGET);
        assert!(!cam.auto_rotate);
        let eye = cam.eye_position();
        assert_approx(vec_len(vec_sub(eye, cam.target)), DEFAULT_DISTANCE, EPS);
    }

    #[test]
    fn pitch_clamping() {
        let mut cam = OrbitCamera::new();
        cam.orbit_drag(0.0, 100_000.0);
        assert_approx(cam.target_pitch, MAX_PITCH, EPS);
        cam.update(10.0);
        assert!(cam.pitch <= MAX_PITCH);
        assert_approx(cam.pitch, MAX_PITCH, EPS);

        cam.orbit_drag(0.0, -200_000.0);
        assert_approx(cam.target_pitch, MIN_PITCH, EPS);
        cam.update(10.0);
        assert!(cam.pitch >= MIN_PITCH);
        assert_approx(cam.pitch, MIN_PITCH, EPS);

        // Direct out-of-range mutation is also clamped on update and eye_position.
        cam.pitch = 3.0;
        cam.target_pitch = 3.0;
        let eye = cam.eye_position();
        assert_approx(eye[1], cam.distance * MAX_PITCH.sin(), EPS);
        cam.update(0.016);
        assert!(cam.pitch <= MAX_PITCH);
        assert!(cam.target_pitch <= MAX_PITCH);
    }

    #[test]
    fn distance_clamping() {
        let mut cam = OrbitCamera::new();
        cam.zoom(10_000.0);
        assert!(cam.target_distance.is_finite());
        assert_approx(cam.target_distance, MIN_DISTANCE, EPS);
        cam.update(10.0);
        assert_approx(cam.distance, MIN_DISTANCE, EPS);

        cam.zoom(-10_000.0);
        assert!(cam.target_distance.is_finite());
        assert_approx(cam.target_distance, MAX_DISTANCE, EPS);
        cam.update(10.0);
        assert_approx(cam.distance, MAX_DISTANCE, EPS);

        // Zero wheel leaves target_distance unchanged.
        let before = cam.target_distance;
        cam.zoom(0.0);
        assert_approx(cam.target_distance, before, EPS);
    }

    #[test]
    fn orbit_math_cardinal_angles() {
        let mut cam = OrbitCamera::new();
        cam.target_yaw = 0.0;
        cam.target_pitch = 0.0;
        cam.target_distance = 10.0;
        cam.desired_target = [0.0, 0.0, 0.0];
        cam.snap_to_target();

        let eye = cam.eye_position();
        assert_approx(eye[0], 0.0, EPS);
        assert_approx(eye[1], 0.0, EPS);
        assert_approx(eye[2], 10.0, EPS);

        // +90° yaw places the camera on +X.
        cam.target_yaw = core::f32::consts::FRAC_PI_2;
        cam.snap_to_target();
        let eye = cam.eye_position();
        assert_approx(eye[0], 10.0, EPS);
        assert_approx(eye[1], 0.0, EPS);
        assert_approx(eye[2], 0.0, EPS);

        // +180° yaw places the camera on -Z.
        cam.target_yaw = core::f32::consts::PI;
        cam.snap_to_target();
        let eye = cam.eye_position();
        assert_approx(eye[0], 0.0, EPS);
        assert_approx(eye[1], 0.0, EPS);
        assert_approx(eye[2], -10.0, EPS);

        // Non-zero target translates eye position rigidly.
        cam.target_yaw = 0.5;
        cam.target_pitch = 0.7;
        cam.target_distance = 6.5;
        cam.desired_target = [3.0, -2.0, 4.0];
        cam.snap_to_target();
        let eye = cam.eye_position();
        assert_approx(vec_len(vec_sub(eye, cam.target)), 6.5, EPS);
    }

    #[test]
    fn basis_vectors_are_orthonormal() {
        let mut cam = OrbitCamera::new();
        for &yaw in &[0.0, 0.6, 1.57, -2.3, 4.1] {
            for &pitch in &[-1.4, -0.5, 0.0, 0.5, 1.4] {
                cam.yaw = yaw;
                cam.pitch = pitch;
                let f = cam.forward();
                let r = cam.right();
                let u = cam.up();
                assert_approx(vec_len(f), 1.0, EPS);
                assert_approx(vec_len(r), 1.0, EPS);
                assert_approx(vec_len(u), 1.0, EPS);
                assert_approx(vec_dot(f, r), 0.0, EPS);
                assert_approx(vec_dot(f, u), 0.0, EPS);
                assert_approx(vec_dot(r, u), 0.0, EPS);
            }
        }
    }

    #[test]
    fn smooth_convergence_and_framerate_independence() {
        let mut a = OrbitCamera::new();
        let mut b = OrbitCamera::new();

        a.orbit_drag(150.0, 40.0);
        a.zoom(2.0);
        a.pan_drag(30.0, -20.0);

        b.target_yaw = a.target_yaw;
        b.target_pitch = a.target_pitch;
        b.target_distance = a.target_distance;
        b.desired_target = a.desired_target;

        // Advance `a` in 60 small steps totaling 0.5s; advance `b` in one 0.5s step.
        let dt = 0.5 / 60.0;
        for _ in 0..60 {
            a.update(dt);
        }
        b.update(0.5);

        assert_approx(a.yaw, b.yaw, 1e-3);
        assert_approx(a.pitch, b.pitch, 1e-3);
        assert_approx(a.distance, b.distance, 1e-3);
        assert_approx(a.target[0], b.target[0], 1e-3);
        assert_approx(a.target[1], b.target[1], 1e-3);
        assert_approx(a.target[2], b.target[2], 1e-3);

        // Must be close to desired target, yet not prematurely overshot.
        assert!((a.yaw - a.target_yaw).abs() < 0.01);
        assert!((a.distance - a.target_distance).abs() < 0.02);

        // Advance further to converge within epsilon.
        for _ in 0..120 {
            a.update(dt);
        }
        assert_approx(a.yaw, a.target_yaw, EPS);
        assert_approx(a.pitch, a.target_pitch, EPS);
        assert_approx(a.distance, a.target_distance, EPS);
        assert_approx(a.target[0], a.desired_target[0], EPS);
        assert_approx(a.target[1], a.desired_target[1], EPS);
        assert_approx(a.target[2], a.desired_target[2], EPS);
    }

    #[test]
    fn auto_rotate_advances_yaw() {
        let mut cam = OrbitCamera::new();
        cam.auto_rotate = true;
        let initial_yaw = cam.yaw;
        let initial_target_yaw = cam.target_yaw;

        cam.update(0.5);
        assert_approx(
            cam.target_yaw,
            initial_target_yaw + cam.auto_rotate_speed * 0.5,
            EPS,
        );
        assert!(cam.yaw > initial_yaw);

        cam.auto_rotate = false;
        let frozen_target_yaw = cam.target_yaw;
        cam.update(0.5);
        assert_approx(cam.target_yaw, frozen_target_yaw, EPS);
    }

    #[test]
    fn pan_drag_moves_in_view_plane() {
        let mut cam = OrbitCamera::new();
        cam.target_yaw = 0.0;
        cam.target_pitch = 0.0;
        cam.target_distance = 10.0;
        cam.desired_target = [0.0, 0.0, 0.0];
        cam.snap_to_target();

        // At yaw=0, pitch=0: right=+X, up=+Y.
        cam.pan_drag(100.0, 50.0);
        let scale = cam.pan_sensitivity * 10.0;
        assert_approx(cam.desired_target[0], -100.0 * scale, EPS);
        assert_approx(cam.desired_target[1], 50.0 * scale, EPS);
        assert_approx(cam.desired_target[2], 0.0, EPS);
    }

    #[test]
    fn reset_restores_default_pose() {
        let mut cam = OrbitCamera::new();
        cam.orbit_drag(200.0, 80.0);
        cam.pan_drag(40.0, 20.0);
        cam.zoom(3.0);
        cam.update(0.25);

        cam.reset();
        assert_approx(cam.yaw, DEFAULT_YAW, EPS);
        assert_approx(cam.pitch, DEFAULT_PITCH, EPS);
        assert_approx(cam.distance, DEFAULT_DISTANCE, EPS);
        assert_eq!(cam.target, DEFAULT_TARGET);
        assert_approx(cam.target_yaw, DEFAULT_YAW, EPS);
        assert_approx(cam.target_pitch, DEFAULT_PITCH, EPS);
        assert_approx(cam.target_distance, DEFAULT_DISTANCE, EPS);
        assert_eq!(cam.desired_target, DEFAULT_TARGET);
    }

    #[test]
    fn non_finite_and_non_positive_inputs_are_ignored() {
        let mut cam = OrbitCamera::new();
        let snapshot = cam;

        cam.update(0.0);
        cam.update(-1.0);
        cam.update(f32::NAN);
        cam.update(f32::INFINITY);
        cam.orbit_drag(f32::NAN, 10.0);
        cam.orbit_drag(10.0, f32::INFINITY);
        cam.pan_drag(f32::NEG_INFINITY, 0.0);
        cam.zoom(f32::NAN);

        assert_eq!(cam, snapshot);
    }
}
