// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Smooth, frame-rate-independent UI animation helpers.
//!
//! All stateful animation functions persist their current values in
//! `ctx.current_window_mut().state_storage`, keyed by [`Id`], and advance using
//! `ctx.io.delta_time`. Zero heap allocations occur after a given key has been
//! inserted into window storage.

use crate::context::Context;
use crate::types::{Id, Vec2, Vec4, hash_data};

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn clamp01(t: f32) -> f32 {
    if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) }
}

#[inline]
fn safe_non_neg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn safe_dt(ctx: &Context) -> f32 {
    safe_non_neg(ctx.io.delta_time)
}

#[inline]
fn move_towards(current: f32, target: f32, max_delta: f32) -> f32 {
    let diff = target - current;
    if diff.abs() <= max_delta {
        target
    } else {
        current + diff.signum() * max_delta
    }
}

#[inline]
fn vec4_length(v: Vec4) -> f32 {
    (v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w).sqrt()
}

#[inline]
fn sub_key(id: Id, tag: &[u8]) -> Id {
    hash_data(tag, id.raw())
}

// ---------------------------------------------------------------------------
// Easing curves (inputs clamped to [0.0, 1.0])
// ---------------------------------------------------------------------------

/// Linear easing with input clamped to `[0.0, 1.0]`.
#[inline]
pub fn ease_linear(t: f32) -> f32 {
    clamp01(t)
}

/// Cubic ease-out curve (`1 - (1 - t)^3`), clamped to `[0.0, 1.0]`.
#[inline]
pub fn ease_out_cubic(t: f32) -> f32 {
    let t = clamp01(t);
    let inv = 1.0 - t;
    1.0 - inv * inv * inv
}

/// Quadratic ease-in-out curve, clamped to `[0.0, 1.0]`.
#[inline]
pub fn ease_in_out_quad(t: f32) -> f32 {
    let t = clamp01(t);
    if t < 0.5 {
        2.0 * t * t
    } else {
        let p = -2.0 * t + 2.0;
        1.0 - 0.5 * p * p
    }
}

/// Back ease-out curve with slight overshoot before settling at `1.0`.
///
/// The input `t` is clamped to `[0.0, 1.0]`; outputs briefly exceed `1.0`
/// around `t ≈ 0.78`.
#[inline]
pub fn ease_out_back(t: f32) -> f32 {
    const C1: f32 = 1.701_58;
    const C3: f32 = C1 + 1.0;
    let t = clamp01(t);
    let tm1 = t - 1.0;
    1.0 + C3 * tm1 * tm1 * tm1 + C1 * tm1 * tm1
}

// ---------------------------------------------------------------------------
// Stateful frame-rate-independent animations
// ---------------------------------------------------------------------------

/// Smoothly advances a scalar stored in the current window's `state_storage`
/// toward `target` at a constant rate of `speed` units per second.
///
/// On the first call for a given `id`, the stored value is initialized to
/// `target` so freshly created widgets do not jump from `0.0`.
pub fn animate_float(ctx: &mut Context, id: Id, target: f32, speed: f32) -> f32 {
    let dt = safe_dt(ctx);
    let max_delta = safe_non_neg(speed) * dt;
    let storage = &mut ctx.current_window_mut().state_storage;
    let raw = storage.get_float(id, target);
    let current = if raw.is_finite() { raw } else { target };
    let next = if !target.is_finite() {
        current
    } else {
        move_towards(current, target, max_delta)
    };
    storage.set_float(id, next);
    next
}

/// Smoothly decays a scalar stored in the current window's `state_storage`
/// toward `target` using frame-rate-independent exponential damping:
///
/// `next = current + (target - current) * (1 - exp(-lambda * dt))`.
///
/// Higher `lambda` values converge faster. On the first call for a given `id`,
/// the stored value is initialized to `target`.
pub fn animate_float_exp(ctx: &mut Context, id: Id, target: f32, lambda: f32) -> f32 {
    let dt = safe_dt(ctx);
    let rate = safe_non_neg(lambda);
    let storage = &mut ctx.current_window_mut().state_storage;
    let raw = storage.get_float(id, target);
    let current = if raw.is_finite() { raw } else { target };
    let next = if dt == 0.0 || rate == 0.0 || !target.is_finite() {
        current
    } else {
        let alpha = 1.0 - (-rate * dt).exp();
        current + (target - current) * alpha
    };
    storage.set_float(id, next);
    next
}

/// Smoothly advances a [`Vec2`] stored in the current window's `state_storage`
/// toward `target` along a straight line at `speed` units per second.
///
/// On the first call for a given `id`, the stored value is initialized to
/// `target`.
pub fn animate_vec2(ctx: &mut Context, id: Id, target: Vec2, speed: f32) -> Vec2 {
    let dt = safe_dt(ctx);
    let max_delta = safe_non_neg(speed) * dt;
    let kx = sub_key(id, b"anim.vec2.x");
    let ky = sub_key(id, b"anim.vec2.y");
    let storage = &mut ctx.current_window_mut().state_storage;

    let rx = storage.get_float(kx, f32::NAN);
    let ry = storage.get_float(ky, f32::NAN);
    let current = if rx.is_finite() && ry.is_finite() {
        Vec2::new(rx, ry)
    } else {
        target
    };

    let next = if !target.x.is_finite() || !target.y.is_finite() {
        current
    } else {
        let delta = target - current;
        let dist = delta.length();
        if dist <= max_delta || dist == 0.0 {
            target
        } else {
            current + delta * (max_delta / dist)
        }
    };

    storage.set_float(kx, next.x);
    storage.set_float(ky, next.y);
    next
}

/// Smoothly advances an RGBA [`Vec4`] color stored in the current window's
/// `state_storage` toward `target` at `speed` color units per second.
///
/// Both the target and returned channels are clamped to `[0.0, 1.0]`. On the
/// first call for a given `id`, the stored color is initialized to the clamped
/// `target`.
pub fn animate_color(ctx: &mut Context, id: Id, target: Vec4, speed: f32) -> Vec4 {
    let dt = safe_dt(ctx);
    let max_delta = safe_non_neg(speed) * dt;
    let target_finite = target.x.is_finite()
        && target.y.is_finite()
        && target.z.is_finite()
        && target.w.is_finite();
    let clamped_target = if target_finite {
        target.clamp(Vec4::ZERO, Vec4::ONE)
    } else {
        Vec4::ZERO
    };
    let kr = sub_key(id, b"anim.col.r");
    let kg = sub_key(id, b"anim.col.g");
    let kb = sub_key(id, b"anim.col.b");
    let ka = sub_key(id, b"anim.col.a");
    let storage = &mut ctx.current_window_mut().state_storage;

    let rr = storage.get_float(kr, f32::NAN);
    let rg = storage.get_float(kg, f32::NAN);
    let rb = storage.get_float(kb, f32::NAN);
    let ra = storage.get_float(ka, f32::NAN);
    let current = if rr.is_finite() && rg.is_finite() && rb.is_finite() && ra.is_finite() {
        Vec4::new(rr, rg, rb, ra).clamp(Vec4::ZERO, Vec4::ONE)
    } else {
        clamped_target
    };

    let next = if !target_finite {
        current
    } else {
        let delta = clamped_target - current;
        let dist = vec4_length(delta);
        if dist <= max_delta || dist == 0.0 {
            clamped_target
        } else {
            (current + delta * (max_delta / dist)).clamp(Vec4::ZERO, Vec4::ONE)
        }
    };

    storage.set_float(kr, next.x);
    storage.set_float(kg, next.y);
    storage.set_float(kb, next.z);
    storage.set_float(ka, next.w);
    next
}

/// Smoothly animates a normalized hover factor in `[0.0, 1.0]` stored in the
/// current window's `state_storage`.
///
/// Unlike [`animate_float`], an unseen `id` starts at `0.0` so widgets that
/// begin hovered fade in smoothly.
pub fn animate_hover(ctx: &mut Context, id: Id, hovered: bool, speed: f32) -> f32 {
    let target = if hovered { 1.0 } else { 0.0 };
    let dt = safe_dt(ctx);
    let max_delta = safe_non_neg(speed) * dt;
    let storage = &mut ctx.current_window_mut().state_storage;
    let raw = storage.get_float(id, 0.0);
    let current = if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let next = move_towards(current, target, max_delta).clamp(0.0, 1.0);
    storage.set_float(id, next);
    next
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::hash_str;

    fn assert_approx(actual: f32, expected: f32, eps: f32, msg: &str) {
        assert!(
            (actual - expected).abs() <= eps,
            "{msg}: expected {expected}, got {actual} (eps {eps})"
        );
    }

    fn setup_ctx_with_window(dt: f32) -> Context {
        let mut ctx = Context::new();
        ctx.io.delta_time = dt;
        ctx.new_frame();
        ctx.io.delta_time = dt;
        assert!(ctx.begin("AnimTest"));
        ctx
    }

    fn step_frame(ctx: &mut Context, dt: f32) {
        ctx.end();
        ctx.end_frame();
        ctx.io.delta_time = dt;
        ctx.new_frame();
        ctx.io.delta_time = dt;
        assert!(ctx.begin("AnimTest"));
    }

    #[test]
    fn easing_clamping_and_endpoints() {
        // Out-of-range clamping (including infinities and NaN)
        for &t in &[-10.0, -0.001, 0.0, f32::NEG_INFINITY, f32::NAN] {
            assert_approx(ease_linear(t), 0.0, 1e-6, "ease_linear low clamp");
            assert_approx(ease_out_cubic(t), 0.0, 1e-6, "ease_out_cubic low clamp");
            assert_approx(ease_in_out_quad(t), 0.0, 1e-6, "ease_in_out_quad low clamp");
            assert_approx(ease_out_back(t), 0.0, 1e-6, "ease_out_back low clamp");
        }
        for &t in &[1.0, 1.001, 10.0, f32::INFINITY] {
            assert_approx(ease_linear(t), 1.0, 1e-6, "ease_linear high clamp");
            assert_approx(ease_out_cubic(t), 1.0, 1e-6, "ease_out_cubic high clamp");
            assert_approx(
                ease_in_out_quad(t),
                1.0,
                1e-6,
                "ease_in_out_quad high clamp",
            );
            assert_approx(ease_out_back(t), 1.0, 1e-6, "ease_out_back high clamp");
        }

        // Known midpoint values
        assert_approx(ease_linear(0.5), 0.5, 1e-6, "ease_linear mid");
        assert_approx(ease_out_cubic(0.5), 0.875, 1e-6, "ease_out_cubic mid");
        assert_approx(ease_in_out_quad(0.5), 0.5, 1e-6, "ease_in_out_quad mid");
        assert_approx(ease_in_out_quad(0.25), 0.125, 1e-6, "ease_in_out_quad q1");
        assert_approx(ease_in_out_quad(0.75), 0.875, 1e-6, "ease_in_out_quad q3");

        // ease_out_back overshoots above 1.0 before settling
        assert!(ease_out_back(0.75) > 1.0, "ease_out_back should overshoot");
    }

    #[test]
    fn animate_float_convergence_and_dt_zero() {
        let mut ctx = setup_ctx_with_window(1.0 / 60.0);
        let id = hash_str(b"float_anim", 0);

        // First call initializes to target
        let v0 = animate_float(&mut ctx, id, 0.0, 2.0);
        assert_approx(v0, 0.0, 1e-6, "initial float");

        // dt = 0 leaves value strictly invariant
        ctx.io.delta_time = 0.0;
        let v_frozen = animate_float(&mut ctx, id, 10.0, 2.0);
        assert_approx(v_frozen, 0.0, 1e-6, "dt=0 invariance");

        // Negative dt also leaves value invariant
        ctx.io.delta_time = -0.5;
        let v_neg = animate_float(&mut ctx, id, 10.0, 2.0);
        assert_approx(v_neg, 0.0, 1e-6, "negative dt invariance");

        // Frame-rate independence: 15 steps of 1/60s at speed 2.0 moves by 0.5
        let mut v = 0.0;
        for _ in 0..15 {
            step_frame(&mut ctx, 1.0 / 60.0);
            v = animate_float(&mut ctx, id, 1.0, 2.0);
        }
        assert_approx(v, 0.5, 1e-4, "quarter-second linear step");

        // Converges exactly to target without overshoot
        for _ in 0..30 {
            step_frame(&mut ctx, 1.0 / 60.0);
            v = animate_float(&mut ctx, id, 1.0, 2.0);
        }
        assert_approx(v, 1.0, 1e-6, "exact convergence");

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn animate_float_exp_frame_rate_independent_and_dt_zero() {
        let mut ctx_fine = setup_ctx_with_window(1.0 / 60.0);
        let mut ctx_coarse = setup_ctx_with_window(1.0);
        let id = hash_str(b"exp_anim", 0);

        assert_approx(animate_float_exp(&mut ctx_fine, id, 0.0, 6.0), 0.0, 1e-6, "init fine");
        assert_approx(
            animate_float_exp(&mut ctx_coarse, id, 0.0, 6.0),
            0.0,
            1e-6,
            "init coarse",
        );

        // dt = 0 invariance
        ctx_fine.io.delta_time = 0.0;
        assert_approx(
            animate_float_exp(&mut ctx_fine, id, 1.0, 6.0),
            0.0,
            1e-6,
            "exp dt=0 invariance",
        );

        let mut v_fine = 0.0;
        for _ in 0..60 {
            step_frame(&mut ctx_fine, 1.0 / 60.0);
            v_fine = animate_float_exp(&mut ctx_fine, id, 1.0, 6.0);
        }

        step_frame(&mut ctx_coarse, 1.0);
        let v_coarse = animate_float_exp(&mut ctx_coarse, id, 1.0, 6.0);

        assert_approx(v_fine, v_coarse, 1e-4, "exp framerate independence");
        assert_approx(v_fine, 1.0 - (-6.0_f32).exp(), 1e-4, "exp exact formula");

        // Long convergence approaches target closely
        for _ in 0..180 {
            step_frame(&mut ctx_fine, 1.0 / 60.0);
            v_fine = animate_float_exp(&mut ctx_fine, id, 1.0, 6.0);
        }
        assert_approx(v_fine, 1.0, 1e-5, "exp convergence");

        ctx_fine.end();
        ctx_fine.end_frame();
        ctx_coarse.end();
        ctx_coarse.end_frame();
    }

    #[test]
    fn animate_vec2_convergence_and_dt_zero() {
        let mut ctx = setup_ctx_with_window(0.25);
        let id = hash_str(b"vec2_anim", 0);

        let start = Vec2::ZERO;
        let target = Vec2::new(3.0, 4.0); // distance = 5.0
        let v0 = animate_vec2(&mut ctx, id, start, 2.0);
        assert_approx(v0.x, 0.0, 1e-6, "vec2 init x");
        assert_approx(v0.y, 0.0, 1e-6, "vec2 init y");

        // dt = 0 invariance
        ctx.io.delta_time = 0.0;
        let frozen = animate_vec2(&mut ctx, id, target, 2.0);
        assert_approx(frozen.x, 0.0, 1e-6, "vec2 dt=0 x");
        assert_approx(frozen.y, 0.0, 1e-6, "vec2 dt=0 y");

        // 0.5s at speed 2.0 moves distance 1.0 along (3/5, 4/5)
        step_frame(&mut ctx, 0.5);
        let mid = animate_vec2(&mut ctx, id, target, 2.0);
        assert_approx(mid.x, 0.6, 1e-5, "vec2 mid x");
        assert_approx(mid.y, 0.8, 1e-5, "vec2 mid y");

        // Reaches target exactly after remaining distance
        step_frame(&mut ctx, 5.0);
        let done = animate_vec2(&mut ctx, id, target, 2.0);
        assert_approx(done.x, 3.0, 1e-6, "vec2 done x");
        assert_approx(done.y, 4.0, 1e-6, "vec2 done y");

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn animate_color_clamping_convergence_and_dt_zero() {
        let mut ctx = setup_ctx_with_window(0.1);
        let id = hash_str(b"color_anim", 0);

        // Out-of-range initial target is clamped to [0, 1]
        let c0 = animate_color(&mut ctx, id, Vec4::new(-0.5, 0.0, 0.0, 2.0), 1.0);
        assert_approx(c0.x, 0.0, 1e-6, "color clamp low r");
        assert_approx(c0.w, 1.0, 1e-6, "color clamp high a");

        // dt = 0 invariance
        let target = Vec4::new(1.0, 0.0, 0.0, 1.0);
        ctx.io.delta_time = 0.0;
        let frozen = animate_color(&mut ctx, id, target, 1.0);
        assert_approx(frozen.x, 0.0, 1e-6, "color dt=0 r");

        // Moves halfway in 0.5s at speed 1.0 (total distance = 1.0)
        step_frame(&mut ctx, 0.5);
        let mid = animate_color(&mut ctx, id, target, 1.0);
        assert_approx(mid.x, 0.5, 1e-5, "color mid r");
        assert_approx(mid.w, 1.0, 1e-5, "color mid a");

        // Converges to target
        step_frame(&mut ctx, 2.0);
        let done = animate_color(&mut ctx, id, target, 1.0);
        assert_approx(done.x, 1.0, 1e-6, "color done r");
        assert_approx(done.y, 0.0, 1e-6, "color done g");
        assert_approx(done.z, 0.0, 1e-6, "color done b");
        assert_approx(done.w, 1.0, 1e-6, "color done a");

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn animate_hover_and_storage_persistence() {
        let mut ctx = setup_ctx_with_window(0.25);
        let id = hash_str(b"hover_btn", 0);

        // First call while hovered starts from 0.0 and advances toward 1.0
        let h1 = animate_hover(&mut ctx, id, true, 2.0);
        assert_approx(h1, 0.5, 1e-5, "hover fade in");

        // Persisted directly in window state_storage keyed by `id`
        let stored = ctx.current_window().state_storage.get_float(id, -1.0);
        assert_approx(stored, 0.5, 1e-5, "storage persisted value");

        // dt = 0 leaves persisted value unchanged
        ctx.io.delta_time = 0.0;
        let h_frozen = animate_hover(&mut ctx, id, false, 2.0);
        assert_approx(h_frozen, 0.5, 1e-5, "hover dt=0 invariance");

        // Persists across frame boundaries and clamps at 1.0
        step_frame(&mut ctx, 1.0);
        let h_full = animate_hover(&mut ctx, id, true, 2.0);
        assert_approx(h_full, 1.0, 1e-6, "hover clamp high");

        // Fades back out and clamps at 0.0
        step_frame(&mut ctx, 0.25);
        let h_down = animate_hover(&mut ctx, id, false, 2.0);
        assert_approx(h_down, 0.5, 1e-5, "hover fade out mid");

        step_frame(&mut ctx, 1.0);
        let h_zero = animate_hover(&mut ctx, id, false, 2.0);
        assert_approx(h_zero, 0.0, 1e-6, "hover clamp low");

        let stored_after = ctx.current_window().state_storage.get_float(id, -1.0);
        assert_approx(stored_after, 0.0, 1e-6, "storage persisted after fade out");

        ctx.end();
        ctx.end_frame();
    }
}
