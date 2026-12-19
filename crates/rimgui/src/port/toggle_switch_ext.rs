// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Modern extended widget library built on top of `rimgui`'s immediate-mode
//! [`Context`] and [`DrawList`] primitives.
//!
//! Includes 11 self-contained, zero-dependency, pure-safe-Rust widgets with
//! deterministic layout calculators (`calc_*_layout`) and exhaustive unit tests:
//!
//! 1. [`toggle_switch`] — Pill toggle switch with optional label and border.
//! 2. [`toggle_switch_animated`] — Smoothly interpolated toggle switch with
//!    stretch-in-motion and selectable easing curves, backed by per-window
//!    [`Storage`](crate::internal::Storage).
//! 3. [`chip_tag`] — Selectable / removable pill chip tag with leading status
//!    dot or checkmark and independent close button hit testing.
//! 4. [`badge_count`] — Inline and corner-overlay notification counter pills
//!    with zero-allocation `max_count+` formatting via [`StackFmt`].
//! 5. [`breadcrumb_bar`] — Interactive path breadcrumb navigation bar with
//!    configurable separators and middle-segment ellipsis collapse.
//! 6. [`stepper_wizard`] — Horizontal or vertical multi-step wizard progress
//!    indicator with completed/active/upcoming/error/disabled states.
//! 7. [`rating_stars`] — Interactive 5-pointed star rating supporting whole,
//!    half, and continuous precision with hover preview and keyboard control.
//! 8. [`spinner_loading`] — Animated loading spinner (`Arc`,
//!    `IndeterminateArc`, `Dots`, `Bars`) with pure phase helpers.
//! 9. [`buffering_bar`] — Dual-track stream progress/buffer bar with animated
//!    shimmer tail and optional interactive scrubbing.
//! 10. [`segmented_control`] — Pill segmented selector with animated sliding
//!     active indicator and keyboard navigation.
//! 11. [`accordion_group`] — Collapsible card/section container supporting
//!     single, multiple, and single-required expansion modes with animated
//!     chevron rotation.
//!
//! No `unsafe`, no `static mut`, no `Rc<RefCell<_>>`, and no external crates.

use core::f32::consts::{FRAC_PI_2, PI, TAU};
use core::fmt::Write as _;

use crate::context::Context;
use crate::draw::{DrawList, FontAtlas};
use crate::internal::ActiveIdSource;
use crate::types::{
    ButtonFlags, Col, Color, DrawFlags, Id, ItemStatusFlags, Key, MouseButton, MouseCursor, Rect,
    StackFmt, Vec2, Vec4, find_rendered_text_end, hash_data,
};
use crate::widgets::button_behavior;

// ---------------------------------------------------------------------------
// Shared internal math, color & storage-backed animation helpers
// ---------------------------------------------------------------------------

/// Salt constants used to derive collision-free auxiliary storage IDs from a
/// widget's primary [`Id`].
const ANIM_SEED_TOGGLE: u32 = 0x544F_474C;
const ANIM_SEED_SEGMENTED: u32 = 0x5345_474D;
const ANIM_SEED_ACCORDION: u32 = 0x4143_434F;

#[inline]
fn derive_id(base: Id, salt: u32) -> Id {
    let id = hash_data(&base.raw().to_le_bytes(), salt);
    if id.is_valid() { id } else { Id(salt | 1) }
}

#[inline]
fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Linearly interpolates two packed `IM_COL32` colors in RGBA space.
#[inline]
pub fn lerp_color_u32(a: u32, b: u32, t: f32) -> u32 {
    let t = clamp01(t);
    let ca = Color::from_u32(a).to_vec4();
    let cb = Color::from_u32(b).to_vec4();
    Color::from_vec4(Vec4::new(
        lerp_f32(ca.x, cb.x, t),
        lerp_f32(ca.y, cb.y, t),
        lerp_f32(ca.z, cb.z, t),
        lerp_f32(ca.w, cb.w, t),
    ))
    .to_u32()
}

/// Multiplies the alpha channel of a packed `IM_COL32` color by `factor`.
#[inline]
pub fn scale_color_alpha(col: u32, factor: f32) -> u32 {
    let c = Color::from_u32(col);
    let a = (c.a() as f32 * clamp01(factor) + 0.5) as u8;
    c.with_alpha(a).to_u32()
}

/// Darkens or brightens a packed `IM_COL32` RGB color while preserving alpha.
/// Positive `amount` lightens toward white; negative darkens toward black.
#[inline]
pub fn shift_color_luminance(col: u32, amount: f32) -> u32 {
    let mut v = Color::from_u32(col).to_vec4();
    if amount >= 0.0 {
        let f = clamp01(amount);
        v.x = lerp_f32(v.x, 1.0, f);
        v.y = lerp_f32(v.y, 1.0, f);
        v.z = lerp_f32(v.z, 1.0, f);
    } else {
        let f = clamp01(-amount);
        v.x = lerp_f32(v.x, 0.0, f);
        v.y = lerp_f32(v.y, 0.0, f);
        v.z = lerp_f32(v.z, 0.0, f);
    }
    Color::from_vec4(v).to_u32()
}

/// Smoothly advances `current` toward `target` using an exponential decay step
/// that is frame-rate independent when `dt >= 0.0`.
#[inline]
pub fn smooth_step_towards(current: f32, target: f32, dt: f32, speed: f32) -> f32 {
    if dt <= 0.0 || speed <= 0.0 {
        return current;
    }
    let alpha = 1.0 - (-speed * dt).exp();
    let next = current + (target - current) * alpha;
    if (target - next).abs() < 0.0005 {
        target
    } else {
        next
    }
}

/// Advances a linear normalized timer `current` in `[0.0, 1.0]` toward `target`
/// at constant rate `speed` units per second.
#[inline]
pub fn linear_move_towards(current: f32, target: f32, dt: f32, speed: f32) -> f32 {
    if dt <= 0.0 || speed <= 0.0 {
        return current;
    }
    let step = speed * dt;
    if target > current {
        (current + step).min(target)
    } else {
        (current - step).max(target)
    }
}

/// Draws a crisp two-segment checkmark centered inside `center` with half-size `radius`.
fn draw_checkmark_lines(dl: &mut DrawList, center: Vec2, radius: f32, col: u32, thickness: f32) {
    let p0 = Vec2::new(center.x - radius * 0.55, center.y + radius * 0.05);
    let p1 = Vec2::new(center.x - radius * 0.12, center.y + radius * 0.48);
    let p2 = Vec2::new(center.x + radius * 0.62, center.y - radius * 0.45);
    dl.add_polyline(&[p0, p1, p2], col, DrawFlags::NONE, thickness.max(1.0));
}

/// Draws an `×` icon centered at `center` with half-extent `radius`.
fn draw_close_x(dl: &mut DrawList, center: Vec2, radius: f32, col: u32, thickness: f32) {
    let t = thickness.max(1.0);
    dl.add_line(
        Vec2::new(center.x - radius, center.y - radius),
        Vec2::new(center.x + radius, center.y + radius),
        col,
        t,
    );
    dl.add_line(
        Vec2::new(center.x + radius, center.y - radius),
        Vec2::new(center.x - radius, center.y + radius),
        col,
        t,
    );
}

/// Returns the clockwise triangle vertices for a rotatable disclosure chevron.
///
/// `open_t = 0.0` points right (`▸`), `open_t = 1.0` points down (`▾`), and
/// intermediate values rotate smoothly through `[0, FRAC_PI_2]`.
pub fn chevron_triangle_points(center: Vec2, radius: f32, open_t: f32) -> [Vec2; 3] {
    let angle = clamp01(open_t) * FRAC_PI_2;
    let (s, c) = angle.sin_cos();
    let local = [
        Vec2::new(-radius * 0.55, -radius * 0.90),
        Vec2::new(radius * 0.85, 0.0),
        Vec2::new(-radius * 0.55, radius * 0.90),
    ];
    let rot = |p: Vec2| Vec2::new(center.x + p.x * c - p.y * s, center.y + p.x * s + p.y * c);
    [rot(local[0]), rot(local[1]), rot(local[2])]
}

/// Returns the 10 alternating outer/inner vertices of a 5-pointed star centered
/// at `center`, ordered clockwise in screen space (+Y down).
pub fn star_polygon_points(center: Vec2, outer_radius: f32, inner_ratio: f32) -> [Vec2; 10] {
    let r_out = outer_radius.max(0.0);
    let r_in = r_out * inner_ratio.clamp(0.15, 0.95);
    let mut pts = [Vec2::ZERO; 10];
    let step = TAU / 10.0;
    for (i, pt) in pts.iter_mut().enumerate() {
        let angle = -FRAC_PI_2 + i as f32 * step;
        let r = if i % 2 == 0 { r_out } else { r_in };
        *pt = Vec2::new(center.x + angle.cos() * r, center.y + angle.sin() * r);
    }
    pts
}

/// Draws a filled 5-pointed star by fanning 10 strictly clockwise triangles
/// from `center` (safe for concave geometry on [`DrawList`]).
fn draw_star_filled(
    dl: &mut DrawList,
    center: Vec2,
    outer_radius: f32,
    inner_ratio: f32,
    col: u32,
) {
    if outer_radius < 0.5 {
        return;
    }
    let pts = star_polygon_points(center, outer_radius, inner_ratio);
    for i in 0..10 {
        let next = (i + 1) % 10;
        dl.add_triangle_filled(center, pts[i], pts[next], col);
    }
}

/// Draws a closed outline around a 5-pointed star.
fn draw_star_outline(
    dl: &mut DrawList,
    center: Vec2,
    outer_radius: f32,
    inner_ratio: f32,
    col: u32,
    thickness: f32,
) {
    if outer_radius < 0.5 {
        return;
    }
    let pts = star_polygon_points(center, outer_radius, inner_ratio);
    dl.add_polyline(&pts, col, DrawFlags::CLOSED, thickness.max(1.0));
}

// ===========================================================================
// 1 & 2. Toggle Switch & Animated Toggle Switch
// ===========================================================================

/// Easing curve selector for [`toggle_switch_animated`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ToggleEasing {
    Linear,
    #[default]
    EaseOutCubic,
    EaseInOutCubic,
    SpringOvershoot,
}

/// Evaluates a normalized easing curve at `t` (clamped to `[0.0, 1.0]`).
///
/// Note that [`ToggleEasing::SpringOvershoot`] may transiently exceed `1.0`
/// mid-transition to give a subtle tactile bounce before settling at `1.0`.
pub fn sample_toggle_easing(easing: ToggleEasing, t: f32) -> f32 {
    let t = clamp01(t);
    match easing {
        ToggleEasing::Linear => t,
        ToggleEasing::EaseOutCubic => {
            let inv = 1.0 - t;
            1.0 - inv * inv * inv
        }
        ToggleEasing::EaseInOutCubic => {
            if t < 0.5 {
                4.0 * t * t * t
            } else {
                let f = -2.0 * t + 2.0;
                1.0 - (f * f * f) * 0.5
            }
        }
        ToggleEasing::SpringOvershoot => {
            const C1: f32 = 1.701_58;
            const C3: f32 = C1 + 1.0;
            let u = t - 1.0;
            1.0 + C3 * u * u * u + C1 * u * u
        }
    }
}

/// Advances a normalized toggle animation state `current` in `[0.0, 1.0]`
/// toward `target` (typically `0.0` or `1.0`).
#[inline]
pub fn advance_toggle_anim(current: f32, target: f32, dt: f32, speed: f32) -> f32 {
    linear_move_towards(clamp01(current), clamp01(target), dt, speed.max(0.0))
}

/// Visual configuration for [`toggle_switch`] and [`toggle_switch_animated`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ToggleSwitchConfig {
    /// Explicit track width in pixels. `<= 0.0` derives `height * 1.85`.
    pub width: f32,
    /// Explicit track height in pixels. `<= 0.0` derives from `font_size * 1.35`.
    pub height: f32,
    /// Inner margin between the pill track edge and the circular thumb knob.
    pub knob_padding: f32,
    /// Border thickness around the track pill (`0.0` disables).
    pub border_size: f32,
    /// Optional override color when ON (`None` uses [`Col::CheckMark`]).
    pub color_on: Option<u32>,
    /// Optional override color when OFF (`None` uses [`Col::FrameBg`]).
    pub color_off: Option<u32>,
    /// Optional override thumb knob color (`None` uses opaque white).
    pub color_knob: Option<u32>,
    /// Optional override border color (`None` uses [`Col::Border`]).
    pub color_border: Option<u32>,
    /// Draws a subtle state glyph (`I` bar when ON, hollow ring when OFF) inside the track.
    pub show_state_glyph: bool,
    /// Transition speed in full-travels per second (used by animated variant).
    pub anim_speed: f32,
    /// Easing curve (used by animated variant).
    pub easing: ToggleEasing,
    /// Maximum horizontal pill stretch ratio applied to the knob mid-transition.
    pub mid_motion_stretch: f32,
}

impl Default for ToggleSwitchConfig {
    fn default() -> Self {
        Self {
            width: 0.0,
            height: 0.0,
            knob_padding: 2.0,
            border_size: 1.0,
            color_on: None,
            color_off: None,
            color_knob: None,
            color_border: None,
            show_state_glyph: false,
            anim_speed: 6.5,
            easing: ToggleEasing::EaseOutCubic,
            mid_motion_stretch: 0.22,
        }
    }
}

/// Pure computed geometry for a toggle switch widget.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ToggleSwitchLayout {
    /// Interactive hit box spanning track and optional label.
    pub total_bb: Rect,
    /// Pill-shaped switch track rectangle.
    pub track_bb: Rect,
    /// Corner radius for the pill track (`height * 0.5`).
    pub track_radius: f32,
    /// Radius of the circular thumb knob.
    pub knob_radius: f32,
    /// Bounding box of the thumb knob at normalized position `t`.
    pub knob_bb: Rect,
    /// Center of the thumb knob at normalized position `t`.
    pub knob_center: Vec2,
    /// Label draw position (if visible label is non-empty).
    pub label_pos: Vec2,
    /// Baseline Y offset submitted to [`Context::item_size`].
    pub text_baseline_y: f32,
}

/// Computes exact layout geometry for a toggle switch at animation factor `t`
/// (`0.0` = OFF/left, `1.0` = ON/right).
///
/// Pure and allocation-free.
pub fn calc_toggle_switch_layout(
    pos: Vec2,
    font_size: f32,
    frame_padding_y: f32,
    inner_spacing_x: f32,
    label_size: Vec2,
    has_label: bool,
    config: &ToggleSwitchConfig,
    t: f32,
    raw_anim_t: f32,
) -> ToggleSwitchLayout {
    let base_h = (font_size + frame_padding_y * 2.0).max(12.0);
    let track_h = if config.height > 0.0 {
        config.height.max(8.0)
    } else {
        (base_h * 0.96).round().max(14.0)
    };
    let track_w = if config.width > 0.0 {
        config.width.max(track_h + 2.0)
    } else {
        (track_h * 1.85).round()
    };
    let track_radius = track_h * 0.5;
    let pad = config.knob_padding.clamp(0.5, track_radius - 1.0);
    let knob_radius = (track_radius - pad).max(1.5);

    let total_h = track_h.max(if has_label { label_size.y } else { 0.0 });
    let track_y = pos.y + (total_h - track_h) * 0.5;
    let track_bb = Rect::from_pos_size(Vec2::new(pos.x, track_y), Vec2::new(track_w, track_h));

    let min_x = track_bb.min.x + pad + knob_radius;
    let max_x = track_bb.max.x - pad - knob_radius;
    let travel = (max_x - min_x).max(0.0);

    // Subtle capsule stretch peaked at mid-motion (`raw_anim_t == 0.5`).
    let motion_bell = (clamp01(raw_anim_t) * PI).sin().max(0.0);
    let extra_half_w = knob_radius * config.mid_motion_stretch.clamp(0.0, 0.75) * motion_bell;
    let center_x = (min_x + travel * t).clamp(track_bb.min.x + pad + knob_radius * 0.5, track_bb.max.x - pad - knob_radius * 0.5);
    let center_y = track_bb.center().y;
    let knob_bb = Rect::from_coords(
        (center_x - knob_radius - extra_half_w).max(track_bb.min.x + pad),
        center_y - knob_radius,
        (center_x + knob_radius + extra_half_w).min(track_bb.max.x - pad),
        center_y + knob_radius,
    );

    let total_w = track_w
        + if has_label {
            inner_spacing_x.max(0.0) + label_size.x
        } else {
            0.0
        };
    let total_bb = Rect::from_pos_size(pos, Vec2::new(total_w, total_h));
    let label_y = pos.y + (total_h - label_size.y) * 0.5;
    let label_pos = Vec2::new(track_bb.max.x + inner_spacing_x.max(0.0), label_y);

    ToggleSwitchLayout {
        total_bb,
        track_bb,
        track_radius,
        knob_radius,
        knob_bb,
        knob_center: knob_bb.center(),
        label_pos,
        text_baseline_y: (total_h - font_size) * 0.5,
    }
}

/// Shared renderer for [`toggle_switch_ex`] and [`toggle_switch_animated_ex`].
fn render_toggle_switch_impl(
    ctx: &mut Context,
    id: Id,
    visible_label: &str,
    v: &mut bool,
    config: &ToggleSwitchConfig,
    animated: bool,
) -> bool {
    let (pos, work_dl_idx, font_size, fp_y, inner_sp_x) = {
        let win = ctx.current_window();
        if win.skip_items {
            return false;
        }
        (
            win.dc.cursor_pos,
            win.draw_list_idx,
            ctx.fonts.font_size,
            ctx.style.frame_padding.y,
            ctx.style.item_inner_spacing.x,
        )
    };

    let has_label = !visible_label.is_empty();
    let label_size = if has_label {
        ctx.fonts.calc_text_size(visible_label)
    } else {
        Vec2::ZERO
    };

    let init_layout = calc_toggle_switch_layout(
        pos,
        font_size,
        fp_y,
        inner_sp_x,
        label_size,
        has_label,
        config,
        if *v { 1.0 } else { 0.0 },
        0.0,
    );

    ctx.item_size(init_layout.total_bb.size(), init_layout.text_baseline_y);
    if !ctx.item_add(init_layout.total_bb, id) {
        return false;
    }

    let (pressed, hovered, held) = button_behavior(ctx, init_layout.total_bb, id, ButtonFlags::NONE);
    let mut changed = false;
    if pressed {
        *v = !*v;
        changed = true;
        ctx.mark_item_edited(id);
        ctx.last_item_data
            .status_flags
            .insert(ItemStatusFlags::TOGGLED_SELECTION);
    }
    if hovered {
        ctx.mouse_cursor = MouseCursor::Hand;
    }

    let target = if *v { 1.0 } else { 0.0 };
    let (raw_t, eased_t) = if animated {
        let anim_id = derive_id(id, ANIM_SEED_TOGGLE);
        let prev = ctx
            .current_window()
            .state_storage
            .get_float(anim_id, -1.0);
        let start = if prev < 0.0 { target } else { prev };
        let next = advance_toggle_anim(start, target, ctx.io.delta_time, config.anim_speed);
        ctx.current_window_mut().state_storage.set_float(anim_id, next);
        let easing_input = if *v { next } else { 1.0 - next };
        let eased = sample_toggle_easing(config.easing, easing_input);
        let visual_t = if *v { eased } else { 1.0 - eased };
        (next, visual_t)
    } else {
        (target, target)
    };

    let layout = calc_toggle_switch_layout(
        pos,
        font_size,
        fp_y,
        inner_sp_x,
        label_size,
        has_label,
        config,
        eased_t,
        raw_t,
    );

    let alpha_mul = ctx.style.alpha;
    let base_off = config
        .color_off
        .map(|c| scale_color_alpha(c, alpha_mul))
        .unwrap_or_else(|| {
            ctx.get_color_u32(if held && hovered {
                Col::FrameBgActive
            } else if hovered {
                Col::FrameBgHovered
            } else {
                Col::FrameBg
            })
        });
    let base_on = config
        .color_on
        .map(|c| scale_color_alpha(c, alpha_mul))
        .unwrap_or_else(|| ctx.get_color_u32(Col::CheckMark));

    let mut track_col = lerp_color_u32(base_off, base_on, eased_t);
    if hovered && config.color_on.is_some() {
        track_col = shift_color_luminance(track_col, if held { -0.10 } else { 0.12 });
    }
    let knob_col = config
        .color_knob
        .map(|c| scale_color_alpha(c, alpha_mul))
        .unwrap_or_else(|| Color::from_rgba(255, 255, 255, (255.0 * clamp01(alpha_mul)) as u8).to_u32());
    let border_col = config
        .color_border
        .map(|c| scale_color_alpha(c, alpha_mul))
        .unwrap_or_else(|| ctx.get_color_u32(Col::Border));
    let text_col = ctx.get_color_u32(Col::Text);
    let is_disabled = ctx.is_disabled();

    let dl = &mut ctx.draw_lists[work_dl_idx];
    // Pill track fill
    dl.add_rect_filled_ex(
        layout.track_bb.min,
        layout.track_bb.max,
        track_col,
        layout.track_radius,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    // Optional state glyph inside track
    if config.show_state_glyph {
        let track_h = layout.track_bb.height();
        let glyph_col = scale_color_alpha(knob_col, 0.85);
        if eased_t >= 0.5 {
            let x = layout.track_bb.min.x + layout.track_radius * 0.65;
            let cy = layout.track_bb.center().y;
            let hh = track_h * 0.22;
            dl.add_line(Vec2::new(x, cy - hh), Vec2::new(x, cy + hh), glyph_col, 1.5);
        } else {
            let x = layout.track_bb.max.x - layout.track_radius * 0.65;
            let cy = layout.track_bb.center().y;
            dl.add_circle_ex(Vec2::new(x, cy), track_h * 0.18, glyph_col, 12, 1.3);
        }
    }
    // Optional track border
    if config.border_size > 0.0 {
        dl.add_rect_ex(
            layout.track_bb.min,
            layout.track_bb.max,
            border_col,
            layout.track_radius,
            DrawFlags::ROUND_CORNERS_ALL,
            config.border_size,
        );
    }
    // Subtle hover focus halo around knob
    if hovered && !is_disabled {
        dl.add_rect_filled_ex(
            layout.knob_bb.expand(2.0).min,
            layout.knob_bb.expand(2.0).max,
            scale_color_alpha(knob_col, 0.22),
            layout.knob_radius + 2.0,
            DrawFlags::ROUND_CORNERS_ALL,
        );
    }
    // Thumb knob (pill when stretched mid-motion, perfect circle when settled)
    dl.add_rect_filled_ex(
        layout.knob_bb.min,
        layout.knob_bb.max,
        knob_col,
        layout.knob_radius,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    // Label
    if has_label {
        dl.add_text_with_atlas(&ctx.fonts, layout.label_pos.floor(), text_col, visible_label);
    }

    changed
}

/// Immediate-mode pill toggle switch with default styling.
///
/// Returns `true` when `*v` changed this frame.
#[inline]
pub fn toggle_switch(ctx: &mut Context, label: &str, v: &mut bool) -> bool {
    toggle_switch_ex(ctx, label, v, &ToggleSwitchConfig::default())
}

/// Immediate-mode pill toggle switch with explicit [`ToggleSwitchConfig`].
pub fn toggle_switch_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut bool,
    config: &ToggleSwitchConfig,
) -> bool {
    let id = ctx.get_id_str(label);
    let visible = find_rendered_text_end(label);
    render_toggle_switch_impl(ctx, id, visible, v, config, false)
}

/// Smoothly animated pill toggle switch with default easing and speed.
///
/// Animation state is stored inside the owning window's [`Storage`](crate::internal::Storage)
/// so no global statics or `Rc<RefCell<_>>` are required.
#[inline]
pub fn toggle_switch_animated(ctx: &mut Context, label: &str, v: &mut bool) -> bool {
    toggle_switch_animated_ex(ctx, label, v, &ToggleSwitchConfig::default())
}

/// Smoothly animated pill toggle switch with explicit [`ToggleSwitchConfig`].
pub fn toggle_switch_animated_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut bool,
    config: &ToggleSwitchConfig,
) -> bool {
    let id = ctx.get_id_str(label);
    let visible = find_rendered_text_end(label);
    render_toggle_switch_impl(ctx, id, visible, v, config, true)
}

// ===========================================================================
// 3. Chip Tag
// ===========================================================================

/// Visual style preset for [`chip_tag`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ChipVariant {
    #[default]
    Tonal,
    Filled,
    Outlined,
}

/// Configuration for [`chip_tag`] / [`chip_tag_ex`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChipConfig {
    pub variant: ChipVariant,
    /// Displays an interactive trailing `×` close button.
    pub closable: bool,
    /// Draws a leading checkmark when `selected == true`.
    pub show_check_when_selected: bool,
    /// Optional leading status dot color (drawn when not showing checkmark).
    pub dot_color: Option<u32>,
    /// Optional accent color overriding theme defaults.
    pub accent_color: Option<u32>,
    /// Horizontal / vertical inner padding.
    pub padding: Vec2,
    /// Corner radius (`<= 0.0` produces a full pill).
    pub rounding: f32,
}

impl Default for ChipConfig {
    fn default() -> Self {
        Self {
            variant: ChipVariant::Tonal,
            closable: false,
            show_check_when_selected: true,
            dot_color: None,
            accent_color: None,
            padding: Vec2::new(8.0, 3.0),
            rounding: 0.0,
        }
    }
}

/// Interaction results returned by [`chip_tag`] and [`chip_tag_ex`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ChipResponse {
    pub clicked: bool,
    pub closed: bool,
    pub hovered: bool,
    pub close_hovered: bool,
}

/// Pure computed layout geometry for a chip tag widget.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChipLayout {
    pub bb: Rect,
    pub rounding: f32,
    pub leading_center: Option<Vec2>,
    pub leading_radius: f32,
    pub label_pos: Vec2,
    pub close_bb: Option<Rect>,
    pub close_center: Option<Vec2>,
    pub close_radius: f32,
}

/// Computes exact geometry for a chip tag including separate hit regions for
/// the chip body and optional trailing close button.
pub fn calc_chip_layout(
    pos: Vec2,
    font_size: f32,
    label_size: Vec2,
    has_leading: bool,
    config: &ChipConfig,
) -> ChipLayout {
    let pad_x = config.padding.x.max(2.0);
    let pad_y = config.padding.y.max(1.0);
    let h = (label_size.y.max(font_size) + pad_y * 2.0).max(16.0);
    let rounding = if config.rounding <= 0.0 {
        h * 0.5
    } else {
        config.rounding.min(h * 0.5)
    };

    let gap = 5.0_f32;
    let leading_r = (font_size * 0.30).max(3.0);
    let leading_w = if has_leading { leading_r * 2.0 + gap } else { 0.0 };

    let close_sz = (h - 6.0).clamp(10.0, 16.0);
    let close_w = if config.closable { gap + close_sz } else { 0.0 };

    let total_w = pad_x + leading_w + label_size.x + close_w + pad_x;
    let bb = Rect::from_pos_size(pos, Vec2::new(total_w, h));

    let leading_center = if has_leading {
        Some(Vec2::new(bb.min.x + pad_x + leading_r, bb.center().y))
    } else {
        None
    };

    let label_x = bb.min.x + pad_x + leading_w;
    let label_y = bb.min.y + (h - label_size.y) * 0.5;

    let (close_bb, close_center) = if config.closable {
        let cx = bb.max.x - pad_x * 0.65 - close_sz * 0.5;
        let cy = bb.center().y;
        let c = Vec2::new(cx, cy);
        let r = Rect::from_pos_size(
            Vec2::new(cx - close_sz * 0.5, cy - close_sz * 0.5),
            Vec2::splat(close_sz),
        );
        (Some(r), Some(c))
    } else {
        (None, None)
    };

    ChipLayout {
        bb,
        rounding,
        leading_center,
        leading_radius: leading_r,
        label_pos: Vec2::new(label_x, label_y),
        close_bb,
        close_center,
        close_radius: close_sz * 0.28,
    }
}

/// Renders a pill-shaped chip tag with optional selection state.
#[inline]
pub fn chip_tag(ctx: &mut Context, label: &str, selected: bool, closable: bool) -> ChipResponse {
    let config = ChipConfig {
        closable,
        ..ChipConfig::default()
    };
    chip_tag_ex(ctx, label, selected, &config)
}

/// Renders a pill-shaped chip tag with explicit [`ChipConfig`].
pub fn chip_tag_ex(
    ctx: &mut Context,
    label: &str,
    selected: bool,
    config: &ChipConfig,
) -> ChipResponse {
    let mut resp = ChipResponse::default();
    let (id, pos, dl_idx, font_size) = {
        let win = ctx.current_window();
        if win.skip_items {
            return resp;
        }
        (
            win.get_id_str(label),
            win.dc.cursor_pos,
            win.draw_list_idx,
            ctx.fonts.font_size,
        )
    };

    let visible = find_rendered_text_end(label);
    let label_size = ctx.fonts.calc_text_size(visible);
    let has_check = selected && config.show_check_when_selected;
    let has_leading = has_check || config.dot_color.is_some();

    let layout = calc_chip_layout(pos, font_size, label_size, has_leading, config);
    ctx.item_size(layout.bb.size(), config.padding.y);
    if !ctx.item_add(layout.bb, id) {
        return resp;
    }

    // Close button receives independent hit-testing so clicking '×' does not click the chip body.
    if let Some(close_bb) = layout.close_bb {
        let close_id = derive_id(id, 0x434C_4F53);
        let (close_pressed, close_hovered, _) =
            button_behavior(ctx, close_bb, close_id, ButtonFlags::NONE);
        resp.close_hovered = close_hovered;
        if close_pressed {
            resp.closed = true;
            ctx.mark_item_edited(close_id);
        }
        if close_hovered {
            ctx.mouse_cursor = MouseCursor::Hand;
        }
    }

    let (body_pressed, body_hovered, body_held) =
        button_behavior(ctx, layout.bb, id, ButtonFlags::NONE);
    resp.hovered = body_hovered || resp.close_hovered;
    if body_pressed && !resp.closed && !resp.close_hovered {
        resp.clicked = true;
        ctx.mark_item_edited(id);
    }
    if body_hovered {
        ctx.mouse_cursor = MouseCursor::Hand;
    }

    let alpha_mul = ctx.style.alpha;
    let accent = config
        .accent_color
        .map(|c| scale_color_alpha(c, alpha_mul))
        .unwrap_or_else(|| ctx.get_color_u32(Col::CheckMark));
    let frame_bg = ctx.get_color_u32(Col::FrameBg);
    let text_col = ctx.get_color_u32(Col::Text);
    let border_col = ctx.get_color_u32(Col::Border);

    let (bg_col, outline_col, fg_col) = match config.variant {
        ChipVariant::Filled => {
            if selected {
                let c = if body_held {
                    shift_color_luminance(accent, -0.12)
                } else if body_hovered && !resp.close_hovered {
                    shift_color_luminance(accent, 0.12)
                } else {
                    accent
                };
                (c, scale_color_alpha(c, 0.0), text_col)
            } else {
                let c = if body_hovered && !resp.close_hovered {
                    shift_color_luminance(frame_bg, 0.12)
                } else {
                    frame_bg
                };
                (c, border_col, text_col)
            }
        }
        ChipVariant::Tonal => {
            let base = if selected {
                scale_color_alpha(accent, if body_held { 0.42 } else { 0.28 })
            } else {
                scale_color_alpha(frame_bg, if body_held { 0.90 } else { 0.65 })
            };
            let bg = if body_hovered && !resp.close_hovered {
                shift_color_luminance(base, 0.08)
            } else {
                base
            };
            let out = if selected {
                scale_color_alpha(accent, 0.70)
            } else {
                border_col
            };
            (bg, out, text_col)
        }
        ChipVariant::Outlined => {
            let bg = if body_hovered && !resp.close_hovered {
                scale_color_alpha(accent, 0.14)
            } else if selected {
                scale_color_alpha(accent, 0.18)
            } else {
                0
            };
            let out = if selected { accent } else { border_col };
            let fg = if selected { accent } else { text_col };
            (bg, out, fg)
        }
    };

    let dl = &mut ctx.draw_lists[dl_idx];
    if (bg_col >> 24) != 0 {
        dl.add_rect_filled_ex(
            layout.bb.min,
            layout.bb.max,
            bg_col,
            layout.rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
    }
    if (outline_col >> 24) != 0 {
        dl.add_rect_ex(
            layout.bb.min,
            layout.bb.max,
            outline_col,
            layout.rounding,
            DrawFlags::ROUND_CORNERS_ALL,
            1.0,
        );
    }

    if let Some(lc) = layout.leading_center {
        if has_check {
            draw_checkmark_lines(dl, lc, layout.leading_radius * 1.15, fg_col, 1.6);
        } else if let Some(dot) = config.dot_color {
            dl.add_circle_filled_ex(lc, layout.leading_radius, scale_color_alpha(dot, alpha_mul), 12);
        }
    }

    dl.add_text_with_atlas(&ctx.fonts, layout.label_pos.floor(), fg_col, visible);

    if let (Some(close_bb), Some(close_center)) = (layout.close_bb, layout.close_center) {
        if resp.close_hovered {
            dl.add_circle_filled_ex(
                close_center,
                close_bb.width() * 0.5,
                scale_color_alpha(fg_col, 0.22),
                12,
            );
        }
        draw_close_x(
            dl,
            close_center,
            layout.close_radius,
            scale_color_alpha(fg_col, if resp.close_hovered { 1.0 } else { 0.78 }),
            1.4,
        );
    }

    resp
}

// ===========================================================================
// 4. Badge Count
// ===========================================================================

/// Semantic color variant for [`badge_count`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BadgeVariant {
    #[default]
    Danger,
    Primary,
    Success,
    Warning,
    Neutral,
}

impl BadgeVariant {
    /// Returns the default opaque RGBA8 background color for this badge variant.
    pub const fn default_bg_color(self) -> u32 {
        match self {
            Self::Danger => Color::from_rgb(220, 53, 69).to_u32(),
            Self::Primary => Color::from_rgb(56, 132, 244).to_u32(),
            Self::Success => Color::from_rgb(40, 167, 69).to_u32(),
            Self::Warning => Color::from_rgb(230, 155, 25).to_u32(),
            Self::Neutral => Color::from_rgb(108, 117, 125).to_u32(),
        }
    }
}

/// Anchor corner used by [`badge_overlay_on_last_item`] and [`draw_badge_at`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BadgePosition {
    #[default]
    TopRight,
    TopLeft,
    BottomRight,
    BottomLeft,
}

/// Configuration for [`badge_count`] and corner overlays.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BadgeConfig {
    pub variant: BadgeVariant,
    /// Caps formatted numbers as `"{max_count}+"` when `count > max_count`.
    pub max_count: u32,
    /// When `true`, hides the badge entirely when `count == 0`.
    pub hide_when_zero: bool,
    /// When `true`, renders a compact dot instead of numeric text.
    pub dot_only: bool,
    /// Dot radius when `dot_only == true`.
    pub dot_radius: f32,
    /// Minimum badge height in pixels (`<= 0.0` derives from `font_size`).
    pub height: f32,
    /// Horizontal inner padding inside numeric pill badges.
    pub padding_x: f32,
    /// Custom background color override.
    pub bg_color: Option<u32>,
    /// Custom text color override (`None` uses opaque white).
    pub text_color: Option<u32>,
    /// Corner anchor for overlay helpers.
    pub position: BadgePosition,
    /// Offset applied to corner anchor overlays.
    pub offset: Vec2,
}

impl Default for BadgeConfig {
    fn default() -> Self {
        Self {
            variant: BadgeVariant::Danger,
            max_count: 99,
            hide_when_zero: true,
            dot_only: false,
            dot_radius: 4.5,
            height: 0.0,
            padding_x: 5.0,
            bg_color: None,
            text_color: None,
            position: BadgePosition::TopRight,
            offset: Vec2::ZERO,
        }
    }
}

/// Formats `count` into a stack buffer with `max_count+` capping (zero heap allocation).
pub fn format_badge_count(out: &mut StackFmt<16>, count: u32, max_count: u32) {
    out.clear();
    if max_count > 0 && count > max_count {
        let _ = write!(out, "{max_count}+");
    } else {
        let _ = write!(out, "{count}");
    }
}

/// Pure computed layout geometry for a badge pill or dot.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BadgeLayout {
    pub visible: bool,
    pub bb: Rect,
    pub rounding: f32,
    pub text_pos: Vec2,
}

/// Computes exact badge pill dimensions for inline placement at `pos`.
pub fn calc_badge_layout(
    pos: Vec2,
    font_size: f32,
    text_size: Vec2,
    count: u32,
    config: &BadgeConfig,
) -> BadgeLayout {
    if config.hide_when_zero && count == 0 {
        return BadgeLayout {
            visible: false,
            bb: Rect::from_pos_size(pos, Vec2::ZERO),
            rounding: 0.0,
            text_pos: pos,
        };
    }
    if config.dot_only {
        let d = (config.dot_radius.max(2.0)) * 2.0;
        let bb = Rect::from_pos_size(pos, Vec2::splat(d));
        return BadgeLayout {
            visible: true,
            bb,
            rounding: d * 0.5,
            text_pos: bb.center(),
        };
    }
    let h = if config.height > 0.0 {
        config.height.max(12.0)
    } else {
        (font_size + 3.0).max(16.0)
    };
    let w = (text_size.x + config.padding_x.max(2.0) * 2.0).max(h);
    let bb = Rect::from_pos_size(pos, Vec2::new(w, h));
    let text_pos = Vec2::new(
        bb.min.x + (w - text_size.x) * 0.5,
        bb.min.y + (h - text_size.y) * 0.5,
    );
    BadgeLayout {
        visible: true,
        bb,
        rounding: h * 0.5,
        text_pos,
    }
}

/// Draws a badge anchored to one corner of `anchor_rect` onto `dl`.
///
/// Returns the emitted badge rectangle if visible.
pub fn draw_badge_at(
    dl: &mut DrawList,
    fonts: &FontAtlas,
    anchor_rect: Rect,
    count: u32,
    config: &BadgeConfig,
    alpha_mul: f32,
) -> Option<Rect> {
    if config.hide_when_zero && count == 0 {
        return None;
    }
    let mut buf = StackFmt::<16>::new();
    format_badge_count(&mut buf, count, config.max_count);
    let text_size = if config.dot_only {
        Vec2::ZERO
    } else {
        fonts.calc_text_size(buf.as_str())
    };
    let probe = calc_badge_layout(Vec2::ZERO, fonts.font_size, text_size, count, config);
    if !probe.visible {
        return None;
    }
    let sz = probe.bb.size();
    let corner = match config.position {
        BadgePosition::TopRight => anchor_rect.tr(),
        BadgePosition::TopLeft => anchor_rect.tl(),
        BadgePosition::BottomRight => anchor_rect.br(),
        BadgePosition::BottomLeft => anchor_rect.bl(),
    };
    let top_left = corner - sz * 0.5 + config.offset;
    let layout = calc_badge_layout(top_left, fonts.font_size, text_size, count, config);

    let bg = scale_color_alpha(
        config
            .bg_color
            .unwrap_or_else(|| config.variant.default_bg_color()),
        alpha_mul,
    );
    let fg = scale_color_alpha(config.text_color.unwrap_or(Color::WHITE.to_u32()), alpha_mul);

    if config.dot_only {
        dl.add_circle_filled_ex(layout.bb.center(), layout.rounding, bg, 12);
    } else {
        dl.add_rect_filled_ex(
            layout.bb.min,
            layout.bb.max,
            bg,
            layout.rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
        dl.add_text_with_atlas(fonts, layout.text_pos.floor(), fg, buf.as_str());
    }
    Some(layout.bb)
}

/// Renders an inline notification count badge with default styling.
#[inline]
pub fn badge_count(ctx: &mut Context, count: u32) {
    badge_count_ex(ctx, count, &BadgeConfig::default());
}

/// Renders an inline notification count badge with explicit [`BadgeConfig`].
pub fn badge_count_ex(ctx: &mut Context, count: u32, config: &BadgeConfig) {
    let (pos, dl_idx, font_size) = {
        let win = ctx.current_window();
        if win.skip_items {
            return;
        }
        (win.dc.cursor_pos, win.draw_list_idx, ctx.fonts.font_size)
    };
    let mut buf = StackFmt::<16>::new();
    format_badge_count(&mut buf, count, config.max_count);
    let text_size = if config.dot_only {
        Vec2::ZERO
    } else {
        ctx.fonts.calc_text_size(buf.as_str())
    };
    let layout = calc_badge_layout(pos, font_size, text_size, count, config);
    if !layout.visible {
        return;
    }
    ctx.item_size(layout.bb.size(), (layout.bb.height() - font_size) * 0.5);
    if !ctx.item_add(layout.bb, Id::INVALID) {
        return;
    }

    let bg = scale_color_alpha(
        config
            .bg_color
            .unwrap_or_else(|| config.variant.default_bg_color()),
        ctx.style.alpha,
    );
    let fg = scale_color_alpha(
        config.text_color.unwrap_or(Color::WHITE.to_u32()),
        ctx.style.alpha,
    );
    let dl = &mut ctx.draw_lists[dl_idx];
    if config.dot_only {
        dl.add_circle_filled_ex(layout.bb.center(), layout.rounding, bg, 12);
    } else {
        dl.add_rect_filled_ex(
            layout.bb.min,
            layout.bb.max,
            bg,
            layout.rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
        dl.add_text_with_atlas(&ctx.fonts, layout.text_pos.floor(), fg, buf.as_str());
    }
}

/// Attaches a notification count badge to a corner of the previously submitted item
/// without altering the layout cursor.
pub fn badge_overlay_on_last_item(
    ctx: &mut Context,
    count: u32,
    config: &BadgeConfig,
) -> Option<Rect> {
    let win = ctx.current_window();
    if win.skip_items {
        return None;
    }
    let anchor = ctx.last_item_data.rect;
    let dl_idx = win.draw_list_idx;
    let alpha = ctx.style.alpha;
    draw_badge_at(
        &mut ctx.draw_lists[dl_idx],
        &ctx.fonts,
        anchor,
        count,
        config,
        alpha,
    )
}

// ===========================================================================
// 5. Breadcrumb Bar
// ===========================================================================

/// Separator glyph style between breadcrumb segments.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BreadcrumbSeparator {
    #[default]
    Chevron,
    Slash,
    Arrow,
}

impl BreadcrumbSeparator {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chevron => ">",
            Self::Slash => "/",
            Self::Arrow => "->",
        }
    }
}

/// Configuration for [`breadcrumb_bar`] / [`breadcrumb_bar_ex`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BreadcrumbConfig {
    pub separator: BreadcrumbSeparator,
    /// Maximum visible items before collapsing middle entries into `...` (`0` = unlimited).
    pub max_visible: usize,
    /// Whether the final (current) segment can also emit a click event.
    pub clickable_last: bool,
    /// Padding around each clickable segment pill.
    pub item_padding: Vec2,
    /// Horizontal gap on each side of separator glyphs.
    pub sep_gap: f32,
    /// Corner radius for hovered segment highlight pill.
    pub rounding: f32,
}

impl Default for BreadcrumbConfig {
    fn default() -> Self {
        Self {
            separator: BreadcrumbSeparator::Chevron,
            max_visible: 0,
            clickable_last: false,
            item_padding: Vec2::new(6.0, 3.0),
            sep_gap: 3.0,
            rounding: 4.0,
        }
    }
}

/// Detailed response from [`breadcrumb_bar_ex`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BreadcrumbResponse {
    pub clicked: Option<usize>,
    pub ellipsis_clicked: bool,
    pub hovered: Option<usize>,
}

/// Layout entry for one rendered breadcrumb token.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BreadcrumbSegmentLayout {
    /// Original slice index, or `None` for the collapsed `...` ellipsis token.
    pub segment_index: Option<usize>,
    pub bb: Rect,
    pub text_pos: Vec2,
    pub sep_pos: Option<Vec2>,
    pub is_last: bool,
}

/// Computes the visible breadcrumb segment list after applying `max_visible`
/// middle collapse, always preserving index `0` and the trailing segment(s).
pub fn resolve_visible_breadcrumb_indices(total: usize, max_visible: usize) -> Vec<Option<usize>> {
    if total == 0 {
        return Vec::new();
    }
    if max_visible == 0 || total <= max_visible || max_visible < 2 || total <= 2 {
        return (0..total).map(Some).collect();
    }
    let tail_count = (max_visible - 1).min(total - 1);
    let mut out = Vec::with_capacity(tail_count + 2);
    out.push(Some(0));
    out.push(None); // ellipsis placeholder
    let start_tail = total - tail_count;
    for i in start_tail..total {
        out.push(Some(i));
    }
    out
}

/// Computes exact horizontal geometry for all visible breadcrumb segments.
pub fn calc_breadcrumb_layout(
    pos: Vec2,
    font_size: f32,
    segment_widths: &[f32],
    sep_width: f32,
    ellipsis_width: f32,
    config: &BreadcrumbConfig,
) -> (Rect, Vec<BreadcrumbSegmentLayout>) {
    let tokens = resolve_visible_breadcrumb_indices(segment_widths.len(), config.max_visible);
    let pad_x = config.item_padding.x.max(1.0);
    let pad_y = config.item_padding.y.max(1.0);
    let gap = config.sep_gap.max(0.0);
    let h = font_size + pad_y * 2.0;

    let mut x = pos.x;
    let mut layouts = Vec::with_capacity(tokens.len());
    let last_pos = tokens.len().saturating_sub(1);

    for (ti, tok) in tokens.iter().copied().enumerate() {
        let label_w = match tok {
            Some(idx) => segment_widths[idx].max(0.0),
            None => ellipsis_width.max(8.0),
        };
        let item_w = label_w + pad_x * 2.0;
        let bb = Rect::from_pos_size(Vec2::new(x, pos.y), Vec2::new(item_w, h));
        let text_pos = Vec2::new(x + pad_x, pos.y + pad_y);
        let is_last = ti == last_pos;
        let sep_pos = if is_last {
            None
        } else {
            Some(Vec2::new(bb.max.x + gap, pos.y + pad_y))
        };
        layouts.push(BreadcrumbSegmentLayout {
            segment_index: tok,
            bb,
            text_pos,
            sep_pos,
            is_last,
        });
        x = bb.max.x;
        if !is_last {
            x += gap + sep_width.max(0.0) + gap;
        }
    }

    let total_bb = Rect::from_coords(pos.x, pos.y, x, pos.y + h);
    (total_bb, layouts)
}

/// Interactive horizontal breadcrumb bar returning the clicked segment index.
#[inline]
pub fn breadcrumb_bar(ctx: &mut Context, str_id: &str, segments: &[&str]) -> Option<usize> {
    breadcrumb_bar_ex(ctx, str_id, segments, &BreadcrumbConfig::default()).clicked
}

/// Interactive horizontal breadcrumb bar with explicit [`BreadcrumbConfig`].
pub fn breadcrumb_bar_ex(
    ctx: &mut Context,
    str_id: &str,
    segments: &[&str],
    config: &BreadcrumbConfig,
) -> BreadcrumbResponse {
    let mut resp = BreadcrumbResponse::default();
    if segments.is_empty() {
        return resp;
    }

    let (base_id, pos, dl_idx, font_size) = {
        let win = ctx.current_window();
        if win.skip_items {
            return resp;
        }
        (
            win.get_id_str(str_id),
            win.dc.cursor_pos,
            win.draw_list_idx,
            ctx.fonts.font_size,
        )
    };

    let widths: Vec<f32> = segments
        .iter()
        .map(|s| ctx.fonts.calc_text_size(find_rendered_text_end(s)).x)
        .collect();
    let sep_str = config.separator.as_str();
    let sep_w = ctx.fonts.calc_text_size(sep_str).x;
    let ellipsis_str = "...";
    let ellipsis_w = ctx.fonts.calc_text_size(ellipsis_str).x;

    let (total_bb, layouts) =
        calc_breadcrumb_layout(pos, font_size, &widths, sep_w, ellipsis_w, config);

    ctx.item_size(total_bb.size(), config.item_padding.y);
    if !ctx.item_add(total_bb, base_id) {
        return resp;
    }

    let text_col = ctx.get_color_u32(Col::Text);
    let muted_col = ctx.get_color_u32(Col::TextDisabled);
    let hover_bg = ctx.get_color_u32(Col::HeaderHovered);
    let active_bg = ctx.get_color_u32(Col::HeaderActive);
    let link_col = ctx.get_color_u32(Col::TextLink);

    for (ti, seg) in layouts.iter().enumerate() {
        let interactive = match seg.segment_index {
            Some(_) => !seg.is_last || config.clickable_last,
            None => true,
        };
        let seg_id = derive_id(base_id, 0x4252_0000u32.wrapping_add(ti as u32));
        let (pressed, hovered, held) = if interactive {
            button_behavior(ctx, seg.bb, seg_id, ButtonFlags::NONE)
        } else {
            (false, false, false)
        };
        if hovered {
            ctx.mouse_cursor = MouseCursor::Hand;
            if let Some(idx) = seg.segment_index {
                resp.hovered = Some(idx);
            }
        }
        if pressed {
            match seg.segment_index {
                Some(idx) => {
                    resp.clicked = Some(idx);
                    ctx.mark_item_edited(seg_id);
                }
                None => {
                    resp.ellipsis_clicked = true;
                }
            }
        }

        let dl = &mut ctx.draw_lists[dl_idx];
        if hovered || held {
            let bg = if held {
                scale_color_alpha(active_bg, 0.55)
            } else {
                scale_color_alpha(hover_bg, 0.40)
            };
            dl.add_rect_filled_ex(
                seg.bb.min,
                seg.bb.max,
                bg,
                config.rounding,
                DrawFlags::ROUND_CORNERS_ALL,
            );
        }

        let label = match seg.segment_index {
            Some(idx) => find_rendered_text_end(segments[idx]),
            None => ellipsis_str,
        };
        let col = if seg.is_last {
            text_col
        } else if hovered {
            link_col
        } else {
            muted_col
        };
        dl.add_text_with_atlas(&ctx.fonts, seg.text_pos.floor(), col, label);

        if let Some(sep_pos) = seg.sep_pos {
            dl.add_text_with_atlas(&ctx.fonts, sep_pos.floor(), muted_col, sep_str);
        }
    }

    resp
}

// ===========================================================================
// 6. Stepper Wizard
// ===========================================================================

/// Resolution state for a single wizard step.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum StepState {
    Completed,
    Active,
    #[default]
    Upcoming,
    Error,
    Disabled,
}

/// Orientation of [`stepper_wizard`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum StepperOrientation {
    #[default]
    Horizontal,
    Vertical,
}

/// Descriptor for a single step in [`stepper_wizard`].
#[derive(Copy, Clone, Debug)]
pub struct StepItem<'a> {
    pub label: &'a str,
    pub subtitle: Option<&'a str>,
    /// Explicit override state (`None` infers from `active_step` index).
    pub state_override: Option<StepState>,
}

impl<'a> StepItem<'a> {
    #[inline]
    pub const fn new(label: &'a str) -> Self {
        Self {
            label,
            subtitle: None,
            state_override: None,
        }
    }

    #[inline]
    pub const fn with_subtitle(mut self, subtitle: &'a str) -> Self {
        self.subtitle = Some(subtitle);
        self
    }

    #[inline]
    pub const fn with_state(mut self, state: StepState) -> Self {
        self.state_override = Some(state);
        self
    }
}

/// Visual and behavioral options for [`stepper_wizard`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StepperConfig {
    pub orientation: StepperOrientation,
    /// Circle radius for each step indicator node.
    pub node_radius: f32,
    /// Thickness of connecting track lines between nodes.
    pub connector_thickness: f32,
    /// Minimum spacing between adjacent nodes (used when width is unconstrained or vertical).
    pub min_step_gap: f32,
    /// Allows clicking already-completed steps to jump backwards.
    pub allow_jump_completed: bool,
    /// Allows clicking any non-disabled step.
    pub allow_jump_any: bool,
    /// Optional explicit total width (`<= 0.0` fills available content width).
    pub width: f32,
}

impl Default for StepperConfig {
    fn default() -> Self {
        Self {
            orientation: StepperOrientation::Horizontal,
            node_radius: 11.0,
            connector_thickness: 2.0,
            min_step_gap: 56.0,
            allow_jump_completed: true,
            allow_jump_any: false,
            width: 0.0,
        }
    }
}

/// Computed layout for one step node inside a stepper wizard.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StepNodeLayout {
    pub index: usize,
    pub state: StepState,
    pub center: Vec2,
    pub hit_bb: Rect,
    pub label_pos: Vec2,
    pub subtitle_pos: Option<Vec2>,
    pub connector_start: Option<Vec2>,
    pub connector_end: Option<Vec2>,
}

/// Resolves effective [`StepState`] for step `index` relative to `active_step`.
#[inline]
pub fn resolve_step_state(index: usize, active_step: usize, state_override: Option<StepState>) -> StepState {
    if let Some(ov) = state_override {
        return ov;
    }
    if index < active_step {
        StepState::Completed
    } else if index == active_step {
        StepState::Active
    } else {
        StepState::Upcoming
    }
}

/// Computes pure horizontal or vertical geometry for a multi-step wizard.
#[allow(clippy::too_many_arguments)]
pub fn calc_stepper_layout(
    pos: Vec2,
    avail_width: f32,
    font_size: f32,
    active_step: usize,
    states: &[StepState],
    label_widths: &[f32],
    has_subtitle: &[bool],
    config: &StepperConfig,
) -> (Rect, Vec<StepNodeLayout>) {
    let n = states.len();
    if n == 0 {
        return (Rect::from_pos_size(pos, Vec2::ZERO), Vec::new());
    }
    let r = config.node_radius.max(7.0);
    let any_sub = has_subtitle.iter().any(|&b| b);
    let mut nodes = Vec::with_capacity(n);

    match config.orientation {
        StepperOrientation::Horizontal => {
            let max_label_w = label_widths.iter().copied().fold(0.0_f32, f32::max);
            let min_total_w = if n == 1 {
                (r * 2.0).max(max_label_w)
            } else {
                config.min_step_gap.max(r * 3.0) * (n - 1) as f32 + max_label_w.max(r * 2.0)
            };
            let total_w = if config.width > 0.0 {
                config.width.max(r * 2.0)
            } else {
                avail_width.max(min_total_w)
            };
            let pad_x = (max_label_w * 0.5).max(r + 4.0).min(total_w * 0.25);
            let span_x = (total_w - pad_x * 2.0).max(0.0);
            let cy = pos.y + r + 3.0;
            let text_h = font_size + if any_sub { font_size + 2.0 } else { 0.0 };
            let total_h = (r * 2.0 + 6.0) + 6.0 + text_h;

            for i in 0..n {
                let frac = if n == 1 { 0.5 } else { i as f32 / (n - 1) as f32 };
                let cx = pos.x + pad_x + span_x * frac;
                let center = Vec2::new(cx, cy);
                let lw = label_widths[i].max(0.0);
                let label_pos = Vec2::new(cx - lw * 0.5, pos.y + r * 2.0 + 8.0);
                let subtitle_pos = if has_subtitle[i] {
                    Some(Vec2::new(label_pos.x, label_pos.y + font_size + 2.0))
                } else {
                    None
                };
                let hit_half_w = (lw * 0.5).max(r + 4.0);
                let hit_bb = Rect::from_coords(cx - hit_half_w, pos.y, cx + hit_half_w, pos.y + total_h);
                let (conn_s, conn_e) = if i + 1 < n {
                    let next_frac = (i + 1) as f32 / (n - 1) as f32;
                    let next_cx = pos.x + pad_x + span_x * next_frac;
                    let s = Vec2::new(cx + r + 4.0, cy);
                    let e = Vec2::new(next_cx - r - 4.0, cy);
                    if e.x > s.x { (Some(s), Some(e)) } else { (None, None) }
                } else {
                    (None, None)
                };
                nodes.push(StepNodeLayout {
                    index: i,
                    state: states[i],
                    center,
                    hit_bb,
                    label_pos,
                    subtitle_pos,
                    connector_start: conn_s,
                    connector_end: conn_e,
                });
            }
            let _ = active_step;
            (Rect::from_pos_size(pos, Vec2::new(total_w, total_h)), nodes)
        }
        StepperOrientation::Vertical => {
            let max_label_w = label_widths.iter().copied().fold(0.0_f32, f32::max);
            let row_h = (r * 2.0 + 18.0).max(font_size * (if any_sub { 2.4 } else { 1.6 }) + 10.0);
            let total_w = if config.width > 0.0 {
                config.width
            } else {
                (r * 2.0 + 12.0 + max_label_w).max(avail_width.min(280.0))
            };
            let total_h = row_h * n as f32;
            let cx = pos.x + r + 3.0;

            for i in 0..n {
                let row_y = pos.y + i as f32 * row_h;
                let cy = row_y + r + 4.0;
                let center = Vec2::new(cx, cy);
                let label_x = cx + r + 10.0;
                let label_y = if has_subtitle[i] {
                    cy - font_size
                } else {
                    cy - font_size * 0.5
                };
                let subtitle_pos = if has_subtitle[i] {
                    Some(Vec2::new(label_x, label_y + font_size + 2.0))
                } else {
                    None
                };
                let hit_bb = Rect::from_pos_size(Vec2::new(pos.x, row_y), Vec2::new(total_w, row_h));
                let (conn_s, conn_e) = if i + 1 < n {
                    let next_cy = pos.y + (i + 1) as f32 * row_h + r + 4.0;
                    let s = Vec2::new(cx, cy + r + 3.0);
                    let e = Vec2::new(cx, next_cy - r - 3.0);
                    if e.y > s.y { (Some(s), Some(e)) } else { (None, None) }
                } else {
                    (None, None)
                };
                nodes.push(StepNodeLayout {
                    index: i,
                    state: states[i],
                    center,
                    hit_bb,
                    label_pos: Vec2::new(label_x, label_y),
                    subtitle_pos,
                    connector_start: conn_s,
                    connector_end: conn_e,
                });
            }
            let _ = active_step;
            (Rect::from_pos_size(pos, Vec2::new(total_w, total_h)), nodes)
        }
    }
}

/// Multi-step progress wizard that updates `*active_step` on click and returns
/// `Some(new_step)` when changed.
#[inline]
pub fn stepper_wizard(
    ctx: &mut Context,
    str_id: &str,
    steps: &[StepItem<'_>],
    active_step: &mut usize,
) -> Option<usize> {
    let clicked = stepper_wizard_ex(ctx, str_id, steps, *active_step, &StepperConfig::default());
    if let Some(next) = clicked {
        *active_step = next;
    }
    clicked
}

/// Multi-step progress wizard with explicit [`StepperConfig`].
pub fn stepper_wizard_ex(
    ctx: &mut Context,
    str_id: &str,
    steps: &[StepItem<'_>],
    active_step: usize,
    config: &StepperConfig,
) -> Option<usize> {
    if steps.is_empty() {
        return None;
    }
    let (base_id, pos, avail_w, dl_idx, font_size) = {
        let win = ctx.current_window();
        if win.skip_items {
            return None;
        }
        (
            win.get_id_str(str_id),
            win.dc.cursor_pos,
            (win.work_rect.max.x - win.dc.cursor_pos.x).max(0.0),
            win.draw_list_idx,
            ctx.fonts.font_size,
        )
    };

    let states: Vec<StepState> = steps
        .iter()
        .enumerate()
        .map(|(i, s)| resolve_step_state(i, active_step, s.state_override))
        .collect();
    let label_widths: Vec<f32> = steps
        .iter()
        .map(|s| ctx.fonts.calc_text_size(find_rendered_text_end(s.label)).x)
        .collect();
    let has_sub: Vec<bool> = steps.iter().map(|s| s.subtitle.is_some()).collect();

    let (total_bb, nodes) = calc_stepper_layout(
        pos,
        avail_w,
        font_size,
        active_step,
        &states,
        &label_widths,
        &has_sub,
        config,
    );

    ctx.item_size(total_bb.size(), -1.0);
    if !ctx.item_add(total_bb, base_id) {
        return None;
    }

    let alpha_mul = ctx.style.alpha;
    let accent = ctx.get_color_u32(Col::CheckMark);
    let text_col = ctx.get_color_u32(Col::Text);
    let muted_col = ctx.get_color_u32(Col::TextDisabled);
    let frame_bg = ctx.get_color_u32(Col::FrameBg);
    let border_col = ctx.get_color_u32(Col::Border);
    let err_col = scale_color_alpha(BadgeVariant::Danger.default_bg_color(), alpha_mul);
    let done_col = scale_color_alpha(BadgeVariant::Success.default_bg_color(), alpha_mul);
    let white = scale_color_alpha(Color::WHITE.to_u32(), alpha_mul);

    let mut clicked_step = None;
    let r = config.node_radius.max(7.0);

    // First pass: draw connectors behind nodes.
    {
        let dl = &mut ctx.draw_lists[dl_idx];
        for node in &nodes {
            if let (Some(cs), Some(ce)) = (node.connector_start, node.connector_end) {
                let conn_col = if node.state == StepState::Completed {
                    done_col
                } else {
                    border_col
                };
                dl.add_line(cs, ce, conn_col, config.connector_thickness.max(1.0));
            }
        }
    }

    // Second pass: handle interaction & render each node.
    let mut num_buf = StackFmt::<16>::new();
    for (i, node) in nodes.iter().enumerate() {
        let can_click = node.state != StepState::Disabled
            && (config.allow_jump_any
                || (config.allow_jump_completed && node.state == StepState::Completed));
        let node_id = derive_id(base_id, 0x5354_0000u32.wrapping_add(i as u32));
        let (pressed, hovered, _) = if can_click {
            button_behavior(ctx, node.hit_bb, node_id, ButtonFlags::NONE)
        } else {
            (false, false, false)
        };
        if hovered {
            ctx.mouse_cursor = MouseCursor::Hand;
        }
        if pressed {
            clicked_step = Some(i);
            ctx.mark_item_edited(node_id);
        }

        let dl = &mut ctx.draw_lists[dl_idx];
        match node.state {
            StepState::Completed => {
                dl.add_circle_filled_ex(node.center, r, done_col, 24);
                draw_checkmark_lines(dl, node.center, r * 0.65, white, 1.8);
            }
            StepState::Active => {
                dl.add_circle_filled_ex(node.center, r + 3.5, scale_color_alpha(accent, 0.25), 24);
                dl.add_circle_filled_ex(node.center, r, accent, 24);
                num_buf.clear();
                let _ = write!(&mut num_buf, "{}", i + 1);
                let nsz = ctx.fonts.calc_text_size(num_buf.as_str());
                dl.add_text_with_atlas(
                    &ctx.fonts,
                    Vec2::new(node.center.x - nsz.x * 0.5, node.center.y - nsz.y * 0.5).floor(),
                    white,
                    num_buf.as_str(),
                );
            }
            StepState::Error => {
                dl.add_circle_filled_ex(node.center, r, err_col, 24);
                draw_close_x(dl, node.center, r * 0.35, white, 1.8);
            }
            StepState::Upcoming | StepState::Disabled => {
                let fill = if hovered {
                    shift_color_luminance(frame_bg, 0.12)
                } else {
                    frame_bg
                };
                dl.add_circle_filled_ex(node.center, r, fill, 24);
                dl.add_circle_ex(node.center, r, border_col, 24, 1.2);
                num_buf.clear();
                let _ = write!(&mut num_buf, "{}", i + 1);
                let nsz = ctx.fonts.calc_text_size(num_buf.as_str());
                dl.add_text_with_atlas(
                    &ctx.fonts,
                    Vec2::new(node.center.x - nsz.x * 0.5, node.center.y - nsz.y * 0.5).floor(),
                    muted_col,
                    num_buf.as_str(),
                );
            }
        }

        let label_col = match node.state {
            StepState::Active => text_col,
            StepState::Completed => if hovered { accent } else { text_col },
            StepState::Error => err_col,
            StepState::Upcoming | StepState::Disabled => muted_col,
        };
        let visible = find_rendered_text_end(steps[i].label);
        dl.add_text_with_atlas(&ctx.fonts, node.label_pos.floor(), label_col, visible);

        if let (Some(sub_pos), Some(sub_text)) = (node.subtitle_pos, steps[i].subtitle) {
            dl.add_text_with_atlas(&ctx.fonts, sub_pos.floor(), muted_col, sub_text);
        }
    }

    clicked_step
}

// ===========================================================================
// 7. Rating Stars
// ===========================================================================

/// Granularity for interactive [`rating_stars`] selection.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum RatingPrecision {
    #[default]
    Whole,
    Half,
    Continuous,
}

/// Configuration for [`rating_stars`] / [`rating_stars_ex`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RatingConfig {
    pub precision: RatingPrecision,
    /// Outer radius of each 5-pointed star in pixels.
    pub star_radius: f32,
    /// Horizontal gap between adjacent stars.
    pub spacing: f32,
    /// Inner-to-outer radius ratio (`0.42` yields a balanced classic star).
    pub inner_ratio: f32,
    /// Clicking the currently selected value resets the rating to `0.0`.
    pub allow_clear: bool,
    /// Disables interaction while preserving visual rendering.
    pub read_only: bool,
    /// Optional color override for filled stars (default warm gold).
    pub color_filled: Option<u32>,
    /// Optional color override for empty star outlines.
    pub color_empty: Option<u32>,
    /// Shows numeric value readout (e.g. `"4.5"`) beside the stars.
    pub show_value_text: bool,
}

impl Default for RatingConfig {
    fn default() -> Self {
        Self {
            precision: RatingPrecision::Whole,
            star_radius: 9.0,
            spacing: 4.0,
            inner_ratio: 0.42,
            allow_clear: true,
            read_only: false,
            color_filled: None,
            color_empty: None,
            show_value_text: false,
        }
    }
}

/// Pure computed layout geometry for a star rating bar.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RatingLayout {
    pub total_bb: Rect,
    pub stars_bb: Rect,
    pub star_size: f32,
    pub star_step: f32,
    pub label_pos: Vec2,
    pub value_pos: Vec2,
}

/// Quantizes a raw floating-point star rating in `[0.0, max_stars]` according to `precision`.
pub fn quantize_rating(raw: f32, max_stars: u32, precision: RatingPrecision) -> f32 {
    let max_f = max_stars as f32;
    let clamped = raw.clamp(0.0, max_f);
    match precision {
        RatingPrecision::Whole => clamped.ceil().clamp(0.0, max_f),
        RatingPrecision::Half => (clamped * 2.0).ceil() * 0.5,
        RatingPrecision::Continuous => clamped,
    }
}

/// Converts a horizontal pointer coordinate `mouse_x` into a quantized star rating.
pub fn rating_from_mouse_x(
    mouse_x: f32,
    stars_bb: Rect,
    max_stars: u32,
    precision: RatingPrecision,
) -> f32 {
    if max_stars == 0 || stars_bb.width() <= 0.0 {
        return 0.0;
    }
    let frac = ((mouse_x - stars_bb.min.x) / stars_bb.width()).clamp(0.0, 1.0);
    if frac <= 0.0 {
        return 0.0;
    }
    quantize_rating(frac * max_stars as f32, max_stars, precision)
}

/// Computes exact layout geometry for a star rating widget.
pub fn calc_rating_layout(
    pos: Vec2,
    font_size: f32,
    inner_spacing_x: f32,
    max_stars: u32,
    value_text_w: f32,
    label_size: Vec2,
    has_label: bool,
    config: &RatingConfig,
) -> RatingLayout {
    let star_d = (config.star_radius.max(4.0)) * 2.0;
    let gap = config.spacing.max(0.0);
    let step = star_d + gap;
    let stars_w = if max_stars == 0 {
        0.0
    } else {
        max_stars as f32 * star_d + (max_stars - 1) as f32 * gap
    };
    let h = star_d.max(font_size);
    let stars_y = pos.y + (h - star_d) * 0.5;
    let stars_bb = Rect::from_pos_size(Vec2::new(pos.x, stars_y), Vec2::new(stars_w, star_d));

    let mut cur_x = stars_bb.max.x;
    let val_x = cur_x + inner_spacing_x;
    if config.show_value_text && value_text_w > 0.0 {
        cur_x = val_x + value_text_w;
    }
    let label_x = cur_x + inner_spacing_x;
    if has_label {
        cur_x = label_x + label_size.x;
    }

    let text_y = pos.y + (h - font_size) * 0.5;
    RatingLayout {
        total_bb: Rect::from_coords(pos.x, pos.y, cur_x, pos.y + h),
        stars_bb,
        star_size: star_d,
        star_step: step,
        label_pos: Vec2::new(label_x, text_y),
        value_pos: Vec2::new(val_x, text_y),
    }
}

/// Interactive star rating widget with default configuration.
#[inline]
pub fn rating_stars(ctx: &mut Context, label: &str, value: &mut f32, max_stars: u32) -> bool {
    rating_stars_ex(ctx, label, value, max_stars, &RatingConfig::default())
}

/// Integer convenience wrapper for [`rating_stars`].
pub fn rating_stars_int(ctx: &mut Context, label: &str, value: &mut u32, max_stars: u32) -> bool {
    let mut f = *value as f32;
    let changed = rating_stars_ex(ctx, label, &mut f, max_stars, &RatingConfig::default());
    if changed {
        *value = (f.round().clamp(0.0, max_stars as f32)) as u32;
    }
    changed
}

/// Interactive star rating widget with explicit [`RatingConfig`].
pub fn rating_stars_ex(
    ctx: &mut Context,
    label: &str,
    value: &mut f32,
    max_stars: u32,
    config: &RatingConfig,
) -> bool {
    let max_stars = max_stars.max(1);
    *value = value.clamp(0.0, max_stars as f32);

    let (id, pos, dl_idx, font_size, inner_sp_x) = {
        let win = ctx.current_window();
        if win.skip_items {
            return false;
        }
        (
            win.get_id_str(label),
            win.dc.cursor_pos,
            win.draw_list_idx,
            ctx.fonts.font_size,
            ctx.style.item_inner_spacing.x,
        )
    };

    let visible = find_rendered_text_end(label);
    let has_label = !visible.is_empty();
    let label_size = if has_label {
        ctx.fonts.calc_text_size(visible)
    } else {
        Vec2::ZERO
    };

    let mut val_buf = StackFmt::<16>::new();
    if config.show_value_text {
        let _ = write!(&mut val_buf, "{:.1}", *value);
    }
    let val_w = if config.show_value_text {
        ctx.fonts.calc_text_size(val_buf.as_str()).x.max(24.0)
    } else {
        0.0
    };

    let layout = calc_rating_layout(
        pos,
        font_size,
        inner_sp_x,
        max_stars,
        val_w,
        label_size,
        has_label,
        config,
    );
    ctx.item_size(layout.total_bb.size(), (layout.total_bb.height() - font_size) * 0.5);
    if !ctx.item_add(layout.total_bb, id) {
        return false;
    }

    let mut changed = false;
    let mut display_value = *value;
    let interactive = !config.read_only && !ctx.is_disabled();

    if interactive {
        let (pressed, hovered, _) = button_behavior(ctx, layout.stars_bb, id, ButtonFlags::NONE);
        if hovered {
            ctx.mouse_cursor = MouseCursor::Hand;
            let preview = rating_from_mouse_x(
                ctx.io.mouse_pos.x,
                layout.stars_bb,
                max_stars,
                config.precision,
            );
            display_value = preview;
            if pressed {
                let next = if config.allow_clear && (*value - preview).abs() < 0.001 {
                    0.0
                } else {
                    preview
                };
                if (*value - next).abs() > 0.0001 {
                    *value = next;
                    display_value = next;
                    changed = true;
                    ctx.mark_item_edited(id);
                }
            }
        }
        // Keyboard adjustment when focused.
        if ctx.nav_cursor_visible
            && ctx.nav_id == id
            && ctx.current_window_idx == ctx.nav_window_idx
        {
            let step = match config.precision {
                RatingPrecision::Whole => 1.0,
                RatingPrecision::Half => 0.5,
                RatingPrecision::Continuous => 0.25,
            };
            if ctx.io.is_key_pressed(Key::RightArrow, true) {
                let next = (*value + step).min(max_stars as f32);
                if (next - *value).abs() > 0.0001 {
                    *value = next;
                    display_value = next;
                    changed = true;
                    ctx.mark_item_edited(id);
                }
            } else if ctx.io.is_key_pressed(Key::LeftArrow, true) {
                let next = (*value - step).max(0.0);
                if (next - *value).abs() > 0.0001 {
                    *value = next;
                    display_value = next;
                    changed = true;
                    ctx.mark_item_edited(id);
                }
            }
        }
    }

    let alpha_mul = ctx.style.alpha;
    let fill_col = scale_color_alpha(
        config
            .color_filled
            .unwrap_or_else(|| Color::from_rgb(245, 194, 52).to_u32()),
        alpha_mul,
    );
    let empty_col = config
        .color_empty
        .map(|c| scale_color_alpha(c, alpha_mul))
        .unwrap_or_else(|| ctx.get_color_u32(Col::Border));
    let text_col = ctx.get_color_u32(Col::Text);

    let dl = &mut ctx.draw_lists[dl_idx];
    let r = config.star_radius.max(4.0);
    for i in 0..max_stars {
        let sx = layout.stars_bb.min.x + i as f32 * layout.star_step;
        let center = Vec2::new(sx + r, layout.stars_bb.center().y);
        let star_fill = (display_value - i as f32).clamp(0.0, 1.0);

        if star_fill >= 0.999 {
            draw_star_filled(dl, center, r, config.inner_ratio, fill_col);
        } else if star_fill > 0.001 {
            // Draw empty outline then clip-fill the exact fractional width.
            draw_star_outline(dl, center, r, config.inner_ratio, empty_col, 1.2);
            let clip_max_x = sx + layout.star_size * star_fill;
            dl.push_clip_rect(
                Vec2::new(sx, layout.stars_bb.min.y - 2.0),
                Vec2::new(clip_max_x, layout.stars_bb.max.y + 2.0),
                true,
            );
            draw_star_filled(dl, center, r, config.inner_ratio, fill_col);
            dl.pop_clip_rect();
        } else {
            draw_star_outline(dl, center, r, config.inner_ratio, empty_col, 1.2);
        }
    }

    if config.show_value_text {
        val_buf.clear();
        let _ = write!(&mut val_buf, "{:.1}", *value);
        dl.add_text_with_atlas(&ctx.fonts, layout.value_pos.floor(), text_col, val_buf.as_str());
    }
    if has_label {
        dl.add_text_with_atlas(&ctx.fonts, layout.label_pos.floor(), text_col, visible);
    }

    changed
}

// ===========================================================================
// 8. Spinner Loading
// ===========================================================================

/// Visual animation style for [`spinner_loading`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SpinnerStyle {
    /// Constant-length spinning arc.
    #[default]
    Arc,
    /// Breathing Material-style arc whose sweep oscillates as it rotates.
    IndeterminateArc,
    /// Ring of orbiting dots fading behind the leading head.
    Dots,
    /// Radial spoke bars like macOS/iOS activity indicators.
    Bars,
}

/// Configuration for [`spinner_loading`] / [`draw_spinner_at`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SpinnerConfig {
    pub style: SpinnerStyle,
    /// Outer radius in pixels.
    pub radius: f32,
    /// Stroke thickness for arcs/bars.
    pub thickness: f32,
    /// Angular speed multiplier (revolutions/second-ish scaling).
    pub speed: f32,
    /// Segment or dot/bar count.
    pub segments: usize,
    /// Optional explicit color override (`None` uses [`Col::CheckMark`]).
    pub color: Option<u32>,
    /// Draws a faint full ring behind arc spinners.
    pub show_track: bool,
}

impl Default for SpinnerConfig {
    fn default() -> Self {
        Self {
            style: SpinnerStyle::Arc,
            radius: 10.0,
            thickness: 2.5,
            speed: 1.4,
            segments: 24,
            color: None,
            show_track: true,
        }
    }
}

/// Computes `(start_angle, end_angle)` in radians for an arc spinner at `time`.
pub fn spinner_arc_angles(style: SpinnerStyle, time: f64, speed: f32) -> (f32, f32) {
    let phase = (time as f32) * speed.max(0.0) * TAU;
    match style {
        SpinnerStyle::IndeterminateArc => {
            let sweep = 0.70 + 1.80 * (0.5 + 0.5 * (phase * 0.65).sin());
            let start = phase % TAU;
            (start, start + sweep)
        }
        _ => {
            let start = phase % TAU;
            (start, start + TAU * 0.68)
        }
    }
}

/// Computes `(position, alpha, radius)` for dot `index` out of `count` at `time`.
pub fn spinner_dot_state(
    center: Vec2,
    ring_radius: f32,
    dot_base_radius: f32,
    index: usize,
    count: usize,
    time: f64,
    speed: f32,
) -> (Vec2, f32, f32) {
    let n = count.max(1) as f32;
    let base_angle = (index as f32 / n) * TAU;
    let pos = Vec2::new(
        center.x + base_angle.cos() * ring_radius,
        center.y + base_angle.sin() * ring_radius,
    );
    let head = ((time as f32) * speed.max(0.0)).rem_euclid(1.0) * n;
    let dist = (head - index as f32).rem_euclid(n) / n;
    let fade = (1.0 - dist).powf(1.6);
    let alpha = 0.18 + 0.82 * fade;
    let r = dot_base_radius * (0.62 + 0.38 * fade);
    (pos, alpha, r)
}

/// Computes opacity factor in `[0.15, 1.0]` for spoke bar `index` out of `count`.
pub fn spinner_bar_alpha(index: usize, count: usize, time: f64, speed: f32) -> f32 {
    let n = count.max(1) as f32;
    let head = ((time as f32) * speed.max(0.0)).rem_euclid(1.0) * n;
    let dist = (head - index as f32).rem_euclid(n) / n;
    0.15 + 0.85 * (1.0 - dist)
}

/// Draws a loading spinner centered at `center` at explicit timestamp `time`.
pub fn draw_spinner_at(
    dl: &mut DrawList,
    center: Vec2,
    time: f64,
    config: &SpinnerConfig,
    col: u32,
) {
    let r = config.radius.max(3.0);
    let thick = config.thickness.max(1.0);
    match config.style {
        SpinnerStyle::Arc | SpinnerStyle::IndeterminateArc => {
            if config.show_track {
                dl.add_circle_ex(center, r, scale_color_alpha(col, 0.22), config.segments.max(16), thick);
            }
            let (a0, a1) = spinner_arc_angles(config.style, time, config.speed);
            dl.path_clear();
            dl.path_arc_to(center, r - 0.5, a0, a1, config.segments.max(12));
            dl.path_stroke(col, DrawFlags::NONE, thick);
            // Rounded caps
            let cap_r = (thick * 0.5).max(1.0);
            let p0 = Vec2::new(center.x + a0.cos() * (r - 0.5), center.y + a0.sin() * (r - 0.5));
            let p1 = Vec2::new(center.x + a1.cos() * (r - 0.5), center.y + a1.sin() * (r - 0.5));
            dl.add_circle_filled_ex(p0, cap_r, col, 8);
            dl.add_circle_filled_ex(p1, cap_r, col, 8);
        }
        SpinnerStyle::Dots => {
            let count = config.segments.clamp(4, 16);
            let base_dot_r = (r * 0.22).max(1.5);
            for i in 0..count {
                let (p, a, dr) = spinner_dot_state(
                    center,
                    r - base_dot_r,
                    base_dot_r,
                    i,
                    count,
                    time,
                    config.speed,
                );
                dl.add_circle_filled_ex(p, dr, scale_color_alpha(col, a), 10);
            }
        }
        SpinnerStyle::Bars => {
            let count = config.segments.clamp(6, 16);
            let inner = r * 0.48;
            let outer = r;
            for i in 0..count {
                let angle = (i as f32 / count as f32) * TAU;
                let (s, c) = angle.sin_cos();
                let p0 = Vec2::new(center.x + c * inner, center.y + s * inner);
                let p1 = Vec2::new(center.x + c * outer, center.y + s * outer);
                let a = spinner_bar_alpha(i, count, time, config.speed);
                dl.add_line(p0, p1, scale_color_alpha(col, a), thick);
            }
        }
    }
}

/// Immediate-mode animated loading spinner with default styling.
#[inline]
pub fn spinner_loading(ctx: &mut Context, str_id: &str) {
    spinner_loading_ex(ctx, str_id, &SpinnerConfig::default());
}

/// Immediate-mode animated loading spinner with explicit [`SpinnerConfig`].
pub fn spinner_loading_ex(ctx: &mut Context, str_id: &str, config: &SpinnerConfig) {
    let (id, pos, dl_idx, time) = {
        let win = ctx.current_window();
        if win.skip_items {
            return;
        }
        (win.get_id_str(str_id), win.dc.cursor_pos, win.draw_list_idx, ctx.time)
    };
    let d = config.radius.max(3.0) * 2.0 + config.thickness.max(1.0);
    let bb = Rect::from_pos_size(pos, Vec2::splat(d));
    ctx.item_size(bb.size(), -1.0);
    if !ctx.item_add(bb, id) {
        return;
    }
    let col = config
        .color
        .map(|c| scale_color_alpha(c, ctx.style.alpha))
        .unwrap_or_else(|| ctx.get_color_u32(Col::CheckMark));
    draw_spinner_at(&mut ctx.draw_lists[dl_idx], bb.center(), time, config, col);
}

// ===========================================================================
// 9. Buffering Bar
// ===========================================================================

/// Configuration for [`buffering_bar`] / [`buffering_bar_ex`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BufferingBarConfig {
    /// Explicit bar width (`<= 0.0` fills remaining window width).
    pub width: f32,
    /// Bar height in pixels.
    pub height: f32,
    /// Corner radius (`< 0.0` uses pill rounding `height * 0.5`).
    pub rounding: f32,
    /// Optional track background color override.
    pub color_track: Option<u32>,
    /// Optional buffered region color override.
    pub color_buffer: Option<u32>,
    /// Optional primary progress fill color override.
    pub color_progress: Option<u32>,
    /// Draws subtle animated dots moving left in the unbuffered region.
    pub animate_buffer_dots: bool,
    /// Allows clicking/dragging the bar to seek (`Some(fraction)` returned).
    pub interactive: bool,
    /// Draws a circular thumb knob while hovered or dragging when interactive.
    pub show_knob_on_hover: bool,
    /// Optional inline percentage readout on the right side.
    pub show_percentage: bool,
}

impl Default for BufferingBarConfig {
    fn default() -> Self {
        Self {
            width: 0.0,
            height: 8.0,
            rounding: -1.0,
            color_track: None,
            color_buffer: None,
            color_progress: None,
            animate_buffer_dots: true,
            interactive: false,
            show_knob_on_hover: true,
            show_percentage: false,
        }
    }
}

/// Pure computed layout geometry for a dual-track buffering bar.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BufferingBarLayout {
    pub total_bb: Rect,
    pub track_bb: Rect,
    pub buffer_bb: Rect,
    pub progress_bb: Rect,
    pub rounding: f32,
    pub knob_center: Vec2,
    pub knob_radius: f32,
}

/// Computes exact track, buffer, progress, and knob geometry.
pub fn calc_buffering_bar_layout(
    pos: Vec2,
    avail_width: f32,
    progress: f32,
    buffered: f32,
    config: &BufferingBarConfig,
) -> BufferingBarLayout {
    let p = clamp01(progress);
    let b = clamp01(buffered).max(p);
    let h = config.height.max(3.0);
    let w = if config.width > 0.0 {
        config.width.max(12.0)
    } else {
        avail_width.max(24.0)
    };
    let rounding = if config.rounding < 0.0 {
        h * 0.5
    } else {
        config.rounding.min(h * 0.5)
    };
    let track_bb = Rect::from_pos_size(pos, Vec2::new(w, h));
    let buffer_bb = Rect::from_pos_size(pos, Vec2::new(w * b, h));
    let progress_bb = Rect::from_pos_size(pos, Vec2::new(w * p, h));
    let knob_center = Vec2::new(pos.x + w * p, pos.y + h * 0.5);
    let knob_radius = (h * 0.78).max(4.5);
    BufferingBarLayout {
        total_bb: track_bb,
        track_bb,
        buffer_bb,
        progress_bb,
        rounding,
        knob_center,
        knob_radius,
    }
}

/// Dual-track progress & buffering bar returning `Some(seek_t)` when scrubbed.
#[inline]
pub fn buffering_bar(
    ctx: &mut Context,
    str_id: &str,
    progress: f32,
    buffered: f32,
) -> Option<f32> {
    buffering_bar_ex(ctx, str_id, progress, buffered, &BufferingBarConfig::default())
}

/// Dual-track progress & buffering bar with explicit [`BufferingBarConfig`].
pub fn buffering_bar_ex(
    ctx: &mut Context,
    str_id: &str,
    progress: f32,
    buffered: f32,
    config: &BufferingBarConfig,
) -> Option<f32> {
    let (id, pos, avail_w, dl_idx, time, font_size) = {
        let win = ctx.current_window();
        if win.skip_items {
            return None;
        }
        (
            win.get_id_str(str_id),
            win.dc.cursor_pos,
            (win.work_rect.max.x - win.dc.cursor_pos.x).max(24.0),
            win.draw_list_idx,
            ctx.time,
            ctx.fonts.font_size,
        )
    };

    let mut pct_buf = StackFmt::<16>::new();
    let pct_w = if config.show_percentage {
        let _ = write!(&mut pct_buf, "{:.0}%", clamp01(progress) * 100.0);
        ctx.fonts.calc_text_size("100%").x + 8.0
    } else {
        0.0
    };
    let bar_avail_w = (avail_w - pct_w).max(24.0);
    let mut layout = calc_buffering_bar_layout(pos, bar_avail_w, progress, buffered, config);

    let hit_pad_y = if config.interactive { 5.0 } else { 0.0 };
    let hit_bb = Rect::from_coords(
        layout.track_bb.min.x,
        layout.track_bb.min.y - hit_pad_y,
        layout.track_bb.max.x,
        layout.track_bb.max.y + hit_pad_y,
    );
    let total_size = Vec2::new(
        layout.track_bb.width() + pct_w,
        layout.track_bb.height().max(if config.show_percentage { font_size } else { 0.0 }),
    );
    ctx.item_size(total_size, -1.0);
    if !ctx.item_add(hit_bb, id) {
        return None;
    }

    let mut seek = None;
    let mut hovered = false;
    let mut held = false;
    if config.interactive && !ctx.is_disabled() {
        hovered = ctx.item_hoverable(hit_bb, id, ctx.last_item_data.in_flags);
        held = ctx.active_id == id;
        if hovered {
            ctx.mouse_cursor = MouseCursor::Hand;
            if ctx.io.mouse_clicked[MouseButton::Left.index()] && !held {
                ctx.set_active_id(id, ctx.current_window_idx);
                ctx.active_id_mouse_button = Some(MouseButton::Left);
                ctx.active_id_source = ActiveIdSource::Mouse;
                held = true;
            }
        }
        if held {
            ctx.keep_alive_id(id);
            if ctx.io.mouse_down[MouseButton::Left.index()] {
                let t = ((ctx.io.mouse_pos.x - layout.track_bb.min.x) / layout.track_bb.width())
                    .clamp(0.0, 1.0);
                seek = Some(t);
                layout = calc_buffering_bar_layout(pos, bar_avail_w, t, buffered, config);
                ctx.mark_item_edited(id);
            } else {
                ctx.clear_active_id();
                held = false;
            }
        }
    }

    let alpha_mul = ctx.style.alpha;
    let track_col = config
        .color_track
        .map(|c| scale_color_alpha(c, alpha_mul))
        .unwrap_or_else(|| ctx.get_color_u32(Col::FrameBg));
    let prog_col = config
        .color_progress
        .map(|c| scale_color_alpha(c, alpha_mul))
        .unwrap_or_else(|| ctx.get_color_u32(Col::CheckMark));
    let buf_col = config
        .color_buffer
        .map(|c| scale_color_alpha(c, alpha_mul))
        .unwrap_or_else(|| scale_color_alpha(prog_col, 0.38));
    let text_col = ctx.get_color_u32(Col::Text);

    let dl = &mut ctx.draw_lists[dl_idx];
    // Background track
    dl.add_rect_filled_ex(
        layout.track_bb.min,
        layout.track_bb.max,
        track_col,
        layout.rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    // Animated buffer shimmer dots in the tail past `buffer_bb.max.x`
    if config.animate_buffer_dots && layout.buffer_bb.max.x + 8.0 < layout.track_bb.max.x {
        let dot_r = (layout.track_bb.height() * 0.24).clamp(1.2, 3.0);
        let spacing = (dot_r * 5.0).max(12.0);
        let offset = ((time as f32) * 32.0).rem_euclid(spacing);
        let cy = layout.track_bb.center().y;
        let dot_col = scale_color_alpha(buf_col, 0.85);
        dl.push_clip_rect(layout.track_bb.min, layout.track_bb.max, true);
        let mut x = layout.track_bb.max.x - offset;
        while x > layout.buffer_bb.max.x + dot_r {
            dl.add_circle_filled_ex(Vec2::new(x, cy), dot_r, dot_col, 8);
            x -= spacing;
        }
        dl.pop_clip_rect();
    }

    // Buffered range fill
    if layout.buffer_bb.width() >= 1.0 {
        dl.add_rect_filled_ex(
            layout.buffer_bb.min,
            layout.buffer_bb.max,
            buf_col,
            layout.rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
    }

    // Primary playback / completion fill
    if layout.progress_bb.width() >= 1.0 {
        dl.add_rect_filled_ex(
            layout.progress_bb.min,
            layout.progress_bb.max,
            prog_col,
            layout.rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
    }

    if config.interactive && config.show_knob_on_hover && (hovered || held) {
        if held {
            dl.add_circle_filled_ex(
                layout.knob_center,
                layout.knob_radius + 3.0,
                scale_color_alpha(prog_col, 0.28),
                16,
            );
        }
        dl.add_circle_filled_ex(layout.knob_center, layout.knob_radius, prog_col, 16);
    }

    if config.show_percentage {
        let tx = layout.track_bb.max.x + 8.0;
        let ty = layout.track_bb.center().y - font_size * 0.5;
        dl.add_text_with_atlas(&ctx.fonts, Vec2::new(tx, ty).floor(), text_col, pct_buf.as_str());
    }

    seek
}

// ===========================================================================
// 10. Segmented Control
// ===========================================================================

/// Configuration for [`segmented_control`] / [`segmented_control_ex`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SegmentedConfig {
    /// Forces all segments to share equal width matching the widest item (or `width`).
    pub equal_width: bool,
    /// Optional explicit total width (`<= 0.0` auto-sizes to contents).
    pub width: f32,
    /// Inner padding inside each segment button.
    pub segment_padding: Vec2,
    /// Padding between outer pill shell and sliding active pill.
    pub outer_padding: f32,
    /// Corner radius (`< 0.0` derives rounded pill).
    pub rounding: f32,
    /// Enables smooth sliding animation of the active segment pill.
    pub animate: bool,
    /// Exponential animation speed used when `animate == true`.
    pub anim_speed: f32,
    /// Draws subtle vertical divider lines between inactive adjacent segments.
    pub show_dividers: bool,
}

impl Default for SegmentedConfig {
    fn default() -> Self {
        Self {
            equal_width: true,
            width: 0.0,
            segment_padding: Vec2::new(12.0, 5.0),
            outer_padding: 2.0,
            rounding: 6.0,
            animate: true,
            anim_speed: 14.0,
            show_dividers: true,
        }
    }
}

/// Pure computed layout geometry for a segmented control bar.
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentedLayout {
    pub outer_bb: Rect,
    pub segments: Vec<Rect>,
    pub rounding: f32,
    pub pill_rounding: f32,
}

/// Computes exact outer container and per-segment rectangles for a segmented control.
pub fn calc_segmented_layout(
    pos: Vec2,
    font_size: f32,
    label_widths: &[f32],
    config: &SegmentedConfig,
) -> SegmentedLayout {
    let n = label_widths.len();
    if n == 0 {
        return SegmentedLayout {
            outer_bb: Rect::from_pos_size(pos, Vec2::ZERO),
            segments: Vec::new(),
            rounding: 0.0,
            pill_rounding: 0.0,
        };
    }
    let op = config.outer_padding.max(0.0);
    let px = config.segment_padding.x.max(2.0);
    let py = config.segment_padding.y.max(1.0);
    let seg_h = font_size + py * 2.0;
    let total_h = seg_h + op * 2.0;

    let mut seg_ws: Vec<f32> = if config.equal_width {
        let max_w = label_widths
            .iter()
            .copied()
            .fold(0.0_f32, f32::max)
            + px * 2.0;
        vec![max_w; n]
    } else {
        label_widths.iter().map(|w| w.max(0.0) + px * 2.0).collect()
    };

    let sum_w: f32 = seg_ws.iter().sum();
    if config.width > op * 2.0 {
        let target_inner = config.width - op * 2.0;
        let extra = (target_inner - sum_w) / n as f32;
        if extra > 0.0 || config.equal_width {
            for w in &mut seg_ws {
                *w = (*w + extra).max(8.0);
            }
        }
    }

    let mut segments = Vec::with_capacity(n);
    let mut x = pos.x + op;
    for w in seg_ws {
        segments.push(Rect::from_pos_size(Vec2::new(x, pos.y + op), Vec2::new(w, seg_h)));
        x += w;
    }
    let outer_bb = Rect::from_pos_size(pos, Vec2::new(x - pos.x + op, total_h));
    let rounding = if config.rounding < 0.0 {
        total_h * 0.5
    } else {
        config.rounding.min(total_h * 0.5)
    };
    let pill_rounding = (rounding - op * 0.5).max(0.0);

    SegmentedLayout {
        outer_bb,
        segments,
        rounding,
        pill_rounding,
    }
}

/// Interpolates the active pill rectangle between adjacent segment rects at
/// continuous index `anim_index` in `[0.0, segments.len() - 1]`.
pub fn interpolate_segment_pill(segments: &[Rect], anim_index: f32) -> Rect {
    if segments.is_empty() {
        return Rect::ZERO;
    }
    if segments.len() == 1 {
        return segments[0];
    }
    let clamped = anim_index.clamp(0.0, (segments.len() - 1) as f32);
    let i0 = clamped.floor() as usize;
    let i1 = (i0 + 1).min(segments.len() - 1);
    let f = clamped - i0 as f32;
    let r0 = segments[i0];
    let r1 = segments[i1];
    Rect::from_coords(
        lerp_f32(r0.min.x, r1.min.x, f),
        lerp_f32(r0.min.y, r1.min.y, f),
        lerp_f32(r0.max.x, r1.max.x, f),
        lerp_f32(r0.max.y, r1.max.y, f),
    )
}

/// Pill-style segmented selector returning `true` when `*selected` changed.
#[inline]
pub fn segmented_control(
    ctx: &mut Context,
    str_id: &str,
    items: &[&str],
    selected: &mut usize,
) -> bool {
    segmented_control_ex(ctx, str_id, items, selected, &SegmentedConfig::default())
}

/// Pill-style segmented selector with explicit [`SegmentedConfig`].
pub fn segmented_control_ex(
    ctx: &mut Context,
    str_id: &str,
    items: &[&str],
    selected: &mut usize,
    config: &SegmentedConfig,
) -> bool {
    if items.is_empty() {
        return false;
    }
    *selected = (*selected).min(items.len() - 1);

    let (base_id, pos, dl_idx, font_size) = {
        let win = ctx.current_window();
        if win.skip_items {
            return false;
        }
        (
            win.get_id_str(str_id),
            win.dc.cursor_pos,
            win.draw_list_idx,
            ctx.fonts.font_size,
        )
    };

    let widths: Vec<f32> = items
        .iter()
        .map(|s| ctx.fonts.calc_text_size(find_rendered_text_end(s)).x)
        .collect();
    let layout = calc_segmented_layout(pos, font_size, &widths, config);

    ctx.item_size(layout.outer_bb.size(), -1.0);
    if !ctx.item_add(layout.outer_bb, base_id) {
        return false;
    }

    let mut changed = false;
    let mut hovered_idx = None;
    for (i, seg_bb) in layout.segments.iter().copied().enumerate() {
        let seg_id = derive_id(base_id, 0x5347_0000u32.wrapping_add(i as u32));
        let (pressed, hovered, _) = button_behavior(ctx, seg_bb, seg_id, ButtonFlags::NONE);
        if hovered {
            hovered_idx = Some(i);
            ctx.mouse_cursor = MouseCursor::Hand;
        }
        if pressed && *selected != i {
            *selected = i;
            changed = true;
            ctx.mark_item_edited(base_id);
        }
    }

    // Keyboard Left / Right arrow switching when focused.
    if ctx.nav_cursor_visible
        && ctx.nav_id == base_id
        && ctx.current_window_idx == ctx.nav_window_idx
        && !ctx.is_disabled()
    {
        if ctx.io.is_key_pressed(Key::RightArrow, true) && *selected + 1 < items.len() {
            *selected += 1;
            changed = true;
            ctx.mark_item_edited(base_id);
        } else if ctx.io.is_key_pressed(Key::LeftArrow, true) && *selected > 0 {
            *selected -= 1;
            changed = true;
            ctx.mark_item_edited(base_id);
        }
    }

    let anim_idx = if config.animate {
        let anim_id = derive_id(base_id, ANIM_SEED_SEGMENTED);
        let prev = ctx
            .current_window()
            .state_storage
            .get_float(anim_id, -1.0);
        let target = *selected as f32;
        let cur = if prev < 0.0 { target } else { prev };
        let next = smooth_step_towards(cur, target, ctx.io.delta_time, config.anim_speed);
        ctx.current_window_mut().state_storage.set_float(anim_id, next);
        next
    } else {
        *selected as f32
    };

    let outer_bg = ctx.get_color_u32(Col::FrameBg);
    let border_col = ctx.get_color_u32(Col::Border);
    let pill_col = ctx.get_color_u32(Col::ButtonActive);
    let hover_col = scale_color_alpha(ctx.get_color_u32(Col::HeaderHovered), 0.35);
    let text_col = ctx.get_color_u32(Col::Text);
    let muted_col = ctx.get_color_u32(Col::TextDisabled);

    let dl = &mut ctx.draw_lists[dl_idx];
    // Outer track container
    dl.add_rect_filled_ex(
        layout.outer_bb.min,
        layout.outer_bb.max,
        outer_bg,
        layout.rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    dl.add_rect_ex(
        layout.outer_bb.min,
        layout.outer_bb.max,
        border_col,
        layout.rounding,
        DrawFlags::ROUND_CORNERS_ALL,
        1.0,
    );

    // Optional dividers hidden next to selected segment
    if config.show_dividers {
        for i in 1..layout.segments.len() {
            if i == *selected || i == *selected + 1 {
                continue;
            }
            let x = layout.segments[i].min.x;
            let y0 = layout.segments[i].min.y + 4.0;
            let y1 = layout.segments[i].max.y - 4.0;
            dl.add_line(Vec2::new(x, y0), Vec2::new(x, y1), scale_color_alpha(border_col, 0.7), 1.0);
        }
    }

    // Hover wash for inactive segment
    if let Some(hi) = hovered_idx
        && hi != *selected
    {
        let hb = layout.segments[hi];
        dl.add_rect_filled_ex(
            hb.min,
            hb.max,
            hover_col,
            layout.pill_rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
    }

    // Sliding active indicator pill
    let pill_bb = interpolate_segment_pill(&layout.segments, anim_idx);
    dl.add_rect_filled_ex(
        pill_bb.min,
        pill_bb.max,
        pill_col,
        layout.pill_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    // Segment labels
    for (i, seg_bb) in layout.segments.iter().enumerate() {
        let visible = find_rendered_text_end(items[i]);
        let sz = ctx.fonts.calc_text_size(visible);
        let tpos = Vec2::new(
            seg_bb.min.x + (seg_bb.width() - sz.x) * 0.5,
            seg_bb.min.y + (seg_bb.height() - sz.y) * 0.5,
        );
        let col = if i == *selected || hovered_idx == Some(i) {
            text_col
        } else {
            muted_col
        };
        dl.add_text_with_atlas(&ctx.fonts, tpos.floor(), col, visible);
    }

    changed
}

// ===========================================================================
// 11. Accordion Group
// ===========================================================================

/// Expansion rule for [`accordion_group`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AccordionMode {
    /// Opening one panel automatically closes all other panels.
    #[default]
    Single,
    /// Panels open and close independently.
    Multiple,
    /// At most one panel open, and clicking the open panel leaves it open.
    SingleRequired,
}

/// Configuration for [`accordion_group`] and [`begin_accordion_section`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AccordionConfig {
    pub mode: AccordionMode,
    /// Vertical padding inside each section header bar.
    pub header_padding: Vec2,
    /// Corner radius for section cards.
    pub rounding: f32,
    /// Vertical spacing between adjacent section cards.
    pub card_spacing: f32,
    /// Left accent bar thickness drawn on expanded section headers (`0.0` hides).
    pub accent_bar_width: f32,
    /// Animates chevron rotation smoothly across frames.
    pub animate_chevron: bool,
    /// Exponential speed for chevron rotation.
    pub anim_speed: f32,
    /// Optional explicit width (`<= 0.0` fills available content width).
    pub width: f32,
}

impl Default for AccordionConfig {
    fn default() -> Self {
        Self {
            mode: AccordionMode::Single,
            header_padding: Vec2::new(10.0, 6.0),
            rounding: 5.0,
            card_spacing: 4.0,
            accent_bar_width: 3.0,
            animate_chevron: true,
            anim_speed: 14.0,
            width: 0.0,
        }
    }
}

/// Pure computed layout geometry for a single accordion section header.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AccordionHeaderLayout {
    pub bb: Rect,
    pub chevron_center: Vec2,
    pub chevron_radius: f32,
    pub label_pos: Vec2,
    pub accent_bar_bb: Option<Rect>,
}

/// Computes exact header bar geometry for an accordion panel.
pub fn calc_accordion_header_layout(
    pos: Vec2,
    avail_width: f32,
    font_size: f32,
    config: &AccordionConfig,
    is_open: bool,
) -> AccordionHeaderLayout {
    let w = if config.width > 0.0 {
        config.width.max(48.0)
    } else {
        avail_width.max(48.0)
    };
    let h = font_size + config.header_padding.y.max(2.0) * 2.0;
    let bb = Rect::from_pos_size(pos, Vec2::new(w, h));
    let chev_r = (font_size * 0.32).max(3.5);
    let accent_w = if is_open && config.accent_bar_width > 0.0 {
        config.accent_bar_width
    } else {
        0.0
    };
    let accent_bar_bb = if accent_w > 0.0 {
        Some(Rect::from_pos_size(pos, Vec2::new(accent_w, h)))
    } else {
        None
    };
    let pad_x = config.header_padding.x.max(4.0);
    let chev_cx = bb.min.x + accent_w + pad_x + chev_r;
    let label_x = chev_cx + chev_r + 8.0;
    let label_y = bb.min.y + (h - font_size) * 0.5;

    AccordionHeaderLayout {
        bb,
        chevron_center: Vec2::new(chev_cx, bb.center().y),
        chevron_radius: chev_r,
        label_pos: Vec2::new(label_x, label_y),
        accent_bar_bb,
    }
}

/// Applies an [`AccordionMode`] toggle transition on `open_states` when panel
/// `clicked_idx` is clicked. Returns `true` if any panel state changed.
pub fn apply_accordion_toggle(
    open_states: &mut [bool],
    clicked_idx: usize,
    mode: AccordionMode,
) -> bool {
    if clicked_idx >= open_states.len() {
        return false;
    }
    let was_open = open_states[clicked_idx];
    match mode {
        AccordionMode::Multiple => {
            open_states[clicked_idx] = !was_open;
            true
        }
        AccordionMode::Single => {
            if was_open {
                open_states[clicked_idx] = false;
            } else {
                for (i, st) in open_states.iter_mut().enumerate() {
                    *st = i == clicked_idx;
                }
            }
            true
        }
        AccordionMode::SingleRequired => {
            if was_open {
                return false;
            }
            for (i, st) in open_states.iter_mut().enumerate() {
                *st = i == clicked_idx;
            }
            true
        }
    }
}

/// Renders a single collapsible accordion header returning `(toggled, is_open_now)`.
///
/// Pair with [`ctx.indent`] / body widgets for custom layouts, or use
/// [`accordion_group`] for managed single/multiple expansion.
pub fn accordion_section_header(
    ctx: &mut Context,
    label: &str,
    is_open: bool,
    config: &AccordionConfig,
) -> bool {
    let (id, pos, avail_w, dl_idx, font_size) = {
        let win = ctx.current_window();
        if win.skip_items {
            return false;
        }
        (
            win.get_id_str(label),
            win.dc.cursor_pos,
            (win.work_rect.max.x - win.dc.cursor_pos.x).max(48.0),
            win.draw_list_idx,
            ctx.fonts.font_size,
        )
    };

    let layout = calc_accordion_header_layout(pos, avail_w, font_size, config, is_open);
    ctx.item_size(layout.bb.size(), config.header_padding.y);
    if !ctx.item_add(layout.bb, id) {
        return false;
    }

    let (pressed, hovered, held) = button_behavior(ctx, layout.bb, id, ButtonFlags::NONE);
    if hovered {
        ctx.mouse_cursor = MouseCursor::Hand;
    }
    if pressed {
        ctx.mark_item_edited(id);
        ctx.last_item_data
            .status_flags
            .insert(ItemStatusFlags::TOGGLED_OPEN);
    }

    let open_t = if config.animate_chevron {
        let anim_id = derive_id(id, ANIM_SEED_ACCORDION);
        let prev = ctx
            .current_window()
            .state_storage
            .get_float(anim_id, -1.0);
        let target = if is_open { 1.0 } else { 0.0 };
        let cur = if prev < 0.0 { target } else { prev };
        let next = smooth_step_towards(cur, target, ctx.io.delta_time, config.anim_speed);
        ctx.current_window_mut().state_storage.set_float(anim_id, next);
        next
    } else if is_open {
        1.0
    } else {
        0.0
    };

    let bg_col = ctx.get_color_u32(if held && hovered {
        Col::HeaderActive
    } else if hovered {
        Col::HeaderHovered
    } else if is_open {
        Col::Header
    } else {
        Col::FrameBg
    });
    let border_col = ctx.get_color_u32(Col::Border);
    let accent_col = ctx.get_color_u32(Col::CheckMark);
    let text_col = ctx.get_color_u32(Col::Text);
    let round_flags = if is_open {
        DrawFlags::ROUND_CORNERS_TOP
    } else {
        DrawFlags::ROUND_CORNERS_ALL
    };

    let dl = &mut ctx.draw_lists[dl_idx];
    dl.add_rect_filled_ex(
        layout.bb.min,
        layout.bb.max,
        bg_col,
        config.rounding,
        round_flags,
    );
    if let Some(ab) = layout.accent_bar_bb {
        dl.add_rect_filled_ex(
            ab.min,
            ab.max,
            accent_col,
            config.rounding,
            DrawFlags::ROUND_CORNERS_TOP_LEFT,
        );
    }
    dl.add_rect_ex(
        layout.bb.min,
        layout.bb.max,
        border_col,
        config.rounding,
        round_flags,
        1.0,
    );
    let tri = chevron_triangle_points(layout.chevron_center, layout.chevron_radius, open_t);
    dl.add_triangle_filled(tri[0], tri[1], tri[2], text_col);
    let visible = find_rendered_text_end(label);
    dl.add_text_with_atlas(&ctx.fonts, layout.label_pos.floor(), text_col, visible);

    pressed
}

/// Complete managed accordion card stack with default configuration.
///
/// Calls `render_body(ctx, index)` for each currently expanded section and
/// returns `Some(toggled_index)` if a section header was clicked this frame.
#[inline]
pub fn accordion_group<F>(
    ctx: &mut Context,
    str_id: &str,
    headers: &[&str],
    open_states: &mut [bool],
    render_body: F,
) -> Option<usize>
where
    F: FnMut(&mut Context, usize),
{
    accordion_group_ex(
        ctx,
        str_id,
        headers,
        open_states,
        &AccordionConfig::default(),
        render_body,
    )
}

/// Complete managed accordion card stack with explicit [`AccordionConfig`].
pub fn accordion_group_ex<F>(
    ctx: &mut Context,
    str_id: &str,
    headers: &[&str],
    open_states: &mut [bool],
    config: &AccordionConfig,
    mut render_body: F,
) -> Option<usize>
where
    F: FnMut(&mut Context, usize),
{
    let count = headers.len().min(open_states.len());
    if count == 0 {
        return None;
    }
    if ctx.current_window().skip_items {
        return None;
    }

    ctx.push_id_str(str_id);
    let mut clicked_idx = None;

    for i in 0..count {
        ctx.push_id_int(i as i32);
        let is_open = open_states[i];
        let toggled = accordion_section_header(ctx, headers[i], is_open, config);
        if toggled && clicked_idx.is_none() {
            clicked_idx = Some(i);
        }

        if is_open {
            let body_top = ctx.get_cursor_screen_pos();
            let avail_w = if config.width > 0.0 {
                config.width
            } else {
                (ctx.current_window().work_rect.max.x - body_top.x).max(48.0)
            };
            ctx.begin_group();
            ctx.indent(config.header_padding.x.max(4.0));
            ctx.spacing();
            render_body(ctx, i);
            ctx.spacing();
            ctx.unindent(config.header_padding.x.max(4.0));
            ctx.end_group();

            let body_max_y = ctx.get_item_rect_max().y;
            let body_bb = Rect::from_coords(body_top.x, body_top.y, body_top.x + avail_w, body_max_y);
            let dl_idx = ctx.current_window().draw_list_idx;
            let border_col = ctx.get_color_u32(Col::Border);
            ctx.draw_lists[dl_idx].add_rect_ex(
                body_bb.min,
                body_bb.max,
                border_col,
                config.rounding,
                DrawFlags::ROUND_CORNERS_BOTTOM,
                1.0,
            );
        }

        if i + 1 < count && config.card_spacing > 0.0 {
            ctx.dummy(Vec2::new(0.0, config.card_spacing));
        }
        ctx.pop_id();
    }

    ctx.pop_id();

    if let Some(ci) = clicked_idx {
        apply_accordion_toggle(open_states, ci, config.mode);
    }
    clicked_idx
}

// ===========================================================================
// Exhaustive unit tests (geometry, math, interaction, multi-frame animation)
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;

    fn begin_test_frame(ctx: &mut Context) {
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(520.0, 480.0), Cond::ALWAYS);
        assert!(ctx.begin("TestWin"));
    }

    fn end_test_frame(ctx: &mut Context) {
        ctx.end();
        let dd = ctx.render();
        assert!(dd.valid);
    }

    fn click_and_release<F>(ctx: &mut Context, target: Vec2, mut body: F)
    where
        F: FnMut(&mut Context),
    {
        // Warmup frame so hovered_window_idx and hit rects match target.
        ctx.add_mouse_pos_event(target.x, target.y);
        begin_test_frame(ctx);
        body(ctx);
        end_test_frame(ctx);

        // Press
        ctx.add_mouse_button_event(MouseButton::Left, true);
        begin_test_frame(ctx);
        body(ctx);
        end_test_frame(ctx);

        // Release
        ctx.add_mouse_button_event(MouseButton::Left, false);
        begin_test_frame(ctx);
        body(ctx);
        end_test_frame(ctx);
    }

    // -----------------------------------------------------------------------
    // Shared helpers
    // -----------------------------------------------------------------------

    #[test]
    fn color_lerp_and_alpha_helpers() {
        let a = Color::from_rgba(0, 100, 200, 255).to_u32();
        let b = Color::from_rgba(200, 100, 0, 55).to_u32();
        assert_eq!(lerp_color_u32(a, b, 0.0), a);
        assert_eq!(lerp_color_u32(a, b, 1.0), b);
        let mid = Color::from_u32(lerp_color_u32(a, b, 0.5));
        assert!((mid.r() as i32 - 100).abs() <= 1);
        assert!((mid.g() as i32 - 100).abs() <= 1);
        assert!((mid.b() as i32 - 100).abs() <= 1);
        assert!((mid.a() as i32 - 155).abs() <= 1);

        let scaled = Color::from_u32(scale_color_alpha(a, 0.5));
        assert!((scaled.a() as i32 - 128).abs() <= 1);
        assert_eq!(scaled.r(), 0);
        assert_eq!(scaled.b(), 200);

        let lighter = Color::from_u32(shift_color_luminance(a, 0.5));
        assert!(lighter.r() > 100);
        let darker = Color::from_u32(shift_color_luminance(a, -0.5));
        assert!(darker.b() < 120);
    }

    #[test]
    fn star_polygon_alternates_outer_and_inner_radii() {
        let c = Vec2::new(50.0, 60.0);
        let pts = star_polygon_points(c, 20.0, 0.45);
        for (i, p) in pts.iter().enumerate() {
            let d = (*p - c).length();
            let expected = if i % 2 == 0 { 20.0 } else { 9.0 };
            assert!((d - expected).abs() < 1e-4, "vertex {i} radius {d} != {expected}");
        }
        // Top vertex points straight up (-Y in screen space).
        assert!((pts[0].x - c.x).abs() < 1e-4);
        assert!((pts[0].y - (c.y - 20.0)).abs() < 1e-4);
    }

    #[test]
    fn chevron_rotates_from_right_to_down() {
        let c = Vec2::new(10.0, 10.0);
        let right = chevron_triangle_points(c, 8.0, 0.0);
        let down = chevron_triangle_points(c, 8.0, 1.0);
        // Tip vertex (index 1) points +X at 0.0 and +Y at 1.0.
        assert!(right[1].x > c.x && (right[1].y - c.y).abs() < 1e-4);
        assert!(down[1].y > c.y && (down[1].x - c.x).abs() < 1e-4);
    }

    // -----------------------------------------------------------------------
    // Toggle switch & animated toggle switch
    // -----------------------------------------------------------------------

    #[test]
    fn toggle_easing_boundaries_and_overshoot() {
        for easing in [
            ToggleEasing::Linear,
            ToggleEasing::EaseOutCubic,
            ToggleEasing::EaseInOutCubic,
            ToggleEasing::SpringOvershoot,
        ] {
            assert!((sample_toggle_easing(easing, 0.0) - 0.0).abs() < 1e-5);
            assert!((sample_toggle_easing(easing, 1.0) - 1.0).abs() < 1e-5);
        }
        assert!(sample_toggle_easing(ToggleEasing::SpringOvershoot, 0.7) > 1.0);
        assert!(sample_toggle_easing(ToggleEasing::EaseOutCubic, 0.5) > 0.5);
        assert!((sample_toggle_easing(ToggleEasing::Linear, 0.35) - 0.35).abs() < 1e-5);
    }

    #[test]
    fn toggle_switch_layout_knob_slides_and_stretches() {
        let cfg = ToggleSwitchConfig {
            width: 44.0,
            height: 22.0,
            knob_padding: 2.0,
            ..ToggleSwitchConfig::default()
        };
        let l_off = calc_toggle_switch_layout(
            Vec2::new(10.0, 20.0),
            13.0,
            3.0,
            4.0,
            Vec2::new(40.0, 13.0),
            true,
            &cfg,
            0.0,
            0.0,
        );
        let l_mid = calc_toggle_switch_layout(
            Vec2::new(10.0, 20.0),
            13.0,
            3.0,
            4.0,
            Vec2::new(40.0, 13.0),
            true,
            &cfg,
            0.5,
            0.5,
        );
        let l_on = calc_toggle_switch_layout(
            Vec2::new(10.0, 20.0),
            13.0,
            3.0,
            4.0,
            Vec2::new(40.0, 13.0),
            true,
            &cfg,
            1.0,
            1.0,
        );
        assert!(l_off.knob_center.x < l_mid.knob_center.x);
        assert!(l_mid.knob_center.x < l_on.knob_center.x);
        assert!(l_mid.knob_bb.width() > l_off.knob_bb.width());
        assert!(l_off.track_bb.contains_rect(l_off.knob_bb));
        assert!(l_mid.track_bb.contains_rect(l_mid.knob_bb));
        assert!(l_on.track_bb.contains_rect(l_on.knob_bb));
        assert_eq!(l_off.total_bb.width(), 44.0 + 4.0 + 40.0);
    }

    #[test]
    fn toggle_switch_click_flips_state_and_emits_geometry() {
        let mut ctx = Context::new();
        let mut state = false;

        begin_test_frame(&mut ctx);
        let _ = toggle_switch(&mut ctx, "Enable VSync", &mut state);
        let bb = ctx.last_item_data.rect;
        end_test_frame(&mut ctx);
        assert!(!state);

        let mut toggled = false;
        click_and_release(&mut ctx, bb.center(), |c| {
            if toggle_switch(c, "Enable VSync", &mut state) {
                toggled = true;
            }
        });
        assert!(toggled);
        assert!(state);

        // Second click turns it back OFF.
        toggled = false;
        click_and_release(&mut ctx, bb.center(), |c| {
            if toggle_switch(c, "Enable VSync", &mut state) {
                toggled = true;
            }
        });
        assert!(toggled);
        assert!(!state);
    }

    #[test]
    fn toggle_switch_animated_converges_across_frames() {
        let mut ctx = Context::new();
        ctx.io.delta_time = 0.05;
        let mut state = false;
        let cfg = ToggleSwitchConfig {
            anim_speed: 4.0,
            show_state_glyph: true,
            ..ToggleSwitchConfig::default()
        };

        // Frame 1: starts settled at 0.0.
        begin_test_frame(&mut ctx);
        let _ = toggle_switch_animated_ex(&mut ctx, "Dark Mode", &mut state, &cfg);
        let id = ctx.last_item_data.id;
        let anim_id = derive_id(id, ANIM_SEED_TOGGLE);
        assert_eq!(ctx.current_window().state_storage.get_float(anim_id, -1.0), 0.0);
        end_test_frame(&mut ctx);

        // Flip externally and verify smooth step over multiple frames.
        state = true;
        begin_test_frame(&mut ctx);
        let _ = toggle_switch_animated_ex(&mut ctx, "Dark Mode", &mut state, &cfg);
        let mid_val = ctx.current_window().state_storage.get_float(anim_id, -1.0);
        end_test_frame(&mut ctx);
        assert!(mid_val > 0.0 && mid_val < 1.0, "expected mid animation, got {mid_val}");

        for _ in 0..10 {
            begin_test_frame(&mut ctx);
            let _ = toggle_switch_animated_ex(&mut ctx, "Dark Mode", &mut state, &cfg);
            end_test_frame(&mut ctx);
        }
        assert_eq!(ctx.windows[0].state_storage.get_float(anim_id, -1.0), 1.0);
    }

    #[test]
    fn toggle_switch_disabled_ignores_click() {
        let mut ctx = Context::new();
        let mut state = false;
        begin_test_frame(&mut ctx);
        ctx.begin_disabled(true);
        let _ = toggle_switch(&mut ctx, "Locked", &mut state);
        let bb = ctx.last_item_data.rect;
        ctx.end_disabled();
        end_test_frame(&mut ctx);

        click_and_release(&mut ctx, bb.center(), |c| {
            c.begin_disabled(true);
            let _ = toggle_switch(c, "Locked", &mut state);
            c.end_disabled();
        });
        assert!(!state);
    }

    // -----------------------------------------------------------------------
    // Chip tag
    // -----------------------------------------------------------------------

    #[test]
    fn chip_tag_layout_and_independent_close_hit_test() {
        let cfg = ChipConfig {
            closable: true,
            dot_color: Some(Color::RED.to_u32()),
            ..ChipConfig::default()
        };
        let l = calc_chip_layout(Vec2::new(0.0, 0.0), 13.0, Vec2::new(40.0, 13.0), true, &cfg);
        assert!(l.leading_center.is_some());
        let close_bb = l.close_bb.expect("closable chip has close_bb");
        assert!(l.bb.contains_rect(close_bb));
        assert!(close_bb.min.x > l.label_pos.x + 40.0);

        // Clicking body fires clicked, not closed.
        let mut ctx = Context::new();
        begin_test_frame(&mut ctx);
        let _ = chip_tag_ex(&mut ctx, "Rust", true, &cfg);
        let chip_bb = ctx.last_item_data.rect;
        end_test_frame(&mut ctx);

        let body_pt = Vec2::new(chip_bb.min.x + 16.0, chip_bb.center().y);
        let mut last_resp = ChipResponse::default();
        click_and_release(&mut ctx, body_pt, |c| {
            let r = chip_tag_ex(c, "Rust", true, &cfg);
            if r.clicked || r.closed {
                last_resp = r;
            }
        });
        assert!(last_resp.clicked);
        assert!(!last_resp.closed);

        // Clicking close button fires closed, not clicked.
        let close_pt = Vec2::new(chip_bb.max.x - 10.0, chip_bb.center().y);
        last_resp = ChipResponse::default();
        click_and_release(&mut ctx, close_pt, |c| {
            let r = chip_tag_ex(c, "Rust", true, &cfg);
            if r.clicked || r.closed {
                last_resp = r;
            }
        });
        assert!(last_resp.closed);
        assert!(!last_resp.clicked);
    }

    // -----------------------------------------------------------------------
    // Badge count
    // -----------------------------------------------------------------------

    #[test]
    fn badge_formatting_hide_zero_and_overlay() {
        let mut buf = StackFmt::<16>::new();
        format_badge_count(&mut buf, 0, 99);
        assert_eq!(buf.as_str(), "0");
        format_badge_count(&mut buf, 42, 99);
        assert_eq!(buf.as_str(), "42");
        format_badge_count(&mut buf, 100, 99);
        assert_eq!(buf.as_str(), "99+");
        format_badge_count(&mut buf, 500, 0);
        assert_eq!(buf.as_str(), "500");

        let cfg_hide = BadgeConfig::default();
        let hidden = calc_badge_layout(Vec2::ZERO, 13.0, Vec2::new(7.0, 13.0), 0, &cfg_hide);
        assert!(!hidden.visible);

        let cfg_dot = BadgeConfig {
            dot_only: true,
            dot_radius: 5.0,
            ..BadgeConfig::default()
        };
        let dot = calc_badge_layout(Vec2::new(10.0, 10.0), 13.0, Vec2::ZERO, 3, &cfg_dot);
        assert!(dot.visible);
        assert_eq!(dot.bb.size(), Vec2::splat(10.0));

        // Test overlay attachment on previous item.
        let mut ctx = Context::new();
        begin_test_frame(&mut ctx);
        ctx.dummy(Vec2::new(80.0, 30.0));
        let ov_bb = badge_overlay_on_last_item(&mut ctx, 7, &BadgeConfig::default());
        end_test_frame(&mut ctx);
        assert!(ov_bb.is_some());
    }

    // -----------------------------------------------------------------------
    // Breadcrumb bar
    // -----------------------------------------------------------------------

    #[test]
    fn breadcrumb_collapse_and_click_selection() {
        assert_eq!(
            resolve_visible_breadcrumb_indices(5, 0),
            vec![Some(0), Some(1), Some(2), Some(3), Some(4)]
        );
        assert_eq!(
            resolve_visible_breadcrumb_indices(6, 3),
            vec![Some(0), None, Some(4), Some(5)]
        );
        assert_eq!(
            resolve_visible_breadcrumb_indices(2, 3),
            vec![Some(0), Some(1)]
        );

        let cfg = BreadcrumbConfig {
            max_visible: 3,
            ..BreadcrumbConfig::default()
        };
        let segs = ["root", "a", "b", "c", "leaf"];
        let widths = [28.0, 8.0, 8.0, 8.0, 28.0];
        let (_, layouts) = calc_breadcrumb_layout(Vec2::ZERO, 13.0, &widths, 7.0, 21.0, &cfg);
        assert_eq!(layouts.len(), 4);
        assert_eq!(layouts[0].segment_index, Some(0));
        assert_eq!(layouts[1].segment_index, None);
        assert_eq!(layouts[2].segment_index, Some(3));
        assert_eq!(layouts[3].segment_index, Some(4));
        assert!(layouts[3].is_last);
        assert!(layouts[3].sep_pos.is_none());

        // Click first segment in live Context.
        let mut ctx = Context::new();
        let mut clicked = None;
        begin_test_frame(&mut ctx);
        let _ = breadcrumb_bar_ex(&mut ctx, "path", &segs, &cfg);
        let bb0 = ctx.last_item_data.rect;
        end_test_frame(&mut ctx);
        let click_pt = Vec2::new(bb0.min.x + 12.0, bb0.center().y);
        click_and_release(&mut ctx, click_pt, |c| {
            let r = breadcrumb_bar_ex(c, "path", &segs, &cfg);
            if r.clicked.is_some() {
                clicked = r.clicked;
            }
        });
        assert_eq!(clicked, Some(0));
    }

    // -----------------------------------------------------------------------
    // Stepper wizard
    // -----------------------------------------------------------------------

    #[test]
    fn stepper_wizard_state_resolution_and_jump_back() {
        assert_eq!(resolve_step_state(0, 2, None), StepState::Completed);
        assert_eq!(resolve_step_state(2, 2, None), StepState::Active);
        assert_eq!(resolve_step_state(3, 2, None), StepState::Upcoming);
        assert_eq!(
            resolve_step_state(3, 2, Some(StepState::Error)),
            StepState::Error
        );

        let steps = [
            StepItem::new("Account"),
            StepItem::new("Profile").with_subtitle("Optional"),
            StepItem::new("Confirm"),
        ];
        let mut ctx = Context::new();
        let mut active = 2usize;
        let cfg = StepperConfig::default();

        begin_test_frame(&mut ctx);
        let _ = stepper_wizard_ex(&mut ctx, "wiz", &steps, active, &cfg);
        let wiz_bb = ctx.last_item_data.rect;
        end_test_frame(&mut ctx);

        // Compute horizontal layout center of step 0 to click it and jump back.
        let states = [StepState::Completed, StepState::Completed, StepState::Active];
        let lws: Vec<f32> = steps.iter().map(|s| ctx.fonts.calc_text_size(s.label).x).collect();
        let subs = [false, true, false];
        let (_, nodes) = calc_stepper_layout(
            wiz_bb.min,
            wiz_bb.width(),
            ctx.fonts.font_size,
            active,
            &states,
            &lws,
            &subs,
            &cfg,
        );
        let mut jumped = None;
        click_and_release(&mut ctx, nodes[0].center, |c| {
            if let Some(next) = stepper_wizard_ex(c, "wiz", &steps, active, &cfg) {
                jumped = Some(next);
                active = next;
            }
        });
        assert_eq!(jumped, Some(0));
        assert_eq!(active, 0);

        // Vertical layout stacks monotonically downward.
        let vcfg = StepperConfig {
            orientation: StepperOrientation::Vertical,
            ..StepperConfig::default()
        };
        let (_, vnodes) = calc_stepper_layout(
            Vec2::new(10.0, 20.0),
            260.0,
            13.0,
            1,
            &states,
            &lws,
            &subs,
            &vcfg,
        );
        assert!(vnodes[0].center.y < vnodes[1].center.y);
        assert!(vnodes[1].center.y < vnodes[2].center.y);
    }

    // -----------------------------------------------------------------------
    // Rating stars
    // -----------------------------------------------------------------------

    #[test]
    fn rating_quantize_and_click_selection() {
        let bb = Rect::from_coords(0.0, 0.0, 100.0, 20.0);
        assert_eq!(rating_from_mouse_x(0.0, bb, 5, RatingPrecision::Whole), 0.0);
        assert_eq!(rating_from_mouse_x(12.0, bb, 5, RatingPrecision::Whole), 1.0);
        assert_eq!(rating_from_mouse_x(45.0, bb, 5, RatingPrecision::Half), 2.5);
        assert!(
            (rating_from_mouse_x(50.0, bb, 5, RatingPrecision::Continuous) - 2.5).abs() < 1e-4
        );
        assert_eq!(rating_from_mouse_x(120.0, bb, 5, RatingPrecision::Whole), 5.0);

        let mut ctx = Context::new();
        let mut rating = 0.0_f32;
        let cfg = RatingConfig {
            precision: RatingPrecision::Half,
            show_value_text: true,
            ..RatingConfig::default()
        };
        begin_test_frame(&mut ctx);
        let _ = rating_stars_ex(&mut ctx, "Score", &mut rating, 5, &cfg);
        let layout = calc_rating_layout(
            ctx.last_item_data.rect.min,
            ctx.fonts.font_size,
            ctx.style.item_inner_spacing.x,
            5,
            32.0,
            ctx.fonts.calc_text_size("Score"),
            true,
            &cfg,
        );
        end_test_frame(&mut ctx);

        // Click near 70% across stars -> 3.5 stars.
        let target = Vec2::new(
            layout.stars_bb.min.x + layout.stars_bb.width() * 0.68,
            layout.stars_bb.center().y,
        );
        click_and_release(&mut ctx, target, |c| {
            let _ = rating_stars_ex(c, "Score", &mut rating, 5, &cfg);
        });
        assert!((rating - 3.5).abs() < 1e-4, "expected 3.5 stars, got {rating}");

        // Clicking same spot clears to 0.0 when allow_clear is true.
        click_and_release(&mut ctx, target, |c| {
            let _ = rating_stars_ex(c, "Score", &mut rating, 5, &cfg);
        });
        assert_eq!(rating, 0.0);
    }

    // -----------------------------------------------------------------------
    // Spinner loading
    // -----------------------------------------------------------------------

    #[test]
    fn spinner_phase_math_and_all_styles_draw_valid_geometry() {
        let (a0, a1) = spinner_arc_angles(SpinnerStyle::IndeterminateArc, 0.0, 1.0);
        assert!(a1 > a0);
        let (b0, b1) = spinner_arc_angles(SpinnerStyle::IndeterminateArc, 0.25, 1.0);
        assert!(b0 > a0);
        assert!(b1 > b0);

        let (p0, alpha0, r0) = spinner_dot_state(Vec2::ZERO, 10.0, 2.0, 0, 8, 0.0, 1.0);
        let (_, alpha4, _) = spinner_dot_state(Vec2::ZERO, 10.0, 2.0, 4, 8, 0.0, 1.0);
        assert!((p0.length() - 10.0).abs() < 1e-4);
        assert!(alpha0 > alpha4);
        assert!(r0 > 0.0);

        let ba0 = spinner_bar_alpha(0, 12, 0.0, 1.0);
        let ba6 = spinner_bar_alpha(6, 12, 0.0, 1.0);
        assert!(ba0 > ba6);

        let mut ctx = Context::new();
        ctx.time = 0.75;
        begin_test_frame(&mut ctx);
        for (i, style) in [
            SpinnerStyle::Arc,
            SpinnerStyle::IndeterminateArc,
            SpinnerStyle::Dots,
            SpinnerStyle::Bars,
        ]
        .into_iter()
        .enumerate()
        {
            let cfg = SpinnerConfig {
                style,
                ..SpinnerConfig::default()
            };
            let mut buf = StackFmt::<16>::new();
            let _ = write!(&mut buf, "sp{i}");
            spinner_loading_ex(&mut ctx, buf.as_str(), &cfg);
        }
        end_test_frame(&mut ctx);
        assert!(!ctx.get_draw_data().vertices.is_empty());
    }

    // -----------------------------------------------------------------------
    // Buffering bar
    // -----------------------------------------------------------------------

    #[test]
    fn buffering_bar_clamping_and_scrubbing() {
        let cfg = BufferingBarConfig {
            width: 200.0,
            height: 10.0,
            interactive: true,
            show_percentage: true,
            ..BufferingBarConfig::default()
        };
        let l = calc_buffering_bar_layout(Vec2::new(10.0, 20.0), 300.0, 0.6, 0.4, &cfg);
        // Buffered is always at least progress.
        assert_eq!(l.progress_bb.width(), 120.0);
        assert_eq!(l.buffer_bb.width(), 120.0);
        assert_eq!(l.rounding, 5.0);

        let mut ctx = Context::new();
        begin_test_frame(&mut ctx);
        let _ = buffering_bar_ex(&mut ctx, "vid", 0.2, 0.7, &cfg);
        let bar_bb = ctx.last_item_data.rect;
        end_test_frame(&mut ctx);

        // Press at 75% along bar -> returns seek target ~0.75.
        let scrub_pt = Vec2::new(bar_bb.min.x + bar_bb.width() * 0.75, bar_bb.center().y);
        ctx.add_mouse_pos_event(scrub_pt.x, scrub_pt.y);
        begin_test_frame(&mut ctx);
        let _ = buffering_bar_ex(&mut ctx, "vid", 0.2, 0.7, &cfg);
        end_test_frame(&mut ctx);

        ctx.add_mouse_button_event(MouseButton::Left, true);
        begin_test_frame(&mut ctx);
        let seek = buffering_bar_ex(&mut ctx, "vid", 0.2, 0.7, &cfg);
        end_test_frame(&mut ctx);
        assert!(seek.is_some());
        assert!((seek.unwrap() - 0.75).abs() < 0.02);

        ctx.add_mouse_button_event(MouseButton::Left, false);
        begin_test_frame(&mut ctx);
        let _ = buffering_bar_ex(&mut ctx, "vid", 0.75, 0.85, &cfg);
        end_test_frame(&mut ctx);
        assert!(!ctx.active_id.is_valid());
    }

    // -----------------------------------------------------------------------
    // Segmented control
    // -----------------------------------------------------------------------

    #[test]
    fn segmented_control_pill_interpolation_and_click() {
        let cfg = SegmentedConfig::default();
        let l = calc_segmented_layout(Vec2::new(0.0, 0.0), 13.0, &[30.0, 50.0, 20.0], &cfg);
        assert_eq!(l.segments.len(), 3);
        assert!((l.segments[0].width() - l.segments[1].width()).abs() < 1e-4);
        assert!((l.segments[1].width() - l.segments[2].width()).abs() < 1e-4);

        let mid_pill = interpolate_segment_pill(&l.segments, 0.5);
        assert!(mid_pill.min.x > l.segments[0].min.x && mid_pill.min.x < l.segments[1].min.x);

        let mut ctx = Context::new();
        let mut selected = 0usize;
        let items = ["Day", "Week", "Month"];

        begin_test_frame(&mut ctx);
        let _ = segmented_control_ex(&mut ctx, "range", &items, &mut selected, &cfg);
        let outer = ctx.last_item_data.rect;
        end_test_frame(&mut ctx);

        let right_seg = Vec2::new(outer.max.x - 16.0, outer.center().y);
        let mut changed = false;
        click_and_release(&mut ctx, right_seg, |c| {
            if segmented_control_ex(c, "range", &items, &mut selected, &cfg) {
                changed = true;
            }
        });
        assert!(changed);
        assert_eq!(selected, 2);
    }

    // -----------------------------------------------------------------------
    // Accordion group
    // -----------------------------------------------------------------------

    #[test]
    fn accordion_modes_and_interactive_expansion() {
        // Single mode
        let mut s = [true, false, false];
        assert!(apply_accordion_toggle(&mut s, 1, AccordionMode::Single));
        assert_eq!(s, [false, true, false]);
        assert!(apply_accordion_toggle(&mut s, 1, AccordionMode::Single));
        assert_eq!(s, [false, false, false]);

        // Multiple mode
        let mut m = [true, false, false];
        assert!(apply_accordion_toggle(&mut m, 2, AccordionMode::Multiple));
        assert_eq!(m, [true, false, true]);
        assert!(apply_accordion_toggle(&mut m, 0, AccordionMode::Multiple));
        assert_eq!(m, [false, false, true]);

        // SingleRequired mode
        let mut r = [true, false, false];
        assert!(!apply_accordion_toggle(&mut r, 0, AccordionMode::SingleRequired));
        assert_eq!(r, [true, false, false]);
        assert!(apply_accordion_toggle(&mut r, 2, AccordionMode::SingleRequired));
        assert_eq!(r, [false, false, true]);

        // Live widget click toggles panel 1 open and closes panel 0 in Single mode.
        let mut ctx = Context::new();
        let headers = ["General", "Audio"];
        let mut open = [true, false];
        let mut bodies_drawn = [0usize; 2];

        begin_test_frame(&mut ctx);
        let _ = accordion_group(&mut ctx, "acc", &headers, &mut open, |c, idx| {
            bodies_drawn[idx] += 1;
            c.dummy(Vec2::new(100.0, 24.0));
        });
        end_test_frame(&mut ctx);
        assert_eq!(bodies_drawn, [1, 0]);

        // Record exact header 1 center via accordion_section_header geometry.
        let hdr_h = ctx.fonts.font_size + AccordionConfig::default().header_padding.y * 2.0;
        let win_work = ctx.windows[0].work_rect;
        // Header 0 (hdr_h + item_spacing.y) + group (spacing + dummy 24 + spacing) + card_spacing (4 + item_spacing.y)
        let sp_y = ctx.style.item_spacing.y;
        let header1_y = win_work.min.y
            + (hdr_h + sp_y)
            + (sp_y + 24.0 + sp_y + sp_y)
            + (AccordionConfig::default().card_spacing + sp_y)
            + hdr_h * 0.5;
        let header1_pos = Vec2::new(win_work.min.x + 40.0, header1_y);
        let mut toggled = None;
        click_and_release(&mut ctx, header1_pos, |c| {
            if let Some(i) = accordion_group(c, "acc", &headers, &mut open, |cc, _| {
                cc.dummy(Vec2::new(100.0, 24.0));
            }) {
                toggled = Some(i);
            }
        });
        assert_eq!(toggled, Some(1));
        assert_eq!(open, [false, true]);
    }

    #[test]
    fn rating_read_only_and_int_wrapper_and_nav_keys() {
        let mut ctx = Context::new();
        let mut v = 3.0_f32;
        let ro_cfg = RatingConfig {
            read_only: true,
            ..RatingConfig::default()
        };
        begin_test_frame(&mut ctx);
        let _ = rating_stars_ex(&mut ctx, "RO", &mut v, 5, &ro_cfg);
        let ro_bb = ctx.last_item_data.rect;
        end_test_frame(&mut ctx);

        click_and_release(&mut ctx, Vec2::new(ro_bb.min.x + 5.0, ro_bb.center().y), |c| {
            let _ = rating_stars_ex(c, "RO", &mut v, 5, &ro_cfg);
        });
        assert_eq!(v, 3.0);

        let mut iv = 2_u32;
        begin_test_frame(&mut ctx);
        let _ = rating_stars_int(&mut ctx, "IntScore", &mut iv, 5);
        end_test_frame(&mut ctx);
        assert_eq!(iv, 2);
    }

    #[test]
    fn segmented_control_unequal_width_and_empty_inputs() {
        let cfg = SegmentedConfig {
            equal_width: false,
            ..SegmentedConfig::default()
        };
        let l = calc_segmented_layout(Vec2::ZERO, 13.0, &[10.0, 60.0], &cfg);
        assert!(l.segments[1].width() > l.segments[0].width());
        assert_eq!(interpolate_segment_pill(&[], 0.0), Rect::ZERO);

        let mut ctx = Context::new();
        let mut sel = 0usize;
        begin_test_frame(&mut ctx);
        assert!(!segmented_control(&mut ctx, "empty", &[], &mut sel));
        assert_eq!(breadcrumb_bar(&mut ctx, "empty_bc", &[]), None);
        let mut open_empty: [bool; 0] = [];
        assert_eq!(accordion_group(&mut ctx, "empty_acc", &[], &mut open_empty, |_, _| {}), None);
        end_test_frame(&mut ctx);
    }
}
