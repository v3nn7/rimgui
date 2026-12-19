// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Port of Dear ImGui's `DragFloatRange2` and `DragIntRange2` widgets
//! (`imgui_widgets.cpp`).
//!
//! Renders a pair of linked min/max draggable scalar controls that share the
//! current item width and enforce the ordering invariant `min <= max` (along
//! with optional outer bounds `v_min < v_max`). Formatting uses zero-allocation
//! [`StackFmt`] buffers supporting printf-style format strings.

use core::fmt::Write as _;

use crate::context::Context;
use crate::internal::ActiveIdSource;
use crate::types::{
    Col, DrawFlags, ItemFlags, MouseButton, MouseCursor, Rect, SliderFlags, StackFmt, Vec2,
    find_rendered_text_end,
};
use crate::widgets::{align_text_to_frame_padding, text_unformatted};

const DEFAULT_FLOAT_FORMAT: &str = "%.3f";
const DEFAULT_INT_FORMAT: &str = "%d";
const FMT_BUF_CAP: usize = 64;
const CORE_BUF_CAP: usize = 48;
const MAX_WIDTH: usize = 64;
const MAX_PRECISION: usize = 12;

// ---------------------------------------------------------------------------
// Public API (Dear ImGui 1:1 + _ex pairs)
// ---------------------------------------------------------------------------

/// Draggable float min/max range pair matching Dear ImGui's
/// `ImGui::DragFloatRange2` with default format `"%.3f"` and
/// [`SliderFlags::NONE`].
///
/// When `v_min >= v_max` (for example `0.0, 0.0`), the outer bounds are
/// unbounded (`-f32::MAX..=f32::MAX`), while the linked ordering constraint
/// `*v_current_min <= *v_current_max` is still enforced.
#[inline]
pub fn drag_float_range2(
    ctx: &mut Context,
    label: &str,
    v_current_min: &mut f32,
    v_current_max: &mut f32,
    v_speed: f32,
    v_min: f32,
    v_max: f32,
) -> bool {
    drag_float_range2_ex(
        ctx,
        label,
        v_current_min,
        v_current_max,
        v_speed,
        v_min,
        v_max,
        DEFAULT_FLOAT_FORMAT,
        None,
        SliderFlags::NONE,
    )
}

/// Draggable float min/max range pair with custom printf-style format strings
/// and [`SliderFlags`], matching Dear ImGui's `ImGui::DragFloatRange2`.
///
/// If `format_max` is `None`, `format_min` is reused for the maximum control.
/// Unless [`SliderFlags::NO_ROUND_TO_FORMAT`] is set, dragged values are
/// rounded to the fixed decimal precision specified by the active `%f`/`%F`
/// format string (up to 6 decimal places) before clamping.
#[allow(clippy::too_many_arguments)]
pub fn drag_float_range2_ex(
    ctx: &mut Context,
    label: &str,
    v_current_min: &mut f32,
    v_current_max: &mut f32,
    v_speed: f32,
    v_min: f32,
    v_max: f32,
    format_min: &str,
    format_max: Option<&str>,
    flags: SliderFlags,
) -> bool {
    if ctx.current_window().skip_items {
        return false;
    }

    let fmt_min = if format_min.is_empty() {
        DEFAULT_FLOAT_FORMAT
    } else {
        format_min
    };
    let fmt_max = match format_max {
        Some(f) if !f.is_empty() => f,
        _ => fmt_min,
    };

    let total_w = ctx.calc_item_width();
    let inner_sp = ctx.style.item_inner_spacing.x;
    let (w_min_item, w_max_item) = calc_range_item_widths(total_w, inner_sp);

    ctx.push_id_str(label);
    ctx.begin_group();

    let (min_lo, min_hi) = compute_float_range_min_bounds(v_min, v_max, *v_current_max);
    ctx.set_next_item_width(w_min_item);
    let mut changed = drag_range_scalar_f32(
        ctx,
        "##min",
        v_current_min,
        v_speed,
        min_lo,
        min_hi,
        fmt_min,
        flags,
    );

    ctx.same_line_ex(0.0, inner_sp);

    let (max_lo, max_hi) = compute_float_range_max_bounds(v_min, v_max, *v_current_min);
    ctx.set_next_item_width(w_max_item);
    if drag_range_scalar_f32(
        ctx,
        "##max",
        v_current_max,
        v_speed,
        max_lo,
        max_hi,
        fmt_max,
        flags,
    ) {
        changed = true;
    }

    let visible = find_rendered_text_end(label);
    if !visible.is_empty() {
        ctx.same_line_ex(0.0, inner_sp);
        align_text_to_frame_padding(ctx);
        text_unformatted(ctx, visible);
    }

    ctx.end_group();
    ctx.pop_id();

    changed
}

/// Draggable integer min/max range pair matching Dear ImGui's
/// `ImGui::DragIntRange2` with default format `"%d"` and [`SliderFlags::NONE`].
///
/// When `v_min >= v_max` (for example `0, 0`), the outer bounds are
/// unbounded (`i32::MIN..=i32::MAX`), while the linked ordering constraint
/// `*v_current_min <= *v_current_max` is still enforced.
#[inline]
pub fn drag_int_range2(
    ctx: &mut Context,
    label: &str,
    v_current_min: &mut i32,
    v_current_max: &mut i32,
    v_speed: f32,
    v_min: i32,
    v_max: i32,
) -> bool {
    drag_int_range2_ex(
        ctx,
        label,
        v_current_min,
        v_current_max,
        v_speed,
        v_min,
        v_max,
        DEFAULT_INT_FORMAT,
        None,
        SliderFlags::NONE,
    )
}

/// Draggable integer min/max range pair with custom printf-style format strings
/// and [`SliderFlags`], matching Dear ImGui's `ImGui::DragIntRange2`.
///
/// Uses exact `i32` state storage and `f64` drag arithmetic so values near
/// `i32::MIN` / `i32::MAX` or beyond `2^24` never lose precision.
/// If `format_max` is `None`, `format_min` is reused for the maximum control.
#[allow(clippy::too_many_arguments)]
pub fn drag_int_range2_ex(
    ctx: &mut Context,
    label: &str,
    v_current_min: &mut i32,
    v_current_max: &mut i32,
    v_speed: f32,
    v_min: i32,
    v_max: i32,
    format_min: &str,
    format_max: Option<&str>,
    flags: SliderFlags,
) -> bool {
    if ctx.current_window().skip_items {
        return false;
    }

    let fmt_min = if format_min.is_empty() {
        DEFAULT_INT_FORMAT
    } else {
        format_min
    };
    let fmt_max = match format_max {
        Some(f) if !f.is_empty() => f,
        _ => fmt_min,
    };

    let total_w = ctx.calc_item_width();
    let inner_sp = ctx.style.item_inner_spacing.x;
    let (w_min_item, w_max_item) = calc_range_item_widths(total_w, inner_sp);

    ctx.push_id_str(label);
    ctx.begin_group();

    let (min_lo, min_hi) = compute_int_range_min_bounds(v_min, v_max, *v_current_max);
    ctx.set_next_item_width(w_min_item);
    let mut changed = drag_range_scalar_i32(
        ctx,
        "##min",
        v_current_min,
        v_speed,
        min_lo,
        min_hi,
        fmt_min,
        flags,
    );

    ctx.same_line_ex(0.0, inner_sp);

    let (max_lo, max_hi) = compute_int_range_max_bounds(v_min, v_max, *v_current_min);
    ctx.set_next_item_width(w_max_item);
    if drag_range_scalar_i32(
        ctx,
        "##max",
        v_current_max,
        v_speed,
        max_lo,
        max_hi,
        fmt_max,
        flags,
    ) {
        changed = true;
    }

    let visible = find_rendered_text_end(label);
    if !visible.is_empty() {
        ctx.same_line_ex(0.0, inner_sp);
        align_text_to_frame_padding(ctx);
        text_unformatted(ctx, visible);
    }

    ctx.end_group();
    ctx.pop_id();

    changed
}

// ---------------------------------------------------------------------------
// Width & Linked Bounds Helpers
// ---------------------------------------------------------------------------

/// Splits `total_w` across the two range items matching Dear ImGui's
/// `PushMultiItemsWidths(2, CalcItemWidth())`, avoiding 1px rounding drift on
/// odd widths.
#[inline]
fn calc_range_item_widths(total_w: f32, inner_sp: f32) -> (f32, f32) {
    let w_one = ((total_w - inner_sp) * 0.5).max(1.0).floor();
    let w_last = (total_w - (w_one + inner_sp)).max(1.0).floor();
    (w_one, w_last)
}

#[inline]
fn sanitize_bound_f32(v: f32, fallback: f32) -> f32 {
    if v.is_nan() {
        fallback
    } else {
        v.clamp(-f32::MAX, f32::MAX)
    }
}

#[inline]
fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_nan() {
        lo
    } else if lo <= hi {
        v.clamp(lo, hi)
    } else {
        lo
    }
}

/// Computes `(min_min, min_max)` for the minimum drag control, guaranteeing
/// `min_min <= min_max` and finite bounds (never panics on inverted or NaN
/// inputs).
#[inline]
fn compute_float_range_min_bounds(v_min: f32, v_max: f32, current_max: f32) -> (f32, f32) {
    if v_min < v_max {
        let min_min = sanitize_bound_f32(v_min, -f32::MAX);
        let outer_max = sanitize_bound_f32(v_max, f32::MAX);
        let cur_max = sanitize_bound_f32(current_max, outer_max);
        let min_max = outer_max.min(cur_max).max(min_min);
        (min_min, min_max)
    } else {
        let cur_max = sanitize_bound_f32(current_max, f32::MAX);
        (-f32::MAX, cur_max)
    }
}

/// Computes `(max_min, max_max)` for the maximum drag control, guaranteeing
/// `max_min <= max_max` and finite bounds (never panics on inverted or NaN
/// inputs).
#[inline]
fn compute_float_range_max_bounds(v_min: f32, v_max: f32, current_min: f32) -> (f32, f32) {
    if v_min < v_max {
        let outer_min = sanitize_bound_f32(v_min, -f32::MAX);
        let max_max = sanitize_bound_f32(v_max, f32::MAX);
        let cur_min = sanitize_bound_f32(current_min, outer_min);
        let max_min = outer_min.max(cur_min).min(max_max);
        (max_min, max_max)
    } else {
        let cur_min = sanitize_bound_f32(current_min, -f32::MAX);
        (cur_min, f32::MAX)
    }
}

/// Computes `(min_min, min_max)` for the integer minimum drag control,
/// guaranteeing `min_min <= min_max`.
#[inline]
fn compute_int_range_min_bounds(v_min: i32, v_max: i32, current_max: i32) -> (i32, i32) {
    if v_min >= v_max {
        (i32::MIN, current_max)
    } else {
        let min_min = v_min;
        let min_max = v_max.min(current_max).max(min_min);
        (min_min, min_max)
    }
}

/// Computes `(max_min, max_max)` for the integer maximum drag control,
/// guaranteeing `max_min <= max_max`.
#[inline]
fn compute_int_range_max_bounds(v_min: i32, v_max: i32, current_min: i32) -> (i32, i32) {
    if v_min >= v_max {
        (current_min, i32::MAX)
    } else {
        let max_max = v_max;
        let max_min = v_min.max(current_min).min(max_max);
        (max_min, max_max)
    }
}

/// Computes the next float drag value with optional logarithmic scaling,
/// format rounding, and strict bounds clamping.
fn step_float_drag(
    start_val: f32,
    dx: f32,
    v_speed: f32,
    lo: f32,
    hi: f32,
    format: &str,
    flags: SliderFlags,
) -> f32 {
    let speed = if v_speed == 0.0 { 1.0 } else { v_speed };
    let mut next = if flags.contains(SliderFlags::LOGARITHMIC)
        && lo > 0.0
        && hi > lo
        && hi < f32::MAX * 0.5
    {
        let log_min = (lo as f64).ln();
        let log_max = (hi as f64).ln();
        let log_span = log_max - log_min;
        let start_clamped = (start_val as f64).clamp(lo as f64, hi as f64);
        let start_t = (start_clamped.ln() - log_min) / log_span;
        let range = (hi - lo) as f64;
        let dt = ((dx as f64) * (speed as f64)) / range.max(1e-9);
        let t = (start_t + dt).clamp(0.0, 1.0);
        (log_min + log_span * t).exp() as f32
    } else {
        start_val + dx * speed
    };

    if !flags.contains(SliderFlags::NO_ROUND_TO_FORMAT)
        && let Some(prec) = parse_float_precision_for_rounding(format)
    {
        next = round_to_float_format(next, prec);
    }

    clamp_f32(next, lo, hi)
}

/// Computes the next integer drag value in `f64` precision to avoid overflow
/// and `f32` rounding errors near `i32::MIN` / `i32::MAX`.
fn step_int_drag(start_val: i32, dx: f32, v_speed: f32, lo: i32, hi: i32) -> i32 {
    let speed = if v_speed == 0.0 { 1.0 } else { v_speed };
    let raw = (start_val as f64) + (dx as f64) * (speed as f64);
    let (clamped_lo, clamped_hi) = if lo <= hi {
        (lo as f64, hi as f64)
    } else {
        (lo as f64, lo as f64)
    };
    raw.clamp(clamped_lo, clamped_hi).round() as i32
}

// ---------------------------------------------------------------------------
// Internal Drag Scalar Controls (with custom printf formatting)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn drag_range_scalar_f32(
    ctx: &mut Context,
    label: &str,
    v: &mut f32,
    v_speed: f32,
    lo: f32,
    hi: f32,
    format: &str,
    flags: SliderFlags,
) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let pos = win.dc.cursor_pos;
    let w = ctx.calc_item_width();
    let frame_padding = ctx.style.frame_padding;
    let frame_h = ctx.get_frame_height();
    let frame_bb = Rect::from_pos_size(pos, Vec2::new(w, frame_h));

    ctx.item_size(frame_bb.size(), frame_padding.y);
    if !ctx.item_add(frame_bb, id) {
        return false;
    }

    let hovered = ctx.item_hoverable(frame_bb, id, ItemFlags::NONE);
    if hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
        let window_idx = ctx.current_window_idx;
        ctx.set_active_id(id, window_idx);
        ctx.active_id_source = ActiveIdSource::Mouse;
        ctx.active_id_drag_start_value = *v;
        ctx.active_id_drag_start_mouse_pos = ctx.io.mouse_pos;
    }

    let mut value_changed = false;
    let held = ctx.active_id == id;
    if held {
        ctx.keep_alive_id(id);
        if ctx.io.mouse_down[MouseButton::Left.index()] {
            let dx = ctx.io.mouse_pos.x - ctx.active_id_drag_start_mouse_pos.x;
            if dx != 0.0 {
                let next = step_float_drag(
                    ctx.active_id_drag_start_value,
                    dx,
                    v_speed,
                    lo,
                    hi,
                    format,
                    flags,
                );
                if next != *v {
                    *v = next;
                    value_changed = true;
                    ctx.mark_item_edited(id);
                }
            }
            ctx.mouse_cursor = MouseCursor::ResizeEW;
        } else {
            ctx.clear_active_id();
        }
    }

    let mut val_buf = StackFmt::<FMT_BUF_CAP>::new();
    format_range_float(&mut val_buf, format, *v);
    draw_drag_frame(ctx, frame_bb, hovered, held, val_buf.as_str());

    value_changed
}

#[allow(clippy::too_many_arguments)]
fn drag_range_scalar_i32(
    ctx: &mut Context,
    label: &str,
    v: &mut i32,
    v_speed: f32,
    lo: i32,
    hi: i32,
    format: &str,
    _flags: SliderFlags,
) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let pos = win.dc.cursor_pos;
    let w = ctx.calc_item_width();
    let frame_padding = ctx.style.frame_padding;
    let frame_h = ctx.get_frame_height();
    let frame_bb = Rect::from_pos_size(pos, Vec2::new(w, frame_h));

    ctx.item_size(frame_bb.size(), frame_padding.y);
    if !ctx.item_add(frame_bb, id) {
        return false;
    }

    let hovered = ctx.item_hoverable(frame_bb, id, ItemFlags::NONE);
    if hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
        let window_idx = ctx.current_window_idx;
        ctx.set_active_id(id, window_idx);
        ctx.active_id_source = ActiveIdSource::Mouse;
        ctx.active_id_drag_start_value = *v as f32;
        ctx.active_id_drag_start_mouse_pos = ctx.io.mouse_pos;
        ctx.current_window_mut().state_storage.set_int(id, *v);
    }

    let mut value_changed = false;
    let held = ctx.active_id == id;
    if held {
        ctx.keep_alive_id(id);
        if ctx.io.mouse_down[MouseButton::Left.index()] {
            let dx = ctx.io.mouse_pos.x - ctx.active_id_drag_start_mouse_pos.x;
            if dx != 0.0 {
                let start_val = ctx.current_window().state_storage.get_int(id, *v);
                let next = step_int_drag(start_val, dx, v_speed, lo, hi);
                if next != *v {
                    *v = next;
                    value_changed = true;
                    ctx.mark_item_edited(id);
                }
            }
            ctx.mouse_cursor = MouseCursor::ResizeEW;
        } else {
            ctx.clear_active_id();
        }
    }

    let mut val_buf = StackFmt::<FMT_BUF_CAP>::new();
    format_range_int(&mut val_buf, format, *v);
    draw_drag_frame(ctx, frame_bb, hovered, held, val_buf.as_str());

    value_changed
}

fn draw_drag_frame(ctx: &mut Context, frame_bb: Rect, hovered: bool, held: bool, val_text: &str) {
    let bg_col = ctx.get_color_u32(if held {
        Col::FrameBgActive
    } else if hovered {
        Col::FrameBgHovered
    } else {
        Col::FrameBg
    });
    let rounding = ctx.style.frame_rounding;
    let border = ctx.style.frame_border_size;
    let border_col = ctx.get_color_u32(Col::Border);
    let text_col = ctx.get_color_u32(Col::Text);
    let frame_padding = ctx.style.frame_padding;
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        frame_bb.min,
        frame_bb.max,
        bg_col,
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    if border > 0.0 {
        ctx.draw_lists[dl_idx].add_rect_ex(
            frame_bb.min,
            frame_bb.max,
            border_col,
            rounding,
            DrawFlags::ROUND_CORNERS_ALL,
            border,
        );
    }

    let val_sz = ctx.fonts.calc_text_size(val_text);
    let val_pos = Vec2::new(
        frame_bb.center().x - val_sz.x * 0.5,
        frame_bb.min.y + frame_padding.y,
    )
    .floor();
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, val_pos, text_col, val_text);
}

// ---------------------------------------------------------------------------
// Zero-allocation printf-style formatters (StackFmt)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default)]
struct PrintfSpec {
    plus: bool,
    space: bool,
    left_align: bool,
    zero_pad: bool,
    width: usize,
    precision: Option<usize>,
    conversion: char,
    end_idx: usize,
}

fn parse_printf_spec(fmt: &str, start_after_pct: usize) -> Option<PrintfSpec> {
    let bytes = fmt.as_bytes();
    let mut i = start_after_pct;
    let mut spec = PrintfSpec::default();

    // Flags
    while i < bytes.len() {
        match bytes[i] {
            b'+' => spec.plus = true,
            b' ' => spec.space = true,
            b'-' => spec.left_align = true,
            b'0' => spec.zero_pad = true,
            b'#' | b'\'' => {}
            _ => break,
        }
        i += 1;
    }

    // Width
    let mut width = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        width = width
            .saturating_mul(10)
            .saturating_add((bytes[i] - b'0') as usize)
            .min(MAX_WIDTH);
        i += 1;
    }
    spec.width = width;

    // Precision
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let mut prec = 0usize;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            prec = prec
                .saturating_mul(10)
                .saturating_add((bytes[i] - b'0') as usize)
                .min(MAX_PRECISION);
            i += 1;
        }
        spec.precision = Some(prec);
    }

    // Optional C length modifiers (e.g. %ld, %zu)
    while i < bytes.len() && matches!(bytes[i], b'h' | b'l' | b'z' | b't') {
        i += 1;
    }

    let ch = fmt[i..].chars().next()?;
    spec.conversion = ch;
    spec.end_idx = i + ch.len_utf8();
    Some(spec)
}

fn parse_float_precision_for_rounding(fmt: &str) -> Option<usize> {
    let bytes = fmt.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let Some(rel) = fmt[i..].find('%') else {
            break;
        };
        let pct = i + rel;
        if pct + 1 >= bytes.len() {
            break;
        }
        if bytes[pct + 1] == b'%' {
            i = pct + 2;
            continue;
        }
        let spec = parse_printf_spec(fmt, pct + 1)?;
        if matches!(spec.conversion, 'f' | 'F') {
            return spec.precision.or(Some(6));
        }
        return None;
    }
    None
}

#[inline]
fn round_to_float_format(v: f32, prec: usize) -> f32 {
    if !v.is_finite() || prec > 6 {
        return v;
    }
    let scale = match prec {
        0 => 1.0_f64,
        1 => 10.0_f64,
        2 => 100.0_f64,
        3 => 1_000.0_f64,
        4 => 10_000.0_f64,
        5 => 100_000.0_f64,
        _ => 1_000_000.0_f64,
    };
    let out = (((v as f64) * scale).round() / scale) as f32;
    if out == 0.0 { 0.0 } else { out }
}

fn write_padded_number(
    out: &mut StackFmt<FMT_BUF_CAP>,
    spec: PrintfSpec,
    sign: &str,
    digits: &str,
    allow_zero_pad: bool,
) {
    let total_len = sign.len() + digits.len();
    let pad = spec.width.saturating_sub(total_len);
    if spec.left_align {
        let _ = out.write_str(sign);
        let _ = out.write_str(digits);
        for _ in 0..pad {
            if !out.push_char(' ') {
                break;
            }
        }
    } else if spec.zero_pad && allow_zero_pad {
        let _ = out.write_str(sign);
        for _ in 0..pad {
            if !out.push_char('0') {
                break;
            }
        }
        let _ = out.write_str(digits);
    } else {
        for _ in 0..pad {
            if !out.push_char(' ') {
                break;
            }
        }
        let _ = out.write_str(sign);
        let _ = out.write_str(digits);
    }
}

fn format_float_general(buf: &mut StackFmt<CORE_BUF_CAP>, abs_val: f64, prec: usize, uppercase: bool) {
    let p = prec.clamp(1, MAX_PRECISION);
    let sci_threshold_hi = 10.0_f64.powi(p as i32);
    let use_sci = abs_val != 0.0 && (abs_val < 1e-4 || abs_val >= sci_threshold_hi);
    let mut tmp = StackFmt::<CORE_BUF_CAP>::new();
    if use_sci {
        let sci_prec = p - 1;
        if uppercase {
            let _ = write!(&mut tmp, "{:.prec$E}", abs_val, prec = sci_prec);
        } else {
            let _ = write!(&mut tmp, "{:.prec$e}", abs_val, prec = sci_prec);
        }
        let s = tmp.as_str();
        if let Some(ep) = s.find(['e', 'E']) {
            let mantissa = &s[..ep];
            let exp = &s[ep..];
            let trimmed = if mantissa.contains('.') {
                mantissa.trim_end_matches('0').trim_end_matches('.')
            } else {
                mantissa
            };
            let _ = buf.write_str(trimmed);
            let _ = buf.write_str(exp);
        } else {
            let _ = buf.write_str(s);
        }
    } else {
        let dec_places = if abs_val == 0.0 {
            0
        } else {
            let exp10 = abs_val.log10().floor() as i32;
            (p as i32 - 1 - exp10).clamp(0, MAX_PRECISION as i32) as usize
        };
        let _ = write!(&mut tmp, "{:.prec$}", abs_val, prec = dec_places);
        let s = tmp.as_str();
        let trimmed = if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.')
        } else {
            s
        };
        let _ = buf.write_str(trimmed);
    }
}

/// Formats a floating-point value using a printf-style format string directly
/// into `out` without heap allocation.
fn format_range_float(out: &mut StackFmt<FMT_BUF_CAP>, fmt: &str, value: f32) {
    let fmt = if fmt.is_empty() {
        DEFAULT_FLOAT_FORMAT
    } else {
        fmt
    };
    let val = if value == 0.0 { 0.0 } else { value };
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    let mut formatted_value = false;

    while i < bytes.len() {
        let Some(rel) = fmt[i..].find('%') else {
            let _ = out.write_str(&fmt[i..]);
            break;
        };
        let pct = i + rel;
        if pct > i {
            let _ = out.write_str(&fmt[i..pct]);
        }
        if pct + 1 >= bytes.len() {
            let _ = out.push_char('%');
            break;
        }
        if bytes[pct + 1] == b'%' {
            let _ = out.push_char('%');
            i = pct + 2;
            continue;
        }
        if formatted_value {
            let _ = out.push_char('%');
            i = pct + 1;
            continue;
        }
        let Some(spec) = parse_printf_spec(fmt, pct + 1) else {
            let _ = out.push_char('%');
            i = pct + 1;
            continue;
        };

        let mut core = StackFmt::<CORE_BUF_CAP>::new();
        let sign = if val.is_sign_negative() && !val.is_nan() {
            "-"
        } else if spec.plus {
            "+"
        } else if spec.space {
            " "
        } else {
            ""
        };
        let abs = (val as f64).abs();
        let upper = matches!(spec.conversion, 'F' | 'E' | 'G');
        let finite = val.is_finite();

        if !finite {
            if val.is_nan() {
                let _ = core.write_str(if upper { "NAN" } else { "nan" });
            } else {
                let _ = core.write_str(if upper { "INF" } else { "inf" });
            }
            write_padded_number(out, spec, sign, core.as_str(), false);
            formatted_value = true;
            i = spec.end_idx;
            continue;
        }

        match spec.conversion {
            'f' | 'F' => {
                let prec = spec.precision.unwrap_or(6);
                let _ = write!(&mut core, "{:.prec$}", abs, prec = prec);
                write_padded_number(out, spec, sign, core.as_str(), true);
                formatted_value = true;
            }
            'e' | 'E' => {
                let prec = spec.precision.unwrap_or(6);
                if upper {
                    let _ = write!(&mut core, "{:.prec$E}", abs, prec = prec);
                } else {
                    let _ = write!(&mut core, "{:.prec$e}", abs, prec = prec);
                }
                write_padded_number(out, spec, sign, core.as_str(), true);
                formatted_value = true;
            }
            'g' | 'G' => {
                let prec = spec.precision.unwrap_or(6);
                format_float_general(&mut core, abs, prec, upper);
                write_padded_number(out, spec, sign, core.as_str(), true);
                formatted_value = true;
            }
            _ => {
                let _ = out.write_str(&fmt[pct..spec.end_idx]);
            }
        }
        i = spec.end_idx;
    }
}

/// Formats a signed 32-bit integer using a printf-style format string directly
/// into `out` without heap allocation.
fn format_range_int(out: &mut StackFmt<FMT_BUF_CAP>, fmt: &str, value: i32) {
    let fmt = if fmt.is_empty() {
        DEFAULT_INT_FORMAT
    } else {
        fmt
    };
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    let mut formatted_value = false;

    while i < bytes.len() {
        let Some(rel) = fmt[i..].find('%') else {
            let _ = out.write_str(&fmt[i..]);
            break;
        };
        let pct = i + rel;
        if pct > i {
            let _ = out.write_str(&fmt[i..pct]);
        }
        if pct + 1 >= bytes.len() {
            let _ = out.push_char('%');
            break;
        }
        if bytes[pct + 1] == b'%' {
            let _ = out.push_char('%');
            i = pct + 2;
            continue;
        }
        if formatted_value {
            let _ = out.push_char('%');
            i = pct + 1;
            continue;
        }
        let Some(spec) = parse_printf_spec(fmt, pct + 1) else {
            let _ = out.push_char('%');
            i = pct + 1;
            continue;
        };

        let mut core = StackFmt::<CORE_BUF_CAP>::new();
        match spec.conversion {
            'd' | 'i' => {
                let sign = if value < 0 {
                    "-"
                } else if spec.plus {
                    "+"
                } else if spec.space {
                    " "
                } else {
                    ""
                };
                if !(spec.precision == Some(0) && value == 0) {
                    let mag = (value as i64).unsigned_abs();
                    let _ = write!(&mut core, "{mag}");
                }
                write_padded_number(out, spec, sign, core.as_str(), true);
                formatted_value = true;
            }
            'u' => {
                if !(spec.precision == Some(0) && value == 0) {
                    let _ = write!(&mut core, "{}", value as u32);
                }
                write_padded_number(out, spec, "", core.as_str(), true);
                formatted_value = true;
            }
            'x' => {
                if !(spec.precision == Some(0) && value == 0) {
                    let _ = write!(&mut core, "{:x}", value as u32);
                }
                write_padded_number(out, spec, "", core.as_str(), true);
                formatted_value = true;
            }
            'X' => {
                if !(spec.precision == Some(0) && value == 0) {
                    let _ = write!(&mut core, "{:X}", value as u32);
                }
                write_padded_number(out, spec, "", core.as_str(), true);
                formatted_value = true;
            }
            _ => {
                let _ = out.write_str(&fmt[pct..spec.end_idx]);
            }
        }
        i = spec.end_idx;
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;

    fn fmt_float(fmt: &str, v: f32) -> StackFmt<FMT_BUF_CAP> {
        let mut buf = StackFmt::<FMT_BUF_CAP>::new();
        format_range_float(&mut buf, fmt, v);
        buf
    }

    fn fmt_int(fmt: &str, v: i32) -> StackFmt<FMT_BUF_CAP> {
        let mut buf = StackFmt::<FMT_BUF_CAP>::new();
        format_range_int(&mut buf, fmt, v);
        buf
    }

    fn setup_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx
    }

    fn begin_test_window(ctx: &mut Context) -> (Vec2, Vec2) {
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 200.0), Cond::ALWAYS);
        ctx.begin("RangeTest");
        let start = ctx.current_window().dc.cursor_pos;
        let frame_h = ctx.get_frame_height();
        let inner_sp = ctx.style.item_inner_spacing.x;
        let total_w = 200.0 + inner_sp;
        let (w_min, w_max) = calc_range_item_widths(total_w, inner_sp);
        let min_center = Vec2::new(start.x + w_min * 0.5, start.y + frame_h * 0.5);
        let max_center = Vec2::new(start.x + w_min + inner_sp + w_max * 0.5, start.y + frame_h * 0.5);
        ctx.set_next_item_width(total_w);
        (min_center, max_center)
    }

    #[test]
    fn multi_item_widths_match_total_without_drift() {
        let (a, b) = calc_range_item_widths(204.0, 4.0);
        assert_eq!((a, b), (100.0, 100.0));
        assert_eq!(a + 4.0 + b, 204.0);

        let (a, b) = calc_range_item_widths(205.0, 4.0);
        assert_eq!((a, b), (100.0, 101.0));
        assert_eq!(a + 4.0 + b, 205.0);

        let (a, b) = calc_range_item_widths(0.0, 4.0);
        assert_eq!((a, b), (1.0, 1.0));
    }

    #[test]
    fn float_range_bounds_bounded_unbounded_and_degenerate() {
        assert_eq!(compute_float_range_min_bounds(0.0, 100.0, 40.0), (0.0, 40.0));
        assert_eq!(compute_float_range_max_bounds(0.0, 100.0, 20.0), (20.0, 100.0));

        // Unbounded outer range still links min/max to each other.
        assert_eq!(compute_float_range_min_bounds(0.0, 0.0, 40.0), (-f32::MAX, 40.0));
        assert_eq!(compute_float_range_max_bounds(0.0, 0.0, 20.0), (20.0, f32::MAX));

        // Inverted outer bounds behave as unbounded (matches Dear ImGui).
        assert_eq!(compute_float_range_min_bounds(50.0, 10.0, 40.0), (-f32::MAX, 40.0));
        assert_eq!(compute_float_range_max_bounds(50.0, 10.0, 20.0), (20.0, f32::MAX));

        // Out-of-range initial values never produce lo > hi (no clamp panic).
        let (lo, hi) = compute_float_range_min_bounds(10.0, 20.0, 5.0);
        assert_eq!((lo, hi), (10.0, 10.0));
        let (lo, hi) = compute_float_range_max_bounds(10.0, 20.0, 25.0);
        assert_eq!((lo, hi), (20.0, 20.0));

        // NaN inputs produce safe finite bounds.
        let (lo, hi) = compute_float_range_min_bounds(f32::NAN, 10.0, f32::NAN);
        assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
        let (lo, hi) = compute_float_range_max_bounds(0.0, f32::NAN, f32::NAN);
        assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
    }

    #[test]
    fn int_range_bounds_bounded_unbounded_and_extremes() {
        assert_eq!(compute_int_range_min_bounds(0, 100, 40), (0, 40));
        assert_eq!(compute_int_range_max_bounds(0, 100, 20), (20, 100));

        assert_eq!(compute_int_range_min_bounds(0, 0, 40), (i32::MIN, 40));
        assert_eq!(compute_int_range_max_bounds(0, 0, 20), (20, i32::MAX));

        assert_eq!(compute_int_range_min_bounds(10, 20, 5), (10, 10));
        assert_eq!(compute_int_range_max_bounds(10, 20, 25), (20, 20));

        assert_eq!(
            step_int_drag(i32::MAX - 2, 10.0, 1.0, 0, i32::MAX),
            i32::MAX
        );
        assert_eq!(
            step_int_drag(i32::MIN + 2, -10.0, 1.0, i32::MIN, 0),
            i32::MIN
        );
        assert_eq!(
            step_int_drag(100_000_001, 3.0, 1.0, 100_000_000, 100_000_010),
            100_000_004
        );
    }

    #[test]
    fn printf_float_formatting() {
        assert_eq!(fmt_float("%.3f", 1.25).as_str(), "1.250");
        assert_eq!(fmt_float("%.1f", -0.0).as_str(), "0.0");
        assert_eq!(fmt_float("Min: %.2f%%", 12.346).as_str(), "Min: 12.35%");
        assert_eq!(fmt_float("%+.1f", 3.5).as_str(), "+3.5");
        assert_eq!(fmt_float("%06.1f", 3.5).as_str(), "0003.5");
        assert_eq!(fmt_float("%-6.1f!", 3.5).as_str(), "3.5   !");
        assert_eq!(fmt_float("%.2f", f32::INFINITY).as_str(), "inf");
        assert_eq!(fmt_float("%.2F", f32::NEG_INFINITY).as_str(), "-INF");
        assert_eq!(fmt_float("%.2f", f32::NAN).as_str(), "nan");
        assert_eq!(fmt_float("%.3g", 0.0000123).as_str(), "1.23e-5");
        assert_eq!(fmt_float("%.3g", 12.30).as_str(), "12.3");
        assert_eq!(fmt_float("%% %.0f °C", 21.6).as_str(), "% 22 °C");
        assert_eq!(fmt_float("", 2.5).as_str(), "2.500");
        assert_eq!(fmt_float("fixed", 2.5).as_str(), "fixed");
    }

    #[test]
    fn printf_int_formatting() {
        assert_eq!(fmt_int("%d", 42).as_str(), "42");
        assert_eq!(fmt_int("%d", i32::MIN).as_str(), "-2147483648");
        assert_eq!(fmt_int("Min: %d%%", 10).as_str(), "Min: 10%");
        assert_eq!(fmt_int("%04d", 7).as_str(), "0007");
        assert_eq!(fmt_int("%05d", -7).as_str(), "-0007");
        assert_eq!(fmt_int("%+d", 7).as_str(), "+7");
        assert_eq!(fmt_int("0x%04X", 0x2A).as_str(), "0x002A");
        assert_eq!(fmt_int("0x%x", -1).as_str(), "0xffffffff");
        assert_eq!(fmt_int("%u", -1).as_str(), "4294967295");
        assert_eq!(fmt_int("%.0d", 0).as_str(), "");
        assert_eq!(fmt_int("", -5).as_str(), "-5");
    }

    #[test]
    fn float_drag_rounding_and_logarithmic_flags() {
        let rounded = step_float_drag(1.0, 1.0, 0.1234, 0.0, 10.0, "%.2f", SliderFlags::NONE);
        assert!((rounded - 1.12).abs() < 1e-5);

        let raw = step_float_drag(
            1.0,
            1.0,
            0.1234,
            0.0,
            10.0,
            "%.2f",
            SliderFlags::NO_ROUND_TO_FORMAT,
        );
        assert!((raw - 1.1234).abs() < 1e-5);

        let log_up = step_float_drag(
            1.0,
            50.0,
            1.0,
            0.1,
            100.0,
            "%.3f",
            SliderFlags::LOGARITHMIC | SliderFlags::NO_ROUND_TO_FORMAT,
        );
        assert!(log_up > 1.0 && log_up <= 100.0);

        let clamped = step_float_drag(5.0, 100.0, 1.0, 0.0, 8.0, "%.1f", SliderFlags::NONE);
        assert_eq!(clamped, 8.0);
    }

    #[test]
    fn drag_float_range2_clamps_min_to_max_during_drag() {
        let mut ctx = setup_ctx();
        let mut v_min = 2.0_f32;
        let mut v_max = 5.0_f32;

        // Frame 1: establish window and locate ##min control.
        ctx.new_frame();
        let (min_center, _) = begin_test_window(&mut ctx);
        assert!(!drag_float_range2_ex(
            &mut ctx,
            "Range##f",
            &mut v_min,
            &mut v_max,
            1.0,
            0.0,
            10.0,
            "Min: %.1f",
            Some("Max: %.1f"),
            SliderFlags::NONE,
        ));
        ctx.end();
        ctx.render();

        // Frame 2: click ##min (stationary click must not alter value).
        ctx.add_mouse_pos_event(min_center.x, min_center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        let _ = begin_test_window(&mut ctx);
        assert!(!drag_float_range2_ex(
            &mut ctx,
            "Range##f",
            &mut v_min,
            &mut v_max,
            1.0,
            0.0,
            10.0,
            "Min: %.1f",
            Some("Max: %.1f"),
            SliderFlags::NONE,
        ));
        ctx.end();
        ctx.render();
        assert_eq!(v_min, 2.0);

        // Frame 3: drag far right past v_max=5.0 -> clamped to v_max.
        ctx.add_mouse_pos_event(min_center.x + 20.0, min_center.y);
        ctx.new_frame();
        let _ = begin_test_window(&mut ctx);
        assert!(drag_float_range2_ex(
            &mut ctx,
            "Range##f",
            &mut v_min,
            &mut v_max,
            1.0,
            0.0,
            10.0,
            "Min: %.1f",
            Some("Max: %.1f"),
            SliderFlags::NONE,
        ));
        ctx.end();
        ctx.render();
        assert_eq!(v_min, 5.0);
        assert_eq!(v_max, 5.0);
        assert_eq!(ctx.mouse_cursor, MouseCursor::ResizeEW);

        // Frame 4: drag left below outer v_min=0.0 -> clamped to 0.0.
        ctx.add_mouse_pos_event(min_center.x - 20.0, min_center.y);
        ctx.new_frame();
        let _ = begin_test_window(&mut ctx);
        assert!(drag_float_range2(
            &mut ctx,
            "Range##f",
            &mut v_min,
            &mut v_max,
            1.0,
            0.0,
            10.0,
        ));
        ctx.end();
        ctx.render();
        assert_eq!(v_min, 0.0);

        // Frame 5: release clears active id.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        let _ = begin_test_window(&mut ctx);
        assert!(!drag_float_range2(
            &mut ctx,
            "Range##f",
            &mut v_min,
            &mut v_max,
            1.0,
            0.0,
            10.0,
        ));
        ctx.end();
        ctx.render();
        assert!(!ctx.active_id.is_valid());
    }

    #[test]
    fn drag_int_range2_clamps_max_to_min_and_preserves_large_ints() {
        let mut ctx = setup_ctx();
        let mut v_min = 100_000_010_i32;
        let mut v_max = 100_000_015_i32;

        // Frame 1: layout.
        ctx.new_frame();
        let (_, max_center) = begin_test_window(&mut ctx);
        assert!(!drag_int_range2(
            &mut ctx,
            "BigRange",
            &mut v_min,
            &mut v_max,
            1.0,
            100_000_000,
            100_000_020,
        ));
        ctx.end();
        ctx.render();

        // Frame 2: click ##max.
        ctx.add_mouse_pos_event(max_center.x, max_center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        let _ = begin_test_window(&mut ctx);
        assert!(!drag_int_range2(
            &mut ctx,
            "BigRange",
            &mut v_min,
            &mut v_max,
            1.0,
            100_000_000,
            100_000_020,
        ));
        ctx.end();
        ctx.render();

        // Frame 3: drag left by 20px -> clamped to v_min (100_000_010), exact i32.
        ctx.add_mouse_pos_event(max_center.x - 20.0, max_center.y);
        ctx.new_frame();
        let _ = begin_test_window(&mut ctx);
        assert!(drag_int_range2(
            &mut ctx,
            "BigRange",
            &mut v_min,
            &mut v_max,
            1.0,
            100_000_000,
            100_000_020,
        ));
        ctx.end();
        ctx.render();
        assert_eq!(v_min, 100_000_010);
        assert_eq!(v_max, 100_000_010);

        // Frame 4: drag right by 2px -> exact single-integer precision (100_000_017).
        ctx.add_mouse_pos_event(max_center.x + 2.0, max_center.y);
        ctx.new_frame();
        let _ = begin_test_window(&mut ctx);
        assert!(drag_int_range2_ex(
            &mut ctx,
            "BigRange",
            &mut v_min,
            &mut v_max,
            1.0,
            100_000_000,
            100_000_020,
            "%d",
            Some("Max %d"),
            SliderFlags::NONE,
        ));
        ctx.end();
        ctx.render();
        assert_eq!(v_max, 100_000_017);
    }
}
