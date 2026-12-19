// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Angle slider and vertical slider widgets ported 1:1 from Dear ImGui (`imgui_widgets.cpp`).
//!
//! Provides:
//! - [`slider_angle`] / [`slider_angle_ex`] — horizontal slider storing radians internally
//!   and displaying/editing degrees (`ImGui::SliderAngle`).
//! - [`vslider_float`] / [`vslider_float_ex`] — vertical float slider (`ImGui::VSliderFloat`).
//! - [`vslider_int`] / [`vslider_int_ex`] — vertical integer slider (`ImGui::VSliderInt`).
//! - [`vslider_scalar_f32`] / [`vslider_scalar_f32_ex`] — vertical scalar slider (`ImGui::VSliderScalar`).
//!
//! All formatting uses fixed-size [`StackFmt`] buffers (zero heap allocation per frame).

use core::f32::consts::TAU;
use core::fmt::Write as _;

use crate::context::Context;
use crate::internal::ActiveIdSource;
use crate::types::{
    Col, DrawFlags, ItemFlags, MouseButton, Rect, SliderFlags, StackFmt, Vec2,
    find_rendered_text_end,
};

const RAD_TO_DEG: f32 = 360.0 / TAU;
const DEG_TO_RAD: f32 = TAU / 360.0;

const DEFAULT_ANGLE_FORMAT: &str = "%.0f deg";
const DEFAULT_FLOAT_FORMAT: &str = "%.3f";
const DEFAULT_INT_FORMAT: &str = "%d";
const GRAB_PADDING: f32 = 2.0;

// ---------------------------------------------------------------------------
// Public API — SliderAngle
// ---------------------------------------------------------------------------

/// Horizontal angle slider storing radians in `v_rad` while displaying degrees
/// in `[-360, +360]` with format `"%.0f deg"` (`ImGui::SliderAngle`).
#[inline]
pub fn slider_angle(ctx: &mut Context, label: &str, v_rad: &mut f32) -> bool {
    slider_angle_ex(ctx, label, v_rad, -360.0, 360.0, None, SliderFlags::NONE)
}

/// Horizontal angle slider with custom degree bounds, display format, and flags
/// (`ImGui::SliderAngle`).
///
/// `v_rad` is stored in radians internally and converted to degrees for display
/// and dragging. When `format` is `None`, defaults to `"%.0f deg"`.
/// Unless [`SliderFlags::NO_ROUND_TO_FORMAT`] is set, dragged degree values are
/// rounded to the precision indicated by `format`.
pub fn slider_angle_ex(
    ctx: &mut Context,
    label: &str,
    v_rad: &mut f32,
    v_degrees_min: f32,
    v_degrees_max: f32,
    format: Option<&str>,
    flags: SliderFlags,
) -> bool {
    let fmt = format.unwrap_or(DEFAULT_ANGLE_FORMAT);
    let mut v_deg = *v_rad * RAD_TO_DEG;
    let changed = slider_scalar_f32_fmt(
        ctx,
        label,
        &mut v_deg,
        v_degrees_min,
        v_degrees_max,
        fmt,
        flags,
    );
    if changed {
        *v_rad = v_deg * DEG_TO_RAD;
    }
    changed
}

// ---------------------------------------------------------------------------
// Public API — VSliderFloat / VSliderInt / VSliderScalar
// ---------------------------------------------------------------------------

/// Vertical float slider matching Dear ImGui's `ImGui::VSliderFloat`.
///
/// `v_min` is at the bottom of the frame and `v_max` is at the top.
#[inline]
pub fn vslider_float(
    ctx: &mut Context,
    label: &str,
    size: Vec2,
    v: &mut f32,
    v_min: f32,
    v_max: f32,
) -> bool {
    vslider_float_ex(ctx, label, size, v, v_min, v_max, None, SliderFlags::NONE)
}

/// Vertical float slider with custom format string and flags (`ImGui::VSliderFloat`).
///
/// When `format` is `None`, defaults to `"%.3f"`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vslider_float_ex(
    ctx: &mut Context,
    label: &str,
    size: Vec2,
    v: &mut f32,
    v_min: f32,
    v_max: f32,
    format: Option<&str>,
    flags: SliderFlags,
) -> bool {
    vslider_scalar_f32_ex(ctx, label, size, v, v_min, v_max, format, flags)
}

/// Vertical integer slider matching Dear ImGui's `ImGui::VSliderInt`.
///
/// `v_min` is at the bottom of the frame and `v_max` is at the top.
#[inline]
pub fn vslider_int(
    ctx: &mut Context,
    label: &str,
    size: Vec2,
    v: &mut i32,
    v_min: i32,
    v_max: i32,
) -> bool {
    vslider_int_ex(ctx, label, size, v, v_min, v_max, None, SliderFlags::NONE)
}

/// Vertical integer slider with custom format string and flags (`ImGui::VSliderInt`).
///
/// When `format` is `None`, defaults to `"%d"`.
#[allow(clippy::too_many_arguments)]
pub fn vslider_int_ex(
    ctx: &mut Context,
    label: &str,
    size: Vec2,
    v: &mut i32,
    v_min: i32,
    v_max: i32,
    format: Option<&str>,
    flags: SliderFlags,
) -> bool {
    let fmt = format.unwrap_or(DEFAULT_INT_FORMAT);
    let mut fv = *v as f32;
    let changed = vslider_scalar_f32_impl(
        ctx,
        label,
        size,
        &mut fv,
        v_min as f32,
        v_max as f32,
        fmt,
        flags,
        true,
    );
    if changed {
        let lo = v_min.min(v_max);
        let hi = v_min.max(v_max);
        let rounded = (fv.round() as i32).clamp(lo, hi);
        if rounded != *v {
            *v = rounded;
            return true;
        }
    }
    false
}

/// Vertical `f32` scalar slider matching Dear ImGui's `ImGui::VSliderScalar`.
///
/// `v_min` is at the bottom of the frame and `v_max` is at the top.
#[inline]
pub fn vslider_scalar_f32(
    ctx: &mut Context,
    label: &str,
    size: Vec2,
    v: &mut f32,
    v_min: f32,
    v_max: f32,
    flags: SliderFlags,
) -> bool {
    vslider_scalar_f32_ex(ctx, label, size, v, v_min, v_max, None, flags)
}

/// Vertical `f32` scalar slider with custom format string and flags (`ImGui::VSliderScalar`).
///
/// When `format` is `None`, defaults to `"%.3f"`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vslider_scalar_f32_ex(
    ctx: &mut Context,
    label: &str,
    size: Vec2,
    v: &mut f32,
    v_min: f32,
    v_max: f32,
    format: Option<&str>,
    flags: SliderFlags,
) -> bool {
    let fmt = format.unwrap_or(DEFAULT_FLOAT_FORMAT);
    vslider_scalar_f32_impl(ctx, label, size, v, v_min, v_max, fmt, flags, false)
}

// ---------------------------------------------------------------------------
// Internal slider implementations
// ---------------------------------------------------------------------------

fn slider_scalar_f32_fmt(
    ctx: &mut Context,
    label: &str,
    v: &mut f32,
    v_min: f32,
    v_max: f32,
    fmt: &str,
    flags: SliderFlags,
) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let w = ctx.calc_item_width();
    let visible = find_rendered_text_end(label);
    let label_size = ctx.fonts.calc_text_size(visible);
    let frame_padding = ctx.style.frame_padding;
    let inner_spacing = ctx.style.item_inner_spacing;
    let frame_h = ctx.get_frame_height();

    let pos = ctx.current_window().dc.cursor_pos;
    let frame_bb = Rect::from_pos_size(pos, Vec2::new(w, frame_h));
    let total_w = w + if label_size.x > 0.0 {
        inner_spacing.x + label_size.x
    } else {
        0.0
    };
    let total_bb = Rect::from_pos_size(pos, Vec2::new(total_w, frame_h));
    ctx.item_size(total_bb.size(), frame_padding.y);
    if !ctx.item_add(total_bb, id) {
        return false;
    }

    let hovered = ctx.item_hoverable(frame_bb, id, ItemFlags::NONE);
    if hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
        ctx.set_active_id(id, ctx.current_window_idx);
        ctx.active_id_source = ActiveIdSource::Mouse;
    }

    let slider_sz = (frame_bb.width() - GRAB_PADDING * 2.0).max(1.0);
    let grab_sz = ctx.style.grab_min_size.min(slider_sz);
    let usable_sz = (slider_sz - grab_sz).max(1.0);
    let usable_min = frame_bb.min.x + GRAB_PADDING + grab_sz * 0.5;

    let mut value_changed = false;
    let mut held = ctx.active_id == id;
    if held {
        ctx.keep_alive_id(id);
        if ctx.io.mouse_down[MouseButton::Left.index()] {
            let t = if slider_sz > grab_sz {
                ((ctx.io.mouse_pos.x - usable_min) / usable_sz).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let new_val = compute_new_slider_value(t, v_min, v_max, fmt, flags, false);
            if (new_val - *v).abs() > f32::EPSILON {
                *v = new_val;
                value_changed = true;
                ctx.mark_item_edited(id);
            }
        } else {
            ctx.clear_active_id();
            held = false;
        }
    }

    let t = slider_value_to_ratio(*v, v_min, v_max, flags);

    let bg_col = ctx.get_color_u32(if held {
        Col::FrameBgActive
    } else if hovered {
        Col::FrameBgHovered
    } else {
        Col::FrameBg
    });
    let grab_col = ctx.get_color_u32(if held {
        Col::SliderGrabActive
    } else {
        Col::SliderGrab
    });
    let border = ctx.style.frame_border_size;
    let border_col = ctx.get_color_u32(Col::Border);
    let rounding = ctx.style.frame_rounding;
    let grab_rounding = ctx.style.grab_rounding;
    let text_col = ctx.get_color_u32(Col::Text);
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

    let grab_x = if slider_sz > grab_sz {
        usable_min + t * usable_sz
    } else {
        frame_bb.center().x
    };
    let grab_bb = Rect::from_coords(
        grab_x - grab_sz * 0.5,
        frame_bb.min.y + GRAB_PADDING,
        grab_x + grab_sz * 0.5,
        frame_bb.max.y - GRAB_PADDING,
    );
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        grab_bb.min,
        grab_bb.max,
        grab_col,
        grab_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    let mut val_buf = StackFmt::<64>::new();
    format_scalar_f32(&mut val_buf, fmt, *v);
    let val_text = val_buf.as_str();
    let val_sz = ctx.fonts.calc_text_size(val_text);
    let val_pos = Vec2::new(
        frame_bb.center().x - val_sz.x * 0.5,
        frame_bb.min.y + frame_padding.y,
    )
    .floor();
    ctx.draw_lists[dl_idx].push_clip_rect(frame_bb.min, frame_bb.max, true);
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, val_pos, text_col, val_text);
    ctx.draw_lists[dl_idx].pop_clip_rect();

    if !visible.is_empty() {
        let label_pos = Vec2::new(
            frame_bb.max.x + inner_spacing.x,
            frame_bb.min.y + frame_padding.y,
        );
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, label_pos, text_col, visible);
    }

    value_changed
}

#[allow(clippy::too_many_arguments)]
fn vslider_scalar_f32_impl(
    ctx: &mut Context,
    label: &str,
    size: Vec2,
    v: &mut f32,
    v_min: f32,
    v_max: f32,
    fmt: &str,
    flags: SliderFlags,
    integer_mode: bool,
) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let visible = find_rendered_text_end(label);
    let label_size = ctx.fonts.calc_text_size(visible);
    let frame_padding = ctx.style.frame_padding;
    let inner_spacing = ctx.style.item_inner_spacing;

    let pos = ctx.current_window().dc.cursor_pos;
    let frame_bb = Rect::from_pos_size(pos, size);
    let total_w = size.x
        + if label_size.x > 0.0 {
            inner_spacing.x + label_size.x
        } else {
            0.0
        };
    let total_bb = Rect::from_pos_size(pos, Vec2::new(total_w, size.y));
    ctx.item_size(total_bb.size(), frame_padding.y);
    if !ctx.item_add(frame_bb, id) {
        return false;
    }

    let hovered = ctx.item_hoverable(frame_bb, id, ItemFlags::NONE);
    if hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
        ctx.set_active_id(id, ctx.current_window_idx);
        ctx.active_id_source = ActiveIdSource::Mouse;
    }

    // Vertical slider: inverse axis so v_min is at the bottom (t = 0) and v_max is at the top (t = 1).
    let slider_sz = (frame_bb.height() - GRAB_PADDING * 2.0).max(1.0);
    let grab_sz = ctx.style.grab_min_size.min(slider_sz);
    let usable_sz = (slider_sz - grab_sz).max(1.0);
    let usable_min = frame_bb.min.y + GRAB_PADDING + grab_sz * 0.5;

    let mut value_changed = false;
    let mut held = ctx.active_id == id;
    if held {
        ctx.keep_alive_id(id);
        if ctx.io.mouse_down[MouseButton::Left.index()] {
            let t = if slider_sz > grab_sz {
                1.0 - ((ctx.io.mouse_pos.y - usable_min) / usable_sz).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let new_val = compute_new_slider_value(t, v_min, v_max, fmt, flags, integer_mode);
            if (new_val - *v).abs() > f32::EPSILON {
                *v = new_val;
                value_changed = true;
                ctx.mark_item_edited(id);
            }
        } else {
            ctx.clear_active_id();
            held = false;
        }
    }

    let t = slider_value_to_ratio(*v, v_min, v_max, flags);

    let bg_col = ctx.get_color_u32(if held {
        Col::FrameBgActive
    } else if hovered {
        Col::FrameBgHovered
    } else {
        Col::FrameBg
    });
    let grab_col = ctx.get_color_u32(if held {
        Col::SliderGrabActive
    } else {
        Col::SliderGrab
    });
    let border = ctx.style.frame_border_size;
    let border_col = ctx.get_color_u32(Col::Border);
    let rounding = ctx.style.frame_rounding;
    let grab_rounding = ctx.style.grab_rounding;
    let text_col = ctx.get_color_u32(Col::Text);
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

    let grab_y = if slider_sz > grab_sz {
        usable_min + (1.0 - t) * usable_sz
    } else {
        frame_bb.center().y
    };
    let grab_bb = Rect::from_coords(
        frame_bb.min.x + GRAB_PADDING,
        grab_y - grab_sz * 0.5,
        frame_bb.max.x - GRAB_PADDING,
        grab_y + grab_sz * 0.5,
    );
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        grab_bb.min,
        grab_bb.max,
        grab_col,
        grab_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    // Value is rendered horizontally centered at the top of the frame, clipped to frame_bb.
    let mut val_buf = StackFmt::<64>::new();
    format_scalar_f32(&mut val_buf, fmt, *v);
    let val_text = val_buf.as_str();
    let val_sz = ctx.fonts.calc_text_size(val_text);
    let val_pos = Vec2::new(
        frame_bb.center().x - val_sz.x * 0.5,
        frame_bb.min.y + frame_padding.y,
    )
    .floor();
    ctx.draw_lists[dl_idx].push_clip_rect(frame_bb.min, frame_bb.max, true);
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, val_pos, text_col, val_text);
    ctx.draw_lists[dl_idx].pop_clip_rect();

    if !visible.is_empty() {
        let label_pos = Vec2::new(
            frame_bb.max.x + inner_spacing.x,
            frame_bb.min.y + frame_padding.y,
        );
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, label_pos, text_col, visible);
    }

    value_changed
}

// ---------------------------------------------------------------------------
// Scaling, rounding & zero-allocation printf-style formatting helpers
// ---------------------------------------------------------------------------

#[inline]
fn is_positive_log(flags: SliderFlags, v_min: f32, v_max: f32) -> bool {
    flags.contains(SliderFlags::LOGARITHMIC) && v_min > 0.0 && v_max > 0.0
}

fn slider_ratio_to_value(t: f32, v_min: f32, v_max: f32, flags: SliderFlags) -> f32 {
    let t = t.clamp(0.0, 1.0);
    if (v_max - v_min).abs() < f32::EPSILON {
        return v_min;
    }
    if is_positive_log(flags, v_min, v_max) {
        let log_min = v_min.ln();
        let log_max = v_max.ln();
        (log_min + (log_max - log_min) * t).exp()
    } else {
        v_min + (v_max - v_min) * t
    }
}

fn slider_value_to_ratio(v: f32, v_min: f32, v_max: f32, flags: SliderFlags) -> f32 {
    let range = v_max - v_min;
    if range.abs() < f32::EPSILON || !v.is_finite() {
        return 0.0;
    }
    let lo = v_min.min(v_max);
    let hi = v_min.max(v_max);
    if is_positive_log(flags, v_min, v_max) {
        let clamped = v.clamp(lo, hi);
        let log_min = v_min.ln();
        let log_max = v_max.ln();
        let log_range = log_max - log_min;
        if log_range.abs() < f32::EPSILON {
            0.0
        } else {
            ((clamped.ln() - log_min) / log_range).clamp(0.0, 1.0)
        }
    } else {
        ((v - v_min) / range).clamp(0.0, 1.0)
    }
}

fn compute_new_slider_value(
    t: f32,
    v_min: f32,
    v_max: f32,
    fmt: &str,
    flags: SliderFlags,
    integer_mode: bool,
) -> f32 {
    let mut new_val = slider_ratio_to_value(t, v_min, v_max, flags);
    if integer_mode {
        new_val = round_to_decimals(new_val, 0);
    } else if !flags.contains(SliderFlags::NO_ROUND_TO_FORMAT)
        && let Some(prec) = parse_format_precision(fmt)
    {
        new_val = round_to_decimals(new_val, prec);
    }
    let lo = v_min.min(v_max);
    let hi = v_min.max(v_max);
    new_val.clamp(lo, hi)
}

fn round_to_decimals(val: f32, decimals: u32) -> f32 {
    if !val.is_finite() {
        return val;
    }
    let d = decimals.min(9) as i32;
    let scale = 10.0_f64.powi(d);
    let rounded = ((val as f64) * scale).round() / scale;
    let out = rounded as f32;
    if out == 0.0 { 0.0 } else { out }
}

/// Parses a single printf-style specifier starting after `'%'`.
///
/// Returns `(consumed_bytes, show_plus, precision, conversion_char)`.
fn parse_printf_spec(after_percent: &str) -> (usize, bool, Option<u32>, Option<u8>) {
    let bytes = after_percent.as_bytes();
    let mut i = 0;
    let mut show_plus = false;

    // Flags: '-', '+', ' ', '0', '#'
    while i < bytes.len() {
        match bytes[i] {
            b'+' => show_plus = true,
            b'-' | b' ' | b'0' | b'#' => {}
            _ => break,
        }
        i += 1;
    }

    // Width digits
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }

    // Optional precision: '.' followed by digits
    let mut precision = None;
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let mut prec: u32 = 0;
        let mut saw_digit = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            saw_digit = true;
            prec = prec.saturating_mul(10).saturating_add((bytes[i] - b'0') as u32);
            i += 1;
        }
        precision = Some(if saw_digit { prec.min(9) } else { 0 });
    }

    // Optional length modifiers
    while i < bytes.len() && matches!(bytes[i], b'l' | b'h') {
        i += 1;
    }

    if i < bytes.len() {
        let ch = after_percent[i..].chars().next().unwrap();
        let conv = if ch.is_ascii() { Some(ch as u8) } else { None };
        (i + ch.len_utf8(), show_plus, precision, conv)
    } else {
        (i, show_plus, precision, None)
    }
}

/// Extracts the rounding decimal count for the first numeric specifier in `fmt`.
fn parse_format_precision(fmt: &str) -> Option<u32> {
    let mut rest = fmt;
    while let Some(pos) = rest.find('%') {
        let after = &rest[pos + 1..];
        if let Some(next) = after.strip_prefix('%') {
            rest = next;
            continue;
        }
        let (consumed, _show_plus, precision, conv) = parse_printf_spec(after);
        match conv {
            Some(b'f' | b'F') => return Some(precision.unwrap_or(6)),
            Some(b'd' | b'i' | b'u') => return Some(0),
            Some(_) => {
                rest = &after[consumed..];
            }
            None => return None,
        }
    }
    None
}

/// Formats `value` into `out` using a Dear ImGui printf-style format string.
///
/// UTF-8 safe and allocation-free. Supports `%%`, `%f`, `%.Nf`, `%+f`, `%d`,
/// `%i`, `%u`, and arbitrary literal prefix/suffix text (including non-ASCII
/// symbols like `'°'`).
fn format_scalar_f32<const N: usize>(out: &mut StackFmt<N>, fmt: &str, value: f32) {
    let mut rest = fmt;
    while let Some(pos) = rest.find('%') {
        let _ = out.write_str(&rest[..pos]);
        let after = &rest[pos + 1..];
        if let Some(next) = after.strip_prefix('%') {
            let _ = out.write_str("%");
            rest = next;
            continue;
        }
        let (consumed, show_plus, precision, conv) = parse_printf_spec(after);
        match conv {
            Some(b'f' | b'F') => {
                let prec = precision.unwrap_or(6);
                let display = round_to_decimals(value, prec);
                if show_plus && display >= 0.0 && display.is_finite() {
                    let _ = out.write_str("+");
                }
                let _ = write!(out, "{display:.prec$}", prec = prec as usize);
            }
            Some(b'd' | b'i') => {
                let iv = value.round() as i32;
                if show_plus && iv >= 0 {
                    let _ = out.write_str("+");
                }
                let _ = write!(out, "{iv}");
            }
            Some(b'u') => {
                let uv = value.round().max(0.0) as u32;
                if show_plus {
                    let _ = out.write_str("+");
                }
                let _ = write!(out, "{uv}");
            }
            Some(_) => {
                // Unknown specifier — emit verbatim slice.
                let _ = out.write_str(&rest[pos..pos + 1 + consumed]);
            }
            None => {
                let _ = out.write_str(&rest[pos..]);
                return;
            }
        }
        rest = &after[consumed..];
    }
    let _ = out.write_str(rest);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;
    use core::f32::consts::PI;

    fn make_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let _ = crate::builtin_font::build_builtin_font_atlas(&mut ctx.fonts, 1);
        ctx
    }

    #[test]
    fn format_scalar_handles_deg_float_int_percent_and_utf8() {
        let mut buf = StackFmt::<64>::new();

        format_scalar_f32(&mut buf, "%.0f deg", 45.2);
        assert_eq!(buf.as_str(), "45 deg");

        buf.clear();
        format_scalar_f32(&mut buf, "%.0f deg", -0.01);
        assert_eq!(buf.as_str(), "0 deg");

        buf.clear();
        format_scalar_f32(&mut buf, "%+.1f°", 90.0);
        assert_eq!(buf.as_str(), "+90.0°");

        buf.clear();
        format_scalar_f32(&mut buf, "%.3f", 0.5);
        assert_eq!(buf.as_str(), "0.500");

        buf.clear();
        format_scalar_f32(&mut buf, "%d", -7.4);
        assert_eq!(buf.as_str(), "-7");

        buf.clear();
        format_scalar_f32(&mut buf, "%.0f%%", 75.0);
        assert_eq!(buf.as_str(), "75%");
    }

    #[test]
    fn parse_format_precision_cases() {
        assert_eq!(parse_format_precision("%.0f deg"), Some(0));
        assert_eq!(parse_format_precision("%.2f"), Some(2));
        assert_eq!(parse_format_precision("%f"), Some(6));
        assert_eq!(parse_format_precision("%d"), Some(0));
        assert_eq!(parse_format_precision("100%% %.1f"), Some(1));
        assert_eq!(parse_format_precision("literal only"), None);
    }

    #[test]
    fn slider_angle_stores_radians_and_does_not_drift_when_idle() {
        let mut ctx = make_ctx();
        let initial = PI / 3.0;
        let mut angle = initial;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(320.0, 200.0), Cond::ALWAYS);
        ctx.begin("W");
        assert!(!slider_angle(&mut ctx, "Angle", &mut angle));
        ctx.end();
        ctx.render();

        assert_eq!(angle.to_bits(), initial.to_bits());
    }

    #[test]
    fn slider_angle_click_edges_and_rounding() {
        let mut ctx = make_ctx();
        let mut angle = 0.0_f32;

        // Warm up layout and capture bounding box.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(320.0, 200.0), Cond::ALWAYS);
        ctx.begin("W");
        ctx.set_next_item_width(200.0);
        slider_angle_ex(&mut ctx, "Yaw", &mut angle, -180.0, 180.0, None, SliderFlags::NONE);
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.render();

        let frame_w = 200.0_f32;
        let frame_y = bb.center().y;

        // Click right edge -> +180 deg (+PI rad).
        ctx.add_mouse_pos_event(bb.min.x + frame_w - 1.0, frame_y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        ctx.set_next_item_width(200.0);
        assert!(slider_angle_ex(
            &mut ctx,
            "Yaw",
            &mut angle,
            -180.0,
            180.0,
            None,
            SliderFlags::NONE,
        ));
        ctx.end();
        ctx.render();
        assert!((angle - PI).abs() < 1e-5, "expected PI, got {angle}");

        // Drag to left edge -> -180 deg (-PI rad).
        ctx.add_mouse_pos_event(bb.min.x + 1.0, frame_y);
        ctx.new_frame();
        ctx.begin("W");
        ctx.set_next_item_width(200.0);
        assert!(slider_angle_ex(
            &mut ctx,
            "Yaw",
            &mut angle,
            -180.0,
            180.0,
            None,
            SliderFlags::NONE,
        ));
        ctx.end();
        ctx.render();
        assert!((angle + PI).abs() < 1e-5, "expected -PI, got {angle}");

        // Drag to exact quarter (t = 0.75) -> +90 deg (+PI/2 rad).
        let grab_sz = ctx.style.grab_min_size.min(frame_w - GRAB_PADDING * 2.0);
        let usable_min = bb.min.x + GRAB_PADDING + grab_sz * 0.5;
        let usable_sz = (frame_w - GRAB_PADDING * 2.0) - grab_sz;
        ctx.add_mouse_pos_event(usable_min + usable_sz * 0.75, frame_y);
        ctx.new_frame();
        ctx.begin("W");
        ctx.set_next_item_width(200.0);
        assert!(slider_angle_ex(
            &mut ctx,
            "Yaw",
            &mut angle,
            -180.0,
            180.0,
            None,
            SliderFlags::NONE,
        ));
        ctx.end();
        ctx.render();
        assert!((angle - PI * 0.5).abs() < 1e-5, "expected PI/2, got {angle}");
    }

    #[test]
    fn slider_angle_respects_no_round_to_format() {
        let mut ctx = make_ctx();
        let mut rounded = 0.0_f32;
        let mut unrounded = 0.0_f32;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(320.0, 200.0), Cond::ALWAYS);
        ctx.begin("W");
        ctx.set_next_item_width(200.0);
        slider_angle_ex(&mut ctx, "R", &mut rounded, 0.0, 10.0, Some("%.0f deg"), SliderFlags::NONE);
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.render();

        let grab_sz = ctx.style.grab_min_size.min(200.0 - GRAB_PADDING * 2.0);
        let usable_min = bb.min.x + GRAB_PADDING + grab_sz * 0.5;
        let usable_sz = (200.0 - GRAB_PADDING * 2.0) - grab_sz;
        let click_x = usable_min + usable_sz * 0.34; // 3.4 deg

        ctx.add_mouse_pos_event(click_x, bb.center().y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        ctx.set_next_item_width(200.0);
        slider_angle_ex(&mut ctx, "R", &mut rounded, 0.0, 10.0, Some("%.0f deg"), SliderFlags::NONE);
        ctx.end();
        ctx.render();
        assert!((rounded * RAD_TO_DEG - 3.0).abs() < 1e-4);

        // Release and click same fractional ratio with NO_ROUND_TO_FORMAT.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("W");
        ctx.set_next_item_width(200.0);
        slider_angle_ex(
            &mut ctx,
            "U",
            &mut unrounded,
            0.0,
            10.0,
            Some("%.0f deg"),
            SliderFlags::NO_ROUND_TO_FORMAT,
        );
        let bb2 = ctx.last_item_data.rect;
        ctx.end();
        ctx.render();

        let click_x2 = bb2.min.x + GRAB_PADDING + grab_sz * 0.5 + usable_sz * 0.34;
        ctx.add_mouse_pos_event(click_x2, bb2.center().y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        ctx.set_next_item_width(200.0);
        assert!(slider_angle_ex(
            &mut ctx,
            "U",
            &mut unrounded,
            0.0,
            10.0,
            Some("%.0f deg"),
            SliderFlags::NO_ROUND_TO_FORMAT,
        ));
        ctx.end();
        ctx.render();
        assert!((unrounded * RAD_TO_DEG - 3.4).abs() < 1e-3);
    }

    #[test]
    fn vslider_float_top_is_max_bottom_is_min() {
        let mut ctx = make_ctx();
        let size = Vec2::new(24.0, 160.0);
        let mut val = 50.0_f32;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 240.0), Cond::ALWAYS);
        ctx.begin("W");
        assert!(!vslider_float(&mut ctx, "##vf", size, &mut val, 0.0, 100.0));
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.render();
        assert_eq!(bb.size(), size);

        // Click near top -> max (100.0).
        ctx.add_mouse_pos_event(bb.center().x, bb.min.y + 1.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        assert!(vslider_float(&mut ctx, "##vf", size, &mut val, 0.0, 100.0));
        ctx.end();
        ctx.render();
        assert!((val - 100.0).abs() < 1e-4, "expected 100, got {val}");

        // Drag near bottom -> min (0.0).
        ctx.add_mouse_pos_event(bb.center().x, bb.max.y - 1.0);
        ctx.new_frame();
        ctx.begin("W");
        assert!(vslider_float(&mut ctx, "##vf", size, &mut val, 0.0, 100.0));
        ctx.end();
        ctx.render();
        assert!(val.abs() < 1e-4, "expected 0, got {val}");

        // Drag to midpoint -> 50.0.
        ctx.add_mouse_pos_event(bb.center().x, bb.center().y);
        ctx.new_frame();
        ctx.begin("W");
        assert!(vslider_float(&mut ctx, "##vf", size, &mut val, 0.0, 100.0));
        ctx.end();
        ctx.render();
        assert!((val - 50.0).abs() < 1e-2, "expected 50, got {val}");

        // Release mouse clears active_id.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("W");
        assert!(!vslider_float(&mut ctx, "##vf", size, &mut val, 0.0, 100.0));
        assert!(!ctx.is_item_active());
        ctx.end();
        ctx.render();
    }

    #[test]
    fn vslider_int_steps_and_clamps() {
        let mut ctx = make_ctx();
        let size = Vec2::new(24.0, 120.0);
        let mut val = 0_i32;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.begin("W");
        assert!(!vslider_int(&mut ctx, "Gain", size, &mut val, 0, 10));
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.render();

        // Click top -> 10.
        ctx.add_mouse_pos_event(bb.center().x, bb.min.y + 1.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        assert!(vslider_int(&mut ctx, "Gain", size, &mut val, 0, 10));
        ctx.end();
        ctx.render();
        assert_eq!(val, 10);

        // Drag far below bottom -> clamped to 0.
        ctx.add_mouse_pos_event(bb.center().x, bb.max.y + 80.0);
        ctx.new_frame();
        ctx.begin("W");
        assert!(vslider_int(&mut ctx, "Gain", size, &mut val, 0, 10));
        ctx.end();
        ctx.render();
        assert_eq!(val, 0);

        // Drag to midpoint -> 5.
        ctx.add_mouse_pos_event(bb.center().x, bb.center().y);
        ctx.new_frame();
        ctx.begin("W");
        assert!(vslider_int(&mut ctx, "Gain", size, &mut val, 0, 10));
        ctx.end();
        ctx.render();
        assert_eq!(val, 5);
    }

    #[test]
    fn vslider_scalar_logarithmic_and_zero_range() {
        let flags = SliderFlags::LOGARITHMIC;
        let mid = slider_ratio_to_value(0.5, 1.0, 100.0, flags);
        assert!((mid - 10.0).abs() < 1e-4, "log midpoint of [1,100] should be 10, got {mid}");
        let ratio = slider_value_to_ratio(10.0, 1.0, 100.0, flags);
        assert!((ratio - 0.5).abs() < 1e-4, "log ratio of 10 in [1,100] should be 0.5, got {ratio}");

        // Reversed range [100, 1].
        let rev_mid = slider_ratio_to_value(0.5, 100.0, 1.0, flags);
        assert!((rev_mid - 10.0).abs() < 1e-4);

        // Zero range stays finite and returns min / 0.0 ratio.
        assert_eq!(slider_ratio_to_value(0.7, 5.0, 5.0, SliderFlags::NONE), 5.0);
        assert_eq!(slider_value_to_ratio(5.0, 5.0, 5.0, SliderFlags::NONE), 0.0);
        assert_eq!(slider_value_to_ratio(f32::NAN, 0.0, 1.0, SliderFlags::NONE), 0.0);

        let mut ctx = make_ctx();
        let size = Vec2::new(28.0, 160.0);
        let mut val = 1.0_f32;
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 240.0), Cond::ALWAYS);
        ctx.begin("W");
        vslider_scalar_f32(&mut ctx, "##log", size, &mut val, 1.0, 100.0, flags);
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.render();

        ctx.add_mouse_pos_event(bb.center().x, bb.center().y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        assert!(vslider_scalar_f32(&mut ctx, "##log", size, &mut val, 1.0, 100.0, flags));
        ctx.end();
        ctx.render();
        assert!((val - 10.0).abs() < 0.1, "expected ~10.0, got {val}");
    }

    #[test]
    fn vslider_tiny_height_never_produces_nan() {
        let mut ctx = make_ctx();
        let size = Vec2::new(20.0, 4.0);
        let mut val = 0.5_f32;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.begin("W");
        vslider_float(&mut ctx, "##tiny", size, &mut val, 0.0, 1.0);
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.render();

        ctx.add_mouse_pos_event(bb.center().x, bb.center().y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        let _ = vslider_float(&mut ctx, "##tiny", size, &mut val, 0.0, 1.0);
        ctx.end();
        ctx.render();
        assert!(val.is_finite());
    }
}
