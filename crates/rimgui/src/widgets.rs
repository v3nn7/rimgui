// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use core::fmt::Write as _;

use crate::context::Context;
use crate::internal::ActiveIdSource;
use crate::port::input_text_word::{handle_input_text_word_keys, is_word_move_shortcut};
use crate::types::{
    ButtonFlags, Col, Color, Direction, DrawFlags, Id, InputTextFlags, ItemFlags, ItemStatusFlags,
    Key, MouseButton, MouseCursor, Rect, SliderFlags, StackFmt, Vec2, find_rendered_text_end,
};

// ---------------------------------------------------------------------------
// Text & Separator
// ---------------------------------------------------------------------------

/// Renders text without formatting or `##` stripping (`ImGui::TextUnformatted`).
pub fn text_unformatted(ctx: &mut Context, text_str: &str) {
    let win = ctx.current_window();
    if win.skip_items {
        return;
    }
    let pos = win.dc.cursor_pos;
    let text_size = ctx.fonts.calc_text_size(text_str);
    let bb = Rect::from_pos_size(pos, text_size);
    ctx.item_size(text_size, 0.0);
    if !ctx.item_add(bb, Id::INVALID) {
        return;
    }
    let col = ctx.get_color_u32(Col::Text);
    let dl_idx = ctx.current_window().draw_list_idx;
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, pos, col, text_str);
}

#[inline]
pub fn text(ctx: &mut Context, label: &str) {
    text_unformatted(ctx, label);
}

/// Vertically aligns upcoming text to match framed widget text baselines
/// (`ImGui::AlignTextToFramePadding`).
pub fn align_text_to_frame_padding(ctx: &mut Context) {
    let fp_y = ctx.style.frame_padding.y;
    let win = ctx.current_window_mut();
    win.dc.cursor_pos.y += fp_y;
    win.dc.curr_line_text_base_offset = win.dc.curr_line_text_base_offset.max(fp_y);
    win.dc.curr_line_size.y = win.dc.curr_line_size.y.max(fp_y * 2.0);
}

pub fn text_colored(ctx: &mut Context, col: u32, label: &str) {
    ctx.push_style_color(Col::Text, Color::from_u32(col).to_vec4());
    text_unformatted(ctx, label);
    ctx.pop_style_color(1);
}

pub fn text_disabled(ctx: &mut Context, label: &str) {
    let col = ctx.style.color(Col::TextDisabled);
    ctx.push_style_color(Col::Text, col);
    text_unformatted(ctx, label);
    ctx.pop_style_color(1);
}

/// Draws a horizontal separator line (`ImGui::Separator`).
pub fn separator(ctx: &mut Context) {
    let win = ctx.current_window();
    if win.skip_items {
        return;
    }
    let x1 = win.work_rect.min.x;
    let x2 = win.work_rect.max.x;
    let y = (win.dc.cursor_pos.y + 1.0).floor();
    let thickness = 1.0;
    let col = ctx.get_color_u32(Col::Separator);
    let dl_idx = win.draw_list_idx;
    ctx.draw_lists[dl_idx].add_line(Vec2::new(x1, y), Vec2::new(x2, y), col, thickness);
    ctx.item_size(Vec2::new(0.0, thickness + 2.0), -1.0);
}

// ---------------------------------------------------------------------------
// ButtonBehavior & Buttons
// ---------------------------------------------------------------------------

/// Core interactive button logic matching Dear ImGui's `ImGui::ButtonBehavior`.
///
/// Returns `(pressed, hovered, held)`.
pub fn button_behavior(
    ctx: &mut Context,
    bb: Rect,
    id: Id,
    mut flags: ButtonFlags,
) -> (bool, bool, bool) {
    let window_idx = ctx.current_window_idx;

    if (flags & ButtonFlags::MOUSE_BUTTON_MASK).is_empty() {
        flags.insert(ButtonFlags::MOUSE_BUTTON_LEFT);
    }
    if (flags & (ButtonFlags::PRESSED_ON_CLICK
        | ButtonFlags::PRESSED_ON_CLICK_RELEASE
        | ButtonFlags::PRESSED_ON_CLICK_RELEASE_ANYWHERE
        | ButtonFlags::PRESSED_ON_RELEASE
        | ButtonFlags::PRESSED_ON_DOUBLE_CLICK
        | ButtonFlags::PRESSED_ON_DRAG_DROP_HOLD))
        .is_empty()
    {
        flags.insert(ButtonFlags::PRESSED_ON_CLICK_RELEASE);
    }

    let mouse_btn = Context::button_flags_mouse_button(flags);
    let btn_idx = mouse_btn.index();
    let hovered = ctx.item_hoverable(bb, id, ctx.last_item_data.in_flags);

    let mut pressed = false;
    let mut held = ctx.active_id == id;

    // Start activation on click.
    if hovered && !held && ctx.io.mouse_clicked[btn_idx] {
        ctx.set_active_id(id, window_idx);
        ctx.active_id_mouse_button = Some(mouse_btn);
        ctx.active_id_source = ActiveIdSource::Mouse;
        held = true;
        if flags.contains(ButtonFlags::PRESSED_ON_CLICK) {
            pressed = true;
            if flags.contains(ButtonFlags::NO_HOLDING_ACTIVE_ID) {
                ctx.clear_active_id();
                held = false;
            }
        }
        if flags.contains(ButtonFlags::PRESSED_ON_DOUBLE_CLICK) && ctx.io.mouse_double_clicked[btn_idx]
        {
            pressed = true;
        }
    }

    // Track active hold and release.
    if held {
        ctx.keep_alive_id(id);
        // Follow the button that activated the item, which callers may have set
        // to one this widget does not handle itself (e.g. middle-drag panning).
        let held_btn = ctx.active_id_mouse_button.unwrap_or(mouse_btn);
        let btn_down = ctx.io.mouse_down[held_btn.index()];
        let btn_released = ctx.io.mouse_released[held_btn.index()];
        if btn_released || !btn_down {
            if held_btn != mouse_btn {
                // Not a press of this widget.
            } else if (flags.contains(ButtonFlags::PRESSED_ON_CLICK_RELEASE) && hovered)
                || flags.contains(ButtonFlags::PRESSED_ON_CLICK_RELEASE_ANYWHERE)
                || (flags.contains(ButtonFlags::PRESSED_ON_RELEASE) && hovered)
            {
                pressed = true;
            }
            ctx.clear_active_id();
            held = false;
        }
    }

    // Keyboard Enter / Space activation when focused via Tab navigation.
    if !pressed
        && !ctx.is_disabled()
        && !ctx.io.want_text_input
        && ctx.nav_cursor_visible
        && ctx.nav_id == id
        && ctx.current_window_idx == ctx.nav_window_idx
        && (ctx.io.is_key_pressed(Key::Enter, false)
            || ctx.io.is_key_pressed(Key::KeyPadEnter, false)
            || ctx.io.is_key_pressed(Key::Space, false))
    {
        pressed = true;
    }

    (pressed, hovered, held)
}

#[inline]
pub fn button(ctx: &mut Context, label: &str) -> bool {
    button_ex(ctx, label, Vec2::ZERO)
}

/// Renders a clickable button (`ImGui::Button`).
pub fn button_ex(ctx: &mut Context, label: &str, size_arg: Vec2) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let visible = find_rendered_text_end(label);
    let label_size = ctx.fonts.calc_text_size(visible);
    let frame_padding = ctx.style.frame_padding;

    let pos = win.dc.cursor_pos;
    let size = calc_item_size(
        ctx,
        size_arg,
        label_size.x + frame_padding.x * 2.0,
        label_size.y + frame_padding.y * 2.0,
    );
    let bb = Rect::from_pos_size(pos, size);
    ctx.item_size(size, frame_padding.y);
    if !ctx.item_add(bb, id) {
        return false;
    }

    let (pressed, hovered, held) = button_behavior(ctx, bb, id, ButtonFlags::NONE);

    let col = ctx.get_color_u32(if held && hovered {
        Col::ButtonActive
    } else if hovered {
        Col::ButtonHovered
    } else {
        Col::Button
    });
    let rounding = ctx.style.frame_rounding;
    let border = ctx.style.frame_border_size;
    let border_col = ctx.get_color_u32(Col::Border);
    let text_col = ctx.get_color_u32(Col::Text);
    let align = ctx.style.button_text_align;

    let dl_idx = ctx.current_window().draw_list_idx;
    ctx.draw_lists[dl_idx].add_rect_filled_ex(bb.min, bb.max, col, rounding, DrawFlags::ROUND_CORNERS_ALL);
    if border > 0.0 {
        ctx.draw_lists[dl_idx].add_rect_ex(
            bb.min,
            bb.max,
            border_col,
            rounding,
            DrawFlags::ROUND_CORNERS_ALL,
            border,
        );
    }

    let text_pos = Vec2::new(
        bb.min.x + frame_padding.x + ((bb.width() - frame_padding.x * 2.0) - label_size.x).max(0.0) * align.x,
        bb.min.y + frame_padding.y + ((bb.height() - frame_padding.y * 2.0) - label_size.y).max(0.0) * align.y,
    );
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, text_pos.floor(), text_col, visible);

    pressed
}

/// Button with zero vertical frame padding (`ImGui::SmallButton`).
pub fn small_button(ctx: &mut Context, label: &str) -> bool {
    let fp = ctx.style.frame_padding;
    ctx.push_style_var_vec2(crate::types::StyleVar::FramePadding, Vec2::new(fp.x, 0.0));
    let pressed = button_ex(ctx, label, Vec2::ZERO);
    ctx.pop_style_var(1);
    pressed
}

/// Invisible interactive hit box (`ImGui::InvisibleButton`).
pub fn invisible_button(ctx: &mut Context, str_id: &str, size_arg: Vec2, flags: ButtonFlags) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(str_id);
    let pos = win.dc.cursor_pos;
    let size = calc_item_size(ctx, size_arg, 0.0, 0.0);
    let bb = Rect::from_pos_size(pos, size);
    ctx.item_size(size, -1.0);
    if !ctx.item_add(bb, id) {
        return false;
    }
    let (pressed, _hovered, _held) = button_behavior(ctx, bb, id, flags);
    pressed
}

// ---------------------------------------------------------------------------
// Checkbox & RadioButton
// ---------------------------------------------------------------------------

/// Renders a toggleable checkbox (`ImGui::Checkbox`).
pub fn checkbox(ctx: &mut Context, label: &str, v: &mut bool) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let visible = find_rendered_text_end(label);
    let label_size = ctx.fonts.calc_text_size(visible);
    let frame_padding = ctx.style.frame_padding;
    let inner_spacing = ctx.style.item_inner_spacing;

    let square_sz = ctx.get_frame_height();
    let pos = win.dc.cursor_pos;
    let total_w = square_sz
        + if label_size.x > 0.0 {
            inner_spacing.x + label_size.x
        } else {
            0.0
        };
    let total_bb = Rect::from_pos_size(pos, Vec2::new(total_w, square_sz.max(label_size.y + frame_padding.y * 2.0)));
    ctx.item_size(total_bb.size(), frame_padding.y);
    if !ctx.item_add(total_bb, id) {
        return false;
    }

    let (pressed, hovered, held) = button_behavior(ctx, total_bb, id, ButtonFlags::NONE);
    if pressed {
        *v = !*v;
        ctx.mark_item_edited(id);
    }

    let check_bb = Rect::from_pos_size(pos, Vec2::splat(square_sz));
    let bg_col = ctx.get_color_u32(if held && hovered {
        Col::FrameBgActive
    } else if hovered {
        Col::FrameBgHovered
    } else {
        Col::FrameBg
    });
    let rounding = ctx.style.frame_rounding;
    let check_col = ctx.get_color_u32(Col::CheckMark);
    let text_col = ctx.get_color_u32(Col::Text);
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        check_bb.min,
        check_bb.max,
        bg_col,
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    if *v {
        let pad = (square_sz / 6.0).max(1.0);
        let p1 = Vec2::new(check_bb.min.x + pad, check_bb.min.y + square_sz * 0.5);
        let p2 = Vec2::new(check_bb.min.x + square_sz * 0.42, check_bb.max.y - pad);
        let p3 = Vec2::new(check_bb.max.x - pad, check_bb.min.y + pad);
        let thickness = (square_sz / 5.0).max(1.5);
        ctx.draw_lists[dl_idx].add_polyline(&[p1, p2, p3], check_col, DrawFlags::NONE, thickness);
    }

    if !visible.is_empty() {
        let text_pos = Vec2::new(check_bb.max.x + inner_spacing.x, check_bb.min.y + frame_padding.y);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, text_pos, text_col, visible);
    }

    pressed
}

/// Renders a radio button (`ImGui::RadioButton`).
pub fn radio_button(ctx: &mut Context, label: &str, active: bool) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let visible = find_rendered_text_end(label);
    let label_size = ctx.fonts.calc_text_size(visible);
    let frame_padding = ctx.style.frame_padding;
    let inner_spacing = ctx.style.item_inner_spacing;

    let square_sz = ctx.get_frame_height();
    let pos = win.dc.cursor_pos;
    let total_w = square_sz
        + if label_size.x > 0.0 {
            inner_spacing.x + label_size.x
        } else {
            0.0
        };
    let total_bb = Rect::from_pos_size(pos, Vec2::new(total_w, square_sz));
    ctx.item_size(total_bb.size(), frame_padding.y);
    if !ctx.item_add(total_bb, id) {
        return false;
    }

    let (pressed, hovered, held) = button_behavior(ctx, total_bb, id, ButtonFlags::NONE);
    let center = Vec2::new(pos.x + square_sz * 0.5, pos.y + square_sz * 0.5).floor();
    let radius = square_sz * 0.5;
    let bg_col = ctx.get_color_u32(if held && hovered {
        Col::FrameBgActive
    } else if hovered {
        Col::FrameBgHovered
    } else {
        Col::FrameBg
    });
    let dl_idx = ctx.current_window().draw_list_idx;
    ctx.draw_lists[dl_idx].add_circle_filled(center, radius, bg_col);
    if active {
        let dot_r = (radius - (square_sz / 6.0).max(1.0)).max(2.0);
        let check_col = ctx.get_color_u32(Col::CheckMark);
        ctx.draw_lists[dl_idx].add_circle_filled(center, dot_r, check_col);
    }
    if !visible.is_empty() {
        let text_col = ctx.get_color_u32(Col::Text);
        let text_pos = Vec2::new(pos.x + square_sz + inner_spacing.x, pos.y + frame_padding.y);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, text_pos, text_col, visible);
    }
    pressed
}

pub fn radio_button_int(ctx: &mut Context, label: &str, v: &mut i32, v_button: i32) -> bool {
    let pressed = radio_button(ctx, label, *v == v_button);
    if pressed {
        *v = v_button;
    }
    pressed
}

// ---------------------------------------------------------------------------
// SliderScalar / SliderFloat / SliderInt
// ---------------------------------------------------------------------------

#[inline]
pub fn slider_float(ctx: &mut Context, label: &str, v: &mut f32, v_min: f32, v_max: f32) -> bool {
    slider_scalar_f32(ctx, label, v, v_min, v_max, SliderFlags::NONE)
}

/// Horizontal float slider matching Dear ImGui's `ImGui::SliderScalar` behavior.
pub fn slider_scalar_f32(
    ctx: &mut Context,
    label: &str,
    v: &mut f32,
    v_min: f32,
    v_max: f32,
    flags: SliderFlags,
) -> bool {
    slider_scalar_f32_impl(ctx, label, v, v_min, v_max, flags, false)
}

fn slider_scalar_f32_impl(
    ctx: &mut Context,
    label: &str,
    v: &mut f32,
    v_min: f32,
    v_max: f32,
    flags: SliderFlags,
    integer_format: bool,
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

    let grab_padding = 2.0;
    let slider_sz = (frame_bb.width() - grab_padding * 2.0).max(1.0);
    let grab_sz = ctx.style.grab_min_size.min(slider_sz);
    let usable_sz = (slider_sz - grab_sz).max(1.0);
    let usable_min = frame_bb.min.x + grab_padding + grab_sz * 0.5;

    let mut value_changed = false;
    let held = ctx.active_id == id;
    if held {
        ctx.keep_alive_id(id);
        if ctx.io.mouse_down[MouseButton::Left.index()] {
            let t = ((ctx.io.mouse_pos.x - usable_min) / usable_sz).clamp(0.0, 1.0);
            let new_val = if flags.contains(SliderFlags::LOGARITHMIC) && v_min > 0.0 && v_max > 0.0 {
                let log_min = v_min.ln();
                let log_max = v_max.ln();
                (log_min + (log_max - log_min) * t).exp()
            } else {
                v_min + (v_max - v_min) * t
            };
            let new_val = new_val.clamp(v_min.min(v_max), v_min.max(v_max));
            if (new_val - *v).abs() > f32::EPSILON {
                *v = new_val;
                value_changed = true;
                ctx.mark_item_edited(id);
            }
        } else {
            ctx.clear_active_id();
        }
    }

    // Compute normalized grab ratio.
    let range = v_max - v_min;
    let t = if range.abs() < f32::EPSILON {
        0.0
    } else if flags.contains(SliderFlags::LOGARITHMIC) && v_min > 0.0 && v_max > 0.0 {
        let log_min = v_min.ln();
        let log_max = v_max.ln();
        ((v.clamp(v_min.min(v_max), v_min.max(v_max)).ln() - log_min) / (log_max - log_min))
            .clamp(0.0, 1.0)
    } else {
        ((*v - v_min) / range).clamp(0.0, 1.0)
    };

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

    let grab_x = usable_min + t * usable_sz;
    let grab_bb = Rect::from_coords(
        grab_x - grab_sz * 0.5,
        frame_bb.min.y + grab_padding,
        grab_x + grab_sz * 0.5,
        frame_bb.max.y - grab_padding,
    );
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        grab_bb.min,
        grab_bb.max,
        grab_col,
        grab_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    // Format current value centered inside the frame (zero heap allocation).
    let mut val_buf = StackFmt::<64>::new();
    if integer_format {
        let _ = write!(&mut val_buf, "{}", v.round() as i32);
    } else {
        let _ = write!(&mut val_buf, "{:.3}", *v);
    }
    let val_text = val_buf.as_str();
    let val_sz = ctx.fonts.calc_text_size(val_text);
    let val_pos = Vec2::new(
        frame_bb.center().x - val_sz.x * 0.5,
        frame_bb.min.y + frame_padding.y,
    )
    .floor();
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, val_pos, text_col, val_text);

    if !visible.is_empty() {
        let label_pos = Vec2::new(frame_bb.max.x + inner_spacing.x, frame_bb.min.y + frame_padding.y);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, label_pos, text_col, visible);
    }

    value_changed
}

#[inline]
pub fn slider_int(ctx: &mut Context, label: &str, v: &mut i32, v_min: i32, v_max: i32) -> bool {
    slider_scalar_i32(ctx, label, v, v_min, v_max, SliderFlags::NONE)
}

pub fn slider_scalar_i32(
    ctx: &mut Context,
    label: &str,
    v: &mut i32,
    v_min: i32,
    v_max: i32,
    flags: SliderFlags,
) -> bool {
    let mut fv = *v as f32;
    let changed = slider_scalar_f32_impl(
        ctx,
        label,
        &mut fv,
        v_min as f32,
        v_max as f32,
        flags,
        true,
    );
    if changed {
        let rounded = fv.round() as i32;
        if rounded != *v {
            *v = rounded;
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// DragScalar / DragFloat / DragInt
// ---------------------------------------------------------------------------

#[inline]
pub fn drag_float(
    ctx: &mut Context,
    label: &str,
    v: &mut f32,
    v_speed: f32,
    v_min: f32,
    v_max: f32,
) -> bool {
    drag_scalar_f32(ctx, label, v, v_speed, v_min, v_max, SliderFlags::NONE)
}

/// Draggable scalar input matching Dear ImGui's `ImGui::DragScalar`.
pub fn drag_scalar_f32(
    ctx: &mut Context,
    label: &str,
    v: &mut f32,
    v_speed: f32,
    v_min: f32,
    v_max: f32,
    flags: SliderFlags,
) -> bool {
    drag_scalar_f32_impl(ctx, label, v, v_speed, v_min, v_max, flags, false)
}

#[allow(clippy::too_many_arguments)]
fn drag_scalar_f32_impl(
    ctx: &mut Context,
    label: &str,
    v: &mut f32,
    v_speed: f32,
    v_min: f32,
    v_max: f32,
    flags: SliderFlags,
    integer_format: bool,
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
        ctx.active_id_drag_start_value = *v;
        ctx.active_id_drag_start_mouse_pos = ctx.io.mouse_pos;
    }

    let mut value_changed = false;
    let held = ctx.active_id == id;
    if held {
        ctx.keep_alive_id(id);
        if ctx.io.mouse_down[MouseButton::Left.index()] {
            let speed = if v_speed == 0.0 { 1.0 } else { v_speed };
            let dx = ctx.io.mouse_pos.x - ctx.active_id_drag_start_mouse_pos.x;
            let mut next = ctx.active_id_drag_start_value + dx * speed;
            if v_min < v_max {
                next = next.clamp(v_min, v_max);
            } else if flags.contains(SliderFlags::ALWAYS_CLAMP) {
                next = next.clamp(v_min.min(v_max), v_min.max(v_max));
            }
            if (next - *v).abs() > f32::EPSILON {
                *v = next;
                value_changed = true;
                ctx.mark_item_edited(id);
            }
            ctx.mouse_cursor = MouseCursor::ResizeEW;
        } else {
            ctx.clear_active_id();
        }
    }

    let bg_col = ctx.get_color_u32(if held {
        Col::FrameBgActive
    } else if hovered {
        Col::FrameBgHovered
    } else {
        Col::FrameBg
    });
    let text_col = ctx.get_color_u32(Col::Text);
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        frame_bb.min,
        frame_bb.max,
        bg_col,
        ctx.style.frame_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    let mut val_buf = StackFmt::<64>::new();
    if integer_format {
        let _ = write!(&mut val_buf, "{}", v.round() as i32);
    } else {
        let _ = write!(&mut val_buf, "{:.3}", *v);
    }
    let val_text = val_buf.as_str();
    let val_sz = ctx.fonts.calc_text_size(val_text);
    let val_pos = Vec2::new(
        frame_bb.center().x - val_sz.x * 0.5,
        frame_bb.min.y + frame_padding.y,
    )
    .floor();
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, val_pos, text_col, val_text);
    if !visible.is_empty() {
        let label_pos = Vec2::new(frame_bb.max.x + inner_spacing.x, frame_bb.min.y + frame_padding.y);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, label_pos, text_col, visible);
    }

    value_changed
}

pub fn drag_int(
    ctx: &mut Context,
    label: &str,
    v: &mut i32,
    v_speed: f32,
    v_min: i32,
    v_max: i32,
) -> bool {
    let mut fv = *v as f32;
    let changed = drag_scalar_f32_impl(
        ctx,
        label,
        &mut fv,
        v_speed,
        v_min as f32,
        v_max as f32,
        SliderFlags::NONE,
        true,
    );
    if changed {
        let rounded = fv.round() as i32;
        if rounded != *v {
            *v = rounded;
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// InputText (UTF-8 safe single-line text editor)
// ---------------------------------------------------------------------------

#[inline]
pub fn input_text(ctx: &mut Context, label: &str, buf: &mut String, max_len: usize) -> bool {
    input_text_impl(ctx, label, None, buf, max_len, InputTextFlags::NONE)
}

#[inline]
pub fn input_text_hint(
    ctx: &mut Context,
    label: &str,
    hint: &str,
    buf: &mut String,
    max_len: usize,
) -> bool {
    input_text_impl(ctx, label, Some(hint), buf, max_len, InputTextFlags::NONE)
}

#[inline]
pub fn input_text_hint_ex(
    ctx: &mut Context,
    label: &str,
    hint: &str,
    buf: &mut String,
    max_len: usize,
    flags: InputTextFlags,
) -> bool {
    input_text_impl(ctx, label, Some(hint), buf, max_len, flags)
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    if i == 0 {
        return 0;
    }
    i -= 1;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    if i >= s.len() {
        return s.len();
    }
    i += 1;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn filter_input_char(ch: char, flags: InputTextFlags) -> Option<char> {
    if ch.is_control() {
        return None;
    }
    if flags.contains(InputTextFlags::CHARS_NO_BLANK) && ch.is_whitespace() {
        return None;
    }
    if flags.contains(InputTextFlags::CHARS_DECIMAL) {
        if !(ch.is_ascii_digit() || matches!(ch, '.' | '-' | '+' | 'e' | 'E')) {
            return None;
        }
    } else if flags.contains(InputTextFlags::CHARS_HEXADECIMAL) && !ch.is_ascii_hexdigit() {
        return None;
    }
    if flags.contains(InputTextFlags::CHARS_UPPERCASE) {
        return ch.to_uppercase().next();
    }
    Some(ch)
}

/// Single-line text input matching Dear ImGui's `ImGui::InputText`.
#[inline]
pub fn input_text_ex(
    ctx: &mut Context,
    label: &str,
    buf: &mut String,
    max_len: usize,
    flags: InputTextFlags,
) -> bool {
    input_text_impl(ctx, label, None, buf, max_len, flags)
}

fn input_text_impl(
    ctx: &mut Context,
    label: &str,
    hint: Option<&str>,
    buf: &mut String,
    max_len: usize,
    flags: InputTextFlags,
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
    if hovered {
        ctx.mouse_cursor = MouseCursor::TextInput;
    }

    // Activate on click inside frame (hit-test caret, double-click selects all).
    let inner_min_hit = frame_bb.min + frame_padding;
    let is_pw = flags.contains(InputTextFlags::PASSWORD);
    if hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
        if ctx.active_id != id {
            ctx.set_active_id(id, ctx.current_window_idx);
            ctx.input_text_scroll_x = 0.0;
        }
        ctx.active_id_source = ActiveIdSource::Keyboard;
        ctx.input_text_id = id;
        if ctx.io.mouse_double_clicked[MouseButton::Left.index()] {
            ctx.input_text_select_start = 0;
            ctx.input_text_cursor = buf.len();
        } else {
            let hit = hit_test_text_byte_index(
                &ctx.fonts,
                buf,
                ctx.io.mouse_pos.x - inner_min_hit.x + ctx.input_text_scroll_x,
                is_pw,
            );
            ctx.input_text_cursor = hit;
            if !ctx.io.key_shift {
                ctx.input_text_select_start = hit;
            }
        }
    } else if ctx.active_id == id
        && ctx.io.mouse_clicked[MouseButton::Left.index()]
        && !hovered
    {
        ctx.clear_active_id();
        ctx.input_text_id = Id::INVALID;
    } else if ctx.active_id == id
        && ctx.io.mouse_down[MouseButton::Left.index()]
        && !ctx.io.mouse_double_clicked[MouseButton::Left.index()]
        && (ctx.io.mouse_delta.x != 0.0 || ctx.io.mouse_delta.y != 0.0)
    {
        ctx.input_text_cursor = hit_test_text_byte_index(
            &ctx.fonts,
            buf,
            ctx.io.mouse_pos.x - inner_min_hit.x + ctx.input_text_scroll_x,
            is_pw,
        );
    }

    let mut value_changed = false;
    let mut enter_pressed = false;
    let mut active = ctx.active_id == id;
    let mut just_kbd_activated = false;
    if !active && try_keyboard_activate_input(ctx, id, buf.len()) {
        active = true;
        just_kbd_activated = true;
    }

    if active {
        ctx.keep_alive_id(id);
        ctx.io.want_text_input = true;
        ctx.io.want_capture_keyboard = true;

        // Clamp cursor & selection anchor to valid UTF-8 boundaries.
        let mut cursor = clamp_char_boundary(buf, ctx.input_text_cursor);
        let mut select_start = clamp_char_boundary(buf, ctx.input_text_select_start);
        let shift = ctx.io.key_shift;

        if ctx.io.is_key_pressed(Key::Escape, false) {
            ctx.clear_active_id();
            ctx.input_text_id = Id::INVALID;
        } else {
            if ctx.io.key_ctrl && !ctx.io.key_alt && ctx.io.is_key_pressed(Key::A, false) {
                select_start = 0;
                cursor = buf.len();
            }
            // Ctrl+arrows / Ctrl+Backspace / Ctrl+Delete act on whole words.
            let word_keys = is_word_move_shortcut(&ctx.io);
            if word_keys
                && handle_input_text_word_keys(
                    &ctx.io,
                    buf,
                    &mut cursor,
                    &mut select_start,
                    flags,
                )
                .text_changed
            {
                value_changed = true;
            }
            if !word_keys && ctx.io.is_key_pressed(Key::LeftArrow, true) {
                if !shift && let Some((lo, _)) = selection_range(buf, cursor, select_start) {
                    cursor = lo;
                } else {
                    cursor = prev_char_boundary(buf, cursor);
                }
                if !shift {
                    select_start = cursor;
                }
            }
            if !word_keys && ctx.io.is_key_pressed(Key::RightArrow, true) {
                if !shift && let Some((_, hi)) = selection_range(buf, cursor, select_start) {
                    cursor = hi;
                } else {
                    cursor = next_char_boundary(buf, cursor);
                }
                if !shift {
                    select_start = cursor;
                }
            }
            if ctx.io.is_key_pressed(Key::Home, false) {
                cursor = 0;
                if !shift {
                    select_start = cursor;
                }
            }
            if ctx.io.is_key_pressed(Key::End, false) {
                cursor = buf.len();
                if !shift {
                    select_start = cursor;
                }
            }

            if handle_input_text_clipboard(
                ctx,
                buf,
                &mut cursor,
                &mut select_start,
                max_len,
                flags,
                false,
            ) {
                value_changed = true;
            }

            if !flags.contains(InputTextFlags::READ_ONLY) {
                if !word_keys && ctx.io.is_key_pressed(Key::Backspace, true) {
                    if delete_selection(buf, &mut cursor, &mut select_start) {
                        value_changed = true;
                    } else if cursor > 0 {
                        let prev = prev_char_boundary(buf, cursor);
                        buf.drain(prev..cursor);
                        cursor = prev;
                        select_start = cursor;
                        value_changed = true;
                    }
                }
                if !word_keys && ctx.io.is_key_pressed(Key::Delete, true) {
                    if delete_selection(buf, &mut cursor, &mut select_start) {
                        value_changed = true;
                    } else if cursor < buf.len() {
                        let next = next_char_boundary(buf, cursor);
                        buf.drain(cursor..next);
                        value_changed = true;
                    }
                }

                if insert_typed_chars(
                    ctx,
                    buf,
                    &mut cursor,
                    &mut select_start,
                    max_len,
                    flags,
                ) {
                    value_changed = true;
                }
            }

            if !just_kbd_activated
                && (ctx.io.is_key_pressed(Key::Enter, false)
                    || ctx.io.is_key_pressed(Key::KeyPadEnter, false))
            {
                enter_pressed = true;
                ctx.clear_active_id();
                ctx.input_text_id = Id::INVALID;
            }
        }

        ctx.input_text_cursor = cursor;
        ctx.input_text_select_start = select_start;
        if value_changed {
            ctx.mark_item_edited(id);
        }
    }

    // Scroll horizontally so the caret stays inside the frame.
    let scroll_x = if active {
        let view_w = (frame_bb.width() - frame_padding.x * 2.0).max(1.0);
        let caret = clamp_char_boundary(buf, ctx.input_text_cursor);
        let caret_x = input_text_width(&ctx.fonts, &buf[..caret], is_pw);
        let max_scroll = (input_text_width(&ctx.fonts, buf, is_pw) - view_w).max(0.0);
        let mut scroll = ctx.input_text_scroll_x;
        if caret_x < scroll {
            scroll = caret_x - view_w * 0.25;
        } else if caret_x > scroll + view_w {
            scroll = caret_x - view_w * 0.75;
        }
        ctx.input_text_scroll_x = scroll.clamp(0.0, max_scroll).ceil();
        ctx.input_text_scroll_x
    } else {
        0.0
    };

    let bg_col = ctx.get_color_u32(if active {
        Col::FrameBgActive
    } else if hovered {
        Col::FrameBgHovered
    } else {
        Col::FrameBg
    });
    let text_col = ctx.get_color_u32(Col::Text);
    let cursor_col = ctx.get_color_u32(Col::InputTextCursor);
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        frame_bb.min,
        frame_bb.max,
        bg_col,
        ctx.style.frame_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    let inner_min = frame_bb.min + frame_padding - Vec2::new(scroll_x, 0.0);
    let clip_pad = Vec2::new((frame_padding.x * 0.5).floor(), 0.0);
    ctx.draw_lists[dl_idx].push_clip_rect(frame_bb.min + clip_pad, frame_bb.max - clip_pad, true);
    let sel_bg_col = ctx.get_color_u32(Col::TextSelectedBg);
    if buf.is_empty()
        && let Some(hint_text) = hint
        && !hint_text.is_empty()
    {
        let hint_col = ctx.get_color_u32(Col::TextDisabled);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, inner_min, hint_col, hint_text);
    } else if flags.contains(InputTextFlags::PASSWORD) {
        let mut masked = StackFmt::<256>::new();
        for _ in buf.chars() {
            if !masked.push_char('*') {
                break;
            }
        }
        if active
            && let Some((lo, hi)) =
                selection_range(buf, ctx.input_text_cursor, ctx.input_text_select_start)
        {
            let star_w = ctx.fonts.calc_text_size("*").x;
            let pre_chars = buf[..lo].chars().count() as f32;
            let sel_chars = buf[lo..hi].chars().count() as f32;
            ctx.draw_lists[dl_idx].add_rect_filled(
                Vec2::new(inner_min.x + pre_chars * star_w, inner_min.y),
                Vec2::new(
                    inner_min.x + (pre_chars + sel_chars) * star_w,
                    frame_bb.max.y - frame_padding.y,
                ),
                sel_bg_col,
            );
        }
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, inner_min, text_col, masked.as_str());
    } else {
        if active
            && let Some((lo, hi)) =
                selection_range(buf, ctx.input_text_cursor, ctx.input_text_select_start)
        {
            let x0 = inner_min.x + ctx.fonts.calc_text_size(&buf[..lo]).x;
            let x1 = inner_min.x + ctx.fonts.calc_text_size(&buf[..hi]).x;
            ctx.draw_lists[dl_idx].add_rect_filled(
                Vec2::new(x0, inner_min.y),
                Vec2::new(x1, frame_bb.max.y - frame_padding.y),
                sel_bg_col,
            );
        }
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, inner_min, text_col, buf);
    }
    if active {
        let blink_on = (ctx.time * 2.0) as i64 % 2 == 0;
        if blink_on {
            let prefix_len = ctx.input_text_cursor.min(buf.len());
            let prefix = if buf.is_char_boundary(prefix_len) {
                &buf[..prefix_len]
            } else {
                buf.as_str()
            };
            let cx = inner_min.x + ctx.fonts.calc_text_size(prefix).x;
            ctx.draw_lists[dl_idx].add_line(
                Vec2::new(cx, inner_min.y),
                Vec2::new(cx, frame_bb.max.y - frame_padding.y),
                cursor_col,
                1.0,
            );
        }
    }
    ctx.draw_lists[dl_idx].pop_clip_rect();

    if !visible.is_empty() {
        let label_pos = Vec2::new(frame_bb.max.x + inner_spacing.x, frame_bb.min.y + frame_padding.y);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, label_pos, text_col, visible);
    }

    if flags.contains(InputTextFlags::ENTER_RETURNS_TRUE) {
        enter_pressed
    } else {
        value_changed
    }
}

// ---------------------------------------------------------------------------
// ProgressBar, Selectable, CollapsingHeader, TreeNode
// ---------------------------------------------------------------------------

#[inline]
pub fn progress_bar(ctx: &mut Context, fraction: f32) {
    progress_bar_ex(ctx, fraction, Vec2::new(-1.0, 0.0), None);
}

pub fn progress_bar_ex(ctx: &mut Context, fraction: f32, size_arg: Vec2, overlay: Option<&str>) {
    let win = ctx.current_window();
    if win.skip_items {
        return;
    }
    let pos = win.dc.cursor_pos;
    let frame_padding = ctx.style.frame_padding;
    let avail_w = ctx.get_content_region_avail().x;
    let w = if size_arg.x < 0.0 {
        avail_w
    } else if size_arg.x == 0.0 {
        ctx.calc_item_width()
    } else {
        size_arg.x
    };
    let h = if size_arg.y <= 0.0 {
        ctx.fonts.font_size + frame_padding.y * 2.0
    } else {
        size_arg.y
    };
    let size = Vec2::new(w.max(1.0), h);
    let bb = Rect::from_pos_size(pos, size);
    ctx.item_size(size, frame_padding.y);
    if !ctx.item_add(bb, Id::INVALID) {
        return;
    }

    let frac = fraction.clamp(0.0, 1.0);
    let bg_col = ctx.get_color_u32(Col::FrameBg);
    let fill_col = ctx.get_color_u32(Col::PlotHistogram);
    let text_col = ctx.get_color_u32(Col::Text);
    let rounding = ctx.style.frame_rounding;
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.draw_lists[dl_idx].add_rect_filled_ex(bb.min, bb.max, bg_col, rounding, DrawFlags::ROUND_CORNERS_ALL);
    if frac > 0.0 {
        let fill_max = Vec2::new(bb.min.x + bb.width() * frac, bb.max.y);
        ctx.draw_lists[dl_idx].add_rect_filled_ex(
            bb.min,
            fill_max,
            fill_col,
            rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
    }
    let mut default_buf = StackFmt::<32>::new();
    let label = match overlay {
        Some(s) => s,
        None => {
            let _ = write!(&mut default_buf, "{:.0}%", frac * 100.0);
            default_buf.as_str()
        }
    };
    let label_sz = ctx.fonts.calc_text_size(label);
    let text_pos = (bb.center() - label_sz * 0.5).floor();
    // Only draw dark drop shadow when text itself is light (avoids doubling on Light theme).
    let luma = 0.299 * crate::types::im_col32_r(text_col) as f32
        + 0.587 * crate::types::im_col32_g(text_col) as f32
        + 0.114 * crate::types::im_col32_b(text_col) as f32;
    if luma > 128.0 {
        let shadow_col = crate::types::im_col32(0, 0, 0, 180);
        ctx.draw_lists[dl_idx].add_text_with_atlas(
            &ctx.fonts,
            text_pos + Vec2::new(1.0, 1.0),
            shadow_col,
            label,
        );
    }
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, text_pos, text_col, label);
}

#[inline]
pub fn selectable(ctx: &mut Context, label: &str, selected: bool) -> bool {
    selectable_ex(ctx, label, selected, Vec2::ZERO)
}

pub fn selectable_ex(ctx: &mut Context, label: &str, selected: bool, size_arg: Vec2) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let visible = find_rendered_text_end(label);
    let label_size = ctx.fonts.calc_text_size(visible);
    let pos = win.dc.cursor_pos;
    let avail_w = ctx.get_content_region_avail().x;
    let w = if size_arg.x == 0.0 {
        avail_w.max(label_size.x)
    } else {
        size_arg.x
    };
    let h = if size_arg.y == 0.0 {
        label_size.y
    } else {
        size_arg.y
    };
    let size = Vec2::new(w, h);
    let bb = Rect::from_pos_size(pos, size);
    ctx.item_size(size, 0.0);
    if !ctx.item_add(bb, id) {
        return false;
    }
    let (pressed, hovered, held) = button_behavior(ctx, bb, id, ButtonFlags::NONE);
    let dl_idx = ctx.current_window().draw_list_idx;
    if hovered || selected {
        let col = ctx.get_color_u32(if held && hovered {
            Col::HeaderActive
        } else if hovered {
            Col::HeaderHovered
        } else {
            Col::Header
        });
        ctx.draw_lists[dl_idx].add_rect_filled(bb.min, bb.max, col);
    }
    let text_col = ctx.get_color_u32(Col::Text);
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, pos, text_col, visible);
    if pressed {
        ctx.last_item_data
            .status_flags
            .insert(ItemStatusFlags::TOGGLED_SELECTION);
    }
    pressed
}

#[inline]
pub fn collapsing_header(ctx: &mut Context, label: &str) -> bool {
    collapsing_header_impl(ctx, label, None, false)
}

#[inline]
pub fn collapsing_header_ex(ctx: &mut Context, label: &str, default_open: bool) -> bool {
    collapsing_header_impl(ctx, label, None, default_open)
}

/// Collapsing header with an interactive right-side close button (`ImGui::CollapsingHeader` with `p_open`).
#[inline]
pub fn collapsing_header_closable(
    ctx: &mut Context,
    label: &str,
    p_open: &mut bool,
    default_open: bool,
) -> bool {
    if !*p_open {
        return false;
    }
    collapsing_header_impl(ctx, label, Some(p_open), default_open)
}

fn collapsing_header_impl(
    ctx: &mut Context,
    label: &str,
    mut p_open: Option<&mut bool>,
    default_open: bool,
) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let mut is_open = win.state_storage.get_bool(id, default_open);
    let visible = find_rendered_text_end(label);
    let frame_padding = ctx.style.frame_padding;
    let h = ctx.get_frame_height();
    let w = ctx.get_content_region_avail().x.max(h);
    let pos = ctx.current_window().dc.cursor_pos;
    let bb = Rect::from_pos_size(pos, Vec2::new(w, h));
    ctx.item_size(bb.size(), frame_padding.y);
    if !ctx.item_add(bb, id) {
        // When clipped off-screen (e.g. scrolled above the top edge), still
        // return `is_open` so child items keep contributing to `content_size`
        // and `scroll_max` never collapses back to 0 (1:1 Dear ImGui).
        return is_open;
    }

    // Optional right-side close button checked before header toggle so clicks do not fight.
    let (close_hovered, close_held, close_pressed) = if p_open.is_some() {
        let close_id = crate::types::hash_data(b"#CLOSE", id.raw());
        let close_bb = Rect::from_coords(bb.max.x - h, bb.min.y, bb.max.x, bb.max.y);
        let (cp, ch, cheld) = button_behavior(ctx, close_bb, close_id, ButtonFlags::NONE);
        (ch, cheld, cp)
    } else {
        (false, false, false)
    };
    if close_pressed
        && let Some(open_flag) = p_open.as_deref_mut()
    {
        *open_flag = false;
        return false;
    }

    let (pressed, hovered, held) = if close_hovered || close_held {
        (false, false, false)
    } else {
        button_behavior(ctx, bb, id, ButtonFlags::NONE)
    };
    if pressed {
        is_open = !is_open;
        ctx.current_window_mut().state_storage.set_bool(id, is_open);
        ctx.last_item_data
            .status_flags
            .insert(ItemStatusFlags::TOGGLED_OPEN);
    }
    let bg_col = ctx.get_color_u32(if held && hovered {
        Col::HeaderActive
    } else if hovered {
        Col::HeaderHovered
    } else {
        Col::Header
    });
    let text_col = ctx.get_color_u32(Col::Text);
    let dl_idx = ctx.current_window().draw_list_idx;
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        bb.min,
        bb.max,
        bg_col,
        ctx.style.frame_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    let c = Vec2::new(bb.min.x + frame_padding.x + ctx.fonts.font_size * 0.4, bb.center().y);
    let r = ctx.fonts.font_size * 0.25;
    if is_open {
        ctx.draw_lists[dl_idx].add_triangle_filled(
            Vec2::new(c.x - r, c.y - r * 0.6),
            Vec2::new(c.x + r, c.y - r * 0.6),
            Vec2::new(c.x, c.y + r),
            text_col,
        );
    } else {
        ctx.draw_lists[dl_idx].add_triangle_filled(
            Vec2::new(c.x - r * 0.6, c.y - r),
            Vec2::new(c.x + r, c.y),
            Vec2::new(c.x - r * 0.6, c.y + r),
            text_col,
        );
    }
    let text_pos = Vec2::new(
        bb.min.x + frame_padding.x + ctx.fonts.font_size + ctx.style.item_inner_spacing.x,
        bb.min.y + frame_padding.y,
    );
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, text_pos, text_col, visible);

    if p_open.is_some() {
        let cc = Vec2::new(bb.max.x - h * 0.5, bb.center().y);
        if close_hovered || close_held {
            let circ_col = ctx.get_color_u32(if close_held {
                Col::ButtonActive
            } else {
                Col::ButtonHovered
            });
            ctx.draw_lists[dl_idx].add_circle_filled_ex(cc, h * 0.36, circ_col, 12);
        }
        let cross_r = (ctx.fonts.font_size * 0.25).max(3.0);
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(cc.x - cross_r, cc.y - cross_r),
            Vec2::new(cc.x + cross_r, cc.y + cross_r),
            text_col,
            1.2,
        );
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(cc.x + cross_r, cc.y - cross_r),
            Vec2::new(cc.x - cross_r, cc.y + cross_r),
            text_col,
            1.2,
        );
    }
    is_open
}

#[inline]
pub fn tree_node(ctx: &mut Context, label: &str) -> bool {
    tree_node_ex(ctx, label, false)
}

pub fn tree_node_ex(ctx: &mut Context, label: &str, default_open: bool) -> bool {
    let is_open = collapsing_header_ex(ctx, label, default_open);
    if is_open {
        let id = ctx.get_id_str(label);
        ctx.current_window_mut().id_stack.push(id);
        ctx.current_window_mut().dc.tree_depth += 1;
        ctx.indent(0.0);
    }
    is_open
}

pub fn tree_pop(ctx: &mut Context) {
    ctx.unindent(0.0);
    let win = ctx.current_window_mut();
    assert!(win.dc.tree_depth > 0, "tree_pop() called without matching tree_node()");
    win.dc.tree_depth -= 1;
    win.id_stack.pop();
}

// ---------------------------------------------------------------------------
// Combo (BeginCombo / EndCombo)
// ---------------------------------------------------------------------------

#[inline]
pub fn begin_combo(ctx: &mut Context, label: &str, preview_value: &str) -> bool {
    begin_combo_ex(ctx, label, preview_value, crate::types::WindowFlags::NONE)
}

/// Begins a dropdown combo box (`ImGui::BeginCombo`).
///
/// When it returns `true`, submit items (typically [`selectable`]) and call
/// [`end_combo`].
pub fn begin_combo_ex(
    ctx: &mut Context,
    label: &str,
    preview_value: &str,
    flags: crate::types::WindowFlags,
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
    let arrow_sz = frame_h;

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

    let (pressed, hovered, _held) = button_behavior(ctx, frame_bb, id, ButtonFlags::PRESSED_ON_CLICK);
    let popup_open = ctx.is_popup_open_id(id);
    if pressed {
        if popup_open {
            ctx.close_current_popup();
        } else {
            ctx.open_popup_id(id);
        }
    }

    let bg_col = ctx.get_color_u32(if hovered {
        Col::FrameBgHovered
    } else {
        Col::FrameBg
    });
    let btn_col = ctx.get_color_u32(if popup_open || hovered {
        Col::ButtonHovered
    } else {
        Col::Button
    });
    let text_col = ctx.get_color_u32(Col::Text);
    let rounding = ctx.style.frame_rounding;
    let dl_idx = ctx.current_window().draw_list_idx;

    // Frame background + right-side arrow button
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        frame_bb.min,
        frame_bb.max,
        bg_col,
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    let arrow_bb = Rect::from_coords(frame_bb.max.x - arrow_sz, frame_bb.min.y, frame_bb.max.x, frame_bb.max.y);
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        arrow_bb.min,
        arrow_bb.max,
        btn_col,
        rounding,
        DrawFlags::ROUND_CORNERS_RIGHT,
    );
    let c = arrow_bb.center();
    let r = (ctx.fonts.font_size * 0.25).max(3.0);
    ctx.draw_lists[dl_idx].add_triangle_filled(
        Vec2::new(c.x - r, c.y - r * 0.5),
        Vec2::new(c.x + r, c.y - r * 0.5),
        Vec2::new(c.x, c.y + r * 0.7),
        text_col,
    );

    // Preview text clipped to frame left of arrow button.
    let value_max_x = (arrow_bb.min.x - frame_padding.x).max(frame_bb.min.x);
    ctx.draw_lists[dl_idx].push_clip_rect(
        frame_bb.min,
        Vec2::new(value_max_x, frame_bb.max.y),
        true,
    );
    ctx.draw_lists[dl_idx].add_text_with_atlas(
        &ctx.fonts,
        Vec2::new(frame_bb.min.x + frame_padding.x, frame_bb.min.y + frame_padding.y),
        text_col,
        preview_value,
    );
    ctx.draw_lists[dl_idx].pop_clip_rect();

    if !visible.is_empty() {
        let label_pos = Vec2::new(frame_bb.max.x + inner_spacing.x, frame_bb.min.y + frame_padding.y);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, label_pos, text_col, visible);
    }

    if !ctx.is_popup_open_id(id) {
        return false;
    }

    ctx.set_next_window_pos(frame_bb.bl(), crate::types::Cond::ALWAYS);
    ctx.set_next_window_size_constraints(
        Vec2::new(frame_bb.width(), 0.0),
        Vec2::new(frame_bb.width().max(240.0), 320.0),
    );
    ctx.begin_popup_ex_id(id, label, flags)
}

#[inline]
pub fn end_combo(ctx: &mut Context) {
    ctx.end_popup();
}

// ---------------------------------------------------------------------------
// ColorButton / ColorEdit3 / ColorEdit4
// ---------------------------------------------------------------------------

/// Renders a color swatch preview button with alpha checkerboard (`ImGui::ColorButton`).
pub fn color_button(ctx: &mut Context, desc_id: &str, col: [f32; 4], size_arg: Vec2) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(desc_id);
    let default_sz = ctx.get_frame_height();
    let size = Vec2::new(
        if size_arg.x <= 0.0 { default_sz } else { size_arg.x },
        if size_arg.y <= 0.0 { default_sz } else { size_arg.y },
    );
    let pos = win.dc.cursor_pos;
    let bb = Rect::from_pos_size(pos, size);
    ctx.item_size(size, ctx.style.frame_padding.y);
    if !ctx.item_add(bb, id) {
        return false;
    }

    let (pressed, hovered, _held) = button_behavior(ctx, bb, id, ButtonFlags::NONE);
    let dl_idx = ctx.current_window().draw_list_idx;
    let rounding = ctx.style.frame_rounding;

    // Draw 2-tone checkerboard underneath when translucent.
    if col[3] < 0.999 {
        let cell = (size.y * 0.5).max(4.0);
        let c1 = crate::types::im_col32(180, 180, 180, 255);
        let c2 = crate::types::im_col32(105, 105, 105, 255);
        ctx.draw_lists[dl_idx].push_clip_rect(bb.min, bb.max, true);
        let mut y = bb.min.y;
        let mut row = 0usize;
        while y < bb.max.y {
            let mut x = bb.min.x;
            let mut cidx = row;
            while x < bb.max.x {
                ctx.draw_lists[dl_idx].add_rect_filled(
                    Vec2::new(x, y),
                    Vec2::new((x + cell).min(bb.max.x), (y + cell).min(bb.max.y)),
                    if (cidx & 1) == 0 { c1 } else { c2 },
                );
                x += cell;
                cidx += 1;
            }
            y += cell;
            row += 1;
        }
        ctx.draw_lists[dl_idx].pop_clip_rect();
    }

    let fill = Color::from_vec4(crate::types::Vec4::new(col[0], col[1], col[2], col[3])).to_u32();
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        bb.min,
        bb.max,
        fill,
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    let border_col = ctx.get_color_u32(if hovered {
        Col::ButtonHovered
    } else {
        Col::Border
    });
    ctx.draw_lists[dl_idx].add_rect_ex(
        bb.min,
        bb.max,
        border_col,
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
        1.0,
    );
    pressed
}

/// Inline RGB color editor with compact drag channels + swatch (`ImGui::ColorEdit3`).
pub fn color_edit3(ctx: &mut Context, label: &str, col: &mut [f32; 3]) -> bool {
    let mut rgba = [col[0], col[1], col[2], 1.0];
    let changed = color_edit_impl(ctx, label, &mut rgba, false);
    if changed {
        col[0] = rgba[0];
        col[1] = rgba[1];
        col[2] = rgba[2];
    }
    changed
}

/// Inline RGBA color editor with compact drag channels + alpha swatch (`ImGui::ColorEdit4`).
pub fn color_edit4(ctx: &mut Context, label: &str, col: &mut [f32; 4]) -> bool {
    color_edit_impl(ctx, label, col, true)
}

fn color_edit_impl(ctx: &mut Context, label: &str, col: &mut [f32; 4], alpha: bool) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let count = if alpha { 4 } else { 3 };
    let total_w = ctx.calc_item_width();
    let square_sz = ctx.get_frame_height();
    let inner_sp = ctx.style.item_inner_spacing.x;
    let drag_total_w = (total_w - square_sz - inner_sp).max(count as f32 * 24.0);
    let comp_w = ((drag_total_w - inner_sp * (count - 1) as f32) / count as f32).floor().max(18.0);

    let mut changed = false;
    ctx.begin_group();
    ctx.push_id_str(label);
    const PREFIXES: [&str; 4] = ["R", "G", "B", "A"];
    for i in 0..count {
        if i > 0 {
            ctx.same_line_ex(0.0, inner_sp);
        }
        ctx.push_id_int(i as i32);
        ctx.set_next_item_width(comp_w);
        let mut comp_label = StackFmt::<16>::new();
        let _ = write!(&mut comp_label, "##{}", PREFIXES[i]);
        if drag_scalar_f32_impl(
            ctx,
            comp_label.as_str(),
            &mut col[i],
            0.005,
            0.0,
            1.0,
            SliderFlags::ALWAYS_CLAMP,
            false,
        ) {
            changed = true;
        }
        ctx.pop_id();
    }

    ctx.same_line_ex(0.0, inner_sp);
    if color_button(ctx, "##ColorSwatch", *col, Vec2::splat(square_sz)) {
        ctx.open_popup("##Picker");
    }
    if ctx.begin_popup("##Picker") {
        if color_picker_impl(ctx, "##PickerWidget", col, alpha) {
            changed = true;
        }
        ctx.end_popup();
    }

    let visible = find_rendered_text_end(label);
    if !visible.is_empty() {
        ctx.same_line_ex(0.0, inner_sp);
        align_text_to_frame_padding(ctx);
        text_unformatted(ctx, visible);
    }

    ctx.pop_id();
    ctx.end_group();
    changed
}

/// Converts linear/sRGB components in `[0, 1]` to HSV `(h, s, v)` in `[0, 1]`
/// (`ImGui::ColorConvertRGBtoHSV`).
pub fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let v = max;
    let s = if max > 1e-6 { delta / max } else { 0.0 };
    let h = if delta <= 1e-6 {
        0.0
    } else if (max - r).abs() <= 1e-6 {
        ((g - b) / delta).rem_euclid(6.0) / 6.0
    } else if (max - g).abs() <= 1e-6 {
        (((b - r) / delta) + 2.0) / 6.0
    } else {
        (((r - g) / delta) + 4.0) / 6.0
    };
    (h.clamp(0.0, 1.0), s.clamp(0.0, 1.0), v.clamp(0.0, 1.0))
}

/// Converts HSV `(h, s, v)` in `[0, 1]` to RGB `(r, g, b)` in `[0, 1]`
/// (`ImGui::ColorConvertHSVtoRGB`).
pub fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    if s <= 1e-6 {
        return (v, v, v);
    }
    let h6 = h.rem_euclid(1.0) * 6.0;
    let sector = h6.floor() as i32;
    let f = h6 - sector as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match sector {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

/// Interactive HSV square + Hue bar RGB color picker (`ImGui::ColorPicker3`).
pub fn color_picker3(ctx: &mut Context, label: &str, col: &mut [f32; 3]) -> bool {
    let mut rgba = [col[0], col[1], col[2], 1.0];
    let changed = color_picker_impl(ctx, label, &mut rgba, false);
    if changed {
        col[0] = rgba[0];
        col[1] = rgba[1];
        col[2] = rgba[2];
    }
    changed
}

/// Interactive HSV square + Hue + Alpha bar RGBA color picker (`ImGui::ColorPicker4`).
pub fn color_picker4(ctx: &mut Context, label: &str, col: &mut [f32; 4]) -> bool {
    color_picker_impl(ctx, label, col, true)
}

fn color_picker_impl(ctx: &mut Context, label: &str, col: &mut [f32; 4], alpha: bool) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let sv_sz = 148.0_f32;
    let bar_w = 18.0_f32;
    let inner_sp = ctx.style.item_inner_spacing.x;
    let total_w = sv_sz + inner_sp + bar_w + if alpha { inner_sp + bar_w } else { 0.0 };
    let pos = win.dc.cursor_pos;
    let total_bb = Rect::from_pos_size(pos, Vec2::new(total_w, sv_sz));
    ctx.item_size(total_bb.size(), 0.0);
    if !ctx.item_add(total_bb, id) {
        return false;
    }

    let (raw_h, mut s, mut v) = rgb_to_hsv(col[0], col[1], col[2]);
    let hue_key = crate::types::hash_data(b"#HUE", id.raw());
    let mut h = if s > 1e-4 && v > 1e-4 {
        raw_h
    } else {
        ctx.current_window().state_storage.get_float(hue_key, raw_h)
    };
    let mut a = col[3].clamp(0.0, 1.0);
    let mut changed = false;

    let sv_bb = Rect::from_pos_size(pos, Vec2::splat(sv_sz));
    let hue_bb = Rect::from_pos_size(Vec2::new(sv_bb.max.x + inner_sp, pos.y), Vec2::new(bar_w, sv_sz));
    let alpha_bb = Rect::from_pos_size(Vec2::new(hue_bb.max.x + inner_sp, pos.y), Vec2::new(bar_w, sv_sz));

    // SV square interaction
    let sv_id = crate::types::hash_data(b"#SV", id.raw());
    let sv_hovered = ctx.item_hoverable(sv_bb, sv_id, ItemFlags::NONE);
    if sv_hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
        ctx.set_active_id(sv_id, ctx.current_window_idx);
    }
    if ctx.active_id == sv_id {
        ctx.keep_alive_id(sv_id);
        if ctx.io.mouse_down[MouseButton::Left.index()] {
            s = ((ctx.io.mouse_pos.x - sv_bb.min.x) / sv_sz).clamp(0.0, 1.0);
            v = (1.0 - (ctx.io.mouse_pos.y - sv_bb.min.y) / sv_sz).clamp(0.0, 1.0);
            changed = true;
        } else {
            ctx.clear_active_id();
        }
    }

    // Hue bar interaction
    let hue_id = crate::types::hash_data(b"#HBAR", id.raw());
    let hue_hovered = ctx.item_hoverable(hue_bb, hue_id, ItemFlags::NONE);
    if hue_hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
        ctx.set_active_id(hue_id, ctx.current_window_idx);
    }
    if ctx.active_id == hue_id {
        ctx.keep_alive_id(hue_id);
        if ctx.io.mouse_down[MouseButton::Left.index()] {
            h = ((ctx.io.mouse_pos.y - hue_bb.min.y) / sv_sz).clamp(0.0, 1.0);
            changed = true;
        } else {
            ctx.clear_active_id();
        }
    }

    // Alpha bar interaction
    if alpha {
        let alpha_id = crate::types::hash_data(b"#ABAR", id.raw());
        let alpha_hovered = ctx.item_hoverable(alpha_bb, alpha_id, ItemFlags::NONE);
        if alpha_hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
            ctx.set_active_id(alpha_id, ctx.current_window_idx);
        }
        if ctx.active_id == alpha_id {
            ctx.keep_alive_id(alpha_id);
            if ctx.io.mouse_down[MouseButton::Left.index()] {
                a = (1.0 - (ctx.io.mouse_pos.y - alpha_bb.min.y) / sv_sz).clamp(0.0, 1.0);
                changed = true;
            } else {
                ctx.clear_active_id();
            }
        }
    }

    if changed {
        let (r, g, b) = hsv_to_rgb(h, s, v);
        col[0] = r;
        col[1] = g;
        col[2] = b;
        col[3] = a;
        ctx.current_window_mut().state_storage.set_float(hue_key, h);
        ctx.mark_item_edited(id);
    }

    // Render SV square (white -> pure hue, overlaid with transparent -> black).
    let dl_idx = ctx.current_window().draw_list_idx;
    let (hr, hg, hb) = hsv_to_rgb(h, 1.0, 1.0);
    let hue_col = Color::from_vec4(crate::types::Vec4::new(hr, hg, hb, 1.0)).to_u32();
    let white = Color::from_rgba(255, 255, 255, 255).to_u32();
    let black = Color::from_rgba(0, 0, 0, 255).to_u32();
    let black_trans = Color::from_rgba(0, 0, 0, 0).to_u32();
    ctx.draw_lists[dl_idx].add_rect_filled_multi_color(sv_bb.min, sv_bb.max, white, hue_col, hue_col, white);
    ctx.draw_lists[dl_idx].add_rect_filled_multi_color(sv_bb.min, sv_bb.max, black_trans, black_trans, black, black);
    let border_col = ctx.get_color_u32(Col::Border);
    ctx.draw_lists[dl_idx].add_rect(sv_bb.min, sv_bb.max, border_col);

    // SV cursor ring
    let sv_cur = Vec2::new(sv_bb.min.x + s * sv_sz, sv_bb.min.y + (1.0 - v) * sv_sz);
    ctx.draw_lists[dl_idx].add_circle_ex(sv_cur, 5.0, black, 12, 2.0);
    ctx.draw_lists[dl_idx].add_circle_ex(sv_cur, 4.0, white, 12, 1.5);

    // Render 6-band rainbow Hue bar.
    const HUE_STOPS: [u32; 7] = [
        crate::types::im_col32(255, 0, 0, 255),
        crate::types::im_col32(255, 255, 0, 255),
        crate::types::im_col32(0, 255, 0, 255),
        crate::types::im_col32(0, 255, 255, 255),
        crate::types::im_col32(0, 0, 255, 255),
        crate::types::im_col32(255, 0, 255, 255),
        crate::types::im_col32(255, 0, 0, 255),
    ];
    let seg_h = sv_sz / 6.0;
    for i in 0..6 {
        let y0 = hue_bb.min.y + i as f32 * seg_h;
        let y1 = hue_bb.min.y + (i + 1) as f32 * seg_h;
        ctx.draw_lists[dl_idx].add_rect_filled_multi_color(
            Vec2::new(hue_bb.min.x, y0),
            Vec2::new(hue_bb.max.x, y1),
            HUE_STOPS[i],
            HUE_STOPS[i],
            HUE_STOPS[i + 1],
            HUE_STOPS[i + 1],
        );
    }
    ctx.draw_lists[dl_idx].add_rect(hue_bb.min, hue_bb.max, border_col);
    let hue_y = (hue_bb.min.y + h * sv_sz).clamp(hue_bb.min.y + 1.0, hue_bb.max.y - 1.0);
    ctx.draw_lists[dl_idx].add_line(
        Vec2::new(hue_bb.min.x - 1.0, hue_y),
        Vec2::new(hue_bb.max.x + 1.0, hue_y),
        white,
        2.0,
    );

    // Optional Alpha bar with checkerboard behind gradient.
    if alpha {
        let c_a = Color::from_rgba(128, 128, 128, 255).to_u32();
        let c_b = Color::from_rgba(200, 200, 200, 255).to_u32();
        let step = 6.0;
        let mut y = alpha_bb.min.y;
        let mut row = 0usize;
        while y < alpha_bb.max.y {
            let y1 = (y + step).min(alpha_bb.max.y);
            let mut x = alpha_bb.min.x;
            let mut cidx = 0usize;
            while x < alpha_bb.max.x {
                let x1 = (x + step).min(alpha_bb.max.x);
                let ch_col = if (row + cidx) & 1 == 0 { c_a } else { c_b };
                ctx.draw_lists[dl_idx].add_rect_filled(Vec2::new(x, y), Vec2::new(x1, y1), ch_col);
                x += step;
                cidx += 1;
            }
            y += step;
            row += 1;
        }
        let opaque = Color::from_vec4(crate::types::Vec4::new(col[0], col[1], col[2], 1.0)).to_u32();
        let transp = Color::from_vec4(crate::types::Vec4::new(col[0], col[1], col[2], 0.0)).to_u32();
        ctx.draw_lists[dl_idx].add_rect_filled_multi_color(
            alpha_bb.min,
            alpha_bb.max,
            opaque,
            opaque,
            transp,
            transp,
        );
        ctx.draw_lists[dl_idx].add_rect(alpha_bb.min, alpha_bb.max, border_col);
        let alpha_y =
            (alpha_bb.min.y + (1.0 - a) * sv_sz).clamp(alpha_bb.min.y + 1.0, alpha_bb.max.y - 1.0);
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(alpha_bb.min.x - 1.0, alpha_y),
            Vec2::new(alpha_bb.max.x + 1.0, alpha_y),
            white,
            2.0,
        );
    }

    changed
}

// ---------------------------------------------------------------------------
// Tooltips (BeginTooltip / EndTooltip / SetTooltip / BeginItemTooltip)
// ---------------------------------------------------------------------------

/// Begins a floating tooltip window following the mouse cursor (`ImGui::BeginTooltip`).
pub fn begin_tooltip(ctx: &mut Context) -> bool {
    let pos = if ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) {
        ctx.io.mouse_pos + Vec2::new(16.0, 12.0)
    } else {
        ctx.last_item_data.rect.bl() + Vec2::new(0.0, 4.0)
    };
    let flags = crate::types::WindowFlags::TOOLTIP
        | crate::types::WindowFlags::NO_TITLE_BAR
        | crate::types::WindowFlags::NO_RESIZE
        | crate::types::WindowFlags::NO_MOVE
        | crate::types::WindowFlags::NO_COLLAPSE
        | crate::types::WindowFlags::NO_SAVED_SETTINGS
        | crate::types::WindowFlags::ALWAYS_AUTO_RESIZE
        | crate::types::WindowFlags::NO_INPUTS;
    ctx.set_next_window_pos(pos, crate::types::Cond::ALWAYS);
    let open = ctx.begin_ex("##Tooltip_00", None, flags);
    let idx = ctx.current_window_idx;
    ctx.bring_window_to_display_front(idx);
    open
}

/// Ends the current tooltip window (`ImGui::EndTooltip`).
#[inline]
pub fn end_tooltip(ctx: &mut Context) {
    ctx.end();
}

/// Begins a tooltip only if the previously submitted item is hovered.
#[inline]
pub fn begin_item_tooltip(ctx: &mut Context) -> bool {
    if ctx.is_item_hovered(crate::types::HoveredFlags::NONE) {
        begin_tooltip(ctx)
    } else {
        false
    }
}

/// Convenience helper showing a single-line tooltip (`ImGui::SetTooltip`).
pub fn set_tooltip(ctx: &mut Context, tip: &str) {
    if begin_tooltip(ctx) {
        text_unformatted(ctx, tip);
        end_tooltip(ctx);
    }
}

// ---------------------------------------------------------------------------
// Plots (PlotLines / PlotHistogram)
// ---------------------------------------------------------------------------

/// Draws a line sparkline plot (`ImGui::PlotLines`).
/// Pass `f32::MAX` for `scale_min` / `scale_max` to auto-range.
pub fn plot_lines(
    ctx: &mut Context,
    label: &str,
    values: &[f32],
    overlay_text: Option<&str>,
    scale_min: f32,
    scale_max: f32,
    graph_size: Vec2,
) {
    plot_impl(ctx, false, label, values, overlay_text, scale_min, scale_max, graph_size);
}

/// Draws a vertical bar histogram plot (`ImGui::PlotHistogram`).
/// Pass `f32::MAX` for `scale_min` / `scale_max` to auto-range.
pub fn plot_histogram(
    ctx: &mut Context,
    label: &str,
    values: &[f32],
    overlay_text: Option<&str>,
    scale_min: f32,
    scale_max: f32,
    graph_size: Vec2,
) {
    plot_impl(ctx, true, label, values, overlay_text, scale_min, scale_max, graph_size);
}

#[allow(clippy::too_many_arguments)]
fn plot_impl(
    ctx: &mut Context,
    is_histogram: bool,
    label: &str,
    values: &[f32],
    overlay_text: Option<&str>,
    mut scale_min: f32,
    mut scale_max: f32,
    graph_size: Vec2,
) {
    let win = ctx.current_window();
    if win.skip_items {
        return;
    }
    let id = win.get_id_str(label);
    let visible = find_rendered_text_end(label);
    let label_sz = ctx.fonts.calc_text_size(visible);
    let fp = ctx.style.frame_padding;
    let inner_sp = ctx.style.item_inner_spacing;

    let w = if graph_size.x == 0.0 {
        ctx.calc_item_width()
    } else {
        graph_size.x
    };
    let h = if graph_size.y == 0.0 {
        (label_sz.y + fp.y * 2.0).max(40.0)
    } else {
        graph_size.y
    };
    let pos = ctx.current_window().dc.cursor_pos;
    let frame_bb = Rect::from_pos_size(pos, Vec2::new(w, h));
    let total_w = w + if label_sz.x > 0.0 {
        inner_sp.x + label_sz.x
    } else {
        0.0
    };
    let total_bb = Rect::from_pos_size(pos, Vec2::new(total_w, h));
    ctx.item_size(total_bb.size(), fp.y);
    if !ctx.item_add(total_bb, id) {
        return;
    }

    let hovered = ctx.item_hoverable(frame_bb, id, ItemFlags::NONE);
    let inner_bb = Rect::from_coords(
        frame_bb.min.x + fp.x,
        frame_bb.min.y + fp.y,
        (frame_bb.max.x - fp.x).max(frame_bb.min.x + fp.x),
        (frame_bb.max.y - fp.y).max(frame_bb.min.y + fp.y),
    );

    if scale_min == f32::MAX || scale_max == f32::MAX {
        let mut v_min = f32::MAX;
        let mut v_max = f32::MIN;
        for &v in values {
            if v.is_nan() {
                continue;
            }
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
        if v_min > v_max {
            v_min = 0.0;
            v_max = 1.0;
        }
        if scale_min == f32::MAX {
            scale_min = v_min;
        }
        if scale_max == f32::MAX {
            scale_max = v_max;
        }
    }
    let inv_scale = if (scale_max - scale_min).abs() < 1e-6 {
        0.0
    } else {
        1.0 / (scale_max - scale_min)
    };

    let bg_col = ctx.get_color_u32(Col::FrameBg);
    let col_base = ctx.get_color_u32(if is_histogram {
        Col::PlotHistogram
    } else {
        Col::PlotLines
    });
    let col_hovered = ctx.get_color_u32(if is_histogram {
        Col::PlotHistogramHovered
    } else {
        Col::PlotLinesHovered
    });
    let text_col = ctx.get_color_u32(Col::Text);
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        frame_bb.min,
        frame_bb.max,
        bg_col,
        ctx.style.frame_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    let count = values.len();
    let mut hovered_idx: Option<usize> = None;
    if count > 0 && inner_bb.width() > 0.0 && inner_bb.height() > 0.0 {
        if hovered && ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) {
            let t = ((ctx.io.mouse_pos.x - inner_bb.min.x) / inner_bb.width()).clamp(0.0, 0.9999);
            hovered_idx = Some((t * count as f32) as usize);
        }

        let iw = inner_bb.width();
        let ih = inner_bb.height();
        if is_histogram {
            let step = iw / count as f32;
            let bar_w = (step - 1.0).max(1.0);
            for (i, &val) in values.iter().enumerate() {
                let t = ((val - scale_min) * inv_scale).clamp(0.0, 1.0);
                let x0 = inner_bb.min.x + i as f32 * step;
                let y0 = inner_bb.max.y - t * ih;
                let col = if hovered_idx == Some(i) {
                    col_hovered
                } else {
                    col_base
                };
                if inner_bb.max.y > y0 {
                    ctx.draw_lists[dl_idx].add_rect_filled(
                        Vec2::new(x0, y0),
                        Vec2::new(x0 + bar_w, inner_bb.max.y),
                        col,
                    );
                }
            }
        } else if count >= 2 {
            let denom = (count - 1) as f32;
            let mut prev = Vec2::ZERO;
            for (i, &val) in values.iter().enumerate() {
                let t = ((val - scale_min) * inv_scale).clamp(0.0, 1.0);
                let p = Vec2::new(
                    inner_bb.min.x + (i as f32 / denom) * iw,
                    inner_bb.max.y - t * ih,
                );
                if i > 0 {
                    let col = if hovered_idx == Some(i) || hovered_idx == Some(i - 1) {
                        col_hovered
                    } else {
                        col_base
                    };
                    ctx.draw_lists[dl_idx].add_line(prev, p, col, 1.5);
                }
                prev = p;
            }
        }
    }

    if let Some(overlay) = overlay_text {
        let ov_sz = ctx.fonts.calc_text_size(overlay);
        let ov_pos = Vec2::new(
            frame_bb.center().x - ov_sz.x * 0.5,
            frame_bb.min.y + fp.y,
        )
        .floor();
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, ov_pos, text_col, overlay);
    }

    if !visible.is_empty() {
        let lbl_pos = Vec2::new(frame_bb.max.x + inner_sp.x, frame_bb.min.y + fp.y);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, lbl_pos, text_col, visible);
    }

    if let Some(idx) = hovered_idx {
        let mut tip = StackFmt::<48>::new();
        let _ = write!(&mut tip, "[{idx}]: {:.3}", values[idx]);
        set_tooltip(ctx, tip.as_str());
    }
}

// ---------------------------------------------------------------------------
// Multi-component Slider / Drag helpers (DragFloat2/3, SliderFloat2/3)
// ---------------------------------------------------------------------------

pub fn drag_float2(
    ctx: &mut Context,
    label: &str,
    v: &mut [f32; 2],
    v_speed: f32,
    v_min: f32,
    v_max: f32,
) -> bool {
    drag_float_n(ctx, label, v.as_mut_slice(), v_speed, v_min, v_max)
}

pub fn drag_float3(
    ctx: &mut Context,
    label: &str,
    v: &mut [f32; 3],
    v_speed: f32,
    v_min: f32,
    v_max: f32,
) -> bool {
    drag_float_n(ctx, label, v.as_mut_slice(), v_speed, v_min, v_max)
}

fn drag_float_n(
    ctx: &mut Context,
    label: &str,
    v: &mut [f32],
    v_speed: f32,
    v_min: f32,
    v_max: f32,
) -> bool {
    let count = v.len();
    let total_w = ctx.calc_item_width();
    let inner_sp = ctx.style.item_inner_spacing.x;
    let comp_w = ((total_w - inner_sp * (count - 1) as f32) / count as f32)
        .floor()
        .max(18.0);
    let mut changed = false;
    ctx.begin_group();
    ctx.push_id_str(label);
    for (i, val) in v.iter_mut().enumerate() {
        if i > 0 {
            ctx.same_line_ex(0.0, inner_sp);
        }
        ctx.push_id_int(i as i32);
        ctx.set_next_item_width(comp_w);
        if drag_float(ctx, "##c", val, v_speed, v_min, v_max) {
            changed = true;
        }
        ctx.pop_id();
    }
    let visible = find_rendered_text_end(label);
    if !visible.is_empty() {
        ctx.same_line_ex(0.0, inner_sp);
        align_text_to_frame_padding(ctx);
        text_unformatted(ctx, visible);
    }
    ctx.pop_id();
    ctx.end_group();
    changed
}

pub fn slider_float2(
    ctx: &mut Context,
    label: &str,
    v: &mut [f32; 2],
    v_min: f32,
    v_max: f32,
) -> bool {
    slider_float_n(ctx, label, v.as_mut_slice(), v_min, v_max)
}

pub fn slider_float3(
    ctx: &mut Context,
    label: &str,
    v: &mut [f32; 3],
    v_min: f32,
    v_max: f32,
) -> bool {
    slider_float_n(ctx, label, v.as_mut_slice(), v_min, v_max)
}

fn slider_float_n(
    ctx: &mut Context,
    label: &str,
    v: &mut [f32],
    v_min: f32,
    v_max: f32,
) -> bool {
    let count = v.len();
    let total_w = ctx.calc_item_width();
    let inner_sp = ctx.style.item_inner_spacing.x;
    let comp_w = ((total_w - inner_sp * (count - 1) as f32) / count as f32)
        .floor()
        .max(18.0);
    let mut changed = false;
    ctx.begin_group();
    ctx.push_id_str(label);
    for (i, val) in v.iter_mut().enumerate() {
        if i > 0 {
            ctx.same_line_ex(0.0, inner_sp);
        }
        ctx.push_id_int(i as i32);
        ctx.set_next_item_width(comp_w);
        if slider_float(ctx, "##c", val, v_min, v_max) {
            changed = true;
        }
        ctx.pop_id();
    }
    let visible = find_rendered_text_end(label);
    if !visible.is_empty() {
        ctx.same_line_ex(0.0, inner_sp);
        align_text_to_frame_padding(ctx);
        text_unformatted(ctx, visible);
    }
    ctx.pop_id();
    ctx.end_group();
    changed
}

// ---------------------------------------------------------------------------
// InputInt / InputFloat (+/- steppers), BulletText & TextWrapped
// ---------------------------------------------------------------------------

/// Integer input with `-` and `+` step buttons (`ImGui::InputInt`).
pub fn input_int(ctx: &mut Context, label: &str, v: &mut i32, step: i32) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let h = ctx.get_frame_height();
    let inner_sp = ctx.style.item_inner_spacing.x;
    let total_w = ctx.calc_item_width();
    let buttons_w = if step > 0 { (h + inner_sp) * 2.0 } else { 0.0 };
    let drag_w = (total_w - buttons_w).max(24.0);
    let mut changed = false;

    ctx.begin_group();
    ctx.push_id_str(label);
    ctx.set_next_item_width(drag_w);
    if drag_int(ctx, "##v", v, 0.25, 0, 0) {
        changed = true;
    }
    if step > 0 {
        ctx.same_line_ex(0.0, inner_sp);
        if button_ex(ctx, "-", Vec2::splat(h)) {
            *v = v.saturating_sub(step);
            changed = true;
        }
        ctx.same_line_ex(0.0, inner_sp);
        if button_ex(ctx, "+", Vec2::splat(h)) {
            *v = v.saturating_add(step);
            changed = true;
        }
    }
    let visible = find_rendered_text_end(label);
    if !visible.is_empty() {
        ctx.same_line_ex(0.0, inner_sp);
        align_text_to_frame_padding(ctx);
        text_unformatted(ctx, visible);
    }
    ctx.pop_id();
    ctx.end_group();
    changed
}

/// Float input with `-` and `+` step buttons (`ImGui::InputFloat`).
pub fn input_float(ctx: &mut Context, label: &str, v: &mut f32, step: f32) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let h = ctx.get_frame_height();
    let inner_sp = ctx.style.item_inner_spacing.x;
    let total_w = ctx.calc_item_width();
    let buttons_w = if step > 0.0 { (h + inner_sp) * 2.0 } else { 0.0 };
    let drag_w = (total_w - buttons_w).max(24.0);
    let mut changed = false;

    ctx.begin_group();
    ctx.push_id_str(label);
    ctx.set_next_item_width(drag_w);
    if drag_float(ctx, "##v", v, 0.05, 0.0, 0.0) {
        changed = true;
    }
    if step > 0.0 {
        ctx.same_line_ex(0.0, inner_sp);
        if button_ex(ctx, "-", Vec2::splat(h)) {
            *v -= step;
            changed = true;
        }
        ctx.same_line_ex(0.0, inner_sp);
        if button_ex(ctx, "+", Vec2::splat(h)) {
            *v += step;
            changed = true;
        }
    }
    let visible = find_rendered_text_end(label);
    if !visible.is_empty() {
        ctx.same_line_ex(0.0, inner_sp);
        align_text_to_frame_padding(ctx);
        text_unformatted(ctx, visible);
    }
    ctx.pop_id();
    ctx.end_group();
    changed
}

/// Renders a small bullet dot followed by text (`ImGui::BulletText`).
pub fn bullet_text(ctx: &mut Context, label: &str) {
    let win = ctx.current_window();
    if win.skip_items {
        return;
    }
    let pos = win.dc.cursor_pos;
    let font_sz = ctx.fonts.font_size;
    let r = (font_sz * 0.16).max(2.0);
    let dl_idx = win.draw_list_idx;
    let col = ctx.get_color_u32(Col::Text);
    let label_sz = ctx.fonts.calc_text_size(label);
    let bullet_w = font_sz * 0.9;
    let total_sz = Vec2::new(bullet_w + label_sz.x, label_sz.y);
    let bb = Rect::from_pos_size(pos, total_sz);
    ctx.item_size(total_sz, 0.0);
    if !ctx.item_add(bb, Id::INVALID) {
        return;
    }
    ctx.draw_lists[dl_idx].add_circle_filled(
        Vec2::new(pos.x + r + 2.0, pos.y + font_sz * 0.52),
        r,
        col,
    );
    ctx.draw_lists[dl_idx].add_text_with_atlas(
        &ctx.fonts,
        Vec2::new(pos.x + bullet_w, pos.y),
        col,
        label,
    );
}

/// Renders word-wrapped text fitting the current window content width without
/// allocating (`ImGui::TextWrapped`).
pub fn text_wrapped(ctx: &mut Context, label: &str) {
    let win = ctx.current_window();
    if win.skip_items || label.is_empty() {
        return;
    }
    let max_w = ctx.get_content_region_avail().x.max(ctx.fonts.fallback_advance_x);
    let mut start = 0usize;
    let len = label.len();
    while start < len {
        let rest = &label[start..];
        let mut line_end = rest.len();
        let mut last_space = None;
        let mut width = 0.0_f32;
        for (byte_idx, ch) in rest.char_indices() {
            if ch == '\n' {
                line_end = byte_idx;
                break;
            }
            let adv = ctx
                .fonts
                .glyph(ch)
                .map_or(ctx.fonts.fallback_advance_x, |g| g.advance_x);
            if width + adv > max_w && byte_idx > 0 {
                line_end = last_space.unwrap_or(byte_idx);
                break;
            }
            width += adv;
            if ch == ' ' {
                last_space = Some(byte_idx);
            }
        }
        let line = &rest[..line_end];
        text_unformatted(ctx, line);
        start += line_end;
        // Skip newline or wrapped space separating lines.
        if start < len && matches!(label.as_bytes()[start], b'\n' | b' ') {
            start += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// ListBox (BeginListBox / EndListBox)
// ---------------------------------------------------------------------------

fn hit_test_text_byte_index(
    atlas: &crate::draw::FontAtlas,
    text: &str,
    rel_x: f32,
    is_password: bool,
) -> usize {
    if rel_x <= 0.0 || text.is_empty() {
        return 0;
    }
    let star_adv = if is_password {
        atlas
            .glyph('*')
            .map_or(atlas.fallback_advance_x, |g| g.advance_x)
    } else {
        0.0
    };
    let mut x = 0.0_f32;
    for (byte_idx, ch) in text.char_indices() {
        let adv = if is_password {
            star_adv
        } else {
            atlas
                .glyph(ch)
                .map_or(atlas.fallback_advance_x, |g| g.advance_x)
        };
        if rel_x < x + adv * 0.5 {
            return byte_idx;
        }
        x += adv;
    }
    text.len()
}

fn hit_test_multiline_byte_index(
    atlas: &crate::draw::FontAtlas,
    text: &str,
    rel_x: f32,
    rel_y: f32,
) -> usize {
    if text.is_empty() {
        return 0;
    }
    let target_line = if rel_y <= 0.0 {
        0usize
    } else {
        (rel_y / atlas.font_size.max(1.0)).floor() as usize
    };
    let mut line_start = 0usize;
    let mut line_idx = 0usize;
    loop {
        let line_end = text[line_start..]
            .find('\n')
            .map_or(text.len(), |p| line_start + p);
        if line_idx == target_line || line_end >= text.len() {
            let line = &text[line_start..line_end];
            return line_start + hit_test_text_byte_index(atlas, line, rel_x, false);
        }
        line_start = line_end + 1;
        line_idx += 1;
    }
}

fn try_keyboard_activate_input(ctx: &mut Context, id: Id, buf_len: usize) -> bool {
    if !ctx.is_disabled()
        && !ctx.io.want_text_input
        && ctx.nav_cursor_visible
        && ctx.nav_id == id
        && ctx.current_window_idx == ctx.nav_window_idx
        && (ctx.io.is_key_pressed(Key::Enter, false)
            || ctx.io.is_key_pressed(Key::KeyPadEnter, false))
    {
        ctx.set_active_id(id, ctx.current_window_idx);
        ctx.active_id_source = ActiveIdSource::Keyboard;
        ctx.input_text_id = id;
        ctx.input_text_select_start = 0;
        ctx.input_text_cursor = buf_len;
        ctx.input_text_scroll_x = 0.0;
        true
    } else {
        false
    }
}

/// Inserts the characters typed this frame at the caret, replacing any selection.
fn insert_typed_chars(
    ctx: &mut Context,
    buf: &mut String,
    cursor: &mut usize,
    select_start: &mut usize,
    max_len: usize,
    flags: InputTextFlags,
) -> bool {
    // Ctrl+letter is a shortcut, but Ctrl+Alt is AltGr and types characters.
    if ctx.io.key_ctrl && !ctx.io.key_alt {
        return false;
    }
    let mut changed = false;
    for &ch in &ctx.io.input_queue_characters {
        let Some(filtered) = filter_input_char(ch, flags) else {
            continue;
        };
        changed |= delete_selection(buf, cursor, select_start);
        let need = filtered.len_utf8();
        if max_len == 0 || buf.len() + need <= max_len {
            buf.insert(*cursor, filtered);
            *cursor += need;
            *select_start = *cursor;
            changed = true;
        }
    }
    ctx.io.clear_input_characters();
    changed
}

/// Width of `text` as drawn by a single-line input (masked when `is_password`).
fn input_text_width(atlas: &crate::draw::FontAtlas, text: &str, is_password: bool) -> f32 {
    if is_password {
        atlas.calc_text_size("*").x * text.chars().count() as f32
    } else {
        atlas.calc_text_size(text).x
    }
}

fn clamp_char_boundary(s: &str, mut pos: usize) -> usize {
    if pos > s.len() {
        pos = s.len();
    }
    while pos > 0 && !s.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

fn selection_range(buf: &str, cursor: usize, anchor: usize) -> Option<(usize, usize)> {
    let a = clamp_char_boundary(buf, cursor);
    let b = clamp_char_boundary(buf, anchor);
    if a == b {
        None
    } else if a < b {
        Some((a, b))
    } else {
        Some((b, a))
    }
}

fn delete_selection(buf: &mut String, cursor: &mut usize, anchor: &mut usize) -> bool {
    if let Some((lo, hi)) = selection_range(buf, *cursor, *anchor) {
        buf.drain(lo..hi);
        *cursor = lo;
        *anchor = lo;
        true
    } else {
        false
    }
}

/// Handles `Ctrl+C`, `Ctrl+X`, and `Ctrl+V` using `Context`'s reusable
/// clipboard buffer without allocating after warmup.
fn handle_input_text_clipboard(
    ctx: &mut Context,
    buf: &mut String,
    cursor: &mut usize,
    select_start: &mut usize,
    max_len: usize,
    flags: InputTextFlags,
    multiline: bool,
) -> bool {
    if !ctx.io.key_ctrl || ctx.io.key_alt {
        return false;
    }
    let is_password = flags.contains(InputTextFlags::PASSWORD);
    let is_readonly = flags.contains(InputTextFlags::READ_ONLY);

    if ctx.io.is_key_pressed(Key::C, false) && !is_password {
        if let Some((lo, hi)) = selection_range(buf, *cursor, *select_start) {
            ctx.set_clipboard_text(&buf[lo..hi]);
        } else {
            ctx.set_clipboard_text(buf.as_str());
        }
        return false;
    }
    if ctx.io.is_key_pressed(Key::X, false) && !is_password && !is_readonly {
        if let Some((lo, hi)) = selection_range(buf, *cursor, *select_start) {
            ctx.set_clipboard_text(&buf[lo..hi]);
            buf.drain(lo..hi);
            *cursor = lo;
            *select_start = lo;
            return true;
        }
        ctx.set_clipboard_text(buf.as_str());
        if !buf.is_empty() {
            buf.clear();
            *cursor = 0;
            *select_start = 0;
            return true;
        }
        return false;
    }
    if ctx.io.is_key_pressed(Key::V, false) && !is_readonly {
        let mut changed = delete_selection(buf, cursor, select_start);
        let clip = core::mem::take(&mut ctx.clipboard_text);
        for ch in clip.chars() {
            if ch == '\r' {
                continue;
            }
            if ch == '\n' {
                if multiline && (max_len == 0 || buf.len() < max_len) {
                    buf.insert(*cursor, '\n');
                    *cursor += 1;
                    *select_start = *cursor;
                    changed = true;
                }
                continue;
            }
            if let Some(filtered) = filter_input_char(ch, flags) {
                let need = filtered.len_utf8();
                if max_len == 0 || buf.len() + need <= max_len {
                    buf.insert(*cursor, filtered);
                    *cursor += need;
                    *select_start = *cursor;
                    changed = true;
                }
            }
        }
        ctx.clipboard_text = clip;
        return changed;
    }
    false
}

/// Begins a framed scrollable list box (`ImGui::BeginListBox`).
///
/// When it returns `true`, submit items (typically [`selectable`]) and call
/// [`end_list_box`].
pub fn begin_list_box(ctx: &mut Context, label: &str, size_arg: Vec2) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let fp = ctx.style.frame_padding;
    let w = if size_arg.x == 0.0 {
        ctx.calc_item_width()
    } else {
        size_arg.x
    };
    let h = if size_arg.y == 0.0 {
        ctx.fonts.font_size * 7.25 + fp.y * 2.0
    } else {
        size_arg.y
    };
    let visible = find_rendered_text_end(label);
    let inner_sp = ctx.style.item_inner_spacing;
    if !visible.is_empty() {
        let label_sz = ctx.fonts.calc_text_size(visible);
        let (pos, dl_idx) = {
            let win = ctx.current_window();
            (win.dc.cursor_pos, win.draw_list_idx)
        };
        let text_col = ctx.get_color_u32(Col::Text);
        let lbl_pos = Vec2::new(pos.x + w + inner_sp.x, pos.y + fp.y);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, lbl_pos, text_col, visible);
        let win = ctx.current_window_mut();
        let new_max_x = lbl_pos.x + label_sz.x;
        if new_max_x > win.dc.cursor_max_pos.x {
            win.dc.cursor_max_pos.x = new_max_x;
        }
    }
    ctx.begin_group();
    let frame_bg = ctx.style.color(Col::FrameBg);
    ctx.push_style_color(Col::WindowBg, frame_bg);
    let opened = ctx.begin_child_ex(
        label,
        Vec2::new(w, h),
        true,
        crate::types::WindowFlags::NONE,
    );
    if !opened {
        ctx.end_child();
        ctx.pop_style_color(1);
        ctx.end_group();
        return false;
    }
    true
}

/// Ends a [`begin_list_box`] scope (`ImGui::EndListBox`).
pub fn end_list_box(ctx: &mut Context) {
    ctx.end_child();
    ctx.pop_style_color(1);
    ctx.end_group();
}

// ---------------------------------------------------------------------------
// InputTextMultiline
// ---------------------------------------------------------------------------

/// Multi-line UTF-8 text editor (`ImGui::InputTextMultiline`).
pub fn input_text_multiline(
    ctx: &mut Context,
    label: &str,
    buf: &mut String,
    size_arg: Vec2,
    max_len: usize,
    flags: InputTextFlags,
) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let visible = find_rendered_text_end(label);
    let label_sz = ctx.fonts.calc_text_size(visible);
    let fp = ctx.style.frame_padding;
    let inner_sp = ctx.style.item_inner_spacing;
    let line_h = ctx.fonts.font_size;

    let w = if size_arg.x == 0.0 {
        ctx.calc_item_width()
    } else if size_arg.x < 0.0 {
        (ctx.get_content_region_avail().x + size_arg.x).max(1.0)
    } else {
        size_arg.x
    };
    let h = if size_arg.y == 0.0 {
        line_h * 6.0 + fp.y * 2.0
    } else {
        size_arg.y.max(line_h + fp.y * 2.0)
    };

    let pos = ctx.current_window().dc.cursor_pos;
    let frame_bb = Rect::from_pos_size(pos, Vec2::new(w, h));
    let total_w = w + if label_sz.x > 0.0 {
        inner_sp.x + label_sz.x
    } else {
        0.0
    };
    let total_bb = Rect::from_pos_size(pos, Vec2::new(total_w, h));
    ctx.item_size(total_bb.size(), fp.y);
    if !ctx.item_add(total_bb, id) {
        return false;
    }

    let hovered = ctx.item_hoverable(frame_bb, id, ItemFlags::NONE);
    if hovered {
        ctx.mouse_cursor = MouseCursor::TextInput;
    }

    let inner_min_hit = frame_bb.min + fp;
    if hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
        ctx.set_active_id(id, ctx.current_window_idx);
        ctx.active_id_source = ActiveIdSource::Keyboard;
        ctx.input_text_id = id;
        if ctx.io.mouse_double_clicked[MouseButton::Left.index()] {
            ctx.input_text_select_start = 0;
            ctx.input_text_cursor = buf.len();
        } else {
            let hit = hit_test_multiline_byte_index(
                &ctx.fonts,
                buf,
                ctx.io.mouse_pos.x - inner_min_hit.x,
                ctx.io.mouse_pos.y - inner_min_hit.y,
            );
            ctx.input_text_cursor = hit;
            if !ctx.io.key_shift {
                ctx.input_text_select_start = hit;
            }
        }
    } else if ctx.active_id == id
        && ctx.io.mouse_clicked[MouseButton::Left.index()]
        && !hovered
    {
        ctx.clear_active_id();
        ctx.input_text_id = Id::INVALID;
    } else if ctx.active_id == id
        && ctx.io.mouse_down[MouseButton::Left.index()]
        && !ctx.io.mouse_double_clicked[MouseButton::Left.index()]
        && (ctx.io.mouse_delta.x != 0.0 || ctx.io.mouse_delta.y != 0.0)
    {
        ctx.input_text_cursor = hit_test_multiline_byte_index(
            &ctx.fonts,
            buf,
            ctx.io.mouse_pos.x - inner_min_hit.x,
            ctx.io.mouse_pos.y - inner_min_hit.y,
        );
    }

    let mut value_changed = false;
    let mut active = ctx.active_id == id;
    let mut just_kbd_activated = false;
    if !active && try_keyboard_activate_input(ctx, id, buf.len()) {
        active = true;
        just_kbd_activated = true;
    }
    if active {
        ctx.keep_alive_id(id);
        ctx.io.want_text_input = true;
        ctx.io.want_capture_keyboard = true;

        let mut cursor = clamp_char_boundary(buf, ctx.input_text_cursor);
        let mut select_start = clamp_char_boundary(buf, ctx.input_text_select_start);
        let shift = ctx.io.key_shift;

        if ctx.io.is_key_pressed(Key::Escape, false) {
            ctx.clear_active_id();
            ctx.input_text_id = Id::INVALID;
        } else {
            if ctx.io.key_ctrl && !ctx.io.key_alt && ctx.io.is_key_pressed(Key::A, false) {
                select_start = 0;
                cursor = buf.len();
            }
            // Ctrl+arrows / Ctrl+Backspace / Ctrl+Delete act on whole words.
            let word_keys = is_word_move_shortcut(&ctx.io);
            if word_keys
                && handle_input_text_word_keys(
                    &ctx.io,
                    buf,
                    &mut cursor,
                    &mut select_start,
                    flags,
                )
                .text_changed
            {
                value_changed = true;
            }
            if !word_keys && ctx.io.is_key_pressed(Key::LeftArrow, true) {
                if !shift && let Some((lo, _)) = selection_range(buf, cursor, select_start) {
                    cursor = lo;
                } else {
                    cursor = prev_char_boundary(buf, cursor);
                }
                if !shift {
                    select_start = cursor;
                }
            }
            if !word_keys && ctx.io.is_key_pressed(Key::RightArrow, true) {
                if !shift && let Some((_, hi)) = selection_range(buf, cursor, select_start) {
                    cursor = hi;
                } else {
                    cursor = next_char_boundary(buf, cursor);
                }
                if !shift {
                    select_start = cursor;
                }
            }
            if ctx.io.is_key_pressed(Key::Home, false) {
                cursor = buf[..cursor].rfind('\n').map_or(0, |p| p + 1);
                if !shift {
                    select_start = cursor;
                }
            }
            if ctx.io.is_key_pressed(Key::End, false) {
                cursor = buf[cursor..].find('\n').map_or(buf.len(), |p| cursor + p);
                if !shift {
                    select_start = cursor;
                }
            }
            if ctx.io.is_key_pressed(Key::UpArrow, true) {
                let line_start = buf[..cursor].rfind('\n').map_or(0, |p| p + 1);
                if line_start > 0 {
                    let col = buf[line_start..cursor].chars().count();
                    let prev_end = line_start - 1;
                    let prev_start = buf[..prev_end].rfind('\n').map_or(0, |p| p + 1);
                    cursor = buf[prev_start..prev_end]
                        .char_indices()
                        .nth(col)
                        .map_or(prev_end, |(off, _)| prev_start + off);
                }
                if !shift {
                    select_start = cursor;
                }
            }
            if ctx.io.is_key_pressed(Key::DownArrow, true)
                && let Some(nl_rel) = buf[cursor..].find('\n')
            {
                let line_start = buf[..cursor].rfind('\n').map_or(0, |p| p + 1);
                let col = buf[line_start..cursor].chars().count();
                let next_start = cursor + nl_rel + 1;
                let next_end = buf[next_start..]
                    .find('\n')
                    .map_or(buf.len(), |p| next_start + p);
                cursor = buf[next_start..next_end]
                    .char_indices()
                    .nth(col)
                    .map_or(next_end, |(off, _)| next_start + off);
                if !shift {
                    select_start = cursor;
                }
            }

            if handle_input_text_clipboard(
                ctx,
                buf,
                &mut cursor,
                &mut select_start,
                max_len,
                flags,
                true,
            ) {
                value_changed = true;
            }

            if !flags.contains(InputTextFlags::READ_ONLY) {
                if !just_kbd_activated
                    && (ctx.io.is_key_pressed(Key::Enter, true)
                        || ctx.io.is_key_pressed(Key::KeyPadEnter, true))
                    && (max_len == 0 || buf.len() < max_len)
                {
                    let _ = delete_selection(buf, &mut cursor, &mut select_start);
                    buf.insert(cursor, '\n');
                    cursor += 1;
                    select_start = cursor;
                    value_changed = true;
                }
                if !word_keys && ctx.io.is_key_pressed(Key::Backspace, true) {
                    if delete_selection(buf, &mut cursor, &mut select_start) {
                        value_changed = true;
                    } else if cursor > 0 {
                        let prev = prev_char_boundary(buf, cursor);
                        buf.drain(prev..cursor);
                        cursor = prev;
                        select_start = cursor;
                        value_changed = true;
                    }
                }
                if !word_keys && ctx.io.is_key_pressed(Key::Delete, true) {
                    if delete_selection(buf, &mut cursor, &mut select_start) {
                        value_changed = true;
                    } else if cursor < buf.len() {
                        let next = next_char_boundary(buf, cursor);
                        buf.drain(cursor..next);
                        value_changed = true;
                    }
                }

                if insert_typed_chars(
                    ctx,
                    buf,
                    &mut cursor,
                    &mut select_start,
                    max_len,
                    flags,
                ) {
                    value_changed = true;
                }
            }
        }

        ctx.input_text_cursor = cursor;
        ctx.input_text_select_start = select_start;
        if value_changed {
            ctx.mark_item_edited(id);
        }
    }

    let bg_col = ctx.get_color_u32(if active {
        Col::FrameBgActive
    } else if hovered {
        Col::FrameBgHovered
    } else {
        Col::FrameBg
    });
    let text_col = ctx.get_color_u32(Col::Text);
    let cursor_col = ctx.get_color_u32(Col::InputTextCursor);
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        frame_bb.min,
        frame_bb.max,
        bg_col,
        ctx.style.frame_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    let inner_min = frame_bb.min + fp;
    ctx.draw_lists[dl_idx].push_clip_rect(frame_bb.min, frame_bb.max, true);
    if active
        && let Some((lo, hi)) =
            selection_range(buf, ctx.input_text_cursor, ctx.input_text_select_start)
    {
        let sel_bg_col = ctx.get_color_u32(Col::TextSelectedBg);
        let mut line_start = 0usize;
        let mut line_idx = 0usize;
        while line_start <= buf.len() {
            let line_end = buf[line_start..]
                .find('\n')
                .map_or(buf.len(), |p| line_start + p);
            let seg_lo = lo.max(line_start);
            let seg_hi = hi.min(line_end);
            if seg_lo < seg_hi {
                let x0 = inner_min.x + ctx.fonts.calc_text_size(&buf[line_start..seg_lo]).x;
                let x1 = inner_min.x + ctx.fonts.calc_text_size(&buf[line_start..seg_hi]).x;
                let y0 = inner_min.y + line_idx as f32 * line_h;
                ctx.draw_lists[dl_idx].add_rect_filled(
                    Vec2::new(x0, y0),
                    Vec2::new(x1, y0 + line_h),
                    sel_bg_col,
                );
            }
            if line_end >= buf.len() {
                break;
            }
            line_start = line_end + 1;
            line_idx += 1;
        }
    }
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, inner_min, text_col, buf);
    if active && ((ctx.time * 2.0) as i64 % 2 == 0) {
        let cur = ctx.input_text_cursor.min(buf.len());
        let safe_cur = if buf.is_char_boundary(cur) { cur } else { buf.len() };
        let before = &buf[..safe_cur];
        let line_idx = before.bytes().filter(|&b| b == b'\n').count();
        let line_start = before.rfind('\n').map_or(0, |p| p + 1);
        let cx = inner_min.x + ctx.fonts.calc_text_size(&before[line_start..]).x;
        let cy = inner_min.y + line_idx as f32 * line_h;
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(cx, cy),
            Vec2::new(cx, cy + line_h),
            cursor_col,
            1.0,
        );
    }
    ctx.draw_lists[dl_idx].pop_clip_rect();

    if !visible.is_empty() {
        let lbl_pos = Vec2::new(frame_bb.max.x + inner_sp.x, frame_bb.min.y + fp.y);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, lbl_pos, text_col, visible);
    }

    value_changed
}

/// Square button with a centered directional triangle (`ImGui::ArrowButton`).
pub fn arrow_button(ctx: &mut Context, str_id: &str, dir: Direction) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(str_id);
    let sz = ctx.get_frame_height();
    let pos = win.dc.cursor_pos;
    let bb = Rect::from_pos_size(pos, Vec2::splat(sz));
    ctx.item_size(bb.size(), ctx.style.frame_padding.y);
    if !ctx.item_add(bb, id) {
        return false;
    }
    let (pressed, hovered, held) = button_behavior(ctx, bb, id, ButtonFlags::NONE);
    let bg_col = ctx.get_color_u32(if held && hovered {
        Col::ButtonActive
    } else if hovered {
        Col::ButtonHovered
    } else {
        Col::Button
    });
    let text_col = ctx.get_color_u32(Col::Text);
    let dl_idx = ctx.current_window().draw_list_idx;
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        bb.min,
        bb.max,
        bg_col,
        ctx.style.frame_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    let c = bb.center();
    let r = (ctx.fonts.font_size * 0.30).max(3.0);
    match dir {
        Direction::Left => ctx.draw_lists[dl_idx].add_triangle_filled(
            Vec2::new(c.x - r, c.y),
            Vec2::new(c.x + r * 0.7, c.y - r),
            Vec2::new(c.x + r * 0.7, c.y + r),
            text_col,
        ),
        Direction::Right => ctx.draw_lists[dl_idx].add_triangle_filled(
            Vec2::new(c.x + r, c.y),
            Vec2::new(c.x - r * 0.7, c.y + r),
            Vec2::new(c.x - r * 0.7, c.y - r),
            text_col,
        ),
        Direction::Up => ctx.draw_lists[dl_idx].add_triangle_filled(
            Vec2::new(c.x, c.y - r),
            Vec2::new(c.x + r, c.y + r * 0.7),
            Vec2::new(c.x - r, c.y + r * 0.7),
            text_col,
        ),
        Direction::Down => ctx.draw_lists[dl_idx].add_triangle_filled(
            Vec2::new(c.x, c.y + r),
            Vec2::new(c.x - r, c.y - r * 0.7),
            Vec2::new(c.x + r, c.y - r * 0.7),
            text_col,
        ),
        Direction::None => {}
    }
    pressed
}

/// Bitmask checkbox toggling `flags_value` inside `flags` (`ImGui::CheckboxFlags`).
pub fn checkbox_flags(ctx: &mut Context, label: &str, flags: &mut u32, flags_value: u32) -> bool {
    let mut v = (*flags & flags_value) == flags_value && flags_value != 0;
    let pressed = checkbox(ctx, label, &mut v);
    if pressed {
        if v {
            *flags |= flags_value;
        } else {
            *flags &= !flags_value;
        }
    }
    pressed
}

// ---------------------------------------------------------------------------
// Internal sizing helper
// ---------------------------------------------------------------------------

fn calc_item_size(ctx: &Context, size_arg: Vec2, default_w: f32, default_h: f32) -> Vec2 {
    let avail = ctx.get_content_region_avail();
    let w = if size_arg.x == 0.0 {
        default_w
    } else if size_arg.x < 0.0 {
        (avail.x + size_arg.x).max(1.0)
    } else {
        size_arg.x
    };
    let h = if size_arg.y == 0.0 {
        default_h
    } else if size_arg.y < 0.0 {
        (avail.y + size_arg.y).max(1.0)
    } else {
        size_arg.y
    };
    Vec2::new(w, h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;

    #[test]
    fn button_click_and_release_fires_pressed_once() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        // Frame 1: draw button so window rect is established.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.begin("W");
        assert!(!button_ex(&mut ctx, "OK", Vec2::new(100.0, 30.0)));
        let btn_center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        // Frame 2: mouse down on button -> held, not yet pressed (PRESSED_ON_CLICK_RELEASE).
        ctx.add_mouse_pos_event(btn_center.x, btn_center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        assert!(!button_ex(&mut ctx, "OK", Vec2::new(100.0, 30.0)));
        assert!(ctx.is_item_active());
        ctx.end();
        ctx.render();

        // Frame 3: mouse up on button -> pressed == true!
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("W");
        assert!(button_ex(&mut ctx, "OK", Vec2::new(100.0, 30.0)));
        ctx.end();
        ctx.render();
    }

    #[test]
    fn checkbox_toggles_on_click() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let mut checked = false;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.begin("W");
        checkbox(&mut ctx, "Enable", &mut checked);
        let center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        ctx.add_mouse_pos_event(center.x, center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        checkbox(&mut ctx, "Enable", &mut checked);
        ctx.end();
        ctx.render();

        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("W");
        assert!(checkbox(&mut ctx, "Enable", &mut checked));
        ctx.end();
        ctx.render();
        assert!(checked);
    }

    #[test]
    fn input_text_inserts_and_backspaces_utf8() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let mut buf = String::new();

        // Frame 1: layout
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 200.0), Cond::ALWAYS);
        ctx.begin("W");
        input_text(&mut ctx, "Name", &mut buf, 64);
        let center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        // Frame 2: click to focus & type UTF-8 chars
        ctx.add_mouse_pos_event(center.x, center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_input_character('ł');
        ctx.add_input_character('a');
        ctx.new_frame();
        ctx.begin("W");
        assert!(input_text(&mut ctx, "Name", &mut buf, 64));
        ctx.end();
        ctx.render();
        assert_eq!(buf, "ła");

        // Frame 3: backspace removes 'a', keeping 'ł' intact
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.add_key_event(Key::Backspace, true);
        ctx.new_frame();
        ctx.begin("W");
        assert!(input_text(&mut ctx, "Name", &mut buf, 64));
        ctx.end();
        ctx.render();
        assert_eq!(buf, "ł");
    }

    #[test]
    fn child_window_popup_and_combo_lifecycle() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        // Frame 1: child window advances parent cursor; combo starts closed.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), Cond::ALWAYS);
        ctx.begin("Host");
        let y_before = ctx.get_cursor_screen_pos().y;
        assert!(ctx.begin_child_ex("Child", Vec2::new(200.0, 80.0), true, crate::types::WindowFlags::NONE));
        text(&mut ctx, "Inside child");
        ctx.end_child();
        let y_after = ctx.get_cursor_screen_pos().y;
        assert!(y_after >= y_before + 80.0);

        assert!(!begin_combo(&mut ctx, "Combo", "Alpha"));
        let combo_center = ctx.last_item_data.rect.center();

        ctx.open_popup("CtxMenu");
        assert!(ctx.begin_popup("CtxMenu"));
        text(&mut ctx, "Popup Item");
        ctx.end_popup();
        ctx.end();
        ctx.render();

        // Frame 2: pressing Escape closes the open popup.
        ctx.add_key_event(Key::Escape, true);
        ctx.new_frame();
        ctx.begin("Host");
        assert!(!ctx.begin_popup("CtxMenu"));
        ctx.end();
        ctx.render();

        // Frame 3: keep same layout and click Combo to open its dropdown popup.
        ctx.add_key_event(Key::Escape, false);
        ctx.add_mouse_pos_event(combo_center.x, combo_center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("Host");
        assert!(ctx.begin_child_ex("Child", Vec2::new(200.0, 80.0), true, crate::types::WindowFlags::NONE));
        text(&mut ctx, "Inside child");
        ctx.end_child();
        let opened = begin_combo(&mut ctx, "Combo", "Alpha");
        assert!(opened);
        if opened {
            selectable(&mut ctx, "Alpha", true);
            selectable(&mut ctx, "Beta", false);
            end_combo(&mut ctx);
        }
        ctx.end();
        let dd = ctx.render();
        assert!(dd.valid);
    }

    #[test]
    fn input_text_multiline_inserts_newline_and_navigates_lines() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let mut buf = String::from("ab");

        // Frame 1: establish frame rect.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(320.0, 240.0), Cond::ALWAYS);
        ctx.begin("W");
        input_text_multiline(&mut ctx, "ML", &mut buf, Vec2::new(200.0, 80.0), 128, InputTextFlags::NONE);
        let center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        // Frame 2: focus + press Enter + type "cd".
        ctx.add_mouse_pos_event(center.x, center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_key_event(Key::Enter, true);
        ctx.add_input_character('c');
        ctx.add_input_character('d');
        // Enter is applied first, the characters typed after it on the next frame.
        for _ in 0..2 {
            ctx.new_frame();
            ctx.begin("W");
            assert!(input_text_multiline(&mut ctx, "ML", &mut buf, Vec2::new(200.0, 80.0), 128, InputTextFlags::NONE));
            ctx.end();
            ctx.render();
        }
        assert_eq!(buf, "ab\ncd");
    }

    #[test]
    fn input_text_clipboard_copy_cut_paste_and_guards() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let mut buf = String::from("Hello");
        let mut secret = String::from("pw123");

        // Warmup to get item center.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(320.0, 240.0), Cond::ALWAYS);
        ctx.begin("W");
        input_text(&mut ctx, "T", &mut buf, 64);
        let t_center = ctx.last_item_data.rect.center();
        input_text_ex(&mut ctx, "P", &mut secret, 64, InputTextFlags::PASSWORD);
        let p_center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        // Focus "T" and press Ctrl+C.
        ctx.add_mouse_pos_event(t_center.x, t_center.y);
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_key_event(Key::C, true);
        ctx.new_frame();
        ctx.begin("W");
        input_text(&mut ctx, "T", &mut buf, 64);
        input_text_ex(&mut ctx, "P", &mut secret, 64, InputTextFlags::PASSWORD);
        ctx.end();
        ctx.render();
        assert_eq!(ctx.get_clipboard_text(), "Hello");
        assert!(ctx.clipboard_dirty);

        // Release C, press X -> cuts "Hello" into clipboard and clears buf.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.add_key_event(Key::C, false);
        ctx.add_key_event(Key::X, true);
        ctx.new_frame();
        ctx.begin("W");
        assert!(input_text(&mut ctx, "T", &mut buf, 64));
        input_text_ex(&mut ctx, "P", &mut secret, 64, InputTextFlags::PASSWORD);
        ctx.end();
        ctx.render();
        assert_eq!(buf, "");
        assert_eq!(ctx.get_clipboard_text(), "Hello");

        // Release X, press V -> pastes "Hello" back.
        ctx.add_key_event(Key::X, false);
        ctx.add_key_event(Key::V, true);
        ctx.new_frame();
        ctx.begin("W");
        assert!(input_text(&mut ctx, "T", &mut buf, 64));
        input_text_ex(&mut ctx, "P", &mut secret, 64, InputTextFlags::PASSWORD);
        ctx.end();
        ctx.render();
        assert_eq!(buf, "Hello");

        // Focus password field and try Ctrl+C -> must NOT overwrite clipboard.
        ctx.add_key_event(Key::V, false);
        ctx.add_mouse_pos_event(p_center.x, p_center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_key_event(Key::C, true);
        ctx.new_frame();
        ctx.begin("W");
        input_text(&mut ctx, "T", &mut buf, 64);
        input_text_ex(&mut ctx, "P", &mut secret, 64, InputTextFlags::PASSWORD);
        ctx.end();
        ctx.render();
        assert_eq!(ctx.get_clipboard_text(), "Hello");
    }

    #[test]
    fn input_text_selection_ctrl_a_shift_arrow_and_replace() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let mut buf = String::from("abcdef");

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(320.0, 240.0), Cond::ALWAYS);
        ctx.begin("W");
        input_text(&mut ctx, "Sel", &mut buf, 64);
        let center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        // Click to focus, then Ctrl+A and replace with "Z".
        ctx.add_mouse_pos_event(center.x, center.y);
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_key_event(Key::A, true);
        ctx.new_frame();
        ctx.begin("W");
        input_text(&mut ctx, "Sel", &mut buf, 64);
        ctx.end();
        ctx.render();
        assert_eq!(ctx.input_text_select_start, 0);
        assert_eq!(ctx.input_text_cursor, 6);

        // Copy only last 2 chars using Shift+Left twice after collapsing right.
        ctx.add_key_event(Key::A, false);
        ctx.add_key_event(Key::LeftCtrl, false);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.add_key_event(Key::RightArrow, true);
        ctx.new_frame();
        ctx.begin("W");
        input_text(&mut ctx, "Sel", &mut buf, 64);
        ctx.end();
        ctx.render();
        assert_eq!(ctx.input_text_select_start, 6);
        assert_eq!(ctx.input_text_cursor, 6);

        ctx.add_key_event(Key::RightArrow, false);
        ctx.add_key_event(Key::LeftShift, true);
        ctx.add_key_event(Key::LeftArrow, true);
        ctx.new_frame();
        ctx.begin("W");
        input_text(&mut ctx, "Sel", &mut buf, 64);
        ctx.end();
        ctx.render();

        ctx.add_key_event(Key::LeftArrow, false);
        ctx.add_key_event(Key::LeftShift, false);
        ctx.add_input_character('Z');
        ctx.new_frame();
        ctx.begin("W");
        assert!(input_text(&mut ctx, "Sel", &mut buf, 64));
        ctx.end();
        ctx.render();
        assert_eq!(buf, "abcdeZ");

        // Ctrl+A + Backspace clears buffer.
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::A, true);
        ctx.add_key_event(Key::Backspace, true);
        ctx.new_frame();
        ctx.begin("W");
        assert!(input_text(&mut ctx, "Sel", &mut buf, 64));
        ctx.end();
        ctx.render();
        assert_eq!(buf, "");
    }

    #[test]
    fn input_text_mouse_click_caret_and_drag_selection() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let mut buf = String::from("abcdef");
        let adv = ctx.fonts.fallback_advance_x;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(320.0, 240.0), Cond::ALWAYS);
        ctx.begin("W");
        input_text(&mut ctx, "Hit", &mut buf, 64);
        let rect = ctx.last_item_data.rect;
        let fp = ctx.style.frame_padding;
        ctx.end();
        ctx.render();

        // Click at start of 'c' (index 2).
        let x0 = rect.min.x + fp.x + adv * 2.0;
        let y0 = rect.center().y;
        ctx.add_mouse_pos_event(x0, y0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        input_text(&mut ctx, "Hit", &mut buf, 64);
        ctx.end();
        ctx.render();
        assert_eq!(ctx.input_text_cursor, 2);
        assert_eq!(ctx.input_text_select_start, 2);

        // Drag to start of 'e' (index 4) -> selects "cd".
        ctx.add_mouse_pos_event(rect.min.x + fp.x + adv * 4.0, y0);
        ctx.new_frame();
        ctx.begin("W");
        input_text(&mut ctx, "Hit", &mut buf, 64);
        ctx.end();
        ctx.render();
        assert_eq!(ctx.input_text_select_start, 2);
        assert_eq!(ctx.input_text_cursor, 4);

        // Release and type 'X' -> replaces "cd" with "X".
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.add_input_character('X');
        ctx.new_frame();
        ctx.begin("W");
        assert!(input_text(&mut ctx, "Hit", &mut buf, 64));
        ctx.end();
        ctx.render();
        assert_eq!(buf, "abXef");
    }

    #[test]
    fn input_text_hint_renders_placeholder_when_empty() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let _ = crate::builtin_font::build_builtin_font_atlas(&mut ctx.fonts, 1);
        let mut buf = String::new();
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 120.0), Cond::ALWAYS);
        ctx.begin("W");
        input_text_hint(&mut ctx, "Search", "Type here...", &mut buf, 64);
        ctx.end();
        let hint_col = ctx.style.color_u32(Col::TextDisabled);
        let dd = ctx.render();
        assert!(
            dd.vertices.iter().any(|v| v.col == hint_col),
            "Expected placeholder hint vertices with Col::TextDisabled"
        );
    }

    #[test]
    fn collapsing_header_closable_hides_on_close_click() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let mut visible = true;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(260.0, 140.0), Cond::ALWAYS);
        ctx.begin("W");
        assert!(collapsing_header_closable(&mut ctx, "Closable", &mut visible, true));
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.end_frame();

        // Click close X button on right edge.
        let cx = bb.max.x - bb.height() * 0.5;
        let cy = bb.center().y;
        ctx.add_mouse_pos_event(cx, cy);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        let _ = collapsing_header_closable(&mut ctx, "Closable", &mut visible, true);
        ctx.end();
        ctx.end_frame();

        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("W");
        assert!(!collapsing_header_closable(&mut ctx, "Closable", &mut visible, true));
        ctx.end();
        ctx.end_frame();
        assert!(!visible);
    }

    #[test]
    fn arrow_button_and_checkbox_flags_work() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let mut mask = 0u32;
        const FLAG_A: u32 = 1 << 2;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(260.0, 140.0), Cond::ALWAYS);
        ctx.begin("W");
        let _ = arrow_button(&mut ctx, "##L", Direction::Left);
        let a_center = ctx.last_item_data.rect.center();
        let _ = checkbox_flags(&mut ctx, "FlagA", &mut mask, FLAG_A);
        let f_center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.end_frame();

        // Click ArrowButton.
        ctx.add_mouse_pos_event(a_center.x, a_center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        let _ = arrow_button(&mut ctx, "##L", Direction::Left);
        let _ = checkbox_flags(&mut ctx, "FlagA", &mut mask, FLAG_A);
        ctx.end();
        ctx.end_frame();
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("W");
        assert!(arrow_button(&mut ctx, "##L", Direction::Left));
        let _ = checkbox_flags(&mut ctx, "FlagA", &mut mask, FLAG_A);
        ctx.end();
        ctx.end_frame();

        // Click CheckboxFlags to set FLAG_A.
        ctx.add_mouse_pos_event(f_center.x, f_center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("W");
        let _ = arrow_button(&mut ctx, "##L", Direction::Left);
        let _ = checkbox_flags(&mut ctx, "FlagA", &mut mask, FLAG_A);
        ctx.end();
        ctx.end_frame();
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        ctx.begin("W");
        let _ = arrow_button(&mut ctx, "##L", Direction::Left);
        assert!(checkbox_flags(&mut ctx, "FlagA", &mut mask, FLAG_A));
        ctx.end();
        ctx.end_frame();
        assert_eq!(mask, FLAG_A);
    }

    #[test]
    fn rgb_hsv_roundtrip_and_color_picker4_interaction() {
        for (r, g, b) in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.26, 0.59, 0.98)] {
            let (h, s, v) = rgb_to_hsv(r, g, b);
            let (rr, gg, bb) = hsv_to_rgb(h, s, v);
            assert!((r - rr).abs() < 1e-4 && (g - gg).abs() < 1e-4 && (b - bb).abs() < 1e-4);
        }

        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let mut rgba = [1.0, 0.0, 0.0, 1.0];

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 260.0), Cond::ALWAYS);
        ctx.begin("PickerWin");
        let _ = color_picker4(&mut ctx, "CP", &mut rgba);
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.end_frame();

        // Click bottom-left of SV square -> black (v == 0).
        ctx.add_mouse_pos_event(bb.min.x + 2.0, bb.max.y - 2.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        ctx.begin("PickerWin");
        assert!(color_picker4(&mut ctx, "CP", &mut rgba));
        ctx.end();
        ctx.end_frame();
        assert!(rgba[0] < 0.05 && rgba[1] < 0.05 && rgba[2] < 0.05);
    }

    #[test]
    fn button_activates_via_keyboard_tab_and_enter_or_space() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);

        // Warm up window focus.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(260.0, 140.0), Cond::ALWAYS);
        ctx.begin("KbdWin");
        assert!(!button(&mut ctx, "Action"));
        ctx.end();
        ctx.end_frame();

        // Tab to focus the button.
        ctx.add_key_event(Key::Tab, true);
        ctx.new_frame();
        ctx.begin("KbdWin");
        assert!(!button(&mut ctx, "Action"));
        assert!(ctx.is_item_focused());
        ctx.end();
        ctx.end_frame();

        // Press Space -> activates button.
        ctx.add_key_event(Key::Tab, false);
        ctx.add_key_event(Key::Space, true);
        ctx.new_frame();
        ctx.begin("KbdWin");
        assert!(button(&mut ctx, "Action"));
        ctx.end();
        ctx.end_frame();

        // Release Space, press Enter -> activates again.
        ctx.add_key_event(Key::Space, false);
        ctx.add_key_event(Key::Enter, true);
        ctx.new_frame();
        ctx.begin("KbdWin");
        assert!(button(&mut ctx, "Action"));
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn input_text_activates_and_selects_all_via_tab_enter() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let mut buf = String::from("Old");

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(260.0, 140.0), Cond::ALWAYS);
        ctx.begin("KbdInput");
        let _ = input_text(&mut ctx, "Field", &mut buf, 64);
        ctx.end();
        ctx.end_frame();

        ctx.add_key_event(Key::Tab, true);
        ctx.new_frame();
        ctx.begin("KbdInput");
        let _ = input_text(&mut ctx, "Field", &mut buf, 64);
        assert!(ctx.is_item_focused());
        ctx.end();
        ctx.end_frame();

        // Enter activates InputText, selects all, and stays open.
        ctx.add_key_event(Key::Tab, false);
        ctx.add_key_event(Key::Enter, true);
        ctx.new_frame();
        ctx.begin("KbdInput");
        let _ = input_text(&mut ctx, "Field", &mut buf, 64);
        assert!(ctx.is_item_active());
        assert_eq!(ctx.input_text_select_start, 0);
        assert_eq!(ctx.input_text_cursor, 3);
        ctx.end();
        ctx.end_frame();

        // Typing replaces selected text immediately.
        ctx.add_key_event(Key::Enter, false);
        ctx.add_input_character('N');
        ctx.new_frame();
        ctx.begin("KbdInput");
        assert!(input_text(&mut ctx, "Field", &mut buf, 64));
        ctx.end();
        ctx.end_frame();
        assert_eq!(buf, "N");
    }
}
