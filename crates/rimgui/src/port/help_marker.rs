// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Help marker, label/value readouts, and standalone bullet helpers matching
//! Dear ImGui's `HelpMarker`, `LabelText`, `Value`, and `Bullet`.
//!
//! All formatting uses [`StackFmt`] with zero heap allocation per frame.

use core::fmt::Write as _;

use crate::context::Context;
use crate::types::{
    Col, HoveredFlags, Id, Rect, StackFmt, Vec2, find_rendered_text_end,
};
use crate::widgets::{begin_tooltip, end_tooltip, text_disabled, text_unformatted};

/// Default wrap width multiplier (in font-size units) for [`help_marker`],
/// matching Dear ImGui's `ImGui::GetFontSize() * 35.0f`.
const HELP_MARKER_WRAP_EM: f32 = 35.0;

/// Maximum stack buffer capacity for combined `"prefix: value"` readouts.
const VALUE_BUF_CAP: usize = 256;

/// Maximum stack buffer capacity for formatted float values (matching Dear
/// ImGui's `char fmt[64]`).
const FLOAT_BUF_CAP: usize = 64;

/// Displays a disabled `"(?)"` marker that shows a word-wrapped tooltip when
/// hovered (`HelpMarker` from `imgui_demo.cpp`).
///
/// Preserves [`Context::last_item_data`] from the marker widget even when the
/// tooltip window is opened.
#[inline]
pub fn help_marker(ctx: &mut Context, desc: &str) {
    help_marker_ex(ctx, "(?)", desc);
}

/// Extended variant of [`help_marker`] allowing a custom marker string
/// (for example `"(?)"`, `"[i]"`, or `"(!)"`).
pub fn help_marker_ex(ctx: &mut Context, marker: &str, desc: &str) {
    if ctx.current_window().skip_items {
        return;
    }

    text_disabled(ctx, marker);

    // `text_disabled` submits with `Id::INVALID`, so check `HOVERED_RECT` via
    // `ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM` and explicitly guard on clip rect and
    // active item state (matching `ImGuiHoveredFlags_ForTooltip` semantics).
    let hovered = ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos)
        && ctx.is_item_hovered(HoveredFlags::ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
        && ctx.current_window().clip_rect.contains(ctx.io.mouse_pos)
        && !ctx.active_id.is_valid();

    if hovered {
        let saved_last_item = ctx.last_item_data;
        if begin_tooltip(ctx) {
            let wrap_w = ctx.fonts.font_size * HELP_MARKER_WRAP_EM;
            text_wrapped_width(ctx, desc, wrap_w);
            end_tooltip(ctx);
        }
        ctx.last_item_data = saved_last_item;
    }
}

/// Renders a read-only value aligned to the current item width with a label on
/// the right (`ImGui::LabelText`).
///
/// `value` is rendered verbatim (without `##` stripping) and clipped to the
/// item-width box when wider than the available column. `label` strips any
/// `##`/`###` ID suffix using [`find_rendered_text_end`].
pub fn label_text(ctx: &mut Context, label: &str, value: &str) {
    if ctx.current_window().skip_items {
        return;
    }

    let w = ctx.calc_item_width();
    let visible_label = find_rendered_text_end(label);
    let value_size = ctx.fonts.calc_text_size(value);
    let label_size = ctx.fonts.calc_text_size(visible_label);
    let fp = ctx.style.frame_padding;
    let inner_sp = ctx.style.item_inner_spacing;

    let pos = ctx.current_window().dc.cursor_pos;
    let value_bb = Rect::from_pos_size(pos, Vec2::new(w, value_size.y + fp.y * 2.0));
    let total_w = w + if label_size.x > 0.0 {
        inner_sp.x + label_size.x
    } else {
        0.0
    };
    let total_h = value_size.y.max(label_size.y) + fp.y * 2.0;
    let total_bb = Rect::from_pos_size(pos, Vec2::new(total_w, total_h));

    ctx.item_size(total_bb.size(), fp.y);
    if !ctx.item_add(total_bb, Id::INVALID) {
        return;
    }

    let col = ctx.get_color_u32(Col::Text);
    let dl_idx = ctx.current_window().draw_list_idx;

    if !value.is_empty() {
        let value_pos = Vec2::new(value_bb.min.x + fp.x, value_bb.min.y + fp.y);
        let needs_clip = value_pos.x + value_size.x > value_bb.max.x
            || value_pos.y + value_size.y > value_bb.max.y;
        if needs_clip {
            ctx.draw_lists[dl_idx].push_clip_rect(value_bb.min, value_bb.max, true);
        }
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, value_pos, col, value);
        if needs_clip {
            ctx.draw_lists[dl_idx].pop_clip_rect();
        }
    }

    if label_size.x > 0.0 {
        let label_pos = Vec2::new(value_bb.max.x + inner_sp.x, value_bb.min.y + fp.y);
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, label_pos, col, visible_label);
    }
}

/// Renders `"prefix: true"` or `"prefix: false"` (`ImGui::Value(const char*, bool)`).
#[inline]
pub fn value_bool(ctx: &mut Context, prefix: &str, b: bool) {
    emit_prefix_value(ctx, prefix, if b { "true" } else { "false" });
}

/// Renders `"prefix: <i32>"` (`ImGui::Value(const char*, int)`).
pub fn value_int(ctx: &mut Context, prefix: &str, v: i32) {
    let mut val_buf = StackFmt::<32>::new();
    let _ = write!(&mut val_buf, "{v}");
    emit_prefix_value(ctx, prefix, val_buf.as_str());
}

/// Renders `"prefix: <u32>"` (`ImGui::Value(const char*, unsigned int)`).
pub fn value_uint(ctx: &mut Context, prefix: &str, v: u32) {
    let mut val_buf = StackFmt::<32>::new();
    let _ = write!(&mut val_buf, "{v}");
    emit_prefix_value(ctx, prefix, val_buf.as_str());
}

/// Renders `"prefix: <f32>"` with default `"%.3f"` precision
/// (`ImGui::Value(const char*, float)`).
#[inline]
pub fn value_float(ctx: &mut Context, prefix: &str, v: f32) {
    value_float_ex(ctx, prefix, v, None);
}

/// Renders `"prefix: <f32>"` with an optional printf-style float format string
/// such as `Some("%.2f")`, `Some("%+.1f ms")`, `Some("%.3e")`, or `Some("%g")`
/// (`ImGui::Value(const char*, float, const char*)`).
///
/// When `float_format` is `None`, formats with 3 decimal places (`"%.3f"`).
pub fn value_float_ex(ctx: &mut Context, prefix: &str, v: f32, float_format: Option<&str>) {
    let mut val_buf = StackFmt::<FLOAT_BUF_CAP>::new();
    format_float_with_spec(&mut val_buf, v, float_format);
    emit_prefix_value(ctx, prefix, val_buf.as_str());
}

/// Draws a small filled bullet circle and keeps the cursor on the same line for
/// the following widget (`ImGui::Bullet`).
pub fn bullet(ctx: &mut Context) {
    let win = ctx.current_window();
    if win.skip_items {
        return;
    }

    let font_size = ctx.fonts.font_size;
    let fp = ctx.style.frame_padding;
    let line_height = win
        .dc
        .curr_line_size
        .y
        .min(font_size + fp.y * 2.0)
        .max(font_size);
    let pos = win.dc.cursor_pos;
    let bb = Rect::from_pos_size(pos, Vec2::new(font_size, line_height));

    ctx.item_size(bb.size(), -1.0);
    if !ctx.item_add(bb, Id::INVALID) {
        ctx.same_line_ex(0.0, fp.x * 2.0);
        return;
    }

    let text_col = ctx.get_color_u32(Col::Text);
    let dl_idx = ctx.current_window().draw_list_idx;
    let center = Vec2::new(bb.min.x + fp.x + font_size * 0.5, bb.min.y + line_height * 0.5);
    // Matches Dear ImGui's `RenderBullet`: radius = FontSize * 0.20, 8 segments.
    ctx.draw_lists[dl_idx].add_circle_filled_ex(center, font_size * 0.20, text_col, 8);
    ctx.same_line_ex(0.0, fp.x * 2.0);
}

// ---------------------------------------------------------------------------
// Internal zero-allocation helpers
// ---------------------------------------------------------------------------

/// Emits `"prefix: value"` as a single text item with zero heap allocation.
///
/// Uses a single [`StackFmt`] buffer for normal-length labels and falls back to
/// a three-segment draw call for unusually long prefixes so text is never
/// silently truncated.
fn emit_prefix_value(ctx: &mut Context, prefix: &str, value: &str) {
    let win = ctx.current_window();
    if win.skip_items {
        return;
    }
    const SEP: &str = ": ";
    if prefix.len() + SEP.len() + value.len() <= VALUE_BUF_CAP {
        let mut buf = StackFmt::<VALUE_BUF_CAP>::new();
        let _ = write!(&mut buf, "{prefix}{SEP}{value}");
        text_unformatted(ctx, buf.as_str());
        return;
    }

    let pos = win.dc.cursor_pos;
    let p_sz = ctx.fonts.calc_text_size(prefix);
    let s_sz = ctx.fonts.calc_text_size(SEP);
    let v_sz = ctx.fonts.calc_text_size(value);
    let total_sz = Vec2::new(p_sz.x + s_sz.x + v_sz.x, p_sz.y.max(s_sz.y).max(v_sz.y));
    let bb = Rect::from_pos_size(pos, total_sz);
    ctx.item_size(total_sz, 0.0);
    if !ctx.item_add(bb, Id::INVALID) {
        return;
    }
    let col = ctx.get_color_u32(Col::Text);
    let dl_idx = ctx.current_window().draw_list_idx;
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, pos, col, prefix);
    ctx.draw_lists[dl_idx].add_text_with_atlas(
        &ctx.fonts,
        Vec2::new(pos.x + p_sz.x, pos.y),
        col,
        SEP,
    );
    ctx.draw_lists[dl_idx].add_text_with_atlas(
        &ctx.fonts,
        Vec2::new(pos.x + p_sz.x + s_sz.x, pos.y),
        col,
        value,
    );
}

/// Word-wraps `text` to an explicit pixel width `max_w` without allocating.
fn text_wrapped_width(ctx: &mut Context, text: &str, max_w: f32) {
    if text.is_empty() {
        return;
    }
    let wrap_w = max_w.max(ctx.fonts.fallback_advance_x);
    let mut start = 0usize;
    let len = text.len();
    while start < len {
        let rest = &text[start..];
        let mut line_end = rest.len();
        let mut last_space = None;
        let mut width = 0.0_f32;
        for (byte_idx, ch) in rest.char_indices() {
            if ch == '\n' {
                line_end = byte_idx;
                break;
            }
            if ch == '\r' {
                continue;
            }
            let adv = ctx
                .fonts
                .glyph(ch)
                .map_or(ctx.fonts.fallback_advance_x, |g| g.advance_x);
            if width + adv > wrap_w && byte_idx > 0 {
                line_end = last_space.unwrap_or(byte_idx);
                break;
            }
            width += adv;
            if ch == ' ' && byte_idx > 0 {
                last_space = Some(byte_idx);
            }
        }
        let raw_line = &rest[..line_end];
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        text_unformatted(ctx, line);
        start += line_end;
        if start < len && matches!(text.as_bytes()[start], b'\n' | b' ') {
            start += 1;
        }
    }
}

/// Formats `v` using a subset of C printf float format specifiers into `buf`
/// without heap allocation.
fn format_float_with_spec(buf: &mut StackFmt<FLOAT_BUF_CAP>, v: f32, float_format: Option<&str>) {
    let Some(fmt) = float_format else {
        let _ = write!(buf, "{v:.3}");
        return;
    };
    let bytes = fmt.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            // Safe because '%' (0x25) is always a UTF-8 character boundary.
            if let Ok(lit) = core::str::from_utf8(&bytes[start..i]) {
                let _ = buf.write_str(lit);
            }
            continue;
        }
        i += 1; // skip '%'
        if i >= bytes.len() {
            let _ = buf.push_char('%');
            break;
        }
        if bytes[i] == b'%' {
            let _ = buf.push_char('%');
            i += 1;
            continue;
        }
        let mut plus = false;
        let mut space = false;
        while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'0' | b'#') {
            match bytes[i] {
                b'+' => plus = true,
                b' ' => space = true,
                _ => {}
            }
            i += 1;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let mut precision: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            let mut prec = 0usize;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                prec = prec
                    .saturating_mul(10)
                    .saturating_add((bytes[i] - b'0') as usize);
                i += 1;
            }
            precision = Some(prec.min(15));
        }
        while i < bytes.len() && matches!(bytes[i], b'l' | b'h') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;

        let write_sign = |out: &mut StackFmt<FLOAT_BUF_CAP>| {
            if !v.is_sign_negative() && !v.is_nan() {
                if plus {
                    let _ = out.push_char('+');
                } else if space {
                    let _ = out.push_char(' ');
                }
            }
        };

        match spec {
            b'f' | b'F' => {
                write_sign(buf);
                let prec = precision.unwrap_or(6);
                let _ = write!(buf, "{v:.prec$}");
            }
            b'e' => {
                write_sign(buf);
                match precision {
                    Some(prec) => {
                        let _ = write!(buf, "{v:.prec$e}");
                    }
                    None => {
                        let _ = write!(buf, "{v:e}");
                    }
                }
            }
            b'E' => {
                write_sign(buf);
                match precision {
                    Some(prec) => {
                        let _ = write!(buf, "{v:.prec$E}");
                    }
                    None => {
                        let _ = write!(buf, "{v:E}");
                    }
                }
            }
            b'g' | b'G' => {
                write_sign(buf);
                match precision {
                    Some(prec) => {
                        let _ = write!(buf, "{v:.prec$}");
                    }
                    None => {
                        let _ = write!(buf, "{v}");
                    }
                }
            }
            _ => {
                let _ = write!(buf, "{v:.3}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;
    use crate::widgets::text;

    fn make_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        ctx
    }

    #[test]
    fn format_float_specifiers_and_edge_cases() {
        let fmt = |v: f32, spec: Option<&str>| {
            let mut b = StackFmt::<FLOAT_BUF_CAP>::new();
            format_float_with_spec(&mut b, v, spec);
            String::from(b.as_str())
        };

        assert_eq!(fmt(core::f32::consts::PI, None), "3.142");
        assert_eq!(fmt(core::f32::consts::PI, Some("%.0f")), "3");
        assert_eq!(fmt(core::f32::consts::PI, Some("%.2f")), "3.14");
        assert_eq!(fmt(1.5, Some("%f")), "1.500000");
        assert_eq!(fmt(1.5, Some("%+.2f")), "+1.50");
        assert_eq!(fmt(-1.5, Some("%+.2f")), "-1.50");
        assert_eq!(fmt(42.5, Some("%.1f%%")), "42.5%");
        assert_eq!(fmt(12.3, Some("$%.2f USD")), "$12.30 USD");
        assert_eq!(fmt(1000.0, Some("%e")), "1e3");
        assert_eq!(fmt(1000.0, Some("%.2E")), "1.00E3");
        assert_eq!(fmt(f32::NAN, Some("%+.2f")), "NaN");
        assert_eq!(fmt(f32::INFINITY, Some("%.1f")), "inf");
        assert_eq!(fmt(f32::NEG_INFINITY, Some("%.1f")), "-inf");
        assert_eq!(fmt(2.5, Some("plain")), "plain");
        assert_eq!(fmt(2.5, Some("50%")), "50%");
    }

    #[test]
    fn help_marker_renders_and_opens_tooltip_on_hover() {
        let mut ctx = make_ctx();
        let desc = "A helpful tooltip description that wraps cleanly at 35 ems.";

        // Frame 1: measure marker rect without hover.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(320.0, 200.0), Cond::ALWAYS);
        ctx.begin("HelpWin");
        help_marker(&mut ctx, desc);
        let marker_bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.end_frame();

        assert_eq!(marker_bb.size(), ctx.fonts.calc_text_size("(?)"));
        assert!(ctx.find_window_by_name("##Tooltip_00").is_none());

        // Frame 2: hover marker -> tooltip window opens and marker rect is preserved.
        let c = marker_bb.center();
        ctx.add_mouse_pos_event(c.x, c.y);
        ctx.new_frame();
        ctx.begin("HelpWin");
        help_marker(&mut ctx, desc);
        let after_bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.end_frame();

        assert_eq!(after_bb, marker_bb);
        let tip_idx = ctx
            .find_window_by_name("##Tooltip_00")
            .expect("Expected tooltip window to open when hovering help marker");
        assert_eq!(ctx.windows[tip_idx.as_usize()].last_frame_active, ctx.frame_count);
    }

    #[test]
    fn help_marker_ex_custom_marker_and_active_id_suppression() {
        let mut ctx = make_ctx();
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(260.0, 140.0), Cond::ALWAYS);
        ctx.begin("CustomHelp");
        help_marker_ex(&mut ctx, "[i]", "Info text");
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.end_frame();

        assert_eq!(bb.size(), ctx.fonts.calc_text_size("[i]"));

        // Active item elsewhere suppresses tooltip even when cursor is over marker.
        let c = bb.center();
        ctx.add_mouse_pos_event(c.x, c.y);
        ctx.new_frame();
        ctx.active_id = Id(12345);
        ctx.begin("CustomHelp");
        help_marker_ex(&mut ctx, "[i]", "Info text");
        ctx.end();
        ctx.end_frame();

        assert!(ctx.find_window_by_name("##Tooltip_00").is_none());
    }

    #[test]
    fn label_text_uses_item_width_and_strips_hidden_id() {
        let mut ctx = make_ctx();
        let _ = crate::builtin_font::build_builtin_font_atlas(&mut ctx.fonts, 1);

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 200.0), Cond::ALWAYS);
        ctx.begin("LabelWin");
        ctx.set_next_item_width(120.0);
        label_text(&mut ctx, "Status##HiddenId", "Ready");
        let bb = ctx.last_item_data.rect;
        ctx.end();
        let label_sz = ctx.fonts.calc_text_size("Status");
        let expected_w = 120.0 + ctx.style.item_inner_spacing.x + label_sz.x;
        let expected_h = ctx.fonts.font_size + ctx.style.frame_padding.y * 2.0;
        let dd = ctx.render();

        assert!((bb.width() - expected_w).abs() < 1e-3);
        assert!((bb.height() - expected_h).abs() < 1e-3);
        assert!(!dd.vertices.is_empty());
    }

    #[test]
    fn label_text_clips_long_value_without_panicking() {
        let mut ctx = make_ctx();
        let _ = crate::builtin_font::build_builtin_font_atlas(&mut ctx.fonts, 1);

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 140.0), Cond::ALWAYS);
        ctx.begin("ClipWin");
        ctx.set_next_item_width(40.0);
        label_text(&mut ctx, "Long", "This value is definitely wider than forty pixels");
        ctx.end();
        let dd = ctx.render();
        assert!(dd.commands.len() >= 2, "Expected clip rect push/pop draw commands");
    }

    #[test]
    fn value_helpers_layout_and_long_prefix_fallback() {
        let mut ctx = make_ctx();
        let _ = crate::builtin_font::build_builtin_font_atlas(&mut ctx.fonts, 1);

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(600.0, 300.0), Cond::ALWAYS);
        ctx.begin("ValWin");

        value_bool(&mut ctx, "Flag", true);
        let b_sz = ctx.last_item_data.rect.size();
        assert_eq!(b_sz, ctx.fonts.calc_text_size("Flag: true"));

        value_bool(&mut ctx, "Flag", false);
        assert_eq!(ctx.last_item_data.rect.size(), ctx.fonts.calc_text_size("Flag: false"));

        value_int(&mut ctx, "Count", -42);
        assert_eq!(ctx.last_item_data.rect.size(), ctx.fonts.calc_text_size("Count: -42"));

        value_uint(&mut ctx, "Mask", 4096);
        assert_eq!(ctx.last_item_data.rect.size(), ctx.fonts.calc_text_size("Mask: 4096"));

        value_float(&mut ctx, "Ratio", 1.25);
        assert_eq!(ctx.last_item_data.rect.size(), ctx.fonts.calc_text_size("Ratio: 1.250"));

        value_float_ex(&mut ctx, "Time", 16.666, Some("%.1f ms"));
        assert_eq!(ctx.last_item_data.rect.size(), ctx.fonts.calc_text_size("Time: 16.7 ms"));

        // Long prefix exceeds VALUE_BUF_CAP and takes the zero-alloc segmented path.
        let long_prefix = "P".repeat(300);
        value_int(&mut ctx, &long_prefix, 7);
        let expected = ctx.fonts.calc_text_size(&long_prefix).x
            + ctx.fonts.calc_text_size(": 7").x;
        assert!((ctx.last_item_data.rect.width() - expected).abs() < 1e-2);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn bullet_renders_circle_and_stays_on_same_line() {
        let mut ctx = make_ctx();
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(300.0, 140.0), Cond::ALWAYS);
        ctx.begin("BulletWin");

        let dl_idx = ctx.current_window().draw_list_idx;
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        let idx_before = ctx.draw_lists[dl_idx].idx_buffer.len();

        bullet(&mut ctx);
        let bullet_bb = ctx.last_item_data.rect;
        assert!(ctx.current_window().dc.is_same_line);
        let expected_x = (bullet_bb.max.x + ctx.style.frame_padding.x * 2.0).floor();
        assert!((ctx.current_window().dc.cursor_pos.x - expected_x).abs() < 1e-3);
        assert!((ctx.current_window().dc.cursor_pos.y - bullet_bb.min.y).abs() < 1e-3);

        let vtx_after = ctx.draw_lists[dl_idx].vtx_buffer.len();
        let idx_after = ctx.draw_lists[dl_idx].idx_buffer.len();
        // 8-segment filled circle emits >= 8 vertices / >= 18 indices (more with AA fill fringe).
        assert!(vtx_after - vtx_before >= 8);
        assert!(idx_after - idx_before >= 18);

        text(&mut ctx, "After bullet");
        let text_bb = ctx.last_item_data.rect;
        assert!((text_bb.min.y - bullet_bb.min.y).abs() < 1e-3);
        assert!((text_bb.min.x - expected_x).abs() < 1e-3);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn text_wrapped_width_breaks_words_and_preserves_newlines() {
        let mut ctx = make_ctx();
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), Cond::ALWAYS);
        ctx.begin("WrapWin");

        let start_y = ctx.current_window().dc.cursor_pos.y;
        let adv = ctx.fonts.fallback_advance_x;
        // Force wrap after ~6 characters -> "alpha\nbeta" + wrapped "gamma delta" >= 3 lines.
        text_wrapped_width(&mut ctx, "alpha\nbeta gamma\r\ndelta", adv * 6.5);
        let end_y = ctx.current_window().dc.cursor_pos.y;
        let line_h = ctx.fonts.font_size + ctx.style.item_spacing.y;
        assert!(end_y - start_y >= line_h * 3.9);

        ctx.end();
        ctx.end_frame();
    }
}
