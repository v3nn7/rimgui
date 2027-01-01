// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! End-to-end interaction regressions driven only through the public event API.

use rimgui::{
    Col, Cond, Context, HoveredFlags, Id, Key, MouseButton, Vec2, Vec4, WindowFlags, button,
    input_text, invisible_button, slider_float, text,
};

const LEFT: MouseButton = MouseButton::Left;

fn make_ctx() -> Context {
    let mut ctx = Context::new();
    ctx.io.display_size = Vec2::new(800.0, 600.0);
    ctx
}

fn begin_at(ctx: &mut Context, name: &str, pos: Vec2, size: Vec2) -> bool {
    ctx.set_next_window_pos(pos, Cond::ALWAYS);
    ctx.set_next_window_size(size, Cond::ALWAYS);
    ctx.begin(name)
}

fn center(ctx: &Context) -> Vec2 {
    (ctx.get_item_rect_min() + ctx.get_item_rect_max()) * 0.5
}

/// Runs one frame with a single full-width button and returns `(pressed, center)`.
fn button_frame(ctx: &mut Context) -> (bool, Vec2) {
    ctx.new_frame();
    begin_at(ctx, "Win", Vec2::new(10.0, 10.0), Vec2::new(300.0, 200.0));
    let pressed = button(ctx, "Press me");
    let c = center(ctx);
    ctx.end();
    ctx.render();
    (pressed, c)
}

#[test]
fn click_and_release_queued_between_two_frames_still_presses_button() {
    let mut ctx = make_ctx();
    let (_, c) = button_frame(&mut ctx);
    button_frame(&mut ctx);

    ctx.add_mouse_pos_event(c.x, c.y);
    ctx.add_mouse_button_event(LEFT, true);
    ctx.add_mouse_button_event(LEFT, false);
    let presses = (0..4).filter(|_| button_frame(&mut ctx).0).count();
    assert_eq!(presses, 1);
}

#[test]
fn double_click_queued_in_one_batch_is_detected() {
    let mut ctx = make_ctx();
    let (_, c) = button_frame(&mut ctx);
    ctx.add_mouse_pos_event(c.x, c.y);
    for down in [true, false, true, false] {
        ctx.add_mouse_button_event(LEFT, down);
    }
    let mut double = 0;
    for _ in 0..6 {
        button_frame(&mut ctx);
        double += usize::from(ctx.io.mouse_double_clicked[LEFT.index()]);
    }
    assert_eq!(double, 1);
}

#[test]
fn key_tap_queued_between_two_frames_is_seen_once() {
    let mut ctx = make_ctx();
    ctx.add_key_event(Key::F5, true);
    ctx.add_key_event(Key::F5, false);
    let mut seen = 0;
    for _ in 0..3 {
        ctx.new_frame();
        seen += usize::from(ctx.io.is_key_pressed(Key::F5, false));
        ctx.render();
    }
    assert_eq!(seen, 1);
    assert!(!ctx.io.is_key_down(Key::F5));
}

#[test]
fn losing_app_focus_releases_keys_and_cancels_mouse_press() {
    let mut ctx = make_ctx();
    let (_, c) = button_frame(&mut ctx);
    ctx.add_mouse_pos_event(c.x, c.y);
    ctx.add_mouse_button_event(LEFT, true);
    ctx.add_key_event(Key::LeftAlt, true);
    button_frame(&mut ctx);
    button_frame(&mut ctx);
    assert!(ctx.io.key_alt && ctx.io.mouse_down[LEFT.index()]);

    ctx.add_focus_event(false);
    for _ in 0..3 {
        assert!(!button_frame(&mut ctx).0, "focus loss must not count as a click");
    }
    assert!(!ctx.io.key_alt);
    assert!(!ctx.io.is_key_down(Key::LeftAlt));
    assert!(!ctx.io.mouse_down[LEFT.index()]);
    assert!(!ctx.active_id.is_valid());
}

#[test]
fn slider_reports_deactivated_after_edit_exactly_once() {
    let mut ctx = make_ctx();
    let mut v = 0.0_f32;
    let mut frame = |ctx: &mut Context| {
        ctx.new_frame();
        begin_at(ctx, "Win", Vec2::new(10.0, 10.0), Vec2::new(300.0, 200.0));
        slider_float(ctx, "##s", &mut v, 0.0, 1.0);
        let r = (center(ctx), ctx.is_item_deactivated(), ctx.is_item_deactivated_after_edit());
        // A following item must not steal the notification.
        button(ctx, "Other");
        ctx.end();
        ctx.render();
        r
    };
    let (c, ..) = frame(&mut ctx);
    ctx.add_mouse_pos_event(c.x, c.y);
    ctx.add_mouse_button_event(LEFT, true);
    for _ in 0..3 {
        let (_, deactivated, edited) = frame(&mut ctx);
        assert!(!deactivated && !edited, "still held");
    }
    ctx.add_mouse_button_event(LEFT, false);
    let (mut deactivated, mut edited) = (0, 0);
    for _ in 0..4 {
        let (_, d, e) = frame(&mut ctx);
        deactivated += usize::from(d);
        edited += usize::from(e);
    }
    assert_eq!((deactivated, edited), (1, 1));
}

#[test]
fn item_that_stops_being_submitted_does_not_report_later() {
    let mut ctx = make_ctx();
    let (_, c) = button_frame(&mut ctx);
    ctx.add_mouse_pos_event(c.x, c.y);
    ctx.add_mouse_button_event(LEFT, true);
    button_frame(&mut ctx);
    for _ in 0..4 {
        ctx.new_frame();
        ctx.render();
    }
    assert!(!ctx.active_id.is_valid());
    button_frame(&mut ctx);
    assert!(!ctx.is_item_deactivated());
}

struct ModalFrame {
    behind: Vec2,
    behind_pressed: bool,
    visible: bool,
    close_button: Vec2,
}

fn modal_frame(ctx: &mut Context, open: &mut bool, request_open: bool) -> ModalFrame {
    ctx.new_frame();
    begin_at(ctx, "Behind", Vec2::new(10.0, 10.0), Vec2::new(200.0, 150.0));
    let behind_pressed = button(ctx, "Behind button");
    let behind = center(ctx);
    ctx.end();
    if request_open {
        ctx.open_popup("Confirm");
    }
    let visible = ctx.begin_popup_modal("Confirm", Some(open), WindowFlags::NONE);
    let mut close_button = Vec2::ZERO;
    if visible {
        text(ctx, "Are you sure you want to continue?");
        let w = ctx.current_window().rect();
        close_button = Vec2::new(w.max.x - 10.0, w.min.y + 8.0);
        ctx.end_popup();
    }
    ctx.render();
    ModalFrame {
        behind,
        behind_pressed,
        visible,
        close_button,
    }
}

#[test]
fn modal_blocks_windows_behind_it_and_captures_input() {
    let mut ctx = make_ctx();
    let mut open = true;
    modal_frame(&mut ctx, &mut open, true);
    let f = modal_frame(&mut ctx, &mut open, false);
    assert!(f.visible);

    ctx.add_mouse_pos_event(f.behind.x, f.behind.y);
    ctx.add_mouse_button_event(LEFT, true);
    ctx.add_mouse_button_event(LEFT, false);
    for _ in 0..4 {
        let f = modal_frame(&mut ctx, &mut open, false);
        assert!(!f.behind_pressed, "modal must block the window behind it");
        assert!(f.visible);
        assert!(ctx.io.want_capture_mouse);
        assert!(ctx.io.want_capture_keyboard);
    }
}

#[test]
fn modal_close_button_closes_the_popup() {
    let mut ctx = make_ctx();
    let mut open = true;
    modal_frame(&mut ctx, &mut open, true);
    modal_frame(&mut ctx, &mut open, false);
    let f = modal_frame(&mut ctx, &mut open, false);
    ctx.add_mouse_pos_event(f.close_button.x, f.close_button.y);
    ctx.add_mouse_button_event(LEFT, true);
    ctx.add_mouse_button_event(LEFT, false);
    for _ in 0..3 {
        modal_frame(&mut ctx, &mut open, false);
    }
    assert!(!open);
    assert!(!ctx.is_popup_open("Confirm"));
}

#[test]
fn modal_dims_ordinary_windows_not_just_the_background() {
    let mut ctx = make_ctx();
    let dim = Vec4::new(1.0, 0.0, 1.0, 0.5);
    ctx.style.colors[Col::ModalWindowDimBg as usize] = dim;
    let dim_u32 = ctx.get_color_u32(Col::ModalWindowDimBg);
    let text_marker = Vec4::new(0.0, 1.0, 0.0, 1.0);
    ctx.style.colors[Col::Button as usize] = text_marker;
    let behind_u32 = ctx.get_color_u32(Col::Button);

    let mut open = true;
    modal_frame(&mut ctx, &mut open, true);
    modal_frame(&mut ctx, &mut open, false);
    let dd = ctx.get_draw_data();
    let dim_at = dd.vertices.iter().position(|v| v.col == dim_u32).expect("dim quad");
    let last_behind = dd
        .vertices
        .iter()
        .rposition(|v| v.col == behind_u32)
        .expect("button behind");
    assert!(dim_at > last_behind, "dim layer must cover ordinary windows");
}

#[test]
fn drag_started_over_empty_space_is_not_captured_by_windows() {
    let mut ctx = make_ctx();
    let (_, c) = button_frame(&mut ctx);
    ctx.add_mouse_pos_event(700.0, 500.0);
    ctx.add_mouse_button_event(LEFT, true);
    button_frame(&mut ctx);
    assert!(!ctx.io.want_capture_mouse);

    ctx.add_mouse_pos_event(c.x, c.y);
    button_frame(&mut ctx);
    button_frame(&mut ctx);
    assert!(!ctx.io.want_capture_mouse, "camera drag must stay with the app");

    ctx.add_mouse_button_event(LEFT, false);
    button_frame(&mut ctx);
    button_frame(&mut ctx);
    assert!(ctx.io.want_capture_mouse, "hover capture resumes after release");
}

#[test]
fn plain_text_reports_hover_only_inside_the_clip_rect() {
    let mut ctx = make_ctx();
    let frame = |ctx: &mut Context| {
        ctx.new_frame();
        begin_at(ctx, "Win", Vec2::new(10.0, 10.0), Vec2::new(300.0, 200.0));
        text(ctx, "Hover me");
        let r = (center(ctx), ctx.is_item_hovered(HoveredFlags::NONE));
        ctx.end();
        ctx.render();
        r
    };
    let (c, hovered) = frame(&mut ctx);
    assert!(!hovered);
    ctx.add_mouse_pos_event(c.x, c.y);
    assert!(frame(&mut ctx).1);
    ctx.add_mouse_pos_event(c.x, c.y + 100.0);
    assert!(!frame(&mut ctx).1);
}

fn z_index(ctx: &Context, idx: rimgui::WindowIdx) -> usize {
    ctx.windows_focus_order.iter().position(|&w| w == idx).unwrap()
}

/// Window `A` owns a child, window `B` overlaps its right half.
fn overlap_frame(ctx: &mut Context, with_child: bool) -> [Option<rimgui::WindowIdx>; 3] {
    ctx.new_frame();
    begin_at(ctx, "A", Vec2::new(10.0, 10.0), Vec2::new(300.0, 300.0));
    let a = ctx.current_window_idx;
    let mut child = None;
    if with_child {
        ctx.begin_child("child", Vec2::ZERO);
        child = Some(ctx.current_window_idx);
        invisible_button(ctx, "area", Vec2::new(20.0, 20.0), rimgui::ButtonFlags::NONE);
        ctx.end_child();
    }
    ctx.end();
    begin_at(ctx, "B", Vec2::new(200.0, 10.0), Vec2::new(300.0, 300.0));
    let b = ctx.current_window_idx;
    ctx.end();
    ctx.render();
    [Some(a), child, Some(b)]
}

#[test]
fn clicking_a_child_raises_its_whole_window() {
    let mut ctx = make_ctx();
    overlap_frame(&mut ctx, true);
    let [a, child, b] = overlap_frame(&mut ctx, true).map(Option::unwrap);
    assert!(z_index(&ctx, b) > z_index(&ctx, child));

    ctx.add_mouse_pos_event(100.0, 200.0);
    ctx.add_mouse_button_event(LEFT, true);
    overlap_frame(&mut ctx, true);
    assert!(z_index(&ctx, a) > z_index(&ctx, b), "parent must be raised too");
    assert!(z_index(&ctx, child) > z_index(&ctx, a));
}

#[test]
fn child_created_later_stays_below_windows_in_front_of_its_parent() {
    let mut ctx = make_ctx();
    overlap_frame(&mut ctx, false);
    overlap_frame(&mut ctx, false);
    let [a, child, b] = overlap_frame(&mut ctx, true).map(Option::unwrap);
    assert!(z_index(&ctx, child) > z_index(&ctx, a));
    assert!(z_index(&ctx, child) < z_index(&ctx, b));
}

fn input_frame(ctx: &mut Context, buf: &mut String) -> (Vec2, Vec2) {
    ctx.new_frame();
    begin_at(ctx, "Win", Vec2::new(10.0, 10.0), Vec2::new(300.0, 200.0));
    ctx.set_next_item_width(120.0);
    input_text(ctx, "##in", buf, 0);
    let r = (ctx.get_item_rect_min(), ctx.get_item_rect_max());
    ctx.end();
    ctx.render();
    r
}

fn focus_input(ctx: &mut Context, buf: &mut String) -> (Vec2, Vec2) {
    let (min, max) = input_frame(ctx, buf);
    ctx.add_mouse_pos_event(max.x - 2.0, (min.y + max.y) * 0.5);
    ctx.add_mouse_button_event(LEFT, true);
    ctx.add_mouse_button_event(LEFT, false);
    input_frame(ctx, buf);
    input_frame(ctx, buf);
    assert!(ctx.io.want_text_input);
    (min, max)
}

fn tap(ctx: &mut Context, buf: &mut String, key: Key) {
    ctx.add_key_event(key, true);
    ctx.add_key_event(key, false);
    input_frame(ctx, buf);
    input_frame(ctx, buf);
}

#[test]
fn typed_text_and_backspace_in_one_batch_keep_their_order() {
    let mut ctx = make_ctx();
    let mut buf = String::new();
    focus_input(&mut ctx, &mut buf);
    ctx.add_input_character('a');
    ctx.add_input_character('ż');
    ctx.add_key_event(Key::Backspace, true);
    ctx.add_key_event(Key::Backspace, false);
    ctx.add_input_character('b');
    for _ in 0..5 {
        input_frame(&mut ctx, &mut buf);
    }
    assert_eq!(buf, "ab");
}

#[test]
fn long_text_scrolls_so_the_caret_stays_visible() {
    let mut ctx = make_ctx();
    let caret = Vec4::new(1.0, 0.0, 1.0, 1.0);
    ctx.style.colors[Col::InputTextCursor as usize] = caret;
    let caret_u32 = ctx.get_color_u32(Col::InputTextCursor);
    let mut buf = "zażółć gęślą jaźń ".repeat(8);
    let (min, max) = focus_input(&mut ctx, &mut buf);

    let caret_x = |ctx: &mut Context, buf: &mut String| {
        // The caret blinks at 2 Hz, so sample until it is drawn.
        for _ in 0..60 {
            input_frame(ctx, buf);
            let dd = ctx.get_draw_data();
            if let Some(v) = dd.vertices.iter().find(|v| v.col == caret_u32) {
                return v.pos[0];
            }
        }
        panic!("caret never drawn");
    };
    tap(&mut ctx, &mut buf, Key::End);
    let x = caret_x(&mut ctx, &mut buf);
    assert!(x > min.x && x < max.x, "caret at {x}, field {min:?}..{max:?}");

    // Clicking must hit-test against the scrolled text.
    ctx.add_mouse_pos_event(x - 1.0, (min.y + max.y) * 0.5);
    ctx.add_mouse_button_event(LEFT, true);
    ctx.add_mouse_button_event(LEFT, false);
    input_frame(&mut ctx, &mut buf);
    input_frame(&mut ctx, &mut buf);
    assert!(ctx.input_text_cursor + 4 >= buf.len());

    tap(&mut ctx, &mut buf, Key::Home);
    let x = caret_x(&mut ctx, &mut buf);
    assert!(x > min.x && x < max.x);
}

#[test]
fn ctrl_arrows_and_ctrl_backspace_work_on_whole_words() {
    let mut ctx = make_ctx();
    let mut buf = String::from("alfa, żółw gamma");
    focus_input(&mut ctx, &mut buf);
    tap(&mut ctx, &mut buf, Key::End);
    ctx.add_key_event(Key::LeftCtrl, true);
    tap(&mut ctx, &mut buf, Key::LeftArrow);
    assert_eq!(&buf[ctx.input_text_cursor..], "gamma");
    tap(&mut ctx, &mut buf, Key::LeftArrow);
    assert_eq!(&buf[ctx.input_text_cursor..], "żółw gamma");
    tap(&mut ctx, &mut buf, Key::RightArrow);
    assert_eq!(&buf[ctx.input_text_cursor..], "gamma");
    tap(&mut ctx, &mut buf, Key::Backspace);
    assert_eq!(buf, "alfa, gamma");
    tap(&mut ctx, &mut buf, Key::Delete);
    assert_eq!(buf, "alfa, ");
}

#[test]
fn ctrl_shortcuts_do_not_insert_characters_but_altgr_does() {
    let mut ctx = make_ctx();
    let mut buf = String::new();
    focus_input(&mut ctx, &mut buf);
    ctx.add_key_event(Key::LeftCtrl, true);
    input_frame(&mut ctx, &mut buf);
    ctx.add_input_character('b');
    input_frame(&mut ctx, &mut buf);
    assert_eq!(buf, "");
    // Windows reports AltGr as Ctrl+Alt: Polish letters must still go through.
    ctx.add_key_event(Key::RightAlt, true);
    input_frame(&mut ctx, &mut buf);
    ctx.add_input_character('ą');
    input_frame(&mut ctx, &mut buf);
    assert_eq!(buf, "ą");
    assert_ne!(ctx.active_id, Id::INVALID);
}

#[test]
fn middle_button_activation_survives_a_left_button_widget() {
    const MIDDLE: MouseButton = MouseButton::Middle;
    let mut ctx = make_ctx();
    let frame = |ctx: &mut Context| {
        ctx.new_frame();
        begin_at(ctx, "Win", Vec2::new(10.0, 10.0), Vec2::new(300.0, 200.0));
        let pressed = invisible_button(
            ctx,
            "canvas",
            Vec2::new(200.0, 100.0),
            rimgui::ButtonFlags::MOUSE_BUTTON_LEFT,
        );
        if ctx.io.mouse_clicked[MIDDLE.index()] && ctx.is_item_hovered(HoveredFlags::NONE) {
            let (id, win) = (ctx.last_item_data.id, ctx.current_window_idx);
            ctx.set_active_id(id, win);
            ctx.active_id_mouse_button = Some(MIDDLE);
        }
        let r = (center(ctx), ctx.is_item_active(), pressed);
        ctx.end();
        ctx.render();
        r
    };
    let (c, ..) = frame(&mut ctx);
    ctx.add_mouse_pos_event(c.x, c.y);
    ctx.add_mouse_button_event(MIDDLE, true);
    for _ in 0..3 {
        assert!(frame(&mut ctx).1, "must stay active while the middle button is held");
    }
    ctx.add_mouse_button_event(MIDDLE, false);
    let (_, active, pressed) = frame(&mut ctx);
    assert!(!active && !pressed);
}
