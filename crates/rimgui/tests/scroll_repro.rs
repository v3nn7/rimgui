// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use rimgui::{
    Context, DemoWindowState, MetricsWindowState, MouseButton, Vec2, build_builtin_font_atlas,
    show_demo_window, show_metrics_window,
};

fn setup_demo_ctx(font_size: f32) -> (Context, DemoWindowState, MetricsWindowState) {
    let mut ctx = Context::new();
    let _ = build_builtin_font_atlas(&mut ctx.fonts, 1);
    ctx.fonts.font_size = font_size;
    ctx.io.display_size = Vec2::new(1280.0, 720.0);
    ctx.style.window_rounding = 5.0;
    ctx.style.child_rounding = 4.0;
    ctx.style.popup_rounding = 4.0;
    ctx.style.frame_rounding = 3.0;
    ctx.style.scrollbar_rounding = 6.0;
    ctx.style.grab_rounding = 3.0;
    ctx.style.tab_rounding = 4.0;
    ctx.style.frame_padding = Vec2::new(6.0, 4.0);
    ctx.style.item_spacing = Vec2::new(8.0, 5.0);
    ctx.style.scrollbar_size = 14.0;
    (ctx, DemoWindowState::new(), MetricsWindowState::default())
}

fn step(
    ctx: &mut Context,
    demo_open: &mut bool,
    demo_state: &mut DemoWindowState,
    metrics_open: &mut bool,
    metrics_state: &mut MetricsWindowState,
) {
    ctx.new_frame();
    show_demo_window(ctx, demo_open, demo_state);
    show_metrics_window(ctx, metrics_open, metrics_state);
    let _ = ctx.render();
}

#[test]
fn demo_window_scrolls_with_wheel_and_scrollbar_drag() {
    let (mut ctx, mut demo_state, mut metrics_state) = setup_demo_ctx(16.0);
    let mut demo_open = true;
    let mut metrics_open = true;

    // Warm up 2 frames
    step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);
    step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);

    let demo_idx = ctx
        .windows
        .iter()
        .position(|w| w.name == "RimGui Demo")
        .expect("RimGui Demo window exists");

    eprintln!("=== AFTER WARMUP ===");
    for w in &ctx.windows {
        eprintln!(
            "win {:?}: pos={:?} size={:?} inner={:?} content={:?} scroll={:?} scroll_max={:?} sb_y={} sb_x={} parent={:?} flags={:?}",
            w.name, w.pos, w.size_full, w.inner_rect, w.content_size, w.scroll, w.scroll_max, w.scrollbar_y, w.scrollbar_x, w.parent_window_idx, w.flags
        );
    }
    eprintln!("focus_order={:?}", ctx.windows_focus_order);

    // Move mouse inside RimGui Demo and scroll down.
    ctx.add_mouse_pos_event(300.0, 300.0);
    step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);
    eprintln!("hovered_win={:?} (demo_idx={})", ctx.hovered_window_idx, demo_idx);

    ctx.add_mouse_wheel_event(0.0, -3.0);
    step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);
    let w = &ctx.windows[demo_idx];
    eprintln!(
        "after wheel -3: hovered={:?} wheel_y_idx={:?} scroll={:?} scroll_max={:?} sb_y={}",
        ctx.hovered_window_idx, ctx.wheel_window_y_idx, w.scroll, w.scroll_max, w.scrollbar_y
    );

    // Also test wheel right after clicking inside the window (focus).
    ctx.add_mouse_button_event(MouseButton::Left, true);
    step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);
    ctx.add_mouse_button_event(MouseButton::Left, false);
    step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);
    ctx.add_mouse_wheel_event(0.0, -3.0);
    step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);
    let w = &ctx.windows[demo_idx];
    eprintln!(
        "after click+wheel -3: scroll={:?} scroll_max={:?} active_id={:?} hovered_id={:?}",
        w.scroll, w.scroll_max, ctx.active_id, ctx.hovered_id
    );

    // Test multiple consecutive scroll downs and verify scroll.y advances monotonically
    // without `content_size.y` collapsing when top headers scroll out of view.
    let initial_content_y = ctx.windows[demo_idx].content_size.y;
    let mut prev_scroll_y = ctx.windows[demo_idx].scroll.y;
    for i in 0..5 {
        ctx.add_mouse_wheel_event(0.0, -1.0);
        step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);
        let w = &ctx.windows[demo_idx];
        eprintln!(
            "wheel #{i}: scroll={:?} scroll_max={:?} content={:?}",
            w.scroll, w.scroll_max, w.content_size
        );
        assert!(
            (w.content_size.y - initial_content_y).abs() < 2.0,
            "content_size.y collapsed while scrolling: before={initial_content_y}, after={}",
            w.content_size.y
        );
        assert!(
            w.scroll.y >= prev_scroll_y && (prev_scroll_y >= w.scroll_max.y || w.scroll.y > prev_scroll_y),
            "expected scroll.y to advance on wheel #{i}: prev={prev_scroll_y}, cur={}, max={}",
            w.scroll.y,
            w.scroll_max.y
        );
        prev_scroll_y = w.scroll.y;
    }
    assert!(
        ctx.windows[demo_idx].scroll.y > 0.0,
        "demo window must scroll down via mouse wheel!"
    );

    // Scroll back up to top.
    for _ in 0..10 {
        ctx.add_mouse_wheel_event(0.0, 1.0);
        step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);
    }
    assert_eq!(ctx.windows[demo_idx].scroll.y, 0.0, "must scroll cleanly back to top");

    // Check scrollbar drag on RimGui Demo
    let w = &ctx.windows[demo_idx];
    let sb_x = w.pos.x + w.size_full.x - ctx.style.scrollbar_size * 0.5;
    let sb_y = w.pos.y + w.title_bar_height + w.menu_bar_height + 200.0;
    ctx.add_mouse_pos_event(sb_x, sb_y);
    step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);
    ctx.add_mouse_button_event(MouseButton::Left, true);
    step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);
    let w = &ctx.windows[demo_idx];
    eprintln!(
        "after sb click ({sb_x},{sb_y}): scroll={:?} active_id={:?} hovered_win={:?}",
        w.scroll, ctx.active_id, ctx.hovered_window_idx
    );

    // Drag down on scrollbar
    ctx.add_mouse_pos_event(sb_x, sb_y + 150.0);
    step(&mut ctx, &mut demo_open, &mut demo_state, &mut metrics_open, &mut metrics_state);
    let w = &ctx.windows[demo_idx];
    eprintln!(
        "after sb drag: scroll={:?} scroll_max={:?} active_id={:?}",
        w.scroll, w.scroll_max, ctx.active_id
    );

    assert!(ctx.windows[demo_idx].scroll.y > 0.0, "demo window must scroll via drag!");
}
