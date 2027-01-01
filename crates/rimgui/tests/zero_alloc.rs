// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rimgui::{
    Context, DemoWindowState, InputTextFlags, MetricsWindowState, MouseButton, SliderFlags, Vec2, WindowFlags,
    begin_combo, drag_float, drag_int, end_combo, input_text, input_text_ex, selectable,
    show_demo_window, show_metrics_window, slider_float, slider_int, slider_scalar_f32, text,
};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn demo_window_performs_zero_heap_allocations_after_warmup() {
    let mut ctx = Context::new();
    ctx.io.display_size = Vec2::new(1280.0, 720.0);
    let mut open = true;
    let mut state = DemoWindowState::new();
    state.show_another_window = true;
    let mut metrics_open = true;
    let mut metrics_state = MetricsWindowState {
        show_window_rects: true,
        show_clip_rects: true,
        show_table_bounds: true,
        show_mouse_crosshair: true,
    };

    let mut sf = 0.5_f32;
    let mut slog = 16.0_f32;
    let mut si = 42_i32;
    let mut df = 1.25_f32;
    let mut di = 17_i32;
    let mut plain = String::from("RimGui");
    let mut pw = String::from("secret!");

    let submit_all = |ctx: &mut Context,
                      open: &mut bool,
                      state: &mut DemoWindowState,
                      mopen: &mut bool,
                      mstate: &mut MetricsWindowState,
                      sf: &mut f32,
                      slog: &mut f32,
                      si: &mut i32,
                      df: &mut f32,
                      di: &mut i32,
                      plain: &mut String,
                      pw: &mut String| {
        show_demo_window(ctx, open, state);
        show_metrics_window(ctx, mopen, mstate);
        if ctx.begin("ExtraWidgets") {
            slider_float(ctx, "F", sf, 0.0, 1.0);
            slider_scalar_f32(ctx, "L", slog, 1.0, 1000.0, SliderFlags::LOGARITHMIC);
            slider_int(ctx, "I", si, 0, 100);
            drag_float(ctx, "DF", df, 0.1, -10.0, 10.0);
            drag_int(ctx, "DI", di, 0.5, 0, 100);
            input_text(ctx, "Plain", plain, 64);
            input_text_ex(ctx, "PW", pw, 64, InputTextFlags::PASSWORD);
            if begin_combo(ctx, "Combo", "One") {
                selectable(ctx, "One", true);
                end_combo(ctx);
            }
            if ctx.begin_child_ex("C", Vec2::new(120.0, 40.0), true, WindowFlags::NONE) {
                text(ctx, "Child");
            }
            ctx.end_child();
        }
        ctx.end();
    };

    // Warmup frames so all Vec buffers reach steady-state capacity.
    for _ in 0..3 {
        ctx.new_frame();
        submit_all(
            &mut ctx,
            &mut open,
            &mut state,
            &mut metrics_open,
            &mut metrics_state,
            &mut sf,
            &mut slog,
            &mut si,
            &mut df,
            &mut di,
            &mut plain,
            &mut pw,
        );
        let dd = ctx.render();
        assert!(dd.valid);
    }

    // Measure 10 consecutive full frames with tracking enabled.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    for _ in 0..10 {
        ctx.new_frame();
        submit_all(
            &mut ctx,
            &mut open,
            &mut state,
            &mut metrics_open,
            &mut metrics_state,
            &mut sf,
            &mut slog,
            &mut si,
            &mut df,
            &mut di,
            &mut plain,
            &mut pw,
        );
        let dd = ctx.render();
        assert!(dd.valid);
    }

    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let reallocs = REALLOC_COUNT.load(Ordering::SeqCst);

    assert_eq!(
        allocs, 0,
        "Expected 0 heap allocations after warmup, observed {allocs}"
    );
    assert_eq!(
        reallocs, 0,
        "Expected 0 heap reallocations after warmup, observed {reallocs}"
    );

    typing_performs_zero_heap_allocations();
}

/// Called from the test above because the allocation counters are global.
fn typing_performs_zero_heap_allocations() {
    let mut ctx = Context::new();
    ctx.io.display_size = Vec2::new(640.0, 480.0);
    let mut buf = String::with_capacity(256);
    let frame = |ctx: &mut Context, buf: &mut String| {
        ctx.new_frame();
        ctx.begin("Typing");
        input_text(ctx, "##field", buf, 200);
        let c = (ctx.get_item_rect_min() + ctx.get_item_rect_max()) * 0.5;
        ctx.end();
        ctx.render();
        c
    };
    let c = frame(&mut ctx, &mut buf);
    ctx.add_mouse_pos_event(c.x, c.y);
    ctx.add_mouse_button_event(MouseButton::Left, true);
    for _ in 0..40 {
        ctx.add_input_character('ż');
        frame(&mut ctx, &mut buf);
    }
    buf.clear();

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    for _ in 0..30 {
        ctx.add_input_character('ż');
        frame(&mut ctx, &mut buf);
    }
    TRACKING.store(false, Ordering::SeqCst);
    assert_eq!(buf.chars().count(), 30);
    assert_eq!(ALLOC_COUNT.load(Ordering::SeqCst), 0, "typing must not allocate");
    assert_eq!(REALLOC_COUNT.load(Ordering::SeqCst), 0, "typing must not reallocate");
}
