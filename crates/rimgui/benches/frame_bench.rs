// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Headless frame benchmark for `show_demo_window` + `show_metrics_window` + `render()`.
//!
//! Uses only `std::time::Instant` with zero external dependencies. Designed to be run
//! with `harness = false` (or compiled directly as a standalone binary):
//!
//! ```toml
//! [[bench]]
//! name = "frame_bench"
//! harness = false
//! ```

use std::hint::black_box;
use std::time::Instant;

use rimgui::{
    Context, DemoWindowState, MetricsWindowState, Vec2, build_builtin_font_atlas, show_demo_window,
    show_metrics_window,
};

const WARMUP_FRAMES: usize = 50;
const BENCH_FRAMES: usize = 500;

fn main() {
    let mut ctx = Context::new();
    ctx.io.display_size = Vec2::new(1280.0, 720.0);
    ctx.io.delta_time = 1.0 / 60.0;
    let _atlas_tex = build_builtin_font_atlas(&mut ctx.fonts, 1);

    let mut demo_open = true;
    let mut demo_state = DemoWindowState::new();
    let mut metrics_open = true;
    let mut metrics_state = MetricsWindowState::default();

    // Warmup frames so caches, window positions, and Vec capacities stabilize.
    for _ in 0..WARMUP_FRAMES {
        ctx.new_frame();
        show_demo_window(&mut ctx, &mut demo_open, &mut demo_state);
        show_metrics_window(&mut ctx, &mut metrics_open, &mut metrics_state);
        let draw_data = ctx.render();
        black_box((
            draw_data.vertices.len(),
            draw_data.indices.len(),
            draw_data.commands.len(),
        ));
    }

    let mut frame_times_us = Vec::with_capacity(BENCH_FRAMES);
    let mut total_vertices: u64 = 0;
    let mut total_indices: u64 = 0;
    let mut total_commands: u64 = 0;

    for _ in 0..BENCH_FRAMES {
        let start = Instant::now();
        ctx.new_frame();
        show_demo_window(&mut ctx, &mut demo_open, &mut demo_state);
        show_metrics_window(&mut ctx, &mut metrics_open, &mut metrics_state);
        let draw_data = ctx.render();
        let elapsed_us = start.elapsed().as_nanos() as f64 / 1_000.0;

        let vtx = draw_data.vertices.len();
        let idx = draw_data.indices.len();
        let cmd = draw_data.commands.len();
        black_box((vtx, idx, cmd));

        total_vertices += vtx as u64;
        total_indices += idx as u64;
        total_commands += cmd as u64;
        frame_times_us.push(elapsed_us);
    }

    frame_times_us.sort_by(f64::total_cmp);

    let count = frame_times_us.len();
    let sum_us: f64 = frame_times_us.iter().copied().sum();
    let avg_us = sum_us / count as f64;
    let min_us = frame_times_us[0];
    let max_us = frame_times_us[count - 1];
    let p95_idx = ((count as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(count - 1);
    let p95_us = frame_times_us[p95_idx];

    println!("rimgui frame_bench ({WARMUP_FRAMES} warmup, {BENCH_FRAMES} measured frames)");
    println!(
        "frame_time_us: avg={avg_us:.2} p95={p95_us:.2} min={min_us:.2} max={max_us:.2}"
    );
    println!(
        "totals: vertices={total_vertices} indices={total_indices} commands={total_commands}"
    );
    println!(
        "per_frame_avg: vertices={:.1} indices={:.1} commands={:.1}",
        total_vertices as f64 / count as f64,
        total_indices as f64 / count as f64,
        total_commands as f64 / count as f64,
    );
}
