// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use core::fmt::Write as _;

use crate::context::Context;
use crate::types::{StackFmt, Vec2, im_col32};
use crate::widgets::{
    checkbox, plot_histogram, plot_lines, separator, small_button, text, text_colored,
    text_disabled,
};

/// Fixed capacity of the frame timing ring buffer.
pub const PROFILER_HISTORY_LEN: usize = 120;

/// Number of bins used for the frame-time distribution histogram.
const HIST_BINS: usize = 16;

/// Target frame budget line reference (60 Hz) used as a minimum plot ceiling.
const TARGET_BUDGET_MS: f32 = 33.33;

/// Timing and geometry statistics captured for a single frame.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FrameSample {
    pub total_ms: f32,
    pub ui_ms: f32,
    pub scene_ms: f32,
    pub gpu_ms: f32,
    pub draw_calls: u32,
    pub vertices: u32,
}

impl FrameSample {
    /// Zero-initialized sample constant for `const` ring buffer construction.
    pub const ZERO: Self = Self {
        total_ms: 0.0,
        ui_ms: 0.0,
        scene_ms: 0.0,
        gpu_ms: 0.0,
        draw_calls: 0,
        vertices: 0,
    };
}

/// Fixed-size ring buffer storing the most recent [`PROFILER_HISTORY_LEN`] frame samples.
#[derive(Clone, Debug)]
pub struct ProfilerState {
    samples: [FrameSample; PROFILER_HISTORY_LEN],
    head: usize,
    count: usize,
    pub paused: bool,
}

impl Default for ProfilerState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ProfilerState {
    /// Creates an empty, unpaused profiler ring buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            samples: [FrameSample::ZERO; PROFILER_HISTORY_LEN],
            head: 0,
            count: 0,
            paused: false,
        }
    }

    /// Appends a frame sample unless [`Self::paused`] is `true`.
    /// Overwrites the oldest sample once the ring reaches capacity.
    #[inline]
    pub fn push_sample(&mut self, sample: FrameSample) {
        if self.paused {
            return;
        }
        self.samples[self.head] = sample;
        self.head = (self.head + 1) % PROFILER_HISTORY_LEN;
        if self.count < PROFILER_HISTORY_LEN {
            self.count += 1;
        }
    }

    /// Removes all recorded samples while preserving [`Self::paused`].
    #[inline]
    pub fn clear(&mut self) {
        self.samples = [FrameSample::ZERO; PROFILER_HISTORY_LEN];
        self.head = 0;
        self.count = 0;
    }

    /// Number of valid samples currently stored (`0..=PROFILER_HISTORY_LEN`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` when no samples are stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Fixed ring buffer capacity.
    #[inline]
    pub const fn capacity(&self) -> usize {
        PROFILER_HISTORY_LEN
    }

    /// Returns the most recently pushed sample, if any.
    #[inline]
    pub fn latest(&self) -> Option<FrameSample> {
        if self.count == 0 {
            return None;
        }
        let idx = (self.head + PROFILER_HISTORY_LEN - 1) % PROFILER_HISTORY_LEN;
        Some(self.samples[idx])
    }

    /// Returns the sample at `chronological_idx` (`0` = oldest, `len - 1` = newest).
    #[inline]
    pub fn ordered_sample(&self, chronological_idx: usize) -> Option<FrameSample> {
        if chronological_idx >= self.count {
            return None;
        }
        let start = (self.head + PROFILER_HISTORY_LEN - self.count) % PROFILER_HISTORY_LEN;
        let idx = (start + chronological_idx) % PROFILER_HISTORY_LEN;
        Some(self.samples[idx])
    }

    /// Copies `total_ms` values in chronological order (oldest to newest) into `out`.
    /// Returns the number of samples written.
    pub fn copy_total_ms(&self, out: &mut [f32; PROFILER_HISTORY_LEN]) -> usize {
        let start = (self.head + PROFILER_HISTORY_LEN - self.count) % PROFILER_HISTORY_LEN;
        for i in 0..self.count {
            let idx = (start + i) % PROFILER_HISTORY_LEN;
            let v = self.samples[idx].total_ms;
            out[i] = if v.is_finite() && v > 0.0 { v } else { 0.0 };
        }
        self.count
    }

    /// Mean total frame duration in milliseconds (`0.0` when empty).
    pub fn avg_ms(&self) -> f32 {
        self.avg_field(|s| s.total_ms)
    }

    /// Average frames per second derived from [`Self::avg_ms`] (`0.0` when empty or zero).
    pub fn avg_fps(&self) -> f32 {
        let avg = self.avg_ms();
        if avg > 1e-6 { 1000.0 / avg } else { 0.0 }
    }

    /// Minimum finite total frame duration in milliseconds (`0.0` when empty).
    pub fn min_ms(&self) -> f32 {
        let mut min_val = f32::INFINITY;
        let mut found = false;
        let start = (self.head + PROFILER_HISTORY_LEN - self.count) % PROFILER_HISTORY_LEN;
        for i in 0..self.count {
            let v = self.samples[(start + i) % PROFILER_HISTORY_LEN].total_ms;
            if v.is_finite() {
                if !found || v < min_val {
                    min_val = v;
                    found = true;
                }
            }
        }
        if found { min_val } else { 0.0 }
    }

    /// Maximum finite total frame duration in milliseconds (`0.0` when empty).
    pub fn max_ms(&self) -> f32 {
        let mut max_val = f32::NEG_INFINITY;
        let mut found = false;
        let start = (self.head + PROFILER_HISTORY_LEN - self.count) % PROFILER_HISTORY_LEN;
        for i in 0..self.count {
            let v = self.samples[(start + i) % PROFILER_HISTORY_LEN].total_ms;
            if v.is_finite() {
                if !found || v > max_val {
                    max_val = v;
                    found = true;
                }
            }
        }
        if found { max_val } else { 0.0 }
    }

    /// Nearest-rank 99th percentile of finite total frame durations (`0.0` when empty).
    /// Zero heap allocation: sorts in a fixed stack buffer.
    pub fn p99_ms(&self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let mut sorted = [0.0f32; PROFILER_HISTORY_LEN];
        let mut n = 0usize;
        let start = (self.head + PROFILER_HISTORY_LEN - self.count) % PROFILER_HISTORY_LEN;
        for i in 0..self.count {
            let v = self.samples[(start + i) % PROFILER_HISTORY_LEN].total_ms;
            if v.is_finite() {
                sorted[n] = v;
                n += 1;
            }
        }
        if n == 0 {
            return 0.0;
        }
        sorted[..n].sort_unstable_by(f32::total_cmp);
        let rank = (n * 99).div_ceil(100);
        let idx = rank.saturating_sub(1).min(n - 1);
        sorted[idx]
    }

    /// Mean UI frame duration in milliseconds (`0.0` when empty).
    pub fn avg_ui_ms(&self) -> f32 {
        self.avg_field(|s| s.ui_ms)
    }

    /// Mean scene CPU frame duration in milliseconds (`0.0` when empty).
    pub fn avg_scene_ms(&self) -> f32 {
        self.avg_field(|s| s.scene_ms)
    }

    /// Mean GPU frame duration in milliseconds (`0.0` when empty).
    pub fn avg_gpu_ms(&self) -> f32 {
        self.avg_field(|s| s.gpu_ms)
    }

    fn avg_field(&self, extract: impl Fn(&FrameSample) -> f32) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let mut sum = 0.0f32;
        let mut valid = 0u32;
        let start = (self.head + PROFILER_HISTORY_LEN - self.count) % PROFILER_HISTORY_LEN;
        for i in 0..self.count {
            let v = extract(&self.samples[(start + i) % PROFILER_HISTORY_LEN]);
            if v.is_finite() {
                sum += v;
                valid += 1;
            }
        }
        if valid > 0 { sum / valid as f32 } else { 0.0 }
    }
}

fn fill_histogram_bins(totals: &[f32], upper_ms: f32, bins: &mut [f32; HIST_BINS]) -> f32 {
    *bins = [0.0; HIST_BINS];
    let upper = upper_ms.max(1.0);
    for &ms in totals {
        if !ms.is_finite() {
            continue;
        }
        let clamped = ms.clamp(0.0, upper);
        let idx = ((clamped / upper) * HIST_BINS as f32) as usize;
        let bin = idx.min(HIST_BINS - 1);
        bins[bin] += 1.0;
    }
    let mut peak = 0.0f32;
    for &count in bins.iter() {
        if count > peak {
            peak = count;
        }
    }
    peak
}

/// Draws the frame timing profiler panel body inside the current window.
/// Performs zero per-frame heap allocations by formatting into [`StackFmt`].
pub fn draw_profiler_panel(ctx: &mut Context, state: &mut ProfilerState) {
    checkbox(ctx, "Pause", &mut state.paused);
    ctx.same_line();
    if small_button(ctx, "Clear") {
        state.clear();
    }
    ctx.same_line();
    let mut buf = StackFmt::<96>::new();
    let _ = write!(&mut buf, "Samples: {}/{}", state.len(), state.capacity());
    text_disabled(ctx, buf.as_str());

    let avg_fps = state.avg_fps();
    let avg_ms = state.avg_ms();
    let min_ms = state.min_ms();
    let p99_ms = state.p99_ms();
    let max_ms = state.max_ms();

    let fps_col = if state.is_empty() {
        im_col32(160, 160, 160, 255)
    } else if avg_fps >= 55.0 {
        im_col32(110, 225, 130, 255)
    } else if avg_fps >= 30.0 {
        im_col32(245, 200, 90, 255)
    } else {
        im_col32(240, 100, 95, 255)
    };

    buf.clear();
    let _ = write!(&mut buf, "FPS: {avg_fps:.1}  |  Avg: {avg_ms:.2} ms");
    text_colored(ctx, fps_col, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "Min: {min_ms:.2} ms  |  P99: {p99_ms:.2} ms  |  Max: {max_ms:.2} ms"
    );
    text(ctx, buf.as_str());

    if let Some(last) = state.latest() {
        buf.clear();
        let _ = write!(
            &mut buf,
            "Last -> UI: {:.2}  Scene: {:.2}  GPU: {:.2} ms",
            last.ui_ms, last.scene_ms, last.gpu_ms
        );
        text(ctx, buf.as_str());

        buf.clear();
        let _ = write!(
            &mut buf,
            "Draw calls: {}  |  Vertices: {}",
            last.draw_calls, last.vertices
        );
        text_disabled(ctx, buf.as_str());
    } else {
        text_disabled(ctx, "No frame samples recorded.");
    }

    separator(ctx);

    let plot_w = ctx.get_content_region_avail().x.max(120.0);
    let mut totals = [0.0f32; PROFILER_HISTORY_LEN];
    let count = state.copy_total_ms(&mut totals);
    let plot_max = (max_ms * 1.15).max(TARGET_BUDGET_MS);

    text(ctx, "Frame Time (ms)");
    buf.clear();
    if state.paused {
        let _ = write!(&mut buf, "PAUSED | avg {avg_ms:.2} ms");
    } else {
        let _ = write!(&mut buf, "avg {avg_ms:.2} ms / max {plot_max:.1} ms");
    }
    plot_lines(
        ctx,
        "##profiler_frame_lines",
        &totals[..count],
        Some(buf.as_str()),
        0.0,
        plot_max,
        Vec2::new(plot_w, 72.0),
    );

    text(ctx, "Frame Time Distribution");
    let mut bins = [0.0f32; HIST_BINS];
    let peak_bin = fill_histogram_bins(&totals[..count], plot_max, &mut bins);
    buf.clear();
    let _ = write!(&mut buf, "0.0 - {plot_max:.1} ms ({HIST_BINS} bins)");
    plot_histogram(
        ctx,
        "##profiler_frame_hist",
        &bins,
        Some(buf.as_str()),
        0.0,
        peak_bin.max(1.0),
        Vec2::new(plot_w, 56.0),
    );

    separator(ctx);

    let avg_ui = state.avg_ui_ms();
    let avg_scene = state.avg_scene_ms();
    let avg_gpu = state.avg_gpu_ms();
    let inv_total = if avg_ms > 1e-6 { 100.0 / avg_ms } else { 0.0 };

    buf.clear();
    let _ = write!(
        &mut buf,
        "Avg UI: {avg_ui:.2} ms ({:.0}%)",
        avg_ui * inv_total
    );
    text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "Avg Scene: {avg_scene:.2} ms ({:.0}%)",
        avg_scene * inv_total
    );
    text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "Avg GPU: {avg_gpu:.2} ms ({:.0}%)",
        avg_gpu * inv_total
    );
    text(ctx, buf.as_str());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;

    fn sample(total_ms: f32) -> FrameSample {
        FrameSample {
            total_ms,
            ui_ms: total_ms * 0.1,
            scene_ms: total_ms * 0.4,
            gpu_ms: total_ms * 0.5,
            draw_calls: 42,
            vertices: 1200,
        }
    }

    #[test]
    fn empty_state_metrics_are_zero() {
        let state = ProfilerState::new();
        assert!(state.is_empty());
        assert_eq!(state.len(), 0);
        assert_eq!(state.capacity(), PROFILER_HISTORY_LEN);
        assert_eq!(state.latest(), None);
        assert_eq!(state.ordered_sample(0), None);
        assert_eq!(state.avg_ms(), 0.0);
        assert_eq!(state.avg_fps(), 0.0);
        assert_eq!(state.min_ms(), 0.0);
        assert_eq!(state.max_ms(), 0.0);
        assert_eq!(state.p99_ms(), 0.0);
        assert_eq!(state.avg_ui_ms(), 0.0);
        assert_eq!(state.avg_scene_ms(), 0.0);
        assert_eq!(state.avg_gpu_ms(), 0.0);
    }

    #[test]
    fn ring_buffer_wraps_around_preserving_chronological_order() {
        let mut state = ProfilerState::new();
        for i in 0..150u32 {
            state.push_sample(sample(i as f32));
        }
        assert_eq!(state.len(), PROFILER_HISTORY_LEN);
        assert_eq!(state.ordered_sample(0).map(|s| s.total_ms), Some(30.0));
        assert_eq!(
            state
                .ordered_sample(PROFILER_HISTORY_LEN - 1)
                .map(|s| s.total_ms),
            Some(149.0)
        );
        assert_eq!(state.latest().map(|s| s.total_ms), Some(149.0));
        assert_eq!(state.ordered_sample(PROFILER_HISTORY_LEN), None);

        let mut totals = [0.0f32; PROFILER_HISTORY_LEN];
        let written = state.copy_total_ms(&mut totals);
        assert_eq!(written, PROFILER_HISTORY_LEN);
        for (i, &val) in totals.iter().enumerate() {
            assert_eq!(val, (30 + i) as f32);
        }

        assert_eq!(state.min_ms(), 30.0);
        assert_eq!(state.max_ms(), 149.0);
        assert!((state.avg_ms() - 89.5).abs() < 1e-4);
    }

    #[test]
    fn p99_matches_nearest_rank_percentile() {
        let mut state = ProfilerState::new();
        state.push_sample(sample(12.5));
        assert_eq!(state.p99_ms(), 12.5);

        state.clear();
        // Insert 1..=100 in reverse order to verify sorting.
        for i in (1..=100).rev() {
            state.push_sample(sample(i as f32));
        }
        assert_eq!(state.p99_ms(), 99.0);
        assert_eq!(state.min_ms(), 1.0);
        assert_eq!(state.max_ms(), 100.0);

        // Full 120-sample ring: 118 normal frames + 2 spikes.
        // Nearest rank ceil(120 * 0.99) = 119 -> index 118 -> first spike.
        state.clear();
        for _ in 0..118 {
            state.push_sample(sample(16.0));
        }
        state.push_sample(sample(48.0));
        state.push_sample(sample(64.0));
        assert_eq!(state.p99_ms(), 48.0);
    }

    #[test]
    fn pause_freezes_ring_buffer() {
        let mut state = ProfilerState::new();
        state.push_sample(sample(10.0));
        state.push_sample(sample(20.0));
        assert_eq!(state.len(), 2);

        state.paused = true;
        state.push_sample(sample(999.0));
        state.push_sample(sample(500.0));

        assert_eq!(state.len(), 2);
        assert_eq!(state.latest().map(|s| s.total_ms), Some(20.0));
        assert_eq!(state.max_ms(), 20.0);
        assert!((state.avg_ms() - 15.0).abs() < 1e-4);

        state.paused = false;
        state.push_sample(sample(30.0));
        assert_eq!(state.len(), 3);
        assert_eq!(state.latest().map(|s| s.total_ms), Some(30.0));
        assert_eq!(state.max_ms(), 30.0);
    }

    #[test]
    fn clear_resets_samples_without_changing_pause() {
        let mut state = ProfilerState::new();
        state.push_sample(sample(16.0));
        state.paused = true;
        state.clear();
        assert!(state.is_empty());
        assert!(state.paused);
        assert_eq!(state.latest(), None);
    }

    #[test]
    fn avg_fps_and_breakdown_averages() {
        let mut state = ProfilerState::new();
        for _ in 0..10 {
            state.push_sample(FrameSample {
                total_ms: 16.0,
                ui_ms: 2.0,
                scene_ms: 6.0,
                gpu_ms: 8.0,
                draw_calls: 100,
                vertices: 4000,
            });
        }
        assert!((state.avg_ms() - 16.0).abs() < 1e-4);
        assert!((state.avg_fps() - 62.5).abs() < 1e-4);
        assert!((state.avg_ui_ms() - 2.0).abs() < 1e-4);
        assert!((state.avg_scene_ms() - 6.0).abs() < 1e-4);
        assert!((state.avg_gpu_ms() - 8.0).abs() < 1e-4);
    }

    #[test]
    fn non_finite_samples_are_ignored_in_stats() {
        let mut state = ProfilerState::new();
        state.push_sample(sample(f32::NAN));
        state.push_sample(sample(f32::INFINITY));
        assert_eq!(state.avg_ms(), 0.0);
        assert_eq!(state.min_ms(), 0.0);
        assert_eq!(state.max_ms(), 0.0);
        assert_eq!(state.p99_ms(), 0.0);

        state.push_sample(sample(10.0));
        state.push_sample(sample(20.0));
        assert!((state.avg_ms() - 15.0).abs() < 1e-4);
        assert_eq!(state.min_ms(), 10.0);
        assert_eq!(state.max_ms(), 20.0);
        assert_eq!(state.p99_ms(), 20.0);
    }

    #[test]
    fn draw_profiler_panel_emits_geometry_empty_and_populated() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        let mut state = ProfilerState::new();

        // Empty state
        ctx.new_frame();
        ctx.set_next_window_size(Vec2::new(360.0, 360.0), Cond::FIRST_USE_EVER);
        if ctx.begin("Profiler") {
            draw_profiler_panel(&mut ctx, &mut state);
        }
        ctx.end();
        let dd_empty = ctx.render();
        assert!(dd_empty.valid);
        assert!(
            ctx.draw_lists
                .iter()
                .any(|dl| !dl.vtx_buffer.is_empty() && !dl.idx_buffer.is_empty())
        );

        // Wrapped populated state
        for i in 0..140u32 {
            state.push_sample(sample(12.0 + (i % 15) as f32));
        }
        ctx.new_frame();
        if ctx.begin("Profiler") {
            draw_profiler_panel(&mut ctx, &mut state);
        }
        ctx.end();
        let dd_full = ctx.render();
        assert!(dd_full.valid);
        assert!(
            ctx.draw_lists
                .iter()
                .any(|dl| !dl.vtx_buffer.is_empty() && !dl.idx_buffer.is_empty())
        );
    }
}
