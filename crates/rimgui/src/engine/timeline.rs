// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use core::fmt::Write;

use crate::context::Context;
use crate::types::{
    ButtonFlags, Col, DrawFlags, FocusedFlags, HoveredFlags, Key, Rect, StackFmt, Vec2, im_col32,
    im_col32_a, im_col32_b, im_col32_g, im_col32_r,
};
use crate::widgets::{button, button_behavior, text_unformatted};

/// Minimum allowed horizontal zoom multiplier for the timeline view.
pub const MIN_ZOOM: f32 = 0.25;
/// Maximum allowed horizontal zoom multiplier for the timeline view.
pub const MAX_ZOOM: f32 = 8.0;

const HEADER_WIDTH: f32 = 136.0;
const RULER_HEIGHT: f32 = 24.0;
const ROW_HEIGHT: f32 = 24.0;
const KEY_HALF_SIZE: f32 = 5.0;
const KEY_HALF_SIZE_SELECTED: f32 = 6.5;
const KEY_HIT_RADIUS: f32 = 8.5;
const KEY_MERGE_EPS: f32 = 1e-4;

/// A single keyframe storing a scalar value at a timestamp (in seconds).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Keyframe {
    pub time: f32,
    pub value: f32,
}

impl Keyframe {
    #[inline]
    pub const fn new(time: f32, value: f32) -> Self {
        Self { time, value }
    }
}

/// An animation track containing a named color-coded sequence of keyframes.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub name: String,
    pub color: u32,
    pub keyframes: Vec<Keyframe>,
}

impl Track {
    #[inline]
    pub fn new(name: impl Into<String>, color: u32) -> Self {
        Self {
            name: name.into(),
            color,
            keyframes: Vec::new(),
        }
    }

    /// Builder helper that attaches and sorts an initial list of keyframes.
    pub fn with_keyframes(mut self, keyframes: Vec<Keyframe>) -> Self {
        self.keyframes = keyframes;
        self.sort_keyframes();
        self
    }

    /// Sorts keyframes in ascending timestamp order (NaN-safe).
    pub fn sort_keyframes(&mut self) {
        self.keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
    }

    /// Evaluates this track at `time` using linear interpolation with edge clamping.
    ///
    /// Returns `0.0` when the track has no keyframes. Works safely even if
    /// keyframes were pushed directly in unsorted order.
    pub fn sample(&self, time: f32) -> f32 {
        match self.keyframes.as_slice() {
            [] => 0.0,
            [only] => only.value,
            kfs => {
                let t = if time.is_finite() { time } else { 0.0 };
                let mut min_kf = kfs[0];
                let mut max_kf = kfs[0];
                let mut prev: Option<Keyframe> = None;
                let mut next: Option<Keyframe> = None;

                for &kf in kfs {
                    if !kf.time.is_finite() {
                        continue;
                    }
                    if kf.time < min_kf.time {
                        min_kf = kf;
                    }
                    if kf.time > max_kf.time {
                        max_kf = kf;
                    }
                    if kf.time <= t && prev.is_none_or(|p| kf.time > p.time) {
                        prev = Some(kf);
                    }
                    if kf.time >= t && next.is_none_or(|n| kf.time < n.time) {
                        next = Some(kf);
                    }
                }

                match (prev, next) {
                    (None, None) => kfs[0].value,
                    (None, Some(_)) => min_kf.value,
                    (Some(_), None) => max_kf.value,
                    (Some(a), Some(b)) => {
                        let span = b.time - a.time;
                        if span <= f32::EPSILON {
                            a.value
                        } else {
                            let alpha = ((t - a.time) / span).clamp(0.0, 1.0);
                            a.value + (b.value - a.value) * alpha
                        }
                    }
                }
            }
        }
    }
}

/// Persistent editor state for the animation timeline panel.
#[derive(Clone, Debug, PartialEq)]
pub struct TimelineState {
    pub tracks: Vec<Track>,
    pub playhead: f32,
    pub duration: f32,
    pub playing: bool,
    pub zoom: f32,
    pub selected: Option<(usize, usize)>,
}

impl Default for TimelineState {
    fn default() -> Self {
        Self::new(5.0)
    }
}

impl TimelineState {
    /// Creates an empty timeline with the given clip duration (seconds).
    pub fn new(duration: f32) -> Self {
        let dur = sanitize_duration(duration);
        Self {
            tracks: Vec::new(),
            playhead: 0.0,
            duration: dur,
            playing: false,
            zoom: 1.0,
            selected: None,
        }
    }

    /// Creates a pre-populated sample animation clip suitable for an editor demo.
    pub fn new_demo() -> Self {
        let tracks = vec![
            Track::new("Position X", im_col32(94, 179, 255, 255)).with_keyframes(vec![
                Keyframe::new(0.0, -2.0),
                Keyframe::new(1.5, 2.5),
                Keyframe::new(3.2, -1.0),
                Keyframe::new(5.0, -2.0),
            ]),
            Track::new("Rotation Y", im_col32(255, 166, 77, 255)).with_keyframes(vec![
                Keyframe::new(0.0, 0.0),
                Keyframe::new(2.5, 180.0),
                Keyframe::new(5.0, 360.0),
            ]),
            Track::new("Scale", im_col32(115, 224, 148, 255)).with_keyframes(vec![
                Keyframe::new(0.0, 1.0),
                Keyframe::new(1.25, 1.35),
                Keyframe::new(2.5, 0.85),
                Keyframe::new(4.0, 1.2),
                Keyframe::new(5.0, 1.0),
            ]),
        ];
        Self {
            tracks,
            playhead: 0.0,
            duration: 5.0,
            playing: false,
            zoom: 1.0,
            selected: Some((0, 0)),
        }
    }

    /// Updates clip duration (sanitized to `>= 0.0`) and clamps `playhead`.
    pub fn set_duration(&mut self, duration: f32) {
        self.duration = sanitize_duration(duration);
        self.playhead = clamp_time(self.playhead, self.duration);
    }

    /// Clamps and assigns the playhead position in seconds.
    pub fn set_playhead(&mut self, time: f32) {
        self.playhead = clamp_time(time, self.duration);
    }

    /// Clamps and assigns the horizontal zoom factor.
    pub fn set_zoom(&mut self, zoom: f32) {
        let z = if zoom.is_finite() { zoom } else { 1.0 };
        self.zoom = z.clamp(MIN_ZOOM, MAX_ZOOM);
    }

    /// Clears the active keyframe selection.
    #[inline]
    pub fn clear_selection(&mut self) {
        self.selected = None;
    }

    /// Samples track `track_idx` at `time` using linear interpolation.
    ///
    /// Returns `0.0` if `track_idx` is out of bounds or the track is empty.
    #[inline]
    pub fn sample_track(&self, track_idx: usize, time: f32) -> f32 {
        self.tracks
            .get(track_idx)
            .map_or(0.0, |track| track.sample(time))
    }

    /// Advances playback by `dt` seconds when `self.playing` is `true`,
    /// wrapping `playhead` seamlessly into `[0.0, self.duration)`.
    pub fn tick(&mut self, dt: f32) {
        if !self.playing || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dur = sanitize_duration(self.duration);
        self.duration = dur;
        if dur <= 0.0 {
            self.playhead = 0.0;
            return;
        }
        let next = self.playhead + dt;
        self.playhead = if next.is_finite() {
            next.rem_euclid(dur)
        } else {
            0.0
        };
    }

    /// Inserts or replaces a keyframe on `track_idx` at `time` (clamped to `[0.0, duration]`).
    ///
    /// Keeps keyframes sorted by time, selects the inserted/updated keyframe,
    /// and returns its index within the track (or `None` if `track_idx` is invalid).
    pub fn add_keyframe(&mut self, track_idx: usize, time: f32, value: f32) -> Option<usize> {
        let dur = sanitize_duration(self.duration);
        let track = self.tracks.get_mut(track_idx)?;
        let t = clamp_time(time, dur);
        let v = if value.is_finite() { value } else { 0.0 };

        track.sort_keyframes();
        if let Some(existing) = track
            .keyframes
            .iter()
            .position(|kf| (kf.time - t).abs() <= KEY_MERGE_EPS)
        {
            track.keyframes[existing].value = v;
            self.selected = Some((track_idx, existing));
            return Some(existing);
        }

        let insert_idx = track.keyframes.partition_point(|kf| kf.time < t);
        track.keyframes.insert(insert_idx, Keyframe::new(t, v));
        self.selected = Some((track_idx, insert_idx));
        Some(insert_idx)
    }

    /// Removes the currently selected keyframe, if valid, and clears selection.
    pub fn remove_selected(&mut self) -> Option<Keyframe> {
        let (track_idx, key_idx) = self.selected.take()?;
        let track = self.tracks.get_mut(track_idx)?;
        if key_idx < track.keyframes.len() {
            Some(track.keyframes.remove(key_idx))
        } else {
            None
        }
    }

    /// Removes a specific keyframe and adjusts `self.selected` to remain consistent.
    pub fn remove_keyframe(&mut self, track_idx: usize, key_idx: usize) -> Option<Keyframe> {
        let track = self.tracks.get_mut(track_idx)?;
        if key_idx >= track.keyframes.len() {
            return None;
        }
        let removed = track.keyframes.remove(key_idx);
        if let Some((sel_t, sel_k)) = self.selected
            && sel_t == track_idx
        {
            if sel_k == key_idx {
                self.selected = None;
            } else if sel_k > key_idx {
                self.selected = Some((sel_t, sel_k - 1));
            }
        }
        Some(removed)
    }

    /// Moves keyframe `(track_idx, key_idx)` to `new_time` (clamped to `[0.0, duration]`),
    /// re-sorts the track, updates `self.selected` if it pointed to this keyframe,
    /// and returns the keyframe's new index.
    pub fn move_keyframe(
        &mut self,
        track_idx: usize,
        key_idx: usize,
        new_time: f32,
    ) -> Option<usize> {
        let dur = sanitize_duration(self.duration);
        let track = self.tracks.get_mut(track_idx)?;
        if key_idx >= track.keyframes.len() {
            return None;
        }
        let value = track.keyframes[key_idx].value;
        let t = clamp_time(new_time, dur);

        track.keyframes.remove(key_idx);
        let new_idx = track.keyframes.partition_point(|kf| kf.time < t);
        track.keyframes.insert(new_idx, Keyframe::new(t, value));

        if self.selected == Some((track_idx, key_idx)) {
            self.selected = Some((track_idx, new_idx));
        }
        Some(new_idx)
    }
}

/// Computes horizontal pixels per second for the timeline canvas.
#[inline]
pub fn pixels_per_second(canvas_width: f32, duration: f32, zoom: f32) -> f32 {
    let w = canvas_width.max(1.0);
    let dur = sanitize_duration(duration).max(1e-3);
    let z = if zoom.is_finite() {
        zoom.clamp(MIN_ZOOM, MAX_ZOOM)
    } else {
        1.0
    };
    (w / dur) * z
}

/// Maps a clip timestamp (seconds) to a screen-space X coordinate.
#[inline]
pub fn time_to_x(time: f32, origin_x: f32, canvas_width: f32, duration: f32, zoom: f32) -> f32 {
    let t = if time.is_finite() { time } else { 0.0 };
    origin_x + t * pixels_per_second(canvas_width, duration, zoom)
}

/// Maps a screen-space X coordinate back to a clamped timestamp in `[0.0, duration]`.
#[inline]
pub fn x_to_time(x: f32, origin_x: f32, canvas_width: f32, duration: f32, zoom: f32) -> f32 {
    let dur = sanitize_duration(duration);
    if dur <= 0.0 {
        return 0.0;
    }
    let pps = pixels_per_second(canvas_width, dur, zoom);
    clamp_time((x - origin_x) / pps, dur)
}

/// Selects a clean human-readable major ruler tick interval (in seconds).
pub fn ruler_tick_interval(pps: f32) -> f32 {
    const CANDIDATES: [f32; 11] = [0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0];
    let safe_pps = if pps.is_finite() && pps > 1e-3 {
        pps
    } else {
        1.0
    };
    let min_px = 58.0;
    for &step in &CANDIDATES {
        if step * safe_pps >= min_px {
            return step;
        }
    }
    60.0
}

#[inline]
fn sanitize_duration(duration: f32) -> f32 {
    if duration.is_finite() && duration > 0.0 {
        duration
    } else {
        0.0
    }
}

#[inline]
fn clamp_time(time: f32, duration: f32) -> f32 {
    let dur = sanitize_duration(duration);
    if time.is_finite() {
        time.clamp(0.0, dur)
    } else {
        0.0
    }
}

#[inline]
fn with_alpha(col: u32, alpha: u8) -> u32 {
    im_col32(im_col32_r(col), im_col32_g(col), im_col32_b(col), alpha)
}

#[inline]
fn draw_diamond(
    dl: &mut crate::draw::DrawList,
    center: Vec2,
    half_size: f32,
    fill_col: u32,
    border_col: u32,
    thickness: f32,
) {
    // Clockwise order in screen coordinates (+Y down).
    let pts = [
        Vec2::new(center.x, center.y - half_size),
        Vec2::new(center.x + half_size, center.y),
        Vec2::new(center.x, center.y + half_size),
        Vec2::new(center.x - half_size, center.y),
    ];
    dl.add_convex_poly_filled(&pts, fill_col);
    dl.add_polyline(&pts, border_col, DrawFlags::CLOSED, thickness);
}

fn hit_test_keyframe(
    state: &TimelineState,
    mouse_pos: Vec2,
    canvas_x: f32,
    canvas_w: f32,
    lanes_top_y: f32,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, f32)> = None;
    let max_dist_sq = KEY_HIT_RADIUS * KEY_HIT_RADIUS;

    for (t_idx, track) in state.tracks.iter().enumerate() {
        let cy = lanes_top_y + (t_idx as f32 + 0.5) * ROW_HEIGHT;
        if (mouse_pos.y - cy).abs() > KEY_HIT_RADIUS {
            continue;
        }
        for (k_idx, kf) in track.keyframes.iter().enumerate() {
            let cx = time_to_x(kf.time, canvas_x, canvas_w, state.duration, state.zoom);
            let dx = mouse_pos.x - cx;
            let dy = mouse_pos.y - cy;
            let dist_sq = dx * dx + dy * dy;
            if dist_sq <= max_dist_sq && best.is_none_or(|b| dist_sq < b.2) {
                best = Some((t_idx, k_idx, dist_sq));
            }
        }
    }

    best.map(|(t, k, _)| (t, k))
}

/// Renders an interactive animation timeline panel into the current window.
///
/// Includes transport controls (play/pause, rewind, add/remove keyframe, zoom),
/// track headers with color swatches, a major/minor tick ruler, a draggable
/// playhead, and selectable/draggable diamond keyframes drawn on `DrawList`.
pub fn draw_timeline_panel(ctx: &mut Context, state: &mut TimelineState) {
    if ctx.current_window().skip_items {
        return;
    }

    state.duration = sanitize_duration(state.duration);
    state.playhead = clamp_time(state.playhead, state.duration);
    state.zoom = if state.zoom.is_finite() {
        state.zoom.clamp(MIN_ZOOM, MAX_ZOOM)
    } else {
        1.0
    };

    // -----------------------------------------------------------------------
    // Transport toolbar
    // -----------------------------------------------------------------------
    let play_label = if state.playing {
        "Pause##tl_play"
    } else {
        "Play##tl_play"
    };
    if button(ctx, play_label) {
        state.playing = !state.playing;
    }
    ctx.same_line();
    if button(ctx, "|<##tl_reset") {
        state.playhead = 0.0;
        state.playing = false;
    }
    ctx.same_line();
    if button(ctx, "+ Key##tl_add_key") {
        let target_track = state
            .selected
            .map(|(t, _)| t)
            .filter(|&t| t < state.tracks.len())
            .unwrap_or(0);
        if target_track < state.tracks.len() {
            let val = state.sample_track(target_track, state.playhead);
            state.add_keyframe(target_track, state.playhead, val);
        }
    }
    ctx.same_line();
    if button(ctx, "Del##tl_del_key") {
        state.remove_selected();
    }
    ctx.same_line();
    if button(ctx, "-##tl_zoom_out") {
        state.set_zoom(state.zoom / 1.25);
    }
    ctx.same_line();
    if button(ctx, "+##tl_zoom_in") {
        state.set_zoom(state.zoom * 1.25);
    }
    ctx.same_line();

    let mut readout = StackFmt::<48>::new();
    let _ = write!(
        readout,
        "{:.2}s / {:.2}s  ({:.2}x)",
        state.playhead, state.duration, state.zoom
    );
    text_unformatted(ctx, readout.as_str());

    // -----------------------------------------------------------------------
    // Layout geometry
    // -----------------------------------------------------------------------
    let avail = ctx.get_content_region_avail();
    let total_w = avail.x.max(180.0);
    let header_w = HEADER_WIDTH.min((total_w * 0.42).max(64.0));
    let canvas_w = (total_w - header_w).max(80.0);
    let lanes_count = state.tracks.len().max(1);
    let lanes_h = lanes_count as f32 * ROW_HEIGHT;
    let total_h = RULER_HEIGHT + lanes_h;

    let origin = ctx.get_cursor_screen_pos();
    let body_bb = Rect::from_pos_size(origin, Vec2::new(total_w, total_h));
    let header_bb = Rect::from_pos_size(
        Vec2::new(origin.x, origin.y + RULER_HEIGHT),
        Vec2::new(header_w, lanes_h),
    );
    let corner_bb = Rect::from_pos_size(origin, Vec2::new(header_w, RULER_HEIGHT));
    let canvas_x = origin.x + header_w;
    let ruler_bb = Rect::from_pos_size(Vec2::new(canvas_x, origin.y), Vec2::new(canvas_w, RULER_HEIGHT));
    let lanes_bb = Rect::from_pos_size(
        Vec2::new(canvas_x, origin.y + RULER_HEIGHT),
        Vec2::new(canvas_w, lanes_h),
    );
    let canvas_bb = Rect::from_pos_size(Vec2::new(canvas_x, origin.y), Vec2::new(canvas_w, total_h));

    let ruler_id = ctx.get_id_str("##timeline_ruler");
    let lanes_id = ctx.get_id_str("##timeline_lanes");
    let drag_kf_key = ctx.get_id_str("##timeline_drag_kf");

    ctx.item_size(Vec2::new(total_w, total_h), -1.0);
    ctx.item_add(ruler_bb, ruler_id);
    ctx.item_add(lanes_bb, lanes_id);

    // -----------------------------------------------------------------------
    // Interaction (ruler scrub, keyframe select/drag, wheel zoom, hotkeys)
    // -----------------------------------------------------------------------
    let behavior_flags = ButtonFlags::PRESSED_ON_CLICK | ButtonFlags::MOUSE_BUTTON_LEFT;
    let (_ruler_pressed, ruler_hovered, ruler_held) =
        button_behavior(ctx, ruler_bb, ruler_id, behavior_flags);
    let (_lanes_pressed, lanes_hovered, lanes_held) =
        button_behavior(ctx, lanes_bb, lanes_id, behavior_flags);

    let mouse_pos = ctx.io.mouse_pos;
    let hovered_kf = if (lanes_hovered || lanes_held) && !ruler_held {
        hit_test_keyframe(state, mouse_pos, canvas_x, canvas_w, lanes_bb.min.y)
    } else {
        None
    };

    if ruler_held {
        let t = x_to_time(mouse_pos.x, canvas_x, canvas_w, state.duration, state.zoom);
        state.set_playhead(t);
    }

    let mut dragging_kf = ctx.current_window().state_storage.get_bool(drag_kf_key, false);
    if lanes_held {
        let just_activated = ctx.active_id == lanes_id && ctx.active_id_is_just_activated;
        let mouse_t = x_to_time(mouse_pos.x, canvas_x, canvas_w, state.duration, state.zoom);
        if just_activated {
            if let Some(hit) = hit_test_keyframe(state, mouse_pos, canvas_x, canvas_w, lanes_bb.min.y)
            {
                state.selected = Some(hit);
                dragging_kf = true;
            } else {
                dragging_kf = false;
                state.set_playhead(mouse_t);
            }
        } else if dragging_kf {
            if let Some((t_idx, k_idx)) = state.selected {
                state.move_keyframe(t_idx, k_idx, mouse_t);
            }
        } else {
            state.set_playhead(mouse_t);
        }
    } else {
        dragging_kf = false;
    }
    ctx.current_window_mut()
        .state_storage
        .set_bool(drag_kf_key, dragging_kf);

    let wheel = ctx.io.mouse_wheel;
    if wheel != 0.0
        && ctx.io.key_ctrl
        && body_bb.contains(mouse_pos)
        && ctx.is_window_hovered(HoveredFlags::NONE)
    {
        let factor = if wheel > 0.0 { 1.15 } else { 1.0 / 1.15 };
        state.set_zoom(state.zoom * factor);
    }

    if ctx.is_window_focused(FocusedFlags::NONE) && !ctx.io.want_text_input {
        if ctx.io.is_key_pressed(Key::Space, false) {
            state.playing = !state.playing;
        }
        if ctx.io.is_key_pressed(Key::Delete, false) {
            state.remove_selected();
        }
    }

    // -----------------------------------------------------------------------
    // Colors
    // -----------------------------------------------------------------------
    let bg_col = im_col32(28, 30, 35, 255);
    let header_bg = im_col32(34, 37, 44, 255);
    let ruler_bg = im_col32(40, 44, 52, 255);
    let row_alt_bg = im_col32(33, 36, 42, 255);
    let row_sel_bg = im_col32(52, 68, 92, 110);
    let border_col = ctx.get_color_u32(Col::Border);
    let grid_major_col = im_col32(78, 84, 96, 175);
    let grid_minor_col = im_col32(54, 58, 68, 120);
    let text_col = ctx.get_color_u32(Col::Text);
    let text_dim_col = ctx.get_color_u32(Col::TextDisabled);
    let playhead_col = im_col32(255, 96, 96, 255);
    let selected_border_col = im_col32(255, 232, 128, 255);
    let hovered_border_col = im_col32(255, 255, 255, 255);
    let key_outline_dark = im_col32(14, 15, 18, 255);
    let font_size = ctx.fonts.font_size;

    let dl_idx = ctx.current_window().draw_list_idx;
    let dl = &mut ctx.draw_lists[dl_idx];
    let fonts = &ctx.fonts;

    // Backgrounds
    dl.add_rect_filled(body_bb.min, body_bb.max, bg_col);
    dl.add_rect_filled(corner_bb.min, corner_bb.max, header_bg);
    dl.add_rect_filled(header_bb.min, header_bb.max, header_bg);
    dl.add_rect_filled(ruler_bb.min, ruler_bb.max, ruler_bg);

    // Track row zebra striping and selection highlight
    let selected_track = state.selected.map(|(t, _)| t);
    for t_idx in 0..lanes_count {
        let y0 = lanes_bb.min.y + t_idx as f32 * ROW_HEIGHT;
        let y1 = y0 + ROW_HEIGHT;
        if selected_track == Some(t_idx) {
            dl.add_rect_filled(Vec2::new(origin.x, y0), Vec2::new(body_bb.max.x, y1), row_sel_bg);
        } else if t_idx % 2 == 1 {
            dl.add_rect_filled(Vec2::new(canvas_x, y0), Vec2::new(body_bb.max.x, y1), row_alt_bg);
        }
        dl.add_line(
            Vec2::new(origin.x, y1),
            Vec2::new(body_bb.max.x, y1),
            grid_minor_col,
            1.0,
        );
    }

    // Corner label
    dl.push_clip_rect(corner_bb.min, corner_bb.max, true);
    let corner_text_y = corner_bb.min.y + (RULER_HEIGHT - font_size) * 0.5;
    dl.add_text_with_atlas(fonts, Vec2::new(corner_bb.min.x + 8.0, corner_text_y), text_dim_col, "Tracks");
    dl.pop_clip_rect();

    // -----------------------------------------------------------------------
    // Ruler ticks & vertical grid lines
    // -----------------------------------------------------------------------
    let pps = pixels_per_second(canvas_w, state.duration, state.zoom);
    let major_step = ruler_tick_interval(pps);
    let minor_step = major_step * 0.25;
    let visible_end_time = x_to_time(canvas_bb.max.x, canvas_x, canvas_w, state.duration, state.zoom);
    let max_tick_time = visible_end_time.max(state.duration).min(
        (canvas_w / pps.max(1e-3)).max(0.0),
    );

    dl.push_clip_rect(canvas_bb.min, canvas_bb.max, true);

    if minor_step > 1e-4 {
        let max_minor_steps = ((max_tick_time / minor_step).ceil() as usize).min(2000);
        for i in 0..=max_minor_steps {
            let t = i as f32 * minor_step;
            if t > state.duration + minor_step * 0.01 {
                break;
            }
            let x = time_to_x(t, canvas_x, canvas_w, state.duration, state.zoom);
            if x > canvas_bb.max.x + 1.0 {
                break;
            }
            let is_major = i % 4 == 0;
            if is_major {
                dl.add_line(
                    Vec2::new(x, ruler_bb.min.y + 4.0),
                    Vec2::new(x, ruler_bb.max.y),
                    grid_major_col,
                    1.0,
                );
                dl.add_line(
                    Vec2::new(x, lanes_bb.min.y),
                    Vec2::new(x, lanes_bb.max.y),
                    im_col32(66, 72, 82, 110),
                    1.0,
                );
                let mut tick_lbl = StackFmt::<16>::new();
                if major_step < 1.0 {
                    let _ = write!(tick_lbl, "{:.2}s", t);
                } else {
                    let _ = write!(tick_lbl, "{:.1}s", t);
                }
                dl.add_text_with_atlas(
                    fonts,
                    Vec2::new(x + 3.0, ruler_bb.min.y + 3.0),
                    text_dim_col,
                    tick_lbl.as_str(),
                );
            } else {
                dl.add_line(
                    Vec2::new(x, ruler_bb.max.y - 6.0),
                    Vec2::new(x, ruler_bb.max.y),
                    grid_major_col,
                    1.0,
                );
                dl.add_line(
                    Vec2::new(x, lanes_bb.min.y),
                    Vec2::new(x, lanes_bb.max.y),
                    grid_minor_col,
                    1.0,
                );
            }
        }
    }

    // End-of-clip marker line
    let clip_end_x = time_to_x(state.duration, canvas_x, canvas_w, state.duration, state.zoom);
    if clip_end_x >= canvas_bb.min.x && clip_end_x <= canvas_bb.max.x {
        dl.add_line(
            Vec2::new(clip_end_x, ruler_bb.min.y),
            Vec2::new(clip_end_x, lanes_bb.max.y),
            im_col32(180, 140, 80, 190),
            1.5,
        );
    }

    // -----------------------------------------------------------------------
    // Keyframe span bars & diamond keyframes
    // -----------------------------------------------------------------------
    for (t_idx, track) in state.tracks.iter().enumerate() {
        let cy = lanes_bb.min.y + (t_idx as f32 + 0.5) * ROW_HEIGHT;

        if track.keyframes.len() >= 2 {
            let mut min_t = f32::MAX;
            let mut max_t = f32::MIN;
            for kf in &track.keyframes {
                if kf.time < min_t {
                    min_t = kf.time;
                }
                if kf.time > max_t {
                    max_t = kf.time;
                }
            }
            if min_t <= max_t {
                let x0 = time_to_x(min_t, canvas_x, canvas_w, state.duration, state.zoom);
                let x1 = time_to_x(max_t, canvas_x, canvas_w, state.duration, state.zoom);
                let span_col = with_alpha(track.color, 72);
                dl.add_rect_filled(Vec2::new(x0, cy - 2.0), Vec2::new(x1, cy + 2.0), span_col);
            }
        }

        for (k_idx, kf) in track.keyframes.iter().enumerate() {
            let cx = time_to_x(kf.time, canvas_x, canvas_w, state.duration, state.zoom);
            if cx < canvas_bb.min.x - KEY_HALF_SIZE_SELECTED
                || cx > canvas_bb.max.x + KEY_HALF_SIZE_SELECTED
            {
                continue;
            }
            let is_selected = state.selected == Some((t_idx, k_idx));
            let is_hovered = hovered_kf == Some((t_idx, k_idx));
            let half = if is_selected {
                KEY_HALF_SIZE_SELECTED
            } else {
                KEY_HALF_SIZE
            };
            let fill = if is_selected {
                im_col32(255, 224, 102, 255)
            } else {
                track.color
            };
            let outline = if is_selected {
                selected_border_col
            } else if is_hovered {
                hovered_border_col
            } else {
                key_outline_dark
            };
            let thickness = if is_selected || is_hovered { 1.5 } else { 1.0 };
            draw_diamond(dl, Vec2::new(cx, cy), half, fill, outline, thickness);
        }
    }

    // -----------------------------------------------------------------------
    // Draggable playhead line + inverted pentagon handle
    // -----------------------------------------------------------------------
    let playhead_x = time_to_x(state.playhead, canvas_x, canvas_w, state.duration, state.zoom);
    let head_col = if ruler_hovered || ruler_held {
        im_col32(255, 136, 136, 255)
    } else {
        playhead_col
    };
    let head_pts = [
        Vec2::new(playhead_x - 6.0, ruler_bb.min.y + 1.0),
        Vec2::new(playhead_x + 6.0, ruler_bb.min.y + 1.0),
        Vec2::new(playhead_x + 6.0, ruler_bb.max.y - 8.0),
        Vec2::new(playhead_x, ruler_bb.max.y),
        Vec2::new(playhead_x - 6.0, ruler_bb.max.y - 8.0),
    ];
    dl.add_line(
        Vec2::new(playhead_x, ruler_bb.max.y),
        Vec2::new(playhead_x, lanes_bb.max.y),
        head_col,
        1.5,
    );
    dl.add_convex_poly_filled(&head_pts, head_col);

    dl.pop_clip_rect();

    // -----------------------------------------------------------------------
    // Track headers (color swatch + name)
    // -----------------------------------------------------------------------
    dl.push_clip_rect(header_bb.min, header_bb.max, true);
    if state.tracks.is_empty() {
        let y = header_bb.min.y + (ROW_HEIGHT - font_size) * 0.5;
        dl.add_text_with_atlas(fonts, Vec2::new(header_bb.min.x + 8.0, y), text_dim_col, "(no tracks)");
    } else {
        for (t_idx, track) in state.tracks.iter().enumerate() {
            let y0 = header_bb.min.y + t_idx as f32 * ROW_HEIGHT;
            let swatch_alpha = im_col32_a(track.color).max(200);
            let swatch_col = with_alpha(track.color, swatch_alpha);
            dl.add_rect_filled(
                Vec2::new(header_bb.min.x + 1.0, y0 + 3.0),
                Vec2::new(header_bb.min.x + 5.0, y0 + ROW_HEIGHT - 3.0),
                swatch_col,
            );
            let text_y = y0 + (ROW_HEIGHT - font_size) * 0.5;
            dl.add_text_with_atlas(
                fonts,
                Vec2::new(header_bb.min.x + 10.0, text_y),
                text_col,
                track.name.as_str(),
            );
        }
    }
    dl.pop_clip_rect();

    // Dividers & outer frame
    dl.add_line(
        Vec2::new(canvas_x, origin.y),
        Vec2::new(canvas_x, body_bb.max.y),
        border_col,
        1.0,
    );
    dl.add_line(
        Vec2::new(origin.x, origin.y + RULER_HEIGHT),
        Vec2::new(body_bb.max.x, origin.y + RULER_HEIGHT),
        border_col,
        1.0,
    );
    dl.add_rect(body_bb.min, body_bb.max, border_col);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn sample_empty_and_single_keyframe() {
        let mut state = TimelineState::new(4.0);
        state.tracks.push(Track::new("Empty", im_col32(255, 0, 0, 255)));
        state.tracks.push(
            Track::new("Const", im_col32(0, 255, 0, 255))
                .with_keyframes(vec![Keyframe::new(2.0, 42.0)]),
        );

        assert!(approx_eq(state.sample_track(0, 0.0), 0.0));
        assert!(approx_eq(state.sample_track(0, 1.5), 0.0));
        assert!(approx_eq(state.sample_track(99, 1.0), 0.0));

        assert!(approx_eq(state.sample_track(1, -5.0), 42.0));
        assert!(approx_eq(state.sample_track(1, 2.0), 42.0));
        assert!(approx_eq(state.sample_track(1, 10.0), 42.0));
    }

    #[test]
    fn sample_linear_interpolation_and_clamping() {
        let mut state = TimelineState::new(4.0);
        // Push intentionally unsorted to confirm Track::sample stays robust.
        let mut track = Track::new("Pos", im_col32(100, 180, 255, 255));
        track.keyframes.push(Keyframe::new(3.0, 20.0));
        track.keyframes.push(Keyframe::new(1.0, 10.0));
        state.tracks.push(track);

        // Clamp before first and after last
        assert!(approx_eq(state.sample_track(0, 0.0), 10.0));
        assert!(approx_eq(state.sample_track(0, -1.0), 10.0));
        assert!(approx_eq(state.sample_track(0, 3.0), 20.0));
        assert!(approx_eq(state.sample_track(0, 9.0), 20.0));

        // Linear interpolation between 1.0s (10.0) and 3.0s (20.0)
        assert!(approx_eq(state.sample_track(0, 1.5), 12.5));
        assert!(approx_eq(state.sample_track(0, 2.0), 15.0));
        assert!(approx_eq(state.sample_track(0, 2.5), 17.5));
    }

    #[test]
    fn sample_duplicate_timestamp_no_nan() {
        let track = Track::new("Step", im_col32(255, 255, 255, 255)).with_keyframes(vec![
            Keyframe::new(1.0, 5.0),
            Keyframe::new(1.0, 9.0),
        ]);
        let v = track.sample(1.0);
        assert!(v.is_finite());
    }

    #[test]
    fn tick_advances_and_wraps() {
        let mut state = TimelineState::new(4.0);
        state.playhead = 1.0;

        // Paused: no advancement
        state.tick(0.5);
        assert!(approx_eq(state.playhead, 1.0));

        // Playing: normal advance and wrap
        state.playing = true;
        state.tick(1.5);
        assert!(approx_eq(state.playhead, 2.5));

        state.tick(2.0);
        assert!(approx_eq(state.playhead, 0.5));

        // Multi-cycle dt wraps cleanly into [0, duration)
        state.tick(9.0);
        assert!(approx_eq(state.playhead, 1.5));

        // Ignore negative and non-finite dt
        state.tick(-1.0);
        assert!(approx_eq(state.playhead, 1.5));
        state.tick(f32::NAN);
        assert!(approx_eq(state.playhead, 1.5));

        // Zero duration clamps to 0.0
        state.set_duration(0.0);
        assert!(approx_eq(state.playhead, 0.0));
        state.tick(1.0);
        assert!(approx_eq(state.playhead, 0.0));
    }

    #[test]
    fn set_playhead_and_zoom_clamp() {
        let mut state = TimelineState::new(5.0);
        state.set_playhead(-2.0);
        assert!(approx_eq(state.playhead, 0.0));
        state.set_playhead(99.0);
        assert!(approx_eq(state.playhead, 5.0));
        state.set_playhead(f32::NAN);
        assert!(approx_eq(state.playhead, 0.0));

        state.set_zoom(0.01);
        assert!(approx_eq(state.zoom, MIN_ZOOM));
        state.set_zoom(100.0);
        assert!(approx_eq(state.zoom, MAX_ZOOM));
        state.set_zoom(f32::INFINITY);
        assert!(approx_eq(state.zoom, 1.0));
    }

    #[test]
    fn add_keyframe_sorts_merges_and_clamps() {
        let mut state = TimelineState::new(5.0);
        state.tracks.push(Track::new("A", im_col32(255, 0, 0, 255)));

        assert_eq!(state.add_keyframe(5, 1.0, 1.0), None);

        assert_eq!(state.add_keyframe(0, 3.0, 30.0), Some(0));
        assert_eq!(state.add_keyframe(0, -1.0, 0.0), Some(0));
        assert_eq!(state.add_keyframe(0, 9.0, 50.0), Some(2));
        assert_eq!(state.selected, Some((0, 2)));

        let kfs = &state.tracks[0].keyframes;
        assert_eq!(kfs.len(), 3);
        assert!(approx_eq(kfs[0].time, 0.0));
        assert!(approx_eq(kfs[1].time, 3.0));
        assert!(approx_eq(kfs[2].time, 5.0));

        // Near-duplicate timestamp updates value in place
        assert_eq!(state.add_keyframe(0, 3.00005, 99.0), Some(1));
        assert_eq!(state.tracks[0].keyframes.len(), 3);
        assert!(approx_eq(state.tracks[0].keyframes[1].value, 99.0));
        assert_eq!(state.selected, Some((0, 1)));
    }

    #[test]
    fn remove_selected_and_remove_keyframe() {
        let mut state = TimelineState::new(5.0);
        state.tracks.push(
            Track::new("A", im_col32(0, 200, 255, 255)).with_keyframes(vec![
                Keyframe::new(0.0, 1.0),
                Keyframe::new(2.0, 2.0),
                Keyframe::new(4.0, 3.0),
            ]),
        );

        state.selected = Some((0, 2));
        // Removing an earlier keyframe shifts the selected index left by 1
        let removed_first = state.remove_keyframe(0, 0).expect("should remove idx 0");
        assert!(approx_eq(removed_first.value, 1.0));
        assert_eq!(state.selected, Some((0, 1)));

        let removed_sel = state.remove_selected().expect("should remove selected");
        assert!(approx_eq(removed_sel.value, 3.0));
        assert_eq!(state.selected, None);
        assert_eq!(state.remove_selected(), None);
        assert_eq!(state.tracks[0].keyframes.len(), 1);
    }

    #[test]
    fn move_keyframe_resorts_and_tracks_selection() {
        let mut state = TimelineState::new(5.0);
        state.tracks.push(
            Track::new("A", im_col32(100, 255, 100, 255)).with_keyframes(vec![
                Keyframe::new(1.0, 10.0),
                Keyframe::new(2.0, 20.0),
                Keyframe::new(4.0, 40.0),
            ]),
        );
        state.selected = Some((0, 0));

        let new_idx = state.move_keyframe(0, 0, 3.0).expect("move succeeds");
        assert_eq!(new_idx, 1);
        assert_eq!(state.selected, Some((0, 1)));
        assert!(approx_eq(state.tracks[0].keyframes[0].time, 2.0));
        assert!(approx_eq(state.tracks[0].keyframes[1].time, 3.0));
        assert!(approx_eq(state.tracks[0].keyframes[1].value, 10.0));
        assert!(approx_eq(state.tracks[0].keyframes[2].time, 4.0));
    }

    #[test]
    fn time_x_roundtrip_and_ruler_ticks() {
        let origin_x = 120.0;
        let width = 400.0;
        let duration = 5.0;
        let zoom = 1.5;

        let t = 2.25;
        let x = time_to_x(t, origin_x, width, duration, zoom);
        let back = x_to_time(x, origin_x, width, duration, zoom);
        assert!(approx_eq(back, t));

        // Out-of-bounds X clamps cleanly to [0.0, duration]
        assert!(approx_eq(x_to_time(-500.0, origin_x, width, duration, zoom), 0.0));
        assert!(approx_eq(x_to_time(5000.0, origin_x, width, duration, zoom), duration));

        let low = ruler_tick_interval(20.0);
        let high = ruler_tick_interval(600.0);
        assert!(low > high);
        assert!(high > 0.0);
    }

    #[test]
    fn draw_timeline_panel_smoke_test() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(900.0, 480.0);
        let mut state = TimelineState::new_demo();

        ctx.new_frame();
        ctx.begin("Timeline");
        draw_timeline_panel(&mut ctx, &mut state);
        ctx.end();

        let data = ctx.render();
        assert!(data.valid);
        assert!(!data.vertices.is_empty());
        assert!(!data.indices.is_empty());
    }
}
