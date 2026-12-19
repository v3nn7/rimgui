// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Extended `ImDrawListSplitter`, `ImDrawDataBuilder` layer flattening, and safe
//! `DrawCallbackId` command registry matching Dear ImGui's `imgui_draw.cpp`.
//!
//! This module complements [`crate::draw::DrawListSplitter`] without modifying
//! `crate::draw`:
//! - [`DrawListSplitterExt`] adds safe channel swapping, arbitrary permutation
//!   reordering, reversal, stable layer sorting, subset merging, optional
//!   command-coalescing barriers, and per-channel clip-rect / texture snapshots.
//! - [`DrawDataBuilder`] and [`FlattenedDrawBuffers`] mirror Dear ImGui's
//!   `ImDrawDataBuilder::FlattenIntoSingleLayer()` and build a flat
//!   [`DrawData`] buffer with optional `vtx_offset` preservation or direct
//!   index rebasing.
//! - [`DrawCallbackRegistry`] replaces raw C function pointers and
//!   `void* UserCallbackData` with generational [`DrawCallbackId`] handles and
//!   command-indexed [`DrawCallbackMarker`] barriers.

use core::fmt;

use crate::draw::{DrawCmd, DrawData, DrawList, Vertex};
use crate::types::{Rect, Vec2};

// ---------------------------------------------------------------------------
// Command coalescing & shared helpers
// ---------------------------------------------------------------------------

/// Returns `true` when two consecutive [`DrawCmd`] entries share the same render
/// state and may be merged into a single draw call (matching
/// `ImDrawListSplitter::Merge` in `imgui_draw.cpp`).
#[inline]
pub fn cmd_can_merge(prev: &DrawCmd, next: &DrawCmd) -> bool {
    prev.clip_rect == next.clip_rect
        && prev.texture_id == next.texture_id
        && prev.vtx_offset == next.vtx_offset
}

/// Appends `cmd` into `dst` after rebasing `idx_offset` by `base_idx`.
///
/// Zero-element commands are skipped. When `coalesce` is `true` and the
/// previous command matches `(clip_rect, texture_id, vtx_offset)`, its
/// `elem_count` is extended in place instead of emitting a new command.
#[inline]
pub fn append_merged_cmd(dst: &mut Vec<DrawCmd>, mut cmd: DrawCmd, base_idx: u32, coalesce: bool) {
    if cmd.elem_count == 0 {
        return;
    }
    cmd.idx_offset = cmd
        .idx_offset
        .checked_add(base_idx)
        .expect("DrawCmd idx_offset overflow");
    if coalesce
        && let Some(prev) = dst.last_mut()
        && cmd_can_merge(prev, &cmd)
    {
        prev.elem_count = prev
            .elem_count
            .checked_add(cmd.elem_count)
            .expect("DrawCmd elem_count overflow");
        return;
    }
    dst.push(cmd);
}

/// Scales every command's scissor rectangle by `fb_scale`, matching
/// `ImDrawData::ScaleClipRects`.
pub fn scale_clip_rects(commands: &mut [DrawCmd], fb_scale: Vec2) {
    for cmd in commands {
        cmd.clip_rect[0] *= fb_scale.x;
        cmd.clip_rect[1] *= fb_scale.y;
        cmd.clip_rect[2] *= fb_scale.x;
        cmd.clip_rect[3] *= fb_scale.y;
    }
}

/// Clamps every command's scissor rectangle so `min <= max` (prevents inverted
/// scissors in graphics backends when intersecting disjoint clip regions).
pub fn sanitize_clip_rects(commands: &mut [DrawCmd]) {
    for cmd in commands {
        if cmd.clip_rect[2] < cmd.clip_rect[0] {
            cmd.clip_rect[2] = cmd.clip_rect[0];
        }
        if cmd.clip_rect[3] < cmd.clip_rect[1] {
            cmd.clip_rect[3] = cmd.clip_rect[1];
        }
    }
}

// ---------------------------------------------------------------------------
// Per-channel snapshot & error types
// ---------------------------------------------------------------------------

/// Captured render-state and buffer-count snapshot for a single splitter
/// channel.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DrawChannelSnapshot {
    pub clip_rect: [f32; 4],
    pub texture_id: u64,
    pub vtx_offset: u32,
    pub cmd_count: usize,
    pub idx_count: usize,
}

impl Default for DrawChannelSnapshot {
    #[inline]
    fn default() -> Self {
        Self {
            clip_rect: Rect::FULLSCREEN.to_array(),
            texture_id: 0,
            vtx_offset: 0,
            cmd_count: 0,
            idx_count: 0,
        }
    }
}

impl DrawChannelSnapshot {
    /// Creates a snapshot with explicit header state and empty counts.
    #[inline]
    pub const fn new(clip_rect: [f32; 4], texture_id: u64, vtx_offset: u32) -> Self {
        Self {
            clip_rect,
            texture_id,
            vtx_offset,
            cmd_count: 0,
            idx_count: 0,
        }
    }

    /// Captures the live header state and buffer lengths of `draw_list`.
    #[inline]
    pub fn from_draw_list(draw_list: &DrawList) -> Self {
        let vtx_offset = draw_list.cmd_buffer.last().map_or(0, |cmd| cmd.vtx_offset);
        Self {
            clip_rect: draw_list.current_clip_rect().to_array(),
            texture_id: draw_list.current_texture_id(),
            vtx_offset,
            cmd_count: draw_list.cmd_buffer.len(),
            idx_count: draw_list.idx_buffer.len(),
        }
    }

    /// Returns the snapshotted scissor rectangle as a [`Rect`].
    #[inline]
    pub const fn clip_rect_value(&self) -> Rect {
        Rect::from_coords(
            self.clip_rect[0],
            self.clip_rect[1],
            self.clip_rect[2],
            self.clip_rect[3],
        )
    }

    /// Returns `true` when no indices were captured in this snapshot.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.idx_count == 0
    }
}

/// Stored buffers and metadata for a single channel inside
/// [`DrawListSplitterExt`].
#[derive(Clone, Debug, Default)]
pub struct DrawChannelExt {
    pub cmd_buffer: Vec<DrawCmd>,
    pub idx_buffer: Vec<u32>,
    pub snapshot: DrawChannelSnapshot,
    pub layer: i32,
    pub label: u32,
}

impl DrawChannelExt {
    /// Returns the total number of indices referenced by commands in this
    /// channel.
    #[inline]
    pub fn elem_count(&self) -> usize {
        self.cmd_buffer
            .iter()
            .map(|cmd| cmd.elem_count as usize)
            .sum()
    }

    /// Returns `true` when this channel holds no non-empty commands.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cmd_buffer.iter().all(|cmd| cmd.elem_count == 0)
    }

    /// Clears buffers and metadata while keeping allocated capacities.
    #[inline]
    pub fn clear(&mut self) {
        self.cmd_buffer.clear();
        self.idx_buffer.clear();
        self.snapshot = DrawChannelSnapshot::default();
        self.layer = 0;
        self.label = 0;
    }

    /// Clears buffers and releases heap memory owned by this channel.
    pub fn clear_free_memory(&mut self) {
        self.clear();
        self.cmd_buffer.shrink_to_fit();
        self.idx_buffer.shrink_to_fit();
    }
}

/// Errors returned by fallible [`DrawListSplitterExt`] operations.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SplitterError {
    /// `try_split` was called while the splitter already had more than 1 channel.
    AlreadySplit,
    /// `try_split` was called with `count == 0`.
    EmptyChannelCount,
    /// An operation required an active split (`channel_count() >= 1`).
    InvalidRange { start: usize, end: usize, count: usize },
    /// A channel index exceeded the active channel count.
    ChannelOutOfRange { idx: usize, count: usize },
    /// A permutation slice length did not match `channel_count()`.
    InvalidPermutationLength { expected: usize, got: usize },
    /// A permutation slice contained the same channel index more than once.
    DuplicateChannel { idx: usize },
}

impl fmt::Display for SplitterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::AlreadySplit => f.write_str("splitter is already split"),
            Self::EmptyChannelCount => f.write_str("channel count must be at least 1"),
            Self::InvalidRange { start, end, count } => {
                write!(f, "invalid channel range [{start}, {end}) for count {count}")
            }
            Self::ChannelOutOfRange { idx, count } => {
                write!(f, "channel index {idx} out of range for count {count}")
            }
            Self::InvalidPermutationLength { expected, got } => {
                write!(
                    f,
                    "permutation length mismatch: expected {expected}, got {got}"
                )
            }
            Self::DuplicateChannel { idx } => {
                write!(f, "duplicate channel index {idx} in permutation")
            }
        }
    }
}

impl core::error::Error for SplitterError {}

// ---------------------------------------------------------------------------
// DrawListSplitterExt (extended ImDrawListSplitter)
// ---------------------------------------------------------------------------

/// Extended 1:1 port of Dear ImGui's `ImDrawListSplitter` adding safe channel
/// swapping, reordering, layer sorting, subset merging, barrier-aware merging,
/// and per-channel clip-rect / texture snapshot tracking.
///
/// Channel buffers persist across frames: calling [`Self::clear`] resets the
/// logical split state without releasing vector capacities.
#[derive(Clone, Debug, Default)]
pub struct DrawListSplitterExt {
    current: usize,
    count: usize,
    channels: Vec<DrawChannelExt>,
}

impl DrawListSplitterExt {
    /// Creates an empty unsplit [`DrawListSplitterExt`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            current: 0,
            count: 1,
            channels: Vec::new(),
        }
    }

    /// Resets the logical split state while retaining channel capacities.
    #[inline]
    pub fn clear(&mut self) {
        self.current = 0;
        self.count = 1;
    }

    /// Clears all channel buffers and releases their heap allocations.
    pub fn clear_free_memory(&mut self) {
        for ch in &mut self.channels {
            ch.clear_free_memory();
        }
        self.channels.clear();
        self.channels.shrink_to_fit();
        self.current = 0;
        self.count = 1;
    }

    /// Returns the currently active channel index.
    #[inline]
    pub const fn current_channel(&self) -> usize {
        self.current
    }

    /// Returns the active channel count (`1` when not split).
    #[inline]
    pub const fn channel_count(&self) -> usize {
        self.count
    }

    /// Returns `true` when the draw list is currently split into 2+ channels.
    #[inline]
    pub const fn is_split(&self) -> bool {
        self.count > 1
    }

    /// Splits `draw_list` into `count` independent channels, panicking on
    /// invalid arguments (matching `ImDrawListSplitter::Split`).
    pub fn split(&mut self, draw_list: &mut DrawList, count: usize) {
        if let Err(err) = self.try_split(draw_list, count) {
            panic!("DrawListSplitterExt::split failed: {err}");
        }
    }

    /// Fallible version of [`Self::split`].
    pub fn try_split(&mut self, draw_list: &mut DrawList, count: usize) -> Result<(), SplitterError> {
        if count == 0 {
            return Err(SplitterError::EmptyChannelCount);
        }
        if self.current != 0 || self.count > 1 {
            return Err(SplitterError::AlreadySplit);
        }

        self.current = 0;
        self.count = count;

        if self.channels.len() < count {
            self.channels.resize_with(count, DrawChannelExt::default);
        }
        let base_snap = DrawChannelSnapshot::new(
            draw_list.current_clip_rect().to_array(),
            draw_list.current_texture_id(),
            draw_list.cmd_buffer.last().map_or(0, |cmd| cmd.vtx_offset),
        );
        for (i, ch) in self.channels.iter_mut().take(count).enumerate() {
            ch.clear();
            ch.layer = i as i32;
            ch.snapshot = base_snap;
        }

        // Preserve any pre-existing draw commands/indices on channel 0.
        self.channels[0].snapshot = DrawChannelSnapshot::from_draw_list(draw_list);
        Ok(())
    }

    /// Switches subsequent draw calls to channel `idx`, panicking if out of
    /// range (matching `ImDrawListSplitter::SetCurrentChannel`).
    pub fn set_current_channel(&mut self, draw_list: &mut DrawList, idx: usize) {
        if let Err(err) = self.try_set_current_channel(draw_list, idx) {
            panic!("DrawListSplitterExt::set_current_channel failed: {err}");
        }
    }

    /// Fallible version of [`Self::set_current_channel`].
    ///
    /// Saves the leaving channel's clip-rect/texture snapshot and ensures the
    /// entering channel ends with a command matching `draw_list`'s current
    /// header state without mutating `draw_list`'s internal clip/texture stacks.
    pub fn try_set_current_channel(
        &mut self,
        draw_list: &mut DrawList,
        idx: usize,
    ) -> Result<(), SplitterError> {
        if idx >= self.count {
            return Err(SplitterError::ChannelOutOfRange {
                idx,
                count: self.count,
            });
        }
        if self.current == idx {
            return Ok(());
        }

        self.flush_current_to_slot(draw_list);
        self.current = idx;
        self.load_current_from_slot(draw_list);
        Self::sync_tail_cmd_header(draw_list);
        Ok(())
    }

    /// Captures `draw_list`'s current clip rect, texture ID, and buffer counts
    /// into the active channel's snapshot.
    pub fn capture_snapshot(&mut self, draw_list: &DrawList) {
        if let Some(ch) = self.channels.get_mut(self.current) {
            ch.snapshot = DrawChannelSnapshot::from_draw_list(draw_list);
        }
    }

    /// Returns the snapshot for channel `idx` (live if `idx == current_channel()`).
    pub fn channel_snapshot(
        &self,
        draw_list: &DrawList,
        idx: usize,
    ) -> Option<DrawChannelSnapshot> {
        if idx >= self.count {
            return None;
        }
        if idx == self.current {
            Some(DrawChannelSnapshot::from_draw_list(draw_list))
        } else {
            self.channels.get(idx).map(|ch| ch.snapshot)
        }
    }

    /// Switches to channel `idx`, temporarily pushes its snapshotted clip rect
    /// and texture ID if they differ from `draw_list`'s active state, invokes
    /// `f`, and pops symmetrically on return.
    pub fn with_channel_snapshot<R, F>(
        &mut self,
        draw_list: &mut DrawList,
        idx: usize,
        f: F,
    ) -> Result<R, SplitterError>
    where
        F: FnOnce(&mut DrawList) -> R,
    {
        if idx >= self.count {
            return Err(SplitterError::ChannelOutOfRange {
                idx,
                count: self.count,
            });
        }
        let target_snap = if idx == self.current {
            DrawChannelSnapshot::from_draw_list(draw_list)
        } else {
            self.channels[idx].snapshot
        };

        self.try_set_current_channel(draw_list, idx)?;

        let current_clip = draw_list.current_clip_rect().to_array();
        let current_tex = draw_list.current_texture_id();
        let pushed_clip = target_snap.clip_rect != current_clip;
        let pushed_tex = target_snap.texture_id != current_tex;

        if pushed_clip {
            let r = target_snap.clip_rect_value();
            draw_list.push_clip_rect(r.min, r.max, false);
        }
        if pushed_tex {
            draw_list.push_texture_id(target_snap.texture_id);
        }

        let result = f(draw_list);

        if pushed_tex {
            draw_list.pop_texture_id();
        }
        if pushed_clip {
            draw_list.pop_clip_rect();
        }
        Ok(result)
    }

    /// Swaps the command buffers, index buffers, snapshots, layer priorities,
    /// and labels of channels `a` and `b`.
    ///
    /// If either `a` or `b` is the active channel, `current_channel()` remains
    /// at its slot index and holds the newly swapped-in channel contents.
    pub fn swap_channels(
        &mut self,
        draw_list: &mut DrawList,
        a: usize,
        b: usize,
    ) -> Result<(), SplitterError> {
        if a >= self.count {
            return Err(SplitterError::ChannelOutOfRange {
                idx: a,
                count: self.count,
            });
        }
        if b >= self.count {
            return Err(SplitterError::ChannelOutOfRange {
                idx: b,
                count: self.count,
            });
        }
        if a == b || self.count <= 1 {
            return Ok(());
        }

        let involves_current = a == self.current || b == self.current;
        if involves_current {
            self.flush_current_to_slot(draw_list);
        }
        self.channels.swap(a, b);
        if involves_current {
            self.load_current_from_slot(draw_list);
            Self::sync_tail_cmd_header(draw_list);
        }
        Ok(())
    }

    /// Reorders active channels according to `order` so that after returning,
    /// channel `new_idx` contains the previous channel `order[new_idx]`.
    ///
    /// `order` must be a valid permutation of `0..self.channel_count()`.
    /// [`Self::current_channel`] follows the previously active logical channel
    /// to its new slot index.
    pub fn reorder_channels(
        &mut self,
        draw_list: &mut DrawList,
        order: &[usize],
    ) -> Result<(), SplitterError> {
        if order.len() != self.count {
            return Err(SplitterError::InvalidPermutationLength {
                expected: self.count,
                got: order.len(),
            });
        }
        if self.count <= 1 {
            if let Some(&idx) = order.first()
                && idx != 0
            {
                return Err(SplitterError::ChannelOutOfRange { idx, count: 1 });
            }
            return Ok(());
        }

        let mut seen = vec![false; self.count];
        for &idx in order {
            if idx >= self.count {
                return Err(SplitterError::ChannelOutOfRange {
                    idx,
                    count: self.count,
                });
            }
            if seen[idx] {
                return Err(SplitterError::DuplicateChannel { idx });
            }
            seen[idx] = true;
        }

        self.apply_permutation(draw_list, order);
        Ok(())
    }

    /// Reverses the order of active channels (`0..channel_count()`).
    pub fn reverse_channels(&mut self, draw_list: &mut DrawList) {
        if self.count <= 1 {
            return;
        }
        let order: Vec<usize> = (0..self.count).rev().collect();
        self.apply_permutation(draw_list, &order);
    }

    /// Sets the layer sort priority for channel `idx` (lower merges first).
    pub fn set_channel_layer(&mut self, idx: usize, layer: i32) -> Result<(), SplitterError> {
        if idx >= self.count {
            return Err(SplitterError::ChannelOutOfRange {
                idx,
                count: self.count,
            });
        }
        if self.count == 1 && self.channels.is_empty() {
            self.channels.push(DrawChannelExt::default());
        }
        self.channels[idx].layer = layer;
        Ok(())
    }

    /// Returns the layer sort priority assigned to channel `idx`.
    #[inline]
    pub fn channel_layer(&self, idx: usize) -> Option<i32> {
        if idx >= self.count {
            return None;
        }
        self.channels.get(idx).map(|ch| ch.layer)
    }

    /// Sets a caller-defined label tag on channel `idx`.
    pub fn set_channel_label(&mut self, idx: usize, label: u32) -> Result<(), SplitterError> {
        if idx >= self.count {
            return Err(SplitterError::ChannelOutOfRange {
                idx,
                count: self.count,
            });
        }
        if self.count == 1 && self.channels.is_empty() {
            self.channels.push(DrawChannelExt::default());
        }
        self.channels[idx].label = label;
        Ok(())
    }

    /// Returns the caller-defined label tag on channel `idx`.
    #[inline]
    pub fn channel_label(&self, idx: usize) -> Option<u32> {
        if idx >= self.count {
            return None;
        }
        self.channels.get(idx).map(|ch| ch.label)
    }

    /// Stably sorts active channels by ascending [`DrawChannelExt::layer`],
    /// preserving original channel order for ties.
    pub fn sort_channels_by_layer(&mut self, draw_list: &mut DrawList) {
        if self.count <= 1 {
            return;
        }
        self.flush_current_to_slot(draw_list);
        let mut order: Vec<usize> = (0..self.count).collect();
        order.sort_by_key(|&idx| self.channels[idx].layer);
        self.apply_permutation_already_flushed(draw_list, &order);
    }

    /// Stably sorts active channels by a caller-supplied key function receiving
    /// `(channel_idx, snapshot, layer, label)`.
    pub fn sort_channels_by<F>(&mut self, draw_list: &mut DrawList, mut key_fn: F)
    where
        F: FnMut(usize, &DrawChannelSnapshot, i32, u32) -> i64,
    {
        if self.count <= 1 {
            return;
        }
        self.flush_current_to_slot(draw_list);
        let mut keyed: Vec<(i64, usize)> = (0..self.count)
            .map(|idx| {
                let ch = &self.channels[idx];
                (key_fn(idx, &ch.snapshot, ch.layer, ch.label), idx)
            })
            .collect();
        keyed.sort_by_key(|&(key, _)| key);
        let order: Vec<usize> = keyed.into_iter().map(|(_, idx)| idx).collect();
        self.apply_permutation_already_flushed(draw_list, &order);
    }

    /// Merges all active channels back into `draw_list` in ascending channel
    /// order with command coalescing enabled (matching
    /// `ImDrawListSplitter::Merge`).
    #[inline]
    pub fn merge(&mut self, draw_list: &mut DrawList) {
        self.merge_with_barrier(draw_list, true);
    }

    /// Merges all active channels back into `draw_list`, optionally disabling
    /// command coalescing across identical headers (useful for callback or
    /// debug boundaries).
    pub fn merge_with_barrier(&mut self, draw_list: &mut DrawList, coalesce: bool) {
        if self.count <= 1 {
            return;
        }
        self.flush_current_to_slot(draw_list);

        draw_list.cmd_buffer.clear();
        draw_list.idx_buffer.clear();

        let total_cmds: usize = self.channels[..self.count]
            .iter()
            .map(|c| c.cmd_buffer.len())
            .sum();
        let total_idxs: usize = self.channels[..self.count]
            .iter()
            .map(|c| c.idx_buffer.len())
            .sum();
        draw_list.cmd_buffer.reserve(total_cmds);
        draw_list.idx_buffer.reserve(total_idxs);

        for ch in self.channels.iter().take(self.count) {
            let base_idx = draw_list.idx_buffer.len() as u32;
            draw_list.idx_buffer.extend_from_slice(&ch.idx_buffer);
            for &cmd in &ch.cmd_buffer {
                append_merged_cmd(&mut draw_list.cmd_buffer, cmd, base_idx, coalesce);
            }
        }

        self.current = 0;
        self.count = 1;
    }

    /// Merges a contiguous subset of channels `[range_start, range_end)` into
    /// channel `range_start`, compacting subsequent channels downward so the
    /// splitter remains split across the reduced channel count.
    pub fn merge_subset(
        &mut self,
        draw_list: &mut DrawList,
        range_start: usize,
        range_end: usize,
        coalesce: bool,
    ) -> Result<(), SplitterError> {
        if range_start >= range_end || range_end > self.count {
            return Err(SplitterError::InvalidRange {
                start: range_start,
                end: range_end,
                count: self.count,
            });
        }
        let span = range_end - range_start;
        if span <= 1 {
            return Ok(());
        }

        self.flush_current_to_slot(draw_list);

        let mut merged_cmds = Vec::new();
        let mut merged_idxs = Vec::new();
        let total_cmds: usize = self.channels[range_start..range_end]
            .iter()
            .map(|c| c.cmd_buffer.len())
            .sum();
        let total_idxs: usize = self.channels[range_start..range_end]
            .iter()
            .map(|c| c.idx_buffer.len())
            .sum();
        merged_cmds.reserve(total_cmds);
        merged_idxs.reserve(total_idxs);

        for ch in &self.channels[range_start..range_end] {
            let base_idx = merged_idxs.len() as u32;
            merged_idxs.extend_from_slice(&ch.idx_buffer);
            for &cmd in &ch.cmd_buffer {
                append_merged_cmd(&mut merged_cmds, cmd, base_idx, coalesce);
            }
        }

        let target = &mut self.channels[range_start];
        target.cmd_buffer = merged_cmds;
        target.idx_buffer = merged_idxs;
        target.snapshot.cmd_count = target.cmd_buffer.len();
        target.snapshot.idx_count = target.idx_buffer.len();

        // Compact channels after `range_end` down right behind `range_start`.
        let remove_count = span - 1;
        for src in range_end..self.count {
            self.channels.swap(src - remove_count, src);
        }
        for cleared in &mut self.channels[(self.count - remove_count)..self.count] {
            cleared.clear();
        }
        self.count -= remove_count;

        // Keep `current` pointing at a valid slot covering the same stream.
        if self.current >= range_start && self.current < range_end {
            self.current = range_start;
        } else if self.current >= range_end {
            self.current -= remove_count;
        }
        debug_assert!(self.current < self.count);

        self.load_current_from_slot(draw_list);
        Self::sync_tail_cmd_header(draw_list);
        Ok(())
    }

    /// Returns the number of commands currently stored in channel `idx`.
    pub fn channel_cmd_count(&self, draw_list: &DrawList, idx: usize) -> usize {
        if idx >= self.count {
            return 0;
        }
        if idx == self.current {
            draw_list.cmd_buffer.len()
        } else {
            self.channels.get(idx).map_or(0, |ch| ch.cmd_buffer.len())
        }
    }

    /// Returns the number of indices currently stored in channel `idx`.
    pub fn channel_idx_count(&self, draw_list: &DrawList, idx: usize) -> usize {
        if idx >= self.count {
            return 0;
        }
        if idx == self.current {
            draw_list.idx_buffer.len()
        } else {
            self.channels.get(idx).map_or(0, |ch| ch.idx_buffer.len())
        }
    }

    /// Returns the summed `elem_count` across commands in channel `idx`.
    pub fn channel_elem_count(&self, draw_list: &DrawList, idx: usize) -> usize {
        if idx >= self.count {
            return 0;
        }
        if idx == self.current {
            draw_list
                .cmd_buffer
                .iter()
                .map(|cmd| cmd.elem_count as usize)
                .sum()
        } else {
            self.channels.get(idx).map_or(0, DrawChannelExt::elem_count)
        }
    }

    /// Returns the total command count across all active channels.
    pub fn total_cmd_count(&self, draw_list: &DrawList) -> usize {
        let mut total = 0;
        for idx in 0..self.count {
            total += self.channel_cmd_count(draw_list, idx);
        }
        total
    }

    /// Returns the total index count across all active channels.
    pub fn total_idx_count(&self, draw_list: &DrawList) -> usize {
        let mut total = 0;
        for idx in 0..self.count {
            total += self.channel_idx_count(draw_list, idx);
        }
        total
    }

    // Internal helpers

    fn flush_current_to_slot(&mut self, draw_list: &mut DrawList) {
        let ch = &mut self.channels[self.current];
        ch.snapshot = DrawChannelSnapshot::from_draw_list(draw_list);
        core::mem::swap(&mut draw_list.cmd_buffer, &mut ch.cmd_buffer);
        core::mem::swap(&mut draw_list.idx_buffer, &mut ch.idx_buffer);
    }

    fn load_current_from_slot(&mut self, draw_list: &mut DrawList) {
        let ch = &mut self.channels[self.current];
        core::mem::swap(&mut draw_list.cmd_buffer, &mut ch.cmd_buffer);
        core::mem::swap(&mut draw_list.idx_buffer, &mut ch.idx_buffer);
    }

    fn apply_permutation(&mut self, draw_list: &mut DrawList, order: &[usize]) {
        self.flush_current_to_slot(draw_list);
        self.apply_permutation_already_flushed(draw_list, order);
    }

    fn apply_permutation_already_flushed(&mut self, draw_list: &mut DrawList, order: &[usize]) {
        let mut extracted: Vec<Option<DrawChannelExt>> = self.channels[..self.count]
            .iter_mut()
            .map(|ch| Some(core::mem::take(ch)))
            .collect();
        let old_current = self.current;
        let mut new_current = old_current;
        for (new_idx, &old_idx) in order.iter().enumerate() {
            if old_idx == old_current {
                new_current = new_idx;
            }
            self.channels[new_idx] = extracted[old_idx]
                .take()
                .expect("validated permutation index");
        }
        self.current = new_current;
        self.load_current_from_slot(draw_list);
        Self::sync_tail_cmd_header(draw_list);
    }

    /// Mirrors `DrawList::on_changed_header` using only `DrawList`'s public API.
    fn sync_tail_cmd_header(draw_list: &mut DrawList) {
        let clip_rect = draw_list.current_clip_rect().to_array();
        let texture_id = draw_list.current_texture_id();
        let len = draw_list.cmd_buffer.len();
        if len == 0 {
            draw_list.add_draw_cmd();
            return;
        }
        let last = draw_list.cmd_buffer[len - 1];
        if last.elem_count != 0 {
            if last.clip_rect != clip_rect || last.texture_id != texture_id {
                draw_list.add_draw_cmd();
            }
            return;
        }
        if len >= 2 {
            let prev = draw_list.cmd_buffer[len - 2];
            if prev.clip_rect == clip_rect
                && prev.texture_id == texture_id
                && prev.vtx_offset == last.vtx_offset
            {
                draw_list.cmd_buffer.pop();
                return;
            }
        }
        let tail = &mut draw_list.cmd_buffer[len - 1];
        tail.clip_rect = clip_rect;
        tail.texture_id = texture_id;
    }
}

// ---------------------------------------------------------------------------
// ImDrawDataBuilder layer flattening
// ---------------------------------------------------------------------------

/// Default layer count matching Dear ImGui's `ImDrawDataBuilder::Layers[2]`.
pub const DEFAULT_DRAW_LAYER_COUNT: usize = 2;

/// Layer index for regular windows (`ImDrawDataBuilder::Layers[0]`).
pub const DRAW_LAYER_REGULAR: usize = 0;

/// Layer index for tooltips and foreground overlays
/// (`ImDrawDataBuilder::Layers[1]`).
pub const DRAW_LAYER_OVERLAY: usize = 1;

/// Per-source-list output range recorded while flattening draw lists into
/// [`FlattenedDrawBuffers`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrawListRange {
    pub source_list_idx: usize,
    pub vtx_start: usize,
    pub vtx_count: usize,
    pub idx_start: usize,
    pub idx_count: usize,
    pub cmd_start: usize,
    pub cmd_count: usize,
}

/// Reusable scratch buffers backing a flattened [`DrawData`] view.
#[derive(Clone, Debug, Default)]
pub struct FlattenedDrawBuffers {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub commands: Vec<DrawCmd>,
    pub ranges: Vec<DrawListRange>,
}

impl FlattenedDrawBuffers {
    /// Creates empty reusable flatten buffers.
    #[inline]
    pub const fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            commands: Vec::new(),
            ranges: Vec::new(),
        }
    }

    /// Clears all output buffers while preserving allocated capacities.
    #[inline]
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.commands.clear();
        self.ranges.clear();
    }

    /// Releases heap memory owned by these buffers.
    pub fn clear_free_memory(&mut self) {
        self.clear();
        self.vertices.shrink_to_fit();
        self.indices.shrink_to_fit();
        self.commands.shrink_to_fit();
        self.ranges.shrink_to_fit();
    }

    /// Scales all flattened command clip rectangles by `fb_scale`.
    #[inline]
    pub fn scale_clip_rects(&mut self, fb_scale: Vec2) {
        scale_clip_rects(&mut self.commands, fb_scale);
    }

    /// Wraps the current flattened buffers in a backend-agnostic [`DrawData`].
    #[inline]
    pub fn as_draw_data(
        &self,
        display_pos: [f32; 2],
        display_size: [f32; 2],
        framebuffer_scale: [f32; 2],
    ) -> DrawData<'_> {
        DrawData {
            valid: true,
            vertices: &self.vertices,
            indices: &self.indices,
            commands: &self.commands,
            display_pos,
            display_size,
            framebuffer_scale,
        }
    }
}

/// Safe index-based port of Dear ImGui's `ImDrawDataBuilder`.
///
/// Instead of storing raw `ImDrawList*` pointers, callers push integer indices
/// referencing an external slice of [`DrawList`]s into one or more layers.
/// [`Self::flatten_into_single_layer`] collapses all layers into layer `0` in
/// exact ascending layer order, matching `ImDrawDataBuilder::FlattenIntoSingleLayer`.
#[derive(Clone, Debug)]
pub struct DrawDataBuilder {
    layers: Vec<Vec<usize>>,
}

impl Default for DrawDataBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl DrawDataBuilder {
    /// Creates a builder with [`DEFAULT_DRAW_LAYER_COUNT`] (`2`) layers.
    #[inline]
    pub fn new() -> Self {
        Self::with_layer_count(DEFAULT_DRAW_LAYER_COUNT)
    }

    /// Creates a builder with at least `layer_count` layers (minimum `1`).
    pub fn with_layer_count(layer_count: usize) -> Self {
        let count = layer_count.max(1);
        Self {
            layers: (0..count).map(|_| Vec::new()).collect(),
        }
    }

    /// Clears all layer vectors while keeping allocated capacities.
    #[inline]
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }

    /// Clears all layer vectors and frees their heap memory.
    pub fn clear_free_memory(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
            layer.shrink_to_fit();
        }
        self.layers.truncate(DEFAULT_DRAW_LAYER_COUNT);
        self.layers.shrink_to_fit();
    }

    /// Returns the number of configured layers.
    #[inline]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Ensures at least `count` layers exist.
    pub fn ensure_layers(&mut self, count: usize) {
        if self.layers.len() < count {
            self.layers.resize_with(count, Vec::new);
        }
    }

    /// Appends `draw_list_idx` onto `layer`, growing the layer array if needed.
    #[inline]
    pub fn push_draw_list(&mut self, layer: usize, draw_list_idx: usize) {
        if layer >= self.layers.len() {
            self.layers.resize_with(layer + 1, Vec::new);
        }
        self.layers[layer].push(draw_list_idx);
    }

    /// Returns the list indices currently queued in `layer`.
    #[inline]
    pub fn layer_lists(&self, layer: usize) -> &[usize] {
        self.layers.get(layer).map_or(&[], Vec::as_slice)
    }

    /// Returns the total number of queued draw lists across all layers.
    #[inline]
    pub fn total_list_count(&self) -> usize {
        self.layers.iter().map(Vec::len).sum()
    }

    /// Returns the flattened layer `0` slice (after calling
    /// [`Self::flatten_into_single_layer`]).
    #[inline]
    pub fn flattened_lists(&self) -> &[usize] {
        self.layers.first().map_or(&[], Vec::as_slice)
    }

    /// Appends all entries from `layers[1..]` into `layers[0]` and clears the
    /// upper layers while preserving capacity (matching
    /// `ImDrawDataBuilder::FlattenIntoSingleLayer`).
    pub fn flatten_into_single_layer(&mut self) -> &[usize] {
        if self.layers.is_empty() {
            self.layers.push(Vec::new());
            return &self.layers[0];
        }
        let extra: usize = self.layers[1..].iter().map(Vec::len).sum();
        if extra > 0 {
            let (first, rest) = self.layers.split_at_mut(1);
            first[0].reserve(extra);
            for upper in rest {
                first[0].extend_from_slice(upper);
                upper.clear();
            }
        }
        &self.layers[0]
    }

    /// Flattens all queued layers into `scratch` and returns a [`DrawData`] view.
    ///
    /// - When `use_vtx_offset` is `false`, every index is rebased by
    ///   `base_vtx + cmd.vtx_offset` and output commands use `vtx_offset = 0`,
    ///   maximizing compatibility across backends and enabling coalescing across
    ///   adjacent draw lists.
    /// - When `use_vtx_offset` is `true`, indices are copied verbatim and
    ///   `cmd.vtx_offset` is rebased by `base_vtx` (matching
    ///   `ImDrawListFlags_AllowVtxOffset`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_draw_data<'a>(
        &mut self,
        lists: &[DrawList],
        scratch: &'a mut FlattenedDrawBuffers,
        display_pos: [f32; 2],
        display_size: [f32; 2],
        framebuffer_scale: [f32; 2],
        use_vtx_offset: bool,
        coalesce: bool,
    ) -> DrawData<'a> {
        let order = self.flatten_into_single_layer();
        flatten_draw_lists_into(lists, order, scratch, use_vtx_offset, coalesce);
        scratch.as_draw_data(display_pos, display_size, framebuffer_scale)
    }
}

/// Concatenates the draw lists identified by `order` into `scratch`.
pub fn flatten_draw_lists_into(
    lists: &[DrawList],
    order: &[usize],
    scratch: &mut FlattenedDrawBuffers,
    use_vtx_offset: bool,
    coalesce: bool,
) {
    scratch.clear();

    let mut total_vtx = 0usize;
    let mut total_idx = 0usize;
    let mut total_cmd = 0usize;
    for &list_idx in order {
        if let Some(list) = lists.get(list_idx) {
            total_vtx += list.vtx_buffer.len();
            total_idx += list.idx_buffer.len();
            total_cmd += list.cmd_buffer.len();
        }
    }
    scratch.vertices.reserve(total_vtx);
    scratch.indices.reserve(total_idx);
    scratch.commands.reserve(total_cmd);
    scratch.ranges.reserve(order.len());

    for &list_idx in order {
        let Some(list) = lists.get(list_idx) else {
            continue;
        };
        let vtx_start = scratch.vertices.len();
        let idx_start = scratch.indices.len();
        let cmd_start = scratch.commands.len();
        let base_vtx = u32::try_from(vtx_start).expect("flattened vertex buffer overflow");

        scratch.vertices.extend_from_slice(&list.vtx_buffer);

        for &cmd in &list.cmd_buffer {
            if cmd.elem_count == 0 {
                continue;
            }
            let src_start = cmd.idx_offset as usize;
            let src_end = src_start
                .saturating_add(cmd.elem_count as usize)
                .min(list.idx_buffer.len());
            if src_start >= src_end {
                continue;
            }
            let emitted_idx_start =
                u32::try_from(scratch.indices.len()).expect("flattened index buffer overflow");
            let actual_count = (src_end - src_start) as u32;

            let out_vtx_offset = if use_vtx_offset {
                scratch
                    .indices
                    .extend_from_slice(&list.idx_buffer[src_start..src_end]);
                base_vtx
                    .checked_add(cmd.vtx_offset)
                    .expect("flattened vtx_offset overflow")
            } else {
                let rebase = base_vtx
                    .checked_add(cmd.vtx_offset)
                    .expect("flattened index rebase overflow");
                scratch.indices.extend(
                    list.idx_buffer[src_start..src_end]
                        .iter()
                        .map(|&i| i.checked_add(rebase).expect("vertex index overflow")),
                );
                0
            };

            let out_cmd = DrawCmd {
                clip_rect: cmd.clip_rect,
                texture_id: cmd.texture_id,
                vtx_offset: out_vtx_offset,
                idx_offset: emitted_idx_start,
                elem_count: actual_count,
            };
            if coalesce
                && let Some(prev) = scratch.commands.last_mut()
                && cmd_can_merge(prev, &out_cmd)
            {
                prev.elem_count = prev
                    .elem_count
                    .checked_add(out_cmd.elem_count)
                    .expect("DrawCmd elem_count overflow");
                continue;
            }
            scratch.commands.push(out_cmd);
        }

        scratch.ranges.push(DrawListRange {
            source_list_idx: list_idx,
            vtx_start,
            vtx_count: scratch.vertices.len() - vtx_start,
            idx_start,
            idx_count: scratch.indices.len() - idx_start,
            cmd_start,
            cmd_count: scratch.commands.len() - cmd_start,
        });
    }
}

// ---------------------------------------------------------------------------
// Safe DrawCallbackId command registry
// ---------------------------------------------------------------------------

/// Generational opaque handle replacing Dear ImGui's raw `ImDrawCallback`
/// function pointer.
///
/// The upper 32 bits store a non-zero generation (`1..u32::MAX`) and the lower
/// 32 bits store the slot index (`0..u32::MAX`), guaranteeing valid handles
/// never collide with [`Self::NONE`] or [`Self::RESET_RENDER_STATE`].
#[derive(Copy, Clone, Debug, Default, Eq, Hash, PartialEq)]
pub struct DrawCallbackId(u64);

impl DrawCallbackId {
    /// Null callback sentinel (no callback).
    pub const NONE: Self = Self(0);

    /// Sentinel matching Dear ImGui's `ImDrawCallback_ResetRenderState`.
    pub const RESET_RENDER_STATE: Self = Self(u64::MAX);

    #[inline]
    const fn from_parts(generation: u32, slot: u32) -> Self {
        Self(((generation as u64) << 32) | (slot as u64))
    }

    #[inline]
    const fn generation(self) -> u32 {
        (self.0 >> 32) as u32
    }

    #[inline]
    const fn slot_index(self) -> usize {
        (self.0 & 0xFFFF_FFFF) as usize
    }

    /// Returns the packed 64-bit representation.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Returns `true` if this handle is [`Self::NONE`].
    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == Self::NONE.0
    }

    /// Returns `true` if this handle is [`Self::RESET_RENDER_STATE`].
    #[inline]
    pub const fn is_reset_render_state(self) -> bool {
        self.0 == Self::RESET_RENDER_STATE.0
    }
}

/// Discriminated callback payload stored in a [`DrawCallbackMarker`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DrawCallbackKind {
    /// Matches `ImDrawCallback_ResetRenderState`.
    ResetRenderState,
    /// Invokes the registered handler identified by `id` with per-record
    /// `user_tag`.
    Custom { id: DrawCallbackId, user_tag: u64 },
}

/// Command-indexed callback barrier recorded alongside a [`DrawList`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DrawCallbackMarker {
    /// Index in `draw_list.cmd_buffer` before which this callback fires.
    pub cmd_index: usize,
    pub kind: DrawCallbackKind,
    pub clip_rect: [f32; 4],
    pub texture_id: u64,
}

/// Read-only context passed to a registered callback handler when executed.
pub struct DrawCallbackContext<'a> {
    pub callback_id: DrawCallbackId,
    pub user_tag: u64,
    pub clip_rect: [f32; 4],
    pub texture_id: u64,
    pub draw_list: Option<&'a DrawList>,
    pub cmd: Option<&'a DrawCmd>,
}

type DrawCallbackFn = Box<dyn FnMut(&DrawCallbackContext<'_>)>;

struct CallbackSlot {
    generation: u32,
    user_tag: u64,
    call_count: u64,
    handler: Option<DrawCallbackFn>,
}

impl CallbackSlot {
    const fn empty(generation: u32) -> Self {
        Self {
            generation,
            user_tag: 0,
            call_count: 0,
            handler: None,
        }
    }
}

/// Returns `true` if any marker in `markers` sits on `cmd_index`, signaling
/// that command coalescing must not merge across this boundary.
#[inline]
pub fn has_callback_barrier(markers: &[DrawCallbackMarker], cmd_index: usize) -> bool {
    markers.iter().any(|m| m.cmd_index == cmd_index)
}

/// Safe, arena-backed callback registry replacing `ImDrawCmd::UserCallback`
/// and `UserCallbackData` with zero `unsafe` and zero `Rc<RefCell<...>>`.
///
/// Handlers are temporarily taken out of their slot during invocation, so
/// execution is completely alias-free while preserving exact call counts and
/// generational handle validation.
pub struct DrawCallbackRegistry {
    slots: Vec<CallbackSlot>,
    free_list: Vec<usize>,
    markers: Vec<DrawCallbackMarker>,
    reset_render_state_count: u64,
    next_gen: u32,
}

impl Default for DrawCallbackRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DrawCallbackRegistry {
    /// Creates an empty [`DrawCallbackRegistry`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
            markers: Vec::new(),
            reset_render_state_count: 0,
            next_gen: 1,
        }
    }

    fn alloc_generation(&mut self) -> u32 {
        let g = self.next_gen;
        self.next_gen = if self.next_gen >= u32::MAX - 1 {
            1
        } else {
            self.next_gen + 1
        };
        g
    }

    /// Clears recorded command markers without unregistering callbacks.
    #[inline]
    pub fn clear_markers(&mut self) {
        self.markers.clear();
    }

    /// Clears all markers and unregisters all callbacks, bumping generations so
    /// previously issued handles become invalid.
    pub fn clear(&mut self) {
        self.markers.clear();
        self.free_list.clear();
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            slot.handler = None;
            slot.user_tag = 0;
            slot.call_count = 0;
            slot.generation = if slot.generation >= u32::MAX - 1 {
                1
            } else {
                slot.generation + 1
            };
            self.free_list.push(idx);
        }
        self.reset_render_state_count = 0;
    }

    /// Clears all state and releases heap allocations.
    pub fn clear_free_memory(&mut self) {
        self.markers.clear();
        self.markers.shrink_to_fit();
        self.slots.clear();
        self.slots.shrink_to_fit();
        self.free_list.clear();
        self.free_list.shrink_to_fit();
        self.reset_render_state_count = 0;
    }

    /// Registers `callback` with a default `user_tag` and returns its
    /// generational [`DrawCallbackId`].
    pub fn register<F>(&mut self, user_tag: u64, callback: F) -> DrawCallbackId
    where
        F: FnMut(&DrawCallbackContext<'_>) + 'static,
    {
        let generation = self.alloc_generation();
        let boxed: DrawCallbackFn = Box::new(callback);
        if let Some(slot_idx) = self.free_list.pop() {
            let slot = &mut self.slots[slot_idx];
            slot.generation = generation;
            slot.user_tag = user_tag;
            slot.call_count = 0;
            slot.handler = Some(boxed);
            return DrawCallbackId::from_parts(generation, slot_idx as u32);
        }
        assert!(
            self.slots.len() < u32::MAX as usize,
            "DrawCallbackRegistry slot capacity exhausted"
        );
        let slot_idx = self.slots.len();
        let mut slot = CallbackSlot::empty(generation);
        slot.user_tag = user_tag;
        slot.handler = Some(boxed);
        self.slots.push(slot);
        DrawCallbackId::from_parts(generation, slot_idx as u32)
    }

    /// Unregisters `id`, invalidating future invocations and markers referring
    /// to it. Returns `true` if the handle was active.
    pub fn unregister(&mut self, id: DrawCallbackId) -> bool {
        if id.is_none() || id.is_reset_render_state() {
            return false;
        }
        let slot_idx = id.slot_index();
        let Some(slot) = self.slots.get_mut(slot_idx) else {
            return false;
        };
        if slot.generation != id.generation() || slot.handler.is_none() {
            return false;
        }
        slot.handler = None;
        slot.user_tag = 0;
        slot.generation = if slot.generation >= u32::MAX - 1 {
            1
        } else {
            slot.generation + 1
        };
        self.free_list.push(slot_idx);
        true
    }

    /// Returns `true` if `id` refers to a currently registered callback.
    #[inline]
    pub fn is_valid(&self, id: DrawCallbackId) -> bool {
        if id.is_none() || id.is_reset_render_state() {
            return false;
        }
        self.slots
            .get(id.slot_index())
            .is_some_and(|slot| slot.generation == id.generation() && slot.handler.is_some())
    }

    /// Returns the number of currently registered callbacks.
    #[inline]
    pub fn active_count(&self) -> usize {
        self.slots.len().saturating_sub(self.free_list.len())
    }

    /// Returns the default `user_tag` stored when `id` was registered.
    #[inline]
    pub fn user_tag(&self, id: DrawCallbackId) -> Option<u64> {
        if !self.is_valid(id) {
            return None;
        }
        Some(self.slots[id.slot_index()].user_tag)
    }

    /// Returns how many times `id` has been invoked.
    #[inline]
    pub fn call_count(&self, id: DrawCallbackId) -> Option<u64> {
        if !self.is_valid(id) {
            return None;
        }
        Some(self.slots[id.slot_index()].call_count)
    }

    /// Returns total number of [`DrawCallbackId::RESET_RENDER_STATE`] markers
    /// executed by this registry.
    #[inline]
    pub const fn reset_render_state_count(&self) -> u64 {
        self.reset_render_state_count
    }

    /// Records a callback marker into `draw_list` (mirroring
    /// `ImDrawList::AddCallback`).
    ///
    /// If the trailing command in `draw_list.cmd_buffer` already contains
    /// geometry (`elem_count > 0`), a fresh command is pushed so the callback
    /// fires strictly between prior and subsequent geometry.
    pub fn record_callback(
        &mut self,
        draw_list: &mut DrawList,
        id: DrawCallbackId,
        user_tag: u64,
    ) -> bool {
        if id.is_reset_render_state() {
            self.record_reset_render_state(draw_list);
            return true;
        }
        if !self.is_valid(id) {
            return false;
        }
        let cmd_index = Self::prepare_marker_cmd_index(draw_list);
        self.markers.push(DrawCallbackMarker {
            cmd_index,
            kind: DrawCallbackKind::Custom { id, user_tag },
            clip_rect: draw_list.current_clip_rect().to_array(),
            texture_id: draw_list.current_texture_id(),
        });
        true
    }

    /// Records an `ImDrawCallback_ResetRenderState` barrier in `draw_list`.
    pub fn record_reset_render_state(&mut self, draw_list: &mut DrawList) {
        let cmd_index = Self::prepare_marker_cmd_index(draw_list);
        self.markers.push(DrawCallbackMarker {
            cmd_index,
            kind: DrawCallbackKind::ResetRenderState,
            clip_rect: draw_list.current_clip_rect().to_array(),
            texture_id: draw_list.current_texture_id(),
        });
    }

    fn prepare_marker_cmd_index(draw_list: &mut DrawList) -> usize {
        match draw_list.cmd_buffer.last() {
            None => {
                draw_list.add_draw_cmd();
                0
            }
            Some(last) if last.elem_count != 0 => {
                draw_list.add_draw_cmd();
                draw_list.cmd_buffer.len() - 1
            }
            Some(_) => draw_list.cmd_buffer.len() - 1,
        }
    }

    /// Returns all recorded markers in insertion order.
    #[inline]
    pub fn markers(&self) -> &[DrawCallbackMarker] {
        &self.markers
    }

    /// Iterates over all recorded markers attached to `cmd_index`.
    #[inline]
    pub fn markers_for_cmd(&self, cmd_index: usize) -> impl Iterator<Item = &DrawCallbackMarker> {
        self.markers.iter().filter(move |m| m.cmd_index == cmd_index)
    }

    /// Invokes callback `id` directly using its registered default `user_tag`.
    pub fn invoke_callback(
        &mut self,
        id: DrawCallbackId,
        draw_list: Option<&DrawList>,
        cmd: Option<&DrawCmd>,
    ) -> bool {
        if id.is_reset_render_state() {
            self.reset_render_state_count += 1;
            return true;
        }
        let default_tag = match self.user_tag(id) {
            Some(tag) => tag,
            None => return false,
        };
        let clip_rect = cmd
            .map(|c| c.clip_rect)
            .or_else(|| draw_list.map(|dl| dl.current_clip_rect().to_array()))
            .unwrap_or_else(|| Rect::FULLSCREEN.to_array());
        let texture_id = cmd
            .map(|c| c.texture_id)
            .or_else(|| draw_list.map(DrawList::current_texture_id))
            .unwrap_or(0);
        self.invoke_with_context(id, default_tag, clip_rect, texture_id, draw_list, cmd)
    }

    /// Executes the single marker at `marker_idx` against `draw_list`.
    pub fn execute_marker(
        &mut self,
        marker_idx: usize,
        draw_list: &DrawList,
    ) -> Option<DrawCallbackKind> {
        let marker = *self.markers.get(marker_idx)?;
        let cmd = draw_list.cmd_buffer.get(marker.cmd_index);
        match marker.kind {
            DrawCallbackKind::ResetRenderState => {
                self.reset_render_state_count += 1;
                Some(marker.kind)
            }
            DrawCallbackKind::Custom { id, user_tag } => {
                if self.invoke_with_context(
                    id,
                    user_tag,
                    marker.clip_rect,
                    marker.texture_id,
                    Some(draw_list),
                    cmd,
                ) {
                    Some(marker.kind)
                } else {
                    None
                }
            }
        }
    }

    /// Executes all recorded markers in insertion order against `draw_list`.
    /// Returns `(custom_callbacks_invoked, reset_render_state_count)`.
    pub fn execute_all_for_list(&mut self, draw_list: &DrawList) -> (usize, usize) {
        let mut custom_count = 0usize;
        let mut reset_count = 0usize;
        for idx in 0..self.markers.len() {
            match self.execute_marker(idx, draw_list) {
                Some(DrawCallbackKind::Custom { .. }) => custom_count += 1,
                Some(DrawCallbackKind::ResetRenderState) => reset_count += 1,
                None => {}
            }
        }
        (custom_count, reset_count)
    }

    fn invoke_with_context(
        &mut self,
        id: DrawCallbackId,
        user_tag: u64,
        clip_rect: [f32; 4],
        texture_id: u64,
        draw_list: Option<&DrawList>,
        cmd: Option<&DrawCmd>,
    ) -> bool {
        let slot_idx = id.slot_index();
        let Some(slot) = self.slots.get_mut(slot_idx) else {
            return false;
        };
        if slot.generation != id.generation() {
            return false;
        }
        let Some(mut handler) = slot.handler.take() else {
            return false;
        };

        let ctx = DrawCallbackContext {
            callback_id: id,
            user_tag,
            clip_rect,
            texture_id,
            draw_list,
            cmd,
        };
        handler(&ctx);

        let slot = &mut self.slots[slot_idx];
        if slot.generation == id.generation() {
            slot.call_count += 1;
            slot.handler = Some(handler);
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{IM_COL32_WHITE, im_col32};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn make_list() -> DrawList {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        dl
    }

    fn emit_rect(dl: &mut DrawList, x: f32, col: u32) {
        dl.add_rect_filled(Vec2::new(x, 0.0), Vec2::new(x + 10.0, 10.0), col);
    }

    fn first_color_of_cmd(dl: &DrawList, cmd: &DrawCmd) -> u32 {
        let idx = dl.idx_buffer[cmd.idx_offset as usize] as usize + cmd.vtx_offset as usize;
        dl.vtx_buffer[idx].col
    }

    fn assert_indices_valid(dl: &DrawList) {
        for cmd in &dl.cmd_buffer {
            let start = cmd.idx_offset as usize;
            let end = start + cmd.elem_count as usize;
            assert!(end <= dl.idx_buffer.len());
            for &i in &dl.idx_buffer[start..end] {
                assert!((i as usize + cmd.vtx_offset as usize) < dl.vtx_buffer.len());
            }
        }
    }

    #[test]
    fn splitter_split_merge_and_coalesce() {
        let mut dl = make_list();
        let mut sp = DrawListSplitterExt::new();
        let red = im_col32(255, 0, 0, 255);
        let green = im_col32(0, 255, 0, 255);
        let blue = im_col32(0, 0, 255, 255);

        sp.split(&mut dl, 3);
        assert!(sp.is_split());
        assert_eq!(sp.channel_count(), 3);

        sp.set_current_channel(&mut dl, 2);
        emit_rect(&mut dl, 20.0, blue);
        sp.set_current_channel(&mut dl, 0);
        emit_rect(&mut dl, 0.0, red);
        sp.set_current_channel(&mut dl, 1);
        emit_rect(&mut dl, 10.0, green);

        assert_eq!(sp.total_idx_count(&dl), 18);
        sp.merge(&mut dl);

        assert!(!sp.is_split());
        assert_eq!(sp.current_channel(), 0);
        assert_eq!(dl.cmd_buffer.len(), 1);
        assert_eq!(dl.cmd_buffer[0].elem_count, 18);
        assert_indices_valid(&dl);
        let c0 = dl.vtx_buffer[dl.idx_buffer[0] as usize].col;
        let c1 = dl.vtx_buffer[dl.idx_buffer[6] as usize].col;
        let c2 = dl.vtx_buffer[dl.idx_buffer[12] as usize].col;
        assert_eq!((c0, c1, c2), (red, green, blue));
    }

    #[test]
    fn splitter_error_conditions() {
        let mut dl = make_list();
        let mut sp = DrawListSplitterExt::new();

        assert_eq!(sp.try_split(&mut dl, 0), Err(SplitterError::EmptyChannelCount));
        sp.try_split(&mut dl, 2).unwrap();
        assert_eq!(sp.try_split(&mut dl, 2), Err(SplitterError::AlreadySplit));
        assert_eq!(
            sp.try_set_current_channel(&mut dl, 2),
            Err(SplitterError::ChannelOutOfRange { idx: 2, count: 2 })
        );
        assert_eq!(
            sp.reorder_channels(&mut dl, &[0]),
            Err(SplitterError::InvalidPermutationLength {
                expected: 2,
                got: 1
            })
        );
        assert_eq!(
            sp.reorder_channels(&mut dl, &[0, 0]),
            Err(SplitterError::DuplicateChannel { idx: 0 })
        );
        assert_eq!(
            sp.reorder_channels(&mut dl, &[0, 5]),
            Err(SplitterError::ChannelOutOfRange { idx: 5, count: 2 })
        );
        assert_eq!(
            sp.swap_channels(&mut dl, 0, 3),
            Err(SplitterError::ChannelOutOfRange { idx: 3, count: 2 })
        );
        assert_eq!(
            sp.merge_subset(&mut dl, 1, 1, true),
            Err(SplitterError::InvalidRange {
                start: 1,
                end: 1,
                count: 2
            })
        );
    }

    #[test]
    fn splitter_swap_channels_including_active() {
        let mut dl = make_list();
        let mut sp = DrawListSplitterExt::new();
        let c0 = im_col32(10, 0, 0, 255);
        let c1 = im_col32(0, 20, 0, 255);
        let c2 = im_col32(0, 0, 30, 255);

        sp.split(&mut dl, 3);
        sp.set_current_channel(&mut dl, 0);
        emit_rect(&mut dl, 0.0, c0);
        sp.set_current_channel(&mut dl, 1);
        emit_rect(&mut dl, 10.0, c1);
        sp.set_current_channel(&mut dl, 2);
        emit_rect(&mut dl, 20.0, c2);

        // Swap active channel 2 with channel 0, then self-swap.
        sp.swap_channels(&mut dl, 2, 0).unwrap();
        sp.swap_channels(&mut dl, 1, 1).unwrap();
        assert_eq!(sp.current_channel(), 2);

        sp.merge_with_barrier(&mut dl, false);
        assert_eq!(dl.cmd_buffer.len(), 3);
        assert_eq!(first_color_of_cmd(&dl, &dl.cmd_buffer[0]), c2);
        assert_eq!(first_color_of_cmd(&dl, &dl.cmd_buffer[1]), c1);
        assert_eq!(first_color_of_cmd(&dl, &dl.cmd_buffer[2]), c0);
    }

    #[test]
    fn splitter_reorder_reverse_and_layer_sort_stable() {
        let mut dl = make_list();
        let mut sp = DrawListSplitterExt::new();
        let cols = [
            im_col32(1, 0, 0, 255),
            im_col32(2, 0, 0, 255),
            im_col32(3, 0, 0, 255),
            im_col32(4, 0, 0, 255),
        ];

        sp.split(&mut dl, 4);
        for (i, &c) in cols.iter().enumerate() {
            sp.set_current_channel(&mut dl, i);
            emit_rect(&mut dl, i as f32 * 10.0, c);
            sp.set_channel_label(i, (100 + i) as u32).unwrap();
        }
        // Active is channel 3; reorder puts old 3 at slot 1.
        sp.reorder_channels(&mut dl, &[2, 3, 0, 1]).unwrap();
        assert_eq!(sp.current_channel(), 1);
        assert_eq!(sp.channel_label(0), Some(102));
        assert_eq!(sp.channel_label(1), Some(103));
        assert_eq!(sp.channel_label(2), Some(100));
        assert_eq!(sp.channel_label(3), Some(101));

        sp.reverse_channels(&mut dl);
        assert_eq!(sp.current_channel(), 2);
        assert_eq!(sp.channel_label(0), Some(101));

        // Stable sort by layer: ties keep current relative order.
        sp.set_channel_layer(0, 5).unwrap();
        sp.set_channel_layer(1, -1).unwrap();
        sp.set_channel_layer(2, 5).unwrap();
        sp.set_channel_layer(3, -1).unwrap();
        sp.sort_channels_by_layer(&mut dl);
        assert_eq!(sp.channel_label(0), Some(100)); // was slot 1 (layer -1)
        assert_eq!(sp.channel_label(1), Some(102)); // was slot 3 (layer -1)
        assert_eq!(sp.channel_label(2), Some(101)); // was slot 0 (layer 5)
        assert_eq!(sp.channel_label(3), Some(103)); // was slot 2 (layer 5)
        assert_eq!(sp.current_channel(), 3);

        // Sort descending by label.
        sp.sort_channels_by(&mut dl, |_, _, _, label| -(label as i64));
        sp.merge_with_barrier(&mut dl, false);
        assert_eq!(first_color_of_cmd(&dl, &dl.cmd_buffer[0]), cols[3]);
        assert_eq!(first_color_of_cmd(&dl, &dl.cmd_buffer[1]), cols[2]);
        assert_eq!(first_color_of_cmd(&dl, &dl.cmd_buffer[2]), cols[1]);
        assert_eq!(first_color_of_cmd(&dl, &dl.cmd_buffer[3]), cols[0]);
    }

    #[test]
    fn splitter_channel_snapshot_scoped_restore() {
        let mut dl = make_list();
        let mut sp = DrawListSplitterExt::new();
        let clip_a = [10.0, 20.0, 100.0, 200.0];
        let clip_b = [30.0, 40.0, 300.0, 400.0];

        sp.split(&mut dl, 2);
        dl.push_clip_rect(Vec2::new(clip_a[0], clip_a[1]), Vec2::new(clip_a[2], clip_a[3]), false);
        dl.push_texture_id(42);
        emit_rect(&mut dl, 0.0, IM_COL32_WHITE);
        sp.capture_snapshot(&dl);

        sp.set_current_channel(&mut dl, 1);
        dl.push_clip_rect(Vec2::new(clip_b[0], clip_b[1]), Vec2::new(clip_b[2], clip_b[3]), false);
        dl.push_texture_id(99);
        emit_rect(&mut dl, 10.0, IM_COL32_WHITE);

        let snap0 = sp.channel_snapshot(&dl, 0).unwrap();
        assert_eq!(snap0.clip_rect, clip_a);
        assert_eq!(snap0.texture_id, 42);
        assert_eq!(snap0.idx_count, 6);

        let observed = sp
            .with_channel_snapshot(&mut dl, 0, |list| {
                (list.current_clip_rect().to_array(), list.current_texture_id())
            })
            .unwrap();
        assert_eq!(observed, (clip_a, 42));
        // Outer stacks are restored symmetrically.
        assert_eq!(dl.current_clip_rect().to_array(), clip_b);
        assert_eq!(dl.current_texture_id(), 99);

        dl.pop_texture_id();
        dl.pop_clip_rect();
        dl.pop_texture_id();
        dl.pop_clip_rect();
        sp.merge(&mut dl);
        assert_indices_valid(&dl);
    }

    #[test]
    fn splitter_merge_subset_compacts_remaining() {
        let mut dl = make_list();
        let mut sp = DrawListSplitterExt::new();
        let cols = [
            im_col32(10, 0, 0, 255),
            im_col32(20, 0, 0, 255),
            im_col32(30, 0, 0, 255),
            im_col32(40, 0, 0, 255),
        ];

        sp.split(&mut dl, 4);
        for (i, &c) in cols.iter().enumerate() {
            sp.set_current_channel(&mut dl, i);
            emit_rect(&mut dl, i as f32 * 12.0, c);
        }

        // Merge channels [1, 3) into slot 1; channel 3 shifts down to slot 2.
        sp.merge_subset(&mut dl, 1, 3, false).unwrap();
        assert_eq!(sp.channel_count(), 3);
        assert_eq!(sp.current_channel(), 2);
        assert_eq!(sp.channel_idx_count(&dl, 0), 6);
        assert_eq!(sp.channel_idx_count(&dl, 1), 12);
        assert_eq!(sp.channel_idx_count(&dl, 2), 6);

        sp.merge_with_barrier(&mut dl, false);
        assert_eq!(dl.cmd_buffer.len(), 4);
        assert_eq!(first_color_of_cmd(&dl, &dl.cmd_buffer[0]), cols[0]);
        assert_eq!(first_color_of_cmd(&dl, &dl.cmd_buffer[1]), cols[1]);
        assert_eq!(first_color_of_cmd(&dl, &dl.cmd_buffer[2]), cols[2]);
        assert_eq!(first_color_of_cmd(&dl, &dl.cmd_buffer[3]), cols[3]);
    }

    #[test]
    fn draw_data_builder_flatten_and_vtx_offset_modes() {
        let mut l0 = make_list();
        emit_rect(&mut l0, 0.0, im_col32(100, 0, 0, 255));
        let mut l1 = make_list();
        emit_rect(&mut l1, 10.0, im_col32(0, 100, 0, 255));
        let mut l2 = make_list();
        l2.push_texture_id(7);
        emit_rect(&mut l2, 20.0, im_col32(0, 0, 100, 255));
        l2.pop_texture_id();
        let lists = [l0, l1, l2];

        let mut builder = DrawDataBuilder::new();
        builder.push_draw_list(DRAW_LAYER_OVERLAY, 2);
        builder.push_draw_list(DRAW_LAYER_REGULAR, 0);
        builder.push_draw_list(2, 1); // dynamically grows to 3 layers
        assert_eq!(builder.layer_count(), 3);
        assert_eq!(builder.total_list_count(), 3);

        let mut scratch = FlattenedDrawBuffers::new();
        let data = builder.build_draw_data(
            &lists,
            &mut scratch,
            [0.0, 0.0],
            [800.0, 600.0],
            [2.0, 2.0],
            false,
            true,
        );
        assert!(data.valid);
        assert_eq!(builder.flattened_lists(), &[0, 2, 1]);
        assert!(builder.layer_lists(DRAW_LAYER_OVERLAY).is_empty());
        assert!(builder.layer_lists(2).is_empty());
        assert_eq!(data.vertices.len(), 12);
        assert_eq!(data.indices.len(), 18);
        assert_eq!(data.commands.len(), 3); // tex 0, tex 7, tex 0
        assert!(data.commands.iter().all(|c| c.vtx_offset == 0));
        for &idx in data.indices {
            assert!((idx as usize) < data.vertices.len());
        }
        assert_eq!(scratch.ranges.len(), 3);
        assert_eq!(scratch.ranges[1].source_list_idx, 2);

        // Now test use_vtx_offset = true mode.
        let mut scratch2 = FlattenedDrawBuffers::new();
        flatten_draw_lists_into(&lists, &[0, 2, 1], &mut scratch2, true, false);
        assert_eq!(scratch2.commands[0].vtx_offset, 0);
        assert_eq!(scratch2.commands[1].vtx_offset, 4);
        assert_eq!(scratch2.commands[2].vtx_offset, 8);
        assert_eq!(scratch2.indices[6], 0); // raw local vertex index preserved

        // Scale clip rects and sanitize.
        scratch2.commands[0].clip_rect = [1.0, 2.0, 3.0, 4.0];
        scratch2.scale_clip_rects(Vec2::new(2.0, 1.5));
        assert_eq!(scratch2.commands[0].clip_rect, [2.0, 3.0, 6.0, 6.0]);
        scratch2.commands[0].clip_rect = [10.0, 20.0, 5.0, 15.0];
        sanitize_clip_rects(&mut scratch2.commands);
        assert_eq!(scratch2.commands[0].clip_rect, [10.0, 20.0, 10.0, 20.0]);
    }

    #[test]
    fn draw_callback_registry_lifecycle_and_barriers() {
        let mut dl = make_list();
        let mut reg = DrawCallbackRegistry::new();
        let log = Arc::new(AtomicU64::new(0));
        let log_cb = Arc::clone(&log);

        assert!(DrawCallbackId::NONE.is_none());
        assert!(DrawCallbackId::RESET_RENDER_STATE.is_reset_render_state());

        let cb_id = reg.register(10, move |ctx| {
            log_cb.fetch_add(ctx.user_tag, Ordering::Relaxed);
        });
        assert!(reg.is_valid(cb_id));
        assert_eq!(reg.active_count(), 1);
        assert_eq!(reg.user_tag(cb_id), Some(10));

        emit_rect(&mut dl, 0.0, IM_COL32_WHITE);
        assert!(reg.record_callback(&mut dl, cb_id, 5));
        reg.record_reset_render_state(&mut dl);
        emit_rect(&mut dl, 20.0, IM_COL32_WHITE);

        assert_eq!(dl.cmd_buffer.len(), 2);
        assert!(has_callback_barrier(reg.markers(), 1));
        assert!(!has_callback_barrier(reg.markers(), 0));
        assert_eq!(reg.markers_for_cmd(1).count(), 2);

        let (custom, reset) = reg.execute_all_for_list(&dl);
        assert_eq!((custom, reset), (1, 1));
        assert_eq!(log.load(Ordering::Relaxed), 5);
        assert_eq!(reg.call_count(cb_id), Some(1));
        assert_eq!(reg.reset_render_state_count(), 1);

        // Unregister and re-register: new ID must have a different generation.
        assert!(reg.unregister(cb_id));
        assert!(!reg.is_valid(cb_id));
        assert!(!reg.invoke_callback(cb_id, Some(&dl), None));
        let cb_id2 = reg.register(20, |_| {});
        assert_ne!(cb_id, cb_id2);
        assert_eq!(reg.active_count(), 1);

        reg.clear_markers();
        assert!(reg.markers().is_empty());
        assert!(reg.is_valid(cb_id2));

        reg.clear();
        assert!(!reg.is_valid(cb_id2));
        assert_eq!(reg.active_count(), 0);
    }
}
