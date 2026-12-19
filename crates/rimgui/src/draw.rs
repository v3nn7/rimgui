// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::types::{DrawFlags, IM_COL32_A_MASK, Rect, Vec2};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Backend-agnostic vertex / command / draw data types
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub col: u32, // RGBA8 spakowane
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DrawCmd {
    pub clip_rect: [f32; 4], // min_x, min_y, max_x, max_y
    pub texture_id: u64,
    pub vtx_offset: u32,
    pub idx_offset: u32,
    pub elem_count: u32,
}

impl Default for DrawCmd {
    #[inline]
    fn default() -> Self {
        Self {
            clip_rect: Rect::FULLSCREEN.to_array(),
            texture_id: 0,
            vtx_offset: 0,
            idx_offset: 0,
            elem_count: 0,
        }
    }
}

define_flags! {
    /// DrawList behavior flags matching Dear ImGui's `ImDrawListFlags_`.
    pub struct DrawListFlags(u32) {
        const NONE = 0;
        const ANTI_ALIASED_LINES = 1 << 0;
        const ANTI_ALIASED_LINES_USE_TEX = 1 << 1;
        const ANTI_ALIASED_FILL = 1 << 2;
        const ALLOW_VTX_OFFSET = 1 << 3;
    }
}

/// Backend-agnostic flat draw output referencing `DrawList` / `Context` buffers.
#[derive(Copy, Clone, Debug)]
pub struct DrawData<'a> {
    pub valid: bool,
    pub vertices: &'a [Vertex],
    pub indices: &'a [u32],
    pub commands: &'a [DrawCmd],
    pub display_pos: [f32; 2],
    pub display_size: [f32; 2],
    pub framebuffer_scale: [f32; 2],
}

impl<'a> DrawData<'a> {
    #[inline]
    pub const fn empty(display_size: [f32; 2]) -> Self {
        Self {
            valid: false,
            vertices: &[],
            indices: &[],
            commands: &[],
            display_pos: [0.0, 0.0],
            display_size,
            framebuffer_scale: [1.0, 1.0],
        }
    }
}

// ---------------------------------------------------------------------------
// FontGlyph & FontAtlas (interface ready for a pure-Rust TTF rasterizer)
// ---------------------------------------------------------------------------

/// Metrics and UV bounds for a single rasterized glyph (`ImFontGlyph`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FontGlyph {
    pub codepoint: char,
    pub advance_x: f32,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
}

/// Minimal font atlas interface keeping the 1x1 white pixel texture contract.
///
/// A pure-Rust TTF rasterizer can populate `glyphs` and upload the atlas
/// texture without changing any `DrawList`, `Context`, or backend contracts.
#[derive(Clone, Debug)]
pub struct FontAtlas {
    pub tex_id: u64,
    pub tex_id_white_pixel: u64,
    pub tex_uv_white_pixel: Vec2,
    pub tex_width: u32,
    pub tex_height: u32,
    pub font_size: f32,
    pub ascent: f32,
    pub descent: f32,
    pub fallback_advance_x: f32,
    pub glyphs: HashMap<char, FontGlyph>,
}

impl Default for FontAtlas {
    fn default() -> Self {
        Self::new()
    }
}

impl FontAtlas {
    pub fn new() -> Self {
        let font_size = 13.0;
        Self {
            tex_id: 0,
            tex_id_white_pixel: 0,
            tex_uv_white_pixel: Vec2::new(0.5, 0.5),
            tex_width: 1,
            tex_height: 1,
            font_size,
            ascent: 11.0,
            descent: -2.0,
            fallback_advance_x: font_size * 0.55,
            glyphs: HashMap::new(),
        }
    }

    /// Returns a 1x1 opaque white RGBA8 pixel buffer suitable for backend upload.
    #[inline]
    pub const fn white_pixel_rgba8() -> [u8; 4] {
        [255, 255, 255, 255]
    }

    /// Registers a backend texture handle holding the 1x1 white pixel fallback.
    #[inline]
    pub fn set_white_pixel_texture(&mut self, tex_id: u64, uv: Vec2) {
        self.tex_id_white_pixel = tex_id;
        self.tex_uv_white_pixel = uv;
        if self.tex_id == 0 {
            self.tex_id = tex_id;
        }
    }

    #[inline]
    pub fn glyph(&self, ch: char) -> Option<&FontGlyph> {
        self.glyphs.get(&ch)
    }

    /// Measures text dimensions using loaded glyphs or fallback monospace metrics.
    pub fn calc_text_size(&self, text: &str) -> Vec2 {
        if text.is_empty() {
            return Vec2::new(0.0, self.font_size);
        }
        let mut max_w = 0.0_f32;
        let mut line_w = 0.0_f32;
        let mut lines = 1_usize;
        for ch in text.chars() {
            if ch == '\n' {
                if line_w > max_w {
                    max_w = line_w;
                }
                line_w = 0.0;
                lines += 1;
                continue;
            }
            if ch == '\r' {
                continue;
            }
            let adv = self
                .glyphs
                .get(&ch)
                .map_or(self.fallback_advance_x, |g| g.advance_x);
            line_w += adv;
        }
        if line_w > max_w {
            max_w = line_w;
        }
        Vec2::new(max_w, lines as f32 * self.font_size)
    }
}

// ---------------------------------------------------------------------------
// DrawListSplitter (ImDrawListSplitter)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct DrawChannel {
    cmd_buffer: Vec<DrawCmd>,
    idx_buffer: Vec<u32>,
}

/// Splits a [`DrawList`] into channels so background/foreground layers can be
/// emitted out of order and merged back cleanly (`ImDrawListSplitter`).
///
/// Channel buffers are preserved across frames (`clear()` keeps capacity).
#[derive(Clone, Debug, Default)]
pub struct DrawListSplitter {
    current: usize,
    count: usize,
    channels: Vec<DrawChannel>,
}

impl DrawListSplitter {
    #[inline]
    pub const fn new() -> Self {
        Self {
            current: 0,
            count: 1,
            channels: Vec::new(),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.current = 0;
        self.count = 1;
    }

    pub fn clear_free_memory(&mut self) {
        for ch in &mut self.channels {
            ch.cmd_buffer.clear();
            ch.cmd_buffer.shrink_to_fit();
            ch.idx_buffer.clear();
            ch.idx_buffer.shrink_to_fit();
        }
        self.channels.clear();
        self.channels.shrink_to_fit();
        self.current = 0;
        self.count = 1;
    }

    /// Splits `draw_list` into `count` independent channels.
    pub fn split(&mut self, draw_list: &mut DrawList, count: usize) {
        assert!(count >= 1, "DrawListSplitter::split requires count >= 1");
        assert!(
            self.current == 0 && self.count <= 1,
            "DrawListSplitter::split called while already split"
        );
        self.current = 0;
        self.count = count;

        if self.channels.len() < count {
            self.channels.resize_with(count, DrawChannel::default);
        }
        for ch in self.channels.iter_mut().take(count) {
            ch.cmd_buffer.clear();
            ch.idx_buffer.clear();
        }

        // Move existing draw list commands/indices into channel 0.
        core::mem::swap(&mut self.channels[0].cmd_buffer, &mut draw_list.cmd_buffer);
        core::mem::swap(&mut self.channels[0].idx_buffer, &mut draw_list.idx_buffer);
        draw_list.cmd_buffer.clear();
        draw_list.idx_buffer.clear();

        // Restore channel 0 as active immediately.
        core::mem::swap(&mut draw_list.cmd_buffer, &mut self.channels[0].cmd_buffer);
        core::mem::swap(&mut draw_list.idx_buffer, &mut self.channels[0].idx_buffer);
    }

    /// Switches which channel subsequent draw calls append to.
    pub fn set_current_channel(&mut self, draw_list: &mut DrawList, idx: usize) {
        assert!(idx < self.count, "DrawListSplitter channel out of range");
        if self.current == idx {
            return;
        }
        // Save current channel buffers.
        core::mem::swap(
            &mut draw_list.cmd_buffer,
            &mut self.channels[self.current].cmd_buffer,
        );
        core::mem::swap(
            &mut draw_list.idx_buffer,
            &mut self.channels[self.current].idx_buffer,
        );

        self.current = idx;

        // Load target channel buffers.
        core::mem::swap(&mut draw_list.cmd_buffer, &mut self.channels[idx].cmd_buffer);
        core::mem::swap(&mut draw_list.idx_buffer, &mut self.channels[idx].idx_buffer);
        draw_list.idx_write_idx = draw_list.idx_buffer.len();

        // Ensure target channel starts with an active command matching current header.
        if draw_list.cmd_buffer.is_empty() {
            draw_list.add_draw_cmd();
        } else {
            draw_list.on_changed_header();
        }
    }

    /// Merges all channels back into `draw_list` in ascending channel order.
    pub fn merge(&mut self, draw_list: &mut DrawList) {
        if self.count <= 1 {
            return;
        }
        self.set_current_channel(draw_list, 0);

        // Save channel 0 so we can concatenate cleanly into `draw_list`.
        core::mem::swap(&mut draw_list.cmd_buffer, &mut self.channels[0].cmd_buffer);
        core::mem::swap(&mut draw_list.idx_buffer, &mut self.channels[0].idx_buffer);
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
            for mut cmd in ch.cmd_buffer.iter().copied() {
                if cmd.elem_count == 0 {
                    continue;
                }
                cmd.idx_offset += base_idx;
                if let Some(prev) = draw_list.cmd_buffer.last_mut()
                    && prev.clip_rect == cmd.clip_rect
                    && prev.texture_id == cmd.texture_id
                    && prev.vtx_offset == cmd.vtx_offset
                {
                    prev.elem_count += cmd.elem_count;
                    continue;
                }
                draw_list.cmd_buffer.push(cmd);
            }
        }

        draw_list.idx_write_idx = draw_list.idx_buffer.len();
        self.current = 0;
        self.count = 1;
    }

    #[inline]
    pub const fn current_channel(&self) -> usize {
        self.current
    }

    #[inline]
    pub const fn channel_count(&self) -> usize {
        self.count
    }
}

// ---------------------------------------------------------------------------
// Internal header & geometry helpers
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq)]
struct DrawCmdHeader {
    clip_rect: [f32; 4],
    texture_id: u64,
    vtx_offset: u32,
}

impl Default for DrawCmdHeader {
    #[inline]
    fn default() -> Self {
        Self {
            clip_rect: Rect::FULLSCREEN.to_array(),
            texture_id: 0,
            vtx_offset: 0,
        }
    }
}

#[inline]
fn fix_rect_corner_flags(flags: DrawFlags) -> DrawFlags {
    if (flags & DrawFlags::ROUND_CORNERS_MASK).is_empty() {
        flags | DrawFlags::ROUND_CORNERS_ALL
    } else {
        flags
    }
}

/// Matches Dear ImGui's `IM_FIXNORMAL2F` with `IM_FIXNORMAL2F_MAX_INVLEN2 = 100.0`.
#[inline]
fn fix_normal_2f(nx: f32, ny: f32) -> (f32, f32) {
    let d2 = nx * nx + ny * ny;
    if d2 > 0.000_001 {
        let mut inv_len2 = 1.0 / d2;
        if inv_len2 > 100.0 {
            inv_len2 = 100.0;
        }
        (nx * inv_len2, ny * inv_len2)
    } else {
        (nx, ny)
    }
}

#[inline]
fn calc_circle_auto_segment_count(radius: f32) -> usize {
    // Matches Dear ImGui's default tessellation target (max error ~1.6px).
    const MAX_ERROR: f32 = 1.60;
    if radius <= 0.0 {
        return 3;
    }
    let arg = (1.0 - MAX_ERROR / radius).max(-1.0);
    let n = ((core::f32::consts::PI / arg.acos()).ceil() as usize).clamp(3, 512);
    // Round up to multiple of 4 so quarter arcs line up evenly.
    (n + 3) & !3
}

// ---------------------------------------------------------------------------
// DrawList (ImDrawList)
// ---------------------------------------------------------------------------

/// Low-level 2D vector draw list modeled 1:1 after Dear ImGui's `ImDrawList`.
///
/// All vertex, index, command, stack, and scratch buffers live inside this
/// struct. Calling [`Self::clear`] resets lengths without freeing capacity,
/// yielding zero heap allocations per frame after warmup.
pub struct DrawList {
    pub cmd_buffer: Vec<DrawCmd>,
    pub idx_buffer: Vec<u32>,
    pub vtx_buffer: Vec<Vertex>,
    pub flags: DrawListFlags,

    pub tex_id_white_pixel: u64,
    pub tex_uv_white_pixel: Vec2,
    pub clip_rect_fullscreen: [f32; 4],
    pub fringe_scale: f32,

    cmd_header: DrawCmdHeader,
    clip_rect_stack: Vec<[f32; 4]>,
    texture_id_stack: Vec<u64>,
    path: Vec<Vec2>,
    temp_normals: Vec<Vec2>,
    temp_points: Vec<Vec2>,

    vtx_current_idx: u32,
    vtx_write_idx: usize,
    idx_write_idx: usize,
}

impl Default for DrawList {
    fn default() -> Self {
        Self::new()
    }
}

impl DrawList {
    pub fn new() -> Self {
        Self {
            cmd_buffer: Vec::new(),
            idx_buffer: Vec::new(),
            vtx_buffer: Vec::new(),
            flags: DrawListFlags::ANTI_ALIASED_LINES | DrawListFlags::ANTI_ALIASED_FILL,
            tex_id_white_pixel: 0,
            tex_uv_white_pixel: Vec2::ZERO,
            clip_rect_fullscreen: Rect::FULLSCREEN.to_array(),
            fringe_scale: 1.0,
            cmd_header: DrawCmdHeader::default(),
            clip_rect_stack: Vec::new(),
            texture_id_stack: Vec::new(),
            path: Vec::new(),
            temp_normals: Vec::new(),
            temp_points: Vec::new(),
            vtx_current_idx: 0,
            vtx_write_idx: 0,
            idx_write_idx: 0,
        }
    }

    /// Clears all draw buffers and stacks while preserving allocated capacities.
    pub fn clear(&mut self) {
        self.cmd_buffer.clear();
        self.idx_buffer.clear();
        self.vtx_buffer.clear();
        self.clip_rect_stack.clear();
        self.texture_id_stack.clear();
        self.path.clear();
        self.temp_normals.clear();
        self.temp_points.clear();
        self.vtx_current_idx = 0;
        self.vtx_write_idx = 0;
        self.idx_write_idx = 0;
        self.cmd_header = DrawCmdHeader {
            clip_rect: self.clip_rect_fullscreen,
            texture_id: self.tex_id_white_pixel,
            vtx_offset: 0,
        };
    }

    /// Releases heap memory owned by this draw list (`ImDrawList::_ClearFreeMemory`).
    pub fn clear_free_memory(&mut self) {
        self.clear();
        self.cmd_buffer.shrink_to_fit();
        self.idx_buffer.shrink_to_fit();
        self.vtx_buffer.shrink_to_fit();
        self.clip_rect_stack.shrink_to_fit();
        self.texture_id_stack.shrink_to_fit();
        self.path.shrink_to_fit();
        self.temp_normals.shrink_to_fit();
        self.temp_points.shrink_to_fit();
    }

    /// Resets the draw list for a new frame (`ImDrawList::_ResetForNewFrame`).
    pub fn reset_for_new_frame(&mut self) {
        self.clear();
        self.clip_rect_stack.push(self.clip_rect_fullscreen);
        self.texture_id_stack.push(self.tex_id_white_pixel);
        self.add_draw_cmd();
    }

    /// Exposes the current buffers as a backend-agnostic [`DrawData`] view.
    #[inline]
    pub fn to_draw_data(&self, display_size: [f32; 2]) -> DrawData<'_> {
        DrawData {
            valid: true,
            vertices: &self.vtx_buffer,
            indices: &self.idx_buffer,
            commands: &self.cmd_buffer,
            display_pos: [0.0, 0.0],
            display_size,
            framebuffer_scale: [1.0, 1.0],
        }
    }

    #[inline]
    pub fn current_clip_rect(&self) -> Rect {
        Rect::from_vec4(self.cmd_header.clip_rect.into())
    }

    #[inline]
    pub fn current_texture_id(&self) -> u64 {
        self.cmd_header.texture_id
    }

    // -----------------------------------------------------------------------
    // DrawCmd management
    // -----------------------------------------------------------------------

    /// Always pushes a new command matching the current header.
    pub fn add_draw_cmd(&mut self) {
        let cmd = DrawCmd {
            clip_rect: self.cmd_header.clip_rect,
            texture_id: self.cmd_header.texture_id,
            vtx_offset: self.cmd_header.vtx_offset,
            idx_offset: self.idx_buffer.len() as u32,
            elem_count: 0,
        };
        self.cmd_buffer.push(cmd);
    }

    #[inline]
    fn ensure_draw_cmd(&mut self) {
        if self.cmd_buffer.is_empty() {
            self.add_draw_cmd();
        }
    }

    fn on_changed_header(&mut self) {
        if let Some(curr) = self.cmd_buffer.last_mut() {
            if curr.elem_count != 0 {
                // Only emit a new command when state actually differs.
                if curr.clip_rect != self.cmd_header.clip_rect
                    || curr.texture_id != self.cmd_header.texture_id
                    || curr.vtx_offset != self.cmd_header.vtx_offset
                {
                    self.add_draw_cmd();
                }
                return;
            }

            // Last command is empty: check if we can merge back into the previous one.
            let len = self.cmd_buffer.len();
            if len >= 2 {
                let prev = self.cmd_buffer[len - 2];
                if prev.clip_rect == self.cmd_header.clip_rect
                    && prev.texture_id == self.cmd_header.texture_id
                    && prev.vtx_offset == self.cmd_header.vtx_offset
                {
                    self.cmd_buffer.pop();
                    return;
                }
            }

            let curr = &mut self.cmd_buffer[len - 1];
            curr.clip_rect = self.cmd_header.clip_rect;
            curr.texture_id = self.cmd_header.texture_id;
            curr.vtx_offset = self.cmd_header.vtx_offset;
        } else {
            self.add_draw_cmd();
        }
    }

    // -----------------------------------------------------------------------
    // Clip rect & texture stacks
    // -----------------------------------------------------------------------

    /// Pushes a scissor rectangle onto the stack (`ImDrawList::PushClipRect`).
    pub fn push_clip_rect(
        &mut self,
        clip_rect_min: Vec2,
        clip_rect_max: Vec2,
        intersect_with_current_clip_rect: bool,
    ) {
        let mut cr = Rect::new(clip_rect_min, clip_rect_max);
        if intersect_with_current_clip_rect
            && let Some(&top) = self.clip_rect_stack.last()
        {
            let cur = Rect::from_vec4(top.into());
            cr = cr.clip_with(cur);
        }
        // Avoid inverted scissor rects when regions do not intersect.
        if cr.min.x > cr.max.x {
            cr.max.x = cr.min.x;
        }
        if cr.min.y > cr.max.y {
            cr.max.y = cr.min.y;
        }

        let arr = cr.to_array();
        self.clip_rect_stack.push(arr);
        self.cmd_header.clip_rect = arr;
        self.on_changed_header();
    }

    /// Pushes the fullscreen clip rectangle (`ImDrawList::PushClipRectFullScreen`).
    pub fn push_clip_rect_full_screen(&mut self) {
        let fs = self.clip_rect_fullscreen;
        self.push_clip_rect(Vec2::new(fs[0], fs[1]), Vec2::new(fs[2], fs[3]), false);
    }

    /// Pops the top scissor rectangle (`ImDrawList::PopClipRect`).
    pub fn pop_clip_rect(&mut self) {
        assert!(
            !self.clip_rect_stack.is_empty(),
            "pop_clip_rect called with empty clip_rect_stack"
        );
        self.clip_rect_stack.pop();
        self.cmd_header.clip_rect = self
            .clip_rect_stack
            .last()
            .copied()
            .unwrap_or(self.clip_rect_fullscreen);
        self.on_changed_header();
    }

    /// Pushes a texture ID onto the stack (`ImDrawList::PushTexture`).
    pub fn push_texture_id(&mut self, texture_id: u64) {
        self.texture_id_stack.push(texture_id);
        self.cmd_header.texture_id = texture_id;
        self.on_changed_header();
    }

    /// Pops the top texture ID (`ImDrawList::PopTexture`).
    pub fn pop_texture_id(&mut self) {
        assert!(
            !self.texture_id_stack.is_empty(),
            "pop_texture_id called with empty texture_id_stack"
        );
        self.texture_id_stack.pop();
        self.cmd_header.texture_id = self
            .texture_id_stack
            .last()
            .copied()
            .unwrap_or(self.tex_id_white_pixel);
        self.on_changed_header();
    }

    // -----------------------------------------------------------------------
    // Low-level primitive reservation and writing
    // -----------------------------------------------------------------------

    /// Reserves `idx_count` indices and `vtx_count` vertices in the current
    /// draw command (`ImDrawList::PrimReserve`).
    ///
    /// Note: callers write the reserved slots via `prim_write_idx`,
    /// `prim_write_vtx`, `prim_rect`, `prim_rect_uv`, or `prim_quad_uv`.
    pub fn prim_reserve(&mut self, idx_count: usize, vtx_count: usize) {
        if idx_count == 0 && vtx_count == 0 {
            return;
        }
        self.ensure_draw_cmd();

        if let Some(cmd) = self.cmd_buffer.last_mut() {
            cmd.elem_count = cmd
                .elem_count
                .checked_add(idx_count as u32)
                .expect("DrawCmd elem_count overflow");
        }

        self.idx_write_idx = self.idx_buffer.len();
        self.vtx_write_idx = self.vtx_buffer.len();

        let new_idx_len = self.idx_write_idx + idx_count;
        let new_vtx_len = self.vtx_write_idx + vtx_count;
        self.idx_buffer.resize(new_idx_len, 0);
        self.vtx_buffer.resize(new_vtx_len, Vertex::default());
    }

    /// Releases previously reserved indices and vertices (`ImDrawList::PrimUnreserve`).
    pub fn prim_unreserve(&mut self, idx_count: usize, vtx_count: usize) {
        if idx_count == 0 && vtx_count == 0 {
            return;
        }
        let cmd = self
            .cmd_buffer
            .last_mut()
            .expect("prim_unreserve called with empty cmd_buffer");
        assert!(
            cmd.elem_count >= idx_count as u32,
            "prim_unreserve idx_count exceeds current DrawCmd elem_count"
        );
        cmd.elem_count -= idx_count as u32;

        let new_idx_len = self
            .idx_buffer
            .len()
            .checked_sub(idx_count)
            .expect("prim_unreserve idx_count underflow");
        let new_vtx_len = self
            .vtx_buffer
            .len()
            .checked_sub(vtx_count)
            .expect("prim_unreserve vtx_count underflow");

        self.idx_buffer.truncate(new_idx_len);
        self.vtx_buffer.truncate(new_vtx_len);
        self.idx_write_idx = self.idx_write_idx.min(new_idx_len);
        self.vtx_write_idx = self.vtx_write_idx.min(new_vtx_len);
        self.vtx_current_idx = self.vtx_buffer.len() as u32 - self.cmd_header.vtx_offset;
    }

    #[inline]
    pub fn prim_write_idx(&mut self, idx: u32) {
        self.idx_buffer[self.idx_write_idx] = idx;
        self.idx_write_idx += 1;
    }

    #[inline]
    pub fn prim_write_vtx(&mut self, pos: Vec2, uv: Vec2, col: u32) {
        self.vtx_buffer[self.vtx_write_idx] = Vertex {
            pos: [pos.x, pos.y],
            uv: [uv.x, uv.y],
            col,
        };
        self.vtx_write_idx += 1;
        self.vtx_current_idx += 1;
    }

    /// Writes a solid axis-aligned quad into a pre-reserved `(6, 4)` slot
    /// (`ImDrawList::PrimRect`).
    #[inline]
    pub fn prim_rect(&mut self, a: Vec2, c: Vec2, col: u32) {
        let uv = self.tex_uv_white_pixel;
        self.prim_quad_uv(
            a,
            Vec2::new(c.x, a.y),
            c,
            Vec2::new(a.x, c.y),
            uv,
            uv,
            uv,
            uv,
            col,
        );
    }

    /// Writes a textured axis-aligned quad into a pre-reserved `(6, 4)` slot
    /// (`ImDrawList::PrimRectUV`).
    #[inline]
    pub fn prim_rect_uv(&mut self, a: Vec2, c: Vec2, uv_a: Vec2, uv_c: Vec2, col: u32) {
        self.prim_quad_uv(
            a,
            Vec2::new(c.x, a.y),
            c,
            Vec2::new(a.x, c.y),
            uv_a,
            Vec2::new(uv_c.x, uv_a.y),
            uv_c,
            Vec2::new(uv_a.x, uv_c.y),
            col,
        );
    }

    /// Writes an arbitrary textured quad into a pre-reserved `(6, 4)` slot
    /// (`ImDrawList::PrimQuadUV`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn prim_quad_uv(
        &mut self,
        a: Vec2,
        b: Vec2,
        c: Vec2,
        d: Vec2,
        uv_a: Vec2,
        uv_b: Vec2,
        uv_c: Vec2,
        uv_d: Vec2,
        col: u32,
    ) {
        let idx = self.vtx_current_idx;
        let iw = self.idx_write_idx;
        self.idx_buffer[iw] = idx;
        self.idx_buffer[iw + 1] = idx + 1;
        self.idx_buffer[iw + 2] = idx + 2;
        self.idx_buffer[iw + 3] = idx;
        self.idx_buffer[iw + 4] = idx + 2;
        self.idx_buffer[iw + 5] = idx + 3;
        self.idx_write_idx = iw + 6;

        let vw = self.vtx_write_idx;
        self.vtx_buffer[vw] = Vertex {
            pos: [a.x, a.y],
            uv: [uv_a.x, uv_a.y],
            col,
        };
        self.vtx_buffer[vw + 1] = Vertex {
            pos: [b.x, b.y],
            uv: [uv_b.x, uv_b.y],
            col,
        };
        self.vtx_buffer[vw + 2] = Vertex {
            pos: [c.x, c.y],
            uv: [uv_c.x, uv_c.y],
            col,
        };
        self.vtx_buffer[vw + 3] = Vertex {
            pos: [d.x, d.y],
            uv: [uv_d.x, uv_d.y],
            col,
        };
        self.vtx_write_idx = vw + 4;
        self.vtx_current_idx = idx + 4;
    }

    // -----------------------------------------------------------------------
    // Path API (scratch buffer reused across calls)
    // -----------------------------------------------------------------------

    #[inline]
    pub fn path_clear(&mut self) {
        self.path.clear();
    }

    #[inline]
    pub fn path_line_to(&mut self, pos: Vec2) {
        self.path.push(pos);
    }

    pub fn path_arc_to(&mut self, center: Vec2, radius: f32, a_min: f32, a_max: f32, num_segments: usize) {
        if radius < 0.5 {
            self.path.push(center);
            return;
        }
        let segs = if num_segments == 0 {
            calc_circle_auto_segment_count(radius)
        } else {
            num_segments
        };
        for i in 0..=segs {
            let a = a_min + (i as f32 / segs as f32) * (a_max - a_min);
            self.path
                .push(Vec2::new(center.x + a.cos() * radius, center.y + a.sin() * radius));
        }
    }

    pub fn path_rect(&mut self, a: Vec2, b: Vec2, rounding: f32, flags: DrawFlags) {
        let mut r = rounding;
        let flags = fix_rect_corner_flags(flags);
        let max_r = (b.x - a.x).abs().min((b.y - a.y).abs()) * 0.5;
        r = r.min(max_r);

        if r < 0.5 || flags.contains(DrawFlags::ROUND_CORNERS_NONE) {
            self.path_line_to(a);
            self.path_line_to(Vec2::new(b.x, a.y));
            self.path_line_to(b);
            self.path_line_to(Vec2::new(a.x, b.y));
            return;
        }

        let frac_pi_2 = core::f32::consts::FRAC_PI_2;
        let pi = core::f32::consts::PI;

        let r_tl = if flags.contains(DrawFlags::ROUND_CORNERS_TOP_LEFT) { r } else { 0.0 };
        let r_tr = if flags.contains(DrawFlags::ROUND_CORNERS_TOP_RIGHT) { r } else { 0.0 };
        let r_br = if flags.contains(DrawFlags::ROUND_CORNERS_BOTTOM_RIGHT) { r } else { 0.0 };
        let r_bl = if flags.contains(DrawFlags::ROUND_CORNERS_BOTTOM_LEFT) { r } else { 0.0 };

        let arc_segs = (calc_circle_auto_segment_count(r) / 4).max(1);

        // Top-left -> Top-right -> Bottom-right -> Bottom-left (clockwise)
        if r_tl > 0.0 {
            self.path_arc_to(Vec2::new(a.x + r_tl, a.y + r_tl), r_tl, pi, pi + frac_pi_2, arc_segs);
        } else {
            self.path_line_to(a);
        }
        if r_tr > 0.0 {
            self.path_arc_to(Vec2::new(b.x - r_tr, a.y + r_tr), r_tr, -frac_pi_2, 0.0, arc_segs);
        } else {
            self.path_line_to(Vec2::new(b.x, a.y));
        }
        if r_br > 0.0 {
            self.path_arc_to(Vec2::new(b.x - r_br, b.y - r_br), r_br, 0.0, frac_pi_2, arc_segs);
        } else {
            self.path_line_to(b);
        }
        if r_bl > 0.0 {
            self.path_arc_to(Vec2::new(a.x + r_bl, b.y - r_bl), r_bl, frac_pi_2, pi, arc_segs);
        } else {
            self.path_line_to(Vec2::new(a.x, b.y));
        }
    }

    pub fn path_stroke(&mut self, col: u32, flags: DrawFlags, thickness: f32) {
        let mut pts = core::mem::take(&mut self.path);
        self.add_polyline(&pts, col, flags, thickness);
        pts.clear();
        self.path = pts;
    }

    pub fn path_fill_convex(&mut self, col: u32) {
        let mut pts = core::mem::take(&mut self.path);
        self.add_convex_poly_filled(&pts, col);
        pts.clear();
        self.path = pts;
    }

    // -----------------------------------------------------------------------
    // High-level drawing primitives
    // -----------------------------------------------------------------------

    /// Draws a line segment (`ImDrawList::AddLine`).
    pub fn add_line(&mut self, p1: Vec2, p2: Vec2, col: u32, thickness: f32) {
        if (col & IM_COL32_A_MASK) == 0 {
            return;
        }
        self.path_line_to(p1 + Vec2::splat(0.5));
        self.path_line_to(p2 + Vec2::splat(0.5));
        self.path_stroke(col, DrawFlags::NONE, thickness);
    }

    /// Draws an unrounded 1px rectangle outline (`ImDrawList::AddRect` with defaults).
    #[inline]
    pub fn add_rect(&mut self, p_min: Vec2, p_max: Vec2, col: u32) {
        self.add_rect_ex(p_min, p_max, col, 0.0, DrawFlags::NONE, 1.0);
    }

    /// Draws a rectangle outline with rounding, corner flags, and thickness (`ImDrawList::AddRect`).
    pub fn add_rect_ex(
        &mut self,
        p_min: Vec2,
        p_max: Vec2,
        col: u32,
        rounding: f32,
        flags: DrawFlags,
        thickness: f32,
    ) {
        if (col & IM_COL32_A_MASK) == 0 {
            return;
        }
        if self.flags.contains(DrawListFlags::ANTI_ALIASED_LINES) {
            self.path_rect(
                p_min + Vec2::new(0.50, 0.50),
                p_max - Vec2::new(0.50, 0.50),
                rounding,
                flags,
            );
        } else {
            self.path_rect(
                p_min + Vec2::new(0.50, 0.50),
                p_max - Vec2::new(0.49, 0.49),
                rounding,
                flags,
            );
        }
        self.path_stroke(col, DrawFlags::CLOSED, thickness);
    }

    /// Draws an unrounded filled rectangle (`ImDrawList::AddRectFilled` with defaults).
    #[inline]
    pub fn add_rect_filled(&mut self, p_min: Vec2, p_max: Vec2, col: u32) {
        self.add_rect_filled_ex(p_min, p_max, col, 0.0, DrawFlags::NONE);
    }

    /// Draws a filled rectangle with optional corner rounding (`ImDrawList::AddRectFilled`).
    pub fn add_rect_filled_ex(
        &mut self,
        p_min: Vec2,
        p_max: Vec2,
        col: u32,
        rounding: f32,
        flags: DrawFlags,
    ) {
        if (col & IM_COL32_A_MASK) == 0 {
            return;
        }
        if p_min.x >= p_max.x || p_min.y >= p_max.y {
            return;
        }
        if rounding < 0.5 || flags.contains(DrawFlags::ROUND_CORNERS_NONE) {
            self.prim_reserve(6, 4);
            self.prim_rect(p_min, p_max, col);
        } else {
            self.path_rect(p_min, p_max, rounding, flags);
            self.path_fill_convex(col);
        }
    }

    /// Draws an open or closed polyline (`ImDrawList::AddPolyline`).
    pub fn add_polyline(&mut self, points: &[Vec2], col: u32, flags: DrawFlags, thickness: f32) {
        let points_count = points.len();
        if points_count < 2 || (col & IM_COL32_A_MASK) == 0 {
            return;
        }

        let closed = flags.contains(DrawFlags::CLOSED);
        let uv = self.tex_uv_white_pixel;
        let count = if closed { points_count } else { points_count - 1 };
        let thick_line = thickness > self.fringe_scale;

        if self.flags.contains(DrawListFlags::ANTI_ALIASED_LINES) {
            let aa_size = self.fringe_scale;
            let col_trans = col & !IM_COL32_A_MASK;

            // Scale alpha when thickness is thinner than the AA fringe.
            let (col_solid, half_draw_size) = if thick_line {
                (col, (thickness - aa_size) * 0.5)
            } else {
                let a = ((col >> 24) as f32 * (thickness / aa_size).clamp(0.0, 1.0)).round() as u32;
                ((col & !IM_COL32_A_MASK) | (a << 24), 0.0)
            };

            let vtx_count = if thick_line {
                points_count * 4
            } else {
                points_count * 3
            };
            let idx_count = if thick_line { count * 18 } else { count * 12 };
            self.prim_reserve(idx_count, vtx_count);

            // Reuse scratch buffers (zero heap allocation after warmup).
            self.temp_normals.clear();
            self.temp_normals.resize(points_count, Vec2::ZERO);
            self.temp_points.clear();
            let pts_per_vtx = if thick_line { 4 } else { 2 };
            self.temp_points
                .resize(points_count * pts_per_vtx, Vec2::ZERO);

            // Compute unit edge normals.
            for i1 in 0..count {
                let i2 = if i1 + 1 == points_count { 0 } else { i1 + 1 };
                let d = points[i2] - points[i1];
                let len_sq = d.length_sqr();
                let (dx, dy) = if len_sq > 0.0 {
                    let inv = len_sq.sqrt().recip();
                    (d.x * inv, d.y * inv)
                } else {
                    (0.0, 0.0)
                };
                self.temp_normals[i1] = Vec2::new(dy, -dx);
            }
            if !closed {
                self.temp_normals[points_count - 1] = self.temp_normals[points_count - 2];
            }

            if !thick_line {
                if !closed {
                    let p0 = points[0];
                    let n0 = self.temp_normals[0] * aa_size;
                    self.temp_points[0] = p0 + n0;
                    self.temp_points[1] = p0 - n0;

                    let last = points_count - 1;
                    let pl = points[last];
                    let nl = self.temp_normals[last] * aa_size;
                    self.temp_points[last * 2] = pl + nl;
                    self.temp_points[last * 2 + 1] = pl - nl;
                }

                let mut idx1 = self.vtx_current_idx;
                for i1 in 0..count {
                    let i2 = if i1 + 1 == points_count { 0 } else { i1 + 1 };
                    let idx2 = if i1 + 1 == points_count {
                        self.vtx_current_idx
                    } else {
                        idx1 + 3
                    };

                    let avg = (self.temp_normals[i1] + self.temp_normals[i2]) * 0.5;
                    let (mut dmx, mut dmy) = fix_normal_2f(avg.x, avg.y);
                    dmx *= aa_size;
                    dmy *= aa_size;

                    let dm = Vec2::new(dmx, dmy);
                    self.temp_points[i2 * 2] = points[i2] + dm;
                    self.temp_points[i2 * 2 + 1] = points[i2] - dm;

                    // 4 triangles: inner fringe + outer fringe.
                    self.prim_write_idx(idx2);
                    self.prim_write_idx(idx1);
                    self.prim_write_idx(idx1 + 2);
                    self.prim_write_idx(idx1 + 2);
                    self.prim_write_idx(idx2 + 2);
                    self.prim_write_idx(idx2);

                    self.prim_write_idx(idx2 + 1);
                    self.prim_write_idx(idx1 + 1);
                    self.prim_write_idx(idx1);
                    self.prim_write_idx(idx1);
                    self.prim_write_idx(idx2);
                    self.prim_write_idx(idx2 + 1);

                    idx1 = idx2;
                }

                for i in 0..points_count {
                    let p = points[i];
                    let t0 = self.temp_points[i * 2];
                    let t1 = self.temp_points[i * 2 + 1];
                    self.prim_write_vtx(p, uv, col_solid);
                    self.prim_write_vtx(t0, uv, col_trans);
                    self.prim_write_vtx(t1, uv, col_trans);
                }
            } else {
                let half_inner = half_draw_size;
                let half_outer = half_draw_size + aa_size;

                if !closed {
                    let p0 = points[0];
                    let n0 = self.temp_normals[0];
                    self.temp_points[0] = p0 + n0 * half_outer;
                    self.temp_points[1] = p0 + n0 * half_inner;
                    self.temp_points[2] = p0 - n0 * half_inner;
                    self.temp_points[3] = p0 - n0 * half_outer;

                    let last = points_count - 1;
                    let pl = points[last];
                    let nl = self.temp_normals[last];
                    self.temp_points[last * 4] = pl + nl * half_outer;
                    self.temp_points[last * 4 + 1] = pl + nl * half_inner;
                    self.temp_points[last * 4 + 2] = pl - nl * half_inner;
                    self.temp_points[last * 4 + 3] = pl - nl * half_outer;
                }

                let mut idx1 = self.vtx_current_idx;
                for i1 in 0..count {
                    let i2 = if i1 + 1 == points_count { 0 } else { i1 + 1 };
                    let idx2 = if i1 + 1 == points_count {
                        self.vtx_current_idx
                    } else {
                        idx1 + 4
                    };

                    let avg = (self.temp_normals[i1] + self.temp_normals[i2]) * 0.5;
                    let (dmx, dmy) = fix_normal_2f(avg.x, avg.y);
                    let dm_out = Vec2::new(dmx * half_outer, dmy * half_outer);
                    let dm_in = Vec2::new(dmx * half_inner, dmy * half_inner);

                    let p2 = points[i2];
                    self.temp_points[i2 * 4] = p2 + dm_out;
                    self.temp_points[i2 * 4 + 1] = p2 + dm_in;
                    self.temp_points[i2 * 4 + 2] = p2 - dm_in;
                    self.temp_points[i2 * 4 + 3] = p2 - dm_out;

                    // Outer fringe A
                    self.prim_write_idx(idx2 + 1);
                    self.prim_write_idx(idx1 + 1);
                    self.prim_write_idx(idx1);
                    self.prim_write_idx(idx1);
                    self.prim_write_idx(idx2);
                    self.prim_write_idx(idx2 + 1);

                    // Solid center
                    self.prim_write_idx(idx2 + 2);
                    self.prim_write_idx(idx1 + 2);
                    self.prim_write_idx(idx1 + 1);
                    self.prim_write_idx(idx1 + 1);
                    self.prim_write_idx(idx2 + 1);
                    self.prim_write_idx(idx2 + 2);

                    // Outer fringe B
                    self.prim_write_idx(idx2 + 3);
                    self.prim_write_idx(idx1 + 3);
                    self.prim_write_idx(idx1 + 2);
                    self.prim_write_idx(idx1 + 2);
                    self.prim_write_idx(idx2 + 2);
                    self.prim_write_idx(idx2 + 3);

                    idx1 = idx2;
                }

                for i in 0..points_count {
                    let base = i * 4;
                    let t0 = self.temp_points[base];
                    let t1 = self.temp_points[base + 1];
                    let t2 = self.temp_points[base + 2];
                    let t3 = self.temp_points[base + 3];
                    self.prim_write_vtx(t0, uv, col_trans);
                    self.prim_write_vtx(t1, uv, col_solid);
                    self.prim_write_vtx(t2, uv, col_solid);
                    self.prim_write_vtx(t3, uv, col_trans);
                }
            }
        } else {
            // Non-anti-aliased line segments (crisp quads).
            let idx_count = count * 6;
            let vtx_count = count * 4;
            self.prim_reserve(idx_count, vtx_count);

            for i1 in 0..count {
                let i2 = if i1 + 1 == points_count { 0 } else { i1 + 1 };
                let p1 = points[i1];
                let p2 = points[i2];

                let d = p2 - p1;
                let len_sq = d.length_sqr();
                let (dx, dy) = if len_sq > 0.0 {
                    let inv = len_sq.sqrt().recip();
                    (d.x * inv, d.y * inv)
                } else {
                    (0.0, 0.0)
                };
                let n = Vec2::new(dy * (thickness * 0.5), -dx * (thickness * 0.5));

                let idx = self.vtx_current_idx;
                self.prim_write_idx(idx);
                self.prim_write_idx(idx + 1);
                self.prim_write_idx(idx + 2);
                self.prim_write_idx(idx);
                self.prim_write_idx(idx + 2);
                self.prim_write_idx(idx + 3);

                self.prim_write_vtx(p1 + n, uv, col);
                self.prim_write_vtx(p2 + n, uv, col);
                self.prim_write_vtx(p2 - n, uv, col);
                self.prim_write_vtx(p1 - n, uv, col);
            }
        }
    }

    /// Draws a filled convex polygon (`ImDrawList::AddConvexPolyFilled`).
    /// Points must be in clockwise order (screen coordinates, +Y down).
    pub fn add_convex_poly_filled(&mut self, points: &[Vec2], col: u32) {
        let points_count = points.len();
        if points_count < 3 || (col & IM_COL32_A_MASK) == 0 {
            return;
        }

        let uv = self.tex_uv_white_pixel;

        if self.flags.contains(DrawListFlags::ANTI_ALIASED_FILL) {
            let aa_size = self.fringe_scale;
            let col_trans = col & !IM_COL32_A_MASK;
            let idx_count = (points_count - 2) * 3 + points_count * 6;
            let vtx_count = points_count * 2;
            self.prim_reserve(idx_count, vtx_count);

            let vtx_inner_idx = self.vtx_current_idx;
            let vtx_outer_idx = self.vtx_current_idx + 1;

            // Inner solid convex fan
            for i in 2..points_count {
                let i = i as u32;
                self.prim_write_idx(vtx_inner_idx);
                self.prim_write_idx(vtx_inner_idx + ((i - 1) << 1));
                self.prim_write_idx(vtx_inner_idx + (i << 1));
            }

            // Edge normals into scratch buffer (zero heap allocation after warmup).
            self.temp_normals.clear();
            self.temp_normals.resize(points_count, Vec2::ZERO);
            let mut i0 = points_count - 1;
            for i1 in 0..points_count {
                let d = points[i1] - points[i0];
                let len_sq = d.length_sqr();
                let (dx, dy) = if len_sq > 0.0 {
                    let inv = len_sq.sqrt().recip();
                    (d.x * inv, d.y * inv)
                } else {
                    (0.0, 0.0)
                };
                self.temp_normals[i0] = Vec2::new(dy, -dx);
                i0 = i1;
            }

            i0 = points_count - 1;
            for i1 in 0..points_count {
                let avg = (self.temp_normals[i0] + self.temp_normals[i1]) * 0.5;
                let (mut dmx, mut dmy) = fix_normal_2f(avg.x, avg.y);
                dmx *= aa_size * 0.5;
                dmy *= aa_size * 0.5;
                let dm = Vec2::new(dmx, dmy);

                self.prim_write_vtx(points[i1] - dm, uv, col);
                self.prim_write_vtx(points[i1] + dm, uv, col_trans);

                let a = (i1 as u32) << 1;
                let b = (i0 as u32) << 1;
                self.prim_write_idx(vtx_inner_idx + a);
                self.prim_write_idx(vtx_inner_idx + b);
                self.prim_write_idx(vtx_outer_idx + b);
                self.prim_write_idx(vtx_outer_idx + b);
                self.prim_write_idx(vtx_outer_idx + a);
                self.prim_write_idx(vtx_inner_idx + a);

                i0 = i1;
            }
        } else {
            let idx_count = (points_count - 2) * 3;
            let vtx_count = points_count;
            self.prim_reserve(idx_count, vtx_count);

            for &p in points {
                self.prim_write_vtx(p, uv, col);
            }
            let base = self.vtx_current_idx - points_count as u32;
            for i in 2..points_count {
                self.prim_write_idx(base);
                self.prim_write_idx(base + (i - 1) as u32);
                self.prim_write_idx(base + i as u32);
            }
        }
    }

    /// Draws a filled rectangle with per-corner vertex colors (`ImDrawList::AddRectFilledMultiColor`).
    pub fn add_rect_filled_multi_color(
        &mut self,
        p_min: Vec2,
        p_max: Vec2,
        col_upr_left: u32,
        col_upr_right: u32,
        col_bot_right: u32,
        col_bot_left: u32,
    ) {
        if ((col_upr_left | col_upr_right | col_bot_right | col_bot_left) & IM_COL32_A_MASK) == 0 {
            return;
        }
        let uv = self.tex_uv_white_pixel;
        self.prim_reserve(6, 4);
        let idx = self.vtx_current_idx;
        self.prim_write_idx(idx);
        self.prim_write_idx(idx + 1);
        self.prim_write_idx(idx + 2);
        self.prim_write_idx(idx);
        self.prim_write_idx(idx + 2);
        self.prim_write_idx(idx + 3);
        self.prim_write_vtx(p_min, uv, col_upr_left);
        self.prim_write_vtx(Vec2::new(p_max.x, p_min.y), uv, col_upr_right);
        self.prim_write_vtx(p_max, uv, col_bot_right);
        self.prim_write_vtx(Vec2::new(p_min.x, p_max.y), uv, col_bot_left);
    }

    /// Draws a triangle outline (`ImDrawList::AddTriangle`).
    pub fn add_triangle(&mut self, p1: Vec2, p2: Vec2, p3: Vec2, col: u32, thickness: f32) {
        if (col & IM_COL32_A_MASK) == 0 {
            return;
        }
        self.path_line_to(p1);
        self.path_line_to(p2);
        self.path_line_to(p3);
        self.path_stroke(col, DrawFlags::CLOSED, thickness);
    }

    /// Draws a filled triangle (`ImDrawList::AddTriangleFilled`).
    pub fn add_triangle_filled(&mut self, p1: Vec2, p2: Vec2, p3: Vec2, col: u32) {
        if (col & IM_COL32_A_MASK) == 0 {
            return;
        }
        self.path_line_to(p1);
        self.path_line_to(p2);
        self.path_line_to(p3);
        self.path_fill_convex(col);
    }

    /// Draws a circle outline (`ImDrawList::AddCircle` with defaults).
    #[inline]
    pub fn add_circle(&mut self, center: Vec2, radius: f32, col: u32) {
        self.add_circle_ex(center, radius, col, 0, 1.0);
    }

    /// Draws a circle outline (`ImDrawList::AddCircle`).
    pub fn add_circle_ex(
        &mut self,
        center: Vec2,
        radius: f32,
        col: u32,
        num_segments: usize,
        thickness: f32,
    ) {
        if (col & IM_COL32_A_MASK) == 0 || radius < 0.5 {
            return;
        }
        let segs = if num_segments == 0 {
            calc_circle_auto_segment_count(radius)
        } else {
            num_segments.max(3)
        };
        let a_max = core::f32::consts::TAU * ((segs - 1) as f32 / segs as f32);
        self.path_arc_to(center, radius - 0.5, 0.0, a_max, segs - 1);
        self.path_stroke(col, DrawFlags::CLOSED, thickness);
    }

    /// Draws a filled circle (`ImDrawList::AddCircleFilled` with defaults).
    #[inline]
    pub fn add_circle_filled(&mut self, center: Vec2, radius: f32, col: u32) {
        self.add_circle_filled_ex(center, radius, col, 0);
    }

    /// Draws a filled circle (`ImDrawList::AddCircleFilled`).
    pub fn add_circle_filled_ex(
        &mut self,
        center: Vec2,
        radius: f32,
        col: u32,
        num_segments: usize,
    ) {
        if (col & IM_COL32_A_MASK) == 0 || radius < 0.5 {
            return;
        }
        let segs = if num_segments == 0 {
            calc_circle_auto_segment_count(radius)
        } else {
            num_segments.max(3)
        };
        let a_max = core::f32::consts::TAU * ((segs - 1) as f32 / segs as f32);
        self.path_arc_to(center, radius, 0.0, a_max, segs - 1);
        self.path_fill_convex(col);
    }

    /// Renders UTF-8 text using glyphs from `atlas`.
    ///
    /// When `atlas.glyphs` is empty (before a TTF rasterizer is attached), no
    /// placeholder glyph quads are emitted.
    pub fn add_text_with_atlas(&mut self, atlas: &FontAtlas, pos: Vec2, col: u32, text: &str) {
        if text.is_empty() || (col & IM_COL32_A_MASK) == 0 || atlas.glyphs.is_empty() {
            return;
        }
        let mut x = pos.x;
        let mut y = pos.y;
        let pushed_tex = atlas.tex_id != self.cmd_header.texture_id;
        if pushed_tex {
            self.push_texture_id(atlas.tex_id);
        }
        for ch in text.chars() {
            if ch == '\n' {
                x = pos.x;
                y += atlas.font_size;
                continue;
            }
            if ch == '\r' {
                continue;
            }
            if let Some(g) = atlas.glyph(ch) {
                if g.x1 > g.x0 && g.y1 > g.y0 {
                    self.prim_reserve(6, 4);
                    self.prim_rect_uv(
                        Vec2::new(x + g.x0, y + g.y0),
                        Vec2::new(x + g.x1, y + g.y1),
                        Vec2::new(g.u0, g.v0),
                        Vec2::new(g.u1, g.v1),
                        col,
                    );
                }
                x += g.advance_x;
            } else {
                x += atlas.fallback_advance_x;
            }
        }
        if pushed_tex {
            self.pop_texture_id();
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::IM_COL32_WHITE;

    fn assert_indices_valid(list: &DrawList) {
        for cmd in &list.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= list.idx_buffer.len(), "cmd idx range out of bounds");
            for &idx in &list.idx_buffer[cmd.idx_offset as usize..end] {
                assert!(
                    (cmd.vtx_offset + idx) < list.vtx_buffer.len() as u32,
                    "vertex index out of bounds"
                );
            }
        }
    }

    #[test]
    fn add_rect_filled_emits_single_quad() {
        let mut list = DrawList::new();
        list.add_rect_filled(Vec2::new(10.0, 20.0), Vec2::new(50.0, 40.0), IM_COL32_WHITE);
        assert_eq!(list.vtx_buffer.len(), 4);
        assert_eq!(list.idx_buffer.len(), 6);
        assert_eq!(list.cmd_buffer.len(), 1);
        assert_eq!(list.cmd_buffer[0].elem_count, 6);
        assert_indices_valid(&list);
    }

    #[test]
    fn clip_rect_and_texture_split_and_merge_cmds() {
        let mut list = DrawList::new();
        list.reset_for_new_frame();

        list.add_rect_filled(Vec2::ZERO, Vec2::new(10.0, 10.0), IM_COL32_WHITE);
        assert_eq!(list.cmd_buffer.len(), 1);

        // Push a new clip rect, draw nothing, pop -> merges back to 1 command!
        list.push_clip_rect(Vec2::new(0.0, 0.0), Vec2::new(50.0, 50.0), false);
        assert_eq!(list.cmd_buffer.len(), 2);
        list.pop_clip_rect();
        assert_eq!(list.cmd_buffer.len(), 1);

        // Push a new clip rect and draw -> keeps 2 commands.
        list.push_clip_rect(Vec2::new(0.0, 0.0), Vec2::new(50.0, 50.0), false);
        list.add_rect_filled(Vec2::ZERO, Vec2::new(10.0, 10.0), IM_COL32_WHITE);
        assert_eq!(list.cmd_buffer.len(), 2);
        assert_eq!(list.cmd_buffer[1].clip_rect, [0.0, 0.0, 50.0, 50.0]);
        assert_eq!(list.cmd_buffer[1].idx_offset, 6);

        // Nested intersect clip rect.
        list.push_clip_rect(Vec2::new(20.0, 10.0), Vec2::new(100.0, 40.0), true);
        list.add_rect_filled(Vec2::ZERO, Vec2::new(10.0, 10.0), IM_COL32_WHITE);
        assert_eq!(list.cmd_buffer.len(), 3);
        assert_eq!(list.cmd_buffer[2].clip_rect, [20.0, 10.0, 50.0, 40.0]);

        // Texture change splits command.
        list.push_texture_id(42);
        list.add_rect_filled(Vec2::ZERO, Vec2::new(10.0, 10.0), IM_COL32_WHITE);
        assert_eq!(list.cmd_buffer.len(), 4);
        assert_eq!(list.cmd_buffer[3].texture_id, 42);

        list.pop_texture_id();
        list.pop_clip_rect();
        list.pop_clip_rect();
        assert_indices_valid(&list);
    }

    #[test]
    fn clear_preserves_capacity() {
        let mut list = DrawList::new();
        for i in 0..100 {
            let p = Vec2::splat(i as f32);
            list.add_rect_filled(p, p + Vec2::splat(10.0), IM_COL32_WHITE);
        }
        let vtx_cap = list.vtx_buffer.capacity();
        let idx_cap = list.idx_buffer.capacity();
        let cmd_cap = list.cmd_buffer.capacity();
        assert!(vtx_cap >= 400);
        assert!(idx_cap >= 600);

        list.clear();
        assert_eq!(list.vtx_buffer.len(), 0);
        assert_eq!(list.idx_buffer.len(), 0);
        assert_eq!(list.cmd_buffer.len(), 0);
        assert_eq!(list.vtx_buffer.capacity(), vtx_cap);
        assert_eq!(list.idx_buffer.capacity(), idx_cap);
        assert_eq!(list.cmd_buffer.capacity(), cmd_cap);
    }

    #[test]
    fn prim_reserve_and_unreserve() {
        let mut list = DrawList::new();
        list.prim_reserve(12, 8);
        list.prim_rect(Vec2::ZERO, Vec2::new(10.0, 10.0), IM_COL32_WHITE);
        list.prim_unreserve(6, 4);
        assert_eq!(list.idx_buffer.len(), 6);
        assert_eq!(list.vtx_buffer.len(), 4);
        assert_eq!(list.cmd_buffer[0].elem_count, 6);
        assert_indices_valid(&list);
    }

    #[test]
    fn line_rect_polyline_and_convex_poly_valid() {
        let mut list = DrawList::new();
        list.add_line(Vec2::new(0.0, 0.0), Vec2::new(50.0, 50.0), IM_COL32_WHITE, 1.0);
        list.add_line(Vec2::new(0.0, 10.0), Vec2::new(50.0, 20.0), IM_COL32_WHITE, 3.0);
        list.add_rect(Vec2::new(5.0, 5.0), Vec2::new(40.0, 30.0), IM_COL32_WHITE);
        list.add_rect_ex(
            Vec2::new(10.0, 10.0),
            Vec2::new(60.0, 50.0),
            IM_COL32_WHITE,
            6.0,
            DrawFlags::ROUND_CORNERS_TOP,
            1.5,
        );
        list.add_rect_filled_ex(
            Vec2::new(70.0, 10.0),
            Vec2::new(120.0, 60.0),
            IM_COL32_WHITE,
            8.0,
            DrawFlags::ROUND_CORNERS_ALL,
        );

        // Non-AA path check
        list.flags = DrawListFlags::NONE;
        list.add_polyline(
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(20.0, 0.0),
                Vec2::new(20.0, 20.0),
            ],
            IM_COL32_WHITE,
            DrawFlags::CLOSED,
            2.0,
        );
        list.add_convex_poly_filled(
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(20.0, 0.0),
                Vec2::new(10.0, 20.0),
            ],
            IM_COL32_WHITE,
        );

        assert_indices_valid(&list);
        let data = list.to_draw_data([800.0, 600.0]);
        assert!(data.valid);
        assert_eq!(data.vertices.len(), list.vtx_buffer.len());
        assert_eq!(data.indices.len(), list.idx_buffer.len());
        assert_eq!(data.commands.len(), list.cmd_buffer.len());
    }

    #[test]
    fn splitter_orders_and_merges_channels() {
        let mut list = DrawList::new();
        let mut splitter = DrawListSplitter::new();

        splitter.split(&mut list, 2);
        // Emit foreground first on channel 1.
        splitter.set_current_channel(&mut list, 1);
        list.add_rect_filled(Vec2::new(10.0, 10.0), Vec2::new(20.0, 20.0), IM_COL32_WHITE);

        // Emit background second on channel 0.
        splitter.set_current_channel(&mut list, 0);
        list.add_rect_filled(Vec2::new(0.0, 0.0), Vec2::new(30.0, 30.0), IM_COL32_WHITE);

        splitter.merge(&mut list);
        assert_eq!(list.vtx_buffer.len(), 8);
        assert_eq!(list.idx_buffer.len(), 12);
        assert_eq!(list.cmd_buffer.len(), 1);
        assert_eq!(list.cmd_buffer[0].elem_count, 12);
        // First quad in merged index buffer must reference channel 0 (vertex 4..8).
        assert_eq!(list.idx_buffer[0], 4);
        assert_eq!(list.idx_buffer[6], 0);
        assert_indices_valid(&list);
    }

    #[test]
    fn font_atlas_white_pixel_and_metrics() {
        let mut atlas = FontAtlas::new();
        assert_eq!(FontAtlas::white_pixel_rgba8(), [255, 255, 255, 255]);
        atlas.set_white_pixel_texture(7, Vec2::new(0.25, 0.75));
        assert_eq!(atlas.tex_id_white_pixel, 7);
        assert_eq!(atlas.tex_id, 7);

        let sz = atlas.calc_text_size("AB\nCDEF");
        assert!(sz.x > 0.0);
        assert_eq!(sz.y, atlas.font_size * 2.0);
    }
}
