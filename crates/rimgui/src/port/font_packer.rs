// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Safe-Rust 1:1 port of `imstb_rectpack.h` (stb_rect_pack.h v1.01) Skyline
//! Bottom-Left 2D rectangle packer used by Dear ImGui's `ImFontAtlas`.
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, and zero
//! `Rc<RefCell<_>>`. Internal skyline and free lists are stored inside a flat
//! `Vec<PackNode>` pool indexed by `usize`.
//!
//! Includes:
//! - [`PackNode`], [`PackRect`], [`PackHeuristic`], [`RectPackContext`]
//! - [`RectPackContext::init_target`] and [`RectPackContext::pack_rects`]
//! - Both `BottomLeft` (`BL_sortHeight`) and `BestFit` (`BF_sortHeight`)
//!   heuristics with the right-aligned Best-Fit candidate pass
//! - [`AtlasCustomRect`] and UV helpers matching `ImFontAtlasCustomRect`
//! - [`ShelfPacker`] standalone FFDH shelf packer and disjoint shelf fallback
//! - [`PackStats`] utilization and waste metrics
//! - Skyline segment iteration and verification helpers

// ---------------------------------------------------------------------------
// Core types & constants
// ---------------------------------------------------------------------------

/// Sentinel value indicating an unpacked [`AtlasCustomRect`] coordinate.
pub const CUSTOM_RECT_INVALID_POS: i32 = -1;

/// Heuristic used by [`RectPackContext`] when choosing a skyline placement.
///
/// Mirrors Dear ImGui's `STBRP_HEURISTIC_Skyline_*` constants.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PackHeuristic {
    /// Place at the minimum vertical position, breaking ties by leftmost `x`
    /// (`STBRP_HEURISTIC_Skyline_BL_sortHeight`).
    #[default]
    BottomLeft,
    /// Place at the minimum vertical position, breaking ties by smallest
    /// wasted area below the rectangle, then leftmost `x`; also evaluates
    /// right-aligned placements (`STBRP_HEURISTIC_Skyline_BF_sortHeight`).
    BestFit,
}

/// A single skyline segment node stored in [`RectPackContext`]'s flat pool.
///
/// Mirrors `stbrp_node`. The segment covers horizontal span `[x, next.x)` at
/// vertical height `y`. The final sentinel node has `x == width`, `y == 0`,
/// and `next == None`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PackNode {
    /// Left X coordinate of this skyline segment (inclusive).
    pub x: i32,
    /// Top Y coordinate (occupied height) of this skyline segment.
    pub y: i32,
    /// Index of the next skyline or free-list node in the pool, if any.
    pub next: Option<usize>,
}

/// A rectangle submitted to [`RectPackContext::pack_rects`] or [`ShelfPacker`].
///
/// Mirrors `stbrp_rect`. Input fields are `id`, `w`, `h`; output fields are
/// `x`, `y`, and `was_packed`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PackRect {
    /// Caller-defined identifier preserved untouched across sorting/packing.
    pub id: i32,
    /// Requested width in pixels.
    pub w: i32,
    /// Requested height in pixels.
    pub h: i32,
    /// Packed left X coordinate (valid when `was_packed` is `true`).
    pub x: i32,
    /// Packed top Y coordinate (valid when `was_packed` is `true`).
    pub y: i32,
    /// Whether the rectangle was successfully placed in the target bin.
    pub was_packed: bool,
}

impl PackRect {
    /// Creates an unpacked rectangle request.
    #[inline]
    pub const fn new(id: i32, w: i32, h: i32) -> Self {
        Self {
            id,
            w,
            h,
            x: 0,
            y: 0,
            was_packed: false,
        }
    }

    /// Returns the exclusive right X coordinate (`x + w`).
    #[inline]
    pub const fn x1(&self) -> i32 {
        self.x + self.w
    }

    /// Returns the exclusive bottom Y coordinate (`y + h`).
    #[inline]
    pub const fn y1(&self) -> i32 {
        self.y + self.h
    }

    /// Returns the requested area in square pixels (using `i64` to avoid overflow).
    #[inline]
    pub const fn area(&self) -> i64 {
        if self.w <= 0 || self.h <= 0 {
            0
        } else {
            (self.w as i64) * (self.h as i64)
        }
    }

    /// Returns `true` if either dimension is zero.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }

    /// Returns `true` if this rectangle has valid non-negative dimensions and
    /// lies completely within `[0, width) x [0, height)`.
    #[inline]
    pub const fn fits_within(&self, width: i32, height: i32) -> bool {
        if self.w < 0 || self.h < 0 || width < 0 || height < 0 {
            return false;
        }
        if self.w == 0 || self.h == 0 {
            return self.x >= 0 && self.y >= 0 && self.x <= width && self.y <= height;
        }
        self.x >= 0
            && self.y >= 0
            && self.w <= width
            && self.h <= height
            && self.x <= width - self.w
            && self.y <= height - self.h
    }

    /// Returns `true` if two packed non-empty rectangles have positive-area
    /// intersection.
    #[inline]
    pub const fn overlaps(&self, other: &Self) -> bool {
        if !self.was_packed || !other.was_packed {
            return false;
        }
        if self.w <= 0 || self.h <= 0 || other.w <= 0 || other.h <= 0 {
            return false;
        }
        self.x < other.x + other.w
            && other.x < self.x + self.w
            && self.y < other.y + other.h
            && other.y < self.y + self.h
    }
}

/// Custom rectangle registered inside a font atlas (`ImFontAtlasCustomRect`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AtlasCustomRect {
    /// Caller-defined identifier.
    pub id: i32,
    /// Requested width in pixels.
    pub width: i32,
    /// Requested height in pixels.
    pub height: i32,
    /// Packed X coordinate in pixels (`CUSTOM_RECT_INVALID_POS` if unpacked).
    pub x: i32,
    /// Packed Y coordinate in pixels (`CUSTOM_RECT_INVALID_POS` if unpacked).
    pub y: i32,
    /// Optional Unicode codepoint associated with this custom glyph rect.
    pub glyph_id: u32,
    /// Whether this custom glyph carries full RGBA color data.
    pub glyph_colored: bool,
    /// Horizontal cursor advance when used as a custom font glyph.
    pub glyph_advance_x: f32,
    /// Draw offset `[x, y]` relative to the text cursor.
    pub glyph_offset: [f32; 2],
    /// Optional index of the owning font in an atlas font list.
    pub font_idx: Option<usize>,
}

impl Default for AtlasCustomRect {
    fn default() -> Self {
        Self {
            id: 0,
            width: 0,
            height: 0,
            x: CUSTOM_RECT_INVALID_POS,
            y: CUSTOM_RECT_INVALID_POS,
            glyph_id: 0,
            glyph_colored: false,
            glyph_advance_x: 0.0,
            glyph_offset: [0.0, 0.0],
            font_idx: None,
        }
    }
}

impl AtlasCustomRect {
    /// Creates a new unpacked custom rectangle.
    #[inline]
    pub const fn new(id: i32, width: i32, height: i32) -> Self {
        Self {
            id,
            width,
            height,
            x: CUSTOM_RECT_INVALID_POS,
            y: CUSTOM_RECT_INVALID_POS,
            glyph_id: 0,
            glyph_colored: false,
            glyph_advance_x: 0.0,
            glyph_offset: [0.0, 0.0],
            font_idx: None,
        }
    }

    /// Returns `true` if this rectangle has been packed into an atlas.
    #[inline]
    pub const fn is_packed(&self) -> bool {
        self.x != CUSTOM_RECT_INVALID_POS && self.y != CUSTOM_RECT_INVALID_POS
    }

    /// Converts this custom rect into a [`PackRect`] request.
    #[inline]
    pub const fn to_pack_rect(&self) -> PackRect {
        PackRect::new(self.id, self.width, self.height)
    }

    /// Applies the result of packing back onto this custom rect.
    #[inline]
    pub fn apply_pack_rect(&mut self, rect: &PackRect) {
        if rect.was_packed {
            self.x = rect.x;
            self.y = rect.y;
        } else {
            self.x = CUSTOM_RECT_INVALID_POS;
            self.y = CUSTOM_RECT_INVALID_POS;
        }
    }

    /// Returns normalized UV bounds `[u0, v0, u1, v1]` for an atlas of size
    /// `(atlas_w, atlas_h)`. Returns `[0.0; 4]` if unpacked or atlas size is zero.
    #[inline]
    pub fn uv_rect(&self, atlas_w: i32, atlas_h: i32) -> [f32; 4] {
        if !self.is_packed() || atlas_w <= 0 || atlas_h <= 0 {
            return [0.0; 4];
        }
        let inv_w = 1.0 / (atlas_w as f32);
        let inv_h = 1.0 / (atlas_h as f32);
        let u0 = (self.x as f32) * inv_w;
        let v0 = (self.y as f32) * inv_h;
        let u1 = ((self.x + self.width) as f32) * inv_w;
        let v1 = ((self.y + self.height) as f32) * inv_h;
        [u0, v0, u1, v1]
    }

    /// Returns the normalized UV center `[u, v]` of this packed rect.
    #[inline]
    pub fn uv_center(&self, atlas_w: i32, atlas_h: i32) -> [f32; 2] {
        let [u0, v0, u1, v1] = self.uv_rect(atlas_w, atlas_h);
        [(u0 + u1) * 0.5, (v0 + v1) * 0.5]
    }
}

/// Utilization and waste diagnostics produced after packing.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PackStats {
    /// Target atlas width in pixels.
    pub atlas_width: i32,
    /// Target atlas height in pixels.
    pub atlas_height: i32,
    /// Total target area (`atlas_width * atlas_height`).
    pub atlas_area: i64,
    /// Number of non-empty rectangles packed.
    pub packed_count: usize,
    /// Number of rectangles that failed to pack.
    pub failed_count: usize,
    /// Number of zero-area rectangles accepted with no space consumed.
    pub empty_count: usize,
    /// Sum of areas of all packed rectangles.
    pub packed_area: i64,
    /// Unused atlas area (`atlas_area - packed_area`).
    pub wasted_area: i64,
    /// Maximum `x + w` among packed non-empty rectangles.
    pub used_width: i32,
    /// Maximum `y + h` among packed non-empty rectangles.
    pub used_height: i32,
    /// Area trapped beneath the skyline profile that is not covered by packed rects.
    pub skyline_waste_area: i64,
    /// Number of active skyline segment nodes (excluding the right sentinel).
    pub active_nodes: usize,
    /// Number of nodes remaining in the free pool.
    pub free_nodes: usize,
    /// Ratio `packed_area / atlas_area` in `[0.0, 1.0]`.
    pub utilization: f32,
    /// Ratio `packed_area / (atlas_width * used_height)` in `[0.0, 1.0]`.
    pub row_utilization: f32,
}

/// Outcome returned by [`RectPackContext::pack_rects_with_fallback`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PackFallbackResult {
    /// `true` if every rectangle was packed (via skyline and/or shelf fallback).
    pub all_packed: bool,
    /// Count of rectangles placed by the primary skyline packer.
    pub skyline_packed: usize,
    /// Count of rectangles placed by the disjoint shelf fallback packer.
    pub shelf_packed: usize,
    /// Count of rectangles that could not be placed by either packer.
    pub failed_count: usize,
    /// `true` if the shelf fallback pass was invoked.
    pub used_shelf_fallback: bool,
}

/// Internal placement candidate returned by `skyline_find_best_pos`.
#[derive(Copy, Clone, Debug)]
struct FindResult {
    x: i32,
    y: i32,
    /// `None` means splice at `active_head`; `Some(idx)` means the predecessor
    /// node in the active list is `nodes[idx]`.
    prev_link: Option<usize>,
}

/// Iterator over active skyline segments `(x0, x1, y)`.
pub struct SkylineIter<'a> {
    nodes: &'a [PackNode],
    cur: Option<usize>,
}

impl<'a> Iterator for SkylineIter<'a> {
    type Item = (i32, i32, i32);

    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.cur?;
        let node = self.nodes[idx];
        let next_idx = node.next?;
        let next_x = self.nodes[next_idx].x;
        self.cur = Some(next_idx);
        Some((node.x, next_x, node.y))
    }
}

// ---------------------------------------------------------------------------
// RectPackContext (stbrp_context)
// ---------------------------------------------------------------------------

/// Skyline Bottom-Left / Best-Fit 2D rectangle packer context.
///
/// Mirrors `stbrp_context` from `imstb_rectpack.h` using a flat `Vec<PackNode>`
/// pool instead of raw pointers.
#[derive(Clone, Debug)]
pub struct RectPackContext {
    width: i32,
    height: i32,
    align: i32,
    allow_out_of_mem: bool,
    heuristic: PackHeuristic,
    num_nodes: usize,
    active_head: usize,
    free_head: Option<usize>,
    sentinel_end: usize,
    nodes: Vec<PackNode>,
    /// Reusable index scratch buffer to avoid re-allocating per `pack_rects` call.
    sort_indices: Vec<usize>,
}

impl Default for RectPackContext {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            align: 1,
            allow_out_of_mem: false,
            heuristic: PackHeuristic::BottomLeft,
            num_nodes: 0,
            active_head: 0,
            free_head: None,
            sentinel_end: 0,
            nodes: Vec::new(),
            sort_indices: Vec::new(),
        }
    }
}

impl RectPackContext {
    /// Creates an uninitialized context. Call [`Self::init_target`] before packing.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates and initializes a packer targeting a `width x height` bin with
    /// `num_nodes` working skyline nodes (plus two internal sentinel nodes).
    pub fn with_target(width: i32, height: i32, num_nodes: usize) -> Self {
        let mut ctx = Self::default();
        ctx.init_target(width, height, num_nodes);
        ctx
    }

    /// Initializes or resets the packer for a `width x height` target bin.
    ///
    /// Mirrors `stbrp_init_target`. If `num_nodes < width` and
    /// `allow_out_of_mem` is `false` (default), rectangle widths are rounded up
    /// to `align = ceil(width / num_nodes)` so node exhaustion cannot occur.
    pub fn init_target(&mut self, width: i32, height: i32, num_nodes: usize) {
        self.width = width.max(0);
        self.height = height.max(0);
        self.num_nodes = num_nodes;

        let total = num_nodes + 2;
        self.nodes.clear();
        self.nodes.reserve(total);

        // Indices 0..num_nodes form the initial free list.
        for i in 0..num_nodes {
            let next = if i + 1 < num_nodes {
                Some(i + 1)
            } else {
                None
            };
            self.nodes.push(PackNode { x: 0, y: 0, next });
        }
        self.free_head = if num_nodes > 0 { Some(0) } else { None };

        // Two extra sentinel nodes mirroring `context->extra[0..2]`.
        let start_idx = num_nodes;
        let end_idx = num_nodes + 1;
        self.nodes.push(PackNode {
            x: 0,
            y: 0,
            next: Some(end_idx),
        });
        self.nodes.push(PackNode {
            x: self.width,
            y: 0,
            next: None,
        });
        self.active_head = start_idx;
        self.sentinel_end = end_idx;

        self.recompute_align();
    }

    /// Resets the skyline to empty while preserving dimensions, node count,
    /// heuristic, and out-of-memory policy.
    pub fn reset(&mut self) {
        let (w, h, n) = (self.width, self.height, self.num_nodes);
        self.init_target(w, h, n);
    }

    /// Configures the placement heuristic (`stbrp_setup_heuristic`).
    #[inline]
    pub fn setup_heuristic(&mut self, heuristic: PackHeuristic) {
        self.heuristic = heuristic;
    }

    /// Controls whether the packer may disable width-alignment rounding and
    /// potentially run out of nodes (`stbrp_setup_allow_out_of_mem`).
    #[inline]
    pub fn setup_allow_out_of_mem(&mut self, allow_out_of_mem: bool) {
        self.allow_out_of_mem = allow_out_of_mem;
        self.recompute_align();
    }

    /// Returns the configured target width.
    #[inline]
    pub const fn width(&self) -> i32 {
        self.width
    }

    /// Returns the configured target height.
    #[inline]
    pub const fn height(&self) -> i32 {
        self.height
    }

    /// Returns the active width alignment quantum (`1` when `allow_out_of_mem`
    /// is enabled or `num_nodes >= width`).
    #[inline]
    pub const fn align(&self) -> i32 {
        self.align
    }

    /// Returns the currently selected placement heuristic.
    #[inline]
    pub const fn heuristic(&self) -> PackHeuristic {
        self.heuristic
    }

    /// Returns whether `allow_out_of_mem` mode is enabled.
    #[inline]
    pub const fn allow_out_of_mem(&self) -> bool {
        self.allow_out_of_mem
    }

    /// Returns the maximum Y coordinate currently reached by any skyline segment.
    pub fn max_skyline_y(&self) -> i32 {
        let mut max_y = 0i32;
        for (_, _, y) in self.iter_skyline() {
            if y > max_y {
                max_y = y;
            }
        }
        max_y
    }

    /// Returns the total area under the active skyline silhouette.
    pub fn skyline_under_area(&self) -> i64 {
        let mut total = 0i64;
        for (x0, x1, y) in self.iter_skyline() {
            total += (x1 - x0).max(0) as i64 * y.max(0) as i64;
        }
        total
    }

    /// Returns the number of active skyline segments (excluding the right sentinel).
    pub fn active_node_count(&self) -> usize {
        self.iter_skyline().count()
    }

    /// Returns the number of free nodes currently available in the pool.
    pub fn free_node_count(&self) -> usize {
        let mut count = 0usize;
        let mut cur = self.free_head;
        let limit = self.nodes.len();
        while let Some(idx) = cur {
            if count > limit {
                break;
            }
            count += 1;
            cur = self.nodes[idx].next;
        }
        count
    }

    /// Iterates over active skyline segments as `(x0, x1, y)` tuples from left
    /// to right.
    #[inline]
    pub fn iter_skyline(&self) -> SkylineIter<'_> {
        let cur = if self.nodes.is_empty() {
            None
        } else {
            Some(self.active_head)
        };
        SkylineIter {
            nodes: &self.nodes,
            cur,
        }
    }

    /// Packs a slice of rectangles using the configured heuristic, sorting by
    /// height descending (ties broken by width descending, then original index)
    /// and restoring results in the caller's original order.
    ///
    /// Mirrors `stbrp_pack_rects`. Returns `true` if all rectangles were packed.
    pub fn pack_rects(&mut self, rects: &mut [PackRect]) -> bool {
        self.pack_rects_with_order(rects, true)
    }

    /// Packs a slice of rectangles, optionally sorting by height descending
    /// first. When `sort` is `false`, rectangles are placed in slice order.
    pub fn pack_rects_with_order(&mut self, rects: &mut [PackRect], sort: bool) -> bool {
        if rects.is_empty() {
            return true;
        }

        // Reset outputs up front.
        for r in rects.iter_mut() {
            r.x = 0;
            r.y = 0;
            r.was_packed = false;
        }

        self.sort_indices.clear();
        self.sort_indices.extend(0..rects.len());

        if sort {
            self.sort_indices.sort_unstable_by(|&a, &b| {
                let ra = &rects[a];
                let rb = &rects[b];
                rb.h.cmp(&ra.h).then_with(|| rb.w.cmp(&ra.w)).then_with(|| a.cmp(&b))
            });
        }

        let mut all_packed = true;
        // Take scratch indices locally to keep disjoint borrows of `self` and `rects`.
        let indices = core::mem::take(&mut self.sort_indices);
        for &idx in &indices {
            let r = &mut rects[idx];
            if r.w < 0 || r.h < 0 {
                r.was_packed = false;
                all_packed = false;
            } else if r.w == 0 || r.h == 0 {
                // Empty rectangles require no atlas area.
                r.x = 0;
                r.y = 0;
                r.was_packed = true;
            } else if let Some((px, py)) = self.skyline_pack_rectangle(r.w, r.h) {
                r.x = px;
                r.y = py;
                r.was_packed = true;
            } else {
                r.was_packed = false;
                all_packed = false;
            }
        }
        self.sort_indices = indices;

        all_packed
    }

    /// Packs a single rectangle incrementally into the current skyline.
    ///
    /// Returns `Some((x, y))` on success or `None` if it does not fit or nodes
    /// are exhausted.
    pub fn pack_single(&mut self, w: i32, h: i32) -> Option<(i32, i32)> {
        if w < 0 || h < 0 {
            return None;
        }
        if w == 0 || h == 0 {
            return Some((0, 0));
        }
        self.skyline_pack_rectangle(w, h)
    }

    /// Packs rectangles with `padding` pixels reserved on the right and bottom
    /// of each non-empty rectangle (matching Dear ImGui's `TexGlyphPadding`).
    ///
    /// The reported `PackRect::w` and `PackRect::h` remain unmodified.
    pub fn pack_rects_padded(&mut self, rects: &mut [PackRect], padding: i32) -> bool {
        let pad = padding.max(0);
        if pad == 0 {
            return self.pack_rects(rects);
        }
        let mut expanded: Vec<PackRect> = rects
            .iter()
            .map(|r| {
                if r.w > 0 && r.h > 0 {
                    PackRect::new(r.id, r.w.saturating_add(pad), r.h.saturating_add(pad))
                } else {
                    *r
                }
            })
            .collect();
        let ok = self.pack_rects(&mut expanded);
        for (dst, src) in rects.iter_mut().zip(expanded.iter()) {
            dst.x = src.x;
            dst.y = src.y;
            dst.was_packed = src.was_packed;
        }
        ok
    }

    /// Attempts to pack `rects` using the skyline algorithm, and if any
    /// rectangles remain unpacked (e.g. due to node exhaustion in
    /// `allow_out_of_mem` mode), runs a disjoint [`ShelfPacker`] starting at
    /// [`Self::max_skyline_y`].
    ///
    /// Because the shelf pass only allocates in `[max_skyline_y, height)`,
    /// skyline-packed and shelf-packed rectangles are guaranteed not to overlap.
    pub fn pack_rects_with_fallback(&mut self, rects: &mut [PackRect]) -> PackFallbackResult {
        let skyline_ok = self.pack_rects(rects);
        let mut skyline_packed = 0usize;
        let mut remaining_indices = Vec::new();
        for (i, r) in rects.iter().enumerate() {
            if r.was_packed {
                skyline_packed += 1;
            } else if r.w > 0 && r.h > 0 {
                remaining_indices.push(i);
            }
        }

        if skyline_ok {
            return PackFallbackResult {
                all_packed: true,
                skyline_packed,
                shelf_packed: 0,
                failed_count: 0,
                used_shelf_fallback: false,
            };
        }

        let start_y = self.max_skyline_y();
        let mut shelf = ShelfPacker::new_at_y(self.width, self.height, start_y);
        remaining_indices.sort_unstable_by(|&a, &b| {
            let ra = &rects[a];
            let rb = &rects[b];
            rb.h.cmp(&ra.h).then_with(|| rb.w.cmp(&ra.w)).then_with(|| a.cmp(&b))
        });

        let mut shelf_packed = 0usize;
        let mut failed_count = 0usize;
        for &idx in &remaining_indices {
            if shelf.pack_rect(&mut rects[idx]) {
                shelf_packed += 1;
            } else {
                failed_count += 1;
            }
        }

        // Include any negative-sized rects that were skipped above.
        let neg_failed = rects.iter().filter(|r| !r.was_packed && (r.w < 0 || r.h < 0)).count();
        failed_count += neg_failed;

        PackFallbackResult {
            all_packed: failed_count == 0,
            skyline_packed,
            shelf_packed,
            failed_count,
            used_shelf_fallback: true,
        }
    }

    /// Computes utilization and waste statistics for `rects` against this context.
    pub fn stats(&self, rects: &[PackRect]) -> PackStats {
        let mut stats = compute_pack_stats(self.width, self.height, rects);
        let under = self.skyline_under_area();
        stats.skyline_waste_area = (under - stats.packed_area).max(0);
        stats.active_nodes = self.active_node_count();
        stats.free_nodes = self.free_node_count();
        stats
    }

    /// Verifies internal skyline and free-list structural invariants.
    pub fn verify_skyline_invariants(&self) -> bool {
        if self.nodes.len() != self.num_nodes + 2 {
            return false;
        }
        let sentinel = self.nodes[self.sentinel_end];
        if sentinel.x != self.width || sentinel.y != 0 || sentinel.next.is_some() {
            return false;
        }

        // Walk active list checking strictly increasing X and valid Y.
        let mut active_count = 0usize;
        let mut cur = Some(self.active_head);
        let mut prev_x: Option<i32> = None;
        let limit = self.nodes.len();
        let mut reached_sentinel = false;

        while let Some(idx) = cur {
            if active_count > limit {
                return false; // cycle detected
            }
            let node = self.nodes[idx];
            if idx == self.sentinel_end {
                reached_sentinel = true;
                break;
            }
            if node.y < 0 || node.y > self.height {
                return false;
            }
            if node.x < 0 || node.x >= self.width {
                return false;
            }
            if let Some(px) = prev_x {
                if node.x <= px {
                    return false;
                }
            } else if node.x != 0 {
                return false;
            }
            prev_x = Some(node.x);
            active_count += 1;
            cur = node.next;
        }

        if !reached_sentinel {
            return false;
        }

        // Walk free list checking for cycles and counting nodes.
        let mut free_count = 0usize;
        let mut fcur = self.free_head;
        while let Some(idx) = fcur {
            if free_count > limit || idx == self.sentinel_end {
                return false;
            }
            free_count += 1;
            fcur = self.nodes[idx].next;
        }

        active_count + free_count + 1 == self.nodes.len()
    }

    // -----------------------------------------------------------------------
    // Internal skyline mechanics (1:1 port of imstb_rectpack.h)
    // -----------------------------------------------------------------------

    #[inline]
    fn recompute_align(&mut self) {
        if self.allow_out_of_mem || self.num_nodes == 0 || self.width <= 0 {
            self.align = 1;
        } else {
            let n = self.num_nodes as i64;
            let w = self.width as i64;
            let a = (w + n - 1) / n;
            self.align = a.clamp(1, i32::MAX as i64) as i32;
        }
    }

    #[inline]
    fn align_width(&self, w: i32) -> i32 {
        if self.align <= 1 {
            return w;
        }
        let rem = (w.saturating_add(self.align - 1)) % self.align;
        w.saturating_add(self.align - 1) - rem
    }

    #[inline]
    fn alloc_node(&mut self) -> Option<usize> {
        let idx = self.free_head?;
        self.free_head = self.nodes[idx].next;
        Some(idx)
    }

    #[inline]
    fn free_node(&mut self, idx: usize) {
        self.nodes[idx].next = self.free_head;
        self.free_head = Some(idx);
    }

    /// Finds the minimum Y height and trapped waste area across `[x0, x0 + width)`.
    ///
    /// Mirrors `stbrp__skyline_find_min_y` with exact clamping at both `x0` and
    /// `x0 + width` and `i64` waste accumulation.
    fn skyline_find_min_y(&self, first_idx: usize, x0: i32, width: i32) -> (i32, i64) {
        let x1 = x0 + width;
        let mut min_y = 0i32;
        let mut waste_area = 0i64;
        let mut visited_width = 0i64;
        let mut cur = Some(first_idx);

        while let Some(idx) = cur {
            let node = self.nodes[idx];
            if node.x >= x1 {
                break;
            }
            let next_x = match node.next {
                Some(next_idx) => self.nodes[next_idx].x,
                None => self.width,
            };
            let span_start = node.x.max(x0);
            let span_end = next_x.min(x1);
            let span = (span_end - span_start).max(0) as i64;
            if span > 0 {
                if node.y > min_y {
                    waste_area += visited_width * (node.y - min_y) as i64;
                    min_y = node.y;
                } else {
                    waste_area += span * (min_y - node.y) as i64;
                }
                visited_width += span;
            }
            cur = node.next;
        }

        (min_y, waste_area)
    }

    /// Searches active skyline nodes for the best placement of a `req_w x req_h`
    /// rectangle (`stbrp__skyline_find_best_pos`).
    fn skyline_find_best_pos(&self, req_w: i32, req_h: i32) -> Option<FindResult> {
        let align_w = self.align_width(req_w);
        if align_w <= 0 || align_w > self.width || req_h <= 0 || req_h > self.height {
            return None;
        }
        if self.nodes.is_empty() {
            return None;
        }

        let max_x = self.width - align_w;
        let max_y = self.height - req_h;

        let mut best_y = i32::MAX;
        let mut best_waste = i64::MAX;
        let mut best_x = i32::MAX;
        let mut best_prev: Option<usize> = None;
        let mut found = false;

        // Pass 1: left-aligned against every active skyline node.
        let mut prev: Option<usize> = None;
        let mut cur = Some(self.active_head);
        while let Some(idx) = cur {
            let node = self.nodes[idx];
            if node.next.is_none() || node.x > max_x {
                break;
            }
            let (y, waste) = self.skyline_find_min_y(idx, node.x, align_w);
            if y <= max_y {
                let is_better = match self.heuristic {
                    PackHeuristic::BottomLeft => !found || y < best_y,
                    PackHeuristic::BestFit => {
                        !found || y < best_y || (y == best_y && waste < best_waste)
                    }
                };
                if is_better {
                    best_y = y;
                    best_waste = waste;
                    best_x = node.x;
                    best_prev = prev;
                    found = true;
                }
            }
            prev = Some(idx);
            cur = node.next;
        }

        // Pass 2 (BestFit only): right-aligned against every skyline node `tail`
        // with `tail.x >= align_w`, including the right wall sentinel.
        if self.heuristic == PackHeuristic::BestFit {
            let mut tail = Some(self.active_head);
            while let Some(t_idx) = tail {
                if self.nodes[t_idx].x >= align_w {
                    break;
                }
                tail = self.nodes[t_idx].next;
            }

            let mut scan_prev: Option<usize> = None;
            let mut scan_node = self.active_head;
            while let Some(t_idx) = tail {
                let xpos = self.nodes[t_idx].x - align_w;
                while let Some(next_idx) = self.nodes[scan_node].next {
                    if self.nodes[next_idx].x <= xpos {
                        scan_prev = Some(scan_node);
                        scan_node = next_idx;
                    } else {
                        break;
                    }
                }
                let (y, waste) = self.skyline_find_min_y(scan_node, xpos, align_w);
                if y <= max_y {
                    let is_better = !found
                        || y < best_y
                        || (y == best_y
                            && (waste < best_waste
                                || (waste == best_waste && xpos < best_x)));
                    if is_better {
                        best_y = y;
                        best_waste = waste;
                        best_x = xpos;
                        best_prev = scan_prev;
                        found = true;
                    }
                }
                tail = self.nodes[t_idx].next;
            }
        }

        if found {
            Some(FindResult {
                x: best_x,
                y: best_y,
                prev_link: best_prev,
            })
        } else {
            None
        }
    }

    /// Inserts a rectangle into the skyline (`stbrp__skyline_pack_rectangle`).
    ///
    /// Leaves the skyline completely unchanged if placement or node allocation fails.
    fn skyline_pack_rectangle(&mut self, req_w: i32, req_h: i32) -> Option<(i32, i32)> {
        if req_w <= 0 || req_h <= 0 || self.width <= 0 || self.height <= 0 {
            return None;
        }
        let res = self.skyline_find_best_pos(req_w, req_h)?;
        let align_w = self.align_width(req_w);
        if res.x > self.width - align_w || res.y > self.height - req_h {
            return None;
        }

        // Validate target link before mutating or allocating any node.
        let (splice_after_existing, cur_idx) = match res.prev_link {
            None => {
                let head = self.active_head;
                if self.nodes[head].x < res.x {
                    let next = self.nodes[head].next?;
                    (Some(head), next)
                } else {
                    (None, head)
                }
            }
            Some(prev_idx) => {
                let cur = self.nodes[prev_idx].next?;
                if self.nodes[cur].x < res.x {
                    let next = self.nodes[cur].next?;
                    (Some(cur), next)
                } else {
                    (Some(prev_idx), cur)
                }
            }
        };

        let new_idx = self.alloc_node()?;
        let x_end = res.x + align_w;
        let new_y = res.y + req_h;
        self.nodes[new_idx] = PackNode {
            x: res.x,
            y: new_y,
            next: None,
        };

        match splice_after_existing {
            None => {
                self.active_head = new_idx;
            }
            Some(left_idx) => {
                self.nodes[left_idx].next = Some(new_idx);
            }
        }

        // Remove all nodes strictly covered by `[res.x, x_end)`.
        // The right sentinel (`next == None`) is never freed.
        let mut scan_idx = cur_idx;
        while let Some(next_idx) = self.nodes[scan_idx].next {
            let next_x = self.nodes[next_idx].x;
            if next_x <= x_end {
                let old = scan_idx;
                scan_idx = next_idx;
                self.free_node(old);
            } else {
                break;
            }
        }

        // Shift the first surviving non-sentinel node to begin at `x_end`.
        if self.nodes[scan_idx].next.is_some() && self.nodes[scan_idx].x < x_end {
            self.nodes[scan_idx].x = x_end;
        }

        self.nodes[new_idx].next = Some(scan_idx);

        // Merge with immediate right neighbor when heights match (never merge sentinel).
        if self.nodes[scan_idx].next.is_some() && self.nodes[scan_idx].y == new_y {
            let after = self.nodes[scan_idx].next;
            self.nodes[new_idx].next = after;
            self.free_node(scan_idx);
        }

        // Merge with immediate left neighbor when heights match.
        if let Some(left_idx) = splice_after_existing {
            if self.nodes[left_idx].y == new_y {
                let after = self.nodes[new_idx].next;
                self.nodes[left_idx].next = after;
                self.free_node(new_idx);
            }
        }

        Some((res.x, res.y))
    }
}

// ---------------------------------------------------------------------------
// Shelf fallback packer (FFDH)
// ---------------------------------------------------------------------------

/// A horizontal row inside a [`ShelfPacker`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Shelf {
    /// Top Y coordinate of the shelf.
    pub y: i32,
    /// Fixed height of the shelf.
    pub height: i32,
    /// Next free X coordinate along this shelf.
    pub cursor_x: i32,
}

/// First-Fit Decreasing Height (FFDH) shelf packer used either standalone or as
/// a zero-node-overhead fallback for [`RectPackContext`].
#[derive(Clone, Debug)]
pub struct ShelfPacker {
    width: i32,
    height: i32,
    start_y: i32,
    next_y: i32,
    shelves: Vec<Shelf>,
}

impl ShelfPacker {
    /// Creates a new shelf packer covering `[0, width) x [0, height)`.
    #[inline]
    pub fn new(width: i32, height: i32) -> Self {
        Self::new_at_y(width, height, 0)
    }

    /// Creates a new shelf packer restricted to rows `[start_y, height)`.
    #[inline]
    pub fn new_at_y(width: i32, height: i32, start_y: i32) -> Self {
        let clamped_start = start_y.clamp(0, height.max(0));
        Self {
            width: width.max(0),
            height: height.max(0),
            start_y: clamped_start,
            next_y: clamped_start,
            shelves: Vec::new(),
        }
    }

    /// Clears all shelves and resets the vertical cursor to `start_y`.
    pub fn reset(&mut self) {
        self.shelves.clear();
        self.next_y = self.start_y;
    }

    /// Returns the active shelves.
    #[inline]
    pub fn shelves(&self) -> &[Shelf] {
        &self.shelves
    }

    /// Attempts to place a single rectangle on the first shelf that fits (or
    /// opens a new shelf if height permits).
    pub fn pack_rect(&mut self, rect: &mut PackRect) -> bool {
        if rect.w < 0 || rect.h < 0 {
            rect.x = 0;
            rect.y = 0;
            rect.was_packed = false;
            return false;
        }
        if rect.w == 0 || rect.h == 0 {
            rect.x = 0;
            rect.y = self.start_y;
            rect.was_packed = true;
            return true;
        }
        if rect.w > self.width || rect.h > self.height - self.start_y {
            rect.was_packed = false;
            return false;
        }

        // First-fit among existing shelves.
        for shelf in &mut self.shelves {
            if rect.h <= shelf.height && rect.w <= self.width - shelf.cursor_x {
                rect.x = shelf.cursor_x;
                rect.y = shelf.y;
                rect.was_packed = true;
                shelf.cursor_x += rect.w;
                return true;
            }
        }

        // Open a new shelf if enough vertical space remains.
        if rect.h <= self.height - self.next_y {
            let y = self.next_y;
            self.shelves.push(Shelf {
                y,
                height: rect.h,
                cursor_x: rect.w,
            });
            self.next_y += rect.h;
            rect.x = 0;
            rect.y = y;
            rect.was_packed = true;
            return true;
        }

        rect.was_packed = false;
        false
    }

    /// Packs a slice of rectangles using FFDH (sorted by height descending,
    /// width descending, original index ascending).
    pub fn pack_rects(&mut self, rects: &mut [PackRect]) -> bool {
        for r in rects.iter_mut() {
            r.x = 0;
            r.y = 0;
            r.was_packed = false;
        }
        let mut indices: Vec<usize> = (0..rects.len()).collect();
        indices.sort_unstable_by(|&a, &b| {
            let ra = &rects[a];
            let rb = &rects[b];
            rb.h.cmp(&ra.h).then_with(|| rb.w.cmp(&ra.w)).then_with(|| a.cmp(&b))
        });

        let mut all_packed = true;
        for idx in indices {
            if !self.pack_rect(&mut rects[idx]) {
                all_packed = false;
            }
        }
        all_packed
    }

    /// Computes utilization and waste statistics for `rects` packed into this bin.
    #[inline]
    pub fn stats(&self, rects: &[PackRect]) -> PackStats {
        let mut s = compute_pack_stats(self.width, self.height, rects);
        let shelf_total: i64 = self
            .shelves
            .iter()
            .map(|sh| sh.cursor_x as i64 * sh.height as i64)
            .sum();
        s.skyline_waste_area = (shelf_total - s.packed_area).max(0);
        s
    }
}

// ---------------------------------------------------------------------------
// Free helper functions
// ---------------------------------------------------------------------------

/// Packs a slice of [`AtlasCustomRect`] entries using `ctx`, updating each
/// rect's `x`/`y` coordinates in place.
pub fn pack_custom_rects(ctx: &mut RectPackContext, custom_rects: &mut [AtlasCustomRect]) -> bool {
    let mut pack_rects: Vec<PackRect> = custom_rects.iter().map(AtlasCustomRect::to_pack_rect).collect();
    let ok = ctx.pack_rects(&mut pack_rects);
    for (custom, packed) in custom_rects.iter_mut().zip(pack_rects.iter()) {
        custom.apply_pack_rect(packed);
    }
    ok
}

/// Computes utilization and waste metrics for a packed slice against an atlas of
/// dimensions `(width, height)`.
pub fn compute_pack_stats(width: i32, height: i32, rects: &[PackRect]) -> PackStats {
    let w = width.max(0);
    let h = height.max(0);
    let atlas_area = (w as i64) * (h as i64);

    let mut packed_count = 0usize;
    let mut failed_count = 0usize;
    let mut empty_count = 0usize;
    let mut packed_area = 0i64;
    let mut used_width = 0i32;
    let mut used_height = 0i32;

    for r in rects {
        if !r.was_packed {
            failed_count += 1;
        } else if r.w == 0 || r.h == 0 {
            empty_count += 1;
        } else {
            packed_count += 1;
            packed_area += r.area();
            used_width = used_width.max(r.x.saturating_add(r.w));
            used_height = used_height.max(r.y.saturating_add(r.h));
        }
    }

    let wasted_area = (atlas_area - packed_area).max(0);
    let utilization = if atlas_area > 0 {
        (packed_area as f64 / atlas_area as f64) as f32
    } else {
        0.0
    };
    let row_area = (w as i64) * (used_height.max(0) as i64);
    let row_utilization = if row_area > 0 {
        (packed_area as f64 / row_area as f64) as f32
    } else {
        0.0
    };

    PackStats {
        atlas_width: w,
        atlas_height: h,
        atlas_area,
        packed_count,
        failed_count,
        empty_count,
        packed_area,
        wasted_area,
        used_width,
        used_height,
        skyline_waste_area: 0,
        active_nodes: 0,
        free_nodes: 0,
        utilization,
        row_utilization,
    }
}

/// Returns `true` if no two packed non-empty rectangles in `rects` overlap.
pub fn verify_no_overlap(rects: &[PackRect]) -> bool {
    for i in 0..rects.len() {
        if !rects[i].was_packed || rects[i].w <= 0 || rects[i].h <= 0 {
            continue;
        }
        for j in (i + 1)..rects.len() {
            if rects[i].overlaps(&rects[j]) {
                return false;
            }
        }
    }
    true
}

/// Returns `true` if every packed rectangle in `rects` lies completely within
/// `[0, width) x [0, height)`.
pub fn verify_within_bounds(rects: &[PackRect], width: i32, height: i32) -> bool {
    rects
        .iter()
        .filter(|r| r.was_packed)
        .all(|r| r.fits_within(width, height))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple deterministic xorshift32 PRNG (zero external dependencies).
    struct Rng(u32);

    impl Rng {
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            x
        }

        fn range(&mut self, lo: i32, hi: i32) -> i32 {
            let span = (hi - lo + 1) as u32;
            lo + (self.next_u32() % span) as i32
        }
    }

    fn make_glyph_workload(count: usize, seed: u32) -> Vec<PackRect> {
        let mut rng = Rng(seed);
        (0..count)
            .map(|i| PackRect::new(i as i32, rng.range(4, 20), rng.range(6, 28)))
            .collect()
    }

    #[test]
    fn init_target_invariants_and_align() {
        let mut ctx = RectPackContext::with_target(256, 128, 256);
        assert_eq!(ctx.width(), 256);
        assert_eq!(ctx.height(), 128);
        assert_eq!(ctx.align(), 1);
        assert_eq!(ctx.active_node_count(), 1);
        assert_eq!(ctx.free_node_count(), 256);
        assert!(ctx.verify_skyline_invariants());

        let segs: Vec<_> = ctx.iter_skyline().collect();
        assert_eq!(segs, vec![(0, 256, 0)]);

        ctx.init_target(256, 128, 64);
        assert_eq!(ctx.align(), 4);
        assert!(ctx.verify_skyline_invariants());

        ctx.setup_allow_out_of_mem(true);
        assert_eq!(ctx.align(), 1);
        ctx.setup_allow_out_of_mem(false);
        assert_eq!(ctx.align(), 4);
    }

    #[test]
    fn pack_empty_zero_and_negative_rects() {
        let mut ctx = RectPackContext::with_target(64, 64, 64);
        let mut empty: [PackRect; 0] = [];
        assert!(ctx.pack_rects(&mut empty));

        let mut rects = [
            PackRect::new(1, 0, 10),
            PackRect::new(2, 10, 0),
            PackRect::new(3, 0, 0),
            PackRect::new(4, 16, 16),
        ];
        assert!(ctx.pack_rects(&mut rects));
        assert!(rects.iter().all(|r| r.was_packed));
        assert!(verify_no_overlap(&rects));
        assert!(verify_within_bounds(&rects, 64, 64));
        assert!(ctx.verify_skyline_invariants());

        let mut neg = [PackRect::new(9, -4, 8), PackRect::new(10, 8, 8)];
        assert!(!ctx.pack_rects(&mut neg));
        assert!(!neg[0].was_packed);
        assert!(neg[1].was_packed);
    }

    #[test]
    fn pack_single_exact_fit_and_oversized() {
        let mut ctx = RectPackContext::with_target(128, 64, 128);
        let mut rects = [PackRect::new(0, 128, 64)];
        assert!(ctx.pack_rects(&mut rects));
        assert_eq!((rects[0].x, rects[0].y, rects[0].was_packed), (0, 0, true));
        let stats = ctx.stats(&rects);
        assert!((stats.utilization - 1.0).abs() < 1e-6);
        assert_eq!(stats.wasted_area, 0);
        assert!(ctx.verify_skyline_invariants());

        let mut too_big = [PackRect::new(1, 129, 10), PackRect::new(2, 10, 65)];
        ctx.reset();
        assert!(!ctx.pack_rects(&mut too_big));
        assert!(!too_big[0].was_packed);
        assert!(!too_big[1].was_packed);
    }

    #[test]
    fn pack_identical_squares_perfect_fill() {
        let mut ctx = RectPackContext::with_target(64, 64, 64);
        let mut rects: Vec<_> = (0..16).map(|i| PackRect::new(i, 16, 16)).collect();
        assert!(ctx.pack_rects(&mut rects));
        assert!(verify_no_overlap(&rects));
        assert!(verify_within_bounds(&rects, 64, 64));
        assert!(ctx.verify_skyline_invariants());
        let stats = ctx.stats(&rects);
        assert_eq!(stats.packed_count, 16);
        assert_eq!(stats.packed_area, 4096);
        assert_eq!(stats.wasted_area, 0);
        assert_eq!(stats.skyline_waste_area, 0);
        assert_eq!(stats.active_nodes, 1); // collinear merge collapsed all 4 columns
    }

    #[test]
    fn pack_glyph_workload_bottom_left_and_best_fit() {
        for heuristic in [PackHeuristic::BottomLeft, PackHeuristic::BestFit] {
            let mut ctx = RectPackContext::with_target(256, 256, 256);
            ctx.setup_heuristic(heuristic);
            let mut rects = make_glyph_workload(200, 0xC0FF_EE42);
            assert!(ctx.pack_rects(&mut rects));
            assert!(verify_no_overlap(&rects));
            assert!(verify_within_bounds(&rects, 256, 256));
            assert!(ctx.verify_skyline_invariants());
            let stats = ctx.stats(&rects);
            assert_eq!(stats.packed_count, 200);
            assert_eq!(stats.failed_count, 0);
            assert!(stats.utilization > 0.50);
            assert!(stats.row_utilization > 0.75);
        }
    }

    #[test]
    fn best_fit_prefers_zero_waste_pocket_and_right_align() {
        // Build a stepped skyline: [0,20)@20, [20,50)@5, [50,80)@20.
        let mut ctx = RectPackContext::with_target(80, 60, 80);
        ctx.setup_heuristic(PackHeuristic::BestFit);
        assert_eq!(ctx.pack_single(20, 20), Some((0, 0)));
        assert_eq!(ctx.pack_single(30, 5), Some((20, 0)));
        assert_eq!(ctx.pack_single(30, 20), Some((50, 0)));
        assert!(ctx.verify_skyline_invariants());

        // Packing a 20x10 rect should sit inside the valley [20,50) at y=5.
        let pos = ctx.pack_single(20, 10).expect("should fit in valley");
        assert_eq!(pos.1, 5);
        assert!(pos.0 >= 20 && pos.0 + 20 <= 50);
        assert!(ctx.verify_skyline_invariants());

        // Verify genuine right-aligned BestFit placement strictly inside a segment:
        // Skyline: [0,25)@10, [25,40)@20, [40,60)@0.
        // For a 30x10 rect:
        //   left-aligned  x=0  ([0,30))  -> y=20, waste=250
        //   right-aligned x=10 ([10,40)) -> y=20, waste=150  <-- winner!
        //   left-aligned  x=25 ([25,55)) -> y=20, waste=300
        //   right-aligned x=30 ([30,60)) -> y=20, waste=400
        let mut ctx2 = RectPackContext::with_target(60, 50, 60);
        ctx2.setup_heuristic(PackHeuristic::BestFit);
        assert_eq!(ctx2.pack_single(25, 10), Some((0, 0)));
        assert_eq!(ctx2.pack_single(15, 20), Some((25, 0)));
        assert!(ctx2.verify_skyline_invariants());
        let p = ctx2.pack_single(30, 10);
        assert_eq!(p, Some((10, 20)));
        assert!(ctx2.verify_skyline_invariants());
        let segs: Vec<_> = ctx2.iter_skyline().collect();
        assert_eq!(segs, vec![(0, 10, 10), (10, 40, 30), (40, 60, 0)]);
    }

    #[test]
    fn determinism_and_original_order_preservation() {
        let input = make_glyph_workload(120, 0x1234_5678);
        let mut a = input.clone();
        let mut b = input.clone();

        let mut ctx_a = RectPackContext::with_target(256, 256, 256);
        let mut ctx_b = RectPackContext::with_target(256, 256, 256);
        ctx_a.setup_heuristic(PackHeuristic::BestFit);
        ctx_b.setup_heuristic(PackHeuristic::BestFit);

        assert!(ctx_a.pack_rects(&mut a));
        assert!(ctx_b.pack_rects(&mut b));
        assert_eq!(a, b);
        assert_eq!(ctx_a.stats(&a), ctx_b.stats(&b));

        for (i, r) in a.iter().enumerate() {
            assert_eq!(r.id, i as i32);
            assert_eq!(r.w, input[i].w);
            assert_eq!(r.h, input[i].h);
        }
    }

    #[test]
    fn out_of_mem_graceful_and_alignment_mode() {
        // Strict alignment mode with fewer nodes than width never runs out of nodes.
        let mut aligned = RectPackContext::with_target(256, 256, 64);
        assert_eq!(aligned.align(), 4);
        let mut rects = make_glyph_workload(80, 0xDEAD_BEEF);
        assert!(aligned.pack_rects(&mut rects));
        assert!(verify_no_overlap(&rects));
        assert!(verify_within_bounds(&rects, 256, 256));
        assert!(aligned.verify_skyline_invariants());

        // allow_out_of_mem with very few nodes fails gracefully without panic.
        let mut tiny = RectPackContext::with_target(256, 256, 3);
        tiny.setup_allow_out_of_mem(true);
        let mut many: Vec<_> = (0..30).map(|i| PackRect::new(i, 7, 10 + (i % 7))).collect();
        let _ok = tiny.pack_rects(&mut many);
        assert!(verify_no_overlap(&many));
        assert!(verify_within_bounds(&many, 256, 256));
        assert!(tiny.verify_skyline_invariants());
    }

    #[test]
    fn custom_rects_and_uv_helpers() {
        let mut ctx = RectPackContext::with_target(128, 64, 128);
        let mut custom = [
            AtlasCustomRect {
                glyph_id: 'A' as u32,
                glyph_advance_x: 12.0,
                ..AtlasCustomRect::new(1, 16, 16)
            },
            AtlasCustomRect::new(2, 32, 16),
        ];
        assert!(!custom[0].is_packed());
        assert_eq!(custom[0].uv_rect(128, 64), [0.0; 4]);

        assert!(pack_custom_rects(&mut ctx, &mut custom));
        assert!(custom.iter().all(AtlasCustomRect::is_packed));

        let [u0, v0, u1, v1] = custom[0].uv_rect(128, 64);
        assert!(u0 >= 0.0 && u1 <= 1.0 && u1 > u0);
        assert!(v0 >= 0.0 && v1 <= 1.0 && v1 > v0);
        let [cu, cv] = custom[0].uv_center(128, 64);
        assert!((cu - (u0 + u1) * 0.5).abs() < 1e-6);
        assert!((cv - (v0 + v1) * 0.5).abs() < 1e-6);
    }

    #[test]
    fn shelf_packer_standalone_and_fallback() {
        let mut shelf = ShelfPacker::new(128, 128);
        let mut rects = make_glyph_workload(50, 0xFACE_B00C);
        assert!(shelf.pack_rects(&mut rects));
        assert!(verify_no_overlap(&rects));
        assert!(verify_within_bounds(&rects, 128, 128));
        let stats = shelf.stats(&rects);
        assert_eq!(stats.packed_count, 50);
        assert!(stats.utilization > 0.3);

        // Force skyline node exhaustion and verify disjoint shelf fallback.
        let mut ctx = RectPackContext::with_target(128, 256, 3);
        ctx.setup_allow_out_of_mem(true);
        let mut mixed: Vec<_> = (0..25).map(|i| PackRect::new(i, 11, 8 + (i % 9))).collect();
        let res = ctx.pack_rects_with_fallback(&mut mixed);
        assert_eq!(
            res.skyline_packed + res.shelf_packed + res.failed_count,
            mixed.len()
        );
        assert!(verify_no_overlap(&mixed));
        assert!(verify_within_bounds(&mixed, 128, 256));
        assert!(ctx.verify_skyline_invariants());
    }

    #[test]
    fn padded_packing_enforces_spacing() {
        let mut ctx = RectPackContext::with_target(128, 128, 128);
        let mut rects: Vec<_> = (0..12).map(|i| PackRect::new(i, 16, 16)).collect();
        let pad = 2;
        assert!(ctx.pack_rects_padded(&mut rects, pad));
        assert!(verify_no_overlap(&rects));
        assert!(verify_within_bounds(&rects, 128, 128));

        // Verify expanded rects (w+pad, h+pad) also do not overlap.
        let expanded: Vec<_> = rects
            .iter()
            .map(|r| PackRect {
                w: r.w + pad,
                h: r.h + pad,
                ..*r
            })
            .collect();
        assert!(verify_no_overlap(&expanded));
    }

    #[test]
    fn incremental_pack_and_reset_reproducible() {
        let mut ctx = RectPackContext::with_target(128, 128, 128);
        let first = [
            ctx.pack_single(32, 24),
            ctx.pack_single(40, 16),
            ctx.pack_single(56, 30),
        ];
        assert!(first.iter().all(Option::is_some));
        assert!(ctx.verify_skyline_invariants());

        ctx.reset();
        let second = [
            ctx.pack_single(32, 24),
            ctx.pack_single(40, 16),
            ctx.pack_single(56, 30),
        ];
        assert_eq!(first, second);
    }

    #[test]
    fn pack_stats_accuracy() {
        let mut ctx = RectPackContext::with_target(60, 50, 60);
        let mut rects = [
            PackRect::new(0, 20, 10), // (0,0)  area 200
            PackRect::new(1, 30, 20), // (20,0) area 600
            PackRect::new(2, 40, 10), // (0,20) area 400 -> bridges 20x10 pocket
            PackRect::new(3, 0, 15),  // empty
            PackRect::new(4, 200, 5), // fails
        ];
        // Pack in explicit order to create a deterministic trapped pocket.
        assert!(!ctx.pack_rects_with_order(&mut rects, false));
        assert_eq!((rects[0].x, rects[0].y), (0, 0));
        assert_eq!((rects[1].x, rects[1].y), (20, 0));
        assert_eq!((rects[2].x, rects[2].y), (0, 20));
        let s = ctx.stats(&rects);
        assert_eq!(s.atlas_area, 3000);
        assert_eq!(s.packed_count, 3);
        assert_eq!(s.empty_count, 1);
        assert_eq!(s.failed_count, 1);
        assert_eq!(s.packed_area, 1200);
        assert_eq!(s.wasted_area, 1800);
        assert_eq!(s.used_width, 50);
        assert_eq!(s.used_height, 30);
        assert!((s.utilization - 0.40).abs() < 1e-6);
        assert!((s.row_utilization - (1200.0 / 1800.0)).abs() < 1e-6);
        assert_eq!(s.skyline_waste_area, 200); // trapped 20x10 pocket at [0,20)x[10,20)
    }
}
