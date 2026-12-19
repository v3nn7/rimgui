// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure-Rust TTF atlas loader bridge connecting [`FontAtlas`] and [`Vec2`].
//!
//! Provides:
//! - Minimal safe TrueType (`head`, `hhea`, `maxp`, `hmtx`, `cmap` format 4/12,
//!   `loca`, `glyf`, `kern` format 0) parser with zero external dependencies and
//!   no `unsafe` code.
//! - Deterministic shelf-packing with automatic power-of-two atlas growth.
//! - Reserved solid white pixel block for `FontAtlas::tex_uv_white_pixel`.
//! - Multi-range glyph requests (ASCII, Latin-1, Polish diacritics, custom).
//! - Kerning/advance metadata and text measurement with kerning.
//! - Fallback glyph handling for missing codepoints.

use std::collections::{BTreeSet, HashMap};
use std::fmt;

use crate::draw::{FontAtlas, FontGlyph};
use crate::types::Vec2;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors produced when parsing a TTF font or packing a font atlas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TtfError {
    /// Missing or unrecognized SFNT header signature.
    InvalidHeader,
    /// A required TrueType table was not found in the table directory.
    MissingTable(&'static str),
    /// The input byte slice ended before a required field or table.
    BufferTooShort,
    /// A table contained invalid or unsupported structural data.
    InvalidFormat(&'static str),
    /// The glyph atlas could not fit all requested glyphs within max bounds.
    AtlasFull { width: u32, height: u32 },
    /// No supported Unicode `cmap` subtable (format 4 or 12) was found.
    UnsupportedCmapFormat(u16),
}

impl fmt::Display for TtfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => write!(f, "invalid TTF/SFNT header"),
            Self::MissingTable(tag) => write!(f, "missing required TTF table '{tag}'"),
            Self::BufferTooShort => write!(f, "TTF buffer ended unexpectedly"),
            Self::InvalidFormat(msg) => write!(f, "invalid TTF format: {msg}"),
            Self::AtlasFull { width, height } => {
                write!(f, "font atlas full at {width}x{height}")
            }
            Self::UnsupportedCmapFormat(fmt_id) => {
                write!(f, "unsupported cmap subtable format {fmt_id}")
            }
        }
    }
}

impl std::error::Error for TtfError {}

// ---------------------------------------------------------------------------
// Glyph Ranges (ASCII + Latin-1 + Polish diacritics)
// ---------------------------------------------------------------------------

/// Inclusive Unicode scalar range `[start, end]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GlyphRange {
    pub start: char,
    pub end: char,
}

impl GlyphRange {
    /// Printable ASCII (`0x0020..=0x007E`).
    pub const ASCII: Self = Self {
        start: '\u{0020}',
        end: '\u{007E}',
    };

    /// Latin-1 Supplement printable block (`0x00A0..=0x00FF`).
    pub const LATIN_1: Self = Self {
        start: '\u{00A0}',
        end: '\u{00FF}',
    };

    /// Replacement character range (`U+FFFD`).
    pub const REPLACEMENT: Self = Self {
        start: '\u{FFFD}',
        end: '\u{FFFD}',
    };

    /// All 18 Polish diacritic letters (uppercase and lowercase).
    pub const POLISH_DIACRITICS: [char; 18] = [
        'Ą', 'ą', 'Ć', 'ć', 'Ę', 'ę', 'Ł', 'ł', 'Ń', 'ń', 'Ó', 'ó', 'Ś', 'ś', 'Ź', 'ź', 'Ż', 'ż',
    ];

    /// Creates a new inclusive range. Swaps endpoints if `start > end`.
    #[inline]
    pub const fn new(start: char, end: char) -> Self {
        if (start as u32) <= (end as u32) {
            Self { start, end }
        } else {
            Self {
                start: end,
                end: start,
            }
        }
    }

    /// Creates a range containing a single character.
    #[inline]
    pub const fn single(ch: char) -> Self {
        Self { start: ch, end: ch }
    }

    /// Returns `true` if `ch` lies within `[start, end]`.
    #[inline]
    pub fn contains(&self, ch: char) -> bool {
        ch >= self.start && ch <= self.end
    }

    /// Iterates over every valid Unicode scalar value in `[start, end]`.
    pub fn iter(&self) -> impl Iterator<Item = char> {
        let start = self.start as u32;
        let end = self.end as u32;
        (start..=end).filter_map(char::from_u32)
    }
}

/// Ordered, deduplicated set of requested glyph codepoints.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlyphRangeSet {
    chars: BTreeSet<char>,
}

impl GlyphRangeSet {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Convenience preset covering ASCII + Latin-1 + Polish diacritics.
    pub fn default_latin_polish() -> Self {
        let mut set = Self::new();
        set.push_ascii();
        set.push_latin1();
        set.push_polish();
        set
    }

    /// Inserts all codepoints in `range`.
    pub fn push_range(&mut self, range: GlyphRange) -> &mut Self {
        for ch in range.iter() {
            self.chars.insert(ch);
        }
        self
    }

    /// Inserts a single codepoint.
    #[inline]
    pub fn push_char(&mut self, ch: char) -> &mut Self {
        self.chars.insert(ch);
        self
    }

    /// Inserts every character appearing in `text`.
    pub fn push_str(&mut self, text: &str) -> &mut Self {
        for ch in text.chars() {
            self.chars.insert(ch);
        }
        self
    }

    /// Adds printable ASCII (`0x20..=0x7E`).
    #[inline]
    pub fn push_ascii(&mut self) -> &mut Self {
        self.push_range(GlyphRange::ASCII)
    }

    /// Adds Latin-1 Supplement (`0xA0..=0xFF`).
    #[inline]
    pub fn push_latin1(&mut self) -> &mut Self {
        self.push_range(GlyphRange::LATIN_1)
    }

    /// Adds all 18 Polish diacritic letters (`ĄąĆćĘęŁłŃńÓóŚśŹźŻż`).
    pub fn push_polish(&mut self) -> &mut Self {
        for &ch in &GlyphRange::POLISH_DIACRITICS {
            self.chars.insert(ch);
        }
        self
    }

    #[inline]
    pub fn contains(&self, ch: char) -> bool {
        self.chars.contains(&ch)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.chars.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    /// Returns all requested codepoints in sorted Unicode order.
    pub fn collect_chars(&self) -> Vec<char> {
        self.chars.iter().copied().collect()
    }
}

// ---------------------------------------------------------------------------
// Shelf Packer
// ---------------------------------------------------------------------------

/// Integer rectangle inside the font atlas texture.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PackedRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl PackedRect {
    /// Returns the UV center of this rectangle for normalized texture size `(tex_w, tex_h)`.
    #[inline]
    pub fn center_uv(&self, tex_w: u32, tex_h: u32) -> Vec2 {
        let inv_w = if tex_w > 0 { 1.0 / tex_w as f32 } else { 0.0 };
        let inv_h = if tex_h > 0 { 1.0 / tex_h as f32 } else { 0.0 };
        Vec2::new(
            (self.x as f32 + self.w as f32 * 0.5) * inv_w,
            (self.y as f32 + self.h as f32 * 0.5) * inv_h,
        )
    }

    /// Returns `(u0, v0, u1, v1)` normalized UV bounds for `(tex_w, tex_h)`.
    #[inline]
    pub fn uv_bounds(&self, tex_w: u32, tex_h: u32) -> (f32, f32, f32, f32) {
        let inv_w = if tex_w > 0 { 1.0 / tex_w as f32 } else { 0.0 };
        let inv_h = if tex_h > 0 { 1.0 / tex_h as f32 } else { 0.0 };
        (
            self.x as f32 * inv_w,
            self.y as f32 * inv_h,
            (self.x + self.w) as f32 * inv_w,
            (self.y + self.h) as f32 * inv_h,
        )
    }
}

#[derive(Copy, Clone, Debug)]
struct Shelf {
    y: u32,
    height: u32,
    cursor_x: u32,
}

/// Deterministic shelf (row) rectangle packer with padding and grow support.
#[derive(Clone, Debug)]
pub struct ShelfPacker {
    width: u32,
    height: u32,
    padding: u32,
    next_y: u32,
    shelves: Vec<Shelf>,
    used_area: u64,
}

impl ShelfPacker {
    /// Creates a new shelf packer for a `width x height` texture with `padding` px gutters.
    pub fn new(width: u32, height: u32, padding: u32) -> Self {
        Self {
            width,
            height,
            padding,
            next_y: padding,
            shelves: Vec::new(),
            used_area: 0,
        }
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub fn padding(&self) -> u32 {
        self.padding
    }

    /// Approximate packed pixel ratio in `[0.0, 1.0]`.
    pub fn occupancy(&self) -> f32 {
        let total = u64::from(self.width) * u64::from(self.height);
        if total == 0 {
            0.0
        } else {
            (self.used_area as f64 / total as f64) as f32
        }
    }

    /// Reserves a solid square block for `FontAtlas::tex_uv_white_pixel`.
    pub fn reserve_white_pixel(&mut self, size: u32) -> Option<PackedRect> {
        let side = size.max(1);
        self.pack(side, side)
    }

    /// Packs a rectangle of size `w x h` using best-fit shelf selection.
    pub fn pack(&mut self, w: u32, h: u32) -> Option<PackedRect> {
        if w == 0 || h == 0 {
            // Zero-area glyphs (e.g. space) take no texture space.
            return Some(PackedRect {
                x: 0,
                y: 0,
                w: 0,
                h: 0,
            });
        }

        let needed_w = w.checked_add(self.padding)?;
        let needed_h = h.checked_add(self.padding)?;

        if self.padding.checked_add(needed_w)? > self.width
            || self.padding.checked_add(needed_h)? > self.height
        {
            return None;
        }

        // Best-fit existing shelf whose height fits `h` with minimal wasted vertical space.
        let mut best_idx: Option<usize> = None;
        let mut best_waste = u32::MAX;
        for (idx, shelf) in self.shelves.iter().enumerate() {
            if h <= shelf.height && shelf.cursor_x.saturating_add(needed_w) <= self.width {
                let waste = shelf.height - h;
                if waste < best_waste {
                    best_waste = waste;
                    best_idx = Some(idx);
                    if waste == 0 {
                        break;
                    }
                }
            }
        }

        if let Some(idx) = best_idx {
            let shelf = &mut self.shelves[idx];
            let rect = PackedRect {
                x: shelf.cursor_x,
                y: shelf.y,
                w,
                h,
            };
            shelf.cursor_x += needed_w;
            self.used_area += u64::from(w) * u64::from(h);
            return Some(rect);
        }

        // Otherwise open a new shelf.
        let shelf_end = self.next_y.checked_add(needed_h)?;
        if shelf_end > self.height {
            return None;
        }

        let rect = PackedRect {
            x: self.padding,
            y: self.next_y,
            w,
            h,
        };
        self.shelves.push(Shelf {
            y: self.next_y,
            height: h,
            cursor_x: self.padding + needed_w,
        });
        self.next_y = shelf_end;
        self.used_area += u64::from(w) * u64::from(h);
        Some(rect)
    }

    /// Expands the packer dimensions without moving already-packed rectangles.
    pub fn grow(&mut self, new_width: u32, new_height: u32) -> bool {
        if new_width < self.width || new_height < self.height {
            return false;
        }
        self.width = new_width;
        self.height = new_height;
        true
    }
}

// ---------------------------------------------------------------------------
// Kerning & Metrics Metadata
// ---------------------------------------------------------------------------

/// Scaled glyph positioning and bitmap dimensions.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct GlyphMetrics {
    pub advance_x: f32,
    pub left_side_bearing: f32,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub width: u32,
    pub height: u32,
}

/// Pairwise horizontal kerning adjustments in pixel units.
#[derive(Clone, Debug, Default)]
pub struct KerningTable {
    pairs: HashMap<(char, char), f32>,
}

impl KerningTable {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn insert(&mut self, left: char, right: char, kern_px: f32) {
        if kern_px.abs() > f32::EPSILON {
            self.pairs.insert((left, right), kern_px);
        } else {
            self.pairs.remove(&(left, right));
        }
    }

    #[inline]
    pub fn get(&self, left: char, right: char) -> f32 {
        self.pairs.get(&(left, right)).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.pairs.clear();
    }

    /// Measures text size using `atlas` glyph advances plus pairwise kerning.
    pub fn measure_text_with_kerning(&self, atlas: &FontAtlas, text: &str) -> Vec2 {
        if text.is_empty() {
            return Vec2::new(0.0, atlas.font_size);
        }
        let mut max_w = 0.0_f32;
        let mut line_w = 0.0_f32;
        let mut lines = 1_usize;
        let mut prev: Option<char> = None;

        for ch in text.chars() {
            if ch == '\n' {
                if line_w > max_w {
                    max_w = line_w;
                }
                line_w = 0.0;
                lines += 1;
                prev = None;
                continue;
            }
            if ch == '\r' {
                continue;
            }
            if let Some(p) = prev {
                line_w += self.get(p, ch);
            }
            let adv = atlas
                .glyphs
                .get(&ch)
                .map_or(atlas.fallback_advance_x, |g| g.advance_x);
            line_w += adv;
            prev = Some(ch);
        }

        if line_w > max_w {
            max_w = line_w;
        }
        Vec2::new(max_w, lines as f32 * atlas.font_size)
    }
}

// ---------------------------------------------------------------------------
// Atlas Config, Rasterized Glyph & Texture Output
// ---------------------------------------------------------------------------

/// Configuration controlling how glyphs are packed into a [`FontAtlas`].
#[derive(Clone, Debug, PartialEq)]
pub struct AtlasConfig {
    pub font_size: f32,
    pub padding: u32,
    pub white_pixel_size: u32,
    pub initial_width: u32,
    pub initial_height: u32,
    pub max_width: u32,
    pub max_height: u32,
    pub fallback_char: char,
    pub auto_grow: bool,
}

impl Default for AtlasConfig {
    fn default() -> Self {
        Self {
            font_size: 16.0,
            padding: 1,
            white_pixel_size: 2,
            initial_width: 256,
            initial_height: 128,
            max_width: 2048,
            max_height: 2048,
            fallback_char: '?',
            auto_grow: true,
        }
    }
}

/// Single rasterized glyph bitmap ready to be packed by [`TtfAtlasBuilder`].
#[derive(Clone, Debug)]
pub struct RasterizedGlyph {
    pub codepoint: char,
    pub metrics: GlyphMetrics,
    /// Tightly packed coverage bitmap (`metrics.width * metrics.height` bytes).
    pub alpha8: Vec<u8>,
}

/// Packed atlas pixel buffer produced by [`TtfAtlasBuilder`].
#[derive(Clone, Debug)]
pub struct AtlasTexture {
    pub width: u32,
    pub height: u32,
    /// Tightly packed single-channel coverage buffer (`width * height` bytes).
    pub alpha8: Vec<u8>,
    pub white_pixel_rect: PackedRect,
    pub white_pixel_uv: Vec2,
}

impl AtlasTexture {
    /// Returns the alpha coverage at `(x, y)` or `0` if out of bounds.
    #[inline]
    pub fn get_alpha(&self, x: u32, y: u32) -> u8 {
        if x >= self.width || y >= self.height {
            return 0;
        }
        let idx = (y as usize) * (self.width as usize) + (x as usize);
        self.alpha8.get(idx).copied().unwrap_or(0)
    }

    /// Expands the single-channel alpha atlas to white RGBA8 (`width * height * 4` bytes).
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut rgba = vec![0u8; self.alpha8.len() * 4];
        for (i, &a) in self.alpha8.iter().enumerate() {
            let base = i * 4;
            rgba[base] = 255;
            rgba[base + 1] = 255;
            rgba[base + 2] = 255;
            rgba[base + 3] = a;
        }
        rgba
    }
}

/// Result of building a font atlas via [`TtfAtlasBuilder`].
#[derive(Clone, Debug)]
pub struct BuiltTtfAtlas {
    pub texture: AtlasTexture,
    pub kerning: KerningTable,
    pub fallback_char: char,
    pub packed_count: usize,
    pub missing_chars: Vec<char>,
}

/// Resolves a glyph from `atlas`, falling back to `fallback`, `'?'`, or `'\u{FFFD}'`.
pub fn resolve_glyph<'a>(atlas: &'a FontAtlas, ch: char, fallback: char) -> Option<&'a FontGlyph> {
    atlas
        .glyph(ch)
        .or_else(|| atlas.glyph(fallback))
        .or_else(|| atlas.glyph('?'))
        .or_else(|| atlas.glyph('\u{FFFD}'))
}

// ---------------------------------------------------------------------------
// Atlas Loader Bridge
// ---------------------------------------------------------------------------

/// Packs rasterized glyphs (or a parsed [`TtfFont`]) into a [`FontAtlas`].
#[derive(Clone, Debug)]
pub struct TtfAtlasBuilder {
    pub config: AtlasConfig,
}

impl Default for TtfAtlasBuilder {
    fn default() -> Self {
        Self::new(AtlasConfig::default())
    }
}

impl TtfAtlasBuilder {
    #[inline]
    pub fn new(config: AtlasConfig) -> Self {
        Self { config }
    }

    /// Parses raw TTF bytes and builds a packed [`FontAtlas`] for `ranges`.
    pub fn build_from_ttf_bytes(
        &self,
        data: &[u8],
        ranges: &GlyphRangeSet,
        atlas: &mut FontAtlas,
        tex_id: u64,
    ) -> Result<BuiltTtfAtlas, TtfError> {
        let font = TtfFont::parse(data)?;
        self.build_from_ttf(&font, ranges, atlas, tex_id)
    }

    /// Rasterizes requested codepoints from `font` and packs them into `atlas`.
    pub fn build_from_ttf(
        &self,
        font: &TtfFont,
        ranges: &GlyphRangeSet,
        atlas: &mut FontAtlas,
        tex_id: u64,
    ) -> Result<BuiltTtfAtlas, TtfError> {
        let scale = font.scale_for_pixel_height(self.config.font_size.max(1.0));
        let requested = ranges.collect_chars();
        let mut rasterized = Vec::with_capacity(requested.len());
        let mut missing_chars = Vec::new();
        let mut codepoint_to_gid = HashMap::with_capacity(requested.len());

        for ch in requested {
            let gid = font.glyph_index(ch);
            if gid == 0 && ch != '\u{FFFD}' {
                missing_chars.push(ch);
                continue;
            }
            let glyph = font.rasterize_glyph(ch, gid, scale)?;
            codepoint_to_gid.insert(ch, gid);
            rasterized.push(glyph);
        }

        // Always try to include a fallback glyph if not already present.
        if !codepoint_to_gid.contains_key(&self.config.fallback_char) {
            let fb_gid = font.glyph_index(self.config.fallback_char);
            if fb_gid != 0 {
                let fb = font.rasterize_glyph(self.config.fallback_char, fb_gid, scale)?;
                codepoint_to_gid.insert(self.config.fallback_char, fb_gid);
                rasterized.push(fb);
            }
        }

        // Map parsed kerning pairs onto loaded characters.
        let mut gid_to_chars: HashMap<u16, Vec<char>> = HashMap::new();
        for (&ch, &gid) in &codepoint_to_gid {
            gid_to_chars.entry(gid).or_default().push(ch);
        }
        let mut kerning = KerningTable::new();
        for (&(left_gid, right_gid), &kern_units) in &font.kern_pairs {
            if let (Some(lefts), Some(rights)) =
                (gid_to_chars.get(&left_gid), gid_to_chars.get(&right_gid))
            {
                let kern_px = kern_units as f32 * scale;
                for &l in lefts {
                    for &r in rights {
                        kerning.insert(l, r, kern_px);
                    }
                }
            }
        }

        let ascent = font.ascent as f32 * scale;
        let descent = font.descent as f32 * scale;
        let mut built = self.build_from_glyphs(ascent, descent, &rasterized, kerning, atlas, tex_id)?;
        built.missing_chars = missing_chars;
        Ok(built)
    }

    /// Packs pre-rasterized glyphs into `atlas`, reserving the white pixel UV block.
    pub fn build_from_glyphs(
        &self,
        ascent: f32,
        descent: f32,
        glyphs: &[RasterizedGlyph],
        kerning: KerningTable,
        atlas: &mut FontAtlas,
        tex_id: u64,
    ) -> Result<BuiltTtfAtlas, TtfError> {
        let mut width = self.config.initial_width.max(self.config.white_pixel_size + self.config.padding * 2);
        let mut height = self.config.initial_height.max(self.config.white_pixel_size + self.config.padding * 2);
        let max_w = self.config.max_width.max(width);
        let max_h = self.config.max_height.max(height);

        // Sort indices by descending height for tighter shelf packing.
        let mut order: Vec<usize> = (0..glyphs.len()).collect();
        order.sort_by(|&a, &b| {
            glyphs[b]
                .metrics
                .height
                .cmp(&glyphs[a].metrics.height)
                .then_with(|| glyphs[b].metrics.width.cmp(&glyphs[a].metrics.width))
                .then_with(|| glyphs[a].codepoint.cmp(&glyphs[b].codepoint))
        });

        let (white_rect, placements, final_w, final_h) = loop {
            let mut packer = ShelfPacker::new(width, height, self.config.padding);
            let white = packer.reserve_white_pixel(self.config.white_pixel_size);
            let mut placed = Vec::with_capacity(order.len());
            let mut fits = white.is_some();

            if fits {
                for &idx in &order {
                    let g = &glyphs[idx];
                    match packer.pack(g.metrics.width, g.metrics.height) {
                        Some(rect) => placed.push((idx, rect)),
                        None => {
                            fits = false;
                            break;
                        }
                    }
                }
            }

            if fits {
                if let Some(w_rect) = white {
                    break (w_rect, placed, width, height);
                }
            }

            if !self.config.auto_grow || (width >= max_w && height >= max_h) {
                return Err(TtfError::AtlasFull { width, height });
            }

            // Alternate doubling width and height to keep atlas roughly square.
            if width <= height && width < max_w {
                width = width.saturating_mul(2).min(max_w);
            } else if height < max_h {
                height = height.saturating_mul(2).min(max_h);
            } else if width < max_w {
                width = width.saturating_mul(2).min(max_w);
            } else {
                return Err(TtfError::AtlasFull { width, height });
            }
        };

        // Blit white pixel block and all glyphs into alpha8 buffer.
        let mut alpha8 = vec![0u8; (final_w as usize) * (final_h as usize)];
        for py in white_rect.y..white_rect.y + white_rect.h {
            for px in white_rect.x..white_rect.x + white_rect.w {
                alpha8[(py as usize) * (final_w as usize) + (px as usize)] = 255;
            }
        }

        let white_pixel_uv = white_rect.center_uv(final_w, final_h);

        atlas.glyphs.clear();
        atlas.tex_id = tex_id;
        atlas.tex_id_white_pixel = tex_id;
        atlas.tex_uv_white_pixel = white_pixel_uv;
        atlas.tex_width = final_w;
        atlas.tex_height = final_h;
        atlas.font_size = self.config.font_size.max(1.0);
        atlas.ascent = ascent;
        atlas.descent = descent;

        let mut packed_count = 0usize;
        for (idx, rect) in placements {
            let g = &glyphs[idx];
            let gw = g.metrics.width;
            let gh = g.metrics.height;
            if gw > 0 && gh > 0 && g.alpha8.len() >= (gw as usize) * (gh as usize) {
                for ry in 0..gh {
                    let src_start = (ry as usize) * (gw as usize);
                    let dst_start = ((rect.y + ry) as usize) * (final_w as usize) + (rect.x as usize);
                    alpha8[dst_start..dst_start + gw as usize]
                        .copy_from_slice(&g.alpha8[src_start..src_start + gw as usize]);
                }
            }

            let (u0, v0, u1, v1) = rect.uv_bounds(final_w, final_h);
            atlas.glyphs.insert(
                g.codepoint,
                FontGlyph {
                    codepoint: g.codepoint,
                    advance_x: g.metrics.advance_x,
                    x0: g.metrics.x0,
                    y0: g.metrics.y0,
                    x1: g.metrics.x1,
                    y1: g.metrics.y1,
                    u0,
                    v0,
                    u1,
                    v1,
                },
            );
            packed_count += 1;
        }

        // Fallback advance resolution.
        atlas.fallback_advance_x = resolve_glyph(atlas, self.config.fallback_char, '?')
            .map(|g| g.advance_x)
            .or_else(|| glyphs.first().map(|g| g.metrics.advance_x))
            .unwrap_or(self.config.font_size * 0.55);

        Ok(BuiltTtfAtlas {
            texture: AtlasTexture {
                width: final_w,
                height: final_h,
                alpha8,
                white_pixel_rect: white_rect,
                white_pixel_uv,
            },
            kerning,
            fallback_char: self.config.fallback_char,
            packed_count,
            missing_chars: Vec::new(),
        })
    }
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust TTF Parser & Scanline Rasterizer
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
struct TableRecord {
    offset: usize,
    length: usize,
}

/// Safe big-endian binary reader over a byte slice.
#[derive(Copy, Clone, Debug)]
struct Reader<'a> {
    data: &'a [u8],
}

impl<'a> Reader<'a> {
    #[inline]
    const fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    #[inline]
    fn u8_at(&self, off: usize) -> Result<u8, TtfError> {
        self.data.get(off).copied().ok_or(TtfError::BufferTooShort)
    }

    #[inline]
    fn u16_at(&self, off: usize) -> Result<u16, TtfError> {
        let b = self.data.get(off..off + 2).ok_or(TtfError::BufferTooShort)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    #[inline]
    fn i16_at(&self, off: usize) -> Result<i16, TtfError> {
        Ok(self.u16_at(off)? as i16)
    }

    #[inline]
    fn u32_at(&self, off: usize) -> Result<u32, TtfError> {
        let b = self.data.get(off..off + 4).ok_or(TtfError::BufferTooShort)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn tag_at(&self, off: usize) -> Result<[u8; 4], TtfError> {
        let b = self.data.get(off..off + 4).ok_or(TtfError::BufferTooShort)?;
        Ok([b[0], b[1], b[2], b[3]])
    }

    #[inline]
    fn subslice(&self, off: usize, len: usize) -> Result<&'a [u8], TtfError> {
        let end = off.checked_add(len).ok_or(TtfError::BufferTooShort)?;
        self.data.get(off..end).ok_or(TtfError::BufferTooShort)
    }
}

/// Decoded TrueType horizontal metric entry.
#[derive(Copy, Clone, Debug, Default)]
struct HMetric {
    advance_width: u16,
    left_side_bearing: i16,
}

/// Parsed cmap mapping strategy.
#[derive(Clone, Debug)]
enum CmapData {
    Format4 {
        segments: Vec<CmapFormat4Segment>,
        glyph_id_array: Vec<u16>,
        id_range_base_offset: usize,
    },
    Format12 {
        groups: Vec<CmapFormat12Group>,
    },
}

#[derive(Copy, Clone, Debug)]
struct CmapFormat4Segment {
    start_code: u16,
    end_code: u16,
    id_delta: i16,
    id_range_offset: u16,
    seg_offset_from_base: usize,
}

#[derive(Copy, Clone, Debug)]
struct CmapFormat12Group {
    start_char_code: u32,
    end_char_code: u32,
    start_glyph_id: u32,
}

impl CmapData {
    fn map(&self, ch: char) -> u16 {
        let code = ch as u32;
        match self {
            Self::Format4 {
                segments,
                glyph_id_array,
                id_range_base_offset,
            } => {
                if code > 0xFFFF {
                    return 0;
                }
                let cp = code as u16;
                for seg in segments {
                    if cp < seg.start_code || cp > seg.end_code {
                        continue;
                    }
                    if seg.id_range_offset == 0 {
                        return cp.wrapping_add(seg.id_delta as u16);
                    }
                    let byte_off = seg.seg_offset_from_base
                        + seg.id_range_offset as usize
                        + (cp - seg.start_code) as usize * 2;
                    if byte_off < *id_range_base_offset {
                        return 0;
                    }
                    let idx = (byte_off - *id_range_base_offset) / 2;
                    let raw = glyph_id_array.get(idx).copied().unwrap_or(0);
                    return if raw == 0 {
                        0
                    } else {
                        raw.wrapping_add(seg.id_delta as u16)
                    };
                }
                0
            }
            Self::Format12 { groups } => {
                for g in groups {
                    if code >= g.start_char_code && code <= g.end_char_code {
                        return (g.start_glyph_id + (code - g.start_char_code)) as u16;
                    }
                }
                0
            }
        }
    }
}

/// Minimal parsed TrueType font ready for metrics, kerning, and rasterization.
#[derive(Clone, Debug)]
pub struct TtfFont {
    pub units_per_em: u16,
    pub ascent: i16,
    pub descent: i16,
    pub line_gap: i16,
    pub num_glyphs: u16,
    index_to_loc_format: i16,
    hmetrics: Vec<HMetric>,
    cmap: CmapData,
    loca: Vec<u32>,
    glyf: Vec<u8>,
    kern_pairs: HashMap<(u16, u16), i16>,
}

impl TtfFont {
    /// Parses a TrueType binary buffer without any `unsafe` code or external crates.
    pub fn parse(data: &[u8]) -> Result<Self, TtfError> {
        let r = Reader::new(data);
        let sfnt = r.u32_at(0)?;
        // Accept TrueType 1.0 (0x00010000) and Apple 'true' (0x74727565).
        if sfnt != 0x0001_0000 && sfnt != 0x7472_7565 {
            return Err(TtfError::InvalidHeader);
        }

        let num_tables = r.u16_at(4)? as usize;
        let mut tables: HashMap<[u8; 4], TableRecord> = HashMap::with_capacity(num_tables);
        for i in 0..num_tables {
            let rec_off = 12 + i * 16;
            let tag = r.tag_at(rec_off)?;
            let offset = r.u32_at(rec_off + 8)? as usize;
            let length = r.u32_at(rec_off + 12)? as usize;
            // Validate bounds eagerly.
            let _ = r.subslice(offset, length)?;
            tables.insert(tag, TableRecord { offset, length });
        }

        let require = |tag: &'static [u8; 4], name: &'static str| -> Result<&'static [u8; 4], TtfError> {
            if tables.contains_key(tag) {
                Ok(tag)
            } else {
                Err(TtfError::MissingTable(name))
            }
        };

        let head_rec = tables[require(b"head", "head")?];
        let hhea_rec = tables[require(b"hhea", "hhea")?];
        let maxp_rec = tables[require(b"maxp", "maxp")?];
        let hmtx_rec = tables[require(b"hmtx", "hmtx")?];
        let cmap_rec = tables[require(b"cmap", "cmap")?];
        let loca_rec = tables[require(b"loca", "loca")?];
        let glyf_rec = tables[require(b"glyf", "glyf")?];

        // head
        let head = Reader::new(r.subslice(head_rec.offset, head_rec.length)?);
        let units_per_em = head.u16_at(18)?;
        if units_per_em == 0 {
            return Err(TtfError::InvalidFormat("units_per_em is 0"));
        }
        let index_to_loc_format = head.i16_at(50)?;

        // hhea
        let hhea = Reader::new(r.subslice(hhea_rec.offset, hhea_rec.length)?);
        let ascent = hhea.i16_at(4)?;
        let descent = hhea.i16_at(6)?;
        let line_gap = hhea.i16_at(8)?;
        let num_hmetrics = hhea.u16_at(34)? as usize;

        // maxp
        let maxp = Reader::new(r.subslice(maxp_rec.offset, maxp_rec.length)?);
        let num_glyphs = maxp.u16_at(4)?;

        // hmtx
        let hmtx = Reader::new(r.subslice(hmtx_rec.offset, hmtx_rec.length)?);
        let mut hmetrics = Vec::with_capacity(num_glyphs as usize);
        let mut last_adv = 0u16;
        for gid in 0..num_glyphs as usize {
            if gid < num_hmetrics {
                let adv = hmtx.u16_at(gid * 4)?;
                let lsb = hmtx.i16_at(gid * 4 + 2)?;
                last_adv = adv;
                hmetrics.push(HMetric {
                    advance_width: adv,
                    left_side_bearing: lsb,
                });
            } else {
                let lsb_off = num_hmetrics * 4 + (gid - num_hmetrics) * 2;
                let lsb = hmtx.i16_at(lsb_off).unwrap_or(0);
                hmetrics.push(HMetric {
                    advance_width: last_adv,
                    left_side_bearing: lsb,
                });
            }
        }

        // loca
        let loca_r = Reader::new(r.subslice(loca_rec.offset, loca_rec.length)?);
        let loca_count = num_glyphs as usize + 1;
        let mut loca = Vec::with_capacity(loca_count);
        if index_to_loc_format == 0 {
            for i in 0..loca_count {
                loca.push(u32::from(loca_r.u16_at(i * 2)?) * 2);
            }
        } else if index_to_loc_format == 1 {
            for i in 0..loca_count {
                loca.push(loca_r.u32_at(i * 4)?);
            }
        } else {
            return Err(TtfError::InvalidFormat("unsupported indexToLocFormat"));
        }

        // cmap
        let cmap_slice = r.subslice(cmap_rec.offset, cmap_rec.length)?;
        let cmap = parse_cmap(cmap_slice)?;

        // glyf
        let glyf = r.subslice(glyf_rec.offset, glyf_rec.length)?.to_vec();

        // kern (optional)
        let kern_pairs = if let Some(kern_rec) = tables.get(b"kern") {
            let kern_slice = r.subslice(kern_rec.offset, kern_rec.length)?;
            parse_kern(kern_slice).unwrap_or_default()
        } else {
            HashMap::new()
        };

        Ok(Self {
            units_per_em,
            ascent,
            descent,
            line_gap,
            num_glyphs,
            index_to_loc_format,
            hmetrics,
            cmap,
            loca,
            glyf,
            kern_pairs,
        })
    }

    /// Computes the uniform scale factor converting font design units to pixel height.
    #[inline]
    pub fn scale_for_pixel_height(&self, pixel_height: f32) -> f32 {
        let span = (self.ascent as f32 - self.descent as f32).max(1.0);
        pixel_height / span
    }

    /// Maps a Unicode character to its glyph index (`0` = `.notdef`).
    #[inline]
    pub fn glyph_index(&self, ch: char) -> u16 {
        self.cmap.map(ch)
    }

    /// Returns kerning in font design units between two glyph indices.
    #[inline]
    pub fn kern_advance_units(&self, left_gid: u16, right_gid: u16) -> i16 {
        self.kern_pairs.get(&(left_gid, right_gid)).copied().unwrap_or(0)
    }

    /// Returns `index_to_loc_format` parsed from the `head` table (`0` short, `1` long).
    #[inline]
    pub fn index_to_loc_format(&self) -> i16 {
        self.index_to_loc_format
    }

    /// Returns the horizontal advance and left-side bearing in pixel units.
    pub fn h_metrics_px(&self, glyph_id: u16, scale: f32) -> (f32, f32) {
        let m = self
            .hmetrics
            .get(glyph_id as usize)
            .copied()
            .unwrap_or_default();
        (m.advance_width as f32 * scale, m.left_side_bearing as f32 * scale)
    }

    /// Rasterizes `glyph_id` at `scale` into an alpha8 coverage bitmap.
    pub fn rasterize_glyph(
        &self,
        codepoint: char,
        glyph_id: u16,
        scale: f32,
    ) -> Result<RasterizedGlyph, TtfError> {
        let (advance_x, lsb) = self.h_metrics_px(glyph_id, scale);
        let contours = self.decode_glyph_contours(glyph_id, 0)?;

        if contours.is_empty() {
            return Ok(RasterizedGlyph {
                codepoint,
                metrics: GlyphMetrics {
                    advance_x,
                    left_side_bearing: lsb,
                    x0: 0.0,
                    y0: 0.0,
                    x1: 0.0,
                    y1: 0.0,
                    width: 0,
                    height: 0,
                },
                alpha8: Vec::new(),
            });
        }

        // Transform contours into pixel space (y-down relative to ascent baseline).
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        let baseline_y = self.ascent as f32 * scale;
        let mut px_contours: Vec<Vec<(f32, f32)>> = Vec::with_capacity(contours.len());
        for c in contours {
            let mut pts = Vec::with_capacity(c.len());
            for (x, y) in c {
                let px = x * scale;
                let py = baseline_y - y * scale;
                min_x = min_x.min(px);
                min_y = min_y.min(py);
                max_x = max_x.max(px);
                max_y = max_y.max(py);
                pts.push((px, py));
            }
            if pts.len() >= 3 {
                px_contours.push(pts);
            }
        }

        if px_contours.is_empty() || !min_x.is_finite() {
            return Ok(RasterizedGlyph {
                codepoint,
                metrics: GlyphMetrics {
                    advance_x,
                    left_side_bearing: lsb,
                    x0: 0.0,
                    y0: 0.0,
                    x1: 0.0,
                    y1: 0.0,
                    width: 0,
                    height: 0,
                },
                alpha8: Vec::new(),
            });
        }

        let ix0 = min_x.floor() as i32;
        let iy0 = min_y.floor() as i32;
        let ix1 = max_x.ceil() as i32;
        let iy1 = max_y.ceil() as i32;
        let width = (ix1 - ix0).max(1) as u32;
        let height = (iy1 - iy0).max(1) as u32;

        // Shift contours into local bitmap coordinates.
        let shift_x = ix0 as f32;
        let shift_y = iy0 as f32;
        for c in &mut px_contours {
            for p in c.iter_mut() {
                p.0 -= shift_x;
                p.1 -= shift_y;
            }
        }

        let alpha8 = rasterize_contours(&px_contours, width, height);

        Ok(RasterizedGlyph {
            codepoint,
            metrics: GlyphMetrics {
                advance_x,
                left_side_bearing: lsb,
                x0: ix0 as f32,
                y0: iy0 as f32,
                x1: ix1 as f32,
                y1: iy1 as f32,
                width,
                height,
            },
            alpha8,
        })
    }

    fn decode_glyph_contours(
        &self,
        glyph_id: u16,
        depth: u8,
    ) -> Result<Vec<Vec<(f32, f32)>>, TtfError> {
        if depth > 8 || (glyph_id as usize) + 1 >= self.loca.len() {
            return Ok(Vec::new());
        }
        let start = self.loca[glyph_id as usize] as usize;
        let end = self.loca[glyph_id as usize + 1] as usize;
        if start >= end || end > self.glyf.len() {
            return Ok(Vec::new());
        }

        let g = Reader::new(&self.glyf[start..end]);
        let num_contours = g.i16_at(0)?;
        if num_contours == 0 {
            return Ok(Vec::new());
        }
        if num_contours > 0 {
            return decode_simple_glyph(g, num_contours as usize);
        }

        // Composite glyph (negative numberOfContours).
        let mut out = Vec::new();
        let mut off = 10usize;
        const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
        const ARGS_ARE_XY_VALUES: u16 = 0x0002;
        const MORE_COMPONENTS: u16 = 0x0020;
        const WE_HAVE_A_SCALE: u16 = 0x0008;
        const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
        const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;

        loop {
            if off + 4 > g.data.len() {
                break;
            }
            let flags = g.u16_at(off)?;
            let comp_gid = g.u16_at(off + 2)?;
            off += 4;

            let (dx, dy) = if flags & ARG_1_AND_2_ARE_WORDS != 0 {
                let a = g.i16_at(off)? as f32;
                let b = g.i16_at(off + 2)? as f32;
                off += 4;
                if flags & ARGS_ARE_XY_VALUES != 0 {
                    (a, b)
                } else {
                    (0.0, 0.0)
                }
            } else {
                let a = g.u8_at(off)? as i8 as f32;
                let b = g.u8_at(off + 1)? as i8 as f32;
                off += 2;
                if flags & ARGS_ARE_XY_VALUES != 0 {
                    (a, b)
                } else {
                    (0.0, 0.0)
                }
            };

            let (mut a, mut b, mut c, mut d) = (1.0_f32, 0.0_f32, 0.0_f32, 1.0_f32);
            if flags & WE_HAVE_A_SCALE != 0 {
                let s = g.i16_at(off)? as f32 / 16384.0;
                off += 2;
                a = s;
                d = s;
            } else if flags & WE_HAVE_AN_X_AND_Y_SCALE != 0 {
                a = g.i16_at(off)? as f32 / 16384.0;
                d = g.i16_at(off + 2)? as f32 / 16384.0;
                off += 4;
            } else if flags & WE_HAVE_A_TWO_BY_TWO != 0 {
                a = g.i16_at(off)? as f32 / 16384.0;
                b = g.i16_at(off + 2)? as f32 / 16384.0;
                c = g.i16_at(off + 4)? as f32 / 16384.0;
                d = g.i16_at(off + 6)? as f32 / 16384.0;
                off += 8;
            }

            let sub = self.decode_glyph_contours(comp_gid, depth + 1)?;
            for mut contour in sub {
                for p in &mut contour {
                    let nx = a * p.0 + c * p.1 + dx;
                    let ny = b * p.0 + d * p.1 + dy;
                    p.0 = nx;
                    p.1 = ny;
                }
                out.push(contour);
            }

            if flags & MORE_COMPONENTS == 0 {
                break;
            }
        }
        Ok(out)
    }
}

fn parse_cmap(slice: &[u8]) -> Result<CmapData, TtfError> {
    let r = Reader::new(slice);
    let num_tables = r.u16_at(2)? as usize;

    let mut chosen_offset: Option<usize> = None;
    let mut best_rank = 0u8;

    for i in 0..num_tables {
        let rec = 4 + i * 8;
        let platform = r.u16_at(rec)?;
        let encoding = r.u16_at(rec + 2)?;
        let offset = r.u32_at(rec + 4)? as usize;
        if offset + 2 > slice.len() {
            continue;
        }
        let format = r.u16_at(offset)?;
        if format != 4 && format != 12 {
            continue;
        }

        // Prefer Unicode full (3,10) format 12, then Unicode BMP (3,1) or platform 0.
        let rank = match (platform, encoding, format) {
            (3, 10, 12) => 4,
            (0, 4, 12) => 3,
            (3, 1, 4) => 2,
            (0, _, 4) => 1,
            _ => 0,
        };
        if rank > best_rank {
            best_rank = rank;
            chosen_offset = Some(offset);
        }
    }

    let offset = chosen_offset.ok_or(TtfError::UnsupportedCmapFormat(0))?;
    let format = r.u16_at(offset)?;
    match format {
        4 => {
            let length = r.u16_at(offset + 2)? as usize;
            let end = offset.checked_add(length).ok_or(TtfError::BufferTooShort)?;
            if end > slice.len() {
                return Err(TtfError::BufferTooShort);
            }
            let seg_count = (r.u16_at(offset + 6)? / 2) as usize;
            let end_code_off = offset + 14;
            let start_code_off = end_code_off + seg_count * 2 + 2;
            let id_delta_off = start_code_off + seg_count * 2;
            let id_range_off = id_delta_off + seg_count * 2;
            let id_range_base_offset = id_range_off + seg_count * 2;

            let mut segments = Vec::with_capacity(seg_count);
            for i in 0..seg_count {
                segments.push(CmapFormat4Segment {
                    end_code: r.u16_at(end_code_off + i * 2)?,
                    start_code: r.u16_at(start_code_off + i * 2)?,
                    id_delta: r.i16_at(id_delta_off + i * 2)?,
                    id_range_offset: r.u16_at(id_range_off + i * 2)?,
                    seg_offset_from_base: id_range_off + i * 2,
                });
            }

            let mut glyph_id_array = Vec::new();
            let mut cursor = id_range_base_offset;
            while cursor + 2 <= end {
                glyph_id_array.push(r.u16_at(cursor)?);
                cursor += 2;
            }

            Ok(CmapData::Format4 {
                segments,
                glyph_id_array,
                id_range_base_offset,
            })
        }
        12 => {
            let num_groups = r.u32_at(offset + 12)? as usize;
            let mut groups = Vec::with_capacity(num_groups);
            for i in 0..num_groups {
                let g_off = offset + 16 + i * 12;
                groups.push(CmapFormat12Group {
                    start_char_code: r.u32_at(g_off)?,
                    end_char_code: r.u32_at(g_off + 4)?,
                    start_glyph_id: r.u32_at(g_off + 8)?,
                });
            }
            Ok(CmapData::Format12 { groups })
        }
        other => Err(TtfError::UnsupportedCmapFormat(other)),
    }
}

fn parse_kern(slice: &[u8]) -> Result<HashMap<(u16, u16), i16>, TtfError> {
    let r = Reader::new(slice);
    let version = r.u16_at(0)?;
    if version != 0 {
        return Ok(HashMap::new());
    }
    let n_tables = r.u16_at(2)? as usize;
    let mut off = 4usize;
    let mut pairs = HashMap::new();

    for _ in 0..n_tables {
        if off + 6 > slice.len() {
            break;
        }
        let length = r.u16_at(off + 2)? as usize;
        let coverage = r.u16_at(off + 4)?;
        let format = coverage >> 8;
        let horizontal = (coverage & 0x0001) != 0;
        let next = off.saturating_add(length);

        if format == 0 && horizontal && off + 14 <= slice.len() {
            let n_pairs = r.u16_at(off + 6)? as usize;
            let mut p_off = off + 14;
            for _ in 0..n_pairs {
                if p_off + 6 > slice.len() || p_off + 6 > next {
                    break;
                }
                let left = r.u16_at(p_off)?;
                let right = r.u16_at(p_off + 2)?;
                let val = r.i16_at(p_off + 4)?;
                pairs.insert((left, right), val);
                p_off += 6;
            }
        }
        off = next;
    }
    Ok(pairs)
}

fn decode_simple_glyph(g: Reader<'_>, num_contours: usize) -> Result<Vec<Vec<(f32, f32)>>, TtfError> {
    let mut end_pts = Vec::with_capacity(num_contours);
    for i in 0..num_contours {
        end_pts.push(g.u16_at(10 + i * 2)? as usize);
    }
    let num_points = match end_pts.last() {
        Some(&last) => last + 1,
        None => return Ok(Vec::new()),
    };

    let inst_len_off = 10 + num_contours * 2;
    let inst_len = g.u16_at(inst_len_off)? as usize;
    let mut off = inst_len_off + 2 + inst_len;

    const ON_CURVE: u8 = 0x01;
    const X_SHORT_VECTOR: u8 = 0x02;
    const Y_SHORT_VECTOR: u8 = 0x04;
    const REPEAT_FLAG: u8 = 0x08;
    const X_SAME_OR_POS: u8 = 0x10;
    const Y_SAME_OR_POS: u8 = 0x20;

    let mut flags = Vec::with_capacity(num_points);
    while flags.len() < num_points {
        let f = g.u8_at(off)?;
        off += 1;
        flags.push(f);
        if f & REPEAT_FLAG != 0 {
            let count = g.u8_at(off)? as usize;
            off += 1;
            for _ in 0..count {
                if flags.len() >= num_points {
                    break;
                }
                flags.push(f);
            }
        }
    }

    let mut xs = vec![0i32; num_points];
    let mut x = 0i32;
    for (i, &f) in flags.iter().enumerate() {
        let dx = if f & X_SHORT_VECTOR != 0 {
            let v = g.u8_at(off)? as i32;
            off += 1;
            if f & X_SAME_OR_POS != 0 { v } else { -v }
        } else if f & X_SAME_OR_POS != 0 {
            0
        } else {
            let v = g.i16_at(off)? as i32;
            off += 2;
            v
        };
        x += dx;
        xs[i] = x;
    }

    let mut ys = vec![0i32; num_points];
    let mut y = 0i32;
    for (i, &f) in flags.iter().enumerate() {
        let dy = if f & Y_SHORT_VECTOR != 0 {
            let v = g.u8_at(off)? as i32;
            off += 1;
            if f & Y_SAME_OR_POS != 0 { v } else { -v }
        } else if f & Y_SAME_OR_POS != 0 {
            0
        } else {
            let v = g.i16_at(off)? as i32;
            off += 2;
            v
        };
        y += dy;
        ys[i] = y;
    }

    let mut contours = Vec::with_capacity(num_contours);
    let mut start = 0usize;
    for end in end_pts {
        if end >= num_points || start > end {
            continue;
        }
        let raw: Vec<(f32, f32, bool)> = (start..=end)
            .map(|i| (xs[i] as f32, ys[i] as f32, (flags[i] & ON_CURVE) != 0))
            .collect();
        contours.push(flatten_contour(&raw));
        start = end + 1;
    }
    Ok(contours)
}

fn flatten_contour(raw: &[(f32, f32, bool)]) -> Vec<(f32, f32)> {
    if raw.is_empty() {
        return Vec::new();
    }
    // Expand implicit on-curve midpoints between consecutive off-curve points.
    let mut expanded: Vec<(f32, f32, bool)> = Vec::with_capacity(raw.len() * 2);
    for i in 0..raw.len() {
        let curr = raw[i];
        let next = raw[(i + 1) % raw.len()];
        expanded.push(curr);
        if !curr.2 && !next.2 {
            expanded.push(((curr.0 + next.0) * 0.5, (curr.1 + next.1) * 0.5, true));
        }
    }

    let first_on = expanded.iter().position(|p| p.2);
    let Some(start_idx) = first_on else {
        return expanded.iter().map(|p| (p.0, p.1)).collect();
    };

    let n = expanded.len();
    let mut poly = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let p0 = expanded[(start_idx + i) % n];
        let p1 = expanded[(start_idx + i + 1) % n];
        poly.push((p0.0, p0.1));
        if !p1.2 {
            let p2 = expanded[(start_idx + i + 2) % n];
            const STEPS: usize = 4;
            for s in 1..STEPS {
                let t = s as f32 / STEPS as f32;
                let omt = 1.0 - t;
                let bx = omt * omt * p0.0 + 2.0 * omt * t * p1.0 + t * t * p2.0;
                let by = omt * omt * p0.1 + 2.0 * omt * t * p1.1 + t * t * p2.1;
                poly.push((bx, by));
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    poly
}

/// Non-zero winding scanline rasterizer with 4x4 subpixel coverage sampling.
fn rasterize_contours(contours: &[Vec<(f32, f32)>], width: u32, height: u32) -> Vec<u8> {
    let mut alpha = vec![0u8; (width as usize) * (height as usize)];
    if width == 0 || height == 0 {
        return alpha;
    }

    // Collect directed edges once.
    let mut edges: Vec<(f32, f32, f32, f32)> = Vec::new();
    for contour in contours {
        let len = contour.len();
        for i in 0..len {
            let a = contour[i];
            let b = contour[(i + 1) % len];
            if (a.1 - b.1).abs() > f32::EPSILON {
                edges.push((a.0, a.1, b.0, b.1));
            }
        }
    }
    if edges.is_empty() {
        return alpha;
    }

    const SAMPLES: usize = 4;
    let inv_samples = 1.0 / SAMPLES as f32;
    let mut crossings: Vec<(f32, i32)> = Vec::with_capacity(edges.len());

    for y in 0..height {
        for sy in 0..SAMPLES {
            let scan_y = y as f32 + (sy as f32 + 0.5) * inv_samples;
            crossings.clear();
            for &(x0, y0, x1, y1) in &edges {
                let (min_y, max_y, dir) = if y0 < y1 { (y0, y1, 1) } else { (y1, y0, -1) };
                if scan_y >= min_y && scan_y < max_y {
                    let t = (scan_y - y0) / (y1 - y0);
                    let ix = x0 + t * (x1 - x0);
                    crossings.push((ix, dir));
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            let mut winding = 0i32;
            for pair in crossings.windows(2) {
                winding += pair[0].1;
                if winding == 0 {
                    continue;
                }
                let start_x = pair[0].0.max(0.0);
                let end_x = pair[1].0.min(width as f32);
                if end_x <= start_x {
                    continue;
                }
                let px_start = start_x.floor() as u32;
                let px_end = (end_x.ceil() as u32).min(width);
                for x in px_start..px_end {
                    let seg_l = start_x.max(x as f32);
                    let seg_r = end_x.min((x + 1) as f32);
                    if seg_r > seg_l {
                        let contrib = ((seg_r - seg_l) * (255.0 * inv_samples)).round() as u32;
                        let idx = (y as usize) * (width as usize) + (x as usize);
                        alpha[idx] = alpha[idx].saturating_add(contrib.min(255) as u8);
                    }
                }
            }
        }
    }

    alpha
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u16(buf: &mut Vec<u8>, v: u16) {
        buf.extend_from_slice(&v.to_be_bytes());
    }
    fn push_i16(buf: &mut Vec<u8>, v: i16) {
        buf.extend_from_slice(&v.to_be_bytes());
    }
    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_be_bytes());
    }

    /// Builds a valid minimal in-memory TrueType font containing:
    /// - gid 0: `.notdef` (empty)
    /// - gid 1: `'A'` (solid rectangle)
    /// - gid 2: `'V'` (solid rectangle)
    /// - gid 3: `'Ł'` (solid rectangle, Polish diacritic U+0141)
    /// - kern pair: `('A', 'V') -> -80` design units
    fn build_synthetic_ttf() -> Vec<u8> {
        let units_per_em: u16 = 1000;
        let ascent: i16 = 800;
        let descent: i16 = -200;
        let num_glyphs: u16 = 4;

        // Helper for a simple rectangular contour glyph.
        let make_rect_glyph = |x0: i16, y0: i16, x1: i16, y1: i16| -> Vec<u8> {
            let mut g = Vec::new();
            push_i16(&mut g, 1); // numberOfContours
            push_i16(&mut g, x0);
            push_i16(&mut g, y0);
            push_i16(&mut g, x1);
            push_i16(&mut g, y1);
            push_u16(&mut g, 3); // endPtsOfContours[0]
            push_u16(&mut g, 0); // instructionLength
            // flags: 4 on-curve points, 16-bit deltas (0x01)
            g.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
            // x deltas: x0, x1-x0, 0, -(x1-x0)
            push_i16(&mut g, x0);
            push_i16(&mut g, x1 - x0);
            push_i16(&mut g, 0);
            push_i16(&mut g, -(x1 - x0));
            // y deltas: y0, 0, y1-y0, -(y1-y0)
            push_i16(&mut g, y0);
            push_i16(&mut g, 0);
            push_i16(&mut g, y1 - y0);
            push_i16(&mut g, -(y1 - y0));
            if g.len() % 2 != 0 {
                g.push(0);
            }
            g
        };

        let mut glyf = Vec::new();
        let mut loca_offsets = Vec::new();
        // gid 0 (.notdef) empty
        loca_offsets.push(glyf.len() as u32);
        // gid 1 ('A')
        loca_offsets.push(glyf.len() as u32);
        glyf.extend_from_slice(&make_rect_glyph(50, 0, 550, 700));
        // gid 2 ('V')
        loca_offsets.push(glyf.len() as u32);
        glyf.extend_from_slice(&make_rect_glyph(50, 0, 500, 700));
        // gid 3 ('Ł')
        loca_offsets.push(glyf.len() as u32);
        glyf.extend_from_slice(&make_rect_glyph(40, 0, 520, 720));
        // sentinel
        loca_offsets.push(glyf.len() as u32);

        // head (54 bytes, long loca format = 1)
        let mut head = vec![0u8; 54];
        head[18..20].copy_from_slice(&units_per_em.to_be_bytes());
        head[50..52].copy_from_slice(&1i16.to_be_bytes());

        // hhea (36 bytes)
        let mut hhea = vec![0u8; 36];
        hhea[4..6].copy_from_slice(&ascent.to_be_bytes());
        hhea[6..8].copy_from_slice(&descent.to_be_bytes());
        hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

        // maxp (6 bytes)
        let mut maxp = Vec::new();
        push_u32(&mut maxp, 0x0000_5000);
        push_u16(&mut maxp, num_glyphs);

        // hmtx
        let mut hmtx = Vec::new();
        for &(adv, lsb) in &[(500u16, 0i16), (600, 50), (550, 50), (560, 40)] {
            push_u16(&mut hmtx, adv);
            push_i16(&mut hmtx, lsb);
        }

        // loca (format 1: u32 offsets)
        let mut loca = Vec::new();
        for off in loca_offsets {
            push_u32(&mut loca, off);
        }

        // cmap format 4 mapping 'A'->1, 'V'->2, 'Ł' (0x0141)->3
        let mut sub = Vec::new();
        let seg_count: u16 = 4; // 'A', 'V', 'Ł', sentinel 0xFFFF
        push_u16(&mut sub, 4); // format
        let sub_len = 14 + seg_count as usize * 8 + 2;
        push_u16(&mut sub, sub_len as u16);
        push_u16(&mut sub, 0); // language
        push_u16(&mut sub, seg_count * 2); // segCountX2
        push_u16(&mut sub, 8); // searchRange
        push_u16(&mut sub, 2); // entrySelector
        push_u16(&mut sub, 0); // rangeShift
        // endCode
        for &c in &[b'A' as u16, b'V' as u16, 0x0141, 0xFFFF] {
            push_u16(&mut sub, c);
        }
        push_u16(&mut sub, 0); // reservedPad
        // startCode
        for &c in &[b'A' as u16, b'V' as u16, 0x0141, 0xFFFF] {
            push_u16(&mut sub, c);
        }
        // idDelta
        push_i16(&mut sub, 1 - (b'A' as i16));
        push_i16(&mut sub, 2 - (b'V' as i16));
        push_i16(&mut sub, 3 - 0x0141i16);
        push_i16(&mut sub, 1);
        // idRangeOffset
        for _ in 0..seg_count {
            push_u16(&mut sub, 0);
        }

        let mut cmap = Vec::new();
        push_u16(&mut cmap, 0); // version
        push_u16(&mut cmap, 1); // numTables
        push_u16(&mut cmap, 3); // platformID (Windows)
        push_u16(&mut cmap, 1); // encodingID (Unicode BMP)
        push_u32(&mut cmap, 12); // offset
        cmap.extend_from_slice(&sub);

        // kern format 0: ('A'=1, 'V'=2) -> -80
        let mut kern = Vec::new();
        push_u16(&mut kern, 0); // version
        push_u16(&mut kern, 1); // nTables
        push_u16(&mut kern, 0); // subtable version
        push_u16(&mut kern, 20); // subtable length (6 header + 8 search + 6 pair)
        push_u16(&mut kern, 0x0001); // format 0, horizontal
        push_u16(&mut kern, 1); // nPairs
        push_u16(&mut kern, 6); // searchRange
        push_u16(&mut kern, 0); // entrySelector
        push_u16(&mut kern, 0); // rangeShift
        push_u16(&mut kern, 1); // left gid 'A'
        push_u16(&mut kern, 2); // right gid 'V'
        push_i16(&mut kern, -80); // kerning value

        let tables: [([u8; 4], Vec<u8>); 8] = [
            (*b"cmap", cmap),
            (*b"glyf", glyf),
            (*b"head", head),
            (*b"hhea", hhea),
            (*b"hmtx", hmtx),
            (*b"kern", kern),
            (*b"loca", loca),
            (*b"maxp", maxp),
        ];

        let mut out = Vec::new();
        push_u32(&mut out, 0x0001_0000); // SFNT version
        push_u16(&mut out, tables.len() as u16);
        push_u16(&mut out, 128);
        push_u16(&mut out, 3);
        push_u16(&mut out, 0);

        let dir_end = 12 + tables.len() * 16;
        let mut data_off = dir_end;
        let mut payload = Vec::new();
        for (tag, bytes) in &tables {
            out.extend_from_slice(tag);
            push_u32(&mut out, 0); // checksum
            push_u32(&mut out, data_off as u32);
            push_u32(&mut out, bytes.len() as u32);
            payload.extend_from_slice(bytes);
            data_off += bytes.len();
        }
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn glyph_ranges_ascii_latin1_polish() {
        let mut ascii = GlyphRangeSet::new();
        ascii.push_ascii();
        assert_eq!(ascii.len(), 95);
        assert!(ascii.contains(' '));
        assert!(ascii.contains('~'));

        let mut latin1 = GlyphRangeSet::new();
        latin1.push_latin1();
        assert_eq!(latin1.len(), 96);
        assert!(latin1.contains('\u{00A0}'));
        assert!(latin1.contains('ÿ'));

        let combined = GlyphRangeSet::default_latin_polish();
        assert_eq!(combined.len(), 95 + 96 + 18 - 2); // Ó and ó are already in Latin-1
        for &ch in &GlyphRange::POLISH_DIACRITICS {
            assert!(combined.contains(ch), "missing Polish char {ch}");
        }
    }

    #[test]
    fn shelf_packer_white_pixel_and_non_overlapping() {
        let mut packer = ShelfPacker::new(64, 64, 1);
        let white = packer.reserve_white_pixel(2).expect("white pixel fits");
        assert_eq!(white.w, 2);
        assert_eq!(white.h, 2);

        let zero = packer.pack(0, 0).expect("zero-size glyph always fits");
        assert_eq!((zero.w, zero.h), (0, 0));

        let mut rects = vec![white];
        for _ in 0..8 {
            let r = packer.pack(14, 12).expect("rect fits");
            assert!(r.x + r.w <= 64);
            assert!(r.y + r.h <= 64);
            rects.push(r);
        }

        // Verify pairwise non-overlap.
        for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                let a = rects[i];
                let b = rects[j];
                let overlap = a.x < b.x + b.w
                    && a.x + a.w > b.x
                    && a.y < b.y + b.h
                    && a.y + a.h > b.y;
                assert!(!overlap, "rects {a:?} and {b:?} overlap");
            }
        }
        assert!(packer.occupancy() > 0.0);
    }

    #[test]
    fn atlas_builder_white_pixel_fallback_and_auto_grow() {
        let config = AtlasConfig {
            font_size: 16.0,
            padding: 1,
            white_pixel_size: 2,
            initial_width: 32,
            initial_height: 32,
            max_width: 256,
            max_height: 256,
            fallback_char: '?',
            auto_grow: true,
        };
        let builder = TtfAtlasBuilder::new(config);

        let glyphs: Vec<RasterizedGlyph> = ['A', 'B', '?', 'Ł']
            .into_iter()
            .map(|ch| RasterizedGlyph {
                codepoint: ch,
                metrics: GlyphMetrics {
                    advance_x: 10.0,
                    left_side_bearing: 0.0,
                    x0: 0.0,
                    y0: -12.0,
                    x1: 12.0,
                    y1: 2.0,
                    width: 12,
                    height: 14,
                },
                alpha8: vec![200u8; 12 * 14],
            })
            .collect();

        let mut kerning = KerningTable::new();
        kerning.insert('A', 'B', -2.0);

        let mut atlas = FontAtlas::new();
        let built = builder
            .build_from_glyphs(12.0, -4.0, &glyphs, kerning, &mut atlas, 42)
            .expect("atlas builds with auto-grow");

        assert_eq!(atlas.tex_id, 42);
        assert_eq!(atlas.tex_id_white_pixel, 42);
        assert_eq!(built.packed_count, 4);
        assert!(built.texture.width >= 32 && built.texture.height >= 32);

        // White pixel center must be opaque white.
        let wr = built.texture.white_pixel_rect;
        assert_eq!(built.texture.get_alpha(wr.x, wr.y), 255);
        assert_eq!(atlas.tex_uv_white_pixel, wr.center_uv(built.texture.width, built.texture.height));

        let rgba = built.texture.to_rgba8();
        assert_eq!(rgba.len(), (built.texture.width * built.texture.height * 4) as usize);
        let wp_idx = ((wr.y * built.texture.width + wr.x) * 4) as usize;
        assert_eq!(&rgba[wp_idx..wp_idx + 4], &[255, 255, 255, 255]);

        // Fallback glyph resolves missing characters to '?'.
        let fb = resolve_glyph(&atlas, 'Ж', '?').expect("fallback resolves");
        assert_eq!(fb.codepoint, '?');
        assert_eq!(atlas.fallback_advance_x, 10.0);

        // Kerning measurement subtracts 2 px for "AB".
        let sz_no_kern = atlas.calc_text_size("AB");
        let sz_kern = built.kerning.measure_text_with_kerning(&atlas, "AB");
        assert!((sz_no_kern.x - 20.0).abs() < 1e-4);
        assert!((sz_kern.x - 18.0).abs() < 1e-4);
    }

    #[test]
    fn atlas_full_error_when_growth_disabled() {
        let config = AtlasConfig {
            initial_width: 16,
            initial_height: 16,
            max_width: 16,
            max_height: 16,
            auto_grow: false,
            ..AtlasConfig::default()
        };
        let builder = TtfAtlasBuilder::new(config);
        let big = RasterizedGlyph {
            codepoint: 'X',
            metrics: GlyphMetrics {
                width: 24,
                height: 24,
                advance_x: 24.0,
                ..GlyphMetrics::default()
            },
            alpha8: vec![255; 24 * 24],
        };
        let mut atlas = FontAtlas::new();
        let err = builder
            .build_from_glyphs(16.0, -4.0, &[big], KerningTable::new(), &mut atlas, 1)
            .unwrap_err();
        assert_eq!(
            err,
            TtfError::AtlasFull {
                width: 16,
                height: 16
            }
        );
    }

    #[test]
    fn parse_and_build_synthetic_ttf_with_kerning_and_polish() {
        let ttf = build_synthetic_ttf();
        let mut ranges = GlyphRangeSet::new();
        ranges.push_str("AVŁZ"); // 'Z' intentionally missing

        let builder = TtfAtlasBuilder::new(AtlasConfig {
            font_size: 20.0,
            ..AtlasConfig::default()
        });
        let mut atlas = FontAtlas::new();
        let built = builder
            .build_from_ttf_bytes(&ttf, &ranges, &mut atlas, 7)
            .expect("synthetic TTF loads");

        assert_eq!(atlas.tex_id, 7);
        assert!(atlas.glyph('A').is_some());
        assert!(atlas.glyph('V').is_some());
        assert!(atlas.glyph('Ł').is_some());
        assert!(atlas.glyph('Z').is_none());
        assert_eq!(built.missing_chars, vec!['Z']);

        // Verify kerning pair ('A', 'V') was scaled: -80 * (20 / 1000) = -1.6 px.
        let kern = built.kerning.get('A', 'V');
        assert!((kern + 1.6).abs() < 1e-3, "unexpected kern {kern}");

        // Verify rasterized pixels are non-empty.
        assert!(built.texture.alpha8.iter().any(|&a| a > 0));

        // Verify UVs are valid normalized bounds.
        for g in atlas.glyphs.values() {
            assert!(g.u0 >= 0.0 && g.u0 <= g.u1 && g.u1 <= 1.0);
            assert!(g.v0 >= 0.0 && g.v0 <= g.v1 && g.v1 <= 1.0);
        }
    }

    #[test]
    fn rejects_invalid_ttf_buffers() {
        assert_eq!(TtfFont::parse(&[]).unwrap_err(), TtfError::BufferTooShort);
        assert_eq!(
            TtfFont::parse(&[0u8; 16]).unwrap_err(),
            TtfError::InvalidHeader
        );
    }
}
